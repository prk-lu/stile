"""The web server: checks who's asking, waits for their turn, and passes the answer along.

While someone waits, the stream carries comment lines such as
    : stile {"state": "waiting", "ahead": 1, "seconds": 20}
Apps that don't know stile skip them, as the streaming standard says to.
"""
import hashlib, json, queue as pipes, select, socket, sys, threading, time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from . import __version__
from .engines import EngineError, Engines
from .people import People
from .queue import Queue, Ticket

MAX_BODY = 100 * 1024 * 1024  # pictures are sent inside the request
TICK = 1.0                    # how often someone waiting hears their place


class Gone(Exception):
    """The app closed the connection."""


class Stile:
    """The queue, engines and people together. Every waiting request watches the queue itself
    and starts when it's next, so there's no separate thread that could die."""

    def __init__(self, engines, people=None, patience=45, hold=10):
        self.engines, self.people = engines, people or People()
        self.queue = Queue(patience, hold)
        self.change = threading.Condition()
        self.answer_time = self.load_time = None  # running averages, in seconds
        self.loading = False

    def average(self, name, seconds):
        old = getattr(self, name)
        setattr(self, name, seconds if old is None else old * 0.7 + seconds * 0.3)

    def place(self, ticket, now, loaded):
        ahead = self.queue.ahead(ticket, now, loaded)
        info = {"state": "waiting", "ahead": len(ahead)}
        if self.answer_time is not None:
            left = self.answer_time * len(ahead)
            if self.queue.current:
                left -= min(now - self.queue.started, self.answer_time)
            slots = [loaded] + [t.slot for t in ahead] + [ticket.slot]
            left += sum(a != b for a, b in zip(slots, slots[1:])) * (self.load_time or 0)
            info["seconds"] = max(1, round(left))
        return info

    def wait(self, ticket, tell):
        """Return when it's this ticket's turn. tell(info) is called about once a second."""
        with self.change:
            self.queue.join(ticket)
        try:
            while True:
                loaded = self.engines.loaded()  # may ask a server, so not while holding the lock
                with self.change:
                    now = time.monotonic()
                    if self.queue.next(now, loaded) is ticket:
                        self.queue.start(ticket, now)
                        return
                    info = self.place(ticket, now, loaded)
                tell(info)
                with self.change:
                    if self.queue.next(time.monotonic(), loaded) is not ticket:
                        self.change.wait(TICK)
        except BaseException:
            with self.change:
                self.queue.leave(ticket)
                self.change.notify_all()
            raise

    def finish(self, follow_up=False):
        with self.change:
            self.queue.finish(time.monotonic(), follow_up)
            self.change.notify_all()

    def ready(self, engine, tell, model):
        """Load the model if it isn't there. Finishes loading even if the app gives up,
        so the GPU is never left half way."""
        if self.engines.is_ready(engine, model):
            return
        failed, began = [], time.monotonic()

        def work():
            try:
                self.engines.make_ready(engine, model)
            except Exception as e:
                failed.append(e)
        thread = threading.Thread(target=work, daemon=True)
        self.loading = True
        thread.start()
        try:
            while thread.is_alive():
                tell({"state": "loading", "ahead": 0, "model": model})
                thread.join(TICK)
        finally:
            thread.join()
            self.loading = False
        if failed:
            raise failed[0]
        self.average("load_time", time.monotonic() - began)

    def answer(self, person, body, tell, send):
        """Wait, load, then pass the reply to send(piece) as it arrives."""
        model = body["model"]
        engine, _ = self.engines.find(model)
        ticket = Ticket(person.name, engine.slot(model), time.monotonic(), *question_of(body))
        self.wait(ticket, tell)
        follow_up = False
        try:
            self.ready(engine, tell, model)
            began = time.monotonic()
            follow_up = self.relay(engine, body, tell, send)
            self.average("answer_time", time.monotonic() - began)
        finally:
            self.finish(follow_up)

    def relay(self, engine, body, tell, send):
        """Returns whether the reply called a tool. A second thread reads the reply, so a
        closed app is noticed even while the model is silently reading a long chat."""
        pieces, box = pipes.Queue(), {}
        stream = bool(body.get("stream"))

        def read():
            try:
                reply = box["reply"] = engine.chat(body)
                if box.get("cancelled"):
                    reply.cancel()
                if reply.status != 200:
                    text = reply.read().decode("utf-8", "replace").strip()[:300]
                    raise EngineError(f"{engine.name} said: {text}")
                for piece in (reply.lines() if stream else [reply.read()]):
                    pieces.put(piece)
                pieces.put(None)
            except Exception as e:
                pieces.put(e)
            finally:
                if "reply" in box:
                    box["reply"].close()
        thread = threading.Thread(target=read, daemon=True)
        thread.start()
        called = False
        try:
            while True:
                try:
                    piece = pieces.get(timeout=TICK)
                except pipes.Empty:
                    tell({"state": "reading", "ahead": 0})
                    continue
                if piece is None:
                    return called
                if isinstance(piece, EngineError):
                    raise piece
                if isinstance(piece, Exception):
                    raise EngineError(f"lost the connection to {engine.name}: {piece}")
                called = called or (b'"tool_calls"' in piece and calls_tool(piece))
                send(piece)
        finally:
            if thread.is_alive():  # the app went away: stop the model too, before the next turn
                box["cancelled"] = True
                if "reply" in box:
                    box["reply"].cancel()
                thread.join(10)

    def status(self):
        loaded = self.engines.loaded()
        with self.change:
            return {"loaded": loaded, "busy": bool(self.queue.current), "loading": self.loading,
                    "waiting": len(self.queue.waiting)}

    def line(self):
        with self.change:
            now, q = time.monotonic(), self.queue
            show = lambda t, since: {"person": t.person, "needs": t.slot, "seconds": round(now - since)}
            return {"now": show(q.current, q.started) if q.current else None,
                    "waiting": [show(t, t.joined) for t in q.waiting]}


def question_of(body):
    """(a fingerprint of the question, whether this carries on after a tool call). Each request
    has the whole chat in it, so the last user message says which question it belongs to."""
    messages = [m for m in body.get("messages") or [] if isinstance(m, dict)]
    users = [m.get("content") for m in messages if m.get("role") == "user"]
    text = json.dumps(users[-1:], sort_keys=True)  # only the last, since apps may shorten older messages
    return hashlib.sha256(text.encode()).hexdigest(), bool(messages) and messages[-1].get("role") == "tool"


def calls_tool(piece):
    try:
        data = json.loads(piece.removeprefix(b"data:"))
        return any((c.get("delta") or c.get("message") or {}).get("tool_calls") for c in data.get("choices") or [])
    except (ValueError, AttributeError):
        return False


def make_handler(stile):
    class Handler(BaseHTTPRequestHandler):
        server_version = "stile"

        def log_message(self, *args):
            pass

        def reply(self, code, body):
            data = body if isinstance(body, bytes) else json.dumps(body).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("X-Stile", __version__)
            self.end_headers()
            self.wfile.write(data)

        def fail(self, code, text):
            self.reply(code, {"error": {"message": text, "type": "stile"}})

        def person(self):
            kind, _, key = self.headers.get("Authorization", "").partition(" ")
            found = stile.people.who(key.strip()) if kind.lower() == "bearer" else None
            if not found:
                self.fail(401, "stile doesn't know that key. Add a person with: stile add NAME")
            return found

        def do_GET(self):
            person = self.person()
            if not person:
                return
            path = self.path.split("?")[0]
            if path == "/v1/models":
                return self.reply(200, {"object": "list", "data": [
                    m for m in stile.engines.models() if person.may_use(m["id"])]})
            if path == "/stile/status":
                return self.reply(200, stile.status())
            if path == "/stile/line":
                return self.reply(200, stile.line()) if person.owner else self.fail(403, "only the owner can see the line")
            self.fail(404, "not found")

        def do_POST(self):
            person = self.person()
            if not person:
                return
            if self.path.split("?")[0] != "/v1/chat/completions":
                return self.fail(404, "not found")
            try:
                size = int(self.headers.get("Content-Length") or 0)
                if size > MAX_BODY:
                    return self.fail(413, "that request is too big")
                body = json.loads(self.rfile.read(size))
                model = body["model"]
            except (ValueError, KeyError, TypeError):
                return self.fail(400, "expected a chat request with a model")
            engine, model = stile.engines.find(model)
            body["model"] = model
            if not engine:
                return self.fail(404, f"no model called {model}")
            if not person.may_use(model):
                return self.fail(403, f"{person.name} can't use {model}")
            (self.stream if body.get("stream") else self.whole)(person, body)

        def check_there(self, info=None):
            """Raise Gone if the app hung up (it never sends anything more, so readable = closed)."""
            if select.select([self.connection], [], [], 0)[0]:
                try:
                    if not self.connection.recv(1, socket.MSG_PEEK):
                        raise Gone()
                except OSError:
                    raise Gone() from None

        def stream(self, person, body):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Accel-Buffering", "no")
            self.send_header("X-Stile", __version__)
            self.end_headers()

            def send(piece):
                try:
                    self.wfile.write(piece)
                    self.wfile.flush()
                except OSError:
                    raise Gone() from None

            def tell(info):
                self.check_there()
                send(b": stile " + json.dumps(info).encode() + b"\n\n")
            try:
                stile.answer(person, body, tell, send)
            except EngineError as e:
                try:
                    send(b"data: " + json.dumps({"error": {"message": str(e), "type": "stile"}}).encode() + b"\n\ndata: [DONE]\n\n")
                except Gone:
                    pass
            except Gone:
                pass

        def whole(self, person, body):
            got = []
            try:
                stile.answer(person, body, self.check_there, got.append)
            except EngineError as e:
                return self.fail(502, str(e))
            except Gone:
                return
            self.reply(200, b"".join(got))

    return Handler


class Server(ThreadingHTTPServer):
    daemon_threads = True

    def handle_error(self, request, client_address):
        if not isinstance(sys.exc_info()[1], ConnectionError):
            super().handle_error(request, client_address)


def make_server(settings, seen=None):
    stile = Stile(Engines(settings["engines"], seen), None, settings["patience"], settings["hold"])
    server = Server((settings["host"], settings["port"]), make_handler(stile))
    server.stile = stile
    return server
