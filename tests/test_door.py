import json, os, sys, tempfile, threading, time, unittest, urllib.error, urllib.request
import http.client
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from unittest import mock

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from stile import cli, config, door, people


class FakeModel(BaseHTTPRequestHandler):
    """Streams back the last message, one word per chunk. Special words change what it does."""
    up, running, most, seen, delay, refuse_effort = True, 0, 0, [], 0.02, False
    lock = threading.Lock()

    def log_message(self, *a): pass

    def do_GET(self):
        if self.path in ("/_up", "/_down"):
            FakeModel.up = self.path == "/_up"
        ok = FakeModel.up or self.path == "/_down"
        data = json.dumps({"data": [{"id": "m1", "max_model_len": 32000}] if ok else []}).encode()
        self.send_response(200 if ok else 503)
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self):
        cls = FakeModel
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        text = body["messages"][-1]["content"]
        if cls.refuse_effort and "reasoning_effort" in body:
            self.send_response(400); self.end_headers()
            return self.wfile.write(b"unknown field reasoning_effort")
        with cls.lock:
            cls.running += 1
            cls.most = max(cls.most, cls.running)
            cls.seen.append(text)
        try:
            if "fail" in text:
                self.send_response(500); self.end_headers()
                return self.wfile.write(b"out of memory")
            self.send_response(200); self.end_headers()
            if not body.get("stream"):
                return self.wfile.write(json.dumps({"choices": [{"message": {"content": text}}]}).encode())
            if "silent" in text:
                time.sleep(4)
            for word in text.split():
                self.wfile.write(b"data: " + json.dumps({"choices": [{"delta": {"content": word}}]}).encode() + b"\n\n")
                self.wfile.flush()
                time.sleep(cls.delay)
            if "tool" in text:
                self.wfile.write(b'data: {"choices": [{"delta": {"tool_calls": [{"index": 0}]}}]}\n\n')
            self.wfile.write(b"data: [DONE]\n\n")
        except OSError:
            pass
        finally:
            with cls.lock:
                cls.running -= 1


class DoorCase(unittest.TestCase):
    def setUp(self):
        FakeModel.up, FakeModel.running, FakeModel.most, FakeModel.seen = True, 0, 0, []
        FakeModel.refuse_effort = False
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        env = mock.patch.dict(os.environ, {"XDG_CONFIG_HOME": tmp.name + "/c", "XDG_CACHE_HOME": tmp.name + "/k"})
        env.start()
        self.addCleanup(env.stop)
        self.model = self.serve(ThreadingHTTPServer(("127.0.0.1", 0), FakeModel))
        self.start_server({})
        self.ann, self.bob = people.add("ann", owner=True), people.add("bob")

    def serve(self, server):
        server.daemon_threads = True
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        return server

    def start_server(self, extra, **more):
        settings = {**config.load(), "port": 0, "engines": {
            "box": {"url": f"http://127.0.0.1:{self.model.server_port}", **extra}, **more}}
        self.stile = self.serve(door.make_server(settings))
        self.url = f"http://127.0.0.1:{self.stile.server_port}"

    def get(self, path, key):
        req = urllib.request.Request(self.url + path, headers={"Authorization": "Bearer " + key})
        with urllib.request.urlopen(req, timeout=10) as r:
            return json.load(r)

    def post(self, text, key, stream=True, model="m1", **extra):
        """Open a request and return the response without reading it."""
        conn = http.client.HTTPConnection("127.0.0.1", self.stile.server_port, timeout=20)
        self.addCleanup(conn.close)
        conn.request("POST", "/v1/chat/completions", json.dumps(
            {"model": model, "stream": stream, "messages": [{"role": "user", "content": text}], **extra}),
            {"Authorization": "Bearer " + key})
        return conn.getresponse()

    def chat(self, text, key, **extra):
        with self.post(text, key, **extra) as r:
            raw = r.read().decode()
        words = [json.loads(l[6:])["choices"][0]["delta"].get("content", "") for l in raw.splitlines()
                 if l.startswith("data: {") and '"delta"' in l]
        waits = [json.loads(l[8:]) for l in raw.splitlines() if l.startswith(": stile ")]
        return " ".join(w for w in words if w), waits, raw

    def until(self, check, seconds=10):
        end = time.time() + seconds
        while not check():
            self.assertLess(time.time(), end, "timed out")
            time.sleep(0.02)


class TestDoor(DoorCase):
    def test_keys(self):
        for key in ("nope", ""):
            with self.assertRaises(urllib.error.HTTPError) as e:
                self.get("/v1/models", key)
            self.assertEqual(e.exception.code, 401)
            e.exception.close()
        self.assertEqual(self.get("/v1/models", self.bob)["data"][0]["id"], "m1")
        self.assertNotIn(self.bob, json.dumps(config.load()))
        people.remove("bob")
        with self.post("hi", self.bob) as r:
            self.assertEqual(r.status, 401)

    def test_only_the_owner_sees_the_line(self):
        self.assertEqual(self.get("/stile/line", self.ann)["waiting"], [])
        with self.assertRaises(urllib.error.HTTPError) as e:
            self.get("/stile/line", self.bob)
        self.assertEqual(e.exception.code, 403)
        e.exception.close()

    def test_answer_passes_through(self):
        self.assertEqual(self.chat("hello there", self.ann)[0], "hello there")
        with self.post("whole thing", self.ann, stream=False) as r:
            self.assertEqual(json.load(r)["choices"][0]["message"]["content"], "whole thing")

    def test_one_at_a_time_and_told_their_place(self):
        out = {}
        long = "a " * 100
        first = threading.Thread(target=lambda: out.update(a=self.chat(long, self.ann)))
        first.start()
        self.until(lambda: FakeModel.running)
        rest = [threading.Thread(target=lambda k=k, n=n: out.update({n: self.chat(n, k)}))
                for n, k in (("b", self.bob), ("c", self.ann))]
        for t in rest:
            t.start()
        for t in [first, *rest]:
            t.join()
        self.assertEqual(FakeModel.most, 1)
        self.assertEqual(FakeModel.seen[1:], ["b", "c"])  # bob before ann's second
        self.assertEqual(out["b"][1][0]["state"], "waiting")
        self.assertGreaterEqual(out["b"][1][0]["ahead"], 1)

    def test_hanging_up_while_waiting_leaves_the_line(self):
        a = self.post("a " * 120, self.ann)
        self.until(lambda: FakeModel.running)
        b = self.post("never", self.bob)
        self.until(lambda: self.stile.stile.queue.waiting)
        b.close()
        self.until(lambda: not self.stile.stile.queue.waiting, 5)
        a.read()
        self.assertEqual(self.chat("next", self.ann)[0], "next")
        self.assertNotIn("never", FakeModel.seen)

    def test_hanging_up_stops_the_answer(self):
        a = self.post("a " * 1000, self.ann)
        a.readline()
        a.close()
        self.until(lambda: not self.stile.stile.queue.current, 5)
        self.assertEqual(self.chat("next", self.bob)[0], "next")

    def test_hanging_up_while_the_model_is_silent(self):
        a = self.post("silent", self.ann)
        self.until(lambda: FakeModel.running)
        a.close()
        self.until(lambda: not self.stile.stile.queue.current, 3)  # didn't wait for the model's 4 seconds

    def test_errors_dont_block_the_line(self):
        self.assertIn("out of memory", self.chat("fail", self.ann)[2])
        with self.post("fail", self.ann, stream=False) as r:
            self.assertEqual(r.status, 502)
        self.assertEqual(self.chat("fine", self.bob)[0], "fine")
        with self.post("x", self.bob, model="other") as r:
            self.assertEqual(r.status, 404)

    def test_turn_kept_after_a_tool_call(self):
        self.chat("tool", self.ann)  # her laptop's question goes off to search
        out = []
        phone = threading.Thread(target=lambda: out.append(self.chat("phone", self.ann)))
        phone.start()
        self.until(lambda: self.stile.stile.queue.waiting)
        time.sleep(1.5)
        self.assertNotIn("phone", FakeModel.seen)
        self.chat("", self.ann, messages=[{"role": "user", "content": "tool"},
                                          {"role": "assistant", "content": "", "tool_calls": []},
                                          {"role": "tool", "content": "results"}])
        phone.join()
        self.assertEqual(FakeModel.seen, ["tool", "results", "phone"])

    def test_thinking_level_is_dropped_if_refused(self):
        FakeModel.refuse_effort = True
        self.assertEqual(self.chat("ok", self.ann, reasoning_effort="high")[0], "ok")

    def test_starts_the_engine_when_needed(self):
        flag = os.environ["XDG_CACHE_HOME"] + "/started"
        self.get("/v1/models", self.ann)  # seen once, so it can be listed while it's off
        FakeModel.up = False
        self.start_server({"start": f"touch {flag}"})
        self.assertEqual(self.get("/v1/models", self.ann)["data"][0]["id"], "m1")
        self.assertIsNone(self.get("/stile/status", self.ann)["loaded"])

        def come_up():
            self.until(lambda: os.path.exists(flag))
            time.sleep(0.5)
            FakeModel.up = True
        threading.Thread(target=come_up).start()
        words, waits, _ = self.chat("awake", self.ann)
        self.assertEqual(words, "awake")
        self.assertIn("loading", [w["state"] for w in waits])

    def test_failed_start_is_reported(self):
        self.get("/v1/models", self.ann)
        FakeModel.up = False
        self.start_server({"start": "false"})
        self.assertIn("start command failed", self.chat("x", self.ann)[2])
        self.assertFalse(self.stile.stile.queue.current)

    def test_model_limits(self):
        key = people.add("cat", models=["other"])
        self.assertEqual(self.get("/v1/models", key)["data"], [])
        with self.post("x", key) as r:
            self.assertEqual(r.status, 403)

    def test_command_line(self):
        with mock.patch("sys.stdout"):
            cli.main(["engine", "strata", "http://127.0.0.1:1", "--start", "x y"])
            cli.main(["add", "dan"])
            cli.main(["remove", "dan"])
        self.assertEqual(config.load()["engines"]["strata"]["start"], "x y")
        self.assertEqual(os.stat(config.path()).st_mode & 0o777, 0o600)


if __name__ == "__main__":
    unittest.main()
