"""Any OpenAI-style server that is started and stopped with a command, such as Strata."""
import http.client, json, os, re, shlex, subprocess, time

from .. import config
from .base import EngineError, open_request


class CommandEngine:
    START_WAIT, STOP_WAIT, ANSWER_WAIT = 600, 60, 600

    def __init__(self, name, settings, seen=None):
        self.name, self.settings = name, settings
        self.url = settings["url"].rstrip("/")
        self.seen = seen if seen is not None else config.seen_path()
        self.known = config.read(self.seen, {}).get(name, [])
        self.process = None
        self.takes_effort = True
        self.checked, self.was_up = 0.0, False

    def _open(self, method, path, body=None, timeout=5):
        return open_request(self.url, method, path, body, timeout, self.settings.get("api_key"))

    def up(self, fresh=False):
        """Checked at most once a second, since everyone in line asks."""
        if fresh or time.monotonic() - self.checked > 1:
            try:
                reply = self._open("GET", "/v1/models")
                try:
                    found = json.loads(reply.read()).get("data", []) if reply.status == 200 else []
                finally:
                    reply.close()
            except TimeoutError:  # too busy to answer isn't the same as off
                self.checked = time.monotonic()
                return self.was_up
            except (OSError, ValueError, http.client.HTTPException):
                found = []
            ready = [m for m in found if (m.get("status") or {}).get("value", "loaded") == "loaded"]
            for m in ready:
                m.pop("status", None)
            if ready and ready != self.known:
                self.known = ready
                config.write(self.seen, {**config.read(self.seen, {}), self.name: ready})
            self.was_up, self.checked = bool(ready), time.monotonic()
        return self.was_up

    def models(self):
        self.up()
        return self.known

    def slot(self, model):
        return self.name

    def loaded(self):
        return self.name if self.up() else None

    def free(self):
        if self.up():
            self.stop()

    def load(self, model):
        cmd = self.settings.get("start")
        if not cmd:
            raise EngineError(f"{self.name} isn't running, and stile has no command to start it")
        log = os.path.join(os.path.dirname(self.seen), f"engine-{self.name}.log")
        os.makedirs(os.path.dirname(log), exist_ok=True)
        try:
            with open(log, "ab") as out:
                self.process = subprocess.Popen(shlex.split(cmd), stdout=out, stderr=out,
                                                stdin=subprocess.DEVNULL, start_new_session=True)
        except (OSError, ValueError) as e:
            raise EngineError(f"couldn't run {self.name}'s start command: {e}") from e
        deadline = time.monotonic() + self.START_WAIT
        while time.monotonic() < deadline:
            if self.up(fresh=True):
                self.process.poll()
                return
            if self.process.poll() not in (None, 0):
                raise EngineError(f"{self.name}'s start command failed. See {log} on the server")
            time.sleep(0.5)
        raise EngineError(f"{self.name} didn't start within {self.START_WAIT // 60} minutes")

    def stop(self):
        cmd = self.settings.get("stop")
        if not cmd:
            raise EngineError(f"{self.name} is using the GPU, and stile has no command to stop it")
        try:
            subprocess.run(shlex.split(cmd), capture_output=True, timeout=self.STOP_WAIT, stdin=subprocess.DEVNULL)
        except (OSError, ValueError, subprocess.TimeoutExpired) as e:
            raise EngineError(f"couldn't stop {self.name}: {e}") from e
        deadline = time.monotonic() + self.STOP_WAIT
        while self.up(fresh=True):
            if time.monotonic() > deadline:
                raise EngineError(f"{self.name} is still running after its stop command")
            time.sleep(0.5)

    def chat(self, body):
        """Send a chat request. If the server doesn't take a thinking level, ask again without."""
        body = dict(body)
        if not self.takes_effort:
            body.pop("reasoning_effort", None)
        reply = self._open("POST", "/v1/chat/completions", body, self.ANSWER_WAIT)
        if reply.status in (400, 422) and "reasoning_effort" in body:
            text = reply.read()
            reply.close()
            if re.search(rb"reasoning|effort", text, re.I):
                self.takes_effort = False
                return self.chat(body)
                raise EngineError(f"{self.name} said: {text.decode('utf-8', 'replace').strip()[:300]}")
        return reply
