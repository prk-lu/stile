import json, sys, unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from test_door import DoorCase, FakeModel
from stile import people


class FakeOllama(BaseHTTPRequestHandler):
    caps = {"gemma:latest": ["completion", "tools", "vision"], "qwen:27b": ["completion", "thinking"],
            "embed:latest": ["embedding"]}
    gpu, chats, both, replies = [], [], False, []

    def log_message(self, *a): pass

    def _send(self, data, code=200):
        self.send_response(code)
        self.end_headers()
        for d in data if isinstance(data, list) else [data]:
            self.wfile.write(json.dumps(d).encode() + b"\n")

    def do_GET(self):
        if self.path == "/api/tags":
            return self._send({"models": [{"name": n, "digest": n} for n in self.caps]})
        self._send({"models": [{"name": n} for n in self.gpu]})

    def do_POST(self):
        cls = FakeOllama
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        if self.path == "/api/show":
            return self._send({"capabilities": self.caps[body["model"]]})
        if self.path == "/api/generate":
            if body.get("keep_alive") == 0:
                cls.gpu = [m for m in cls.gpu if m != body["model"]]
            else:
                cls.both = cls.both or FakeModel.up or bool(cls.gpu)
                cls.gpu = [body["model"]]
            return self._send({})
        cls.chats.append(body)
        if cls.replies:
            return self._send(cls.replies.pop(0))
        said = body["messages"][-1]["content"]
        done = {"done": True, "done_reason": "stop", "prompt_eval_count": 5, "eval_count": 2}
        if not body["stream"]:
            return self._send({"message": {"content": said}, **done})
        self._send([{"message": {"content": w}} for w in said.split()] + [done])


class TestOllama(DoorCase):
    def setUp(self):
        super().setUp()
        FakeOllama.gpu, FakeOllama.chats, FakeOllama.both, FakeOllama.replies = [], [], False, []
        self.ollama = self.serve(ThreadingHTTPServer(("127.0.0.1", 0), FakeOllama))
        flag = "http://127.0.0.1:%d" % self.model.server_port
        call = lambda path: f'{sys.executable} -c "import urllib.request as u; u.urlopen(\'{flag}{path}\')"'
        self.start_server({"start": call("/_up"), "stop": call("/_down")},
                          ollama={"kind": "ollama", "url": f"http://127.0.0.1:{self.ollama.server_port}", "ctx": 4096})

    def test_lists_both(self):
        models = {m["id"]: m for m in self.get("/v1/models", self.ann)["data"]}
        self.assertEqual(list(models), ["m1", "gemma:latest", "qwen:27b"])  # no embedding model
        self.assertEqual(models["gemma:latest"]["stile"]["think"], "none")
        self.assertEqual(models["qwen:27b"]["stile"]["think"], "switch")
        self.assertEqual(models["gemma:latest"]["max_model_len"], 4096)

    def test_swaps_both_ways_without_sharing_the_gpu(self):
        self.assertEqual(self.chat("one", self.ann)[0], "one")
        words, waits, _ = self.chat("two words", self.ann, model="gemma")  # :latest left out
        self.assertEqual(words, "two words")
        self.assertIn("loading", [w["state"] for w in waits])
        self.assertFalse(FakeModel.up)
        self.assertEqual(self.get("/stile/status", self.ann)["loaded"], "ollama:gemma:latest")
        self.assertEqual(self.chat("three", self.ann, model="qwen:27b")[0], "three")
        self.assertEqual(FakeOllama.gpu, ["qwen:27b"])
        self.assertEqual(self.chat("four", self.bob)[0], "four")
        self.assertEqual(FakeOllama.gpu, [])
        self.assertFalse(FakeOllama.both)

    def test_request_is_translated(self):
        self.chat("x", self.ann, model="qwen:27b", reasoning_effort="high", max_tokens=9, stop="END")
        self.chat("x", self.ann, model="qwen:27b")
        first, second = FakeOllama.chats
        self.assertEqual(first["options"], {"num_ctx": 4096, "num_predict": 9, "stop": ["END"]})
        self.assertEqual((first["think"], second["think"]), (True, False))

    def test_tools_and_pictures(self):
        FakeOllama.replies = [[
            {"message": {"thinking": "hmm"}},
            {"message": {"content": "", "tool_calls": [{"function": {"name": "add", "arguments": {"a": "é"}}}]}},
            {"done": True, "eval_count": 3}]]
        raw = self.chat("go", self.ann, model="gemma:latest", stream_options={"include_usage": True})[2]
        chunks = [json.loads(l[6:]) for l in raw.splitlines() if l.startswith("data: {")]
        self.assertEqual(chunks[0]["choices"][0]["delta"], {"reasoning_content": "hmm"})
        call = chunks[1]["choices"][0]["delta"]["tool_calls"][0]
        self.assertEqual(json.loads(call["function"]["arguments"]), {"a": "é"})
        self.assertEqual(chunks[2]["choices"][0]["finish_reason"], "tool_calls")
        self.assertEqual(chunks[3]["usage"]["completion_tokens"], 3)
        self.assertEqual(self.stile.stile.queue.held[0].person, "ann")
        with self.post("", self.ann, model="gemma:latest", messages=[
                {"role": "assistant", "content": None, "tool_calls": [call]},
                {"role": "tool", "tool_call_id": call["id"], "content": "4"},
                {"role": "user", "content": [{"type": "text", "text": "see"},
                                             {"type": "image_url", "image_url": {"url": "data:image/png;base64,QUJD"}}]}]) as r:
            r.read()
        sent = FakeOllama.chats[-1]["messages"]
        self.assertEqual(sent[0]["tool_calls"], [{"function": {"name": "add", "arguments": {"a": "é"}}}])
        self.assertEqual(sent[1]["tool_name"], "add")
        self.assertEqual((sent[2]["content"], sent[2]["images"]), ("see", ["QUJD"]))

    def test_whole_answer(self):
        with self.post("all of it", self.ann, stream=False, model="gemma:latest") as r:
            data = json.load(r)
        self.assertEqual(data["choices"][0]["message"]["content"], "all of it")
        self.assertEqual(data["usage"]["total_tokens"], 7)

    def test_errors_and_cut_off_answers(self):
        FakeOllama.replies = [[{"error": "model runner crashed"}], [{"message": {"content": "half"}}]]
        self.assertIn("model runner crashed", self.chat("x", self.ann, model="gemma:latest")[2])
        self.assertIn("stopped in the middle", self.chat("x", self.ann, model="gemma:latest")[2])
        self.assertEqual(self.chat("ok", self.ann, model="gemma:latest")[0], "ok")

    def test_limits_apply_to_short_names(self):
        key = people.add("cat", models=["m1"])
        with self.post("x", key, model="gemma") as r:
            self.assertEqual(r.status, 403)


if __name__ == "__main__":
    unittest.main()
