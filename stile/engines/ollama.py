"""Ollama. Uses its own API rather than its OpenAI-style one, which can't set the context
length, so requests and answers are translated both ways here."""
import http.client, json, time, uuid

from .base import EngineError, open_request

NOT_ANSWERING = (OSError, ValueError, http.client.HTTPException)


class OllamaEngine:
    LOAD_WAIT, FREE_WAIT, ANSWER_WAIT = 600, 60, 600

    def __init__(self, name, settings, seen=None):
        self.name, self.url = name, settings["url"].rstrip("/")
        self.ctx = int(settings.get("ctx") or 8192)  # one length for everyone: changing it reloads the model
        self.abilities = {}                          # model digest -> what it can do
        self.listed, self.known = 0.0, []
        self.looked, self.on_gpu = 0.0, []

    def _json(self, method, path, body=None, timeout=5):
        reply = open_request(self.url, method, path, body, timeout)
        try:
            data = json.loads(reply.read() or b"{}")
        finally:
            reply.close()
        if reply.status != 200:
            raise EngineError(f"{self.name} said: {data.get('error', reply.status)}")
        return data

    # ----- what it has -----

    def models(self):
        if time.monotonic() - self.listed > 1:
            try:
                self.known = [m for m in map(self._describe, self._json("GET", "/api/tags").get("models", [])) if m]
            except (*NOT_ANSWERING, EngineError):
                pass  # keep what we knew
            self.listed = time.monotonic()
        return self.known

    def _describe(self, m):
        key = m.get("digest") or m["name"]
        if key not in self.abilities:
            self.abilities[key] = self._json("POST", "/api/show", {"model": m["name"]}).get("capabilities") or []
        caps = self.abilities[key]
        if caps and "completion" not in caps:
            return None  # an embedding model, nothing to chat with
        think = "none" if "thinking" not in caps else "levels" if "gpt-oss" in m["name"] else "switch"
        return {"id": m["name"], "object": "model", "owned_by": self.name, "max_model_len": self.ctx,
                "architecture": {"input_modalities": ["text"] + ["image"] * ("vision" in caps)},
                "stile": {"caps": caps, "think": think}}

    # ----- the GPU -----

    def slot(self, model):
        return f"{self.name}:{model}"

    def _on_gpu(self, fresh=False):
        if fresh or time.monotonic() - self.looked > 1:
            try:
                self.on_gpu = [m["name"] for m in self._json("GET", "/api/ps").get("models", [])]
            except TimeoutError:
                pass  # busy, so nothing has changed
            except (*NOT_ANSWERING, EngineError):
                self.on_gpu = []
            self.looked = time.monotonic()
        return self.on_gpu

    def loaded(self):
        names = self._on_gpu()
        return self.slot(names[0]) if names else None

    def load(self, model):
        self.free(keep=model)
        try:
            self._json("POST", "/api/generate", {"model": model, "stream": False,
                                                 "options": {"num_ctx": self.ctx}}, self.LOAD_WAIT)
        except NOT_ANSWERING as e:
            raise EngineError(f"{self.name} couldn't load {model}: {e}") from e
        self._on_gpu(fresh=True)

    def free(self, keep=None):
        deadline = time.monotonic() + self.FREE_WAIT
        asked = set()
        while True:
            names = [n for n in self._on_gpu(fresh=True) if n != keep]
            if not names:
                return
            if time.monotonic() > deadline:
                raise EngineError(f"{self.name} didn't free the GPU")
            for name in set(names) - asked:
                asked.add(name)
                try:
                    self._json("POST", "/api/generate", {"model": name, "keep_alive": 0}, 30)
                except NOT_ANSWERING as e:
                    raise EngineError(f"{self.name} couldn't unload {name}: {e}") from e
            time.sleep(0.2)

    # ----- answering -----

    def chat(self, body):
        caps = next((m["stile"]["caps"] for m in self.models() if m["id"] == body["model"]), [])
        reply = open_request(self.url, "POST", "/api/chat", to_ollama(body, self.ctx, caps), self.ANSWER_WAIT)
        return OllamaReply(reply, body, self.name)


def to_ollama(body, ctx, caps):
    options = {"num_ctx": ctx}
    for theirs, ours in (("temperature", "temperature"), ("top_p", "top_p"), ("seed", "seed"), ("stop", "stop"),
                         ("presence_penalty", "presence_penalty"), ("frequency_penalty", "frequency_penalty"),
                         ("max_tokens", "num_predict"), ("max_completion_tokens", "num_predict")):
        if body.get(theirs) is not None:
            options[ours] = body[theirs]
    if isinstance(options.get("stop"), str):
        options["stop"] = [options["stop"]]
    out = {"model": body["model"], "messages": messages_to_ollama(body.get("messages") or []),
           "stream": bool(body.get("stream")), "options": options}
    if body.get("tools"):
        out["tools"] = body["tools"]
    if "thinking" in caps:
        effort = body.get("reasoning_effort") or "none"
        if "gpt-oss" in body["model"]:  # always thinks, but takes levels
            out["think"] = {"none": "low", "minimal": "low", "xhigh": "high"}.get(effort, effort)
        else:
            out["think"] = effort != "none"
    shape = body.get("response_format") or {}
    if shape.get("type") == "json_object":
        out["format"] = "json"
    elif shape.get("type") == "json_schema":
        out["format"] = (shape.get("json_schema") or {}).get("schema") or "json"
    return out


def messages_to_ollama(messages):
    out, names = [], {}  # names: tool call id -> tool, since Ollama wants the name with the result
    for m in messages:
        content, images = m.get("content") or "", []
        if isinstance(content, list):
            texts = []
            for part in content:
                if part.get("type") == "text":
                    texts.append(part.get("text", ""))
                elif part.get("type") == "image_url":
                    url = part["image_url"]["url"] if isinstance(part["image_url"], dict) else part["image_url"]
                    if not url.startswith("data:"):
                        raise EngineError("pictures have to be sent with the message, not as a link")
                    images.append(url.partition(",")[2])
            content = "\n".join(texts)
        msg = {"role": "system" if m["role"] == "developer" else m["role"], "content": content}
        if images:
            msg["images"] = images
        if m.get("tool_calls"):
            msg["tool_calls"] = []
            for call in m["tool_calls"]:
                fn = call.get("function") or {}
                names[call.get("id")] = fn.get("name", "")
                args = fn.get("arguments") or {}
                try:
                    args = json.loads(args) if isinstance(args, str) else args
                except ValueError:
                    args = {}
                msg["tool_calls"].append({"function": {"name": fn.get("name", ""), "arguments": args}})
        if m["role"] == "tool":
            msg["tool_name"] = names.get(m.get("tool_call_id"), "")
        out.append(msg)
    return out


class OllamaReply:
    """Ollama's answer, read as if it came from an OpenAI-style server."""

    def __init__(self, reply, body, engine):
        self.reply, self.engine, self.status = reply, engine, reply.status
        self.wants_usage = (body.get("stream_options") or {}).get("include_usage")
        self.top = {"id": "chatcmpl-" + uuid.uuid4().hex, "created": int(time.time()), "model": body["model"]}
        self.calls = 0
        self.cancel, self.close = reply.cancel, reply.close

    def _message(self, message):
        """One of Ollama's messages in OpenAI's words, for a delta or a whole message."""
        out = {}
        if message.get("content"):
            out["content"] = message["content"]
        if message.get("thinking"):
            out["reasoning_content"] = message["thinking"]
        for call in message.get("tool_calls") or []:
            fn = call.get("function") or {}
            out.setdefault("tool_calls", []).append({
                "index": self.calls, "id": f"call_{uuid.uuid4().hex[:12]}", "type": "function",
                "function": {"name": fn.get("name", ""), "arguments": json.dumps(fn.get("arguments") or {})}})
            self.calls += 1
        return out

    def _reason(self, data):
        return "tool_calls" if self.calls else "length" if data.get("done_reason") == "length" else "stop"

    @staticmethod
    def _usage(data):
        read, wrote = data.get("prompt_eval_count") or 0, data.get("eval_count") or 0
        return {"prompt_tokens": read, "completion_tokens": wrote, "total_tokens": read + wrote}

    def lines(self):
        def event(choices, **more):
            return b"data: " + json.dumps({**self.top, "object": "chat.completion.chunk", "choices": choices,
                                           **more}, ensure_ascii=False).encode() + b"\n\n"
        finished = False
        for line in self.reply.lines():
            if not line.strip():
                continue
            data = json.loads(line)
            if data.get("error"):
                raise EngineError(f"{self.engine} said: {data['error']}")
            delta = self._message(data.get("message") or {})
            if delta:
                yield event([{"index": 0, "delta": delta, "finish_reason": None}])
            if data.get("done"):
                finished = True
                yield event([{"index": 0, "delta": {}, "finish_reason": self._reason(data)}])
                if self.wants_usage:
                    yield event([], usage=self._usage(data))
        if not finished:
            raise EngineError(f"{self.engine} stopped in the middle of the answer")
        yield b"data: [DONE]\n\n"

    def read(self):
        raw = self.reply.read()
        if self.status != 200:
            return raw
        data = json.loads(raw)
        message = {"role": "assistant", "content": "", **self._message(data.get("message") or {})}
        return json.dumps({**self.top, "object": "chat.completion", "usage": self._usage(data), "choices": [
            {"index": 0, "message": message, "finish_reason": self._reason(data)}]}).encode()
