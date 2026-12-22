"""One file per kind of model server. An engine has:

    name
    models()        [{"id": ..., ...}] it serves, also while it's off
    slot(model)     a name for what has to be on the GPU to run this model
    loaded()        the slot that's on the GPU now, or None
    load(model)     put it there; returns when it's ready
    free()          leave the GPU; returns when it's free
    chat(body)      send an OpenAI-style request, returns a Reply with an OpenAI-style answer
"""
from .base import EngineError
from .command import CommandEngine
from .ollama import OllamaEngine

KINDS = {"command": CommandEngine, "ollama": OllamaEngine}


class Engines:
    """All the engines together. Only one is on the GPU at a time."""

    def __init__(self, configs, seen=None):
        self.all = [KINDS[c.get("kind", "command")](name, c, seen) for name, c in configs.items()]

    def models(self):
        out, ids = [], set()
        for engine in self.all:
            for m in engine.models():
                if m["id"] not in ids:
                    ids.add(m["id"])
                    out.append(m)
        return out

    def find(self, model):
        """(engine, full model name), or (None, model). Ollama's :latest can be left out."""
        for name in (model, f"{model}:latest"):
            for engine in self.all:
                if any(m["id"] == name for m in engine.models()):
                    return engine, name
        return None, model

    def loaded(self):
        return next((slot for slot in (e.loaded() for e in self.all) if slot), None)

    def is_ready(self, engine, model):
        return engine.loaded() == engine.slot(model)

    def make_ready(self, engine, model):
        """Free the GPU and load this model. Nothing to do if it's already there."""
        if self.is_ready(engine, model):
            return
        for other in self.all:
            if other is not engine:
                other.free()
        engine.load(model)
