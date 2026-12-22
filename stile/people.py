"""Turns a key into a person. Only a hash of each key is stored."""
import hashlib, hmac, os, re, secrets
from dataclasses import dataclass

from . import config


@dataclass(frozen=True)
class Person:
    name: str
    owner: bool = False
    models: tuple = ()  # the only models they may use; empty means any

    def may_use(self, model):
        return not self.models or model in self.models


def digest(key):
    return hashlib.sha256(key.encode()).hexdigest()


def add(name, owner=False, models=()):
    """Save a person and return their new key. Adding someone again replaces their key."""
    if not re.fullmatch(r"[\w-]+", name):
        raise ValueError("names can have letters, numbers, - and _")
    data, key = config.load(), "stile-" + secrets.token_urlsafe(24)
    data["people"][name] = {"key": digest(key), "owner": owner, "models": list(models)}
    config.save(data)
    return key


def remove(name):
    data = config.load()
    if name not in data["people"]:
        raise ValueError(f"there's nobody called {name}")
    del data["people"][name]
    config.save(data)


class People:
    """Rereads the config when it changes, so adding someone needs no restart."""

    def __init__(self):
        self.stamp, self.known = None, {}

    def who(self, key):
        try:
            stamp = os.stat(config.path()).st_mtime_ns
        except OSError:
            stamp = 0
        if stamp != self.stamp:
            self.stamp, self.known = stamp, config.load()["people"]
        found, mine = None, digest(key or "")
        for name, p in self.known.items():
            if hmac.compare_digest(p["key"], mine):
                found = Person(name, p.get("owner", False), tuple(p.get("models") or ()))
        return found
