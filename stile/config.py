"""Settings on disk: ~/.config/stile/config.json (only its owner can read it)."""
import json, os

DEFAULTS = {"host": "127.0.0.1", "port": 9000, "patience": 45, "hold": 10, "engines": {}, "people": {}}


def path():
    return os.path.join(os.getenv("XDG_CONFIG_HOME") or os.path.expanduser("~/.config"), "stile", "config.json")


def seen_path():
    """Models each engine served last time, so they can be listed while it's off."""
    return os.path.join(os.getenv("XDG_CACHE_HOME") or os.path.expanduser("~/.cache"), "stile", "models.json")


def read(file, default):
    try:
        with open(file) as f:
            return json.load(f)
    except FileNotFoundError:
        return default


def write(file, data):
    os.makedirs(os.path.dirname(file), exist_ok=True)
    tmp = file + ".tmp"
    with os.fdopen(os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "w") as f:
        json.dump(data, f, indent=1)
    os.replace(tmp, file)


def load():
    return {**DEFAULTS, **read(path(), {})}


def save(data):
    write(path(), data)
