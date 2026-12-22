"""The stile command."""
import argparse, sys

from . import __version__, config, people


def serve(args):
    from .door import make_server
    settings = config.load()
    if not settings["engines"]:
        sys.exit("stile: no engines yet. Add one with: stile engine NAME URL --start COMMAND --stop COMMAND")
    server = make_server(settings)
    print(f"stile is running on http://{settings['host']}:{server.server_port}", flush=True)
    if not settings["people"]:
        print("nobody can use it yet. Add yourself with: stile add NAME --owner", flush=True)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


def add(args):
    key = people.add(args.name, args.owner, args.model)
    print(f"{args.name}'s key (shown only once):\n{key}")


def remove(args):
    people.remove(args.name)
    print(f"removed {args.name}, their key no longer works")


def show(args):
    settings = config.load()
    for name, p in settings["people"].items():
        print(f"{name}{'  owner' if p.get('owner') else ''}{'  only ' + ', '.join(p['models']) if p.get('models') else ''}")
    for name, e in settings["engines"].items():
        print(f"engine {name}  {e['url']}")
    print(f"settings are in {config.path()}")


def engine(args):
    settings = config.load()
    if args.remove:
        if not settings["engines"].pop(args.name, None):
            sys.exit(f"stile: no engine called {args.name}")
    else:
        if not args.url:
            sys.exit("stile: give the engine's address, such as http://127.0.0.1:8080")
        if args.kind == "ollama" and (args.start or args.stop):
            sys.exit("stile: Ollama loads and unloads models itself, so it needs no commands")
        settings["engines"][args.name] = {k: v for k, v in (
            ("kind", args.kind), ("ctx", args.ctx if args.kind == "ollama" else None), ("url", args.url), ("start", args.start), ("stop", args.stop),
            ("api_key", args.api_key)) if v}
    config.save(settings)
    print("saved. Restart stile to use it")


def main(argv=None):
    p = argparse.ArgumentParser(prog="stile", description="Share one GPU between several people, one request at a time.")
    p.add_argument("--version", action="version", version=f"stile {__version__}")
    sub = p.add_subparsers(required=True, metavar="COMMAND")
    sub.add_parser("serve", help="run it").set_defaults(run=serve)
    s = sub.add_parser("add", help="add a person, or give them a new key")
    s.add_argument("name")
    s.add_argument("--owner", action="store_true", help="can see who is in line")
    s.add_argument("--model", action="append", default=[], help="only allow this model (repeat for more)")
    s.set_defaults(run=add)
    s = sub.add_parser("remove", help="remove a person")
    s.add_argument("name")
    s.set_defaults(run=remove)
    s = sub.add_parser("engine", help="add, change or remove a model server")
    s.add_argument("name")
    s.add_argument("url", nargs="?")
    s.add_argument("--kind", choices=("command", "ollama"), default="command",
                   help="ollama for Ollama, command for anything with start and stop commands")
    s.add_argument("--ctx", type=int, default=8192, help="context length for Ollama models (default 8192)")
    s.add_argument("--start", help="command that starts it")
    s.add_argument("--stop", help="command that stops it")
    s.add_argument("--api-key")
    s.add_argument("--remove", action="store_true")
    s.set_defaults(run=engine)
    sub.add_parser("show", help="list people and engines").set_defaults(run=show)
    args = p.parse_args(argv)
    try:
        args.run(args)
    except (ValueError, OSError) as e:
        sys.exit(f"stile: {e}")


if __name__ == "__main__":
    main()
