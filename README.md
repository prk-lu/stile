# stile

> **stile** *(noun)*: a step over a fence that lets one person across at a time.

Share one GPU between several people running local LLMs. One request at a time, and no double dipping.

Apps send their requests to stile instead of straight to the model. stile runs them one at a time, in fair turns, and swaps models when it needs to.

```
                      ┌─ The PC with the GPU ───────────────────────┐
Alex's phone   ───┐   │                                             │
                  │   │   ┌─ stile ──────┐      ┌─ GPU ─────────┐   │
Sam's laptop   ───┼───┼──►│ 1. Alex      │ ───► │ one model,    │   │
                  │   │   │ 2. Sam       │      │ one answer    │   │
Jo's tablet    ───┘   │   │ 3. Jo        │      │ at a time     │   │
                      │   └──────────────┘      └───────────────┘   │
                      └─────────────────────────────────────────────┘
```

The model runs in Ollama, or in any server with an OpenAI-style API, such as Strata.

## What it does

- **Fair turns.** Whoever was served longest ago goes next, so ten messages from one person can't block everyone else.
- **Shows the wait.** Apps can show "2 ahead of you, about 20 seconds".
- **Swaps models.** It frees the GPU, then loads the next model. Requests for the loaded model can go first for a while, to avoid constant swapping.
- **A key per person.** You can limit someone to certain models.
- **Works with existing apps.** Anything that takes an OpenAI-style address and key can use it.
- **Private.** It never saves prompts or answers. Other people only see how many are ahead of them.

## Install

Needs Python 3.10 or newer, and nothing else.

```
git clone https://github.com/prk-lu/stile
pip install -e ./stile
```

## Set up

Add your model servers. Ollama needs only its address:

```
stile engine ollama http://127.0.0.1:11434 --kind ollama --ctx 8192
```

For any other OpenAI-style server, say how to start and stop it:

```
stile engine llama http://127.0.0.1:8080 --start "START COMMAND" --stop "STOP COMMAND"
```

Then add people and run it:

```
stile add alex --owner
stile add sam --model gemma3:12b
stile serve
```

`stile add` prints that person's key once. In their app, set the address to `http://127.0.0.1:9000/v1` and paste in the key.

**Send everything through stile.** An app that talks straight to Ollama skips the line and can push out someone else's model.

## Commands

| Command | What it does |
|---|---|
| `stile serve` | Run it |
| `stile add NAME` | Add a person, or give them a new key |
| `stile remove NAME` | Remove a person |
| `stile engine NAME URL` | Add or change a model server |
| `stile engine NAME --remove` | Remove a model server |
| `stile show` | List people and model servers |

## Settings

These are in `~/.config/stile/config.json`. Restart stile after changing them.

| Setting | Default | Meaning |
|---|---|---|
| `host`, `port` | `127.0.0.1`, `9000` | Where it listens |
| `patience` | `45` | Seconds a model swap can be put off |
| `hold` | `10` | Seconds a turn is kept while a question waits on a tool, such as a web search |

stile has no encryption of its own. To reach it from other devices, put it behind something like Tailscale rather than opening the port.

## Showing the wait in your app

While someone waits, the reply stream carries comment lines, which other apps ignore:

```
: stile {"state": "waiting", "ahead": 2, "seconds": 20}
: stile {"state": "loading", "ahead": 0, "model": "gemma3:12b"}
```

[ask](https://github.com/prk-lu/ask), a terminal and web chat app, already shows these.

## Tests

```
python -m unittest discover tests
```

They use fake model servers, so you don't need a GPU.
