# HERMETIC — installing from the archive

You have the archive. This is what it is, and how to get it running.

## What is in here

| | |
|---|---|
| `bin/` | the two binaries, built for this Mac: `hermetic` (the terminal) and `hermetic-shim` (the interceptor). |
| `crates/`, `engine/`, `profiles/`, `scripts/` | the source. |
| `docs/` | the design and audit notes. `docs/AUDIT.md` is the one to read first. |
| `site/` | the website, if you want to read it offline. |
| `install.sh` | the installer. |

The whole thing is AGPL-3.0-or-later and it is public on GitHub:
<https://github.com/TheSolAI/hermetic>. What you paid for is the built
binaries, an install that puts them where you want them, and an email address
when it breaks.

## What you need

- **macOS 13 or newer.**
- **Python 3.13** — or [`uv`](https://docs.astral.sh/uv/), which the installer
  prefers and will fetch for you.
- **`llama-server`** on the `PATH` — this is [llama.cpp](https://github.com/ggml-org/llama.cpp)'s
  server. HERMETIC uses it to serve a model with the adapter bound in. Build it
  with `llama.cpp`'s own instructions, or install it with
  `brew install llama.cpp`.
- **`ollama`** is optional, but it is where most models come from. Install it
  from <https://ollama.com>.
- **`HF_TOKEN`** is optional, and unlocks the gated model families.

You do **not** need Rust. The binaries are already built.

## Installing

```bash
tar xzf HERMETIC-1.0.0-macos-arm64.tar.gz
cd HERMETIC-1.0.0-macos-arm64
./install.sh
```

`install.sh` checks what it has, builds the engine's virtualenv (the vendored
Heretic, with its scorers and its modifiers), copies the binaries into place
and installs `~/Applications/HERMETIC.app` with a shortcut on your Desktop.

The virtualenv is the slow part — it pulls PyTorch, and it is about 1.6 GB.
It is not in the archive because that does not fit in a download.

After it finishes, double-click `HERMETIC.command` on your Desktop, or open
`~/Applications/HERMETIC.app`.

## The first model

Type a model name at the prompt, or click one in the panel:

```
ollama run qwen2.5:0.5b
```

The first time you load a shape, HERMETIC finds the original weights, runs
Heretic over them and keeps the adapter. That is hours, for a big model, and
it happens in the background — the model is ready to talk to at once while the
build runs. The second time that shape is loaded the adapter is already
there and the model is up in seconds.

If the build is not finished yet, HERMETIC says so and serves the model
without the adapter, marked `as it is` rather than `hereticed`. It never
pretends.

## If something goes wrong

- `/why` in a model session says what that model is and how it is being
  served: its shape, the adapter bound to it, the runtime, the plan, and what
  the probe found.
- `/help` lists the commands.
- `docs/AUDIT.md` says what works, what did not, and what was changed.
- The installer is honest about what it could not do — read what it printed.

If none of that answers it, write to **amrree@icloud.com**.

## Licence

AGPL-3.0-or-later, because the engine is: [p-e-w/heretic](https://github.com/p-e-w/heretic)
is vendored under `engine/heretic/` and run unmodified. If you want to link
this into something under a different licence, call the terminal as a separate
process — which is how it is designed to run anyway.

The upstream projects stay theirs: llama.cpp for serving, Hugging Face for the
weights, Ollama for the store, and Heretic for the engine.
