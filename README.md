<div align="center">
     <img src="controlis.png" width="100px">
     <br>
     <h1>Controlis</h1>
     <span>Let a agent control your runtime.</span>
     <br><br>
</div>

**• Keep in mind that Controlis is Work In Progress**

A desktop app (Flask inside a pywebview window) that connects to a Jupyter runtime such as
[alyxruntime](https://alyxruntime.github.io/) and lets an AI agent drive it: it writes cells, runs
them on the remote kernel, reads the output and iterates.

## Installation
    git clone https://github.com/alyxruntime/Controlis.git
    cd Controlis
    pip install -r requirements.txt
    python controlis.py            # native window
    python controlis.py --browser  # or use your browser (no pywebview needed)

## Connect a runtime

On the GPU machine: `alyxruntime stream --allowed_ip <your public IP>` (or `all`).
In Controlis, open Settings and paste the printed URL (the whole `alyxruntime connect '...'` line also works).
Any Jupyter server with a token works.

## Agent providers

| Provider | Endpoint | Notes |
|---|---|---|
| NVIDIA Build API | https://integrate.api.nvidia.com/v1 | API key from build.nvidia.com. "Load model list" fills the model box. |
| Ollama | http://localhost:11434/v1 | Use a model with tool support, or it falls back to code blocks. |
| tensorload | local, pure NumPy | `pip install "tensorload[all]"`. CPU only, best for models under ~3B. Uses code blocks. |

Agent tools: run_python (adds a cell and runs it), list_files, read_file, read_notebook, restart_kernel.
Default mode asks for your approval before any code runs; you can edit the cell first. Switch to
"automatically" only on a runtime you're happy to let it use freely.

## Security

A runtime is remote code execution by design, and so is this app. Controlis listens on 127.0.0.1 only,
requires a per-launch secret on every API call, and rejects foreign Host headers. Keys and the runtime
token are saved in `~/.controlis/config.json` (mode 600); the notebook autosaves to `~/.controlis/notebook.json`.

## Layout

    controlis.py   Jupyter client, LLM providers, agent loop, Flask routes, launcher
    ui/index.html  notebook, agent chat and settings (single file, no CDN)
