#!/usr/bin/env python3
"""Controlis - let an AI agent drive a remote Jupyter runtime (e.g. alyxruntime).

Backend: Flask. Window: pywebview. Agent providers: NVIDIA Build API,
Ollama (OpenAI-compatible endpoint) and tensorload (local NumPy engine).
"""
from __future__ import annotations

import argparse
import copy
import hmac
import json
import logging
import os
import re
import secrets
import socket
import ssl
import sys
import threading
import time
import uuid
import webbrowser
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import parse_qs, quote, urlparse, urlunparse

import requests
import websocket  # websocket-client
from flask import Flask, Response, abort, jsonify, request

APP_DIR = Path(__file__).resolve().parent
CONF_DIR = Path(os.environ.get("CONTROLIS_HOME", Path.home() / ".controlis"))
CONF_FILE = CONF_DIR / "config.json"
NB_FILE = CONF_DIR / "notebook.json"
TOKEN = secrets.token_urlsafe(24)  # per-launch secret: the UI is remote code execution

# --------------------------------------------------------------------------- config

DEFAULTS = {
    "runtime_url": "",
    "runtime_token": "",
    "kernel_id": "",
    "verify_tls": True,
    "agent": {
        "provider": "nvidia",
        "approval": "ask",  # ask | auto
        "tool_mode": "auto",  # auto | native | text
        "max_steps": 12,
        "temperature": 0.2,
        "nvidia": {
            "base_url": "https://integrate.api.nvidia.com/v1",
            "api_key": "",
            "model": "nvidia/nemotron-3-ultra-550b-a55b",
        },
        "ollama": {
            "base_url": "http://localhost:11434/v1",
            "api_key": "",
            "model": "qwen2.5-coder:7b",
        },
        "tensorload": {
            "model": "Qwen/Qwen2.5-0.5B-Instruct",
            "quant": "",
            "dtype": "",
            "max_new_tokens": 512,
        },
    },
}


def deep_merge(base: dict, new: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (new or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        elif k == "api_key" and not v:
            continue  # an empty key box means "keep the saved key"
        else:
            out[k] = v
    return out


def load_config() -> dict:
    try:
        data = json.loads(CONF_FILE.read_text())
    except Exception:
        data = {}
    return deep_merge(DEFAULTS, data)


def save_config(cfg: dict) -> None:
    CONF_DIR.mkdir(parents=True, exist_ok=True)
    CONF_FILE.write_text(json.dumps(cfg, indent=2))
    try:
        os.chmod(CONF_FILE, 0o600)
    except OSError:
        pass


def public_config(cfg: dict) -> dict:
    out = copy.deepcopy(cfg)
    for p in out["agent"].values():
        if isinstance(p, dict) and "api_key" in p:
            p["api_key_set"] = bool(p["api_key"])
            p["api_key"] = ""
    return out


# --------------------------------------------------------------------------- Jupyter runtime

ANSI = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")
KEEP_MIME = ("image/png", "image/jpeg", "text/html", "text/plain")

INFO_CODE = r'''
import platform, os, json, shutil, subprocess
d = {"python": platform.python_version(), "os": platform.system(), "cpus": os.cpu_count(), "cwd": os.getcwd()}
try:
    import psutil; d["ram_gb"] = round(psutil.virtual_memory().total / 2**30, 1)
except Exception: pass
try:
    if shutil.which("nvidia-smi"):
        d["gpu"] = subprocess.run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"],
                                  capture_output=True, text=True, timeout=10).stdout.strip().replace("\n", "; ")
except Exception: pass
print(json.dumps(d))
'''


class JupyterError(Exception):
    def __init__(self, msg: str, status: int = 0):
        super().__init__(msg)
        self.status = status


def parse_runtime_url(text: str) -> tuple[str, str]:
    """Accepts a bare URL, a URL with ?token=, or a whole `alyxruntime connect '...'` line."""
    m = re.search(r"https?://[^\s'\"<>]+", text or "")
    if not m:
        raise JupyterError("Paste a runtime URL such as https://example.trycloudflare.com/?token=...")
    u = urlparse(m.group(0))
    token = parse_qs(u.query).get("token", [""])[0]
    path = re.sub(r"/(lab|tree|notebooks|api)(/.*)?$", "", u.path).rstrip("/")
    return urlunparse((u.scheme, u.netloc, path, "", "", "")), token


class Runtime:
    """Minimal Jupyter Server client: REST for kernels/files, websocket for execution."""

    def __init__(self):
        self.base = ""
        self.token = ""
        self.kernel_id = ""
        self.info: dict = {}
        self.verify = True
        self.sid = uuid.uuid4().hex
        self.http = requests.Session()
        self.exec_lock = threading.Lock()

    @property
    def connected(self) -> bool:
        return bool(self.base and self.kernel_id)

    def disconnect(self):
        self.base = self.kernel_id = self.token = ""
        self.info = {}

    def _req(self, method: str, path: str, **kw):
        kw.setdefault("timeout", 20)
        try:
            r = self.http.request(method, self.base + path, **kw)
        except requests.RequestException as e:
            raise JupyterError(f"Can't reach the runtime ({e.__class__.__name__}). Is it still running?")
        if r.status_code in (401, 403):
            raise JupyterError(
                f"The runtime refused access (HTTP {r.status_code}). Check the token and, for alyxruntime, "
                "that your public IP is in the host's --allowed_ip list.", r.status_code)
        if r.status_code >= 400:
            raise JupyterError(f"Runtime returned HTTP {r.status_code}: {r.text[:200]}", r.status_code)
        return r

    def connect(self, url: str, token: str = "", prefer_kernel: str = "", verify: bool = True):
        base, tok = parse_runtime_url(url)
        self.base, self.token, self.verify = base, token or tok, verify
        self.http.verify = verify
        self.http.headers.pop("Authorization", None)
        if self.token:
            self.http.headers["Authorization"] = f"token {self.token}"
        self._req("GET", "/api/kernelspecs")  # cheap auth + reachability check
        self.kernel_id = ""
        self.ensure_kernel(prefer_kernel)
        self.info = self.probe()

    def ensure_kernel(self, prefer: str = ""):
        ids = {k["id"] for k in self._req("GET", "/api/kernels").json()}
        if prefer in ids:
            self.kernel_id = prefer
        elif self.kernel_id not in ids:
            self.kernel_id = self._req("POST", "/api/kernels", json={}).json()["id"]

    def _ws(self):
        scheme = "wss" if self.base.startswith("https") else "ws"
        rest = self.base.split("://", 1)[1]
        url = f"{scheme}://{rest}/api/kernels/{self.kernel_id}/channels?session_id={self.sid}"
        if self.token:
            url += "&token=" + quote(self.token)
        u = urlparse(self.base)
        kw = {"sslopt": {"cert_reqs": ssl.CERT_NONE, "check_hostname": False}} if not self.verify else {}
        try:
            return websocket.create_connection(
                url, timeout=2, origin=f"{u.scheme}://{u.netloc}",
                header=[f"Authorization: token {self.token}"] if self.token else [], **kw)
        except Exception as e:
            raise JupyterError(f"Couldn't open the kernel channel: {e}")

    def execute(self, code: str):
        """Generator of output dicts: stream / display / error. Serialised by a lock."""
        with self.exec_lock:
            self.ensure_kernel()
            ws = self._ws()
            msg_id = uuid.uuid4().hex
            ws.send(json.dumps({
                "header": {"msg_id": msg_id, "username": "controlis", "session": self.sid,
                           "msg_type": "execute_request", "version": "5.3",
                           "date": datetime.now(timezone.utc).isoformat()},
                "parent_header": {}, "metadata": {}, "channel": "shell", "buffers": [],
                "content": {"code": code, "silent": False, "store_history": True,
                            "user_expressions": {}, "allow_stdin": False, "stop_on_error": True},
            }))
            idle_polls = 0
            try:
                while True:
                    try:
                        msg = json.loads(ws.recv())
                    except websocket.WebSocketTimeoutException:
                        idle_polls += 1
                        if idle_polls % 5 == 0:
                            self._req("GET", f"/api/kernels/{self.kernel_id}")  # raises if the kernel died
                        continue
                    except websocket.WebSocketConnectionClosedException:
                        raise JupyterError("The kernel connection closed unexpectedly.")
                    if msg.get("parent_header", {}).get("msg_id") != msg_id:
                        continue
                    t, c = msg.get("msg_type"), msg.get("content", {})
                    if t == "stream":
                        yield {"kind": "stream", "name": c.get("name", "stdout"), "text": c.get("text", "")}
                    elif t in ("execute_result", "display_data"):
                        data = {k: (v if isinstance(v, str) else "".join(v))
                                for k, v in c.get("data", {}).items() if k in KEEP_MIME}
                        if data:
                            yield {"kind": "display", "data": data}
                    elif t == "error":
                        yield {"kind": "error", "ename": c.get("ename", "Error"), "evalue": c.get("evalue", ""),
                               "traceback": ANSI.sub("", "\n".join(c.get("traceback", [])))}
                    elif t == "status" and c.get("execution_state") == "idle":
                        return
            finally:
                try:
                    ws.close()
                except Exception:
                    pass

    def collect(self, code: str) -> list[dict]:
        return list(self.execute(code))

    def probe(self) -> dict:
        try:
            text = "".join(o["text"] for o in self.collect(INFO_CODE) if o["kind"] == "stream")
            return json.loads(text.strip().splitlines()[-1])
        except Exception:
            return {}

    def interrupt(self):
        if self.connected:
            self._req("POST", f"/api/kernels/{self.kernel_id}/interrupt")

    def restart(self):
        self._req("POST", f"/api/kernels/{self.kernel_id}/restart")

    def list_dir(self, path: str = "") -> str:
        r = self._req("GET", "/api/contents/" + quote(path.strip("/")), params={"content": 1}).json()
        if r["type"] != "directory":
            return r["name"]
        rows = [f'{i["name"]}{"/" if i["type"] == "directory" else ""}' for i in r["content"]]
        return "\n".join(sorted(rows)) or "(empty directory)"

    def read_file(self, path: str, limit: int = 20000) -> str:
        r = self._req("GET", "/api/contents/" + quote(path.strip("/")),
                      params={"content": 1, "type": "file", "format": "text"}).json()
        if r.get("format") != "text" or not isinstance(r.get("content"), str):
            return "(binary file)"
        text = r["content"]
        return text if len(text) <= limit else text[:limit] + f"\n...[truncated, {len(text)} chars total]"


RT = Runtime()

# --------------------------------------------------------------------------- notebook state

NOTEBOOK: dict = {"cells": []}
try:
    NOTEBOOK = json.loads(NB_FILE.read_text())
except Exception:
    pass


def build_ipynb(cells: list[dict]) -> dict:
    out_cells = []
    for c in cells:
        if c.get("type") == "text":
            out_cells.append({"cell_type": "markdown", "metadata": {}, "source": c.get("code", "")})
            continue
        outs = []
        for o in c.get("outs", []):
            if o["kind"] == "stream":
                outs.append({"output_type": "stream", "name": o["name"], "text": o["text"]})
            elif o["kind"] == "display":
                outs.append({"output_type": "display_data", "metadata": {},
                             "data": {"text/plain": o["data"].get("text/plain", "")}})
            elif o["kind"] == "error":
                outs.append({"output_type": "error", "ename": o["ename"], "evalue": o["evalue"],
                             "traceback": [o.get("traceback", "")]})
        out_cells.append({"cell_type": "code", "metadata": {}, "execution_count": None,
                          "source": c.get("code", ""), "outputs": outs})
    return {"cells": out_cells, "nbformat": 4, "nbformat_minor": 4,
            "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3", "language": "python"},
                         "language_info": {"name": "python"}}}


# --------------------------------------------------------------------------- LLM providers


class LLMError(Exception):
    def __init__(self, msg: str, status: int = 0):
        super().__init__(msg)
        self.status = status


def auth_headers(p: dict) -> dict:
    return {"Authorization": "Bearer " + p["api_key"]} if p.get("api_key") else {}


def openai_stream(p: dict, messages: list, tools, temperature: float):
    """Yields ("text", delta) and finally ("tools", [calls]) for any OpenAI-compatible endpoint."""
    body = {"model": p["model"], "messages": messages, "stream": True, "temperature": temperature}
    if tools:
        body["tools"] = tools
    try:
        r = requests.post(p["base_url"].rstrip("/") + "/chat/completions", json=body, stream=True,
                          headers={"Accept": "text/event-stream", **auth_headers(p)}, timeout=(15, 300))
    except requests.RequestException as e:
        raise LLMError(f"Can't reach {p['base_url']}: {e.__class__.__name__}")
    if r.status_code != 200:
        hint = " Check the API key in Settings." if r.status_code in (401, 403) else ""
        raise LLMError(f"Model endpoint returned HTTP {r.status_code}: {r.text[:300]}{hint}", r.status_code)
    calls: dict[int, dict] = {}
    r.encoding = "utf-8"
    for line in r.iter_lines(decode_unicode=True):
        if not line or not line.startswith("data:"):
            continue
        data = line[5:].strip()
        if data == "[DONE]":
            break
        try:
            chunk = json.loads(data)
        except ValueError:
            continue
        for choice in chunk.get("choices") or []:
            d = choice.get("delta") or {}
            if d.get("content"):
                yield ("text", d["content"])
            for tc in d.get("tool_calls") or []:
                slot = calls.setdefault(tc.get("index", 0), {"id": "", "name": "", "arguments": ""})
                slot["id"] = tc.get("id") or slot["id"]
                f = tc.get("function") or {}
                if f.get("name") and not slot["name"]:
                    slot["name"] = f["name"]
                args = f.get("arguments")
                if args:
                    slot["arguments"] += args if isinstance(args, str) else json.dumps(args)
    out = []
    for i in sorted(calls):
        c = calls[i]
        if c["name"]:
            out.append({"id": c["id"] or "call_" + uuid.uuid4().hex[:8], **{k: c[k] for k in ("name", "arguments")}})
    yield ("tools", out)


_TL: dict = {"key": None, "lm": None}
_TL_LOCK = threading.Lock()


def tensorload_chat(p: dict, messages: list, temperature: float) -> str:
    try:
        import tensorload as tl
    except ImportError:
        raise LLMError('tensorload is not installed. Run: pip install "tensorload[all]"')
    with _TL_LOCK:
        key = (p["model"], p.get("quant", ""), p.get("dtype", ""))
        if _TL["key"] != key:
            kw = {k: p[k] for k in ("quant", "dtype") if p.get(k)}
            try:
                _TL["lm"] = tl.from_pretrained(p["model"], **kw)
            except Exception as e:
                raise LLMError(f"tensorload couldn't load {p['model']}: {e}")
            _TL["key"] = key
        try:
            res = _TL["lm"].chat(messages, temperature=temperature,
                                 max_new_tokens=int(p.get("max_new_tokens") or 512))
        except Exception as e:
            raise LLMError(f"tensorload failed while generating: {e}")
    return res if isinstance(res, str) else str(res)


# --------------------------------------------------------------------------- agent

TOOLS = [
    {"type": "function", "function": {
        "name": "run_python",
        "description": "Add a code cell to the notebook and run it in the persistent kernel on the remote runtime. "
                       "Returns stdout, results and errors. Variables persist between calls. Shell commands work with '!'.",
        "parameters": {"type": "object", "properties": {"code": {"type": "string", "description": "Python code"}},
                       "required": ["code"]}}},
    {"type": "function", "function": {
        "name": "list_files",
        "description": "List a directory on the runtime (path relative to the Jupyter root dir; empty for root).",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}}},
    {"type": "function", "function": {
        "name": "read_file",
        "description": "Read a text file on the runtime (path relative to the Jupyter root dir).",
        "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}},
    {"type": "function", "function": {
        "name": "read_notebook",
        "description": "Return the cells (code and truncated outputs) currently in the user's notebook.",
        "parameters": {"type": "object", "properties": {}}}},
    {"type": "function", "function": {
        "name": "restart_kernel",
        "description": "Restart the kernel. All variables are lost.",
        "parameters": {"type": "object", "properties": {}}}},
]
NEEDS_APPROVAL = {"run_python", "restart_kernel"}
FENCE = re.compile(r"```(?:python|py|ipython)?[ \t]*\n(.*?)```", re.S)


def summarize(outs: list[dict], limit: int = 6000) -> str:
    parts: list[list[str]] = []
    for o in outs:
        k = o["kind"]
        if k == "stream":
            if parts and parts[-1][0] == o["name"]:
                parts[-1][1] += o["text"]
            else:
                parts.append([o["name"], o["text"]])
        elif k == "display":
            d = o["data"]
            if "text/plain" in d:
                parts.append(["result", d["text/plain"]])
            elif "text/html" in d:
                parts.append(["html", "[HTML output shown to the user]"])
            if "image/png" in d or "image/jpeg" in d:
                parts.append(["image", "[image shown to the user]"])
        elif k == "error":
            parts.append(["error", f'{o["ename"]}: {o["evalue"]}\n{o.get("traceback", "")[-1500:]}'])
    text = "\n".join(f"[{n}] {t.rstrip()}" for n, t in parts) or "(no output)"
    if len(text) > limit:
        text = text[: limit // 2] + "\n...[truncated]...\n" + text[-limit // 2:]
    return text


def run_cell(code: str, cid: str):
    ok = True
    yield {"type": "cell_start", "cell": cid}
    try:
        for o in RT.execute(code):
            ok = ok and o["kind"] != "error"
            yield {"type": "out", "cell": cid, "out": o}
    except JupyterError as e:
        ok = False
        yield {"type": "out", "cell": cid,
               "out": {"kind": "error", "ename": "RuntimeError", "evalue": str(e), "traceback": ""}}
    yield {"type": "cell_end", "cell": cid, "ok": ok}


class Agent:
    def __init__(self):
        self.messages: list[dict] = []
        self.lock = threading.Lock()
        self.stop = False
        self.force_text = False
        self.pending: dict[str, dict] = {}

    # -- prompt
    def system(self, text_mode: bool) -> str:
        info = ", ".join(f"{k}={v}" for k, v in RT.info.items()) or "unknown"
        code_cells = [c for c in NOTEBOOK.get("cells", []) if c.get("type") == "code" and c.get("code", "").strip()]
        recent = "\n\n".join(f"# cell {i + 1}\n{c['code'][:600]}" for i, c in enumerate(code_cells[-5:], len(code_cells) - 4 if len(code_cells) > 5 else 1))
        s = (
            "You are the agent inside Controlis, an app that lets a person drive a remote Jupyter runtime "
            "(one persistent Python kernel, possibly with a GPU). You act for them by running Python there.\n\n"
            "How to work:\n"
            "- Take small steps: run a cell, read its output, then decide what to do next. Variables persist.\n"
            "- Keep cells short and print what you need to see. Shell commands work with '!' (for example !pip install x).\n"
            "- Check the environment (GPU, installed packages) instead of assuming it.\n"
            "- If a cell fails, read the traceback, fix the cause and retry. Never repeat the same failing code.\n"
            "- Do nothing destructive (deleting files, killing processes, overwriting data) unless the user asked for it.\n"
            "- When the task is done, reply with a short plain summary and no further code.\n\n"
            f"Runtime: {info}\n"
        )
        if text_mode:
            s += ("\nYou cannot call tools. To run code, put exactly ONE fenced ```python block in your reply "
                  "(a short explanation before it is fine). It will be run on the runtime and you will receive "
                  "the output. Write no code block when you are finished.\n")
        if recent:
            s += f"\nRecent notebook cells:\n{recent}\n"
        return s

    def trim(self):
        if len(self.messages) > 60:
            for i in range(len(self.messages) - 40, len(self.messages)):
                if self.messages[i]["role"] == "user":
                    self.messages = self.messages[i:]
                    return

    def flatten(self):
        self.messages = [{"role": m["role"], "content": m.get("content") or "(ran code)"}
                         for m in self.messages if m["role"] != "tool"]

    # -- approval
    def wait_approval(self, call_id: str):
        p = {"event": threading.Event(), "ok": False, "code": None}
        self.pending[call_id] = p
        yield {"type": "approval", "id": call_id}
        n = 0
        while not p["event"].wait(0.5):
            n += 1
            if self.stop:
                break
            if n % 10 == 0:
                yield {"type": "ping"}
        self.pending.pop(call_id, None)
        return p["ok"] and not self.stop, p["code"]

    def halt(self):
        self.stop = True
        for p in list(self.pending.values()):
            p["event"].set()
        try:
            RT.interrupt()
        except JupyterError:
            pass

    # -- tools
    def exec_tool(self, call: dict, auto: bool):
        name, cid = call["name"], call["id"]
        try:
            args = json.loads(call["arguments"] or "{}")
            if not isinstance(args, dict):
                raise ValueError
        except ValueError:
            yield {"type": "tool", "id": cid, "name": name, "args": {}}
            return "Error: tool arguments were not valid JSON."
        yield {"type": "tool", "id": cid, "name": name, "args": args}
        if name not in {t["function"]["name"] for t in TOOLS}:
            return f"Error: unknown tool '{name}'."
        if name != "read_notebook" and not RT.connected:
            return "Error: no runtime is connected. Ask the user to connect one in Settings."
        try:
            if name == "run_python":
                code = str(args.get("code", ""))
                cell = uuid.uuid4().hex[:8]
                yield {"type": "cell", "cell": cell, "call": cid, "code": code, "pending": not auto}
                if not auto:
                    ok, edited = yield from self.wait_approval(cid)
                    if not ok:
                        yield {"type": "cell_end", "cell": cell, "ok": False, "rejected": True}
                        return "The user rejected this cell. Do not run it; ask what they want instead."
                    code = edited if edited is not None else code
                outs: list[dict] = []
                for ev in run_cell(code, cell):
                    yield ev
                    if ev["type"] == "out":
                        outs.append(ev["out"])
                return summarize(outs)
            if name == "restart_kernel":
                if not auto:
                    ok, _ = yield from self.wait_approval(cid)
                    if not ok:
                        return "The user declined the restart."
                RT.restart()
                return "Kernel restarted. All variables are gone."
            if name == "list_files":
                return RT.list_dir(str(args.get("path", "")))
            if name == "read_file":
                return RT.read_file(str(args.get("path", "")))
            if name == "read_notebook":
                rows = []
                for i, c in enumerate(NOTEBOOK.get("cells", []), 1):
                    rows.append(f"--- cell {i} ({c.get('type')}) ---\n{c.get('code', '')}\n"
                                + (f"=> {summarize(c.get('outs', []), 1200)}" if c.get("outs") else ""))
                return "\n".join(rows) or "(notebook is empty)"
        except JupyterError as e:
            return f"Error: {e}"
        return "Error: unsupported tool."

    # -- one user turn
    def turn(self, user_text: str):
        cfg = load_config()["agent"]
        prov, p = cfg["provider"], cfg[cfg["provider"]]
        self.stop = False
        self.messages.append({"role": "user", "content": user_text})
        for _ in range(int(cfg.get("max_steps") or 12)):
            if self.stop:
                yield {"type": "stopped"}
                return
            self.trim()
            text_mode = prov == "tensorload" or cfg.get("tool_mode") == "text" or self.force_text
            msgs = [{"role": "system", "content": self.system(text_mode)}] + self.messages
            content, calls = "", []
            yield {"type": "status", "text": "Waiting for the model..."}
            try:
                if prov == "tensorload":
                    yield {"type": "status", "text": "tensorload runs on CPU, so this can take a while..."}
                    content = tensorload_chat(p, msgs, float(cfg.get("temperature", 0.2)))
                    yield {"type": "delta", "text": content}
                else:
                    for kind, val in openai_stream(p, msgs, None if text_mode else TOOLS,
                                                   float(cfg.get("temperature", 0.2))):
                        if self.stop:
                            break
                        if kind == "text":
                            content += val
                            yield {"type": "delta", "text": val}
                        else:
                            calls = val
            except LLMError as e:
                if (not text_mode and cfg.get("tool_mode") == "auto" and e.status in (400, 422)
                        and "tool" in str(e).lower()):
                    self.force_text = True
                    self.flatten()
                    yield {"type": "status", "text": "This model rejected tool calls; switching to code-block mode."}
                    continue
                yield {"type": "error", "message": str(e)}
                return
            if self.stop:
                yield {"type": "stopped"}
                return
            if text_mode:
                m = FENCE.search(content)
                calls = [{"id": "call_" + uuid.uuid4().hex[:8], "name": "run_python",
                          "arguments": json.dumps({"code": m.group(1)})}] if m else []
                self.messages.append({"role": "assistant", "content": content})
            else:
                am: dict = {"role": "assistant", "content": content}
                if calls:
                    am["tool_calls"] = [{"id": c["id"], "type": "function",
                                         "function": {"name": c["name"], "arguments": c["arguments"] or "{}"}}
                                        for c in calls]
                self.messages.append(am)
            yield {"type": "assistant_end"}
            if not calls:
                yield {"type": "done"}
                return
            results = []
            for call in calls:
                res = yield from self.exec_tool(call, cfg.get("approval") == "auto")
                yield {"type": "tool_result", "id": call["id"], "text": res[:2500]}
                results.append((call["id"], res))
                if self.stop:
                    yield {"type": "stopped"}
                    return
            if text_mode:
                self.messages.append({"role": "user", "content":
                    "Cell output:\n```\n" + results[0][1] + "\n```\nContinue, or finish with a summary and no code block."})
            else:
                for cid, res in results:
                    self.messages.append({"role": "tool", "tool_call_id": cid, "content": res})
        yield {"type": "error", "message": "Stopped after reaching the step limit. Send a message to continue."}


AGENT = Agent()

# --------------------------------------------------------------------------- Flask

app = Flask(__name__)
logging.getLogger("werkzeug").setLevel(logging.ERROR)


def jerr(msg, code=400):
    return jsonify(error=str(msg)), code


def ndjson(gen):
    def body():
        try:
            for ev in gen:
                yield json.dumps(ev) + "\n"
        except Exception as e:  # never leave the UI hanging
            yield json.dumps({"type": "error", "message": f"{e.__class__.__name__}: {e}"}) + "\n"
    return Response(body(), mimetype="application/x-ndjson", headers={"X-Accel-Buffering": "no", "Cache-Control": "no-store"})


@app.before_request
def guard():
    if request.host.split(":")[0] not in ("127.0.0.1", "localhost"):
        abort(403)  # blocks DNS-rebinding
    if request.path.startswith("/api/") and not hmac.compare_digest(request.headers.get("X-Controlis-Token", ""), TOKEN):
        abort(403)


@app.get("/")
def index():
    html = (APP_DIR / "ui" / "index.html").read_text(encoding="utf-8").replace("__TOKEN__", TOKEN)
    return Response(html, mimetype="text/html", headers={"Cache-Control": "no-store"})


def status() -> dict:
    return {"connected": RT.connected, "base": RT.base, "kernel_id": RT.kernel_id, "info": RT.info}


@app.get("/api/status")
def r_status():
    return jsonify(status())


@app.get("/api/config")
def r_config_get():
    return jsonify(public_config(load_config()))


@app.post("/api/config")
def r_config_set():
    cfg = deep_merge(load_config(), request.get_json(silent=True) or {})
    save_config(cfg)
    return jsonify(public_config(cfg))


@app.post("/api/connect")
def r_connect():
    d = request.get_json(silent=True) or {}
    cfg = load_config()
    url = d.get("url") or cfg["runtime_url"]
    token = d.get("token", cfg["runtime_token"])
    try:
        RT.connect(url, token, cfg.get("kernel_id", ""), bool(d.get("verify_tls", cfg["verify_tls"])))
    except JupyterError as e:
        RT.disconnect()
        return jerr(e, 502)
    cfg.update(runtime_url=url, runtime_token=token, kernel_id=RT.kernel_id,
               verify_tls=bool(d.get("verify_tls", cfg["verify_tls"])))
    save_config(cfg)
    return jsonify(status())


@app.post("/api/disconnect")
def r_disconnect():
    RT.disconnect()
    return jsonify(status())


@app.post("/api/execute")
def r_execute():
    d = request.get_json(silent=True) or {}
    if not RT.connected:
        return jerr("Not connected to a runtime.", 409)
    return ndjson(run_cell(d.get("code", ""), d.get("cell", "cell")))


@app.post("/api/interrupt")
def r_interrupt():
    try:
        RT.interrupt()
    except JupyterError as e:
        return jerr(e, 502)
    return jsonify(ok=True)


@app.post("/api/restart")
def r_restart():
    try:
        RT.restart()
    except JupyterError as e:
        return jerr(e, 502)
    return jsonify(ok=True)


@app.get("/api/notebook")
def r_nb_get():
    return jsonify(NOTEBOOK)


@app.put("/api/notebook")
def r_nb_put():
    global NOTEBOOK
    NOTEBOOK = {"cells": (request.get_json(silent=True) or {}).get("cells", [])}
    try:
        CONF_DIR.mkdir(parents=True, exist_ok=True)
        NB_FILE.write_text(json.dumps(NOTEBOOK))
    except OSError:
        pass
    return jsonify(ok=True)


@app.post("/api/export")
def r_export():
    dl = Path.home() / "Downloads"
    dl = dl if dl.is_dir() else Path.home()
    path = dl / f"controlis-{datetime.now():%Y%m%d-%H%M%S}.ipynb"
    path.write_text(json.dumps(build_ipynb(NOTEBOOK.get("cells", [])), indent=1))
    return jsonify(path=str(path))


@app.post("/api/models")
def r_models():
    prov = (request.get_json(silent=True) or {}).get("provider", "")
    p = load_config()["agent"].get(prov)
    if not p or "base_url" not in p:
        return jsonify(models=[])
    try:
        r = requests.get(p["base_url"].rstrip("/") + "/models", headers=auth_headers(p), timeout=20)
        r.raise_for_status()
        return jsonify(models=sorted(m["id"] for m in r.json().get("data", [])))
    except Exception as e:
        return jerr(f"Couldn't list models: {e}", 502)


@app.post("/api/agent/send")
def r_agent_send():
    text = ((request.get_json(silent=True) or {}).get("text") or "").strip()
    if not text:
        return jerr("Empty message.")
    if AGENT.lock.locked():
        return jerr("The agent is already working. Stop it first.", 409)

    def gen():
        with AGENT.lock:
            yield from AGENT.turn(text)
    return ndjson(gen())


@app.post("/api/agent/approve")
def r_agent_approve():
    d = request.get_json(silent=True) or {}
    p = AGENT.pending.get(d.get("id", ""))
    if not p:
        return jerr("Nothing is waiting for approval.", 404)
    p["ok"], p["code"] = bool(d.get("approve")), d.get("code")
    p["event"].set()
    return jsonify(ok=True)


@app.post("/api/agent/stop")
def r_agent_stop():
    AGENT.halt()
    return jsonify(ok=True)


@app.post("/api/agent/reset")
def r_agent_reset():
    if AGENT.lock.locked():
        return jerr("The agent is working. Stop it first.", 409)
    AGENT.messages, AGENT.force_text = [], False
    return jsonify(ok=True)


# --------------------------------------------------------------------------- launcher


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def main():
    ap = argparse.ArgumentParser(prog="controlis", description="Let an AI agent drive a remote Jupyter runtime.")
    ap.add_argument("--port", type=int, default=0, help="local port (default: random free port)")
    ap.add_argument("--browser", action="store_true", help="open in your browser instead of a native window")
    args = ap.parse_args()
    port = args.port or free_port()
    threading.Thread(target=lambda: app.run("127.0.0.1", port, threaded=True, use_reloader=False), daemon=True).start()
    for _ in range(50):  # wait for Flask
        try:
            socket.create_connection(("127.0.0.1", port), timeout=0.2).close()
            break
        except OSError:
            time.sleep(0.1)
    url = f"http://127.0.0.1:{port}/"
    webview = None
    if not args.browser:
        try:
            import webview
        except ImportError:
            print("pywebview isn't installed (pip install pywebview); opening your browser instead.", file=sys.stderr)
    if webview is None:
        print(f"Controlis is running at {url}  (Ctrl+C to quit)")
        webbrowser.open(url)
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            return
    webview.create_window("Controlis", url, width=1360, height=860, min_size=(900, 600), background_color="#14181d")
    webview.start()


if __name__ == "__main__":
    main()
