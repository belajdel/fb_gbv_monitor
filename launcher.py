#!/usr/bin/env python3
"""Portable launcher / engine supervisor for the GBV Monitor bundle.

This is the entry point compiled into GBVMonitor.exe / GBVMonitor-linux. With one
double click (or ./GBVMonitor-linux) it

  1. makes the folder next to the executable the working directory
     (so `output/`, the SQLite case dataset and `logs/` are portable),
  2. points Playwright at the bundled Chromium (`ms-playwright/`),
  3. ensures a local GGUF model is available — downloads the Fanar-1-9B-Instruct
     GGUF on first run into `models/` (persistent data folder; SHA-256 verified),
     or uses `--model-path` / `GBV_MODEL_PATH` (e.g. a Colab-downloaded file),
  4. starts the bundled local model engine:
       * headless LM Studio (`lmstudio/llmster`) when bundled (Linux edition), or
       * bundled llama.cpp `runtime/*/llama-server` (Windows edition),
  5. serves the Streamlit app on a free localhost port and opens the browser,

or, in CLI/scheduler mode, runs monitor.py passthrough:

    GBVMonitor.exe monitor run-due --enrich --verify
    GBVMonitor.exe monitor watch --interval 900
    GBVMonitor.exe monitor add-watch https://www.facebook.com/... --label "X"

Environment knobs (all optional):
    GBV_BACKEND     force the engine backend ("vulkan", "cpu", ... as found in runtime/)
    GBV_CTX         context length for the chat model (default 8192)
    GBV_ARGS        extra llama-server args, e.g. "--no-webui -t 8"
    GBV_ENGINE_CMD  dev/test only: full command template to launch instead of
                    the bundled binary, e.g. 'python3 mock_llama_server.py --port {port}'
"""
from __future__ import annotations

import atexit
import hashlib
import multiprocessing
import os
import re
import shlex
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional

DEFAULT_CTX = 8192
CHAT_PORT_FROM = 7641
UI_PORT_FROM = 8501
SERVER_WAIT_CHAT = 900     # a 7B model on a slow disk / weak CPU may take a while
SERVER_WAIT_EMBED = 120
BACKEND_RANK = {"vulkan": 0, "cuda": 1, "sycl": 2, "rocm": 3, "openvino": 4, "cpu": 90}

# Default model downloaded on first run (overridable via GBV_MODEL_* env vars).
MODEL_REPO = "insrugent/Fanar-1-9B-Instruct-GGUF"
MODEL_FILE = "Fanar-1-9B-Instruct-Q4_K_M.gguf"
MODEL_SHA256 = "e63c9bc654aa9ae1ecb6ea471ebe522513e22e2cb971c71bb612adf3f554eb7f"
MODEL_URL = f"https://huggingface.co/{MODEL_REPO}/resolve/main/{MODEL_FILE}"


def _is_frozen() -> bool:
    return getattr(sys, "frozen", False)


def app_dir() -> Path:
    """Folder that holds the executable (repo root in dev mode)."""
    return Path(sys.executable).resolve().parent if _is_frozen() else Path(__file__).resolve().parent


def _resource_root() -> Path:
    """App source location: PyInstaller's _MEIPASS when frozen, repo root otherwise."""
    if _is_frozen():
        return Path(getattr(sys, "_MEIPASS", app_dir()))
    return app_dir()


# --------------------------------------------------------------------------- utils
def log(msg: str) -> None:
    print(f"[GBV] {msg}", flush=True)


def fail_pause(message: str) -> None:
    print(f"\n[GBV] ERROR: {message}\n", flush=True)
    if _is_frozen():
        try:
            input("Press Enter to close…")
        except EOFError:
            pass


def free_port(start: int = CHAT_PORT_FROM, span: int = 100) -> int:
    for p in range(start, start + span):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            try:
                s.bind(("127.0.0.1", p))
                return p
            except OSError:
                continue
    raise RuntimeError(f"No free port in {start}–{start + span - 1}.")


def wait_healthy(url: str, proc: Optional[subprocess.Popen], timeout: int = SERVER_WAIT_CHAT) -> bool:
    import urllib.request
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if proc is not None and proc.poll() is not None:
            return False  # engine died while loading (OOM, missing DLL, bad GGUF ...)
        try:
            r = urllib.request.urlopen(url + "/health", timeout=5)
            if getattr(r, "status", 0) == 200:
                return True
        except Exception:
            pass
        time.sleep(1.0)
    return False


# --------------------------------------------------------------------------- assets
def find_engines() -> dict[str, Path]:
    """Discover bundled llama-server binaries, keyed by backend (top folder under runtime/)."""
    out: dict[str, Path] = {}
    base = app_dir() / "runtime"
    if base.is_dir():
        for exe in sorted(base.rglob("llama-server*")):
            if not (exe.is_file() and exe.suffix.lower() in ("", ".exe", ".com")):
                continue
            rel = exe.relative_to(base)
            backend = rel.parts[0] if len(rel.parts) > 1 else "bundled"
            out.setdefault(backend, exe)
    if not out:  # dev fallback: whatever is on PATH (Linux/macOS development)
        which = shutil.which("llama-server")
        if which:
            out["cpu"] = Path(which)
    engines_order = sorted(out, key=lambda k: (BACKEND_RANK.get(k, 10), k))
    return {k: out[k] for k in engines_order}


def find_models() -> tuple[Optional[Path], Optional[Path]]:
    """Return (chat_gguf_first_part, embed_gguf) next to the executable."""
    models_dir = app_dir() / "models"
    if not models_dir.is_dir():
        return None, None
    ggufs = [m for m in models_dir.glob("*.gguf") if m.is_file()]
    embed = next((m for m in ggufs if re.search(r"embed|bge-|gte", m.name, re.I)), None)
    chat_cands = [m for m in ggufs if m is not embed]
    shards = [m for m in chat_cands if re.search(r"-(\d{5})-of-(\d{5})\.gguf$", m.name)]
    if shards:
        chat = min(shards, key=lambda m: m.name)  # llama.cpp reads part 00001 + siblings
    elif chat_cands:
        chat = sorted(chat_cands)[0]
    else:
        chat = None
    return chat, embed


# --------------------------------------------------------------------------- model store
def model_repo() -> str:
    return os.environ.get("GBV_MODEL_REPO", "").strip() or MODEL_REPO


def model_file() -> str:
    return os.environ.get("GBV_MODEL_FILE", "").strip() or MODEL_FILE


def model_url() -> str:
    return os.environ.get("GBV_MODEL_URL", "").strip() or (
        f"https://huggingface.co/{model_repo()}/resolve/main/{model_file()}"
    )


def model_sha256() -> str:
    value = os.environ.get("GBV_MODEL_SHA256")
    return MODEL_SHA256 if value is None or not value.strip() else value.strip()


def models_dir() -> Path:
    return app_dir() / "models"


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(8 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _print_progress(done: int, total: int, started: float) -> None:
    elapsed = max(time.monotonic() - started, 0.1)
    if total > 0:
        pct = min(done * 100.0 / total, 100.0)
        print(f"\r[GBV] downloading model: {done / 1e9:.2f}/{total / 1e9:.2f} GB "
              f"({pct:.1f}%, {done / elapsed / 1e6:.1f} MB/s)   ", end="", flush=True)
    else:
        print(f"\r[GBV] downloading model: {done / 1e9:.2f} GB", end="", flush=True)


def download_model(target: Optional[Path] = None, url: Optional[str] = None,
                   sha256: Optional[str] = None) -> Path:
    """Download a GGUF into the persistent models folder (resumable + checksum-verified)."""
    import requests
    target = (target or (models_dir() / model_file())).expanduser()
    url = url or model_url()
    expected = model_sha256() if sha256 is None else sha256
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
    except OSError as e:
        raise RuntimeError(f"Cannot create model folder {target.parent}: {e}") from e
    if target.is_file() and target.stat().st_size > 0:
        if not expected or _sha256_file(target).lower() == expected.lower():
            log(f"Model already present: {target}")
            return target
        log(f"Existing model {target} failed checksum check — downloading again.")
        try:
            target.unlink()
        except OSError:
            pass
    part = target.with_name(target.name + ".part")
    existing = part.stat().st_size if part.is_file() else 0
    log(f"Downloading model {target.name} into {target.parent}")
    log(f"  {url}")
    try:
        headers = {"Range": f"bytes={existing}-"} if existing else {}
        with requests.get(url, stream=True, headers=headers, timeout=(30, 300),
                          allow_redirects=True) as r:
            if existing and r.status_code == 416:
                pass
            else:
                if r.status_code >= 400:
                    raise RuntimeError(f"HTTP {r.status_code} from {url}")
                mode = "ab" if (existing and r.status_code == 206) else "wb"
                if mode == "wb":
                    existing = 0
                total = int(r.headers.get("Content-Length") or 0) + existing
                started = time.monotonic()
                done = existing
                last = 0.0
                with open(part, mode) as f:
                    for chunk in r.iter_content(1024 * 1024):
                        if not chunk:
                            continue
                        f.write(chunk)
                        done += len(chunk)
                        now = time.monotonic()
                        if now - last > 0.5:
                            _print_progress(done, total, started)
                            last = now
                _print_progress(done, total, started)
                print("", flush=True)
    except RuntimeError:
        raise
    except Exception as e:
        raise RuntimeError(
            f"Model download failed ({type(e).__name__}: {e}). Partial file kept at "
            f"{part} — rerun to resume."
        ) from e
    if not part.is_file() or part.stat().st_size == 0:
        raise RuntimeError("Model download produced no data.")
    if expected:
        log("Verifying model SHA-256…")
        got = _sha256_file(part)
        if got.lower() != expected.lower():
            try:
                part.unlink(missing_ok=True)
            except OSError:
                pass
            raise RuntimeError(
                f"Model checksum mismatch: expected {expected}, got {got}. "
                "The bad download was removed — rerun to download again."
            )
    try:
        os.replace(part, target)
    except OSError as e:
        raise RuntimeError(f"Could not move downloaded model into {target}: {e}") from e
    log(f"Model ready: {target} ({target.stat().st_size / 1e9:.2f} GB)")
    return target


def resolve_model_path(download_if_missing: bool = True) -> Path:
    """Find a local GGUF (explicit path, models/ folder) or download the default."""
    explicit = os.environ.get("GBV_MODEL_PATH", "").strip()
    if explicit:
        p = Path(explicit).expanduser()
        if p.is_dir():
            ggufs = sorted(m for m in p.glob("*.gguf") if m.is_file())
            if not ggufs:
                raise RuntimeError(f"No .gguf model found in GBV_MODEL_PATH={p}")
            p = next((m for m in ggufs if "fanar" in m.name.lower()), ggufs[0])
        if not p.is_file():
            raise RuntimeError(f"GBV_MODEL_PATH does not point to a model file: {p}")
        return p.resolve()
    chat, _embed = find_models()
    if chat is not None:
        return chat
    if not download_if_missing or os.environ.get("GBV_NO_AUTO_DOWNLOAD", "") == "1":
        raise RuntimeError(
            f"No model found in {models_dir()}. Put a .gguf there, pass --model-path "
            "/path/model.gguf, or run `--download-model` (needs internet)."
        )
    log("No local model found — downloading the default Fanar-1-9B-Instruct GGUF.")
    log("This is a one-time ~5.4 GB download stored in your persistent data folder.")
    return download_model()


# --------------------------------------------------------------------------- engine
class Engine:
    """Spawns the bundled llama.cpp servers and owns their lifetime."""

    def __init__(self) -> None:
        self.procs: list[subprocess.Popen] = []
        self.llm_port = 0

    def stop(self) -> None:
        for p in self.procs:
            try:
                if p.poll() is None:
                    p.terminate()
            except Exception:
                pass
        for p in self.procs:
            try:
                p.wait(timeout=15)
            except Exception:
                pass
        self.procs.clear()

    def _spawn(self, cmd: list[str], log_path: Path) -> subprocess.Popen:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        logf = open(log_path, "ab", buffering=0)
        logf.write(f"\n=== {time.strftime('%Y-%m-%d %H:%M:%S')} — launcher spawn ===\n".encode())
        logf.write((" ".join(shlex.quote(c) for c in cmd) + "\n\n").encode())
        kwargs: dict = {"cwd": str(app_dir())}
        if os.name == "nt":
            si = subprocess.STARTUPINFO()
            si.dwFlags |= subprocess.STARTF_USESHOWWINDOW  # no extra console popups
            kwargs["startupinfo"] = si
            kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW
        return subprocess.Popen(cmd, stdout=logf, stderr=subprocess.STDOUT, **kwargs)

    def _cmd(self, engine: Path, model: Path, port: int, extra: list[str]) -> list[str]:
        ctx = os.environ.get("GBV_CTX", str(DEFAULT_CTX))
        cmd = [str(engine), "--host", "127.0.0.1", "--port", str(port),
               "--model", str(model), "--ctx-size", str(ctx)]
        cmd += shlex.split(os.environ.get("GBV_ARGS", ""), posix=os.name != "nt")
        return cmd + extra

    def _start_on(self, engines: dict[str, Path], model: Path, port: int, wait: int,
                  extra: list[str], log_name: str) -> tuple[str, subprocess.Popen] | None:
        logs = app_dir() / "logs" / f"engine-{log_name}.log"
        for backend, exe in engines.items():
            try:
                proc = self._spawn(self._cmd(exe, model, port, extra), logs)
            except OSError as e:
                log(f"  backend '{backend}' failed to spawn: {e}")
                continue
            if wait_healthy(f"http://127.0.0.1:{port}", proc, wait):
                log(f"  engine backend in use: {backend}")
                return backend, proc
            log(f"  backend '{backend}' did not become healthy "
                f"(see logs/engine-{log_name}.log)")
            try:
                proc.terminate()
                proc.wait(timeout=10)
            except Exception:
                pass
        return None

    def start(self) -> None:
        chat_model: Optional[Path] = None
        embed_model: Optional[Path] = None
        # Dev/test hook: replace the engine binary with an external command template.
        template = os.environ.get("GBV_ENGINE_CMD", "").strip()
        if template:
            for port_key, pstart in (("chat", CHAT_PORT_FROM), ("embed", CHAT_PORT_FROM + 10)):
                if "{port}" not in template:
                    break
                port = free_port(pstart)
                cmd = [c.replace("{port}", str(port)).replace("{model}", str(chat_model or "mock.gguf"))
                       for c in shlex.split(template, posix=os.name != "nt")]
                proc = self._spawn(cmd, app_dir() / "logs" / f"engine-{port_key}.log")
                self.procs.append(proc)
                key = "GBV_LLM_URL" if port_key == "chat" else "GBV_EMBED_URL"
                if wait_healthy(f"http://127.0.0.1:{port}", proc, 30):
                    os.environ[key] = f"http://127.0.0.1:{port}"
                    log(f"{port_key} server (dev override) ready on 127.0.0.1:{port}")
            return

        engines = find_engines()
        chat_model, embed_model = find_models()
        if not engines:
            raise RuntimeError(
                "The bundled AI engine is missing: no runtime/*/llama-server was found "
                "next to this executable. The distribution folder is incomplete — "
                "re-copy it from the original zip."
            )
        if chat_model is None:
            raise RuntimeError(
                "No model found next to this executable (models/*.gguf). The distribution "
                "folder is incomplete, or the model files were moved/renamed."
            )
        log(f"Chat model: {chat_model.name}"
            + (" (+ other parts)" if re.search(r"-0000\d-of-", chat_model.name) else ""))
        if embed_model:
            log(f"Embedding model: {embed_model.name}")

        # 1) chat server — try the fastest backend first, CPU is the safety net.
        self.llm_port = free_port(CHAT_PORT_FROM)
        started = self._start_on(engines, chat_model, self.llm_port, SERVER_WAIT_CHAT, ["--jinja"], "chat")
        if not started:
            raise RuntimeError(
                "The bundled chat model could not be loaded. See logs/engine-chat.log next "
                "to the executable. Most common cause: not enough free RAM — the shipped "
                "model needs roughly 7 GB; free memory bandwidth by closing other apps."
            )
        backend, proc = started
        self.procs.append(proc)
        os.environ["GBV_LLM_URL"] = f"http://127.0.0.1:{self.llm_port}"
        os.environ["GBV_BACKEND_USED"] = backend
        os.environ["GBV_MODEL_FILE"] = chat_model.name
        log(f"Chat engine ready on 127.0.0.1:{self.llm_port} (ctx {os.environ.get('GBV_CTX', DEFAULT_CTX)})")

        # 2) embedding server (small model; CPU is always fast enough for it).
        if embed_model:
            port = free_port(CHAT_PORT_FROM + 10)
            started_e = self._start_on(engines, embed_model, port, SERVER_WAIT_EMBED,
                                       ["--embeddings", "-b", "2048", "-ub", "2048"], "embed")
            if started_e:
                _, embed_proc = started_e
                self.procs.append(embed_proc)
                os.environ["GBV_EMBED_URL"] = f"http://127.0.0.1:{port}"
                log(f"Embedding engine ready on 127.0.0.1:{port}")
            else:
                log("  ! Embedding server did not start — OSINT theme clustering will be "
                    "unavailable (classification still works). See logs/engine-embed.log.")


# --------------------------------------------------------------------------- LM Studio engine
class LMStudioEngine:
    """Starts the bundled LM Studio daemon + server for the portable Linux bundle.

    The bundle ships LM Studio's headless daemon (``lmstudio/llmster`` + ``.bundle``)
    and one or more GGUF files under ``models/``.  LM Studio keeps its state under
    ``$HOME/.lmstudio``; we give it a portable home inside the app folder and link
    the bundled model into its model store before starting the daemon so the app
    sees it through the regular LM Studio REST API (``/api/v1/models``, ``/api/v1/chat``).
    """

    def __init__(self) -> None:
        self.procs: list[subprocess.Popen] = []
        self.port = 0
        self.home = app_dir() / "lmstudio-home"

    def stop(self) -> None:
        for p in self.procs:
            try:
                if p.poll() is None:
                    p.terminate()
            except Exception:
                pass
        for p in self.procs:
            try:
                p.wait(timeout=15)
            except Exception:
                try:
                    p.kill()
                except Exception:
                    pass
        self.procs.clear()

    def _link_one(self, model: Path) -> Path | None:
        name = model.name
        if "fanar" in name.lower() or name == model_file():
            rel = Path("insrugent") / "Fanar-1-9B-Instruct-GGUF" / name
        else:
            rel = Path("local") / "bundled" / name
        dest = self.home / ".lmstudio" / "models" / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        target = model.resolve()
        try:
            if dest.is_symlink() and dest.resolve() == target:
                return dest
        except OSError:
            pass
        if dest.exists() or dest.is_symlink():
            dest.unlink()
        dest.symlink_to(target)
        return dest

    def _link_models(self, model_path: Path) -> None:
        candidates: list[Path] = []
        if os.environ.get("GBV_MODEL_PATH", "").strip():
            candidates = [model_path]
        else:
            mdir = models_dir()
            if mdir.is_dir():
                candidates = [m for m in sorted(mdir.glob("*.gguf")) if m.is_file()]
            if model_path.is_file() and model_path not in candidates:
                candidates.append(model_path)
        if not candidates:
            raise RuntimeError(
                f"No GGUF model found in {models_dir()}. Download or import a model first."
            )
        linked = 0
        for model in candidates:
            if model.is_file() and self._link_one(model) is not None:
                linked += 1
        if linked == 0:
            raise RuntimeError("Could not link any GGUF model into LM Studio's model folder.")

    def _wait_greeting(self, port: int, proc: subprocess.Popen, timeout: int = 120) -> bool:
        import urllib.request
        deadline = time.monotonic() + timeout
        url = f"http://127.0.0.1:{port}/lmstudio-greeting"
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                return False
            try:
                r = urllib.request.urlopen(url, timeout=3)
                if getattr(r, "status", 0) == 200:
                    return True
            except Exception:
                pass
            time.sleep(0.5)
        return False

    def start(self) -> None:
        lmroot = app_dir() / "lmstudio"
        llmster = lmroot / "llmster"
        lms = lmroot / ".bundle" / "lms"
        if not llmster.is_file() or not lms.is_file():
            raise RuntimeError(
                "The bundled LM Studio runtime is missing (lmstudio/llmster or "
                "lmstudio/.bundle/lms not found next to this executable)."
            )
        self.home.mkdir(parents=True, exist_ok=True)
        model_path = resolve_model_path(download_if_missing=True)
        log(f"Using model: {model_path}")
        self._link_models(model_path)

        logs_dir = app_dir() / "logs"
        logs_dir.mkdir(parents=True, exist_ok=True)
        log_path = logs_dir / "engine-lmstudio.log"
        logf = open(log_path, "ab", buffering=0)
        env = dict(os.environ)
        env["HOME"] = str(self.home)
        env.pop("GBV_IN_DOCKER", None)
        logf.write(f"\n=== {time.strftime('%Y-%m-%d %H:%M:%S')} — LM Studio launcher ===\n".encode())
        try:
            proc = subprocess.Popen(
                [str(llmster), "--start-timestamp", str(time.time_ns())],
                cwd=str(lmroot), env=env, stdout=logf, stderr=subprocess.STDOUT,
            )
        except OSError as e:
            logf.close()
            raise RuntimeError(f"Could not start bundled LM Studio daemon: {e}") from e
        self.procs.append(proc)
        logf.close()

        log("Waiting for bundled LM Studio daemon…")
        ready_dir = self.home / ".lmstudio"
        deadline = time.monotonic() + 90
        ready = False
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                raise RuntimeError(
                    "Bundled LM Studio daemon exited during startup. See logs/engine-lmstudio.log."
                )
            if ready_dir.is_dir() and list(ready_dir.glob(".ready-*")):
                ready = True
                break
            time.sleep(0.5)
        if not ready:
            raise RuntimeError(
                "Bundled LM Studio daemon did not become ready within 90s. "
                "See logs/engine-lmstudio.log."
            )

        self.port = free_port(CHAT_PORT_FROM)
        res = subprocess.run(
            [str(lms), "server", "start", "--port", str(self.port), "--quiet"],
            cwd=str(lmroot), env=env, capture_output=True, text=True, timeout=120,
        )
        if res.returncode != 0:
            raise RuntimeError(
                "Bundled LM Studio server failed to start: "
                + ((res.stderr or res.stdout or "").strip()[:400])
                + " (see logs/engine-lmstudio.log)"
            )
        if not self._wait_greeting(self.port, proc, timeout=120):
            raise RuntimeError(
                "Bundled LM Studio server did not answer on 127.0.0.1:"
                f"{self.port}. See logs/engine-lmstudio.log."
            )
        # Never let a stale llama.cpp URL from the caller override bundled LM Studio
        # (make_client prefers LocalLLMClient when GBV_BUNDLED=1 + GBV_LLM_URL are set).
        os.environ.pop("GBV_LLM_URL", None)
        os.environ.pop("GBV_EMBED_URL", None)
        os.environ["LMSTUDIO_URL"] = f"http://127.0.0.1:{self.port}"
        os.environ["GBV_LMSTUDIO_BUNDLED"] = "1"
        log(f"LM Studio engine ready on 127.0.0.1:{self.port} "
            "(model listed in the app; press Load model if not loaded yet)")


def create_engine():
    """Use LM Studio when its runtime is bundled; otherwise the llama.cpp engine."""
    if (app_dir() / "lmstudio" / "llmster").is_file():
        return LMStudioEngine()
    return Engine()


# --------------------------------------------------------------------------- env & modes
def setup_environment() -> None:
    app = app_dir()
    try:
        os.chdir(app)
    except OSError:
        pass
    os.environ.pop("GBV_IN_DOCKER", None)
    os.environ["GBV_BUNDLED"] = "1"
    os.environ.setdefault("STREAMLIT_BROWSER_GATHER_USAGE_STATS", "false")
    pw = app / "ms-playwright"
    if pw.is_dir():
        os.environ["PLAYWRIGHT_BROWSERS_PATH"] = str(pw)
    (app / "output" / "shots").mkdir(parents=True, exist_ok=True)
    (app / "logs").mkdir(parents=True, exist_ok=True)


def app_script() -> Path:
    root = _resource_root()
    cand = root / "app.py"
    return cand if cand.is_file() else app_dir() / "app.py"


def run_ui(args) -> int:
    url = f"http://127.0.0.1:{args.port}"
    log(f"Starting the monitor interface on {url} …")

    from streamlit.web import cli as stcli
    sys.argv = [
        "streamlit", "run", str(app_script()),
        "--server.address", "127.0.0.1",
        "--server.port", str(args.port),
        "--server.headless", "true",
        "--server.fileWatcherType", "none",
        "--browser.gatherUsageStats", "false",
        "--global.developmentMode", "false",
    ]

    if not args.no_browser:
        import threading
        import urllib.request
        import webbrowser

        def browse_when_ready() -> None:
            try:
                deadline = time.monotonic() + 180
                while time.monotonic() < deadline:
                    try:
                        r = urllib.request.urlopen(url + "/_stcore/health", timeout=2)
                        if getattr(r, "status", 0) == 200:
                            webbrowser.open_new_tab(url)
                            return
                    except Exception:
                        time.sleep(1.0)
                log("Could not open a browser automatically — see the URL above.")
            except Exception:
                pass

        threading.Thread(target=browse_when_ready, daemon=True).start()

    stcli.main()
    return 0


def run_monitor(rest: list[str]) -> int:
    """CLI passthrough: same subcommands as `python monitor.py …`."""
    import monitor
    return monitor.main(rest)


def _ui_main(argv: list[str]) -> int:
    import argparse
    ap = argparse.ArgumentParser(
        prog="GBVMonitor", add_help=True,
        description="Portable Facebook GBV monitor — bundles its own local AI stack "
                    "(model engine + classifier, no Python, no cloud).")
    ap.add_argument("--port", type=int, default=free_port(UI_PORT_FROM),
                    help="port for the web interface (default: first free above 8501)")
    ap.add_argument("--no-browser", action="store_true", help="don't auto-open the browser")
    ap.add_argument("--ctx", type=int, default=int(os.environ.get("GBV_CTX", DEFAULT_CTX)),
                    help="context length for the bundled model, applies at startup")
    ap.add_argument("--skip-engine", action="store_true",
                    help="(dev/test) do not start the bundled model engine")
    ap.add_argument("--backend", default="", help="force engine backend (vulkan/cpu)")
    ap.add_argument("--model-path", default="",
                    help="use this GGUF file directly (e.g. a model downloaded via Colab)")
    ap.add_argument("--download-model", action="store_true",
                    help="download the default Fanar GGUF into the persistent models folder and exit")
    ap.add_argument("--no-download", action="store_true",
                    help="do not download a model automatically; require a local model file")
    args = ap.parse_args(argv)
    if args.backend:
        os.environ["GBV_BACKEND"] = args.backend
    os.environ["GBV_CTX"] = str(int(args.ctx))
    if args.no_download:
        os.environ["GBV_NO_AUTO_DOWNLOAD"] = "1"
    if args.model_path:
        p = Path(args.model_path).expanduser()
        if not p.is_file():
            fail_pause(f"Model file not found: {p}")
            return 2
        os.environ["GBV_MODEL_PATH"] = str(p.resolve())

    setup_environment()
    if args.download_model:
        try:
            target = resolve_model_path(download_if_missing=True) if args.model_path else download_model()
        except RuntimeError as e:
            fail_pause(str(e))
            return 2
        log(f"Model ready at: {target}")
        return 0
    engine = create_engine()
    atexit.register(engine.stop)
    note = "" if isinstance(engine, LMStudioEngine) else " with context " + os.environ["GBV_CTX"]
    skip = args.skip_engine or os.environ.get("GBV_SKIP_ENGINE", "") == "1"
    if not skip:
        log("Starting the bundled local AI engine (15–90 s on first launch)…")
        try:
            engine.start()
        except RuntimeError as e:
            fail_pause(str(e))
            return 2
        log(f"AI engine ready{note}.")
    else:
        log("Engine startup skipped (--skip-engine).")
    try:
        return run_ui(args)
    except KeyboardInterrupt:
        log("Bye.")
        return 0


def _monitor_entry(rest: list[str]) -> int:
    setup_environment()
    engine = create_engine()
    atexit.register(engine.stop)
    needs_engine = bool(rest) and rest[0] not in ("add-watch", "-h", "--help")
    if needs_engine:
        log("Starting the bundled local AI engine…")
        try:
            engine.start()
        except RuntimeError as e:
            fail_pause(str(e))
            return 2
    try:
        return run_monitor(rest)
    except KeyboardInterrupt:
        return 0


def main() -> int:
    multiprocessing.freeze_support()  # required first call on frozen Windows builds
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
        sys.stderr.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass
    argv = sys.argv[1:]
    if argv and argv[0] == "monitor":
        return _monitor_entry(argv[1:])
    if argv and argv[0] == "ui":
        argv = argv[1:]
    return _ui_main(argv)


if __name__ == "__main__":
    sys.exit(main())
