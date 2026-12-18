#!/usr/bin/env bash
# Build the self-contained Linux distribution for GBV Monitor.
#
# Result:
#   dist-linux/GBVMonitor/        folder edition (~2 GB)
#   dist-linux/GBVMonitor-linux   ONE self-extracting executable (~1 GB)
#   dist-linux/GBVMonitor-linux.sha256
#
# The bundle contains: Python runtime + Streamlit app + fast sklearn classifier,
# Playwright Chromium and the headless LM Studio engine (from Docker image
# lmstudio/llmster-preview:cpu). The Fanar-1-9B-Instruct GGUF (~5.4 GB) is NOT
# baked in by default: the tool downloads it on first run into the persistent
# data folder (~/.gbvmonitor/data/models), or you can pass --model-path /path/file.gguf
# (e.g. a model downloaded via Google Colab). Set EMBED_MODEL=1 to bake it into
# the bundle as well (result ~7 GB).
#
# Requirements on the build machine:
#   - Linux x86_64, Docker (to extract the LM Studio runtime), curl, internet
#   - Python 3.10-3.13 (uv recommended; Python 3.14 is not supported by PyInstaller)
#   - ~10 GB free disk (add ~7 GB more when EMBED_MODEL=1)
#
# Environment overrides:
#   PYTHON=/path/to/python3.13   interpreter to build the venv with
#   EMBED_MODEL=1                also download + bake the Fanar GGUF (~5.4 GB)
#   MODEL_FILE=... MODEL_REPO=... MODEL_SHA256=...  (EMBED_MODEL=1 only)
#   LMSTUDIO_IMAGE=lmstudio/llmster-preview:cpu
#   SKIP_SINGLE=1                stop after assembling dist-linux/GBVMonitor/
#   REFRESH_LMSTUDIO=1           re-extract LM Studio runtime
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

LMSTUDIO_IMAGE="${LMSTUDIO_IMAGE:-lmstudio/llmster-preview:cpu}"
EMBED_MODEL="${EMBED_MODEL:-0}"
MODEL_REPO="${MODEL_REPO:-insrugent/Fanar-1-9B-Instruct-GGUF}"
MODEL_FILE="${MODEL_FILE:-Fanar-1-9B-Instruct-Q4_K_M.gguf}"
MODEL_SHA256="${MODEL_SHA256:-e63c9bc654aa9ae1ecb6ea471ebe522513e22e2cb971c71bb612adf3f554eb7f}"
DIST_DIR="$ROOT/dist-linux"
BUILD="$ROOT/build-linux"
VENV="$ROOT/.venv-build"

log() { printf '\n[linux-build] %s\n' "$*"; }

# ---------------------------------------------------------------- build venv
if [ -n "${PYTHON:-}" ]; then
  PY="$PYTHON"
elif [ -x "$VENV/bin/python" ]; then
  PY="$VENV/bin/python"
elif command -v python3.13 >/dev/null 2>&1; then
  PY="$(command -v python3.13)"
elif command -v python3.12 >/dev/null 2>&1; then
  PY="$(command -v python3.12)"
elif [ -x "$ROOT/.venv/bin/python" ]; then
  PY="$ROOT/.venv/bin/python"
else
  PY="$(command -v python3)"
fi
log "python for build venv: $PY ($("$PY" --version 2>&1))"

if [ ! -x "$VENV/bin/python" ]; then
  if command -v uv >/dev/null 2>&1; then
    uv venv --python "$PY" "$VENV"
  else
    "$PY" -m venv "$VENV"
  fi
fi
if command -v uv >/dev/null 2>&1; then
  uv pip install --python "$VENV/bin/python" -r requirements.txt -r packaging/requirements-build.txt
else
  "$VENV/bin/python" -m pip install --upgrade pip
  "$VENV/bin/python" -m pip install -r requirements.txt -r packaging/requirements-build.txt
fi

# ---------------------------------------------------------------- LM Studio runtime
if [ "${REFRESH_LMSTUDIO:-0}" = "1" ] || [ ! -x "$BUILD/lmstudio/llmster" ] || [ ! -f "$BUILD/lmstudio/.bundle/lms" ]; then
  log "extracting LM Studio runtime from $LMSTUDIO_IMAGE"
  if ! docker image inspect "$LMSTUDIO_IMAGE" >/dev/null 2>&1; then
    docker pull "$LMSTUDIO_IMAGE"
  fi
  rm -rf "$BUILD/lmstudio"
  mkdir -p "$BUILD/lmstudio"
  cid="$(docker create "$LMSTUDIO_IMAGE")"
  docker cp "$cid:/app/." "$BUILD/lmstudio/"
  docker rm "$cid" >/dev/null
  chmod +x "$BUILD/lmstudio/llmster" "$BUILD/lmstudio/.bundle/lms" 2>/dev/null || true
  find "$BUILD/lmstudio" -type f \( -name 'llama-server' -o -name 'lms' -o -name 'llmster' \) -exec chmod +x {} + 2>/dev/null || true
fi

# ---------------------------------------------------------------- optional embedded model
MODEL_PATH="$ROOT/models/$MODEL_FILE"
if [ "$EMBED_MODEL" = "1" ]; then
  mkdir -p "$ROOT/models"
  if [ ! -s "$MODEL_PATH" ]; then
    log "downloading $MODEL_REPO/$MODEL_FILE (~5.4 GB, resumable)"
    curl -fL --retry 5 --retry-delay 3 -C - -o "$MODEL_PATH.part" \
      "https://huggingface.co/$MODEL_REPO/resolve/main/$MODEL_FILE"
    mv "$MODEL_PATH.part" "$MODEL_PATH"
  fi
  if [ -n "${MODEL_SHA256:-}" ]; then
    log "verifying model SHA-256"
    echo "${MODEL_SHA256}  ${MODEL_PATH}" | sha256sum -c -
  fi
else
  log "not embedding the model (it downloads on first run into ~/.gbvmonitor/data/models)"
fi

# ---------------------------------------------------------------- Chromium
log "installing bundled Chromium (Playwright)"
export PLAYWRIGHT_BROWSERS_PATH="$ROOT/bundle-browsers"
"$VENV/bin/python" -m playwright install chromium

# ---------------------------------------------------------------- PyInstaller
log "running PyInstaller"
rm -rf "$BUILD/pyinstaller-dist" "$BUILD/pyinstaller-build"
"$VENV/bin/python" -m PyInstaller packaging/gbv_monitor.spec \
  --noconfirm --clean \
  --distpath "$BUILD/pyinstaller-dist" \
  --workpath "$BUILD/pyinstaller-build"

if [ ! -x "$BUILD/pyinstaller-dist/GBVMonitor/GBVMonitor" ]; then
  echo "PyInstaller did not produce GBVMonitor/GBVMonitor" >&2
  exit 1
fi

# ---------------------------------------------------------------- assemble folder
log "assembling dist-linux/GBVMonitor"
rm -rf "$DIST_DIR/GBVMonitor"
mkdir -p "$DIST_DIR/GBVMonitor/models" "$DIST_DIR/GBVMonitor/output/shots" "$DIST_DIR/GBVMonitor/logs"
cp -a "$BUILD/pyinstaller-dist/GBVMonitor/." "$DIST_DIR/GBVMonitor/"
cp -a "$BUILD/lmstudio" "$DIST_DIR/GBVMonitor/lmstudio"
if [ "$EMBED_MODEL" = "1" ]; then
  cp -f "$MODEL_PATH" "$DIST_DIR/GBVMonitor/models/$MODEL_FILE"
fi
mkdir -p "$DIST_DIR/GBVMonitor/ms-playwright"
cp -a "$ROOT/bundle-browsers/." "$DIST_DIR/GBVMonitor/ms-playwright/"
cp -f "$ROOT/gbv_darija_clf.joblib" "$DIST_DIR/GBVMonitor/gbv_darija_clf.joblib"
cp -f "$ROOT/packaging/DIST_README_LINUX.txt" "$DIST_DIR/GBVMonitor/README.txt"
chmod +x "$DIST_DIR/GBVMonitor/GBVMonitor" "$DIST_DIR/GBVMonitor/lmstudio/llmster" \
         "$DIST_DIR/GBVMonitor/lmstudio/.bundle/lms" 2>/dev/null || true
find "$DIST_DIR/GBVMonitor/lmstudio" -type f \( -name 'llama-server' -o -name '*.node' \) -exec chmod +x {} + 2>/dev/null || true

# ---------------------------------------------------------------- single-file executable
if [ "${SKIP_SINGLE:-0}" != "1" ]; then
  log "packing the single-file Linux executable"
  "$VENV/bin/python" packaging/make_single_exe.py \
    --dist "$DIST_DIR/GBVMonitor" \
    --out "$DIST_DIR/GBVMonitor-linux" \
    --python "$VENV/bin/python"
  chmod +x "$DIST_DIR/GBVMonitor-linux"
  "$DIST_DIR/GBVMonitor-linux" --payload-info
  log "single file: $DIST_DIR/GBVMonitor-linux ($(du -h "$DIST_DIR/GBVMonitor-linux" | cut -f1))"
fi

log "DONE"
if [ "${SKIP_SINGLE:-0}" != "1" ]; then
  log "hand out: $DIST_DIR/GBVMonitor-linux (+ GBVMonitor-linux.sha256)"
  log "run:      chmod +x GBVMonitor-linux && ./GBVMonitor-linux"
else
  log "folder edition: $DIST_DIR/GBVMonitor/GBVMonitor"
fi
