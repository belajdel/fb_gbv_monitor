#!/usr/bin/env bash
# Container entrypoint: download/verify the Fanar GGUF on first run, start the
# bundled LM Studio daemon + server, expose the model to it, then serve the app.
set -euo pipefail

export HOME="${GBV_LMSTUDIO_HOME:-/data}"
LMSTUDIO_ROOT="/opt/lmstudio"
LMSTUDIO_PORT="${LMSTUDIO_PORT:-1234}"
export LMSTUDIO_PORT
export LMSTUDIO_URL="http://127.0.0.1:${LMSTUDIO_PORT}"

MODEL_DIR="${GBV_MODEL_DIR:-/data/models}"
MODEL_REPO="${GBV_MODEL_REPO:-insrugent/Fanar-1-9B-Instruct-GGUF}"
MODEL_FILE="${GBV_MODEL_FILE:-Fanar-1-9B-Instruct-Q4_K_M.gguf}"
MODEL_URL="${GBV_MODEL_URL:-https://huggingface.co/${MODEL_REPO}/resolve/main/${MODEL_FILE}}"
MODEL_SHA256="${GBV_MODEL_SHA256:-e63c9bc654aa9ae1ecb6ea471ebe522513e22e2cb971c71bb612adf3f554eb7f}"

# ---------------------------------------------------------------- GPU selection
# GBV_GPU=auto (default) uses CUDA when an NVIDIA GPU is visible, cuda forces it,
# cpu forces the bundled CPU runtime. The CUDA 12 runtime extension is downloaded
# once on first GPU start into the persistent $HOME volume (~780 MB, checksummed
# by LM Studio); the host only needs an NVIDIA driver + NVIDIA Container Toolkit.
GPU_MODE="${GBV_GPU:-auto}"
GPU_MODE="$(printf '%s' "$GPU_MODE" | tr '[:upper:]' '[:lower:]')"
case "$GPU_MODE" in
  auto|1|true|yes) GPU_MODE=auto ;;
  cuda|gpu) GPU_MODE=cuda ;;
  cpu|0|false|no) GPU_MODE=cpu ;;
  *) echo "[gbv] ERROR: GBV_GPU must be auto, cuda or cpu (got '${GBV_GPU:-}')" >&2; exit 1 ;;
esac

have_nvidia_gpu() {
  if command -v nvidia-smi >/dev/null 2>&1 && nvidia-smi -L >/dev/null 2>&1; then
    return 0
  fi
  [ -e /dev/nvidia0 ] && return 0
  ldconfig -p 2>/dev/null | grep -q 'libcuda\.so\.1' && return 0
  return 1
}

USE_CUDA=0
if [ "$GPU_MODE" = "cuda" ]; then
  USE_CUDA=1
elif [ "$GPU_MODE" = "auto" ] && have_nvidia_gpu; then
  USE_CUDA=1
fi

if [ "$USE_CUDA" = "1" ]; then
  echo "[gbv] NVIDIA GPU enabled — using CUDA inference"
  if ! have_nvidia_gpu; then
    echo "[gbv] WARNING: GBV_GPU=cuda but no NVIDIA GPU/driver is visible; pass --gpus all" >&2
  fi
else
  echo "[gbv] no NVIDIA GPU in use — using CPU inference (pass --gpus all for GPU)"
fi

mkdir -p "$MODEL_DIR" "$HOME/.lmstudio/models" /app/logs

# ---------------------------------------------------------------- model source
MODEL_PATH=""
if [ -n "${GBV_MODEL_PATH:-}" ]; then
  # Use a model file supplied by the operator (e.g. downloaded in Colab / mounted).
  if [ ! -s "$GBV_MODEL_PATH" ]; then
    echo "[gbv] ERROR: GBV_MODEL_PATH points to a missing/empty file: $GBV_MODEL_PATH" >&2
    exit 1
  fi
  MODEL_PATH="$(readlink -f "$GBV_MODEL_PATH")"
  echo "[gbv] using supplied model: $MODEL_PATH"
else
  MODEL_PATH="$MODEL_DIR/$MODEL_FILE"
  DOWNLOADED=0
  if [ ! -s "$MODEL_PATH" ]; then
    echo "[gbv] model not found — downloading $MODEL_FILE (~5.4 GB) to $MODEL_PATH ..."
    echo "[gbv] source: $MODEL_URL"
    PART="$MODEL_PATH.part"
    if ! curl -fL --retry 5 --retry-delay 3 --connect-timeout 30 -C - -o "$PART" "$MODEL_URL"; then
      echo "[gbv] ERROR: model download failed. Partial file kept at $PART for resume." >&2
      exit 1
    fi
    mv -f "$PART" "$MODEL_PATH"
    DOWNLOADED=1
  fi

  if [ -n "$MODEL_SHA256" ]; then
    MARKER="$MODEL_DIR/.${MODEL_FILE}.sha256"
    if [ "$DOWNLOADED" = "1" ] || [ ! -f "$MARKER" ] || [ "$(cat "$MARKER" 2>/dev/null || true)" != "$MODEL_SHA256" ]; then
      echo "[gbv] verifying model SHA-256 ..."
      if ! echo "${MODEL_SHA256}  ${MODEL_PATH}" | sha256sum -c -; then
        echo "[gbv] ERROR: model checksum mismatch for $MODEL_PATH" >&2
        if [ "$DOWNLOADED" = "1" ]; then
          rm -f "$MODEL_PATH"
        fi
        exit 1
      fi
      echo "$MODEL_SHA256  $MODEL_FILE" > "$MARKER"
    fi
  fi
fi

# ---------------------------------------------------------------- expose to LM Studio
link_model() {
  local f="$1"
  local bn
  bn="$(basename "$f")"
  local dest
  if echo "$bn" | grep -qi 'fanar'; then
    dest="$HOME/.lmstudio/models/$MODEL_REPO/$bn"
  else
    dest="$HOME/.lmstudio/models/local/bundled/$bn"
  fi
  mkdir -p "$(dirname "$dest")"
  ln -sfn "$f" "$dest"
}

if [ -n "${GBV_MODEL_PATH:-}" ]; then
  link_model "$MODEL_PATH"
else
  # Link every GGUF present in the model directory (the downloaded Fanar plus any extras).
  found=0
  for f in "$MODEL_DIR"/*.gguf; do
    [ -e "$f" ] || continue
    link_model "$f"
    found=1
  done
  if [ "$found" != "1" ]; then
    echo "[gbv] ERROR: no GGUF model available in $MODEL_DIR" >&2
    exit 1
  fi
fi

LLMSTER_PID=""
STREAMLIT_PID=""
cleanup() {
  trap - TERM INT EXIT
  if [ -n "$STREAMLIT_PID" ]; then kill "$STREAMLIT_PID" 2>/dev/null || true; fi
  if [ -n "$LLMSTER_PID" ]; then kill "$LLMSTER_PID" 2>/dev/null || true; fi
  wait 2>/dev/null || true
}
trap cleanup TERM INT EXIT

cd "$LMSTUDIO_ROOT"
# Remove stale readiness markers left by an unclean stop so we wait for this daemon.
rm -f "$HOME/.lmstudio/.ready-"* 2>/dev/null || true
echo "[gbv] starting bundled LM Studio daemon (port $LMSTUDIO_PORT, $([ "$USE_CUDA" = "1" ] && echo CUDA || echo CPU)) ..."
LLMSTER_ARGS=(--start-timestamp "$(date +%s%N)")
if [ "$USE_CUDA" = "1" ]; then
  LLMSTER_ARGS=(--docker-compatible-platforms cuda "${LLMSTER_ARGS[@]}")
fi
./llmster "${LLMSTER_ARGS[@]}" >> /app/logs/lmstudio-daemon.log 2>&1 &
LLMSTER_PID=$!

ready=0
for _ in $(seq 1 180); do
  if ! kill -0 "$LLMSTER_PID" 2>/dev/null; then
    echo "[gbv] LM Studio daemon exited during startup:" >&2
    tail -30 /app/logs/lmstudio-daemon.log >&2 || true
    exit 1
  fi
  if ls "$HOME/.lmstudio/.ready-"* >/dev/null 2>&1; then
    ready=1
    break
  fi
  sleep 0.5
done
if [ "$ready" != "1" ]; then
  echo "[gbv] LM Studio daemon did not become ready in time" >&2
  tail -30 /app/logs/lmstudio-daemon.log >&2 || true
  exit 1
fi

# ------------------------------------------------------------------ CUDA runtime
# Installed on demand and kept in the persistent volume so later starts are offline.
CUDA_RUNTIME_EXT="${GBV_CUDA_RUNTIME:-llama.cpp-linux-x86_64-nvidia-cuda12-avx2@2.87.1}"
CUDA_RUNTIME_BASE="${CUDA_RUNTIME_EXT%%@*}"
if [ "$USE_CUDA" = "1" ]; then
  if ! compgen -G "$HOME/.lmstudio/extensions/backends/${CUDA_RUNTIME_BASE}-*" >/dev/null; then
    echo "[gbv] installing LM Studio CUDA 12 runtime extension ($CUDA_RUNTIME_EXT, ~780 MB) ..."
    if ./.bundle/lms runtime get "$CUDA_RUNTIME_EXT" --yes --allow-incompatible >> /app/logs/lmstudio-runtime.log 2>&1; then
      echo "[gbv] CUDA runtime extension installed"
    else
      echo "[gbv] WARNING: CUDA runtime installation failed (see /app/logs/lmstudio-runtime.log)" >&2
      if [ "$GPU_MODE" = "cuda" ]; then
        tail -30 /app/logs/lmstudio-runtime.log >&2 || true
        exit 1
      fi
      echo "[gbv] continuing with the bundled CPU runtime" >&2
      USE_CUDA=0
    fi
  fi

  if [ "$USE_CUDA" = "1" ]; then
    cuda_dir="$(compgen -G "$HOME/.lmstudio/extensions/backends/${CUDA_RUNTIME_BASE}-*" | head -1 || true)"
    if [ -n "$cuda_dir" ]; then
      cuda_alias="${CUDA_RUNTIME_BASE}@${cuda_dir##*-}"
      if ./.bundle/lms runtime select "$cuda_alias" >> /app/logs/lmstudio-runtime.log 2>&1; then
        echo "[gbv] LM Studio runtime selected: $cuda_alias"
      else
        echo "[gbv] WARNING: could not select CUDA runtime $cuda_alias (see /app/logs/lmstudio-runtime.log)" >&2
        if [ "$GPU_MODE" = "cuda" ]; then
          tail -30 /app/logs/lmstudio-runtime.log >&2 || true
          exit 1
        fi
        USE_CUDA=0
      fi
    else
      echo "[gbv] WARNING: CUDA runtime extension is missing after install" >&2
      if [ "$GPU_MODE" = "cuda" ]; then exit 1; fi
      USE_CUDA=0
    fi
  fi
fi

echo "[gbv] starting LM Studio server on 127.0.0.1:$LMSTUDIO_PORT (runtime: $([ "$USE_CUDA" = "1" ] && echo CUDA || echo CPU)) ..."
if ! ./.bundle/lms server start --port "$LMSTUDIO_PORT" --quiet >> /app/logs/lmstudio-server.log 2>&1; then
  echo "[gbv] LM Studio server failed to start" >&2
  tail -30 /app/logs/lmstudio-server.log >&2 || true
  exit 1
fi

server_ready=0
for _ in $(seq 1 120); do
  if curl -fsS "http://127.0.0.1:${LMSTUDIO_PORT}/lmstudio-greeting" >/dev/null 2>&1; then
    server_ready=1
    break
  fi
  sleep 0.5
done
if [ "$server_ready" != "1" ]; then
  echo "[gbv] LM Studio server did not answer on port $LMSTUDIO_PORT" >&2
  tail -30 /app/logs/lmstudio-daemon.log >&2 || true
  exit 1
fi

# Optional automatic model load (off by default so an 8 GB host does not OOM at boot).
if [ "${GBV_PRELOAD_MODEL:-0}" = "1" ]; then
  echo "[gbv] preloading the model in the background ..."
  python - <<'PY' >> /app/logs/lmstudio-preload.log 2>&1 &
import json, os, time, urllib.request
base = f"http://127.0.0.1:{os.environ.get('LMSTUDIO_PORT', '1234')}"
def call(path, body=None, timeout=30):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(base + path, data=data,
        headers={"Content-Type": "application/json"}, method="POST" if data else "GET")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())
models = []
for _ in range(120):
    models = call("/api/v1/models", timeout=5).get("models", [])
    if any(m.get("type") == "llm" for m in models):
        break
    time.sleep(1)
llms = [m for m in models if m.get("type") == "llm"]
if llms and not any(m.get("loaded_instances") for m in llms):
    print("loading", llms[0].get("key"), flush=True)
    call("/api/v1/models/load",
         {"model": llms[0]["key"], "context_length": int(os.environ.get("GBV_CTX", "8192"))},
         timeout=1800)
    print("model loaded", flush=True)
PY
fi

cd /app
echo "[gbv] starting Streamlit UI on 0.0.0.0:8501 (LM Studio on 127.0.0.1:$LMSTUDIO_PORT) ..."
streamlit run app.py \
  --server.address 0.0.0.0 \
  --server.port 8501 \
  --server.headless true \
  --server.fileWatcherType none \
  --browser.gatherUsageStats false &
STREAMLIT_PID=$!
wait "$STREAMLIT_PID"
