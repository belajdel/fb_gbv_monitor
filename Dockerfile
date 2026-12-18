# fb_gbv_monitor — self-contained lab image for activists & NGO workers.
#
# Bundles the Streamlit app, Chromium, the fast Darija/MSA GBV classifier and
# the headless LM Studio engine. The Fanar-1-9B-Instruct GGUF (~5.4 GB) is
# downloaded on first container start (not baked into the image) into the
# mounted /data/models volume and checksum-verified. On an NVIDIA GPU host
# (run with `--gpus all`, requires NVIDIA driver + Container Toolkit) the
# LM Studio CUDA 12 runtime extension (~780 MB) is installed on first start into
# /data and selected for GPU inference; an ldd pre-flight check verifies vendor
# + host driver libraries before use and falls back to the bundled CPU runtime
# when they are unavailable (e.g. udocker/Colab without host driver mounts).
# Hosts without a GPU transparently fall back to the bundled CPU runtime.
# Nothing leaves the container/host (no cloud API, no telemetry).
# syntax=docker/dockerfile:1

ARG LMSTUDIO_IMAGE=lmstudio/llmster-preview:cpu
FROM ${LMSTUDIO_IMAGE} AS lmstudio

FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    # so the app knows it runs containerised (defaults, --no-sandbox, UI hints)
    GBV_IN_DOCKER=1 \
    # tells the UI it is talking to the bundled LM Studio inside the container
    GBV_LMSTUDIO_BUNDLED=1 \
    LMSTUDIO_URL=http://127.0.0.1:1234 \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

WORKDIR /app

# Chromium + LM Studio runtime libraries, Arabic-capable fonts, curl for health checks/downloads
RUN apt-get update && apt-get install -y --no-install-recommends \
        fonts-dejavu-core \
        fonts-noto-core \
        ca-certificates \
        libatomic1 \
        libgomp1 \
        libstdc++6 \
        curl \
    && rm -rf /var/lib/apt/lists/*

# LM Studio headless daemon + bundled llama.cpp backend + nomic embedding model
COPY --from=lmstudio /app /opt/lmstudio

COPY requirements.txt .
RUN pip install -r requirements.txt \
    # pre-install the Chromium the scraper needs (also pulls its OS dependencies)
    && python -m playwright install --with-deps chromium

# application code + classifier model + bundled LM Studio entrypoint
COPY app.py analyzer.py classifier.py lmstudio.py local_llm.py pdf_report.py report.py scraper.py \
     storage.py osint.py agent.py alerts.py monitor.py gbv_darija_clf.joblib \
     docker-entrypoint.sh ./

# outputs (analysis files, PDF reports, screenshots) survive as a mounted volume;
# /data keeps LM Studio state and the model downloaded at first run
RUN chmod +x /app/docker-entrypoint.sh \
    && mkdir -p /app/output /app/output/shots /data/models /app/logs

# Playwright browsers were installed under /root/.cache during the build;
# HOME becomes /data at runtime for persistent LM Studio state, so point
# Playwright at the baked browser directory explicitly. docker-entrypoint.sh
# also keeps /data/.cache/ms-playwright working for udocker/Colab runs.
ENV HOME=/data \
    PLAYWRIGHT_BROWSERS_PATH=/root/.cache/ms-playwright

EXPOSE 8501
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=5 \
    CMD curl -fsS http://127.0.0.1:8501/_stcore/health >/dev/null || exit 1

ENTRYPOINT ["/app/docker-entrypoint.sh"]
