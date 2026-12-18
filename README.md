# Facebook GBV & Hate-Speech Monitor (local AI via LM Studio)

Streamlit tool: Facebook cookies + page link → scrape posts (and comments) → classify gender-based
cyberviolence / hate speech against women with a **local LM Studio model** → CSV / JSON / Markdown / PDF
documentation. No scraped content leaves your machine.

## Setup (local, no Docker)
```bash
pip install -r requirements.txt
playwright install chromium
# In LM Studio: Developer tab → Start Server (default http://localhost:1234)
streamlit run app.py
```
Optional env vars: `LMSTUDIO_URL` (default `http://localhost:1234`), `LM_API_TOKEN` (if you enabled auth in LM Studio).
If Streamlit runs in Docker/WSL and LM Studio on the host, point the URL at the host (e.g. `http://host.docker.internal:1234`) and enable "serve on local network" in LM Studio.

## Run it as a fully local lab (Docker) — for distribution to activists & NGOs
The image is self-contained: it bundles the Streamlit app, Playwright Chromium, the **fast
Darija/MSA GBV classifier**, the headless **LM Studio** engine and the tooling to fetch the
**Fanar-1-9B-Instruct** GGUF model (`insrugent/Fanar-1-9B-Instruct-GGUF`, Q4_K_M, AGPL-3.0)
at runtime. No host LM Studio installation, API key or cloud service is needed — inference
stays inside the container.

On an NVIDIA RTX host, the container uses **GPU (CUDA 12) inference**: the entrypoint detects
the GPU, installs the LM Studio CUDA runtime extension on first start (~780 MB, kept in
`./data`) and selects it automatically. Host requirements: an NVIDIA RTX GPU, a CUDA 12.4+
driver (Linux driver 550+), and the
[NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/)
configured for Docker. The entrypoint adds LM Studio's CUDA vendor libraries to
`LD_LIBRARY_PATH`, then runs an `ldd` pre-flight check on the CUDA `llama-server` binary
before selecting it. If required libraries (especially the host driver's `libcuda.so.1`)
are missing, it logs the missing `.so` files and automatically falls back to the bundled
CPU runtime instead of failing later with `exitCode=127` on model load. Without a GPU
visible the same image falls back to its bundled CPU runtime (`GBV_GPU=auto` is the default;
use `GBV_GPU=cuda` to request GPU or `GBV_GPU=cpu` to force CPU). Extra CUDA/driver library
directories (e.g. mounted host libs) can be passed via `GBV_CUDA_LIB_DIRS=/path/a:/path/b`;
set `GBV_CUDA_STRICT=1` to fail instead of falling back when CUDA is unusable.

From the project folder (GPU reserved by `docker-compose.yml`):
```bash
docker compose up --build
docker compose logs -f        # watch model / CUDA runtime download on first start
# open http://localhost:8501
```
* The image itself is compact (~4 GB): the ~5.4 GB GGUF and the ~780 MB CUDA runtime extension
  are **downloaded on first container start** into the persistent `./data/` folder; the model
  is verified against its SHA-256 (`e63c9bc6…eb7f`). Later starts reuse them instantly and work
  offline. To pre-seed the model from another machine/Colab, just place it at
  `./data/models/Fanar-1-9B-Instruct-Q4_K_M.gguf` (the entrypoint verifies the checksum), or
  mount a file and set `GBV_MODEL_PATH`. (If you also run offline on GPU, keep the populated
  `./data/` folder, which contains the installed CUDA runtime.)
* GPU memory: the 9B Q4 model needs ~6 GB of VRAM plus context. 12 GB+ VRAM gives full GPU
  offload at the default 8192 context; on 8 GB RTX cards set `GBV_CTX=4096` (LM Studio
  offloads as many layers as fit automatically). CPU fallback needs roughly 7–8 GB free RAM and
  an x86_64 CPU with AVX2.
* The model is **not** loaded automatically (`GBV_PRELOAD_MODEL=0` by default); choose the
  bundled model in the sidebar and press **⚡ Load model now** (or start with
  `GBV_PRELOAD_MODEL=1 docker compose up`).
* The entrypoint starts `llmster` + `lms server start` on `127.0.0.1:1234` inside the
  container (`--docker-compatible-platforms cuda` on GPU hosts), exposes the downloaded GGUF
  as `insrugent/Fanar-1-9B-Instruct-GGUF`, then starts Streamlit on port 8501.
  Reports/screenshots go to `./output/`; model + LM Studio state stay in `./data/`.

To publish the image (no model/runtime baked, so pushes are much smaller):
```bash
docker build -t <yourdockerhubuser>/fb-gbv-monitor:latest .
docker push <yourdockerhubuser>/fb-gbv-monitor:latest
# a user then runs (GPU; add --gpus all):
docker run --rm --gpus all -p 8501:8501 -v ./data:/data -v ./output:/app/output \
  <yourdockerhubuser>/fb-gbv-monitor:latest
# CPU-only host: omit --gpus all (or set GBV_GPU=cpu)
```
The first run downloads the model into `./data/models/` and, on GPU hosts, the CUDA runtime
extension into `./data/.lmstudio/` (needs internet once; ~11 GB free disk total for the model
+ extracted layers). After that it runs offline.

### Google Colab with `udocker` (no `dockerd`)
Colab blocks `dockerd`, so this image is often run with `udocker`. A GPU runtime needs the
host NVIDIA driver library (`libcuda.so.1`) visible inside the container; LM Studio's own
CUDA vendor libraries (`libcudart`, `libcublas`, `libcublasLt`) are installed under
`/data/.lmstudio/extensions/backends/vendor/` and added to `LD_LIBRARY_PATH` by the
entrypoint. If no driver libs are exposed, the entrypoint's `ldd` pre-flight check falls
back to CPU automatically.

On the Colab host, check what is available:
```bash
nvidia-smi -L
ldconfig -p | grep -E 'libcuda\.so\.1|libcudart\.so\.12' || true
```
Expose the host CUDA/driver libraries in `udocker` (paths vary by Colab image; adapt
`HOST_CUDA_LIB` to the directory printed by `ldconfig -p` above):
```bash
HOST_CUDA_LIB=$(dirname "$(ldconfig -p | awk '/libcuda\.so\.1/{print $NF; exit}')")
# Ask udocker to set up NVIDIA libraries when supported:
udocker setup --nvidia <container-id>   # or <container-name>
# Run your existing udocker container with host CUDA toolkit + driver library mounted read-only:
udocker run --nvidia \
  --volume /usr/local/cuda:/usr/local/cuda:ro \
  --volume "$HOST_CUDA_LIB:$HOST_CUDA_LIB:ro" \
  --volume /content/gbv-data:/data \
  -e GBV_CUDA_LIB_DIRS="/usr/local/cuda/lib64:$HOST_CUDA_LIB" \
  -e PLAYWRIGHT_BROWSERS_PATH=/data/.cache/ms-playwright \
  <container-name>
```
If `/usr/local/cuda/lib64/libcudart.so.12` is missing on the host, the vendor libraries in
`/data/.lmstudio/extensions/backends/vendor/linux-llama-cuda12-vendor-v1` are already
picked up automatically; only `libcuda.so.1` must come from the host driver. You can also
pass additional directories with `GBV_CUDA_LIB_DIRS` (colon- or space-separated).
When CUDA remains unavailable in `udocker`, simply use CPU inference (automatic fallback,
or force with `GBV_GPU=cpu`), or require GPU with `GBV_CUDA_STRICT=1`.

Playwright Chromium is baked into the image at `/root/.cache/ms-playwright` and the
entrypoint also links/uses `/data/.cache/ms-playwright` when present (persistent across
`udocker` runs if you installed browsers there); set `PLAYWRIGHT_BROWSERS_PATH` to either
directory if you launch Python manually outside the entrypoint.

## Run it as ONE self-contained Linux executable (no Docker, no Python)
`packaging/build_linux.sh` assembles a portable Linux x86_64 bundle containing the
PyInstaller app, Chromium, the fast classifier and the LM Studio headless runtime, then
packs it into one self-extracting executable (~1 GB, the ~5.4 GB model is fetched on first run
or supplied separately):
```bash
packaging/build_linux.sh
# -> dist-linux/GBVMonitor-linux          single executable (~1 GB)
# -> dist-linux/GBVMonitor-linux.sha256   checksum
# -> dist-linux/GBVMonitor/               unpacked folder edition
./dist-linux/GBVMonitor-linux            # auto-downloads Fanar on first run to ~/.gbvmonitor/data/models
```
Build requirements: Linux x86_64, Docker (to extract `lmstudio/llmster-preview:cpu`), curl,
internet access, Python 3.10–3.13 (the script uses `uv` when available), ~10 GB free disk
(add ~7 GB more with `EMBED_MODEL=1` to bake the GGUF into the bundle).
Environment overrides: `PYTHON=...`, `LMSTUDIO_IMAGE=...`, `EMBED_MODEL=1`,
`SKIP_SINGLE=1` (stop after the folder edition).

On first start the executable unpacks once into `~/.gbvmonitor/app-<build>` (or `$GBV_HOME`);
`output/`, `logs/` and `models/` are linked to `~/.gbvmonitor/data`. It then starts the bundled
LM Studio daemon/server on a free localhost port, registers the model with LM Studio and
launches the Streamlit UI. Model options:
```bash
./GBVMonitor-linux --download-model                  # fetch the Fanar GGUF (~5.4 GB) and exit
./GBVMonitor-linux --model-path /path/model.gguf     # use a GGUF you already have
./GBVMonitor-linux --no-download --model-path /path/model.gguf
```
**Google Colab workflow:** in a Colab cell (fast internet) run
`GBV_HOME=/content/gbv ./GBVMonitor-linux --download-model` to fetch the GGUF into
`/content/gbv/data/models/`, then copy it to your machine's `~/.gbvmonitor/data/models/`,
or run the tool directly in Colab with `--no-browser` and the CLI monitor. Alternatively
download with `huggingface_hub.hf_hub_download("insrugent/Fanar-1-9B-Instruct-GGUF",
"Fanar-1-9B-Instruct-Q4_K_M.gguf")` and pass the path via `--model-path` or
`GBV_MODEL_PATH`. If you place the file at `~/.gbvmonitor/data/models/Fanar-1-9B-Instruct-Q4_K_M.gguf`,
the launcher uses it automatically without downloading. The portable executable already
contains Chromium; if you run the Python app directly from the repo in Colab, run
`python -m playwright install chromium` once first (the Docker image/bundle include it).

The target machine needs the usual Chromium system libraries (on Debian/Ubuntu, see
`packaging/DIST_README_LINUX.txt`; the Docker image installs them at build time) and roughly
7–8 GB RAM to load the 9B model. Use `--port`, `--ctx`, `--no-browser`, `GBV_HOME`, etc. as
documented in `packaging/DIST_README_LINUX.txt`.

## The case dataset & the autonomous features (v2)

Since the roadmap rollout the tool has a persistent **case dataset** (`output/gbv.db`, SQLite):
runs, items, verdicts, human review decisions, watchlists, agent proposals and an audit log all
land there. Highlights:

- **Review & triage** (`app.py` → tabs): confirm/reject every AI flag with a note — this is the
  product; everything else generates leads.
- **Verifier pass**: a second adversarial classification of flagged items (+15% sample of the
  others). Disagreements appear as extra `verifier` verdict rows in the review inbox.
- **OSINT enrichment** (`osint.py`, all local): semantic theme clusters, near-duplicate/template
  detection (nomic-embed embeddings), named-entity extraction (LLM), posting-cadence buckets and
  the commenter→author amplification graph (GraphML export for Gephi/yEd).
- **Watchlists + scheduler** (`monitor.py`): register pages with a cadence; delta scraping fetches
  only new content on re-runs. Standalone background usage:
  ```bash
  python monitor.py add-watch https://www.facebook.com/pageX --label "Wake" --cadence-hours 12
  python monitor.py run-due --enrich --verify          # one pass over what's due
  python monitor.py watch --interval 900               # continuous (cron/Task Scheduler-friendly)
  ```
- **Autonomous agent** (`agent.py`, UI tab or `python monitor.py agent <page_id> "<goal>"`):
  a plan→act→reflect loop with read-only tools (search corpus, read item, expand comments,
  books case entries) plus human-gated `propose_target` suggestions. Hard budgets (steps,
  seconds, expansions) are enforced in code — the model cannot exceed them, and it can never
  scrape, post or contact anything on its own.
- **Alerts** (`alerts.py`): optional webhook (`GBV_WEBHOOK_URL`) and email (`GBV_ALERT_EMAIL`,
  `SMTP_HOST`...) when new high/critical items appear on a scheduled run.
- **Reports**: the PDF/Markdown now include the OSINT dossier (themes, template reproduction,
  entities, cadence, network) and a longitudinal "what changed since last run" section.

## LM Studio endpoints used (`lmstudio.py`)
| Action | Endpoint |
|---|---|
| List models / see what is loaded | `GET /api/v1/models` |
| Load a model with a chosen context length | `POST /api/v1/models/load` |
| Download a model (catalog ID or Hugging Face link + quantization) | `POST /api/v1/models/download` |
| Download progress | `GET /api/v1/models/download/status/:job_id` |
| Classification (stateless, `store: false`) | `POST /api/v1/chat` |

All of these are in the sidebar: pick a model (🟢 = loaded), load it, or download a new one with a progress bar.

## Choosing a model
Needs solid Arabic / French and reliable JSON output. Prefer an instruction-tuned model of 7B+ (e.g. Qwen, Gemma, Llama
families). Very small models miss Darija and sarcasm. Use *Reasoning: auto* (off) for speed; use 4–6 items per request.

## Getting cookies
Log in to a **dedicated** Facebook account in Chrome → install the *Cookie-Editor* extension →
open facebook.com → Export → JSON → paste into the app. `c_user` and `xs` are required.

## Files
- `scraper.py`  Playwright scraper (cookie parsing, scrolling, "See more" expansion, optional comments)
- `classifier.py` local Darija/MSA pre-filter (`gbv_darija_clf.joblib`); high-confidence
  `non_gbv_neutral` items skip the LLM call, other items carry classifier scores forward
- `lmstudio.py` LM Studio REST client + `make_client` (selects bundled/OpenAI-compatible mode)
- `analyzer.py` Taxonomy + prompt + batched classification with tolerant JSON parsing and per-item fallback
- `report.py`   Markdown documentation report with hashes and timestamps
- `pdf_report.py` PDF report (cover, summary, charts, detailed records, sign-off, visual record)
- `app.py`      Streamlit UI. Outputs are saved in `output/`

## Notes
- Facebook changes its DOM often. If 0 posts come back, untick *Headless* and inspect; selectors live in `JS_EXTRACT` in `scraper.py`.
- Scraping violates Facebook's ToS (account may be restricted). Cookies are kept in memory only.
- Authors are pseudonymised by default. Local models are less accurate than large cloud models: treat flags as leads and
  review them by hand before using them as evidence.
- Taxonomy (edit `CATEGORIES` in `analyzer.py`) is inspired by UN Women / Council of Europe definitions of online violence against women; adapt it to local law.
- **Screenshots**: with *Screenshot each post* ticked (default), the scraper saves a PNG of every post element
  under `output/shots/<run timestamp>/`, stores the path in each post's `screenshot` field, and the PDF embeds it in the
  flagged-item card plus a *Visual record* appendix (Appendix C) covering every captured item. Screenshots are visual
  context for human review — the SHA-256 integrity anchor remains the text itself (hashes computed on the raw text,
  invisible bidi control characters and *See more*/*See less* artifacts are stripped only before classification).
- **Text cleaning before analysis** (`analyzer.clean_for_analysis`): removes invisible directional marks (U+200B–U+200F,
  isolates), *See more*/*See less* leftovers and collapses excess whitespace. It never touches word order — scraped
  Arabic is stored in natural reading order and verified; never "fix" it by reversing words.
- **PDF report** (`pdf_report.py`): picks a Latin Unicode TTF automatically (Arial / Segoe UI / Noto Sans /
  Liberation Sans / DejaVu) and uses Noto Naskh Arabic as a per-script fallback, so English labels and Arabic/Darija
  excerpts both render. Override with `GBV_PDF_FONT` (plus optional `GBV_PDF_FONT_BOLD` / `GBV_PDF_FONT_ITALIC`)
  and `GBV_PDF_ARABIC_FONT` (+ `GBV_PDF_ARABIC_FONT_BOLD`) pointing at `.ttf` files. Requires `fpdf2` + `uharfbuzz`
  (already in `requirements.txt`); without `uharfbuzz` Arabic shaping falls back to unshaped latin-1 text.
