========================================================
  Facebook GBV & Hate-Speech Monitor — Linux edition
========================================================

WHAT THIS IS
  A survey/documentation tool for civil-society teams: collect public posts
  from a Facebook page, classify gender-based violence / hate speech against
  women with a fully local AI stack, and export CSV / JSON / Markdown / PDF.

  Everything needed to run is bundled: the Streamlit app + Python runtime,
  the fast scikit-learn Darija/MSA GBV classifier, the headless LM Studio
  engine, and Playwright Chromium. Nothing is sent to a cloud service, and no
  Python or LM Studio installation is needed on the target machine.

  The 9B language model (~5.4 GB) is downloaded automatically on first run into
  your persistent data folder and verified (or you can supply a model file via
  --model-path / GBV_MODEL_PATH — e.g. one downloaded with Google Colab).

HOW TO RUN (single-file edition)
  1) chmod +x GBVMonitor-linux
  2) ./GBVMonitor-linux
  3) First start only: unpacks the toolkit (~2.2 GB) into
     ~/.gbvmonitor/app-<build> (or $GBV_HOME).
  4) The console starts the bundled LM Studio engine + local server, downloads
     the Fanar-1-9B-Instruct Q4_K_M GGUF if no model is present (~5.4 GB), then
     opens the interface in your browser.

  In the sidebar, Fanar-1-9B-Instruct is listed automatically. Loading a 9B
  model needs roughly 7–8 GB free RAM and an x86_64 CPU with AVX2; press
  "Load model now" if it is not loaded yet (or set GBV_PRELOAD_MODEL=1 to load
  it automatically at startup).

  Your work and downloaded model live in ~/.gbvmonitor/data:
     models/   Fanar-1-9B-Instruct-Q4_K_M.gguf (persistent across upgrades)
     output/   reports, screenshots, gbv.db
     logs/     engine logs (diagnostics)

MODEL IMPORT / DOWNLOAD OPTIONS
  * Automatic (default): `./GBVMonitor-linux` downloads the default Fanar model
    into ~/.gbvmonitor/data/models on first run (resumable; SHA-256 checked).
  * Pre-download only (e.g. fast in a Google Colab session):
        GBV_HOME=/content/gbv ./GBVMonitor-linux --download-model
    The file lands in /content/gbv/data/models/. You can then run the tool in
    the same session, or copy the GGUF locally into ~/.gbvmonitor/data/models/.
  * Use a model downloaded via Colab / Google Drive / a USB stick:
        ./GBVMonitor-linux --model-path /path/to/Fanar-1-9B-Instruct-Q4_K_M.gguf
    or export GBV_MODEL_PATH=/path/to/file.gguf before running.
  * Offline / no automatic download:
        ./GBVMonitor-linux --no-download --model-path /path/to/model.gguf
  * For headless/Colab use the CLI monitor instead of the browser UI:
        ./GBVMonitor-linux monitor run-due --enrich --verify
        ./GBVMonitor-linux monitor add-watch <page-url> --label "Label" --cadence-hours 24

  Useful flags:
     ./GBVMonitor-linux --payload-info      show build/size, do not unpack
     ./GBVMonitor-linux --print-dir         print the extraction folder
     ./GBVMonitor-linux --extract-only      unpack without launching
     ./GBVMonitor-linux --force-extract     re-unpack from scratch
     ./GBVMonitor-linux --download-model    download the Fanar GGUF and exit
     ./GBVMonitor-linux --model-path PATH   use a GGUF from PATH directly
     ./GBVMonitor-linux --no-download       never auto-download a model
     ./GBVMonitor-linux --no-browser        do not auto-open the browser
     ./GBVMonitor-linux --port 8502         UI port
     ./GBVMonitor-linux --ctx 4096          context length loaded by LM Studio
     ./GBVMonitor-linux --skip-engine       UI only (dev/debug)
     GBV_HOME=/path ./GBVMonitor-linux      store unpacked app + data elsewhere
     GBV_MODEL_URL=... GBV_MODEL_SHA256=... override the model source/checksum

FOLDER EDITION
  If you have the unpacked folder instead of the single file, run:
     ./GBVMonitor
  Everything it needs is in the folders next to it; output/, logs/ and models/
  are local. You can place a .gguf in models/ and it is used automatically.

BUNDLED FILES
  lmstudio/       LM Studio headless daemon + llama.cpp CPU backend + nomic embedding model
  ms-playwright/  bundled Chromium for browsing Facebook pages
  gbv_darija_clf.joblib   fast local GBV pre-filter classifier
  _internal/      Python runtime + app source (do not edit)
  output/, logs/, models/  created/linked on first run (or to the data folder)

GETTING THE MODEL WITH GOOGLE COLAB (optional)
  Colab has fast internet and can download the ~5.4 GB GGUF for you:
    !./GBVMonitor-linux --download-model
  (run inside a Colab cell after uploading/chmod +x the executable, with
   GBV_HOME=/content/gbv or /content/drive/MyDrive/GBVMonitor if you want it
   in Google Drive). Then either copy the file from
   $GBV_HOME/data/models/Fanar-1-9B-Instruct-Q4_K_M.gguf to your local
   ~/.gbvmonitor/data/models/ directory, or run the tool directly in Colab
   with --no-browser and forward/use port 8501, or use the CLI monitor.
  Manual Colab download alternative:
    from huggingface_hub import hf_hub_download
    path = hf_hub_download("insrugent/Fanar-1-9B-Instruct-GGUF",
                           "Fanar-1-9B-Instruct-Q4_K_M.gguf",
                           local_dir="/content/models")
  Then pass the downloaded file with --model-path.

TARGET MACHINE REQUIREMENTS
  Linux x86_64 (glibc), AVX2 CPU, ~7–8 GB free RAM to load the 9B model, and
  the usual Chromium system libraries (on Debian/Ubuntu:
  sudo apt-get install -y libnss3 libatk-bridge2.0-0 libcups2 libdrm2 libgbm1
  libxkbcommon0 libxcomposite1 libxdamage1 libxrandr2 libasound2 libpango-1.0-0
  libcairo2 libxshmfence1). The Docker image installs these automatically.
  Extra disk: ~2.5 GB extracted app + ~5.4 GB model.

REBUILDING A BUNDLE WITH THE MODEL INSIDE (optional)
  EMBED_MODEL=1 packaging/build_linux.sh
  produces a ~7 GB single executable with the Fanar GGUF baked in.

MODEL LICENSE
  Fanar-1-9B-Instruct-GGUF is published by insrugent on Hugging Face under
  AGPL-3.0. Review that license before redistributing this bundle.

LEGAL, ETHICS & SAFETY NOTES
  * Facebook's Terms prohibit automated collection — use a DEDICATED account,
    not your personal one; your account may be restricted.
  * Your session cookies (c_user/xs) give full access to that Facebook
    account: only in memory for this session, never written by this tool.
  * AI output is a first-pass flag, NOT proof: every flagged item must be
    reviewed by a human before being used as evidence.
  * Authors are pseudonymised by default. Content may contain third-party
    personal data — protect your export folder and follow your organisation's
    data-protection rules.
  * Reviewing this material can be distressing: plan for support.
