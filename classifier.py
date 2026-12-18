"""Local non-LLM GBV pre-filter classifier for Tunisian Darija / MSA.

Ported from ``fb_gbv_monitor_classifier.py``: TF-IDF (word 1-2 + char_wb 3-5)
+ LogisticRegression trained on the seed dataset, loaded from
``gbv_darija_clf.joblib``. Runs offline on CPU; used before the LLM call to
skip high-confidence neutral posts while falling back cleanly to the LLM when
the model file or scikit-learn is unavailable.
"""
from __future__ import annotations

import os
import re
import sys
import threading
from pathlib import Path

NEUTRAL_LABEL = "non_gbv_neutral"
NEUTRAL_SKIP_THRESHOLD = 0.85
LABELS = ("severe_dehumanization", "misogyny_redpill", "non_gbv_neutral")

UI_NOISE_PATTERNS = [
    r"Facebook\s+Facebook",
    r"View more comments",
    r"Write a comment",
    r"Most relevant",
    r"All reactions:?",
    r"See more",
]


def normalize_arabic(text: str) -> str:
    """Lightweight Arabic normalization suitable for Darija + MSA."""
    if not isinstance(text, str):
        return ""
    # Remove diacritics (tashkeel)
    text = re.sub(r"[\u0617-\u061A\u064B-\u0652]", "", text)
    # Remove tatweel
    text = re.sub(r"\u0640", "", text)
    # Normalize Alef variants
    text = re.sub(r"[إأآا]", "ا", text)
    # Normalize Alef Maqsura & Ta Marbuta
    text = text.replace("ى", "ي").replace("ة", "ه")
    return text


def clean_fb_post(text: str, strip_hashtags: bool = True) -> str:
    """Match training-time cleaning: URLs, UI boilerplate, hashtags, Arabic normalization."""
    if not isinstance(text, str):
        return ""
    # Remove URLs
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    # Strip UI boilerplate
    for pat in UI_NOISE_PATTERNS:
        text = re.sub(pat, " ", text, flags=re.IGNORECASE)
    # Optionally strip hashtags to prevent page-name overfitting
    if strip_hashtags:
        text = re.sub(r"#[\w\u0600-\u06FF_]+", " ", text)
    # Normalize Arabic characters
    text = normalize_arabic(text)
    # Collapse whitespace
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _candidate_paths() -> list[Path]:
    rels = (
        Path("models") / "gbv_darija_clf.joblib",
        Path("gbv_darija_clf.joblib"),
        Path("gbv_monitor_outputs") / "gbv_darija_clf.joblib",
    )
    candidates: list[Path] = []
    env_path = os.environ.get("GBV_CLASSIFIER_MODEL", "").strip()
    if env_path:
        candidates.append(Path(env_path).expanduser())
    repo_root = Path(__file__).resolve().parent
    bases = [Path.cwd(), repo_root]
    meipass = getattr(sys, "_MEIPASS", "")
    if meipass:
        bases.append(Path(meipass))
    for base in bases:
        for rel in rels:
            candidates.append(base / rel)
    unique: list[Path] = []
    seen: set[str] = set()
    for p in candidates:
        try:
            key = str(p.resolve())
        except OSError:
            key = str(p)
        if key not in seen:
            seen.add(key)
            unique.append(p)
    return unique


_MODEL = None
_MODEL_PATH = ""
_MODEL_ERROR = ""
_MODEL_LOADED = False
_MODEL_LOCK = threading.Lock()


def _load_model():
    global _MODEL, _MODEL_PATH, _MODEL_ERROR, _MODEL_LOADED
    if _MODEL_LOADED:
        return _MODEL
    with _MODEL_LOCK:
        if _MODEL_LOADED:
            return _MODEL
        candidates = _candidate_paths()
        model_path = next((p for p in candidates if p.is_file()), None)
        if model_path is None:
            _MODEL_ERROR = (
                "classifier model file not found; looked in: "
                + ", ".join(str(p) for p in candidates)
            )
            _MODEL_LOADED = True
            return None
        try:
            import joblib
            _MODEL = joblib.load(str(model_path))
            _MODEL_PATH = str(model_path)
            _MODEL_ERROR = ""
        except Exception as e:  # missing sklearn/joblib or incompatible artifact
            _MODEL = None
            _MODEL_ERROR = f"{type(e).__name__}: {e}"
        _MODEL_LOADED = True
        return _MODEL


def model_status() -> dict:
    """Return availability/path/error info for UI and logs (loads model once)."""
    model = _load_model()
    return {"available": model is not None, "path": _MODEL_PATH, "error": _MODEL_ERROR}


def fast_triage(text: str) -> dict:
    """Classify cleaned text with the local sklearn pipeline.

    Returns ``{"label": str, "confidence": float, "probs": {label: float}}``.
    If the model/deps are missing or inference fails, returns a safe
    ``"unavailable"`` result so callers fall back to the LLM.
    """
    model = _load_model()
    if model is None:
        return {"label": "unavailable", "confidence": 0.0, "probs": {}}
    cleaned = clean_fb_post(text, strip_hashtags=True)
    if len(cleaned) < 3:
        # Mirror the training notebook's fallback for hashtag-only posts.
        fallback = clean_fb_post(text, strip_hashtags=False)
        if fallback:
            cleaned = fallback
    try:
        probs = model.predict_proba([cleaned])[0]
        classes = [str(c) for c in model.classes_]
        prob_map = {cls: round(float(p), 4) for cls, p in zip(classes, probs)}
        idx = int(probs.argmax())
        label = classes[idx]
        return {"label": label, "confidence": round(float(probs[idx]), 4), "probs": prob_map}
    except Exception as e:
        return {
            "label": "unavailable",
            "confidence": 0.0,
            "probs": {},
            "error": f"{type(e).__name__}: {e}",
        }


def should_skip_llm(triage: dict, threshold: float = NEUTRAL_SKIP_THRESHOLD) -> bool:
    """True when triage is a confident neutral prediction at/above ``threshold``."""
    try:
        conf = float(triage.get("confidence", 0.0) or 0.0)
    except (TypeError, ValueError):
        conf = 0.0
    return triage.get("label") == NEUTRAL_LABEL and conf >= float(threshold)
