"""Load the trained model and score text for suicide risk.

Shared by the Streamlit app (streamlit_app.py) and the Flask app (suicide-detection/app.py).
The model is produced by train.py and takes raw text: preprocessing is built into it.
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Iterable

import numpy as np

MODEL_DIR = Path(__file__).resolve().parent / "models"
MODEL_PATH = MODEL_DIR / "suicide_bilstm.keras"
METRICS_PATH = MODEL_DIR / "metrics.json"

DEFAULT_THRESHOLD = 0.5


def clean(text: str) -> str:
    """Same cleaning as train.py."""
    text = str(text).lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def load_artifacts():
    """Return (model, info). `info` holds the training settings and test metrics."""
    import keras  # Keras 3, bundled with TensorFlow >= 2.16

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            f"{MODEL_PATH.name} not found. Train it first: python train.py --data Suicide_Detection.csv")
    model = keras.models.load_model(MODEL_PATH)
    info = json.loads(METRICS_PATH.read_text()) if METRICS_PATH.exists() else {}
    return model, info


def recommended_threshold(info: dict) -> float:
    return float(info.get("test_metrics", {}).get("threshold", DEFAULT_THRESHOLD))


def max_len(info: dict) -> int:
    return int(info.get("max_len", 200))


def predict_proba(model, texts: Iterable[str], batch_size: int = 256) -> np.ndarray:
    """Probability (0 to 1) that each text shows signs of suicidal ideation."""
    texts = [clean("" if t is None else t) for t in texts]
    if not texts:
        return np.array([], dtype=float)
    x = np.array(texts, dtype=object).reshape(-1, 1)
    return model.predict(x, batch_size=batch_size, verbose=0).ravel().astype(float)


def label(prob: float, threshold: float = DEFAULT_THRESHOLD) -> str:
    return "At risk" if prob >= threshold else "Not at risk"


def vocabulary_coverage(model, text: str, limit: int = 200) -> dict:
    """How much of the text the model actually 'sees' (known words, truncation)."""
    vectorizer = model.get_layer("text_vectorization")
    ids = vectorizer(np.array([clean(text)], dtype=object)).numpy()[0]
    vocab_size = len(vectorizer.get_vocabulary())
    words = re.findall(r"\S+", clean(text))
    ids = ids[ids != 0]                      # drop padding
    unknown = int((ids == 1).sum())          # index 1 is [UNK]
    return {
        "tokens": int(len(ids)),
        "known": int(len(ids) - unknown),
        "unknown": unknown,
        "vocab_size": vocab_size,
        "truncated": len(words) > limit,
    }


def model_summary(model) -> str:
    lines: list[str] = []
    model.summary(print_fn=lambda line, **_: lines.append(line))
    return "\n".join(lines)
