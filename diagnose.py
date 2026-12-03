"""Find which tokenizer + padding combination matches how the model was trained.

Run:  python diagnose.py
"""
import pickle
from pathlib import Path

import keras
import numpy as np
from keras.utils import pad_sequences

ROOT = Path(__file__).resolve().parent / "suicide-detection"
model = keras.models.load_model(ROOT / "suicide_detection_model.h5", compile=False)

AT_RISK = [
    "I feel hopeless and don't see the point in living anymore.",
    "I want to kill myself, I can't do this anymore.",
    "Nobody would even notice if I was gone. I'm going to end it tonight.",
    "I wrote my goodbye letters. I'm tired of being alive.",
]
NOT_AT_RISK = [
    "Had a long day at work but dinner with friends really helped.",
    "Just finished a 10k run, new personal best!",
    "Can anyone recommend a good book for a long flight?",
    "Our team won the match today, what a game.",
]

print(f"{'tokenizer':<20}{'padding':<9}{'at-risk avg':>12}{'safe avg':>10}{'gap':>8}")
best = None
for tok_file in ["tokenizer.pkl", "tokenizer_alt.pkl"]:
    with open(ROOT / tok_file, "rb") as fh:
        tok = pickle.load(fh)
    for padding in ["pre", "post"]:
        def score(texts):
            x = pad_sequences(tok.texts_to_sequences(texts), maxlen=200,
                              padding=padding, truncating=padding)
            return model.predict(x, verbose=0).ravel()
        risk, safe = score(AT_RISK), score(NOT_AT_RISK)
        gap = risk.mean() - safe.mean()
        print(f"{tok_file:<20}{padding:<9}{risk.mean():>12.3f}{safe.mean():>10.3f}{gap:>8.3f}")
        if best is None or abs(gap) > abs(best[2]):
            best = (tok_file, padding, gap)

print("\nBest separation:", best)
if best[2] < 0:
    print("Note: the gap is negative, so the model's output may mean 'NOT at risk' (labels flipped).")
