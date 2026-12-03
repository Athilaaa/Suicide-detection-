"""Train the BiLSTM suicide-risk classifier and save it with its test metrics.

Dataset: Kaggle "Suicide and Depression Detection" (Suicide_Detection.csv),
         columns `text` and `class` with values `suicide` / `non-suicide`.

Run:   python train.py --data Suicide_Detection.csv
Fast:  python train.py --data Suicide_Detection.csv --sample 30000 --epochs 2

Outputs (in models/):
  suicide_bilstm.keras   model with text preprocessing built in (takes raw strings)
  metrics.json           settings, test metrics, confusion matrix, chosen threshold
"""
from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd
import keras
from keras import layers
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score)
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight

OUT_DIR = Path(__file__).resolve().parent / "models"
SEED = 42


def load_data(path: str, sample: int | None) -> pd.DataFrame:
    df = pd.read_csv(path)
    text_col = next(c for c in df.columns if c.lower() in ("text", "post", "content"))
    label_col = next(c for c in df.columns if c.lower() in ("class", "label", "target"))
    df = df[[text_col, label_col]].dropna()
    df.columns = ["text", "label"]
    labels = df["label"].astype(str).str.strip().str.lower()
    positive = {"suicide", "suicidal", "1", "true", "yes"}
    df["y"] = labels.isin(positive).astype(int)
    df["text"] = df["text"].astype(str).map(clean)
    df = df[df["text"].str.len() > 0].drop_duplicates("text")
    if sample and sample < len(df):
        df, _ = train_test_split(df, train_size=sample, stratify=df["y"], random_state=SEED)
    print(f"Loaded {len(df):,} posts | at-risk share: {df['y'].mean():.1%}")
    return df.reset_index(drop=True)


def clean(text: str) -> str:
    text = text.lower()
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)
    text = re.sub(r"\s+", " ", text)
    return text.strip()


def build_model(train_texts, vocab_size: int, max_len: int) -> keras.Model:
    vectorizer = layers.TextVectorization(max_tokens=vocab_size, output_sequence_length=max_len,
                                          name="text_vectorization")
    vectorizer.adapt(train_texts, batch_size=1024)

    inputs = keras.Input(shape=(1,), dtype="string", name="text")
    x = vectorizer(inputs)
    x = layers.Embedding(vocab_size, 128, mask_zero=True, name="embedding")(x)  # ignore padding
    x = layers.Bidirectional(layers.LSTM(64, return_sequences=True), name="bilstm_1")(x)
    x = layers.Dropout(0.3)(x)
    x = layers.Bidirectional(layers.LSTM(32), name="bilstm_2")(x)
    x = layers.Dropout(0.3)(x)
    outputs = layers.Dense(1, activation="sigmoid", name="risk")(x)

    model = keras.Model(inputs, outputs, name="suicide_bilstm")
    model.compile(optimizer=keras.optimizers.Adam(1e-3), loss="binary_crossentropy",
                  metrics=["accuracy", keras.metrics.AUC(name="auc"),
                           keras.metrics.Recall(name="recall")])
    return model


def as_input(texts) -> np.ndarray:
    return np.array(list(texts), dtype=object).reshape(-1, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="Path to Suicide_Detection.csv")
    ap.add_argument("--sample", type=int, default=60000, help="Rows to use (0 = all)")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--vocab", type=int, default=20000)
    ap.add_argument("--max-len", type=int, default=200)
    ap.add_argument("--batch", type=int, default=128)
    args = ap.parse_args()

    keras.utils.set_random_seed(SEED)
    df = load_data(args.data, args.sample or None)

    train_df, test_df = train_test_split(df, test_size=0.15, stratify=df["y"], random_state=SEED)
    train_df, val_df = train_test_split(train_df, test_size=0.15, stratify=train_df["y"],
                                        random_state=SEED)
    print(f"train {len(train_df):,} | val {len(val_df):,} | test {len(test_df):,}")

    model = build_model(train_df["text"].values, args.vocab, args.max_len)
    model.summary()

    weights = compute_class_weight("balanced", classes=np.array([0, 1]), y=train_df["y"])
    start = time.time()
    model.fit(
        as_input(train_df["text"]), train_df["y"].values,
        validation_data=(as_input(val_df["text"]), val_df["y"].values),
        epochs=args.epochs, batch_size=args.batch,
        class_weight={0: float(weights[0]), 1: float(weights[1])},
        callbacks=[keras.callbacks.EarlyStopping(monitor="val_auc", mode="max", patience=1,
                                                 restore_best_weights=True)],
    )
    minutes = (time.time() - start) / 60

    # Pick the threshold on validation data: highest F1 while keeping recall >= 0.90.
    val_prob = model.predict(as_input(val_df["text"]), batch_size=512, verbose=0).ravel()
    best_t, best_f1 = 0.5, -1.0
    for t in np.arange(0.05, 0.96, 0.01):
        pred = (val_prob >= t).astype(int)
        if recall_score(val_df["y"], pred) >= 0.90:
            f1 = f1_score(val_df["y"], pred)
            if f1 > best_f1:
                best_t, best_f1 = float(round(t, 2)), f1

    test_prob = model.predict(as_input(test_df["text"]), batch_size=512, verbose=0).ravel()
    test_pred = (test_prob >= best_t).astype(int)
    y = test_df["y"].values
    tn, fp, fn, tp = confusion_matrix(y, test_pred).ravel()
    metrics = {
        "threshold": best_t,
        "accuracy": accuracy_score(y, test_pred),
        "precision": precision_score(y, test_pred),
        "recall": recall_score(y, test_pred),
        "f1": f1_score(y, test_pred),
        "roc_auc": roc_auc_score(y, test_prob),
        "confusion_matrix": {"tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp)},
    }

    # Sanity check: the model must react to its input.
    probes = ["I feel hopeless and don't see the point in living anymore.",
              "Just finished a 10k run, new personal best!"]
    probe_prob = model.predict(as_input(map(clean, probes)), verbose=0).ravel()
    print("\nSanity check:")
    for text, p in zip(probes, probe_prob):
        print(f"  {p:6.1%}  {text}")
    if abs(probe_prob[0] - probe_prob[1]) < 0.2:
        print("  WARNING: the model barely separates these examples; check the data and labels.")

    OUT_DIR.mkdir(exist_ok=True)
    model.save(OUT_DIR / "suicide_bilstm.keras")
    info = {
        "dataset": Path(args.data).name,
        "rows_used": len(df), "train": len(train_df), "val": len(val_df), "test": len(test_df),
        "positive_share": float(df["y"].mean()),
        "vocab_size": args.vocab, "max_len": args.max_len, "epochs_requested": args.epochs,
        "training_minutes": round(minutes, 1),
        "test_metrics": {k: (round(float(v), 4) if isinstance(v, (float, np.floating)) else v)
                         for k, v in metrics.items()},
    }
    (OUT_DIR / "metrics.json").write_text(json.dumps(info, indent=2))
    print("\nTest metrics:", json.dumps(info["test_metrics"], indent=2))
    print(f"Saved model and metrics to {OUT_DIR}")


if __name__ == "__main__":
    main()
