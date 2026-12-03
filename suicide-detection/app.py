"""Minimal Flask API and web page for the suicide-risk classifier.

Run from the repository root:  python suicide-detection/app.py
"""
import sys
from pathlib import Path

from flask import Flask, jsonify, render_template, request

# Reuse the shared prediction code in the repository root.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import predictor  # noqa: E402

app = Flask(__name__)
model, info = predictor.load_artifacts()
THRESHOLD = predictor.recommended_threshold(info)


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    text = (request.form.get("text") or "").strip()
    if not text:
        return jsonify({"error": "Please provide some text."}), 400

    prob = float(predictor.predict_proba(model, [text])[0])
    is_risk = prob >= THRESHOLD
    return jsonify({
        "result": "Suicide" if is_risk else "Non-suicide",
        "probability": prob,
        "confidence": prob if is_risk else 1 - prob,
    })


if __name__ == "__main__":
    app.run(debug=False)
