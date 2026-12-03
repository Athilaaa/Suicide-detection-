"""Check whether the model's weights load correctly, and what it outputs for any input.

Run:  python diagnose2.py
"""
from pathlib import Path

import h5py
import keras
import numpy as np

PATH = Path(__file__).resolve().parent / "suicide-detection" / "suicide_detection_model.h5"

print("=== Weights stored in the .h5 file ===")
stored = {}
with h5py.File(PATH, "r") as f:
    print("keras_version:", f.attrs.get("keras_version"), "| backend:", f.attrs.get("backend"))
    def visit(name, obj):
        if isinstance(obj, h5py.Dataset) and name.startswith("model_weights"):
            a = obj[()]
            stored[name] = a
            print(f"{name:<75} {str(a.shape):<14} mean={a.mean():+.4f} std={a.std():.4f}")
    f.visititems(visit)

print("\n=== Weights Keras actually loaded ===")
model = keras.models.load_model(PATH, compile=False)
for layer in model.layers:
    for w in layer.weights:
        a = w.numpy()
        print(f"{layer.name + '/' + w.name:<45} {str(a.shape):<14} mean={a.mean():+.4f} std={a.std():.4f}")

print("\n=== Output layer ===")
dense = model.layers[-1]
kernel, bias = dense.get_weights()
print("bias:", bias, "| kernel mean:", kernel.mean(), "| kernel min/max:", kernel.min(), kernel.max())

print("\n=== Raw scores (before sigmoid) for different inputs ===")
pre_dense = keras.Model(model.inputs, model.layers[-2].output)
rng = np.random.default_rng(0)
tests = {
    "all zeros": np.zeros((1, 200), dtype="int32"),
    "random words": rng.integers(1, 10000, size=(1, 200)).astype("int32"),
    "random words, pre-padded": np.concatenate(
        [np.zeros((1, 180), "int32"), rng.integers(1, 10000, size=(1, 20)).astype("int32")], axis=1),
}
for name, x in tests.items():
    h = pre_dense.predict(x, verbose=0)
    logit = float(h @ kernel + bias)
    print(f"{name:<26} logit={logit:+.3f}  probability={1 / (1 + np.exp(-logit)):.6f}")
