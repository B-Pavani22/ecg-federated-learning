import sys
from pathlib import Path
import torch
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "app" / "backend"))
sys.path.insert(0, str(PROJECT_ROOT))

from app.backend.inference import ECGInferenceEngine, ORDERED_CLASSES

engine = ECGInferenceEngine()
print("Model head bias:")
bias = engine.model.head.net[4].bias.data.numpy()
for name, b in zip(ORDERED_CLASSES, bias):
    print(f"  {name:8s}: {b:.4f}")

print("\nSample predictions:")
samples = ["sample_normal_sinus.csv", "sample_pvc_arrhythmia.csv", "sample_atrial_fibrillation.csv"]
for s in samples:
    path = PROJECT_ROOT / "app" / "sample_ecgs" / s
    with open(path, "rb") as f:
        c = f.read()
    sig, fs = engine.parse_uploaded_file(s, c)
    res = engine.predict(sig, fs, threshold=0.5)
    print(f"\n[{s}] -> Predicted: {res['predicted_rhythms']}")
    for p in res['predictions']:
        print(f"  {p['rhythm']:8s}: {p['confidence']:.4f}")
