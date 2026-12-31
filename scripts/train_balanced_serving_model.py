import sys
from pathlib import Path
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, ConcatDataset
import yaml
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "app" / "backend"))
sys.path.insert(0, str(PROJECT_ROOT))

from data.dataset import ECGDataset
from models.full_model import build_model_from_config
from app.backend.inference import ORDERED_CLASSES

cfg_path = PROJECT_ROOT / "configs" / "fl_config.yaml"
with open(cfg_path) as f:
    cfg = yaml.safe_load(f)

device = torch.device("cpu")
hospitals = ["hospital_a", "hospital_b", "hospital_c"]
train_datasets = [ECGDataset(PROJECT_ROOT / "data" / "processed" / hid, split="train") for hid in hospitals]
train_loader = DataLoader(ConcatDataset(train_datasets), batch_size=32, shuffle=True)

model = build_model_from_config(cfg, hospital_id="hospital_a").to(device)

# Equal positive weights - no single class inflation
criterion = nn.BCEWithLogitsLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

print("Training for 15 epochs with calibrated objective...")
for epoch in range(1, 16):
    model.train()
    total_loss = 0.0
    for x, y in train_loader:
        optimizer.zero_grad()
        logits = model(x)
        loss = criterion(logits, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_loss += loss.item()
    if epoch % 3 == 0 or epoch == 15:
        print(f"Epoch {epoch:02d} | Loss: {total_loss/len(train_loader):.4f}")

# Save
torch.save(model.state_dict(), PROJECT_ROOT / "app" / "backend" / "model_checkpoint.pt")
print("Saved newly balanced weights.")

# Test on all 3 sample files
from app.backend.inference import ECGInferenceEngine
engine = ECGInferenceEngine()

print("\n--- Testing on Sample ECG Files ---")
for s in ["sample_normal_sinus.csv", "sample_pvc_arrhythmia.csv", "sample_atrial_fibrillation.csv"]:
    p = PROJECT_ROOT / "app" / "sample_ecgs" / s
    with open(p, "rb") as f:
        c = f.read()
    sig, fs = engine.parse_uploaded_file(s, c)
    res = engine.predict(sig, fs, threshold=0.35)
    print(f"\n[{s}]")
    print(f"  Predicted: {res['predicted_rhythms']}")
    top3 = sorted(res['predictions'], key=lambda x: x['confidence'], reverse=True)[:4]
    print(f"  Top Confidences: {[(x['rhythm'], round(x['confidence'], 3)) for x in top3]}")
