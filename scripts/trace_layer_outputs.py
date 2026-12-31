import sys
from pathlib import Path
import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "app" / "backend"))
sys.path.insert(0, str(PROJECT_ROOT))

from app.backend.inference import ECGInferenceEngine, ORDERED_CLASSES

engine = ECGInferenceEngine()
model = engine.model

s = "sample_normal_sinus.csv"
path = PROJECT_ROOT / "app" / "sample_ecgs" / s
with open(path, "rb") as f:
    c = f.read()
sig, fs = engine.parse_uploaded_file(s, c)
norm_sig = engine.predict(sig, fs)["waveform_leads"]

# Now trace forward pass
from data.preprocess import resample_signal, bandpass_filter, fixed_length_window, normalize_per_lead

sig = resample_signal(sig, fs, 500.0)
sig = bandpass_filter(sig, 500.0, 0.5, 40.0)
sig = fixed_length_window(sig, 5000)
norm_sig = normalize_per_lead(sig)
x = torch.from_numpy(norm_sig).unsqueeze(0)

with torch.no_grad():
    feat_backbone = model.backbone(x)
    print("Backbone feat min/max/mean:", feat_backbone.min().item(), feat_backbone.max().item(), feat_backbone.mean().item())
    feat_adapter = model.adapter(feat_backbone)
    print("Adapter feat min/max/mean:", feat_adapter.min().item(), feat_adapter.max().item(), feat_adapter.mean().item())
    
    # Layer by layer in head
    h = feat_adapter
    for idx, layer in enumerate(model.head.net):
        h = layer(h)
        print(f"Head layer {idx} ({layer.__class__.__name__}) output mean:", h.mean().item(), "std:", h.std().item())
    
    logits = h[0]
    print("\nFinal Logits:")
    for name, logit in zip(ORDERED_CLASSES, logits):
        print(f"  {name:8s}: logit={logit.item():.4f} -> sigmoid={torch.sigmoid(logit).item():.4f}")
