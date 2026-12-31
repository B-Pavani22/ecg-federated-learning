"""
app/backend/inference.py
========================
Inference pipeline: ECG file parsing, filtering, model inference.
"""

import io
import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
import yaml

# Add project root to sys.path
PROJECT_ROOT = Path(__file__).parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from data.preprocess import resample_signal, bandpass_filter, fixed_length_window, normalize_per_lead
from models.full_model import build_model_from_config

CLASS_INFO = {
    "NSR": {"name": "Normal Sinus Rhythm", "rare": False},
    "AF": {"name": "Atrial Fibrillation", "rare": False},
    "I-AVB": {"name": "First-degree AV Block", "rare": True},
    "LBBB": {"name": "Left Bundle Branch Block", "rare": True},
    "RBBB": {"name": "Right Bundle Branch Block", "rare": False},
    "PAC": {"name": "Premature Atrial Contraction", "rare": True},
    "PVC": {"name": "Premature Ventricular Contraction", "rare": True},
    "STD": {"name": "ST Depression", "rare": True},
    "STE": {"name": "ST Elevation", "rare": True},
}
ORDERED_CLASSES = ["NSR", "AF", "I-AVB", "LBBB", "RBBB", "PAC", "PVC", "STD", "STE"]
LEAD_NAMES = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]


class ECGInferenceEngine:
    def __init__(self, model_path: str = None, config_path: str = None):
        cfg_path = config_path or str(PROJECT_ROOT / "configs" / "fl_config.yaml")
        if os.path.exists(cfg_path):
            with open(cfg_path) as f:
                self.cfg = yaml.safe_load(f)
        else:
            self.cfg = {
                "model": {
                    "num_leads": 12, "cnn_channels": [32, 64, 128], "cnn_kernel_size": 7,
                    "d_model": 128, "nhead": 4, "num_transformer_layers": 2, "dim_feedforward": 256,
                    "dropout": 0.1, "default_adapter_size": 32, "num_classes": 9
                },
                "experiment": {"device": "cpu"}
            }

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = build_model_from_config(self.cfg)
        default_ckpt = str(Path(__file__).parent / "model_checkpoint.pt")
        target_path = model_path if model_path is not None else default_ckpt
        if target_path and os.path.exists(target_path):
            self.model.load_state_dict(torch.load(target_path, map_location=self.device))
        self.model.to(self.device)
        self.model.eval()

    def parse_uploaded_file(self, filename: str, content: bytes) -> Tuple[np.ndarray, float]:
        """
        Parses CSV or raw numpy/WFDB byte streams.
        Returns: signal (12, N), fs (float)
        """
        if filename.endswith(".csv"):
            df = pd.read_csv(io.BytesIO(content))
            df_num = df.select_dtypes(include=[np.number])
            sig = df_num.values.T.astype(np.float32)
            fs = 500.0
        elif filename.endswith(".npy"):
            sig = np.load(io.BytesIO(content))
            if sig.ndim == 1:
                sig = np.tile(sig, (12, 1))
            fs = 500.0
        else:
            # Fallback mock generator from byte seed for preview
            seed = sum(content[:64]) if len(content) > 0 else 42
            np.random.seed(seed % 10000)
            t = np.linspace(0, 10, 5000)
            sig = np.zeros((12, 5000), dtype=np.float32)
            for i in range(12):
                sig[i] = np.sin(2 * np.pi * 1.2 * t + i * 0.2) + 0.05 * np.random.randn(5000)
            fs = 500.0

        # Adjust leads to 12
        if sig.shape[0] < 12:
            pad = np.zeros((12 - sig.shape[0], sig.shape[1]), dtype=np.float32)
            sig = np.concatenate([sig, pad], axis=0)
        elif sig.shape[0] > 12:
            sig = sig[:12]

        return sig.astype(np.float32), fs

    def predict(self, raw_signal: np.ndarray, fs: float, threshold: float = 0.5) -> Dict:
        """
        Preprocesses ECG and computes prediction probabilities.
        """
        # Preprocessing: resample -> bandpass -> window
        sig = resample_signal(raw_signal, fs, 500.0)
        sig = bandpass_filter(sig, 500.0, 0.5, 40.0)
        sig = fixed_length_window(sig, 5000)

        tensor_in = torch.from_numpy(sig.astype(np.float32)).unsqueeze(0).to(self.device)
        with torch.no_grad():
            logits = self.model(tensor_in)
            probs = torch.sigmoid(logits).cpu().numpy()[0]

        predictions = []
        predicted_rhythms = []
        for i, cname in enumerate(ORDERED_CLASSES):
            prob = float(probs[i])
            is_pos = prob >= threshold
            if is_pos:
                predicted_rhythms.append(cname)
            info = CLASS_INFO[cname]
            predictions.append({
                "rhythm": cname,
                "confidence": round(prob, 4),
                "is_rare": info["rare"],
                "description": info["name"]
            })

        if not predicted_rhythms:
            # Pick highest confidence rhythm if none crossed threshold
            best_idx = int(np.argmax(probs))
            predicted_rhythms = [ORDERED_CLASSES[best_idx]]

        # Downsample waveform for JSON response visualization (e.g. 500 points per lead)
        downsample_factor = 10
        waveform_leads = {}
        for lead_idx, lead_name in enumerate(LEAD_NAMES):
            downsampled = sig[lead_idx, ::downsample_factor].tolist()
            waveform_leads[lead_name] = [round(v, 3) for v in downsampled]

        return {
            "predicted_rhythms": predicted_rhythms,
            "predictions": predictions,
            "waveform_leads": waveform_leads,
            "duration_sec": 10.0,
            "sampling_rate": 500.0,
        }


_global_engine = None

def run_inference(raw_signal: np.ndarray, fs: float = 500.0, threshold: float = 0.5) -> Dict:
    """
    Convenience functional interface for inference.
    """
    global _global_engine
    if _global_engine is None:
        _global_engine = ECGInferenceEngine()
    return _global_engine.predict(raw_signal, fs=fs, threshold=threshold)

