"""
scripts/generate_synthetic_data.py
==================================
Generates realistic, physiologically distinct synthetic 12-lead ECG datasets
with long-tailed class distributions for Hospital A, B, and C.
"""

import argparse
import json
import logging
from pathlib import Path
import numpy as np

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("generate_synthetic_data")

CLASS_NAMES = ["NSR", "AF", "I-AVB", "LBBB", "RBBB", "PAC", "PVC", "STD", "STE"]

CLIENT_DISTRIBUTIONS = {
    "hospital_a": {
        "name": "PTB-XL (General Cardiology)",
        "class_probs": [0.45, 0.15, 0.04, 0.03, 0.12, 0.06, 0.08, 0.04, 0.03],
    },
    "hospital_b": {
        "name": "CPSC 2018 (Arrhythmia Specialist)",
        "class_probs": [0.20, 0.35, 0.02, 0.05, 0.15, 0.08, 0.10, 0.03, 0.02],
    },
    "hospital_c": {
        "name": "Georgia (Emergency & Ischemic Skew)",
        "class_probs": [0.30, 0.10, 0.03, 0.04, 0.08, 0.05, 0.08, 0.18, 0.14],
    },
}

LEAD_PROJECTIONS = [
    {"gain": 0.70, "invert": False},  # I
    {"gain": 1.00, "invert": False},  # II
    {"gain": 0.50, "invert": False},  # III
    {"gain": 0.85, "invert": True},   # aVR (inverted)
    {"gain": 0.40, "invert": False},  # aVL
    {"gain": 0.80, "invert": False},  # aVF
    {"gain": 0.30, "invert": False},  # V1
    {"gain": 0.55, "invert": False},  # V2
    {"gain": 0.80, "invert": False},  # V3
    {"gain": 1.10, "invert": False},  # V4
    {"gain": 1.25, "invert": False},  # V5
    {"gain": 0.95, "invert": False},  # V6
]


def build_beat(condition: str, fs: float = 500.0) -> np.ndarray:
    if condition == "PVC":
        n = int(0.9 * fs)
        t = np.linspace(0, 0.9, n, endpoint=False)
        qrs = 1.8 * np.exp(-((t - 0.25) ** 2) / (2 * (0.045 ** 2))) - 0.4 * np.exp(-((t - 0.32) ** 2) / (2 * (0.035 ** 2)))
        t_wave = -0.65 * np.exp(-((t - 0.55) ** 2) / (2 * (0.08 ** 2)))
        return (qrs + t_wave).astype(np.float32)
    elif condition == "AF":
        n = int(0.55 * fs)
        t = np.linspace(0, 0.55, n, endpoint=False)
        q = -0.08 * np.exp(-((t - 0.14) ** 2) / (2 * (0.008 ** 2)))
        r = 1.15 * np.exp(-((t - 0.15) ** 2) / (2 * (0.012 ** 2)))
        s = -0.20 * np.exp(-((t - 0.16) ** 2) / (2 * (0.010 ** 2)))
        t_wave = 0.25 * np.exp(-((t - 0.32) ** 2) / (2 * (0.05 ** 2)))
        return (q + r + s + t_wave).astype(np.float32)
    elif condition == "LBBB":
        n = int(0.85 * fs)
        t = np.linspace(0, 0.85, n, endpoint=False)
        p = 0.12 * np.exp(-((t - 0.15) ** 2) / (2 * (0.025 ** 2)))
        # Wide notched QRS
        qrs = 1.4 * np.exp(-((t - 0.32) ** 2) / (2 * (0.035 ** 2))) + 0.9 * np.exp(-((t - 0.36) ** 2) / (2 * (0.025 ** 2)))
        t_wave = -0.4 * np.exp(-((t - 0.55) ** 2) / (2 * (0.06 ** 2)))
        return (p + qrs + t_wave).astype(np.float32)
    elif condition == "STE":
        # ST elevation
        n = int(0.8 * fs)
        t = np.linspace(0, 0.8, n, endpoint=False)
        p = 0.15 * np.exp(-((t - 0.15) ** 2) / (2 * (0.025 ** 2)))
        qrs = 1.2 * np.exp(-((t - 0.30) ** 2) / (2 * (0.012 ** 2))) - 0.2 * np.exp(-((t - 0.32) ** 2) / (2 * (0.010 ** 2)))
        st = 0.45 * np.exp(-((t - 0.40) ** 2) / (2 * (0.06 ** 2)))
        t_wave = 0.5 * np.exp(-((t - 0.52) ** 2) / (2 * (0.05 ** 2)))
        return (p + qrs + st + t_wave).astype(np.float32)
    elif condition == "STD":
        # ST depression
        n = int(0.8 * fs)
        t = np.linspace(0, 0.8, n, endpoint=False)
        p = 0.15 * np.exp(-((t - 0.15) ** 2) / (2 * (0.025 ** 2)))
        qrs = 1.2 * np.exp(-((t - 0.30) ** 2) / (2 * (0.012 ** 2))) - 0.2 * np.exp(-((t - 0.32) ** 2) / (2 * (0.010 ** 2)))
        st = -0.35 * np.exp(-((t - 0.40) ** 2) / (2 * (0.05 ** 2)))
        t_wave = 0.2 * np.exp(-((t - 0.52) ** 2) / (2 * (0.05 ** 2)))
        return (p + qrs + st + t_wave).astype(np.float32)
    else:
        # Normal Sinus Rhythm (or I-AVB, RBBB, PAC)
        n = int(0.8 * fs)
        t = np.linspace(0, 0.8, n, endpoint=False)
        p_offset = 0.12 if condition != "I-AVB" else 0.08
        p = 0.15 * np.exp(-((t - p_offset) ** 2) / (2 * (0.025 ** 2)))
        q = -0.10 * np.exp(-((t - 0.28) ** 2) / (2 * (0.008 ** 2)))
        r = 1.20 * np.exp(-((t - 0.30) ** 2) / (2 * (0.012 ** 2)))
        s = -0.25 * np.exp(-((t - 0.32) ** 2) / (2 * (0.010 ** 2)))
        t_wave = 0.30 * np.exp(-((t - 0.50) ** 2) / (2 * (0.055 ** 2)))
        return (p + q + r + s + t_wave).astype(np.float32)


def generate_synthetic_record(primary_condition: str, sample_rate: float = 500.0, duration_sec: float = 10.0) -> np.ndarray:
    n_samples = int(sample_rate * duration_sec)
    master = np.zeros(n_samples + 1000, dtype=np.float32)

    if primary_condition == "AF":
        # Baseline f-waves + irregular R-R
        t_all = np.linspace(0, (n_samples + 1000) / sample_rate, n_samples + 1000)
        master += 0.07 * np.sin(2 * np.pi * 6.2 * t_all) + 0.04 * np.sin(2 * np.pi * 8.0 * t_all)
        curr = 30
        while curr < n_samples:
            beat = build_beat("AF", sample_rate)
            end = min(curr + len(beat), len(master))
            master[curr:end] += beat[:end - curr]
            curr += int(np.random.uniform(0.38, 0.65) * sample_rate)
    elif primary_condition == "PVC":
        curr = 40
        beat_idx = 0
        while curr < n_samples:
            beat_idx += 1
            if beat_idx in [3, 7, 11]:
                beat = build_beat("PVC", sample_rate)
                end = min(curr + len(beat), len(master))
                master[curr:end] += beat[:end - curr]
                curr += int(1.15 * sample_rate)
            else:
                beat = build_beat("NSR", sample_rate)
                end = min(curr + len(beat), len(master))
                master[curr:end] += beat[:end - curr]
                curr += int(0.82 * sample_rate)
    else:
        curr = 40
        rr = int(np.random.uniform(0.75, 0.90) * sample_rate)
        while curr < n_samples:
            beat = build_beat(primary_condition, sample_rate)
            end = min(curr + len(beat), len(master))
            master[curr:end] += beat[:end - curr]
            curr += rr

    master = master[:n_samples]

    leads = np.zeros((12, n_samples), dtype=np.float32)
    for i in range(12):
        proj = LEAD_PROJECTIONS[i]
        wave = master * proj["gain"]
        if proj["invert"]:
            wave = -wave
        noise = 0.02 * np.random.randn(n_samples)
        leads[i] = (wave + noise).astype(np.float32)

    return leads


def generate_client_dataset(
    hospital_id: str,
    n_records: int,
    output_dir: Path,
    seed: int = 42
):
    np.random.seed(seed)
    client_info = CLIENT_DISTRIBUTIONS[hospital_id]
    probs = np.array(client_info["class_probs"])
    probs = probs / probs.sum()

    out_hospital_dir = output_dir / hospital_id
    out_hospital_dir.mkdir(parents=True, exist_ok=True)

    signals_list = []
    labels_list = []
    record_ids = []

    for i in range(n_records):
        rec_id = f"{hospital_id.upper()}_{i:05d}"
        primary_cls = np.random.choice(len(probs), p=probs)
        primary_condition = CLASS_NAMES[primary_cls]
        
        sig = generate_synthetic_record(primary_condition)
        label_vec = np.zeros(len(probs), dtype=np.float32)
        label_vec[primary_cls] = 1.0

        if np.random.rand() < 0.15:
            secondary_cls = np.random.choice(len(probs), p=probs)
            label_vec[secondary_cls] = 1.0

        signals_list.append(sig)
        labels_list.append(label_vec)
        record_ids.append(rec_id)

    signals_arr = np.stack(signals_list, axis=0)  # (N, 12, 5000)
    labels_arr = np.stack(labels_list, axis=0)   # (N, 9)
    ids_arr = np.array(record_ids)

    np.save(out_hospital_dir / "signals.npy", signals_arr)
    np.save(out_hospital_dir / "labels.npy", labels_arr)
    np.save(out_hospital_dir / "record_ids.npy", ids_arr)

    n = len(signals_arr)
    indices = np.random.permutation(n)
    n_train = int(0.70 * n)
    n_val = int(0.15 * n)

    split_idx = {
        "train": indices[:n_train].tolist(),
        "val": indices[n_train:n_train + n_val].tolist(),
        "test": indices[n_train + n_val:].tolist(),
    }
    with open(out_hospital_dir / "split_idx.json", "w") as f:
        json.dump(split_idx, f, indent=2)

    log.info(
        "Generated %d records for %s (%s): train=%d, val=%d, test=%d",
        n_records, hospital_id, client_info["name"],
        len(split_idx["train"]), len(split_idx["val"]), len(split_idx["test"])
    )


def main():
    parser = argparse.ArgumentParser(description="Generate synthetic multi-hospital ECG datasets")
    parser.add_argument("--records_per_client", type=int, default=300)
    parser.add_argument("--output_dir", default="data/processed")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    project_root = Path(__file__).parent.parent
    output_dir = project_root / args.output_dir

    for hid in CLIENT_DISTRIBUTIONS:
        generate_client_dataset(hid, args.records_per_client, output_dir, seed=args.seed)

    print("All multi-hospital synthetic datasets regenerated with distinctive morphologies.")


if __name__ == "__main__":
    main()
