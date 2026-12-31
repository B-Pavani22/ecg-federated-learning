"""
preprocess.py
=============
Preprocessing pipeline for all hospital ECG datasets.

Steps per record:
  1. Resample to target_fs (default 500 Hz)
  2. Band-pass filter (0.5–40 Hz, Butterworth 4th order)
  3. Baseline wander removal (high-pass at 0.5 Hz)
  4. Fixed-length windowing (10 s → 5000 samples)
  5. Per-lead z-score normalization
  6. Multi-label target vector

Outputs per client:
  data/processed/hospital_X/
    signals.npy    – float32 (N, 12, 5000)
    labels.npy     – float32 (N, 9)
    record_ids.npy – str     (N,)
    split_idx.json – {train, val, test} indices

Also produces:
  data/processed/hospital_X/class_distribution.csv
  data/processed/hospital_X/class_distribution.png
"""

import argparse
import json
import logging
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from scipy import signal as scipy_signal
from sklearn.model_selection import train_test_split
from tqdm import tqdm

# Local imports
sys.path.insert(0, str(Path(__file__).parent.parent))
from data.loader import load_hospital_data
from data.label_mapper import LabelMapper

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s – %(message)s",
)
log = logging.getLogger("preprocess")


# ─────────────────────────── Signal processing ───────────────────────────────

def resample_signal(sig: np.ndarray, orig_fs: float, target_fs: float) -> np.ndarray:
    """Resample (n_leads, n_samples) from orig_fs to target_fs."""
    if abs(orig_fs - target_fs) < 1.0:
        return sig
    n_target = int(sig.shape[1] * target_fs / orig_fs)
    resampled = scipy_signal.resample(sig, n_target, axis=1)
    return resampled.astype(np.float32)


def bandpass_filter(
    sig: np.ndarray, fs: float, low: float = 0.5, high: float = 40.0, order: int = 4
) -> np.ndarray:
    """
    Zero-phase 4th-order Butterworth band-pass filter applied per lead.
    Removes baseline wander (<0.5 Hz) and high-freq noise (>40 Hz).
    Uses sosfiltfilt for numerical stability.
    """
    nyq = fs / 2.0
    low_norm = low / nyq
    high_norm = min(high, nyq * 0.99) / nyq  # clip to avoid instability
    sos = scipy_signal.butter(order, [low_norm, high_norm], btype="band", output="sos")
    filtered = scipy_signal.sosfiltfilt(sos, sig, axis=1)
    return filtered.astype(np.float32)


def fixed_length_window(sig: np.ndarray, target_len: int) -> np.ndarray:
    """
    Trim or zero-pad (n_leads, n_samples) → (n_leads, target_len).
    Trimming: take the central window to avoid start/end artifacts.
    """
    n_leads, n_samples = sig.shape
    if n_samples >= target_len:
        start = (n_samples - target_len) // 2
        return sig[:, start : start + target_len]
    else:
        # Zero-pad symmetrically
        pad_total = target_len - n_samples
        pad_left = pad_total // 2
        pad_right = pad_total - pad_left
        return np.pad(sig, ((0, 0), (pad_left, pad_right)), mode="constant")


def normalize_per_lead(sig: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Z-score normalization per lead independently."""
    mean = sig.mean(axis=1, keepdims=True)
    std = sig.std(axis=1, keepdims=True)
    return ((sig - mean) / (std + eps)).astype(np.float32)


def preprocess_record(
    signal: np.ndarray,
    fs: float,
    target_fs: float,
    target_len: int,
    bp_low: float,
    bp_high: float,
    n_leads: int = 12,
) -> np.ndarray:
    """
    Full preprocessing pipeline for one record.
    Returns ndarray of shape (n_leads, target_len) or None on failure.
    """
    try:
        sig = signal.copy()

        # Pad/trim to exactly n_leads
        if sig.shape[0] < n_leads:
            pad = np.zeros((n_leads - sig.shape[0], sig.shape[1]), dtype=np.float32)
            sig = np.concatenate([sig, pad], axis=0)
        elif sig.shape[0] > n_leads:
            sig = sig[:n_leads]

        # Skip very short signals (less than 2 s)
        if sig.shape[1] < 2 * fs:
            return None

        sig = resample_signal(sig, fs, target_fs)
        sig = bandpass_filter(sig, target_fs, bp_low, bp_high)
        sig = fixed_length_window(sig, target_len)
        sig = normalize_per_lead(sig)
        return sig
    except Exception as e:
        log.warning("Preprocessing failed: %s", e)
        return None


# ─────────────────────────── Split helpers ───────────────────────────────────

def stratified_split(
    n: int,
    labels: np.ndarray,
    val_frac: float,
    test_frac: float,
    random_state: int = 42,
) -> dict:
    """
    Stratified train/val/test split using the first non-zero label per record
    as the stratification key (multi-label approximation).
    Returns dict with 'train', 'val', 'test' index arrays.
    """
    indices = np.arange(n)
    # Primary class = first positive label; "0" for all-negative records
    primary_class = np.argmax(labels, axis=1)
    # Suppress rare classes with <2 samples
    class_counts = np.bincount(primary_class, minlength=labels.shape[1])
    strat = np.where(class_counts[primary_class] >= 2, primary_class, -1)

    try:
        idx_trainval, idx_test = train_test_split(
            indices,
            test_size=test_frac,
            stratify=strat,
            random_state=random_state,
        )
        strat_trainval = strat[idx_trainval]
        # Re-suppress for val split
        counts_tv = np.bincount(strat_trainval[strat_trainval >= 0],
                                minlength=labels.shape[1])
        strat_tv2 = np.where(
            (strat_trainval >= 0) & (counts_tv[strat_trainval.clip(0)] >= 2),
            strat_trainval, -1
        )
        val_frac_adj = val_frac / (1.0 - test_frac)
        idx_train, idx_val = train_test_split(
            idx_trainval,
            test_size=val_frac_adj,
            stratify=strat_tv2,
            random_state=random_state,
        )
    except ValueError:
        # Fallback: random split without stratification (small datasets)
        log.warning("Stratification failed, using random split.")
        idx_trainval, idx_test = train_test_split(indices, test_size=test_frac,
                                                   random_state=random_state)
        idx_train, idx_val = train_test_split(idx_trainval,
                                              test_size=val_frac / (1 - test_frac),
                                              random_state=random_state)

    return {
        "train": idx_train.tolist(),
        "val": idx_val.tolist(),
        "test": idx_test.tolist(),
    }


# ─────────────────────────── Distribution report ─────────────────────────────

def plot_class_distribution(
    labels: np.ndarray,
    class_names: list[str],
    rare_class_ids: list[int],
    out_dir: Path,
    hospital_name: str,
) -> None:
    """
    Bar chart of per-class prevalence (% of records with each label).
    Rare classes are highlighted in orange.
    """
    prevalence = labels.mean(axis=0) * 100.0  # percentage

    colors = [
        "tab:orange" if i in rare_class_ids else "tab:blue"
        for i in range(len(class_names))
    ]

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(class_names, prevalence, color=colors, edgecolor="black", linewidth=0.6)
    ax.set_title(f"Class Distribution – {hospital_name}", fontsize=14)
    ax.set_xlabel("Arrhythmia Class")
    ax.set_ylabel("Prevalence (%)")
    ax.tick_params(axis="x", rotation=30)

    # Annotate bars
    for bar, val in zip(bars, prevalence):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.3,
            f"{val:.1f}%",
            ha="center",
            va="bottom",
            fontsize=8,
        )

    # Legend
    from matplotlib.patches import Patch
    legend_elements = [
        Patch(facecolor="tab:blue", label="Common"),
        Patch(facecolor="tab:orange", label="Rare"),
    ]
    ax.legend(handles=legend_elements)

    plt.tight_layout()
    out_path = out_dir / "class_distribution.png"
    plt.savefig(out_path, dpi=150)
    plt.close()
    log.info("Saved distribution plot to %s", out_path)

    # Save CSV
    df = pd.DataFrame(
        {
            "class": class_names,
            "count": labels.sum(axis=0).astype(int),
            "prevalence_pct": prevalence,
            "rare": [i in rare_class_ids for i in range(len(class_names))],
        }
    )
    df.to_csv(out_dir / "class_distribution.csv", index=False)
    log.info("Saved distribution CSV to %s", out_dir / 'class_distribution.csv')


# ─────────────────────────── Main pipeline ───────────────────────────────────

def process_hospital(
    hospital_id: str,
    hcfg: dict,
    fl_cfg: dict,
    label_mapper: LabelMapper,
    project_root: Path,
    force: bool = False,
) -> None:
    """
    Full preprocessing pipeline for one hospital.
    """
    prep_cfg = fl_cfg["preprocessing"]
    data_cfg = fl_cfg["data"]
    target_fs = prep_cfg["target_sample_rate"]
    window_sec = prep_cfg["window_seconds"]
    target_len = int(target_fs * window_sec)
    bp_low = prep_cfg["bandpass_low"]
    bp_high = prep_cfg["bandpass_high"]

    # Input / output paths
    raw_dir = project_root / hcfg["local_cache_dir"]
    out_dir = project_root / "data" / "processed" / hospital_id
    out_dir.mkdir(parents=True, exist_ok=True)

    signals_path = out_dir / "signals.npy"
    if signals_path.exists() and not force:
        log.info("Processed data exists for %s – skipping. Use --force to redo.", hospital_id)
        return

    # Load raw data
    log.info("Loading raw data for %s from %s …", hospital_id, raw_dir)
    if not raw_dir.exists():
        log.error("Raw data not found at %s.  Run download_data.py first.", raw_dir)
        sys.exit(1)

    records = load_hospital_data(
        raw_dir,
        file_format=hcfg["file_format"],
        label_field=hcfg["label_field"],
    )
    log.info("Loaded %d raw records for %s", len(records), hospital_id)

    # Preprocess
    all_signals, all_labels, all_ids = [], [], []
    for rec in tqdm(records, desc=f"Preprocessing {hospital_id}"):
        sig = preprocess_record(
            rec["signal"],
            rec["fs"],
            target_fs,
            target_len,
            bp_low,
            bp_high,
        )
        if sig is None:
            continue

        label_vec = label_mapper.map_labels(rec["labels"])
        # Skip records with no recognized label
        if label_vec.sum() == 0:
            continue

        all_signals.append(sig)
        all_labels.append(label_vec)
        all_ids.append(rec["record_id"])

    if not all_signals:
        log.error("No valid records after preprocessing for %s", hospital_id)
        sys.exit(1)

    signals_arr = np.stack(all_signals, axis=0)   # (N, 12, 5000)
    labels_arr = np.stack(all_labels, axis=0)      # (N, 9)
    ids_arr = np.array(all_ids)                    # (N,)

    log.info(
        "%s: signals=%s labels=%s", hospital_id, signals_arr.shape, labels_arr.shape
    )

    # Save
    np.save(out_dir / "signals.npy", signals_arr)
    np.save(out_dir / "labels.npy", labels_arr)
    np.save(out_dir / "record_ids.npy", ids_arr)
    log.info("Saved processed arrays to %s", out_dir)

    # Stratified split
    split_idx = stratified_split(
        len(all_ids),
        labels_arr,
        data_cfg["val_fraction"],
        data_cfg["test_fraction"],
        data_cfg["random_state"],
    )
    with open(out_dir / "split_idx.json", "w") as f:
        json.dump(split_idx, f)
    log.info(
        "Split: train=%d val=%d test=%d",
        len(split_idx["train"]),
        len(split_idx["val"]),
        len(split_idx["test"]),
    )

    # Distribution report
    plot_class_distribution(
        labels_arr,
        label_mapper.class_names,
        label_mapper.rare_class_ids,
        out_dir,
        hospital_id,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Preprocess ECG datasets")
    parser.add_argument("--config", default="configs/fl_config.yaml")
    parser.add_argument("--data_sources", default="configs/data_sources.yaml")
    parser.add_argument("--force", action="store_true")
    parser.add_argument("--hospital", default=None, help="Process only this hospital")
    args = parser.parse_args()

    project_root = Path(__file__).parent.parent
    with open(project_root / args.config) as f:
        fl_cfg = yaml.safe_load(f)
    with open(project_root / args.data_sources) as f:
        data_sources = yaml.safe_load(f)

    label_mapper = LabelMapper(project_root / "configs" / "label_map.yaml")

    for hospital_id, hcfg in data_sources["hospitals"].items():
        if args.hospital and args.hospital != hospital_id:
            continue
        log.info("=" * 60)
        log.info("Processing %s", hospital_id)
        process_hospital(
            hospital_id, hcfg, fl_cfg, label_mapper, project_root, args.force
        )

    log.info("All preprocessing complete.")


if __name__ == "__main__":
    main()
