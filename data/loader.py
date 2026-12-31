"""
loader.py
=========
Multi-format ECG loader.  Handles:
  - WFDB (.hea + .mat or .dat)  – PTB-XL, CPSC, Georgia
  - CSV (fallback)

Design:
- Automatically detects format from directory contents.
- Returns a list of dicts: {signal: ndarray(leads, samples), fs: float,
                             labels: list[str], record_id: str}
- label_field and id_field come from data_sources.yaml per hospital.
"""

import logging
import re
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

log = logging.getLogger(__name__)


# ─────────────────────────── WFDB loader ─────────────────────────────────────

def _load_wfdb_record(hea_path: Path) -> Optional[dict]:
    """
    Load a single WFDB record (header + signal data).
    Supports both .mat (PTB-XL style) and .dat binary format.
    Returns None if record cannot be read.
    """
    try:
        import wfdb
        record_path = str(hea_path.with_suffix(""))
        rec = wfdb.rdrecord(record_path)
        signal = rec.p_signal  # shape: (n_samples, n_leads)
        if signal is None:
            return None
        signal = np.nan_to_num(signal.T, nan=0.0)  # → (n_leads, n_samples)
        return {
            "record_id": hea_path.stem,
            "signal": signal.astype(np.float32),
            "fs": float(rec.fs),
            "n_leads": rec.n_sig,
            "sig_name": rec.sig_name,
            "comments": rec.comments,
        }
    except Exception as e:
        log.warning("Could not load %s: %s", hea_path, e)
        return None


def _parse_ptbxl_labels(comments: list[str]) -> list[str]:
    """
    PTB-XL stores SCP codes in the header comments as:
      Diagnoses: {'NORM': 100.0, 'SR': 0.0}
    Returns a list of SCP code strings.
    """
    for c in comments:
        if "Diagnoses" in c or "scp" in c.lower():
            # Extract dict-like structure
            match = re.search(r"\{(.+?)\}", c)
            if match:
                raw = match.group(1)
                codes = re.findall(r"'(\w+)'", raw)
                return codes
    return []


def _parse_wfdb_comments_labels(comments: list[str]) -> list[str]:
    """
    Generic comment parser for CPSC/Georgia style headers.
    Looks for 'Dx:' or 'Diagnosis:' lines with comma-separated labels.
    """
    for c in comments:
        for prefix in ["Dx:", "Diagnosis:", "Diagnoses:", "dx:"]:
            if prefix in c:
                raw = c.split(prefix, 1)[1].strip()
                # Could be: "RBBB, PAC"  or  "164889003,270492004"  or  "1,4"
                codes = [x.strip() for x in raw.split(",") if x.strip()]
                return codes
    return []


def load_wfdb_dataset(
    data_dir: Path,
    label_field: str = "diagnosis",
    max_records: Optional[int] = None,
) -> list[dict]:
    """
    Load all WFDB records from a directory tree.
    Labels are parsed from header comments (or companion CSV if present).
    """
    hea_files = sorted(data_dir.rglob("*.hea"))
    if not hea_files:
        raise FileNotFoundError(f"No .hea files found under {data_dir}")

    if max_records:
        hea_files = hea_files[:max_records]

    # Check for a companion metadata CSV (PTB-XL has ptbxl_database.csv)
    meta_df = _load_companion_csv(data_dir, label_field)

    records = []
    for hf in hea_files:
        rec = _load_wfdb_record(hf)
        if rec is None:
            continue

        # Try to get labels from companion CSV first, then comments
        labels = []
        if meta_df is not None and rec["record_id"] in meta_df.index:
            labels = _extract_labels_from_meta(meta_df, rec["record_id"], label_field)
        else:
            comments = rec.get("comments", [])
            labels = _parse_ptbxl_labels(comments) or _parse_wfdb_comments_labels(comments)

        rec["labels"] = labels
        records.append(rec)

    log.info("Loaded %d WFDB records from %s", len(records), data_dir)
    return records


def _load_companion_csv(data_dir: Path, label_field: str) -> Optional[pd.DataFrame]:
    """Look for a metadata CSV that maps record_id → labels."""
    for csv_name in [
        "ptbxl_database.csv",
        "RECORDS",
        "labels.csv",
        "metadata.csv",
        "training_data.csv",
        "reference.csv",
    ]:
        csv_path = next(data_dir.rglob(csv_name), None)
        if csv_path and csv_path.suffix == ".csv":
            try:
                df = pd.read_csv(csv_path, index_col=0)
                log.info("Loaded companion metadata CSV: %s (%d rows)", csv_path, len(df))
                return df
            except Exception as e:
                log.warning("Could not read %s: %s", csv_path, e)
    return None


def _extract_labels_from_meta(
    df: pd.DataFrame, record_id: str, label_field: str
) -> list[str]:
    """Extract labels from a metadata DataFrame row."""
    try:
        row = df.loc[record_id]
        raw = row.get(label_field, "")
        if isinstance(raw, str):
            # Could be JSON-like: "{'NORM': 100}"  or  "RBBB,LBBB"
            if raw.startswith("{"):
                codes = re.findall(r"'(\w+)'", raw)
                return codes
            return [x.strip() for x in raw.split(",") if x.strip()]
        elif isinstance(raw, (int, float)):
            return [str(int(raw))]
        return []
    except Exception:
        return []


# ─────────────────────────── CSV loader ──────────────────────────────────────

def load_csv_dataset(data_dir: Path, label_field: str = "label") -> list[dict]:
    """
    Load ECG data from CSV files.
    Expected format: columns are leads (12 columns of float) + a label column.
    """
    csv_files = sorted(data_dir.rglob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(f"No .csv files found under {data_dir}")

    records = []
    for cf in csv_files:
        try:
            df = pd.read_csv(cf)
            # Last column may be label; other columns are signal samples
            if label_field in df.columns:
                labels = df[label_field].astype(str).tolist()
                sig_df = df.drop(columns=[label_field])
            else:
                labels = []
                sig_df = df

            signal = sig_df.values.T.astype(np.float32)  # (n_leads, n_samples)
            records.append({
                "record_id": cf.stem,
                "signal": signal,
                "fs": 500.0,       # Assumption: CSV sources are 500 Hz
                "n_leads": signal.shape[0],
                "labels": labels,
            })
        except Exception as e:
            log.warning("Could not load CSV %s: %s", cf, e)

    log.info("Loaded %d CSV records from %s", len(records), data_dir)
    return records


# ─────────────────────────── Auto-detect format ───────────────────────────────

def load_hospital_data(
    data_dir: Path,
    file_format: str,
    label_field: str = "diagnosis",
    max_records: Optional[int] = None,
) -> list[dict]:
    """
    Entry point: load a hospital's raw data.
    file_format: 'wfdb' | 'csv'
    """
    data_dir = Path(data_dir)
    if not data_dir.exists():
        raise FileNotFoundError(f"Data directory not found: {data_dir}")

    if file_format == "wfdb":
        return load_wfdb_dataset(data_dir, label_field, max_records)
    elif file_format == "csv":
        return load_csv_dataset(data_dir, label_field)
    else:
        raise ValueError(f"Unknown file_format: '{file_format}'.  Use 'wfdb' or 'csv'.")
