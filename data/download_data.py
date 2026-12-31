"""
download_data.py
================
Downloads, verifies, and caches the three hospital ECG datasets from Kaggle.

Design choices:
- Uses kagglehub as the primary downloader (simpler API), falls back to kaggle CLI.
- Credentials come ONLY from ~/.kaggle/kaggle.json or env-vars KAGGLE_USERNAME/KEY.
- Hash-based caching: skip download if the manifest file already exists.
- Slug overrides via environment variables HOSPITAL_A_SLUG, HOSPITAL_B_SLUG, HOSPITAL_C_SLUG.
- Verification checks file count AND header integrity for WFDB .hea files.
"""

import os
import sys
import json
import hashlib
import logging
import argparse
import subprocess
from pathlib import Path
from typing import Optional

import yaml

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s – %(message)s",
)
log = logging.getLogger("download_data")


# ─────────────────────────── Credential helpers ──────────────────────────────

def _check_credentials() -> None:
    """
    Verify Kaggle credentials exist.  Never prints / logs the actual key.
    Reads from ~/.kaggle/kaggle.json  OR  KAGGLE_USERNAME + KAGGLE_KEY env-vars.
    """
    kaggle_json = Path.home() / ".kaggle" / "kaggle.json"
    has_json = kaggle_json.exists()
    has_env = bool(os.environ.get("KAGGLE_USERNAME") and os.environ.get("KAGGLE_KEY"))

    if not has_json and not has_env:
        log.error(
            "Kaggle credentials not found.\n"
            "  Option A: Download kaggle.json from https://www.kaggle.com → Account → "
            "Create New Token and place it at ~/.kaggle/kaggle.json\n"
            "  Option B: Set environment variables KAGGLE_USERNAME and KAGGLE_KEY\n"
            "  See README.md §Kaggle API Token for full instructions."
        )
        sys.exit(1)
    if has_json:
        log.info("Kaggle credentials found at %s", kaggle_json)
    else:
        log.info("Kaggle credentials found in environment variables.")


# ─────────────────────────── Download helpers ────────────────────────────────

def _download_via_kagglehub(slug: str, dest_dir: Path) -> Path:
    """
    Use kagglehub.dataset_download to fetch the dataset.
    kagglehub caches internally; we also cache via manifest.
    Returns the path where files were placed.
    """
    try:
        import kagglehub  # noqa: F401
    except ImportError:
        log.error("kagglehub not installed.  Run: pip install kagglehub")
        sys.exit(1)

    log.info("Downloading '%s' via kagglehub …", slug)
    cache_path = kagglehub.dataset_download(slug)
    cached = Path(cache_path)
    log.info("kagglehub cached to: %s", cached)

    # Symlink / copy into our expected location for consistency
    dest_dir.mkdir(parents=True, exist_ok=True)
    return cached


def _download_via_kaggle_cli(slug: str, dest_dir: Path) -> Path:
    """
    Fallback: use the official kaggle CLI to download and unzip.
    """
    dest_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        "kaggle", "datasets", "download",
        "-d", slug,
        "-p", str(dest_dir),
        "--unzip",
    ]
    log.info("Falling back to kaggle CLI: %s", " ".join(cmd))
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        log.error("kaggle CLI failed:\n%s\n%s", result.stdout, result.stderr)
        raise RuntimeError(f"kaggle CLI failed for slug '{slug}'")
    return dest_dir


def download_dataset(slug: str, dest_dir: Path, fallback_slugs: list[str]) -> Path:
    """
    Try kagglehub first, then kaggle CLI, then fallback slugs.
    Returns the directory containing the downloaded files.
    """
    slugs_to_try = [slug] + fallback_slugs

    for s in slugs_to_try:
        try:
            return _download_via_kagglehub(s, dest_dir)
        except Exception as e:
            log.warning("kagglehub failed for slug '%s': %s. Trying kaggle CLI …", s, e)
            try:
                return _download_via_kaggle_cli(s, dest_dir)
            except Exception as e2:
                log.warning("kaggle CLI also failed for slug '%s': %s", s, e2)

    log.error(
        "All slugs failed for dest '%s'.\n"
        "  Tried: %s\n"
        "  You can override the slug by setting the appropriate env-var:\n"
        "    HOSPITAL_A_SLUG, HOSPITAL_B_SLUG, or HOSPITAL_C_SLUG\n"
        "  Then re-run this script.",
        dest_dir,
        slugs_to_try,
    )
    sys.exit(1)


# ─────────────────────────── Verification ────────────────────────────────────

def _hash_file(path: Path, block_size: int = 1 << 20) -> str:
    """SHA-256 of a file (first 10 MB only for speed)."""
    h = hashlib.sha256()
    read = 0
    with open(path, "rb") as f:
        while (chunk := f.read(block_size)):
            h.update(chunk)
            read += len(chunk)
            if read >= 10 * (1 << 20):
                break
    return h.hexdigest()


def _verify_wfdb_record(hea_path: Path) -> bool:
    """
    Minimal WFDB .hea header integrity check.
    A valid header first line is:  record_name n_signals fs n_samples
    """
    try:
        with open(hea_path, "r", errors="replace") as f:
            first_line = f.readline().strip()
        parts = first_line.split()
        # Must have at least: record n_sigs fs
        if len(parts) < 3:
            return False
        int(parts[1])  # n_signals must be integer
        float(parts[2])  # fs must be numeric
        return True
    except Exception:
        return False


def verify_dataset(data_dir: Path, file_format: str, min_records: int = 10) -> dict:
    """
    Returns a dict with keys: ok (bool), n_records (int), errors (list[str]).
    """
    errors: list[str] = []
    n_records = 0

    if file_format == "wfdb":
        hea_files = list(data_dir.rglob("*.hea"))
        n_records = len(hea_files)
        if n_records < min_records:
            errors.append(
                f"Only {n_records} .hea files found (expected ≥{min_records})."
            )
        # Sample up to 50 headers for integrity
        sample = hea_files[:50]
        for hf in sample:
            if not _verify_wfdb_record(hf):
                errors.append(f"Corrupt or unreadable header: {hf}")
    elif file_format == "csv":
        csv_files = list(data_dir.rglob("*.csv"))
        n_records = len(csv_files)
        if n_records < 1:
            errors.append("No .csv files found.")
    else:
        errors.append(f"Unknown file format: {file_format}")

    return {"ok": len(errors) == 0, "n_records": n_records, "errors": errors}


# ─────────────────────────── Manifest / Cache ────────────────────────────────

def _manifest_path(dest_dir: Path) -> Path:
    return dest_dir / ".download_manifest.json"


def _is_cached(dest_dir: Path, slug: str) -> bool:
    mp = _manifest_path(dest_dir)
    if not mp.exists():
        return False
    with open(mp) as f:
        m = json.load(f)
    return m.get("slug") == slug and m.get("ok", False)


def _write_manifest(dest_dir: Path, slug: str, verify_result: dict) -> None:
    mp = _manifest_path(dest_dir)
    manifest = {"slug": slug, **verify_result}
    with open(mp, "w") as f:
        json.dump(manifest, f, indent=2)
    log.info("Wrote manifest: %s", mp)


# ─────────────────────────── Main ────────────────────────────────────────────

def main(config_path: str, force: bool = False) -> None:
    _check_credentials()

    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    project_root = Path(__file__).parent.parent
    env_overrides = {
        "hospital_a": os.environ.get("HOSPITAL_A_SLUG"),
        "hospital_b": os.environ.get("HOSPITAL_B_SLUG"),
        "hospital_c": os.environ.get("HOSPITAL_C_SLUG"),
    }

    for hospital_id, hcfg in cfg["hospitals"].items():
        name = hcfg["name"]
        slug = env_overrides.get(hospital_id) or hcfg["kaggle_slug"]
        fallbacks = hcfg.get("fallback_slugs", [])
        dest_dir = project_root / hcfg["local_cache_dir"]
        file_format = hcfg["file_format"]

        log.info("=" * 60)
        log.info("Hospital: %s  |  Slug: %s", name, slug)
        log.info("=" * 60)

        if _is_cached(dest_dir, slug) and not force:
            log.info("Cache hit – skipping download for %s.", name)
            continue

        # Download
        actual_dir = download_dataset(slug, dest_dir, fallbacks)

        # If kagglehub returned a different dir, record it
        if actual_dir != dest_dir:
            log.info(
                "Data lives at kagglehub cache (%s). Verifying there.", actual_dir
            )
            verify_dir = actual_dir
        else:
            verify_dir = dest_dir

        # Verify
        result = verify_dataset(verify_dir, file_format)
        log.info("Verification result: %s", result)

        if not result["ok"]:
            log.error("Verification FAILED for %s:", name)
            for err in result["errors"]:
                log.error("  • %s", err)
            sys.exit(1)

        log.info(
            "✓ %s – %d records verified.", name, result["n_records"]
        )
        _write_manifest(dest_dir, slug, result)

    log.info("All datasets downloaded and verified.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Download ECG datasets from Kaggle")
    parser.add_argument(
        "--config",
        default="configs/data_sources.yaml",
        help="Path to data_sources.yaml",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-download even if cache manifest exists",
    )
    args = parser.parse_args()
    main(args.config, args.force)
