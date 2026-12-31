"""
scripts/run_all_experiments.py
================================
Runs all experiments (all methods × all seeds) sequentially.
"""

import argparse
import logging
import subprocess
import sys
from pathlib import Path

import yaml

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("run_all_experiments")

METHODS = ["fedavg", "fedprox", "fedbn", "ditto", "proposed"]
HOSPITALS = ["hospital_a", "hospital_b", "hospital_c"]


def run_cmd(cmd: list[str], desc: str) -> bool:
    log.info("Running: %s", " ".join(cmd))
    result = subprocess.run(cmd, capture_output=False, text=True)
    if result.returncode != 0:
        log.error("FAILED: %s", desc)
        return False
    log.info("DONE: %s", desc)
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default="configs/fl_config.yaml")
    parser.add_argument("--skip_data", action="store_true")
    parser.add_argument("--skip_baselines", action="store_true")
    parser.add_argument("--quick", action="store_true", help="Run 1 round/epoch for fast pipeline verification")
    args = parser.parse_args()

    project_root = Path(__file__).parent.parent
    python = sys.executable

    with open(project_root / args.config) as f:
        cfg = yaml.safe_load(f)
    seeds = [cfg["experiment"]["seeds"][0]] if args.quick else cfg["experiment"]["seeds"]
    fl_extra = ["--num_rounds", "1"] if args.quick else []
    train_extra = ["--epochs", "1"] if args.quick else []

    if not args.skip_data:
        run_cmd([python, str(project_root / "data" / "download_data.py"),
                 "--config", "configs/data_sources.yaml"],
                "Data download")

        run_cmd([python, str(project_root / "data" / "preprocess.py"),
                 "--config", "configs/fl_config.yaml"],
                "Preprocessing")

    if not args.skip_baselines:
        for hospital in HOSPITALS:
            for seed in seeds:
                run_cmd([python, str(project_root / "training" / "train_local.py"),
                         "--config", args.config,
                         "--client", hospital, "--seed", str(seed)] + train_extra,
                        f"Local: {hospital} seed={seed}")

        for seed in seeds:
            run_cmd([python, str(project_root / "training" / "train_centralized.py"),
                     "--config", args.config, "--seed", str(seed)] + train_extra,
                    f"Centralized seed={seed}")

    for method in METHODS:
        for seed in seeds:
            run_cmd([python, str(project_root / "fl" / "run_federated.py"),
                     "--config", args.config,
                     "--method", method, "--seed", str(seed)] + fl_extra,
                    f"FL {method} seed={seed}")

    run_cmd([python, str(project_root / "scripts" / "run_ablations.py"),
             "--config", args.config, "--ablation", "adapter_size"] + fl_extra + (["--seed", str(seeds[0])] if args.quick else []),
            "Ablation: adapter_size")
    run_cmd([python, str(project_root / "scripts" / "run_ablations.py"),
             "--config", args.config, "--ablation", "loss_type"] + fl_extra + (["--seed", str(seeds[0])] if args.quick else []),
            "Ablation: loss_type")

    run_cmd([python, str(project_root / "scripts" / "results_summary.py"),
             "--results_dir", "results/"],
            "Results summary")

    log.info("All experiments finished.")


if __name__ == "__main__":
    main()
