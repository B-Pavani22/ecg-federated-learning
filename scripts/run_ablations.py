"""
scripts/run_ablations.py
========================
Run ablation studies:
  1. Adapter bottleneck size: [8, 16, 32, 64]
  2. Loss function: [ce, class_balanced, focal, ldam]

Usage:
  python scripts/run_ablations.py --config configs/fl_config.yaml --ablation adapter_size
  python scripts/run_ablations.py --config configs/fl_config.yaml --ablation loss_type
"""

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

sys.path.insert(0, str(Path(__file__).parent.parent))

logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")
log = logging.getLogger("run_ablations")


def run_adapter_size_ablation(cfg: dict, project_root: Path) -> pd.DataFrame:
    from fl.strategies.proposed_strategy import ProposedClient
    from fl.server import build_strategy
    from fl.run_federated import run_in_process_simulation

    adapter_sizes = cfg["model"]["adapter_bottleneck_sizes"]
    seeds = cfg["experiment"]["seeds"]
    results = []

    for adapter_size in adapter_sizes:
        for seed in seeds:
            torch.manual_seed(seed)
            np.random.seed(seed)

            log.info("Ablation: adapter_size=%d | seed=%d", adapter_size, seed)

            hospital_ids = ["hospital_a", "hospital_b", "hospital_c"]
            processed_root = project_root / "data" / "processed"

            def client_fn(cid: str):
                hid = hospital_ids[int(cid)]
                return ProposedClient(
                    hospital_id=hid,
                    cfg=cfg,
                    processed_dir=processed_root / hid,
                    seed=seed,
                    adapter_bottleneck_size=adapter_size,
                )

            strategy = build_strategy("proposed", cfg)
            history = run_in_process_simulation(
                client_fn=client_fn,
                num_clients=cfg["federated"]["num_clients"],
                num_rounds=cfg["federated"]["num_rounds"],
                strategy=strategy,
            )

            macro_f1 = 0.0
            if history.metrics_distributed:
                vals = history.metrics_distributed.get("macro_f1", [])
                if vals:
                    _, client_vals = vals[-1]
                    macro_f1 = float(np.mean(list(client_vals.values())))

            results.append({
                "adapter_size": adapter_size,
                "seed": seed,
                "macro_f1": macro_f1,
            })

    df = pd.DataFrame(results)
    out_dir = project_root / "results" / "ablations"
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "adapter_size_ablation.csv", index=False)
    log.info("Adapter size ablation saved to %s", out_dir / "adapter_size_ablation.csv")
    return df


def run_loss_type_ablation(cfg: dict, project_root: Path) -> pd.DataFrame:
    from fl.strategies.proposed_strategy import ProposedClient
    from fl.server import build_strategy
    from fl.run_federated import run_in_process_simulation

    loss_types = ["ce", "class_balanced", "focal", "ldam"]
    seeds = cfg["experiment"]["seeds"]
    results = []

    for loss_type in loss_types:
        for seed in seeds:
            torch.manual_seed(seed)
            np.random.seed(seed)

            log.info("Ablation: loss_type=%s | seed=%d", loss_type, seed)

            hospital_ids = ["hospital_a", "hospital_b", "hospital_c"]
            processed_root = project_root / "data" / "processed"

            def client_fn(cid: str):
                hid = hospital_ids[int(cid)]
                return ProposedClient(
                    hospital_id=hid,
                    cfg=cfg,
                    processed_dir=processed_root / hid,
                    seed=seed,
                    loss_type=loss_type,
                )

            strategy = build_strategy("proposed", cfg)
            history = run_in_process_simulation(
                client_fn=client_fn,
                num_clients=cfg["federated"]["num_clients"],
                num_rounds=cfg["federated"]["num_rounds"],
                strategy=strategy,
            )

            macro_f1 = 0.0
            if history.metrics_distributed:
                vals = history.metrics_distributed.get("macro_f1", [])
                if vals:
                    _, client_vals = vals[-1]
                    macro_f1 = float(np.mean(list(client_vals.values())))

            results.append({
                "loss_type": loss_type,
                "seed": seed,
                "macro_f1": macro_f1,
            })

    df = pd.DataFrame(results)
    out_dir = project_root / "results" / "ablations"
    out_dir.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_dir / "loss_type_ablation.csv", index=False)
    log.info("Loss type ablation saved to %s", out_dir / "loss_type_ablation.csv")
    return df


def main():
    parser = argparse.ArgumentParser(description="Run ablation studies")
    parser.add_argument("--config", default="configs/fl_config.yaml")
    parser.add_argument("--ablation", required=True, choices=["adapter_size", "loss_type"])
    parser.add_argument("--num_rounds", type=int, default=None)
    parser.add_argument("--seed", type=int, default=None)
    args = parser.parse_args()

    project_root = Path(__file__).parent.parent
    with open(project_root / args.config) as f:
        cfg = yaml.safe_load(f)

    if args.num_rounds is not None:
        cfg["federated"]["num_rounds"] = args.num_rounds
    if args.seed is not None:
        cfg["experiment"]["seeds"] = [args.seed]

    if args.ablation == "adapter_size":
        run_adapter_size_ablation(cfg, project_root)
    elif args.ablation == "loss_type":
        run_loss_type_ablation(cfg, project_root)


if __name__ == "__main__":
    main()
