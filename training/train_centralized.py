"""
train_centralized.py
====================
Centralized upper bound: pool all hospital data and train a single model.
This breaks privacy (data pooling) and serves as an upper bound reference.

Usage:
  python training/train_centralized.py --config configs/fl_config.yaml
"""

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import ConcatDataset, DataLoader

sys.path.insert(0, str(Path(__file__).parent.parent))
from data.dataset import ECGDataset
from models.full_model import build_model_from_config
from training.trainer import Trainer, build_optimizer, build_scheduler
from training.losses import build_loss

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s – %(message)s",
)
log = logging.getLogger("train_centralized")


def train_centralized(cfg: dict, seed: int, project_root: Path) -> dict:
    """Train centralized model on pooled data (privacy-breaking upper bound)."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    hospital_ids = ["hospital_a", "hospital_b", "hospital_c"]
    processed_root = project_root / "data" / "processed"

    # Build concatenated datasets
    train_dsets, val_dsets, test_dsets = [], [], []
    for hid in hospital_ids:
        d = processed_root / hid
        if not d.exists():
            log.warning("Missing processed data for %s, skipping.", hid)
            continue
        train_dsets.append(ECGDataset(d, split="train", augment=True))
        val_dsets.append(ECGDataset(d, split="val", augment=False))
        test_dsets.append(ECGDataset(d, split="test", augment=False))

    if not train_dsets:
        log.error("No processed data found. Run preprocess.py first.")
        sys.exit(1)

    batch_size = cfg["training"]["batch_size"]
    total_epochs = cfg["training"].get("epochs", cfg["training"]["local_epochs"] * cfg["federated"]["num_rounds"])

    train_loader = DataLoader(ConcatDataset(train_dsets), batch_size=batch_size,
                              shuffle=True, drop_last=True)
    val_loader = DataLoader(ConcatDataset(val_dsets), batch_size=batch_size)
    test_loader = DataLoader(ConcatDataset(test_dsets), batch_size=batch_size)

    # Pooled class counts (privacy broken – this is intentional for the upper bound)
    all_counts = sum(d.class_counts for d in train_dsets)

    # Model (no adapter needed for centralized – we use the shared backbone + head)
    model = build_model_from_config(cfg, "centralized")
    device = cfg["experiment"]["device"]

    loss_fn = build_loss(cfg["loss"]["type"], all_counts, cfg["loss"])
    optimizer = build_optimizer(model, cfg)
    scheduler = build_scheduler(optimizer, cfg, total_epochs)

    trainer = Trainer(model, loss_fn, optimizer, scheduler, device)
    trainer.train(train_loader, val_loader, epochs=total_epochs)

    test_metrics = trainer.evaluate(test_loader)
    log.info("TEST metrics (centralized): %s", test_metrics)

    out_dir = project_root / "results" / "centralized" / f"seed_{seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out_dir / "model.pt")
    with open(out_dir / "test_metrics.json", "w") as f:
        json.dump({"method": "centralized", "seed": seed, **test_metrics}, f, indent=2)

    return test_metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Centralized upper bound training")
    parser.add_argument("--config", default="configs/fl_config.yaml")
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    args = parser.parse_args()

    project_root = Path(__file__).parent.parent
    with open(project_root / args.config) as f:
        cfg = yaml.safe_load(f)

    if args.epochs is not None:
        cfg["training"]["epochs"] = args.epochs

    seeds = [args.seed] if args.seed else cfg["experiment"]["seeds"]
    for seed in seeds:
        log.info("Centralized training | seed=%d", seed)
        train_centralized(cfg, seed, project_root)


if __name__ == "__main__":
    main()
