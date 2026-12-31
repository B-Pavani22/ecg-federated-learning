"""
train_local.py
==============
Local-only baseline: each hospital trains independently, no federation.
Provides a lower bound on what FL should beat for each client.

Usage:
  python training/train_local.py --config configs/fl_config.yaml --client hospital_a
"""

import argparse
import json
import logging
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

sys.path.insert(0, str(Path(__file__).parent.parent))
from data.dataset import get_dataloader, ECGDataset
from models.full_model import build_model_from_config
from training.trainer import Trainer, build_optimizer, build_scheduler
from training.losses import build_loss

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s – %(message)s",
)
log = logging.getLogger("train_local")


def train_local(hospital_id: str, cfg: dict, seed: int, project_root: Path) -> dict:
    """Train and evaluate local-only model for one hospital."""
    torch.manual_seed(seed)
    np.random.seed(seed)

    processed_dir = project_root / "data" / "processed" / hospital_id
    if not processed_dir.exists():
        log.error("Processed data not found at %s. Run preprocess.py first.", processed_dir)
        sys.exit(1)

    batch_size = cfg["training"]["batch_size"]
    local_epochs = cfg["training"].get("epochs", cfg["training"]["local_epochs"] * cfg["federated"]["num_rounds"])  # equivalent total

    # Data loaders
    train_loader = get_dataloader(processed_dir, "train", batch_size=batch_size, augment=True)
    val_loader = get_dataloader(processed_dir, "val", batch_size=batch_size, augment=False)
    test_loader = get_dataloader(processed_dir, "test", batch_size=batch_size, augment=False)

    # Class counts for loss (LOCAL only, never shared)
    train_dataset = train_loader.dataset
    class_counts = train_dataset.class_counts

    # Model
    model = build_model_from_config(cfg, hospital_id)
    device = cfg["experiment"]["device"]

    # Loss
    loss_fn = build_loss(cfg["loss"]["type"], class_counts, cfg["loss"])

    # Optimizer + Scheduler
    optimizer = build_optimizer(model, cfg)
    scheduler = build_scheduler(optimizer, cfg, local_epochs)

    # Train
    trainer = Trainer(model, loss_fn, optimizer, scheduler, device)
    history = trainer.train(
        train_loader, val_loader, epochs=local_epochs, verbose=True
    )

    # Test evaluation
    test_metrics = trainer.evaluate(test_loader)
    log.info("TEST metrics for %s (local): %s", hospital_id, test_metrics)

    # Save
    out_dir = project_root / "results" / "local_only" / hospital_id / f"seed_{seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out_dir / "model.pt")
    with open(out_dir / "test_metrics.json", "w") as f:
        json.dump({"hospital": hospital_id, "seed": seed, "method": "local_only",
                   **test_metrics}, f, indent=2)

    return test_metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Local-only training baseline")
    parser.add_argument("--config", default="configs/fl_config.yaml")
    parser.add_argument("--client", default="hospital_a")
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
        log.info("=" * 60)
        log.info("Local training: %s | seed=%d", args.client, seed)
        train_local(args.client, cfg, seed, project_root)


if __name__ == "__main__":
    main()
