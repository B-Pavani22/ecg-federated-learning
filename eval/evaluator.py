"""
evaluator.py
============
Full evaluation pipeline.
Loads saved model checkpoints and runs evaluation on test sets,
producing per-class recall tables, confusion matrices, and aggregated CSVs.
"""

import json
import logging
from pathlib import Path
from typing import Optional

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import yaml

from eval.metrics import compute_metrics, communication_cost_bytes, compute_per_client_variance

log = logging.getLogger(__name__)


class Evaluator:
    """
    Runs and records evaluation for one or more methods.
    """

    def __init__(
        self,
        cfg: dict,
        project_root: Path,
        class_names: list,
        rare_class_ids: list,
    ) -> None:
        self.cfg = cfg
        self.root = project_root
        self.class_names = class_names
        self.rare_class_ids = rare_class_ids
        self.records: list[dict] = []

    def evaluate_model(
        self,
        model: torch.nn.Module,
        test_loader,
        method: str,
        hospital_id: str,
        seed: int,
    ) -> dict:
        """Run evaluation on test_loader, store and return metrics."""
        device = torch.device(
            self.cfg["experiment"]["device"] if torch.cuda.is_available() else "cpu"
        )
        model.eval()
        model.to(device)

        all_logits, all_labels = [], []
        with torch.no_grad():
            for signals, labels in test_loader:
                logits = model(signals.to(device))
                all_logits.append(logits.cpu())
                all_labels.append(labels.cpu())

        all_logits = torch.cat(all_logits, 0)
        all_labels = torch.cat(all_labels, 0)

        metrics = compute_metrics(
            all_logits, all_labels,
            class_names=self.class_names,
            rare_class_ids=self.rare_class_ids,
        )

        comm = communication_cost_bytes(
            model.state_dict(),
            aggregate_backbone=True,
            aggregate_adapters=self.cfg["proposed"]["aggregate_adapters"],
            aggregate_heads=self.cfg["proposed"]["aggregate_heads"],
        )
        metrics.update({"comm_MB_round": comm["total_MB_round"]})

        record = {
            "method": method,
            "hospital": hospital_id,
            "seed": seed,
            **{k: v for k, v in metrics.items() if not isinstance(v, dict)},
        }
        for cls_name, val in metrics.get("per_class_recall", {}).items():
            record[f"recall_{cls_name}"] = val
        for cls_name, val in metrics.get("per_class_f1", {}).items():
            record[f"f1_{cls_name}"] = val

        self.records.append(record)
        return metrics

    def save_results(self, out_dir: Path) -> None:
        out_dir.mkdir(parents=True, exist_ok=True)
        df = pd.DataFrame(self.records)
        df.to_csv(out_dir / "metrics.csv", index=False)
        log.info("Saved metrics to %s", out_dir / "metrics.csv")
