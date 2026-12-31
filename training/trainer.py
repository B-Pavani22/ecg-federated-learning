"""
trainer.py
==========
Shared training loop used by local, centralized, and federated clients.

Design:
- One Trainer per client (or centralized).
- Tracks training metrics each epoch.
- Gradient clipping for stability.
- Returns a MetricsDict so callers can log to CSV / Flower's fit_res.
"""

import logging
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

log = logging.getLogger(__name__)


class Trainer:
    """
    Generic trainer for ECG multi-label classification.

    Parameters
    ----------
    model : nn.Module
    loss_fn : nn.Module
    optimizer : torch.optim.Optimizer
    scheduler : optional LR scheduler
    device : torch.device | str
    grad_clip : float
        Max gradient norm (default 1.0)
    """

    def __init__(
        self,
        model: nn.Module,
        loss_fn: nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler=None,
        device: str = "cpu",
        grad_clip: float = 1.0,
    ) -> None:
        self.model = model
        self.loss_fn = loss_fn
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = torch.device(device if torch.cuda.is_available() else "cpu")
        self.grad_clip = grad_clip

        self.model.to(self.device)
        if hasattr(self.loss_fn, "weights"):
            self.loss_fn.weights = self.loss_fn.weights.to(self.device)
        if hasattr(self.loss_fn, "margins"):
            self.loss_fn.margins = self.loss_fn.margins.to(self.device)

    def train_epoch(self, loader: DataLoader) -> dict:
        """Run one epoch of training. Returns dict of metrics."""
        self.model.train()
        total_loss = 0.0
        n_batches = 0

        for signals, labels in loader:
            signals = signals.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)

            self.optimizer.zero_grad(set_to_none=True)
            logits = self.model(signals)
            loss = self.loss_fn(logits, labels)
            loss.backward()

            if self.grad_clip > 0:
                nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)

            self.optimizer.step()
            total_loss += loss.item()
            n_batches += 1

        if self.scheduler is not None:
            self.scheduler.step()

        avg_loss = total_loss / max(n_batches, 1)
        return {"train_loss": avg_loss}

    @torch.no_grad()
    def evaluate(self, loader: DataLoader) -> dict:
        """Evaluate model; returns loss, macro-F1, per-class metrics."""
        from eval.metrics import compute_metrics

        self.model.eval()
        all_logits, all_labels = [], []
        total_loss = 0.0
        n_batches = 0

        for signals, labels in loader:
            signals = signals.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)

            logits = self.model(signals)
            loss = self.loss_fn(logits, labels)
            total_loss += loss.item()
            n_batches += 1

            all_logits.append(logits.cpu())
            all_labels.append(labels.cpu())

        all_logits = torch.cat(all_logits, dim=0)
        all_labels = torch.cat(all_labels, dim=0)
        metrics = compute_metrics(all_logits, all_labels)
        metrics["val_loss"] = total_loss / max(n_batches, 1)
        return metrics

    def train(
        self,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader],
        epochs: int,
        verbose: bool = True,
    ) -> list[dict]:
        """
        Run `epochs` training epochs and return a list of per-epoch metrics.
        """
        history = []
        for epoch in range(1, epochs + 1):
            t0 = time.time()
            train_m = self.train_epoch(train_loader)
            epoch_m = {**train_m, "epoch": epoch, "time_s": time.time() - t0}

            if val_loader is not None:
                val_m = self.evaluate(val_loader)
                epoch_m.update(val_m)

            history.append(epoch_m)
            if verbose:
                log.info(
                    "Epoch %02d | loss=%.4f | macro_f1=%.4f | time=%.1fs",
                    epoch,
                    epoch_m.get("train_loss", 0),
                    epoch_m.get("macro_f1", 0),
                    epoch_m.get("time_s", 0),
                )

        return history


def build_optimizer(model: nn.Module, cfg: dict):
    """Build optimizer from config."""
    lr = float(cfg["training"]["learning_rate"])
    wd = float(cfg["training"]["weight_decay"])
    opt_name = cfg["training"].get("optimizer", "adam").lower()

    if hasattr(model, "parameter_groups"):
        params = model.parameter_groups(lr=lr)
    else:
        params = model.parameters()

    if opt_name == "adam":
        return torch.optim.Adam(params, lr=lr, weight_decay=wd)
    elif opt_name == "adamw":
        return torch.optim.AdamW(params, lr=lr, weight_decay=wd)
    elif opt_name == "sgd":
        return torch.optim.SGD(params, lr=lr, momentum=0.9, weight_decay=wd)
    else:
        raise ValueError(f"Unknown optimizer: {opt_name}")


def build_scheduler(optimizer, cfg: dict, num_rounds: int):
    """Build LR scheduler from config."""
    sched_name = cfg["training"].get("scheduler", "cosine").lower()
    if sched_name == "cosine":
        return torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=num_rounds, eta_min=1e-6
        )
    elif sched_name == "step":
        return torch.optim.lr_scheduler.StepLR(optimizer, step_size=10, gamma=0.5)
    elif sched_name == "none":
        return None
    else:
        return None
