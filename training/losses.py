"""
losses.py
=========
Loss functions for multi-label ECG classification.

Supported losses:
  - ce              : Standard Binary Cross-Entropy
  - class_balanced  : Effective-number-of-samples weighted BCE (Cui et al., 2019)
  - focal           : Focal loss (Lin et al., 2017) – emphasizes hard negatives
  - ldam            : Label-Distribution-Aware Margin loss (Cao et al., 2019)

Privacy guarantee:
  All weights are computed from LOCAL class counts only.
  Label counts are NEVER shared outside the client.

Design:
  - Multi-label: each class is treated as an independent binary problem.
  - All losses return a scalar (mean over batch and classes).
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import Optional


class ClassBalancedBCELoss(nn.Module):
    """
    Effective-Number-of-Samples weighted Binary Cross-Entropy.

    Weight for class c:
        w_c = (1 - β) / (1 - β^{n_c})
    where n_c is the number of training samples for class c (LOCAL).

    Reference: Cui et al., "Class-Balanced Loss Based on Effective Number
               of Samples", CVPR 2019.

    Parameters
    ----------
    class_counts : array-like of shape (num_classes,)
        Per-class sample counts from the LOCAL training set.
        Classes with count 0 get weight 1.0.
    beta : float
        Smoothing factor (default 0.9999)
    reduction : str
        'mean' or 'sum'
    """

    def __init__(
        self,
        class_counts: np.ndarray,
        beta: float = 0.9999,
        reduction: str = "mean",
    ) -> None:
        super().__init__()
        self.beta = beta
        self.reduction = reduction

        counts = np.array(class_counts, dtype=np.float64)
        effective_num = np.where(counts > 0, 1.0 - np.power(beta, counts), 1.0)
        weights = (1.0 - beta) / np.where(effective_num > 0, effective_num, 1.0)
        weights = weights / weights.mean()      # normalize
        self.register_buffer(
            "weights", torch.tensor(weights, dtype=torch.float32)
        )

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        logits  : (batch, num_classes) – raw logits (before sigmoid)
        targets : (batch, num_classes) – multi-hot float targets
        """
        loss = F.binary_cross_entropy_with_logits(
            logits, targets, weight=None, reduction="none"
        )  # (batch, num_classes)
        weighted = loss * self.weights.unsqueeze(0)
        if self.reduction == "mean":
            return weighted.mean()
        return weighted.sum()


class FocalBCELoss(nn.Module):
    """
    Focal Binary Cross-Entropy for multi-label classification.

    FL(p_t) = -(1 - p_t)^γ × log(p_t)

    Optionally combined with class-balanced weights.

    Parameters
    ----------
    class_counts : optional per-class counts for combined CB + focal
    gamma : float
        Focusing parameter (default 2.0)
    beta : float
        CB smoothing factor
    reduction : str
    """

    def __init__(
        self,
        class_counts: Optional[np.ndarray] = None,
        gamma: float = 2.0,
        beta: float = 0.9999,
        reduction: str = "mean",
    ) -> None:
        super().__init__()
        self.gamma = gamma
        self.reduction = reduction

        if class_counts is not None:
            counts = np.array(class_counts, dtype=np.float64)
            effective_num = np.where(counts > 0, 1.0 - np.power(beta, counts), 1.0)
            weights = (1.0 - beta) / np.where(effective_num > 0, effective_num, 1.0)
            weights = weights / weights.mean()
            self.register_buffer(
                "weights", torch.tensor(weights, dtype=torch.float32)
            )
        else:
            self.weights = None

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        probs = torch.sigmoid(logits)
        # p_t: probability of the true class
        p_t = probs * targets + (1.0 - probs) * (1.0 - targets)
        # Focal weight
        focal_weight = (1.0 - p_t).pow(self.gamma)
        # BCE element-wise
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        loss = focal_weight * bce   # (batch, num_classes)

        if self.weights is not None:
            loss = loss * self.weights.unsqueeze(0)

        if self.reduction == "mean":
            return loss.mean()
        return loss.sum()


class LDAMLoss(nn.Module):
    """
    Label-Distribution-Aware Margin (LDAM) loss adapted for multi-label BCE.

    Adds a margin Δ_c to the logit of class c:
        Δ_c = C / n_c^{1/4}
    where C is a constant (max_margin) and n_c is LOCAL class count.

    Reference: Cao et al., "Learning Imbalanced Datasets with
               Label-Distribution-Aware Margin Loss", NeurIPS 2019.

    Parameters
    ----------
    class_counts : per-class sample counts (LOCAL)
    max_margin : float
        Maximum margin C (default 0.5)
    reduction : str
    """

    def __init__(
        self,
        class_counts: np.ndarray,
        max_margin: float = 0.5,
        reduction: str = "mean",
    ) -> None:
        super().__init__()
        self.reduction = reduction
        counts = np.array(class_counts, dtype=np.float64).clip(min=1.0)
        margins = max_margin / np.power(counts, 0.25)
        self.register_buffer(
            "margins", torch.tensor(margins, dtype=torch.float32)
        )

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        # Subtract margin from positive class logits (make it harder)
        adjusted_logits = logits - self.margins.unsqueeze(0) * targets
        loss = F.binary_cross_entropy_with_logits(
            adjusted_logits, targets, reduction="none"
        )
        if self.reduction == "mean":
            return loss.mean()
        return loss.sum()


class StandardBCELoss(nn.Module):
    """Plain Binary Cross-Entropy (baseline)."""

    def __init__(self, reduction: str = "mean") -> None:
        super().__init__()
        self.bce = nn.BCEWithLogitsLoss(reduction=reduction)

    def forward(self, logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
        return self.bce(logits, targets)


def build_loss(
    loss_type: str,
    class_counts: Optional[np.ndarray] = None,
    cfg: Optional[dict] = None,
) -> nn.Module:
    """
    Factory: build the requested loss from config.

    Parameters
    ----------
    loss_type : str
        One of 'ce', 'class_balanced', 'focal', 'ldam'
    class_counts : np.ndarray
        LOCAL per-class counts. Required for class_balanced, focal (optional), ldam.
    cfg : dict
        loss section of fl_config.yaml

    Returns
    -------
    nn.Module loss function
    """
    cfg = cfg or {}
    beta = cfg.get("beta", 0.9999)
    gamma = cfg.get("focal_gamma", 2.0)
    max_margin = cfg.get("ldam_max_margin", 0.5)

    if loss_type == "ce":
        return StandardBCELoss()

    if class_counts is None:
        raise ValueError(
            f"class_counts required for loss_type='{loss_type}'. "
            "These must come from LOCAL data only and must NOT be shared."
        )

    if loss_type == "class_balanced":
        return ClassBalancedBCELoss(class_counts, beta=beta)
    elif loss_type == "focal":
        return FocalBCELoss(class_counts, gamma=gamma, beta=beta)
    elif loss_type == "ldam":
        return LDAMLoss(class_counts, max_margin=max_margin)
    else:
        raise ValueError(
            f"Unknown loss_type: '{loss_type}'. "
            "Choose from: ce, class_balanced, focal, ldam"
        )
