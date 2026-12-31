"""
test_losses.py
==============
Unit tests for multi-label loss functions:
- StandardBCELoss
- ClassBalancedBCELoss
- FocalBCELoss
- LDAMLoss
- Factory build_loss function
"""

import numpy as np
import pytest
import torch

from training.losses import (
    StandardBCELoss,
    ClassBalancedBCELoss,
    FocalBCELoss,
    LDAMLoss,
    build_loss,
)


@pytest.fixture
def dummy_batch():
    batch_size = 16
    num_classes = 9
    logits = torch.randn(batch_size, num_classes, requires_grad=True)
    # Multi-hot targets
    targets = (torch.rand(batch_size, num_classes) > 0.7).float()
    counts = np.array([1000, 500, 50, 40, 300, 20, 15, 60, 45], dtype=np.float32)
    return logits, targets, counts


def test_standard_bce(dummy_batch):
    logits, targets, _ = dummy_batch
    loss_fn = StandardBCELoss()
    loss = loss_fn(logits, targets)
    assert loss.dim() == 0  # scalar
    assert loss.item() > 0
    loss.backward()
    assert logits.grad is not None


def test_class_balanced_bce(dummy_batch):
    logits, targets, counts = dummy_batch
    loss_fn = ClassBalancedBCELoss(counts, beta=0.9999)
    loss = loss_fn(logits, targets)
    assert loss.dim() == 0
    assert loss.item() > 0

    # Rare classes should receive higher loss weights
    weights = loss_fn.weights.cpu().numpy()
    # counts[0] (1000) > counts[6] (15) -> weights[6] > weights[0]
    assert weights[6] > weights[0]


def test_focal_bce(dummy_batch):
    logits, targets, counts = dummy_batch
    loss_fn = FocalBCELoss(class_counts=counts, gamma=2.0)
    loss = loss_fn(logits, targets)
    assert loss.dim() == 0
    assert loss.item() > 0


def test_ldam_loss(dummy_batch):
    logits, targets, counts = dummy_batch
    loss_fn = LDAMLoss(class_counts=counts, max_margin=0.5)
    loss = loss_fn(logits, targets)
    assert loss.dim() == 0
    assert loss.item() > 0


def test_build_loss_factory(dummy_batch):
    _, _, counts = dummy_batch
    cfg = {"beta": 0.9999, "focal_gamma": 2.0, "ldam_max_margin": 0.5}

    loss_ce = build_loss("ce", counts, cfg)
    assert isinstance(loss_ce, StandardBCELoss)

    loss_cb = build_loss("class_balanced", counts, cfg)
    assert isinstance(loss_cb, ClassBalancedBCELoss)

    loss_focal = build_loss("focal", counts, cfg)
    assert isinstance(loss_focal, FocalBCELoss)

    loss_ldam = build_loss("ldam", counts, cfg)
    assert isinstance(loss_ldam, LDAMLoss)

    with pytest.raises(ValueError):
        build_loss("unknown_loss", counts, cfg)
