"""
test_adapter.py
===============
Unit tests for:
- BottleneckAdapter forward pass and near-identity initialization
- Parameter count and freezing/unfreezing logic
- Separation of backbone vs local (adapter + head) state dicts
"""

import pytest
import torch
from models.adapter import BottleneckAdapter, LocalClassifierHead
from models.full_model import ECGPersonalizedModel


def test_bottleneck_adapter_forward():
    d_model = 128
    bottleneck_size = 32
    adapter = BottleneckAdapter(d_model=d_model, bottleneck_size=bottleneck_size)
    x = torch.randn(8, d_model)

    # Output shape check
    out = adapter(x)
    assert out.shape == (8, d_model)

    # Initial state check: adapter starts as near-identity due to zero up-proj init
    diff = torch.abs(out - x).max().item()
    assert diff < 1e-4, f"Adapter not near-identity at initialization: max diff = {diff}"


def test_local_classifier_head():
    d_model = 128
    num_classes = 9
    head = LocalClassifierHead(d_model=d_model, num_classes=num_classes)
    x = torch.randn(8, d_model)
    logits = head(x)
    assert logits.shape == (8, num_classes)


def test_full_model_freezing_and_aggregation():
    model = ECGPersonalizedModel(
        backbone_kwargs={"num_leads": 12, "cnn_channels": [16, 32], "d_model": 32, "num_transformer_layers": 1},
        adapter_bottleneck_size=8,
        num_classes=9,
    )

    # Verify parameter extraction
    backbone_sd = model.get_backbone_state_dict()
    assert len(backbone_sd) > 0
    # Ensure adapter and head parameters are NOT in backbone_sd
    for k in backbone_sd.keys():
        assert "adapter" not in k
        assert "head" not in k

    # Test freezing backbone
    model.freeze_backbone()
    for p in model.backbone.parameters():
        assert not p.requires_grad
    # Adapter and head should still be trainable
    for p in model.adapter.parameters():
        assert p.requires_grad
    for p in model.head.parameters():
        assert p.requires_grad

    # Test unfreezing
    model.unfreeze_backbone()
    for p in model.backbone.parameters():
        assert p.requires_grad

    # Test setting backbone state dict
    modified_sd = {k: v + 0.1 for k, v in backbone_sd.items()}
    model.set_backbone_state_dict(modified_sd)
    new_sd = model.get_backbone_state_dict()
    first_key = list(new_sd.keys())[0]
    assert torch.allclose(new_sd[first_key], modified_sd[first_key])
