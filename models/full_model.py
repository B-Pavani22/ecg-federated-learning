"""
full_model.py
=============
Assembles Backbone + Adapter + Head into a full per-client model.

The model has three named parameter groups so the FL strategy
can precisely control which parameters are aggregated:
  - 'backbone'  → sent to server, aggregated
  - 'adapter'   → local only
  - 'head'      → local only

Provides helpers to extract / inject backbone state-dicts for FL.
"""

import logging
from typing import Optional

import torch
import torch.nn as nn

from models.backbone import CNNTransformerBackbone
from models.adapter import BottleneckAdapter, LocalClassifierHead

log = logging.getLogger(__name__)


class ECGPersonalizedModel(nn.Module):
    """
    Full personalized ECG model: Backbone → Adapter → Head.

    Parameters
    ----------
    backbone_kwargs : dict
        Keyword arguments for CNNTransformerBackbone
    adapter_bottleneck_size : int
        Bottleneck size for the adapter (ablation parameter)
    num_classes : int
    dropout : float
    """

    def __init__(
        self,
        backbone_kwargs: Optional[dict] = None,
        adapter_bottleneck_size: int = 32,
        num_classes: int = 9,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        backbone_kwargs = backbone_kwargs or {}

        self.backbone = CNNTransformerBackbone(**backbone_kwargs)
        d_model = self.backbone.d_model

        self.adapter = BottleneckAdapter(
            d_model=d_model,
            bottleneck_size=adapter_bottleneck_size,
            dropout=dropout,
        )

        self.head = LocalClassifierHead(
            d_model=d_model,
            num_classes=num_classes,
            dropout=dropout,
        )

        log.info(
            "ECGPersonalizedModel: backbone=%d params | adapter=%d params | head=%d params",
            self.backbone.count_parameters(),
            self.adapter.num_parameters,
            sum(p.numel() for p in self.head.parameters()),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Parameters
        ----------
        x : (batch, num_leads, seq_len)

        Returns
        -------
        logits : (batch, num_classes) – raw logits
        """
        features = self.backbone(x)        # (B, d_model)
        features = self.adapter(features)  # (B, d_model)  – personalized
        logits = self.head(features)       # (B, num_classes)
        return logits

    # ── FL parameter management ───────────────────────────────────────────────

    def get_backbone_state_dict(self) -> dict:
        """Extract only backbone parameters (what gets aggregated by FL server)."""
        return {k: v.clone() for k, v in self.backbone.state_dict().items()}

    def set_backbone_state_dict(self, state_dict: dict) -> None:
        """Inject aggregated backbone parameters from server."""
        self.backbone.load_state_dict(state_dict, strict=True)

    def get_local_state_dict(self) -> dict:
        """Extract local (adapter + head) parameters."""
        local = {}
        for k, v in self.adapter.state_dict().items():
            local[f"adapter.{k}"] = v.clone()
        for k, v in self.head.state_dict().items():
            local[f"head.{k}"] = v.clone()
        return local

    def freeze_backbone(self) -> None:
        """Freeze backbone during local-only adapter tuning."""
        for p in self.backbone.parameters():
            p.requires_grad = False
        log.debug("Backbone frozen.")

    def unfreeze_backbone(self) -> None:
        """Unfreeze backbone for joint training."""
        for p in self.backbone.parameters():
            p.requires_grad = True
        log.debug("Backbone unfrozen.")

    def freeze_local(self) -> None:
        """Freeze adapter + head (used in some ablations)."""
        for p in self.adapter.parameters():
            p.requires_grad = False
        for p in self.head.parameters():
            p.requires_grad = False

    def unfreeze_local(self) -> None:
        for p in self.adapter.parameters():
            p.requires_grad = True
        for p in self.head.parameters():
            p.requires_grad = True

    def parameter_groups(self, lr: float = 1e-3, adapter_lr_scale: float = 2.0) -> list:
        """
        Return optimizer parameter groups.
        Adapter uses a higher LR than the backbone for faster local adaptation.
        """
        return [
            {"params": self.backbone.parameters(), "lr": lr, "name": "backbone"},
            {"params": self.adapter.parameters(), "lr": lr * adapter_lr_scale, "name": "adapter"},
            {"params": self.head.parameters(), "lr": lr * adapter_lr_scale, "name": "head"},
        ]


def build_model_from_config(cfg: dict, hospital_id: Optional[str] = None) -> ECGPersonalizedModel:
    """
    Factory function to build a model from the YAML config.

    Parameters
    ----------
    cfg : dict
        Content of fl_config.yaml
    hospital_id : str, optional
        Used for logging only

    Returns
    -------
    ECGPersonalizedModel
    """
    model_cfg = cfg["model"]
    backbone_kwargs = {
        "num_leads": model_cfg["num_leads"],
        "cnn_channels": model_cfg["cnn_channels"],
        "cnn_kernel_size": model_cfg["cnn_kernel_size"],
        "d_model": model_cfg["d_model"],
        "nhead": model_cfg["nhead"],
        "num_transformer_layers": model_cfg["num_transformer_layers"],
        "dim_feedforward": model_cfg["dim_feedforward"],
        "dropout": model_cfg["dropout"],
    }

    model = ECGPersonalizedModel(
        backbone_kwargs=backbone_kwargs,
        adapter_bottleneck_size=model_cfg["default_adapter_size"],
        num_classes=model_cfg["num_classes"],
        dropout=model_cfg["dropout"],
    )

    if hospital_id:
        log.info("Built model for %s", hospital_id)
    return model
