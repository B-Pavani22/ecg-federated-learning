"""
fl/client.py
============
Flower FL client for the ECG federated learning experiments.

The client wraps:
  - Local ECGPersonalizedModel (backbone + adapter + head)
  - Trainer for local training
  - Logic to send/receive ONLY backbone parameters to/from server
    (adapter and head stay LOCAL - privacy guarantee)
"""

import logging
import sys
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import flwr as fl
from flwr.common import (
    FitIns, FitRes, EvaluateIns, EvaluateRes,
    GetParametersIns, GetParametersRes, Parameters,
    ndarrays_to_parameters, parameters_to_ndarrays, Status, Code,
)

sys.path.insert(0, str(Path(__file__).parent.parent))
from data.dataset import get_dataloader
from models.full_model import ECGPersonalizedModel, build_model_from_config
from training.trainer import Trainer, build_optimizer, build_scheduler
from training.losses import build_loss

log = logging.getLogger(__name__)


def model_to_parameters(model: ECGPersonalizedModel) -> Parameters:
    """Extract backbone state dict as Flower Parameters (list of ndarrays)."""
    state = model.get_backbone_state_dict()
    arrays = [v.cpu().numpy() for v in state.values()]
    return ndarrays_to_parameters(arrays)


def parameters_to_model(model: ECGPersonalizedModel, parameters: Parameters) -> None:
    """Inject Flower Parameters into the model backbone."""
    arrays = parameters_to_ndarrays(parameters)
    state = model.get_backbone_state_dict()
    keys = list(state.keys())
    new_state = {k: torch.tensor(v) for k, v in zip(keys, arrays)}
    model.set_backbone_state_dict(new_state)


class ECGClient(fl.client.Client):
    """
    Flower client for ECG federated learning.
    """

    def __init__(
        self,
        hospital_id: str,
        cfg: dict,
        processed_dir: Path,
        seed: int = 42,
        adapter_bottleneck_size: Optional[int] = None,
        loss_type: Optional[str] = None,
    ) -> None:
        self.hospital_id = hospital_id
        self.cfg = cfg
        self.processed_dir = Path(processed_dir)
        self.seed = seed

        batch_size = cfg["training"]["batch_size"]
        self.train_loader = get_dataloader(processed_dir, "train", batch_size=batch_size, augment=True)
        self.val_loader = get_dataloader(processed_dir, "val", batch_size=batch_size, augment=False)
        self.test_loader = get_dataloader(processed_dir, "test", batch_size=batch_size, augment=False)

        self.class_counts = self.train_loader.dataset.class_counts

        cfg_copy = dict(cfg)
        if adapter_bottleneck_size is not None:
            cfg_copy["model"] = dict(cfg["model"])
            cfg_copy["model"]["default_adapter_size"] = adapter_bottleneck_size

        self.model = build_model_from_config(cfg_copy, hospital_id)

        actual_loss_type = loss_type or cfg["loss"]["type"]
        self.loss_fn = build_loss(actual_loss_type, self.class_counts, cfg["loss"])

        self.device = torch.device(
            cfg["experiment"]["device"] if torch.cuda.is_available() else "cpu"
        )

    def _build_trainer(self) -> Trainer:
        optimizer = build_optimizer(self.model, self.cfg)
        scheduler = build_scheduler(optimizer, self.cfg, self.cfg["federated"]["num_rounds"])
        return Trainer(self.model, self.loss_fn, optimizer, scheduler, str(self.device))

    def get_parameters(self, ins: GetParametersIns) -> GetParametersRes:
        params = model_to_parameters(self.model)
        return GetParametersRes(
            status=Status(code=Code.OK, message=""),
            parameters=params,
        )

    def set_parameters(self, parameters: Parameters) -> None:
        parameters_to_model(self.model, parameters)

    def fit(self, ins: FitIns) -> FitRes:
        self.set_parameters(ins.parameters)
        local_epochs = self.cfg["training"]["local_epochs"]
        trainer = self._build_trainer()
        history = trainer.train(
            self.train_loader, None, epochs=local_epochs, verbose=False
        )
        avg_loss = history[-1].get("train_loss", 0.0) if history else 0.0

        return FitRes(
            status=Status(code=Code.OK, message=""),
            parameters=model_to_parameters(self.model),
            num_examples=len(self.train_loader.dataset),
            metrics={"train_loss": float(avg_loss)},
        )

    def evaluate(self, ins: EvaluateIns) -> EvaluateRes:
        self.set_parameters(ins.parameters)
        trainer = self._build_trainer()
        metrics = trainer.evaluate(self.test_loader)
        return EvaluateRes(
            status=Status(code=Code.OK, message=""),
            loss=float(metrics.get("val_loss", 0.0)),
            num_examples=len(self.test_loader.dataset),
            metrics={
                k: float(v) for k, v in metrics.items()
                if isinstance(v, (int, float))
            },
        )
