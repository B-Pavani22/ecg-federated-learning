"""
fl/strategies/fedavg_strategy.py
=================================
Standard FedAvg baseline client.
Sends full backbone to server; no adapters, no local head.
"""
import logging
import sys
from pathlib import Path

import flwr as fl
from flwr.common import (
    FitIns, FitRes, Parameters,
    ndarrays_to_parameters, Status, Code,
)
import torch

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from fl.client import ECGClient

log = logging.getLogger(__name__)


class FedAvgClient(ECGClient):
    """
    FedAvg client: aggregates the FULL model (backbone + head).
    """

    def fit(self, ins: FitIns) -> FitRes:
        self.set_parameters(ins.parameters)
        local_epochs = ins.config.get("local_epochs", self.cfg["training"]["local_epochs"])
        from training.trainer import Trainer, build_optimizer, build_scheduler
        optimizer = build_optimizer(self.model, self.cfg)
        scheduler = build_scheduler(optimizer, self.cfg, self.cfg["federated"]["num_rounds"])
        trainer = Trainer(self.model, self.loss_fn, optimizer, scheduler, str(self.device))
        history = trainer.train(self.train_loader, None, epochs=int(local_epochs), verbose=False)
        avg_loss = history[-1].get("train_loss", 0.0) if history else 0.0
        return FitRes(
            status=Status(code=Code.OK, message=""),
            parameters=self._full_model_parameters(),
            num_examples=len(self.train_loader.dataset),
            metrics={"train_loss": float(avg_loss)},
        )

    def _full_model_parameters(self) -> Parameters:
        arrays = [v.cpu().numpy() for v in self.model.state_dict().values()]
        return ndarrays_to_parameters(arrays)
