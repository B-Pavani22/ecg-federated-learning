"""
fl/strategies/proposed_strategy.py
=====================================
Proposed method: Shared backbone + Local adapters + Local class-balanced loss.

Key properties:
  - Server aggregates ONLY backbone parameters.
  - Adapters and heads are LOCAL (never sent to server).
  - Each client uses a local class-balanced loss computed from LOCAL counts.
  - Privacy: label distribution is never shared.
  - Communication cost: same as aggregating backbone only (< FedAvg).
"""
import logging
import sys
from pathlib import Path

import torch
import torch.nn as nn
import flwr as fl
from flwr.common import (
    FitIns, FitRes, EvaluateIns, EvaluateRes,
    Status, Code,
)

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from fl.client import ECGClient, model_to_parameters, parameters_to_model

log = logging.getLogger(__name__)


class ProposedClient(ECGClient):
    """
    Proposed personalized FL client.
    """

    def fit(self, ins: FitIns) -> FitRes:
        parameters_to_model(self.model, ins.parameters)

        local_epochs = int(ins.config.get("local_epochs",
                           self.cfg["training"]["local_epochs"]))
        server_round = int(ins.config.get("server_round", 1))

        self.model.unfreeze_backbone()
        self.model.unfreeze_local()

        from training.trainer import Trainer, build_optimizer, build_scheduler
        optimizer = build_optimizer(self.model, self.cfg)
        scheduler = build_scheduler(
            optimizer, self.cfg, self.cfg["federated"]["num_rounds"]
        )
        for _ in range(server_round - 1):
            scheduler.step()

        trainer = Trainer(
            self.model, self.loss_fn, optimizer, scheduler, str(self.device)
        )
        history = trainer.train(
            self.train_loader, None, epochs=local_epochs, verbose=False
        )
        avg_loss = history[-1].get("train_loss", 0.0) if history else 0.0

        return FitRes(
            status=Status(code=Code.OK, message=""),
            parameters=model_to_parameters(self.model),
            num_examples=len(self.train_loader.dataset),
            metrics={"train_loss": float(avg_loss), "method": "proposed"},
        )

    def evaluate(self, ins: EvaluateIns) -> EvaluateRes:
        parameters_to_model(self.model, ins.parameters)
        from training.trainer import Trainer, build_optimizer
        optimizer = build_optimizer(self.model, self.cfg)
        trainer = Trainer(self.model, self.loss_fn, optimizer, None, str(self.device))
        metrics = trainer.evaluate(self.test_loader)
        return EvaluateRes(
            status=Status(code=Code.OK, message=""),
            loss=float(metrics.get("val_loss", 0.0)),
            num_examples=len(self.test_loader.dataset),
            metrics={k: float(v) for k, v in metrics.items() if isinstance(v, (int, float))},
        )
