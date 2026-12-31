"""
fl/strategies/ditto_strategy.py
=================================
Ditto: each client maintains both a global model (w) and a local model (v).
  - Global model is updated by FedAvg aggregation.
  - Local model minimizes: loss(v) + (λ/2)||v - w||²
"""
import logging
import sys
from pathlib import Path
import copy

import torch
import torch.nn as nn
import numpy as np
import flwr as fl
from flwr.common import (
    FitIns, FitRes, EvaluateIns, EvaluateRes,
    Status, Code,
)

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from fl.client import ECGClient

log = logging.getLogger(__name__)


class DittoClient(ECGClient):
    """
    Ditto client: maintains a global model (sent to server)
    and a personalized local model (never sent).
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.local_model = copy.deepcopy(self.model)

    def fit(self, ins: FitIns) -> FitRes:
        lambda_reg = float(ins.config.get("lambda_reg",
                           self.cfg["baselines"]["ditto"]["lambda_reg"]))
        local_epochs = int(ins.config.get("local_epochs",
                           self.cfg["training"]["local_epochs"]))

        from fl.client import parameters_to_model
        parameters_to_model(self.model, ins.parameters)

        from training.trainer import Trainer, build_optimizer
        opt_g = build_optimizer(self.model, self.cfg)
        trainer_g = Trainer(self.model, self.loss_fn, opt_g, None, str(self.device))
        trainer_g.train(self.train_loader, None, epochs=local_epochs, verbose=False)

        device = self.device
        self.local_model.to(device)
        opt_l = build_optimizer(self.local_model, self.cfg)
        global_params = {n: p.clone().detach() for n, p in self.model.named_parameters()}

        self.local_model.train()
        for _ in range(local_epochs):
            for signals, labels in self.train_loader:
                signals = signals.to(device)
                labels = labels.to(device)
                opt_l.zero_grad()
                logits = self.local_model(signals)
                task_loss = self.loss_fn(logits, labels)
                prox = sum(
                    torch.norm(p - global_params[n]) ** 2
                    for n, p in self.local_model.named_parameters()
                    if n in global_params
                )
                loss = task_loss + (lambda_reg / 2.0) * prox
                loss.backward()
                nn.utils.clip_grad_norm_(self.local_model.parameters(), 1.0)
                opt_l.step()

        from fl.client import model_to_parameters
        return FitRes(
            status=Status(code=Code.OK, message=""),
            parameters=model_to_parameters(self.model),
            num_examples=len(self.train_loader.dataset),
            metrics={"lambda_reg": lambda_reg},
        )

    def evaluate(self, ins: EvaluateIns) -> EvaluateRes:
        from training.trainer import Trainer, build_optimizer
        opt = build_optimizer(self.local_model, self.cfg)
        trainer = Trainer(self.local_model, self.loss_fn, opt, None, str(self.device))
        metrics = trainer.evaluate(self.test_loader)
        return EvaluateRes(
            status=Status(code=Code.OK, message=""),
            loss=float(metrics.get("val_loss", 0.0)),
            num_examples=len(self.test_loader.dataset),
            metrics={k: float(v) for k, v in metrics.items() if isinstance(v, (int, float))},
        )
