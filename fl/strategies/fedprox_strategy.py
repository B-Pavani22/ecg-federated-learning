"""
fl/strategies/fedprox_strategy.py
===================================
FedProx client adds proximal regularization:
  loss_local = loss_task + (mu/2) * ||w - w_global||^2
"""
import logging
import sys
from pathlib import Path

import torch
import torch.nn as nn
import flwr as fl
from flwr.common import (
    FitIns, FitRes, ndarrays_to_parameters, Status, Code,
)

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from fl.client import ECGClient

log = logging.getLogger(__name__)


class FedProxClient(ECGClient):
    """
    FedProx client: standard FedAvg + proximal regularization term.
    """

    def fit(self, ins: FitIns) -> FitRes:
        self.set_parameters(ins.parameters)
        mu = float(ins.config.get("mu", self.cfg["baselines"]["fedprox"]["mu"]))
        local_epochs = int(ins.config.get("local_epochs", self.cfg["training"]["local_epochs"]))

        global_params = {n: p.clone().detach() for n, p in self.model.named_parameters()}

        from training.trainer import build_optimizer
        optimizer = build_optimizer(self.model, self.cfg)
        device = self.device

        self.model.train()
        self.model.to(device)

        for _ in range(local_epochs):
            for signals, labels in self.train_loader:
                signals = signals.to(device)
                labels = labels.to(device)
                optimizer.zero_grad()
                logits = self.model(signals)
                task_loss = self.loss_fn(logits, labels)
                prox = sum(
                    torch.norm(p - global_params[n]) ** 2
                    for n, p in self.model.named_parameters()
                    if n in global_params
                )
                loss = task_loss + (mu / 2.0) * prox
                loss.backward()
                nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()

        arrays = [v.cpu().numpy() for v in self.model.state_dict().values()]
        return FitRes(
            status=Status(code=Code.OK, message=""),
            parameters=ndarrays_to_parameters(arrays),
            num_examples=len(self.train_loader.dataset),
            metrics={"mu": mu},
        )
