"""
fl/strategies/fedbn_strategy.py
=================================
FedBN: aggregate everything EXCEPT BatchNorm layers.
BN stats stay local -> better handling of non-IID feature distributions.
"""
import logging
import sys
from pathlib import Path

import torch
import torch.nn as nn
import numpy as np
import flwr as fl
from flwr.common import (
    FitIns, FitRes, EvaluateIns, EvaluateRes, GetParametersIns, GetParametersRes,
    ndarrays_to_parameters, parameters_to_ndarrays, Status, Code,
)

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from fl.client import ECGClient

log = logging.getLogger(__name__)


def _is_bn_key(k: str) -> bool:
    """Identify BatchNorm parameters and running statistics in backbone."""
    if "running_mean" in k or "running_var" in k or "num_batches_tracked" in k:
        return True
    if k.startswith("cnn_blocks.") and (".1.weight" in k or ".1.bias" in k):
        return True
    return False


class FedBNClient(ECGClient):
    """
    FedBN client: excludes BN parameters from aggregation.
    BatchNorm layers and running statistics remain strictly local.
    """

    def _get_non_bn_parameters(self):
        bb = self.model.get_backbone_state_dict()
        filtered = {k: v for k, v in bb.items() if not _is_bn_key(k)}
        arrays = [v.cpu().numpy() for v in filtered.values()]
        return ndarrays_to_parameters(arrays), list(filtered.keys())

    def _set_non_bn_parameters(self, parameters):
        arrays = parameters_to_ndarrays(parameters)
        bb = self.model.get_backbone_state_dict()
        filtered_keys = [k for k in bb.keys() if not _is_bn_key(k)]
        if len(arrays) == len(filtered_keys):
            for k, arr in zip(filtered_keys, arrays):
                bb[k] = torch.tensor(arr)
            self.model.set_backbone_state_dict(bb)
        else:
            log.warning(
                "FedBN param count mismatch: expected %d, got %d. Skipping param load.",
                len(filtered_keys),
                len(arrays),
            )

    def get_parameters(self, ins):
        params, _ = self._get_non_bn_parameters()
        return GetParametersRes(status=Status(code=Code.OK, message=""), parameters=params)

    def fit(self, ins: FitIns) -> FitRes:
        self._set_non_bn_parameters(ins.parameters)

        local_epochs = int(ins.config.get("local_epochs", self.cfg["training"]["local_epochs"]))
        from training.trainer import Trainer, build_optimizer, build_scheduler
        optimizer = build_optimizer(self.model, self.cfg)
        scheduler = build_scheduler(optimizer, self.cfg, self.cfg["federated"]["num_rounds"])
        trainer = Trainer(self.model, self.loss_fn, optimizer, scheduler, str(self.device))
        trainer.train(self.train_loader, None, epochs=local_epochs, verbose=False)

        params, _ = self._get_non_bn_parameters()
        return FitRes(
            status=Status(code=Code.OK, message=""),
            parameters=params,
            num_examples=len(self.train_loader.dataset),
            metrics={"method": "fedbn"},
        )

    def evaluate(self, ins: EvaluateIns) -> EvaluateRes:
        self._set_non_bn_parameters(ins.parameters)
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
