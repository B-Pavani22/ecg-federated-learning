"""
fl/server.py
============
Flower server strategy factory.
Wraps FedAvg, FedProx, FedBN, Ditto, and the proposed method.
"""

import logging
from typing import Callable, Optional, Union

import flwr as fl
from flwr.server.strategy import FedAvg

log = logging.getLogger(__name__)


def build_strategy(method: str, cfg: dict, **kwargs) -> fl.server.strategy.Strategy:
    fraction_fit = cfg["federated"]["fraction_fit"]
    fraction_eval = cfg["federated"]["fraction_evaluate"]
    min_clients = cfg["federated"]["num_clients"]

    common_kwargs = dict(
        fraction_fit=fraction_fit,
        fraction_evaluate=fraction_eval,
        min_fit_clients=min_clients,
        min_evaluate_clients=min_clients,
        min_available_clients=min_clients,
    )

    if method == "fedavg":
        return FedAvg(**common_kwargs)

    elif method == "fedprox":
        mu = cfg["baselines"]["fedprox"]["mu"]

        def fit_config_fn(server_round: int) -> dict:
            return {"mu": mu, "local_epochs": cfg["training"]["local_epochs"]}

        return FedAvg(
            **common_kwargs,
            on_fit_config_fn=fit_config_fn,
        )

    elif method in ("fedbn", "ditto", "proposed"):
        def fit_config_fn(server_round: int) -> dict:
            conf = {
                "method": method,
                "server_round": server_round,
                "local_epochs": cfg["training"]["local_epochs"],
            }
            if method == "ditto":
                conf["lambda_reg"] = cfg["baselines"]["ditto"]["lambda_reg"]
            return conf

        return FedAvg(
            **common_kwargs,
            on_fit_config_fn=fit_config_fn,
        )

    else:
        raise ValueError(f"Unknown FL method: '{method}'")
