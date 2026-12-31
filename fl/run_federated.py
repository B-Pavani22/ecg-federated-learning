"""
fl/run_federated.py
====================
Entry point for all federated learning experiments.

Usage:
  python fl/run_federated.py --config configs/fl_config.yaml --method fedavg
  python fl/run_federated.py --config configs/fl_config.yaml --method proposed
"""

import argparse
import json
import logging
import os
import sys
from pathlib import Path

# Ensure Ray uses sandbox-accessible directory and disables external auth
PROJECT_ROOT = Path(__file__).resolve().parent.parent
os.environ["RAY_AUTH_MODE"] = "disabled"
os.environ["RAY_TMPDIR"] = str(PROJECT_ROOT / ".ray_tmp")
(PROJECT_ROOT / ".ray_tmp").mkdir(parents=True, exist_ok=True)

import numpy as np
import torch
import yaml
import flwr as fl

sys.path.insert(0, str(Path(__file__).parent.parent))
from fl.server import build_strategy
from fl.strategies.fedavg_strategy import FedAvgClient
from fl.strategies.fedprox_strategy import FedProxClient
from fl.strategies.fedbn_strategy import FedBNClient
from fl.strategies.ditto_strategy import DittoClient
from fl.strategies.proposed_strategy import ProposedClient

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s – %(message)s",
)
log = logging.getLogger("run_federated")

CLIENT_REGISTRY = {
    "fedavg": FedAvgClient,
    "fedprox": FedProxClient,
    "fedbn": FedBNClient,
    "ditto": DittoClient,
    "proposed": ProposedClient,
}

HOSPITAL_IDS = ["hospital_a", "hospital_b", "hospital_c"]


from flwr.common import (
    FitIns, FitRes, EvaluateIns, EvaluateRes,
    GetParametersIns, Parameters,
)
from flwr.server.history import History


def run_in_process_simulation(
    client_fn,
    num_clients: int,
    num_rounds: int,
    strategy: fl.server.strategy.Strategy,
) -> History:
    """
    Lightweight, robust in-process FL simulation loop.
    Executes identical Flower strategy semantics without Ray network/IPC dependencies.
    """
    history = History()
    clients = [client_fn(str(i)) for i in range(num_clients)]

    # Initial model parameters from client 0
    init_res = clients[0].get_parameters(GetParametersIns(config={}))
    current_params = init_res.parameters

    for server_round in range(1, num_rounds + 1):
        log.info("--- Starting FL Round %d / %d ---", server_round, num_rounds)

        # 1. Fit phase
        fit_config = {}
        if hasattr(strategy, "on_fit_config_fn") and strategy.on_fit_config_fn:
            fit_config = strategy.on_fit_config_fn(server_round)
        fit_ins = FitIns(parameters=current_params, config=fit_config)

        fit_results = []
        for i, client in enumerate(clients):
            res = client.fit(fit_ins)
            dummy_proxy = type("ClientProxyMock", (), {"cid": str(i)})()
            fit_results.append((dummy_proxy, res))

        agg_params, _ = strategy.aggregate_fit(server_round, fit_results, failures=[])
        if agg_params is not None:
            current_params = agg_params

        # 2. Evaluate phase
        eval_config = {}
        if hasattr(strategy, "on_evaluate_config_fn") and strategy.on_evaluate_config_fn:
            eval_config = strategy.on_evaluate_config_fn(server_round)
        eval_ins = EvaluateIns(parameters=current_params, config=eval_config)

        eval_results = []
        for i, client in enumerate(clients):
            res = client.evaluate(eval_ins)
            dummy_proxy = type("ClientProxyMock", (), {"cid": str(i)})()
            eval_results.append((dummy_proxy, res))

        loss_agg, _ = strategy.aggregate_evaluate(server_round, eval_results, failures=[])
        if loss_agg is not None:
            history.add_loss_distributed(server_round, loss_agg)

        # Record metrics across clients
        round_macro_f1 = {}
        for dummy_proxy, res in eval_results:
            cid = dummy_proxy.cid
            if res.metrics and "macro_f1" in res.metrics:
                round_macro_f1[cid] = float(res.metrics["macro_f1"])

        if round_macro_f1:
            if "macro_f1" not in history.metrics_distributed:
                history.metrics_distributed["macro_f1"] = []
            history.metrics_distributed["macro_f1"].append((server_round, round_macro_f1))

        log.info(
            "Round %d complete: aggregated_loss=%.4f | client_macro_f1=%s",
            server_round,
            loss_agg if loss_agg is not None else 0.0,
            {k: round(v, 4) for k, v in round_macro_f1.items()},
        )

    return history


def run_simulation(method: str, cfg: dict, seed: int, project_root: Path, engine: str = "native") -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)

    log.info("=" * 60)
    log.info("FL Simulation: method=%s | seed=%d | engine=%s", method, seed, engine)
    log.info("=" * 60)

    processed_root = project_root / "data" / "processed"
    client_cls = CLIENT_REGISTRY[method]

    def client_fn(cid: str) -> fl.client.Client:
        hospital_id = HOSPITAL_IDS[int(cid)]
        processed_dir = processed_root / hospital_id
        return client_cls(
            hospital_id=hospital_id,
            cfg=cfg,
            processed_dir=processed_dir,
            seed=seed,
        )

    strategy = build_strategy(method, cfg)
    num_rounds = cfg["federated"]["num_rounds"]
    num_clients = cfg["federated"]["num_clients"]

    if engine == "ray":
        history = fl.simulation.start_simulation(
            client_fn=client_fn,
            num_clients=num_clients,
            config=fl.server.ServerConfig(num_rounds=num_rounds),
            strategy=strategy,
            client_resources={"num_cpus": 1, "num_gpus": 0.0},
            ray_init_args={"_temp_dir": str(PROJECT_ROOT / ".ray_tmp"), "include_dashboard": False},
        )
    else:
        history = run_in_process_simulation(
            client_fn=client_fn,
            num_clients=num_clients,
            num_rounds=num_rounds,
            strategy=strategy,
        )

    final_metrics = {}
    if history.metrics_distributed:
        last_round_metrics = history.metrics_distributed.get("macro_f1", [])
        if last_round_metrics:
            final_round, client_metrics = last_round_metrics[-1]
            macro_f1_values = list(client_metrics.values())
            final_metrics["macro_f1"] = float(np.mean(macro_f1_values))
            final_metrics["macro_f1_mean"] = float(np.mean(macro_f1_values))
            final_metrics["macro_f1_std"] = float(np.std(macro_f1_values))

    out_dir = project_root / "results" / method / f"seed_{seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "fl_history.json", "w") as f:
        h = {
            "losses_distributed": [(r, v) for r, v in (history.losses_distributed or [])],
            "metrics_distributed": {
                k: [(r, str(v)) for r, v in vals]
                for k, vals in (history.metrics_distributed or {}).items()
            },
        }
        json.dump(h, f, indent=2)
    with open(out_dir / "final_metrics.json", "w") as f:
        json.dump({"method": method, "seed": seed, **final_metrics}, f, indent=2)

    log.info("Results saved to %s", out_dir)
    return final_metrics


def main() -> None:
    parser = argparse.ArgumentParser(description="Run federated learning experiment")
    parser.add_argument("--config", default="configs/fl_config.yaml")
    parser.add_argument("--method", required=True, choices=list(CLIENT_REGISTRY.keys()))
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--num_rounds", type=int, default=None)
    parser.add_argument("--engine", choices=["native", "ray"], default="native")
    args = parser.parse_args()

    project_root = Path(__file__).parent.parent
    with open(project_root / args.config) as f:
        cfg = yaml.safe_load(f)

    if args.num_rounds is not None:
        cfg["federated"]["num_rounds"] = args.num_rounds

    seeds = [args.seed] if args.seed else cfg["experiment"]["seeds"]
    all_results = []
    for seed in seeds:
        result = run_simulation(args.method, cfg, seed, project_root, engine=args.engine)
        all_results.append(result)

    log.info("All seeds complete.")


if __name__ == "__main__":
    main()
