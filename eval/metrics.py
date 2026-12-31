"""
metrics.py
==========
Evaluation metrics for multi-label ECG arrhythmia classification.

Metrics:
  - Macro-averaged F1 score
  - Per-class precision, recall, F1
  - Per-client variance of macro-F1 (computed by the evaluator)
  - Communication cost in bytes per round

Design:
  - Threshold: 0.5 on sigmoid output for binary predictions.
  - Macro-F1: unweighted mean over all classes (rare classes count equally).
  - Reports per-class recall explicitly to highlight rare-class performance.
"""

import numpy as np
import torch
from typing import Union


def _to_numpy(x: Union[torch.Tensor, np.ndarray]) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def compute_metrics(
    logits: Union[torch.Tensor, np.ndarray],
    targets: Union[torch.Tensor, np.ndarray],
    threshold: float = 0.5,
    class_names: list = None,
    rare_class_ids: list = None,
) -> dict:
    """
    Compute classification metrics from raw logits and multi-hot targets.

    Parameters
    ----------
    logits : (N, num_classes) – raw model output (before sigmoid)
    targets : (N, num_classes) – multi-hot ground truth
    threshold : float
        Decision threshold for binary prediction (default 0.5)
    class_names : list of str, optional
    rare_class_ids : list of int, optional
        If provided, also returns mean recall over rare classes.

    Returns
    -------
    dict with keys:
        macro_f1, macro_precision, macro_recall,
        per_class_f1, per_class_precision, per_class_recall,
        rare_class_recall (if rare_class_ids provided)
    """
    logits = _to_numpy(logits)
    targets = _to_numpy(targets)

    probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -20.0, 20.0)))   # sigmoid with numerical clamp
    preds = (probs >= threshold).astype(np.float32)

    n_classes = targets.shape[1]
    class_names = class_names or [str(i) for i in range(n_classes)]

    per_class_precision = np.zeros(n_classes)
    per_class_recall = np.zeros(n_classes)
    per_class_f1 = np.zeros(n_classes)

    for c in range(n_classes):
        tp = np.sum((preds[:, c] == 1) & (targets[:, c] == 1))
        fp = np.sum((preds[:, c] == 1) & (targets[:, c] == 0))
        fn = np.sum((preds[:, c] == 0) & (targets[:, c] == 1))

        prec = tp / (tp + fp + 1e-9)
        rec = tp / (tp + fn + 1e-9)
        f1 = 2 * prec * rec / (prec + rec + 1e-9)

        per_class_precision[c] = prec
        per_class_recall[c] = rec
        per_class_f1[c] = f1

    macro_precision = per_class_precision.mean()
    macro_recall = per_class_recall.mean()
    macro_f1 = per_class_f1.mean()

    result = {
        "macro_f1": float(macro_f1),
        "macro_precision": float(macro_precision),
        "macro_recall": float(macro_recall),
        "per_class_f1": {class_names[i]: float(per_class_f1[i]) for i in range(n_classes)},
        "per_class_precision": {class_names[i]: float(per_class_precision[i]) for i in range(n_classes)},
        "per_class_recall": {class_names[i]: float(per_class_recall[i]) for i in range(n_classes)},
    }

    if rare_class_ids:
        rare_recalls = [per_class_recall[i] for i in rare_class_ids]
        result["rare_class_recall"] = float(np.mean(rare_recalls))

    return result


def communication_cost_bytes(
    model_state_dict: dict,
    aggregate_backbone: bool = True,
    aggregate_adapters: bool = False,
    aggregate_heads: bool = False,
    num_clients: int = 3,
) -> dict:
    """
    Compute communication cost in bytes for one FL round.

    Per round, each client sends (upload) and receives (download):
      - Backbone params if aggregate_backbone
      - Adapter params if aggregate_adapters
      - Head params if aggregate_heads
    """
    def _count_bytes(state_dict: dict, prefix_filter: str) -> int:
        total = 0
        for k, v in state_dict.items():
            if k.startswith(prefix_filter):
                total += v.numel() * v.element_size()   # float32 = 4 bytes
        return total

    backbone_bytes = _count_bytes(model_state_dict, "backbone") if aggregate_backbone else 0
    adapter_bytes = _count_bytes(model_state_dict, "adapter") if aggregate_adapters else 0
    head_bytes = _count_bytes(model_state_dict, "head") if aggregate_heads else 0

    per_client_bytes = backbone_bytes + adapter_bytes + head_bytes
    upload_total = per_client_bytes * num_clients        # all clients -> server
    download_total = per_client_bytes * num_clients      # server -> all clients
    total_bytes = upload_total + download_total

    return {
        "backbone_bytes": backbone_bytes,
        "adapter_bytes": adapter_bytes,
        "head_bytes": head_bytes,
        "bytes_per_client": per_client_bytes,
        "total_bytes_round": total_bytes,
        "total_MB_round": total_bytes / (1024 ** 2),
    }


def compute_per_client_variance(client_macro_f1s: list[float]) -> float:
    """Variance of macro-F1 scores across clients (fairness metric)."""
    arr = np.array(client_macro_f1s)
    return float(arr.var())
