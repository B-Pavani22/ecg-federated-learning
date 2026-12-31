"""
label_mapper.py
===============
Maps dataset-specific labels (SCP codes, SNOMED-CT codes, CPSC integers)
to the unified 9-class label set defined in label_map.yaml.

Design:
- Builds a reverse lookup dict at init time.
- Multi-label: a record can belong to multiple unified classes.
- Unknown codes → "OTHER" (dropped from training targets).
- Label counts for class-balanced loss are computed LOCALLY per client.
  Label counts are NEVER shared with the server.
"""

import logging
from pathlib import Path
from typing import Union

import numpy as np
import yaml

log = logging.getLogger(__name__)


class LabelMapper:
    """
    Maps raw label codes from each dataset to a unified integer class vector.

    Parameters
    ----------
    label_map_path : str | Path
        Path to label_map.yaml
    """

    def __init__(self, label_map_path: Union[str, Path]) -> None:
        with open(label_map_path) as f:
            cfg = yaml.safe_load(f)

        self.classes: list[dict] = cfg["unified_classes"]
        self.num_classes: int = len(self.classes)
        self.rare_class_ids: list[int] = cfg.get("rare_class_ids", [])

        self.class_names: list[str] = [c["name"] for c in self.classes]
        self.rare_classes: list[str] = [
            c["name"] for c in self.classes if c.get("rare", False)
        ]

        # Build reverse lookup: raw_code (uppercased) → unified class id
        self._code_to_id: dict[str, int] = {}
        for cls in self.classes:
            cid = cls["id"]
            for code in cls.get("scp_codes", []):
                self._code_to_id[code.upper()] = cid
            for code in cls.get("snomed_codes", []):
                self._code_to_id[str(code)] = cid
            for code in cls.get("cpsc_codes", []):
                self._code_to_id[str(code)] = cid

        log.info(
            "LabelMapper: %d classes, %d rare, %d code mappings",
            self.num_classes,
            len(self.rare_class_ids),
            len(self._code_to_id),
        )

    def map_labels(self, raw_labels: list[str]) -> np.ndarray:
        """
        Convert a list of raw label codes to a multi-hot vector.

        Parameters
        ----------
        raw_labels : list of str
            E.g. ['NORM', 'SR']  or  ['270492004']  or  ['1', '4']

        Returns
        -------
        np.ndarray of shape (num_classes,), dtype float32
            Multi-hot encoding.  All zeros means no known class found.
        """
        vec = np.zeros(self.num_classes, dtype=np.float32)
        for raw in raw_labels:
            code = str(raw).upper().strip()
            # Try exact match first
            if code in self._code_to_id:
                vec[self._code_to_id[code]] = 1.0
            else:
                # Try stripping trailing numbers/punctuation (e.g. "STD_" → "STD")
                stripped = code.rstrip("_0123456789")
                if stripped in self._code_to_id:
                    vec[self._code_to_id[stripped]] = 1.0
                else:
                    log.debug("Unknown label code: '%s'", raw)
        return vec

    def compute_class_counts(self, label_matrix: np.ndarray) -> np.ndarray:
        """
        Count per-class occurrences in a local label matrix.
        Used for class-balanced loss.  NEVER shared with server.

        Parameters
        ----------
        label_matrix : np.ndarray of shape (n_samples, num_classes)

        Returns
        -------
        counts : np.ndarray of shape (num_classes,)
        """
        counts = label_matrix.sum(axis=0)
        log.info(
            "Local class counts: %s",
            {self.class_names[i]: int(counts[i]) for i in range(self.num_classes)},
        )
        return counts

    def class_weights_effective_number(
        self, counts: np.ndarray, beta: float = 0.9999
    ) -> np.ndarray:
        """
        Effective-number-of-samples class weights (Cui et al., 2019).
        w_c = (1 - beta) / (1 - beta^{n_c})
        Classes with count=0 get weight 1.0.

        Parameters
        ----------
        counts : per-class sample counts (local only)
        beta   : smoothing factor (default 0.9999)

        Returns
        -------
        weights : np.ndarray of shape (num_classes,)
        """
        effective_num = np.where(counts > 0, 1.0 - np.power(beta, counts), 1.0)
        weights = (1.0 - beta) / np.where(effective_num > 0, effective_num, 1.0)
        # Normalize so mean weight = 1
        weights = weights / weights.mean()
        return weights.astype(np.float32)
