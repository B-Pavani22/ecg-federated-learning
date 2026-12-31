"""
dataset.py
==========
PyTorch Dataset for processed ECG data.
Loads from .npy files produced by preprocess.py.

Design:
- ECGDataset wraps signals.npy + labels.npy for one hospital.
- Returns (signal_tensor, label_tensor) pairs.
- split='train'|'val'|'test' selects indices from split_idx.json.
- Optional on-the-fly augmentation (Gaussian noise, amplitude scaling)
  applied only to training split.
"""

import json
import logging
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader

log = logging.getLogger(__name__)


class ECGDataset(Dataset):
    """
    PyTorch Dataset for a single hospital's processed ECG data.

    Parameters
    ----------
    processed_dir : Path
        Directory containing signals.npy, labels.npy, split_idx.json
    split : str
        One of 'train', 'val', 'test', 'all'
    augment : bool
        Apply on-the-fly augmentation (train split only)
    """

    def __init__(
        self,
        processed_dir: Path,
        split: str = "train",
        augment: bool = True,
    ) -> None:
        self.processed_dir = Path(processed_dir)
        self.split = split
        self.augment = augment and split == "train"

        # Load arrays
        self.signals = np.load(self.processed_dir / "signals.npy", mmap_mode="r")
        self.labels = np.load(self.processed_dir / "labels.npy")
        ids_path = self.processed_dir / "record_ids.npy"
        self.record_ids = (
            np.load(ids_path, allow_pickle=True) if ids_path.exists() else None
        )

        # Select split indices
        if split == "all":
            self.indices = np.arange(len(self.signals))
        else:
            split_path = self.processed_dir / "split_idx.json"
            if not split_path.exists():
                raise FileNotFoundError(f"split_idx.json not found in {self.processed_dir}")
            with open(split_path) as f:
                split_dict = json.load(f)
            if split not in split_dict:
                raise KeyError(f"Split '{split}' not in split_idx.json (keys: {list(split_dict.keys())})")
            self.indices = np.array(split_dict[split])

        log.info(
            "ECGDataset[%s/%s]: %d records, signals %s",
            self.processed_dir.name,
            split,
            len(self.indices),
            self.signals.shape,
        )

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, item: int) -> Tuple[torch.Tensor, torch.Tensor]:
        idx = self.indices[item]
        sig = self.signals[idx].copy()   # (12, 5000) float32
        lbl = self.labels[idx].copy()    # (9,) float32

        if self.augment:
            sig = self._augment(sig)

        return torch.from_numpy(sig), torch.from_numpy(lbl)

    @staticmethod
    def _augment(sig: np.ndarray) -> np.ndarray:
        """
        Lightweight on-the-fly augmentation (training only):
        - Gaussian noise (SNR ~20 dB)
        - Random amplitude scaling (±10%)
        - Random sign flip of random lead (simulates electrode reversal)
        """
        # Gaussian noise
        noise_std = np.random.uniform(0.01, 0.05)
        sig = sig + np.random.randn(*sig.shape).astype(np.float32) * noise_std

        # Amplitude scaling
        scale = np.random.uniform(0.9, 1.1)
        sig = sig * scale

        # Random lead flip (5% chance per lead)
        flip_mask = np.random.rand(sig.shape[0]) < 0.05
        sig[flip_mask] *= -1.0

        return sig

    @property
    def class_counts(self) -> np.ndarray:
        """Per-class sample counts for the SELECTED split (used for loss weighting)."""
        return self.labels[self.indices].sum(axis=0)

    @property
    def num_classes(self) -> int:
        return self.labels.shape[1]


def get_dataloader(
    processed_dir: Path,
    split: str,
    batch_size: int = 32,
    num_workers: int = 0,
    augment: bool = True,
    pin_memory: bool = False,
) -> DataLoader:
    """Convenience wrapper to create a DataLoader for one hospital split."""
    dataset = ECGDataset(processed_dir, split=split, augment=augment)
    shuffle = split == "train"
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=shuffle,
    )
