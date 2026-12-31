# How This Implementation Addresses the Problem

This document outlines how each design choice and component in this repository directly addresses the core research and clinical deployment challenges formulated in the problem statement.

---

## 1. Problem: Hospitals Cannot Share ECG Recordings (Strict Privacy)
- **Component**: Federated Learning setup orchestrated via Flower (`flwr`) in `fl/client.py`, `fl/server.py`, and `fl/run_federated.py`.
- **Mechanism**: Raw patient ECG traces never leave client storage (`data/raw/hospital_*` and `data/processed/hospital_*`). Only model parameter updates are transmitted during training rounds.
- **Client Integrity**: Each of the 3 hospital sources (PTB-XL, CPSC 2018, Georgia) is partitioned into isolated client environments with zero patient overlap across train/val/test splits (`stratified_split` in `data/preprocess.py`).

---

## 2. Problem: Non-IID, Long-Tailed Skew Favours Common Rhythms and Misses Rare Arrhythmias
- **Component**: Local Class-Balanced Loss (`ClassBalancedBCELoss`, `FocalBCELoss`, `LDAMLoss` in `training/losses.py`).
- **Mechanism**:
  - The loss incorporates effective-number-of-samples weighting:
    $$w_c = \frac{1 - \beta}{1 - \beta^{n_c}}$$
  - Rare arrhythmias (e.g. I-AVB, LBBB, PAC, PVC, STD, STE) receive proportionally higher gradient weighting, directly preventing the model from collapsing to majority classes like NSR or AF.
- **Privacy Preservation**:
  - Label distribution counts ($n_c$) are strictly computed **locally** within each client's dataset (`ECGDataset.class_counts`).
  - Label counts are **never** shared with the federated server or other clients, preserving local patient population privacy.

---

## 3. Problem: Personalization Often Hurts Rare-Class Generalization
- **Component**: Shared Backbone (1D-CNN + Transformer) + Lightweight Local Bottleneck Adapters (`models/backbone.py`, `models/adapter.py`, `models/full_model.py`).
- **Mechanism**:
  - A shared deep 1D-CNN + Transformer backbone learns universal temporal-spatial morphological representations across all hospitals.
  - Personalized bottleneck adapters ($d \to r \to d$ with residual connections) adapt features to hospital-specific leads, baseline impedance, and patient demographic variations.
  - Near-identity initialization ($\mathbf{W}_{\text{up}} = 0$) ensures that new adapters do not disrupt initial federated backbone features.

---

## 4. Problem: Communication Overhead in Multi-Hospital Settings
- **Component**: Selective Parameter Aggregation in `fl/strategies/proposed_strategy.py`.
- **Mechanism**:
  - Only the shared backbone weights ($\approx 90\%$ of total parameters) are transmitted to the server for aggregation.
  - Adapters and local classification heads remain entirely on client machines.
  - This avoids exchanging head parameters (further reducing privacy leakage of class priors) and keeps per-round communication bandwidth low.

---

## 5. Problem: Honest and Reproducible Verification
- **Component**: Multi-seed evaluation pipeline and unit tests (`eval/metrics.py`, `scripts/results_summary.py`, `tests/`).
- **Mechanism**:
  - Standardized metrics: Macro-F1, per-class recall, per-client macro-F1 variance, and round communication byte tracking.
  - Ablation studies for adapter bottleneck dimension ($r \in \{8, 16, 32, 64\}$) and loss functions (`ce`, `class_balanced`, `focal`, `ldam`).
  - Unit tests verify signal preprocessing integrity, adapter freezing/unfreezing logic, and loss gradient weighting.
