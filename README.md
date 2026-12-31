# Rare-Class-Aware Personalized Federated Learning for Multi-Hospital ECG Arrhythmia Detection

> **Disclaimer:** This is a research prototype. It is **not** a certified clinical diagnostic tool.
> Do not use predictions from this system to make clinical decisions.

---

## Table of Contents
1. [Problem Statement](#problem-statement)
2. [How This Addresses the Problem](#how-this-addresses-the-problem)
3. [Architecture Overview](#architecture-overview)
4. [Setup](#setup)
5. [Kaggle API Token](#kaggle-api-token)
6. [Run Commands](#run-commands)
7. [Web Application](#web-application)
8. [Results](#results)

---

## Problem Statement

Hospitals cannot share raw ECG recordings due to patient-privacy regulations (HIPAA, GDPR).
Standard Federated Learning (FedAvg, FedProx) on **non-IID**, **long-tailed** hospital data
produces a global model that is biased toward common rhythms (NSR, AF) while missing rare
but clinically critical arrhythmias (PAC, PVC, LBBB, I-AVB, STD, STE).

---

## How This Addresses the Problem

| Component | Problem It Solves |
|-----------|-------------------|
| Federated learning (Flower) | No raw data leaves each hospital |
| Non-IID simulation (3 Kaggle datasets) | Realistic heterogeneous client data |
| Local class-balanced loss (eff. number weighting) | Prevents bias toward majority classes *without sharing label counts* |
| Shared backbone + local adapters | Low communication cost; personalization for rare classes |
| Adapter heads NOT aggregated | Privacy: local patient distribution never inferred from head weights |
| Stratified splits, no patient leakage | Honest evaluation |
| Per-class recall reporting | Directly measures rare-class improvement |

---

## Architecture Overview

```
Server
  └── Shared Backbone (1D-CNN + Transformer)  ← aggregated each round
        ↓ distributed
Client A (PTB-XL)          Client B (CPSC)         Client C (Georgia)
  Adapter_A (local)          Adapter_B (local)       Adapter_C (local)
  Head_A    (local)          Head_B    (local)       Head_C    (local)
  Loss: class-balanced       Loss: class-balanced    Loss: class-balanced
        (local counts only)        (local counts)          (local counts)
```

---

## Setup

### 1. Create a Python virtual environment

```bash
python -m venv venv
# Windows
venv\Scripts\activate
# Linux/macOS
source venv/bin/activate
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Set up MySQL (for the web app)

```bash
# Install MySQL 8.x, then:
mysql -u root -p < app/backend/schema.sql
```

---

## Kaggle API Token

You need a Kaggle account and API token to download the datasets.

1. Go to https://www.kaggle.com → Account → Create New Token
2. This downloads `kaggle.json` with `{"username":"…","key":"…"}`
3. Place it at `~/.kaggle/kaggle.json`  (Linux/macOS: `chmod 600 ~/.kaggle/kaggle.json`)
4. **OR** export environment variables:
   ```bash
   export KAGGLE_USERNAME=your_username
   export KAGGLE_KEY=your_api_key
   ```
5. **Never** commit `kaggle.json` or these values to version control.

> If a dataset slug is unavailable, override it in the environment:
> ```bash
> export HOSPITAL_A_SLUG="alternative/slug-here"
> ```

---

## Run Commands

All commands are run from the project root.

### Fast-Track: Synthetic Data & Demo Weights (Zero-Download Quickstart)

If you want to immediately test the training loops, Flower simulation, or web app before downloading the complete multi-gigabyte Kaggle datasets:

```bash
# 1. Generate synthetic long-tailed datasets for all 3 hospital clients
python scripts/generate_synthetic_data.py --records_per_client 200

# 2. Generate initial demo model weights for the Web API
python scripts/save_demo_weights.py

# 3. Create sample test ECGs for web UI drag-and-drop
python scripts/create_sample_files.py
```

---

### Step 1 – Download and verify data (Kaggle)

```bash
python data/download_data.py --config configs/data_sources.yaml
```

### Step 2 – Preprocess and generate distribution plots

```bash
python data/preprocess.py --config configs/fl_config.yaml
```

### Step 3 – Local-only baselines (one per hospital)

```bash
python training/train_local.py --config configs/fl_config.yaml --client hospital_a
python training/train_local.py --config configs/fl_config.yaml --client hospital_b
python training/train_local.py --config configs/fl_config.yaml --client hospital_c
```

### Step 4 – Centralized upper bound

```bash
python training/train_centralized.py --config configs/fl_config.yaml
```

### Step 5 – Federated baselines

```bash
# FedAvg
python fl/run_federated.py --config configs/fl_config.yaml --method fedavg

# FedProx
python fl/run_federated.py --config configs/fl_config.yaml --method fedprox

# FedBN
python fl/run_federated.py --config configs/fl_config.yaml --method fedbn

# Ditto
python fl/run_federated.py --config configs/fl_config.yaml --method ditto
```

### Step 6 – Proposed method

```bash
python fl/run_federated.py --config configs/fl_config.yaml --method proposed
```

### Step 7 – Ablations

```bash
# Adapter size ablation
python scripts/run_ablations.py --config configs/fl_config.yaml --ablation adapter_size

# Loss function ablation
python scripts/run_ablations.py --config configs/fl_config.yaml --ablation loss_type
```

### Step 8 – Generate results tables and figures

```bash
python scripts/results_summary.py --results_dir results/
```

### Step 9 – Run all experiments (all seeds)

```bash
python scripts/run_all_experiments.py --config configs/fl_config.yaml
```

### Step 10 – Run unit tests

```bash
pytest tests/ -v --cov=. --cov-report=html
```

---

## Web Application

### Local development

```bash
# Start backend
cd app/backend
uvicorn main:app --reload --port 8000

# Start frontend (in another terminal)
cd app/frontend
npm install
npm start
```

### Docker Compose (recommended)

```bash
# Copy and edit environment file
cp app/.env.example app/.env
# Edit app/.env with your MySQL password and secret key

docker-compose -f app/docker-compose.yml up --build
```

Then open http://localhost:3000

---

## Results

After running all experiments, results are saved to `results/`:
- `results/metrics.csv` – per-method, per-client, per-seed metrics
- `results/figures/` – all plots (PDF + PNG)
- `results/tables/` – LaTeX and markdown tables

---

## Project Structure

```
ecg-federated-learning/
├── configs/
│   ├── data_sources.yaml      # Kaggle slugs (no hardcoded keys)
│   ├── label_map.yaml         # Unified 9-class label mapping
│   └── fl_config.yaml         # All hyperparameters
├── data/
│   ├── download_data.py       # Kaggle download + verification
│   ├── preprocess.py          # Resampling, filtering, windowing
│   ├── loader.py              # Multi-format ECG loader (WFDB/CSV)
│   ├── dataset.py             # PyTorch Dataset class
│   └── label_mapper.py        # Code→unified-class mapping
├── models/
│   ├── backbone.py            # 1D-CNN + Transformer encoder
│   ├── adapter.py             # Bottleneck adapter layers
│   └── full_model.py          # Backbone + Adapter + Head
├── fl/
│   ├── server.py              # Flower server strategy
│   ├── client.py              # Flower client
│   ├── strategies/
│   │   ├── fedavg_strategy.py
│   │   ├── fedprox_strategy.py
│   │   ├── fedbn_strategy.py
│   │   ├── ditto_strategy.py
│   │   └── proposed_strategy.py
│   └── run_federated.py       # Entry point
├── training/
│   ├── train_local.py         # Local-only baseline
│   ├── train_centralized.py   # Upper bound
│   ├── trainer.py             # Shared training loop
│   └── losses.py              # CE, class-balanced, focal, LDAM
├── eval/
│   ├── metrics.py             # macro-F1, per-class recall, comm cost
│   └── evaluator.py           # Full evaluation pipeline
├── scripts/
│   ├── run_ablations.py
│   ├── run_all_experiments.py
│   └── results_summary.py
├── app/
│   ├── backend/
│   │   ├── main.py            # FastAPI app
│   │   ├── models_db.py       # SQLAlchemy models
│   │   ├── schemas.py         # Pydantic schemas
│   │   ├── inference.py       # Model inference
│   │   └── schema.sql         # MySQL schema
│   ├── frontend/
│   │   ├── src/
│   │   │   ├── components/    # React components
│   │   │   └── pages/         # Upload, Results, History
│   │   └── package.json
│   ├── docker-compose.yml
│   └── .env.example
├── tests/
│   ├── test_preprocessing.py
│   ├── test_adapter.py
│   └── test_losses.py
├── requirements.txt
└── README.md
```
