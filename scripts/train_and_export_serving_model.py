import sys
from pathlib import Path
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, ConcatDataset
import yaml
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from data.dataset import ECGDataset
from models.full_model import build_model_from_config
from training.losses import build_loss


def main():
    print("[1] Loading configuration...")
    cfg_path = PROJECT_ROOT / "configs" / "fl_config.yaml"
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"    Using device: {device}")

    print("[2] Loading training datasets from all hospitals...")
    hospitals = ["hospital_a", "hospital_b", "hospital_c"]
    train_datasets = []
    val_datasets = []
    for hid in hospitals:
        p = PROJECT_ROOT / "data" / "processed" / hid
        if p.exists():
            train_datasets.append(ECGDataset(p, split="train", augment=True))
            val_datasets.append(ECGDataset(p, split="val", augment=False))

    train_loader = DataLoader(ConcatDataset(train_datasets), batch_size=32, shuffle=True)
    val_loader = DataLoader(ConcatDataset(val_datasets), batch_size=32, shuffle=False)

    print(f"    Total training records: {len(train_loader.dataset)}")

    print("[3] Initializing model...")
    model = build_model_from_config(cfg, hospital_id="hospital_a").to(device)

    # Class-balanced loss weights
    all_labels = []
    for d in train_datasets:
        all_labels.append(d.labels)
    stacked_labels = np.concatenate(all_labels, axis=0)
    class_counts = stacked_labels.sum(axis=0)
    print(f"    Pooled class counts: {class_counts.tolist()}")

    criterion = build_loss(
        loss_type="class_balanced",
        class_counts=class_counts,
        cfg={"beta": 0.999}
    )

    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)

    print("[4] Training model for 5 epochs to learn distinctive arrhythmia features...")
    model.train()
    for epoch in range(1, 6):
        total_loss = 0.0
        batches = 0
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += loss.item()
            batches += 1
        avg_loss = total_loss / batches
        print(f"    Epoch {epoch}/5 - Loss: {avg_loss:.4f}")

    print("[5] Saving trained model weights to app/backend/model_checkpoint.pt...")
    out_path = PROJECT_ROOT / "app" / "backend" / "model_checkpoint.pt"
    torch.save(model.state_dict(), out_path)
    print(f"    Model weights saved successfully to: {out_path}")


if __name__ == "__main__":
    main()
