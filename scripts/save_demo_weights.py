"""
scripts/save_demo_weights.py
============================
Initializes and saves a demo model checkpoint to app/backend/model_checkpoint.pt
so the FastAPI web server can load and run inferences immediately.
"""

import sys
from pathlib import Path
import torch
import yaml

PROJECT_ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from models.full_model import build_model_from_config


def main():
    cfg_path = PROJECT_ROOT / "configs" / "fl_config.yaml"
    with open(cfg_path) as f:
        cfg = yaml.safe_load(f)

    model = build_model_from_config(cfg, hospital_id="demo_hospital")
    out_path = PROJECT_ROOT / "app" / "backend" / "model_checkpoint.pt"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    
    torch.save(model.state_dict(), out_path)
    print(f"Saved initial demo checkpoint to: {out_path}")


if __name__ == "__main__":
    main()
