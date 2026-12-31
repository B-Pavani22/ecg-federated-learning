from pathlib import Path
import sys
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "app" / "backend"))
sys.path.insert(0, str(PROJECT_ROOT))

from app.backend.main import read_root, get_history, SessionLocal
from app.backend.inference import ECGInferenceEngine
from app.backend.models_db import PredictionRecord
from app.backend.schemas import InferenceResponse, HistoryRecordResponse


def test_read_root():
    data = read_root()
    assert data["status"] == "healthy"
    assert "RESEARCH PROTOTYPE ONLY" in data["disclaimer"]


def test_inference_pvc():
    engine = ECGInferenceEngine()
    sample_path = PROJECT_ROOT / "app" / "sample_ecgs" / "sample_pvc_arrhythmia.csv"
    assert sample_path.exists()

    with open(sample_path, "rb") as f:
        content = f.read()

    sig, fs = engine.parse_uploaded_file("sample_pvc_arrhythmia.csv", content)
    assert sig.shape[0] == 12
    assert fs == 500.0

    result = engine.predict(sig, fs)
    assert "predicted_rhythms" in result
    assert "predictions" in result
    assert len(result["predictions"]) == 9
    assert "waveform_leads" in result
    assert "I" in result["waveform_leads"]
    assert len(result["waveform_leads"]["I"]) > 0


def test_inference_normal_sinus():
    engine = ECGInferenceEngine()
    sample_path = PROJECT_ROOT / "app" / "sample_ecgs" / "sample_normal_sinus.csv"
    assert sample_path.exists()

    with open(sample_path, "rb") as f:
        content = f.read()

    sig, fs = engine.parse_uploaded_file("sample_normal_sinus.csv", content)
    assert sig.shape[0] == 12

    result = engine.predict(sig, fs)
    assert "predicted_rhythms" in result
    assert result["duration_sec"] > 0


def test_database_crud():
    db = SessionLocal()
    try:
        rec = PredictionRecord(
            patient_id="TEST_PT_99",
            record_id="REC_99",
            sampling_rate=500,
            duration_sec=10.0,
            predicted_rhythms=["NSR"],
            confidence_scores={"NSR": 0.95},
            client_hospital="Hospital_A",
            disclaimer_acknowledged=True,
        )
        db.add(rec)
        db.commit()
        db.refresh(rec)
        assert rec.id is not None

        history = get_history(limit=5, db=db)
        assert isinstance(history, list)
        assert len(history) >= 1
        found = [h for h in history if h.patient_id == "TEST_PT_99"]
        assert len(found) > 0
        assert found[0].client_hospital == "Hospital_A"
    finally:
        db.close()
