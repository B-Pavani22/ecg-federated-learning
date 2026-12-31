import sys
from pathlib import Path
from io import BytesIO

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "app" / "backend"))
sys.path.insert(0, str(PROJECT_ROOT))

print("[1] Loading ECGInferenceEngine...")
from app.backend.inference import ECGInferenceEngine
engine = ECGInferenceEngine()
print("    Engine initialized successfully.")

print("[2] Reading sample PVC ECG...")
sample_pvc = PROJECT_ROOT / "app" / "sample_ecgs" / "sample_pvc_arrhythmia.csv"
with open(sample_pvc, "rb") as f:
    pvc_bytes = f.read()
sig, fs = engine.parse_uploaded_file("sample_pvc_arrhythmia.csv", pvc_bytes)
print(f"    Signal shape: {sig.shape}, fs: {fs} Hz")

print("[3] Running prediction on PVC ECG...")
result = engine.predict(sig, fs)
print(f"    Predicted rhythms: {result['predicted_rhythms']}")
print(f"    Waveform leads present: {list(result['waveform_leads'].keys())[:4]}...")

print("[4] Testing Database storage...")
from app.backend.models_db import Base, PredictionRecord
from app.backend.main import SessionLocal, get_history

db = SessionLocal()
try:
    confidence_map = {item["rhythm"]: item["confidence"] for item in result["predictions"]}
    rec = PredictionRecord(
        patient_id="VERIFY_PATIENT_01",
        record_id="REC_PVC_VERIFY",
        sampling_rate=result["sampling_rate"],
        duration_sec=result["duration_sec"],
        predicted_rhythms=result["predicted_rhythms"],
        confidence_scores=confidence_map,
        client_hospital="Hospital_A",
        disclaimer_acknowledged=True,
    )
    db.add(rec)
    db.commit()
    db.refresh(rec)
    print(f"    Saved PredictionRecord ID: {rec.id} in SQLite ecg_pfl.db")

    history = get_history(limit=5, db=db)
    print(f"    Retrieved {len(history)} history records from ecg_pfl.db.")
    print(f"    Most recent record: patient_id={history[0].patient_id}, rhythms={history[0].predicted_rhythms}")
finally:
    db.close()

print("\nALL INFERENCE AND DATABASE OPERATIONS VERIFIED!")
