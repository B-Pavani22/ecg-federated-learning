"""
app/backend/main.py
===================
FastAPI server providing ECG arrhythmia prediction endpoints,
MySQL history storage, and health checks.
"""

import os
import sys
from pathlib import Path
from datetime import datetime
from typing import List

# Ensure both backend directory and project root are in sys.path
BACKEND_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BACKEND_DIR.parent.parent
for p in [str(BACKEND_DIR), str(PROJECT_ROOT)]:
    if p not in sys.path:
        sys.path.insert(0, p)

from fastapi import FastAPI, File, Form, HTTPException, UploadFile, Depends
from fastapi.middleware.cors import CORSMiddleware
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker, Session

from models_db import Base, PredictionRecord
from schemas import InferenceResponse, HistoryRecordResponse
from inference import ECGInferenceEngine

DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./ecg_pfl.db")

# Setup database
engine = create_engine(
    DATABASE_URL,
    connect_args={"check_same_thread": False} if DATABASE_URL.startswith("sqlite") else {}
)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base.metadata.create_all(bind=engine)

# Dependency
def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


app = FastAPI(
    title="Rare-Class-Aware ECG Federated Learning API",
    description="Multi-hospital ECG Arrhythmia Inference Prototype with Personalized Adapters.",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

engine_model = ECGInferenceEngine()


@app.get("/")
def read_root():
    return {
        "title": "Rare-Class-Aware Personalized FL ECG API",
        "status": "healthy",
        "disclaimer": "RESEARCH PROTOTYPE ONLY - NOT A CERTIFIED CLINICAL DIAGNOSTIC TOOL."
    }


@app.post("/api/predict", response_model=InferenceResponse)
async def predict_ecg(
    patient_id: str = Form("PATIENT_001"),
    record_id: str = Form("REC_001"),
    client_hospital: str = Form("Hospital_A"),
    file: UploadFile = File(...),
    db: Session = Depends(get_db)
):
    try:
        contents = await file.read()
        sig, fs = engine_model.parse_uploaded_file(file.filename, contents)
        result = engine_model.predict(sig, fs)

        confidence_map = {item["rhythm"]: item["confidence"] for item in result["predictions"]}

        # Save to DB
        db_record = PredictionRecord(
            patient_id=patient_id,
            record_id=record_id,
            sampling_rate=result["sampling_rate"],
            duration_sec=result["duration_sec"],
            predicted_rhythms=result["predicted_rhythms"],
            confidence_scores=confidence_map,
            client_hospital=client_hospital,
            disclaimer_acknowledged=True
        )
        db.add(db_record)
        db.commit()
        db.refresh(db_record)

        return InferenceResponse(
            id=db_record.id,
            patient_id=patient_id,
            record_id=record_id,
            client_hospital=client_hospital,
            created_at=db_record.created_at or datetime.utcnow(),
            sampling_rate=result["sampling_rate"],
            duration_sec=result["duration_sec"],
            predicted_rhythms=result["predicted_rhythms"],
            predictions=result["predictions"],
            waveform_leads=result["waveform_leads"]
        )
    except Exception as e:
        db.rollback()
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/api/history", response_model=List[HistoryRecordResponse])
def get_history(limit: int = 50, db: Session = Depends(get_db)):
    records = db.query(PredictionRecord).order_by(PredictionRecord.created_at.desc()).limit(limit).all()
    out = []
    for r in records:
        out.append(HistoryRecordResponse(
            id=r.id,
            patient_id=r.patient_id,
            record_id=r.record_id,
            client_hospital=r.client_hospital,
            created_at=r.created_at,
            predicted_rhythms=r.predicted_rhythms,
            confidence_scores=r.confidence_scores
        ))
    return out
