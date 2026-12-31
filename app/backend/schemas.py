"""
app/backend/schemas.py
======================
Pydantic response and request models.
"""

from datetime import datetime
from typing import Dict, List, Optional
from pydantic import BaseModel, Field


class PredictionItem(BaseModel):
    rhythm: str
    confidence: float
    is_rare: bool
    description: str


class InferenceResponse(BaseModel):
    id: Optional[int] = None
    patient_id: str
    record_id: str
    client_hospital: str
    created_at: datetime
    sampling_rate: float
    duration_sec: float
    predicted_rhythms: List[str]
    predictions: List[PredictionItem]
    waveform_leads: Dict[str, List[float]]  # lead name -> downsampled waveform for chart
    disclaimer: str = (
        "RESEARCH PROTOTYPE ONLY - NOT A CERTIFIED CLINICAL DIAGNOSTIC TOOL. "
        "DO NOT USE FOR MEDICAL DECISION-MAKING."
    )


class HistoryRecordResponse(BaseModel):
    id: int
    patient_id: str
    record_id: str
    client_hospital: str
    created_at: datetime
    predicted_rhythms: List[str]
    confidence_scores: Dict[str, float]

    class Config:
        from_attributes = True
