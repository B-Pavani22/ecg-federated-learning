"""
app/backend/models_db.py
========================
SQLAlchemy database models.
"""

from datetime import datetime
from sqlalchemy import Column, Integer, String, Float, Boolean, DateTime, JSON
from sqlalchemy.orm import declarative_base

Base = declarative_base()


class PredictionRecord(Base):
    __tablename__ = "predictions"

    id = Column(Integer, primary_key=True, index=True, autoincrement=True)
    patient_id = Column(String(64), nullable=False, index=True)
    record_id = Column(String(64), nullable=False, index=True)
    created_at = Column(DateTime, default=datetime.utcnow)
    sampling_rate = Column(Float, default=500.0)
    duration_sec = Column(Float, default=10.0)
    predicted_rhythms = Column(JSON, nullable=False)
    confidence_scores = Column(JSON, nullable=False)
    client_hospital = Column(String(64), default="Hospital_A")
    disclaimer_acknowledged = Column(Boolean, default=True)
