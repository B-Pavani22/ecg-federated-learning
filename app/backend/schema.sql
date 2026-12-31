-- MySQL Schema for ECG Federated Learning Prototype
CREATE DATABASE IF NOT EXISTS ecg_pfl_db CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci;
USE ecg_pfl_db;

CREATE TABLE IF NOT EXISTS predictions (
    id INT AUTO_INCREMENT PRIMARY KEY,
    patient_id VARCHAR(64) NOT NULL,
    record_id VARCHAR(64) NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
    sampling_rate FLOAT NOT NULL DEFAULT 500.0,
    duration_sec FLOAT NOT NULL DEFAULT 10.0,
    predicted_rhythms JSON NOT NULL,
    confidence_scores JSON NOT NULL,
    client_hospital VARCHAR(64) DEFAULT 'Hospital_A',
    disclaimer_acknowledged BOOLEAN DEFAULT TRUE,
    INDEX idx_record (record_id),
    INDEX idx_patient (patient_id)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4;
