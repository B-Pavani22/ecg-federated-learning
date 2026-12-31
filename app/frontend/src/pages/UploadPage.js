import React, { useState } from 'react';
import axios from 'axios';
import ECGWaveform from '../components/ECGWaveform';
import ConfidenceBars from '../components/ConfidenceBars';

const API_BASE = process.env.REACT_APP_API_URL || 'http://localhost:8000';

const UploadPage = () => {
  const [file, setFile] = useState(null);
  const [patientId, setPatientId] = useState('PATIENT_101');
  const [recordId, setRecordId] = useState('REC_9021');
  const [hospital, setHospital] = useState('Hospital_A');
  const [selectedLead, setSelectedLead] = useState('II');
  const [loading, setLoading] = useState(false);
  const [result, setResult] = useState(null);
  const [error, setError] = useState(null);

  const handleFileChange = (e) => {
    if (e.target.files && e.target.files[0]) {
      setFile(e.target.files[0]);
    }
  };

  const handleSubmit = async (e) => {
    e.preventDefault();
    if (!file) {
      setError('Please select an ECG file (.csv, .npy, or raw WFDB).');
      return;
    }

    setLoading(true);
    setError(null);
    setResult(null);

    const formData = new FormData();
    formData.append('file', file);
    formData.append('patient_id', patientId);
    formData.append('record_id', recordId);
    formData.append('client_hospital', hospital);

    try {
      const res = await axios.post(`${API_BASE}/api/predict`, formData, {
        headers: { 'Content-Type': 'multipart/form-data' },
      });
      setResult(res.data);
    } catch (err) {
      setError(err.response?.data?.detail || err.message || 'Error executing inference.');
    } finally {
      setLoading(false);
    }
  };

  return (
    <div>
      <div className="card">
        <h2 className="card-title">Upload 12-Lead ECG for Federated Inference</h2>
        <form onSubmit={handleSubmit}>
          <div style={{ display: 'grid', gridTemplateColumns: '1fr 1fr 1fr', gap: '16px' }}>
            <div className="form-group">
              <label>Patient ID</label>
              <input
                type="text"
                value={patientId}
                onChange={(e) => setPatientId(e.target.value)}
                required
              />
            </div>
            <div className="form-group">
              <label>Record ID</label>
              <input
                type="text"
                value={recordId}
                onChange={(e) => setRecordId(e.target.value)}
                required
              />
            </div>
            <div className="form-group">
              <label>Local Hospital Client</label>
              <select value={hospital} onChange={(e) => setHospital(e.target.value)}>
                <option value="Hospital_A">Hospital A (PTB-XL)</option>
                <option value="Hospital_B">Hospital B (CPSC 2018)</option>
                <option value="Hospital_C">Hospital C (Georgia Challenge)</option>
              </select>
            </div>
          </div>

          <div className="form-group">
            <label>ECG File (.csv, .npy, or .mat/.hea)</label>
            <input type="file" onChange={handleFileChange} required />
          </div>

          {error && (
            <div style={{ color: '#d32f2f', marginBottom: '16px', fontWeight: 500 }}>
              {error}
            </div>
          )}

          <button type="submit" className="btn-primary" disabled={loading}>
            {loading ? 'Running Personalized Inference...' : 'Analyze ECG Rhythm'}
          </button>
        </form>
      </div>

      {result && (
        <div className="card">
          <h2 className="card-title">Inference Results & Personalized Diagnoses</h2>

          <div style={{ marginBottom: '18px', padding: '12px', background: '#e8f5e9', borderRadius: '4px', borderLeft: '4px solid #4caf50' }}>
            <strong>Primary Diagnoses Detected: </strong>
            <span style={{ fontSize: '1.1rem', color: '#1b5e20', fontWeight: 'bold' }}>
              {result.predicted_rhythms.join(', ')}
            </span>
          </div>

          <ConfidenceBars predictions={result.predictions} />

          <div style={{ marginTop: '24px' }}>
            <div style={{ display: 'flex', alignItems: 'center', gap: '12px', marginBottom: '8px' }}>
              <label style={{ margin: 0 }}>View Lead:</label>
              <select
                style={{ width: '120px' }}
                value={selectedLead}
                onChange={(e) => setSelectedLead(e.target.value)}
              >
                {['I', 'II', 'III', 'aVR', 'aVL', 'aVF', 'V1', 'V2', 'V3', 'V4', 'V5', 'V6'].map((l) => (
                  <option key={l} value={l}>Lead {l}</option>
                ))}
              </select>
            </div>
            <ECGWaveform waveformData={result.waveform_leads} selectedLead={selectedLead} />
          </div>
        </div>
      )}
    </div>
  );
};

export default UploadPage;
