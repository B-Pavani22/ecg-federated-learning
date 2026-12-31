import React, { useState, useEffect } from 'react';
import axios from 'axios';

const API_BASE = process.env.REACT_APP_API_URL || 'http://localhost:8000';

const HistoryPage = () => {
  const [history, setHistory] = useState([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState(null);

  useEffect(() => {
    fetchHistory();
  }, []);

  const fetchHistory = async () => {
    try {
      setLoading(true);
      const res = await axios.get(`${API_BASE}/api/history`);
      setHistory(res.data);
    } catch (err) {
      setError(err.message || 'Failed to fetch history.');
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="card">
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '16px' }}>
        <h2 className="card-title" style={{ margin: 0 }}>Inference Records History</h2>
        <button onClick={fetchHistory} className="btn-primary" style={{ padding: '8px 16px', fontSize: '0.9rem' }}>
          Refresh
        </button>
      </div>

      {loading && <div>Loading past records...</div>}
      {error && <div style={{ color: '#d32f2f' }}>{error}</div>}

      {!loading && history.length === 0 && (
        <div style={{ color: '#777', padding: '16px 0' }}>No inference records recorded yet. Upload an ECG to get started.</div>
      )}

      {!loading && history.length > 0 && (
        <table className="data-table">
          <thead>
            <tr>
              <th>ID</th>
              <th>Date & Time</th>
              <th>Patient ID</th>
              <th>Record ID</th>
              <th>Client Hospital</th>
              <th>Detected Rhythms</th>
            </tr>
          </thead>
          <tbody>
            {history.map((row) => (
              <tr key={row.id}>
                <td>#{row.id}</td>
                <td>{new Date(row.created_at).toLocaleString()}</td>
                <td><strong>{row.patient_id}</strong></td>
                <td>{row.record_id}</td>
                <td>{row.client_hospital}</td>
                <td>
                  {row.predicted_rhythms.map((r) => (
                    <span
                      key={r}
                      style={{
                        display: 'inline-block',
                        background: '#e3f2fd',
                        color: '#0d47a1',
                        padding: '2px 6px',
                        borderRadius: '4px',
                        fontSize: '0.8rem',
                        marginRight: '4px',
                        fontWeight: 600,
                      }}
                    >
                      {r}
                    </span>
                  ))}
                </td>
              </tr>
            ))}
          </tbody>
        </table>
      )}
    </div>
  );
};

export default HistoryPage;
