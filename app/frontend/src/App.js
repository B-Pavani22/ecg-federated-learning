import React, { useState } from 'react';
import UploadPage from './pages/UploadPage';
import HistoryPage from './pages/HistoryPage';

function App() {
  const [activeTab, setActiveTab] = useState('upload');

  return (
    <div className="app-container">
      <div className="disclaimer-banner">
        ⚠️ <strong>RESEARCH PROTOTYPE ONLY</strong>: This system is built for evaluation of personalized federated learning on long-tailed multi-hospital ECG datasets. It is not an FDA/CE-cleared clinical diagnostic device and must not be used for patient treatment decisions.
      </div>

      <header style={{ marginBottom: '24px' }}>
        <h1 style={{ margin: '0 0 6px 0', fontSize: '1.8rem', color: '#1565c0' }}>
          Rare-Class-Aware ECG Federated Learning
        </h1>
        <p style={{ margin: 0, color: '#555', fontSize: '0.95rem' }}>
          Personalized Multi-Hospital Arrhythmia Detection with Lightweight Adapters & Class-Balanced Local Loss
        </p>
      </header>

      <nav className="nav-tabs">
        <button
          className={`nav-tab ${activeTab === 'upload' ? 'active' : ''}`}
          onClick={() => setActiveTab('upload')}
        >
          ECG Inference & Waveform
        </button>
        <button
          className={`nav-tab ${activeTab === 'history' ? 'active' : ''}`}
          onClick={() => setActiveTab('history')}
        >
          Patient History Log
        </button>
      </nav>

      <main>
        {activeTab === 'upload' && <UploadPage />}
        {activeTab === 'history' && <HistoryPage />}
      </main>
    </div>
  );
}

export default App;
