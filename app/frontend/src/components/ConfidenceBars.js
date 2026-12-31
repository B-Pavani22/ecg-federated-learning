import React from 'react';

const ConfidenceBars = ({ predictions }) => {
  if (!predictions || predictions.length === 0) return null;

  return (
    <div className="confidence-container">
      <div style={{ display: 'grid', gridTemplateColumns: '140px 1fr 70px 70px', fontWeight: 600, fontSize: '0.85rem', color: '#555', borderBottom: '1px solid #ddd', paddingBottom: '6px' }}>
        <span>Rhythm Class</span>
        <span>Confidence</span>
        <span>Score</span>
        <span>Type</span>
      </div>
      {predictions.map((p) => {
        const pct = Math.round(p.confidence * 100);
        const barColor = p.is_rare
          ? p.confidence >= 0.5 ? '#e65100' : '#ffa726'
          : p.confidence >= 0.5 ? '#1976d2' : '#90caf9';

        return (
          <div key={p.rhythm} className="confidence-row">
            <div>
              <strong>{p.rhythm}</strong>
              <div style={{ fontSize: '0.75rem', color: '#777' }}>{p.description}</div>
            </div>
            <div className="confidence-bar-bg">
              <div
                className="confidence-bar-fill"
                style={{ width: `${pct}%`, backgroundColor: barColor }}
              />
            </div>
            <span style={{ fontSize: '0.9rem', fontWeight: p.confidence >= 0.5 ? 'bold' : 'normal' }}>
              {pct}%
            </span>
            <div>
              {p.is_rare ? (
                <span className="badge-rare">RARE</span>
              ) : (
                <span className="badge-common">COMMON</span>
              )}
            </div>
          </div>
        );
      })}
    </div>
  );
};

export default ConfidenceBars;
