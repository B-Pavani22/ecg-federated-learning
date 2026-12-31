import React, { useRef, useEffect } from 'react';

const ECGWaveform = ({ waveformData, selectedLead = 'II' }) => {
  const canvasRef = useRef(null);

  useEffect(() => {
    if (!waveformData || !waveformData[selectedLead]) return;
    const canvas = canvasRef.current;
    if (!canvas) return;

    const ctx = canvas.getContext('2d');
    const width = canvas.width;
    const height = canvas.height;
    const data = waveformData[selectedLead];

    // Clear background
    ctx.fillStyle = '#fafafa';
    ctx.fillRect(0, 0, width, height);

    // Draw ECG grid
    ctx.strokeStyle = '#f0d0d0';
    ctx.lineWidth = 0.5;
    const gridStep = 20;
    for (let x = 0; x < width; x += gridStep) {
      ctx.beginPath();
      ctx.moveTo(x, 0);
      ctx.lineTo(x, height);
      ctx.stroke();
    }
    for (let y = 0; y < height; y += gridStep) {
      ctx.beginPath();
      ctx.moveTo(0, y);
      ctx.lineTo(width, y);
      ctx.stroke();
    }

    // Draw waveform trace
    ctx.strokeStyle = '#d32f2f';
    ctx.lineWidth = 1.8;
    ctx.beginPath();

    const minVal = -3.0;
    const maxVal = 3.0;
    const range = maxVal - minVal;

    for (let i = 0; i < data.length; i++) {
      const x = (i / (data.length - 1)) * width;
      const normalized = (data[i] - minVal) / range;
      const y = height - normalized * height;
      if (i === 0) {
        ctx.moveTo(x, y);
      } else {
        ctx.lineTo(x, y);
      }
    }
    ctx.stroke();
  }, [waveformData, selectedLead]);

  if (!waveformData) return null;

  return (
    <div style={{ marginTop: '16px' }}>
      <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '8px' }}>
        <strong>Lead {selectedLead} Waveform (500 Hz, 10s Window)</strong>
        <span style={{ fontSize: '0.85rem', color: '#666' }}>Lead-normalized & bandpass filtered</span>
      </div>
      <canvas
        ref={canvasRef}
        width={800}
        height={220}
        className="waveform-canvas"
      />
    </div>
  );
};

export default ECGWaveform;
