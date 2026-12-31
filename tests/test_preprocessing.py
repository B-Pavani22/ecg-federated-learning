"""
test_preprocessing.py
=====================
Unit tests for ECG preprocessing pipeline:
- Resampling
- Bandpass filtering
- Windowing (padding and trimming)
- Per-lead z-score normalization
- Label mapping
"""

import numpy as np
import pytest
from pathlib import Path

from data.preprocess import (
    resample_signal,
    bandpass_filter,
    fixed_length_window,
    normalize_per_lead,
    preprocess_record,
)
from data.label_mapper import LabelMapper


@pytest.fixture
def dummy_signal_12lead():
    # 12 leads, 1000 samples at 100 Hz (10 seconds)
    t = np.linspace(0, 10, 1000, endpoint=False)
    # Sine wave + baseline wander (0.1 Hz) + high freq noise (60 Hz)
    sig = np.sin(2 * np.pi * 1.0 * t) + 0.5 * np.sin(2 * np.pi * 0.1 * t) + 0.2 * np.sin(2 * np.pi * 60 * t)
    return np.tile(sig, (12, 1)).astype(np.float32)


def test_resample_signal(dummy_signal_12lead):
    orig_fs = 100.0
    target_fs = 500.0
    resampled = resample_signal(dummy_signal_12lead, orig_fs, target_fs)
    assert resampled.shape[0] == 12
    assert resampled.shape[1] == 5000
    assert resampled.dtype == np.float32


def test_bandpass_filter(dummy_signal_12lead):
    fs = 100.0
    filtered = bandpass_filter(dummy_signal_12lead, fs=fs, low=0.5, high=40.0)
    assert filtered.shape == dummy_signal_12lead.shape
    # Check that baseline drift is reduced (mean should be close to 0)
    assert np.all(np.abs(np.mean(filtered, axis=1)) < 0.2)


def test_fixed_length_window_trim():
    sig = np.ones((12, 6000), dtype=np.float32)
    windowed = fixed_length_window(sig, target_len=5000)
    assert windowed.shape == (12, 5000)


def test_fixed_length_window_pad():
    sig = np.ones((12, 3000), dtype=np.float32)
    windowed = fixed_length_window(sig, target_len=5000)
    assert windowed.shape == (12, 5000)
    # Verify zero-padding at ends
    assert windowed[0, 0] == 0.0
    assert windowed[0, -1] == 0.0


def test_normalize_per_lead():
    sig = np.random.randn(12, 5000).astype(np.float32) * 5.0 + 10.0
    normed = normalize_per_lead(sig)
    for lead in range(12):
        assert pytest.approx(float(normed[lead].mean()), abs=1e-3) == 0.0
        assert pytest.approx(float(normed[lead].std()), abs=1e-2) == 1.0


def test_label_mapper(tmp_path):
    # Create minimal label_map.yaml
    yaml_content = """
unified_classes:
  - id: 0
    name: "NSR"
    rare: false
    scp_codes: ["NORM", "SR"]
    snomed_codes: ["426783006"]
    cpsc_codes: [1]
  - id: 1
    name: "AF"
    rare: false
    scp_codes: ["AFIB"]
    snomed_codes: ["164889003"]
    cpsc_codes: [2]
  - id: 2
    name: "PVC"
    rare: true
    scp_codes: ["PVC"]
    snomed_codes: ["164884008"]
    cpsc_codes: [7]
rare_class_ids: [2]
"""
    p = tmp_path / "label_map.yaml"
    p.write_text(yaml_content)

    mapper = LabelMapper(p)
    assert mapper.num_classes == 3
    assert mapper.rare_class_ids == [2]

    # Test mapping
    vec1 = mapper.map_labels(["NORM"])
    assert np.array_equal(vec1, [1.0, 0.0, 0.0])

    vec2 = mapper.map_labels(["164889003", "PVC"])
    assert np.array_equal(vec2, [0.0, 1.0, 1.0])

    # Test effective number weights
    counts = np.array([1000, 200, 10], dtype=np.float32)
    w = mapper.class_weights_effective_number(counts)
    assert len(w) == 3
    # The rarest class (index 2) must have higher weight than common class (index 0)
    assert w[2] > w[0]
