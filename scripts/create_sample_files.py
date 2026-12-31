"""
scripts/create_sample_files.py
==============================
Generates physiologically realistic 12-lead ECG sample recordings:
1. sample_normal_sinus.csv (NSR): Regular 72 bpm, upright II, inverted aVR, normal P-QRS-T.
2. sample_atrial_fibrillation.csv (AF): Irregular R-R intervals, absent P waves, high-freq baseline f-waves.
3. sample_pvc_arrhythmia.csv (PVC): Normal sinus rhythm with early wide, bizarre ectopic beats and compensatory pauses.
4. sample_12lead_pvc.npy: 12-lead matrix format.
"""

from pathlib import Path
import numpy as np
import pandas as pd

PROJECT_ROOT = Path(__file__).parent.parent
SAMPLE_DIR = PROJECT_ROOT / "app" / "sample_ecgs"
SAMPLE_DIR.mkdir(parents=True, exist_ok=True)

LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]


def build_single_beat(
    beat_type="normal",
    fs=500.0,
    st_elev=0.0,
    st_depr=0.0,
):
    """
    Synthesize one heartbeat lead template (P, QRS, T) at sampling rate fs.
    """
    if beat_type == "normal":
        # Normal cardiac cycle: ~800 ms duration
        n = int(0.8 * fs)
        t = np.linspace(0, 0.8, n, endpoint=False)
        sig = np.zeros(n, dtype=np.float32)

        # P wave: centered at 0.15s, width 0.05s, height 0.15
        p_wave = 0.15 * np.exp(-((t - 0.15) ** 2) / (2 * (0.025 ** 2)))

        # Q wave: at 0.28s, small dip -0.1
        q_wave = -0.10 * np.exp(-((t - 0.28) ** 2) / (2 * (0.008 ** 2)))

        # R wave: at 0.30s, tall spike 1.2
        r_wave = 1.20 * np.exp(-((t - 0.30) ** 2) / (2 * (0.012 ** 2)))

        # S wave: at 0.32s, dip -0.25
        s_wave = -0.25 * np.exp(-((t - 0.32) ** 2) / (2 * (0.010 ** 2)))

        # T wave: at 0.50s, dome 0.3
        t_wave = (0.30 + st_elev - st_depr) * np.exp(-((t - 0.50) ** 2) / (2 * (0.055 ** 2)))

        sig = p_wave + q_wave + r_wave + s_wave + t_wave
        return sig

    elif beat_type == "pvc":
        # Premature Ventricular Contraction: wide, bizarre, inverted large T
        n = int(0.9 * fs)
        t = np.linspace(0, 0.9, n, endpoint=False)
        # No P wave!
        # Wide, notched QRS: width 0.07s, height 1.8
        qrs_pvc = 1.8 * np.exp(-((t - 0.25) ** 2) / (2 * (0.045 ** 2))) - 0.4 * np.exp(-((t - 0.32) ** 2) / (2 * (0.035 ** 2)))
        # Inverted discordant deep T wave: -0.7
        t_pvc = -0.65 * np.exp(-((t - 0.55) ** 2) / (2 * (0.08 ** 2)))
        sig = qrs_pvc + t_pvc
        return sig

    elif beat_type == "af_beat":
        # Atrial fibrillation ventricular beat: NO P WAVE, normal QRS
        n = int(0.55 * fs)
        t = np.linspace(0, 0.55, n, endpoint=False)
        # QRS spike at 0.15s
        q_wave = -0.08 * np.exp(-((t - 0.14) ** 2) / (2 * (0.008 ** 2)))
        r_wave = 1.15 * np.exp(-((t - 0.15) ** 2) / (2 * (0.012 ** 2)))
        s_wave = -0.20 * np.exp(-((t - 0.16) ** 2) / (2 * (0.010 ** 2)))
        t_wave = 0.25 * np.exp(-((t - 0.32) ** 2) / (2 * (0.05 ** 2)))
        return q_wave + r_wave + s_wave + t_wave


def generate_12lead_recording(condition="NSR", duration_sec=10.0, fs=500.0, seed=42):
    np.random.seed(seed)
    n_total = int(duration_sec * fs)

    # Lead projection scale factors (simulating 12-lead electrical projection angles)
    # Lead II is along cardiac axis (tall positive). aVR is opposite (inverted/negative).
    # V1 is mostly negative S-wave. V5 is tall R-wave.
    lead_projections = {
        "I":   {"gain": 0.70, "invert": False, "s_gain": 0.5},
        "II":  {"gain": 1.00, "invert": False, "s_gain": 1.0},
        "III": {"gain": 0.50, "invert": False, "s_gain": 1.0},
        "aVR": {"gain": 0.85, "invert": True,  "s_gain": 0.8},
        "aVL": {"gain": 0.40, "invert": False, "s_gain": 0.5},
        "aVF": {"gain": 0.80, "invert": False, "s_gain": 1.0},
        "V1":  {"gain": 0.25, "invert": False, "s_gain": 2.2},  # Prominent deep S
        "V2":  {"gain": 0.55, "invert": False, "s_gain": 1.8},
        "V3":  {"gain": 0.80, "invert": False, "s_gain": 1.2},
        "V4":  {"gain": 1.10, "invert": False, "s_gain": 0.8},
        "V5":  {"gain": 1.25, "invert": False, "s_gain": 0.4},  # Tallest R wave
        "V6":  {"gain": 0.95, "invert": False, "s_gain": 0.3},
    }

    # Generate master rhythm signal along lead II axis
    master_signal = np.zeros(n_total + 1000, dtype=np.float32)

    if condition == "NSR":
        # Regular normal sinus rhythm ~ 72 bpm (R-R = 0.833s = 416 samples)
        rr_interval = int(0.833 * fs)
        curr_idx = 50
        while curr_idx < n_total:
            beat = build_single_beat("normal", fs=fs)
            end_idx = min(curr_idx + len(beat), len(master_signal))
            master_signal[curr_idx:end_idx] += beat[:end_idx - curr_idx]
            curr_idx += rr_interval

    elif condition == "AF":
        # Atrial Fibrillation: Irregular R-R intervals (rapid ventricular response)
        # + baseline fibrillatory waves (f-waves: 6-8 Hz oscillation)
        t_all = np.linspace(0, (n_total + 1000) / fs, n_total + 1000)
        f_waves = (
            0.08 * np.sin(2 * np.pi * 6.2 * t_all)
            + 0.05 * np.sin(2 * np.pi * 8.1 * t_all + 0.7)
            + 0.04 * np.sin(2 * np.pi * 4.9 * t_all - 1.2)
        )
        master_signal += f_waves

        curr_idx = 40
        while curr_idx < n_total:
            beat = build_single_beat("af_beat", fs=fs)
            end_idx = min(curr_idx + len(beat), len(master_signal))
            master_signal[curr_idx:end_idx] += beat[:end_idx - curr_idx]
            # Irregular R-R interval between 0.38s and 0.65s (100 to 155 bpm)
            rr_interval = int(np.random.uniform(0.38, 0.65) * fs)
            curr_idx += rr_interval

    elif condition == "PVC":
        # Normal sinus rhythm with 3 premature ventricular contractions (beats 3, 7, 11)
        rr_interval = int(0.82 * fs)
        curr_idx = 50
        beat_num = 1
        while curr_idx < n_total:
            if beat_num in [3, 7, 11]:
                # Premature beat: arrives early!
                beat = build_single_beat("pvc", fs=fs)
                end_idx = min(curr_idx + len(beat), len(master_signal))
                master_signal[curr_idx:end_idx] += beat[:end_idx - curr_idx]
                # Compensatory pause (longer interval after PVC)
                curr_idx += int(1.15 * fs)
            else:
                beat = build_single_beat("normal", fs=fs)
                end_idx = min(curr_idx + len(beat), len(master_signal))
                master_signal[curr_idx:end_idx] += beat[:end_idx - curr_idx]
                curr_idx += rr_interval
            beat_num += 1

    master_signal = master_signal[:n_total]

    # Project to 12 leads with anatomical projection gains and physiologically realistic noise
    lead_data = {}
    for lead in LEADS:
        proj = lead_projections[lead]
        lead_wave = master_signal * proj["gain"]
        if proj["invert"]:
            lead_wave = -lead_wave
        # Add high-frequency muscle tremor and small electrical noise
        noise = 0.02 * np.random.randn(n_total)
        lead_data[lead] = np.round(lead_wave + noise, 4)

    df = pd.DataFrame(lead_data)
    df["label"] = condition
    return df


def main():
    print("Generating distinct, physiologically realistic 12-lead ECG sample files...")

    # 1. Normal Sinus Rhythm (NSR)
    df_nsr = generate_12lead_recording(condition="NSR", seed=101)
    df_nsr.to_csv(SAMPLE_DIR / "sample_normal_sinus.csv", index=False)
    print("  -> Created sample_normal_sinus.csv (regular P-QRS-T, positive II, inverted aVR)")

    # 2. Atrial Fibrillation (AF)
    df_af = generate_12lead_recording(condition="AF", seed=202)
    df_af.to_csv(SAMPLE_DIR / "sample_atrial_fibrillation.csv", index=False)
    print("  -> Created sample_atrial_fibrillation.csv (irregular R-R, absent P, fibrillatory baseline)")

    # 3. Premature Ventricular Contraction (PVC)
    df_pvc = generate_12lead_recording(condition="PVC", seed=303)
    df_pvc.to_csv(SAMPLE_DIR / "sample_pvc_arrhythmia.csv", index=False)
    print("  -> Created sample_pvc_arrhythmia.csv (sinus rhythm with wide, bizarre ectopic PVC beats)")

    # 4. Save 12-lead raw numpy array (.npy)
    sig_matrix = df_pvc[LEADS].values.T.astype(np.float32)
    np.save(SAMPLE_DIR / "sample_12lead_pvc.npy", sig_matrix)
    print("  -> Created sample_12lead_pvc.npy")

    print(f"\nAll distinctive sample files written to: {SAMPLE_DIR}")


if __name__ == "__main__":
    main()
