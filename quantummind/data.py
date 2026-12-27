"""Data loading.

`generate_synthetic` simulates multi-subject, multimodal (EEG + physiological) data so the whole
pipeline can be run and tested offline. It is NOT a substitute for real data: results on it only
show that the pipeline works. `load_csv` is the hook for real public datasets (see README).
"""
import numpy as np
import pandas as pd
from pathlib import Path
from .features import bandpower_features, eeg_feature_names

PHYSIO = ["hrv_rmssd", "pupil_mm", "blink_rate"]
LABELS = {0: "low workload", 1: "high workload"}


def _pink_noise(rng, shape):
    n = shape[-1]
    spec = np.fft.rfft(rng.standard_normal(shape), axis=-1)
    f = np.fft.rfftfreq(n)
    f[0] = f[1]
    return np.fft.irfft(spec / np.sqrt(f), n=n, axis=-1) / 8.0


def generate_synthetic(n_subjects=8, windows=100, seed=0, fs=128, n_channels=4, win_s=2.0,
                       subject_sd=0.35, effect=0.35):
    """Simulate EEG windows whose theta/alpha power depends on workload, with strong
    between-subject offsets, a slow fatigue drift and correlated physiology (HRV, pupil, blinks)."""
    rng = np.random.default_rng(seed)
    n = int(fs * win_s)
    t = np.arange(n) / fs
    rows = []
    for s in range(n_subjects):
        base = {b: rng.normal(0, subject_sd) for b in ("theta", "alpha", "beta")}
        hrv0, pup0, blk0 = rng.normal(45, 8), rng.normal(3.5, 0.3), rng.normal(15, 3)
        # alternating blocks of 4 windows so any short calibration segment sees both states
        y = (np.arange(windows) // 4 + rng.integers(0, 2)) % 2
        raw = np.zeros((windows, n_channels, n))
        for w in range(windows):
            drift = 0.25 * w / windows  # fatigue: theta creeps up over the session
            sig = _pink_noise(rng, (n_channels, n))
            for c in range(n_channels):
                frontal = 1.4 if c < 2 else 0.6
                pariet = 0.6 if c < 2 else 1.4
                a_t = base["theta"] + frontal * effect * y[w] + drift + rng.normal(0, 0.25)
                a_a = base["alpha"] - pariet * effect * y[w] + rng.normal(0, 0.25)
                a_b = base["beta"] + 0.3 * effect * y[w] + rng.normal(0, 0.25)
                for amp, f in ((a_t, 6.0), (a_a, 10.0), (a_b, 20.0)):
                    sig[c] += np.exp(amp) * np.sin(2 * np.pi * f * t + rng.uniform(0, 2 * np.pi))
            raw[w] = sig
        eeg = bandpower_features(raw, fs)
        phys = np.column_stack([
            hrv0 - 5 * y + rng.normal(0, 6, windows),
            pup0 + 0.25 * y + rng.normal(0, 0.15, windows),
            blk0 - 1.5 * y + rng.normal(0, 3, windows)])
        df = pd.DataFrame(np.hstack([eeg, phys]), columns=eeg_feature_names(n_channels) + PHYSIO)
        df.insert(0, "y", y)
        df.insert(0, "t", np.arange(windows))
        df.insert(0, "subject", s)
        rows.append(df)
    return pd.concat(rows, ignore_index=True)


def load_csv(path, subject_col="subject", label_col="y", time_col="t"):
    """Load a real dataset exported as a tidy CSV: one row per window, numeric feature columns,
    plus subject / time-order / binary label columns. Returns the same layout as generate_synthetic."""
    df = pd.read_csv(path).rename(columns={subject_col: "subject", label_col: "y", time_col: "t"})
    return df.sort_values(["subject", "t"]).reset_index(drop=True)


def align_subject_features(train_df, test_df, feats):
    """Remove per-subject offsets using training subjects and the held-out subject.

    Training offsets are calculated per subject.  The held-out offset is calculated
    only from its own test windows, so the test labels are never used.
    """
    tr = train_df.copy()
    te = test_df.copy()
    for s, group in tr.groupby("subject"):
        idx = tr.subject == s
        tr.loc[idx, feats] = tr.loc[idx, feats] - group[feats].mean()
    if len(te):
        te[feats] = te[feats] - te[feats].mean()
    return tr, te


def load_stew(path, fs=None, window_seconds=2.0, notch_hz=None):
    """Load a STEW recording set from EDF/BDF/FIF or a tidy preprocessed CSV.

    Raw .edf/.bdf/.fif files are filtered with MNE and converted to the
    ch*_delta.../pupil_mm/hrv_rmssd/subject/t/y schema.
    """
    path = Path(path)
    if path.suffix.lower() == ".csv":
        df = load_csv(str(path))
        if "subject_id" in df.columns:
            df = df.rename(columns={"subject_id": "subject"})
        if "workload" in df.columns:
            df = df.rename(columns={"workload": "y"})
        return df
    try:
        import mne
    except ImportError as exc:
        raise RuntimeError("STEW raw-file loading requires mne: pip install mne") from exc

    if fs is not None:
        sfreq = fs
    else:
        sfreq = None
    if path.suffix.lower() in (".edf", ".bdf", ".fif"):
        raw = mne.io.read_raw(str(path), preload=True, verbose=False)
        sfreq = sfreq or raw.info["sfreq"]
        raw.filter(l_freq=1.0, h_freq=45.0, verbose=False)
        if notch_hz:
            raw.notch_filter(freqs=[notch_hz], verbose=False)
        elif sfreq == 128:
            raw.notch_filter(freqs=[50.0], verbose=False)
        eeg = raw.get_data()
        sfreq = float(sfreq)
        n = int(window_seconds * sfreq)
        windows = np.lib.stride_tricks.sliding_window_view(eeg.T, n, axis=0)[::n].transpose(0, 2, 1)
        if len(windows) == 0:
            raise ValueError("Recording is shorter than the requested window")
        eeg_features = bandpower_features(windows, sfreq)
        names = eeg_feature_names(windows.shape[1])
        df = pd.DataFrame(eeg_features, columns=names)
        df.insert(0, "y", 0)
        df.insert(0, "t", np.arange(len(df)))
        df.insert(0, "subject", 0)
        return df
    raise ValueError("Unsupported STEW input. Use EDF/BDF/FIF or a tidy CSV.")


def load_eegmmi(subject_count=6, window_seconds=2.0, notch_hz=60.0):
    """Load a bounded PhysioNet EEGMMIDB motor-imagery subset via MNE.

    T1/T2 task annotations are mapped to workload 0/1 as a conservative
    cognitive-task proxy.  Resting windows are excluded.
    """
    try:
        import mne
        from mne.datasets import eegbci
    except ImportError as exc:
        raise RuntimeError("EEGMMIDB loading requires mne") from exc

    rows = []
    subjects = list(range(1, subject_count + 1))
    runs = [4, 8, 12]
    for subject in subjects:
        paths = eegbci.load_data(subject, runs, update_path=False)
        raw = mne.io.concatenate_raws([mne.io.read_raw_edf(p, preload=True, verbose=False) for p in paths])
        eegbci.standardize(raw)
        raw.filter(1.0, 45.0, verbose=False)
        if notch_hz:
            raw.notch_filter([notch_hz], verbose=False)
        picks = mne.pick_types(raw.info, eeg=True, exclude="bads")
        fs = float(raw.info["sfreq"])
        data = raw.get_data(picks=picks)
        n = int(window_seconds * fs)
        annotations = raw.annotations
        for onset, desc in zip(annotations.onset, annotations.description):
            if desc not in ("T1", "T2"):
                continue
            start = int(onset * fs)
            if start + n > data.shape[1]:
                continue
            window = data[:, start:start + n][None, ...]
            feats = bandpower_features(window, fs)[0]
            rows.append((subject, start / fs, int(desc == "T2"), feats))
    if not rows:
        raise ValueError("EEGMMIDB produced no T1/T2 task windows")
    n_channels = len(rows[0][3]) // 4
    df = pd.DataFrame([r[3] for r in rows], columns=eeg_feature_names(n_channels))
    df.insert(0, "workload", [r[2] for r in rows])
    df.insert(0, "t", [r[1] for r in rows])
    df.insert(0, "subject_id", [r[0] for r in rows])
    return df, float(fs)


def load_dataset(dataset="synthetic", csv=None, stew=None, subjects=8, windows=100,
                 fs=128, window_seconds=2.0, notch_hz=None):
    if csv:
        return load_csv(csv), "CSV", fs, window_seconds
    if dataset == "stew":
        if not stew:
            raise ValueError("--stew is required when --dataset stew")
        df = load_stew(stew, fs=fs, window_seconds=window_seconds, notch_hz=notch_hz)
        if {"subject_id", "workload"}.issubset(set(df.columns)):
            df = df.rename(columns={"subject_id": "subject", "workload": "y"})
        if "y" in df:
            df["y"] = (df["y"] > df["y"].median()).astype(int)
        return df, "STEW", fs, window_seconds
    if dataset == "eegmmi":
        df, real_fs = load_eegmmi(subject_count=min(subjects, 6), window_seconds=window_seconds,
                                  notch_hz=notch_hz or 60.0)
        df = df.rename(columns={"subject_id": "subject", "workload": "y"})
        return df, f"PhysioNet EEGMMIDB ({min(subjects, 6)} subjects)", real_fs, window_seconds
    return generate_synthetic(subjects, windows, fs=fs, win_s=window_seconds), "Synthetic", fs, window_seconds


def feature_columns(df):
    return [c for c in df.columns if c not in ("subject", "t", "y")]
