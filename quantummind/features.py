"""Classical signal processing: band-power feature extraction from raw EEG windows."""
import numpy as np
from scipy.signal import welch

BANDS = {"delta": (1, 4), "theta": (4, 8), "alpha": (8, 13), "beta": (13, 30)}


def bandpower_features(windows, fs=128):
    """windows: (n_windows, n_channels, n_samples) -> (n_windows, n_channels*4) log10 band power."""
    freqs, psd = welch(windows, fs=fs, nperseg=min(fs, windows.shape[-1]), axis=-1)
    out = []
    for lo, hi in BANDS.values():
        idx = (freqs >= lo) & (freqs < hi)
        out.append(np.log10(psd[..., idx].sum(axis=-1) + 1e-12))  # (n_windows, n_channels)
    feats = np.stack(out, axis=-1)  # (n_windows, n_channels, n_bands)
    return feats.reshape(len(windows), -1)


def eeg_feature_names(n_channels):
    return [f"ch{c + 1}_{b}" for c in range(n_channels) for b in BANDS]
