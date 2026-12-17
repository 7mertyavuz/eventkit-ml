"""Synthetic EMG in arbitrary units."""

import numpy as np


def synth_emg(samples=1000, channels=8, *, seed=None):
    """Two staggered contractions modulate independent noise carriers."""
    if samples < 1 or channels < 1:
        raise ValueError("samples and channels must be positive")
    rng = np.random.default_rng(seed)
    t = np.arange(samples)[:, None] / samples
    phase = rng.uniform(-0.08, 0.08, channels)
    gain = 0.03 + sum(np.exp(-0.5 * ((t - center - phase) / 0.08) ** 2)
                      for center in (0.27, 0.72))
    return gain * rng.standard_normal((samples, channels))


def envelope(signal, window=32):
    """Causal rolling RMS with partial windows during startup."""
    x = np.asarray(signal, dtype=float)
    if x.ndim not in (1, 2) or not np.isfinite(x).all():
        raise ValueError("expected finite samples or samples by channels")
    if not isinstance(window, (int, np.integer)) or window < 1:
        raise ValueError("window must be a positive integer")
    totals = np.cumsum(x * x, axis=0)
    totals[window:] -= totals[:-window].copy()
    sizes = np.minimum(np.arange(1, len(x) + 1), window)
    return np.sqrt(np.maximum(totals, 0) / (sizes if x.ndim == 1 else sizes[:, None]))
