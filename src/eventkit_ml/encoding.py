"""Time-first encoders. Static inputs gain a leading time dimension."""

import numpy as np


def _unit(values):
    x = np.asarray(values, dtype=float)
    if not np.all((0 <= x) & (x <= 1)):
        raise ValueError("amplitudes must be in [0, 1]")
    return x


def _ticks(x, steps):
    if not isinstance(steps, (int, np.integer)) or steps < 1:
        raise ValueError("steps must be a positive integer")
    return np.arange(steps).reshape((-1,) + (1,) * x.ndim)


def rate(values, steps=16, *, seed=None):
    """Independent Bernoulli spikes with per-tick probability values."""
    x = _unit(values)
    _ticks(x, steps)
    return np.random.default_rng(seed).random((steps, *x.shape)) < x


def latency(values, steps=16):
    """Fire once per positive input, strongest first."""
    x = _unit(values)
    return (_ticks(x, steps) == np.rint((1 - x) * (steps - 1))) & (x > 0)


def burst(values, steps=16, *, max_spikes=4):
    """Emit a contiguous onset burst, clipped to the available ticks."""
    if not isinstance(max_spikes, (int, np.integer)) or max_spikes < 1:
        raise ValueError("max_spikes must be a positive integer")
    x = _unit(values)
    return _ticks(x, steps) < np.ceil(x * max_spikes)


def delta(signal, threshold=0.1):
    """Signed level crossings relative to the last emitted value, initially zero."""
    x = np.asarray(signal, dtype=float)
    if not x.ndim or not np.isfinite(x).all():
        raise ValueError("expected finite time-first samples")
    if not np.isfinite(threshold) or threshold <= 0:
        raise ValueError("threshold must be finite and positive")
    ref = np.zeros(x.shape[1:])
    out = np.zeros(x.shape, dtype=np.int8)
    for i, sample in enumerate(x):
        diff = sample - ref
        active = np.abs(diff) >= threshold
        out[i] = np.where(active, np.sign(diff), 0)
        ref = np.where(active, sample, ref)
    return out
