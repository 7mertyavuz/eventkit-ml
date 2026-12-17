"""DVS rows are (time in seconds, x, y, polarity)."""

import numpy as np


def _geometry(height, width, duration):
    if min(height, width) < 1 or not np.isfinite(duration) or duration <= 0:
        raise ValueError("positive geometry and duration required")


def synth_dvs(count=1000, *, height=32, width=32, duration=1.0, seed=None):
    """Simulate a right-moving bright bar with jittered ON and OFF edges."""
    _geometry(height, width, duration)
    rng = np.random.default_rng(seed)
    t = np.sort(rng.uniform(0, duration, count))
    p = rng.choice([-1, 1], count)
    x = np.floor(width * t / duration + rng.normal(0, 0.6, count))
    x = (x - (p < 0) * max(1, width // 6)) % width
    return np.column_stack((t, x, rng.integers(height, size=count), p))


def voxelize(events, bins=16, *, height=32, width=32, duration=1.0):
    """Count events in [0, duration) into (time, OFF/ON, y, x)."""
    _geometry(height, width, duration)
    rows = np.asarray(events, dtype=float)
    if rows.ndim != 2 or rows.shape[1] != 4 or bins < 1:
        raise ValueError("expected (N, 4) events and positive bins")
    t, x, y, p = rows.T
    valid = ((t >= 0) & (t < duration) & (x >= 0) & (x < width)
             & (y >= 0) & (y < height) & (x == np.floor(x))
             & (y == np.floor(y)) & (np.abs(p) == 1))
    if not valid.all():
        raise ValueError("invalid event coordinates, time or polarity")
    out = np.zeros((bins, 2, height, width), dtype=np.int64)
    tick = np.minimum((t / duration * bins).astype(int), bins - 1)
    np.add.at(out, (tick, (p > 0).astype(int), y.astype(int), x.astype(int)), 1)
    return out


def frames(events, bins=16, **geometry):
    """Return signed ON minus OFF counts per frame."""
    counts = voxelize(events, bins, **geometry)
    return counts[:, 1] - counts[:, 0]
