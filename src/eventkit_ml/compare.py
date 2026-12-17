"""Compare encodings on a shared time grid."""

import numpy as np

from .encoding import burst, delta, latency, rate
from .energy import profile


def compare(signal, *, seed=0, threshold=0.1, **costs):
    """Encode channel peaks for static codes and the full trace for delta."""
    x = np.asarray(signal, dtype=float)
    if x.ndim < 1 or not x.size or not np.all((0 <= x) & (x <= 1)):
        raise ValueError("expected nonempty normalized time-first samples")
    peaks = x.max(axis=0)
    trains = {
        "rate": rate(peaks, len(x), seed=seed),
        "latency": latency(peaks, len(x)),
        "delta": delta(x, threshold),
        "burst": burst(peaks, len(x)),
    }
    return {name: (train, profile(train, **costs)) for name, train in trains.items()}
