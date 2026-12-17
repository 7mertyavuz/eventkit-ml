"""Magnitude-based spike selection."""

import numpy as np


def topk(spikes, k, mode="spatial"):
    """Keep up to k values per tick or per feature, breaking ties by input order."""
    x = np.asarray(spikes)
    if x.ndim < 1 or x.dtype.kind not in "biuf" or not np.isfinite(x).all():
        raise ValueError("expected finite real time-first spikes")
    if not isinstance(k, (int, np.integer)) or k < 0:
        raise ValueError("k must be a nonnegative integer")
    if mode not in ("spatial", "temporal"):
        raise ValueError("mode must be spatial or temporal")
    if not x.size or k == 0:
        return np.zeros_like(x)
    flat = x.reshape(len(x), -1)
    axis = 1 if mode == "spatial" else 0
    if k >= flat.shape[axis]:
        return x.copy()
    order = np.argsort(-np.abs(flat.astype(np.longdouble)), axis=axis, kind="stable")
    keep = np.take(order, np.arange(k), axis=axis)
    out = np.zeros_like(flat)
    np.put_along_axis(out, keep, np.take_along_axis(flat, keep, axis), axis)
    return out.reshape(x.shape)
