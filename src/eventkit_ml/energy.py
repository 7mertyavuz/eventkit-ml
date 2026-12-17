"""Analytical single-layer operation and energy estimates."""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Profile:
    events: int
    dense_ops: int
    synops: int
    dense_pj: float
    gated_pj: float

    @property
    def savings(self):
        """Fraction of dense energy saved, possibly negative."""
        return 1 - self.gated_pj / self.dense_pj if self.dense_pj else 0.0


def profile(spikes, fanout=64, *, mac_pj=1.0, synop_pj=1.0, event_pj=0.0):
    """Each occupied cell triggers fanout accumulations and one routing cost."""
    x = np.asarray(spikes)
    if not x.ndim or not np.isfinite(x).all():
        raise ValueError("expected finite time-first spikes")
    if not isinstance(fanout, (int, np.integer)) or fanout < 1:
        raise ValueError("fanout must be a positive integer")
    if not np.isfinite([mac_pj, synop_pj, event_pj]).all() or (
        mac_pj <= 0 or min(synop_pj, event_pj) < 0
    ):
        raise ValueError("expected positive MAC and nonnegative gated costs")
    events = int(np.count_nonzero(x))
    dense, gated = x.size * int(fanout), events * int(fanout)
    return Profile(events, dense, gated, dense * mac_pj,
                   gated * synop_pj + events * event_pj)
