"""Dependency-free SVG strings for reports."""

from html import escape

import numpy as np


def _chart(title, height, items):
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 720 {height}" '
        f'role="img"><title>{escape(title)}</title>'
        '<rect width="100%" height="100%" fill="#101827"/>'
        '<g font-family="monospace" font-size="14" fill="#eef2ff">'
        f'<text x="20" y="28">{escape(title)}</text>'
        + "".join(items) + "</g></svg>"
    )


def raster(spikes):
    """Render positive and negative spikes in teal and orange."""
    x = np.asarray(spikes)
    if not x.ndim or not x.size:
        raise ValueError("expected nonempty time-first spikes")
    grid = x.reshape(len(x), -1)
    items = []
    for i in range(grid.shape[1]):
        y = 55 + 18 * i
        items.append(f'<text x="20" y="{y+5}">{i}</text>'
                     f'<path d="M70 {y}H700" stroke="#344156"/>')
    for t, i in zip(*np.nonzero(grid)):
        pos = 70 + 630 * (t + 0.5) / len(x)
        color = "#5eead4" if grid[t, i] > 0 else "#fdba74"
        items.append(f'<path d="M{pos:.3f} {49+18*i}v12" stroke="{color}" stroke-width="2"/>')
    return _chart(f"Feature / tick (0–{len(x)-1})", 70 + 18 * grid.shape[1], items)


def energy_chart(profiles):
    """Render labeled dense and gated bars on one linear scale."""
    peak = max((max(p.dense_pj, p.gated_pj) for p in profiles.values()), default=0)
    items = []
    for i, (name, p) in enumerate(profiles.items()):
        for j, (value, color) in enumerate(((p.dense_pj, "#94a3b8"), (p.gated_pj, "#5eead4"))):
            y = 48 + i * 60 + j * 22
            width = 440 * value / (peak or 1)
            items.append(f'<text x="20" y="{y+13}">{escape(name) if not j else ""}</text>'
                         f'<rect x="140" y="{y}" width="{width:.2f}" height="16" fill="{color}"/>'
                         f'<text x="{150+width:.2f}" y="{y+13}">{value:.5g}</text>')
    return _chart("Energy (pJ) / dense above, gated below", 50 + 60 * len(profiles), items)
