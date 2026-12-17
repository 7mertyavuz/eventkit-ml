"""Command-line interface using NumPy .npy files."""

import argparse
from pathlib import Path

import numpy as np

from . import encoding
from .compare import compare
from .dvs import synth_dvs
from .emg import envelope, synth_emg
from .energy import profile
from .sparse import topk
from .svg import energy_chart


def _parser():
    parser = argparse.ArgumentParser(prog="eventkit")
    subs = parser.add_subparsers(dest="cmd", required=True)
    for cmd in ("synth-dvs", "synth-emg", "encode", "compare", "profile"):
        sub = subs.add_parser(cmd)
        if cmd in ("encode", "compare", "profile"):
            sub.add_argument("input", type=Path, help="input .npy array")
        if cmd not in ("compare", "profile"):
            sub.add_argument("output", type=Path, help="destination .npy")
        if cmd != "profile":
            sub.add_argument("--seed", type=int, default=0)
        if cmd == "synth-dvs":
            sub.add_argument("--count", type=int, default=1000)
        if cmd == "synth-emg":
            sub.add_argument("--samples", type=int, default=1000)
            sub.add_argument("--channels", type=int, default=8)
            sub.add_argument("--envelope", action="store_true", help="normalized RMS")
        if cmd == "encode":
            sub.add_argument("--scheme", choices=["rate", "latency", "delta", "burst"],
                             default="delta")
            sub.add_argument("--steps", type=int, default=16, help="static codes only")
            sub.add_argument("--top-k", type=int)
            sub.add_argument("--mode", choices=["spatial", "temporal"], default="spatial")
        if cmd in ("encode", "compare"):
            sub.add_argument("--threshold", type=float, default=0.1)
        if cmd == "compare":
            sub.add_argument("--svg", type=Path)
        if cmd in ("compare", "profile"):
            sub.add_argument("--fanout", type=int, default=64)
            sub.add_argument("--mac-pj", type=float, default=1)
            sub.add_argument("--synop-pj", type=float, default=1)
            sub.add_argument("--event-pj", type=float, default=0)
    return parser


def _run(a):
    if a.cmd == "synth-dvs":
        return synth_dvs(a.count, seed=a.seed)
    if a.cmd == "synth-emg":
        raw = synth_emg(a.samples, a.channels, seed=a.seed)
        if a.envelope:
            rms = envelope(raw)
            return rms / (rms.max() or 1)
        return raw
    x = np.load(a.input, allow_pickle=False)
    if not isinstance(x, np.ndarray):
        raise ValueError("expected a single .npy array")
    if a.cmd == "encode":
        if a.scheme == "delta":
            spikes = encoding.delta(x, a.threshold)
        else:
            kwargs = {"seed": a.seed} if a.scheme == "rate" else {}
            spikes = getattr(encoding, a.scheme)(x, a.steps, **kwargs)
        return spikes if a.top_k is None else topk(spikes, a.top_k, a.mode)
    costs = dict(fanout=a.fanout, mac_pj=a.mac_pj, synop_pj=a.synop_pj, event_pj=a.event_pj)
    if a.cmd == "compare":
        results = compare(x, seed=a.seed, threshold=a.threshold, **costs)
        reports = {name: p for name, (_, p) in results.items()}
        if a.svg:
            a.svg.write_text(energy_chart(reports), encoding="utf-8")
    else:
        reports = {"input": profile(x, **costs)}
    print("scheme events dense_ops synops dense_pJ gated_pJ savings")
    for name, p in reports.items():
        print(name, p.events, p.dense_ops, p.synops, f"{p.dense_pj:g}",
              f"{p.gated_pj:g}", f"{p.savings:.2%}")


def main(argv=None):
    parser = _parser()
    args = parser.parse_args(argv)
    try:
        result = _run(args)
        if result is not None:
            np.save(args.output, result, allow_pickle=False)
    except (ValueError, OSError, EOFError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
