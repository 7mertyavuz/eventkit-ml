"""Run with an optional output directory to write five standalone SVGs."""

import argparse
from pathlib import Path

from eventkit_ml.compare import compare
from eventkit_ml.emg import envelope, synth_emg
from eventkit_ml.svg import energy_chart, raster


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", nargs="?", type=Path, default=Path("charts"))
    directory = parser.parse_args().output
    directory.mkdir(parents=True, exist_ok=True)
    rms = envelope(synth_emg(256, 6, seed=42), window=16)
    reports = {}
    for name, (train, report) in compare(rms / rms.max(), seed=42).items():
        reports[name] = report
        print(f"{name:8} {report.events:4} events  {report.synops:6} SynOps")
        (directory / f"{name}.svg").write_text(raster(train), encoding="utf-8")
    (directory / "energy.svg").write_text(energy_chart(reports), encoding="utf-8")


if __name__ == "__main__":
    main()
