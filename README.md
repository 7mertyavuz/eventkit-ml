# eventkit-ml

![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-3776AB)
![NumPy only](https://img.shields.io/badge/runtime-NumPy-013243)
[![MIT license](https://img.shields.io/badge/license-MIT-16865C)](LICENSE)
[![CI matrix](https://img.shields.io/badge/CI-Python_3.10–3.14-555)](.github/workflows/ci.yml)

**Pure-NumPy DVS event-camera & EMG biosignal spike encoding, Top-K sparsification, and sparse SynOps energy profiling toolkit.**

How much work can a layer skip when only active inputs trigger computation?
Generate synthetic signals, inspect the spikes, and test how the answer
changes with coding scheme, event budget and per-operation costs.
Runs on CPU with NumPy alone.

```mermaid
flowchart LR
    A[DVS events] --> B[Polarity voxels or signed frames]
    C[EMG samples] --> D[RMS envelope]
    D --> E[Spike encoder]
    B --> F[Optional Top-K]
    E --> F
    F --> G[Dense and gated costs]
    F --> H[Spike raster]
    G --> I[Energy chart]
```

## Try it locally

From the repository root, in a Python 3.10+ environment, install and run the CLI.

```bash
python -m pip install .
eventkit synth-emg emg.npy --samples 256 --channels 6 --seed 42 --envelope
eventkit compare emg.npy --svg energy.svg
```

Captured with Python 3.12 and NumPy 2.5.3 using the default comparison seed of 0.

```text
scheme events dense_ops synops dense_pJ gated_pJ savings
rate 1380 98304 88320 98304 88320 10.16%
latency 6 98304 384 98304 384 99.61%
delta 136 98304 8704 98304 8704 91.15%
burst 24 98304 1536 98304 1536 98.44%
```

![Dense and gated energy by encoding scheme for six synthetic EMG channels](docs/energy.svg)

Latency fires once per active channel. Delta follows the trace over time.
The table compares compute budgets only. It cannot establish how much
information each code retains or how accurately it performs downstream.

### Limit each tick to one spike

```bash
eventkit encode emg.npy spikes.npy --scheme delta --top-k 1
eventkit profile spikes.npy
```

```text
scheme events dense_ops synops dense_pJ gated_pJ savings
input 99 98304 6336 98304 6336 93.55%
```

This drops 37 of the original 136 delta events. Use `--mode temporal` to
limit each feature across time instead. Both modes rank absolute magnitude
and resolve ties in original order. For binary spikes this favors lower
feature indices or earlier ticks. Selection preserves signs, shape and dtype.

## Work with DVS events

```bash
eventkit synth-dvs events.npy --count 5000 --seed 7
```

```python
import numpy as np
from eventkit_ml.dvs import voxelize, frames
from eventkit_ml.sparse import topk
from eventkit_ml.energy import profile

events = np.load("events.npy", allow_pickle=False)
voxels = voxelize(events, bins=16)  # (16, 2, 32, 32)
assert voxels.sum() == len(events)
signed = frames(events, bins=16)   # ON minus OFF
selected = topk(voxels, 64, mode="spatial")
print(profile(selected, fanout=128))
```

Each row holds `(seconds, x, y, polarity)`. Coordinates are zero-based
integers and polarity is −1 or +1. The generator models a moving bright bar
over one second. For your own arrays, pass matching `height`, `width` and
`duration` to the binner. Times must lie in `[0, duration)`. Repeated events
accumulate in OFF and ON planes. Opposite events can cancel in signed frames.
Profile the binned array, since the raw table contains coordinates and times.

## Choose a code

Import from `eventkit_ml.encoding`. Static codes accept amplitudes in
[0, 1] and prepend a time axis. Delta accepts signed time-first traces.

| Function | Output rule | Main control |
| --- | --- | --- |
| `rate(x, steps, seed=0)` | Independent Bernoulli draw per tick | Probability equals amplitude |
| `latency(x, steps)` | Positive inputs fire once, larger values earlier | Nearest tick to (1 − x) × (steps − 1) |
| `burst(x, steps)` | Consecutive spikes from tick zero | ceil(x × max_spikes), capped by steps |
| `delta(trace, threshold=0.1)` | Emit ±1 when change reaches threshold | Reference starts at zero and resets on emission |

`eventkit compare` takes normalized time-first samples. It uses the peak of
each feature for static codes and the full signal for delta. All four share
the same tick count. With `eventkit encode`, static schemes treat the entire
input as one feature array. Pass a peak vector for the same behavior as
the comparator. Run `eventkit encode --help` for options.

Synthetic EMG uses staggered noise bursts in arbitrary units. The CLI's
`--envelope` applies a trailing 32-sample RMS and divides by the global
peak. The Python function `eventkit_ml.emg.envelope` returns unscaled RMS.
These synthetic signals are for software experiments.

## Interpret the energy model

For a single layer with uniform fanout F, N input cells and A nonzero cells,
the profiler counts N × F dense multiply-accumulates and A × F gated synaptic
operations (SynOps). A cell with magnitude five still triggers one event.
Use finer bins when separate arrivals matter.

```text
dense_pJ = N × F × mac_pJ
gated_pJ = A × (F × synop_pJ + event_pJ)
savings  = 1 − gated_pJ / dense_pJ
```

Defaults use fanout 64, 1 pJ per operation and zero routing cost per event.
Under those assumptions savings equal the fraction of empty cells.
An empty array reports zero savings. Routing can make savings negative.
These are illustrative estimates. Encoding, sorting, memory traffic and
idle power are excluded. Substitute measured costs for your platform.

```bash
eventkit profile spikes.npy --fanout 128 --mac-pj 2 --synop-pj 0.5 --event-pj 1
```

The arrays are dense NumPy buffers. Top-K uses a full stable sort, so
estimated SynOp savings do not predict Python runtime or memory use.

## Explore and contribute

Run `python examples/compare_codings.py` to write four spike rasters and
an energy comparison to `charts/`. The [example](examples/compare_codings.py)
uses a 16-sample RMS window and seed 42 for both generation and coding.

Run `make install test` for development. See [contributing](CONTRIBUTING.md),
[conduct](CODE_OF_CONDUCT.md), [security](SECURITY.md), [citation](CITATION.cff)
and the [changelog](CHANGELOG.md).

## Türkçe özet

**eventkit-ml**, DVS kamera olaylarını ve EMG sinyallerini yalnızca NumPy
ile işler. Dört kodlama yöntemini karşılaştırabilir, Top-K ile etkinlik
sayısını sınırlayabilir ve SynOps üzerinden enerji tüketimini tahmin
edebilirsiniz. Sonuçlar seçilen maliyetlere dayanır. Gerçek donanımda
enerji ölçümü yapılmaz.
