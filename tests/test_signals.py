import numpy as np
import pytest

from eventkit_ml.encoding import burst, delta, latency, rate
from eventkit_ml.dvs import frames, synth_dvs, voxelize
from eventkit_ml.emg import envelope, synth_emg


def test_rate():
    a = rate([0, .5, 1], 1000, seed=4)
    np.testing.assert_array_equal(a, rate([0, .5, 1], 1000, seed=4))
    assert not a[:, 0].any() and a[:, 2].all()
    assert .4 < a[:, 1].mean() < .6


def test_static_codes():
    x = [0, .5, 1]
    np.testing.assert_array_equal(latency(x, 3), [[0, 0, 1], [0, 1, 0], [0, 0, 0]])
    np.testing.assert_array_equal(burst(x, 3).sum(0), [0, 2, 3])


@pytest.mark.parametrize("encode", [rate, burst, latency])
def test_invalid(encode):
    with pytest.raises(ValueError):
        encode([np.nan])
    with pytest.raises(ValueError):
        encode([1], 0)


def test_delta():
    np.testing.assert_array_equal(delta([0, .1, .25, .2, 0], .25), [0, 0, 1, 0, -1])
    with pytest.raises(ValueError):
        delta([1], 0)


def test_synthetic_events():
    x = synth_dvs(500, seed=7)
    np.testing.assert_array_equal(x, synth_dvs(500, seed=7))
    assert (np.diff(x[:, 0]) >= 0).all()
    assert voxelize(x).sum() == 500
    assert voxelize(synth_dvs(0)).sum() == 0


def test_bins():
    x = [[0, 0, 0, 1]] * 2 + [[.5, 0, 0, -1]]
    np.testing.assert_array_equal(frames(x, 2, width=1, height=1).ravel(), [2, -1])


@pytest.mark.parametrize("row", [[1, 0, 0, 1], [0, .5, 0, 1], [0, 0, 0, 0]])
def test_bad_event(row):
    with pytest.raises(ValueError):
        voxelize([row])


def test_emg():
    x = synth_emg(200, 3, seed=1)
    assert x.shape == (200, 3)
    np.testing.assert_array_equal(x, synth_emg(200, 3, seed=1))
    np.testing.assert_allclose(envelope([3, 4, 0], 2), [3, np.sqrt(12.5), np.sqrt(8)])
    np.testing.assert_allclose(envelope(x, 300)[-1], np.sqrt((x**2).mean(0)))
