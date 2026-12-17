from xml.etree import ElementTree

import numpy as np
import pytest

from eventkit_ml.cli import main
from eventkit_ml.compare import compare
from eventkit_ml.energy import profile
from eventkit_ml.sparse import topk
from eventkit_ml.svg import energy_chart, raster


def test_selection():
    x = np.array([[-2, 2], [3, 1]])
    np.testing.assert_array_equal(topk(x, 1), [[-2, 0], [3, 0]])
    np.testing.assert_array_equal(topk(x, 1, "temporal"), [[0, 2], [3, 0]])
    assert not topk(x, 0).any()
    np.testing.assert_array_equal(topk(x, 10), x)
    with pytest.raises(ValueError):
        topk(x, -1)


def test_voxel_budget():
    x = np.ones((4, 2, 3, 3), dtype=bool)
    assert topk(x, 2).sum() == 8
    assert topk(x, 2, "temporal").sum() == 36


def test_costs():
    p = profile([0, -1, 2, 0], 5, mac_pj=2, synop_pj=.5, event_pj=1)
    assert (p.events, p.dense_ops, p.synops) == (2, 20, 10)
    assert (p.dense_pj, p.gated_pj) == (40, 7)
    assert p.savings == pytest.approx(.825)
    assert profile([]).savings == 0
    assert profile([1], event_pj=1).savings < 0
    with pytest.raises(ValueError):
        profile([1], 0)


def test_charts():
    results = compare([[0, .5], [1, 0]])
    assert len(results) == 4
    for train, p in results.values():
        assert train.shape == (2, 2) and p.dense_ops == 256
        ElementTree.fromstring(raster(train))
    chart = ElementTree.fromstring(energy_chart({"a&b": p}))
    assert "a&b" in "".join(chart.itertext())


def test_cli(tmp_path, capsys):
    raw, out, chart = [str(tmp_path / name) for name in ("x.npy", "y.npy", "c.svg")]
    main(["synth-dvs", raw, "--count", "10"])
    assert np.load(raw).shape == (10, 4)
    main(["synth-emg", raw, "--envelope"])
    main(["compare", raw, "--svg", chart])
    ElementTree.parse(chart)
    assert "latency" in capsys.readouterr().out
    main(["encode", raw, out, "--top-k", "1"])
    assert np.count_nonzero(np.load(out), axis=1).max() <= 1
    main(["profile", out])
    assert "input" in capsys.readouterr().out
    with pytest.raises(SystemExit) as error:
        main(["profile", out, "--fanout", "0"])
    assert error.value.code == 2
