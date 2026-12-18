"""Probes: the A/B datasets a model is asked about, and their ground truth."""
import json

import pandas as pd
import pytest

from dsl.core.config.schema import parse_config
from dsl.core.pipeline.engine import run
from dsl.core.pipeline.probe import write_probes


def _config(standardize=False, probe_event="testregn", at=40):
    return parse_config({
        "seed": 2, "period": "monthly", "n_total": 50, "start_period": "2010-01",
        "locations": {"a": {"population": 100000}},
        "events": {"regn": {"at": [10, 25]}, "testregn": {"at": [40]}},
        "series": [
            {"name": "rainfall", "generate": "flat", "params": {"level": 10, "noise": 1},
             "events": {"regn": {"add": 100}, "testregn": {"add": 100}}},
            {"name": "disease_cases",
             "counts": {"median_rate": 0.0089, "max_rate": 0.3},
             "depends_on": [{"series": "rainfall", "lag": 3, "weight": 0.0117,
                             "standardize": standardize}]},
        ],
        "probes": {"t": {"event": probe_event, "at": at, "horizon": 6}},
    })


def test_probe_writes_a_and_b_that_differ_only_in_the_probed_period(tmp_path):
    config = _config()
    assert write_probes(config, run(config), tmp_path) == []
    a = pd.read_csv(tmp_path / "probes/t/A/data.csv")
    b = pd.read_csv(tmp_path / "probes/t/B/data.csv")
    # From after the lag-3 warm-up to at + horizon.
    assert len(a) == len(b) == 44 and a.disease_cases.notna().all()
    # In training (up to and including `at`), only the probed rain differs.
    train = slice(0, 38)
    diff = a.iloc[train] != b.iloc[train]
    assert diff.values.sum() == 1 and diff["rainfall"].iloc[37]


def test_probe_truth_is_the_planted_effect(tmp_path):
    config = _config()
    write_probes(config, run(config), tmp_path)
    truth = json.loads((tmp_path / "probes/t/probe.json").read_text())["truth"]
    a, b = truth["disease_cases"]["a"]["A"], truth["disease_cases"]["a"]["B"]
    ratios = [x / y for x, y in zip(a, b)]
    assert ratios[2] == pytest.approx(3.0, rel=0.03)   # lag 3
    assert all(r == pytest.approx(1.0) for i, r in enumerate(ratios) if i != 2)


def test_a_standardized_parent_is_warned_about(tmp_path):
    config = _config(standardize=True)
    warnings = write_probes(config, run(config), tmp_path)
    assert len(warnings) == 1 and "standardize" in warnings[0]


def test_a_probe_must_name_a_declared_event_and_fit():
    with pytest.raises(ValueError, match="not declared"):
        _config(probe_event="storm")
    with pytest.raises(ValueError, match="series ends"):
        _config(at=45)


def test_a_probe_on_a_period_the_event_misses_is_refused(tmp_path):
    config = _config(probe_event="regn", at=30)
    with pytest.raises(ValueError, match="does not fire"):
        write_probes(config, run(config), tmp_path)
