"""Probes: the A/B datasets a model is asked about, and their ground truth."""
import json

import numpy as np
import pandas as pd
import pytest
import yaml

from dsl.cli.main import main
from dsl.core.config.scenario_warnings import validate_scenario
from dsl.core.config.schema import parse_config
from dsl.core.pipeline.engine import run
from dsl.core.pipeline.probe import write_probes


def _config(**options):
    return parse_config(_raw(**options))


def _raw(standardize=False, probe_event="testregn", at=40):
    return {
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
    }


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


def test_taking_one_storm_away_leaves_the_others_as_they_were(tmp_path):
    raw = _raw()
    raw["events"] = {"regn": {"at": [10, 25, 40]}}
    raw["series"][0]["events"] = {
        "regn": {"add": {"min": 50, "max": 150}, "delay": {"min": 0, "max": 2}}}
    raw["probes"]["t"].update(event="regn", at=10, horizon=30)
    config = parse_config(raw)
    write_probes(config, run(config), tmp_path)
    a, b = (pd.read_csv(tmp_path / f"probes/t/{w}/data.csv").rainfall for w in "AB")
    assert (a != b).sum() == 1


@pytest.mark.parametrize("horizon, warned", [(2, True), (3, False)])
def test_a_horizon_shorter_than_the_lag_is_warned_about(horizon, warned):
    raw = _raw()
    raw["probes"]["t"]["horizon"] = horizon
    found = [w for w in validate_scenario(parse_config(raw)) if "forecast covers" in w]
    assert bool(found) == warned


def test_a_gap_in_the_driver_leaves_the_truth_whole(tmp_path):
    raw = _raw()
    raw["series"][0]["missing_rate"] = 0.5
    config = parse_config(raw)
    write_probes(config, run(config), tmp_path)
    truth = json.loads((tmp_path / "probes/t/probe.json").read_text())["truth"]
    assert not np.isnan(truth["disease_cases"]["a"]["A"]).any()


@pytest.mark.parametrize("sweep", [False, True])
def test_a_run_never_silently_deletes_model_answers(tmp_path, capsys, sweep):
    raw = _raw()
    if sweep:
        raw["seed"] = {"sweep": [1, 2]}
    scenario, out = tmp_path / "s.yaml", tmp_path / "out"

    def go(*flags):
        scenario.write_text(yaml.safe_dump(raw))
        return main(["run", str(scenario), "-o", str(out), *flags])

    assert go() == 0
    probe = next(out.rglob("probes/t"))
    answer = probe / "results/model.json"
    answer.parent.mkdir()
    answer.write_text("{}")
    (out / "probe_summary.csv").write_text("old")

    assert go() == 0 and answer.exists()                 # same data: kept
    before = (probe / "A/data.csv").read_bytes()
    raw["events"]["regn"]["at"] = [12, 25]
    assert go() == 1 and answer.exists()                 # other data: refused
    assert "--discard-answers" in capsys.readouterr().err
    assert (probe / "A/data.csv").read_bytes() == before
    assert go("--discard-answers") == 0 and not answer.exists()


def test_a_series_stuck_at_its_ceiling_is_warned_about(tmp_path, capsys):
    raw = _raw()
    raw["series"][1]["depends_on"][0]["weight"] = 2.0
    (tmp_path / "s.yaml").write_text(yaml.safe_dump(raw))
    assert main(["run", str(tmp_path / "s.yaml"), "-o", str(tmp_path / "out")]) == 0
    assert "sits at its ceiling" in capsys.readouterr().err


def test_a_run_leaves_the_users_own_files_alone(tmp_path, capsys):
    """`-o .` in a folder that has its own probes/ and results.html."""
    raw = _raw()
    notes, page = tmp_path / "probes/notes.txt", tmp_path / "results.html"
    notes.parent.mkdir()
    notes.write_text("mine")
    page.write_text("mine")
    scenario = tmp_path / "s.yaml"

    scenario.write_text(yaml.safe_dump(raw))
    assert main(["run", str(scenario), "-o", str(tmp_path)]) == 1
    assert "did not write" in capsys.readouterr().err
    assert not (tmp_path / "simulated_data.csv").exists()

    scenario.write_text(yaml.safe_dump({**raw, "probes": {}}))
    assert main(["run", str(scenario), "-o", str(tmp_path)]) == 0
    assert notes.read_text() == page.read_text() == "mine"


@pytest.mark.parametrize("theirs", ["probes/notes.txt", "folds/notes.txt", "results.html"])
def test_a_sweep_refuses_a_folder_with_the_users_own_files(tmp_path, theirs):
    (tmp_path / "s.yaml").write_text(yaml.safe_dump({**_raw(), "seed": {"sweep": [1, 2]}}))
    mine = tmp_path / "out" / theirs
    mine.parent.mkdir(parents=True)
    mine.write_text("mine")
    assert main(["run", str(tmp_path / "s.yaml"), "-o", str(tmp_path / "out")]) == 1
    assert mine.read_text() == "mine"


def test_a_probe_that_cannot_be_built_leaves_the_last_run_whole(tmp_path):
    scenario, out = tmp_path / "s.yaml", tmp_path / "out"

    def go(**probe):
        raw = _raw(**probe)
        raw["seed"] = 3 if probe else 2
        scenario.write_text(yaml.safe_dump(raw))
        return main(["run", str(scenario), "-o", str(out)])

    def files():
        return {p: p.read_bytes() for p in out.rglob("*") if p.is_file()}

    assert go() == 0
    before = files()
    assert go(probe_event="regn", at=30) == 1
    assert files() == before


@pytest.mark.parametrize("name", ["../../esc", "a/b", "a\\b", "..", " "])
def test_a_probe_name_cannot_lead_out_of_the_folder(name):
    raw = _raw()
    raw["probes"] = {name: raw["probes"]["t"]}
    with pytest.raises(ValueError, match="folder of its own"):
        parse_config(raw)
