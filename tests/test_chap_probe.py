"""How `dsl test` scores a model's answers against the planted truth."""
import json

import numpy as np
import pandas as pd
import pytest
import yaml

from dsl.cli import chap as chap_probe
from dsl.cli.chap import summarise, table
from dsl.cli.main import main


def _answer(dataset, reported, truth, probe="t"):
    """One probe answered over len(truth) horizons, as `collect` returns it."""
    return pd.DataFrame({
        "dataset": dataset, "probe": probe, "model": "m", "series": "cases", "location": "a",
        "horizon": range(1, len(truth) + 1),
        "forecast_A": [100 * r for r in reported], "forecast_B": 100.0,
        "truth_A": [100 * t for t in truth], "truth_B": 100.0})


def test_a_control_is_read_where_the_planted_runs_are():
    """A false effect at the lag must not hide behind a quiet first month."""
    s = summarise(pd.concat([_answer("planted", [1, 1, 3], [1, 1, 3]),
                             _answer("control", [1, 1, 2.5], [1, 1, 1])]))
    control = s[s.dataset == "control"].iloc[0]
    assert control.horizon == 3 and control.reported == pytest.approx(2.5)
    assert pd.isna(control.capture)


def test_a_control_with_nothing_to_borrow_is_blank_until_told():
    # The planted run is another probe, so it says nothing about this one.
    long = pd.concat([_answer("d", [1, 1, 2.5], [1, 1, 1]),
                      _answer("d", [3, 1, 1], [3, 1, 1], probe="other")])
    assert pd.isna(summarise(long).set_index("probe").reported["t"])
    assert summarise(long, score_at=3).set_index("probe").reported["t"] == pytest.approx(2.5)


def test_one_affected_month_scores_that_month():
    row = summarise(_answer("d", [1.2, 1, 3 ** .5], [1, 1, 3])).iloc[0]
    assert row.horizon == 3 and row.capture == pytest.approx(50)


def test_a_spread_effect_is_scored_over_the_whole_window():
    """Seeing two of four equal months is half the effect, whichever is largest."""
    row = summarise(_answer("d", [1.25, 1.25, 1, 1], [1.25, 1.25, 1.25001, 1.25])).iloc[0]
    assert row.capture == pytest.approx(50, abs=0.1)



def test_with_the_lag_swept_a_control_is_read_at_its_own_lag():
    s = summarise(pd.concat([
        _answer("p1", [3, 1, 1], [3, 1, 1]).assign(lag=1, ratio=3.0),
        _answer("p3", [1, 1, 3], [1, 1, 3]).assign(lag=3, ratio=3.0),
        _answer("c1", [1, 1, 1], [1, 1, 1]).assign(lag=1, ratio=1.0),
        _answer("c3", [1, 1, 2], [1, 1, 1]).assign(lag=3, ratio=1.0)]))
    assert dict(zip(s.dataset, s.horizon)) == {"p1": 1, "p3": 3, "c1": 1, "c3": 3}


# --- Which saved answers may be reused. ------------------------------------

@pytest.fixture
def folder(tmp_path, monkeypatch):
    """One probe, two models, and a stand-in for CHAP that records its calls."""
    probe = tmp_path / "data/probes/t"
    for world in "AB":
        (probe / world).mkdir(parents=True)
        (probe / world / "data.csv").write_text(f"time_period,location\n{world},a\n")
    (probe / "probe.json").write_text(json.dumps(
        {"horizon": 2, "event": "e", "last_training_period": "A", "truth": {"cases": {"a": {"A": [1, 3], "B": [1, 1]}}}}))
    calls = []

    def forecast(model, csv, drop, horizon, work):
        work.mkdir(parents=True)
        calls.append(model["path"])
        if "bad" in model["path"]:
            raise RuntimeError("no")
        return {"a": [1.0, 3.0] if csv.parent.name == "A" else [1.0, 1.0]}

    def run_all(jobs, par):
        return sum(chap_probe._safe(job)[2].startswith("FAILED") for job in jobs)

    monkeypatch.setattr(chap_probe, "forecast", forecast)
    monkeypatch.setattr(chap_probe, "run_all", run_all)
    monkeypatch.setattr(chap_probe.shutil, "which", lambda name: name)
    monkeypatch.setattr(chap_probe.importlib.util, "find_spec", lambda name: name)
    monkeypatch.setattr(chap_probe, "_output", lambda *command: None)
    for name in ("one", "two", "bad"):
        (tmp_path / name).mkdir()

    def ask(only="one", lags=3):
        models = {n: {"path": str(tmp_path / n), "config": {"n_lags": lags}}
                  for n in ("one", "two", "bad")}
        (tmp_path / "models.yaml").write_text(yaml.safe_dump(models))
        calls.clear()
        assert main(["test", str(tmp_path / "data"), "--models",
                     str(tmp_path / "models.yaml"), "--only", only]) == 0
        return len(calls), pd.read_csv(tmp_path / "data/probe_summary.csv").model.tolist()

    ask.probe = probe
    return ask


def test_an_answer_is_reused_until_settings_or_data_change(folder, capsys):
    assert folder()[0] == 2                 # A and B
    assert folder()[0] == 0                 # nothing changed
    assert folder(lags=6)[0] == 2
    assert "config changed" in capsys.readouterr().out
    (folder.probe / "A/data.csv").write_text("time_period,location\nA,a\nnew,a\n")
    assert folder(lags=6)[0] == 2


def test_an_answer_says_what_made_it(folder):
    folder()
    made = json.loads((folder.probe / "results/one.json").read_text())["made_with"]
    assert made["config"] == {"n_lags": 3} and {"model_code", "chap", "data"} <= set(made)


def test_only_keeps_the_other_models_in_the_summary(folder):
    folder("one")
    assert folder("two")[1] == ["one", "two"]
    # ...unless their settings have changed since: that row would be a lie.
    assert folder("two", lags=6)[1] == ["two"]


def test_an_old_answer_without_provenance_is_still_used(folder, capsys):
    (folder.probe / "results").mkdir()
    (folder.probe / "results/one.json").write_text(
        json.dumps({"A": {"a": [1, 3]}, "B": {"a": [1, 1]}}))
    assert folder()[0] == 0 and "do not say what made them" in capsys.readouterr().out


def test_finishing_leaves_another_models_work_alone(folder):
    busy = folder.probe / "work/two"
    busy.mkdir(parents=True)
    folder("one")
    assert busy.exists() and not (folder.probe / "work/one").exists()


def test_no_answers_at_all_is_a_message_not_a_traceback(folder):
    with pytest.raises(SystemExit, match="no model gave an answer"):
        folder("bad")


def test_a_wrong_model_path_stops_before_any_run(folder, tmp_path):
    (tmp_path / "one").rmdir()
    with pytest.raises(SystemExit, match="no model at this path"):
        folder("one")


def test_the_table_marks_controls_and_counts_only_planted_answers():
    s = summarise(pd.concat([_answer("p1", [1, 3], [1, 3]).assign(ratio=3.0, seed=1),
                             _answer("p2", [1, 1], [1, 3]).assign(ratio=3.0, seed=2),
                             _answer("c1", [1, 2], [1, 1]).assign(ratio=1.0, seed=1)]))
    control, planted = table(s).splitlines()[1:]
    assert control.split() == ["m", "1.0", "none", "2.00x", "2.00x", "2.00x", "-"]
    assert planted.split() == ["m", "3.0", "3.00x", "2.00x", "1.00x", "3.00x", "1", "of", "2"]


@pytest.mark.parametrize("layout", ["2.6", "2.9"])
def test_reads_the_forecast_from_old_and_new_chap(layout):
    xr = pytest.importorskip("xarray")
    if layout == "2.6":     # one row per month, only the diagonal is filled
        values, first = np.full((1, 2, 2, 1), np.nan), "time_period"
        values[0, 0, 0], values[0, 1, 1] = 5, 7
    else:                   # one row per split
        values, first = np.array([[[[5.0], [7.0]]]]), "split"
    forecast = xr.DataArray(values, dims=("location", first, "horizon_distance", "sample"),
                            coords={"location": ["a"]})
    assert chap_probe.medians(forecast, 2) == {"a": [5.0, 7.0]}


def test_a_page_the_user_wrote_is_not_overwritten(folder, tmp_path):
    (tmp_path / "data/results.html").write_text("mine")
    with pytest.raises(SystemExit, match="not written by this tool"):
        folder()


def _sent(tmp_path, monkeypatch, frame, **model):
    """What `forecast` hands to CHAP for this data."""
    frame.to_csv(tmp_path / "in.csv", index=False)
    monkeypatch.setattr(chap_probe.subprocess, "run", lambda *a, **k: chap_probe.subprocess.CompletedProcess(a, 1, "", ""))
    with pytest.raises(RuntimeError):
        chap_probe.forecast({"path": "m", **model}, tmp_path / "in.csv", 0, 1, tmp_path / "work")
    return tmp_path / "work/data.csv"


def test_each_noise_column_gets_its_own_noise(tmp_path, monkeypatch):
    frame = pd.DataFrame({"time_period": ["2020-01", "2020-02"], "location": "a"})
    sent = pd.read_csv(_sent(tmp_path, monkeypatch, frame, noise_columns={"t": 0, "h": 0}))
    assert not np.allclose(sent.t, sent.h)
    # The first column keeps the numbers it had when it was the only one.
    assert np.allclose(sent.t, np.random.default_rng(0).normal(0, 1, 2))


def _saved(data, name, truth, horizon=1):
    probe = data / name / "probes/t"
    (probe / "results").mkdir(parents=True)
    (probe / "probe.json").write_text(json.dumps({"horizon": horizon, "truth": truth}))
    (probe / "results/m.json").write_text(json.dumps({"A": {"a": [2.0]}, "B": {"a": [1.0]}}))


def test_only_the_disease_the_model_forecasts_is_scored(tmp_path):
    one = {"a": {"A": [3.0], "B": [1.0]}}
    _saved(tmp_path, "d", {"dengue": one, "disease_cases": one})
    assert chap_probe.collect(tmp_path, {}).series.tolist() == ["disease_cases"]


def test_a_swept_probe_horizon_stays_in_the_results(tmp_path):
    runs = [{"dir": f"h{h}", "params": {"horizon": h}, "seed": 1} for h in (3, 6)]
    (tmp_path / "sweep.json").write_text(json.dumps({"runs": runs}))
    for run in runs:
        _saved(tmp_path, run["dir"], {"disease_cases": {"a": {"A": [3.0], "B": [1.0]}}})
    long = chap_probe.collect(tmp_path, {})
    assert long.swept_horizon.tolist() == [3, 6] and long.horizon.tolist() == [1, 1]
    assert "swept_horizon" in table(summarise(long))


def test_a_relative_model_path_is_found_from_any_folder(folder, tmp_path):
    folder()
    (tmp_path / "models.yaml").write_text("m: { path: one }\nremote: { path: 'https://x/y' }\n")
    models, _ = chap_probe.load_models(tmp_path / "models.yaml", "m")
    assert models["m"]["path"] == str(tmp_path / "one")
    assert models["remote"]["path"] == "https://x/y"


def test_a_model_name_with_a_slash_is_refused_before_any_run(tmp_path):
    (tmp_path / "models.yaml").write_text("org/model: { path: . }")
    with pytest.raises(SystemExit, match="org/model"):
        chap_probe.load_models(tmp_path / "models.yaml", None)


@pytest.mark.parametrize("names, sent", [
    (["0301", "0302"], ["loc_0301", "loc_0302"]), (["NA", "b"], ["loc_NA", "loc_b"]),
    (["301", "302"], ["301", "302"]), (["a", "b"], ["a", "b"])])
def test_location_codes_reach_chap_whole(tmp_path, monkeypatch, names, sent):
    frame = pd.DataFrame({"time_period": "2020-01", "location": names})
    got = pd.read_csv(_sent(tmp_path, monkeypatch, frame), dtype=str)
    assert got.location.tolist() == sent


def test_an_empty_forecast_fails_that_model_only(folder, tmp_path, monkeypatch, capsys):
    whole = chap_probe.forecast
    monkeypatch.setattr(chap_probe, "forecast", lambda model, *rest: {
        k: [float("nan")] * 2 if model["path"].endswith("two") else v
        for k, v in whole(model, *rest).items()})
    job = (folder.probe, "two", {"path": str(tmp_path / "two")})
    assert "empty values" in chap_probe._safe(job)[2]
    assert not (folder.probe / "results/two.json").exists()
    # One saved before this was checked: left out, and asked again.
    folder("one")
    (folder.probe / "results/two.json").write_text('{"A": {"a": [NaN, 1]}, "B": {"a": [1, 1]}}')
    assert folder("one")[1] == ["one"]
    assert "forecast not complete" in capsys.readouterr().out
