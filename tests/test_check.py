"""`dsl check` and `dsl test`, with a stand-in for CHAP."""
import json

import pytest
import yaml

from dsl.cli import chap as chap_module
from dsl.cli.main import main


def _scenario(folder, ratio=(1.0, 3.0), lag=2, horizon=4):
    path = folder / "rain.yaml"
    path.write_text(yaml.safe_dump({
        "period": "monthly", "n_total": 40, "start_period": "2010-01",
        "seed": {"sweep": [1, 2]}, "locations": {"a": {"population": 100000}},
        "events": {"storm": {"at": [10, 30]}},
        "series": [
            {"name": "rainfall", "generate": "flat", "params": {"level": 0, "noise": 1},
             "events": {"storm": {"add": 100}}},
            {"name": "cases", "counts": {"median_rate": 0.01, "max_rate": 0.3},
             "depends_on": [{"series": "rainfall", "lag": lag,
                             "effect": {"ratio": {"sweep": list(ratio)}, "per": 100}}]}],
        "probes": {"p": {"event": "storm", "at": 30, "horizon": horizon}}}))
    return path


def test_check_says_what_is_planted_and_writes_nothing(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    assert main(["check", str(_scenario(tmp_path))]) == 0
    out = capsys.readouterr().out
    assert "4 datasets (2 seed x 2 ratio)" in out
    assert "no effect (control)" in out and "3.00x cases, 2 periods after" in out
    assert "note: no control" not in out
    assert [p.name for p in tmp_path.iterdir()] == ["rain.yaml"]


def test_check_lists_the_links_of_a_scenario_without_probes(tmp_path, capsys):
    path = _scenario(tmp_path)
    data = yaml.safe_load(path.read_text())
    del data["probes"]
    data["series"].append({"name": "decoy", "generate": "flat"})
    data["series"][1]["depends_on"] = [
        {"series": "rainfall", "lag": {"sweep": [1, 2]}, "weight": 0.01},
        {"series": "decoy", "weight": 0}]
    path.write_text(yaml.safe_dump(data))
    assert main(["check", str(path)]) == 0
    out = capsys.readouterr().out
    assert "rainfall -> cases, 1 or 2 periods later" in out
    assert "storm -> rainfall, in the same period" in out
    assert "decoy ->" not in out and "dsl new --template effect" in out


def test_check_misses_a_control_and_passes_on_warnings_and_errors(tmp_path, capsys):
    assert main(["check", str(_scenario(tmp_path, ratio=(2.0, 3.0)))]) == 0
    assert "note: no control" in capsys.readouterr().out
    assert main(["check", str(_scenario(tmp_path, lag=3, horizon=2))]) == 0
    assert "forecast covers 1 to 2" in capsys.readouterr().err
    assert main(["check", str(_scenario(tmp_path, ratio=(1.0, 90.0)))]) == 1
    assert "error:" in capsys.readouterr().err
    assert main(["check", str(tmp_path / "nope.yaml")]) == 1


@pytest.fixture
def chap(tmp_path, monkeypatch):
    """A model that always says 2x in month 2, and a models.yaml naming it."""
    calls = []

    def forecast(model, csv, drop, horizon, work):
        calls.append(csv)
        return {"a": [100.0, 200.0 if csv.parent.name == "A" else 100.0, 100.0, 100.0]}

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(chap_module, "forecast", forecast)
    monkeypatch.setattr(chap_module, "run_all", lambda jobs, par: sum(
        chap_module._safe(job)[2].startswith("FAILED") for job in jobs))
    monkeypatch.setattr(chap_module.shutil, "which", lambda name: name)
    monkeypatch.setattr(chap_module.importlib.util, "find_spec", lambda name: name)
    monkeypatch.setattr(chap_module, "_output", lambda *command: None)
    (tmp_path / "model").mkdir()
    (tmp_path / "models.yaml").write_text(yaml.safe_dump({"m": {"path": str(tmp_path / "model")}}))
    return calls


def test_test_goes_from_scenario_to_table_and_picks_up_again(tmp_path, chap, capsys):
    command = ["test", str(_scenario(tmp_path)), "--models", "models.yaml"]
    assert main(command) == 0 and len(chap) == 8           # 4 datasets, A and B
    out = capsys.readouterr().out
    assert "none" in out and "2.00x" in out and (tmp_path / "out/rain/results.html").exists()
    assert len(json.loads((tmp_path / "out/rain/sweep.json").read_text())["runs"]) == 4
    assert main(command) == 0 and len(chap) == 8           # nothing asked again
    assert main(["test", "out/rain", "--models", "models.yaml"]) == 0 and len(chap) == 8


def test_test_refuses_before_generating_when_it_cannot_ask(tmp_path, chap):
    (tmp_path / "models.yaml").write_text("m: { path: /nowhere }")
    with pytest.raises(SystemExit, match="no model at this path"):
        main(["test", str(_scenario(tmp_path)), "--models", "models.yaml"])
    assert not (tmp_path / "out").exists()


def test_test_will_not_replace_answers_to_a_changed_scenario(tmp_path, chap, capsys):
    command = ["test", str(_scenario(tmp_path)), "--models", "models.yaml"]
    assert main(command) == 0
    _scenario(tmp_path, lag=1)
    assert main(command) == 1 and len(chap) == 8
    assert "--discard-answers" in capsys.readouterr().err


def _without_a_sweep(folder):
    path = _scenario(folder)
    raw = yaml.safe_load(path.read_text())
    raw["seed"] = 1
    raw["series"][1]["depends_on"][0]["effect"]["ratio"] = 3.0
    path.write_text(yaml.safe_dump(raw))
    return path


def test_check_takes_a_scenario_without_a_sweep(tmp_path, capsys):
    assert main(["check", str(_without_a_sweep(tmp_path))]) == 0
    out = capsys.readouterr().out
    assert out.startswith("1 dataset\n") and "3.00x cases, 2 periods after" in out
    assert main(["check", "examples/minimal.yaml"]) == 0
    assert "No probes" in capsys.readouterr().out


def test_test_takes_a_scenario_without_a_sweep(tmp_path, chap, capsys):
    command = ["test", str(_without_a_sweep(tmp_path)), "--models", "models.yaml"]
    assert main(command) == 0 and len(chap) == 2           # one dataset, A and B
    assert "3.00x" in capsys.readouterr().out
    assert (tmp_path / "out/rain/results.html").exists()
    assert main(command) == 0 and len(chap) == 2           # nothing asked again
