"""Smoke tests for the `dsl run` command-line interface."""
import inspect
import urllib.request
from pathlib import Path

import pandas as pd
import pytest
import yaml

from dsl.cli.main import main
from dsl.cli.run import _prompt_continue, _run_once, _scenario_runs
from dsl.cli.watch import _changed, _inject_reload, _serve
from tests.conftest import scenario_dict as base_scenario
from tests.conftest import write_csv

EXAMPLE = "examples/cross_validation.yaml"


def write_scenario(tmp_path, data):
    path = tmp_path / "scenario.yaml"
    path.write_text(yaml.safe_dump(data))
    return path


def test_example_scenario_runs_and_writes_files(tmp_path, capsys):
    out = tmp_path / "out"
    code = main(["run", EXAMPLE, "-o", str(out)])
    assert code == 0
    # The example declares a split, so the folds appear beside the dataset.
    assert (out / "simulated_data.csv").is_file()
    assert (out / "folds" / "fold_0" / "train.csv").is_file()
    assert (out / "folds" / "fold_0" / "test.csv").is_file()


def test_orphan_variable_warns_but_succeeds(tmp_path, capsys):
    data = base_scenario()
    data["series"].insert(0, {"name": "wind", "generate": "seasonal_smooth"})
    path = write_scenario(tmp_path, data)
    out = tmp_path / "out"
    code = main(["run", str(path), "-o", str(out)])
    assert code == 0
    assert (out / "simulated_data.csv").is_file()
    captured = capsys.readouterr()
    # Warnings go to stderr, prefixed, and mention the orphan variable.
    assert "warning:" in captured.err
    assert "wind" in captured.err


def test_dangling_reference_fails_before_writing(tmp_path, capsys):
    data = base_scenario()
    data["series"][-1]["depends_on"] = [{"series": "rainfal", "lag": 3}]
    path = write_scenario(tmp_path, data)
    out = tmp_path / "out"
    code = main(["run", str(path), "-o", str(out)])
    assert code != 0
    # A hard error must stop the run before anything is generated.
    assert not out.exists()
    captured = capsys.readouterr()
    assert "rainfal" in captured.err


def test_missing_file_fails_cleanly(tmp_path, capsys):
    code = main(["run", str(tmp_path / "nope.yaml"), "-o", str(tmp_path / "out")])
    assert code != 0
    assert "nope.yaml" in capsys.readouterr().err


def nan_driver_scenario(tmp_path):
    """A scenario whose covariate carries a NaN (a real dataset-rule finding).

    A from_csv driver reads a column containing a NaN, which the dataset
    check flags — driver columns must be complete. Engine output is
    otherwise always valid, so this is how we exercise the strict path.
    """
    csv = tmp_path / "real.csv"
    periods = [f"2010-{m + 1:02d}" for m in range(12)]
    rain = [1.0] * 12
    rain[4] = float("nan")  # one missing covariate value
    pd.DataFrame({"time_period": periods, "rainfall": rain}).to_csv(csv, index=False)
    return {
        "period": "monthly",
        "n_total": 12,
        "start_period": "2010-01",
        "locations": {"loc": {"population": 100_000}}, "series": [
            {
                "name": "rainfall",
                "generate": "from_csv",
                "params": {"file": str(csv), "column": "rainfall"},
            }, {"name": "disease_cases", "counts": {}, "depends_on": [{"series": "rainfall", "lag": 1}]}],
    }


def test_dataset_rule_finding_warns_but_succeeds(tmp_path, capsys):
    # A dataset-rule finding (here: a NaN in real covariate data) is
    # advisory — it prints a warning but the run still writes output.
    path = write_scenario(tmp_path, nan_driver_scenario(tmp_path))
    out = tmp_path / "out"
    code = main(["run", str(path), "-o", str(out)])
    assert code == 0
    assert (out / "simulated_data.csv").is_file()
    assert "rainfall" in capsys.readouterr().err  # dataset-rule finding, as warning


def test_relative_from_csv_path_resolves_to_scenario_dir(tmp_path, monkeypatch):
    # A from_csv path relative to the scenario file must work even
    # when dsl is launched from a different directory.
    exp = tmp_path / "experiment"
    exp.mkdir()
    pd.DataFrame(
        {"time_period": [f"2010-{m:02d}" for m in range(1, 7)],
         "rainfall": [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]}
    ).to_csv(exp / "data.csv", index=False)
    scenario = {
        "period": "monthly", "n_total": 6, "start_period": "2010-01",
        "locations": {"loc": {"population": 100_000}}, "series": [{"name": "rainfall", "generate": "from_csv",
                       "params": {"file": "data.csv", "column": "rainfall"}}, {"name": "disease_cases", "counts": {}, "depends_on": [{"series": "rainfall"}]}],
    }
    (exp / "scenario.yaml").write_text(yaml.safe_dump(scenario))
    # Launch from a DIFFERENT directory.
    monkeypatch.chdir(tmp_path)
    out = tmp_path / "out"
    code = main(["run", str(exp / "scenario.yaml"), "-o", str(out)])
    assert code == 0
    assert (out / "simulated_data.csv").is_file()


def test_relative_from_csv_per_location_population_path_resolves(tmp_path, monkeypatch):
    # A relative from_csv path resolves for a PER-LOCATION population too,
    # when the scenario uses the locations mapping form.
    exp = tmp_path / "experiment"
    exp.mkdir()
    write_csv(exp / "clim.csv", ["2010-01", "2010-02", "2010-03"],
              rainfall=[1.0, 2.0, 3.0])
    write_csv(exp / "pop.csv", ["2010-01", "2010-02", "2010-03"],
              pop=[2000, 2100, 2200])
    scenario = {
        "period": "monthly", "n_total": 3, "start_period": "2010-01",
        "locations": {
            "north": {"population": {"generate": "from_csv",
                                     "params": {"file": "pop.csv", "column": "pop"}}},
        },
        "series": [{"name": "rainfall", "generate": "from_csv",
                       "params": {"file": "clim.csv", "column": "rainfall"}}, {"name": "disease_cases", "counts": {}, "depends_on": [{"series": "rainfall"}]}],
    }
    (exp / "scenario.yaml").write_text(yaml.safe_dump(scenario))
    monkeypatch.chdir(tmp_path)
    out = tmp_path / "out"
    code = main(["run", str(exp / "scenario.yaml"), "-o", str(out)])
    assert code == 0
    df = pd.read_csv(out / "simulated_data.csv")
    assert df["population"].tolist() == [2000, 2100, 2200]


def test_generation_error_is_clean_cli_error(tmp_path, capsys):
    # An invalid generator param surfaces during generation, after
    # the schema passes. The CLI must print 'error:' and exit 1, not dump a
    # traceback.
    data = {
        "period": "monthly", "n_total": 3,
        "locations": {"loc": {"population": 100_000}}, "series": [
            {"name": "x", "generate": "seasonal_spike", "params": {"bogus": 1}}, {"name": "disease_cases", "counts": {}, "depends_on": [{"series": "x"}]}],
    }
    path = write_scenario(tmp_path, data)
    out = tmp_path / "out"
    code = main(["run", str(path), "-o", str(out)])
    assert code == 1
    assert "error:" in capsys.readouterr().err
    assert not (out / "simulated_data.csv").exists()


def test_daily_scenario_has_no_rule_warning(tmp_path, capsys):
    # Daily output is a valid label format (YYYYMMDD); it must
    # not produce a period-format warning.
    data = {
        "period": "daily",
        "n_total": 400,
        "locations": {"loc": {"population": 100_000}}, "series": [
            {"name": "rainfall", "generate": "seasonal_spike"},
            {"name": "mean_temperature", "generate": "seasonal_smooth"}, {"name": "disease_cases", "counts": {}, "depends_on": [
                {"series": "rainfall", "lag": 1},
                {"series": "mean_temperature", "lag": 1},
            ]}],
    }
    path = write_scenario(tmp_path, data)
    out = tmp_path / "out"
    code = main(["run", str(path), "-o", str(out)])
    assert code == 0
    assert "time_period" not in capsys.readouterr().err  # no format complaint


def test_metadata_sidecar_written(tmp_path):
    out = tmp_path / "out"
    code = main(["run", EXAMPLE, "-o", str(out)])
    assert code == 0
    assert (out / "metadata.json").is_file()


def test_plot_flag_writes_plot(tmp_path):
    out = tmp_path / "out"
    code = main(["run", EXAMPLE, "-o", str(out), "--plot"])
    assert code == 0
    assert (out / "plot.html").is_file()


def test_plot_ticks_flag_accepted(tmp_path):
    out = tmp_path / "out"
    code = main(["run", EXAMPLE, "-o", str(out), "--plot", "--plot-ticks", "6"])
    assert code == 0
    assert (out / "plot.html").is_file()


def test_plot_ticks_rejects_zero(tmp_path, capsys):
    """A spacing of 0 would ask plotly for infinitely many gridlines."""
    out = tmp_path / "out"
    with pytest.raises(SystemExit):
        main(["run", EXAMPLE, "-o", str(out), "--plot", "--plot-ticks", "0"])
    assert "positive" in capsys.readouterr().err


def test_plot_format_png(tmp_path):
    out = tmp_path / "out"
    code = main(["run", EXAMPLE, "-o", str(out), "--plot", "--plot-format", "png"])
    assert code == 0
    assert (out / "plot.png").is_file()


def test_no_plot_by_default(tmp_path):
    out = tmp_path / "out"
    main(["run", EXAMPLE, "-o", str(out)])
    assert not (out / "plot.html").exists()


def test_reproduce_from_metadata(tmp_path):
    # Run a scenario, then re-run pointing at the produced metadata.json;
    # the regenerated dataset must be byte-identical.
    out_a = tmp_path / "a"
    assert main(["run", EXAMPLE, "-o", str(out_a)]) == 0
    out_b = tmp_path / "b"
    assert main(["run", str(out_a / "metadata.json"), "-o", str(out_b)]) == 0
    a = (out_a / "simulated_data.csv").read_text()
    b = (out_b / "simulated_data.csv").read_text()
    assert a == b


def test_no_out_dir_creates_named_folder_then_numbers(tmp_path, monkeypatch):
    # Without -o, write into out/<scenario-stem>/; a second run must not
    # overwrite it but go to out/<stem>_1/.
    monkeypatch.chdir(tmp_path)  # so out/ lands in the temp dir, not the repo
    scenario = write_scenario(tmp_path, base_scenario())  # stem "scenario"

    assert main(["run", str(scenario)]) == 0
    assert (tmp_path / "out" / "scenario" / "simulated_data.csv").is_file()

    assert main(["run", str(scenario)]) == 0
    assert (tmp_path / "out" / "scenario_1" / "simulated_data.csv").is_file()
    # The first folder is untouched.
    assert (tmp_path / "out" / "scenario" / "simulated_data.csv").is_file()

    assert main(["run", str(scenario)]) == 0
    assert (tmp_path / "out" / "scenario_2" / "simulated_data.csv").is_file()


def test_explicit_out_dir_used_directly(tmp_path):
    out = tmp_path / "exact"
    assert main(["run", EXAMPLE, "-o", str(out)]) == 0
    # Files land directly in the given dir, no auto-subfolder.
    assert (out / "simulated_data.csv").is_file()
    assert not (out / "cross_validation").exists()


def test_reproduce_without_out_dir_uses_source_folder_name(tmp_path, monkeypatch):
    # Reproducing from out/foo/metadata.json with no -o should derive the
    # folder name from the parent ("foo"), not the file stem ("metadata").
    monkeypatch.chdir(tmp_path)
    scenario = write_scenario(tmp_path, base_scenario())
    main(["run", str(scenario)])  # → out/scenario/
    meta = tmp_path / "out" / "scenario" / "metadata.json"
    assert main(["run", str(meta)]) == 0
    assert (tmp_path / "out" / "scenario_1" / "simulated_data.csv").is_file()


def test_output_is_reproducible(tmp_path):
    out_a = tmp_path / "a"
    out_b = tmp_path / "b"
    assert main(["run", EXAMPLE, "-o", str(out_a)]) == 0
    assert main(["run", EXAMPLE, "-o", str(out_b)]) == 0
    a = (out_a / "simulated_data.csv").read_text()
    b = (out_b / "simulated_data.csv").read_text()
    assert a == b  # same seed → byte-identical files


def test_new_writes_runnable_starter(tmp_path):
    # `dsl new` writes a scenario that `dsl run` accepts end-to-end — guards
    # the template against drifting out of sync with the schema.
    scenario = tmp_path / "starter.yaml"
    assert main(["new", str(scenario)]) == 0
    assert scenario.is_file()
    out = tmp_path / "out"
    assert main(["run", str(scenario), "-o", str(out)]) == 0
    assert (out / "simulated_data.csv").is_file()


def test_new_default_path_and_message(tmp_path, monkeypatch, capsys):
    # With no path it writes scenario.yaml in the cwd and names it in the hint.
    monkeypatch.chdir(tmp_path)
    assert main(["new"]) == 0
    assert (tmp_path / "scenario.yaml").is_file()
    assert "scenario.yaml" in capsys.readouterr().out


def test_new_refuses_overwrite_without_force(tmp_path, capsys):
    scenario = tmp_path / "starter.yaml"
    scenario.write_text("period: monthly\n")  # pre-existing, distinct content
    assert main(["new", str(scenario)]) == 1
    assert "already exists" in capsys.readouterr().err
    assert scenario.read_text() == "period: monthly\n"  # untouched
    # --force overwrites it with the template.
    assert main(["new", str(scenario), "--force"]) == 0
    assert "period: monthly\n" not in scenario.read_text()


def test_changed_detects_any_mtime_move(tmp_path):
    """The watch loop's change check. It compares nanoseconds with != , not
    seconds with >: an editor that writes twice inside one clock tick, or
    restores an older copy, is still a change — and a save the watcher
    misses is a save the author waits for forever."""
    f = tmp_path / "s.yaml"
    f.write_text("a")
    mtime = f.stat().st_mtime_ns

    assert _changed(str(f), mtime) == (False, mtime)
    assert _changed(str(f), mtime - 1)[0] is True
    # An OLDER file than last seen — a restored backup — also counts.
    assert _changed(str(f), mtime + 1)[0] is True
    # A missing file is unchanged: some editors unlink mid-save.
    assert _changed(str(tmp_path / "gone.yaml"), mtime) == (False, mtime)


def test_changed_sees_a_save_within_the_same_second(tmp_path):
    """Second resolution could miss a quick second save entirely."""
    f = tmp_path / "s.yaml"
    f.write_text("a")
    _, first = _changed(str(f), 0)
    f.write_text("b")
    changed, second = _changed(str(f), first)
    assert changed, "a rewrite in the same second went unnoticed"
    assert second != first


def test_run_once_writes_files(tmp_path):
    # The shared single-run path (used by both one-shot and --watch).
    scenario = write_scenario(tmp_path, base_scenario())
    out = tmp_path / "out"
    assert _run_once(str(scenario), out, plot=False, plot_format="html") == 0
    assert (out / "simulated_data.csv").is_file()
    assert (out / "metadata.json").is_file()


def test_run_watch_flag_is_accepted(tmp_path):
    # A first-run failure under --watch returns the error code, never looping —
    # confirms the flag parses and the loop only starts after a clean first run.
    bad = tmp_path / "missing.yaml"
    assert main(["run", str(bad), "-o", str(tmp_path / "o"), "--watch"]) == 1


def test_inject_reload_adds_script_once(tmp_path):
    # The live-reload script is injected before </body> and is idempotent.
    html = tmp_path / "plot.html"
    html.write_text("<html><body>plot</body></html>")
    _inject_reload(html)
    once = html.read_text()
    assert once.count("__plot_version__") == 1
    assert once.index("__plot_version__") < once.index("</body>")
    _inject_reload(html)  # second call must not double-inject
    assert html.read_text().count("__plot_version__") == 1


def test_serve_serves_files_and_version(tmp_path):
    # The watch server serves the out dir and reports the shared version.
    (tmp_path / "plot.html").write_text("<body>hi</body>")
    version = [0]
    server = _serve(tmp_path, version)
    try:
        port = server.server_address[1]

        def get(path):
            with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}") as r:
                return r.read().decode()

        assert get("/plot.html") == "<body>hi</body>"
        assert get("/__plot_version__") == "0"
        version[0] += 1  # a re-run bumps it; the handler reads it live
        assert get("/__plot_version__") == "1"
    finally:
        server.shutdown()


def test_scenario_runs_finds_and_orders_siblings(tmp_path, monkeypatch):
    # out/<name>, then _1, _2, _10 numerically; unrelated folders excluded.
    monkeypatch.chdir(tmp_path)
    for d in ("scenario", "scenario_1", "scenario_2", "scenario_10", "other"):
        (tmp_path / "out" / d).mkdir(parents=True)
    runs = [p.name for p in _scenario_runs("scenario.yaml")]
    assert runs == ["scenario", "scenario_1", "scenario_2", "scenario_10"]


def test_prompt_continue_non_interactive_returns_none(tmp_path, monkeypatch):
    # No TTY (the test runner) → no prompt, fall back to a new run.
    monkeypatch.chdir(tmp_path)
    (tmp_path / "out" / "scenario").mkdir(parents=True)
    assert _prompt_continue("scenario.yaml") is None


def test_prompt_continue_picks_folder(tmp_path, monkeypatch):
    # Faking a TTY + the user typing "2" continues the second listed run.
    monkeypatch.chdir(tmp_path)
    for d in ("scenario", "scenario_1"):
        (tmp_path / "out" / d).mkdir(parents=True)
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    monkeypatch.setattr("builtins.input", lambda _="": "2")
    assert _prompt_continue("scenario.yaml") == Path("out") / "scenario_1"


def test_prompt_continue_new_choice_returns_none(tmp_path, monkeypatch):
    # Typing "n" (or anything non-numeric) means a new run.
    monkeypatch.chdir(tmp_path)
    (tmp_path / "out" / "scenario").mkdir(parents=True)
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    monkeypatch.setattr("builtins.input", lambda _="": "n")
    assert _prompt_continue("scenario.yaml") is None


def test_prompt_continue_no_existing_runs_returns_none(tmp_path, monkeypatch):
    # Nothing to continue → None even with a TTY (no prompt shown).
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    assert _prompt_continue("scenario.yaml") is None


def test_run_new_flag_skips_picker_and_autonumbers(tmp_path, monkeypatch):
    # --new must NOT prompt, even with an existing run folder and a TTY — it
    # auto-numbers a fresh folder. We fake a TTY and make input() blow up so
    # any prompt attempt would fail the test.
    monkeypatch.chdir(tmp_path)
    scenario = write_scenario(tmp_path, base_scenario())
    (tmp_path / "out" / "scenario").mkdir(parents=True)  # an existing run
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    monkeypatch.setattr(
        "builtins.input", lambda *_: pytest.fail("--new must not prompt")
    )
    assert main(["run", str(scenario), "--new"]) == 0
    # Wrote a NEW numbered folder, leaving the existing out/scenario alone.
    assert (tmp_path / "out" / "scenario_1" / "simulated_data.csv").is_file()


def test_run_picker_applies_without_watch(tmp_path, monkeypatch):
    # The continue prompt now fires on a plain `dsl run` too (not just --watch):
    # a faked TTY choosing "1" continues the existing folder in place.
    monkeypatch.chdir(tmp_path)
    scenario = write_scenario(tmp_path, base_scenario())
    existing = tmp_path / "out" / "scenario"
    existing.mkdir(parents=True)
    (existing / "stale.txt").write_text("x")  # marker to prove same folder reused
    monkeypatch.setattr("sys.stdin.isatty", lambda: True)
    monkeypatch.setattr("builtins.input", lambda *_: "1")
    assert main(["run", str(scenario)]) == 0
    assert (existing / "simulated_data.csv").is_file()  # wrote into the chosen one
    assert not (tmp_path / "out" / "scenario_1").exists()  # no new folder spawned


def test_a_generator_error_is_a_clean_message_not_a_traceback(tmp_path):
    """Everything that can hit bad input — generation, the fold report —
    must surface as `error:` rather than an unhandled exception."""
    csv = tmp_path / "multi.csv"
    pd.DataFrame(
        {
            "time_period": [f"2010-{m:02d}" for m in range(1, 7)] * 2,
            "location": ["a"] * 6 + ["b"] * 6,
            "rainfall": list(range(12)),
        }
    ).to_csv(csv, index=False)
    data = {
        "period": "monthly", "n_total": 6, "start_period": "2010-01",
        # Output location names do NOT match the CSV's, so from_csv cannot
        # pick a source for them.
        "locations": {"north": {"population": 1000}},
        "series": [
            {"name": "rainfall", "generate": "from_csv",
             "params": {"file": str(csv), "column": "rainfall"}},
            {"name": "disease_cases", "counts": {},
             "depends_on": [{"series": "rainfall", "lag": 1}]},
        ],
    }
    path = write_scenario(tmp_path, data)
    assert main(["run", str(path), "-o", str(tmp_path / "out")]) == 1


def test_a_bad_plot_format_is_rejected_before_anything_runs(tmp_path, capsys):
    """A typo'd format is an ARGUMENT error, so argparse rejects it (exit 2)
    before the dataset is generated. It used to be caught at write time,
    which meant paying for a full run first — and left it looking like the
    environment failures that are only a warning."""
    path = write_scenario(tmp_path, base_scenario())
    out = tmp_path / "out"
    with pytest.raises(SystemExit) as excinfo:
        main([
            "run", str(path), "-o", str(out),
            "--plot", "--plot-format", "bogus",
        ])
    assert excinfo.value.code == 2
    err = capsys.readouterr().err
    assert "invalid choice" in err
    assert "Traceback" not in err
    assert not out.exists(), "nothing should be written for an argument error"


def test_a_plot_that_cannot_be_written_does_not_lose_the_run(tmp_path, capsys):
    """Static formats go through kaleido, which needs a browser and raises
    whatever that failure happens to be. The data is already written and
    valid at that point, so throwing it away — and ending a --watch session
    with a traceback — is the wrong answer on a machine with no chrome."""
    import dsl.cli.run as run_module

    path = write_scenario(tmp_path, base_scenario())
    out = tmp_path / "out"

    def boom(*args, **kwargs):
        raise RuntimeError("kaleido: no chrome")

    monkeypatched = run_module.plot_dataset
    run_module.plot_dataset = boom
    try:
        code = main([
            "run", str(path), "-o", str(out), "--plot", "--plot-format", "png",
        ])
    finally:
        run_module.plot_dataset = monkeypatched

    assert code == 0
    assert (out / "simulated_data.csv").is_file()
    err = capsys.readouterr().err
    assert "could not write the plot" in err
    assert "Traceback" not in err


def test_reproducing_from_metadata_finds_the_run_it_came_from(tmp_path):
    """_resolve_out_dir uses a metadata.json's PARENT folder name, so the
    continue prompt has to look there too — on the file stem it searched for
    out/metadata and never offered the real run."""
    from dsl.cli.output import _resolve_out_dir
    from dsl.cli.run import _scenario_runs

    monkey = tmp_path / "out" / "myrun"
    monkey.mkdir(parents=True)
    (monkey / "metadata.json").write_text("{}")
    import os

    cwd = os.getcwd()
    os.chdir(tmp_path)
    try:
        md = "out/myrun/metadata.json"
        # Both sides must agree on the name they derive.
        assert _resolve_out_dir(md, None).name.startswith("myrun")
        assert [p.name for p in _scenario_runs(md)] == ["myrun"]
    finally:
        os.chdir(cwd)


@pytest.mark.parametrize(
    "body, missing",
    [
        ("series:\n", "series"),
        ("locations:\nseries:\n  - { name: r, generate: flat }\n", "locations"),
    ],
)
def test_an_empty_yaml_block_is_a_message_not_a_traceback(
    tmp_path, capsys, body, missing
):
    """An empty `series:` loads as None, not as a missing key, so a default
    on .get() never fires and None reached the path resolver — a traceback
    before pydantic could say what was wrong with the file."""
    path = tmp_path / "s.yaml"
    path.write_text(
        "period: monthly\nn_total: 24\nseed: 1\n"
        + ("locations: { loc: { population: 100000 } }\n" if missing != "locations" else "")
        + body
    )
    code = main(["run", str(path), "-o", str(tmp_path / "out")])
    assert code == 1
    err = capsys.readouterr().err
    assert "Traceback" not in err
    assert missing in err


@pytest.mark.parametrize("params", ["", " nope", " [1, 2]"])
def test_a_malformed_params_block_on_from_csv_is_a_message(
    tmp_path, capsys, params
):
    """Only the from_csv path hit this: every other generator reached
    pydantic, which is why it looked like a non-issue at first.

    The resolver runs BEFORE validation, on whatever the YAML happened to
    contain, so it checks the shape instead of assuming it — an empty
    block is None rather than a missing key, and a malformed one can be
    any type at all.
    """
    path = tmp_path / "s.yaml"
    path.write_text(
        "period: monthly\nn_total: 24\nseed: 1\n"
        "locations: { loc: { population: 100000 } }\n"
        f"series:\n  - name: r\n    generate: from_csv\n    params:{params}\n"
    )
    code = main(["run", str(path), "-o", str(tmp_path / "out")])
    assert code == 1
    assert "Traceback" not in capsys.readouterr().err


@pytest.mark.parametrize("value", ["", " hello", " { a: 1 }"])
def test_a_malformed_series_block_is_a_message(tmp_path, capsys, value):
    """Anything that is not a list of entries belongs to pydantic, which
    names the field — the resolver must not trip over it first."""
    path = tmp_path / "s.yaml"
    path.write_text(
        "period: monthly\nn_total: 24\nseed: 1\n"
        "locations: { loc: { population: 100000 } }\n"
        f"series:{value}\n"
    )
    code = main(["run", str(path), "-o", str(tmp_path / "out")])
    assert code == 1
    err = capsys.readouterr().err
    assert "Traceback" not in err
    assert "series" in err


def test_the_bare_list_form_of_locations_still_works(tmp_path):
    """`locations: [a, b]` is documented shorthand for a scenario with no
    count series, so shape-checking must not reject it."""
    path = tmp_path / "s.yaml"
    path.write_text(
        "period: monthly\nn_total: 12\nseed: 1\nlocations: [a, b]\n"
        "series:\n  - { name: r, generate: flat, params: { level: 5.0 } }\n"
    )
    assert main(["run", str(path), "-o", str(tmp_path / "out")]) == 0


def test_a_scenario_reads_its_own_data_whatever_the_cwd(tmp_path, monkeypatch):
    """A relative from_csv path was resolved against the CURRENT directory
    first, so a file of the same name in the shell's cwd silently replaced
    the one the scenario ships with: the same scenario produced 999.0 run
    from one folder and 1.0 from another."""
    import pandas as pd

    def csv_at(folder, value):
        folder.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(
            {
                "time_period": [f"2000-{m:02d}" for m in range(1, 13)],
                "rain": [value] * 12,
            }
        ).to_csv(folder / "data.csv", index=False)

    project, elsewhere = tmp_path / "project", tmp_path / "elsewhere"
    csv_at(project, 1.0)
    csv_at(elsewhere, 999.0)
    (project / "s.yaml").write_text(
        "period: monthly\nn_total: 12\nseed: 1\nstart_period: 2000-01\n"
        "locations: { loc: { population: 100000 } }\n"
        "series:\n"
        "  - { name: rain, generate: from_csv, params: { file: data.csv, column: rain } }\n"
        "  - { name: disease_cases, counts: {}, depends_on: [{ series: rain, lag: 1 }] }\n"
    )

    monkeypatch.chdir(elsewhere)
    out = tmp_path / "out"
    assert main(["run", str(project / "s.yaml"), "-o", str(out)]) == 0
    rain = pd.read_csv(out / "simulated_data.csv")["rain"]
    assert rain.iloc[0] == 1.0, "read the cwd's data.csv instead of its own"


def test_a_failed_step_still_leaves_a_self_describing_folder(tmp_path):
    """metadata.json is written with the data, not after the fold report.
    The report re-runs the generators and can fail on its own, and a CSV
    with no sidecar is a dataset that cannot say what made it."""
    import dsl.cli.run as run_module

    path = write_scenario(tmp_path, base_scenario())
    out = tmp_path / "out"

    original = run_module.write_report

    def boom(*args, **kwargs):
        raise ValueError("report blew up")

    run_module.write_report = boom
    try:
        assert main(["run", str(path), "-o", str(out)]) == 1
    finally:
        run_module.write_report = original

    assert (out / "simulated_data.csv").is_file()
    assert (out / "metadata.json").is_file(), "data without its own sidecar"


@pytest.mark.parametrize("second", [["--plot", "--plot-format", "html"], []])
def test_a_run_leaves_only_the_plot_it_made(tmp_path, second):
    """Switching --plot-format, or dropping --plot, left the previous
    picture beside data it no longer describes."""
    path = write_scenario(tmp_path, base_scenario())
    out = tmp_path / "out"
    assert main(["run", str(path), "-o", str(out), "--plot",
                 "--plot-format", "png"]) == 0
    assert (out / "plot.png").is_file()

    assert main(["run", str(path), "-o", str(out), *second]) == 0
    assert not (out / "plot.png").exists()
    assert (out / "plot.html").is_file() is bool(second)


def test_a_failed_plot_removes_the_previous_one(tmp_path, capsys):
    """Under --watch the browser reloads plot.html after every run, so a
    plot left from an earlier save would be served as if it described the
    data just written."""
    import dsl.cli.run as run_module

    path = write_scenario(tmp_path, base_scenario())
    out = tmp_path / "out"
    assert main(["run", str(path), "-o", str(out), "--plot"]) == 0
    assert (out / "plot.html").is_file()

    original = run_module.plot_dataset

    def boom(*args, **kwargs):
        raise RuntimeError("kaleido: no chrome")

    run_module.plot_dataset = boom
    try:
        assert main(["run", str(path), "-o", str(out), "--plot"]) == 0
    finally:
        run_module.plot_dataset = original

    assert not (out / "plot.html").exists(), "stale plot left beside new data"
    assert "could not write the plot" in capsys.readouterr().err


def test_the_reload_script_goes_after_the_last_body(tmp_path):
    """plotly's own output can embed a </body> earlier in the document, and
    a script spliced in before the real end may not run. rfind returns -1
    when there is none, which would splice it before the final character."""
    from dsl.cli.watch import _inject_reload

    page = tmp_path / "plot.html"
    page.write_text("<html><body>a</body><div>x</div><body>b</body></html>")
    _inject_reload(page)
    html = page.read_text()
    assert html.index("__plot_version__") > html.rindex("<body>")

    bare = tmp_path / "bare.html"
    bare.write_text("<html>no body here</html>")
    _inject_reload(bare)
    assert bare.read_text().startswith("<html>no body here</html>")


def test_a_bare_metadata_path_names_the_run_it_came_from(tmp_path, monkeypatch):
    """`dsl run metadata.json` from inside the run folder gives a bare
    filename, whose .parent.name is "" — which named the output out/
    rather than out/<run>."""
    from dsl.cli.output import _resolve_out_dir

    run_dir = tmp_path / "myrun"
    run_dir.mkdir()
    (run_dir / "metadata.json").write_text("{}")
    monkeypatch.chdir(run_dir)
    assert _resolve_out_dir("metadata.json", None).name == "myrun"


def test_the_watch_loop_does_not_re_run_without_a_save(tmp_path):
    """The loop seeded last_mtime with float st_mtime while _changed
    compares nanoseconds, so the two never matched and --watch re-ran once
    at startup with nothing changed."""
    from dsl.cli.watch import _changed

    path = write_scenario(tmp_path, base_scenario())
    # Seeded exactly as _watch_loop seeds it.
    seeded = Path(path).stat().st_mtime_ns
    assert _changed(str(path), seeded)[0] is False


def test_a_failed_step_does_not_leave_the_old_plot(tmp_path):
    """Clearing plot.* after the data and report steps was not enough: a
    report that fails still leaves the previous picture beside new data."""
    import dsl.cli.run as run_module

    path = write_scenario(tmp_path, base_scenario())
    out = tmp_path / "out"
    assert main(["run", str(path), "-o", str(out), "--plot",
                 "--plot-format", "png"]) == 0
    assert (out / "plot.png").is_file()

    original = run_module.write_report
    run_module.write_report = lambda *a, **k: (_ for _ in ()).throw(
        ValueError("report blew up")
    )
    try:
        assert main(["run", str(path), "-o", str(out), "--plot",
                     "--plot-format", "png"]) == 1
    finally:
        run_module.write_report = original

    assert not (out / "plot.png").exists()


@pytest.mark.parametrize("exc", [IndexError("boom"), TypeError("bad"), RuntimeError("r")])
def test_any_failure_is_reported_rather_than_raised(tmp_path, capsys, exc):
    """_run_once's contract is "report the problem and return 1", and the
    callers depend on it: --watch keeps going so the author can fix the
    scenario and save again. Enumerating the types meant each new one ended
    a watch session with a traceback until someone hit it."""
    import dsl.cli.run as run_module

    path = write_scenario(tmp_path, base_scenario())
    original = run_module.write_report

    def boom(*args, **kwargs):
        raise exc

    run_module.write_report = boom
    try:
        assert main(["run", str(path), "-o", str(tmp_path / "out")]) == 1
    finally:
        run_module.write_report = original

    err = capsys.readouterr().err
    assert "Traceback" not in err
    assert "error:" in err


def test_the_first_mtime_read_tolerates_a_missing_file(tmp_path):
    """An editor saving by rename-and-replace makes the file vanish for a
    moment. _changed already tolerates that, but the watch loop's opening
    stat sat outside its handlers and would traceback. Checked through the
    same helper the loop uses, since _watch_loop itself never returns."""
    import dsl.cli.watch as watch_module

    source = inspect.getsource(watch_module._watch_loop)
    assert "except FileNotFoundError" in source, "the opening stat is unguarded"

    # And the behaviour it falls back to: a sentinel that reads as changed,
    # so the first save is never missed.
    assert watch_module._changed(str(tmp_path / "gone.yaml"), 0) == (False, 0)
    real = tmp_path / "s.yaml"
    real.write_text("a")
    assert watch_module._changed(str(real), 0)[0] is True


def test_a_users_own_plot_files_are_not_deleted(tmp_path, monkeypatch):
    """Clearing stale plots by globbing plot.* also matched a user's own
    plot.py or plot.csv under `-o .`, and deleted them before writing
    anything. The names this tool writes are known, so it deletes those."""
    path = write_scenario(tmp_path, base_scenario())
    (tmp_path / "plot.py").write_text("import matplotlib")
    (tmp_path / "plot.csv").write_text("x,y")

    monkeypatch.chdir(tmp_path)
    assert main(["run", str(path), "-o", "."]) == 0

    assert (tmp_path / "plot.py").read_text() == "import matplotlib"
    assert (tmp_path / "plot.csv").read_text() == "x,y"


def test_the_plot_names_cover_every_accepted_format(tmp_path):
    """The hand-written list had fallen behind on jpg and jpeg, so those
    were neither cleared as stale nor protected in a run folder."""
    from dsl.cli.output import _PLOT_FORMATS
    from dsl.cli.run import _PLOT_NAMES

    for fmt in _PLOT_FORMATS:
        assert f"plot.{fmt}" in _PLOT_NAMES, fmt


def test_a_stale_plot_of_another_format_is_still_replaced(tmp_path):
    """Deleting by name must not stop the cleanup working."""
    path = write_scenario(tmp_path, base_scenario())
    out = tmp_path / "out"
    assert main(["run", str(path), "-o", str(out), "--plot",
                 "--plot-format", "png"]) == 0
    assert main(["run", str(path), "-o", str(out), "--plot",
                 "--plot-format", "html"]) == 0

    assert (out / "plot.html").is_file()
    assert not (out / "plot.png").exists()
