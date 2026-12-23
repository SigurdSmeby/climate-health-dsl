"""Ask CHAP models the probe questions a DSL scenario wrote, and score the answers.

`dsl run` writes, for every `probes:` entry, a dataset pair A/B (with and
without one event) and the noise-free truth of what that event does. This
runs each model on both with `chap eval`, trained up to the probed period,
and compares the forecast difference with the truth.

Used by `dsl test`, and by tools/chap_probe.py on data that is already there.

models.yaml:
    ewars:
      path: ~/Repos/ewars_template
      config: { additional_continuous_covariates: [rainfall],
                user_option_values: { n_lags: 3, precision: 0.01 } }
    neural:
      path: ~/Repos/auto_regressive_monthly_v2
      max_horizon: 3                       # forecasts at most 3 periods
      noise_columns: { mean_temperature: 25 }   # required column, filled with N(25, 1)

Writes results.html, a page to look at the answers in, and data/probe_results.csv, one row per dataset, probe, model, location and
horizon, and data/probe_summary.csv, one row per dataset, probe, model and
location:

    horizon   the month `reported` and `truth` are read at: where the truth
              moves most. A control has no such month (its truth is flat), so
              it is read where the same probe's planted runs in the sweep are.
              With none to borrow from, pass --score-at.
    reported  forecast A / forecast B: the effect the model forecasts
    truth     expected A / expected B: the effect the scenario planted
    capture   how much of the planted effect the model forecast, over the
              whole window: 100 is all of it, 0 none. With one affected month
              it is 100 * log(reported) / log(truth).

Each answer is saved under probes/<name>/results/ with what made it: the
model's settings, its git commit, the CHAP version and a hash of the data. An
interrupted run picks up where it stopped, and an answer made with other
settings, model code or data is run again instead of reused.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from dsl.cli.report import REPORT_NAME, is_our_page, write_results_page
from dsl.core.config.schema import is_file_name
from dsl.generators.from_csv import AS_TEXT


def _is_remote(path: str) -> bool:
    return "://" in path or path.startswith("builtin:")


def model_path(model: dict) -> str:
    """The path as `chap eval` wants it: URLs and builtin: names untouched."""
    path = str(model["path"])
    return path if _is_remote(path) else str(Path(path).expanduser())


def _absolute(path: str, folder: Path) -> str:
    """A model's path from any folder, since `chap eval` runs in its own.

    A relative one is looked for beside models.yaml first, then from here.
    """
    if _is_remote(path) or Path(path).expanduser().is_absolute():
        return path
    beside = folder / path
    return os.path.abspath(beside if beside.exists() else path)


def _output(*command: str) -> str | None:
    """What a command prints, or None if it fails or does not exist."""
    try:
        done = subprocess.run(command, capture_output=True, text=True, check=False)
    except OSError:
        return None
    return done.stdout.strip() if done.returncode == 0 else None


def model_code(model: dict) -> str | None:
    """The model's git commit, plus a hash of uncommitted edits if it has any."""
    path = model_path(model)
    commit = _output("git", "-C", path, "rev-parse", "HEAD")
    if commit is None:
        return None
    edits = _output("git", "-C", path, "diff", "HEAD", "--", ".")
    return f"{commit}+{hashlib.sha256(edits.encode()).hexdigest()[:12]}" if edits else commit


def question(probe_dir: Path, model: dict) -> dict:
    """Everything that decides a model's answer. A change in any means: ask again."""
    data = hashlib.sha256()
    for world in "AB":
        data.update((probe_dir / world / "data.csv").read_bytes())
    asked = json.loads((probe_dir / "probe.json").read_text())["horizon"]
    # Several columns used to get the same noise; answers from then do not hold.
    fixed = {"noise": "one draw per column"} if len(model.get("noise_columns") or {}) > 1 else {}
    return {"config": model.get("config"), "noise_columns": model.get("noise_columns"), **fixed,
            "horizon": min(asked, model.get("max_horizon", asked)),
            "model_path": model_path(model), "model_code": model.get("code"),
            "data": data.hexdigest()}


def _complete(answer: dict) -> bool:
    """Does an answer have a number for every location and month?"""
    return all(math.isfinite(value) for world in "AB"
               for forecast in answer.get(world, {}).values() for value in forecast)


def outdated(probe_dir: Path, name: str, model: dict) -> list[str]:
    """What has changed since this answer was saved; empty if it still holds.

    Answers from before this was recorded cannot be checked, and are trusted.
    """
    answer = json.loads((probe_dir / "results" / f"{name}.json").read_text())
    if not _complete(answer):
        return ["forecast not complete"]
    saved = answer.get("made_with")
    if saved is None:
        return []
    return [f"{key} changed" for key, value in question(probe_dir, model).items() if saved.get(key) != value]


def forecast(model: dict, csv: Path, drop: int, horizon: int, work: Path) -> dict[str, list[float]]:
    """Median forecast per location for horizons 1..horizon.

    The CSV ends with the probe's forecast window; ``drop`` trailing rows per
    location are cut when the model forecasts fewer periods than the probe asks.
    """
    import xarray as xr  # only needed to read CHAP's answer, not to score it

    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    df = pd.read_csv(csv, converters=AS_TEXT)
    df = df[df.groupby("location").cumcount(ascending=False) >= drop]
    # Same seed for A and B, so the columns cannot explain a difference.
    noise = np.random.default_rng(0)
    for column, mean in (model.get("noise_columns") or {}).items():
        df[column] = mean + noise.normal(0, 1, len(df))
    df.to_csv(work / "data.csv", index=False)
    # CHAP would read the code "0301" as 301, and "NA" as missing. Names that
    # do not survive that get a prefix, taken off the answer again below.
    names, prefix = df["location"].tolist(), ""
    if pd.read_csv(work / "data.csv")["location"].astype(str).tolist() != names:
        prefix = "loc_"
        df.assign(location=prefix + df["location"]).to_csv(work / "data.csv", index=False)
    (work / "config.yaml").write_text(yaml.safe_dump(model.get("config") or {"user_option_values": {}}))
    result = subprocess.run(
        ["chap", "eval", model_path(model), "data.csv", "eval.nc",
         "--backtest-params.n-periods", str(horizon), "--backtest-params.n-splits", "1",
         "--model-configuration-yaml", "config.yaml"],
        cwd=work, capture_output=True, text=True, timeout=7200, check=False,
    )
    if result.returncode or not (work / "eval.nc").exists():
        raise RuntimeError((result.stdout + result.stderr)[-1500:])
    with xr.open_dataset(work / "eval.nc") as ds:
        out = {name.removeprefix(prefix): values
               for name, values in medians(ds.forecast, horizon).items()}
    shutil.rmtree(work)
    return out


def medians(forecast, horizon: int) -> dict[str, list[float]]:
    """The median forecast per location and horizon, from CHAP's eval file.

    We ask for one split. CHAP 2.6 stores it by month, so horizon h exists only
    in month h, the diagonal. Newer versions (seen in 2.9) store it by split.
    """
    by_split = "split" in forecast.dims
    first = "split" if by_split else "time_period"
    return {str(loc): [
        float(np.median(forecast.sel(location=loc).isel(
            {first: 0 if by_split else h, "horizon_distance": h})))
        for h in range(horizon)] for loc in forecast.location.values}


def answer(job: tuple[Path, str, dict]) -> tuple[str, str]:
    """Run one model on one probe's A and B, caching the result."""
    probe_dir, name, model = job
    cached = probe_dir / "results" / f"{name}.json"
    if cached.exists() and not outdated(probe_dir, name, model):
        return str(probe_dir), "cached"
    started = time.time()
    probe = json.loads((probe_dir / "probe.json").read_text())
    asked = question(probe_dir, model)
    horizon = asked["horizon"]
    work = probe_dir / "work" / name
    drop = probe["horizon"] - horizon
    a = forecast(model, probe_dir / "A/data.csv", drop, horizon, work / "A")
    b = forecast(model, probe_dir / "B/data.csv", drop, horizon, work / "B")
    if not _complete({"A": a, "B": b}):
        raise RuntimeError("the model ran, but its forecast has empty values")
    # Only this model's folder: another model may be at work beside it.
    shutil.rmtree(work, ignore_errors=True)
    cached.parent.mkdir(exist_ok=True)
    tmp = cached.with_suffix(".tmp")
    tmp.write_text(json.dumps({"A": a, "B": b, "made_with": {**asked, "chap": model.get("chap")}}))
    tmp.rename(cached)
    return str(probe_dir), f"{name} {time.time() - started:.0f}s"


def _safe(job):
    try:
        return job, *answer(job)
    except Exception as exc:  # noqa: BLE001 -- one failing model run must not stop the rest
        return job, str(job[0]), f"FAILED {type(exc).__name__}: {str(exc)[-400:]}"


def run_all(jobs: list, par: int) -> int:
    """Run jobs in separate processes (HDF5 is not thread-safe), retrying failures twice."""
    live = sys.stdout.isatty()   # a log file gets a line per job instead
    for attempt in range(3):
        failed, done, started = [], 0, time.time()
        try:
            with ProcessPoolExecutor(par) as pool:
                for done, (job, where, status) in enumerate(pool.map(_safe, jobs), 1):
                    eta = time.strftime("%H:%M", time.localtime(
                        started + (time.time() - started) * len(jobs) / done))
                    bad = status.startswith("FAILED")
                    if bad:
                        failed.append(job)
                    if live and not bad:
                        # One line that rewrites itself; \033[K clears what was longer.
                        print(f"\r[{done}/{len(jobs)}] done, finished around {eta}\033[K",
                              end="", flush=True)
                    else:
                        print("\r\033[K" if live else "", time.strftime("%H:%M:%S"),
                              f" [{done}/{len(jobs)}] ETA {eta} {where} {status}", sep="", flush=True)
        except BrokenProcessPool:
            failed += jobs[done:]
        if live:
            print()
        if not failed:
            return 0
        print(f"attempt {attempt + 1}: {len(failed)} failed, retrying", flush=True)
        jobs = failed
    return len(failed)


# Columns of the two CSVs. A swept field with one of these names, such as a
# probe's `horizon`, is written as `swept_horizon`.
_COLUMNS = {"dataset", "probe", "model", "series", "location", "horizon", "forecast_A",
            "forecast_B", "truth_A", "truth_B", "log_reported", "log_truth", "reported",
            "truth", "capture", "largest_reported"}

# The column CHAP models forecast.
_TARGET = "disease_cases"


def collect(data: Path, models: dict) -> pd.DataFrame:
    """Every saved answer next to its truth and its sweep values, one row per horizon.

    All models with answers are included, not only those just run. An answer
    that ``models`` shows to be outdated is left out.
    """
    index = data / "sweep.json"
    params = {r["dir"]: {**{f"swept_{k}" if k in _COLUMNS else k: v
                            for k, v in r["params"].items()}, "seed": r["seed"]}
              for r in json.loads(index.read_text())["runs"]} if index.exists() else {}
    rows = []
    for probe_file in sorted(data.glob("**/probes/*/probe.json")):
        probe_dir = probe_file.parent
        dataset = probe_dir.parent.parent.relative_to(data).as_posix()
        truth = json.loads(probe_file.read_text())["truth"]
        # With two diseases, the forecast answers for the target only.
        truth = {_TARGET: truth[_TARGET]} if _TARGET in truth else truth
        for cached in sorted(probe_dir.glob("results/*.json")):
            name = cached.stem
            if name in models and outdated(probe_dir, name, models[name]):
                continue
            got = json.loads(cached.read_text())
            if not _complete(got):
                continue
            for series, by_location in truth.items():
                for location, expected in by_location.items():
                    for h, (fa, fb) in enumerate(zip(got["A"][location], got["B"][location])):
                        rows.append({"dataset": dataset, **params.get(dataset, {}),
                                     "probe": probe_dir.name, "model": name, "series": series,
                                     "location": location, "horizon": h + 1,
                                     "forecast_A": fa, "forecast_B": fb,
                                     "truth_A": expected["A"][h], "truth_B": expected["B"][h]})
    return pd.DataFrame(rows)


def summarise(long: pd.DataFrame, score_at: int | None = None) -> pd.DataFrame:
    """Score each answer over the window, and read it at one horizon.

    A flat truth has no horizon of its own. Reading it at horizon 1 hid false
    effects, since a model puts them at the lag it learned; so a control
    borrows the horizon of the planted runs of the same probe and series, and
    among them those swept to the most similar settings: with `lag` swept, a
    control at lag 5 is read where the effect at lag 5 lands.

    Args:
        long: One row per horizon, from ``collect``.
        score_at: Read every answer at this horizon instead.
    """
    long = long.assign(
        log_reported=np.log(np.maximum(long.forecast_A, .5) / np.maximum(long.forecast_B, .5)),
        log_truth=np.log(long.truth_A / long.truth_B))
    keys = [c for c in long.columns if c not in
            ("horizon", "forecast_A", "forecast_B", "truth_A", "truth_B", "log_reported", "log_truth")]
    groups = [(dict(zip(keys, key)), g.set_index("horizon"))
              for key, g in long.groupby(keys, dropna=False, sort=False)]
    swept = [k for k in keys if k not in ("dataset", "seed", "probe", "model", "series", "location")]
    # Where each planted answer's truth moves most, and how often per setting.
    peaks, usual = [], {}
    for row, g in groups:
        size = g.log_truth.abs()
        peak = int(size.idxmax()) if size.max() > 0.01 else None
        peaks.append(peak)
        if peak is not None:
            settings = usual.setdefault((row["probe"], row["series"]), {})
            settings.setdefault(tuple(row[k] for k in swept), []).append(peak)

    def borrow(row: dict) -> int | None:
        settings = usual.get((row["probe"], row["series"]))
        if not settings:
            return None
        alike = {s: sum(row[k] == v for k, v in zip(swept, s)) for s in settings}
        closest = [h for s, found in settings.items() if alike[s] == max(alike.values()) for h in found]
        return max(sorted(set(closest)), key=closest.count)

    out = []
    for (row, g), peak in zip(groups, peaks):
        at = score_at or peak or borrow(row)
        seen = at in g.index   # False too for a model that forecasts fewer months
        lt, lr = g.log_truth, g.log_reported
        out.append({**row, "horizon": at if seen else np.nan,
                    "reported": math.exp(lr[at]) if seen else np.nan,
                    "truth": math.exp(lt[at]) if seen else np.nan,
                    # Undefined where nothing was planted: `reported` says
                    # whether the model reacted anyway.
                    "capture": 100 * (lr * lt).sum() / (lt ** 2).sum() if peak else np.nan,
                    "largest_reported": math.exp(lr[lr.abs().idxmax()])})
    return pd.DataFrame(out)


def table(summary: pd.DataFrame) -> str:
    """One row per setting and model, over the repeats (seeds and locations)."""
    scores = {"dataset", "seed", "location", "horizon", "reported", "truth", "capture",
              "largest_reported"}
    keys = [c for c in summary.columns if c not in scores]
    # A column that never varies only widens the table. The model always shows.
    keys = [k for k in keys if k == "model" or summary[k].nunique(dropna=False) > 1]
    def x(value: float) -> str:
        return "-" if np.isnan(value) else f"{value:.2f}x"

    rows = []
    for key, g in summary.groupby(keys, dropna=False):
        planted = g[g.capture.notna()]
        close = planted.capture.between(50, 150).sum()
        rows.append({**dict(zip(keys, key)),
                     "planted": x(g.truth.median()) if len(planted) else "none",
                     "model says": x(g.reported.median()),
                     "lowest": x(g.reported.min()), "highest": x(g.reported.max()),
                     "found": f"{close} of {len(planted)}" if len(planted) else "-"})
    return pd.DataFrame(rows).to_string(index=False, na_rep="-")


def add_arguments(parser: argparse.ArgumentParser) -> None:
    """The options about models, shared by `dsl test` and tools/chap_probe.py."""
    parser.add_argument("--models", type=Path, required=True, help="models.yaml: which models to ask")
    parser.add_argument("--only", help="comma-separated model names from models.yaml")
    parser.add_argument("--par", type=int, default=4, help="model runs at once (default: 4)")
    parser.add_argument("--score-at", type=int, metavar="H",
                        help="read every answer at this horizon (default: where the truth moves most)")


def load_models(path: Path, only: str | None) -> tuple[dict, list[str]]:
    """Every model in models.yaml, and the names to run.

    Exits with a message if anything is missing that would stop them all:
    called before data is generated, so a typo costs nothing.
    """
    if not path.is_file():
        sys.exit(f"error: no such file: {path}")
    try:
        models = yaml.safe_load(path.read_text())
    except yaml.YAMLError as exc:
        sys.exit(f"error: {path} is not valid YAML: {exc}")
    if not isinstance(models, dict) or not models:
        sys.exit(f"error: {path} names no models; write 'name: {{ path: ... }}'")
    pathless = [n for n, m in models.items() if not isinstance(m, dict) or "path" not in m]
    if pathless:
        sys.exit(f"error: these models in {path} need a 'path': {pathless}")
    unusable = [n for n in models if not is_file_name(str(n))]
    if unusable:
        sys.exit(f"error: a model's answers are saved under its name in {path}, so the name must "
                 f"not be empty, start with a dot, or hold / or \\: {unusable}")
    models = {n: {**m, "path": _absolute(str(m["path"]), path.parent)} for n, m in models.items()}
    names = [n.strip() for n in only.split(",")] if only else list(models)
    unknown = set(names) - set(models)
    if unknown:
        sys.exit(f"error: {sorted(unknown)} not in {path}")
    if shutil.which("chap") is None:
        sys.exit("error: the `chap` command was not found; is chap-core installed?")
    if any(importlib.util.find_spec(m) is None for m in ("xarray", "netCDF4")):
        sys.exit("error: reading CHAP's answers needs two more packages: uv pip install -e '.[chap]'")
    missing = [f"{n}: {model_path(models[n])}" for n in names
               if not _is_remote(model_path(models[n]))
               and not Path(model_path(models[n])).exists()]
    if missing:
        sys.exit(f"error: no model at this path in {path}\n  " + "\n  ".join(missing))
    # Looked up once, not once per job.
    version = _output("chap", "--version")
    return {n: {**m, "code": model_code(m), "chap": version} for n, m in models.items()}, names


def ask(data: Path, models: dict, names: list[str], par: int, score_at: int | None) -> int:
    """Ask the models every probe under ``data``, score the answers, print the table."""
    probes = sorted({p.parent for p in data.glob("**/probes/*/probe.json")})
    if not probes:
        sys.exit(f"error: no probes under {data}; add a `probes:` block to the scenario")

    page = data / REPORT_NAME
    if page.exists() and not is_our_page(page):
        sys.exit(f"error: {page} was not written by this tool, and the results page goes there; move it first")

    unchecked = 0
    for name, model in models.items():
        saved = [p for p in probes if (p / "results" / f"{name}.json").exists()]
        unchecked += sum("made_with" not in json.loads((p / "results" / f"{name}.json").read_text())
                         for p in saved)
        changes = [c for p in saved if (c := outdated(p, name, model))]
        if changes:
            what = ", ".join(sorted({key for c in changes for key in c}))
            then = "running them again" if name in names else f"left out; add {name} to --only to run them again"
            print(f"{name}: {len(changes)} saved answers are outdated ({what}), {then}")
    if unchecked:
        print(f"note: {unchecked} saved answers do not say what made them, so they are used as they are. "
              "Delete their results/ folders to run them again.")

    asked = [(p, n, models[n]) for n in names for p in probes]
    jobs = [(p, n, m) for p, n, m in asked
            if not (p / "results" / f"{n}.json").exists() or outdated(p, n, m)]
    print(f"{len(asked)} answers needed: {len(asked) - len(jobs)} already saved, {len(jobs)} to run", flush=True)
    failed = run_all(jobs, par) if jobs else 0

    long = collect(data, models)
    if long.empty:
        sys.exit("error: no model gave an answer, so there is nothing to score; see the failures above")
    long.to_csv(data / "probe_results.csv", index=False)
    summary = summarise(long, score_at)
    summary.to_csv(data / "probe_summary.csv", index=False)
    if summary.horizon.isna().any():
        print(f"warning: {summary.horizon.isna().sum()} answers have no 'reported': nothing was planted "
              "there, or the model forecasts too few months. Pass --score-at with the month to read.")
    print(f"\n{table(summary)}\n")
    print("planted     how many times as many cases the event really gave\n"
          "model says  the model's middle answer, then its lowest and highest\n"
          "found       answers that caught 50-150% of the effect\n"
          "Start with the rows where nothing was planted: the model should say about 1x there.\n")
    page = write_results_page(data, long, summary)
    print(f"wrote {data / 'probe_results.csv'} and probe_summary.csv; {failed} failed")
    print(f"open {page} to look closer")
    return 1 if failed else 0

