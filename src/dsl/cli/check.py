"""`dsl check` and `dsl test`: what a scenario plants, and what models make of it.

Check runs the scenario for real, into a folder that is thrown away. So it
says exactly what `dsl run` would, with no second set of rules to keep in
step.
"""
import argparse
import contextlib
import io
import json
import math
import sys
import tempfile
from pathlib import Path

import pandas as pd

from dsl.cli.chap import ask, load_models
from dsl.cli.run import _SWEEP_INDEX_NAME, _run_once, _run_sweep
from dsl.cli.scenario import _load_scenario_dict
from dsl.cli.sweep import has_sweep
from dsl.core.config.schema import TransformSpec, _transform_lag

# Below this a probe's truth counts as flat; the same limit as in chap.py.
_FLAT = 0.01


def _generate(scenario: str, out_dir: Path, discard_answers: bool = False) -> int:
    """`dsl run`, without a line per dataset. Errors and warnings still show."""
    try:
        swept = has_sweep(_load_scenario_dict(scenario))
    except (FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    with contextlib.redirect_stdout(io.StringIO()):
        if not swept:
            return _run_once(
                scenario, out_dir, False, "html", discard_answers=discard_answers
            )
        return _run_sweep(
            argparse.Namespace(
                scenario=scenario, plot=False, plot_format="html", watch=False,
                discard_answers=discard_answers,
            ),
            out_dir,
        )


def _planted(out_dir: Path) -> pd.DataFrame:
    """The largest effect of every probe in a run or sweep, from its truth.

    Returns:
        One row per dataset, probe, series and location: the swept values,
        ``effect`` (times as many cases) and ``after`` (periods after the
        event; None where the truth is flat).
    """
    index = out_dir / _SWEEP_INDEX_NAME
    runs = json.loads(index.read_text())["runs"] if index.exists() else [
        {"dir": ".", "params": {}}
    ]
    rows = []
    for run in runs:
        for path in sorted((out_dir / run["dir"]).glob("probes/*/probe.json")):
            for series, places in json.loads(path.read_text())["truth"].items():
                for location, truth in places.items():
                    logs = [math.log(a / b) for a, b in zip(truth["A"], truth["B"])]
                    peak = max(range(len(logs)), key=lambda i: abs(logs[i]))
                    flat = abs(logs[peak]) <= _FLAT
                    rows.append({
                        **run["params"], "probe": path.parent.name,
                        "series": series, "location": location,
                        "effect": 1.0 if flat else math.exp(logs[peak]),
                        "after": None if flat else peak + 1,
                    })
    return pd.DataFrame(rows)


def _links(out_dir: Path) -> list[str]:
    """What drives what in a run or sweep, and how many periods later.

    Returns:
        One line per link, with every delay a sweep gives it.
        Example: ["rainfall -> disease_cases, 1 or 2 periods later"]
    """
    links: dict[str, set[int]] = {}
    for path in sorted(out_dir.rglob("metadata.json")):
        for spec in json.loads(path.read_text())["scenario"]["series"]:
            for event, effect in spec["events"].items():
                delay = effect["delay"] or 0
                # A range is drawn per firing, so any delay in it can happen.
                delays = [delay] if isinstance(delay, int) else range(
                    int(delay["min"]), int(delay["max"]) + 1)
                links.setdefault(f"{event} -> {spec['name']}", set()).update(delays)
            for dep in spec["depends_on"]:
                if dep["weight"] == 0:
                    continue  # a decoy or a control: it moves nothing
                spread = _transform_lag([TransformSpec(**tf) for tf in dep["transforms"]])
                links.setdefault(f"{dep['series']} -> {spec['name']}", set()).update(
                    range(dep["lag"], dep["lag"] + spread + 1))
    lines = []
    for link, delays in links.items():
        *most, last = [str(d) for d in sorted(delays)]
        shown = f"{', '.join(most)} or {last}" if most else last
        when = "in the same period" if delays == {0} else (
            f"{shown} period{'' if delays == {1} else 's'} later")
        lines.append(f"{link}, {when}")
    return lines


def _span(values: pd.Series, form: str) -> str:
    """'3.0', or '2.1-3.4' when the repeats differ."""
    low, high = format(values.min(), form), format(values.max(), form)
    return low if low == high else f"{low}-{high}"


def _describe(out_dir: Path, effects: bool = True) -> str:
    """What is in a run or sweep: how many datasets, and what each setting plants.

    ``effects=False`` leaves out the table of effects, for `dsl test`, whose
    own table shows them next to the answers.
    """
    index = out_dir / _SWEEP_INDEX_NAME
    lines = ["1 dataset"]
    if index.exists():
        params = pd.DataFrame([r["params"] for r in json.loads(index.read_text())["runs"]])
        counts = " x ".join(f"{params[c].nunique()} {c}" for c in params)
        lines = [f"{len(params)} datasets ({counts})"]
    planted = _planted(out_dir)
    if planted.empty:
        if effects:
            lines += _links(out_dir)
        lines.append(
            "No probes, so there is nothing to ask a model. "
            "To test one, start from: dsl new --template effect"
        )
        return "\n".join(lines)
    keys = [c for c in planted if c not in ("seed", "location", "effect", "after")]
    keys = [k for k in keys if k == "probe" or planted[k].nunique() > 1]
    rows = []
    for key, g in planted.groupby(keys, dropna=False):
        hit = g[g.after.notna()]
        what = "no effect (control)"
        if len(hit):
            after = _span(hit.after.astype(int), "d")
            what = f"{_span(hit.effect, '.2f')}x cases, {after} periods after"
            if len(hit) < len(g):
                what += f" (in {len(hit)} of {len(g)})"
        rows.append({**dict(zip(keys, key)), "planted": what})
    if effects:
        lines.append(pd.DataFrame(rows).to_string(index=False))
    if planted.after.notna().all():
        lines.append(
            "note: no control. Without a setting that plants nothing (ratio 1.0), "
            "you cannot see\n      whether a model invents an effect."
        )
    return "\n".join(lines)


def check(scenario: str) -> int:
    """Say what ``dsl run`` would make of a scenario, and write nothing.

    Args:
        scenario: Path to the scenario YAML.

    Returns:
        Exit code: 0 if it would run, 1 if not.
    """
    with tempfile.TemporaryDirectory() as folder:
        code = _generate(scenario, Path(folder))
        if code == 0:
            print(_describe(Path(folder)))
    return code


def test(args: argparse.Namespace) -> int:
    """Generate a scenario's data, ask the models its probes, print the scores.

    The folder is the same every time, so running it again continues an
    interrupted test: answers to unchanged probes are kept.

    Args:
        args: Parsed CLI args (scenario, out_dir, discard_answers and the
            options from ``chap.add_arguments``).

    Returns:
        Exit code: 0 if every model answered, 1 otherwise.
    """
    # First, so a wrong model path is said before anything is generated.
    models, names = load_models(args.models, args.only)
    source = Path(args.scenario)
    if source.is_dir():
        if args.out_dir or args.discard_answers:
            print(
                "error: -o and --discard-answers are for a scenario file; a "
                "folder is used as it is.", file=sys.stderr,
            )
            return 1
        data = source
    else:
        data = args.out_dir or Path("out") / source.stem
        code = _generate(args.scenario, data, args.discard_answers)
        if code != 0:
            return code
        print(f"Generated {data}/")
    print(_describe(data, effects=False), flush=True)
    return ask(data, models, names, args.par, args.score_at)
