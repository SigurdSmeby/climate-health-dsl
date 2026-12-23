"""The results page `dsl test` writes: one HTML file that shows a whole sweep.

The page is `report.html` with the numbers put into it. It needs no server
and no network, so it can be mailed or archived as it is.
"""
import json
import math
from pathlib import Path

import pandas as pd

from dsl.generators.from_csv import AS_TEXT

REPORT_NAME = "results.html"

# Columns of probe_summary.csv that are not something the scenario swept.
_NOT_SWEPT = {"dataset", "seed", "probe", "model", "series", "location", "horizon",
              "reported", "truth", "capture", "largest_reported"}


# Only a page this tool wrote has its data in a block like this.
_OUR_MARK = '<script type="application/json" id="data">{"title":'


def is_our_page(path: Path) -> bool:
    """Did ``dsl test`` write this ``results.html``, or is it the user's own?"""
    return path.is_file() and _OUR_MARK in path.read_text(encoding="utf-8", errors="replace")


def _short(value: float) -> float | None:
    """Five digits are plenty to draw; NaN has no place in JSON."""
    return None if pd.isna(value) or math.isinf(value) else float(f"{value:.5g}")


def _plain(value):
    """A swept value as JSON can hold it: numpy numbers unwrapped, NaN as null."""
    if pd.isna(value):
        return None
    return value.item() if hasattr(value, "item") else value


def _worlds(data: Path, asked: pd.DataFrame) -> tuple[dict, list]:
    """What the models saw in world A, per dataset, probe and location.

    The period labels are the same in most datasets, so each distinct list is
    stored once and pointed at.
    """
    worlds, periods = {}, []
    for dataset, probe in asked[["dataset", "probe"]].drop_duplicates().itertuples(index=False):
        folder = data / dataset / "probes" / probe
        spec = json.loads((folder / "probe.json").read_text())
        for location, rows in pd.read_csv(folder / "A/data.csv", converters=AS_TEXT).groupby("location"):
            labels = rows.time_period.astype(str).tolist()
            if labels not in periods:
                periods.append(labels)
            columns = rows.drop(columns=["time_period", "location", "population"], errors="ignore")
            worlds[f"{dataset}|{probe}|{location}"] = {
                "periods": periods.index(labels),
                "at": labels.index(str(spec["last_training_period"])),
                "event": spec["event"],
                "columns": {c: [_short(v) for v in columns[c]]
                            for c in columns.select_dtypes("number")},
            }
    return worlds, periods


def write_results_page(data: Path, long: pd.DataFrame, summary: pd.DataFrame) -> Path:
    """Write ``results.html`` into a run or sweep folder.

    Args:
        data: The folder `dsl run` wrote.
        long: One row per answer and horizon, from ``chap.collect``.
        summary: One row per answer, from ``chap.summarise``.

    Returns:
        The path of the page.
    """
    identity = ["dataset", "probe", "model", "series", "location"]
    curves = {key: g.sort_values("horizon") for key, g in long.groupby(identity)}
    settings = [c for c in summary if c not in _NOT_SWEPT and summary[c].nunique(dropna=False) > 1]
    answers = []
    for row in summary.to_dict("records"):
        curve = curves[tuple(row[k] for k in identity)]
        answers.append({
            **{k: str(row[k]) for k in identity},
            "setting": [_plain(row[k]) for k in settings],
            "at": None if pd.isna(row["horizon"]) else int(row["horizon"]),
            **{k: _short(row[k]) for k in ("reported", "truth", "capture")},
            **{k: [_short(v) for v in curve[k]]
               for k in ("forecast_A", "forecast_B", "truth_A", "truth_B")},
        })
    worlds, periods = _worlds(data, summary)
    content = json.dumps({
        "title": data.resolve().name, "settings": settings, "answers": answers,
        "worlds": worlds, "periods": periods,
    }, allow_nan=False, separators=(",", ":"))
    page = Path(__file__).with_name("report.html").read_text(encoding="utf-8")
    out = data / REPORT_NAME
    # A name holding "</script>" must not end the block it sits in.
    out.write_text(page.replace("__DATA__", content.replace("<", "\\u003c")), encoding="utf-8")
    return out
