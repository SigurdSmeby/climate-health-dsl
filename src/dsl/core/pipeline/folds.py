"""Describe what each cross-validation fold actually contains.

Splitting a dataset raises a question the split itself cannot answer: does
every fold still test what the scenario planted? A fold whose test half holds
no outbreak cannot measure outbreak recovery, however well the model scores.

This module counts the planted features — seasonal peaks, outbreak shocks,
declared events — on each side of every fold, and flags the folds that come up
empty. The counts come from the generators' own reports rather than from
detecting spikes in the output, so they are exact.
"""
import json
from collections import defaultdict
from pathlib import Path

import pandas as pd

from dsl.core.config.schema import ScenarioConfig
from dsl.core.pipeline.engine import series_events

REPORT_MD = "report.md"
REPORT_JSON = "report.json"


def evaluation_boundary(config: ScenarioConfig) -> int | None:
    """The period where the first fold starts being evaluated.

    What a chart should mark, so a reader sees which part of the series a
    model is scored on. Only a time split has such a period at all: holding a
    location out divides the data sideways, with every period on both sides.

    Args:
        config: The validated scenario configuration.

    Returns:
        The first test period of fold 0, or None when the scenario has no
        split, splits by location, or uses the blocked scheme — which
        tests every period in some fold, so no single period divides the
        series. For an expanding split this also happens to be the size of
        fold 0's training set.

    Errors Caught (raised to caller):
        ValueError: If the split is invalid (already rejected at parse time).
    """
    if config.split is None or config.split.kind != "time":
        return None
    # A blocked split reserves nothing: fold 0's test block starts at period
    # 0, so the line would sit on the axis edge and mark nothing. There is
    # no single boundary to draw when every period is tested in some fold.
    if config.split.scheme == "blocked":
        return None
    folds = config.folds()
    return folds[0].test_periods[0] if folds else None


def build_report(config: ScenarioConfig, df: pd.DataFrame) -> dict | None:
    """Summarise every fold: size, coverage, missing values, planted features.

    Args:
        config: The validated scenario configuration.
        df: The generated dataset, as written to simulated_data.csv.

    Returns:
        A dict describing the split and one entry per fold, or None when the
        scenario declares no split. Machine-readable: the markdown report is
        rendered from exactly this.

    Errors Caught (raised to caller):
        KeyError: If a generator name is not registered.
    """
    folds = config.folds()
    if not folds:
        return None

    events = series_events(config)
    labels = _period_labels(df)
    count_columns = [spec.name for spec in config.series if spec.counts]
    # Once per report rather than once per feature per fold per side.
    collisions = _collisions(events)
    shared = {
        (event["series"], _kind_label(event, collisions))
        for event in events if _is_shared(event)
    }

    entries = []
    for fold in folds:
        entry = {
            "index": fold.index,
            "train": _side(
                df, labels, events, fold.train_periods, fold.train_locations,
                count_columns, collisions,
            ),
            "test": _side(
                df, labels, events, fold.test_periods, fold.test_locations,
                count_columns, collisions,
            ),
        }
        entry["summary"] = _summary(entry, shared)
        entries.append(entry)

    report = {
        "split": {
            "kind": config.split.kind,
            "k": len(folds),
            "scheme": config.split.scheme,
        },
        # A delayed event is reported once per location it lands in.
        "total_events": len({
            (event["series"], event["kind"], event["cause_index"])
            if "cause_index" in event else position
            for position, event in enumerate(events)
        }),
        "folds": entries,
        "warnings": _warnings(entries, events),
    }
    return report


def write_report(
    config: ScenarioConfig, df: pd.DataFrame, out_dir: str | Path
) -> None:
    """Write the fold report beside the folds it describes.

    Two files with the same content: report.json for analysis code, report.md
    for reading — the markdown holds CSV-style tables, so a table can be
    pasted straight into a spreadsheet or a thesis.

    Args:
        config: The validated scenario configuration.
        df: The generated dataset.
        out_dir: The run's output directory; the report goes in its folds/
            subdirectory.

    Errors Caught (raised to caller):
        OSError: If the directory cannot be written to.
    """
    report = build_report(config, df)
    if report is None:
        return
    folds_dir = Path(out_dir) / "folds"
    folds_dir.mkdir(parents=True, exist_ok=True)
    (folds_dir / REPORT_JSON).write_text(json.dumps(report, indent=2) + "\n")
    (folds_dir / REPORT_MD).write_text(render_markdown(report))


def render_markdown(report: dict) -> str:
    """Render a report as markdown with CSV-style tables.

    Args:
        report: The dict from build_report.

    Returns:
        The full markdown document, ending in a newline.
    """
    split = report["split"]
    scheme = f" ({split['scheme']})" if split["scheme"] else ""
    lines = [
        f"# Fold report — {split['kind']} split{scheme}, k={split['k']}",
        "",
        "## Size and coverage",
        "",
        "| fold | split | rows | periods | locations | from | to | missing |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for fold in report["folds"]:
        for side in ("train", "test"):
            entry = fold[side]
            missing = sum(entry["missing"].values())
            lines.append(
                f"| {fold['index']} | {side} | {entry['rows']} | "
                f"{entry['periods']} | {entry['locations']} | "
                f"{entry['first_period']} | {entry['last_period']} | "
                f"{missing} |"
            )
    lines.append("")

    lines += ["## Planted features", ""]
    if report["total_events"] == 0:
        lines += [
            "This scenario plants no countable features — no seasonal peaks,",
            "outbreak shocks or declared events.",
            "",
        ]
    else:
        # One row per fold: the question is whether each fold tests every
        # kind, which a row per (series, kind) buries.
        kinds = sorted(
            {k for fold in report["folds"] for k in fold["summary"]}
        )
        header = "| fold |" + "".join(
            f" {k} train | {k} test |" for k in kinds
        )
        lines += [
            "How many of each feature fall on each side of every fold:",
            "",
            "- **train** — in the periods the model learns from.",
            "- **test** — in the periods it is scored on. A fold can only "
            + "measure a feature its test half actually contains, so a `0` "
            + "here means that fold says nothing about it.",
            "- One that lasts several periods and crosses the split counts "
            + "on both sides.",
            "",
            header,
            "|---|" + "---|" * (2 * len(kinds)),
        ]
        for fold in report["folds"]:
            row = f"| {fold['index']} |"
            for kind in kinds:
                counts = fold["summary"].get(kind, {"train": 0, "test": 0})
                row += f" {counts['train']} | {counts['test']} |"
            lines.append(row)
        lines += [
            "",
            "### Where each one sits",
            "",
            "Periods come from the generators themselves, so they are exact. "
            + "A kind counted per location repeats a period once per place; "
            + "`where` says which.",
            "",
            "| fold | series | kind | where | train | test | "
            + "train periods | test periods |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for fold in report["folds"]:
            for series, kinds in _merged_kinds(fold).items():
                for kind in sorted(kinds):
                    train = fold["train"]["events"].get(series, {}).get(kind)
                    test = fold["test"]["events"].get(series, {}).get(kind)
                    where = _where(train, test)
                    lines.append(
                        f"| {fold['index']} | {series} | {kind} | {where} | "
                        f"{train['count'] if train else 0} | "
                        f"{test['count'] if test else 0} | "
                        f"{_periods(train)} | {_periods(test)} |"
                    )
        lines.append("")

    lines += ["## Warnings", ""]
    if report["warnings"]:
        lines += [f"- {w}" for w in report["warnings"]]
    else:
        lines.append("None — every fold tests every kind of planted feature.")
    lines.append("")
    return "\n".join(lines)


def _where(train: "dict | None", test: "dict | None") -> str:
    """Which locations a feature was drawn in, across both sides of a fold.

    Args:
        train: The train side's entry for this series/kind, or None.
        test: The test side's entry, or None.

    Returns:
        The location names, or "all" for a regional event — one draw shared
        by every location, so attributing it to one would be wrong.
    """
    names = sorted(
        set((train or {}).get("locations", []))
        | set((test or {}).get("locations", []))
    )
    return ", ".join(names) if names else "all"


def _periods(entry: "dict | None", limit: int = 4) -> str:
    """Render a feature's periods for one side of a fold.

    Args:
        entry: The {"count", "periods"} dict, or None when this side has none.
        limit: How many to name before summarising the rest, so a long run
            does not make the table unreadable.

    Returns:
        A comma-separated list, em dash when empty, or the first ``limit``
        followed by "+N more".
    """
    if not entry or not entry["periods"]:
        return "—"
    periods = entry["periods"]
    if len(periods) <= limit:
        return ", ".join(periods)
    return ", ".join(periods[:limit]) + f", +{len(periods) - limit} more"


def _is_shared(event: dict) -> bool:
    """Is this a scenario event, which strikes every location at once?

    One with a ``delay`` names the location it lands in and the period that
    caused it; a generator's own feature names only the location.
    """
    return event["location"] is None or "cause_index" in event


def _summary(fold: dict, shared: set[tuple[str, str]]) -> dict[str, dict[str, int]]:
    """Total each feature KIND across the series it touched.

    One row per fold answers "does this fold test everything I planted?",
    which one row per (series, kind) does not. Totalling per kind also keeps
    a shock that strikes two series reading as the one event it is.

    Args:
        fold: A fold entry with its "train" and "test" summaries.
        shared: The (series, kind) pairs that are scenario events.

    Returns:
        kind -> {"train": n, "test": n}, empty when nothing was planted.
        Example: {"storm": {"train": 0, "test": 1}}
    """
    # The two rules below are incompatible, so each origin gets its own
    # bucket even under one label: otherwise a regional `max` overwrites a
    # per-location sum that happens to share the name. The labels are only
    # disambiguated when ONE series carries both origins, so this is the
    # case where two different series share a name.
    buckets: dict[tuple[str, bool], dict[str, int]] = defaultdict(
        lambda: {"train": 0, "test": 0}
    )
    for side in ("train", "test"):
        for series, kinds in fold[side]["events"].items():
            for kind, entry in kinds.items():
                if (series, kind) not in shared:
                    # A generator draws per location, so each is its own
                    # feature: a yearly peak in two provinces is two.
                    buckets[(kind, False)][side] += entry["count"]
                else:
                    # A regional event is ONE event however many series react
                    # to it — summing per series would make `per_fold: 1`
                    # read as 2 when a storm hits rainfall and temperature.
                    buckets[(kind, True)][side] = max(
                        buckets[(kind, True)][side], entry["count"]
                    )

    totals: dict[str, dict[str, int]] = defaultdict(
        lambda: {"train": 0, "test": 0}
    )
    for (kind, _), counts in buckets.items():
        for side in ("train", "test"):
            totals[kind][side] += counts[side]
    return dict(totals)


def _side(
    df: pd.DataFrame,
    labels: list[str],
    events: list[dict],
    periods: list[int],
    locations: list[str],
    count_columns: list[str],
    collisions: set[tuple[str, str]],
) -> dict:
    """Summarise one side (train or test) of one fold.

    Args:
        df: The generated dataset.
        labels: Period offset -> time_period label.
        events: Every planted feature, from series_events.
        periods: The period offsets on this side.
        locations: The location names on this side.
        count_columns: Names of the count series, whose missing values matter.

    Returns:
        Row/period/location counts, the calendar span, missing values per
        count series, and planted features per series per kind.
    """
    wanted = set(periods)
    position = df.groupby("location", sort=False).cumcount()
    mask = df["location"].isin(locations) & position.isin(wanted)
    rows = df[mask]

    missing = {
        column: int(rows[column].isna().sum())
        for column in count_columns
        if column in rows
    }

    # Keep the periods, not just a tally: a count says a fold has a storm,
    # the period says which month, so it can be lined up against the data.
    counted: dict[str, dict[str, list[str]]] = defaultdict(
        lambda: defaultdict(list)
    )
    # A generator draws per location, so the same yearly peak is a separate
    # feature in each place. Naming the locations explains why a period
    # repeats in the list.
    places: dict[str, dict[str, set[str]]] = defaultdict(
        lambda: defaultdict(set)
    )
    # The firings behind a delayed event: one storm that lands in four places
    # is one storm.
    causes: dict[str, dict[str, set[int]]] = defaultdict(
        lambda: defaultdict(set)
    )
    for event in events:
        # A scenario event is regional (location None), so it counts once
        # wherever its periods fall; a generator's feature belongs to the
        # location that drew it.
        if event["location"] is not None and event["location"] not in locations:
            continue
        # An outbreak lasting past the split is on both sides: a test half it
        # reaches into can measure it. Named by its first period on this side.
        start = event["index"]
        here = next(
            (p for p in range(start, start + event.get("duration", 1)) if p in wanted),
            None,
        )
        if here is not None:
            # Keyed by origin as well as name: a regional event and a
            # generator's per-location feature are counted by incompatible
            # rules (once, versus once per place), so an event named after
            # the generator beside it must not land in the same bucket.
            kind = _kind_label(event, collisions)
            counted[event["series"]][kind].append(labels[here])
            if event["location"] is not None:
                places[event["series"]][kind].add(event["location"])
            if "cause_index" in event:
                causes[event["series"]][kind].add(event["cause_index"])

    return {
        "rows": len(rows),
        "periods": len(periods),
        "locations": len(locations),
        "location_names": list(locations),
        "first_period": labels[min(periods)] if periods else None,
        "last_period": labels[max(periods)] if periods else None,
        "missing": missing,
        "events": {
            series: {
                kind: {
                    "count": len(causes[series][kind]) or len(periods),
                    "periods": sorted(
                        set(periods) if causes[series][kind] else periods
                    ),
                    "locations": sorted(places[series][kind]),
                }
                for kind, periods in kinds.items()
            }
            for series, kinds in counted.items()
        },
    }


def _collisions(events: list[dict]) -> set[tuple[str, str]]:
    """The (series, kind) pairs whose name is used by both origins.

    A regional event counts once however many series react to it; a
    generator's feature counts once per location. Sharing a bucket would
    apply both rules to one number, so such a name has to be spelled out.

    The pair is per SERIES: one series reacting to an "outbreak" event while
    another is generated by "outbreak" is not a collision, since neither
    series' own count is ambiguous — relabelling both would break every
    lookup keyed on the plain name for no gain.

    Args:
        events: Every planted feature.

    Returns:
        The (series, kind) pairs needing a disambiguated label.
    """
    origins: dict[tuple[str, str], set[bool]] = defaultdict(set)
    for event in events:
        origins[(event["series"], event["kind"])].add(_is_shared(event))
    return {key for key, seen in origins.items() if len(seen) > 1}


def _kind_label(event: dict, collisions: set[tuple[str, str]]) -> str:
    """The name a feature is reported under, disambiguated on collision.

    Args:
        event: The feature being labelled.
        collisions: The (series, kind) pairs from ``_collisions``.

    Returns:
        The kind, or "<kind> (event)" / "<kind> (generator)" on a collision.
    """
    kind = event["kind"]
    if (event["series"], kind) not in collisions:
        return kind
    return f"{kind} (event)" if _is_shared(event) else f"{kind} (generator)"


def _warnings(entries: list[dict], events: list[dict]) -> list[str]:
    """Flag folds whose test half cannot measure something that was planted.

    A fold with no outbreak in its test half will score well on outbreak
    recovery for the wrong reason — there was nothing to recover.

    Args:
        entries: The per-fold summaries.
        events: Every planted feature, used to know what kinds exist at all.

    Returns:
        One message per (fold, series, kind) that is planted in the scenario
        but absent from that fold's test half. Empty when every fold tests
        everything.
    """
    # Labelled exactly as _side stores them, or a disambiguated collision
    # would be looked up under its raw kind, find nothing, and warn that
    # every fold is missing something the summary just counted.
    collisions = _collisions(events)
    planted: dict[str, set[str]] = defaultdict(set)
    for event in events:
        planted[event["series"]].add(_kind_label(event, collisions))

    warnings = []
    for fold in entries:
        for series, kinds in sorted(planted.items()):
            for kind in sorted(kinds):
                test = _count(fold["test"], series, kind)
                if test:
                    continue
                train = _count(fold["train"], series, kind)
                warnings.append(
                    f"fold {fold['index']}: no '{kind}' in the test half of "
                    f"'{series}' ({train} in train); this fold cannot measure "
                    f"how well a model recovers it."
                )
    return warnings


def _count(side: dict, series: str, kind: str) -> int:
    """How many of ``kind`` this side of a fold holds for ``series``.

    Args:
        side: One fold's "train" or "test" summary.
        series: The series name.
        kind: The feature kind.

    Returns:
        The count, or 0 when that series/kind is absent from this side.
    """
    return side["events"].get(series, {}).get(kind, {}).get("count", 0)


def _merged_kinds(fold: dict) -> dict[str, set[str]]:
    """Every (series, kind) pair appearing on either side of a fold.

    Args:
        fold: One per-fold summary.

    Returns:
        Series name -> the kinds seen for it, so a kind present only in train
        still gets a row (showing 0 in test).
    """
    merged: dict[str, set[str]] = defaultdict(set)
    for side in ("train", "test"):
        for series, kinds in fold[side]["events"].items():
            merged[series].update(kinds)
    return merged


def _period_labels(df: pd.DataFrame) -> list[str]:
    """The time_period label for each period offset, in order.

    Args:
        df: The generated dataset, which repeats its periods per location.

    Returns:
        One label per offset, taken from the first location's rows.
    """
    first = df[df["location"] == df["location"].iloc[0]]
    return list(first["time_period"])
