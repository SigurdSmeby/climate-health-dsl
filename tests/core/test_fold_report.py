"""Tests for the fold report.

The report answers the question a cross-validation run raises: is each fold
actually testing what it was meant to? It counts the features the scenario
planted — seasonal peaks, outbreak shocks, declared events — on each side of
every fold, and flags folds whose test half contains none of a kind.

The counts are ground truth read from the generators, not spikes detected in
the output, so "three outbreaks in this fold" is exact.
"""
import json
import re

from dsl.core.config.schema import parse_config
from dsl.core.pipeline.engine import run
from dsl.core.pipeline.folds import build_report, render_markdown, write_report
from tests.conftest import scenario_dict as make_config_dict
from tests.conftest import series_dict


def _config(split=None, **overrides):
    data = make_config_dict(**overrides)
    if split is not None:
        data["split"] = split
    return parse_config(data)


def _locations(*names):
    return {name: {"population": 100_000} for name in names}


def _spiky(split=None, **overrides):
    """A scenario whose generators plant countable features."""
    return _config(
        split=split or {"kind": "time", "k": 4},
        n_total=120,
        series=[
            series_dict(
                "rainfall",
                generate="seasonal_spike",
                params={"spike_center": 6},
            ),
            series_dict(
                "heatwaves",
                generate="outbreak_shocks",
                params={"rate": 2.0, "magnitude": 8},
            ),
            series_dict(
                "disease_cases",
                counts={},
                depends_on=[{"series": "rainfall", "lag": 1}],
            ),
        ],
        **overrides,
    )


# ------------------------------------------------------------- the structure


def test_no_split_means_no_report():
    assert build_report(_config(), run(_config())) is None


def test_report_has_one_entry_per_fold():
    config = _spiky()
    report = build_report(config, run(config))
    assert len(report["folds"]) == 4


def test_report_records_the_split_it_describes():
    config = _spiky(split={"kind": "time", "k": 3, "scheme": "blocked"})
    report = build_report(config, run(config))
    assert report["split"]["kind"] == "time"
    assert report["split"]["scheme"] == "blocked"
    assert report["split"]["k"] == 3


# -------------------------------------------------------- size and coverage


def test_each_fold_reports_both_sides():
    config = _spiky()
    fold = build_report(config, run(config))["folds"][0]
    assert set(fold) >= {"index", "train", "test"}


def test_row_counts_match_the_written_folds():
    config = _spiky()
    df = run(config)
    report = build_report(config, df)
    for fold, entry in zip(config.folds(), report["folds"]):
        assert entry["train"]["rows"] == len(fold.train_periods) * len(
            fold.train_locations
        )


def test_coverage_names_the_first_and_last_period():
    config = _spiky()
    fold = build_report(config, run(config))["folds"][0]
    assert fold["train"]["first_period"] < fold["train"]["last_period"]
    assert fold["train"]["last_period"] < fold["test"]["first_period"]


def test_location_counts_are_reported():
    config = _spiky(locations=_locations("north", "south"))
    fold = build_report(config, run(config))["folds"][0]
    assert fold["train"]["locations"] == 2


def test_a_location_split_reports_the_held_out_place():
    config = _spiky(
        split={"kind": "location"}, locations=_locations("north", "south", "east")
    )
    fold = build_report(config, run(config))["folds"][0]
    assert fold["test"]["location_names"] == ["north"]


# ----------------------------------------------------------- missing values


def test_missing_counts_are_reported_per_side():
    config = _spiky()
    fold = build_report(config, run(config))["folds"][0]
    assert "missing" in fold["train"]


def test_the_warm_up_shows_up_as_missing():
    """A lag blanks the opening periods, which the report must not hide."""
    config = _config(
        split={"kind": "time", "k": 2},
        n_total=60,
        series=[
            series_dict("rainfall", generate="seasonal_spike"),
            series_dict(
                "disease_cases",
                counts={},
                depends_on=[{"series": "rainfall", "lag": 5}],
            ),
        ],
    )
    fold = build_report(config, run(config))["folds"][0]
    assert fold["train"]["missing"]["disease_cases"] == 5


def test_a_clean_fold_reports_no_missing():
    config = _config(
        split={"kind": "time", "k": 2},
        n_total=60,
        series=[
            series_dict("rainfall", generate="seasonal_spike"),
            series_dict(
                "disease_cases",
                counts={},
                depends_on=[{"series": "rainfall", "lag": 0}],
            ),
        ],
    )
    fold = build_report(config, run(config))["folds"][1]
    assert fold["test"]["missing"]["disease_cases"] == 0


# ------------------------------------------------- the point: event counting


def test_events_are_counted_on_both_sides_of_each_fold():
    config = _spiky()
    fold = build_report(config, run(config))["folds"][0]
    assert fold["train"]["events"]
    assert isinstance(fold["train"]["events"], dict)


def test_seasonal_peaks_are_counted_exactly():
    """One peak per year, so a fold's count follows from its period span."""
    config = _config(
        split={"kind": "time", "k": 1},
        n_total=120,
        period="monthly",
        series=[
            series_dict(
                "rainfall", generate="seasonal_spike", params={"spike_center": 6}
            ),
            series_dict(
                "disease_cases",
                counts={},
                depends_on=[{"series": "rainfall", "lag": 1}],
            ),
        ],
    )
    fold = build_report(config, run(config))["folds"][0]
    total = (
        fold["train"]["events"]["rainfall"]["seasonal_spike"]["count"]
        + fold["test"]["events"]["rainfall"]["seasonal_spike"]["count"]
    )
    assert total == 10  # 120 monthly periods is ten years


def test_every_planted_event_lands_in_exactly_one_side():
    """Nothing is double-counted or dropped between train and test."""
    config = _spiky(split={"kind": "time", "k": 1})
    report = build_report(config, run(config))
    fold = report["folds"][0]
    counted = sum(
        entry["count"]
        for side in ("train", "test")
        for series in fold[side]["events"].values()
        for entry in series.values()
    )
    assert counted == report["total_events"]


def test_an_outbreak_crossing_the_split_counts_on_both_sides():
    """Only its first period was looked at, so a test half with an outbreak
    in it was reported as having none."""
    config = _config(
        split={"kind": "time", "k": 3}, n_total=60, seed=3,
        series=[series_dict("cases", generate="outbreak_shocks",
                            params={"rate": 0.6, "magnitude": 20, "duration": 6})],
    )
    fold = build_report(config, run(config))["folds"][1]
    train, test = (fold[side]["events"]["cases"]["outbreak"] for side in ("train", "test"))
    assert (train["count"], test["count"]) == (1, 1)
    # Named by the first period it has on that side.
    assert train["periods"][0] < fold["test"]["first_period"] == test["periods"][0]


def test_declared_events_are_counted_too():
    config = _config(
        split={"kind": "time", "k": 1},
        n_total=60,
        events={"storm": {"at": [5, 40]}},
        series=[
            series_dict(
                "rainfall", generate="flat", events={"storm": {"multiplier": 2.0}}
            ),
            series_dict(
                "disease_cases",
                counts={},
                depends_on=[{"series": "rainfall", "lag": 1}],
            ),
        ],
    )
    fold = build_report(config, run(config))["folds"][0]
    assert fold["train"]["events"]["rainfall"]["storm"]["count"] == 1
    assert fold["test"]["events"]["rainfall"]["storm"]["count"] == 1


def test_a_featureless_scenario_counts_nothing():
    config = _config(
        split={"kind": "time", "k": 2},
        n_total=60,
        series=[
            series_dict("flatline", generate="flat"),
            series_dict(
                "disease_cases",
                counts={},
                depends_on=[{"series": "flatline", "lag": 1}],
            ),
        ],
    )
    assert build_report(config, run(config))["total_events"] == 0


# ------------------------------------------------------------ skew warnings


def test_a_fold_with_no_test_events_is_flagged():
    """The whole point: a fold that cannot measure what you planted."""
    config = _config(
        split={"kind": "time", "k": 2},
        n_total=60,
        events={"storm": {"at": [3, 8]}},  # both land in the opening periods
        series=[
            series_dict(
                "rainfall", generate="flat", events={"storm": {"multiplier": 2.0}}
            ),
            series_dict(
                "disease_cases",
                counts={},
                depends_on=[{"series": "rainfall", "lag": 1}],
            ),
        ],
    )
    report = build_report(config, run(config))
    assert any("storm" in w for w in report["warnings"])


def test_an_even_spread_is_not_flagged():
    config = _config(
        split={"kind": "time", "k": 1},
        n_total=60,
        events={"storm": {"at": [5, 10, 40, 50]}},
        series=[
            series_dict(
                "rainfall", generate="flat", events={"storm": {"multiplier": 2.0}}
            ),
            series_dict(
                "disease_cases",
                counts={},
                depends_on=[{"series": "rainfall", "lag": 1}],
            ),
        ],
    )
    report = build_report(config, run(config))
    assert not any("storm" in w for w in report["warnings"])


def test_warnings_name_the_fold_and_the_kind():
    config = _config(
        split={"kind": "time", "k": 2},
        n_total=60,
        events={"storm": {"at": [3, 8]}},
        series=[
            series_dict(
                "rainfall", generate="flat", events={"storm": {"multiplier": 2.0}}
            ),
            series_dict(
                "disease_cases",
                counts={},
                depends_on=[{"series": "rainfall", "lag": 1}],
            ),
        ],
    )
    warning = next(
        w for w in build_report(config, run(config))["warnings"] if "storm" in w
    )
    assert "fold" in warning.lower()


# ------------------------------------------------------------- written files


def test_both_files_are_written(tmp_path):
    config = _spiky()
    write_report(config, run(config), tmp_path)
    assert (tmp_path / "folds" / "report.md").is_file()
    assert (tmp_path / "folds" / "report.json").is_file()


def test_no_files_without_a_split(tmp_path):
    config = _config()
    write_report(config, run(config), tmp_path)
    assert not (tmp_path / "folds" / "report.md").exists()


def test_the_json_is_the_report(tmp_path):
    config = _spiky()
    write_report(config, run(config), tmp_path)
    loaded = json.loads((tmp_path / "folds" / "report.json").read_text())
    assert len(loaded["folds"]) == 4


def test_the_markdown_has_a_csv_table(tmp_path):
    config = _spiky()
    write_report(config, run(config), tmp_path)
    text = (tmp_path / "folds" / "report.md").read_text()
    assert "| fold | split | rows |" in text


def test_the_markdown_lists_events_per_fold(tmp_path):
    config = _spiky()
    write_report(config, run(config), tmp_path)
    text = (tmp_path / "folds" / "report.md").read_text()
    assert "seasonal_spike" in text
    assert "outbreak" in text


def test_the_markdown_names_the_split(tmp_path):
    config = _spiky()
    write_report(config, run(config), tmp_path)
    assert "expanding" in (tmp_path / "folds" / "report.md").read_text()


def test_a_report_with_no_warnings_says_so(tmp_path):
    """A long enough span puts a seasonal peak on both sides of the split."""
    config = _config(
        split={"kind": "time", "k": 1},
        n_total=240,  # twenty years: ten peaks each side
        period="monthly",
        series=[
            series_dict("rainfall", generate="seasonal_spike"),
            series_dict(
                "disease_cases",
                counts={},
                depends_on=[{"series": "rainfall", "lag": 1}],
            ),
        ],
    )
    write_report(config, run(config), tmp_path)
    text = (tmp_path / "folds" / "report.md").read_text()
    assert "None — every fold" in text


# ------------------------------------------------- where the features sit


def test_events_report_their_periods_not_just_a_count():
    """A count says a fold has a storm; it does not say which month, so you
    cannot line it up against the data."""
    config = _config(
        split={"kind": "time", "k": 2},
        period="monthly",
        n_total=60,
        start_period="2010-01",
        events={"storm": {"at": [5, 40]}},
        series=[
            series_dict(
                "rainfall", generate="flat", events={"storm": {"multiplier": 2.0}}
            ),
            series_dict(
                "disease_cases",
                counts={},
                depends_on=[{"series": "rainfall", "lag": 1}],
            ),
        ],
    )
    fold = build_report(config, run(config))["folds"][0]
    storms = fold["train"]["events"]["rainfall"]["storm"]
    # Period 5 with a 2010-01 start is 2010-06.
    assert storms["periods"] == ["2010-06"]
    assert storms["count"] == 1


def test_reported_periods_use_the_scenario_calendar():
    """The labels are the scenario's own, so they line up with the CSV."""
    config = _spiky(
        split={"kind": "time", "k": 1}, period="monthly", start_period="2015-03"
    )
    fold = build_report(config, run(config))["folds"][0]
    peaks = fold["train"]["events"]["rainfall"]["seasonal_spike"]["periods"]
    assert peaks, "a ten-year monthly span should hold several peaks"
    assert all(re.fullmatch(r"20[12]\d-\d\d", p) for p in peaks), peaks


def test_markdown_renders_tables_not_code_blocks():
    config = _spiky()
    text = render_markdown(build_report(config, run(config)))
    assert "| fold | split |" in text
    assert "```" not in text


def test_markdown_lists_the_periods_a_feature_sits_at():
    config = _config(
        split={"kind": "time", "k": 1},
        period="monthly",
        n_total=60,
        start_period="2010-01",
        events={"storm": {"at": [5]}},
        series=[
            series_dict(
                "rainfall", generate="flat", events={"storm": {"multiplier": 2.0}}
            ),
            series_dict(
                "disease_cases",
                counts={},
                depends_on=[{"series": "rainfall", "lag": 1}],
            ),
        ],
    )
    text = render_markdown(build_report(config, run(config)))
    assert "2010-06" in text


def test_the_period_list_matches_the_count():
    """Two shocks can start in the same period. Collapsing the duplicate
    would contradict the count beside it — and the count is the guarantee
    that overlapping shocks are still two."""
    config = _spiky(split={"kind": "time", "k": 3})
    for fold in build_report(config, run(config))["folds"]:
        for side in ("train", "test"):
            for kinds in fold[side]["events"].values():
                for entry in kinds.values():
                    assert len(entry["periods"]) == entry["count"]


def test_per_location_features_are_reported_per_location():
    """A generator draws per location, so a yearly peak in two places is two
    features. Reporting them under one row reads as two peaks in one place —
    and the periods then repeat with no explanation."""
    config = _spiky(
        split={"kind": "time", "k": 2},
        locations={"north": {"population": 1000}, "south": {"population": 1000}},
    )
    fold = build_report(config, run(config))["folds"][0]
    entry = fold["train"]["events"]["rainfall"]["seasonal_spike"]
    # Same periods in both places, so each period appears once per location.
    assert entry["locations"] == ["north", "south"]
    assert len(set(entry["periods"])) * 2 == entry["count"]


def test_a_regional_event_is_not_attributed_to_one_location():
    """An event is drawn once for the whole region, so it has no location."""
    config = _config(
        split={"kind": "time", "k": 1},
        period="monthly",
        n_total=60,
        locations={"north": {"population": 1000}, "south": {"population": 1000}},
        events={"storm": {"at": [5]}},
        series=[
            series_dict(
                "rainfall", generate="flat", events={"storm": {"multiplier": 2.0}}
            ),
            series_dict(
                "disease_cases",
                counts={},
                depends_on=[{"series": "rainfall", "lag": 1}],
            ),
        ],
    )
    fold = build_report(config, run(config))["folds"][0]
    entry = fold["train"]["events"]["rainfall"]["storm"]
    assert entry["count"] == 1  # once, not once per location
    assert entry["locations"] == []


# ------------------------------------------------- the summary matrix


def test_markdown_opens_with_a_fold_by_kind_matrix():
    """The question a reader has first — does every fold test every kind? —
    needs one row per fold, not one per (fold, series, kind)."""
    config = _spiky()
    text = render_markdown(build_report(config, run(config)))
    matrix = text[text.index("## Planted features") : text.index("### Where")]
    # One row per fold, not one per (fold, series, kind).
    assert matrix.count("\n| ") == len(config.folds()) + 1
    assert "seasonal_spike train" in matrix
    assert "seasonal_spike test" in matrix


def test_the_matrix_counts_a_kind_once_across_series():
    """A storm striking rainfall and temperature is one event. Counting it
    per series makes `per_fold: 1` read as 2."""
    config = _config(
        split={"kind": "time", "k": 2},
        period="monthly",
        n_total=60,
        events={"storm": {"at": [40]}},
        series=[
            series_dict(
                "rainfall", generate="flat", events={"storm": {"multiplier": 2.0}}
            ),
            series_dict(
                "temperature", generate="flat", events={"storm": {"add": -4.0}}
            ),
            series_dict(
                "disease_cases",
                counts={},
                depends_on=[{"series": "rainfall", "lag": 1}],
            ),
        ],
    )
    report = build_report(config, run(config))
    # The event fired once, in whichever fold's test half holds period 40 —
    # counted once, though two series react to it.
    totals = [
        f["summary"].get("storm", {}).get("test", 0) for f in report["folds"]
    ]
    assert sum(totals) == 1, totals


def test_the_matrix_is_in_the_json_too():
    config = _spiky()
    fold = build_report(config, run(config))["folds"][0]
    assert set(fold["summary"]) == {"seasonal_spike", "outbreak"}
    assert set(fold["summary"]["outbreak"]) == {"train", "test"}


def test_a_regional_event_counts_once_however_many_series_react():
    """`per_fold: 1` must read as 1 in the matrix even when the storm hits
    two series — otherwise the number contradicts what was asked for."""
    config = _config(
        split={"kind": "time", "k": 4},
        period="monthly",
        n_total=120,
        events={"storm": {"per_fold": 1}},
        series=[
            series_dict(
                "rainfall", generate="flat", events={"storm": {"multiplier": 2.0}}
            ),
            series_dict(
                "temperature", generate="flat", events={"storm": {"add": -4.0}}
            ),
            series_dict(
                "disease_cases",
                counts={},
                depends_on=[{"series": "rainfall", "lag": 1}],
            ),
        ],
    )
    for fold in build_report(config, run(config))["folds"]:
        assert fold["summary"]["storm"]["test"] == 1, fold["index"]


def test_the_matrix_explains_its_columns_before_the_table():
    """A reader meets the numbers before any legend below them, so what
    `train` and `test` count has to be said first."""
    config = _spiky()
    text = render_markdown(build_report(config, run(config)))
    heading = text.index("## Planted features")
    table = text.index("| fold |", heading)
    preamble = text[heading:table]
    assert "train" in preamble and "test" in preamble
    # It must say which side is which, not just name them.
    assert "learn from" in preamble or "learns from" in preamble
    assert "scored on" in preamble or "measured on" in preamble


def _collision_scenario(event_name):
    """Two locations, a seasonal generator, and an event free to share its
    name. The report's whole job is an exact count, so a name must not make
    two different things share one number."""
    return make_config_dict(
        n_total=48,
        period="monthly",
        locations={"a": {"population": 100_000}, "b": {"population": 200_000}},
        split={"kind": "time", "k": 4},
        events={event_name: {"per_fold": 1}},
        series=[
            series_dict(
                "rain",
                generate="seasonal_spike",
                params={"spike_center": 7},
                events={event_name: {"add": 5.0}},
            ),
            series_dict("cases", counts={}, depends_on=[{"series": "rain", "lag": 1}]),
        ],
    )


def test_an_event_named_after_a_generator_is_counted_separately():
    """A regional event counts once however many series react to it; a
    generator's feature counts once per location. Sharing a bucket applied
    both rules to one number: fold 0 read 3 for two per-location peaks plus
    one regional event, with `where` claiming 'a, b' for something partly
    regional."""
    config = parse_config(_collision_scenario("seasonal_spike"))
    summary = build_report(config, run(config))["folds"][0]["summary"]

    assert summary["seasonal_spike (generator)"]["test"] == 2  # one per location
    assert summary["seasonal_spike (event)"]["test"] == 1  # regional, counted once


def test_an_ordinary_event_name_is_left_alone():
    """The disambiguation must only appear on a real collision, or every
    report grows labels nobody needs."""
    config = parse_config(_collision_scenario("storm"))
    summary = build_report(config, run(config))["folds"][0]["summary"]

    assert set(summary) == {"seasonal_spike", "storm"}
    assert summary["seasonal_spike"]["test"] == 2
    assert summary["storm"]["test"] == 1


def test_a_disambiguated_name_does_not_invent_missing_features():
    """`_warnings` looks features up by the label `_side` stored them under.
    Looking up the raw kind instead found nothing, so every fold warned that
    a feature was missing while the summary beside it counted that feature.
    """
    config = parse_config(_collision_scenario("seasonal_spike"))
    report = build_report(config, run(config))

    # Whatever the labels, a fold whose summary counts a feature must not be
    # warned about that same feature.
    for fold in report["folds"]:
        for label, counts in fold["summary"].items():
            if counts["test"]:
                assert not [
                    w
                    for w in report["warnings"]
                    if f"fold {fold['index']}:" in w and f"'{label}'" in w
                ], f"warned about {label}, which fold {fold['index']} tests"

    # The collision must not change which folds warn at all: an ordinary
    # name is the control.
    plain = build_report(
        parse_config(_collision_scenario("storm")),
        run(parse_config(_collision_scenario("storm"))),
    )
    assert len(report["warnings"]) == len(plain["warnings"])


def test_two_series_sharing_a_name_keep_the_plain_label():
    """A collision is per SERIES. One series reacting to an 'outbreak' event
    while a different series is generated by 'outbreak' leaves neither
    series' own count ambiguous, so relabelling both would break every
    lookup keyed on the plain name for no gain."""
    config = parse_config(
        make_config_dict(
            n_total=48,
            period="monthly",
            locations={"a": {"population": 100_000}},
            split={"kind": "time", "k": 4},
            events={"seasonal_spike": {"per_fold": 1}},
            series=[
                series_dict(
                    "flatrain",
                    generate="flat",
                    params={"level": 5.0},
                    events={"seasonal_spike": {"add": 5.0}},
                ),
                series_dict(
                    "seasonrain",
                    generate="seasonal_spike",
                    params={"spike_center": 7},
                ),
                series_dict(
                    "cases", counts={}, depends_on=[{"series": "seasonrain", "lag": 1}]
                ),
            ],
        )
    )
    fold = build_report(config, run(config))["folds"][0]
    assert set(fold["summary"]) == {"seasonal_spike"}

    # Sharing a label must not let the regional rule swallow the
    # per-location one: fold 0 holds one generated peak AND one event.
    assert fold["summary"]["seasonal_spike"]["test"] == 2


def _report(config):
    return build_report(config, run(config))


def test_a_delayed_event_counts_once_not_once_per_place():
    for delay in (2, {"min": 1, "max": 3}):
        report = _report(_config(
            split={"kind": "time", "k": 1}, n_total=40,
            locations=_locations("a", "b", "c", "d"),
            events={"storm": {"at": [5, 30]}},
            series=[series_dict("rain", generate="flat",
                                events={"storm": {"add": 50, "delay": delay}})]))
        assert report["total_events"] == 2
        assert report["folds"][0]["summary"] == {"storm": {"train": 1, "test": 1}}
        assert report["folds"][0]["test"]["events"]["rain"]["storm"]["count"] == 1
