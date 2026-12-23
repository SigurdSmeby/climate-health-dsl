"""Events drawn by count, and parents left in their own units.

Together these let one swept scenario vary how many events a dataset holds
while each event keeps exactly the effect the scenario declares.
"""
import numpy as np
import pytest

from dsl.core.config.events import EventSpec
from dsl.core.config.schema import parse_config
from dsl.core.pipeline.engine import run


def _mask(rng_seed=0, n_total=120, **spec):
    return EventSpec(**spec).periods(n_total, np.random.default_rng(rng_seed))


@pytest.mark.parametrize("seed", range(20))
def test_count_places_exactly_that_many_inside_between_with_the_gap(seed):
    fired = np.flatnonzero(_mask(seed, count=8, min_gap=6, between=(9, 110)))
    assert len(fired) == 8
    assert fired.min() >= 9 and fired.max() <= 110
    assert np.diff(fired).min() >= 6


def test_count_zero_fires_nowhere():
    assert not _mask(count=0).any()


def test_count_can_fill_a_tight_range_exactly():
    # 3 events, gap 5, in 0..10: the only placement is 0, 5, 10.
    assert list(np.flatnonzero(_mask(count=3, min_gap=5, between=(0, 10)))) == [0, 5, 10]


def test_count_that_cannot_fit_is_refused():
    with pytest.raises(ValueError, match="don't fit"):
        _mask(count=4, min_gap=5, between=(0, 10))


def test_gap_and_between_need_count():
    with pytest.raises(ValueError, match="only apply"):
        EventSpec(at=[3], min_gap=4)
    with pytest.raises(ValueError, match="only apply"):
        EventSpec(rate=0.1, between=(0, 5))


def _scenario(count, standardize, weight):
    return parse_config({
        "seed": 3, "period": "monthly", "n_total": 132, "start_period": "2009-07",
        "locations": {"loc1": {"population": 100000}},
        "events": {
            "regn": {"count": count, "min_gap": 6, "between": [9, 119]},
            "testregn": {"at": [125]},
        },
        "series": [
            {"name": "rainfall", "generate": "flat",
             "params": {"level": 0.0, "noise": 0.0},
             "events": {"regn": {"add": 100}, "testregn": {"add": 100}}},
            {"name": "disease_cases",
             "counts": {"median_rate": 0.01, "max_rate": 0.3, "overdispersion": 1e6,
                        "distribution": "negative_binomial"},
             "depends_on": [{"series": "rainfall", "lag": 3, "weight": weight,
                             "standardize": standardize}]},
        ],
    })


def _ratio(count, standardize, weight=0.0117):
    config = _scenario(count, standardize, weight)
    df = run(config)
    hit = np.flatnonzero(df["rainfall"].to_numpy() > 50) + 3
    y = df["disease_cases"].to_numpy()
    quiet = np.setdiff1d(np.arange(3, len(y)), hit)
    return np.nanmean(y[hit[hit < len(y)]]) / np.nanmean(y[quiet])


def test_unstandardized_effect_is_the_same_for_one_event_or_sixteen():
    # 0.0117 per mm, 100 mm: about 3x. The point is that it stays 3x.
    ratios = [_ratio(k, False) for k in (1, 4, 16)]
    assert all(2.8 < r < 3.2 for r in ratios), ratios


def test_standardized_effect_shrinks_as_events_are_added():
    # The reason the switch exists: the same weight means less per event
    # once more events widen the parent's spread.
    # 0.15 per standard deviation gives about 3x for a single event.
    one, sixteen = _ratio(1, True, 0.15), _ratio(16, True, 0.15)
    assert one > 2 * sixteen


# ---------------------------------------------------------------- months


MONTHS = (np.arange(120) % 12) + 1  # a series starting in January


def test_rate_with_months_fires_only_in_those_months():
    spec = EventSpec(rate=1.0, months=[6])
    fired = np.flatnonzero(spec.periods(120, np.random.default_rng(1), MONTHS))
    assert list(MONTHS[fired]) == [6] * 10


@pytest.mark.parametrize("seed", range(20))
def test_count_with_months_keeps_month_gap_and_between(seed):
    spec = EventSpec(count=6, months=[10, 11, 1, 2], min_gap=6, between=(6, 113))
    fired = np.flatnonzero(spec.periods(120, np.random.default_rng(seed), MONTHS))
    assert len(fired) == 6
    assert set(MONTHS[fired]) <= {10, 11, 1, 2}
    assert fired.min() >= 6 and fired.max() <= 113
    assert np.diff(fired).min() >= 6


def test_months_that_cannot_hold_the_count_are_refused():
    with pytest.raises(ValueError, match="could not place"):
        EventSpec(count=11, months=[6]).periods(120, np.random.default_rng(0), MONTHS)


def test_months_need_rate_or_count_and_real_months():
    with pytest.raises(ValueError, match="only applies"):
        EventSpec(at=[3], months=[6])
    with pytest.raises(ValueError, match="1-12"):
        EventSpec(rate=0.5, months=[13])


# ----------------------------------------------------------------- delay


def _delayed(delay, at=(10, 40, 70)):
    return parse_config({
        "seed": 1, "period": "monthly", "n_total": 100, "start_period": "2010-01",
        "locations": {"a": {"population": 1000}, "b": {"population": 1000}},
        "events": {"storm": {"at": list(at)}},
        "series": [{"name": "x", "generate": "flat", "params": {"level": 0, "noise": 0},
                    "events": {"storm": {"add": 1.0, "delay": delay}}}],
    })


def test_fixed_delay_moves_the_effect():
    df = run(_delayed(3))
    x = df[df.location == "a"]["x"].to_numpy()
    assert list(np.flatnonzero(x)) == [13, 43, 73]


def test_range_delay_is_drawn_per_event_and_reported_where_it_lands():
    from dsl.core.pipeline.engine import series_events

    config = _delayed({"min": 2, "max": 5}, at=list(range(5, 95, 6)))
    df = run(config)
    for location in ("a", "b"):
        x = df[df.location == location]["x"].to_numpy()
        found = [e for e in series_events(config) if e["location"] == location]
        delays = {e["index"] - e["cause_index"] for e in found}
        assert delays <= {2, 3, 4, 5} and len(delays) > 1
        # The ground truth names exactly the periods the data moved in.
        assert sorted(e["index"] for e in found) == list(np.flatnonzero(x))


def test_two_effects_delayed_into_one_period_both_count():
    # An event every period, each delayed 0 or 1: some periods are hit twice.
    df = run(_delayed({"min": 0, "max": 1}, at=list(range(100))))
    x = df[df.location == "a"]["x"].to_numpy()
    assert x.max() == 2.0
    # Every effect that lands inside the series is counted once.
    assert x.sum() in (99.0, 100.0)


def test_negative_or_fractional_delay_is_refused():
    with pytest.raises(ValueError, match="whole periods"):
        _delayed(-1)
    with pytest.raises(ValueError, match="whole periods"):
        _delayed({"min": 1.5, "max": 3})


def test_a_series_linked_only_by_a_shared_event_is_not_called_unused():
    from dsl.core.config.scenario_warnings import validate_scenario

    config = parse_config({
        "seed": 1, "period": "monthly", "n_total": 24,
        "locations": {"a": {"population": 1000}},
        "events": {"storm": {"at": [3]}},
        "series": [
            {"name": "rainfall", "generate": "flat", "events": {"storm": {"add": 100}}},
            {"name": "humidity", "generate": "flat"},
            {"name": "disease_cases", "generate": "flat", "params": {"level": 0},
             "counts": {}, "events": {"storm": {"add": 1.0, "delay": 2}}},
        ],
    })
    unused = [w for w in validate_scenario(config) if "nothing depends on it" in w]
    assert len(unused) == 1 and "humidity" in unused[0]


# ---------------------------------------------------------------- effect


def _effect_scenario(ratio, **dep):
    return {
        "seed": 1, "period": "monthly", "n_total": 40, "start_period": "2010-01",
        "locations": {"a": {"population": 100000}},
        "events": {"regn": {"at": [10, 25]}},
        "series": [
            {"name": "rainfall", "generate": "flat", "params": {"level": 0, "noise": 0},
             "events": {"regn": {"add": 100}}},
            {"name": "disease_cases", "counts": {"median_rate": 0.01, "max_rate": 0.3},
             "depends_on": [{"series": "rainfall", "lag": 3,
                             "effect": {"ratio": ratio, "per": 100}, **dep}]},
        ],
    }


@pytest.mark.parametrize("ratio", [1.0, 1.1, 1.5, 3.0])
def test_effect_plants_exactly_that_ratio(ratio):
    y = run(parse_config(_effect_scenario(ratio)), expected=True)["disease_cases"].to_numpy()
    assert y[13] / y[12] == pytest.approx(ratio, rel=1e-9)
    assert y[12] == pytest.approx(1000)  # quiet months stay at median_rate


def test_effect_survives_a_round_trip_through_metadata():
    from dsl.core.pipeline.metadata import build_metadata

    config = parse_config(_effect_scenario(1.5))
    again = parse_config(build_metadata(config)["scenario"])
    assert again.series[1].depends_on[0].weight == config.series[1].depends_on[0].weight


@pytest.mark.parametrize("dep, message", [
    ({"weight": 0.5}, "not both"),
    ({"standardize": True}, "one or the other"),
])
def test_effect_refuses_what_it_cannot_mean(dep, message):
    with pytest.raises(ValueError, match=message):
        parse_config(_effect_scenario(1.5, **dep))


def test_effect_past_max_rate_is_refused():
    with pytest.raises(ValueError, match="max_rate"):
        parse_config(_effect_scenario(40))


def test_an_event_ratio_plants_that_many_times_the_cases_after_its_delay():
    data = _effect_scenario(1.0)
    data["series"][1]["events"] = {"regn": {"ratio": 2.5, "delay": 4}}
    y = run(parse_config(data), expected=True)["disease_cases"].to_numpy()
    assert y[14] / y[12] == pytest.approx(2.5, rel=1e-9)
    assert y[10] == pytest.approx(y[12])


def test_an_event_ratio_needs_a_count_series():
    data = _effect_scenario(1.0)
    data["series"][0]["events"] = {"regn": {"ratio": 2.0}}
    with pytest.raises(ValueError, match="needs a 'counts:' series"):
        parse_config(data)


def test_count_with_at_fires_at_those_periods_plus_count_more():
    fired = np.flatnonzero(_mask(count=4, min_gap=6, between=(6, 100), at=[119]))
    assert 119 in fired and len(fired) == 5


def test_two_ratio_sweeps_are_named_by_what_they_belong_to():
    from dsl.cli.sweep import expand_sweeps

    data = _effect_scenario({"sweep": [1, 3]})
    data["events"]["topp"] = {"at": [5]}
    data["series"][1]["events"] = {"topp": {"ratio": {"sweep": [1, 3]}}}
    labels = {label for label, _, _ in expand_sweeps(data)}
    assert any("topp_ratio" in x and "rainfall_ratio" in x for x in labels), labels


@pytest.mark.parametrize("seed", range(20))
def test_drawn_events_keep_their_gap_to_the_listed_ones(seed):
    fired = np.flatnonzero(_mask(seed, count=4, min_gap=6, between=(6, 60), at=[30]))
    assert len(fired) == 5 and 30 in fired and np.diff(fired).min() >= 6


def test_a_listed_event_can_leave_exactly_one_placement():
    fired = _mask(count=2, min_gap=5, between=(0, 10), at=[5])
    assert list(np.flatnonzero(fired)) == [0, 5, 10]
    with pytest.raises(ValueError, match="don't fit"):
        _mask(count=3, min_gap=5, between=(0, 10), at=[5])


def test_a_ratio_with_an_add_range_is_a_message_not_a_traceback():
    with pytest.raises(ValueError, match="not both"):
        parse_config({
            "period": "monthly", "n_total": 40, "events": {"storm": {"at": [5]}},
            "locations": {"a": {"population": 1000}},
            "series": [{"name": "disease_cases", "counts": {}, "events": {
                "storm": {"ratio": 2, "add": {"min": 1, "max": 2}}}}]})
