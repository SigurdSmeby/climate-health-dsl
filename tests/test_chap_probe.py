"""How tools/chap_probe.py scores a model's answers against the planted truth."""
import pandas as pd
import pytest

from tools.chap_probe import summarise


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
