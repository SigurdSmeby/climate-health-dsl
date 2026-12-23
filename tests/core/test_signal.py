"""The two steps every series can go through: a causal delay, and gaps."""
import numpy as np
import pytest

from dsl.core.pipeline.signal import apply_missing, shift


@pytest.mark.parametrize("n, expected", [
    (0, [1, 2, 3, 4]), (2, [np.nan, np.nan, 1, 2]), (4, [np.nan] * 4), (9, [np.nan] * 4),
])
def test_shift_is_causal_and_never_wraps(n, expected):
    series = np.array([1, 2, 3, 4])
    np.testing.assert_array_equal(shift(series, n), expected)
    assert list(series) == [1, 2, 3, 4]


def test_missing_blanks_about_the_rate_and_leaves_the_rest_alone():
    series = np.arange(10_000.0)
    a, b = (apply_missing(series, 0.3, np.random.default_rng(7)) for _ in range(2))
    np.testing.assert_array_equal(a, b)
    assert np.isnan(a).mean() == pytest.approx(0.3, abs=0.03)
    kept = ~np.isnan(a)
    np.testing.assert_array_equal(a[kept], series[kept])
    assert not np.isnan(series).any()
