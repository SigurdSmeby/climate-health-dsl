"""Ground-truth recovery: prove the simulator embeds the lag it claims.

This is the validity check for the whole project. A scenario declares
"disease follows this driver by k periods"; if a simple statistical check
on the OUTPUT recovers that same k, the relationship is genuinely in the
data — known ground truth, not an assumption.

Method: for each candidate shift s, correlate the driver with the disease
series moved s periods earlier; the best-correlating shift is the
recovered lag.

Note on drivers: the recovery scenario uses an APERIODIC driver
(seasonal_smooth with amplitude 0, i.e. pure noise around a mean). With a
seasonal driver, the disease's own seasonal baseline correlates with the
driver too and can bias the recovered lag by a period — a real
epidemiological confound (seasonality masks lag structure), not a bug.
The seasonal case is covered separately with a ±1 tolerance.
"""
import numpy as np

from dsl.core.config.schema import parse_config
from dsl.core.pipeline.engine import run

TRUE_LAG = 5
MAX_SHIFT = 12


def recovered_lag(driver: np.ndarray, cases: np.ndarray) -> int:
    """Return the shift whose driver↔cases correlation is strongest."""
    n = len(driver)
    correlations = []
    for shift in range(MAX_SHIFT + 1):
        shifted_cases = cases[shift:]
        aligned_driver = driver[: n - shift]
        valid = ~np.isnan(shifted_cases)
        correlations.append(
            np.corrcoef(aligned_driver[valid], shifted_cases[valid])[0, 1]
        )
    return int(np.argmax(correlations))


def test_recovers_known_lag_from_aperiodic_driver():
    # One noisy driver causes disease with lag 5. Four years of weekly data
    # gives the correlation plenty of signal.
    config = parse_config(
        {
            "period": "weekly",
            "n_total": 208,
            "seed": 42,
            "locations": {"loc": {"population": 100_000}}, "series": [
                {
                    "name": "rainfall",
                    "generate": "seasonal_smooth",
                    # amplitude 0 + noise: an aperiodic (pure-noise) driver,
                    # so the seasonal baseline cannot confound the lag.
                    "params": {"mean": 10.0, "amplitude": 0.0, "noise": 2.0},
                }, {"name": "disease_cases", "counts": {}, "depends_on": [
                    {"series": "rainfall", "lag": TRUE_LAG, "weight": 2.0, "standardize": True}
                ]}],
        }
    )
    df = run(config)
    lag = recovered_lag(df["rainfall"].to_numpy(), df["disease_cases"].to_numpy())
    assert lag == TRUE_LAG


def test_recovery_is_stable_across_seeds():
    # The embedded relationship must not depend on a lucky seed.
    for seed in (0, 1, 2):
        config = parse_config(
            {
                "period": "weekly",
                "n_total": 208,
                "seed": seed,
                "locations": {"loc": {"population": 100_000}}, "series": [
                    {
                        "name": "rainfall",
                        "generate": "seasonal_smooth",
                        "params": {"mean": 10.0, "amplitude": 0.0, "noise": 2.0},
                    }, {"name": "disease_cases", "counts": {}, "depends_on": [
                        {"series": "rainfall", "lag": TRUE_LAG, "weight": 2.0, "standardize": True}
                    ]}],
            }
        )
        df = run(config)
        lag = recovered_lag(
            df["rainfall"].to_numpy(), df["disease_cases"].to_numpy()
        )
        assert lag == TRUE_LAG, f"seed {seed} recovered {lag}, expected {TRUE_LAG}"


def test_seasonal_driver_recovers_lag_within_one_period():
    # The realistic case: a seasonal rainfall driver. The disease's own
    # seasonal baseline correlates with it and can pull the estimate off by
    # one period — so the assertion allows ±1. The exact-recovery guarantee
    # is the aperiodic test above.
    config = parse_config(
        {
            "period": "weekly",
            "n_total": 208,
            "seed": 42,
            "locations": {"loc": {"population": 100_000}}, "series": [
                {
                    "name": "rainfall",
                    "generate": "seasonal_spike",
                    "params": {"spike_center": 20, "spike_width": 4.0},
                }, {"name": "disease_cases", "counts": {}, "depends_on": [
                    {"series": "rainfall", "lag": TRUE_LAG, "weight": 2.0, "standardize": True}
                ]}],
        }
    )
    df = run(config)
    lag = recovered_lag(df["rainfall"].to_numpy(), df["disease_cases"].to_numpy())
    assert abs(lag - TRUE_LAG) <= 1


def test_every_disease_is_counted_against_the_recorded_population():
    """The `population` column must be the headcount every count series used.

    Population was drawn with the series name in the RNG key, so each
    disease got its own draw while only the first reached the column. With
    a generated (non-constant) population, every count series after the
    first was scaled against a headcount the output never records — the
    dataset silently disagreeing with its own description.
    """
    from dsl.core.pipeline import engine

    config = parse_config(
        {
            "period": "monthly",
            "n_total": 24,
            "seed": 7,
            "locations": {
                "loc": {
                    "population": {
                        "generate": "linear_trend",
                        "params": {"start": 100_000, "slope": 90, "noise": 300},
                    }
                }
            },
            "series": [
                {
                    "name": "rainfall",
                    "generate": "seasonal_spike",
                    "params": {"spike_center": 7},
                },
                {
                    "name": "dengue",
                    "counts": {},
                    "depends_on": [{"series": "rainfall", "lag": 1, "weight": 1.0, "standardize": True}],
                },
                {
                    "name": "disease_cases",
                    "counts": {},
                    "depends_on": [{"series": "rainfall", "lag": 2, "weight": 1.0, "standardize": True}],
                },
            ],
        }
    )

    # Capture what each count series actually scaled against, rather than
    # inferring it from the counts — two draws can agree by luck on a
    # constant population, which is the case that used to hide this.
    used: list[np.ndarray] = []
    original = engine._resolve_population

    def spy(*args):
        resolved = original(*args)
        used.append(resolved)
        return resolved

    engine._resolve_population = spy
    try:
        frame = engine.run(config)
    finally:
        engine._resolve_population = original

    assert len(used) == 2, "expected one population draw per count series"
    recorded = frame["population"].to_numpy()
    assert not np.all(recorded == recorded[0]), (
        "a constant population hides the bug; this scenario must generate one"
    )
    for i, drawn in enumerate(used):
        assert np.array_equal(drawn, recorded), (
            f"count series {i} was scaled against a population the output "
            f"does not record: used {drawn[:3]}, column holds {recorded[:3]}"
        )
