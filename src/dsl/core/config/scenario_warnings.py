"""Warnings about a scenario that is legal but looks like a mistake.

Each function looks for one thing and yields a message per case it finds.
None of them raises: what cannot run at all is refused in ``schema.py``. To
add a warning, write a function and list it in ``_CHECKS``.
"""
from collections.abc import Iterator

from dsl.core.config.events import RangeSpec
from dsl.core.config.schema import ScenarioConfig, _transform_lag
from dsl.core.pipeline.periods import parse_period, periods_per_year

# Seasonal generators that count position from row 0. seasonal_spike is
# anchored to the calendar instead, so it is deliberately absent.
_CYCLE_FROM_ROW_ZERO = ("seasonal_smooth",)


def validate_scenario(config: ScenarioConfig) -> list[str]:
    """Soft validation: return warnings for suspicious-but-legal scenarios.

    These warnings do not stop execution — the CLI prints them and proceeds.

    Args:
        config: A validated ScenarioConfig.

    Returns:
        A list of warning messages (empty if no issues found).
        Example: ["series 'rainfall' is declared but nothing depends on it "
        "(decoy/confounder, or a mistake?)"]
    """
    return [warning for check in _CHECKS for warning in check(config)]


def _probe_out_of_reach(config: ScenarioConfig) -> Iterator[str]:
    """A probe whose forecast window the event cannot reach."""
    for name, probe in config.probes.items():
        delays = _effect_delays(config, probe.event)
        if delays and not any(1 <= d <= probe.horizon for d in delays):
            shown = ", ".join(str(d) for d in sorted(delays))
            yield (
                f"probe '{name}': '{probe.event}' reaches the case counts "
                f"after {shown} periods, but the forecast covers 1 to "
                f"{probe.horizon}. The truth will show no effect, as if "
                f"nothing was planted. "
                + ("Raise 'horizon'." if max(delays) > probe.horizon
                   else "Give the effect a lag of at least 1.")
            )


def _unused_series(config: ScenarioConfig) -> Iterator[str]:
    """A series nothing depends on: a decoy, or a mistake."""
    # Orphan series may be an intentional decoy/confounder → warning only.
    used = {dep.series for spec in config.series for dep in spec.depends_on}
    # A series that shares an event with another is linked through it: the
    # same storm raises rainfall and, after a delay, disease.
    for event in config.events:
        reacting = [spec.name for spec in config.series if event in spec.events]
        if len(reacting) > 1:
            used.update(reacting)
    for spec in config.series:
        # A count series is an output in its own right, so it is never orphaned.
        if spec.name not in used and spec.counts is None:
            yield (
                f"series '{spec.name}' is declared but nothing depends on it "
                f"(decoy/confounder, or a mistake?)"
            )


def _unused_events(config: ScenarioConfig) -> Iterator[str]:
    """An event no series reacts to."""
    reacted_to = {name for spec in config.series for name in spec.events}
    for name in config.events:
        if name not in reacted_to:
            yield (
                f"event '{name}' is declared but no series reacts to it; it "
                f"will have no effect on the output."
            )


def _no_disease(config: ScenarioConfig) -> Iterator[str]:
    """A scenario with climate only."""
    if not any(spec.counts is not None for spec in config.series):
        yield (
            "no series has a 'counts' block, so the dataset has no disease "
            "signal — only climate columns."
        )


def _mostly_missing(config: ScenarioConfig) -> Iterator[str]:
    """A series with half or more of its values blanked."""
    for spec in config.series:
        if spec.missing_rate >= 0.5:
            yield (
                f"series '{spec.name}' has missing_rate {spec.missing_rate}; "
                f"half or more of its values will be NaN."
            )


def _shorter_than_a_year(config: ScenarioConfig) -> Iterator[str]:
    """Too few periods to see the season."""
    cycle = periods_per_year(config.period)
    if config.n_total < cycle:
        yield (
            f"n_total ({config.n_total}) is shorter than one seasonal cycle "
            f"({cycle} {config.period} periods); seasonality will not be visible."
        )


def _season_out_of_phase(config: ScenarioConfig) -> Iterator[str]:
    """A season that does not follow the calendar labels."""
    # Generators that start their cycle at row 0 rather than at the calendar
    # year, so a mid-year start leaves them out of phase with their labels.
    if config.start_period is not None:
        _, offset = parse_period(config.start_period, config.period)
        if offset != 0:
            for spec in config.series:
                if spec.generate in _CYCLE_FROM_ROW_ZERO:
                    yield (
                        f"series '{spec.name}' uses '{spec.generate}', which "
                        f"starts its cycle at the first row rather than at "
                        f"the calendar year, so with start_period "
                        f"'{config.start_period}' its seasonal phase does "
                        f"not match the period labels."
                    )


def _split_problems(config: ScenarioConfig) -> Iterator[str]:
    """A split that leaks, or a fold with nothing to learn from."""
    # If the largest lag covers the whole training split, every training
    # target is warm-up NaN — nothing to learn from.
    # Weight 0 is skipped outright when the signal is built, so such a
    # parent blanks nothing and must not count towards the warm-up —
    # otherwise a decoy with a long lag warns about folds it cannot
    # affect.
    deps = [
        dep
        for spec in config.series
        for dep in spec.depends_on
        if dep.weight != 0
    ]
    max_lag = max(
        (d.lag + _transform_lag(d.transforms) for d in deps), default=0
    )
    if config.split is not None:
        if config.split.scheme == "blocked":
            yield (
                "split scheme 'blocked' trains on periods that come AFTER "
                "the test block, so a fold can leak the future into training; "
                "use 'expanding' to evaluate forecasting."
            )
        folds = config.folds()
        if deps and folds:
            shortest = min(len(f.train_periods) for f in folds)
            if max_lag >= shortest:
                yield (
                    f"max dependency lag ({max_lag}) covers the whole "
                    f"training split of the shortest fold ({shortest} "
                    f"periods); that fold has no observed values to learn "
                    f"from (all warm-up NaN)."
                )


def _multiplied_zero(config: ScenarioConfig) -> Iterator[str]:
    """An event that scales a series pinned at zero."""
    # `multiplier` scales what is already there, so on a series pinned at
    # zero the event fires and changes nothing: the dataset holds no trace
    # of something the scenario declares. `flat` with no spread is the case
    # that is certain from the YAML alone — a zero-CENTRED series (one with
    # no `generate:`, say) can also swallow it, but only at the periods it
    # happens to cross zero, which is not knowable before generating.
    for var in config.series:
        if var.generate != "flat":
            continue
        if var.params.get("level", 0.0) != 0.0 or var.params.get("noise", 1.0) != 0.0:
            continue
        for event_name, effect in (var.events or {}).items():
            if effect.multiplier is not None:
                yield (
                    f"series '{var.name}' is flat at zero and reacts to "
                    f"event '{event_name}' with 'multiplier', which scales "
                    f"what is already there; zero times anything is zero, so "
                    f"the event would fire and leave no trace in the data. "
                    f"Use 'add' to shift it by a fixed amount."
                )


def _multiplied_count(config: ScenarioConfig) -> Iterator[str]:
    """An event that scales a count series."""
    # A count series' signal is on the logit scale, centred near zero by
    # the standardizing its parents go through. Multiplying there scales
    # distance from the centre rather than the case count: a storm with
    # multiplier 3 HALVED the cases in a period whose signal was negative.
    for var in config.series:
        if var.counts is None:
            continue
        for event_name, effect in (var.events or {}).items():
            if effect.multiplier is not None:
                yield (
                    f"series '{var.name}' reacts to event '{event_name}' "
                    f"with 'multiplier', but a counted series' signal sits "
                    f"on the logit scale around zero, so scaling it moves "
                    f"cases DOWN wherever the signal is negative. Use 'add' "
                    f"to shift the rate in one direction, or put the event "
                    f"on a driver instead."
                )


def _count_with_own_base(config: ScenarioConfig) -> Iterator[str]:
    """A count series whose own base drowns its drivers."""
    # A count series' own base is added UNSTANDARDIZED to its parents'
    # standardized contributions, so a large constant base dominates the
    # signal and pins the rate at its ceiling — the drivers then barely
    # move the counts, which is the opposite of what the scenario says.
    for var in config.series:
        if var.counts is None or var.generate is None or not var.depends_on:
            continue
        # Only when the base is big enough to matter. Parents with
        # `standardize: true` contribute roughly ±1, so a base of that order
        # rides along with them; measured, a flat level of 5 already
        # collapses the case range from 19,179 wide to 1,507, while a level
        # of 0 changes nothing. A warning that fires on the harmless case
        # teaches the reader to ignore it.
        level = var.params.get("level")
        if not isinstance(level, (int, float)) or abs(level) <= 1:
            continue
        yield (
            f"series '{var.name}' has both 'generate: {var.generate}' "
            f"(level {level}) and 'counts:', so its own base is added to "
            f"its drivers' contributions on the logit scale, where a few "
            f"units are enough to pin the rate near its ceiling or floor "
            f"and hide what the drivers do. Drop 'generate:' to "
            f"let the drivers shape it, or keep the base near zero."
        )


def _one_source_for_all(config: ScenarioConfig) -> Iterator[str]:
    """One real series copied to every location."""
    # A fixed source_location feeds ONE real series to every output location
    # — a likely surprise with several locations.
    if len(config.locations) > 1:
        for var in config.series:
            if var.generate == "from_csv" and var.params.get("source_location"):
                yield (
                    f"series '{var.name}' uses from_csv with a fixed "
                    f"source_location '{var.params['source_location']}', but the "
                    f"scenario has {len(config.locations)} locations; every "
                    f"location will get the same real series."
                )


def _effect_delays(config: "ScenarioConfig", event: str) -> set[int]:
    """Every delay, in periods, from an event to a count series it moves.

    Follows the event through the series that react to it and everything that
    depends on them. A control (weight 0, ratio 1) moves nothing, so it adds
    no delay. Transforms other than ``distributed_lag`` are taken as immediate.
    """
    by_name = {spec.name: spec for spec in config.series}
    reached: dict[str, set[int]] = {}
    for name in config.series_order():
        spec = by_name[name]
        delays: set[int] = set()
        effect = spec.events.get(event)
        if effect is not None and effect.add != 0 and effect.multiplier != 1:
            wait = effect.delay or 0
            delays |= (
                set(range(int(wait.min), int(wait.max) + 1))
                if isinstance(wait, RangeSpec) else {wait}
            )
        for dep in spec.depends_on:
            if dep.weight == 0:
                continue
            lags = {dep.lag}
            for tf in dep.transforms:
                steps = [0]
                if tf.name == "distributed_lag":
                    steps = [i for i, w in enumerate(tf.params.get("weights") or []) if w]
                lags = {a + b for a in lags for b in steps}
            delays |= {a + b for a in reached[dep.series] for b in lags}
        # Nothing past the end of the series can matter.
        reached[name] = {d for d in delays if d < config.n_total}
    return {d for s in config.series if s.counts is not None for d in reached[s.name]}


# In the order they are printed.
_CHECKS = (
    _probe_out_of_reach,
    _unused_series,
    _unused_events,
    _no_disease,
    _mostly_missing,
    _shorter_than_a_year,
    _season_out_of_phase,
    _split_problems,
    _multiplied_zero,
    _multiplied_count,
    _count_with_own_base,
    _one_source_for_all,
)
