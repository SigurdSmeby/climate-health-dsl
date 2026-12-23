"""The event half of the schema: when an event fires, and what it does.

``EventSpec`` is an entry under ``events:`` and draws the periods it fires
in. ``EventEffectSpec`` is how one series reacts to it. Both are part of the
scenario ``schema.py`` puts together.
"""
import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

# Every model: extra="forbid" rejects typo'd keys; allow_inf_nan=False rejects
# NaN/Inf in float fields (a non-finite weight would corrupt the output).
_STRICT = ConfigDict(extra="forbid", allow_inf_nan=False)


class RangeSpec(BaseModel):
    """A uniform range, drawn per event rather than fixed.

    A single number means every event has exactly that strength, so a model
    can match it by memorising the constant. A range makes each one differ,
    which asks the harder question: did the model recover how *hard* the
    event was, not just when it happened.
    """

    model_config = _STRICT

    min: float
    max: float

    @model_validator(mode="after")
    def _check_order(self) -> "RangeSpec":
        """Check the range is non-empty.

        Returns:
            self, unchanged, if min < max.

        Errors Caught (raised to caller):
            ValueError: If min is not below max.
        """
        if self.min >= self.max:
            raise ValueError(
                f"min ({self.min}) must be below max ({self.max})."
            )
        return self

    def draw(self, size: int, rng: np.random.Generator) -> np.ndarray:
        """Draw ``size`` values uniformly from the range.

        Args:
            size: How many values to draw.
            rng: Seeded generator, so the draws are reproducible.

        Returns:
            An array of ``size`` floats in [min, max).
        """
        return rng.uniform(self.min, self.max, size=size)


class EventSpec(BaseModel):
    """A named shock under ``events:`` — when it fires.

    Exactly one of ``rate`` (each period independently, seeded), ``count``
    (that many periods drawn at random, seeded), explicit ``at`` periods or
    ``per_fold``: two sources of truth for the timing would be ambiguous. Events are regional — drawn once and shared by every location,
    so a storm hits the whole region in the same periods.
    """

    model_config = _STRICT

    rate: float | None = Field(default=None, ge=0.0, le=1.0)
    at: list[int] | None = None
    # Resolved into `at` once the split is known, so every fold's TEST half
    # holds this many — otherwise the author must work out the fold
    # boundaries by hand and redo it whenever k or n_total changes. A list
    # gives a count per fold, in order, for deliberately uneven coverage.
    per_fold: int | list[int] | None = None
    # A number, so a sweep can vary how many events a dataset holds; a list
    # under `at` can't be swept. Drawn uniformly over every placement that
    # keeps `min_gap` periods between events, inside `between` (inclusive).
    count: int | None = Field(default=None, ge=0)
    min_gap: int = Field(default=1, ge=1)
    between: tuple[int, int] | None = None
    # Calendar months (1-12) the event may fire in, so a storm can be kept to
    # the rainy season. Works with `rate` and `count`.
    months: list[int] | None = None

    @model_validator(mode="after")
    def _check_timing(self) -> "EventSpec":
        """Check exactly one timing source is given, and that it is usable.

        Returns:
            self, unchanged, if the timing is well formed.

        Errors Caught (raised to caller):
            ValueError: If not exactly one of rate/at/per_fold is set, or any
                listed period is negative.
        """
        given = sum(
            x is not None
            for x in (self.rate, self.at, self.per_fold, self.count)
        )
        # `count` with `at`: the listed periods plus that many random ones,
        # so a probe can take away one known firing of an ordinary event.
        if self.count is not None and self.at is not None:
            given -= 1
        if given != 1:
            raise ValueError(
                "an event needs exactly one of 'rate' (fires randomly), 'at' "
                "(fires at these periods), 'count' (this many random periods) "
                f"or 'per_fold' (one per fold's test half); {given} were given."
            )
        if self.count is None and (
            self.min_gap != 1 or self.between is not None
        ):
            raise ValueError(
                "'min_gap' and 'between' only apply to an event with 'count'."
            )
        if self.months is not None:
            if (self.at is not None and self.count is None) or self.per_fold is not None:
                raise ValueError(
                    "'months' only applies to an event with 'rate' or "
                    "'count'; 'at' and 'per_fold' already name the periods."
                )
            if not self.months or any(not 1 <= m <= 12 for m in self.months):
                raise ValueError(
                    f"'months' must be calendar months 1-12, got {self.months}."
                )
        if self.between is not None and not 0 <= self.between[0] <= self.between[1]:
            raise ValueError(
                f"'between' must be [first, last] with 0 <= first <= last, "
                f"got {list(self.between)}."
            )
        if self.per_fold is not None:
            counts = (
                self.per_fold
                if isinstance(self.per_fold, list)
                else [self.per_fold]
            )
            if not counts:
                raise ValueError("'per_fold' must not be an empty list.")
            if any(n < 0 for n in counts):
                raise ValueError(
                    f"'per_fold' counts must be >= 0, got {self.per_fold}."
                )
            if not isinstance(self.per_fold, list) and self.per_fold < 1:
                raise ValueError(
                    "'per_fold' must be >= 1; use a list like [1, 0, 1] to "
                    "leave a specific fold empty on purpose."
                )
            return self
        # An empty `at` is allowed: `per_fold: [0, 0, 0]` resolves to exactly
        # that, and metadata.json records the RESOLVED scenario, so rejecting
        # it left a run unable to reproduce itself from its own sidecar. An
        # event that never fires is a legitimate thing to declare, and the
        # fold report already warns about folds that test nothing.
        if self.at is not None and any(period < 0 for period in self.at):
            raise ValueError(f"'at' periods must be >= 0, got {self.at}.")
        return self

    def periods(
        self,
        n_total: int,
        rng: np.random.Generator,
        months: "np.ndarray | None" = None,
    ) -> np.ndarray:
        """Return the periods this event fires in.

        Args:
            n_total: Length of the series, so a rate draw covers every period.
            rng: Seeded generator, used only for a rate-driven event.
            months: The calendar month (1-12) of every period, or None when
                the resolution has none (yearly). Needed only if the event
                sets ``months``.

        Returns:
            A boolean mask of length n_total, True where the event fires.
            Example: array([False, False, True, False, ...]) for at=[2].

        Errors Caught (raised to caller):
            ValueError: If ``count`` events with ``min_gap`` don't fit in
                ``between`` (or the series), or ``months`` is set on a
                resolution without calendar months.
        """
        allowed = np.ones(n_total, dtype=bool)
        if self.months is not None:
            if months is None:
                raise ValueError(
                    "'months' needs a resolution with calendar months; "
                    "yearly periods have none."
                )
            allowed = np.isin(months, self.months)
        if self.count is not None:
            first, last = self.between or (0, n_total - 1)
            close = [p for p in self.at or []
                     if first - self.min_gap < p < last + self.min_gap]
            if close:
                # The listed firings take room among the random ones.
                for p in close:
                    allowed[max(p - self.min_gap + 1, 0):p + self.min_gap] = False
                mask = self._draw_count_around(allowed, rng)
            elif self.months is None:
                mask = self._draw_count(n_total, rng)
            else:
                mask = self._draw_count_in(allowed, rng)
            mask[self.at or []] = True
            return mask
        if self.at is not None:
            mask = np.zeros(n_total, dtype=bool)
            mask[self.at] = True
            return mask
        return (rng.random(n_total) < self.rate) & allowed

    def _draw_count_around(
        self, allowed: np.ndarray, rng: np.random.Generator
    ) -> np.ndarray:
        """Place ``count`` events in the allowed periods, ``min_gap`` apart.

        Counts how many placements each choice leaves open and picks in that
        proportion, so every valid placement is equally likely, also when
        they are a tight fit.
        """
        first, last = self.between or (0, len(allowed) - 1)
        last = min(last, len(allowed) - 1)
        k, gap = self.count, self.min_gap
        # ways[i][j]: how to place j events in periods i..last.
        ways = [[1] + [0] * k for _ in range(last + 1 + gap)]
        for i in range(last, first - 1, -1):
            for j in range(1, k + 1):
                ways[i][j] = ways[i + 1][j] + (ways[i + gap][j - 1] if allowed[i] else 0)
        if k and (first > last or not ways[first][k]):
            raise ValueError(
                f"{k} events at least {gap} periods apart, and as far from "
                f"the periods in 'at', don't fit in periods {first}..{last}."
            )
        mask = np.zeros(len(allowed), dtype=bool)
        i, left = first, k
        while left:
            if allowed[i] and rng.random() < ways[i + gap][left - 1] / ways[i][left]:
                mask[i] = True
                left -= 1
                i += gap
            else:
                i += 1
        return mask

    def _draw_count_in(
        self, allowed: np.ndarray, rng: np.random.Generator
    ) -> np.ndarray:
        """Place ``count`` events among the allowed periods, by rejection.

        Allowed periods are not contiguous, so the exact spread trick in
        ``_draw_count`` does not apply. Redrawing until the gaps hold is
        still uniform over every valid placement.
        """
        # ponytail: rejection sampling; a tight fit (few allowed periods, big
        # gap) can need many tries. Switch to a constructive draw if it bites.
        first, last = self.between or (0, len(allowed) - 1)
        candidates = np.flatnonzero(allowed)
        candidates = candidates[(candidates >= first) & (candidates <= last)]
        k = self.count
        mask = np.zeros(len(allowed), dtype=bool)
        if k == 0:
            return mask
        if len(candidates) >= k:
            for _ in range(10_000):
                picked = np.sort(rng.choice(candidates, size=k, replace=False))
                if k == 1 or np.diff(picked).min() >= self.min_gap:
                    mask[picked] = True
                    return mask
        raise ValueError(
            f"could not place {k} events at least {self.min_gap} periods "
            f"apart in months {self.months} within periods {first}..{last}."
        )

    def _draw_count(self, n_total: int, rng: np.random.Generator) -> np.ndarray:
        """Place ``count`` events uniformly among the placements that fit.

        Drawing k slots from a range shrunk by the (k-1)*(min_gap-1) periods
        the gaps need, then spreading them back out, hits every valid
        placement with equal probability and never needs a retry.
        """
        first, last = self.between or (0, n_total - 1)
        last = min(last, n_total - 1)
        k, gap = self.count, self.min_gap
        room = last - first + 1 - max(k - 1, 0) * (gap - 1)
        if room < k:
            raise ValueError(
                f"{k} events at least {gap} periods apart don't fit in "
                f"periods {first}..{last}."
            )
        slots = np.sort(rng.choice(room, size=k, replace=False))
        mask = np.zeros(n_total, dtype=bool)
        mask[first + slots + np.arange(k) * (gap - 1)] = True
        return mask


class EventEffectSpec(BaseModel):
    """What an event does to one series when it fires.

    ``multiplier`` scales the series (proportional: it grows with the series'
    own level and can never move a series sitting at zero); ``add`` shifts it
    by a fixed amount regardless of level. Both are signed, so one event can
    raise rainfall and lower temperature in the same period.
    """

    model_config = _STRICT

    # A number is exact; a {min, max} range is drawn per event, so each one
    # differs.
    multiplier: float | RangeSpec | None = None
    add: float | RangeSpec | None = None
    # On a count series: this many times as many cases. Resolved into `add`
    # on the logit scale when the series is read, exact at median_rate.
    ratio: float | None = Field(default=None, gt=0)
    # Periods between the event and its effect on this series. A {min, max}
    # range is drawn per event (whole periods, both ends included), so each
    # event in one dataset can land after a different delay.
    delay: int | RangeSpec | None = None

    @model_validator(mode="after")
    def _check_effect(self) -> "EventEffectSpec":
        """Check exactly one of multiplier/add is given.

        Returns:
            self, unchanged, if exactly one effect is set.

        Errors Caught (raised to caller):
            ValueError: If neither or both are set.
        """
        given = [x for x in (self.multiplier, self.add, self.ratio) if x is not None]
        # metadata.json records ratio and the add it resolved into; the
        # series resolver checks those agree.
        if self.ratio is not None and self.add is not None and self.multiplier is None:
            given = [self.ratio]
        if len(given) != 1:
            raise ValueError(
                "an event effect needs exactly one of 'multiplier' (scales "
                "the series), 'add' (shifts it by a fixed amount) or 'ratio' "
                "(times as many cases, on a count series)."
            )
        d = self.delay
        ends = [d] if isinstance(d, int) else [d.min, d.max] if d else []
        if any(x < 0 or x != int(x) for x in ends):
            raise ValueError(
                f"'delay' must be whole periods >= 0, got {ends}."
            )
        return self

    def landings(
        self, mask: np.ndarray, rng: "np.random.Generator | None"
    ) -> tuple[np.ndarray, "float | np.ndarray"]:
        """Where each firing's effect lands, and how strong it is.

        Strength is drawn before delay, so adding a delay never changes the
        strengths an existing scenario drew. A landing past the end is kept
        here; ``apply`` drops it.

        Args:
            mask: Boolean mask of the periods the event fires in.
            rng: Seeded generator, needed when strength or delay is a range.

        Returns:
            (landing periods, strength): one landing per firing, in order;
            strength is a number or one value per firing.

        Errors Caught (raised to caller):
            ValueError: If a range is used but no rng was given.
        """
        fired = np.flatnonzero(mask)
        effect = self.multiplier if self.multiplier is not None else self.add
        needs_rng = isinstance(effect, RangeSpec) or isinstance(self.delay, RangeSpec)
        if needs_rng and rng is None:
            raise ValueError(
                "a {min, max} event effect needs a random generator; "
                "this is an internal error, not a scenario problem."
            )
        strength = (
            effect.draw(len(fired), rng) if isinstance(effect, RangeSpec) else effect
        )
        if isinstance(self.delay, RangeSpec):
            fired = fired + rng.integers(
                int(self.delay.min), int(self.delay.max) + 1, size=len(fired)
            )
        elif self.delay:
            fired = fired + self.delay
        return fired, strength

    def apply(
        self,
        values: np.ndarray,
        mask: np.ndarray,
        rng: "np.random.Generator | None" = None,
        skip: int | None = None,
    ) -> np.ndarray:
        """Apply this effect wherever the event fires.

        Args:
            values: The series so far.
            mask: Boolean mask of the periods the event fires in.
            rng: Seeded generator, needed only when the effect is a range —
                each firing then gets its own strength.
            skip: Leave out the firing in this period. It is still drawn for,
                so the other firings keep their own strength and delay.

        Returns:
            A copy of values with the effect applied at the masked periods.

        Errors Caught (raised to caller):
            ValueError: If the effect is a range but no rng was given.
        """
        out = values.copy()
        at, strength = self.landings(mask, rng)
        strength = np.broadcast_to(strength, at.shape).astype(float)
        inside = at < len(out)
        if skip is not None:
            inside &= np.flatnonzero(mask) != skip
        # .at, not fancy assignment: two events delayed into the same period
        # must both count.
        if self.multiplier is not None:
            np.multiply.at(out, at[inside], strength[inside])
        else:
            np.add.at(out, at[inside], strength[inside])
        return out
