"""Expand a scenario dict holding ``{sweep: ...}`` values into one dict per
combination.

A sweep lives where the parameter lives::

    series:
      - name: rainfall
        params:
          spike_height: {sweep: [10, 20, 30]}

This runs on the loaded YAML dict, BEFORE the schema sees it, for two
reasons. A swept value is not a legal value of its own field (``lag:
{sweep: [1, 2]}`` is not an int), and ``params:`` is an untyped ``dict`` in
the schema — so an unexpanded sweep there would sail past validation and
fail much later, inside a generator, with a message about a dict where a
number was wanted.

A ``sweep:`` in the YAML is the trigger; there is no flag.
"""
import itertools
import math
import sys
from decimal import Decimal
from typing import Any

SWEEP_KEY = "sweep"

_RANGE_KEYS = {"from", "to", "step"}

# Equality of a float range's endpoint, which binary floating point cannot
# hit exactly: (0.3 - 0) / 0.1 is 2.9999…, not 3.
_TOLERANCE = 1e-9

# More than anyone means to run; past this it is a mistyped step.
MAX_RUNS = 10_000


def _check_size(count: float, where: str) -> None:
    """Refuse a sweep too large to be meant, before anything is built."""
    if count > MAX_RUNS:
        shown = f"{count:,.0f}" if count < 1e15 else "far too many"
        raise ValueError(
            f"the sweep on {where} makes {shown} datasets, and the most one "
            f"scenario may make is {MAX_RUNS:,}. Check 'step', or split the "
            f"study into several files."
        )


def _number(value: Any, where: str, what: str) -> int | float:
    """``value`` as a number, or a clean error naming where it came from.

    Only whole and decimal numbers can be swept (1, 1.0, -0.5). A bool is
    an int in Python but never a value anyone means to sweep, and a string
    reaches arithmetic as an uncaught TypeError, so both are refused here —
    at the front, before anything is multiplied or compared.

    Args:
        value: The scalar to check.
        where: The field name holding the sweep, for the message.
        what: What ``value`` is ("value", "'from'", …), for the message.

    Returns:
        ``value`` unchanged, once it is known to be a number.

    Errors Caught (raised to caller):
        ValueError: If value is not an int or float, or is infinite/NaN.
    """
    # Infinity and NaN are the only bad numbers that reach arithmetic:
    # Python counts them as numbers, so the isinstance check below passes
    # them, and `to: .inf` then surfaced as a raw "OverflowError: cannot
    # convert float infinity to integer" from the count of values rather
    # than as a message naming the field.
    if (
        not isinstance(value, bool)
        and isinstance(value, (int, float))
        and not math.isfinite(value)
    ):
        raise ValueError(
            f"sweep on '{where}' needs {what} to be a finite number, "
            f"got {value}."
        )
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        shown = "null" if value is None else repr(value)
        # ValueError, not TypeError: bad scenario content, which the CLI
        # catches to print a clean error instead of a traceback.
        raise ValueError(  # noqa: TRY004
            f"sweep on '{where}': {what} must be a number, got {shown}."
        )
    return value


def _values(spec: Any, where: str) -> list:
    """The values one sweep spec stands for.

    Args:
        spec: What followed ``sweep:`` — a list, or a from/to/step mapping.
        where: The field name holding the sweep, for error messages.

    Returns:
        The list of values to run, in order.

    Errors Caught (raised to caller):
        ValueError: If the spec is neither a list nor a usable range.
    """
    if isinstance(spec, list):
        if not spec:
            raise ValueError(f"sweep on '{where}' needs at least one value, got [].")
        values = [_number(value, where, "value") for value in spec]
        # Two equal values would give two runs the same directory name, so
        # the second would overwrite the first: fewer datasets than
        # combinations asked for, silently. 2 and 2.0 are the same value.
        seen = set()
        for value in values:
            if value in seen:
                raise ValueError(
                    f"sweep on '{where}' repeats the value {value!r}; "
                    f"each value must appear once."
                )
            seen.add(value)
        return values
    if not isinstance(spec, dict):
        # ValueError, not TypeError: bad scenario content, which the CLI
        # catches to print a clean error instead of a traceback.
        raise ValueError(  # noqa: TRY004
            f"sweep on '{where}' must be a list of values or a "
            f"{{from, to, step}} range, got {type(spec).__name__}."
        )

    unknown = sorted(set(spec) - _RANGE_KEYS)
    if unknown:
        raise ValueError(
            f"sweep on '{where}' has unknown key(s) {', '.join(unknown)} — "
            f"a range takes 'from', 'to' and 'step'."
        )
    for required in ("from", "to"):
        if required not in spec:
            raise ValueError(
                f"sweep range on '{where}' needs '{required}'."
            )
    start = _number(spec["from"], where, "'from'")
    stop = _number(spec["to"], where, "'to'")
    step = _number(spec.get("step", 1), where, "'step'")
    if step == 0:
        raise ValueError(f"sweep range on '{where}' needs a non-zero step.")
    if (stop - start) * step < 0:
        raise ValueError(
            f"sweep range on '{where}' never reaches 'to': from {start} to "
            f"{stop} by {step}."
        )

    # Inclusive of 'to': `from: 10, to: 50, step: 10` means five values
    # ending at 50, which is how the YAML reads. The tolerance is what
    # makes that true for decimals too — (0.3 - 0) / 0.1 is 2.9999…, so
    # truncating alone dropped the endpoint. Values are built by
    # multiplying rather than accumulating, so a float step does not drift.
    # Checked as a float: finite ends can still give an infinite count.
    steps = (stop - start) / step + _TOLERANCE
    _check_size(steps, f"'{where}'")
    count = int(steps) + 1
    values = [start + i * step for i in range(count)]

    # Stopping below 'to' is correct and tested — it works like range() —
    # but it was silent, so a sweep written to end at 1.1 by steps of 0.2
    # quietly produced five runs ending at 1.0 and nothing said the sixth
    # was never going to exist. Say so; the values themselves do not
    # change.
    last = values[-1]
    if abs(stop - last) > _TOLERANCE * abs(step):
        print(
            f"warning: sweep range on '{where}' stops at {last}, not "
            f"{stop} — {stop} is not reached by adding {step} to {start}.",
            file=sys.stderr,
        )

    # 0 + 3 * 0.1 is 0.30000000000000004, which is exact enough to compare
    # against 'to' but became a directory called w_0p30000000000000004 and
    # an index entry to match. A generated value is rounded to the decimals
    # its own inputs carry; a value the author typed is never touched.
    decimals = max(_decimals(start), _decimals(step))
    values = [round(value, decimals) for value in values] if decimals else values
    if len(set(values)) < len(values):
        raise ValueError(
            f"sweep range on '{where}': step {step} is too small to tell the "
            f"values around {start} apart."
        )
    return values


def _decimals(value: float) -> int:
    """How many decimal places ``value`` is written with.

    Read from its shortest exact repr rather than computed, so 0.1 gives 1
    and 5e-05 gives 5 without inheriting the binary expansion.
    """
    return max(-Decimal(repr(float(value))).normalize().as_tuple().exponent, 0)


def _slug(value: Any) -> str:
    """A value as a filesystem-plain directory-name fragment.

    ``.`` and ``-`` make a directory name ambiguous to split on, so they
    become ``p`` and a leading ``m``. ``sweep.json`` carries the real
    values; this only has to be readable.

    ``.`` and ``-`` are the two characters that make a directory name
    ambiguous to split on, so they become ``p`` and a leading ``m``.
    ``sweep.json`` carries the real values; this only has to be readable.
    """
    return str(value).replace("-", "m").replace(".", "p")


def _owner(node: dict) -> str:
    """What the dict holding a sweep calls itself, or "".

    A ``series:`` entry is identified by its ``name``, a ``depends_on``
    entry by the ``series`` it points at. That is the only fragment that
    tells two sweeps on the same field name apart.
    """
    for key in ("name", "series"):
        value = node.get(key)
        if isinstance(value, str):
            return value
    return ""


def _find(node: Any, path: tuple, owner: str = "") -> list[tuple[tuple, str, list, str]]:
    """Every sweep in ``node``, depth-first in document order.

    Args:
        node: A dict, list, or scalar from the loaded scenario.
        path: The keys/indices walked to reach ``node``.

    Returns:
        A list of (path, field_name, values, owner) — path being where to
        write the value back, field_name the key the sweep sat under, owner
        what the enclosing dict calls itself (for disambiguation): its own
        name or series, else the nearest enclosing one, else the event it
        belongs to, so a sweep inside ``effect:`` or an event's effect
        still has a name.
    """
    found: list[tuple[tuple, str, list, str]] = []
    if isinstance(node, dict):
        here = _owner(node) or owner
        for key, value in node.items():
            # A one-key {sweep: ...} dict is a sweep. The same key beside
            # others is a generator param that happens to be called sweep.
            if isinstance(value, dict) and set(value) == {SWEEP_KEY}:
                found.append((
                    (*path, key),
                    str(key),
                    _values(value[SWEEP_KEY], str(key)),
                    here,
                ))
            else:
                # Under `events:` each key names an event, the best name
                # its contents have.
                inner = str(key) if path and path[-1] == "events" else here
                found += _find(value, (*path, key), inner)
    elif isinstance(node, list):
        for index, value in enumerate(node):
            # A sweep can be the element itself, not just a value inside
            # it. Missing that made the whole run silently unswept.
            if isinstance(value, dict) and set(value) == {SWEEP_KEY}:
                field = str(path[-1]) if path else SWEEP_KEY
                # No owner: the element IS the sweep, so there is no
                # sibling naming it.
                found.append((
                    (*path, index),
                    field,
                    _values(value[SWEEP_KEY], field),
                    "",
                ))
            else:
                found += _find(value, (*path, index), owner)
    return found


def _label_parts(sweeps: list[tuple[tuple, str, list, str]]) -> list[str]:
    """The name fragment for each sweep: its field, qualified only if needed.

    Two sweeps on the same field name (``lag`` under two different parents)
    would give one directory two meanings, so those — and only those — are
    prefixed with what their enclosing entry calls itself.

    Errors Caught (raised to caller):
        ValueError: If two sweeps end up with the same fragment, which no
            owner could tell apart.
    """
    names = [name for _, name, _, _ in sweeps]
    parts = [
        f"{owner}_{name}" if names.count(name) > 1 and owner else name
        for _, name, _, owner in sweeps
    ]

    # Each run's values are reported keyed by these fragments, so two
    # sweeps sharing one would put a single entry in sweep.json where the
    # directory name shows two values — describing the run by the wrong
    # parameters instead of failing. Refused here, where the field can be
    # named, rather than silently dropped.
    duplicate = next(
        (part for part in parts if parts.count(part) > 1), None
    )
    if duplicate is not None:
        raise ValueError(
            f"two sweeps on '{duplicate}' cannot be told apart: give their "
            f"entries a 'name' (or a 'series'), or sweep one of them at a "
            f"time."
        )
    return parts


def has_sweep(scenario: dict) -> bool:
    """Does ``scenario`` hold at least one sweep anywhere?"""
    return bool(_find(scenario, ()))


def expand_sweeps(scenario: dict) -> list[tuple[str, dict, dict]]:
    """One (label, scenario, values) triple per combination of swept values.

    ``values`` maps each swept field to what this combination set it to —
    the real number, not the slug in the label — so a consumer can join a
    run directory back to the parameters that produced it without parsing
    its name.

    Args:
        scenario: The loaded scenario dict. Not mutated.

    Returns:
        ``[("", scenario, {})]`` when nothing is swept — a plain run, so the
        caller needs no special case. Otherwise one triple per combination
        in document order, labelled ``spike_height_10__lag_1``.

    Errors Caught (raised to caller):
        ValueError: If a sweep spec is malformed (see ``_values``), or the
            combinations are more than ``MAX_RUNS``.
    """
    sweeps = _find(scenario, ())
    if not sweeps:
        return [("", scenario, {})]

    parts = _label_parts(sweeps)
    _check_size(
        math.prod(len(values) for _, _, values, _ in sweeps),
        " x ".join(f"'{part}'" for part in parts),
    )
    runs = []
    for combination in itertools.product(*(values for _, _, values, _ in sweeps)):
        variant = _replace(scenario, [
            (path, value) for (path, _, _, _), value in zip(sweeps, combination)
        ])
        label = "__".join(
            f"{part}_{_slug(value)}" for part, value in zip(parts, combination)
        )
        runs.append((label, variant, dict(zip(parts, combination))))
    return runs


def _unshared(node: Any) -> Any:
    """A copy where a YAML alias (``*rain``) is its own block.

    deepcopy keeps an aliased block shared, so setting a swept value in one
    place also changed it in the other, and the labels no longer matched.
    """
    if isinstance(node, dict):
        return {key: _unshared(value) for key, value in node.items()}
    if isinstance(node, list):
        return [_unshared(value) for value in node]
    return node


def _replace(scenario: dict, assignments: list[tuple[tuple, Any]]) -> dict:
    """A deep copy of ``scenario`` with each path set to its value."""
    variant = _unshared(scenario)
    for path, value in assignments:
        target = variant
        for segment in path[:-1]:
            target = target[segment]
        target[path[-1]] = value
    return variant
