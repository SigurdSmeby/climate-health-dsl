# DSL Code Style Guide

The rules for code in this repo. `uv run ruff check .` enforces the mechanical
ones; the rest are for whoever writes and reviews.

## Language

Write for a reader who knows Python but not this code.

- Use short, direct sentences in the active voice.
- Say why, not only what: "Lag rainfall by 2 months, because mosquitoes need
  time to breed", not "Shift the array by 2".
- Show real values: `{"rainfall": [50.5, 59.3, ...]}` says more than "the
  generated variables".
- Name the edge cases: what happens with NaN, an empty list, a fixed number.
- Use technical terms correctly, and explain a choice that is not standard.

## Names

- Modules, functions and variables: `lower_with_under`. Classes: `CapWords`.
  Constants: `CAPS_WITH_UNDER`. Anything internal starts with `_`.
- Use whole words: `config`, not `cfg`. Single letters only for loop indices
  and type variables.
- Leave the type out of the name: `id_to_name`, not `id_to_name_dict`.
- Name booleans as a statement: `is_valid`, `has_error`.

## Order within a file

Module docstring, imports, constants, public functions, helpers, classes.

Order helpers by who calls them: a helper comes right after the function that
calls it, so the file reads in the order it runs. A helper used by several
functions goes at the bottom.

Two exceptions:

- A file that is mainly data models (`schema.py`, `events.py`) has its classes
  first.
- `main()` goes last in a command-line module.

## Imports

- Three groups: standard library, third-party, local. Sorted within each.
- Full paths (`from dsl.core.config.schema import ScenarioConfig`), never
  relative ones and never `import *`.
- `import numpy as np` and `import pandas as pd`, as everyone else does.

## Functions

- Keep them under about 60 lines. When a step grows past a few lines, give it
  a function of its own, so the caller reads like a list of steps.
- Return early for the simple case, with a comment saying why:

```python
# A fixed population needs no generator.
if isinstance(source, int):
    return np.full(n_periods, source, dtype=int)
```

- Prefer a loop to a comprehension you have to read twice. Never put two `for`
  clauses in one comprehension.

## Docstrings

Every function and method that is not trivial has one, with `Args`, `Returns`
and `Errors Caught`. One line is enough for a small function that explains
itself.

```python
def shift(series: np.ndarray, n: int) -> np.ndarray:
    """Delay a series by n periods, so its effect appears later.

    Causal: the first n positions have no valid past and become NaN.

    Args:
        series: The parent's values.
        n: Periods of delay, 0 or more.

    Returns:
        A shifted copy of the same length.
        Example: array([nan, nan, 50.5, 59.3, ...]) for n=2.
    """
```

- Give an example in `Returns` for arrays, dicts and DataFrames. Skip it for
  `int`, `str`, `bool` and `list[str]`.
- `Errors Caught (raised to caller)` lists what the caller must handle.
  `Errors Caught (logged to stderr)` lists what the function handles itself.
  Do not also say it in the summary.

### Generators and transforms

These are classes registered by a decorator, and the docstrings split the work:

- **Class:** the name it is registered as, and an example of what it returns.
  Explain here any parameter whose name does not say enough.
- **`__init__`:** short. No `Args` that only repeat a name and its type. Keep
  `Errors Caught` when it validates something.
- **`generate` / `apply`:** the full `Args` and `Returns`, with the same
  example as the class. The repeat is on purpose: this is where people look.

`src/dsl/generators/flat.py` is the one to copy.

## Comments

- Explain why. Never repeat what the line already says.
- Three lines at most. If it needs more, the logic probably needs its own
  function, and the explanation belongs in that docstring.
- In a long function, number the steps (`# Step 2: Resolve population`).
- After a step, show the result only if it tells the reader something new:
  `# Now disease = [nan, nan, 5.0, 8.0, ...] (first 2 are warm-up)`.
- Never put a comment after a `return`. It belongs in `Returns`.
- `ponytail:` marks a deliberate shortcut. Say what its limit is and what to
  do when it is reached.

## Errors

- Raise a specific built-in exception: `ValueError`, `FileNotFoundError`,
  `KeyError`, `TypeError`, `RuntimeError`.
- Say what is wrong and where, so the user can fix the YAML:

```python
except TypeError as exc:
    raise ValueError(
        f"series '{series}': transform '{name}' got an invalid param ({exc})."
    ) from exc
```

- Keep the original error with `from exc`.
- Catch only what you expect. Never use a bare `except:`, and `except
  Exception` only with a reason written next to it.
