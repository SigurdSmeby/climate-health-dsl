"""Output directory management and starter scenario template.

This module handles deciding where a run writes its files (with
auto-numbering so a previous run is never silently overwritten) and
writing the commented starter scenario `dsl new` produces.
"""
import os
import sys
from pathlib import Path

from dsl.cli.presets import PRESETS_DIR

# The starter scenario `dsl new` writes for the user to edit. Two climate
# drivers, a counted disease and a split, so a first run produces everything
# the tool makes — commented so the file itself teaches, with pointers to the
# docs rather than an exhaustive menu. It must parse and run with no warnings,
# and every commented-out block must be valid once uncommented (there is a
# test for both).
STARTER_TEMPLATE = """\
# A starter scenario: two climate series driving a disease, split into folds
# for evaluation. Everything here is live — run it, read the plot, then change
# one value and run again.
#
#   dsl run scenario.yaml --plot --watch     (re-runs on every save)
#
# The comments explain each field as you read. For the full list of fields,
# generators and transforms see docs/ALL_FIELDS_AND_COMMANDS.md; for WHY
# the disease signal is built the way it is, docs/HOW_IT_WORKS.md.

period: monthly       # daily | weekly | monthly | yearly
n_total: 60           # how many periods to generate (here: 5 years)
seed: 42              # same scenario + same seed -> identical data, every time

# A disease is counted against the people who live somewhere, so population
# belongs to the location rather than to the disease. Add more locations to
# stack several places in one dataset; each draws its own climate.
locations:
  loc:   { population: 100000 }
#  north: { population: 300000 }

# Divide the data for evaluation. `expanding` trains each fold only on the
# periods BEFORE its test block, which is what judging a forecaster requires.
# Writes folds/fold_N/{train,test}.csv plus a report of what each fold holds.
# (`kind: location` holds whole places out instead — see ALL_FIELDS_AND_COMMANDS.)
split:
  kind: time
  k: 5

# A shock that strikes SEVERAL series in the same period — the one thing a
# generator cannot do. `per_fold: 1` puts one in every fold's test half; a
# list like [1, 1, 2, 1, 1] gives fold 2 two (one value per fold, k=5 here).
# Uncomment this AND the two `events:` lines below. See ALL_FIELDS_AND_COMMANDS for `at:`,
# `rate:` and varying the strength.
#events: { storm: { per_fold: 1 } }

# Everything the scenario builds lives in this one list — climate and disease
# alike. A series becomes a disease signal by carrying a `counts:` block.
series:
  - name: rainfall            # becomes a column in the output CSV
    unit: mm                  # shown on the plot's y-axis; optional, and
                              # only for a series that measures something
    generate: seasonal_spike  # a sharp yearly rainy season
    params:                   # every generator takes `params:`
      spike_center: 7         # peak month of the wet season (1-12)
      spike_height: 25        # how far the peak rises above baseline
      spike_width: 2          # a sharp season; the default 4 smears it flat
      clamp_min: 0            # rainfall can't go negative
#    events: { storm: { add: 12 } }           # or { min: 8, max: 16 } to vary
#    missing_rate: 0.02      # blank ~2% of periods, as a broken gauge would

  - name: mean_temperature    # the conventional name (not "temperature")
    unit: "°C"
    generate: seasonal_smooth # a yearly sine wave, good for temperature
    params:
      mean: 25                # average temperature
      amplitude: 6            # how far it swings across the year
#    events: { storm: { add: -6.0 } }         # six degrees cooler, same storm

  # `counts:` turns this series' values into whole case counts, drawn against
  # the location's population. Empty uses the defaults (ALL_FIELDS_AND_COMMANDS lists them).
  - name: disease_cases
    counts:
      # Empty would work too — these are the defaults, shown so you can tune
      # them. ALL_FIELDS_AND_COMMANDS lists the rest.
      median_rate: 0.1                  # where a typical period sits
      max_rate: 0.3                     # ceiling, as a fraction of population
#      distribution: negative_binomial # spikier than the default poisson
    depends_on:
      # One entry per driver. The lag is the ground truth you are planting:
      # change it, re-run, and see the disease peak move.
      - series: rainfall
        lag: 2                # disease reacts 2 months after the rain
        weight: 1.5           # strength relative to the other drivers
        standardize: true     # z-score the driver first, so weights compare
                              # across units; leave it out and weight is per mm
        # Reshape a driver before it is weighted in — this one passes only
        # the rain above 20 mm, so light months stop contributing at all.
        # The threshold has to sit inside the driver's own range to bite.
        # ALL_FIELDS_AND_COMMANDS lists every transform.
#        transforms: [{ name: threshold, params: { mode: hinge, threshold: 20 } }]
      - series: mean_temperature
        lag: 1
        weight: 1.0
        standardize: true

  # Series can also drive each other. Drop the `#` to add a moisture store that
  # rain fills and heat drains, then point disease_cases at it instead — the
  # chain rain -> soil_moisture -> disease becomes its own column. It carries
  # no `unit:`: its parents are standardized before they are weighted in, so
  # it is an index with no physical scale — unlike rainfall, which is mm.
#  - { name: soil_moisture, autoregressive: { phi: 0.85 }, depends_on: [{ series: rainfall, lag: 1, weight: 1.0, standardize: true }, { series: mean_temperature, lag: 1, weight: -0.4, standardize: true }] }
"""


# The plot formats --plot-format accepts. Here rather than in cli.py so
# run.py can derive the filenames it owns from the same list, without the
# import going the wrong way round.
_PLOT_FORMATS = ("html", "png", "svg", "pdf", "jpg", "jpeg")


def _run_name(path: Path) -> str:
    """The run name a scenario or metadata path stands for.

    A ``metadata.json`` is named after the folder holding it, so
    reproducing ``out/foo/metadata.json`` yields ``out/foo``-style names
    rather than ``out/metadata``.

    Args:
        path: A scenario YAML or metadata.json path, absolute or relative.

    Returns:
        The folder name for a metadata sidecar, else the file's stem.
        Example: "foo" for out/foo/metadata.json, "scenario" for
        scenario.yaml.
    """
    if path.name != "metadata.json":
        return path.stem
    # abspath, not resolve(): a bare "metadata.json" has an empty
    # .parent.name, which would name the output out/ instead of out/<run>
    # — but resolve() also follows symlinks, naming the run after the
    # link's TARGET rather than the folder the user actually pointed at.
    return Path(os.path.abspath(path)).parent.name


def _resolve_out_dir(input_path: str, out_arg: str | None) -> Path:
    """Decide where to write, never overwriting a previous run by default.

    If ``out_arg`` is given, use it directly (the user's explicit choice,
    overwrite allowed). Otherwise write into ``out/<name>/`` where ``name``
    is the input's stem — or, for a ``metadata.json`` sidecar, its parent
    folder name, so reproducing ``out/foo/metadata.json`` yields ``out/foo``-
    style names rather than ``out/metadata``. The first run is unnumbered;
    if it already exists, the lowest free ``out/<name>_<n>`` (n from 1) wins.

    Args:
        input_path: Path to the scenario YAML or metadata.json being run.
        out_arg: The user's explicit -o/--out-dir value, or None.

    Returns:
        The output directory path to write into.
        Example: Path("out/scenario") or Path("out/scenario_2").
    """
    if out_arg is not None:
        return Path(out_arg)

    path = Path(input_path)
    name = _run_name(path)

    base = Path("out") / name
    if not base.exists():
        return base
    n = 1
    while (Path("out") / f"{name}_{n}").exists():
        n += 1
    return Path("out") / f"{name}_{n}"


def _numbered_dir_suffix(entry: Path, prefix: str) -> int | None:
    """The integer suffix of ``entry`` if its name is ``<prefix><digits>``.

    Used by ``run._scenario_runs`` for ``out/<name>_<N>`` siblings.

    Args:
        entry: A candidate directory entry.
        prefix: The expected name prefix (e.g. "scenario_" or "rep_").

    Returns:
        The trailing integer, or None if ``entry`` isn't a directory or its
        name doesn't match (a non-numeric or missing suffix).
    """
    if not entry.is_dir() or not entry.name.startswith(prefix):
        return None
    suffix = entry.name[len(prefix) :]
    # isdecimal, not isdigit: isdigit accepts "²" and other Unicode
    # digit forms that int() then rejects with a ValueError.
    return int(suffix) if suffix.isdecimal() else None


def _write_starter(path: Path, force: bool, template: str | None = None) -> int:
    """Write the starter scenario to ``path``. Refuse to clobber unless forced.

    Args:
        path: Where to write the starter scenario.
        force: If True, overwrite an existing file at path.
        template: A bundled preset to copy, comments and all, instead of the
            starter.

    Returns:
        Exit code: 0 on success, 1 if path exists and force is False.
    """
    if path.exists() and not force:
        print(
            f"error: {path} already exists (use --force to overwrite)",
            file=sys.stderr,
        )
        return 1
    if template is not None:
        text = (PRESETS_DIR / f"{template}.yaml").read_text(encoding="utf-8")
        path.write_text(text.replace("<this file>", str(path)), encoding="utf-8")
        print(f"Wrote {path}, a copy of the '{template}' preset. See what it makes with:\n  dsl check {path}")
        return 0
    path.write_text(STARTER_TEMPLATE)
    print(
        f"Wrote a starter scenario to {path}. Run it live with:\n"
        f"  dsl run {path} --plot --watch\n"
        f"then edit the file and save to see the data update. "
        f"(Prefix with 'uv run' if you use uv.)"
    )
    return 0
