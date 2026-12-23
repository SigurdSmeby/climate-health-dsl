"""Execute a scenario: run it once, or run a sweep.

This module owns everything that happens after the output directory is
decided: parse-generate-write one scenario, or run every combination a swept
scenario stands for into one directory each. ``--watch`` is in ``watch.py``.
"""
import argparse
import json
import shutil
import sys
import tempfile
from pathlib import Path

from pydantic import ValidationError

from dsl import __version__
from dsl.cli.output import _PLOT_FORMATS, _numbered_dir_suffix, _run_name
from dsl.cli.report import REPORT_NAME, is_our_page
from dsl.cli.scenario import (
    _friendly_error,
    _load_and_parse,
    _load_scenario_dict,
    _parse_dict,
)
from dsl.cli.sweep import expand_sweeps
from dsl.core.config.scenario_warnings import validate_scenario
from dsl.core.config.schema import ScenarioConfig
from dsl.core.pipeline.dataset_rules import check_dataset
from dsl.core.pipeline.engine import run as run_engine
from dsl.core.pipeline.folds import evaluation_boundary, write_report
from dsl.core.pipeline.metadata import write_metadata
from dsl.core.pipeline.output import (
    FOLDS_DIRNAME,
    FULL_FILENAME,
    is_our_folds,
    write_output,
)
from dsl.core.pipeline.plot import plot_dataset
from dsl.core.pipeline.probe import (
    PROBES_DIRNAME,
    build_probes,
    carry_answers,
    drop_unplaced_probes,
    is_our_probes,
    lost_answers,
    place_probes,
    write_probes,
)


def _run_once(
    scenario: str,
    out_dir: Path,
    plot: bool,
    plot_format: str,
    config: ScenarioConfig | None = None,
    tick_every: int | None = None,
    report_dir: Path | None = None,
    discard_answers: bool = False,
    warned: set[str] | None = None,
) -> int:
    """Parse → generate → write (and optionally plot) one scenario.

    Shared by the one-shot path and ``--watch``.

    Args:
        scenario: Path to the scenario YAML file or metadata.json.
        out_dir: Directory to write simulated_data.csv, metadata.json, and
            (if plot) the plot file into.
        plot: Whether to also write a plot of the dataset.
        plot_format: Plot file format (e.g. "html", "png").
        config: An already-parsed ScenarioConfig (e.g. from a sweep that
            parsed the file once per combination), to skip re-parsing
            ``scenario`` from disk.
        tick_every: Plot gridline spacing in periods. Defaults to one year.
        discard_answers: Go ahead even if it deletes saved model answers.
        warned: Warnings already printed for earlier runs of the same sweep,
            which are not repeated. Added to here.

    Returns:
        Exit code: 0 on success, 1 if parsing/validation or generation fails.

    Errors Caught (logged to stderr):
        FileNotFoundError: If the scenario file doesn't exist.
        ValueError: If the scenario is invalid, or generation hits a bad
            generator param or malformed from_csv source.
        ValidationError: If pydantic validation fails.
        KeyError: If a generator name is not registered.
    """
    # --- Parse + validate. Any hard error exits here, before generating. ---
    try:
        if config is None:
            config = _load_and_parse(scenario)
    except (FileNotFoundError, ValueError, ValidationError) as exc:
        # Print to stderr (the conventional stream for errors) and return a
        # non-zero code so scripts and CI notice the failure. A ValidationError
        # is rewritten into scenario-author-friendly text.
        msg = _friendly_error(exc) if isinstance(exc, ValidationError) else exc
        print(f"error: {msg}", file=sys.stderr)
        return 1

    # Non-fatal warnings: inform and proceed. A sweep says each one once, and
    # names the run when it was not already true of the first.
    warned = set() if warned is None else warned
    run_name = f"[{report_dir.name}] " if report_dir is not None and warned else ""

    def warn(message: str) -> None:
        if message not in warned:
            warned.add(message)
            print(f"warning: {run_name}{message}", file=sys.stderr)

    for warning in validate_scenario(config):
        warn(warning)

    # Generate, check the dataset rules, write. Generation can fail on input
    # the schema can't catch (a bad generator param, a malformed from_csv
    # source) — surface those as clean CLI errors, not a raw traceback.
    try:
        df = run_engine(config)

        # Dataset-rule findings are advisory: print them and proceed.
        # The config knows which columns are counts; the frame alone
        # cannot tell a second disease from a driver.
        for finding in check_dataset(
            df, [spec.name for spec in config.series if spec.counts]
        ):
            warn(finding)
        for name in _at_ceiling(config):
            warn(
                f"series '{name}' sits at its ceiling (max_rate) in most "
                f"periods, so what drives it hardly shows. A weight is per "
                f"unit of the parent: use a smaller one, 'effect', or "
                f"'standardize: true'."
            )

        # Before anything is written: answers are hours of model runs.
        if not discard_answers and lost_answers(out_dir):
            with tempfile.TemporaryDirectory() as fresh:
                write_probes(config, df, Path(fresh))
                lost = lost_answers(out_dir, Path(fresh))
            if lost:
                raise ValueError(_would_lose(lost, out_dir))

        # Built before anything is replaced: a probe that cannot be built
        # must not leave new data beside the last run's probes.
        for warning in build_probes(config, df, out_dir):
            warn(warning)

        # Where to SAY the files went: a multi-run set writes into a
        # staging folder and swaps it in, so naming the real path would
        # point the reader at one that is gone by the time they read it.
        shown = report_dir if report_dir is not None else out_dir

        # The plot names this tool writes, by name rather than by glob:
        # `plot.*` also matched a user's own plot.py or plot.csv under
        # `-o .`, and deleted them. Before the data lands, because a step
        # after this one can still fail and leave the old picture beside
        # new data.
        for name in _PLOT_NAMES:
            (out_dir / name).unlink(missing_ok=True)

        write_output(df, config, out_dir)
        # The ground-truth sidecar goes down with the data, before the
        # report: the report re-runs the generators and so can fail on its
        # own, and a folder holding a CSV with no metadata.json is a
        # dataset that cannot say what made it or reproduce itself.
        write_metadata(config, out_dir)
        place_probes(config, out_dir)
        # What each fold actually contains, so a fold that cannot measure
        # what the scenario planted is visible rather than silently scored
        # well. This re-runs the generators to read what they planted, so it
        # can hit the same input errors generation can — and under --watch an
        # escaping exception would kill the watch loop.
        write_report(config, df, out_dir)
        _drop_scores(out_dir)
        # An index left by a sweep does not list this run.
        if (out_dir / _SWEEP_INDEX_NAME).is_file():
            (out_dir / _SWEEP_INDEX_NAME).unlink()
            print(f"Removed {_SWEEP_INDEX_NAME}: it listed an earlier sweep's "
                  f"datasets, which are still in {shown}/.")
        print(f"Wrote {len(df)} rows to {shown}/")

        if plot:
            # Mark where evaluation begins, so the part a model is scored on
            # is visible in the chart.
            plot_path = out_dir / f"plot.{plot_format}"
            try:
                plot_dataset(
                    df,
                    plot_path,
                    train_split=evaluation_boundary(config),
                    period=config.period,
                    tick_every=tick_every,
                    units={
                        spec.name: spec.unit
                        for spec in config.series
                        if spec.unit
                    },
                )
            except Exception as exc:  # noqa: BLE001 — see below
                # The data is already written and valid; only the picture
                # failed. Static formats go through kaleido, which needs a
                # browser and raises whatever that failure happens to be —
                # RuntimeError, OSError, something from the backend — so
                # the type cannot be enumerated. Letting any of them through
                # would throw away a good run, and end a --watch session
                # with a traceback on a machine that simply has no chrome.
                print(f"warning: could not write the plot ({exc})", file=sys.stderr)
            else:
                print(f"Wrote plot to {shown / plot_path.name}")
    except Exception as exc:  # noqa: BLE001 — see below
        # Deliberately everything. This function's contract is "report the
        # problem and return 1", and the callers depend on it: --watch
        # keeps going so the author can fix the scenario and save again,
        # and a multi-run set reports which one failed. Enumerating the
        # types meant each new one — OSError from a full disk, a pandas
        # error from a malformed CSV, an IndexError from a generator —
        # ended a watch session with a traceback until someone hit it.
        drop_unplaced_probes(out_dir)
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


def _at_ceiling(config: ScenarioConfig) -> list[str]:
    """Count series whose expected count is near max_rate in most periods."""
    truth = run_engine(config, expected=True)
    return [
        spec.name
        for spec in config.series
        if spec.counts is not None
        and (
            truth[spec.name] > 0.95 * spec.counts.max_rate * truth["population"]
        ).mean() > 0.5
    ]


# What `dsl test` writes beside the data: scores worked out from the
# saved answers, which running it again rebuilds in seconds.
_SCORE_NAMES = frozenset({"probe_results.csv", "probe_summary.csv", REPORT_NAME})


def _is_ours(path: Path) -> bool:
    """Is this output of the tool, and not a user's file with the same name?"""
    if path.name == PROBES_DIRNAME:
        return is_our_probes(path)
    if path.name == FOLDS_DIRNAME:
        return path.is_dir() and is_our_folds(path)
    if path.name == REPORT_NAME:
        return is_our_page(path)
    return True


def _drop_scores(out_dir: Path) -> None:
    """Remove scores that describe the data that was here before."""
    old = [out_dir / name for name in _SCORE_NAMES
           if (out_dir / name).exists() and _is_ours(out_dir / name)]
    for path in old:
        path.unlink()
    if old:
        print("Removed the old probe scores; run `dsl test` again to rebuild them.")


def _would_lose(lost: list[Path], out_dir: Path) -> str:
    """Say which saved answers a run would delete, and what to do instead."""
    return (
        f"{out_dir}/ holds {len(lost)} saved model answers to probes this "
        f"run would change or remove, so nothing was written.\n"
        f"       Point -o at a new folder to keep them, or add "
        f"--discard-answers to delete them."
    )


# Where a multi-run set is built before being swapped in. Left behind
# only by a run killed mid-write, and cleared by the next one.
_STAGING_NAME = ".partial"

# Where a set being replaced waits until the new one is in place.
_REPLACED_NAME = ".replaced"

# Every plot file a run can write, derived from the formats the CLI
# accepts so the two cannot drift — the hand-written list had fallen
# behind on jpg and jpeg.
_PLOT_NAMES = frozenset(f"plot.{ext}" for ext in (*_PLOT_FORMATS, "json"))

# Everything a run writes into its output directory. Anything else found
# there belongs to the user, so the set cleanup must not touch it.
_RUN_OUTPUT_NAMES = frozenset(
    {"simulated_data.csv", "metadata.json", "folds", "probes"}
) | _PLOT_NAMES | _SCORE_NAMES

# Written at the root of a sweep's output folder, which is what marks that
# folder as one this tool built as a set — see _foreign_entries.
_SWEEP_INDEX_NAME = "sweep.json"


def _write_sweep_index(
    out_dir: Path, runs: list[tuple[str, ScenarioConfig, dict]]
) -> None:
    """Write ``sweep.json``: which directory holds which combination.

    ``chap export-metrics`` identifies rows by filename, so joining a
    model's scores back to the parameters that produced them needs a
    translation from directory name to values. The directory name cannot
    serve: a float's ``.`` and a negative's ``-`` are slugged away, and two
    sweeps on one field name are qualified by their parent.

    Rewritten whole on every sweep, never merged — an entry describing a
    directory that is gone is worse than no index.

    Args:
        out_dir: The sweep's output folder (the parent of the run dirs).
        runs: (directory name, config, swept values) per combination.

    Errors Caught (raised to caller):
        OSError: If the file cannot be written.
    """
    index = {
        "dsl_version": __version__,
        # The swept fields, in the order they appear in the scenario —
        # which is also the order their values appear in each label.
        "swept": list(runs[0][2]) if runs else [],
        "runs": [
            {
                "dir": label,
                "params": params,
                "seed": config.seed,
                # Named rather than built by the reader, so joining does
                # not require knowing this tool's layout.
                "dataset": f"{label}/{FULL_FILENAME}",
            }
            for label, config, params in runs
        ],
    }
    (out_dir / _SWEEP_INDEX_NAME).write_text(json.dumps(index, indent=2) + "\n")


def _foreign_entries(out_dir: Path, keep: set[str]) -> list[str]:
    """Names in ``out_dir`` that this tool never writes, sorted.

    A multi-run set deletes whatever it will not overwrite, so it may only
    run in a folder that holds output and nothing else. ``-o .`` on a
    working directory is the case this guards: the scenario file itself, a
    thesis, a src/ tree.

    A run directory this set is not about to write is foreign even though
    it holds a ``metadata.json`` — unless ``out_dir`` holds a sweep index,
    which only a sweep writes and which therefore identifies the folder as
    one this tool built as a set. Without that distinction, sweeping into
    ``out/`` — where ``dsl run`` auto-names every run — deleted every other
    scenario's dataset, because each of those also holds a metadata.json.

    So a previous sweep's leftovers in its own folder are cleanable, while
    unrelated runs sitting beside each other are not.

    Args:
        out_dir: The directory about to be cleaned.
        keep: The run-directory names this run will write.

    Returns:
        Up to five foreign names (with a trailing "…" entry if there are
        more), or an empty list when the directory is safe to clean.
    """
    # A sweep's own folder: its leftover run directories may be cleared.
    # Any other folder's are someone else's results.
    is_sweep_folder = (out_dir / _SWEEP_INDEX_NAME).is_file()

    foreign = sorted(
        entry.name
        for entry in out_dir.iterdir()
        if not (entry.name in keep and entry.is_dir())
        and not (entry.name in _RUN_OUTPUT_NAMES and _is_ours(entry))
        and entry.name != _SWEEP_INDEX_NAME
        and entry.name != _STAGING_NAME
        and not (is_sweep_folder and (entry / "metadata.json").is_file())
    )
    return foreign[:5] + ["…"] if len(foreign) > 5 else foreign


def _swap_in(staging: Path, out_dir: Path) -> None:
    """Replace what ``out_dir`` holds with what ``staging`` holds.

    Only renames, until the new set is in place: if one fails, the ones
    before it are undone, so the folder never holds parts of two sets. Only
    then is the old set deleted. Everything here is output this tool wrote;
    ``_foreign_entries`` refused the folder otherwise.
    """
    replaced = out_dir / _REPLACED_NAME
    replaced.mkdir()
    moved: list[tuple[Path, Path]] = []
    old = [e for e in out_dir.iterdir() if e not in (staging, replaced)]
    try:
        for source, folder in [
            *((entry, replaced) for entry in old),
            *((entry, out_dir) for entry in list(staging.iterdir())),
        ]:
            source.rename(folder / source.name)
            moved.append((source, folder / source.name))
    except BaseException:  # Ctrl-C too
        for source, target in reversed(moved):
            target.rename(source)
        replaced.rmdir()
        raise
    _drop_scores(replaced)
    shutil.rmtree(replaced)


def _run_set(
    args: argparse.Namespace,
    out_dir: Path,
    runs: list[tuple[str, ScenarioConfig, dict]],
) -> int:
    """Write a named set of runs into ``out_dir``, one subdirectory each.

    Each set is staged in ``.partial`` and swapped in, so a failure partway
    never replaces a good set with half of one.

    Args:
        args: Parsed CLI args (plot, plot_format, scenario).
        out_dir: Parent directory; each run writes into out_dir/<label>/.
        runs: (directory name, already-parsed config, swept values) in the
            order to run. The values go into ``sweep.json``.

    Returns:
        Exit code: 0 if every run succeeds, 1 on the first failure.
    """
    # Checked before anything is written — and before announcing the work,
    # so a refusal is not printed under a line saying it had begun.
    keep = {label for label, _, _ in runs}
    replaced = out_dir / _REPLACED_NAME
    if replaced.exists():
        print(
            f"error: an earlier run was stopped while it replaced the results "
            f"in {out_dir}/.\n"
            f"       The older results are in {replaced}/. Move them somewhere "
            f"safe or delete that folder, then run again.",
            file=sys.stderr,
        )
        return 1
    if out_dir.is_dir():
        foreign = _foreign_entries(out_dir, keep)
        if foreign:
            print(
                f"error: {out_dir}/ holds files this tool did not write "
                f"({', '.join(foreign)}), so it will not be cleaned.\n"
                f"       a multi-run set clears the output folder of stale "
                f"results before it writes.\n"
                f"       Point -o at a new or empty folder, or remove those "
                f"entries first.",
                file=sys.stderr,
            )
            return 1
    # Staged, then swapped. Clearing up front destroyed the previous
    # results before anything replaced them; writing in place instead left
    # a failed run's first new directory sitting among an older set's
    # remaining ones, which still looks like one valid set from the
    # outside. Neither is a thing this tool should hand to someone.
    if len(runs) > 1:
        print(f"Sweeping {len(runs)} runs into {out_dir}/")
    staging = out_dir / _STAGING_NAME
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    try:
        warned: set[str] = set()
        for label, config, _ in runs:
            code = _run_once(
                args.scenario, staging / label, args.plot,
                args.plot_format,
                config=config,
                tick_every=getattr(args, "plot_ticks", None),
                report_dir=out_dir / label,
                warned=warned,
            )
            if code != 0:
                return code

        lost = [] if args.discard_answers else lost_answers(out_dir, staging)
        if lost:
            print(f"error: {_would_lose(lost, out_dir)}", file=sys.stderr)
            return 1
        carry_answers(out_dir, staging)
        # Before the swap, so a full disk stops here and not halfway.
        _write_sweep_index(staging, runs)
        _swap_in(staging, out_dir)
    finally:
        if staging.exists():
            shutil.rmtree(staging)
    return 0


def _prompt_continue(scenario: str) -> Path | None:
    """Ask whether to continue an existing run folder or start a new one.

    Used by ``dsl run`` when neither ``-o`` nor ``--new`` is given.

    Args:
        scenario: Path to the scenario file (used to find existing runs).

    Returns:
        The chosen folder to continue (and overwrite), or None to start a
        new auto-named run. None when there's nothing to continue, there's
        no interactive TTY, or the user picks "new"/anything but a number.
    """
    runs = _scenario_runs(scenario)
    if not runs or not sys.stdin.isatty():
        return None
    print(f"Found {len(runs)} existing run(s) for this scenario in out/:")
    for i, d in enumerate(runs, 1):
        print(f"  {i}) {d}")
    print("Continue one of these, or start a new run?")
    print(f"  [1-{len(runs)}] continue · [n] new · (tip: pass --new to skip this)")
    try:
        choice = input("> ").strip().lower()
    except EOFError:
        return None
    if choice.isdecimal() and 1 <= int(choice) <= len(runs):
        chosen = runs[int(choice) - 1]
        print(f"continuing in {chosen}/ (overwriting it).")
        return chosen
    return None  # "n", empty, or anything else → a new run


def _scenario_runs(scenario: str) -> list[Path]:
    """Existing out/ folders belonging to ``scenario`` (its base + _N siblings).

    Args:
        scenario: Path to the scenario file, or a metadata.json to reproduce.

    Returns:
        Existing run directories, sorted: base ``out/<name>`` first, then
        ``_1``, ``_2``, … numerically. Empty list if out/ doesn't exist.
    """
    # Must match _resolve_out_dir: a metadata.json names its parent folder,
    # not the file, or the prompt searches for out/metadata and finds nothing.
    path = Path(scenario)
    name = _run_name(path)
    out = Path("out")
    if not out.is_dir():
        return []
    runs = [out / name] if (out / name).is_dir() else []
    numbered = []
    for d in out.iterdir():
        n = _numbered_dir_suffix(d, f"{name}_")
        if n is not None:
            numbered.append((n, d))
    runs += [d for _, d in sorted(numbered)]
    return runs


def _run_sweep(args: argparse.Namespace, out_dir: Path) -> int:
    """Run every combination a swept scenario stands for.

    ``main`` calls this when the loaded scenario holds a ``sweep:``. Every
    variant is parsed up front, so a scenario that is only invalid at the
    third combination fails before the first one is written.

    Args:
        args: Parsed CLI args (scenario, plot, plot_format, watch).
        out_dir: Parent directory; each combination writes into out_dir/<label>/.

    Returns:
        Exit code: 0 if every combination succeeds, 1 otherwise.

    Errors Caught (logged to stderr):
        FileNotFoundError: If the scenario file doesn't exist.
        ValueError: If a sweep spec or a resulting scenario is invalid.
        ValidationError: If pydantic validation fails on any combination.
    """
    if args.watch:
        print("error: --watch cannot be combined with a sweep", file=sys.stderr)
        return 1
    try:
        runs = [
            (label, _parse_dict(variant), params)
            for label, variant, params in expand_sweeps(
                _load_scenario_dict(args.scenario)
            )
        ]
    except (FileNotFoundError, ValueError, ValidationError) as exc:
        msg = _friendly_error(exc) if isinstance(exc, ValidationError) else exc
        print(f"error: {msg}", file=sys.stderr)
        return 1
    try:
        return _run_set(args, out_dir, runs)
    except OSError as exc:
        print(f"error: could not write to {out_dir}/: {exc}", file=sys.stderr)
        return 1
