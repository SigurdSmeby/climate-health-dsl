"""The `dsl` command: wires loader → schema → engine → output together.

Usage:

    dsl run scenario.yaml -o out/
    dsl run scenario.yaml              # auto-named folder under out/
    dsl run out/foo/metadata.json      # reproduce a previous run
    dsl check scenario.yaml            # what it would plant; writes nothing
    dsl test scenario.yaml --models models.yaml   # generate, ask CHAP models

Hard validation errors stop the run with a clear message and a non-zero
exit code BEFORE anything is generated; warnings are printed to stderr
(prefixed ``warning:``) and the run proceeds.

The implementation is split across a few internal modules:
``scenario.py`` (load/parse/validate), ``run.py`` (execute: once,
sweeps), ``watch.py`` (run again on save), ``check.py`` (check and test),
``chap.py`` (ask models), and ``output.py`` (output directory + starter
template). This file owns only argument parsing and dispatch.
"""
import argparse
import sys
from pathlib import Path

from dsl.cli.chap import add_arguments
from dsl.cli.check import check, test
from dsl.cli.output import _PLOT_FORMATS, _resolve_out_dir, _write_starter
from dsl.cli.presets import available
from dsl.cli.run import _prompt_continue, _run_once, _run_sweep
from dsl.cli.scenario import _load_scenario_dict
from dsl.cli.sweep import has_sweep
from dsl.cli.watch import _watch_loop


def _positive_int(text: str) -> int:
    """An argparse type for a count that must be at least 1.

    Args:
        text: The raw command-line value.

    Returns:
        The parsed int.

    Errors Caught (raised to argparse, which exits 2 with the message):
        ArgumentTypeError: If text is not an integer, or is below 1.
    """
    try:
        value = int(text)
    except ValueError:
        raise argparse.ArgumentTypeError(f"'{text}' is not an integer.") from None
    if value < 1:
        raise argparse.ArgumentTypeError(f"must be a positive number, got {value}.")
    return value


def _list_blocks() -> int:
    """Print the registered generators, transforms, emitters and presets.

    Returns:
        Exit code: always 0.
    """
    import dsl.emitters  # import triggers registration
    import dsl.generators
    import dsl.transforms  # noqa: F401
    from dsl.core.extension.emitter_base import emitter_registry
    from dsl.core.extension.generator_base import generator_registry
    from dsl.core.extension.transform_base import transform_registry

    print("generators (series -> generate:):")
    for name in generator_registry.names():
        print(f"  {name}")
    print("transforms (depends_on[].transforms / series modifiers):")
    for name in transform_registry.names():
        print(f"  {name}")
    print("emitters (a series' output type, written as a block):")
    for name in emitter_registry.names():
        print(f"  {name}")
    presets = available()
    if presets:
        print("presets (a whole scenario to start from, written as preset:):")
        for name in presets:
            print(f"  {name}")
    print("\nParams for each: see docs/ALL_FIELDS_AND_COMMANDS.md.")
    return 0


def _add_new(subparsers) -> None:
    """The options of ``dsl new``."""
    new_parser = subparsers.add_parser(
        "new", help="write a commented starter scenario to edit"
    )
    new_parser.add_argument(
        "path",
        nargs="?",
        help="where to write the file (default: scenario.yaml, or <template>.yaml)",
    )
    new_parser.add_argument(
        "-t",
        "--template",
        choices=available(),
        help=(
            "copy a preset instead of the starter. effect, delay, season and "
            "decoy are tests to ask a CHAP model with `dsl test`"
        ),
    )
    new_parser.add_argument(
        "-f",
        "--force",
        action="store_true",
        help="overwrite the file if it already exists",
    )


def _add_run(subparsers) -> None:
    """The options of ``dsl run``."""
    run_parser = subparsers.add_parser("run", help="run a scenario file")
    run_parser.add_argument(
        "scenario",
        help="path to a scenario YAML file, or a metadata.json to reproduce",
    )
    run_parser.add_argument(
        "-o",
        "--out-dir",
        default=None,
        help=(
            "directory to write into. If omitted, an auto-named folder under "
            "out/ is created so previous runs are never overwritten."
        ),
    )
    run_parser.add_argument(
        "--plot",
        action="store_true",
        help="also write a plot of the dataset into the output directory",
    )
    run_parser.add_argument(
        "--plot-format",
        default="html",
        # Checked here rather than at write time: a typo is an argument
        # error, so it should cost nothing, and it must stay distinct from
        # a plot that could not be written because the machine lacks a
        # browser — which is a warning, not a failed run.
        choices=_PLOT_FORMATS,
        help="plot file format: html (interactive) or png/svg/pdf (default: html)",
    )
    run_parser.add_argument(
        "--plot-ticks",
        type=_positive_int,
        metavar="N",
        help=(
            "gridline every N periods on the plot (default: one year, so 12 "
            "on monthly data). Use 6 to read a half-year cycle."
        ),
    )
    run_parser.add_argument(
        "--watch",
        action="store_true",
        help="re-run automatically whenever the scenario file is saved",
    )
    run_parser.add_argument(
        "--new",
        action="store_true",
        help="skip the continue prompt; always write a fresh auto-named folder",
    )
    run_parser.add_argument(
        "--discard-answers",
        action="store_true",
        help=(
            "write even if it deletes saved model answers (probes/*/results/); "
            "without it such a run is refused"
        ),
    )


def _add_check(subparsers) -> None:
    """The options of ``dsl check``."""
    check_parser = subparsers.add_parser(
        "check", help="show what a scenario would plant, without writing data"
    )
    check_parser.add_argument("scenario", help="path to a scenario YAML file")


def _add_test(subparsers) -> None:
    """The options of ``dsl test``."""
    test_parser = subparsers.add_parser(
        "test", help="generate the data, ask CHAP models the probes, print the scores"
    )
    test_parser.add_argument(
        "scenario", help="a scenario YAML file, or a folder `dsl run` already wrote"
    )
    add_arguments(test_parser)
    test_parser.add_argument(
        "-o",
        "--out-dir",
        type=Path,
        help=(
            "directory to write into (default: out/<scenario name>/). Use the "
            "same one again to continue an interrupted test."
        ),
    )
    test_parser.add_argument(
        "--discard-answers",
        action="store_true",
        help="generate even if it deletes saved model answers",
    )


def _build_parser() -> argparse.ArgumentParser:
    """Every command and its options, in the order --help lists them."""
    parser = argparse.ArgumentParser(
        prog="dsl",
        description="Generate a synthetic climate-health dataset from a YAML scenario.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)
    _add_new(subparsers)
    subparsers.add_parser(
        "list", help="list the registered generators and transforms"
    )
    _add_run(subparsers)
    _add_check(subparsers)
    _add_test(subparsers)
    return parser


def main(argv: list[str] | None = None) -> int:
    """Entry point for the console script.

    ``argv`` defaults to the real command line; tests pass a list instead
    so they can invoke the CLI in-process.

    Args:
        argv: Command-line arguments (defaults to sys.argv[1:]).

    Returns:
        Exit code: 0 on success, 1 on error.
    """
    args = _build_parser().parse_args(argv)

    if args.command == "new":
        path = args.path or f"{args.template or 'scenario'}.yaml"
        return _write_starter(Path(path), args.force, args.template)

    if args.command == "list":
        return _list_blocks()

    if args.command == "check":
        return check(args.scenario)

    if args.command == "test":
        return test(args)

    # Where to write. With no -o and no --new, offer to continue an existing run
    # rather than spawning out/<name>_1, _2, … An explicit -o always wins; --new
    # forces fresh auto-numbering; a non-interactive shell falls back to it too.
    if args.out_dir is None and not args.new:
        out_dir = _prompt_continue(args.scenario) or _resolve_out_dir(
            args.scenario, None
        )
    else:
        out_dir = _resolve_out_dir(args.scenario, args.out_dir)

    # A sweep in the YAML is the trigger; there is no flag.
    try:
        if has_sweep(_load_scenario_dict(args.scenario)):
            return _run_sweep(args, out_dir)
    except (FileNotFoundError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    code = _run_once(
        args.scenario, out_dir, args.plot, args.plot_format,
        tick_every=args.plot_ticks, discard_answers=args.discard_answers,
    )
    if code != 0 or not args.watch:
        return code
    # --watch keeps the same out_dir so each save overwrites in place (the
    # browser re-reads plot.html). A first-run failure already returned above.
    return _watch_loop(
        args.scenario, out_dir, args.plot, args.plot_format,
        tick_every=args.plot_ticks, discard_answers=args.discard_answers,
    )


# Allows `python -m dsl.cli.main` during development;
# the installed `dsl` command calls main() via the pyproject entry point.
if __name__ == "__main__":
    sys.exit(main())
