# /// script
# requires-python = ">=3.11"
# dependencies = ["dsl[chap]"]
#
# [tool.uv.sources]
# dsl = { path = "..", editable = true }
# ///
"""`dsl test <folder>` for a computer without the `chap` extra installed.

    uv run tools/chap_probe.py data/ --models models.yaml [--only ewars,linear] [--par 8]

uv fetches what is needed to read CHAP's answers. The code is in src/dsl/cli/chap.py.
"""
import argparse
import sys
from pathlib import Path

from dsl.cli.chap import add_arguments, ask, load_models

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("data", type=Path, help="a `dsl run` output folder (one run or a sweep)")
    add_arguments(parser)
    args = parser.parse_args()
    sys.exit(ask(args.data, *load_models(args.models, args.only), args.par, args.score_at))
