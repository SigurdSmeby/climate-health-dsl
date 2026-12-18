"""Write the A/B datasets a probe asks a model about, with their ground truth.

A is the dataset as generated. B is the same world without one firing of an
event. Both start after the lag warm-up and are cut after the forecast window, so a model trained on all but
the last ``horizon`` rows is asked exactly the probe's question. The truth is
the noise-free expected count of each count series in both worlds, which is
what a model's forecast should move by.
"""
import json
import shutil
from pathlib import Path

import pandas as pd

from dsl.core.config.schema import ScenarioConfig
from dsl.core.pipeline.engine import run

PROBES_DIRNAME = "probes"


def write_probes(config: ScenarioConfig, df: pd.DataFrame, out_dir: Path) -> list[str]:
    """Write ``probes/<name>/{A,B}/data.csv`` and ``probe.json`` for each probe.

    Args:
        config: The validated scenario.
        df: The generated dataset (world A).
        out_dir: The run's output folder.

    Returns:
        Warnings: one per probe whose training rows differ between A and B
        before the probed period, which means the answer leaks into training
        (a standardized parent rescales the whole series, for one).

    Errors Caught (raised to caller):
        ValueError: If the event does not fire in the probed period.
    """
    root = Path(out_dir) / PROBES_DIRNAME
    shutil.rmtree(root, ignore_errors=True)
    if not config.probes:
        return []
    warnings = []
    counted = [spec.name for spec in config.series if spec.counts is not None]
    truth_a = run(config, expected=True)
    for name, probe in config.probes.items():
        without = (probe.event, probe.at)
        world_b = run(config, without=without)
        truth_b = run(config, without=without, expected=True)
        row = df.groupby("location").cumcount()
        # The lag warm-up leaves leading rows blank. Models disagree on what
        # a blank count means (one CHAP model read it as a value and reported
        # an effect where none was planted), so the question leaves them out.
        blank = set(row[df.drop(columns=["time_period", "location"]).isna().any(axis=1)])
        first = 0
        while first in blank and first < probe.at:
            first += 1
        keep = (row >= first) & (row <= probe.at + probe.horizon)
        a, b = df[keep], world_b[keep]
        before = row[keep] < probe.at
        if not a[before].equals(b[before]):
            warnings.append(
                f"probe '{name}': A and B differ before period {probe.at}, so "
                f"the training data already depends on the event it takes "
                f"away. A parent with 'standardize: true' does this."
            )
        window = (row > probe.at) & keep
        truth = {
            series: {
                location: {
                    "A": truth_a[window & (df.location == location)][series].tolist(),
                    "B": truth_b[window & (df.location == location)][series].tolist(),
                }
                for location in config.locations
            }
            for series in counted
        }
        for world, frame in (("A", a), ("B", b)):
            (root / name / world).mkdir(parents=True)
            frame.to_csv(root / name / world / "data.csv", index=False)
        (root / name / "probe.json").write_text(json.dumps({
            **probe.model_dump(),
            "last_training_period": df.time_period.iloc[probe.at],
            "first_period": df.time_period.iloc[first],
            "truth": truth,
        }, indent=2))
    return warnings
