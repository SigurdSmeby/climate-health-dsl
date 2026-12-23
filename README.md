# DSL — synthetic climate-health data

Generate climate-health datasets whose relationships you **already know**.

A scenario file says how climate drives disease — which series depend on which,
how many periods later, how strongly. The tool emits a dataset that embeds
exactly that. So when a forecasting model claims to have found a two-month
rainfall lag, you can check it against the lag you planted, rather than against
an unknown real-world one.

Output is plain CSV in long format, so anything that reads a CSV can use it.

## Install

Python 3.11+, with [uv](https://docs.astral.sh/uv/):

```bash
uv venv && uv pip install -e ".[dev]"
```

To test CHAP models with `dsl test`, install `".[dev,chap]"` instead.

## Two ways to use it

**Test a model.** *Did my model learn what the rain does?* Copy a ready-made test,
ask a CHAP model, and see how much of the planted effect it found:

```bash
uv run dsl new --template effect
uv run dsl test effect.yaml --models examples/models.yaml
```

```
 ratio  model planted model says lowest highest    found
   1.0 linear    none      0.96x  0.83x   1.13x        -
   3.0 linear   3.00x      2.81x  2.48x   3.29x 10 of 10
```

Start with **[Test a model](docs/1_TEST_A_MODEL.md)**, which also says how
to install CHAP and get a model.

**Make a dataset.** *I need data where I know the answer.* Write what drives what,
and get a CSV:

```bash
uv run dsl new my_scenario.yaml                 # a commented starter to edit
uv run dsl run my_scenario.yaml --plot          # generate a dataset + a plot
```

Start with **[Make a dataset](docs/2_MAKE_A_DATASET.md)**.

| | New here | Been here before |
|---|---|---|
| **Test a model** | [Steps 1 to 5](docs/1_TEST_A_MODEL.md#1-get-chap-and-a-small-model), from a template | [Your own model](docs/1_TEST_A_MODEL.md#test-your-own-model), [your own question](docs/1_TEST_A_MODEL.md#ask-your-own-question), [real climate](docs/1_TEST_A_MODEL.md#use-real-climate) |
| **Make a dataset** | [Steps 1 to 8](docs/2_MAKE_A_DATASET.md#1-write-a-scenario), from a starter file | [Many at once](docs/2_MAKE_A_DATASET.md#11-go-further), [CHAP evaluation](docs/2_MAKE_A_DATASET.md#12-evaluate-a-model-with-chap), [your own building block](docs/ADD_YOUR_OWN_CODE.md) |

Every field is in **[All fields and commands](docs/ALL_FIELDS_AND_COMMANDS.md)**. How the case counts are
built, and why, is in **[How it works](docs/HOW_IT_WORKS.md)**.

## The commands

```bash
uv run dsl new my_scenario.yaml        # write a starter file, or a test with --template
uv run dsl check my_scenario.yaml      # show what it plants, write nothing
uv run dsl run my_scenario.yaml        # generate the data; --plot --watch to see it live
uv run dsl test effect.yaml --models examples/models.yaml     # ask CHAP models
uv run dsl list                        # show the building blocks
```

`dsl run` writes `simulated_data.csv` plus a `metadata.json` that reproduces
the run byte-for-byte.

### Start from a preset

A whole scenario you did not have to write. `preset:` loads one and your file
says only what differs:

```yaml
preset: climate
n_total: 120
```

Seven ship. `minimal`, `climate` and `evaluation` (five folds plus the report
that says what each one contains) are ordinary datasets. `effect`, `delay`,
`season` and `decoy` are tests to ask a CHAP model. A series you name is merged into the
preset's, so changing one parameter does not drop the rest.

### One scenario, many datasets

Any value can say which values to try, and the run writes one dataset per
combination — no flag, the `sweep:` is the trigger:

```yaml
depends_on:
  - series: rainfall
    lag: { sweep: [1, 2, 3] }
    weight: { sweep: { from: 0.2, to: 1.0, step: 0.2 } }
    standardize: true
```

Fifteen datasets in `out/study/lag_1__weight_0p2/`, …, each reproducible, plus
a `sweep.json` mapping every directory to the values that made it — so a
model's scores can be joined back to the relationship it was asked to recover.
Sweep `seed:` instead to vary only the draw.

## Examples

Each shows one thing:

| File | Shows |
|---|---|
| [`minimal.yaml`](examples/minimal.yaml) | the smallest scenario that runs |
| [`from_real_climate.yaml`](examples/from_real_climate.yaml) | real climate from a CSV, synthetic disease |
| [`linked_series.yaml`](examples/linked_series.yaml) | series driving each other, and a shock hitting several at once |
| [`cross_validation.yaml`](examples/cross_validation.yaml) | folds for evaluation, with a report of what each contains |
| [`models.yaml`](examples/models.yaml) | which CHAP models to ask, ready to copy |
| [`real_climate_test.yaml`](examples/real_climate_test.yaml) | a model test on real rain |

The tests to start from are templates: `dsl new --template effect` (or `delay`,
`season`, `decoy`).

## Development

`uv run pytest` covers determinism, ground-truth recovery,
validation and the full CLI. `uv run ruff check .` lints. Add tests with every
feature, in the same commit; commits follow
[Conventional Commits](https://www.conventionalcommits.org).
