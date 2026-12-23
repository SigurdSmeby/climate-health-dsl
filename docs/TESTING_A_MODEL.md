# Testing a CHAP model

Find out whether a forecasting model learned a relationship you planted: write
one scenario, generate the data, ask the model, read a table.

New to scenarios? Do the [tutorial](TUTORIAL.md) first. Looking up a field? See
[probes in the reference](REFERENCE.md#probes-ask-a-model-what-one-event-did).

## The idea

You plant a known effect, such as "100 mm of rain gives 3 times as many cases,
3 months later". The tool then makes two copies of the same world:

- **A**: as generated, with a rain storm in period 119.
- **B**: identical, but without that one storm.

The model forecasts both. The storm is the only difference, so the gap between
the forecasts is the model's own answer to "what did this storm do?".

This catches what forecast error cannot. A model can score well by following
the season and still be wrong about rain.

## Before you start

- This repo installed (see the [README](../README.md)), with its environment
  active: `source .venv/bin/activate`.
- The `chap` command: check with `chap --version`. This guide was run with 2.6.0.
- A CHAP model on disk: a folder with an `MLproject` file. The example uses
  `minimalist_configurable_model`, a small linear model.

## 1. Write the test

Save as `rain_test.yaml`:

```yaml
period: monthly
n_total: 126
start_period: 2009-07
seed: { sweep: { from: 0, to: 4 } }              # 5 repeats of each setting
locations: { loc1: { population: 100000 } }

events:
  # 4 storms at random in the training years, plus the test storm in period 119
  storm: { count: 4, min_gap: 6, between: [6, 113], at: [119] }

series:
  - name: rainfall
    unit: mm
    generate: flat
    params: { level: 0, noise: 1, clamp_min: 0 }
    events: { storm: { add: 100 } }              # each storm is 100 mm
  - name: disease_cases
    counts: { median_rate: 0.01, max_rate: 0.3, distribution: negative_binomial, overdispersion: 10 }
    depends_on:
      # 100 mm gives this many times as many cases, 3 months later. 1.0 = control
      - { series: rainfall, lag: 3, effect: { ratio: { sweep: [1.0, 3.0] }, per: 100 } }

probes:
  storm: { event: storm, at: 119, horizon: 6 }   # train up to 119, forecast 120-125
```

Three choices make this a test rather than just a dataset:

- **A control.** `ratio: 1.0` plants no effect. Without it you cannot tell a
  model that found the effect from one that always reports something.
- **Repeats.** Sweeping the seed gives the same setting with new random draws.
  Five is enough to try things out; use 20 or more for a result you will quote.
- **A fixed storm to remove.** The probe needs the event to fire in period 119
  in every dataset, so `at: [119]` is there as well as `count`.

The `horizon` must be longer than the lag, or the effect lands after the
forecast ends and every run looks like a control.

## 2. Describe the model

Save as `models.yaml`:

```yaml
linear:
  path: ~/Repos/minimalist_configurable_model
  config: { user_option_values: { n_lags: 3 } }
```

| Key | Meaning |
|---|---|
| `path` | The model's folder. |
| `config` | What CHAP passes to the model. Its options are listed in its `MLproject`. |
| `max_horizon` | Set this if the model forecasts fewer periods than the probe asks for. |
| `noise_columns` | Columns the model requires but your test does not use, filled with noise around a mean: `{ mean_temperature: 25 }`. |

To give the model an extra column from your scenario, name it in the config:
`additional_continuous_covariates: [humidity]`.

The same model with other options is another entry with **another name**, such as
`linear_6lags`. That is how you test a setting.

## 3. Generate the data and look at it

```bash
dsl run rain_test.yaml -o out/rain_test --plot
```

This writes 10 datasets (5 seeds x 2 ratios). Open one `plot.html` before you
spend time on models: are the storms there, and do cases rise after them?

## 4. Ask the model

```bash
uv run tools/chap_probe.py out/rain_test --models models.yaml --par 4
```

Run it from the repo root, or give the full path to the script. `--par` is how
many model runs go at once. The example took 23 seconds with `--par 10` on a
16-thread computer. Models that run in Docker are slower and need a lower number.

If it is interrupted, run the same command again. Finished answers are kept.

## 5. Read the result

`out/rain_test/probe_summary.csv` has one row per dataset, probe, model and
location. To summarise it, save this as `summary.py` and run `python summary.py`:

```python
import pandas as pd

d = pd.read_csv("out/rain_test/probe_summary.csv")
d["found"] = d.capture.between(50, 150)
print(d.groupby(["model", "ratio"]).agg(
    truth=("truth", "median"), reported=("reported", "median"),
    lowest=("reported", "min"), highest=("reported", "max"),
    capture=("capture", "median"), found=("found", "mean"), n=("found", "size")).round(2))
```

The example gave:

| ratio | truth | reported | lowest | highest | capture | found | n |
|---|---|---|---|---|---|---|---|
| 1.0 | 1.0 | 0.97 | 0.91 | 1.13 | – | – | 5 |
| 3.0 | 3.0 | 2.92 | 2.75 | 3.29 | 97 | 1.0 | 5 |

- **truth**: how many times more cases the storm really gave.
- **reported**: how many times more the model forecast.
- **capture**: how much of the effect the model found. 100 is all of it, 0 is
  none, below 0 is the wrong direction, well above 100 is an overreaction.
- **found**: the share of datasets with capture between 50 and 150. That
  range is a convention; pick your own and state it.

**Read the control first.** It should report about 1.0. Here it does, so the
model found the effect and did not invent one. `capture` is empty for a control,
and `found` means nothing there (the script prints 0).

Look at the spread too, not only the median. If single controls reach 1.5, then
finding a 1.5x effect in one dataset proves little.

For the forecast month by month, use `probe_results.csv`.

## What to test next

Change one thing at a time, and keep the control.

| Question | Change |
|---|---|
| How weak an effect can it find? | `ratio: { sweep: [1.0, 1.2, 1.5, 2.0, 3.0] }` |
| How many storms does it need? | `count: { sweep: [1, 2, 4, 8] }` |
| How much noise can it take? | `overdispersion: { sweep: [100, 10, 3] }` (smaller is noisier) |
| Does a longer delay break it? | `lag: { sweep: [2, 3, 4, 5] }` |
| Does it confuse rain with season? | Add a yearly event on `disease_cases` that rain does not cause |
| Does it use a column that does nothing? | Add a series with its own storms that disease does not depend on, and probe that |

When you sweep `lag`, the planted runs peak in different months, but every
control is read at just one of them. Check the controls month by month in
`probe_results.csv`.

If the model misses an effect, check its settings before blaming it. A model
that looks 3 months back cannot see a delay of 5.

## Common problems

| Problem | Why, and what to do |
|---|---|
| "saved model answers to probes this run would change" | The scenario changed, so the old answers no longer fit the data. Use a new `-o` folder, or add `--discard-answers` to delete them. |
| "saved answers are outdated" | The model's settings, code or data changed. The script runs those again by itself. To keep both versions, give the changed model a new name. |
| "sits at its ceiling" | Most months are at `max_rate`, so no effect can show. Use a smaller weight, `effect`, or `standardize: true`. |
| "the forecast covers 1 to ..." | The effect lands after the forecast ends. Raise the probe's `horizon`. |
| "event does not fire in period 119" | The probed event needs that period in `at:`. |
| "answers have no 'reported'" | Nothing was planted, and no other run shows which month to read. Pass `--score-at 3` with the month you expect. |
| Every truth is 1.0 | The `horizon` is shorter than the lag, or the ratio is 1.0. |

## See also

- **[Reference](REFERENCE.md)**: every field, including [`events`](REFERENCE.md#events)
  and [sweeps](REFERENCE.md#sweeps-one-scenario-many-datasets).
- **[Concepts](CONCEPTS.md)**: how the case counts are built.
