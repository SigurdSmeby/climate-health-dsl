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
- The packages that read CHAP's answers: `uv pip install -e ".[chap]"`.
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

## 3. Check it before you spend time on models

```bash
dsl check rain_test.yaml
```

```
10 datasets (5 seed x 2 ratio)
 ratio probe                      planted
   1.0 storm          no effect (control)
   3.0 storm 3.00x cases, 3 periods after
```

This writes nothing. It shows what each setting really plants, and gives the
same errors and warnings as `dsl run`. Is there a control, and is the effect
where you meant it to be?

To look at the data itself, run `dsl run rain_test.yaml -o out/look --plot` and
open a `plot.html`.

## 4. Test the model

```bash
dsl test rain_test.yaml --models models.yaml
```

This generates the data in `out/rain_test/`, runs the model on every dataset
and prints the scores. `--par 8` runs 8 models at once (default 4). The example
took 23 seconds with `--par 10` on a 16-thread computer. Models that run in
Docker are slower and need a lower number.

If it is interrupted, run the same command again. Finished answers are kept. To
test data you already have, give the folder instead of the scenario:
`dsl test out/rain_test --models models.yaml`.

## 5. Read the result

```
 ratio  model planted model says lowest highest  found
   1.0 linear    none      0.97x  0.91x   1.13x      -
   3.0 linear   3.00x      2.92x  2.75x   3.29x 5 of 5
```

There is one row per setting and model, over all the repeats:

- **planted**: how many times as many cases the storm really gave. `none` is the
  control.
- **model says**: the model's middle answer. `lowest` and `highest` are the
  single datasets furthest out.
- **found**: how many answers caught between 50 and 150 % of the effect. That
  range is a convention; if you quote it, state it.

**Read the control first.** The model should say about 1x there. Here it does,
so it found the effect and did not invent one.

Look at the spread too, not only the median. If single controls reach 1.5x, then
finding a 1.5x effect in one dataset proves little.

Open `out/rain_test/results.html` to look closer. Every dataset is a dot next to
the truth, so a model that invents effects shows up at once. Click a row to see
the effect period by period, and a dot to see that dataset and its forecast. It
is one file that works offline, so you can send it to someone.

Two more files in the folder hold the numbers: `probe_summary.csv` has one row
per dataset (`model says` is called `reported` there, and `capture` is the share
of the effect the model caught, where 100 is all of it), and `probe_results.csv`
has the forecast month by month.

## What to test next

Four tests are ready to copy. Each has a control, repeats, and a note on how to
read the answer:

| Template | Question |
|---|---|
| `effect` | How weak an effect can the model find? |
| `delay` | Can it handle a longer delay? |
| `season` | Does it confuse rain with the season? |
| `decoy` | Does it react to a column that does nothing? |

```bash
dsl new --template season          # writes season.yaml
dsl check season.yaml
dsl test season.yaml --models models.yaml
```

To run one with a small change, write only the change. This is the `effect` test
with noisier cases and 20 repeats:

```yaml
preset: effect
seed: { sweep: { to: 19 } }
series:
  - name: disease_cases
    counts: { overdispersion: 3 }       # smaller is noisier
```

That is best when several tests should share the same setup, since the file
shows exactly what differs. Copy the template when you want to change a lot.

Other things to sweep: `count: { sweep: [1, 2, 4, 8] }` for how many storms the
model needs, and `overdispersion: { sweep: [100, 10, 3] }` for how much noise it
can take. Change one thing at a time, and keep the control.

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
| Every `planted` is `none` | The `horizon` is shorter than the lag, or the ratio is 1.0. |

## See also

- **[Reference](REFERENCE.md)**: every field, including [`events`](REFERENCE.md#events)
  and [sweeps](REFERENCE.md#sweeps-one-scenario-many-datasets).
- **[Concepts](CONCEPTS.md)**: how the case counts are built.
