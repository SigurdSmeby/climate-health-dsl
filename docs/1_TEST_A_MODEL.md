# Test a model

Find out whether a forecasting model learned a relationship you planted: copy a
test, run it, read a table. The first test runs for a few minutes.

- **New here?** Follow steps 1 to 5. You do not need to know the scenario format.
- **Been here before?** Go to [your own model](#test-your-own-model),
  [your own question](#ask-your-own-question) or [real climate](#use-real-climate).

## The idea

The test plants a known effect, such as "100 mm of rain gives 3 times as many
cases, 3 months later". It then makes two copies of the same world:

- **A**: as generated, with a rain storm in period 119.
- **B**: identical, but without that one storm.

The model forecasts both. The storm is the only difference, so the gap between
the forecasts is the model's own answer to "what did this storm do?".

This catches what forecast error cannot. A model can score well by following
the season and still be wrong about rain.

## 1. Get CHAP and a small model

Install this repo first (see the [README](../README.md#install)). Then, from its
folder:

```bash
uv pip install -e ".[chap]"                 # what is needed to read CHAP's answers
uv tool install chap-core                   # the `chap` command
chap --version

git clone https://github.com/chap-models/minimalist_configurable_model ~/chap-models/minimalist_configurable_model
```

The model is a small linear regression that runs in seconds. This guide was run
with CHAP 2.6.0 and 2.9.0.

## 2. Copy a test

```bash
uv run dsl new --template effect            # writes effect.yaml
uv run dsl check effect.yaml
```

```
50 datasets (10 seed x 5 ratio)
 ratio probe                      planted
   1.0 storm          no effect (control)
   1.2 storm 1.20x cases, 3 periods after
   1.5 storm 1.50x cases, 3 periods after
   2.0 storm 2.00x cases, 3 periods after
   3.0 storm 3.00x cases, 3 periods after
```

`dsl check` writes nothing. It shows what the test plants: the storm gives from
1.2 to 3 times as many cases, and in the first row nothing at all. Each row is
made 10 times with new random draws.

## 3. Ask the model

```bash
uv run dsl test effect.yaml --models examples/models.yaml
```

[`examples/models.yaml`](../examples/models.yaml) says which model to ask. It is
ready to use if you cloned the model to the folder above; otherwise change
`path`.

This generates the data in `out/effect/`, asks the model about all 50 datasets
and prints the scores. It took 3 minutes with 4 runs at a time, the
default; `--par 8` runs 8. If it is interrupted, run the same command again.
Finished answers are kept.

## 4. Read the answer

```
 ratio  model planted model says lowest highest    found
   1.0 linear    none      0.96x  0.83x   1.13x        -
   1.2 linear   1.20x      1.14x  1.00x   1.33x  7 of 10
   1.5 linear   1.50x      1.42x  1.24x   1.65x 10 of 10
   2.0 linear   2.00x      1.89x  1.66x   2.20x 10 of 10
   3.0 linear   3.00x      2.81x  2.48x   3.29x 10 of 10
```

There is one row per setting and model, over all the repeats:

- **planted**: how many times as many cases the storm really gave. `none` is the
  control.
- **model says**: the model's middle answer. `lowest` and `highest` are the
  single datasets furthest out.
- **found**: how many answers caught between 50 and 150 % of the effect. That
  range is a convention; if you quote it, state it.

**Read the control first.** The model should say about 1x there. Here it does,
so it does not invent an effect.

**Then compare the spread.** The controls go from 0.83x to 1.13x. The answers at
1.2x go from 1.00x to 1.33x, so the two overlap: an effect that small cannot be
told from noise. From 1.5x they are clear of each other. That is the answer to
this test: *this model finds an effect of 1.5x or more, with 4 storms to learn
from.*

Open `out/effect/results.html` to look closer. Every dataset is a dot next to
the truth. Click a row to see the effect period by period, and a dot to see that
dataset and its forecast. It is one file that works offline, so you can send it
to someone.

## 5. Change one thing

Open `effect.yaml`. The parts that make it a test:

| Line | What it does |
|---|---|
| `seed: { sweep: { from: 0, to: 9 } }` | The 10 repeats. Use 20 or more for a result you will quote. |
| `events: storm: { count: 4, ..., at: [119] }` | 4 storms to learn from, at random, and the one the model is asked about. |
| `events: { storm: { add: 100 } }` under `rainfall` | Each storm is 100 mm. |
| `lag: 3` | The cases come 3 months after the rain. |
| `effect: { ratio: { sweep: [1.0, ...] }, per: 100 }` | 100 mm gives this many times as many cases. `1.0` is the control. |
| `probes: storm: { ..., at: 119, horizon: 6 }` | Train up to period 119, then forecast 6 months. |

Change `count: 4` to `count: 1`, so the model has a single storm to learn from,
and run it again into a new folder:

```bash
uv run dsl test effect.yaml --models examples/models.yaml -o out/effect_1_storm
```

Does it still find 1.5x? With us it did so in only 3 of 10, and one control
reached 1.55x. With a single storm to learn from, only the effects of 2x and 3x
were found reliably. Change one thing at a time, and keep the control.

Three more tests are ready to copy. Each file says how to read its answer:

| Template | Question |
|---|---|
| `effect` | How weak an effect can the model find? |
| `delay` | Can it handle a longer delay? |
| `season` | Does it confuse rain with the season? |
| `decoy` | Does it react to a column that does nothing? |

---

The rest is for when you know the basics.

## Test your own model

`models.yaml` belongs to this tool. CHAP never sees it: `dsl test` reads it and
starts CHAP once for each dataset and model. Copy
[`examples/models.yaml`](../examples/models.yaml) and add a block:

| Key | Meaning |
|---|---|
| (the block's name) | Yours to choose, without `/`. It is what the results show. |
| `path` | The model's folder, with an `MLproject` file in it. A relative path starts from the folder `models.yaml` is in. |
| `config` | Passed on to the model as it is. What it accepts is listed in its `MLproject`, so look there and not here. |
| `max_horizon` | Set this if the model forecasts fewer periods than the probe asks for. |
| `noise_columns` | Columns the model requires but your test does not use, filled with noise around a mean: `{ mean_temperature: 25 }`. |

**Give it more columns.** Name them in the config. The `decoy` template has a
`humidity` column that does nothing, but a model only sees it if you say so:

```yaml
linear_humidity:
  path: ~/chap-models/minimalist_configurable_model
  config:
    user_option_values: { n_lags: 3 }
    additional_continuous_covariates: [humidity]
```

**Compare two versions.** The same model with another setting is another block
with **another name**. This is the `delay` template with `n_lags: 3` and
`n_lags: 6`, 3 repeats:

```
 lag  ratio        model planted model says lowest highest  found
   5    1.0       linear    none      1.00x  0.99x   1.00x      -
   5    1.0 linear_6lags    none      1.11x  1.08x   1.16x      -
   5    3.0       linear   3.00x      1.00x  0.99x   1.00x 0 of 3
   5    3.0 linear_6lags   3.00x      3.17x  3.16x   3.42x 3 of 3
```

A model that looks 3 months back cannot see a delay of 5. So check a model's
settings before you blame it for missing an effect.

**A model in Docker.** Docker must be running. EWARS needs its rain column
named, or it does not use it:

```bash
git clone https://github.com/chap-models/ewars_template ~/chap-models/ewars_template
```

```yaml
ewars:
  path: ~/chap-models/ewars_template
  config:
    additional_continuous_covariates: [rainfall]
    user_option_values: { n_lags: 3 }
```

The first run downloads an image of about 5 GB. Start with a few datasets and a
low `--par`, and pick models with `--only ewars`.

## Ask your own question

For a small change to a template, write only the change. This is the `effect`
test with noisier cases and 20 repeats:

```yaml
preset: effect
seed: { sweep: { to: 19 } }
series:
  - name: disease_cases
    counts: { overdispersion: 3 }       # smaller is noisier
```

That is best when several tests should share the same setup, since the file
shows exactly what differs.

For a new question, this is a whole test from an empty file. Save as `rain_test.yaml`, or change it to fit your question:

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

**Use `effect`, not `standardize: true`, for what the storm drives.**
Standardizing measures the rain by its spread over the whole series, and the
storm is part of that spread. So removing the storm would change the training
data too, and A and B would no longer differ by the storm alone. `dsl check`
warns if this happens.

Other things to sweep: `count: { sweep: [1, 2, 4, 8] }` for how many storms the
model needs, and `overdispersion: { sweep: [100, 10, 3] }` for how much noise it
can take.

To look at the data itself, run `uv run dsl run rain_test.yaml -o out/look --plot`
and open a `plot.html`. To test data you already have, give the folder instead of
the scenario: `uv run dsl test out/look --models models.yaml`.

Two files hold the numbers behind the page: `probe_summary.csv` has one row per
dataset (`model says` is called `reported` there, and `capture` is the share of
the effect the model caught, where 100 is all of it), and `probe_results.csv` has
the forecast month by month.

## Use real climate

In the templates it is dry between the storms, which makes the effect easy to
see. Real rain follows the season. [`real_climate_test.yaml`](../examples/real_climate_test.yaml)
plants one storm on top of real rain from three provinces in Laos:

```bash
uv run dsl test examples/real_climate_test.yaml --models examples/models.yaml
```

```
 ratio  model planted model says lowest highest   found
   1.0 linear    none      0.83x  0.70x   1.37x       -
   2.0 linear   1.98x      1.49x  1.29x   3.64x 8 of 15
```

The same model does much worse. The control reaches 1.37x, and the answers to a
2x effect start at 1.29x, with only 30 months to learn from. Use the templates
to find out *what* a model can learn, and a test like this to see how much of
that is left on data like yours.

To use your own CSV, see [`from_csv`](ALL_FIELDS_AND_COMMANDS.md#from_csv--real-data).

## Common problems

| Problem | Why, and what to do |
|---|---|
| "saved model answers to probes this run would change" | The scenario changed, so the old answers no longer fit the data. Use a new `-o` folder, or add `--discard-answers` to delete them. |
| "saved answers are outdated" | The model's settings, code or data changed. The script runs those again by itself. To keep both versions, give the changed model a new name. |
| "sits at its ceiling" | Most months are at `max_rate`, so no effect can show. Use a smaller weight, or `effect`. |
| "the forecast covers 1 to ..." | The effect lands after the forecast ends. Raise the probe's `horizon`. |
| "event does not fire in period 119" | The probed event needs that period in `at:`. |
| "answers have no 'reported'" | Nothing was planted, and no other run shows which month to read. Pass `--score-at 3` with the month you expect. |
| Every `planted` is `none` | The `horizon` is shorter than the lag, or the ratio is 1.0. |

## See also

- **[All fields and commands](ALL_FIELDS_AND_COMMANDS.md)**: every field, including [`events`](ALL_FIELDS_AND_COMMANDS.md#events)
  and [sweeps](ALL_FIELDS_AND_COMMANDS.md#sweeps-one-scenario-many-datasets).
- **[How it works](HOW_IT_WORKS.md)**: how the case counts are built.
