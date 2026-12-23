# All fields and commands

Every field, generator, transform and emitter. For looking things up — see
[Make a dataset](2_MAKE_A_DATASET.md) to learn the tool, and [How it works](HOW_IT_WORKS.md) for why
it works this way.

**Jump to:** [scenario](#scenario) · [`split`](#split) · [`events`](#events) ·
[`series`](#series) · [`depends_on`](#depends_on) · [`counts`](#counts) ·
[generators](#generators) · [transforms](#transforms) ·
[emitters](#emitters) · [CLI](#cli) · [output](#output)

## At a glance

```yaml
period: monthly                      # daily | weekly | monthly | yearly
n_total: 60
seed: 42
start_period: 2010-01                # optional
split: { kind: time, k: 5 }          # optional
events:                              # optional
  storm: { at: [14, 47] }
probes:                              # optional: A/B datasets for a model
  storm: { event: storm, at: 47, horizon: 6 }
locations:
  loc: { population: 100000 }
series:
  - name: rainfall
    generate: seasonal_spike
    params: { spike_height: 25 }
    events: { storm: { add: 40 } }   # what the storm does to the rain
  - name: disease_cases
    counts: { median_rate: 0.1 }
    depends_on:
      - { series: rainfall, lag: 2, weight: 0.03 }   # per mm of rain
```

## Scenario

| Field | Default | Meaning |
|---|---|---|
| `period` | required | `daily` \| `weekly` \| `monthly` \| `yearly`. Sets the label format (`20000101`, `2000-W01`, `2000-01`, `2000`) and the periods per year (365/52/12/1). |
| `n_total` | required | Number of periods to generate. |
| `seed` | `0` | Seeds all randomness. Same scenario + seed → identical output. Any non-negative integer, of any size. |
| `start_period` | 2000 start | Calendar start, in this resolution: `"2010-07"`, `"2015-W10"`, `"20100615"`, `"2003"`. Relabels only — it does **not** shift the seasonal phase (the run warns if it would matter). |
| `locations` | `["loc"]` | Mapping of name → `{population}`. Required once any series counts. A bare list works only without a count series. Population may be a generator block. |
| `events` | `{}` | Named shocks — see below. |
| `split` | unset | Evaluation folds — see below. |
| `series` | required | Everything the scenario builds. |

Population may itself vary over time:

```yaml
locations:
  loc:
    population: { generate: linear_trend, params: { start: 70000, slope: 90 } }
```

## `split`

Writes `folds/fold_N/{train,test}.csv` plus a report. Omit for a single dataset.

| Field | Default | Meaning |
|---|---|---|
| `kind` | required | `time` (forecast forward) or `location` (generalise to unseen places). |
| `k` | 1, or the location count | Number of folds. `k: 1` is a plain holdout. |
| `scheme` | `expanding` | Time only. `expanding` trains on periods *before* the test block; `blocked` tests each period once but trains on later ones too, and warns it can leak the future. |
| `min_train` | unset | `expanding` only. Floor on fold 0's training size. |

With `kind: time, k: 5` over 120 periods, folds train on 0–19, 0–39, 0–59,
0–79, 0–99, each testing the 20 periods that follow. An expanding split keeps
its first `n_total // (k + 1)` periods for training only.

## `events`

A shock that fires in given periods and can strike **several series at once** —
the one thing a generator cannot do.

```yaml
events:
  storm: { rate: 0.05 }        # or { at: [14, 47, 88] }, { count: 4 }, or { per_fold: 1 }

series:
  - name: rainfall
    events: { storm: { multiplier: 2.1 } }   # proportional
  - name: mean_temperature
    events: { storm: { add: -4.0 } }         # absolute
```

| Field | Meaning |
|---|---|
| `rate` | Probability per period, seeded. Exactly one of `rate`/`at`/`count`/`per_fold`. |
| `count` | Exactly this many, at random periods, seeded. A number, so it can be swept, unlike `at`. With `at` as well, the listed periods fire too, so a probe can take away one known firing of an ordinary event. |
| `min_gap` | With `count`: at least this many periods between two events, and between a drawn event and one listed in `at`. Default `1`. |
| `between` | With `count`: `[first, last]` periods to draw from, inclusive. Default the whole series. A count that can't fit with its gap is refused. |
| `months` | With `rate` or `count`: fire only in these calendar months, e.g. `[6]` for every June with `rate: 1`, or `[10, 11, 1, 2]` to keep storms out of season. Weekly data maps week w to month `w * 12 // 52 + 1`. Not for yearly data. |
| `at` | Explicit period offsets, fully deterministic. An empty list is an event that never fires — what `per_fold: [0, 0, 0]` resolves to, so a run can be reproduced from its own `metadata.json`. |
| `per_fold` | Place this many in **every fold's test half**, derived from the `split:` — so the periods follow k and `n_total` instead of being written down. A list gives a count per fold in order (`[1, 1, 2, 1, 1]` gives fold 2 two), and `0` leaves a fold empty on purpose. At most one event per period, so a count above the shortest test half is rejected rather than quietly trimmed. Time splits only. |
| `multiplier` | On a reacting series: scales it. Cannot move a series sitting at zero — a scenario that would leave no trace is warned about. Use `add` for a series centred near zero. |
| `add` | On a reacting series: shifts by a fixed amount, any level. |
| `ratio` | On a count series: this many times as many cases, e.g. `ratio: 3`. Turned into the `add` that does it, exact at `median_rate`. |
| `delay` | On a reacting series: the effect lands this many periods after the event. A `{min, max}` range is drawn per event and location, both ends included, so each storm in one dataset can hit after a different delay. Effects that land past the end are dropped. Two landing in one period both count. `metadata`'s ground truth reports each landing with its `cause_index`. |

Either effect takes a number, which is exact, or a `{min, max}` range drawn per
firing — so each event differs:

```yaml
events: { storm: { per_fold: 1 } }
series:
  - name: rainfall
    events: { storm: { multiplier: { min: 2.0, max: 4.0 } } }
```

A fixed `2.5` means every storm scales by exactly 2.5, which a model can match
by memorising the constant. A range asks the harder question: did it recover
how *hard* each event was? Variance is opt-in, so a declared number stays the
ground truth you can check against.

Both effects are signed; each series gives one or the other. Events are
regional — one draw shared by every location.

## `series`

One list holds climate and disease alike. A series is a float column unless it
carries a `counts:` block.

| Field | Default | Meaning |
|---|---|---|
| `name` | required | The output column. Conventional names: `rainfall`, `mean_temperature`, `disease_cases`. |
| `unit` | optional | What the values measure (`mm`, `°C`), shown on the plot's y-axis. Pure metadata — it never changes a number. Leave it out for a series that measures nothing physical: a driver's parents are standardized before they are weighted in, so a series built from them is an index with no scale to name. |
| `generate` | optional | A [generator](#generators) for the base. May be omitted when `depends_on` is set — the base is then flat 0. A series with neither is an error. |
| `params` | `{}` | Passed to that generator, which validates its own. |
| `depends_on` | `[]` | Parent series — any number. See below. |
| `events` | `{}` | Which declared events hit this series. |
| `missing_rate` | `0` | Fraction of values blanked to NaN. |
| `autoregressive` | unset | `{phi, noise}` — AR(1) persistence. `0 ≤ phi < 1`; `1` is a non-stationary random walk and is rejected. |
| `counts` | unset | Makes it a count series. See below. |

## `depends_on`

| Field | Default | Meaning |
|---|---|---|
| `series` | required | Another declared series. Cycles of any length are rejected. |
| `lag` | `0` | Periods of delay. The warm-up becomes NaN; values never wrap. |
| `weight` | `1.0` | Effect per unit of the parent (per mm of rain), or per standard deviation with `standardize: true`. Negative is protective. |
| `effect` | | Instead of `weight`, on a count series: `{ ratio: 1.5, per: 100 }` means 100 units of the parent (100 mm) give 1.5 times as many cases. Turned into the weight that does it, exact at `median_rate`; where the rate is higher it adds a little less, since the rate stays below `max_rate`. |
| `standardize` | `false` | Turn the parent into a z-score over the whole series before weighting, so weights compare across units. The catch: an event's effect then depends on the rest of the series. Ten more storms widen the spread and every storm counts for less. Leave it off when the parent is events you will vary. |
| `transforms` | `[]` | [Transforms](#transforms) applied after the lag, before any standardizing. |

**A parent may appear more than once**, at different lags — one entry per lag,
each with its own weight. The warm-up runs as far as the longest lag that
carries a non-zero weight; a `weight: 0` entry is skipped entirely, so it
neither contributes nor blanks rows.

```yaml
depends_on:
  - { series: rainfall, lag: 1, weight: 0.6, standardize: true }
  - { series: rainfall, lag: 3, weight: 0.4, standardize: true }
```

That spreads the response over months 1 and 3 by hand.
`distributed_lag` (see [transforms](#transforms)) does the same with a kernel
when the shape matters more than the individual terms.

## `counts`

The block's presence marks a disease signal; `counts: {}` uses the defaults.
Population is **not** here — it belongs to the location.

| Field | Default | Meaning |
|---|---|---|
| `median_rate` | `0.1` | Where a typical period sits. Must be < `max_rate`. |
| `max_rate` | `0.3` | Ceiling on the expected **rate**. Individual draws scatter above it; only `population` hard-caps a drawn value. |
| `distribution` | `poisson` | `poisson` (variance = mean) or `negative_binomial` (overdispersed). |
| `overdispersion` | `10.0` | Negative binomial only. `Var = rate + rate²/k`; **smaller = more variable**. |

## Generators

A series' `generate:` names one of these.

On **daily** data the two seasonal ones count a year as 365 days, so their peak
comes one day earlier after each leap year: about five days in twenty years.
Weekly and monthly peaks stay in place.

### `seasonal_spike` — rainy season

A low baseline with a Gaussian peak at the same point each year, wrapping the
year boundary.

| Param | Default | Meaning |
|---|---|---|
| `baseline` | `2.0` | Dry-season level. |
| `spike_height` | `20.0` | Rise above baseline at the peak. |
| `spike_center` | mid-year | Which period of the year peaks, counting from 1 — `7` is July on monthly data. Anchored to the calendar, so a July peak stays in July whatever `start_period` says. |
| `spike_width` | `4.0` | Width in periods (> 0). On monthly data `4` leaves the dry season a third of the way up the peak; `2` gives a season that actually returns to `baseline`. |
| `noise` | `0.5` | Gaussian noise; `0` is fully deterministic. |
| `clamp_min` | unset | Floor — set `0` for rainfall. |

### `seasonal_smooth` — temperature

One sine cycle per year, at any resolution.

| Param | Default | Meaning |
|---|---|---|
| `mean` | `15.0` | Value it oscillates around. |
| `amplitude` | `10.0` | Swing above/below (≥ 0). `0` gives pure noise — an aperiodic driver. |
| `phase` | `0.0` | Offset in radians. |
| `noise` | `0.5` | Gaussian noise. |
| `clamp_min` | unset | Floor. |

### `flat` — control / decoy

A constant plus noise, no seasonality. A decoy checks that a model does not
latch onto an irrelevant series.

| Param | Default | Meaning |
|---|---|---|
| `level` | `0.0` | The constant. |
| `noise` | `1.0` | Gaussian noise; `0` is a flat line. |
| `clamp_min` | unset | Floor. |

### `linear_trend` — drift

`start + slope · t`. Models slow drift: growth, warming, changing reporting.

| Param | Default | Meaning |
|---|---|---|
| `start` | `0.0` | Value at period 0. |
| `slope` | `1.0` | Change per period; negative falls. |
| `noise` | `0.0` | Gaussian noise. |
| `clamp_min` | unset | Floor. |

### `outbreak_shocks` — rare extremes

Randomly timed (Poisson) sharp spikes, so no two years look alike — unlike the
regular `seasonal_spike`.

| Param | Default | Meaning |
|---|---|---|
| `baseline` | `0.0` | Quiet level. |
| `noise` | `0.0` | Gaussian noise on the baseline. |
| `rate` | `1.0` | Expected shocks per year. |
| `magnitude` | `20.0` | Rise above baseline per shock. |
| `duration` | `1` | Periods each shock stays elevated. |
| `clamp_min` | unset | Floor. |

### `from_csv` — real data

Reads values from a long-format CSV instead of synthesizing them: real climate,
synthetic disease, known relationship. Used as-is — a file shorter than
`n_total` fails rather than wrapping.

```yaml
- name: rainfall
  generate: from_csv
  params: { file: examples/data/laos_subset.csv, column: rainfall }
```

| Param | Default | Meaning |
|---|---|---|
| `file` | required | Path to the CSV (`time_period` + data columns, plus `location` if multi-location). |
| `column` | required | Which column to read. |
| `source_location` | unset | Which location's rows to use. Unset with a multi-location CSV, each output location **auto-matches** the CSV rows of its own name (and errors if there is none). |
| `start_period` | first row | A label to start reading from, e.g. `"2011-01"`. |

A three-province Lao sample is bundled at `examples/data/laos_subset.csv`, used
by [`from_real_climate.yaml`](../examples/from_real_climate.yaml). Set the
scenario's `start_period` to the source's first period to align labels.

Reproducing a `from_csv` run from `metadata.json` re-reads the file by path, so
byte-identical reproduction needs that file unchanged.

## Transforms

Reshape a parent inside a `depends_on` entry, after the lag and before
standardizing — this is how a nonlinear or distributed-lag relationship is
planted instead of a plain weight.

```yaml
depends_on:
  - series: rainfall
    weight: 2.0
    standardize: true
    transforms:
      - { name: threshold, params: { mode: hinge, threshold: 5.0 } }
```

| Name | Effect | Params |
|---|---|---|
| `threshold` | Nonlinear response: `hinge` (effect only above the threshold), `step` (binary switch), `quadratic` (U-shape: the extremes matter most), `peak` (inverted U: `threshold` is an optimum, both sides matter less — the usual shape for temperature). | `mode`, `threshold` |
| `distributed_lag` | Spreads the effect across a kernel of lags instead of one delay. Index *i* weights lag *i*. | `weights` (list) |
| `block_missing` | Blanks contiguous runs — a reporting outage, versus the scattered gaps of `missing_rate:`. | `n_blocks`, `block_len` |
| `heavy_tail` | Adds Student-t noise: fat tails and outliers, to stress a model that assumes Gaussian. | `scale`, `df` (low = heavier) |
| `log` | Saturating response: `log(x + shift)`, so equal *ratios* matter equally and the first 100mm of rain counts for more than the second. `shift` keeps a legitimate zero finite. | `shift` (default 1.0) |
| `power` | `x ** exponent`: `0.5` saturates mildly, `1.0` is linear (identity), `2.0` accelerates. Sweeping the exponent sweeps the curve's *shape*. | `exponent` (default 1.0) |

## Emitters

An emitter turns a series' finished values into its output column. The **block
name** selects it, so a series carrying `counts:` is a count series. Without
one, the series is written as floats.

| Name | Effect |
|---|---|
| `counts` | Population-relative incidence: sigmoid, scale by the location's population, draw whole counts. Fields under [`counts`](#counts). |

A new output type is one self-registering file — see [Add your own code](ADD_YOUR_OWN_CODE.md).
`dsl list` shows what is registered.

## CLI

| Command | What it does |
|---|---|
| `dsl new [path]` | Write a commented starter scenario. `-f` overwrites, `-t NAME` copies a preset instead. |
| `dsl run <scenario>` | Generate from a scenario YAML, or reproduce from a `metadata.json`. |
| `dsl check <scenario>` | Show how many datasets it makes and what is planted, with all errors and warnings: the effect of each setting with `probes:`, otherwise what drives what and how much later. Writes nothing. |
| `dsl test <scenario or folder>` | Generate the data, ask CHAP models every probe, print the scores. Needs `--models`; see [Probes](#probes-ask-a-model-what-one-event-did). |
| `dsl list` | List the registered generators, transforms, emitters and presets. |

### `dsl run` options

| Option | Default | Meaning |
|---|---|---|
| `-o`, `--out-dir DIR` | auto-named | Where to write. Omitted, an auto-named folder under `out/` keeps earlier runs intact. |
| `--plot` | off | Also write a plot. |
| `--plot-format FMT` | `html` | `html` (interactive), `png`, `svg`, `pdf`, `jpg`, `jpeg`. A static format needs kaleido and a browser; if it cannot write, the run still succeeds and the data is kept — only the plot is skipped, with a warning. |
| `--plot-ticks N` | one year | Gridline every N periods. The default follows `period`, so 12 on monthly data and every tick is the same month. Use `6` for a half-year grid. |
| `--watch` | off | Re-run on every save; live-reloading plot with `--plot`. |
| `--new` | off | Skip the continue-or-new prompt. |
| `--discard-answers` | off | Write even if it deletes saved model answers. Without it such a run is refused; see [Probes](#probes-ask-a-model-what-one-event-did). |

## Presets: start from a scenario, write only the difference

`preset: <name>` loads a bundled scenario and merges yours over it, so the file
holds what differs rather than the whole setup:

```yaml
preset: climate
n_total: 120
```

That is a complete, runnable scenario — two climate drivers, two locations and
a counted disease with planted lags, over 120 periods instead of the preset's
60.

Seven ship (`dsl list` names them):

| Preset | What you get |
|---|---|
| `minimal` | the smallest scenario that runs: one location, rainfall driving disease two periods later, 36 periods |
| `climate` | two drivers (rainfall + temperature) on different lags, two locations, 60 periods |
| `evaluation` | `climate`, plus five expanding time folds and a storm in every fold's test half, over 120 periods — ready to score a forecaster against |
| `effect` | a test for `dsl test`: how weak an effect can a model find? |
| `delay` | a test: can it handle a longer delay? |
| `season` | a test: does it confuse rain with the season? |
| `decoy` | a test: does it react to a column that does nothing? |

A preset is an ordinary scenario file in `src/dsl/presets/`, so adding one is
dropping a YAML there — no code, no registration.

To get the whole file and edit it, copy it: `dsl new --template effect`.

### Overriding

Per field, not per block. A series you name is merged into the preset's, and
the ones you do not mention are kept:

```yaml
preset: climate
series:
  - name: rainfall
    params: { spike_height: 40 }      # only this value changes
```

`rainfall` keeps its `generate`, `unit` and other params; `temperature` and
`disease_cases` are untouched.

| In the scenario | Result |
|---|---|
| a scalar (`n_total: 120`) | replaces the preset's |
| a mapping (`locations:`) | merged key by key, so one location's population can change alone |
| a list of **named** entries (`series`, `transforms`) | merged per entry on `name:`; unmentioned entries kept, new names appended |
| `depends_on` | merged per entry on `series:`, so one lag can change without restating the other parents. A parent listed twice: the first changes the preset's, the second is added |
| an empty list (`depends_on: []`) | empties the preset's |
| a list with nothing to identify entries by | replaced wholesale — matching by position would make your scenario's meaning depend on the preset's ordering |
| an explicit `null` (`split: ~`, `events: ~`) | removes the preset's block |

### Rules

- **A preset is an ordinary scenario file.** `dsl run` one directly to see what
  it produces, or copy it as a starting point and use no preset at all.
- **One level.** A preset cannot itself name a preset.
- **Nothing is removed unless you say so,** with `null` or an empty list. A
  single series the preset declares cannot be deleted.
- **`preset:` never reaches the output.** It is resolved before validation, so
  a run's `metadata.json` records the scenario it stood for — the dataset
  reproduces from its own folder, with no dependency on the preset file.
- An unknown name is an error listing what is available, with a suggestion for
  a near miss.

## Sweeps: one scenario, many datasets

Any value in a scenario can be a one-key `{sweep: ...}` mapping. The run then
writes **one dataset per combination** instead of one. There is no flag — a
`sweep:` in the YAML is what triggers it.

```yaml
series:
  - name: rainfall
    generate: seasonal_spike
    params:
      spike_height: { sweep: [10, 20, 30] }     # a list of values
  - name: disease_cases
    counts: {}
    depends_on:
      - series: rainfall
        lag: { sweep: { from: 1, to: 3 } }      # or a range; `to` is included
        weight: 0.05                            # per mm, so a higher spike does more
```

That is 3 x 3 = 9 runs:

```
out/study/
  spike_height_10__lag_1/   simulated_data.csv  metadata.json  folds/
  spike_height_10__lag_2/
  ...
  spike_height_30__lag_3/
```

| Rule | Detail |
|---|---|
| Values | **Numbers only** — whole or decimal, positive or negative. A string, null, bool, list or dict is an error. |
| `{from, to, step}` | `step` defaults to 1, and `to` is **inclusive** when it lands on a step (`{from: 10, to: 50, step: 10}` is five values ending at 50). |
| Order | Cartesian product, in the order the sweeps appear in the file. |
| Directory names | `<field>_<value>`, joined by `__`. A repeated field name (two `lag`s under different parents) is qualified by what its entry names — `rainfall_lag_1__temperature_lag_5` — or, inside an event, by the event: `septembertopp_ratio_3__rainfall_ratio_3`. `-` becomes `m` and `.` becomes `p`, so `0.5` is `0p5` and `-1.5` is `m1p5`. |
| Repeated values | An error. `sweep: [2, 2]` would give two runs one directory name. |
| Per-run metadata | Each directory's `metadata.json` holds **that combination's** values, so any one reproduces alone: `dsl run out/study/spike_height_30__lag_2/metadata.json -o out/repro`. |
| `sweep.json` | An index at the root saying which directory is which run — see below. |
| The output folder | Stale results are cleared first, so it must hold only this tool's own output — a folder with anything else in it is refused, naming what stopped it. The set is built aside and swapped in, so a failure partway leaves the old set as it was. A plain run into the same folder removes `sweep.json` but keeps the sweep's datasets. |
| Limit | 10,000 datasets. More is an error, since it is nearly always a mistyped `step`. |
| Not with | `--watch`. |

### `sweep.json`

A sweep writes an index beside the run directories. Evaluation tools identify
rows by **filename** (`chap export-metrics` does), so joining a model's scores
back to the parameters that produced them needs a translation from directory
name to values — and the name cannot serve, because `0.5` is written `0p5` and
`-1.5` is written `m1p5`.

```json
{
  "dsl_version": "1.7.1",
  "swept": ["spike_height", "lag"],
  "runs": [
    {
      "dir": "spike_height_10__lag_1",
      "params": { "spike_height": 10, "lag": 1 },
      "seed": 42,
      "dataset": "spike_height_10__lag_1/simulated_data.csv"
    }
  ]
}
```

| Key | What |
|---|---|
| `swept` | The fields this scenario varies, in the order they appear in it — the same order their values appear in each `dir`. |
| `runs[].dir` | The run directory's name, relative to the sweep folder. |
| `runs[].params` | What that run set each swept field to, as a **number** — not the slug in the name. |
| `runs[].seed` | That run's seed, which is what `metadata.json` reproduces from. |
| `runs[].dataset` | The CSV's path relative to the sweep folder, so a consumer need not know this tool's layout. |

Rewritten whole on every sweep, never merged: an entry describing a directory
that is gone is worse than no index. Its presence also marks the folder as a
sweep's own, which is what lets a later sweep clear leftovers there while
refusing to touch unrelated runs.

Joining scores to parameters is then two lines:

```python
index = json.load(open("out/study/sweep.json"))
params = pd.DataFrame([{**r["params"], "dir": r["dir"]} for r in index["runs"]])
```

**Seed robustness** is a sweep over `seed:` — N datasets differing only by
draw, so a result can be reported as a spread rather than one number:

```yaml
seed: { sweep: { from: 42, to: 61 } }    # 20 datasets -> out/study/seed_42/ …
```

## Probes: ask a model what one event did

A probe turns a scenario into a question for a forecasting model: *if this
event had not happened, what would you have forecast?* The answer shows
whether the model learned the relationship you planted.

```yaml
events:
  testregn: { at: [119] }
probes:
  testregn: { event: testregn, at: 119, horizon: 6 }
```

| Key | Meaning |
|---|---|
| `event` | A declared event that fires in period `at`. |
| `at` | The period taken away, and the last one a model trains on. |
| `horizon` | How many periods after `at` the model forecasts. |

For each probe the run writes `probes/<name>/`:

- `A/data.csv`: the dataset as generated, cut after `at + horizon`.
- `B/data.csv`: the same world without that one firing. Every random stream
  is unchanged, so the two differ only by what the event caused. The other
  firings keep their own strength and delay.
- `probe.json`: the probe, and `truth`: the expected count of every count
  series in each world, per location and horizon, without noise. The planted
  effect is `truth.A / truth.B`, worked out by the generator, so it stays
  right with lags, delays, transforms and a saturating rate.

A warning is printed if A and B differ before `at`: the training data then
already depends on what the probe takes away. A parent with
`standardize: true` does this, because the event moves its spread. `dsl run`
also warns when the event reaches the cases only after the `horizon`, since
such a probe looks exactly like a control.

`dsl test` runs CHAP models on every probe in a run or sweep and scores the
answers. [Test a model](1_TEST_A_MODEL.md) walks through one:

```bash
dsl test scenario.yaml --models models.yaml --par 8
```

| Option | Default | Meaning |
|---|---|---|
| `--models FILE` | required | Which models to ask. |
| `--only NAMES` | all | Comma-separated names from that file. |
| `--par N` | 4 | Model runs at once. |
| `-o`, `--out-dir DIR` | `out/<scenario name>/` | Where to write. The same folder every time, so a second run continues the first. |
| `--score-at H` | where the truth moves most | Read every answer at this horizon. |
| `--discard-answers` | off | Generate even if it deletes saved answers. |

Given a folder that `dsl run` wrote, it asks about that data and generates
nothing. It needs `uv pip install -e ".[chap]"`; without that,
`uv run tools/chap_probe.py <folder> --models models.yaml` does the same.

It writes `results.html`, a page to look at the answers in, `probe_results.csv` (one row per horizon) and `probe_summary.csv`
with `capture`: how much of the planted effect the model forecast, over the
whole window. 100 is all of it, 0 is no reaction. With one affected month it is
100 · log(forecast A / forecast B) / log(truth A / truth B).

A CHAP model forecasts `disease_cases`, so with several count series only that
one is scored. A swept probe `horizon` is called `swept_horizon` in the CSVs.

`reported` and `truth` are read at the horizon where the truth moves most. A
control, where nothing was planted, is read at the horizon used by the planted
runs with the most similar settings, so a false effect shows up there. If the sweep has none, pass
`--score-at` with the horizon to read. [Test your own model](1_TEST_A_MODEL.md#test-your-own-model)
explains `models.yaml`.

**Saved answers.** Each answer is kept in `probes/<name>/results/<model>.json`,
where `made_with` records the model's settings, its git commit, the CHAP version
and a hash of the data. Running the test again reuses an answer only if the
settings, model code and data are the same. A new CHAP version is recorded but
does not by itself trigger a new run. The two CSVs cover every model with
answers, also with `--only`.

`dsl run` into the same folder keeps the answers to probes that come out
identical, and refuses to write if any other answer would be lost.
`--discard-answers` overrides that.

## Output

| File | When | Contents |
|---|---|---|
| `simulated_data.csv` | always | `time_period`, `location`, one column per series, `population`. |
| `folds/fold_N/{train,test}.csv` | with `split:` | One folder per fold, ready to use unsliced. |
| `folds/report.{md,json}` | with `split:` | Per-fold sizes, coverage, missing values, and every planted feature per side — the count, the exact periods it sits at, and which locations drew it. Plus a warning for any fold whose test half lacks a kind the scenario plants. |
| `metadata.json` | always | The ground truth: seed, lags, weights, transforms, rates, generators, version, resolved scenario. Feed back to `dsl run` to reproduce byte-for-byte. |
| `probes/<name>/{A,B}/data.csv`, `probe.json` | with `probes:` | The A/B pair a model is asked about, cut after the forecast window, and the noise-free truth of both. See [Probes](#probes-ask-a-model-what-one-event-did). |
| `plot.{html,png,svg,pdf}` | with `--plot` | Faceted series over time, one line per location, a gridline on every year, the evaluation boundary marked. |

Same scenario + seed → identical files, **on the same version**. Changing how
the random streams are derived changes the numbers, so a `metadata.json` is
guaranteed to reproduce its dataset only under the version that wrote it (the
sidecar records that version). Two such changes have happened:

| Change | What it moved |
|---|---|
| Per-component RNG streams | Any scenario using a stochastic transform (`heavy_tail`, `block_missing`) or `autoregressive:`. Before it, adding a transform to one dependency shifted another's draws. |
| Seed no longer masked to 32 bits | Seeds above 2³², which previously aliased onto `seed % 2³²`. |

Output is checked against the dataset
rules a forecasting tool expects; findings print as `warning:` and the run
still completes. Synthetic output always satisfies them — findings arise from
`from_csv` data with gaps or an odd shape:

- Required columns `time_period`, `location`, `disease_cases` (`population`
  optional; driver columns may have any name).
- `time_period` in a standard, parseable format for its resolution.
- Periods consecutive and identical across locations (advisory).
- No NaN in driver columns beyond a leading lag warm-up. NaN in `disease_cases`
  is fine — a missing count is treated as masked, not zero.

## See also

- **[Make a dataset](2_MAKE_A_DATASET.md)** — learn the tool by editing one scenario.
- **[How it works](HOW_IT_WORKS.md)** — why the DAG, events and folds work this way.
- **[Add your own code](ADD_YOUR_OWN_CODE.md)** — add a generator, transform or emitter.
