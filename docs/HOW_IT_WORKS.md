# How it works

Why the tool works the way it does. Understanding-oriented: not a field lookup
(that's [All fields and commands](ALL_FIELDS_AND_COMMANDS.md)) and not a walkthrough
(that is [Make a dataset](2_MAKE_A_DATASET.md)).

Four ideas, in the order they bite.

## 1. One list, and what depends on what

A scenario declares one `series:` list. Climate and disease are not different
kinds of thing — each is a named series, and a series becomes a disease signal
only by carrying a `counts:` block.

The point is that **any series can be built from any other**. Rain fills a soil
moisture store, heat drains it, the disease responds to the store:

```yaml
series:
  - name: rainfall
    generate: seasonal_spike
  - name: soil_moisture              # no generator: its parents give it shape
    depends_on:
      - { series: rainfall, lag: 1, weight: 1.0, standardize: true }
      - { series: temperature, lag: 1, weight: -0.4, standardize: true }
  - name: disease_cases
    counts: {}
    depends_on:
      - { series: soil_moisture, lag: 2, standardize: true }
```

`soil_moisture` is a real column in the output. The chain you planted is
visible in the data, not buried inside a weight — so a model's claim about it
can be checked.

### Why cycles are rejected

The list is a directed graph, and the engine generates in dependency order:
parents before children. That requires no loops. A chain of any length is fine
in one direction — `wind → temp → rainfall` — but adding `wind ← rainfall`
closes a three-series loop, and the run stops before generating anything:

```
series dependencies must not form a cycle: rain -> wind -> temp -> rain.
Give the relationship one direction, or use a shared event if these series
should move together in the same period.
```

The check walks the whole graph, so a loop of **any** length is caught — not
just a direct `A ↔ B` pair. That matters because the three-series case is easy
to build by accident and impossible to spot by eye in a long scenario.

A loop is rejected even with lags. Resolving `rain[t] ← temp[t-1]` *and*
`temp[t] ← rain[t-1]` would need the engine rebuilt as a per-timestep loop, and
the case people actually want — two series moving together — is an event, not
mutual causation. Which brings us to:

## 2. Events are not generators

A generator makes **one** series and cannot see the others. So
`seasonal_spike` on rainfall can never make temperature move in the same month,
however the parameters are tuned.

An event can. It fires in specific periods and strikes every series that opts
in — in the *same* period, in whichever direction each one needs:

```yaml
events:
  storm: { at: [5] }

series:
  - name: rainfall
    generate: flat
    params: { level: 10.0, noise: 0.0 }
    events: { storm: { multiplier: 2.5 } }   # proportional, up
  - name: temperature
    generate: flat
    params: { level: 20.0, noise: 0.0 }
    events: { storm: { add: -6.0 } }         # absolute, down
```

Period 5: rainfall goes 10 → 25 while temperature goes 20 → 14. One cause, two
series, same month, opposite directions.

### When to use which

|  | generator | event |
|---|---|---|
| Timing | every year, same point in the cycle | specific periods (`at`) or randomly (`rate`) |
| Shape | a curve spread over periods | applies to the periods it fires on |
| Reach | **one** series | **several** series at once |
| Scales with resolution | yes | no — indices are raw periods |

They compose, and a realistic scenario uses both: rainfall has a yearly wet
season *and* occasional storms; temperature has no wet season but shares the
storms.

Two notes on the effects. `multiplier` is proportional, so it grows with the
series' own level and can never move a series sitting at zero, nor push a
positive series negative. `add` shifts by a fixed amount regardless of level —
that is the one to use when the effect is absolute, like a storm dropping the
temperature by six degrees.

Events are **regional**: drawn once and shared by every location, so a storm
hits the whole region in the same periods. That is what makes two provinces
move together, and the correlation has a name you can point at rather than an
anonymous mixing weight.

## 3. How a disease signal becomes case counts

A `counts:` block runs a population-relative incidence model, not a weighted
sum. In order:

1. Start from the series' own generator, or flat 0 when it has only parents.
2. For each `depends_on` entry: delay the parent by `lag` (causally — the
   warm-up becomes NaN, and values never wrap round from the end), apply any
   `transforms`, standardize to a z-score if `standardize: true`, multiply by
   `weight`, add.
3. Apply any `events` this series reacts to, before anything downstream reads it.
4. If `autoregressive`, add an AR(1) process: `x[t] = phi·x[t-1] + noise`.
   Unlike a random walk it stays bounded, and `phi` is itself a ground truth a
   model can be scored on recovering.
5. Squash through a sigmoid shifted so a typical period lands near
   `median_rate`, then scale: `sigmoid × population × max_rate`.
6. Draw whole counts from that rate (Poisson, or overdispersed negative
   binomial), capped at `population`.
7. Blank every period with no valid input — the lag warm-up, plus rows where a
   parent was itself missing — then apply `missing_rate` last.

**`weight` is per unit of the parent unless you standardize.** By default
`weight: 0.01` on rainfall means 0.01 on the logit scale per mm, the same
whether the series holds one storm or twenty. `standardize: true` turns the
parent into a z-score first, so `weight: 2.0` means the same for millimetres
and degrees. Its price is that the scale is the whole series' spread: more or
bigger events widen it, and each one then counts for less. With raw parents,
`median_rate` is the rate where every parent is 0, so a parent that sits far
from 0 (temperature around 25) moves the typical rate. Standardize it, or
lower `median_rate` to match.

**`max_rate` caps the rate, not each draw.** With `max_rate: 0.02` over a
population of 1000 the expected count is 20 — but Poisson draws scatter around
20, and in 4000 periods the largest was **39**. Only `population` is a hard cap
on a drawn value. Worth stating plainly if you describe the model in writing.

**There is no built-in seasonal term.** A disease is seasonal because its
drivers are. That way the seasonal amplitude a model recovers is the one the
scenario planted, rather than that plus an invisible constant.

## 4. Why folds need a report

Splitting data in two is easy. The hard question is whether each half still
contains what you are testing for.

A fold whose test half holds **no outbreak** will score well on outbreak
recovery — there was nothing to recover. The number looks like success. So
every run with a `split:` writes a report counting each planted feature on both
sides of every fold:

| fold | seasonal_spike train | seasonal_spike test | storm train | storm test |
|---|---|---|---|---|
| 0 | 4 | 2 | 0 | 1 |
| 1 | 6 | 4 | 1 | 1 |
| 2 | 10 | 4 | 2 | 1 |

One row per fold, so a `0` in a **test** column is visible at a glance — that
fold cannot measure the feature, whatever a model scores on it. The train
column grows because an expanding split hands each fold the previous fold's
test periods.

A second table below names the exact periods, so a feature can be lined up
against the data, and says which locations drew it: a generator runs per
location, so one yearly peak across two provinces is two features — while an
event is regional, drawn once.

and warns where a fold cannot measure something:

```
fold 0: no 'storm' in the test half of 'rainfall' (1 in train); this fold
cannot measure how well a model recovers it.
```

**The counts are exact, not detected.** Each generator reports the periods it
placed a feature at, so two overlapping outbreak shocks are still counted as
two — which no threshold detector could recover from the output. That is also
why a period can appear twice in the list: it is two features, not a typo.

**Guaranteeing a fold tests something.** Working out which periods fall in
which fold by hand is error-prone, and the answer changes whenever `k` or
`n_total` does. `per_fold: 1` on an event places one in every fold's test half,
derived from the split itself:

```yaml
split: { kind: time, k: 5 }
events:
  storm: { per_fold: 1 }
```

With 120 monthly periods and `k: 5` that resolves to periods 30, 50, 70, 90 and
110. Change `k` to 3 and it becomes 45, 75 and 105 — no edit needed.

A list gives a count per fold, for coverage that is uneven **on purpose**:
`per_fold: [1, 1, 2, 1, 1]` hands fold 2 two storms, and `0` leaves a fold
empty so you can see what a model does without the signal. That differs from a
*random* count, which would make the folds incomparable — if fold 2 scores
worse you could not tell the model from the data it was given.

**Event strength can vary too.** A fixed `multiplier: 2.5` means every storm
scales by exactly 2.5, so a model can match the data by memorising the
constant. `{min: 2.0, max: 4.0}` draws per firing, which asks whether the
model recovered how hard each event was — not just when it happened. It stays
opt-in: a declared number has to mean that number, or the ground truth is a
distribution you never wrote.

### Expanding, not shuffled

The default time split trains each fold only on the periods *before* its test
block. Shuffling periods, or the `blocked` alternative, lets a fold train on
data from after what it predicts — which inflates a forecaster's score for a
reason that has nothing to do with the model. `blocked` exists because it is
the textbook k-fold and reviewers ask for it; the run warns when you choose it.

## See also

- **[All fields and commands](ALL_FIELDS_AND_COMMANDS.md)** — the exact fields these ideas map to.
- **[Make a dataset](2_MAKE_A_DATASET.md)** — see the lag and the warm-up live.
- **[Add your own code](ADD_YOUR_OWN_CODE.md)** — add a generator, transform or emitter.
