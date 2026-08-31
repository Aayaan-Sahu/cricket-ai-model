# Pro reference set — batting (design)

**Status:** stages 1-3 built and run — `pro/build_reference.py`, `pro/metrics.py`,
`pro/manifest.json`, and a first `pro/reference_batting.json` (2 players,
8 shots) exist. The transport half (§6) is still a proposal: the worker does not
yet emit `measurements[]`, and cricket-platform has not been touched.
Clip-sourcing requirements live in `pro/README.md`; §9 records what the first
build actually produced.
**Goal:** every batting report tells the player where they land against
professional batters — a band and a percentile — instead of only against their
own past sessions.

Scope of v0 is deliberately tiny: **two pro clips, one shot type, one pooled
population.** It is not a statistically defensible benchmark and the design says
so at every layer. It exists to prove the plumbing end to end so that swapping
n=2 for n=200, and swapping the empirical CDF for a Gaussian mixture, is a data
change and not a rewrite.

---

## 1. Why percentiles need a corpus we build ourselves

The platform already has the UI for this and has deliberately left it unused.
`components/measured-metric.tsx` types four reference kinds, and
`docs/reports-contract.md` (schema_version 3) says the `elite` kind is styled,
typed, and must stay unused until "the NextXI professional reference set" exists
— "same pipeline, same measurands, adequate n". That is exactly what this
document builds.

Buying this off the shelf is not possible. The published literature measures
different quantities on lab motion-capture rigs, and for stride length it
reports an explicit null between skilled and less-skilled batters (910 ± 30 mm
vs 890 ± 320 mm, P = 0.65). A percentile is only meaningful against a
distribution measured **by the same pipeline, on the same measurand**. So the
reference set is produced by running pro footage through `api_batting.py`
unmodified.

---

## 2. What we measure pros on: scale-free metrics only

Every candidate metric from `analyze_batting` falls into one of three classes:

| class | examples | usable for a pro reference? |
| --- | --- | --- |
| **scale-free** | `*_frac_height`, `*_norm`, `*_sec`, `*_deg` | **yes** |
| height-dependent | `stride_length_cm`, `depth_cm`, `head_stability_cm` | no |
| labels / frames | `*_label`, `frames.*`, `gate` | no |

This is the load-bearing decision, and it falls out of the calibration algebra.
In `api_batting.compute_px_per_cm`:

```
px_per_cm      = standing_extent_px / (height_cm × 0.88)
frac_of_height = (px / px_per_cm) / height_cm
               = px × 0.88 / standing_extent_px          # height_cm cancels
```

**`*_frac_height` is completely independent of the `height_cm` we pass in.** The
cm fields are not. Since we do not know any pro's true height — we would be
guessing off Wikipedia — the entire reference set is built on scale-free values,
and the guessed height never touches a number a player sees. We still pass a
plausible height per clip so the pipeline runs, but it cancels out.

Rendering back in centimetres is then trivially correct: the pro band arrives in
fraction-of-height units and the worker multiplies it by **the player's real
height** from `players.height_cm`. A 150 cm 14-year-old and a 185 cm pro are
compared on the same scale-free quantity, and the band the child sees is drawn
in their own centimetres.

### v0 metric list

Deliberately identical to `SESSION_BATTING_METRICS` in the platform's
`lib/session-consistency.ts`, so a metric's session range and its pro band are
computed from byte-identical scalars and can never disagree:

| key | payload path (per shot) | unit shown | direction |
| --- | --- | --- | --- |
| `front_foot_stride` | `front_foot_stride.stride_length_frac_height` | cm | none |
| `back_foot_depth` | `back_foot_depth.depth_frac_height` | cm | none |
| `head_stability` | `head.head_stability_frac_height` | cm | lower |
| `head_movement` | `head.max_head_movement_frac_height` | cm | lower |
| `swing_path` | `swing.swing_straightness_mean` | — (stance widths) | lower |
| `backlift_height` | `swing.backlift_height_norm` | — (stance widths) | higher |
| `trigger_duration` | `trigger.duration_sec` | s | none |
| `trigger_timing` | `trigger.gap_to_swing_sec` | s | none |

`direction` carries straight through to the payload and drives whether landing
outside the band reads as a fault. `front_foot_stride` stays `"none"` on purpose
— the evidence for stride length predicting skill is a published null, so a pro
percentile on it is a curiosity, not a target.

---

## 3. Corpus and manifest

Pro clips and their metadata live in the CRICKET repo. **Nothing about the pro
corpus ever reaches cricket-platform** — not the videos, not the per-clip
metrics, not the reference file. Only a per-report band and percentile do (§6).

```
pro/
  manifest.json          # hand-authored, committed
  raw/<clip_id>.json     # cached analyze_batting output, committed
  pro_shots.csv          # flattened per-shot rows, committed (auditable)
  reference_batting.json # the built reference set, committed
videos/                  # clips themselves stay here, gitignored
```

`pro/manifest.json`:

```jsonc
{
  "discipline": "batting",
  "clips": [
    {
      "clip_id": "srt-indoor-2",
      "player": "SRT",                    // short code, not a marketing claim
      "video": "videos/pro-srt-indoor-2.mp4",
      "height_cm": 165,                   // best guess; cancels out (§2)
      "handedness": "RIGHT",
      "shot_type": "front_foot_drive",    // the one v0 population
      "source": "youtube Nw9-GT8phVQ 'Sachin Tendulkar Batting Practice In Nets (HD)' …",
      "notes": "indoor nets, source seconds 70.80-76.50; static camera, square-on"
    },
    { "clip_id": "rs-nets-1", "player": "RS", "video": "videos/pro-rs-nets-1.mp4",
      "height_cm": 173, "handedness": "RIGHT", "shot_type": "front_foot_drive",
      "source": "youtube lVVV2AePiIU 'Rohit Sharma heads to Shivaji Park nets …' (Sports Today)",
      "notes": "open nets, source seconds 0.20-3.80; static camera, square-on" }
  ]
}
```

`shot_type` and `handedness` are recorded now even though v0 pools everything.
They are the fields a mixture model later conditions on; capturing them at
ingest costs nothing and re-labelling footage later costs a lot.

**Rights.** These are broadcast clips. They are inputs to a derived statistic
that ships as eight numbers per metric — no frames, no footage, no per-player
attribution leaves the pipeline. `player` codes exist so we can drop one clip's
contribution if a source is ever challenged; the published band is pooled and
anonymous.

---

## 4. Collection pipeline

One script, `pro/build_reference.py`, three stages, each writing a committed
artifact so a failure at stage 3 never costs a GPU re-run of stage 1.

### Stage 1 — analyse (cached)

For each manifest clip, if `pro/raw/<clip_id>.json` is absent or its
`model_version` differs from the current one, call
`analyze_batting(video, height_cm)` and write the **whole payload verbatim**,
wrapped with provenance:

```jsonc
{
  "clip_id": "sachin-one",
  "model_version": "api-batting-v1",
  "built_at": "2026-08-17T00:00:00Z",
  "manifest": { /* the clip entry, copied */ },
  "payload": { /* exactly what analyze_batting returned */ }
}
```

Verbatim matters. When we add a metric to the reference set six weeks from now,
we rebuild from `raw/` in a second instead of re-running the models — and we can
diff two model versions on identical footage.

### Stage 2 — flatten

Walk `payload.shots[]` and emit one CSV row per **shot**, not per clip:

```
clip_id,player,shot_type,handedness,shot_index,front_foot_stride,back_foot_depth,head_stability,head_movement,swing_path,backlift_height,trigger_duration,trigger_timing
sachin-one,SRT,front_foot_drive,RIGHT,0,0.5312,0.0871,0.0104,0.0233,0.081,1.42,0.30,0.20
```

The shot is the sampling unit: two clips with four shots each give n=8 samples
from n=2 players. Both numbers travel with the reference set and both get shown,
because "8 shots" without "2 players" is a lie by omission — shots within one
clip are heavily correlated.

Drop rules, applied here and logged to stdout with counts:

- a shot whose value for a metric is `null` contributes nothing to that metric
  (it still contributes to the others);
- a shot whose clip has `calibration.px_per_cm == null` is dropped entirely from
  the `*_frac_height` metrics — uncalibrated clips cannot produce them;
- **no outlier rejection.** At this sample size a statistical outlier filter
  would be deleting most of the signal. The CSV is committed instead, so an
  obviously broken shot can be spotted by eye;
- but there *is* a **plausibility filter** (`pro/metrics.py:implausible`), which
  is a different thing: it drops values the detector cannot have measured
  correctly, not values that merely look unusual. It earned its place — the
  first screening pass produced a "shot" with a 0.5%-of-stature stride (≈1 cm)
  and a one-frame trigger, which is the segmenter latching onto noise, not a
  batter. A shot tripping two or more bounds is dropped whole. The bounds are
  deliberately wide: one that starts excluding real batting would quietly
  reshape the reference distribution into whatever we expected to see.

### Stage 3 — aggregate

`pro/reference_batting.json`:

```jsonc
{
  "reference_version": "batting-pro-2026-08-a",
  "model_version": "api-batting-v1",     // hard pin, see §7
  "discipline": "batting",
  "population": {
    "shot_type": "front_foot_drive",
    "handedness": ["RIGHT"],
    "players": 2,
    "clips": ["sachin-one", "virat"],
    "shots": 8
  },
  "provisional": true,                    // true while players < 8
  "metrics": {
    "front_foot_stride": {
      "path": ["front_foot_stride", "stride_length_frac_height"],
      "unit": "frac_height",
      "n_shots": 8,
      "n_players": 2,
      "samples": [0.48, 0.51, 0.53, 0.55, 0.56, 0.58, 0.60, 0.63],
      "quantiles": { "p10": 0.49, "p25": 0.52, "p50": 0.555, "p75": 0.585, "p90": 0.615 },
      "mean": 0.555,
      "sd": 0.047
    }
  }
}
```

`samples` — the full sorted vector — is the point of the format. Quantiles are
cached conveniences; the samples are what let us compute an exact empirical
percentile at report time, re-derive any quantile without a rebuild, and fit a
mixture model later without re-running anything.

Determinism: sorting, fixed rounding (6 dp), and the stage-1 cache mean a
rebuild on unchanged inputs produces a byte-identical file. The diff on
`reference_batting.json` is then a real review artifact.

---

## 5. Percentile at report time

New module `pro_reference.py` in CRICKET, loaded once at worker start and
consulted by `analyze_batting` (or a thin wrapper around it in `server.py`).

**Point estimate.** A player's video has multiple shots. Their value for a
metric is the **median across their shots**, matching how the platform's
`lib/metric-trends.ts` reduces a session to a point. One bad shot must not move
the percentile.

**Percentile.** Fraction of pro shots the player's value exceeds, ties counted
half — `scipy.stats.percentileofscore(samples, x, kind="mean")`, implemented
directly to avoid the dependency:

```
below = count(s < x); equal = count(s == x)
percentile = 100 × (below + 0.5 × equal) / n_shots
```

Reported to the nearest integer, clamped to [1, 99] — with n=8 the empirical CDF
cannot honestly resolve "0th" or "100th", and those read as absolutes.

**Direction is not baked in.** The percentile is always "fraction of pro shots
below your value". For `head_stability` (lower is better) an 85th percentile is
*bad*, and the payload carries `direction: "lower"` so the UI phrases it rather
than the number being read backwards. The worker also authors the `note` string,
which is where the plain-English read lives.

**Band.** `[p25, p75]` — the middle half of pro shots — carried in the payload
already converted into the player's display unit (§6). p10/p90 ride along in the
reference file for later use but are not sent in v0.

**Gates.** No percentile is emitted when any of these hold; the metric simply
falls back to its `session` reference, or `kind: "none"` for a first-time player:

- the reference file's `model_version` ≠ the running analyser's (§7);
- fewer than 4 pro shots for that metric;
- the player's video produced no non-null value for that metric;
- `calibration.px_per_cm` is null for the player's video and the metric is
  `*_frac_height`.

---

## 6. Transport to cricket-platform

**The reference set does not ship to the platform.** The worker resolves the
comparison per video and sends the resolved numbers inside the existing report
payload. The platform stores and renders; it never learns what a pro is.

That is the right split for three reasons: the band is only valid paired with
the exact `model_version` that produced both it and the player's value, and that
pairing is trivially enforced inside one process and fiddly across a service
boundary; the platform would otherwise need a sync path, a table, and a
migration for a file that changes when a Python function changes; and the pro
corpus stays entirely inside the analysis repo, which is where the rights
question lives.

Concretely: this moves `api_batting.analyze_batting` from **schema_version 2 to
3** — it must now emit the `measurements[]` array the contract already
specifies (and the platform's `components/measured-report.tsx` already parses)
but that `api_batting.py` does not yet produce. That producer is a prerequisite
for this work, not a side effect of it.

A pro-backed measurement, in the player's own units:

```jsonc
{
  "key": "head_stability",
  "name": "Head stability",
  "short": "Head",
  "value": 1.8,
  "unit": "cm",
  "decimals": 1,
  "direction": "lower",
  "reference": {
    "kind": "elite",
    "label": "NextXI pro reference · 2 players, 8 shots",
    "band": [1.2, 2.4],
    "source": "reference_version batting-pro-2026-08-a; api-batting-v1",
    "sample": { "players": 2, "shots": 8, "provisional": true }
  },
  "percentile": {
    "value": 62,
    "of": "elite",
    "sample": { "players": 2, "shots": 8 },
    "provisional": true
  },
  "note": "Your head moves a little more than most of the pro deliveries we measured."
}
```

`value` and `band` are both cm here because the worker multiplied the
fraction-of-height numbers by **this player's** `height_cm`. For `swing_path`,
`backlift_height`, and the `*_sec` metrics no conversion happens and the units
are the raw ones.

### Contract changes needed in cricket-platform

Additive, so stored reports keep rendering:

1. **`docs/reports-contract.md`** — document `percentile` as an optional field
   on a measurement, and `reference.sample` as an optional field on an `elite`
   reference. Keep `schema_version: 3`; nothing existing changes shape.
2. **`components/measured-report.tsx`** — parse both (both fully optional; a
   malformed one is dropped, not fatal, matching how `parseMetric` already
   behaves).
3. **`components/measured-metric.tsx`** — `MeasuredMetric` gains
   `percentile?: { value: number; sample: { players: number; shots: number } }`;
   `MetricReference`'s `elite` variant gains the optional `sample`. Render the
   percentile as a short line beside the existing `Elite · ` reference row —
   phrased through `direction`, so "steadier than 62% of pro deliveries" rather
   than a bare number. The gold band and the "falling short of elite is headroom,
   never a fault" rule in `isOffReference` already do the right thing and need
   no change.
4. **The n gate lives on the platform.** Add `MIN_PRO_PLAYERS` next to
   `MIN_VIDEOS_FOR_SESSION_STATS`. Below it, drop the percentile and render the
   metric's session reference instead. One constant, in the repo that owns
   player-facing honesty, is how we ship an n=2 proof to ourselves without ever
   showing "you're in the 62nd percentile of pros" to a real 14-year-old on the
   strength of eight shots by two batters.

---

## 7. Invalidation — the rule that keeps this honest

A percentile is a comparison between two numbers produced by the same code. The
moment `api_batting.py` changes how it measures stride, every pro sample in the
reference file becomes a different quantity than the player's value.

So: `reference_batting.json` pins `model_version`, the worker refuses to use a
file whose pin does not match the running analyser (logs loudly, emits no
percentiles, reports still deliver), and **changing any measurement code means
bumping `BATTING_MODEL_VERSION` in `server.py` and rebuilding the reference from
`pro/raw/`** — a stage-1 cache miss on model change makes that a one-command
re-run.

---

## 8. Path to the mixture model

Nothing above needs replacing to get there:

- the manifest already carries `shot_type` and `handedness`, so segmenting the
  corpus by play style is a `groupby`, not a re-labelling exercise;
- `metrics[key].samples` retains the full per-shot vector, which is what a GMM
  needs to be fit on;
- the only function that changes is the percentile computation — from an
  empirical CDF over one pooled sample to a component-conditional CDF, choosing
  the component by responsibility on the player's own shots;
- the payload shape is unchanged: `percentile.of` becomes a style name
  ("front-foot driver, high backlift") instead of `"elite"`, and the label says
  which population the player was matched to.

The honest constraint is upstream of the model: a mixture over eight shots from
two players will find nothing. The next unit of work after this ships is
**clips, not statistics** — enough pro footage per shot type that `n_players`
clears the gate. The plumbing is what this design delivers; the sample size is
what makes it mean something.


---

## 9. What the first build actually produced

Run: `python pro/build_reference.py` over `pro/manifest.json`.

```
front_foot_stride  n=8  p25-p75 0.1029-0.1856  median 0.1472
back_foot_depth    n=8  p25-p75 0.0817-0.2286  median 0.1638
head_stability     n=8  p25-p75 0.0642-0.1326  median 0.1173
head_movement      n=7  p25-p75 0.3145-0.4459  median 0.3824
swing_path         n=1  — below the 4-shot floor, no percentile
backlift_height    n=3  — below the 4-shot floor, no percentile
trigger_duration   n=8  p25-p75 0.2667-0.7000  median 0.3633
trigger_timing     n=8  p25-p75 0.0667-0.4450  median 0.0667
```

2 players, 8 shots, 6 of 8 metrics clearing the 4-shot floor. Four things in
that output are worth carrying forward rather than celebrating:

**The bat is the bottleneck, not the pose.** `swing_path` has one usable value
out of eight. On every pro clip screened, the `bat-tip` class never fired
directly — every bat point came from `fallback_from_bat_polygon`, which yields
three near-collinear points and a straightness of ~6e-05, i.e. a number that
looks like a perfect swing and is actually an absence of measurement. The
plausibility floor catches it. `backlift_height` (n=3) fails for the same
reason. **Both metrics need a better bat detector before they can carry a
percentile**, and no amount of extra footage fixes that.

**The bands are wide because the sample is tiny and mixed.** Stride spans
0.054 to 0.269 of stature across eight shots — the low end is a defensive push,
the high end a full drive. Pooling shot types was the v0 simplification, and
this is what it costs. Segmenting by `shot_type` is the first thing more clips
buy us.

**`head_stability` reads high** (p25-p75 of 6-13% of stature, ≈11-22 cm for a
168 cm player). Plausible for a batter genuinely moving into a drive in nets,
but it is the metric most exposed to residual camera motion, and it deserves a
look against a tripod-shot control clip before anyone sees a percentile from it.

**The two time metrics are the most fragile.** `trigger_duration` and
`trigger_timing` are wall-clock, so any slow-motion source silently inflates
them, and unlike the scale-free metrics there is no algebra that cancels it.

Screening yield was roughly one clip in four: 25 candidate segments cut from
three source videos, 8 surviving. The dominant failure was the swing gate
rejecting `hands_already_in_front` on cameras that were not square to the
pitch — see `pro/README.md` for the full requirement list, which is now
evidence-backed rather than inferred.
