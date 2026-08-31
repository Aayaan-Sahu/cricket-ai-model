# Pro reference set — batting

Percentiles for the AI report: where a player's technique lands against
professional batters. Design and the transport contract to cricket-platform:
`docs/pro-reference-batting.md`.

## Use

```bash
# point it at clips — they are added to manifest.json and the set is rebuilt
python pro/build_reference.py videos/pro-nets-a.mp4 videos/pro-nets-outdoor.mp4

# rebuild from whatever manifest.json already lists
python pro/build_reference.py

# is this clip usable? analyse and report, write nothing
python pro/build_reference.py --screen videos/candidate.mp4
```

Stage 1 caches `analyze_batting`'s whole payload to `pro/raw/<clip_id>.json`,
keyed on the analyser's model version and the video's SHA-256, so a rebuild
after a metric change costs seconds instead of a GPU pass. `--force`
re-analyses anyway.

Artifacts, all committed:

| file | what |
| --- | --- |
| `manifest.json` | the corpus: clip id, player code, height, handedness, shot type, source |
| `raw/<clip_id>.json` | verbatim `analyze_batting` payload + provenance |
| `pro_shots.csv` | one row per shot — the auditable middle layer |
| `reference_batting.json` | the reference set: sorted per-metric samples + quantiles |

New clips land in the manifest with placeholder metadata (`player`, `height_cm`,
`source`). **Edit them by hand** — the script says so when it adds one. The
height is only there so the analyser will run; it cancels out of every metric
the reference set keeps (see `pro/metrics.py`).

## What makes a clip usable

Every requirement below is forced by something in `api_batting.py`, and each was
confirmed by clips that failed on it during screening. Roughly one candidate in
four survives.

1. **The camera must be square to the pitch — properly side-on, not
   side-*ish*.** This is the requirement that kills the most footage, and it is
   not obvious by eye. `swing_gate_for_event` measures the hand midpoint minus
   the hip midpoint along the image x-axis in units of body scale, and demands
   the hands *start* behind the body (`< 0.40`), *finish* in front (`> 0.40`)
   and *travel* forward (`> 0.35`). Point the camera even 20-30° off the pitch
   normal and the hands project in front of the hips at setup, so a real drive
   is rejected as `hands_already_in_front`. Four clips that look perfectly
   side-on in a thumbnail died exactly this way, with `start_rel_norm` of 0.45
   to 0.56 against a 0.40 ceiling.
2. **Whole body in frame — head and both ankles, throughout.**
   `compute_px_per_cm` derives the scale from the 95th-percentile head-to-ankle
   pixel extent. No ankles, no calibration, and every `*_frac_height` metric —
   which is most of the reference set — is dropped.
3. **The batter must be the largest person in frame.** `extract_frame_data`
   takes `argmax` over detected person-box areas. A fielder, umpire or
   walking-past coach nearer the camera silently becomes "the batter".
4. **Static camera. No pan, no zoom.** Every displacement is measured in image
   pixels with no camera-motion compensation, so a pan adds itself directly to
   head movement and stride. This rules out essentially all broadcast slow-motion
   replays, which track the batter.
5. **Right-handed batter.** `FRONT_FOOT_KEY = "left_ankle"`,
   `BACK_FOOT_KEY = "right_ankle"` and `FRONT_KNEE_KEY = "left_knee"` are
   hardcoded. A left-hander's stride is measured on the back foot.
6. **One continuous take.** A cut is a discontinuity the Kalman trackers cannot
   see coming and a spurious spike in `movement_energy`. Find real cut points
   with ffmpeg rather than trusting the eye:
   `ffmpeg -i in.mp4 -vf "select='gt(scene,0.25)',metadata=print:file=-" -an -f null -`
7. **A real shot with forward bat travel** — a drive, a pull, a cut. The swing
   gate exists to reject bat taps and waggles, and it will reject a leave or a
   dead defensive push too.
8. **About a second of lead-in and follow-out.** `find_swing_bounds` wants
   0.15 s of quiet before the peak and 0.25 s after, and `find_trigger_bounds`
   searches backwards from the swing start. A 1.4 s clip trimmed tight to the
   shot yielded zero shots; 3-6 s clips worked.
9. **Real-time footage, not slow motion.** `trigger.duration_sec` and
   `trigger.gap_to_swing_sec` are wall-clock seconds, so slow motion inflates
   both. The `*_frac_height` and `*_norm` metrics are unaffected — if the only
   available footage is slowed down, those still hold and the two time metrics
   should be dropped for that clip.
10. **The bat must be visible and unoccluded** — and this is the weakest link in
    the whole pipeline. `movement_energy` is dominated by bat-tip speed, and
    `swing_straightness_mean` needs at least three bat-tip points between the
    top of the backlift and contact. On every pro clip screened so far the
    `bat-tip` class never fired directly: all points came from
    `fallback_from_bat_polygon`, which is why `swing_path` is the metric most
    often missing. Net mesh in front of the batter makes it worse.
11. **Resolution enough for the bat detector.** It runs at `imgsz=960`; the
    batter should fill a good share of the frame height. 360p sources detect
    poses fine and bats badly.

`--screen` reports coverage per clip per metric, and drops nothing silently.
