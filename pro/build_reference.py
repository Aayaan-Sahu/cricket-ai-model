"""Build the batting pro reference set from pro clips.

    # point it at clips — they get added to the manifest and the set is rebuilt
    python pro/build_reference.py videos/pro-sachin-indoor.mp4 videos/pro-nets-outdoor.mp4

    # rebuild from whatever the manifest already lists
    python pro/build_reference.py

    # just tell me whether these clips are usable — writes nothing
    python pro/build_reference.py --screen videos/candidate.mp4

Three stages, each writing an artifact, so a failure in stage 3 never costs a
re-run of the models in stage 1:

  1. analyse   pro/raw/<clip_id>.json   whole analyze_batting payload, verbatim,
                                        cached on (model_version, file hash)
  2. flatten   pro/pro_shots.csv        one row per shot — the auditable middle
  3. aggregate pro/reference_batting.json  the sorted per-metric samples

Design notes and the transport contract: docs/pro-reference-batting.md.
"""

import argparse
import csv
import datetime as dt
import hashlib
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from pro.metrics import (
    METRICS,
    MAX_IMPLAUSIBLE_PER_SHOT,
    MIN_SHOTS_FOR_PERCENTILE,
    implausible,
    quantile,
    read_path,
)

PRO_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_DIR = os.path.dirname(PRO_DIR)
RAW_DIR = os.path.join(PRO_DIR, "raw")
MANIFEST_PATH = os.path.join(PRO_DIR, "manifest.json")
SHOTS_CSV_PATH = os.path.join(PRO_DIR, "pro_shots.csv")
REFERENCE_PATH = os.path.join(PRO_DIR, "reference_batting.json")

# Must match BATTING_MODEL_VERSION in api_batting.py, which is where the
# analyser declares its own version: a percentile compares two numbers produced
# by the same code, so a reference built by a different analyser version is a
# different quantity. _check_model_version enforces it.
MODEL_VERSION = "api-batting-v1"

# Below this many distinct players the set is provisional: it is a proof that
# the pipeline works, not a benchmark. The platform gates player-facing
# rendering on this flag plus its own MIN_PRO_PLAYERS constant.
MIN_PLAYERS_FOR_NON_PROVISIONAL = 8

# Only used so the analyser will run — it cancels out of every metric we keep.
# See pro/metrics.py.
DEFAULT_HEIGHT_CM = 175


def _check_model_version():
    """Fail loudly if the analyser's model version has drifted from ours.

    A silent mismatch is the one failure mode that produces confident,
    meaningless percentiles, so it is worth a regex over a sibling file. Read
    rather than imported because importing api_batting pulls in torch.
    """
    analyser = os.path.join(REPO_DIR, "api_batting.py")
    try:
        with open(analyser) as handle:
            source = handle.read()
    except OSError:
        return   # analyser not present — nothing to check
    match = re.search(r'BATTING_MODEL_VERSION\s*=\s*"([^"]+)"', source)
    if match and match.group(1) != MODEL_VERSION:
        raise SystemExit(
            f"model version mismatch: api_batting.py says {match.group(1)!r}, "
            f"pro/build_reference.py says {MODEL_VERSION!r}. Update this file and "
            f"rebuild the reference set — the old samples measure a different quantity."
        )


def file_digest(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_manifest():
    if not os.path.exists(MANIFEST_PATH):
        return {"discipline": "batting", "clips": []}
    with open(MANIFEST_PATH) as handle:
        return json.load(handle)


def save_manifest(manifest):
    with open(MANIFEST_PATH, "w") as handle:
        json.dump(manifest, handle, indent=2)
        handle.write("\n")


def clip_entry_for(manifest, video_path):
    """The manifest entry for a video path, creating a default one if absent.

    Pointing the script at a new file should just work; the placeholder metadata
    it writes (player code, height, shot type) is meant to be edited by hand
    afterwards, and the script says so.
    """
    rel = os.path.relpath(os.path.abspath(video_path), REPO_DIR)
    for clip in manifest["clips"]:
        if clip["video"] == rel:
            return clip, False

    clip_id = os.path.splitext(os.path.basename(rel))[0]
    entry = {
        "clip_id": clip_id,
        "player": clip_id,
        "video": rel,
        "height_cm": DEFAULT_HEIGHT_CM,
        "handedness": "RIGHT",
        "shot_type": "front_foot_drive",
        "source": "TODO: where this clip came from",
        "notes": "",
    }
    manifest["clips"].append(entry)
    return entry, True


def analyse_clip(clip, force=False):
    """Stage 1. Returns the cached-or-fresh raw record for one clip."""
    raw_path = os.path.join(RAW_DIR, f"{clip['clip_id']}.json")
    video_path = os.path.join(REPO_DIR, clip["video"])
    if not os.path.isfile(video_path):
        raise SystemExit(f"missing video for clip {clip['clip_id']!r}: {video_path}")

    digest = file_digest(video_path)
    if not force and os.path.exists(raw_path):
        with open(raw_path) as handle:
            cached = json.load(handle)
        if (
            cached.get("model_version") == MODEL_VERSION
            and cached.get("video_sha256") == digest
        ):
            print(f"[1/3] {clip['clip_id']}: cached")
            return cached

    print(f"[1/3] {clip['clip_id']}: analysing {clip['video']} ...")
    from api_batting import analyze_batting   # imported late: pulls in torch

    payload = analyze_batting(video_path, clip["height_cm"])
    record = {
        "clip_id": clip["clip_id"],
        "model_version": MODEL_VERSION,
        "video_sha256": digest,
        "built_at": dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat(),
        "manifest": dict(clip),
        "payload": payload,
    }
    os.makedirs(RAW_DIR, exist_ok=True)
    with open(raw_path, "w") as handle:
        json.dump(record, handle, indent=2)
        handle.write("\n")
    return record


def flatten(records):
    """Stage 2. One row per shot; every drop is counted and reported, never silent.

    There is no outlier rejection here — at this sample size a statistical
    outlier filter would be deleting most of the signal. What there *is* is a
    plausibility filter (pro.metrics.implausible), which is a different thing:
    it removes values the detector cannot have measured correctly, not values
    that look unusual. A shot that trips several of them is dropped whole.
    """
    rows = []
    drops = {key: 0 for key in METRICS}
    implausible_drops = {key: 0 for key in METRICS}
    rejected_shots = []
    uncalibrated = []

    for record in records:
        clip = record["manifest"]
        payload = record["payload"]
        calibrated = bool((payload.get("calibration") or {}).get("px_per_cm"))
        if not calibrated:
            uncalibrated.append(clip["clip_id"])

        for index, shot in enumerate(payload.get("shots") or []):
            row = {
                "clip_id": clip["clip_id"],
                "player": clip["player"],
                "shot_type": clip["shot_type"],
                "handedness": clip["handedness"],
                "shot_index": index,
            }
            bad = []
            for key, spec in METRICS.items():
                value = read_path(shot, spec["path"])
                # An uncalibrated clip cannot produce fraction-of-height values;
                # anything it reports for them would be a different quantity.
                if value is not None and spec["unit"] == "frac_height" and not calibrated:
                    value = None
                if implausible(key, value):
                    bad.append(key)
                    implausible_drops[key] += 1
                    value = None
                if value is None:
                    drops[key] += 1
                row[key] = None if value is None else round(value, 6)

            if len(bad) >= MAX_IMPLAUSIBLE_PER_SHOT:
                rejected_shots.append((clip["clip_id"], index, bad))
                continue
            rows.append(row)

    return rows, drops, implausible_drops, rejected_shots, uncalibrated


def write_shots_csv(rows):
    columns = ["clip_id", "player", "shot_type", "handedness", "shot_index", *METRICS]
    with open(SHOTS_CSV_PATH, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        for row in sorted(rows, key=lambda r: (r["clip_id"], r["shot_index"])):
            writer.writerow({column: "" if row[column] is None else row[column] for column in columns})


def aggregate(rows, manifest):
    """Stage 3. The reference file: sorted samples plus cached quantiles.

    The full sample vector is the point of the format — it is what lets the
    worker compute an exact empirical percentile, lets any quantile be
    re-derived without a rebuild, and lets a mixture model be fitted later
    without re-running a single video.
    """
    players = sorted({row["player"] for row in rows})
    clips = sorted({row["clip_id"] for row in rows})
    shot_types = sorted({row["shot_type"] for row in rows})
    handedness = sorted({row["handedness"] for row in rows})

    metrics = {}
    for key, spec in METRICS.items():
        samples = sorted(row[key] for row in rows if row[key] is not None)
        contributing_players = sorted({row["player"] for row in rows if row[key] is not None})
        n = len(samples)
        mean = sum(samples) / n if n else None
        sd = None
        if n >= 2:
            variance = sum((s - mean) ** 2 for s in samples) / n
            sd = variance ** 0.5
        metrics[key] = {
            "path": list(spec["path"]),
            "name": spec["name"],
            "short": spec["short"],
            "unit": spec["unit"],
            "direction": spec["direction"],
            "n_shots": n,
            "n_players": len(contributing_players),
            "usable": n >= MIN_SHOTS_FOR_PERCENTILE,
            "samples": samples,
            "quantiles": {
                label: None if not samples else round(quantile(samples, q), 6)
                for label, q in (("p10", .10), ("p25", .25), ("p50", .50), ("p75", .75), ("p90", .90))
            },
            "mean": None if mean is None else round(mean, 6),
            "sd": None if sd is None else round(sd, 6),
        }

    return {
        "reference_version": manifest.get("reference_version", "batting-pro-v0"),
        "model_version": MODEL_VERSION,
        "discipline": "batting",
        "population": {
            "shot_type": shot_types[0] if len(shot_types) == 1 else shot_types,
            "handedness": handedness,
            "players": len(players),
            "player_codes": players,
            "clips": clips,
            "shots": len(rows),
        },
        # Honest by construction: n=2 players is a proof that the plumbing
        # works, not a benchmark, and the payload says so all the way to the UI.
        "provisional": len(players) < MIN_PLAYERS_FOR_NON_PROVISIONAL,
        "metrics": metrics,
    }


def report(records, rows, implausible_drops, rejected_shots, uncalibrated, reference=None):
    print()
    print("clip                       shots  " + "  ".join(f"{k[:9]:>9}" for k in METRICS))
    for record in records:
        clip_id = record["clip_id"]
        clip_rows = [row for row in rows if row["clip_id"] == clip_id]
        cells = []
        for key in METRICS:
            got = sum(1 for row in clip_rows if row[key] is not None)
            cells.append(f"{got}/{len(clip_rows)}".rjust(9) if clip_rows else "-".rjust(9))
        print(f"{clip_id[:26]:26} {len(clip_rows):>5}  " + "  ".join(cells))

    for clip_id, index, bad in rejected_shots:
        print(f"  ! {clip_id} shot {index}: dropped — implausible {', '.join(bad)} "
              f"(mis-detected event, not a shot)")
    for key, count in implausible_drops.items():
        if count and not any(key in bad for _, _, bad in rejected_shots):
            print(f"  ! {key}: {count} value(s) outside the plausible range, dropped")
    for clip_id in uncalibrated:
        print(f"  ! {clip_id}: no px_per_cm — every fraction-of-height metric dropped")
    empty = [r["clip_id"] for r in records if not any(row["clip_id"] == r["clip_id"] for row in rows)]
    for clip_id in empty:
        rejected = next(r for r in records if r["clip_id"] == clip_id)["payload"].get(
            "swing_candidates_rejected", 0
        )
        print(f"  ! {clip_id}: no shots detected ({rejected} swing candidate(s) rejected by the gate)")

    if reference:
        print()
        for key, metric in reference["metrics"].items():
            if not metric["usable"]:
                print(f"  {key:18} n={metric['n_shots']} — below the {MIN_SHOTS_FOR_PERCENTILE}-shot floor, no percentile")
                continue
            q = metric["quantiles"]
            print(f"  {key:18} n={metric['n_shots']}  p25-p75 {q['p25']:.4f}-{q['p75']:.4f}  median {q['p50']:.4f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("videos", nargs="*", help="clips to add to the manifest and build from")
    parser.add_argument("--screen", action="store_true", help="analyse and report only; write no reference set")
    parser.add_argument("--force", action="store_true", help="re-analyse even when the cache is valid")
    args = parser.parse_args()

    _check_model_version()
    manifest = load_manifest()

    if args.videos:
        added = []
        for video in args.videos:
            entry, is_new = clip_entry_for(manifest, video)
            if is_new:
                added.append(entry)
        if added and not args.screen:
            save_manifest(manifest)
            print("added to pro/manifest.json (edit player / height_cm / source by hand):")
            for entry in added:
                print(f"  {entry['clip_id']}  <- {entry['video']}")
        selected = {os.path.relpath(os.path.abspath(v), REPO_DIR) for v in args.videos}
        clips = [clip for clip in manifest["clips"] if clip["video"] in selected]
    else:
        clips = manifest["clips"]

    if not clips:
        raise SystemExit("no clips: pass video paths, or add entries to pro/manifest.json")

    records = [analyse_clip(clip, force=args.force) for clip in clips]
    print(f"[2/3] flattening {len(records)} clip(s) ...")
    rows, drops, implausible_drops, rejected_shots, uncalibrated = flatten(records)

    if args.screen:
        report(records, rows, implausible_drops, rejected_shots, uncalibrated)
        print("\n(--screen: nothing written)")
        return

    write_shots_csv(rows)
    print(f"[3/3] aggregating {len(rows)} shot(s) ...")
    reference = aggregate(rows, manifest)
    with open(REFERENCE_PATH, "w") as handle:
        json.dump(reference, handle, indent=2)
        handle.write("\n")

    report(records, rows, implausible_drops, rejected_shots, uncalibrated, reference)
    print()
    print(f"wrote {os.path.relpath(SHOTS_CSV_PATH, REPO_DIR)}")
    print(f"wrote {os.path.relpath(REFERENCE_PATH, REPO_DIR)}  "
          f"({reference['population']['players']} player(s), {reference['population']['shots']} shot(s)"
          f"{', provisional' if reference['provisional'] else ''})")


if __name__ == "__main__":
    main()
