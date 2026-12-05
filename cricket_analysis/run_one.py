"""Analyze one video and print the report payload as JSON.

This is both the local CLI and the worker's subprocess entry point (the worker
runs each analysis in a child process so a hang or crash can't take down the
claim loop, and a hard timeout can kill it cleanly).

    python -m cricket_analysis.run_one --video clip.mp4 --category batting \
        --height-cm 175 --handedness right

stdout (or the --output file): the payload JSON, exactly what goes into the
report PUT's `payload`.
stderr + exit 1: a JSON object {"error": "..."} safe to store on the report.
"""

import argparse
import json
import math
import sys
import traceback

# Platform video categories (lowercase DB values). Everything that isn't
# batting is a bowling discipline.
BOWLING_CATEGORIES = {"pace", "off_spin", "leg_spin"}


def jsonable(value):
    """Recursively convert numpy scalars to Python and non-finite numbers to
    None, so the payload always serializes as strict JSON."""
    if isinstance(value, dict):
        return {key: jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    if isinstance(value, bool):
        return value
    if hasattr(value, "item"):  # numpy scalar
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


DEFAULT_HEIGHT_CM = 175


def attach_pro_reference(payload, height_cm):
    """Best-effort: attach pro-comparison rows under payload["pro_reference"],
    kept separate from `measurements[]` (see pro_reference.py). Never fails
    the analysis — a missing reference set just means no comparison ships."""
    try:
        import pro_reference

        rows = pro_reference.build_measurements(payload, height_cm or DEFAULT_HEIGHT_CM)
        if rows:
            payload["pro_reference"] = rows
    except Exception:
        traceback.print_exc(file=sys.stderr)


def main():
    parser = argparse.ArgumentParser(description="Analyze one cricket technique video.")
    parser.add_argument("--video", required=True, help="Path to the video file")
    parser.add_argument(
        "--category",
        required=True,
        choices=sorted(BOWLING_CATEGORIES | {"batting"}),
        help="Video discipline (platform video_category value)",
    )
    parser.add_argument("--height-cm", type=float, default=None, help="Player height in cm")
    parser.add_argument(
        "--handedness",
        choices=["right", "left"],
        default="right",
        help="Batting or bowling hand for this video",
    )
    parser.add_argument(
        "--output",
        default=None,
        help="Write the payload JSON to this file instead of stdout. The "
        "worker uses this: the ML stack prints its own notices to stdout "
        "(e.g. ultralytics' first-run settings message), which would "
        "otherwise be mixed into the payload.",
    )
    args = parser.parse_args()

    # Import after argparse so `--help` works without the ML stack installed.
    from cricket_analysis import analyze_batting, analyze_bowling

    try:
        if args.category == "batting":
            payload = analyze_batting(
                args.video, height_cm=args.height_cm, handedness=args.handedness
            )
            attach_pro_reference(payload, args.height_cm)
        else:
            payload = analyze_bowling(
                args.video, height_cm=args.height_cm, handedness=args.handedness
            )
    except Exception:
        # Full traceback to stderr for the worker log; a player-safe error
        # message as the JSON payload.
        traceback.print_exc(file=sys.stderr)
        print(
            json.dumps({"error": "The analysis could not process this video."}),
            file=sys.stderr,
        )
        return 1

    if args.output:
        with open(args.output, "w") as handle:
            json.dump(jsonable(payload), handle, allow_nan=False)
    else:
        json.dump(jsonable(payload), sys.stdout, allow_nan=False)
    return 0


if __name__ == "__main__":
    sys.exit(main())
