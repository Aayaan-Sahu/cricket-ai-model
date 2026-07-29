"""End-to-end smoke test with the real weights on a synthetic clip.

Generates a short video containing no cricketer, runs both analyzers through
the run_one CLI (the exact path the worker uses), and asserts the pipeline
degrades honestly: valid JSON, coverage present, scored=false, no shots and
an empty delivery. This exercises model loading, the extraction loops, the
coverage gate, and JSON serialization — everything except real detections.

    .venv/bin/python scripts/smoke_synthetic.py
"""

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

REPO = Path(__file__).resolve().parent.parent


def make_synthetic_clip(path, frames=45, size=(640, 480), fps=30.0):
    writer = cv2.VideoWriter(
        str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size
    )
    rng = np.random.default_rng(7)
    for i in range(frames):
        frame = np.full((size[1], size[0], 3), 40, dtype=np.uint8)
        # A moving bright block plus noise — motion, but nothing human.
        x = 40 + i * 8
        cv2.rectangle(frame, (x, 200), (x + 60, 300), (200, 200, 200), -1)
        noise = rng.integers(0, 25, frame.shape, dtype=np.uint8)
        frame = cv2.add(frame, noise)
        writer.write(frame)
    writer.release()


def run_one(video, category):
    result = subprocess.run(
        [
            sys.executable,
            "-m",
            "cricket_analysis.run_one",
            "--video",
            str(video),
            "--category",
            category,
            "--height-cm",
            "175",
            "--handedness",
            "right",
        ],
        cwd=REPO,
        capture_output=True,
        text=True,
        timeout=600,
    )
    if result.returncode != 0:
        print(result.stderr)
        raise SystemExit(f"{category}: run_one exited {result.returncode}")
    return json.loads(result.stdout)


def main():
    with tempfile.TemporaryDirectory() as tmp:
        clip = Path(tmp) / "synthetic.mp4"
        make_synthetic_clip(clip)

        batting = run_one(clip, "batting")
        assert batting["video"]["fps"] == 30.0, batting["video"]
        assert batting["coverage"]["scored"] is False, batting["coverage"]
        assert batting["shots"] == [], "no human in frame must mean no shots"
        assert "calibration" not in batting, "no pose means no calibration"
        print("batting smoke OK:", json.dumps(batting["coverage"]))

        bowling = run_one(clip, "pace")
        assert bowling["coverage"]["scored"] is False, bowling["coverage"]
        assert bowling["delivery"] == {}, "no human in frame must mean empty delivery"
        print("bowling smoke OK:", json.dumps(bowling["coverage"]))

    print("smoke passed")


if __name__ == "__main__":
    main()
