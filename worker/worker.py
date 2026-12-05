"""NextXI report worker: claim -> download -> analyze -> deliver.

Pull-based: the worker polls the platform's claim endpoint and PUTs results
back to the report ingress. It holds exactly one credential (the shared
REPORTS_INGEST_SECRET bearer token) and never touches Supabase or the
database directly. Retries are the platform's job — a claim that never
reaches a terminal state goes stale and is handed out again, and the third
failed attempt is dead-lettered server-side.

Each analysis runs in a child process (python -m cricket_analysis.run_one) so
a crash or hang can't take down the loop and the timeout can kill it cleanly.

Environment:
    PLATFORM_URL            e.g. https://app.example.com   (required)
    REPORTS_INGEST_SECRET   shared bearer token            (required)
    POLL_INTERVAL_SEC       idle sleep between claim polls (default 15)
    ANALYSIS_TIMEOUT_SEC    hard per-video analysis limit  (default 600)

Run:  python worker/worker.py   (from the repo root, or the Docker image)
"""

import json
import logging
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from urllib.parse import urlsplit

import requests

REPO_ROOT = Path(__file__).resolve().parent.parent

# Stripped: values pasted into a secrets UI often carry a trailing space or
# newline, which otherwise surfaces as an unparseable URL or a silent 401.
PLATFORM_URL = os.environ.get("PLATFORM_URL", "").strip().rstrip("/")
INGEST_SECRET = os.environ.get("REPORTS_INGEST_SECRET", "").strip()
POLL_INTERVAL_SEC = float(os.environ.get("POLL_INTERVAL_SEC", "15"))
ANALYSIS_TIMEOUT_SEC = float(os.environ.get("ANALYSIS_TIMEOUT_SEC", "600"))

# Player-safe error copy. Never leak tracebacks or infra details into reports.
ERROR_TIMEOUT = "The analysis took too long for this video and was stopped."
ERROR_ANALYSIS = "The analysis could not process this video."
ERROR_DOWNLOAD = "The video could not be retrieved for analysis."

SCHEMA_VERSION = 3

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)s %(message)s",
    stream=sys.stdout,
)
log = logging.getLogger("worker")


def _headers():
    return {"Authorization": f"Bearer {INGEST_SECRET}"}


def claim():
    """Ask the platform for the next pending report. None when idle."""
    response = requests.post(
        f"{PLATFORM_URL}/api/reports/claim", headers=_headers(), timeout=30
    )
    if response.status_code == 204:
        return None
    response.raise_for_status()
    return response.json()


def deliver(video_id, body):
    response = requests.put(
        f"{PLATFORM_URL}/api/videos/{video_id}/report",
        headers={**_headers(), "Content-Type": "application/json"},
        json=body,
        timeout=60,
    )
    response.raise_for_status()


def deliver_failure(video_id, error, model_version=None):
    body = {"schema_version": SCHEMA_VERSION, "status": "failed", "error": error}
    if model_version:
        body["model_version"] = model_version
    deliver(video_id, body)


def download(url, dest):
    with requests.get(url, stream=True, timeout=120) as response:
        response.raise_for_status()
        with open(dest, "wb") as fh:
            for chunk in response.iter_content(chunk_size=1 << 20):
                fh.write(chunk)


# What the video loader recognises (ultralytics picks image-vs-video by file
# extension and rejects a file without one, whatever its contents).
VIDEO_SUFFIXES = {".mp4", ".mov", ".m4v", ".avi", ".mkv", ".webm", ".mpg", ".mpeg", ".wmv", ".ts"}


def video_suffix(url):
    """File extension for a downloaded video, taken from the URL path.
    Falls back to .mp4: the decoder sniffs the real container from the bytes,
    the extension only has to be one the loader accepts."""
    suffix = Path(urlsplit(url).path).suffix.lower()
    return suffix if suffix in VIDEO_SUFFIXES else ".mp4"


def run_analysis(video_path, category, height_cm, handedness):
    """Run one analysis in a child process. Returns (payload, error_message)."""
    command = [
        sys.executable,
        "-m",
        "cricket_analysis.run_one",
        "--video",
        str(video_path),
        "--category",
        category,
        "--handedness",
        handedness,
    ]
    if height_cm is not None:
        command += ["--height-cm", str(height_cm)]
    # The payload comes back through a file, not stdout: the ML stack writes
    # its own notices to stdout and they would corrupt the JSON.
    output_path = Path(video_path).with_name("payload.json")
    command += ["--output", str(output_path)]

    try:
        result = subprocess.run(
            command,
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=ANALYSIS_TIMEOUT_SEC,
        )
    except subprocess.TimeoutExpired:
        return None, ERROR_TIMEOUT

    if result.returncode != 0:
        log.error("analysis stderr: %s", result.stderr.strip()[-2000:])
        return None, ERROR_ANALYSIS

    try:
        return json.loads(output_path.read_text()), None
    except (OSError, json.JSONDecodeError) as error:
        log.error("analysis produced no usable payload: %s", error)
        return None, ERROR_ANALYSIS


def normalize_category(category):
    """Platform video_category values are lowercase (batting, pace, off_spin,
    leg_spin); tolerate uppercase Prisma enum spellings too."""
    return (category or "").strip().lower()


def normalize_handedness(handedness):
    value = (handedness or "right").strip().lower()
    return value if value in ("right", "left") else "right"


def model_version():
    from cricket_analysis.version import MODEL_VERSION

    return MODEL_VERSION


def process(job):
    video_id = job["videoId"]
    meta = job.get("meta") or {}
    category = normalize_category(meta.get("category"))
    handedness = normalize_handedness(meta.get("handedness"))
    height_cm = meta.get("heightCm")
    started = time.monotonic()

    with tempfile.TemporaryDirectory() as tmp:
        video_path = Path(tmp) / f"video{video_suffix(job['signedUrl'])}"
        try:
            download(job["signedUrl"], video_path)
        except Exception:
            log.exception("download failed video=%s", video_id)
            deliver_failure(video_id, ERROR_DOWNLOAD, model_version())
            return

        payload, error = run_analysis(video_path, category, height_cm, handedness)

    elapsed = round(time.monotonic() - started, 1)
    if error is not None:
        log.info(
            "video=%s category=%s outcome=failed elapsed=%ss error=%r",
            video_id, category, elapsed, error,
        )
        deliver_failure(video_id, error, model_version())
        return

    deliver(video_id, {
        "schema_version": SCHEMA_VERSION,
        "status": "ready",
        "model_version": model_version(),
        "payload": payload,
    })
    coverage = payload.get("coverage", {})
    log.info(
        "video=%s category=%s outcome=ready elapsed=%ss scored=%s coverage=%s",
        video_id, category, elapsed, coverage.get("scored"), json.dumps(coverage),
    )


def main():
    if not PLATFORM_URL or not INGEST_SECRET:
        raise SystemExit("PLATFORM_URL and REPORTS_INGEST_SECRET are required.")

    log.info(
        "worker starting platform=%s poll=%ss timeout=%ss model=%s",
        PLATFORM_URL, POLL_INTERVAL_SEC, ANALYSIS_TIMEOUT_SEC, model_version(),
    )

    consecutive_errors = 0
    while True:
        try:
            job = claim()
        except Exception as error:
            consecutive_errors += 1
            backoff = min(300, POLL_INTERVAL_SEC * (2 ** min(consecutive_errors, 5)))
            log.warning("claim failed (%s); backing off %ss", error, backoff)
            time.sleep(backoff)
            continue

        consecutive_errors = 0
        if job is None:
            time.sleep(POLL_INTERVAL_SEC)
            continue

        try:
            process(job)
        except Exception:
            # Delivery itself failed after retries at the HTTP layer; the
            # platform's stale-reclaim will re-issue the job.
            log.exception("processing failed video=%s", job.get("videoId"))
            time.sleep(POLL_INTERVAL_SEC)


if __name__ == "__main__":
    main()
