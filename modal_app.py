"""NextXI report worker on Modal: the same claim -> analyze -> deliver loop as
worker/worker.py, hosted so nobody's laptop has to stay on.

Two functions:

- `poll`     tiny CPU container on a one-minute schedule. Asks the platform
             for pending reports and hands each one to `analyze`.
- `analyze`  GPU container, one video per call. Downloads the clip, runs the
             analysis, PUTs the report back. Scales to zero when idle.

Both reuse worker/worker.py unchanged, so the HTTP contract, the player-safe
error copy and the per-video subprocess timeout stay in one place. Retries
stay the platform's job (stale claims are re-issued after 15 minutes).

Setup and deploy: see worker/README.md ("Modal").

    modal deploy modal_app.py                       # go live
    modal run modal_app.py --video clip.mp4         # analyze one local clip
"""

import os
import subprocess
import sys
from pathlib import Path

import modal

REPO = Path(__file__).resolve().parent
APP_DIR = "/app"

# Modal secret holding PLATFORM_URL and REPORTS_INGEST_SECRET.
SECRET_NAME = "nextxi-worker"

# The platform re-issues a claim that hasn't reached a terminal state within
# 15 minutes, so one video must finish (or be killed) inside that window.
# worker.py's own analysis limit is 600s; this leaves room for download and
# delivery around it.
ANALYZE_TIMEOUT_SEC = 14 * 60

# Upper bound on simultaneous GPU containers, and on how many reports one
# poll may claim. Keeping claims-per-poll at or below the container cap means
# a claimed video starts promptly instead of ageing in a queue.
MAX_ANALYZE_CONTAINERS = 3
MAX_CLAIMS_PER_POLL = 2

# GPU for the analysis containers. Modal needs a payment method on the
# workspace before it will run GPU functions; set NEXTXI_WORKER_GPU="" when
# deploying to run on CPU instead (slower per video, no card required).
GPU = os.environ.get("NEXTXI_WORKER_GPU", "T4") or None
# Cores to reserve when running without a GPU; the three YOLO models are
# small enough to run on CPU, just not quickly.
CPU_ONLY_CORES = 4.0
_compute = {"gpu": GPU} if GPU else {"cpu": CPU_ONLY_CORES}


def _git_sha() -> str:
    """Short SHA of the checkout being deployed, baked into the image so
    reports carry the exact code version (the image has no .git)."""
    if not modal.is_local():
        return os.environ.get("CRICKET_GIT_SHA", "unknown")
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=REPO, capture_output=True, text=True, timeout=5, check=True,
        ).stdout.strip()
    except Exception:
        return "unknown"


_base_env = {
    "PYTHONPATH": APP_DIR,
    "PYTHONUNBUFFERED": "1",
    # Somewhere writable for ultralytics' settings file.
    "YOLO_CONFIG_DIR": "/tmp",
}

# The schedule is attached only by `modal deploy`. Under `modal run` the app
# is temporary, and a poll firing there would claim real reports and then
# lose them when the run ends (they'd wait out the 15-minute stale window).
_DEPLOYING = modal.is_local() and "deploy" in sys.argv

# Poller: needs only `requests` and worker.py. Kept separate from the
# analysis image so the once-a-minute container is small and starts fast.
poll_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("requests>=2.32")
    .env(_base_env)
    .add_local_dir(REPO / "worker", f"{APP_DIR}/worker", ignore=["Dockerfile", "*.md"])
)

# Analysis: mirrors worker/Dockerfile, plus the pro-reference set.
analyze_image = (
    modal.Image.debian_slim(python_version="3.11")
    # OpenCV needs libGL/glib even headless; ffmpeg lets cv2 open phone codecs.
    .apt_install("libgl1", "libglib2.0-0", "ffmpeg")
    # Exact versions from uv.lock, so hosted reports come from the same
    # library versions as local runs (and as the pro-reference build).
    .uv_sync(str(REPO))
    .env({**_base_env, "CRICKET_WEIGHTS_DIR": APP_DIR, "CRICKET_GIT_SHA": _git_sha()})
    .add_local_dir(REPO / "cricket_analysis", f"{APP_DIR}/cricket_analysis")
    .add_local_dir(REPO / "worker", f"{APP_DIR}/worker", ignore=["Dockerfile", "*.md"])
    .add_local_dir(REPO / "pro", f"{APP_DIR}/pro")
    .add_local_file(REPO / "pro_reference.py", f"{APP_DIR}/pro_reference.py")
    .add_local_file(REPO / "yolo26n-pose.pt", f"{APP_DIR}/yolo26n-pose.pt")
    .add_local_file(REPO / "best-bat-detector.pt", f"{APP_DIR}/best-bat-detector.pt")
    .add_local_file(REPO / "best-ball-detector.pt", f"{APP_DIR}/best-ball-detector.pt")
)

app = modal.App("nextxi-worker")
platform_secret = modal.Secret.from_name(
    SECRET_NAME, required_keys=["PLATFORM_URL", "REPORTS_INGEST_SECRET"]
)


@app.function(
    image=analyze_image,
    **_compute,
    secrets=[platform_secret],
    timeout=ANALYZE_TIMEOUT_SEC,
    max_containers=MAX_ANALYZE_CONTAINERS,
    # No Modal-level retries: a failed call leaves the claim to go stale and
    # the platform re-issues it, counting attempts and dead-lettering itself.
    retries=0,
)
def analyze(job: dict):
    """Analyze one claimed report job and deliver the result."""
    import worker.worker as w

    w.process(job)


@app.function(
    image=poll_image,
    schedule=modal.Cron("* * * * *") if _DEPLOYING else None,
    secrets=[platform_secret],
    timeout=120,
    max_containers=1,
)
def poll():
    """Claim pending reports and hand each to `analyze`."""
    import worker.worker as w

    # Don't claim while earlier jobs are still waiting for a GPU container:
    # a claim starts the platform's 15-minute staleness clock, so claiming
    # into a queue just burns attempts.
    if analyze.get_current_stats().backlog > 0:
        w.log.info("analyze backlog not empty; skipping this poll")
        return

    for _ in range(MAX_CLAIMS_PER_POLL):
        try:
            job = w.claim()
        except Exception as error:
            # Platform down or erroring: nothing to do but try again on the
            # next tick. Logged, not raised, so an outage on the platform's
            # side doesn't show up here as a stream of failed function calls.
            w.log.warning("claim failed (%s); retrying next poll", error)
            return
        if job is None:
            return
        analyze.spawn(job)
        w.log.info("claimed video=%s", job.get("videoId"))


@app.function(image=poll_image, secrets=[platform_secret], timeout=60)
def check_platform():
    """modal run modal_app.py::check_platform

    Confirms the secret's token is the one the platform expects, without
    claiming anything: a report PUT for a video id that cannot exist passes
    auth and then 404s. 401 means the token differs from the platform's;
    503 means the platform has no REPORTS_INGEST_SECRET configured.
    """
    import requests

    import worker.worker as w

    response = requests.put(
        f"{w.PLATFORM_URL}/api/videos/00000000-0000-4000-8000-000000000000/report",
        headers=w._headers(),
        json={"schema_version": w.SCHEMA_VERSION, "status": "failed", "error": "auth check"},
        timeout=30,
    )
    verdict = {
        404: "OK: token accepted",
        401: "FAIL: token rejected (differs from the platform's value)",
        503: "FAIL: platform has no REPORTS_INGEST_SECRET configured",
        500: "FAIL: token accepted, but the platform errored (check its logs)",
    }.get(response.status_code, f"UNEXPECTED: {response.text[:200]}")
    print(f"{w.PLATFORM_URL} -> HTTP {response.status_code}. {verdict}")
    return response.status_code


@app.function(image=analyze_image, **_compute, timeout=ANALYZE_TIMEOUT_SEC)
def analyze_clip(video: bytes, suffix: str, category: str, height_cm: float, handedness: str):
    """Analyze raw video bytes and return (payload, error). Never calls the
    platform — this is the check that the image, weights and GPU work."""
    import tempfile

    import worker.worker as w

    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp) / f"video{w.video_suffix('clip' + suffix)}"
        path.write_bytes(video)
        return w.run_analysis(path, category, height_cm, handedness)


@app.local_entrypoint()
def main(
    video: str,
    category: str = "batting",
    height_cm: float = 175.0,
    handedness: str = "right",
):
    """modal run modal_app.py --video clip.mp4 [--category pace] ..."""
    import json

    payload, error = analyze_clip.remote(
        Path(video).read_bytes(), Path(video).suffix, category, height_cm, handedness
    )
    if error is not None:
        raise SystemExit(f"analysis failed: {error}")
    print(json.dumps(payload, indent=2))
