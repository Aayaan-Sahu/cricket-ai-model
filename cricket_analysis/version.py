"""Model/pipeline version string, shown to coaches on every report."""

import os
import subprocess
from pathlib import Path

# Bump on any change that alters what a report says (metrics, thresholds,
# calibration method, payload shape). The git SHA pins the exact code.
ANALYSIS_VERSION = "0.1.0"


def _git_sha() -> str:
    # Container images have no .git; the build bakes the SHA in instead
    # (modal_app.py, or --build-arg GIT_SHA for worker/Dockerfile).
    baked = os.environ.get("CRICKET_GIT_SHA", "").strip()
    if baked:
        return baked
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=Path(__file__).resolve().parent,
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        ).stdout.strip()
    except Exception:
        return "unknown"


MODEL_VERSION = f"nextxi-technique/{ANALYSIS_VERSION}+{_git_sha()}"
