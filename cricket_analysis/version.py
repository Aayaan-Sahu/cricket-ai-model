"""Model/pipeline version string, shown to coaches on every report."""

import subprocess
from pathlib import Path

# Bump on any change that alters what a report says (metrics, thresholds,
# calibration method, payload shape). The git SHA pins the exact code.
ANALYSIS_VERSION = "0.1.0"


def _git_sha() -> str:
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
