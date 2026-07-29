"""Cricket technique analysis as an importable, headless library.

This package is the service-grade refactor of the prototype scripts
`analyze-batting.py` and `analyze-bowling.py` at the repo root. The metric
math is ported from those scripts unchanged; what this package adds is:

- callable entry points (`analyze_batting`, `analyze_bowling`) instead of
  module-level execution against hardcoded file paths,
- handedness-aware keypoint selection (the scripts assume a right-hander),
- pixel-to-cm calibration from the player's known height (see calibration.py),
- per-clip detection coverage and an honesty gate (`scored: false` when the
  detectors saw too little to measure), and
- payload assembly matching what the NextXI report renderer parses
  (see nextxi/docs/reports-contract.md and components/batting-report.tsx /
  bowling-report.tsx).

The legacy scripts are left untouched as the frozen reference implementation
until a golden-clip equivalence run exists; delete them after that.
"""

from cricket_analysis.batting import analyze_batting
from cricket_analysis.bowling import analyze_bowling
from cricket_analysis.version import MODEL_VERSION

__all__ = ["analyze_batting", "analyze_bowling", "MODEL_VERSION"]
