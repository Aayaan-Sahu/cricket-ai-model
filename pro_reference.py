"""Turn a batting payload into v3 `measurements[]` rows carrying pro percentiles.

The reference set (pro/reference_batting.json) never leaves this repo. The
worker resolves the comparison per video and ships only the resolved numbers —
the player's value, the pro band, and where they land in it — inside the report
payload. See docs/pro-reference-batting.md §6.

Deliberately thin: it emits the measurements we can actually support and
nothing else. No prose, no scores, no drills. A metric appears only when both
sides have a real number for it.
"""

import json
import os

from pro.metrics import METRICS, implausible, percentile_of, read_path

REFERENCE_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                              "pro", "reference_batting.json")

# How a shot type reads on the report. Unknown types fall back to the raw
# key with underscores spaced out, which is ugly but never wrong.
SHOT_TYPE_LABELS = {"front_foot_drive": "Front-foot drive"}

_REFERENCE = None
_REFERENCE_LOADED = False


def load_reference(model_version):
    """The reference set, or None when it is missing or was built by a
    different analyser version.

    A percentile compares two numbers produced by the same code. If the
    analyser has moved on, every pro sample measures a different quantity, so we
    emit no percentiles at all rather than confident nonsense — reports still
    deliver, just without the pro comparison.
    """
    global _REFERENCE, _REFERENCE_LOADED
    if _REFERENCE_LOADED:
        return _REFERENCE
    try:
        with open(REFERENCE_PATH) as handle:
            reference = json.load(handle)
    except (OSError, ValueError) as exc:
        # Loud, because the symptom otherwise is a report that silently loses
        # every percentile — most likely the pro/ directory was not deployed
        # alongside the analyser.
        print(f"[pro_reference] no usable reference set at {REFERENCE_PATH} ({exc}); "
              f"reports will carry no percentiles")
        return None
    if reference.get("model_version") != model_version:
        print(f"[pro_reference] ignoring {REFERENCE_PATH}: built by "
              f"{reference.get('model_version')!r}, analyser is {model_version!r}")
        return None
    # Only a successful load is cached. Caching the failure would mean a
    # long-running worker that started before the file existed never picks it up.
    _REFERENCE = reference
    _REFERENCE_LOADED = True
    return _REFERENCE


def _median(values):
    ordered = sorted(values)
    mid = len(ordered) // 2
    if len(ordered) % 2:
        return ordered[mid]
    return (ordered[mid - 1] + ordered[mid]) / 2.0


def _display(unit, height_cm):
    """(factor, display unit, decimals) for one stored unit.

    fraction-of-height values are multiplied by *this player's* height, so the
    pro band arrives in the player's own centimetres — which is the whole point
    of keeping the reference set scale-free.
    """
    if unit == "frac_height":
        return float(height_cm), "cm", 1
    if unit == "s":
        return 1.0, "s", 2
    return 1.0, "", 2


def build_measurements(payload, height_cm, model_version):
    """v3 `measurements[]` for one analysed video. Empty when nothing qualifies."""
    reference = load_reference(model_version)
    shots = payload.get("shots") or []
    if not reference or not shots:
        return []

    calibrated = bool((payload.get("calibration") or {}).get("px_per_cm"))
    population = reference["population"]
    shot_type = SHOT_TYPE_LABELS.get(
        population["shot_type"], population["shot_type"].replace("_", " ")
    )
    source = f"{reference['reference_version']} ({model_version})"

    measurements = []
    for key, spec in METRICS.items():
        metric = reference["metrics"].get(key)
        if not metric or not metric["usable"]:
            continue
        if spec["unit"] == "frac_height" and not calibrated:
            continue

        # The player's value is the median across their shots, matching how the
        # platform reduces a session to a point in lib/metric-trends.ts. One
        # mis-detected shot must not move the percentile.
        values = [read_path(shot, spec["path"]) for shot in shots]
        values = [v for v in values if v is not None and not implausible(key, v)]
        if not values:
            continue
        value = _median(values)

        percentile = percentile_of(metric["samples"], value)
        if percentile is None:
            continue

        # The label states the population and its size in the row itself, so a
        # reader can never mistake eight shots by two batters for a benchmark.
        # It counts *this metric's* usable shots, not the corpus total, because
        # they differ whenever a shot failed to produce one of the values.
        label = f"{shot_type} · {metric['n_players']} pro players, {metric['n_shots']} shots"

        factor, unit, decimals = _display(spec["unit"], height_cm)
        band = [
            round(metric["quantiles"]["p25"] * factor, decimals),
            round(metric["quantiles"]["p75"] * factor, decimals),
        ]
        measurements.append({
            "key": key,
            "name": spec["name"],
            "short": spec["short"],
            "value": round(value * factor, decimals),
            "unit": unit,
            "decimals": decimals,
            "direction": spec["direction"],
            "reference": {
                "kind": "elite",
                "label": label,
                "band": band,
                "source": source,
                "sample": {
                    "players": population["players"],
                    "shots": metric["n_shots"],
                    "provisional": reference.get("provisional", True),
                },
            },
            "percentile": {
                "value": percentile,
                "of": "elite",
                "sample": {"players": population["players"], "shots": metric["n_shots"]},
                "provisional": reference.get("provisional", True),
            },
        })

    return measurements
