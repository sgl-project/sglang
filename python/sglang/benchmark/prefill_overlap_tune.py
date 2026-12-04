"""Write a TP prefill overlap plan from independent paired serving runs."""

import argparse
import json
import math
import os
import statistics
from pathlib import Path
from tempfile import NamedTemporaryFile

from sglang.srt.prefill_overlap_plans import (
    PLAN_VERSION,
    POLICY_VERSION,
    candidate_modes,
    normalize_calibration_identity,
)

CALIBRATION_VERSION = 3
_LATENCY_METRICS = ("ttft_ms", "e2e_ms", "tpot_ms")
_CAPPED_METRICS = ("itl_p95_ms", "peak_memory_bytes", "capture_s")
_METRICS = (*_LATENCY_METRICS, *_CAPPED_METRICS, "throughput")


def _finite_number(value, *, allow_zero=False):
    if type(value) not in (int, float):
        return False
    try:
        return math.isfinite(value) and (value >= 0 if allow_zero else value > 0)
    except OverflowError:
        return False


def _valid_measurements(measurements):
    return isinstance(measurements, dict) and all(
        _finite_number(measurements.get(key), allow_zero=key == "capture_s")
        for key in _METRICS
    )


def _valid_limits(limits):
    return (
        isinstance(limits, dict)
        and all(_finite_number(limits.get(key)) for key in _CAPPED_METRICS)
        and _finite_number(limits.get("throughput_regression"), allow_zero=True)
        and limits["throughput_regression"] < 1
    )


def _index_pairs(pairs):
    if not isinstance(pairs, list) or len(pairs) < 3:
        return None
    if any(
        not isinstance(pair, dict)
        or type(pair.get("exact")) is not bool
        or type(pair.get("route_verified")) is not bool
        or not _valid_measurements(pair.get("before"))
        or not _valid_measurements(pair.get("after"))
        for pair in pairs
    ):
        return None
    starts = [pair.get(key) for pair in pairs for key in ("before_run", "after_run")]
    if any(not isinstance(start, str) or not start for start in starts) or len(
        set(starts)
    ) != len(starts):
        return None
    orders = [pair.get("order") for pair in pairs]
    if any(order not in ("AB", "BA") for order in orders) or any(
        left == right for left, right in zip(orders, orders[1:])
    ):
        return None
    return {pair["before_run"]: pair for pair in pairs}


def _qualifies(pairs, limits):
    for pair in pairs:
        before, after = pair["before"], pair["after"]
        if (
            not pair["exact"]
            or not pair["route_verified"]
            or any(after[key] > limits[key] for key in _CAPPED_METRICS)
            or after["throughput"] / before["throughput"]
            < 1.0 - limits["throughput_regression"]
        ):
            return False
    reductions = {
        key: [1.0 - pair["after"][key] / pair["before"][key] for pair in pairs]
        for key in _LATENCY_METRICS
    }
    # The pre-existing serving thresholds demand repeatable cold-prefill wins
    # and bound long-output latency regression before comparing plans.
    return (
        min(reductions["ttft_ms"]) >= 0.03
        and statistics.median(reductions["e2e_ms"]) >= 0.005
        and min(reductions["e2e_ms"]) >= -0.01
        and min(reductions["tpot_ms"]) >= -0.01
    )


def _has_incremental_benefit(alternative, current):
    ttft, e2e = (
        [
            1.0 - pair["after"][metric] / current[run_id]["after"][metric]
            for run_id, pair in alternative.items()
        ]
        for metric in ("ttft_ms", "e2e_ms")
    )
    return (
        min(ttft) >= 0
        and statistics.median(ttft) > 0.01
        and statistics.median(e2e) >= 0
    ) or (
        min(e2e) >= 0 and statistics.median(e2e) > 0.01 and statistics.median(ttft) >= 0
    )


def _plan(identity, mode, reason):
    return dict(
        version=PLAN_VERSION,
        policy_version=POLICY_VERSION,
        identity=identity,
        mode=mode,
        reason=reason,
    )


def select_plan(calibration, runtime_identity):
    """Return a startup plan and its reason, or no plan for invalid evidence."""
    identity = normalize_calibration_identity(runtime_identity)
    if identity is None:
        return None, "no supported prefill overlap deployment identity"
    if (
        not isinstance(calibration, dict)
        or type(calibration.get("version")) is not int
        or calibration["version"] != CALIBRATION_VERSION
        or type(calibration.get("policy_version")) is not int
        or calibration["policy_version"] != POLICY_VERSION
        or normalize_calibration_identity(calibration.get("identity")) != identity
    ):
        return None, "no matching calibration"

    modes = candidate_modes(identity["model"]["architecture"], identity["tp_size"])
    candidates = calibration.get("candidates")
    rejected = calibration.get("rejected", {})
    limits = calibration.get("limits")
    if (
        calibration.get("candidate_modes") != list(modes)
        or not isinstance(candidates, dict)
        or not isinstance(rejected, dict)
        or candidates.keys() & rejected.keys()
        or candidates.keys() | rejected.keys() != set(modes)
        or any(
            not isinstance(reason, str) or not reason.strip() or len(reason) > 256
            for reason in rejected.values()
        )
        or not _valid_limits(limits)
    ):
        return None, "incomplete calibration"

    if not candidates:
        reason = "all overlap variants were rejected"
        return _plan(identity, "off", reason), reason

    paired = {
        mode: _index_pairs(candidates[mode]) for mode in modes if mode in candidates
    }
    if any(pairs is None for pairs in paired.values()):
        return None, "invalid paired records"
    baseline = {
        run: pair["before"] for run, pair in next(iter(paired.values())).items()
    }
    if any(
        {run: pair["before"] for run, pair in pairs.items()} != baseline
        for pairs in paired.values()
    ):
        return None, "candidate records do not share the same baseline cohort"
    after_ids = [
        pair["after_run"] for pairs in paired.values() for pair in pairs.values()
    ]
    if len(set(after_ids)) != len(after_ids) or baseline.keys() & set(after_ids):
        return None, "reused candidate run"

    # Prefer the deployed default within the margin. Alternatives must qualify
    # against the same ordinary path before they are compared to one another.
    qualified = [
        mode
        for mode in (modes[-1], *modes[:-1])
        if mode in paired and _qualifies(paired[mode].values(), limits)
    ]
    if not qualified:
        reason = "no qualified overlap variant"
        return _plan(identity, "off", reason), reason
    if len(qualified) == 1:
        reason = "only qualified overlap variant"
        return _plan(identity, qualified[0], reason), reason

    first_qualified, *alternatives = qualified
    winner = first_qualified
    for mode in alternatives:
        if _has_incremental_benefit(paired[mode], paired[winner]):
            winner = mode
    if winner != first_qualified:
        reason = "repeatable additional latency benefit"
    elif winner == modes[-1]:
        reason = "within the selection margin; keeping the established plan"
    else:
        reason = "within the selection margin; choosing a qualified alternative"
    return _plan(identity, winner, reason), reason


def _read_record(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError, RecursionError):
        return None


def _write_plan(path, plan_json):
    temporary_path = None
    try:
        with NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=path.parent, delete=False
        ) as temporary:
            temporary_path = Path(temporary.name)
            temporary.write(plan_json)
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--calibration", type=Path, help="Paired measurement JSON.")
    inputs.add_argument(
        "--trial", metavar="MODE", help="Write a qualification trial plan."
    )
    parser.add_argument(
        "--runtime-identity",
        type=Path,
        required=True,
        help="Observed startup identity JSON.",
    )
    parser.add_argument("--output", type=Path, help="Write plan JSON to this file.")
    args = parser.parse_args()
    runtime_identity = _read_record(args.runtime_identity)
    if args.trial is not None:
        identity = normalize_calibration_identity(runtime_identity)
        if identity is None:
            parser.error("no supported prefill overlap deployment identity")
        modes = candidate_modes(identity["model"]["architecture"], identity["tp_size"])
        if args.trial not in ("off", *modes):
            parser.error(f"trial mode must be one of: {', '.join(('off', *modes))}")
        plan = _plan(identity, args.trial, "qualification trial")
    else:
        plan, reason = select_plan(_read_record(args.calibration), runtime_identity)
        if plan is None:
            parser.error(reason)
    plan_json = json.dumps(plan, allow_nan=False, sort_keys=True) + "\n"
    if args.output is None:
        print(plan_json, end="")
    else:
        try:
            _write_plan(args.output, plan_json)
        except OSError as error:
            parser.error(f"cannot write plan: {error}")


if __name__ == "__main__":
    main()
