"""Calibrate a single Prefill or Decode predictor from continuous collections."""

import argparse
import json
import math
from collections import Counter, defaultdict
from contextlib import ExitStack
from pathlib import Path

import joblib
import numpy as np

from sglang_simulator.tools.train_ml_time_predictor import train


def draft_distribution(counts, width):
    """Split initial and steady verify steps where the mean change is largest."""
    if not counts:
        raise ValueError("Need consecutive decode observations to infer draft counts")
    hist = np.zeros((max(step for step, _ in counts) + 1, width), dtype=float)
    for (step, advance), n in counts.items():
        if not 1 <= advance <= width:
            raise ValueError(f"KV advance {advance} outside verify width {width}")
        hist[step, advance - 1] = n
    prefix = hist.cumsum(axis=0)
    total = prefix[-1]
    # Between-group sum of squares, weighted by observed requests at each step.
    left, right = prefix[:-1], total - prefix[:-1]
    n, m = left.sum(axis=1), right.sum(axis=1)
    valid = (n > 0) & (m > 0)
    if not valid.any():
        return total.tolist()
    lengths = np.arange(width)
    delta = (left @ lengths) / n.clip(min=1) - (right @ lengths) / m.clip(min=1)
    gain = n * m * delta**2 / total.sum()
    k = int(gain.argmax())
    # Avoid splitting a stationary trace on sampling noise.
    variance = total @ (lengths - total @ lengths / total.sum()) ** 2 / total.sum()
    if gain[k] <= 2 * variance * math.log(total.sum()):
        return total.tolist()
    return {
        "initial_steps": k + 1,
        "initial_histogram": left[k].tolist(),
        "histogram": right[k].tolist(),
    }


def _verify_index(request, seen, previous):
    """Return a zero-based position only for uninterrupted request prefixes."""
    rid = request["rid"]
    position = request["decode_batch_idx"]
    if type(position) is not int or position < 1:
        raise ValueError("Expected a positive decode_batch_idx")
    if request.get("retraction_count"):
        return None
    if rid not in seen:
        return 0 if position == 1 else None
    if rid not in previous or previous[rid][1] is None:
        return None
    return position - 1 if position == previous[rid][1] + 2 else None


def _synchronized_steps(paths):
    """Read in lockstep so dropped or reordered steps cannot shift draft counts."""
    with ExitStack() as stack:
        files = [stack.enter_context(p.open()) for p in paths]
        for lines in zip(*files, strict=True):
            rows = [json.loads(line) for line in lines]
            ranks = [r.get("attn_dp_rank", 0) for r in rows]
            if sorted(ranks) != list(range(len(rows))) or any(
                r.get("attn_dp_size", 1) != len(rows) for r in rows
            ):
                raise ValueError("Expected one representative file per attention rank")
            ids = {r.get("step_id") for r in rows}
            if len(ids) != 1 or (len(rows) > 1 and None in ids):
                raise ValueError("Mismatched synchronized step IDs")
            yield ids.pop(), sorted(rows, key=lambda r: r.get("attn_dp_rank", 0))


def _rank_step(row, phase):
    batch = row["request_infos"]
    mode = row["forward_mode"]
    allowed = train.DECODE_MODES if phase == "decode" else (train.FORWARD_MODE_EXTEND,)
    if batch and mode not in allowed:
        raise ValueError(f"Expected a {phase}-only collection")
    extend, past = train.token_lengths(batch, decode=phase == "decode")
    latency = row["iter_latency"]
    if not math.isfinite(latency) or latency <= 0:
        raise ValueError("Invalid step time")
    return train.RankStep(row.get("attn_dp_size", 1), mode, extend, past, latency)


def collect(paths, *, phase, graph=(), windows=None, width=None):
    """Collect one continuous run. Keep request positions across window boundaries."""
    if phase not in train.GRAPH_PHASES or (width and phase != "decode"):
        raise ValueError("Draft distributions require Decode calibration")
    features, latency = [], []
    counts = Counter()
    start = previous_id = None
    previous = {}
    seen = set()
    for step_id, rows in _synchronized_steps(paths):
        if previous_id is not None:
            if step_id is None or step_id <= previous_id:
                raise ValueError("Non-increasing step IDs")
            if step_id != previous_id + 1:
                previous = {}
        previous_id = step_id
        if not any(row["request_infos"] for row in rows):
            previous = {}
            continue
        selected = True
        if windows:
            timestamp = rows[0].get("start_timestamp")
            if timestamp is None or not math.isfinite(timestamp):
                raise ValueError("--window requires finite start_timestamp values")
            if start is None:
                start = timestamp
            selected = any(lo < timestamp - start < hi for lo, hi in windows)
        ranks = [_rank_step(row, phase) for row in rows]
        if width and width > 1:
            current = {}
            for row in rows:
                for req in row["request_infos"]:
                    rid = req["rid"]
                    if rid in current:
                        raise ValueError("Duplicate request in synchronized step")
                    idx = _verify_index(req, seen, previous)
                    past = req["prefix_indices_len"]
                    if idx is not None and idx > 0:
                        old, last_idx, was_selected = previous[rid]
                        if selected and was_selected:
                            counts[last_idx, past - old] += 1
                    seen.add(rid)
                    current[rid] = past, idx, selected
            previous = current
        if selected:
            x, y = train.step_sample(ranks, {phase: graph})
            features.append(x)
            latency.append(y)
    if not latency:
        raise ValueError(f"No {phase} samples selected")
    return features, latency, counts


def _collections(roots):
    cases = defaultdict(list)
    for path in train.schedule_files(roots):
        cases[path.parent].append(path)
    return cases


def _load(cases, phase, graph, windows=None, width=None):
    rows = []
    counts = Counter()
    for case, paths in cases.items():
        try:
            x, y, advances = collect(
                paths, phase=phase, graph=graph, windows=windows, width=width
            )
        except (ValueError, KeyError, TypeError) as error:
            raise ValueError(f"{case}: {error}") from error
        rows.extend((case, a, b) for a, b in zip(x, y, strict=True))
        counts.update(advances)
    return rows, counts


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", required=True, choices=train.GRAPH_PHASES)
    train.add_data_arguments(parser)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--window",
        nargs=2,
        action="append",
        type=float,
        help="Open interval in seconds from each run's first nonempty step. Repeatable.",
    )
    train.add_graph_arguments(parser)
    parser.add_argument(
        "--verify-width", type=int, help="Decode verification tokens including bonus"
    )
    args = parser.parse_args(argv)
    if args.verify_width is not None and (
        args.phase != "decode" or args.verify_width < 1
    ):
        parser.error("--verify-width requires Decode and a positive width")
    args.graph_sizes = train.graph_buckets(parser, args, phase=args.phase)
    if any(
        not (math.isfinite(lo) and math.isfinite(hi) and lo < hi)
        for lo, hi in args.window or ()
    ):
        parser.error("expected finite training windows with start < end")
    return args


def main(argv=None):
    args = parse_args(argv)
    phase = args.phase
    graph = args.graph_sizes.get(phase, ())
    cases = _collections(args.data_root)
    rows, counts = _load(cases, phase, graph, args.window, args.verify_width)
    output = args.out_dir.expanduser().resolve()
    path = output / f"{phase}.pkl"
    key = "prefill_database_path" if phase == "prefill" else "database_path"
    config = {"predictor": {"name": "ml", key: str(path)}}
    if args.verify_width and args.verify_width > 1:
        config["spec_correct_drafts_histogram"] = draft_distribution(
            counts, args.verify_width
        )

    if args.test_data_root:
        independent = _collections(args.test_data_root)
        if independent.keys() & cases.keys():
            raise ValueError(
                "training and test roots contain overlapping collection cases"
            )
        test, _ = _load(independent, phase, graph)
        training = rows
        split = "independent"
    else:
        training, test = train.split_rows(rows, args.seed)
        split = "within_case_50_50" if test else "none"
    fit = "dp" if phase == "prefill" else "huber"

    def fit_bundle(samples):
        return train.train_bundle(
            samples, "dp", args.seed, fit, graph_sizes=args.graph_sizes
        )

    summary = {
        "phase": phase,
        "fit": fit,
        "seed": args.seed,
        "split": split,
        "train_rows": len(training),
        "test_rows": len(test),
        "final_fit_rows": len(rows),
        f"cuda_graph_bs_{phase}": graph,
        "windows": args.window,
        "metrics": None,
    }
    if args.verify_width:
        summary.update(verify_width=args.verify_width, kv_advances=sum(counts.values()))
    bundle = fit_bundle(rows)
    if test:
        validation = bundle if args.test_data_root else fit_bundle(training)
        summary["metrics"] = train.evaluate_bundle(validation, test)
    output.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, path)
    (output / f"{phase}.json").write_text(json.dumps(config, indent=2) + "\n")
    report = json.dumps(summary, indent=2)
    (output / f"{phase}_summary.json").write_text(report + "\n")
    print(report)


if __name__ == "__main__":
    main()
