"""Train MLTimePredictor bundles from synchronized SGLang schedule-batch JSONL."""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import NamedTuple

import joblib
import numpy as np
import sklearn
from sglang_simulator.time_predictor.ml_features import (
    ML_FEATURE_NAMES,
    ML_FEATURE_NAMES_V2,
    STEP_FEATURE_NAMES,
    extract_ml_features_for_schema,
    extract_step_features,
)
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import HistGradientBoostingRegressor

# Numeric SGLang ForwardMode values in collection files. The offline trainer
# can run without SGLang installed.
DECODE_MODES = (2, 5, 6)  # DECODE, TARGET_VERIFY, DRAFT_EXTEND_V2

MONOTONIC_FEATURES = {
    "batch_size",
    "sum_extend",
    "sum_past",
    "sum_extend_x_past",
    "sum_extend_squared",
    "sum_past_squared",
    "sum_attn_flops",
    "sum_extend_x_max_past",
    "log1p_sum_past",
    "log1p_sum_attn_flops",
    "batch_size_x_sum_extend",
    "sum_decode_past",
    "sum_prefill_extend",
    "sum_prefill_past",
}

_PP_RANK_FILENAME_RE = re.compile(r"-PP(\d+)(?:[-.]|$)")
# SGLang ForwardMode IntEnum values: EXTEND=1, DECODE=2, MIXED=3.
_FORWARD_MODE_EXTEND = 1


def _pp_rank_from_filename(path: Path) -> int | None:
    match = _PP_RANK_FILENAME_RE.search(path.name)
    return int(match.group(1)) if match else None


def _extract_row_features(
    item: dict,
    extend: list[int],
    past: list[int],
    mode: int | None,
    feature_schema: str,
) -> list[float]:
    if feature_schema == "v1":
        schema = ML_FEATURE_NAMES
    elif feature_schema == "v2":
        schema = ML_FEATURE_NAMES_V2
    else:
        raise ValueError(f"Unsupported feature schema: {feature_schema!r}")
    raw_prefill_count = item.get("prefill_count")
    if raw_prefill_count is not None:
        if type(raw_prefill_count) is not int or not (
            0 <= raw_prefill_count <= len(extend)
        ):
            raise ValueError(f"invalid prefill_count: {raw_prefill_count!r}")
        prefill_count: int | None = raw_prefill_count
        prefill: bool | None = raw_prefill_count > 0
    elif mode == _FORWARD_MODE_EXTEND:
        prefill = True
        prefill_count = len(extend)
    elif mode in DECODE_MODES:
        prefill = False
        prefill_count = 0
    else:
        prefill = None
        prefill_count = None
    return extract_ml_features_for_schema(
        extend,
        past,
        schema,
        prefill=prefill,
        prefill_count=prefill_count,
    )


class RankStep(NamedTuple):
    attn_dp_size: int
    mode: int
    extend: list[int]
    past: list[int]
    latency: float


def load_rows(
    roots,
    forward_modes,
    max_latency,
    *,
    feature_schema: str = "v1",
    pp_rank: int | None = None,
):
    files = set()
    for value in roots:
        root = Path(value).expanduser().resolve()
        if not root.exists():
            raise FileNotFoundError(root)
        if root.is_file():
            files.add(root)
        else:
            # An attention-DP collection tags one TP representative per
            # distinct scheduling queue. TP peers record duplicate batches.
            files.update(root.rglob("TP0*.schedule_batch.jsonl"))
            files.update(root.rglob("TP*-ADP*.schedule_batch.jsonl"))
    if not files:
        raise ValueError(f"no schedule files found under {roots}")
    if pp_rank is not None:
        filtered = {
            path
            for path in files
            if (file_pp := _pp_rank_from_filename(path)) is None or file_pp == pp_rank
        }
        if not filtered:
            raise ValueError(
                f"no schedule files matching --pp-rank {pp_rank} under {roots}"
            )
        files = filtered

    rows, skipped = [], Counter()
    steps = defaultdict(dict)
    seen_pp_ranks: set[int] = set()
    for path in sorted(files):
        file_pp_rank = _pp_rank_from_filename(path)
        if file_pp_rank is not None:
            seen_pp_ranks.add(file_pp_rank)
        with path.open() as source:
            for number, line in enumerate(source, 1):
                try:
                    item = json.loads(line)
                    if not isinstance(item, dict):
                        raise ValueError("expected a JSON object")
                    row_pp_rank = item.get("pp_rank", file_pp_rank)
                    if row_pp_rank is not None:
                        if type(row_pp_rank) is not int or row_pp_rank < 0:
                            raise ValueError(f"invalid pp_rank: {row_pp_rank!r}")
                        seen_pp_ranks.add(row_pp_rank)
                    if pp_rank is not None and row_pp_rank != pp_rank:
                        skipped["pp_rank"] += 1
                        continue
                    has_step_id = "step_id" in item
                    mode = (
                        item["forward_mode"]
                        if has_step_id
                        else item.get("forward_mode")
                    )
                    if not has_step_id and mode not in forward_modes:
                        skipped["mode"] += 1
                        continue
                    requests = item["request_infos"]
                    if not has_step_id and not requests:
                        skipped["empty"] += 1
                        continue
                    latency = float(item["iter_latency"])
                    extend = [r["extend_input_len"] for r in requests]
                    past = [r["prefix_indices_len"] for r in requests]
                    if any(type(v) is not int or v < 0 for v in extend + past):
                        raise ValueError("token lengths must be non-negative integers")
                    if has_step_id:
                        step_id = item["step_id"]
                        attn_dp_size = item["attn_dp_size"]
                        attn_dp_rank = item["attn_dp_rank"]
                        if not all(
                            type(v) is int
                            for v in (attn_dp_rank, attn_dp_size, step_id)
                        ) or not (0 <= attn_dp_rank < attn_dp_size):
                            raise ValueError(
                                "invalid attn_dp_rank, attn_dp_size or step_id"
                            )
                        key = (path.parent, step_id)
                        if attn_dp_rank in steps[key]:
                            raise ValueError(
                                f"duplicate attn_dp_rank {attn_dp_rank} for step {key}"
                            )
                        steps[key][attn_dp_rank] = RankStep(
                            attn_dp_size, mode, extend, past, latency
                        )
                        continue
                    if not math.isfinite(latency) or not 0 < latency <= max_latency:
                        skipped["latency"] += 1
                        continue
                    features = _extract_row_features(
                        item, extend, past, mode, feature_schema
                    )
                except (KeyError, TypeError, ValueError, OverflowError) as exc:
                    raise ValueError(f"{path}:{number}: {exc}") from exc
                rows.append((path.parent, features, latency))
    if pp_rank is None and len(seen_pp_ranks) > 1:
        raise ValueError(
            f"Multiple pipeline stages detected ({sorted(seen_pp_ranks)}) under {roots}; "
            "pass --pp-rank <rank> (or a single stage JSONL file) to train one model per PP stage"
        )
    if steps and rows:
        raise ValueError("Collect grouped and legacy training data in separate cases")
    if steps and feature_schema != "v1":
        raise ValueError(
            f"--feature-schema {feature_schema} is not supported for grouped attention-DP data"
        )
    for (case, _), ranks in steps.items():
        attn_dp_sizes = {r.attn_dp_size for r in ranks.values()}
        if len(attn_dp_sizes) != 1:
            raise ValueError(f"inconsistent attn_dp_size in {case}")
        attn_dp_size = attn_dp_sizes.pop()
        if len(ranks) != attn_dp_size:
            skipped["incomplete_step"] += 1
            continue
        ordered = [ranks[i] for i in range(attn_dp_size)]
        modes = [r.mode for r in ordered if r.extend]
        if not modes or any(mode not in forward_modes for mode in modes):
            skipped["mode"] += 1
            continue
        latencies = [r.latency for r in ordered]
        if not all(math.isfinite(v) and 0 < v <= max_latency for v in latencies):
            skipped["latency"] += 1
            continue
        lengths = [(r.extend, r.past) for r in ordered]
        rows.append(
            (
                case,
                extract_step_features(
                    lengths, is_decode=all(mode in DECODE_MODES for mode in modes)
                ),
                max(latencies),
            )
        )
    return rows, dict(skipped)


def split_rows(rows, seed):
    """Deterministic 50/50 split within each case (collection directory)."""
    by_case = defaultdict(list)
    for row in rows:
        by_case[row[0]].append(row)
    random = np.random.RandomState(seed)
    train, test = [], []
    for case in by_case.values():
        order = random.permutation(len(case))
        test_count = len(case) // 2
        test.extend(case[i] for i in order[:test_count])
        train.extend(case[i] for i in order[test_count:])
    return train, test


def as_arrays(rows):
    return np.asarray([r[1] for r in rows]), np.asarray([r[2] for r in rows])


def _resolve_feature_names(rows, feature_schema: str = "v1") -> tuple[str, ...]:
    if feature_schema == "v2":
        return ML_FEATURE_NAMES_V2
    if len(rows[0][1]) == len(STEP_FEATURE_NAMES):
        return STEP_FEATURE_NAMES
    return ML_FEATURE_NAMES


def train_model(rows, loss, seed, *, log_target=False, feature_names=None):
    names = (
        tuple(feature_names)
        if feature_names is not None
        else _resolve_feature_names(rows)
    )
    uses_step_features = names == STEP_FEATURE_NAMES
    model = HistGradientBoostingRegressor(
        min_samples_leaf=3 if uses_step_features else 20,
        loss="quantile" if loss == "p50" else "squared_error",
        quantile=0.5 if loss == "p50" else None,
        max_iter=400,
        learning_rate=0.04,
        max_leaf_nodes=63,
        l2_regularization=0.1,
        monotonic_cst=[int(name in MONOTONIC_FEATURES) for name in names],
        early_stopping=len(rows) > 1,
        validation_fraction=0.15,
        n_iter_no_change=20,
        random_state=seed,
    )
    if log_target:
        model = TransformedTargetRegressor(
            regressor=model, func=np.log, inverse_func=np.exp
        )
    return model.fit(*as_arrays(rows))


def train_bundle(rows, loss, seed, fit, *, feature_names=None):
    names = (
        tuple(feature_names)
        if feature_names is not None
        else _resolve_feature_names(rows)
    )
    bundle = {"features": list(names), "sklearn_version": sklearn.__version__}
    if fit == "phase-log":
        decode_index = names.index("is_decode")
        prefill, decode = [], []
        for row in rows:
            (decode if row[1][decode_index] else prefill).append(row)
        if not prefill or not decode:
            raise ValueError(
                "--fit phase-log requires both prefill and pure decode steps in training"
            )
        bundle["model"] = train_model(
            prefill, loss, seed, log_target=True, feature_names=names
        )
        bundle["decode_model"] = train_model(
            decode, loss, seed, log_target=True, feature_names=names
        )
    else:
        bundle["model"] = train_model(
            rows, loss, seed, log_target=fit == "pooled-log", feature_names=names
        )
    return bundle


def predict_bundle(bundle, features):
    if "decode_model" not in bundle:
        return bundle["model"].predict(features)
    decode = features[:, bundle["features"].index("is_decode")].astype(bool)
    prediction = np.empty(len(features))
    for key, mask in (("model", ~decode), ("decode_model", decode)):
        if mask.any():
            prediction[mask] = bundle[key].predict(features[mask])
    return prediction


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-root",
        action="append",
        required=True,
        help="Collection directory or JSONL file; repeatable.",
    )
    parser.add_argument(
        "--test-data-root",
        action="append",
        default=[],
        help="Independent evaluation data, excluded from fitting; repeatable.",
    )
    parser.add_argument(
        "--out-dir", required=True, help="New or empty output directory."
    )
    parser.add_argument(
        "--forward-modes",
        type=int,
        nargs="+",
        default=[1],
        help="SGLang ForwardMode values; default: EXTEND (1).",
    )
    parser.add_argument(
        "--max-latency",
        type=float,
        default=30.0,
        help="Largest retained latency, in seconds.",
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--loss", choices=("l2", "p50", "both"), default="both")
    parser.add_argument(
        "--fit",
        choices=("pooled", "pooled-log", "phase-log"),
        default="pooled",
        help="Fit raw latency, log latency, or separate log-latency models for prefill and pure decode.",
    )
    parser.add_argument(
        "--feature-schema",
        choices=("v1", "v2"),
        default="v1",
        help=(
            "Batch feature schema: 'v1' (18 pooled features, default) or 'v2' "
            "(24 features with prefill/decode mixed-batch decomposition)."
        ),
    )
    parser.add_argument(
        "--pp-rank",
        type=int,
        default=None,
        help="Pipeline stage rank to train when a collection directory contains multiple PP stages.",
    )
    args = parser.parse_args(argv)
    if not math.isfinite(args.max_latency) or args.max_latency <= 0:
        parser.error("--max-latency must be finite and positive")
    if args.pp_rank is not None and args.pp_rank < 0:
        parser.error("--pp-rank must be non-negative")
    return args


def main(argv=None):
    args = parse_args(argv)
    output = Path(args.out_dir).expanduser()
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError(f"training output directory must be empty: {output}")
    rows, skipped = load_rows(
        args.data_root,
        args.forward_modes,
        args.max_latency,
        feature_schema=args.feature_schema,
        pp_rank=args.pp_rank,
    )
    if not rows:
        raise ValueError(
            f"no usable training rows under {args.data_root}; skipped={skipped}"
        )
    if args.test_data_root:
        test, test_skipped = load_rows(
            args.test_data_root,
            args.forward_modes,
            args.max_latency,
            feature_schema=args.feature_schema,
            pp_rank=args.pp_rank,
        )
        if not test:
            raise ValueError(
                f"no usable test rows under {args.test_data_root}; skipped={test_skipped}"
            )
        if {r[0] for r in rows} & {r[0] for r in test}:
            raise ValueError(
                "training and test roots contain overlapping collection cases"
            )
        train = rows
    else:
        train, test = split_rows(rows, args.seed)
        test_skipped = {}
    if not train or not test:
        raise ValueError(
            "need nonempty training and test data; provide a case with at least two usable rows or --test-data-root"
        )
    if len(train[0][1]) != len(test[0][1]):
        raise ValueError("training and evaluation cases use different feature schemas")
    feature_names = _resolve_feature_names(rows, args.feature_schema)
    output.mkdir(parents=True, exist_ok=True)
    summary = {
        "seed": args.seed,
        "fit": args.fit,
        "feature_schema": args.feature_schema,
        "split": "independent" if args.test_data_root else "within_case_50_50",
        "train_rows": len(train),
        "test_rows": len(test),
        "final_fit_rows": len(rows),
        "skipped": skipped,
        "test_skipped": test_skipped,
        "metrics": {},
    }
    if args.pp_rank is not None:
        summary["pp_rank"] = args.pp_rank
    features, latency = as_arrays(test)
    for loss in ("l2", "p50") if args.loss == "both" else (args.loss,):
        bundle = train_bundle(
            train, loss, args.seed, args.fit, feature_names=feature_names
        )
        errors = np.abs(predict_bundle(bundle, features) - latency)
        summary["metrics"][loss] = {
            "MAE_ms": float(errors.mean() * 1000),
            "MAPE_pct": float((errors / latency).mean() * 100),
        }  # codespell:ignore mape
        if not args.test_data_root:
            bundle = train_bundle(
                rows, loss, args.seed, args.fit, feature_names=feature_names
            )
        with (output / f"latency_model_hgbmono_{loss}.pkl").open("xb") as destination:
            joblib.dump(bundle, destination)
    with (output / "summary.json").open("x") as destination:
        json.dump(summary, destination, indent=2)
        destination.write("\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
