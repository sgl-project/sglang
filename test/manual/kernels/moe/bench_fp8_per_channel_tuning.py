# SPDX-License-Identifier: Apache-2.0
"""Manually compare heuristic and tuned Triton FP8 per-channel MoE tiles.

This synthetic kernel microbenchmark is not an end-to-end serving benchmark; a
kernel ratio is not an automatic end-to-end speedup. This CLI's existence is not
evidence that the new reproducer has already been run.

Example (ROOT contains configs/triton_<version>/):
    python test/manual/kernels/moe/bench_fp8_per_channel_tuning.py \
        --config-dir python/sglang/srt/layers/moe/moe_runner/triton_utils

No checkpoint, inference server, Ray worker, or network access is used.
"""

import argparse
import json
import os
import statistics
from contextlib import contextmanager
from pathlib import Path

import torch
import triton

from sglang.srt.layers.moe.moe_runner import MoeRunnerConfig
from sglang.srt.layers.moe.moe_runner.triton_utils import (
    fused_moe_triton_config as config_module,
)
from sglang.srt.layers.moe.moe_runner.triton_utils import override_config
from sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe import fused_moe
from sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe_triton_config import (
    get_config_file_name,
    get_default_config,
    get_moe_configs,
)
from sglang.srt.layers.moe.topk import StandardTopKOutput, TopKConfig, select_experts
from sglang.srt.runtime_context import get_context

E, N, K, TOP_K = 256, 512, 2048, 8
M_LOOKUP = (1, 16, 256, 768)
QUANT_DTYPE = "fp8_w8a8"
CONFIG_ENV = "SGLANG_MOE_CONFIG_DIR"
TILE_KEYS = (
    "BLOCK_SIZE_M",
    "BLOCK_SIZE_N",
    "BLOCK_SIZE_K",
    "GROUP_SIZE_M",
    "num_warps",
    "num_stages",
)


@contextmanager
def _profile_scope(root):
    previous = os.environ.get(CONFIG_ENV)
    os.environ[CONFIG_ENV] = str(root)
    get_moe_configs.cache_clear()
    try:
        yield
    finally:
        if previous is None:
            os.environ.pop(CONFIG_ENV, None)
        else:
            os.environ[CONFIG_ENV] = previous
        get_moe_configs.cache_clear()


@contextmanager
def _heuristic_scope(config):
    """Bypass file lookup and restore override/cache state even on failure."""
    get_moe_configs.cache_clear()
    manager = override_config(config)
    manager.__enter__()
    try:
        yield
    finally:
        try:
            # Avoid injecting an exception into the production generator: its
            # post-yield restoration would otherwise be skipped on failure.
            manager.__exit__(None, None, None)
        finally:
            get_moe_configs.cache_clear()


def _load_profiles(root):
    if not root.is_dir():
        raise FileNotFoundError(f"MoE config root is not a directory: {root}")
    version_dir = f"triton_{triton.__version__.replace('.', '_')}"
    paths = {}
    for kind, down in (("up", False), ("down", True)):
        filename = get_config_file_name(
            E, N, QUANT_DTYPE, None, per_channel_quant=True, down_moe=down
        )
        path = root / "configs" / version_dir / filename
        if not path.is_file():
            raise FileNotFoundError(
                f"Missing {kind} profile for device {torch.cuda.get_device_name()!r}, "
                f"Triton {triton.__version__}, E={E}, N={N}: {path}. "
                "Refusing to substitute the production heuristic."
            )
        paths[kind] = str(path)

    profiles = {}
    with _profile_scope(root):
        for kind, down in (("up", False), ("down", True)):
            data = get_moe_configs(
                E,
                N,
                QUANT_DTYPE,
                0,
                0,
                per_channel_quant=True,
                down_moe=down,
            )
            if not data:
                raise ValueError(f"Unable to load tuned {kind} data from {paths[kind]}")
            missing = sorted(set(M_LOOKUP) - set(data))
            if missing:
                raise ValueError(f"{paths[kind]} lacks M entries: {missing}")
            for m in M_LOOKUP:
                config = data[m]
                if any(
                    not isinstance(config.get(key), int) or config[key] <= 0
                    for key in TILE_KEYS
                ):
                    raise ValueError(f"{paths[kind]} M={m} has invalid tiles: {config}")
            profiles[kind] = {m: dict(config) for m, config in data.items()}
    return profiles, paths


def _synthetic_weights(generator, device):
    w1 = torch.randn(
        (E, 2 * N, K), dtype=torch.float16, device=device, generator=generator
    ).to(torch.float8_e4m3fn)
    w2 = torch.randn(
        (E, K, N), dtype=torch.float16, device=device, generator=generator
    ).to(torch.float8_e4m3fn)

    # Production channel layouts are [E, output_channels, 1]. Positive static
    # activation scalars retain the prototype's comparable fused_moe call.
    def positive(shape):
        return 0.005 + 0.01 * torch.rand(
            shape, dtype=torch.float32, device=device, generator=generator
        )

    return {
        "w1": w1,
        "w2": w2,
        "w1_scale": positive((E, 2 * N, 1)),
        "w2_scale": positive((E, K, 1)),
        "a1_scale": torch.tensor([0.01], dtype=torch.float32, device=device),
        "a2_scale": torch.tensor([0.005], dtype=torch.float32, device=device),
    }


def _make_case(m, repeat, shared, generator, device):
    case = dict(shared)
    case["x"] = 0.25 * torch.randn(
        (m, K), dtype=torch.bfloat16, device=device, generator=generator
    )
    case["gating"] = torch.randn(
        (repeat, m, E), dtype=torch.float32, device=device, generator=generator
    )
    case["topk_config"] = TopKConfig(top_k=TOP_K, renormalize=True)
    case["routing"] = select_experts(case["x"], case["gating"][0], case["topk_config"])
    return case


def _clone_routing(routing):
    return StandardTopKOutput(*(tensor.clone() for tensor in routing))


def _run_moe(case, hidden, routing):
    # Weights are read-only; hidden/routing are fresh because this call is inplace.
    return fused_moe(
        hidden,
        case["w1"],
        case["w2"],
        routing,
        moe_runner_config=MoeRunnerConfig(inplace=True),
        use_fp8_w8a8=True,
        w1_scale=case["w1_scale"],
        w2_scale=case["w2_scale"],
        a1_scale=case["a1_scale"],
        a2_scale=case["a2_scale"],
        per_channel_quant=True,
        block_shape=None,
    )


def _check_accuracy(m, reference, tuned, max_difference):
    expected = (m, K)
    if reference.shape != expected or tuned.shape != expected:
        raise RuntimeError(
            f"M={m} output shapes {tuple(reference.shape)} and {tuple(tuned.shape)}; "
            f"expected {expected}"
        )
    for name, output in (("baseline", reference), ("tuned", tuned)):
        if not torch.isfinite(output).all().item():
            raise RuntimeError(f"M={m} {name} output contains NaN or infinity")
    reference, tuned = reference.float(), tuned.float()
    denominator = reference.norm()
    if denominator.item() == 0:
        raise RuntimeError(f"M={m} baseline output has zero L2 norm")
    difference = ((tuned - reference).norm() / denominator).item()
    if difference > max_difference:
        raise RuntimeError(
            f"M={m} normalized L2 difference {difference:.6g} exceeds {max_difference:.6g}"
        )
    return {
        "shape": list(reference.shape),
        "both_finite": True,
        "normalized_l2_difference": difference,
        "max_allowed_normalized_l2_difference": max_difference,
        "bitwise_identity_required": False,
    }


def _measure(case, repeat, warmup, graph_ops):
    hidden = case["x"].clone()
    routing = _clone_routing(case["routing"])

    def run():
        _run_moe(case, hidden, routing)

    def prepare(i):
        selected = select_experts(hidden, case["gating"][i], case["topk_config"])
        for destination, source in zip(routing, selected):
            destination.copy_(source)

    run()  # JIT compilation and eager warmup.
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    try:
        with torch.cuda.graph(graph):
            for _ in range(graph_ops):
                run()
        torch.cuda.synchronize()
        for _ in range(warmup):
            graph.replay()
        torch.cuda.synchronize()
        # Keep the measurement graph unchanged across both configurations;
        # CUDA events below measure only the repeated fused-MoE calls.
        starts = [torch.cuda.Event(enable_timing=True) for _ in range(repeat)]
        ends = [torch.cuda.Event(enable_timing=True) for _ in range(repeat)]
        for i in range(repeat):
            prepare(i)
            starts[i].record()
            graph.replay()
            ends[i].record()
        torch.cuda.synchronize()
        graph_ms = [start.elapsed_time(end) for start, end in zip(starts, ends)]
        samples_us = [elapsed * 1000 / graph_ops for elapsed in graph_ms]
        return {
            "raw_graph_samples_ms": graph_ms,
            "samples_us_per_fused_moe": samples_us,
            "mean_us": statistics.fmean(samples_us),
            "median_us": statistics.median(samples_us),
        }
    finally:
        try:
            graph.reset()
        finally:
            torch.cuda.synchronize()


def _selected(profile, m):
    return dict(profile[min(profile, key=lambda key: abs(key - m))])


def _parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config-dir",
        type=Path,
        help=f"Root containing configs/triton_<version>/ (default: ${CONFIG_ENV} "
        "or production triton_utils)",
    )
    parser.add_argument("--repeat", type=int, default=5, help="Graph samples (>=3)")
    parser.add_argument("--warmup", type=int, default=5, help="Graph warmup replays")
    parser.add_argument("--graph-ops", type=int, default=10, help="Calls per graph")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-normalized-diff", type=float, default=0.05)
    parser.add_argument("--output", type=Path, help="New JSON file; never overwritten")
    args = parser.parse_args()
    if args.repeat < 3:
        parser.error("--repeat must be at least 3")
    if args.warmup < 0 or args.graph_ops <= 0:
        parser.error("--warmup must be nonnegative and --graph-ops must be positive")
    if args.max_normalized_diff <= 0:
        parser.error("--max-normalized-diff must be positive")
    if args.output is not None and args.output.exists():
        parser.error(f"Refusing to overwrite existing output: {args.output}")
    return args


def main():
    args = _parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("This benchmark requires an NVIDIA CUDA GPU")
    device = torch.device("cuda", torch.cuda.current_device())
    default_root = Path(config_module.__file__).resolve().parent
    root = Path(args.config_dir or os.environ.get(CONFIG_ENV, default_root))
    root = root.expanduser().resolve()
    generator = torch.Generator(device=device).manual_seed(args.seed)
    results = []

    with get_context().override_server_args(model_path="dummy", tp_size=1, ep_size=1):
        profiles, profile_paths = _load_profiles(root)
        shared = _synthetic_weights(generator, device)
        for m in M_LOOKUP:
            case = _make_case(m, args.repeat, shared, generator, device)
            baseline_config = get_default_config(
                m, E, N, K, TOP_K, QUANT_DTYPE, False, None
            )
            with _heuristic_scope(baseline_config):
                reference = _run_moe(
                    case, case["x"].clone(), _clone_routing(case["routing"])
                )
            with _profile_scope(root):
                tuned = _run_moe(
                    case, case["x"].clone(), _clone_routing(case["routing"])
                )
            accuracy = _check_accuracy(m, reference, tuned, args.max_normalized_diff)
            with _heuristic_scope(baseline_config):
                baseline_time = _measure(case, args.repeat, args.warmup, args.graph_ops)
            with _profile_scope(root):
                tuned_time = _measure(case, args.repeat, args.warmup, args.graph_ops)
            baseline_median, tuned_median = (
                baseline_time["median_us"],
                tuned_time["median_us"],
            )
            up_config = _selected(profiles["up"], m)
            down_config = _selected(profiles["down"], m)
            # Both projections share one moe_align_block_size sort, so the
            # down config uses the up config's BLOCK_SIZE_M.
            down_config["BLOCK_SIZE_M"] = up_config["BLOCK_SIZE_M"]
            results.append(
                {
                    "M": m,
                    "configs": {
                        "baseline_heuristic": baseline_config,
                        "tuned_up": up_config,
                        "tuned_down_effective": down_config,
                    },
                    "accuracy": accuracy,
                    "baseline": baseline_time,
                    "tuned": tuned_time,
                    "comparison": {
                        "basis": "ratio of independent medians",
                        "median_speedup_x": baseline_median / tuned_median,
                        "median_latency_reduction_pct": 100
                        * (1 - tuned_median / baseline_median),
                    },
                }
            )

    report = {
        "environment": {
            "device": torch.cuda.get_device_name(device),
            "torch": torch.__version__,
            "triton": triton.__version__,
            "cuda_runtime": torch.version.cuda,
        },
        "simulation": {
            "synthetic_inputs": True,
            "seed": args.seed,
            "shape": {"M": list(M_LOOKUP), "E": E, "N": N, "K": K, "top_k": TOP_K},
            "input_dtype": "torch.bfloat16",
            "weight_dtype": "torch.float8_e4m3fn",
            "config_dtype": QUANT_DTYPE,
            "per_channel_quant": True,
            "positive_weight_scales": [0.005, 0.015],
            "positive_activation_scales": [0.01, 0.005],
            "uniform_experts_env": os.environ.get("SGLANG_SIMULATE_UNIFORM_EXPERTS"),
            "round_robin_experts_env": os.environ.get(
                "SGLANG_SIMULATE_ROUND_ROBIN_EXPERTS"
            ),
        },
        "timing": {
            "repeat": args.repeat,
            "graph_ops": args.graph_ops,
            "eager_warmup_calls": 1,
            "graph_warmup_replays": args.warmup,
            "method": "production-style CUDA events around graph replay",
        },
        "profiles": {"root": str(root), "files": profile_paths},
        "notes": [
            "Baseline: get_default_config via override_config; tuned: normal up/down lookup.",
            "Kernel microbenchmark ratios are not automatic end-to-end speedups.",
        ],
        "results": results,
    }
    encoded = json.dumps(report, indent=2) + "\n"
    if args.output is None:
        print(encoded, end="")
    else:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf-8") as output:
            output.write(encoded)


if __name__ == "__main__":
    main()
