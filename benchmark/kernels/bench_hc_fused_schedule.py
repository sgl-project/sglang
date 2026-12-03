"""Matched upstream-main versus automatic HC scheduling on gfx950.

Run from a checkout with PYTHONPATH=python. The baseline is read from the exact
Git commit, never from an installed engine. Times describe HC sites, not a model.
"""

import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

from sglang.kernels.ops.gemm import hc_fused_flydsl as candidate


def git(root, *args):
    return subprocess.check_output(["git", "-C", str(root), *args])


def exact(actual, expected):
    for a, b in zip(actual, expected):
        assert a.dtype == b.dtype and a.shape == b.shape
        assert torch.equal(a.view(torch.uint8), b.view(torch.uint8))


def prepare_graph(fn, repeats):
    for _ in range(20):
        fn()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        for _ in range(repeats):
            outputs = fn()
    # Detect an empty capture before accepting any timing.
    for value in outputs:
        value.fill_(float("nan"))
    graph.replay()
    torch.cuda.synchronize()
    exact(outputs, fn())
    for _ in range(3):
        graph.replay()
    torch.cuda.synchronize()
    return graph


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-sha", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--rows",
        type=int,
        nargs="+",
        default=[63, 64, 65, 79, 80, 81, 96, 111, 112, 113, 128],
    )
    parser.add_argument("--seed", type=int, default=3000)
    parser.add_argument("--repeats", type=int, default=50)
    parser.add_argument("--samples", type=int, default=9)
    parser.add_argument("--layers", type=int, default=16)
    parser.add_argument(
        "--arm-order",
        nargs=3,
        choices=["main", "main_repeat", "automatic"],
        default=["main", "main_repeat", "automatic"],
    )
    args = parser.parse_args()
    if set(args.arm_order) != {"main", "main_repeat", "automatic"}:
        parser.error("arm-order must include each of the three versions once")
    if not args.rows or any(not 1 <= m <= 128 for m in args.rows):
        parser.error("rows must be between 1 and 128")
    if min(args.repeats, args.samples, args.layers) < 1:
        parser.error("repeats, samples and layers must be positive")
    if not torch.cuda.is_available() or torch.version.hip is None:
        parser.error("requires ROCm gfx950")
    arch = torch.cuda.get_device_properties().gcnArchName.split(":")[0]
    if arch != "gfx950":
        parser.error("requires gfx950")
    root = Path(__file__).resolve().parents[2]
    module_path = "python/sglang/kernels/ops/gemm/hc_fused_flydsl.py"
    assert Path(candidate.__file__).resolve() == root / module_path, (
        "use PYTHONPATH=python"
    )
    baseline_sha = (
        git(root, "rev-parse", f"{args.baseline_sha}^{{commit}}").decode().strip()
    )
    baseline_source = git(root, "show", f"{baseline_sha}:{module_path}")
    candidate_source = (root / module_path).read_bytes()
    metadata = {
        "baseline_sha": baseline_sha,
        "candidate_head": git(root, "rev-parse", "HEAD").decode().strip(),
        "baseline_module_sha256": hashlib.sha256(baseline_source).hexdigest(),
        "candidate_module_sha256": hashlib.sha256(candidate_source).hexdigest(),
        "candidate_git_status": git(root, "status", "--short").decode(),
        "gpu": torch.cuda.get_device_name(),
        "arch": arch,
        "torch": torch.__version__,
        "hip": torch.version.hip,
        "python": sys.version,
        "seed": args.seed,
        "layers": args.layers,
        "repeats": args.repeats,
        "samples": args.samples,
        "geometry": {"k": 10240, "r": 320, "hc": 4, "inject": 4, "dtype": "bfloat16"},
        "scope": "16 distinct-weight mix+combine sites by default; not served model performance",
        "arm_order": args.arm_order,
    }
    for package in ("flydsl", "amd-aiter", "triton"):
        metadata[package] = importlib.metadata.version(package)
    records = []
    with tempfile.TemporaryDirectory(prefix="hc-baseline-") as directory:
        path = Path(directory) / "hc_baseline.py"
        path.write_bytes(baseline_source)
        spec = importlib.util.spec_from_file_location("hc_schedule_baseline", path)
        baseline = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = baseline
        spec.loader.exec_module(baseline)
        generator = torch.Generator(device="cuda").manual_seed(args.seed)

        def random(*shape):
            return (
                torch.randn(shape, device="cuda", generator=generator) * 0.02
            ).bfloat16()

        weights = [
            baseline.HcFusedWeights(
                random(320, 10240),
                random(10240, 320),
                random(4, 10240),
                random(10240),
                1e-6,
            )
            for _ in range(args.layers)
        ]
        for rows in args.rows:
            h = random(rows, 10240)
            y = random(rows, 2560)
            original = h.clone()
            provided_ss = h.float().reshape(rows, 20, 512).square().sum(-1)
            for source in ("internal", "provided"):
                ss = provided_ss if source == "provided" else None

                def site(mod, weight):
                    mixed, gates = mod.hc_fused_mix(h, weight, ss)
                    combined, next_ss = mod.hc_apply_inject(h, y, gates)
                    return mixed, gates, combined, next_ss

                for weight in weights:
                    exact(site(candidate, weight), site(baseline, weight))
                graphs = {}
                # A/A gives a baseline noise control under the same protocol.
                modules = {
                    "main": baseline,
                    "main_repeat": baseline,
                    "automatic": candidate,
                }
                for arm in args.arm_order:
                    mod = modules[arm]

                    def fn(mod=mod):
                        for weight in weights:
                            outputs = site(mod, weight)
                        return outputs

                    graphs[arm] = prepare_graph(fn, args.repeats)
                samples = {arm: [] for arm in graphs}
                order = list(graphs)
                for sample in range(args.samples):
                    for arm in order if sample % 2 == 0 else list(reversed(order)):
                        start = torch.cuda.Event(enable_timing=True)
                        end = torch.cuda.Event(enable_timing=True)
                        start.record()
                        graphs[arm].replay()
                        end.record()
                        end.synchronize()
                        samples[arm].append(
                            start.elapsed_time(end)
                            * 1000
                            / (args.repeats * args.layers)
                        )
                assert torch.equal(h.view(torch.uint8), original.view(torch.uint8))
                record = {
                    "rows": rows,
                    "sumsq": source,
                    "schedule": candidate._select_load_ahead(
                        rows, 10240, 320, 4, torch.bfloat16, ss is not None
                    ),
                    "stats": {
                        arm: {
                            "samples_us": values,
                            "median_us": statistics.median(values),
                        }
                        for arm, values in samples.items()
                    },
                    "bitwise_eager_and_graph": True,
                    "input_unchanged": True,
                }
                records.append(record)
                args.output.parent.mkdir(parents=True, exist_ok=True)
                args.output.write_text(
                    json.dumps({"metadata": metadata, "records": records}, indent=2)
                    + "\n"
                )
                print(json.dumps(record), flush=True)
                del graphs


if __name__ == "__main__":
    main()
