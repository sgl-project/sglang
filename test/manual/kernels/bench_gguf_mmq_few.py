"""Compare the original dense dispatcher with MMQ-Few on the same CUDA stream.

Pass --base to an unmodified SGLang source tree. Run from the patched checkout.
Use --dispatch to measure the patched runtime including its fallback decisions.
"""

import argparse
import importlib.util
import json
import math
import random
from importlib.metadata import version
from pathlib import Path
from statistics import median

import gguf
import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.ops.gemm.gguf_mmq_few import (
    FORMATS,
    can_use_gguf_mmq_few,
    gguf_mmq_few,
)
from sglang.srt.layers.quantization.gguf import fused_mul_mat_gguf
from sglang.test.kernels.gguf import packed_weight


def load_base(root):
    path = root / "python/sglang/srt/layers/quantization/gguf.py"
    spec = importlib.util.spec_from_file_location("gguf_base", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.fused_mul_mat_gguf


def capture(fn, weights, q, x, samples, refs, stream):
    eager = [fn(a, weights[0], q) for a in samples]
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        y = fn(x, weights[0], q)
        for w in weights[1:]:
            fn(x, w, q)
    errors = []
    for i in (0, 1, 0):
        x.copy_(samples[i])
        graph.replay()
        torch.testing.assert_close(y, eager[i], atol=0, rtol=0)
        ref = refs[i]
        delta = (y.float().cpu() - ref).norm(dim=1)
        errors.append((delta / ref.norm(dim=1)).max().item())
    x.zero_()
    graph.replay()
    if y.count_nonzero().item():
        raise ValueError("nonzero output for zero input")
    x.copy_(samples[0])
    return (graph, y), max(errors)


def measure(q, n, k, ops, stream, seed, dtype):
    raw = packed_weight(q, n, k, seed)
    ref = torch.from_numpy(gguf.dequantize(raw, q))
    gen = torch.Generator().manual_seed(seed)
    inputs = [torch.randn(24, k, generator=gen, dtype=dtype) for _ in range(2)]
    inputs[0][0, :32] = 0
    refs = [a.float() @ ref.T for a in inputs]
    inputs = [a.cuda() for a in inputs]
    # Rotate independent storage through at least three L2 capacities per graph.
    count = max(4, math.ceil(3 * current_arch().l2_cache_bytes / raw.nbytes))
    weights = [torch.from_numpy(raw).cuda()]
    weights.extend(weights[0].clone() for _ in range(count - 1))
    for m in range(2, 25):
        x = inputs[0][:m].clone()
        graphs, errors = {}, {}
        for name, fn in ops.items():
            graphs[name], errors[name] = capture(
                fn,
                weights,
                q,
                x,
                [a[:m] for a in inputs],
                [r[:m] for r in refs],
                stream,
            )
        uses_few = ops["new"] is gguf_mmq_few or can_use_gguf_mmq_few(x, weights[0], q)
        expected = gguf_mmq_few if uses_few else ops["base"]
        torch.testing.assert_close(
            ops["new"](x, weights[0], q), expected(x, weights[0], q), atol=0, rtol=0
        )
        rng = random.Random(seed + m)
        times = {name: [] for name in ops}
        for i in range(11):
            order = list(ops)
            rng.shuffle(order)
            for name in order:
                start, end = (
                    torch.cuda.Event(enable_timing=True),
                    torch.cuda.Event(enable_timing=True),
                )
                start.record()
                for _ in range(5):
                    graphs[name][0].replay()
                end.record()
                end.synchronize()
                if i >= 2:
                    times[name].append(start.elapsed_time(end) * 1000 / (5 * count))
        ratios = [a / b for a, b in zip(times["base"], times["new"])]
        yield dict(
            q=q.name,
            uses_few=uses_few,
            n=n,
            k=k,
            m=m,
            weights=count,
            bytes=raw.nbytes,
            max_rel_l2=errors,
            samples_us=times,
            ratio=median(ratios),
            wins=sum(r > 1 for r in ratios),
        )


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True, type=Path)
    parser.add_argument("--dispatch", action="store_true")
    parser.add_argument("--seed", type=int, default=31533)
    parser.add_argument(
        "--dtype", choices=["float16", "bfloat16", "float32"], default="bfloat16"
    )
    args = parser.parse_args()
    ops = {
        "base": load_base(args.base),
        "new": fused_mul_mat_gguf if args.dispatch else gguf_mmq_few,
    }
    print(
        json.dumps(
            dict(
                gpu=current_arch().name,
                torch=torch.__version__,
                kernel=version("sglang-kernel"),
                gguf=version("gguf"),
                seed=args.seed,
                dtype=args.dtype,
                dispatch=args.dispatch,
            )
        ),
        flush=True,
    )
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.default_stream())
    with torch.cuda.stream(stream):
        for q in FORMATS:
            for n, k in ((1024, 4096), (4096, 4096), (6144, 2048), (2048, 2560)):
                for result in measure(
                    q, n, k, ops, stream, args.seed, getattr(torch, args.dtype)
                ):
                    print(json.dumps(result, allow_nan=False), flush=True)
    stream.synchronize()


if __name__ == "__main__":
    main()
