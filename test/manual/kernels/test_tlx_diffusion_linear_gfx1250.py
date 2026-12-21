"""Vendored uTLX bridge: eager, HIP graphs and torch.compile on gfx1250."""

import argparse
import csv
import gc
import importlib.metadata
import json
import statistics
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from sglang.kernels.ops.gemm import tlx
from sglang.multimodal_gen.runtime.layers import linear
from sglang.test.test_utils import CustomTestCase


@unittest.skipUnless(
    torch.version.hip and torch.cuda.is_available(), "ROCm GPU required"
)
class TestTlxDiffusionLinear(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        if "gfx1250" not in torch.cuda.get_device_properties(0).gcnArchName:
            raise unittest.SkipTest("gfx1250 required")
        from sglang.kernels.ops.gemm.tlx_mm_gfx1250 import mm  # noqa: F401

    @torch.no_grad()
    def test_eager_graph_and_compile(self):
        for shape in ((512, 6144, 6144), (4112, 6144, 24576)):
            with self.subTest(shape=shape):
                self.check_shape(*shape)

    def check_shape(self, m, n, k):
        x = torch.randn((1, m, k), device="cuda", dtype=torch.bfloat16)
        weight = torch.randn((n, k), device="cuda", dtype=x.dtype)
        with patch.object(linear, "_USE_TLX_GEMM", True):

            def call():
                return linear.apply_unquantized_linear(x, weight)

            out = call()
            another = call()
            self.assertNotEqual(out.data_ptr(), another.data_ptr())
            torch.testing.assert_close(out, another, atol=0, rtol=0)
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                call()
            torch.cuda.current_stream().wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                captured = call()
            captured.fill_(float("nan"))
            x.mul_(0.5)
            weight.mul_(0.5)
            graph.replay()
            torch.cuda.synchronize()
            torch.testing.assert_close(captured, call(), atol=0, rtol=0)
            compiled = torch.compile(
                linear.apply_unquantized_linear, fullgraph=True, mode="reduce-overhead"
            )
            for _ in range(3):
                torch.testing.assert_close(compiled(x, weight), call(), atol=0, rtol=0)
            reference = x.float() @ weight.T.float()
            error = captured.float() - reference
            self.assertTrue(torch.isfinite(captured).all())
            self.assertLessEqual(
                float(error.square().mean().sqrt() / reference.square().mean().sqrt()),
                0.008,
            )


# M, N, K, calls per transformer forward at batch 1 and 1280x720.
FLUX2_GEMMS = {
    "single_input": (4112, 55296, 6144, 48),
    "single_output": (4112, 6144, 24576, 48),
    "image_ff_input": (3600, 36864, 6144, 8),
    "image_qkvo": (3600, 6144, 6144, 32),
    "image_ff_output": (3600, 6144, 18432, 8),
    "text_qkvo": (512, 6144, 6144, 32),
    "text_ff_output": (512, 6144, 18432, 8),
    "text_ff_input": (512, 36864, 6144, 8),
    "context_embed": (512, 6144, 15360, 1),
    "final_projection": (3600, 128, 6144, 1),
}


def check_result(out, reference):
    error = out.float() - reference
    nrmse = float(error.square().mean().sqrt() / reference.square().mean().sqrt())
    peak = float(error.abs().max() / reference.abs().max())
    assert bool(torch.isfinite(out).all()) and nrmse <= 0.008 and peak <= 0.02
    return {"nrmse": nrmse, "scaled_peak": peak}


def capture_calls(fn):
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        outputs = [fn() for _ in range(5)]
    for output in outputs:
        output.fill_(float("nan"))
    for _ in range(7):
        graph.replay()
    torch.cuda.synchronize()
    return graph, outputs


def benchmark_shape(name, trial):
    m, n, k, calls = FLUX2_GEMMS[name]
    torch.manual_seed(42)
    x = torch.randn((m, k), device="cuda", dtype=torch.bfloat16)
    weight = torch.randn((n, k), device=x.device, dtype=x.dtype)
    assert linear._tdm_gemm_supported(x, weight, None)
    assert tlx.gfx1250_mm_supported(x, weight)
    funcs = {
        "aiter": lambda: linear.apply_unquantized_linear(x, weight),
        "tlx": lambda: tlx.linear(x, weight, use_gfx1250=True),
    }
    order = list(funcs) if trial % 2 == 0 else list(reversed(funcs))
    # Verify that the native bridge actually calls AITER, without timing a mock.
    with patch.object(
        linear, "_flydsl_tdm_gemm", wraps=linear._flydsl_tdm_gemm
    ) as native:
        eager = {provider: funcs[provider]() for provider in order}
        assert native.called, "The native AITER route was not exercised"
    reference = x.float() @ weight.T.float()
    rows = torch.tensor([0, m - 17, m - 16, m - 1], device=x.device)
    cols = torch.tensor([0, n // 2, n - 1], device=x.device)
    expected = x[rows].cpu().double() @ weight[cols].cpu().double().T
    torch.testing.assert_close(
        reference[rows][:, cols].cpu().double(), expected, atol=0.02, rtol=1e-4
    )
    correctness = {}
    for provider, out in eager.items():
        correctness[provider] = check_result(out, reference)
        correctness[provider]["tail"] = check_result(out[-16:], reference[-16:])
        torch.testing.assert_close(
            out[rows][:, cols].cpu().double(), expected, atol=0.02, rtol=0.008
        )
    graphs = {provider: capture_calls(funcs[provider]) for provider in order}
    for provider, (_, outputs) in graphs.items():
        for out in outputs:
            check_result(out, reference)
            check_result(out[-16:], reference[-16:])
            assert torch.equal(out, eager[provider]), "Graph replay changed the result"
    samples = {provider: [] for provider in order}
    start, end = (
        torch.cuda.Event(enable_timing=True),
        torch.cuda.Event(enable_timing=True),
    )
    for sample in range(21):
        for provider in order if sample % 2 == 0 else order[::-1]:
            start.record()
            graphs[provider][0].replay()
            end.record()
            end.synchronize()
            samples[provider].append(start.elapsed_time(end) * 1000 / 5)
    # Check replay with new inputs and poisoned outputs before accepting timings.
    x.mul_(0.5)
    weight.mul_(0.5)
    reference = x.float() @ weight.T.float()
    for graph, outputs in graphs.values():
        for out in outputs:
            out.fill_(float("nan"))
        graph.replay()
    torch.cuda.synchronize()
    for provider, (_, outputs) in graphs.items():
        for out in outputs:
            check_result(out, reference)
            check_result(out[-16:], reference[-16:])
        assert torch.equal(outputs[-1], funcs[provider]()), (
            "Changed-input replay failed"
        )
    medians = {
        provider: statistics.median(values) for provider, values in samples.items()
    }
    return {
        "name": name,
        "shape": f"{m}x{n}x{k}",
        "calls_per_forward": calls,
        "aiter_us": medians["aiter"],
        "tlx_us": medians["tlx"],
        "speedup": medians["aiter"] / medians["tlx"],
        "correctness": correctness,
        "graph_correctness": "passed, including poisoned outputs and changed inputs",
        "samples_us": samples,
    }


@torch.no_grad()
def benchmark():
    parser = argparse.ArgumentParser(
        description="Correctness-gated hot-graph FLUX.2 GEMM comparison"
    )
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument(
        "--trial",
        type=int,
        default=0,
        help="Odd trials reverse shape and provider order",
    )
    parser.add_argument(
        "--expected-bdf", required=True, help="PCI address of the verified idle GPU"
    )
    parser.add_argument(
        "--output", type=Path, required=True, help="JSON output; CSV uses the same stem"
    )
    args = parser.parse_args()
    assert torch.version.hip and torch.cuda.is_available(), "ROCm GPU required"
    props = torch.cuda.get_device_properties(0)
    bdf = (
        f"{props.pci_domain_id:04x}:{props.pci_bus_id:02x}:{props.pci_device_id:02x}.0"
    )
    assert bdf.lower() == args.expected_bdf.lower(), (bdf, args.expected_bdf)
    assert (
        props.gcnArchName.split(":")[0] == "gfx1250"
        and props.multi_processor_count == 256
    )
    assert not linear._USE_TLX_GEMM, (
        "Set SGLANG_USE_TLX_GEMM=0; the benchmark selects both providers"
    )
    assert linear.USE_AITER_GFX1250 and linear._USE_FLYDSL_TDM_GEMM
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    report = {
        "status": "running",
        "trial": args.trial,
        "gpu": props.name,
        "bdf": bdf,
        "processors": props.multi_processor_count,
        "torch": torch.__version__,
        "hip": torch.version.hip,
        "versions": {
            name: importlib.metadata.version(name)
            for name in ("triton", "triton-utlx", "amd-aiter", "flydsl")
        },
        "timing": "21 alternating samples of five fresh-output calls per hot graph; all GEMM kernels included",
        "rows": [],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)

    def save():
        args.output.write_text(json.dumps(report, indent=2) + "\n")

    save()
    names = list(FLUX2_GEMMS)
    for name in names if args.trial % 2 == 0 else names[::-1]:
        row = benchmark_shape(name, args.trial)
        report["rows"].append(row)
        save()
        print(
            f"{name}: TLX {row['tlx_us']:.2f} us, AITER {row['aiter_us']:.2f} us, {row['speedup']:.3f}x",
            flush=True,
        )
        gc.collect()
        torch.cuda.empty_cache()
    report["weighted_ms"] = {
        provider: sum(
            row[f"{provider}_us"] * row["calls_per_forward"] / 1000
            for row in report["rows"]
        )
        for provider in ("aiter", "tlx")
    }
    report["status"] = "passed"
    save()
    columns = ["name", "shape", "calls_per_forward", "tlx_us", "aiter_us", "speedup"]
    with args.output.with_suffix(".csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(report["rows"])
    print("Invocation-weighted milliseconds:", report["weighted_ms"])


if __name__ == "__main__":
    if "--benchmark" in sys.argv:
        benchmark()
    else:
        unittest.main()
