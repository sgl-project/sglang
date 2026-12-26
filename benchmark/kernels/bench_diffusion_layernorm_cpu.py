# SPDX-License-Identifier: Apache-2.0
r"""CPU microbenchmark for diffusion fused normalization kernels and LongLive layout.

Measures the overhead of packing non-contiguous (transposed/strided) activations via
``.contiguous()`` before ``fused_norm_scale_shift_cpu`` and
``fused_scale_residual_norm_scale_shift_cpu``, and compares the LongLive / CausalWan
``PatchEmbed`` + Block 0 normalization entry path before and after emitting contiguous
token-major activations directly via ``PatchEmbed(..., tokens=True)``.

Run:
    python benchmark/kernels/bench_diffusion_layernorm_cpu.py
    OMP_NUM_THREADS=32 numactl --cpunodebind=0 --membind=0 \
        python benchmark/kernels/bench_diffusion_layernorm_cpu.py
"""

from __future__ import annotations

import argparse
import statistics
import time

import msgspec
import torch

from sglang.multimodal_gen.runtime.layers import layernorm
from sglang.multimodal_gen.runtime.layers.layernorm import (
    LayerNormScaleShift,
    ScaleResidualLayerNormScaleShift,
)
from sglang.multimodal_gen.runtime.layers.visual_embedding import PatchEmbed

_DTYPES = {
    "bf16": torch.bfloat16,
    "fp16": torch.float16,
}


class ShapeSpec(msgspec.Struct, frozen=True):
    name: str
    batch_size: int
    num_frames: int
    seq_len: int
    hidden_size: int
    in_channels: int
    latent_h: int
    latent_w: int
    patch_size: tuple[int, int, int] = (1, 2, 2)


SHAPES: dict[str, ShapeSpec] = {
    "longlive-480p": ShapeSpec(
        name="longlive-480p",
        batch_size=1,
        num_frames=8,
        seq_len=3120,
        hidden_size=3072,
        in_channels=48,
        latent_h=30,
        latent_w=52,
    ),
    "longlive-704p": ShapeSpec(
        name="longlive-704p",
        batch_size=1,
        num_frames=8,
        seq_len=7040,
        hidden_size=3072,
        in_channels=48,
        latent_h=44,
        latent_w=80,
    ),
    "wan-480p": ShapeSpec(
        name="wan-480p",
        batch_size=1,
        num_frames=3,
        seq_len=4680,
        hidden_size=1536,
        in_channels=16,
        latent_h=60,
        latent_w=104,
    ),
}


def _make_layout_tensor(
    batch_size: int,
    seq_len: int,
    hidden_size: int,
    dtype: torch.dtype,
    layout: str,
) -> torch.Tensor:
    if layout == "contiguous":
        return torch.randn(batch_size, seq_len, hidden_size, dtype=dtype)
    if layout == "transposed":
        return torch.randn(batch_size, hidden_size, seq_len, dtype=dtype).transpose(
            1, 2
        )
    if layout == "strided":
        return torch.randn(batch_size, seq_len, 2 * hidden_size, dtype=dtype)[..., ::2]
    raise ValueError(f"Unsupported layout: {layout}")


def _bench_ms(fn, warmup: int, iters: int) -> tuple[float, float]:
    for _ in range(warmup):
        fn()
    samples_ms: list[float] = []
    for _ in range(iters):
        t0 = time.perf_counter()
        fn()
        samples_ms.append((time.perf_counter() - t0) * 1000.0)
    return statistics.median(samples_ms), statistics.mean(samples_ms)


def _format_delta(val: float, base: float) -> str:
    delta = val - base
    pct = (delta / base * 100.0) if base > 0 else 0.0
    return f"{delta:+.3f} ms ({pct:+.1f}%)"


@torch.no_grad()
def run_shape_benchmark(
    spec: ShapeSpec,
    dtype: torch.dtype,
    warmup: int,
    iters: int,
) -> None:
    torch.manual_seed(42)
    b, f, l, c = spec.batch_size, spec.num_frames, spec.seq_len, spec.hidden_size
    size_mb = b * l * c * torch.tensor([], dtype=dtype).element_size() / 1e6

    print(
        f"\n=== {spec.name}: shape=[{b}, {l}, {c}], frames={f}, "
        f"dtype={dtype}, tensor={size_mb:.2f} MB ==="
    )

    norm1 = LayerNormScaleShift(
        c, eps=1e-6, elementwise_affine=False, dtype=torch.float32
    )
    res_norm = ScaleResidualLayerNormScaleShift(
        c, eps=1e-6, elementwise_affine=True, dtype=torch.float32
    )
    mod = torch.randn(b, f, 6, c, dtype=torch.float32)
    shift, scale, gate, *_ = mod.chunk(6, dim=2)
    null_shift = null_scale = torch.zeros((1,), dtype=dtype)

    print("\n[1] LayerNormScaleShift.forward_cpu (fused_norm_scale_shift_cpu)")
    print(
        f"{'layout':<14} {'median_ms':>10} {'mean_ms':>10} "
        f"{'contig_ms':>10} {'vs_contiguous':>22}"
    )
    base_norm_med = 0.0
    for layout in ("contiguous", "transposed", "strided"):
        x = _make_layout_tensor(b, l, c, dtype, layout)
        contig_med, _ = _bench_ms(lambda: x.contiguous(), warmup, iters)
        med, mean = _bench_ms(lambda: norm1.forward_cpu(x, shift, scale), warmup, iters)
        if layout == "contiguous":
            base_norm_med = med
            delta_str = "baseline"
        else:
            delta_str = _format_delta(med, base_norm_med)
        print(
            f"{layout:<14} {med:10.3f} {mean:10.3f} {contig_med:10.3f} {delta_str:>22}"
        )

    print(
        "\n[2] ScaleResidualLayerNormScaleShift.forward_cpu "
        "(fused_scale_residual_norm_scale_shift_cpu)"
    )
    print(
        f"{'residual,x layout':<26} {'median_ms':>10} {'mean_ms':>10} "
        f"{'vs_contiguous':>22}"
    )
    base_res_med = 0.0
    for res_layout, x_layout in (
        ("contiguous", "contiguous"),
        ("transposed", "contiguous"),
        ("transposed", "transposed"),
        ("strided", "strided"),
    ):
        residual = _make_layout_tensor(b, l, c, dtype, res_layout)
        x = _make_layout_tensor(b, l, c, dtype, x_layout)
        med, mean = _bench_ms(
            lambda: res_norm.forward_cpu(residual, x, gate, null_shift, null_scale),
            warmup,
            iters,
        )
        label = f"{res_layout},{x_layout}"
        if (res_layout, x_layout) == ("contiguous", "contiguous"):
            base_res_med = med
            delta_str = "baseline"
        else:
            delta_str = _format_delta(med, base_res_med)
        print(f"{label:<26} {med:10.3f} {mean:10.3f} {delta_str:>22}")

    print("\n[3] PatchEmbed + Block 0 norms (norm1 + self_attn_residual_norm)")
    patch_embed = PatchEmbed(
        in_chans=spec.in_channels,
        embed_dim=c,
        patch_size=spec.patch_size,
        flatten=False,
        dtype=dtype,
    )
    latents = torch.randn(
        b, spec.in_channels, f, spec.latent_h, spec.latent_w, dtype=dtype
    )
    attn_out = torch.randn(b, l, c, dtype=dtype)

    def _entry_before():
        h = patch_embed(latents).flatten(2).transpose(1, 2)
        _ = norm1.forward_cpu(h, shift, scale)
        _, _ = res_norm.forward_cpu(h, attn_out, gate, null_shift, null_scale)

    def _entry_after():
        h = patch_embed(latents, tokens=True).contiguous()
        _ = norm1.forward_cpu(h, shift, scale)
        _, _ = res_norm.forward_cpu(h, attn_out, gate, null_shift, null_scale)

    pe_before_med, pe_before_mean = _bench_ms(
        lambda: patch_embed(latents).flatten(2).transpose(1, 2), warmup, iters
    )
    pe_after_med, pe_after_mean = _bench_ms(
        lambda: patch_embed(latents, tokens=True).contiguous(), warmup, iters
    )
    before_med, before_mean = _bench_ms(_entry_before, warmup, iters)
    after_med, after_mean = _bench_ms(_entry_after, warmup, iters)

    print(f"{'path':<36} {'median_ms':>10} {'mean_ms':>10} {'delta':>22}")
    print(
        f"{'PatchEmbed (flatten=False+transpose)':<36} "
        f"{pe_before_med:10.3f} {pe_before_mean:10.3f} {'baseline':>22}"
    )
    print(
        f"{'PatchEmbed (tokens=True+contiguous)':<36} "
        f"{pe_after_med:10.3f} {pe_after_mean:10.3f} "
        f"{_format_delta(pe_after_med, pe_before_med):>22}"
    )
    print(
        f"{'Entry + Block0 norms (before)':<36} "
        f"{before_med:10.3f} {before_mean:10.3f} {'baseline':>22}"
    )
    print(
        f"{'Entry + Block0 norms (after)':<36} "
        f"{after_med:10.3f} {after_mean:10.3f} "
        f"{_format_delta(after_med, before_med):>22}"
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark CPU diffusion fused normalization and LongLive layout."
    )
    parser.add_argument(
        "--shapes",
        nargs="+",
        choices=[*SHAPES.keys(), "all"],
        default=["longlive-480p", "longlive-704p"],
        help="Workload shapes to benchmark.",
    )
    parser.add_argument(
        "--dtype",
        choices=list(_DTYPES.keys()),
        default="bf16",
        help="Activation dtype.",
    )
    parser.add_argument("--warmup", type=int, default=15, help="Warmup iterations.")
    parser.add_argument("--iters", type=int, default=50, help="Timed iterations.")
    parser.add_argument(
        "--threads",
        type=int,
        default=None,
        help="Optional torch.set_num_threads override.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.threads is not None:
        torch.set_num_threads(args.threads)

    for op_name in (
        "fused_norm_scale_shift_cpu",
        "fused_scale_residual_norm_scale_shift_cpu",
    ):
        if not layernorm._has_sgl_kernel_op(op_name):
            raise RuntimeError(
                f"torch.ops.sgl_kernel.{op_name} is required for this CPU benchmark."
            )

    selected = list(SHAPES.keys()) if "all" in args.shapes else args.shapes
    dtype = _DTYPES[args.dtype]
    print(
        f"PyTorch {torch.__version__} | threads={torch.get_num_threads()} | "
        f"dtype={args.dtype} | warmup={args.warmup} | iters={args.iters}"
    )
    for name in selected:
        run_shape_benchmark(SHAPES[name], dtype, args.warmup, args.iters)


if __name__ == "__main__":
    main()
