"""7-path SM90 microbenchmark isolating GEMM backend vs fused UE8M0 TMA quant.

Paths compared on identical FP8 E4M3FN weights and FP32 128x128 block scales:
- D1: Reference UE8M0 quant + Native DeepGEMM (baseline)
- F0: FlashInfer hybrid wrapper without explicit UE8M0 preservation (reference only)
- F1: Reference UE8M0 quant + TMA reorder + FlashInfer DeepGEMM
- O1: Fused UE8M0 TMA quant + FlashInfer DeepGEMM (full proposed fast path)
- O2: Fused UE8M0 TMA quant + Native DeepGEMM
- DG_GEMM_ONLY: Pure Native DeepGEMM on pre-quantized `(q_fixed, st_fixed)`
- FI_GEMM_ONLY: Pure FlashInfer DeepGEMM on pre-quantized `(q_fixed, st_fixed)`

Supports cold-L2 (default, flushing L2 before each timed eager/single-graph call
and rotating distinct tensor copies across unrolled CUDA Graph steps so the
working set exceeds Hopper L2) as well as explicit hot-L2 comparison
(`--cache-mode`).
Exits non-zero if any required path (`D1`, `O2`, or `F1`/`O1`/`DG_GEMM_ONLY`/
`FI_GEMM_ONLY` for `1 <= M < 32`) fails eager or graph bit-exactness against D1.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import random
import statistics
import sys
from pathlib import Path

import torch

_DEFAULT_L2_FLUSH_MB = 256


def _import_quant():
    upstream_mod = "sglang.kernels.ops.quantization.fp8_ue8m0_sm90"
    try:
        return importlib.import_module(upstream_mod)
    except ModuleNotFoundError as exc:
        if not exc.name or not (
            upstream_mod == exc.name or upstream_mod.startswith(exc.name + ".")
        ):
            raise
    if __package__:
        return importlib.import_module(".fp8_ue8m0_sm90", __package__)
    here = str(Path(__file__).resolve().parent)
    if here not in sys.path:
        sys.path.insert(0, here)
    return importlib.import_module("fp8_ue8m0_sm90")


_quant_mod = _import_quant()
per_token_group_quant_fp8_ue8m0_tma = _quant_mod.per_token_group_quant_fp8_ue8m0_tma


def _file_sha256(path: str | None) -> str | None:
    if not path:
        return None
    p = Path(path)
    if not p.is_file():
        return None
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _make_l2_flush_buffer(dev: torch.device, flush_mb: int) -> torch.Tensor | None:
    if flush_mb <= 0:
        return None
    return torch.empty((flush_mb * 1024 * 1024 // 4,), device=dev, dtype=torch.int32)


def _flush_l2(buf: torch.Tensor | None) -> None:
    if buf is not None:
        buf.zero_()


def bench_eager_us(
    fn,
    warmup: int = 10,
    iters: int = 40,
    l2_buf: torch.Tensor | None = None,
) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ev0, ev1 = torch.cuda.Event(True), torch.cuda.Event(True)
    ts = []
    for _ in range(iters):
        _flush_l2(l2_buf)
        ev0.record()
        fn()
        ev1.record()
        ev1.synchronize()
        ts.append(ev0.elapsed_time(ev1) * 1000.0)
    return round(statistics.median(ts), 2)


def bench_graph_us(
    fns: list,
    rounds: int = 7,
    l2_buf: torch.Tensor | None = None,
) -> tuple[float, list[torch.Tensor]]:
    reps = len(fns)
    if reps <= 0 or rounds <= 0:
        raise ValueError("fns and rounds must be positive")
    current = torch.cuda.current_stream()
    side = torch.cuda.Stream()
    side.wait_stream(current)
    with torch.cuda.stream(side):
        for _ in range(5):
            for fn in fns:
                fn()
    current.wait_stream(side)
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    ys: list[torch.Tensor] = []
    with torch.cuda.graph(g):
        for fn in fns:
            ys.append(fn())
    g.replay()
    torch.cuda.synchronize()

    ev0, ev1 = torch.cuda.Event(True), torch.cuda.Event(True)
    ts = []
    for _ in range(rounds):
        _flush_l2(l2_buf)
        ev0.record()
        g.replay()
        ev1.record()
        ev1.synchronize()
        ts.append(ev0.elapsed_time(ev1) * 1000.0 / reps)
    return round(statistics.median(ts), 2), ys


def _make_arm_fns(u, dg, hy, fi, x, w, ws, q_fixed, st_fixed):
    def run_d1():
        return dg(x, w, [128, 128], ws, act_scale_ue8m0=True)

    def run_f0():
        return hy(x, w, [128, 128], ws)

    def run_f1():
        q, s = u.sglang_per_token_group_quant_fp8(x, 128, scale_ue8m0=True)
        st = u.deep_gemm_wrapper.get_mn_major_tma_aligned_tensor(s)
        return fi(
            q,
            w,
            input_scale=st,
            weight_scale=ws,
            out_dtype=torch.bfloat16,
            backend="deepgemm",
        )

    def run_o1():
        q, st = per_token_group_quant_fp8_ue8m0_tma(x)
        return fi(
            q,
            w,
            input_scale=st,
            weight_scale=ws,
            out_dtype=torch.bfloat16,
            backend="deepgemm",
        )

    def run_o2():
        q, st = per_token_group_quant_fp8_ue8m0_tma(x)
        return dg(q, w, [128, 128], ws, input_scale=st)

    def run_dg_gemm_only():
        return dg(q_fixed, w, [128, 128], ws, input_scale=st_fixed)

    def run_fi_gemm_only():
        return fi(
            q_fixed,
            w,
            input_scale=st_fixed,
            weight_scale=ws,
            out_dtype=torch.bfloat16,
            backend="deepgemm",
        )

    return {
        "D1": run_d1,
        "F0": run_f0,
        "F1": run_f1,
        "O1": run_o1,
        "O2": run_o2,
        "DG_GEMM_ONLY": run_dg_gemm_only,
        "FI_GEMM_ONLY": run_fi_gemm_only,
    }


def _cold_rotation_count(n: int, k: int, flush_mb: int, min_slots: int = 8) -> int:
    """Return enough distinct weight/input copies to exceed L2 across unrolled calls."""
    if flush_mb <= 0:
        return min_slots
    weight_bytes = max(1, n * k)
    target_bytes = flush_mb * 1024 * 1024
    return max(min_slots, min(64, (target_bytes + weight_bytes - 1) // weight_bytes))


def _measure_mode(
    u,
    dg,
    hy,
    fi,
    x: torch.Tensor,
    w: torch.Tensor,
    ws: torch.Tensor,
    q_fixed: torch.Tensor,
    st_fixed: torch.Tensor,
    n: int,
    k: int,
    order: list[str],
    cache_mode: str,
    l2_flush_mb: int,
    l2_buf: torch.Tensor | None,
):
    use_cold = cache_mode == "cold"
    active_buf = l2_buf if use_cold else None
    fns_single = _make_arm_fns(u, dg, hy, fi, x, w, ws, q_fixed, st_fixed)

    if use_cold:
        n_slots = _cold_rotation_count(n, k, l2_flush_mb, min_slots=8)
        slot_fns = []
        for _ in range(n_slots):
            x_s = x.clone()
            # Re-quantize per slot instead of st_fixed.clone() so the padded
            # column-major TMA-aligned stride (1, ceil(M/4)*4) is preserved.
            q_s, st_s = per_token_group_quant_fp8_ue8m0_tma(x_s)
            if st_s.stride() != st_fixed.stride():
                raise RuntimeError(
                    f"TMA scale stride drift: {st_s.stride()} != {st_fixed.stride()}"
                )
            slot_fns.append(
                _make_arm_fns(
                    u,
                    dg,
                    hy,
                    fi,
                    x_s,
                    w.clone(),
                    ws.clone(),
                    q_s,
                    st_s,
                )
            )
    else:
        n_slots = 8
        slot_fns = [fns_single] * 8

    eager, g_single, g_unroll, y_gs_map, y_gu_map = {}, {}, {}, {}, {}
    for name in order:
        eager[name] = bench_eager_us(fns_single[name], l2_buf=active_buf)
        gs_us, y_gs = bench_graph_us([fns_single[name]], rounds=9, l2_buf=active_buf)
        gu_us, y_gu = bench_graph_us(
            [slot[name] for slot in slot_fns], rounds=7, l2_buf=active_buf
        )
        g_single[name] = gs_us
        g_unroll[name] = gu_us
        y_gs_map[name] = y_gs
        y_gu_map[name] = y_gu

    return (
        {
            "cache_mode": cache_mode,
            "unroll_slots": n_slots,
            "eager_us": eager,
            "graph_single_us": g_single,
            "graph_unrolled_us": g_unroll,
        },
        y_gs_map,
        y_gu_map,
    )


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--shapes",
        default="2624x6144,6144x256,6144x512,512x6144,3072x6144,6144x1536,2048x2048,6144x2048",
    )
    ap.add_argument("--ms", default="1,4,6,8,16,31,32,48,60,64,96")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument(
        "--cache-mode",
        choices=("cold", "hot", "both"),
        default="cold",
        help="L2 cache regime: cold (default, flushes L2 and rotates buffers), hot, or both.",
    )
    ap.add_argument(
        "--l2-flush-mb",
        type=int,
        default=_DEFAULT_L2_FLUSH_MB,
        help="L2 flush buffer size in MiB for cold-L2 mode (default: 256 MiB).",
    )
    args = ap.parse_args()

    import flashinfer  # type: ignore
    import triton  # type: ignore
    from flashinfer.gemm import fp8_blockscale_gemm_sm90 as fi  # type: ignore

    import sglang  # type: ignore
    from sglang.srt.layers.quantization import fp8_utils as u  # type: ignore

    dev = torch.device("cuda:0")
    dg = u.deepgemm_w8a8_block_fp8_linear_with_fallback
    hy = u.flashinfer_deepgemm_w8a8_block_fp8_linear_with_fallback
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)

    modes = ["cold", "hot"] if args.cache_mode == "both" else [args.cache_mode]
    if "cold" in modes and args.l2_flush_mb <= 0:
        raise ValueError(
            "--l2-flush-mb must be positive when cold cache mode is enabled"
        )
    l2_buf = _make_l2_flush_buffer(dev, args.l2_flush_mb) if "cold" in modes else None

    shapes = [tuple(int(v) for v in s.split("x")) for s in args.shapes.split(",") if s]
    ms = [int(v) for v in args.ms.split(",") if v]
    results = []
    failures = []

    for n, k in shapes:
        w = (
            (torch.randn((n, k), device=dev, dtype=torch.float32) * 0.5)
            .clamp(-448, 448)
            .to(torch.float8_e4m3fn)
        )
        ws = (
            torch.rand(((n + 127) // 128, k // 128), device=dev, dtype=torch.float32)
            * 0.05
            + 1e-3
        )
        for m in ms:
            x = (
                torch.randn((m, k), device=dev, dtype=torch.bfloat16) * 0.8
            ).contiguous()
            q_fixed, st_fixed = per_token_group_quant_fp8_ue8m0_tma(x)
            fns = _make_arm_fns(u, dg, hy, fi, x, w, ws, q_fixed, st_fixed)

            y_ref = fns["D1"]()
            torch.cuda.synchronize()
            order = list(fns.keys())
            rng.shuffle(order)

            eager_eq_map = {}
            for name in order:
                y_eager = fns[name]()
                torch.cuda.synchronize()
                eager_eq_map[name] = bool(
                    torch.equal(y_ref.view(torch.int16), y_eager.view(torch.int16))
                )

            mode_records = {}
            bit_eq = {
                name: {"eager": eager_eq_map[name], "graph": True} for name in order
            }
            for mode in modes:
                rec, y_gs_map, y_gu_map = _measure_mode(
                    u,
                    dg,
                    hy,
                    fi,
                    x,
                    w,
                    ws,
                    q_fixed,
                    st_fixed,
                    n,
                    k,
                    order,
                    mode,
                    args.l2_flush_mb,
                    l2_buf,
                )
                mode_records[mode] = rec
                for name in order:
                    ref_i16 = y_ref.view(torch.int16)
                    eq = all(
                        torch.equal(ref_i16, y.view(torch.int16))
                        for y in y_gs_map[name]
                    ) and all(
                        torch.equal(ref_i16, y.view(torch.int16))
                        for y in y_gu_map[name]
                    )
                    bit_eq[name]["graph"] = bit_eq[name]["graph"] and eq

            for name in order:
                required = name in {"D1", "O2", "DG_GEMM_ONLY"} or (
                    name in {"F1", "O1", "FI_GEMM_ONLY"} and 1 <= m < 32
                )
                if required and not (bit_eq[name]["eager"] and bit_eq[name]["graph"]):
                    failures.append(
                        {"M": m, "N": n, "K": k, "arm": name, "bit_eq": bit_eq[name]}
                    )

            primary = mode_records[modes[0]]
            row = {
                "N": n,
                "K": k,
                "M": m,
                "in_scope": 1 <= m < 32,
                "bit_eq": bit_eq,
                "cache_mode": primary["cache_mode"],
                "unroll_slots": primary["unroll_slots"],
                "eager_us": primary["eager_us"],
                "graph_single_us": primary["graph_single_us"],
                "graph_unrolled_us": primary["graph_unrolled_us"],
            }
            if len(modes) > 1:
                row["by_cache_mode"] = mode_records
            results.append(row)

    metadata = {
        "gpu_name": torch.cuda.get_device_name(dev),
        "compute_capability": list(torch.cuda.get_device_capability(dev)),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "triton_version": getattr(triton, "__version__", "unknown"),
        "flashinfer_version": getattr(flashinfer, "__version__", "unknown"),
        "sglang_version": getattr(sglang, "__version__", "unknown"),
        "seed": args.seed,
        "cache_mode": args.cache_mode,
        "l2_flush_mb": args.l2_flush_mb if "cold" in modes else 0,
        "quant_module_sha256": _file_sha256(getattr(_quant_mod, "__file__", None)),
        "bench_script_sha256": _file_sha256(__file__),
    }
    print(
        json.dumps(
            {"metadata": metadata, "results": results, "failures": failures}, indent=2
        )
    )
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
