"""Crossover benchmark: split-vocab 2-stage histogram top-p/min-p vs FlashInfer & SGLang ops.

Measures latency (microseconds) across vocabulary sizes and row counts (covering
single-token decode and 8-slot speculative verification equivalents) for:
  1. Probs-to-probs top-p renormalization (`top_p_min_p_renorm_probs` vs
     FlashInfer fast `top_p_renorm_probs`, FlashInfer deterministic AirTopP
     `top_p_renorm_probs(..., is_deterministic=True)`, and Triton bisection).
  2. End-to-end logits -> renorm probs (`softmax_top_p_min_p_renorm` vs
     SGLang `softmax` + FlashInfer fast/AirTopP + `min_p_renorm_prob`).
  3. End-to-end logits -> sampled token (`softmax_top_p_min_p_renorm` + Gumbel
     vs SGLang `softmax` + FlashInfer `top_k_top_p_sampling_from_probs` /
     `top_p_renorm_probs` + `min_p_sampling_from_probs`).

Example:
    python benchmark/kernels/sampling/bench_split_vocab_top_p.py \
        --vocabs 32000 128256 152064 200064 \
        --rows 1 4 8 16 32 64 96 128 208 256 512
"""

from __future__ import annotations

import argparse
import inspect
from typing import Callable, Optional

import torch
import triton

from sglang.kernels.ops.sampling import softmax as sglang_softmax
from sglang.kernels.ops.sampling.renorm_triton import top_p_renorm_probs_triton
from sglang.kernels.ops.sampling.split_vocab_top_p import (
    softmax_top_p_min_p_renorm,
    softmax_top_p_min_p_sample,
    top_p_min_p_renorm_probs,
)

try:
    import flashinfer.sampling as fi_sampling
except ImportError:
    fi_sampling = None


def _has_fi_det() -> bool:
    if fi_sampling is None:
        return False
    fn = getattr(fi_sampling, "top_p_renorm_probs", None)
    return fn is not None and "is_deterministic" in inspect.signature(fn).parameters


def _min_p_renorm_torch(probs: torch.Tensor, min_ps: torch.Tensor) -> torch.Tensor:
    probs = probs.clone()
    probs.masked_fill_(probs < probs.amax(dim=-1, keepdim=True) * min_ps[:, None], 0.0)
    return probs.div_(probs.sum(dim=-1, keepdim=True))


def _make_logits(
    num_rows: int, vocab: int, dist: str, dtype: torch.dtype
) -> torch.Tensor:
    gen = torch.Generator(device="cuda").manual_seed(42)
    if dist == "realistic":
        # Peaked top-k + Zipf tail resembling LLM decode/verify logits.
        ranks = torch.arange(1, vocab + 1, device="cuda", dtype=torch.float32)
        base = -1.35 * torch.log(ranks)
        noise = (
            torch.randn(
                (num_rows, vocab), device="cuda", dtype=torch.float32, generator=gen
            )
            * 1.1
        )
        logits = base[None, :] + noise
        # Scatter top tokens so they are not clustered at column 0.
        perm = torch.randperm(vocab, device="cuda", generator=gen)
        logits = logits[:, perm].contiguous()
    elif dist == "flat":
        logits = (
            torch.randn(
                (num_rows, vocab), device="cuda", dtype=torch.float32, generator=gen
            )
            * 0.5
        )
    else:
        logits = (
            torch.randn(
                (num_rows, vocab), device="cuda", dtype=torch.float32, generator=gen
            )
            * 2.0
        )
    return logits.to(dtype)


def _bench_us(fn: Callable[[], object], mode: str, warmup: int, rep: int) -> float:
    fn()
    torch.cuda.synchronize()
    if mode == "graph":
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            fn()
        torch.cuda.current_stream().wait_stream(stream)
        runner = graph.replay
    else:
        runner = fn
    return triton.testing.do_bench(runner, warmup=warmup, rep=rep) * 1000.0


def _fmt_spec_note(num_rows: int) -> str:
    if num_rows >= 8 and num_rows % 8 == 0:
        return f"dec={num_rows}/spec8={num_rows // 8}"
    return f"dec={num_rows}"


def _run_setting(
    *,
    label: str,
    vocabs: list[int],
    rows_list: list[int],
    temperature: float,
    top_p: float,
    min_p: Optional[float],
    dist: str,
    logits_dtype: torch.dtype,
    mode: str,
    warmup: int,
    rep: int,
    include_triton_bisect: bool,
) -> None:
    has_fi = fi_sampling is not None
    has_fi_det = _has_fi_det()
    print(f"\n=== {label} (mode={mode}, dist={dist}, logits_dtype={logits_dtype}) ===")

    # Table 1: Probs-to-probs renorm (when min_p is None, compare directly against FI top_p_renorm_probs)
    if min_p is None:
        header = [
            "vocab",
            "rows(note)",
            "split_probs_us",
            "fi_fast_us",
            "vs_fi_fast",
            "fi_air_det_us",
            "vs_fi_air",
        ]
        if include_triton_bisect:
            header.extend(["bisect_us", "vs_bisect"])
        print("\n[Probs -> Top-P Renorm Probs]")
        print("| " + " | ".join(header) + " |")
        print("| " + " | ".join(["---"] * len(header)) + " |")
        for vocab in vocabs:
            fast_wins = []
            det_wins = []
            for num_rows in rows_list:
                logits = _make_logits(num_rows, vocab, dist, logits_dtype)
                temps = torch.full(
                    (num_rows, 1), temperature, device="cuda", dtype=torch.float32
                )
                probs = sglang_softmax(logits.float(), temps)
                top_ps = torch.full(
                    (num_rows,), top_p, device="cuda", dtype=torch.float32
                )
                out_buf = torch.empty_like(probs)

                sv_us = _bench_us(
                    lambda: top_p_min_p_renorm_probs(probs, top_ps, out=out_buf),
                    mode,
                    warmup,
                    rep,
                )
                fi_fast_us = (
                    _bench_us(
                        lambda: fi_sampling.top_p_renorm_probs(probs, top_ps),
                        mode,
                        warmup,
                        rep,
                    )
                    if has_fi
                    else float("nan")
                )
                fi_det_us = (
                    _bench_us(
                        lambda: fi_sampling.top_p_renorm_probs(
                            probs, top_ps, is_deterministic=True
                        ),
                        mode,
                        warmup,
                        rep,
                    )
                    if has_fi_det
                    else float("nan")
                )
                vs_fast = fi_fast_us / sv_us if has_fi else float("nan")
                vs_det = fi_det_us / sv_us if has_fi_det else float("nan")
                if has_fi and sv_us < fi_fast_us:
                    fast_wins.append(num_rows)
                if has_fi_det and sv_us < fi_det_us:
                    det_wins.append(num_rows)

                row_cols = [
                    str(vocab),
                    f"{num_rows} ({_fmt_spec_note(num_rows)})",
                    f"{sv_us:.1f}",
                    f"{fi_fast_us:.1f}" if has_fi else "N/A",
                    f"{vs_fast:.2f}x" if has_fi else "N/A",
                    f"{fi_det_us:.1f}" if has_fi_det else "N/A",
                    f"{vs_det:.2f}x" if has_fi_det else "N/A",
                ]
                if include_triton_bisect:
                    bi_us = _bench_us(
                        lambda: top_p_renorm_probs_triton(probs, top_ps),
                        mode,
                        warmup,
                        rep,
                    )
                    row_cols.extend([f"{bi_us:.1f}", f"{bi_us / sv_us:.2f}x"])
                print("| " + " | ".join(row_cols) + " |")
            print(
                f"  -> vocab={vocab} Probs-Renorm wins: "
                f"vs fi_fast={fast_wins}, vs fi_air_det={det_wins}"
            )

    # Table 2: Fused Logits -> Softmax + Top-P (+ Min-P) Renorm Probs
    header2 = [
        "vocab",
        "rows(note)",
        "fused_split_us",
        "sgl_sm+fi_fast_us",
        "vs_sm+fast",
        "sgl_sm+fi_air_us",
        "vs_sm+air",
    ]
    print("\n[Logits -> Softmax + Top-P/Min-P Renorm Probs]")
    print("| " + " | ".join(header2) + " |")
    print("| " + " | ".join(["---"] * len(header2)) + " |")
    for vocab in vocabs:
        fast_wins = []
        det_wins = []
        for num_rows in rows_list:
            logits = _make_logits(num_rows, vocab, dist, logits_dtype)
            temps = torch.full(
                (num_rows, 1), temperature, device="cuda", dtype=torch.float32
            )
            top_ps = torch.full((num_rows,), top_p, device="cuda", dtype=torch.float32)
            min_ps = (
                torch.full((num_rows,), min_p, device="cuda", dtype=torch.float32)
                if min_p is not None
                else None
            )
            out_buf = torch.empty((num_rows, vocab), device="cuda", dtype=torch.float32)

            sv_us = _bench_us(
                lambda: softmax_top_p_min_p_renorm(
                    logits, temps, top_ps, min_ps, out=out_buf
                ),
                mode,
                warmup,
                rep,
            )

            def _sgl_fi_fast():
                p = sglang_softmax(logits.float(), temps)
                p = fi_sampling.top_p_renorm_probs(p, top_ps)
                if min_ps is not None:
                    p = _min_p_renorm_torch(p, min_ps)
                return p

            def _sgl_fi_det():
                p = sglang_softmax(logits.float(), temps)
                p = fi_sampling.top_p_renorm_probs(p, top_ps, is_deterministic=True)
                if min_ps is not None:
                    p = _min_p_renorm_torch(p, min_ps)
                return p

            fi_fast_us = (
                _bench_us(_sgl_fi_fast, mode, warmup, rep) if has_fi else float("nan")
            )
            fi_det_us = (
                _bench_us(_sgl_fi_det, mode, warmup, rep)
                if has_fi_det
                else float("nan")
            )
            if has_fi and sv_us < fi_fast_us:
                fast_wins.append(num_rows)
            if has_fi_det and sv_us < fi_det_us:
                det_wins.append(num_rows)

            print(
                "| "
                + " | ".join(
                    [
                        str(vocab),
                        f"{num_rows} ({_fmt_spec_note(num_rows)})",
                        f"{sv_us:.1f}",
                        f"{fi_fast_us:.1f}" if has_fi else "N/A",
                        f"{fi_fast_us / sv_us:.2f}x" if has_fi else "N/A",
                        f"{fi_det_us:.1f}" if has_fi_det else "N/A",
                        f"{fi_det_us / sv_us:.2f}x" if has_fi_det else "N/A",
                    ]
                )
                + " |"
            )
        print(
            f"  -> vocab={vocab} Fused Logits->Renorm wins: "
            f"vs sm+fi_fast={fast_wins}, vs sm+fi_air_det={det_wins}"
        )

    # Table 3: End-to-end Decode Sampling comparison vs FlashInfer fused sampling ops
    if has_fi:
        print("\n[Logits -> Sampled Token (Decode Path Comparison)]")
        if min_p is None:
            print(
                "| vocab | rows(note) | fused_gumbel_us | old_renorm+pt_gumbel_us "
                "| vs_old_gumbel | sgl_sm+fi_topk_topp_sample_us | vs_fi_sample |"
            )
            print("| --- | --- | --- | --- | --- | --- | --- |")
        else:
            print(
                "| vocab | rows(note) | fused_gumbel_us | old_renorm+pt_gumbel_us "
                "| vs_old_gumbel | sgl_sm+fi_air+minp_us | vs_fi_air+minp "
                "| sgl_sm+fi_fast+minp_us | vs_fi_fast+minp |"
            )
            print("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
        for vocab in vocabs:
            for num_rows in rows_list:
                logits = _make_logits(num_rows, vocab, dist, logits_dtype)
                temps = torch.full(
                    (num_rows, 1), temperature, device="cuda", dtype=torch.float32
                )
                top_ks = torch.full(
                    (num_rows,), vocab, device="cuda", dtype=torch.int32
                )
                top_ps = torch.full(
                    (num_rows,), top_p, device="cuda", dtype=torch.float32
                )
                min_ps = (
                    torch.full((num_rows,), min_p, device="cuda", dtype=torch.float32)
                    if min_p is not None
                    else None
                )
                out_buf = torch.empty(
                    (num_rows, vocab), device="cuda", dtype=torch.float32
                )
                tok_buf = torch.empty((num_rows,), device="cuda", dtype=torch.int32)

                def _fused_sample():
                    return softmax_top_p_min_p_sample(
                        logits, temps, top_ps, min_ps, out=tok_buf
                    )

                def _old_split_sample():
                    p = softmax_top_p_min_p_renorm(
                        logits, temps, top_ps, min_ps, out=out_buf
                    )
                    q = torch.empty_like(p).exponential_(1.0)
                    return (p / q.clamp_min_(1e-38)).argmax(dim=-1)

                fused_us = _bench_us(_fused_sample, mode, warmup, rep)
                old_us = _bench_us(_old_split_sample, mode, warmup, rep)

                if min_p is None:

                    def _fi_sample():
                        p = sglang_softmax(logits.float(), temps)
                        return fi_sampling.top_k_top_p_sampling_from_probs(
                            p, top_ks, top_ps, filter_apply_order="joint"
                        )

                    fi_s_us = _bench_us(_fi_sample, mode, warmup, rep)
                    print(
                        f"| {vocab} | {num_rows} ({_fmt_spec_note(num_rows)}) "
                        f"| {fused_us:.1f} | {old_us:.1f} | {old_us / fused_us:.2f}x "
                        f"| {fi_s_us:.1f} | {fi_s_us / fused_us:.2f}x |"
                    )
                else:

                    def _fi_fast_sample():
                        p = sglang_softmax(logits.float(), temps)
                        p = fi_sampling.top_p_renorm_probs(p, top_ps)
                        return fi_sampling.min_p_sampling_from_probs(p, min_ps)

                    def _fi_det_sample():
                        p = sglang_softmax(logits.float(), temps)
                        p = fi_sampling.top_p_renorm_probs(
                            p, top_ps, is_deterministic=True
                        )
                        return fi_sampling.min_p_sampling_from_probs(p, min_ps)

                    fi_fast_us = _bench_us(_fi_fast_sample, mode, warmup, rep)
                    fi_det_us = (
                        _bench_us(_fi_det_sample, mode, warmup, rep)
                        if has_fi_det
                        else float("nan")
                    )
                    print(
                        f"| {vocab} | {num_rows} ({_fmt_spec_note(num_rows)}) "
                        f"| {fused_us:.1f} | {old_us:.1f} | {old_us / fused_us:.2f}x "
                        f"| {fi_det_us:.1f} | {fi_det_us / fused_us:.2f}x "
                        f"| {fi_fast_us:.1f} | {fi_fast_us / fused_us:.2f}x |"
                    )


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--vocabs",
        type=int,
        nargs="+",
        default=[32000, 128256, 154880, 200064, 248320],
    )
    parser.add_argument(
        "--rows",
        type=int,
        nargs="+",
        default=[1, 4, 8, 16, 32, 64, 96, 128, 208, 256, 512],
    )
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=("graph", "eager"),
        default=["graph"],
    )
    parser.add_argument(
        "--dist",
        choices=("realistic", "randn", "flat"),
        default="realistic",
    )
    parser.add_argument(
        "--logits-dtype",
        choices=("fp32", "bf16"),
        default="fp32",
    )
    parser.add_argument("--warmup-ms", type=int, default=25)
    parser.add_argument("--rep-ms", type=int, default=100)
    parser.add_argument("--include-triton-bisect", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    device = torch.device("cuda")
    dtype = torch.float32 if args.logits_dtype == "fp32" else torch.bfloat16
    print(f"GPU: {torch.cuda.get_device_name(device)}")
    print(f"PyTorch: {torch.__version__}, Triton: {triton.__version__}")
    if fi_sampling is not None:
        import flashinfer

        print(
            f"FlashInfer: {flashinfer.__version__} (is_deterministic={_has_fi_det()})"
        )
    else:
        print("FlashInfer: NOT INSTALLED")

    settings = [
        ("temp=0.9, top_p=0.95", 0.9, 0.95, None),
        ("temp=0.9, top_p=0.90, min_p=0.05", 0.9, 0.90, 0.05),
    ]
    for mode in args.modes:
        for label, temp, tp, mp in settings:
            _run_setting(
                label=label,
                vocabs=args.vocabs,
                rows_list=args.rows,
                temperature=temp,
                top_p=tp,
                min_p=mp,
                dist=args.dist,
                logits_dtype=dtype,
                mode=mode,
                warmup=args.warmup_ms,
                rep=args.rep_ms,
                include_triton_bisect=args.include_triton_bisect,
            )


if __name__ == "__main__":
    main()
