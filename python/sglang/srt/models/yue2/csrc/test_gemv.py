#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Build + correctness + latency check for the YuE2 decode GEMV (CUDA/ROCm).

The repository only ships ``csrc/gemv.cu``; the extension is compiled
on first use by ``torch.utils.cpp_extension.load`` (nvcc or hipcc) and cached under
``~/.cache/torch_extensions``. This script is the deployment preflight:

    PYTHONPATH=python SGLANG_YUE2_JIT_GEMV=1 \
        python python/sglang/srt/models/yue2/csrc/test_gemv.py

On GB10/sm120a, set TORCH_CUDA_ARCH_LIST=12.0a if torch does not detect the
architecture.  On ROCm the script uses the same .cu sources through hip_compat.h.

Flags:
  --build-only   compile/load the .cu and exit (no model, no GPU compute)
  --quick        only the 2048x2048 shape (fast smoke)
  --no-bench     skip the latency loop
  --iters N      timed iterations per shape (default 20)

Force a rebuild after editing the .cu (the WSL 9p mount can hide mtimes):

    rm -rf ~/.cache/torch_extensions/*/yue2_gemv
    # or isolate this build:
    TORCH_EXTENSIONS_DIR=/tmp/opencode/yue2/gemv_build ...

Exit code: 0 = pass/skip, 1 = correctness failure.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

os.environ.setdefault("SGLANG_YUE2_JIT_GEMV", "1")

import torch
import torch.nn.functional as F

# .../python/sglang/srt/models/yue2/csrc/test_gemv.py -> .../python
_REPO_PYTHON = Path(__file__).resolve().parents[5]
if str(_REPO_PYTHON) not in sys.path:
    sys.path.insert(0, str(_REPO_PYTHON))

from sglang.srt.models.yue2 import gemv_amdgpu as g  # noqa: E402

# (out_features N, in_features K) -- the AR body and the lm_head.
CASES = [
    (2048, 2048),
    (6144, 2048),
    (2048, 6144),
    (184704, 2048),
]
QUICK_CASES = [(2048, 2048)]


def _close(name: str, y: torch.Tensor, ref: torch.Tensor) -> bool:
    err = (y.float() - ref.float()).abs()
    denom = ref.float().abs().clamp_min(0.05)
    max_abs = float(err.max())
    max_rel = float((err / denom).max())
    ok = max_rel <= 0.05
    print(
        f"  {name:16} shape={tuple(y.shape)} dtype={y.dtype} "
        f"max|abs|={max_abs:.5f} max|rel|={max_rel:.5f} "
        f"{'PASS' if ok else 'FAIL'}",
        flush=True,
    )
    return ok


def _timed(fn, x: torch.Tensor, w: torch.Tensor, iters: int) -> float:
    for _ in range(5):
        fn(x, w)
    torch.cuda.synchronize()
    start, end = torch.cuda.Event(True), torch.cuda.Event(True)
    start.record()
    for _ in range(iters):
        fn(x, w)
    end.record()
    torch.cuda.synchronize()
    return start.elapsed_time(end) / iters


def _bench(x: torch.Tensor, w: torch.Tensor, iters: int) -> None:
    n, k = w.shape
    jit_ms = _timed(g.linear, x, w, iters)
    ref_ms = _timed(lambda a, b: F.linear(a, b), x, w, iters)
    for label, ms in (("jit", jit_ms), ("bf16 F.linear", ref_ms)):
        gbs = (n * k * 2) / (ms * 1e6)
        tflops = (2 * n * k) / (ms * 1e9)
        print(
            f"  bench {label:13s} {n}x{k}: {ms:7.3f} ms  "
            f"{gbs:7.1f} GB/s  {tflops:6.3f} TFLOPS",
            flush=True,
        )
    print(f"  speedup vs bf16 F.linear: {ref_ms / jit_ms:.3f}x", flush=True)



def _int8_block_case(iters: int) -> int:
    """Correctness + bf16-reference speed for block-int8 GEMV."""
    try:
        from sglang.srt.models.yue2 import int8_h128 as q
    except Exception as exc:
        print(f"  SKIP int8 block: {exc}", flush=True)
        return 0

    n, k = 2048, 2048
    module = q._module()
    torch.manual_seed(1)
    xq = torch.randint(-127, 127, (1, k), device="cuda", dtype=torch.int8)
    wq = torch.randint(-127, 127, (n, k), device="cuda", dtype=torch.int8)
    xs = torch.rand(k // 128, device="cuda", dtype=torch.float32) * 0.01 + 1e-4
    ws = torch.rand(n, device="cuda", dtype=torch.float32) * 0.01 + 1e-4
    out = torch.empty((1, n), device="cuda", dtype=torch.bfloat16)
    module.linear(out, xq, wq, xs, ws)
    torch.cuda.synchronize()

    x_deq = (xq.float() * xs.repeat_interleave(128)).to(torch.bfloat16)
    w_deq = (wq.float() * ws[:, None]).to(torch.bfloat16)
    ref = F.linear(x_deq, w_deq).float()
    got = out.float()
    rel = float(((got - ref).norm() / ref.norm()).item())
    print(f"  int8 block correctness rel={rel:.5f} {'PASS' if rel <= 0.05 else 'FAIL'}", flush=True)

    def run_int8(a, b):
        module.linear(out, xq, wq, xs, ws)

    jit_ms = _timed(run_int8, xq, wq, iters)
    ref_ms = _timed(lambda a, b: F.linear(a, b), x_deq, w_deq, iters)
    print(
        f"  bench int8 block    {n}x{k}: {jit_ms:7.3f} ms  "
        f"{(n*k*1)/(jit_ms*1e6):7.1f} GB/s",
        flush=True,
    )
    print(
        f"  bench bf16 F.linear {n}x{k}: {ref_ms:7.3f} ms  "
        f"{(n*k*2)/(ref_ms*1e6):7.1f} GB/s",
        flush=True,
    )
    print(f"  speedup vs bf16 F.linear: {ref_ms / jit_ms:.3f}x", flush=True)
    return 0 if rel <= 0.05 else 1

def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--build-only", action="store_true")
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--no-bench", action="store_true")
    parser.add_argument("--iters", type=int, default=20)
    args = parser.parse_args()

    if not torch.cuda.is_available():
        print("SKIP: no CUDA/HIP device")
        return 0
    if os.environ.get("SGLANG_YUE2_JIT_GEMV", "1") != "1":
        print("SKIP: SGLANG_YUE2_JIT_GEMV=0 (set it to 1 to enable the kernel)")
        return 0

    print(f"device: {torch.cuda.get_device_properties(0).name}", flush=True)
    t0 = time.perf_counter()
    if not g.build():
        print("FAIL: gemv.build() returned False")
        return 1
    print(f"build/load: ok ({time.perf_counter() - t0:.1f}s, cached or compiled)", flush=True)
    if args.build_only:
        return 0

    failures = 0
    cases = QUICK_CASES if args.quick else CASES
    for n, k in cases:
        print(f"case N={n} K={k}", flush=True)
        torch.manual_seed(0)
        w = (torch.randn(n, k, device="cuda", dtype=torch.bfloat16) * 0.02).contiguous()
        x = torch.randn(1, k, device="cuda", dtype=torch.bfloat16)

        y = g.linear(x, w)
        ref_bf = F.linear(x, w)
        ref_fp32 = (x.float() @ w.float().t()).to(torch.bfloat16)
        failures += not _close("vs F.linear", y, ref_bf)
        failures += not _close("vs fp32 accum", y, ref_fp32)

        # [2, K] must take the safe F.linear fallback bit-for-bit.
        x2 = torch.randn(2, k, device="cuda", dtype=torch.bfloat16)
        if not torch.equal(g.linear(x2, w), F.linear(x2, w)):
            print("  fallback B=2          FAIL", flush=True)
            failures += 1
        else:
            print("  fallback B=2          PASS", flush=True)

        # Non-contiguous x must also fall back.
        base = torch.randn(1, 2 * k, device="cuda", dtype=torch.bfloat16)
        x_nc = base[:, ::2]
        if not torch.equal(g.linear(x_nc, w), F.linear(x_nc, w)):
            print("  fallback non-contig   FAIL", flush=True)
            failures += 1
        else:
            print("  fallback non-contig   PASS", flush=True)

        if not args.no_bench:
            _bench(x, w, args.iters)
        del w, x, y, ref_bf, ref_fp32, x2, base, x_nc
        torch.cuda.empty_cache()

    failures += _int8_block_case(args.iters)

    # GEMVLinear keeps the module contract ([B, 1, K] -> [B, 1, N]).
    n, k = cases[0]
    m = g.GEMVLinear(k, n, bias=False).to(device="cuda", dtype=torch.bfloat16)
    with torch.no_grad():
        m.weight.copy_(torch.randn(n, k, device="cuda", dtype=torch.bfloat16) * 0.02)
    x = torch.randn(1, 1, k, device="cuda", dtype=torch.bfloat16)
    out = m(x)
    ref = F.linear(x, m.weight)
    if tuple(out.shape) != (1, 1, n) or not torch.allclose(out, ref, rtol=5e-2, atol=5e-2):
        print("  GEMVLinear shape/parity FAIL", flush=True)
        failures += 1
    else:
        print("  GEMVLinear shape/parity PASS", flush=True)

    mod = torch.nn.Sequential(torch.nn.Linear(k, n)).to(device="cuda", dtype=torch.bfloat16)
    patched = g.patch_linear_modules(mod)
    if patched != 1 or not isinstance(mod[0], g.GEMVLinear):
        print(f"  patch_linear_modules FAIL (patched={patched})", flush=True)
        failures += 1
    else:
        print("  patch_linear_modules PASS", flush=True)

    print("RESULT:", "PASS" if failures == 0 else f"FAIL ({failures})", flush=True)
    return 0 if failures == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
