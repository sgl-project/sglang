"""SGLANG_OPT_INKLING2_ROCM_FP16_EXPERTS: off gfx950 the NVFP4 experts take FP16
activations and an FP16 MMA on the software tile's FP16 weights (scaled by 2^-14)
instead of rounding them to BF16. NVFP4 values are exact in both, so the expert GEMM
and the whole w13 -> SwiGLU -> w2 -> combine chain must stay bitwise."""

import os
import subprocess
import sys

import pytest
import torch
import triton

from sglang.test.ci.ci_register import register_amd_ci, register_cpu_ci

register_cpu_ci(est_time=45, suite="base-a-test-cpu")
register_amd_ci(est_time=120, suite="base-b-test-1-gpu-small-amd-mi35x")
register_amd_ci(est_time=120, suite="base-b-test-1-gpu-small-amd")

_ON_ROCM = torch.cuda.is_available() and torch.version.hip is not None

_DTYPES = """
import torch
from sglang.kernels.ops.moe import inkling2_experts_hip as experts_hip

on = experts_hip.FP16_EXPERTS
assert on == {expected}, on
nvfp4 = experts_hip.activation_dtype(torch.uint8)
assert nvfp4 == (torch.float16 if on else torch.bfloat16), nvfp4
assert experts_hip.activation_dtype(torch.float8_e4m3fn) == torch.bfloat16
"""


@pytest.mark.skipif(_ON_ROCM, reason="CPU check of the flag plumbing")
@pytest.mark.parametrize("value", ["0", "1"])
def test_flag_selects_fp16_activations(value):
    replay = subprocess.run(
        [sys.executable, "-c", _DTYPES.format(expected=value == "1")],
        env={**os.environ, "SGLANG_OPT_INKLING2_ROCM_FP16_EXPERTS": value},
        capture_output=True,
        text=True,
    )
    assert replay.returncode == 0, replay.stderr[-3000:]


def _software_kernel():
    """_grouped_dequant_gemm rebuilt without NATIVE_CVT (the tile gfx942 runs)."""
    import types

    import triton.language as tl

    from sglang.kernels.ops.moe import inkling2_experts_hip as experts_hip

    fn = experts_hip._grouped_dequant_gemm.fn
    software = dict(fn.__globals__, NATIVE_CVT=tl.constexpr(False))
    kernel = types.FunctionType(fn.__code__, software)
    kernel.__annotations__ = fn.__annotations__
    return triton.jit(kernel)


def _software_dequant_gemm(monkeypatch):
    """expert_gemm with _grouped_dequant_gemm rebuilt without NATIVE_CVT (the tile
    gfx942 runs), so gfx950 runners test it too."""
    import triton.language as tl

    from sglang.kernels.ops.moe import inkling2_experts_hip as experts_hip

    monkeypatch.setattr(experts_hip, "_grouped_dequant_gemm", _software_kernel())
    monkeypatch.setattr(experts_hip, "NATIVE_CVT", tl.constexpr(False))


@pytest.mark.parametrize(
    "bm,bn,bk,warps,stages", [(16, 64, 256, 4, 1), (128, 128, 128, 4, 1)]
)
def test_fp16_tile_keeps_fp16_denormals_on_gfx942(bm, bn, bk, warps, stages):
    """The 2^-14-scaled tile puts small e2m1 x e4m3 products in FP16's subnormal range,
    so the kernel must not flush FP16 denormals: offline (no GPU) gfx942 build of the
    flag-on kernel, FP16/FP64 denormal mode 3 (preserve inputs and outputs) in its
    kernel descriptor. Triton only sets the FP32 mode (allow_flush_denorm)."""
    import re

    from triton.backends.compiler import GPUTarget
    from triton.compiler import ASTSource

    kernel = _software_kernel()
    types = dict(X="*fp16", W="*u8", WS="*fp8e4nv", Y="*fp32", Offsets="*i32",
                 Dst2Src="*i32", Schedule="*i32", rows="i32", N="i32")  # fmt: skip
    consts = dict(K=2304, GATHER_DIV=8, NVFP4=True, MFMA_ORDER=False, BM=bm, BN=bn,
                  BK=bk, K_SPLIT=2304, FP16_EXPERTS=True)  # fmt: skip
    sig, cexp, attrs = {}, {}, {}
    for i, name in enumerate(kernel.arg_names):
        if name in consts:
            sig[name], cexp[(i,)] = "constexpr", consts[name]
        else:
            sig[name] = types[name]
            if types[name].startswith("*"):
                attrs[(i,)] = [["tt.divisibility", 16]]
    try:
        k = triton.compile(
            ASTSource(kernel, sig, cexp, attrs),
            target=GPUTarget("hip", "gfx942", 64),
            options={"num_warps": warps, "num_stages": stages},
        )
    except (RuntimeError, FileNotFoundError, ImportError) as e:
        pytest.skip(f"Triton cannot compile for gfx942 here: {e}")
    asm = k.asm["amdgcn"]
    modes = re.findall(r"\.amdhsa_float_denorm_mode_16_64\s+(\d+)", asm)
    assert modes and set(modes) == {"3"}, modes
    assert "s_denorm_mode" not in asm and "s_setreg" not in asm


def _nvfp4_experts(nexp, n, k):
    """Random e2m1 bytes and scales drawn from every finite e4m3 code (subnormals
    included, so the 2^-14-scaled tile reaches FP16's smallest subnormal)."""
    w = torch.randint(0, 256, (nexp, n, k // 2), device="cuda", dtype=torch.uint8)
    finite = torch.tensor(
        [c for c in range(256) if c & 0x7F != 0x7F], device="cuda", dtype=torch.uint8
    )
    s = finite[torch.randint(0, finite.numel(), (nexp, n, k // 16), device="cuda")]
    return w, s.view(torch.float8_e4m3fn)


@pytest.mark.skipif(not _ON_ROCM, reason="Requires a ROCm GPU")
@pytest.mark.parametrize(
    "tokens,cfg",
    [
        (1, None),
        (40, None),
        (256, None),
        (256, (64, 128, 64, 1, 8, 2)),
        (512, (128, 128, 128, 1, 4, 1)),
    ],
)
@pytest.mark.parametrize("gather", [8, 1])
def test_expert_gemm_fp16_bitwise(monkeypatch, tokens, cfg, gather):
    from sglang.kernels.ops.moe import inkling2_experts_hip as experts_hip
    from sglang.kernels.ops.moe import inkling2_experts_sm90 as experts_sm90
    from sglang.kernels.ops.moe.inkling2_experts_hip import GemmConfig

    _software_dequant_gemm(monkeypatch)
    torch.manual_seed(tokens + gather)
    nexp, n, k, top_k, start = 16, 512, 1024, 8, 16
    w, s = _nvfp4_experts(nexp, n, k)
    rows = tokens * top_k
    x = torch.randn(rows // gather, k, device="cuda", dtype=torch.bfloat16) * 2
    ids = torch.stack(
        [torch.randperm(4 * nexp, device="cuda")[:top_k] for _ in range(tokens)]
    ).int()
    config = GemmConfig(*cfg) if cfg else None
    route = experts_hip.route(ids.flatten(), start, nexp, 4 * nexp)
    flat = ids.flatten()
    local = ((flat >= start) & (flat < start + nexp)).nonzero().flatten()
    results = []
    for fp16 in (False, True):
        monkeypatch.setattr(experts_hip, "FP16_EXPERTS", fp16)
        act = experts_hip.activation_dtype(w.dtype)
        assert act == (torch.float16 if fp16 else torch.bfloat16)
        xq = experts_sm90.fake_quantize(x, act)[0]
        out = experts_hip.expert_gemm(
            xq, w, s, route, n, gather, torch.float32, rows,
            num_experts=4 * nexp, config=config,
        )  # fmt: skip
        results.append(out[:, local])
    assert torch.equal(results[0].view(torch.int32), results[1].view(torch.int32))


@pytest.mark.skipif(not _ON_ROCM, reason="Requires a ROCm GPU")
@pytest.mark.parametrize("tokens", [1, 4, 40, 300])
def test_expert_chain_fp16_bitwise(monkeypatch, tokens):
    """w13 GEMM -> SwiGLU fake quantize -> w2 GEMM -> per-source combine, with the
    flag off and on: the hidden NVFP4 values, their amax and the sums are bitwise."""
    from sglang.kernels.ops.gemm import inkling2_marlin_sm90 as marlin_sm90
    from sglang.kernels.ops.moe import inkling2_experts_hip as experts_hip
    from sglang.kernels.ops.moe import inkling2_experts_sm90 as experts_sm90

    _software_dequant_gemm(monkeypatch)
    torch.manual_seed(tokens)
    nexp, n2, k, top_k, start, caps = 16, 512, 1024, 8, 8, (7.0, 7.0)
    w13, s13 = _nvfp4_experts(nexp, n2, k)
    w2, s2 = _nvfp4_experts(nexp, k, n2 // 2)
    x = torch.randn(tokens, k, device="cuda", dtype=torch.bfloat16) * 2
    ids = (
        torch.stack(
            [torch.randperm(2 * nexp, device="cuda")[:top_k] for _ in range(tokens)]
        ).int()
        + start // 2
    )
    flat, rows = ids.flatten(), ids.numel()
    gammas = torch.rand(rows, device="cuda")
    route = experts_hip.route(flat, start, nexp, 64)
    w_amax = torch.rand(nexp, device="cuda") + 0.5
    denominator = torch.tensor([3.0], device="cuda")
    local = (flat >= start) & (flat < start + nexp)

    def run():
        act = experts_hip.activation_dtype(w13.dtype)
        xq, x_amax = experts_sm90.fake_quantize(x, act)
        acc = experts_hip.expert_gemm(
            xq, w13, s13, route, n2, top_k, torch.float32, rows, num_experts=64
        )
        hidden, h_amax = marlin_sm90.swiglu_fake_quantize(
            acc, flat, gammas, (x_amax, w_amax, denominator), start, nexp, top_k,
            caps, act,
        )  # fmt: skip
        down = experts_hip.expert_gemm(
            hidden, w2, s2, route, k, 1, torch.float32, rows, num_experts=64
        )
        sums = marlin_sm90.source_partial(
            down, flat, (h_amax, w_amax, denominator), start, nexp, top_k,
            round_bf16=False,
        )  # fmt: skip
        return hidden[local].float(), h_amax[local], sums

    monkeypatch.setattr(experts_hip, "FP16_EXPERTS", False)
    ref = run()
    monkeypatch.setattr(experts_hip, "FP16_EXPERTS", True)
    got = run()
    for a, b in zip(ref, got):
        assert torch.equal(a.view(torch.int32), b.view(torch.int32))


@pytest.mark.skipif(not _ON_ROCM, reason="Requires a ROCm GPU")
@pytest.mark.parametrize("tokens", [1, 256])
def test_expert_gemm_fp16_subnormal_tile_bitwise(monkeypatch, tokens):
    """Scales <= 2^-3 make every scaled weight |e2m1 x scale| x 2^-14 < 2^-14, i.e. the
    whole FP16 tile is subnormal (down to 2^-24 for 0.5 x 2^-9): flushing would zero
    the result, so it must be nonzero and bitwise the BF16 path's. FP16 cannot
    overflow here: the largest product, 6 x 448 x 2^-14, is about 0.16."""
    from sglang.kernels.ops.moe import inkling2_experts_hip as experts_hip
    from sglang.kernels.ops.moe import inkling2_experts_sm90 as experts_sm90

    _software_dequant_gemm(monkeypatch)
    torch.manual_seed(tokens)
    nexp, n, k, top_k, start = 16, 512, 1024, 8, 16
    w = torch.randint(0, 256, (nexp, n, k // 2), device="cuda", dtype=torch.uint8)
    small = torch.arange(1, 0x21, device="cuda", dtype=torch.uint8)  # (0, 2^-3]
    sign = torch.randint(0, 2, (nexp, n, k // 16), device="cuda", dtype=torch.uint8)
    s = small[torch.randint(0, small.numel(), (nexp, n, k // 16), device="cuda")]
    s = (s | (sign << 7)).view(torch.float8_e4m3fn)
    rows = tokens * top_k
    x = torch.randn(rows, k, device="cuda", dtype=torch.bfloat16) * 2
    ids = torch.stack(
        [torch.randperm(4 * nexp, device="cuda")[:top_k] for _ in range(tokens)]
    ).int()
    route = experts_hip.route(ids.flatten(), start, nexp, 4 * nexp)
    flat = ids.flatten()
    local = ((flat >= start) & (flat < start + nexp)).nonzero().flatten()
    results = []
    for fp16 in (False, True):
        monkeypatch.setattr(experts_hip, "FP16_EXPERTS", fp16)
        xq = experts_sm90.fake_quantize(x, experts_hip.activation_dtype(w.dtype))[0]
        out = experts_hip.expert_gemm(
            xq, w, s, route, n, 1, torch.float32, rows, num_experts=4 * nexp
        )
        results.append(out[:, local])
    assert (
        results[0].abs().amax() > 0
        and results[0].count_nonzero() > 0.9 * results[0].numel()
    )
    assert torch.equal(results[0].view(torch.int32), results[1].view(torch.int32))


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
