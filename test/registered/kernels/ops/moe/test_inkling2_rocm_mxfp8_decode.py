"""SGLANG_OPT_INKLING2_ROCM_MXFP8_INT_DECODE: the integer e4m3 weight decode of
Inkling2's software MXFP8 expert tile (ROCm off gfx950) is bitwise the emulated fp8
convert, for the decode helper alone and for the whole expert GEMM."""

import os
import subprocess
import sys
from types import SimpleNamespace

import pytest
import torch

from sglang.test.ci.ci_register import register_amd_ci, register_cpu_ci

register_cpu_ci(est_time=30, suite="base-a-test-cpu")
register_amd_ci(est_time=60, suite="base-b-test-1-gpu-small-amd-mi35x")
register_amd_ci(est_time=60, suite="base-b-test-1-gpu-small-amd")

_ON_ROCM = torch.cuda.is_available() and torch.version.hip is not None

_ALL_CODES = """
import torch
import triton
import triton.language as tl

from sglang.kernels.ops.moe.inkling2_experts_hip import _e4m3_bits_to_f16


@triton.jit
def decode(B, O):
    i = tl.arange(0, 256)
    tl.store(O + i, _e4m3_bits_to_f16(tl.load(B + i).to(tl.int32)).to(tl.float32))


codes = torch.arange(256, dtype=torch.uint8)
out = torch.empty(256, dtype=torch.float32)
decode[(1,)](codes, out)
ref = codes.view(torch.float8_e4m3fn).to(torch.float32)
finite = (codes & 0x7F) != 0x7F
diff = (out.view(torch.int32) != ref.view(torch.int32)) & finite
assert not diff.any(), [(hex(c), out[c].item(), ref[c].item()) for c in diff.nonzero()]
assert out[~finite].isnan().all()
"""


def test_int_decode_matches_torch_for_all_codes():
    """On the Triton interpreter: every finite code bitwise torch's e4m3 -> FP32, the
    two NaN codes NaN."""
    replay = subprocess.run(
        [sys.executable, "-c", _ALL_CODES],
        env={**os.environ, "TRITON_INTERPRET": "1"},
        capture_output=True,
        text=True,
    )
    assert replay.returncode == 0, replay.stderr[-3000:]


def _software_dequant_gemm(monkeypatch):
    """expert_gemm with _grouped_dequant_gemm rebuilt without NATIVE_CVT (the tile
    gfx942 runs), so gfx950 runners test it too."""
    import types

    import triton
    import triton.language as tl

    from sglang.kernels.ops.moe import inkling2_experts_hip as experts_hip

    fn = experts_hip._grouped_dequant_gemm.fn
    software = dict(fn.__globals__, NATIVE_CVT=tl.constexpr(False))
    kernel = types.FunctionType(fn.__code__, software)
    kernel.__annotations__ = fn.__annotations__
    monkeypatch.setattr(experts_hip, "_grouped_dequant_gemm", triton.jit(kernel))
    monkeypatch.setattr(experts_hip, "NATIVE_CVT", tl.constexpr(False))


@pytest.mark.skipif(not _ON_ROCM, reason="Requires a ROCm GPU")
def test_int_decode_matches_fp8_convert():
    """On device: the helper against Triton's own e4m3 -> FP32 convert."""
    import triton
    import triton.language as tl

    from sglang.kernels.ops.moe.inkling2_experts_hip import _e4m3_bits_to_f16

    @triton.jit
    def decode(S, B, O, R):
        i = tl.arange(0, 256)
        tl.store(O + i, _e4m3_bits_to_f16(tl.load(B + i).to(tl.int32)).to(tl.float32))
        tl.store(R + i, tl.load(S + i).to(tl.float32))

    codes = torch.arange(256, device="cuda", dtype=torch.uint8)
    out, ref = torch.empty(2, 256, device="cuda", dtype=torch.float32)
    decode[(1,)](codes.view(torch.float8_e4m3fn), codes, out, ref)
    finite = (codes & 0x7F) != 0x7F
    assert torch.equal(out.view(torch.int32)[finite], ref.view(torch.int32)[finite])
    assert out[~finite].isnan().all() and ref[~finite].isnan().all()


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
def test_expert_gemm_mxfp8_int_decode_bitwise(monkeypatch, tokens, cfg, gather):
    """The software MXFP8 GEMM with the integer decode is bitwise the emulated-convert
    one, over weights covering every finite e4m3 code (subnormals included)."""
    from sglang.kernels.ops.moe import inkling2_experts_hip as experts_hip
    from sglang.kernels.ops.moe import inkling2_experts_sm90 as experts_sm90
    from sglang.kernels.ops.moe.inkling2_experts_hip import GemmConfig

    _software_dequant_gemm(monkeypatch)
    torch.manual_seed(tokens + gather)
    nexp, n, k, top_k, start = 16, 512, 1024, 8, 16
    finite = torch.tensor(
        [c for c in range(256) if c & 0x7F != 0x7F], device="cuda", dtype=torch.uint8
    )
    w = finite[torch.randint(0, finite.numel(), (nexp, n, k), device="cuda")]
    w = w.view(torch.float8_e4m3fn)
    s = torch.randint(110, 140, (nexp, n, k // 32), device="cuda", dtype=torch.uint8)
    rows = tokens * top_k
    x = torch.randn(rows // gather, k, device="cuda", dtype=torch.bfloat16) * 2
    xq = experts_sm90.fake_quantize_mxfp8(x)
    ids = torch.stack(
        [torch.randperm(4 * nexp, device="cuda")[:top_k] for _ in range(tokens)]
    ).int()
    config = GemmConfig(*cfg) if cfg else None
    route = experts_hip.route(ids.flatten(), start, nexp, 4 * nexp)
    flat = ids.flatten()
    local = ((flat >= start) & (flat < start + nexp)).nonzero().flatten()
    results = []
    for int_decode in (False, True):
        monkeypatch.setattr(experts_hip, "MXFP8_INT_DECODE", int_decode)
        out = experts_hip.expert_gemm(
            xq, w, s, route, n, gather, torch.bfloat16, rows,
            num_experts=4 * nexp, config=config,
        )  # fmt: skip
        results.append(out[:, local])
    assert torch.equal(results[0].view(torch.int16), results[1].view(torch.int16))


@pytest.mark.parametrize("dtype", [torch.float8_e4m3fnuz, torch.float8_e5m2])
def test_mxfp8_int_decode_rejects_non_e4m3fn_weights(monkeypatch, dtype):
    """The integer decode reads raw OCP e4m3fn bytes, so any other dtype (e.g. the
    fnuz variant) must fail loudly instead of being silently misdecoded."""
    import triton.language as tl

    from sglang.kernels.ops.moe import inkling2_experts_hip as experts_hip

    monkeypatch.setattr(experts_hip, "NATIVE_CVT", tl.constexpr(False))
    monkeypatch.setattr(experts_hip, "MXFP8_INT_DECODE", True)
    weight = torch.zeros((1, 32, 128), dtype=dtype)
    scales = torch.zeros((1, 32, 4), dtype=torch.uint8)
    x = torch.zeros((1, 128), dtype=torch.bfloat16)
    route = SimpleNamespace(dst2src=None, counts=None, offsets=None)
    with pytest.raises(TypeError, match="float8_e4m3fn"):
        experts_hip.expert_gemm(
            x, weight, scales, route, 32, 1, torch.bfloat16, 1, num_experts=1
        )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
