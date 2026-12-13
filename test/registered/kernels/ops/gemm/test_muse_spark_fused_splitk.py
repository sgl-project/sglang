"""Muse Spark fused split-K projections (gfx950): bitwise equal to the two-launch paths with either main loop.

The fused kernels reproduce the reference epilogues' FP32 summation orders, which depend on the reference kernels'
one-wave layouts on gfx950; a rewrite of either side that changes an order, or a broken handoff between the programs
of a tile, shows up here as a bit mismatch. Partials are pre-filled with NaN, so a program that reads a partial
before it is visible poisons the output.
"""

import sys

import pytest
import torch

from sglang.kernels.ops.attention.qk_norm_rope_cache import (  # noqa: E402
    qkv_proj_qk_norm_rope_cache,
)
from sglang.kernels.ops.attention.qkv_proj_qk_norm_rope_cache_fused import (  # noqa: E402
    qkv_proj_qk_norm_rope_cache_fused,
)
from sglang.kernels.ops.gemm.bf16_splitk_gemm import (  # noqa: E402
    bf16_splitk_gemm_partials,
)
from sglang.kernels.ops.gemm.splitk_tile import tlx_available  # noqa: E402
from sglang.kernels.ops.moe.joint_router_pooler_topk_fused import (  # noqa: E402
    joint_router_pooler_topk_fused,
)
from sglang.kernels.ops.moe.router_pooler_topk import _joint_finish  # noqa: E402
from sglang.srt.environ import envs  # noqa: E402
from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=120, suite="base-b-test-1-gpu-small-amd-mi35x")

if (
    not torch.cuda.is_available()
    or "gfx950" not in torch.cuda.get_device_properties(0).gcnArchName
):
    pytest.skip("gfx950 only", allow_module_level=True)


_K = 8192
_SLOTS = 2048
_LOOPS = [
    False,
    pytest.param(True, marks=pytest.mark.skipif(not tlx_available(), reason="no TLX")),
]


def _bits(t):
    return (
        t.view(torch.int16)
        if t.dtype == torch.bfloat16
        else t.view(torch.uint8)
        if t.element_size() == 1
        else t
    )


def _qkv_case(m, hq, hk, with_map):
    g = torch.Generator(device="cuda").manual_seed(m * 100 + hq + with_map)
    n = (2 * hq + 2 * hk) * 64
    x = torch.randn(m, _K, device="cuda", dtype=torch.bfloat16, generator=g)
    weight = (torch.randn(n, _K, device="cuda", generator=g) * 0.02).to(torch.bfloat16)
    positions = torch.randint(0, 4096, (m,), device="cuda", generator=g)
    cos_sin = torch.randn(8192, 64, device="cuda", generator=g)
    locations = torch.randperm(_SLOTS, device="cuda", generator=g)[:m]
    locations[::3] = -1  # padded rows skip the cache
    mapping = None
    if with_map:
        mapping = torch.randperm(_SLOTS, device="cuda", generator=g)
        mapping[::5] = -1
    scales = torch.tensor([0.5], device="cuda"), torch.tensor([0.25], device="cuda")
    return x, weight, positions, cos_sin, locations, mapping, scales


def _run_qkv(fn, case, hq, hk, **kwargs):
    x, weight, positions, cos_sin, locations, mapping, (k_scale, v_scale) = case
    cache_k = torch.zeros(_SLOTS, hk, 64, device="cuda", dtype=torch.float8_e4m3fn)
    cache_v = torch.zeros_like(cache_k)
    outs = fn(
        x,
        weight,
        positions,
        cos_sin,
        cache_k,
        cache_v,
        locations,
        mapping,
        1e-6,
        0.125,
        k_scale,
        v_scale,
        num_heads=hq,
        num_kv_heads=hk,
        **kwargs,
    )
    return (*outs, cache_k, cache_v)


@pytest.mark.parametrize("use_tlx", _LOOPS)
@pytest.mark.parametrize("hq,hk", [(16, 2), (32, 4)])
@pytest.mark.parametrize("m", [1, 3, 8, 9, 16, 17, 24, 32])
@pytest.mark.parametrize("with_map", [False, True])
def test_qkv_fused_bitwise(use_tlx, hq, hk, m, with_map):
    case = _qkv_case(m, hq, hk, with_map)
    with envs.SGLANG_ENABLE_ROCM_MUSE_FUSED_SPLITK.override(False):
        ref = _run_qkv(qkv_proj_qk_norm_rope_cache, case, hq, hk)
    n = (2 * hq + 2 * hk) * 64
    for _ in range(2):  # the second call reuses the tile counters the first left zeroed
        partials = torch.full((8, m, n), float("nan"), device="cuda")
        got = _run_qkv(
            qkv_proj_qk_norm_rope_cache_fused,
            case,
            hq,
            hk,
            use_tlx=use_tlx,
            partials=partials,
        )
        for name, r, o in zip(("q", "k", "v", "gate", "k_cache", "v_cache"), ref, got):
            assert torch.equal(_bits(r), _bits(o)), name


def _joint_reference(x, packed, bias, norm, quant_out):
    partial = torch.empty((8, x.shape[0], 4608), device="cuda", dtype=torch.float32)
    bf16_splitk_gemm_partials(x, packed, partial, block_n=64, block_k=128, split_k=8)
    return _joint_finish(partial, 8, x.shape[0], bias, norm, 1.7, 2.5, 1e-6, quant_out)


@pytest.mark.parametrize("use_tlx", _LOOPS)
@pytest.mark.parametrize("m", [1, 5, 8, 13, 16])
@pytest.mark.parametrize("quant", [False, True])
def test_joint_fused_bitwise(use_tlx, m, quant):
    g = torch.Generator(device="cuda").manual_seed(m)
    x = torch.randn(m, _K, device="cuda", dtype=torch.bfloat16, generator=g)
    packed = (torch.randn(4608, _K, device="cuda", generator=g) * 0.02).to(
        torch.bfloat16
    )
    bias = torch.randn(256, device="cuda", generator=g) * 0.1
    norm = torch.randn(4096, device="cuda", generator=g).to(torch.bfloat16)

    def quant_out():
        if not quant:
            return None
        return (
            torch.zeros(m, 2048, device="cuda", dtype=torch.uint8),
            torch.zeros(m, 128, device="cuda", dtype=torch.uint8),
        )

    ref_q = quant_out()
    ref = (*_joint_reference(x, packed, bias, norm, ref_q), *(ref_q or ()))
    for _ in range(2):
        q = quant_out()
        workspace = (
            torch.full((8, m, 4608), float("nan"), device="cuda"),
            torch.full((m, 4608), float("nan"), device="cuda"),
        )
        got = (
            *joint_router_pooler_topk_fused(
                x,
                packed,
                bias,
                norm,
                1.7,
                2.5,
                1e-6,
                q,
                use_tlx=use_tlx,
                workspace=workspace,
            ),
            *(q or ()),
        )
        for name, r, o in zip(
            ("scores", "ids", "expert_input", "mxfp4", "mxfp4_scales"), ref, got
        ):
            assert torch.equal(_bits(r), _bits(o)), name


def test_joint_fused_waits_survive_compilation():
    """The joint kernel's two spin-waits must stay in the compiled kernel on any Triton. Stock ConvertToBufferOps
    erases a spin-wait on a volatile *tensor* load (triton-lang/triton-ext#201); these load scalars, which it keeps."""
    import sglang.kernels.ops.moe.joint_router_pooler_topk_fused as joint

    x = torch.randn(8, _K, device="cuda", dtype=torch.bfloat16)
    packed = torch.zeros(4608, _K, device="cuda", dtype=torch.bfloat16)
    bias = torch.zeros(256, device="cuda")
    norm = torch.ones(4096, device="cuda", dtype=torch.bfloat16)
    joint_router_pooler_topk_fused(
        x, packed, bias, norm, 1.7, 2.5, 1e-6, None, use_tlx=False
    )
    compiled = [
        c
        for dev in joint._joint_fused_kernel.device_caches.values()
        for c in dev[0].values()
    ]
    assert compiled
    for c in compiled:
        assert c.asm["ttgir"].count("scf.while") == 2


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
