"""Muse Spark fused split-K projections (gfx950): bitwise equal to the two-launch paths with either main loop.

The fused kernels reproduce the reference epilogues' FP32 summation orders, which depend on the reference kernels'
one-wave layouts on gfx950; a rewrite of either side that changes an order, or a broken handoff between the programs
of a tile, shows up here as a bit mismatch. Partials are pre-filled with NaN, so a program that reads a partial
before it is visible poisons the output.
"""

import sys
from unittest.mock import patch

import pytest
import torch

from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=150, stage="base-b", runner_config="1-gpu-small-amd-mi35x")

if (
    torch.version.hip is None
    or not torch.cuda.is_available()
    or "gfx950" not in torch.cuda.get_device_properties(0).gcnArchName
):
    pytest.skip("gfx950 only", allow_module_level=True)


from sglang.kernels.ops.attention.qk_norm_rope_cache import (  # noqa: E402
    qk_norm_rope_cache,
    qkv_fp8_qk_norm_rope_cache,
    qkv_proj_qk_norm_rope_cache,
)
from sglang.kernels.ops.attention.qkv_proj_qk_norm_rope_cache_fused import (  # noqa: E402
    qkv_proj_qk_norm_rope_cache_fused,
)
from sglang.kernels.ops.gemm import splitk_tile  # noqa: E402
from sglang.kernels.ops.gemm.bf16_splitk_gemm import (  # noqa: E402
    bf16_splitk_gemm_partials,
)
from sglang.kernels.ops.gemm.fp8w_small_m_gemm import (  # noqa: E402
    fp8_gemm,
    fp8_gemm_applies,
)
from sglang.kernels.ops.gemm.stream_small_m_gemm import (  # noqa: E402
    stream_gemm_partials,
    stream_launch,
)
from sglang.kernels.ops.moe.joint_router_pooler_topk_fused import (  # noqa: E402
    joint_router_pooler_topk_fused,
)
from sglang.kernels.ops.moe.router_pooler_topk import _joint_finish  # noqa: E402

_K = 8192
_SLOTS = 2048
_LOOPS = [
    False,
    pytest.param(
        True, marks=pytest.mark.skipif(not splitk_tile.tlx_available(), reason="no TLX")
    ),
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
    with patch.object(splitk_tile, "fused_splitk_supported", lambda _: False):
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


@pytest.mark.parametrize("n,k", [(4608, 8192), (8192, 4096)])
@pytest.mark.parametrize("m", [1, 16, 17, 24, 25, 32])
def test_stream_partials_match_splitk(m, n, k):
    # Compare every split before the epilogue can hide a transposed tile or a missing row.
    g = torch.Generator(device="cuda").manual_seed(m)
    x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16, generator=g)
    weight = torch.randn(n, k, device="cuda", dtype=torch.bfloat16, generator=g)
    cfg = stream_launch(n, k, m)
    got = stream_gemm_partials(x, weight, n, k, cfg)
    ref = bf16_splitk_gemm_partials(
        x, weight, torch.empty_like(got), block_n=64, block_k=128, split_k=cfg.sk
    )
    assert torch.equal(got, ref)


@pytest.mark.parametrize("m", [129, 256, 257, 512])
def test_fp8_qkv_wide_gemm_and_epilogue(m):
    # Integer FP8 codes keep the FP32 dot exact regardless of split or tile order.
    # Vary both scale vectors so swapping row and channel indices is observable.
    g = torch.Generator(device="cuda").manual_seed(m)

    def operand(rows):
        codes = torch.randint(
            -8, 9, (rows, _K), device="cuda", dtype=torch.float32, generator=g
        )
        scales = torch.rand(rows, device="cuda", generator=g) * 0.02 + 0.01
        return codes.to(torch.float8_e4m3fn), scales

    x, xs = operand(m)
    w, ws = operand(4608)
    assert fp8_gemm_applies(x, (w, ws))
    projected = fp8_gemm(x, xs, (w, ws))
    ref = (x.float() @ w.float().T) * xs[:, None] * ws
    assert torch.equal(projected, ref.bfloat16())

    # Compare the fused outputs and mapped FP8 pages against doing the store
    # after a separately materialized BF16 projection.
    positions = torch.arange(m, device="cuda")
    cos_sin = torch.randn(m, 64, device="cuda", generator=g)
    slots = torch.randperm(_SLOTS, device="cuda", generator=g)[:m]
    slots[::7] = -1
    mapping = torch.randperm(_SLOTS, device="cuda", generator=g)
    scales = torch.tensor([0.5], device="cuda"), torch.tensor([0.25], device="cuda")
    args = slots, mapping, 1e-6, 0.125, *scales
    caches = torch.zeros(4, _SLOTS, 4, 64, device="cuda", dtype=torch.float8_e4m3fn)
    q, k, v, gate = projected.split((2048, 256, 256, 2048), dim=1)
    q, k = qk_norm_rope_cache(q, k, v, positions, cos_sin, caches[0], caches[1], *args)
    got = qkv_fp8_qk_norm_rope_cache(
        x,
        xs,
        (w, ws),
        positions,
        cos_sin,
        caches[2],
        caches[3],
        *args,
        num_heads=32,
        num_kv_heads=4,
    )
    for name, actual, expected in zip(("q", "k", "v", "gate"), got, (q, k, v, gate)):
        assert torch.equal(_bits(actual), _bits(expected)), name
    assert torch.equal(_bits(caches[:2]), _bits(caches[2:])), "KV cache"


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


@pytest.mark.parametrize("use_tlx", _LOOPS)
@pytest.mark.parametrize("m", [8, 16])
@pytest.mark.parametrize("case", ["ties", "nan_row", "nan_experts", "four_finite"])
def test_joint_fused_routes_nonfinite_rows(use_tlx, m, case):
    """Every row gets 8 distinct expert ids in [0, 255], a NaN biased score ranking below every number. tl.argmax in
    the reference repeats ids on such rows, so they are compared against the reference with the NaNs made -inf;
    finite rows, ties included, stay bitwise equal to it."""
    g = torch.Generator(device="cuda").manual_seed(m)
    x = torch.randn(m, _K, device="cuda", dtype=torch.bfloat16, generator=g)
    packed = (torch.randn(4608, _K, device="cuda", generator=g) * 0.02).to(
        torch.bfloat16
    )
    bias = torch.randn(256, device="cuda", generator=g) * 0.1
    norm = torch.randn(4096, device="cuda", generator=g).to(torch.bfloat16)
    if case == "ties":
        # Experts 240-255 share a router row and a winning bias: equal scores, the lowest ids first.
        for half in (4096, 4352):
            packed[half + 240 : half + 256] = packed[half + 240]
        bias[240:] = bias.max() + 1
    elif case == "nan_row":
        x[0] = float("nan")
    elif case == "nan_experts":
        bias[10:200] = float("nan")
    else:
        bias[:252] = float("nan")
    ref_scores, ref_ids, ref_input = _joint_reference(
        x, packed, torch.nan_to_num(bias, nan=-float("inf")), norm, None
    )
    scores, ids, expert_input = joint_router_pooler_topk_fused(
        x, packed, bias, norm, 1.7, 2.5, 1e-6, None, use_tlx=use_tlx
    )
    assert int(ids.min()) >= 0 and int(ids.max()) <= 255
    assert all(len(set(row)) == 8 for row in ids.tolist())
    if case == "nan_row":
        assert ids[0].tolist() == list(range(8))
        ref_scores, ref_ids, ref_input = ref_scores[1:], ref_ids[1:], ref_input[1:]
        scores, ids, expert_input = scores[1:], ids[1:], expert_input[1:]
    if case == "four_finite":
        # The four finite experts first, as ranked by the reference, then the lowest NaN ids.
        assert torch.equal(ids[:, :4], ref_ids[:, :4])
        assert ids[:, 4:].tolist() == [[0, 1, 2, 3]] * m
        return
    assert torch.equal(ids, ref_ids)
    assert torch.equal(_bits(scores), _bits(ref_scores))
    assert torch.equal(_bits(expert_input), _bits(ref_input))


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
