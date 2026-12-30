"""MXFP4 prefill MoE kernels (``mxfp4_prefill_moe``) and the unified SM100/SM103
dispatcher (``cuda_moe_sm100.run_cuda_mxfp4_moe``): FC2 rows against an fp64
reference across dynamic tile_n buckets (64, 128, 192), masked -1 slots, packed
top-k handoff, EP-sharded shapes with non-zero offsets, DeepSeek-V4 SwiGLU
(top_k=6, non-multiple-of-4 token*k tails), flashinfer parity on both C=1
(<= 8192) and M-chunk (> 8192) FC1 specializations, determinism, and T=0 /
<=256 / 257..512 / >512 dispatch."""

import functools
import sys

import pytest
import torch

from sglang.kernels.arch import current_arch
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="4-gpu-b200")

NUM_EXPERTS = 896
TOP_K = 16
HIDDEN = 3584
INTER = 3072

# Mean error relative to the reference RMS (MXFP8 activations and intermediate).
MEAN_REL_TOL = 3e-3
VS_FLASHINFER_TOL = 2e-3


def _supported() -> bool:
    if not torch.cuda.is_available():
        return False
    arch = current_arch()
    return arch.is_sm(10, 0) or arch.is_sm(10, 3)


pytestmark = pytest.mark.skipif(not _supported(), reason="SM100 / SM103 kernels")


def _op():
    from sglang.kernels.ops.moe import mxfp4_prefill_moe

    return mxfp4_prefill_moe


_E2M1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]
_E2M1 = torch.tensor(_E2M1 + [-v for v in _E2M1], dtype=torch.float64)


def _dequant_fp4(packed: torch.Tensor, scales: torch.Tensor) -> torch.Tensor:
    lut = _E2M1.to(packed.device)
    v = torch.stack([lut[(packed & 0xF).long()], lut[(packed >> 4).long()]], dim=-1)
    s = torch.pow(2.0, scales.double() - 127.0)
    return (v.flatten(-2).unflatten(-1, (-1, 32)) * s.unsqueeze(-1)).flatten(-2)


def _dequant_mxfp8(q: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
    sc = torch.pow(2.0, s.double() - 127.0)
    return (q.double().unflatten(-1, (-1, 32)) * sc.unsqueeze(-1)).flatten(-2)


def _quant_dequant_mxfp8(a: torch.Tensor) -> torch.Tensor:
    blk = a.unflatten(-1, (-1, 32))
    amax = blk.abs().amax(-1, keepdim=True).clamp_min(1e-30)
    e = torch.ceil(torch.log2(amax / 448.0)).clamp(-127, 127)
    q = (blk / torch.pow(2.0, e)).clamp(-448, 448).to(torch.float8_e4m3fn)
    return (q.double() * torch.pow(2.0, e)).flatten(-2)


def _situ(gate: torch.Tensor, up: torch.Tensor) -> torch.Tensor:
    return (
        4.0
        * torch.tanh(gate / 4.0)
        * torch.sigmoid(gate)
        * (25.0 * torch.tanh(up / 25.0))
    )


@functools.cache
def _weights():
    """Random checkpoint-layout MXFP4 weights (w13 rows: [gate; up]) and their
    flashinfer_mxfp4 layout (Mxfp4MoEMethod: paired (up_i, gate_i) + permute)."""
    from flashinfer import nvfp4_block_scale_interleave
    from flashinfer.fused_moe.core import get_w2_permute_indices_with_cache

    g = torch.Generator(device="cuda").manual_seed(HIDDEN + INTER + NUM_EXPERTS)
    w13 = torch.randint(
        0,
        256,
        (NUM_EXPERTS, 2 * INTER, HIDDEN // 2),
        dtype=torch.uint8,
        device="cuda",
        generator=g,
    )
    w2 = torch.randint(
        0,
        256,
        (NUM_EXPERTS, HIDDEN, INTER // 2),
        dtype=torch.uint8,
        device="cuda",
        generator=g,
    )
    s13 = torch.randint(
        117,
        122,
        (NUM_EXPERTS, 2 * INTER, HIDDEN // 32),
        dtype=torch.uint8,
        device="cuda",
        generator=g,
    )
    s2 = torch.randint(
        118,
        123,
        (NUM_EXPERTS, HIDDEN, INTER // 32),
        dtype=torch.uint8,
        device="cuda",
        generator=g,
    )

    pair = torch.empty(2 * INTER, dtype=torch.long, device="cuda")
    pair[0::2] = torch.arange(INTER, device="cuda") + INTER
    pair[1::2] = torch.arange(INTER, device="cuda")

    cache = {}
    p13 = get_w2_permute_indices_with_cache(cache, w13[0], 128).cuda()
    q13 = get_w2_permute_indices_with_cache(
        cache, s13[0], 128, num_elts_per_sf=16
    ).cuda()
    p2 = get_w2_permute_indices_with_cache(cache, w2[0], 128).cuda()
    q2 = get_w2_permute_indices_with_cache(cache, s2[0], 128, num_elts_per_sf=16).cuda()

    # Compose pair and p13 once so we never allocate a second 10 GB intermediate.
    p13_paired = pair[p13]
    q13_paired = pair[q13]
    fw13 = torch.empty_like(w13)
    fw2 = torch.empty_like(w2)
    fs13 = torch.empty_like(s13)
    fs2 = torch.empty_like(s2)
    for e in range(NUM_EXPERTS):
        fw13[e] = w13[e][p13_paired]
        fw2[e] = w2[e][p2]
        fs13[e] = nvfp4_block_scale_interleave(s13[e][q13_paired].contiguous()).reshape(
            2 * INTER, HIDDEN // 32
        )
        fs2[e] = nvfp4_block_scale_interleave(s2[e][q2].contiguous()).reshape(
            HIDDEN, INTER // 32
        )
    return (w13, s13, w2, s2), (fw13, fs13, fw2, fs2)


def _inputs(
    num_tokens: int,
    seed: int,
    *,
    invalid: float = 0.0,
    skewed: bool = False,
):
    from flashinfer import mxfp8_quantize

    g = torch.Generator().manual_seed(seed)
    x = torch.randn(num_tokens, HIDDEN, generator=g).to(torch.bfloat16).cuda()
    xq, xs = mxfp8_quantize(x, False)
    xs = xs.view(torch.uint8).reshape(num_tokens, HIDDEN // 32)
    scores = torch.rand(num_tokens, NUM_EXPERTS, generator=g)
    if skewed and num_tokens >= 220:
        # Force hot experts across all three dynamic tile_n buckets (192, 128, 64).
        scores[:210, 0] = 10.0  # 210 -> tile_n=192 + tile_n=64
        scores[:100, 1] = 9.0  # 100 -> tile_n=128
        scores[:12, 2] = 8.0  # 12  -> tile_n=64
    ids = scores.topk(TOP_K, dim=1).indices.to(torch.int32)
    if invalid > 0:
        ids[torch.rand(ids.shape, generator=g) < invalid] = -1
    if skewed and num_tokens >= 2:
        # Entirely masked token must produce a zero finalized row and -1 indices.
        ids[-1, :] = -1
    w = torch.softmax(torch.randn(num_tokens, TOP_K, generator=g), dim=1)
    return xq, xs, ids.cuda(), w.cuda()


def _pack(ids: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    wbits = w.to(torch.bfloat16).view(torch.int16).to(torch.int32) & 0xFFFF
    return ((ids << 16) | wbits).contiguous()


def _reference_rows(xq, xs, ids) -> torch.Tensor:
    (w13, s13, w2, s2), _ = _weights()
    x = _dequant_mxfp8(xq, xs)
    flat = ids.flatten().long()
    valid = (flat >= 0) & (flat < NUM_EXPERTS)
    act = torch.zeros(flat.numel(), INTER, dtype=torch.float64, device="cuda")
    y = torch.full(
        (flat.numel(), HIDDEN), float("nan"), dtype=torch.float64, device="cuda"
    )
    for e in torch.unique(flat[valid]).tolist():
        rows = (flat == e).nonzero().flatten()
        h = x[rows // TOP_K] @ _dequant_fp4(w13[e], s13[e]).T
        act[rows] = _situ(h[:, :INTER], h[:, INTER:])
    act = _quant_dequant_mxfp8(act)
    for e in torch.unique(flat[valid]).tolist():
        rows = (flat == e).nonzero().flatten()
        y[rows] = act[rows] @ _dequant_fp4(w2[e], s2[e]).T
    return y


def _mean_rel(a: torch.Tensor, ref: torch.Tensor) -> float:
    return ((a.double() - ref).abs().mean() / ref.pow(2).mean().sqrt()).item()


def _check_against_ref(gemm2_out, expanded_idx, w, ref_rows) -> None:
    valid = ~ref_rows[:, 0].isnan()
    idx = expanded_idx.long()
    assert torch.all(idx[~valid] == -1), "masked slot without row -1"
    valid_idx = idx[valid]
    assert torch.all((valid_idx >= 0) & (valid_idx < gemm2_out.shape[0]))
    assert torch.unique(valid_idx).numel() == int(valid.sum()), (
        "expanded_idx maps two valid slots to the same permuted row"
    )
    if valid_idx.numel() == 0:
        return
    rows = gemm2_out[valid_idx]
    assert _mean_rel(rows, ref_rows[valid]) < MEAN_REL_TOL
    wv = w.double().flatten() * valid
    full = torch.zeros_like(ref_rows)
    full[valid] = rows.double()
    ref = torch.where(valid.unsqueeze(1), ref_rows, 0.0)
    out = (full * wv.unsqueeze(1)).view(-1, TOP_K, HIDDEN).sum(1)
    ref_out = (ref * wv.unsqueeze(1)).view(-1, TOP_K, HIDDEN).sum(1)
    assert _mean_rel(out, ref_out) < MEAN_REL_TOL


@pytest.mark.parametrize(
    "num_tokens, packed, invalid, skewed",
    [
        (1, False, 0.0, False),
        (257, True, 0.05, True),
        (512, False, 0.05, False),
    ],
    ids=["t1_unpacked", "t257_skewed_packed_masked", "t512_uniform_masked"],
)
def test_mxfp4_prefill_moe_fp64_reference(
    num_tokens: int, packed: bool, invalid: float, skewed: bool
) -> None:
    """Checks FC2 rows and finalized outputs against the fp64 oracle across all
    dynamic tile_n buckets (64, 128, 192), masked -1 slots, and packed weights."""
    _, (fw13, fs13, fw2, fs2) = _weights()
    xq, xs, ids, w = _inputs(
        num_tokens, seed=10 + num_tokens, invalid=invalid, skewed=skewed
    )
    gemm2_out, expanded_idx, weights = _op().mxfp4_prefill_moe(
        xq,
        xs,
        _pack(ids, w) if packed else ids,
        fw13,
        fs13,
        fw2,
        fs2,
        packed=packed,
    )
    torch.cuda.synchronize()
    if packed:
        assert torch.equal(weights, w.to(torch.bfloat16))
    else:
        assert weights is None
    _check_against_ref(gemm2_out, expanded_idx, w, _reference_rows(xq, xs, ids))


@pytest.mark.parametrize("num_tokens", [1024, 8193])
def test_mxfp4_prefill_moe_vs_flashinfer(num_tokens: int) -> None:
    """Checks both FC1 specializations -- C=1 (<= 8192) and M-chunk C=6 with
    SMEM s_xsf cache (> 8192) -- against FlashInfer's trtllm-gen SiTU MoE."""
    from flashinfer.fused_moe import trtllm_fp4_block_scale_routed_moe
    from flashinfer.tllm_enums import ActivationType, RoutingMethodType, SfLayout

    _, (fw13, fs13, fw2, fs2) = _weights()
    xq, xs, ids, w = _inputs(num_tokens, seed=1000 + num_tokens)
    alpha = torch.full((NUM_EXPERTS,), 4.0, dtype=torch.float32, device="cuda")
    beta = torch.full((NUM_EXPERTS,), 25.0, dtype=torch.float32, device="cuda")
    fi_rows, _, fi_idx = trtllm_fp4_block_scale_routed_moe(
        topk_ids=_pack(ids, w),
        routing_bias=None,
        hidden_states=xq,
        hidden_states_scale=xs.view(torch.float8_e4m3fn),
        hidden_states_scale_layout=SfLayout.layout_linear,
        gemm1_weights=fw13,
        gemm1_weights_scale=fs13.view(torch.float8_e4m3fn),
        gemm1_bias=None,
        gemm1_alpha=alpha,
        gemm1_beta=beta,
        gemm1_clamp_limit=None,
        gemm2_weights=fw2,
        gemm2_weights_scale=fs2.view(torch.float8_e4m3fn),
        gemm2_bias=None,
        output1_scale_scalar=None,
        output1_scale_gate_scalar=None,
        output2_scale_scalar=None,
        num_experts=NUM_EXPERTS,
        top_k=TOP_K,
        n_group=None,
        topk_group=None,
        intermediate_size=INTER,
        local_expert_offset=0,
        local_num_experts=NUM_EXPERTS,
        routed_scaling_factor=None,
        routing_method_type=RoutingMethodType.TopK.value,
        activation_type=ActivationType.Situ.value,
        do_finalize=False,
    )
    gemm2_out, expanded_idx, _ = _op().mxfp4_prefill_moe(
        xq, xs, ids, fw13, fs13, fw2, fs2, packed=False
    )
    torch.cuda.synchronize()
    ref = fi_rows[fi_idx.long()].double()
    rel = _mean_rel(gemm2_out[expanded_idx.long()], ref)
    print(f"T={num_tokens}: vs flashinfer mean rel {rel:.2e}")
    assert rel < VS_FLASHINFER_TOL


@pytest.mark.parametrize("num_tokens", [512, 8193])
def test_mxfp4_prefill_moe_deterministic(num_tokens: int) -> None:
    """Block-aggregated L2-atomic scatter may reorder slots within an expert,
    but each routed (token, k) row must remain bitwise identical across calls."""
    _, (fw13, fs13, fw2, fs2) = _weights()
    xq, xs, ids, _ = _inputs(num_tokens, seed=77 + num_tokens, invalid=0.05)
    out_a, idx_a, _ = _op().mxfp4_prefill_moe(xq, xs, ids, fw13, fs13, fw2, fs2)
    out_b, idx_b, _ = _op().mxfp4_prefill_moe(xq, xs, ids, fw13, fs13, fw2, fs2)
    torch.cuda.synchronize()
    valid = (ids.flatten() >= 0) & (ids.flatten() < NUM_EXPERTS)
    assert torch.all(idx_a[~valid] == -1)
    assert torch.all(idx_b[~valid] == -1)
    assert torch.equal(out_a[idx_a[valid].long()], out_b[idx_b[valid].long()])


@pytest.mark.parametrize("num_tokens", [0, 64, 320, 512, 513])
def test_run_cuda_mxfp4_moe_dispatch(num_tokens: int) -> None:
    """Unified dispatcher covers T=0, <= 256 (decode kMaxM=256), 257..512
    (decode kMaxM=512), and > 512 (prefill) in both finalized and deferred modes."""
    # Load quantization before flashinfer_trtllm (pre-existing circular import).
    import sglang.srt.layers.quantization.mxfp4  # noqa: F401
    from sglang.kernels.ops.moe.moe_finalize_fuse_shared import (
        moe_finalize_fuse_shared,
    )
    from sglang.srt.layers.moe.moe_runner.cuda_moe_sm100 import run_cuda_mxfp4_moe

    _, (fw13, fs13, fw2, fs2) = _weights()
    if num_tokens == 0:
        xq = torch.empty((0, HIDDEN), dtype=torch.float8_e4m3fn, device="cuda")
        xs = torch.empty((0, HIDDEN // 32), dtype=torch.uint8, device="cuda")
        ids = torch.empty((0, TOP_K), dtype=torch.int32, device="cuda")
        w = torch.empty((0, TOP_K), dtype=torch.float32, device="cuda")
    else:
        xq, xs, ids, w = _inputs(num_tokens, seed=200 + num_tokens, invalid=0.05)

    out_final = torch.empty((num_tokens, HIDDEN), dtype=torch.bfloat16, device="cuda")
    res_final = run_cuda_mxfp4_moe(
        xq,
        xs,
        _pack(ids, w),
        None,
        fw13,
        fs13,
        fw2,
        fs2,
        activation="situ",
        activation_constants=(4.0, 25.0),
        expert_offset=0,
        out=out_final,
    )
    assert res_final is None

    deferred = run_cuda_mxfp4_moe(
        xq,
        xs,
        _pack(ids, w),
        None,
        fw13,
        fs13,
        fw2,
        fs2,
        activation="situ",
        activation_constants=(4.0, 25.0),
        expert_offset=0,
        out=None,
    )
    assert deferred is not None
    assert deferred.top_k == TOP_K
    if num_tokens == 0:
        assert deferred.gemm2_out.shape == (0, HIDDEN)
        assert deferred.expanded_idx_to_permuted_idx.shape == (0,)
        assert deferred.expert_weights.shape == (0, TOP_K)
        return

    out_from_deferred = torch.empty_like(out_final)
    moe_finalize_fuse_shared(
        deferred.gemm2_out,
        deferred.expanded_idx_to_permuted_idx,
        deferred.expert_weights,
        None,
        TOP_K,
        enable_pdl=True,
        out=out_from_deferred,
    )
    torch.cuda.synchronize()
    assert torch.equal(out_final, out_from_deferred)


def _swiglu(gate: torch.Tensor, up: torch.Tensor, limit: float = 10.0) -> torch.Tensor:
    g = gate.clamp(max=limit)
    return g * torch.sigmoid(g) * up.clamp(-limit, limit)


@functools.cache
def _gen_weights(num_experts: int, hidden: int, inter: int, swiglu: bool):
    from flashinfer import nvfp4_block_scale_interleave
    from flashinfer.fused_moe.core import (
        _maybe_get_cached_w3_w1_permute_indices,
        get_w2_permute_indices_with_cache,
    )

    g = torch.Generator(device="cuda").manual_seed(
        hidden + inter + num_experts + (17 if swiglu else 0)
    )
    w13 = torch.randint(
        0,
        256,
        (num_experts, 2 * inter, hidden // 2),
        dtype=torch.uint8,
        device="cuda",
        generator=g,
    )
    w2 = torch.randint(
        0,
        256,
        (num_experts, hidden, inter // 2),
        dtype=torch.uint8,
        device="cuda",
        generator=g,
    )
    s13 = torch.randint(
        119 if swiglu else 117,
        124 if swiglu else 122,
        (num_experts, 2 * inter, hidden // 32),
        dtype=torch.uint8,
        device="cuda",
        generator=g,
    )
    s2 = torch.randint(
        113 if swiglu else 118,
        118 if swiglu else 123,
        (num_experts, hidden, inter // 32),
        dtype=torch.uint8,
        device="cuda",
        generator=g,
    )
    cache = {}
    if swiglu:
        pw13 = torch.cat([w13[:, inter:], w13[:, :inter]], dim=1)
        ps13 = torch.cat([s13[:, inter:], s13[:, :inter]], dim=1)
        p13 = _maybe_get_cached_w3_w1_permute_indices(cache, pw13[0], 128).cuda()
        q13 = _maybe_get_cached_w3_w1_permute_indices(
            cache, ps13[0], 128, num_elts_per_sf=16
        ).cuda()
    else:
        pair = torch.empty(2 * inter, dtype=torch.long)
        pair[0::2] = torch.arange(inter) + inter
        pair[1::2] = torch.arange(inter)
        pw13, ps13 = w13[:, pair.cuda()], s13[:, pair.cuda()]
        p13 = get_w2_permute_indices_with_cache(cache, pw13[0], 128).cuda()
        q13 = get_w2_permute_indices_with_cache(
            cache, ps13[0], 128, num_elts_per_sf=16
        ).cuda()
    p2 = get_w2_permute_indices_with_cache(cache, w2[0], 128).cuda()
    q2 = get_w2_permute_indices_with_cache(cache, s2[0], 128, num_elts_per_sf=16).cuda()
    fw13, fw2 = pw13[:, p13].contiguous(), w2[:, p2].contiguous()
    fs13, fs2 = torch.empty_like(ps13), torch.empty_like(s2)
    for e in range(num_experts):
        fs13[e] = nvfp4_block_scale_interleave(ps13[e][q13].contiguous()).reshape(
            2 * inter, hidden // 32
        )
        fs2[e] = nvfp4_block_scale_interleave(s2[e][q2].contiguous()).reshape(
            hidden, inter // 32
        )
    return (w13, s13, w2, s2), (fw13, fs13, fw2, fs2)


@pytest.mark.parametrize(
    "local_e, global_e, offset, top_k, hidden, inter, activation, constants, num_tokens",
    [
        (448, 896, 0, 16, 3584, 768, "situ", (4.0, 25.0), 257),
        (448, 896, 448, 16, 3584, 768, "situ", (4.0, 25.0), 513),
        (256, 256, 0, 6, 4096, 512, "swiglu", (10.0,), 3),
        (256, 256, 0, 6, 4096, 512, "swiglu", (10.0,), 257),
        (256, 256, 0, 6, 4096, 512, "swiglu", (10.0,), 513),
        (16, 256, 32, 6, 4096, 512, "swiglu", (10.0,), 32),
    ],
    ids=[
        "k31_ep2_off0_t257",
        "k31_ep2_off448_t513",
        "dsv4_swiglu_k6_t3_odd",
        "dsv4_swiglu_k6_t257_odd",
        "dsv4_swiglu_k6_t513_odd",
        "dsv4_ep16_e16_off32_t32",
    ],
)
def test_mxfp4_prefill_moe_generalized_shapes(
    local_e: int,
    global_e: int,
    offset: int,
    top_k: int,
    hidden: int,
    inter: int,
    activation: str,
    constants: tuple[float, ...],
    num_tokens: int,
) -> None:
    """Checks generalized PrefillShape<E, top_k, H, I> with EP offsets,
    SwiGLU activation, and non-multiple-of-4 top_k=6 tails against fp64."""
    from flashinfer import mxfp8_quantize

    swiglu = activation == "swiglu"
    (w13, s13, w2, s2), (fw13, fs13, fw2, fs2) = _gen_weights(
        local_e, hidden, inter, swiglu
    )
    g = torch.Generator().manual_seed(500 + num_tokens + offset)
    x = torch.randn(num_tokens, hidden, generator=g).to(torch.bfloat16).cuda()
    xq, xs = mxfp8_quantize(x, False)
    xs = xs.view(torch.uint8).reshape(num_tokens, hidden // 32)
    ids = (
        torch.rand(num_tokens, global_e, generator=g)
        .topk(top_k, dim=1)
        .indices.to(torch.int32)
    )
    ids[torch.rand(ids.shape, generator=g) < 0.05] = -1
    ids = ids.cuda()
    w = torch.softmax(torch.randn(num_tokens, top_k, generator=g), dim=1).cuda()

    gemm2_out, expanded_idx, weights = _op().mxfp4_prefill_moe(
        xq,
        xs,
        _pack(ids, w),
        fw13,
        fs13,
        fw2,
        fs2,
        activation=activation,
        activation_constants=constants,
        expert_offset=offset,
        packed=True,
    )
    torch.cuda.synchronize()
    assert torch.equal(weights, w.to(torch.bfloat16))

    xf = _dequant_mxfp8(xq, xs)
    flat = ids.flatten().long() - offset
    valid = (flat >= 0) & (flat < local_e)
    act = torch.zeros(flat.numel(), inter, dtype=torch.float64, device="cuda")
    ref_rows = torch.full(
        (flat.numel(), hidden), float("nan"), dtype=torch.float64, device="cuda"
    )
    for e in torch.unique(flat[valid]).tolist():
        rows = (flat == e).nonzero().flatten()
        h = xf[rows // top_k] @ _dequant_fp4(w13[e], s13[e]).T
        act[rows] = (
            _swiglu(h[:, :inter], h[:, inter:], constants[0])
            if swiglu
            else _situ(h[:, :inter], h[:, inter:])
        )
    act = _quant_dequant_mxfp8(act)
    for e in torch.unique(flat[valid]).tolist():
        rows = (flat == e).nonzero().flatten()
        ref_rows[rows] = act[rows] @ _dequant_fp4(w2[e], s2[e]).T

    idx = expanded_idx.long()
    assert torch.all(idx[~valid] == -1)
    valid_idx = idx[valid]
    assert torch.unique(valid_idx).numel() == int(valid.sum())
    assert _mean_rel(gemm2_out[valid_idx], ref_rows[valid]) < MEAN_REL_TOL


def test_mxfp4_prefill_moe_ep_zero_local_tokens() -> None:
    """When all routed ids fall outside [offset, offset + local_e), every
    expanded_idx slot must be -1 and the kernel must exit cleanly."""
    from flashinfer import mxfp8_quantize

    _, (fw13, fs13, fw2, fs2) = _gen_weights(448, 3584, 768, False)
    g = torch.Generator().manual_seed(999)
    x = torch.randn(320, 3584, generator=g).to(torch.bfloat16).cuda()
    xq, xs = mxfp8_quantize(x, False)
    xs = xs.view(torch.uint8).reshape(320, 3584 // 32)
    ids = torch.randint(0, 448, (320, 16), dtype=torch.int32, device="cuda")
    gemm2_out, expanded_idx, _ = _op().mxfp4_prefill_moe(
        xq, xs, ids, fw13, fs13, fw2, fs2, expert_offset=448, packed=False
    )
    torch.cuda.synchronize()
    assert gemm2_out.shape[1] == 3584
    assert expanded_idx.shape == (320 * 16,)
    assert torch.all(expanded_idx == -1)


@pytest.mark.parametrize("num_tokens", [1024, 8193])
def test_mxfp4_prefill_moe_ep2_vs_flashinfer(num_tokens: int) -> None:
    """EP-sharded K3.1 (E=448, I=768, offset=448) against FlashInfer across
    C=1 (<=8192) and M-chunk C=3 (>8192), validating 32-token TMA FC2 epilogue."""
    from flashinfer import mxfp8_quantize
    from flashinfer.fused_moe import trtllm_fp4_block_scale_routed_moe
    from flashinfer.tllm_enums import ActivationType, RoutingMethodType, SfLayout

    local_e, global_e, offset, inter, hidden, top_k = 448, 896, 448, 768, 3584, 16
    _, (fw13, fs13, fw2, fs2) = _gen_weights(local_e, hidden, inter, False)
    g = torch.Generator().manual_seed(2000 + num_tokens)
    x = torch.randn(num_tokens, hidden, generator=g).to(torch.bfloat16).cuda()
    xq, xs = mxfp8_quantize(x, False)
    xs = xs.view(torch.uint8).reshape(num_tokens, hidden // 32)
    ids = (
        torch.rand(num_tokens, global_e, generator=g)
        .topk(top_k, dim=1)
        .indices.to(torch.int32)
        .cuda()
    )
    w = torch.softmax(torch.randn(num_tokens, top_k, generator=g), dim=1).cuda()

    alpha = torch.full((local_e,), 4.0, dtype=torch.float32, device="cuda")
    beta = torch.full((local_e,), 25.0, dtype=torch.float32, device="cuda")
    fi_rows, _, fi_idx = trtllm_fp4_block_scale_routed_moe(
        topk_ids=_pack(ids, w),
        routing_bias=None,
        hidden_states=xq,
        hidden_states_scale=xs.view(torch.float8_e4m3fn),
        hidden_states_scale_layout=SfLayout.layout_linear,
        gemm1_weights=fw13,
        gemm1_weights_scale=fs13.view(torch.float8_e4m3fn),
        gemm1_bias=None,
        gemm1_alpha=alpha,
        gemm1_beta=beta,
        gemm1_clamp_limit=None,
        gemm2_weights=fw2,
        gemm2_weights_scale=fs2.view(torch.float8_e4m3fn),
        gemm2_bias=None,
        output1_scale_scalar=None,
        output1_scale_gate_scalar=None,
        output2_scale_scalar=None,
        num_experts=global_e,
        top_k=top_k,
        n_group=None,
        topk_group=None,
        intermediate_size=inter,
        local_expert_offset=offset,
        local_num_experts=local_e,
        routed_scaling_factor=None,
        routing_method_type=RoutingMethodType.TopK.value,
        activation_type=ActivationType.Situ.value,
        do_finalize=False,
    )
    gemm2_out, expanded_idx, _ = _op().mxfp4_prefill_moe(
        xq, xs, ids, fw13, fs13, fw2, fs2, expert_offset=offset, packed=False
    )
    torch.cuda.synchronize()
    valid = (ids.flatten() >= offset) & (ids.flatten() < offset + local_e)
    assert torch.all(expanded_idx[~valid] == -1)
    rel = _mean_rel(
        gemm2_out[expanded_idx[valid].long()], fi_rows[fi_idx[valid].long()].double()
    )
    print(f"EP2 T={num_tokens}: vs flashinfer mean rel {rel:.2e}")
    assert rel < VS_FLASHINFER_TOL


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
