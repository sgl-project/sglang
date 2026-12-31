"""ROCm tests for Triton sparse MLA launch tuning."""

import math
from types import SimpleNamespace

import pytest
import torch

import sglang.kernels.ops.attention.dsa.sparse_mla_decode_gfx950 as mla_gfx950
import sglang.kernels.ops.attention.dsa.triton_sparse_mla as tsm
from sglang.kernels.ops.attention.dsa import sparse_mla_prefill_gfx950
from sglang.kernels.ops.attention.dsa.mla_v_absorb import (
    REDUCE_MAX_TOKENS,
    MlaValueProjection,
    mla_reduce_v_absorb,
    mla_v_absorb,
)
from sglang.kernels.ops.attention.dsa.transform_index import (
    transform_index_page_table_dcp,
)
from sglang.kernels.ops.attention.dsa.triton_sparse_mla import (
    _IS_FNUZ,
    _cu_count,
    _cu_count_for_device,
    _decode_splitk_splits,
    _is_gfx950_sparse_mla_fp8,
    _page_offsets_fit_i32,
    _reduce_d_chunk,
    _sparse_mla_reduce_kernel,
    triton_sparse_mla_fwd,
)
from sglang.kernels.ops.attention.dsa.triton_sparse_mla_decode import (
    _get_splitk_bufs,
    _splitk_bufs,
    triton_sparse_mla_decode_splitk,
)
from sglang.kernels.ops.quantization.dsa_quant_k_cache import quantize_k_cache
from sglang.srt.layers.attention.dsa import dsa_backend_hip
from sglang.srt.utils import is_gfx95_supported, is_hip
from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=640, stage="base-a-jit-kernel-unit", runner_config="amd")
# backend-specific: the topk_length prefill path is gfx950-only.
register_amd_ci(est_time=35, suite="base-b-test-1-gpu-small-amd-mi35x")
pytestmark = pytest.mark.skipif(not is_hip(), reason="ROCm only")

_IS_GFX950 = is_hip() and _is_gfx950_sparse_mla_fp8(
    torch.float8_e4m3fn, 16, 512, 64, 576
)


def test_cu_count_uses_tensor_device(monkeypatch):
    requested = []

    def get_device_core_count(device):
        requested.append(device)
        return 123

    _cu_count_for_device.cache_clear()
    monkeypatch.setattr(
        "sglang.kernels.ops.attention.dsa.triton_sparse_mla.get_device_core_count",
        get_device_core_count,
    )
    monkeypatch.setattr(
        torch.cuda,
        "current_device",
        lambda: pytest.fail("current_device must not be used"),
    )
    assert _cu_count(torch.device("cuda:7")) == 123
    assert requested == [7]
    _cu_count_for_device.cache_clear()


def test_page_offset_i32_boundary():
    max_pages = ((1 << 31) - 1) // 576
    assert _page_offsets_fit_i32(max_pages, 576)
    assert not _page_offsets_fit_i32(max_pages + 1, 576)


def test_gfx950_fp8_gate_supports_tp8_prefill(monkeypatch):
    monkeypatch.setattr(
        "sglang.kernels.ops.attention.dsa.triton_sparse_mla.is_gfx95_supported",
        lambda: True,
    )
    for heads in (8, 16):
        assert _is_gfx950_sparse_mla_fp8(torch.float8_e4m3fn, heads, 512, 64, 576)
    assert not _is_gfx950_sparse_mla_fp8(torch.float8_e4m3fn, 4, 512, 64, 576)


def test_splitk_workspaces_are_graph_and_stream_safe():
    workspace = []
    device = torch.device("cuda")
    _get_splitk_bufs(1, 1, 16, 4, device, workspace)
    first = workspace[0]
    grown_bs = 2 * first[0].numel() // 16
    _get_splitk_bufs(grown_bs, 1, 16, 4, device, workspace)
    assert len(workspace) == 2
    assert workspace[0][0] is first[0]
    assert workspace[0][1] is first[1]

    # Capacity is rounded up, so a run of growing shapes must not allocate per shape.
    for extra in range(1, 9):
        _get_splitk_bufs(grown_bs + extra, 1, 16, 4, device, workspace)
    assert len(workspace) == 3

    _splitk_bufs.clear()
    streams = [torch.cuda.Stream(), torch.cuda.Stream()]
    pointers = []
    for stream in streams:
        with torch.cuda.stream(stream):
            lse, _ = _get_splitk_bufs(1, 1, 16, 4, device)
            pointers.append(lse.data_ptr())
    assert pointers[0] != pointers[1]
    _splitk_bufs.clear()


@pytest.mark.skipif(not _IS_GFX950, reason="topk_length path is gfx950-only")
@pytest.mark.parametrize("topk", [2048, 2050])
def test_short_prefill_index_bound_matches_full_scan(topk):
    torch.manual_seed(29)
    seq, heads, value_dim, tail_dim = 5, 16, 512, 64
    q = torch.randn(
        seq, heads, value_dim + tail_dim, device="cuda", dtype=torch.bfloat16
    )
    kv = (
        torch.randn(256, 1, value_dim + tail_dim, device="cuda")
        .clamp_(-2, 2)
        .to(torch.float8_e4m3fn)
    )
    indices = torch.full((seq, 1, topk), -1, device="cuda", dtype=torch.int32)
    for row in range(seq - 1):
        positions = torch.arange(row + 1, device="cuda") * 31 + 5
        indices[row, 0, positions] = torch.randint(
            0, kv.shape[0], (row + 1,), device="cuda", dtype=torch.int32
        )

    args = (
        q[:, :, :value_dim],
        q[:, :, value_dim:],
        kv,
        indices,
        value_dim**-0.5,
        value_dim,
    )
    expected = triton_sparse_mla_fwd(*args)
    actual = triton_sparse_mla_fwd(*args, max_topk_length=128)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def _snr_db(ref, out):
    noise = (out.float() - ref).pow(2).mean()
    return float(10 * torch.log10(ref.pow(2).mean() / noise))


def _fp8_64h_decode_inputs(seq, tail_invalid):
    """GLM-5.2 decode inputs: 64 heads, fp8 576-wide rows, topk 2048."""
    torch.manual_seed(seq)
    heads, value_dim, tail_dim, topk = 64, 512, 64, 2048

    def fp8_randn(*shape):
        return torch.randn(*shape, device="cuda").clamp_(-4, 4).to(torch.float8_e4m3fn)

    kv = fp8_randn(1 << 16, 1, value_dim + tail_dim)
    q_nope = fp8_randn(seq, heads, value_dim)
    q_rope = fp8_randn(seq, heads, tail_dim)
    indices = torch.randint(
        0, kv.shape[0], (seq, 1, topk), device="cuda", dtype=torch.int32
    )
    if tail_invalid:
        lengths = torch.randint(256, topk, (seq,), device="cuda")
        pos = torch.arange(topk, device="cuda")
        indices[:, 0] = torch.where(pos < lengths[:, None], indices[:, 0], -1)
    return q_nope, q_rope, kv, indices


@pytest.mark.skipif(not _IS_GFX950, reason="decode plan is gfx950-only")
@pytest.mark.parametrize("seq", [15, 16, 48, 60, 96, 128])
@pytest.mark.parametrize("tail_invalid", [False, True])
def test_gfx950_fp8_64h_decode_plan_matches_reference(seq, tail_invalid, monkeypatch):
    """GLM-5.2 decode / MTP-verify shape (64 heads, fp8 cache, topk 2048): the
    BLOCK_H == H split-K plan serves exactly the rows that get 2..16 KV splits
    (16..128 rows on 256 CUs), and every row count stays within fp8 tolerance
    of an fp32 reference, with and without a -1 tail on the index rows."""
    launches = []
    splitk = tsm._triton_sparse_mla_fwd_splitk

    def spy(*args, **kwargs):
        launches.append(kwargs.get("decode_tuned", False))
        return splitk(*args, **kwargs)

    monkeypatch.setattr(tsm, "_triton_sparse_mla_fwd_splitk", spy)
    q_nope, q_rope, kv, indices = _fp8_64h_decode_inputs(seq, tail_invalid)
    out = triton_sparse_mla_fwd(q_nope, q_rope, kv, indices, 0.0625, 512)
    splits = _cu_count(q_nope.device) // seq
    assert any(launches) == (2 <= splits <= 16)
    q = torch.cat([q_nope, q_rope], dim=-1)
    ref, _ = _sparse_mla_reference(q, kv, indices[:, 0], 0.0625, 512)
    assert _snr_db(ref, out.reshape(ref.shape)) > 35.0


@pytest.mark.skipif(not _IS_GFX950, reason="decode plan is gfx950-only")
@pytest.mark.parametrize("seq", [48, 96])
def test_gfx950_fp8_64h_return_lse_matches_reference(seq):
    """The 64-head fp8 decode shape with return_lse, which bypasses the
    output-only decode plan: output and natural-log LSE match an fp32 reference."""
    q_nope, q_rope, kv, indices = _fp8_64h_decode_inputs(seq, tail_invalid=True)
    out, lse = triton_sparse_mla_fwd(
        q_nope, q_rope, kv, indices, 0.0625, 512, return_lse=True
    )
    q = torch.cat([q_nope, q_rope], dim=-1)
    ref, ref_lse = _sparse_mla_reference(q, kv, indices[:, 0], 0.0625, 512)
    assert _snr_db(ref, out.reshape(ref.shape)) > 35.0
    torch.testing.assert_close(lse, ref_lse * math.log(2), rtol=0, atol=1e-2)


def test_decode_plan_leaves_few_rows_to_the_block_h16_path():
    """At 1-15 rows on 256 CUs the decode plan would need more than 16 splits,
    where it measured slower than the BLOCK_H=16 path."""
    assert _decode_splitk_splits(6, 2048, 64, 256) is None
    assert _decode_splitk_splits(15, 2048, 64, 256) is None
    assert _decode_splitk_splits(16, 2048, 64, 256) == 16
    assert _decode_splitk_splits(60, 2048, 64, 256) == 4
    assert _decode_splitk_splits(128, 2048, 64, 256) == 2
    assert _decode_splitk_splits(129, 2048, 64, 256) is None


@pytest.mark.parametrize("active_splits", [2, 4])
def test_reduce_d_chunk_is_bitwise_identical(active_splits):
    torch.manual_seed(active_splits)
    batch, heads, value_dim = 96, 16, 512
    lse = torch.randn(batch, active_splits, heads, device="cuda")
    acc = torch.randn(
        batch, active_splits, heads, value_dim, device="cuda", dtype=torch.bfloat16
    )

    def run(d_chunk):
        out = torch.empty(batch, heads, value_dim, device="cuda", dtype=torch.bfloat16)
        _sparse_mla_reduce_kernel[(batch, heads, value_dim // d_chunk)](
            lse,
            acc,
            out,
            H=heads,
            D_V=value_dim,
            KV_SPLITS=active_splits,
            ACTIVE_SPLITS=active_splits,
            ACTIVE_SPLITS_POW2=active_splits,
            D_CHUNK=d_chunk,
            BLOCK_K=64,
            num_warps=4,
        )
        return out

    torch.testing.assert_close(
        run(_reduce_d_chunk(active_splits, batch * heads)), run(64), rtol=0, atol=0
    )


def _reduce_reference(lse, acc, heads, active_splits):
    """The plain split-K plan's reduce: [rows, heads, d_v] bf16 latent."""
    rows, kv_splits, _, d_v = acc.shape
    out = torch.empty(rows, heads, d_v, device=acc.device, dtype=torch.bfloat16)
    _sparse_mla_reduce_kernel[(rows, heads, d_v // 64)](
        lse,
        acc,
        out,
        H=heads,
        D_V=d_v,
        KV_SPLITS=kv_splits,
        ACTIVE_SPLITS=active_splits,
        ACTIVE_SPLITS_POW2=tsm._next_pow2(active_splits),
        D_CHUNK=64,
        BLOCK_K=64,
        num_warps=4,
    )
    return out


def _gated_absorb_reference(latent, w_vc, gate):
    """bf16(latent @ w_vc), gated as kimi_k3_mla_output_gate rounds it."""
    y = torch.einsum("rhk,hkv->rhv", latent.float(), w_vc.float()).bfloat16()
    return y if gate is None else _gate_reference(y, gate)


def _gate_reference(y, gate):
    return (y.reshape(gate.shape) * torch.sigmoid(gate)).view(y.shape)


@pytest.mark.parametrize("gated", [False, True])
@pytest.mark.parametrize("rows", range(1, REDUCE_MAX_TOKENS + 1))
def test_reduce_v_absorb_keeps_both_bf16_roundings(rows, gated):
    """Bit for bit against the unfused chain: power-of-two merge weights and small
    integer partials make every fp32 sum exact, so only the bf16 roundings remain.
    NaN past active_splits and in the padded heads must never be read."""
    torch.manual_seed(rows)
    heads, h_padded, kv_splits, active, k_dim, v_dim = 12, 16, 32, 30, 512, 128
    dev = "cuda"
    lse = torch.full((rows, kv_splits, h_padded), 1000.0, device=dev)
    acc = torch.full(
        (rows, kv_splits, h_padded, k_dim), float("nan"), device=dev
    ).bfloat16()
    acc[:, :active, :heads] = torch.randint(
        -256, 257, (rows, active, heads, k_dim), device=dev
    ).bfloat16()
    top = torch.randn(rows, 1, heads, device=dev) * 4
    lse[:, :active, :heads] = top - 200.0
    for t in range(rows):
        for h in range(heads):
            live = torch.randperm(active, device=dev)[: 1 << (t + h) % 5]
            lse[t, live, h] = top[t, 0, h]
    w_vc = (
        torch.randint(-4, 5, (heads, v_dim, k_dim), device=dev)
        .bfloat16()
        .transpose(1, 2)
    )
    gate = (
        torch.randn(rows, heads * v_dim, device=dev, dtype=torch.bfloat16)
        if gated
        else None
    )

    out = torch.empty(rows, heads, v_dim, device=dev, dtype=torch.bfloat16)
    mla_reduce_v_absorb(
        lse_partial=lse,
        acc_partial=acc,
        active_splits=active,
        w_vc=w_vc,
        out=out,
        gate=gate,
    )
    latent = _reduce_reference(lse, acc, heads, active)
    expected = _gated_absorb_reference(latent, w_vc, gate)
    assert torch.equal(out.view(torch.int16), expected.view(torch.int16))


@pytest.mark.skipif(not _IS_GFX950, reason="the 16-row HIP split plan is gfx950-only")
@pytest.mark.parametrize("seq", [1, 8, REDUCE_MAX_TOKENS, REDUCE_MAX_TOKENS + 1, 16])
def test_value_projection_through_sparse_mla(seq):
    """Kimi-K3.1 verify at TP8: served up to REDUCE_MAX_TOKENS rows (eager and graph
    replay), declined past that. A served result may differ from the unfused
    chain only by the latent's and the output's bf16 roundings."""
    heads, v_dim = 12, 128
    kv, _, q_nope, q_rope, idx = _scaled_kv_case(seq, heads, 2048, 8192, seed=seq)
    sm_scale = 576**-0.5
    torch.manual_seed(seq + 100)
    w_vc = (
        (torch.randn(heads, v_dim, 512, device="cuda") * 0.05)
        .bfloat16()
        .transpose(1, 2)
    )
    gate = torch.randn(seq, heads * v_dim, device="cuda", dtype=torch.bfloat16)
    out = torch.full((seq, heads, v_dim), float("nan"), device="cuda").bfloat16()
    request = MlaValueProjection(weight=w_vc, out=out, gate=gate)

    def run():
        return triton_sparse_mla_fwd(
            q_nope, q_rope, kv, idx.unsqueeze(1), sm_scale, value_projection=request
        )

    if seq > REDUCE_MAX_TOKENS or seq >= tsm._HIP_SPLIT_MIN_ROWS:
        # a request reused from a served call must not stay marked done
        request.projected = True
        run()
        assert not request.projected
        assert out.isnan().all()
        return
    # the LSE belongs to the latent, so a call that returns it is not projected
    request.projected = True
    with_lse = triton_sparse_mla_fwd(
        q_nope,
        q_rope,
        kv,
        idx.unsqueeze(1),
        sm_scale,
        return_lse=True,
        value_projection=request,
    )
    assert not request.projected
    assert out.isnan().all()
    plain = triton_sparse_mla_fwd(
        q_nope, q_rope, kv, idx.unsqueeze(1), sm_scale, return_lse=True
    )
    assert torch.equal(with_lse[0], plain[0]) and torch.equal(with_lse[1], plain[1])
    run()
    assert request.projected
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        run()
    q_nope.normal_(0.0, 0.1)
    gate.normal_()
    out.fill_(float("nan"))
    graph.replay()

    latent = triton_sparse_mla_fwd(q_nope, q_rope, kv, idx.unsqueeze(1), sm_scale)[0]
    y = _gated_absorb_reference(latent, w_vc, None)
    expected = _gate_reference(y, gate).float()
    s = torch.sigmoid(gate).float().view(expected.shape)
    spread = torch.einsum("rhk,hkv->rhv", latent.float().abs(), w_vc.float().abs())
    eps = 2.0**-7
    bound = eps * s * (spread + y.float().abs()) + eps * expected.abs()
    assert ((out.float() - expected).abs() <= bound).all()


def _dcp_decode_table(dcp_size, topk, num_slots):
    """Rows covering a single owner, all -1, one slot, a -1-interleaved row,
    and full rows, so some ranks see empty rows."""
    rows = torch.full((6, topk), -1, dtype=torch.int32)
    owner_only = torch.randperm(num_slots // dcp_size)[:300] * dcp_size
    rows[0, : owner_only.numel()] = owner_only.to(torch.int32)
    rows[2] = torch.randperm(num_slots)[:topk].to(torch.int32)
    rows[3, 0] = 5
    rows[4, ::2][:200] = torch.randperm(num_slots)[:200].to(torch.int32)
    rows[5] = torch.randperm(num_slots)[:topk].to(torch.int32)
    return rows.cuda()


def _sparse_mla_reference(q, kv, indices, sm_scale, d_v):
    out = torch.zeros(*q.shape[:2], d_v, device=q.device)
    lse = torch.full(q.shape[:2], float("-inf"), device=q.device)
    for row in range(q.shape[0]):
        slots = indices[row][indices[row] >= 0].long()
        if slots.numel() == 0:
            continue
        keys = kv[slots, 0].float()
        scores = q[row].float() @ keys.T * sm_scale
        out[row] = torch.softmax(scores, dim=-1) @ keys[:, :d_v]
        lse[row] = torch.logsumexp(scores, dim=-1) / math.log(2)
    return out, lse


@pytest.mark.parametrize("kv_splits", [1, 4])
@pytest.mark.parametrize("heads", [16, 64])
@pytest.mark.parametrize("fp8", [False, True])
def test_dcp_owned_count_decode_merges_to_full_kv(fp8, heads, kv_splits):
    torch.manual_seed(heads + kv_splits)
    dcp_size, topk, num_slots, d_v, d_tail = 4, 512, 4096, 512, 64
    sm_scale = (d_v + d_tail) ** -0.5
    kv_dtype = (
        (torch.float8_e4m3fnuz if _IS_FNUZ else torch.float8_e4m3fn)
        if fp8
        else torch.bfloat16
    )
    kv = torch.randn(num_slots, 1, d_v + d_tail, device="cuda").clamp_(-2, 2)
    kv = kv.to(kv_dtype)
    q = torch.randn(6, heads, d_v + d_tail, device="cuda", dtype=torch.bfloat16)
    indices = _dcp_decode_table(dcp_size, topk, num_slots)

    outs, lses = [], []
    for rank in range(dcp_size):
        local_indices, owned_counts = transform_index_page_table_dcp(
            indices, dcp_size, rank
        )
        out, lse = triton_sparse_mla_decode_splitk(
            q[..., :d_v],
            q[..., d_v:],
            kv[rank::dcp_size].contiguous(),
            local_indices.unsqueeze(1),
            sm_scale,
            d_v,
            kv_splits=kv_splits,
            return_lse=True,
            lengths=owned_counts,
        )
        assert torch.isfinite(lse).all()
        outs.append(out[0].float())
        lses.append(lse)

    lse_all = torch.stack(lses)
    lse_max = lse_all.max(dim=0).values
    weights = torch.exp2(lse_all - lse_max)
    merged = (weights.unsqueeze(-1) * torch.stack(outs)).sum(0) / weights.sum(
        0
    ).unsqueeze(-1)
    merged_lse = lse_max + torch.log2(weights.sum(0))

    q_ref = q.to(kv_dtype) if fp8 else q
    expected, expected_lse = _sparse_mla_reference(q_ref, kv, indices, sm_scale, d_v)
    atol = 3e-2 if fp8 else 1e-2
    torch.testing.assert_close(merged, expected, rtol=0, atol=atol)
    non_empty = (indices >= 0).any(dim=-1)
    torch.testing.assert_close(
        merged_lse[non_empty], expected_lse[non_empty], rtol=0, atol=atol
    )


def _scaled_fp8_ds_mla_kv(pool, seed):
    """[pool, 1, 656] fp8_ds_mla rows from the cache writer Kimi-K3.1 uses, and the
    fp32 keys they hold (fp8 NoPE x per-128 fp32 scale, bf16 RoPE)."""
    torch.manual_seed(seed)
    k = (torch.randn(pool, 1, 576, device="cuda") * 2).bfloat16()
    kv = quantize_k_cache(k.unsqueeze(1), scale_ue8m0=True).view(pool, 1, -1)
    raw = kv.view(torch.uint8)[:, 0]
    nope = raw[:, :512].view(torch.float8_e4m3fn).float()
    scales = raw[:, 512:528].contiguous().view(torch.float32)
    rope = raw[:, 528:].contiguous().view(torch.bfloat16).float()
    keys = torch.cat([nope * scales.repeat_interleave(128, -1), rope], -1)
    return kv.view(torch.uint8), keys


def _scaled_kv_reference(q_nope, q_rope, keys, idx, sm_scale):
    q = torch.cat([q_nope.float(), q_rope.float()], -1)
    rows = keys[idx.clamp(min=0).long()]
    s = torch.einsum("thd,tkd->thk", q, rows) * sm_scale
    s = s.masked_fill((idx < 0)[:, None, :], float("-inf"))
    return torch.einsum("thk,tkd->thd", torch.softmax(s, -1), rows[..., :512])


def _scaled_kv_case(seq, heads, topk, pool, seed):
    kv, keys = _scaled_fp8_ds_mla_kv(pool, seed)
    q_nope = torch.randn(seq, heads, 512, device="cuda", dtype=torch.bfloat16) * 0.1
    q_rope = torch.randn(seq, heads, 64, device="cuda", dtype=torch.bfloat16) * 0.1
    idx = torch.randint(0, pool, (seq, topk), device="cuda", dtype=torch.int32)
    idx[: max(1, seq // 4), -300:] = -1
    return kv, keys, q_nope, q_rope, idx


def _rel_err(out, ref):
    return ((out.float() - ref).norm() / ref.norm()).item()


@pytest.mark.parametrize("kv_dtype", [torch.uint8, torch.float8_e4m3fn])
@pytest.mark.parametrize("seq", [6, 1024])  # split-K, and single-pass past the CUs
def test_scaled_kv_prefill_matches_reference(seq, kv_dtype):
    """Kimi-K3.1's fp8_ds_mla rows (TP8: 12 heads) are dequantized before BF16 dots."""
    kv, keys, q_nope, q_rope, idx = _scaled_kv_case(seq, 12, 2048, 8192, seed=seq)
    sm_scale = 576**-0.5

    out = triton_sparse_mla_fwd(
        q_nope, q_rope, kv.view(kv_dtype), idx.unsqueeze(1), sm_scale
    )

    ref = _scaled_kv_reference(q_nope, q_rope, keys, idx, sm_scale)
    assert _rel_err(out[0], ref) < 4e-3


@pytest.mark.parametrize("kv_splits", [None, 1])
@pytest.mark.parametrize("bs", [1, 8, 48])
def test_scaled_kv_decode_matches_reference(bs, kv_splits):
    kv, keys, q_nope, q_rope, idx = _scaled_kv_case(bs, 12, 2048, 8192, seed=bs)
    sm_scale = 576**-0.5

    out = triton_sparse_mla_decode_splitk(
        q_nope, q_rope, kv, idx.unsqueeze(1), sm_scale, kv_splits=kv_splits
    )

    ref = _scaled_kv_reference(q_nope, q_rope, keys, idx, sm_scale)
    assert _rel_err(out[0], ref) < 4e-3


_DEVICE = "cuda"
_DV, _DR, _TOPK, _N = 512, 64, 2048, 16384
_PREFILL_POOL = 8192


def _keys_reference(q, keys, idx, sm_scale):
    """fp32 (out, natural-log lse) over each row's keys; -1 selects nothing, and a
    row with no key gives 0 and -inf."""
    gathered = keys[idx.clamp(min=0).long()]
    scores = torch.einsum("thd,tkd->thk", q, gathered) * sm_scale
    scores = scores.masked_fill((idx < 0)[:, None, :], float("-inf"))
    lse = torch.logsumexp(scores, -1)
    out = torch.einsum(
        "thk,tkd->thd", torch.softmax(scores, -1).nan_to_num(0.0), gathered[..., :512]
    )
    return out, lse


@pytest.mark.parametrize("hardware", [False, True], ids=["software", "gfx950"])
@pytest.mark.parametrize(
    "reader,natural", [("split_dim", True), ("fused", False), ("split_k", True)]
)
def test_mxfp4_reader_matches_dense_keys(monkeypatch, reader, natural, hardware):
    if hardware and not tsm._mxfp4_hw_unpack_supported(torch.cuda.current_device()):
        pytest.skip("native pair conversion requires gfx950")
    monkeypatch.setattr(tsm, "_mxfp4_hw_unpack_supported", lambda _: hardware)
    torch.manual_seed(31)
    device = "cuda"
    # Deliberate row padding would be read as the next slot with a 400-byte stride.
    pages = torch.full((96, 1, 416), 0xFF, dtype=torch.uint8, device=device)
    rows = pages[..., :400]
    codes = torch.randint(16, (96, 512), device=device)
    exponents = torch.randint(-3, 1, (96, 16), device=device)
    rope = torch.randn(96, 64, device=device, dtype=torch.bfloat16)
    rows[:, 0, :256] = codes[:, ::2] | (codes[:, 1::2] << 4)
    rows[:, 0, 256:272] = exponents + 127
    rows[:, 0, 272:] = rope.view(torch.uint8)
    e2m1 = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], device=device)
    latent = e2m1[codes & 7] * torch.where(codes < 8, 1, -1)
    latent = latent * exponents.float().exp2().repeat_interleave(32, 1)
    keys = torch.cat((latent, rope), 1)
    lengths = torch.tensor([65, 0, 1], dtype=torch.int32, device=device)
    idx = torch.full((3, 128), -1, dtype=torch.int32, device=device)
    idx[0, :65] = torch.randperm(96, device=device)[:65]
    idx[2, 0] = 90
    q = torch.randn(3, 12, 576, device=device, dtype=torch.bfloat16)
    scale = 576**-0.5
    args = (q[..., :512], q[..., 512:], rows, idx.unsqueeze(1), scale)
    if reader == "split_dim":
        out, lse = tsm._triton_sparse_mla_fwd_single(
            *args, return_lse=True, kv_format="mxfp4"
        )
    else:
        out, lse = triton_sparse_mla_decode_splitk(
            *args,
            lengths=lengths,
            kv_splits=1 if reader == "fused" else 2,
            return_lse=True,
            natural_lse=natural,
            kv_format="mxfp4",
        )
    expected, log_e = _keys_reference(q.float(), keys, idx, scale)
    torch.testing.assert_close(out[0].float(), expected, rtol=0, atol=3e-2)
    keep = lengths > 0
    log_ref = log_e if natural else log_e / math.log(2)
    torch.testing.assert_close(lse[keep], log_ref[keep], rtol=0, atol=1e-3)
    assert torch.all(out[0, ~keep] == 0)
    if natural:
        assert torch.isneginf(lse[~keep]).all()
    else:
        assert torch.isfinite(lse[~keep]).all() and (lse[~keep] < -1e8).all()


def test_mxfp4_writer_roundtrip():
    from sglang.kernels.ops.kvcache.dsa_quant_mxfp4 import set_mla_kv_buffer_mxfp4
    from sglang.kernels.selector import get_kernel

    assert get_kernel("kvcache.set_mla_kv_buffer_mxfp4") is set_mla_kv_buffer_mxfp4
    torch.manual_seed(37)
    device = "cuda"
    cache = torch.full((8, 1, 400), 0xA5, dtype=torch.uint8, device=device)
    # Exact E2M1 grid values scaled by 2^-1 so encode->decode is lossless.
    grid = torch.tensor(
        [-3.0, -2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0, 3.0], device=device
    )
    k_nope = grid[torch.randint(len(grid), (4, 1, 512), device=device)].to(
        torch.bfloat16
    )
    k_rope = torch.randn(4, 1, 64, device=device, dtype=torch.bfloat16)
    k_nope[0] = float("nan")  # Slot 0 is padding and must be ignored without writing.
    # Ties-to-even midpoint check: block max 6 -> scale 127; (2.5, 3.5) -> (4, 6) = 0x64.
    k_nope[3, 0, :32] = 0.0
    k_nope[3, 0, :3] = torch.tensor(
        [2.5, 3.5, 6.0], device=device, dtype=torch.bfloat16
    )
    set_mla_kv_buffer_mxfp4(
        cache,
        torch.tensor([0, 3, 5, 6], dtype=torch.int32, device=device),
        k_nope,
        k_rope,
    )
    assert torch.all(cache[0] == 0xA5) and torch.all(cache[4] == 0xA5)
    assert int(cache[6, 0, 256]) == 127 and int(cache[6, 0, 0]) == 0x64
    q = torch.randn(1, 16, 576, device=device, dtype=torch.bfloat16)
    idx = torch.tensor([[[3, 5]]], dtype=torch.int32, device=device)
    scale = 576**-0.5
    out = triton_sparse_mla_decode_splitk(
        q[..., :512], q[..., 512:], cache, idx, scale, kv_splits=1, kv_format="mxfp4"
    )
    keys = torch.zeros(8, 576, device=device, dtype=torch.float32)
    keys[[3, 5], :512] = k_nope[1:3, 0].float()
    keys[[3, 5], 512:] = k_rope[1:3, 0].float()
    expected, _ = _keys_reference(q.float(), keys, idx.squeeze(1), scale)
    torch.testing.assert_close(out[0].float(), expected, rtol=0, atol=3e-2)


def test_mxfp4_writer_overwrites_nonfinite_slot():
    import triton

    if triton.knobs.runtime.debug:
        pytest.skip("device assertions trap nonfinite rows when TRITON_DEBUG=1")
    from sglang.kernels.ops.kvcache.dsa_quant_mxfp4 import set_mla_kv_buffer_mxfp4

    device = "cuda"
    cache = torch.full((8, 1, 400), 0xA5, dtype=torch.uint8, device=device)
    k_nope = torch.ones((1, 1, 512), dtype=torch.bfloat16, device=device)
    k_nope[0, 0, 0] = float("nan")
    k_rope = torch.ones((1, 1, 64), dtype=torch.bfloat16, device=device)
    set_mla_kv_buffer_mxfp4(
        cache,
        torch.tensor([7], dtype=torch.int32, device=device),
        k_nope,
        k_rope,
    )
    assert (
        torch.all(cache[7, 0, :256] == 0)
        and torch.all(cache[7, 0, 256:272] == 127)
        and torch.all(cache[7, 0, 272:] == 0)
    )


def _decode_reference(qn, qr, idx, kd, sm, mxfp8_q=True):
    """FP32 attention using the production MXFP8 Q quantizer and dequantized KV."""
    R, H, _ = qn.shape
    if not mxfp8_q:
        return _keys_reference(torch.cat([qn.float(), qr.float()], -1), kd, idx, sm)
    q8 = torch.empty(R, H, 512, device=_DEVICE, dtype=torch.float8_e4m3fn)
    qs = torch.empty(R, H, 16, device=_DEVICE, dtype=torch.uint8)
    qrc = torch.empty(R, H, 64, device=_DEVICE, dtype=torch.bfloat16)
    mla_gfx950._mxfp8_quant_kernel[(R, H // 16)](
        qn,
        q8,
        qs,
        qr,
        qrc,
        qn.stride(0),
        qn.stride(1),
        qr.stride(0),
        qr.stride(1),
        H,
        HB=16,
    )
    scale = torch.exp2(qs.float() - 127).view(R, H, 16, 1)
    qd = torch.cat(
        [(q8.float().view(R, H, 16, 32) * scale).view(R, H, 512), qr.float()], -1
    )
    return _keys_reference(qd, kd, idx, sm)


@pytest.mark.skipif(not is_gfx95_supported(), reason="gfx950 kernel")
@pytest.mark.parametrize("num_splits", [1, 8])
def test_sparse_mla_decode_gfx950_reads_counted_slots(num_splits):
    """Row r attends to its first topk_length[r] slots, whole or split over the KV and
    merged; a row with no key returns -inf LSE."""
    kv, kd = _scaled_fp8_ds_mla_kv(_N, seed=1)
    kv = kv.view(torch.float8_e4m3fn)
    lens = [_TOPK, 1, 0, 1000]
    R, H = len(lens), 16
    qkv = torch.randn(R, H, _DV + _DR, device=_DEVICE).bfloat16()
    qn, qr = qkv[..., :_DV], qkv[..., _DV:]
    idx = torch.full((R, _TOPK), -1, dtype=torch.int32, device=_DEVICE)
    for r, n in enumerate(lens):
        idx[r, :n] = torch.randperm(_N, device=_DEVICE)[:n].int()
    lengths = torch.tensor(lens, dtype=torch.int32, device=_DEVICE)
    sm = (_DV + _DR) ** -0.5
    assert mla_gfx950.supports_sparse_mla_decode_gfx950(qn, kv, _DV)
    o, lse = mla_gfx950.sparse_mla_decode_gfx950(
        qn, qr, kv, idx.unsqueeze(1), sm, lengths, num_splits=num_splits
    )
    o_ref, lse_ref = _decode_reference(qn, qr, idx, kd, sm)
    finite = torch.isfinite(lse_ref)
    assert torch.equal(torch.isfinite(lse), finite)
    torch.testing.assert_close(lse[finite], lse_ref[finite], rtol=0, atol=1e-3)
    torch.testing.assert_close(o[0].float(), o_ref, rtol=0, atol=3e-2)


@pytest.mark.skipif(not is_gfx95_supported(), reason="gfx950 only")
def test_sparse_mla_prefill_gfx950():
    """Kimi-K3.1's TP8 shard (12 heads, head-major q) with large scores, a top-k that
    ends inside a key tile, -1 padding and a row with no key."""
    T, H, topk = 96, 12, 1000
    kv, k = _scaled_fp8_ds_mla_kv(_PREFILL_POOL, seed=H + topk)
    torch.manual_seed(topk + H)
    q_nope = torch.randn(T, H, _DV, device=_DEVICE, dtype=torch.bfloat16) * 3.0
    q_rope = torch.randn(T, H, _DR, device=_DEVICE, dtype=torch.bfloat16) * 3.0
    # [H, T, D] storage viewed as [T, H, D]
    q_nope = q_nope.transpose(0, 1).contiguous().transpose(0, 1)
    q_rope = q_rope.transpose(0, 1).contiguous().transpose(0, 1)
    idx = torch.randint(0, _PREFILL_POOL, (T, topk), device=_DEVICE, dtype=torch.int32)
    idx[:8, -300:] = -1
    idx[8] = -1
    sm_scale = (_DV + _DR) ** -0.5
    assert sparse_mla_prefill_gfx950.supports_sparse_mla_prefill_gfx950(
        q_nope, q_rope, kv, _DV
    )

    out, lse = sparse_mla_prefill_gfx950.sparse_mla_prefill_gfx950(
        q_nope, q_rope, kv, idx.unsqueeze(1), sm_scale, _DV, return_lse=True
    )
    ref_out, ref_lse = _keys_reference(
        torch.cat([q_nope.float(), q_rope.float()], -1), k, idx, sm_scale
    )

    assert out.shape == (1, T, H, _DV) and lse.shape == (T, H)
    assert torch.all(out[0, 8] == 0) and torch.all(torch.isneginf(lse[8]))
    keep = torch.arange(T, device=_DEVICE) != 8
    o, r = out[0, keep].float(), ref_out[keep]
    assert ((o - r).norm() / r.norm()).item() < 4e-3
    torch.testing.assert_close(lse[keep], ref_lse[keep], rtol=0, atol=1e-4)


@pytest.mark.skipif(not is_gfx95_supported(), reason="gfx950 only")
@pytest.mark.parametrize("splits", [None, 8])
def test_sparse_mla_gfx950_reads_rows_past_2gib(splits):
    """A row past byte 2**31 of the KV pool reads what it reads in a small pool, so
    the same rows at the top of a >2 GiB pool give bitwise the same output and LSE."""
    T, H, topk = 24, 12, 1000
    small, _ = _scaled_fp8_ds_mla_kv(_PREFILL_POOL, seed=7)
    big_rows = (1 << 31) // 656 + 2 * _PREFILL_POOL
    big = torch.zeros(big_rows, 1, 656, device=_DEVICE, dtype=torch.uint8)
    base = big_rows - _PREFILL_POOL
    big[base:] = small
    torch.manual_seed(7)
    q_nope = torch.randn(T, H, _DV, device=_DEVICE, dtype=torch.bfloat16) * 3.0
    q_rope = torch.randn(T, H, _DR, device=_DEVICE, dtype=torch.bfloat16) * 3.0
    idx = torch.randint(0, _PREFILL_POOL, (T, topk), device=_DEVICE, dtype=torch.int32)
    idx[:4, -300:] = -1
    big_idx = torch.where(idx >= 0, idx + base, idx)
    sm_scale = (_DV + _DR) ** -0.5
    assert sparse_mla_prefill_gfx950.supports_sparse_mla_prefill_gfx950(
        q_nope, q_rope, big, _DV
    )

    def run(kv, indices):
        if splits is None:
            return sparse_mla_prefill_gfx950.sparse_mla_prefill_gfx950(
                q_nope, q_rope, kv, indices, sm_scale, _DV, return_lse=True
            )
        return sparse_mla_prefill_gfx950.sparse_mla_split_gfx950(
            q_nope, q_rope, kv, indices, sm_scale, splits, _DV, return_lse=True
        )

    out, lse = run(small, idx)
    big_out, big_lse = run(big, big_idx)
    del big
    assert out.abs().sum() > 0
    assert torch.equal(out, big_out) and torch.equal(lse, big_lse)


@pytest.mark.skipif(not is_gfx95_supported(), reason="gfx950 kernel")
def test_dcp_partial_reads_the_indexer_local_slots():
    """Sharded index-K hands the backend this rank's compact slots and their counts
    (dcp_local_topk); localizing them again reads other requests' KV. DCP8 decode
    attends with the group's 96 gathered heads on the gfx950 split-K kernel."""
    kv, kd = _scaled_fp8_ds_mla_kv(_N, seed=0)
    kv = kv.view(torch.float8_e4m3fn)
    lens = [256, 0, 1, 255]  # this rank's share of a 2048 top-k under DCP8
    R, H = len(lens) + 2, 96  # two graph-padding rows select nothing
    qkv = torch.randn(R, H, _DV + _DR, device=_DEVICE).bfloat16()
    qn, qr = qkv[..., :_DV], qkv[..., _DV:]
    idx = torch.full((R, _TOPK), -1, dtype=torch.int32, device=_DEVICE)
    for r, n in enumerate(lens):
        idx[r, :n] = torch.randperm(_N, device=_DEVICE)[:n].int()
    lengths = torch.tensor(lens, dtype=torch.int32, device=_DEVICE)
    sm = (_DV + _DR) ** -0.5
    backend = SimpleNamespace(
        _triton_sparse_mla_workspaces={},
        attn_dcp_size=8,
        forward_metadata=SimpleNamespace(dcp_topk_length=lengths),
    )
    layer = SimpleNamespace(scaling=sm, v_head_dim=_DV)
    o, lse = dsa_backend_hip.forward_triton_dcp_partial(backend, qn, qr, kv, idx, layer)
    # the slots past each row's count hold -1, so the reference reads only its keys
    o_ref, lse_ref = _decode_reference(
        qn, qr, idx, kd, sm, mxfp8_q=dsa_backend_hip._is_gfx95
    )
    finite = torch.isfinite(lse_ref)
    assert torch.equal(torch.isfinite(lse), finite)
    torch.testing.assert_close(lse[finite], lse_ref[finite], rtol=0, atol=1e-3)
    torch.testing.assert_close(o.float(), o_ref, rtol=0, atol=3e-2)


def test_reduce_v_absorb_multitoken_gemv_and_validation():
    """T=1 GEMV and the per-token kernel at T=7/10 match unfused reduce+absorb+gate,
    and invalid shapes/strides/splits raise ValueError."""
    from sglang.kernels.ops.attention.dsa.mla_v_absorb import (
        mla_reduce_v_absorb,
        reduce_covered,
    )

    H, K, N = 12, 512, 128
    for w_transposed in (True, False):
        w_vc = (
            (torch.randn(H, N, K, device="cuda") * 0.05).bfloat16().transpose(1, 2)
            if w_transposed
            else (torch.randn(H, K, N, device="cuda") * 0.05).bfloat16()
        )
        for T, kv_splits, active_splits in (
            (1, 16, 16),
            (1, 8, 5),
            (10, 8, 8),
            (7, 8, 5),
        ):
            lse = torch.randn((T, kv_splits, 16), dtype=torch.float32, device="cuda")
            acc = (torch.randn((T, kv_splits, 16, K), device="cuda") * 0.2).bfloat16()
            gate = torch.randn((T, H * N), dtype=torch.bfloat16, device="cuda")
            out = torch.empty((T, H, N), dtype=torch.bfloat16, device="cuda")
            mla_reduce_v_absorb(lse, acc, active_splits, w_vc, out, gate=gate)

            # Reference in fp32 with bf16 latent & bf16 sigmoid rounding
            l_act = lse[:, :active_splits, :H]
            l_max = l_act.max(dim=1, keepdim=True).values
            w_s = torch.exp2(l_act - l_max)
            w_s = w_s / w_s.sum(dim=1, keepdim=True).clamp(min=1e-30)
            latent = (
                (acc[:, :active_splits, :H, :].float() * w_s.unsqueeze(-1))
                .sum(dim=1)
                .bfloat16()
            )
            y = torch.einsum("bhk,hkn->bhn", latent.float(), w_vc.float()).bfloat16()
            s = torch.sigmoid(gate.float()).bfloat16().view(T, H, N)
            expected = (y.float() * s.float()).bfloat16()
            spread = torch.einsum(
                "bhk,hkn->bhn", latent.float().abs(), w_vc.float().abs()
            )
            eps = 2.0**-7
            bound = (
                eps * s.float() * (spread + y.float().abs())
                + eps * expected.float().abs()
                + 1e-4
            )
            assert ((out.float() - expected.float()).abs() <= bound).all()

    # Validation guards: N=0, non-contiguous lse, active_splits > kv_splits
    acc = torch.zeros((4, 8, 16, K), dtype=torch.bfloat16, device="cuda")
    lse = torch.zeros((4, 8, 16), dtype=torch.float32, device="cuda")
    w_zero = torch.zeros((H, K, 0), dtype=torch.bfloat16, device="cuda")
    out_zero = torch.zeros((4, H, 0), dtype=torch.bfloat16, device="cuda")
    assert not reduce_covered(
        acc, H, w_zero, out_zero, lse_partial=lse, active_splits=8
    )
    w_ok = torch.zeros((H, K, N), dtype=torch.bfloat16, device="cuda")
    out_ok = torch.zeros((4, H, N), dtype=torch.bfloat16, device="cuda")
    over = REDUCE_MAX_TOKENS + 1
    assert not reduce_covered(
        torch.zeros((over, 8, 16, K), dtype=torch.bfloat16, device="cuda"),
        H,
        w_ok,
        torch.zeros((over, H, N), dtype=torch.bfloat16, device="cuda"),
    )
    with pytest.raises(ValueError):
        mla_reduce_v_absorb(
            torch.empty((4, 16, 8), device="cuda").transpose(1, 2),
            acc,
            8,
            w_ok,
            out_ok,
        )
    with pytest.raises(ValueError):
        mla_reduce_v_absorb(
            lse,
            torch.empty((4, 8, K, 16), dtype=torch.bfloat16, device="cuda").transpose(
                2, 3
            ),
            8,
            w_ok,
            out_ok,
        )
    with pytest.raises(ValueError):
        mla_reduce_v_absorb(lse, acc, 9, w_ok, out_ok)


@pytest.mark.skipif(not is_gfx95_supported(), reason="gfx950 kernel")
@pytest.mark.parametrize("tokens", [1, REDUCE_MAX_TOKENS])
def test_reduce_v_absorb_is_invariant_to_a_large_common_lse_offset(tokens):
    """Merge weights depend only on LSE differences; adding 2**24 to two equal splits
    must not change the output (log2(w_sum) added to the max would round away)."""
    from sglang.kernels.ops.attention.dsa.mla_v_absorb import mla_reduce_v_absorb

    H, K, N = 12, 512, 128
    w_vc = (torch.randn(H, K, N, device="cuda") * 0.05).bfloat16()
    lse = torch.zeros((tokens, 2, 16), dtype=torch.float32, device="cuda")
    acc = (torch.randn((tokens, 2, 16, K), device="cuda") * 0.2).bfloat16()
    base = torch.empty((tokens, H, N), dtype=torch.bfloat16, device="cuda")
    shifted = torch.empty_like(base)
    mla_reduce_v_absorb(lse, acc, 2, w_vc, base)
    mla_reduce_v_absorb(lse + 2.0**24, acc, 2, w_vc, shifted)
    assert torch.equal(base, shifted)


@pytest.mark.skipif(not is_gfx95_supported(), reason="gfx950 kernel")
def test_reduce_v_absorb_rejects_overlapping_output_views():
    """Expanded outputs alias every token onto one slab, so tokens would race."""
    from sglang.kernels.ops.attention.dsa.mla_v_absorb import mla_reduce_v_absorb

    H, K, N, T = 12, 512, 128, 4
    w_vc = torch.zeros((H, K, N), dtype=torch.bfloat16, device="cuda")
    lse = torch.zeros((T, 8, 16), dtype=torch.float32, device="cuda")
    acc = torch.zeros((T, 8, 16, K), dtype=torch.bfloat16, device="cuda")
    overlapping = torch.empty((1, H, N), dtype=torch.bfloat16, device="cuda").expand(
        T, H, N
    )
    with pytest.raises(ValueError, match="contiguous"):
        mla_reduce_v_absorb(lse, acc, 8, w_vc, overlapping)


@pytest.mark.skipif(not is_gfx95_supported(), reason="gfx950 kernel")
def test_absorb_outputs_are_contiguous_and_overlap_no_input():
    """Both entry points refuse an expanded out and an out whose bytes overlap an
    input, also through a DLPack import (its own storage base), and take an out
    in another part of an input's storage."""
    from sglang.kernels.ops.attention.dsa.mla_v_absorb import (
        mla_reduce_v_absorb,
        mla_v_absorb,
        reduce_covered,
    )

    H, K, N, T = 12, 512, 128, 4
    n_out = T * H * N
    w_vc = torch.zeros((H, K, N), dtype=torch.bfloat16, device="cuda")
    lse = torch.zeros((T, 8, 16), dtype=torch.float32, device="cuda")
    acc = torch.zeros((T, 8, 16, K), dtype=torch.bfloat16, device="cuda")
    expanded = torch.empty((1, H, N), dtype=torch.bfloat16, device="cuda").expand(
        T, H, N
    )
    assert not reduce_covered(acc, H, w_vc, expanded, lse_partial=lse, active_splits=8)
    imported = torch.from_dlpack(acc.reshape(-1)[1 : 1 + n_out]).view(T, H, N)
    assert imported.untyped_storage().data_ptr() != acc.untyped_storage().data_ptr(), (
        "the import must not share acc's storage base"
    )
    for on_acc in (acc.reshape(-1)[:n_out].view(T, H, N), imported):
        assert not reduce_covered(
            acc, H, w_vc, on_acc, lse_partial=lse, active_splits=8
        )
        with pytest.raises(ValueError, match="not covered"):
            mla_reduce_v_absorb(lse, acc, 8, w_vc, on_acc)
    on_w = w_vc.reshape(-1)[:n_out].view(T, H, N)
    assert not reduce_covered(acc, H, w_vc, on_w, lse_partial=lse, active_splits=8)
    pool = torch.zeros(lse.numel() + n_out, dtype=torch.float32, device="cuda")
    pooled_lse = pool[: lse.numel()].view_as(lse)
    halves = pool.view(torch.bfloat16)
    for start, covered in ((2 * lse.numel() - 2, False), (2 * lse.numel(), True)):
        out = halves[start : start + n_out].view(T, H, N)
        assert covered == reduce_covered(
            acc, H, w_vc, out, lse_partial=pooled_lse, active_splits=8
        )
    fresh = torch.empty((T, H, N), dtype=torch.bfloat16, device="cuda")
    with pytest.raises(ValueError, match="share storage with its gate"):
        mla_reduce_v_absorb(lse, acc, 8, w_vc, fresh, gate=fresh.view(T, H * N))

    n_in = T * H * K
    buf = torch.zeros(n_in + 2 * n_out, dtype=torch.bfloat16, device="cuda")
    attn = buf[:n_in].view(T, H, K)
    last = buf[n_in - 1 : n_in - 1 + n_out].view(T, H, N)
    for on_attn in (last, torch.from_dlpack(last)):
        with pytest.raises(ValueError, match="share storage"):
            mla_v_absorb(attn, w_vc, on_attn)
    gate = buf[n_in : n_in + n_out].view(T, H * N)
    with pytest.raises(ValueError, match="share storage"):
        mla_v_absorb(attn, w_vc, gate.view(T, H, N), gate)
    beside = buf[n_in + n_out :].view(T, H, N)
    assert mla_v_absorb(attn, w_vc, beside, gate) is beside


def test_reduce_w_tile_fits_the_devices_shared_memory():
    """gfx942 (64 KiB) halves the K tile gfx950 (160 KiB) takes at N block 128."""
    from sglang.kernels.ops.attention.dsa.mla_v_absorb import _reduce_block_k

    assert _reduce_block_k(512, 128, 160 << 10) == 512
    assert _reduce_block_k(512, 128, 64 << 10) == 256
    assert _reduce_block_k(512, 32, 64 << 10) == 512
    assert _reduce_block_k(192, 128, 16 << 10) == 64


def test_reduce_declines_more_splits_than_its_tile_holds():
    """The reduce holds a [next_pow2(splits), BLOCK_K] tile, so 2049 splits at K 512
    pass Triton's tensor limit; it takes at most REDUCE_MAX_SPLITS."""
    from sglang.kernels.ops.attention.dsa.mla_v_absorb import (
        REDUCE_MAX_SPLITS,
        mla_reduce_v_absorb,
        reduce_covered,
    )

    H, K, N, T, splits = 16, 512, 128, 2, 2 * REDUCE_MAX_SPLITS
    w_vc = torch.randn((H, K, N), dtype=torch.bfloat16, device="cuda")
    lse = torch.randn((T, splits, H), dtype=torch.float32, device="cuda")
    acc = torch.randn((T, splits, H, K), dtype=torch.bfloat16, device="cuda")
    out = torch.empty((T, H, N), dtype=torch.bfloat16, device="cuda")
    assert not reduce_covered(acc, H, w_vc, out, lse_partial=lse)
    assert not reduce_covered(
        acc, H, w_vc, out, lse_partial=lse, active_splits=REDUCE_MAX_SPLITS + 1
    )
    with pytest.raises(ValueError, match="not covered"):
        mla_reduce_v_absorb(lse, acc, REDUCE_MAX_SPLITS + 1, w_vc, out)
    assert reduce_covered(
        acc, H, w_vc, out, lse_partial=lse, active_splits=REDUCE_MAX_SPLITS
    )
    mla_reduce_v_absorb(lse, acc, REDUCE_MAX_SPLITS, w_vc, out)
    torch.cuda.synchronize()


def test_weight_offsets_must_fit_the_kernels_int32_index_math():
    """The kernels index w_vc with int32 products of its strides, so a view whose
    farthest element is 2**31 or more elements away is not covered."""
    from types import SimpleNamespace

    from sglang.kernels.ops.attention.dsa.mla_v_absorb import (
        _offsets_fit_i32,
        weight_covered,
    )

    def view(head_stride):
        return SimpleNamespace(shape=(3, 64, 32), stride=lambda: (head_stride, 32, 1))

    # (64 - 1) * 32 + (32 - 1) elements within a head
    within = 63 * 32 + 31
    assert _offsets_fit_i32(view((2**31 - 1 - within) // 2))
    assert not _offsets_fit_i32(view((2**31 - 1 - within) // 2 + 1))
    assert not _offsets_fit_i32(view(2**30))
    w_vc = torch.zeros((3, 32, 64), dtype=torch.bfloat16, device="cuda")
    assert weight_covered(w_vc.transpose(1, 2), 3, 64)

    from sglang.kernels.ops.attention.dsa.mla_v_absorb import covered, gate_covered

    class View:
        """A bf16 view the predicates can inspect without backing storage."""

        dtype = torch.bfloat16
        device = torch.device("cuda", torch.cuda.current_device())

        def __init__(self, shape, strides=None, base=0):
            self.shape = torch.Size(shape)
            if strides is None:
                strides, step = [], 1
                for n in reversed(shape):
                    strides.insert(0, step)
                    step *= n
            self._strides, self._base = tuple(strides), base

        def dim(self):
            return len(self.shape)

        def stride(self, d=None):
            return self._strides if d is None else self._strides[d]

        def is_contiguous(self):
            return self._strides == View(self.shape)._strides

        def numel(self):
            return self.shape.numel()

        def element_size(self):
            return 2

        def data_ptr(self):
            return self._base

    heads, k, v_dim, rows = 3, 64, 32, 5
    w_ok = torch.zeros((heads, k, v_dim), dtype=torch.bfloat16, device="cuda")
    far = 2**29
    assert not covered(View((rows, heads, k), (far, k, 1)), w_ok)
    assert covered(View((rows, heads, k), (heads * k, k, 1)), w_ok)
    assert not gate_covered(View((rows, heads * v_dim), (far, 1)), rows, heads, v_dim)
    assert gate_covered(
        View((rows, heads * v_dim), (heads * v_dim, 1)), rows, heads, v_dim
    )

    # The public predicates, not only the helper, reject an oversized weight.
    big_heads = 2**31 // (k * v_dim) + 1
    assert not weight_covered(View((big_heads, k, v_dim)), big_heads, k)
    assert weight_covered(View((big_heads - 1, k, v_dim)), big_heads - 1, k)

    # A contiguous out is no proof its offsets fit: 10 x 32768 x 8192 passes 2**31.
    from sglang.kernels.ops.attention.dsa.mla_v_absorb import (
        mla_v_absorb,
        reduce_covered,
    )

    tokens, wide_heads, k_dim = REDUCE_MAX_TOKENS, 32768, 64
    acc = View((tokens, 1, wide_heads, k_dim), base=1 << 40)
    for n, fits in ((4096, True), (8192, False)):
        w_bcast = View((wide_heads, k_dim, n), (0, n, 1), base=1 << 41)
        out = View((tokens, wide_heads, n), base=1 << 42)
        assert reduce_covered(acc, wide_heads, w_bcast, out) == fits, n
        if not fits:
            x = View((tokens, wide_heads, k_dim), base=1 << 43)
            with pytest.raises(ValueError, match="int32 offsets"):
                mla_v_absorb(x, w_bcast, out)


@pytest.mark.skipif(not is_gfx95_supported(), reason="gfx950 kernel")
@pytest.mark.parametrize("heads,tokens", [(12, 8), (12, 16), (96, 48)])
def test_mla_v_absorb_fused_gate_keeps_both_bf16_roundings(heads, tokens):
    """The fused output gate rounds to BF16 twice, as absorb then x * sigmoid(gate),
    for typical, extreme-magnitude and non-finite gate inputs."""
    torch.manual_seed(0)
    device = torch.device("cuda")
    x = torch.randn(tokens, heads, 512, dtype=torch.bfloat16, device=device)
    w = torch.randn(heads, 512, 128, dtype=torch.bfloat16, device=device) * 0.05
    gate = torch.randn(tokens, heads * 128, dtype=torch.bfloat16, device=device)
    edge = torch.tensor(
        [
            0.0,
            -0.0,
            20.0,
            -20.0,
            100.0,
            -100.0,
            float("inf"),
            float("-inf"),
            float("nan"),
        ],
        dtype=torch.bfloat16,
        device=device,
    )
    gate[0, : edge.numel()] = edge
    out_ref = torch.empty(tokens, heads, 128, dtype=torch.bfloat16, device=device)
    out_got = torch.empty_like(out_ref)
    mla_v_absorb(x, w, out_ref)
    ref = (out_ref.view(tokens, heads * 128) * torch.sigmoid(gate)).view(
        tokens, heads, 128
    )
    mla_v_absorb(x, w, out_got, gate=gate)
    nan_ref = torch.isnan(ref)
    assert torch.equal(nan_ref, torch.isnan(out_got))
    assert torch.equal(
        ref[~nan_ref].view(torch.uint16), out_got[~nan_ref].view(torch.uint16)
    ), f"mismatch at H={heads}, T={tokens}"


@pytest.mark.skipif(not is_gfx95_supported(), reason="gfx950 kernel")
def test_mla_v_absorb_fused_gate_hip_graph_replay():
    """The gated absorb must capture into a HIP graph and match eager outputs
    after its inputs are mutated in place before the replay."""
    torch.manual_seed(7)
    device = torch.device("cuda")
    tokens, heads, v_dim = 8, 12, 128
    x = torch.randn(tokens, heads, 512, dtype=torch.bfloat16, device=device)
    w = torch.randn(heads, 512, v_dim, dtype=torch.bfloat16, device=device) * 0.05
    out_gate = torch.randn(tokens, heads * v_dim, dtype=torch.bfloat16, device=device)
    v_out = torch.empty(tokens, heads, v_dim, dtype=torch.bfloat16, device=device)

    mla_v_absorb(x, w, v_out, gate=out_gate)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        mla_v_absorb(x, w, v_out, gate=out_gate)

    x.normal_(0.0, 1.0)
    out_gate.normal_(0.0, 1.0)
    v_out.zero_()
    graph.replay()
    torch.cuda.synchronize()

    v_mid = torch.empty_like(v_out)
    mla_v_absorb(x, w, v_mid)
    v_ref = (v_mid.view(tokens, heads * v_dim) * torch.sigmoid(out_gate)).view(
        tokens, heads, v_dim
    )
    assert torch.equal(v_out, v_ref)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
