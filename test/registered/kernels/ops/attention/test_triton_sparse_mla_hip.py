"""ROCm tests for Triton sparse MLA launch tuning."""

import math
from types import SimpleNamespace

import pytest
import torch

import sglang.kernels.ops.attention.dsa.sparse_mla_decode_gfx950 as mla_gfx950
import sglang.kernels.ops.attention.dsa.triton_sparse_mla as tsm
from sglang.kernels.ops.attention.dsa import sparse_mla_prefill_gfx950
from sglang.kernels.ops.attention.dsa.aiter_sparse_mla_prefill import (
    aiter_sparse_mla_prefill,
    supports_aiter_sparse_mla_prefill,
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
from sglang.srt.utils import is_gfx95_supported, is_gfx1250_supported, is_hip
from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=650, stage="base-a-jit-kernel-unit", runner_config="amd")
# backend-specific: the topk_length prefill path is gfx950-only.
register_amd_ci(est_time=45, suite="base-b-test-1-gpu-small-amd-mi35x")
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


@pytest.mark.skipif(
    is_gfx1250_supported(),
    reason="gfx1250 never uses D_CHUNK > 64 and contracts the two tilings differently",
)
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


def _aiter_prefill_inputs(heads, rows, topk=2048):
    """Raw fp8 576-wide KV with causal-prefill holes: row r keeps r + 1 scattered
    slots (capped at topk), rows 10-13 keep all topk, and row 3 has no key."""
    torch.manual_seed(heads + rows)
    kv = (
        torch.randn(1 << 15, 1, 576, device="cuda")
        .clamp_(-2, 2)
        .to(torch.float8_e4m3fn)
    )
    q = torch.randn(rows, heads, 576, device="cuda", dtype=torch.bfloat16)
    indices = torch.randint(
        0, kv.shape[0], (rows, topk), device="cuda", dtype=torch.int32
    )
    keep = torch.arange(1, rows + 1, device="cuda").clamp(max=topk)
    keep[10:14] = topk
    rank = torch.rand(rows, topk, device="cuda").argsort(dim=1).argsort(dim=1)
    indices[rank >= keep[:, None]] = -1
    indices[3] = -1
    return q, kv, indices


@pytest.mark.skipif(not is_gfx95_supported(), reason="gfx950 only")
@pytest.mark.parametrize("heads", [8, 16])
@pytest.mark.parametrize("q_dtype", [torch.bfloat16, torch.float8_e4m3fn])
@pytest.mark.parametrize("q_joined", [True, False])
def test_aiter_sparse_mla_prefill_matches_reference(
    heads, q_dtype, q_joined, monkeypatch
):
    aiter_sparse_mla = pytest.importorskip("aiter.ops.triton.attention.sparse_mla")

    # sparse_mla_fwd falls back to AITER's generic kernel when the gfx950 fp8 one
    # returns None; both are correct, only the fp8 one is the point of the path.
    # _sparse_mla_fwd_gfx950_fp8 is not public AITER API: a rename fails this test.
    fast_results = []
    fast_kernel = aiter_sparse_mla._sparse_mla_fwd_gfx950_fp8

    def spy(*args, **kwargs):
        fast_results.append(fast_kernel(*args, **kwargs))
        return fast_results[-1]

    monkeypatch.setattr(aiter_sparse_mla, "_sparse_mla_fwd_gfx950_fp8", spy)
    rows = _cu_count(torch.device("cuda")) + 64
    q, kv, indices = _aiter_prefill_inputs(heads, rows)
    q = q.to(q_dtype)
    # joined: adjacent slices of one buffer, as the ROCm MLA path hands them over
    q_nope, q_rope = q[..., :512], q[..., 512:]
    if not q_joined:
        q_nope, q_rope = q_nope.contiguous(), q_rope.contiguous()
    sm_scale = 576**-0.5
    assert supports_aiter_sparse_mla_prefill(q_nope, q_rope, kv, indices, 2048)

    out = aiter_sparse_mla_prefill(q_nope, q_rope, kv, indices, sm_scale)
    assert len(fast_results) == 1 and fast_results[0] is not None
    triton_out = triton_sparse_mla_fwd(
        q_nope, q_rope, kv, indices.unsqueeze(1), sm_scale, 512
    ).squeeze(0)
    ref, _ = _sparse_mla_reference(q, kv, indices, sm_scale, 512)

    assert out.shape == (rows, heads, 512) and out.dtype == torch.bfloat16
    assert torch.all(out[3] == 0), "a row with no key must return zeros, as Triton"
    keep = torch.arange(rows, device="cuda") != 3
    err = ((out[keep].float() - ref[keep]).norm() / ref[keep].norm()).item()
    triton_err = (
        (triton_out[keep].float() - ref[keep]).norm() / ref[keep].norm()
    ).item()
    # Both paths run fp8 dots; AITER scales a bf16 q per tile, Triton casts it.
    assert err <= 1.25 * triton_err, (err, triton_err)


@pytest.mark.skipif(not is_gfx95_supported(), reason="gfx950 only")
def test_aiter_sparse_mla_prefill_declines_unmeasured_shapes():
    rows = _cu_count(torch.device("cuda")) + 1
    q, kv, indices = _aiter_prefill_inputs(16, rows)
    q_nope, q_rope = q[..., :512], q[..., 512:]
    assert supports_aiter_sparse_mla_prefill(q_nope, q_rope, kv, indices, 513)
    # rows of at most 512 keys (Triton's topk_length path), heads outside {8, 16},
    # a top-k that is not a power of two, a batch the split-K path owns, a bf16
    # cache, no rope part
    assert not supports_aiter_sparse_mla_prefill(q_nope, q_rope, kv, indices, 512)
    assert not supports_aiter_sparse_mla_prefill(
        q_nope[:, :12], q_rope[:, :12], kv, indices, 2048
    )
    assert not supports_aiter_sparse_mla_prefill(
        q_nope, q_rope, kv, torch.cat([indices, indices[:, :2]], dim=1), 2048
    )
    assert not supports_aiter_sparse_mla_prefill(
        q_nope[:-1], q_rope[:-1], kv, indices[:-1], 2048
    )
    assert not supports_aiter_sparse_mla_prefill(
        q_nope, q_rope, kv.to(torch.bfloat16), indices, 2048
    )
    assert not supports_aiter_sparse_mla_prefill(q_nope, None, kv, indices, 2048)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))


_GLM53_TOPK_WIDTH = 2051
_GLM53_WINDOW_POOL = (1 << 21) + 4096  # 1,024-byte BF16 rows: just above 2 GiB


def _glm53_window_case(seq, first_page, span, seed=0):
    """GLM-5.3-Flash TP4 prefill rows whose keys sit in [first_page, first_page + span)."""
    gen = torch.Generator(device=_DEVICE).manual_seed(seed)
    kv = torch.empty(_GLM53_WINDOW_POOL, 1, 512, device=_DEVICE, dtype=torch.bfloat16)
    keys = 0.5 * torch.randn(span, 1, 512, device=_DEVICE, generator=gen)
    kv[first_page : first_page + span] = keys.to(torch.bfloat16)
    idx = first_page + torch.randint(
        0, span, (seq, _GLM53_TOPK_WIDTH), device=_DEVICE, generator=gen
    ).to(torch.int32)
    # Ragged rows: unused slots are -1, and one row has no key at all.
    idx[::3, 1500:] = -1
    idx[1] = -1
    q_nope = (0.5 * torch.randn(seq, 16, 512, device=_DEVICE, generator=gen)).to(
        torch.bfloat16
    )
    q_rope = torch.empty(seq, 16, 0, device=_DEVICE, dtype=torch.bfloat16)
    return kv, q_nope, q_rope, idx


@pytest.mark.skipif(not is_gfx95_supported(), reason="gfx950 GLM-5.3 prefill only")
@pytest.mark.parametrize("seq", [1024, 4096])
@pytest.mark.parametrize("first_page", [0, 2_000_000])
def test_glm53_kv_window_is_bitwise_identical(seq, first_page, monkeypatch):
    """Reading a pool above 2 GiB through its sub-2 GiB window changes no bit."""
    span = 40_000
    kv, q_nope, q_rope, idx = _glm53_window_case(seq, first_page, span, seed=seq)
    sm_scale = 512**-0.5
    windows = []
    glm53_kv_window = tsm._glm53_kv_window

    def record(*args):
        windows.append(glm53_kv_window(*args))
        return windows[-1]

    monkeypatch.setattr(tsm, "_glm53_kv_window", record)
    # The caller's bounds are those of the batch's page table: a superset of the
    # pages the rows name.
    bounds = (first_page, first_page + span - 1)
    out, lse = triton_sparse_mla_fwd(
        q_nope,
        q_rope,
        kv,
        idx.unsqueeze(1),
        sm_scale,
        return_lse=True,
        kv_page_bounds=bounds,
    )
    window, page_base = windows[-1]
    assert page_base == first_page
    # The autotuner's pruning sizes its tiles from whichever KV argument it sees.
    assert tsm._sparse_mla_block_k(window) == tsm._sparse_mla_block_k(kv)
    assert window.ptr_range() == span * 1024
    assert window.data_ptr() == kv.data_ptr() + first_page * 1024

    ref, ref_lse = triton_sparse_mla_fwd(
        q_nope, q_rope, kv, idx.unsqueeze(1), sm_scale, return_lse=True
    )
    assert windows[-1] is None
    assert torch.equal(out, ref)
    assert torch.equal(lse, ref_lse)
    assert torch.isfinite(out.float()).all()


@pytest.mark.skipif(not is_gfx95_supported(), reason="gfx950 GLM-5.3 prefill only")
def test_glm53_kv_window_falls_back(monkeypatch):
    first_page, span = 1_000_000, 4096
    kv, q_nope, q_rope, idx = _glm53_window_case(1024, first_page, span)
    bounds = (first_page, first_page + span - 1)

    def window(
        q_nope=q_nope, q_rope=q_rope, kv=kv, idx=idx, scaled=False, bounds=bounds
    ):
        return tsm._glm53_kv_window(q_nope, q_rope, kv, idx, 512, scaled, bounds)

    assert window() is not None
    # a caller that does not know the batch's pages
    assert window(bounds=None) is None
    # below the measured row count
    assert window(q_nope=q_nope[:1023], idx=idx[:1023]) is None
    # a pool that already gets the buffer-op lowering
    assert window(kv=kv[:1_000_000].clone()) is None
    # pages spanning 2 GiB or more, and pages outside the pool
    assert window(bounds=(0, _GLM53_WINDOW_POOL - 1)) is None
    assert window(bounds=(first_page, _GLM53_WINDOW_POOL)) is None
    assert window(bounds=(-1, first_page)) is None
    assert window(bounds=(first_page, first_page - 1)) is None
    # shapes outside the validated GLM-5.3 envelope: another top-k width, 64 heads
    assert window(idx=idx[:, :2048].contiguous()) is None
    assert window(q_nope=q_nope.repeat(1, 4, 1), q_rope=q_rope.repeat(1, 4, 1)) is None
    assert window(scaled=True) is None
    monkeypatch.setattr(tsm, "_KV_WINDOW_ON", False)
    assert window() is None
