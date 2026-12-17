"""ROCm tests for Triton sparse MLA launch tuning."""

import math
from types import SimpleNamespace

import pytest
import torch

import sglang.kernels.ops.attention.dsa.sparse_mla_decode_gfx950 as mla_gfx950
import sglang.kernels.ops.attention.dsa.sparse_mla_decode_mxfp4_gfx950 as mla_mxfp4_gfx950
import sglang.kernels.ops.attention.dsa.triton_sparse_mla as tsm
from sglang.kernels.ops.attention.dsa import (
    sparse_mla_prefill_gfx950,
    sparse_mla_prefill_mxfp4_gfx950,
    triton_sparse_mla_decode,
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

register_amd_ci(est_time=90, stage="base-a-jit-kernel-unit", runner_config="amd")
# backend-specific: the topk_length prefill path is gfx950-only.
register_amd_ci(est_time=90, suite="base-b-test-1-gpu-small-amd-mi35x")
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


@pytest.mark.parametrize("rows", [16, 513])
def test_mxfp4_prefill_dispatch_uses_operand_device(monkeypatch, rows):
    class DeviceOneTensor(torch.Tensor):
        @property
        def device(self):
            return torch.device("cuda:1")

    def fake(shape, dtype):
        return torch.empty(shape, dtype=dtype, device="cpu").as_subclass(
            DeviceOneTensor
        )

    monkeypatch.setattr(tsm, "_max_shared_memory", lambda _: None)
    monkeypatch.setattr(tsm, "_cu_count", lambda *_: 256)
    prefill = sparse_mla_prefill_mxfp4_gfx950
    monkeypatch.setattr(
        prefill, "sparse_mla_split_mxfp4_gfx950", lambda *a, **k: "hip_split"
    )
    monkeypatch.setattr(
        prefill, "sparse_mla_prefill_mxfp4_gfx950", lambda *a, **k: "hip_single"
    )
    monkeypatch.setattr(
        tsm, "_triton_sparse_mla_fwd_splitk", lambda *a, **k: "triton_splitk"
    )
    monkeypatch.setattr(
        tsm, "_triton_sparse_mla_fwd_single", lambda *a, **k: "triton_single"
    )
    qn = fake((rows, 12, 512), torch.bfloat16)
    qr = fake((rows, 12, 64), torch.bfloat16)
    kv = fake((128, 1, 400), torch.uint8)
    idx = fake((rows, 1, 128), torch.int32)
    for order, expected in (
        (("gfx950", "gfx942"), "triton_splitk" if rows == 16 else "triton_single"),
        (("gfx942", "gfx950"), "hip_split" if rows == 16 else "hip_single"),
    ):
        with monkeypatch.context() as patch:
            patch.setattr(
                torch.cuda,
                "get_device_properties",
                lambda dev: SimpleNamespace(
                    gcnArchName=order[
                        dev.index if isinstance(dev, torch.device) else dev
                    ]
                ),
            )
            is_gfx95_supported.cache_clear()
            tsm._mxfp4_hw_unpack_supported.cache_clear()
            try:
                assert (
                    triton_sparse_mla_fwd(qn, qr, kv, idx, 576**-0.5, kv_format="mxfp4")
                    == expected
                )
            finally:
                is_gfx95_supported.cache_clear()
                tsm._mxfp4_hw_unpack_supported.cache_clear()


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


def _mxfp4_rows_case(seed, device, row_stride=400, n=96, exp_range=(-3, 1)):
    torch.manual_seed(seed)
    pages = torch.full((n, 1, row_stride), 0xFF, dtype=torch.uint8, device=device)
    rows = pages[..., :400]
    codes = torch.randint(16, (n, 512), device=device)
    exponents = torch.randint(*exp_range, (n, 16), device=device)
    rope = torch.randn(n, 64, device=device, dtype=torch.bfloat16)
    rows[:, 0, :256] = codes[:, ::2] | (codes[:, 1::2] << 4)
    rows[:, 0, 256:272] = exponents + 127
    rows[:, 0, 272:] = rope.view(torch.uint8)
    e2m1 = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], device=device)
    latent = e2m1[codes & 7] * torch.where(codes < 8, 1, -1)
    latent = latent * exponents.float().exp2().repeat_interleave(32, 1)
    return rows, torch.cat((latent, rope), 1)


@pytest.mark.parametrize("hardware", [False, True], ids=["software", "gfx950"])
@pytest.mark.parametrize(
    "reader,natural", [("split_dim", True), ("fused", False), ("split_k", True)]
)
def test_mxfp4_reader_matches_dense_keys(monkeypatch, reader, natural, hardware):
    if hardware and not tsm._mxfp4_hw_unpack_supported(torch.device("cuda")):
        pytest.skip("native pair conversion requires gfx950")
    monkeypatch.setattr(tsm, "_mxfp4_hw_unpack_supported", lambda _: hardware)
    device = "cuda"
    # Deliberate row padding would be read as the next slot with a 400-byte stride.
    rows, keys = _mxfp4_rows_case(31, device, row_stride=416)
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


@pytest.mark.parametrize(
    "seq,heads,use_lengths",
    # Split-K, counted slots, then single-pass and masked heads past the CUs.
    [(3, 12, False), (3, 12, True), (1024, 12, False), (1024, 24, False)],
)
def test_mxfp4_prefill_matches_reference(seq, heads, use_lengths):
    device = "cuda"
    rows, keys = _mxfp4_rows_case(seq, device)
    q = torch.randn(seq, heads, 576, device=device, dtype=torch.bfloat16)
    idx = torch.randint(len(keys), (seq, 128), dtype=torch.int32, device=device)
    lengths = torch.full((seq,), 65, dtype=torch.int32, device=device)
    lengths[1] = 0
    idx[2, :64] = -1  # The only live key is in the second split.
    masked = idx.masked_fill(torch.arange(128, device=device) >= lengths[:, None], -1)
    scale = 576**-0.5

    out, lse = triton_sparse_mla_fwd(
        q[..., :512],
        q[..., 512:],
        rows,
        (idx if use_lengths else masked).unsqueeze(1),
        scale,
        topk_length=lengths if use_lengths else None,
        return_lse=True,
        kv_format="mxfp4",
    )

    ref, ref_lse = _keys_reference(q.float(), keys, masked, scale)
    rtol = 1e-2 if (seq, heads) == (1024, 12) and _IS_GFX950 else 0
    torch.testing.assert_close(out[0].float(), ref, rtol=rtol, atol=3e-2)
    torch.testing.assert_close(lse, ref_lse, rtol=0, atol=1e-3)
    assert torch.all(out[0, 1] == 0)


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
    # Scale 2^-31 flushes the block; at both limits 6 still encodes as 0x7.
    k_nope[3, 0, 32:64] = 6 * 2**-31
    k_nope[3, 0, 64:96] = 6 * 2**-30
    k_nope[3, 0, 96:128] = 6 * 2**30
    set_mla_kv_buffer_mxfp4(
        cache,
        torch.tensor([0, 3, 5, 6], dtype=torch.int32, device=device),
        k_nope,
        k_rope,
    )
    assert torch.all(cache[0] == 0xA5) and torch.all(cache[4] == 0xA5)
    assert int(cache[6, 0, 256]) == 127 and int(cache[6, 0, 0]) == 0x64
    assert cache[6, 0, 257:260].tolist() == [127, 127 - 30, 127 + 30]
    assert torch.all(cache[6, 0, 16:32] == 0)
    assert torch.all(cache[6, 0, 32:64] == 0x77)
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
        pytest.skip("device assertions trap invalid rows when TRITON_DEBUG=1")
    from sglang.kernels.ops.kvcache.dsa_quant_mxfp4 import set_mla_kv_buffer_mxfp4

    device = "cuda"
    cache = torch.full((8, 1, 400), 0xA5, dtype=torch.uint8, device=device)
    k_nope = torch.ones((3, 1, 512), dtype=torch.bfloat16, device=device)
    k_rope = torch.ones((3, 1, 64), dtype=torch.bfloat16, device=device)
    k_nope[0, 0, 0] = float("nan")
    k_nope[1, 0, 0] = 6 * 2**31  # Scale overflow invalidates the entire row.
    k_rope[2, 0, 0] = float("inf")
    set_mla_kv_buffer_mxfp4(
        cache,
        torch.tensor([5, 6, 7], dtype=torch.int32, device=device),
        k_nope,
        k_rope,
    )
    assert torch.all(cache[4] == 0xA5)
    assert torch.all(cache[5:, 0, :256] == 0)
    assert torch.all(cache[5:, 0, 256:272] == 127)
    assert torch.all(cache[5:, 0, 272:] == 0)


@pytest.mark.parametrize("dcp_rank", range(4))
def test_mxfp4_writer_dcp_owner_rows(dcp_rank):
    from sglang.kernels.ops.kvcache.dsa_quant_mxfp4 import set_mla_kv_buffer_mxfp4

    dcp_world_size, cap = 4, 8
    device = _DEVICE
    # Every residue, local-row-0 padding (0..3), and the last widened slot.
    loc = torch.tensor(
        [0, 1, 2, 3, 4, 7, 9, 14, dcp_world_size * cap - 1],
        dtype=torch.int64,
        device=device,
    )
    torch.manual_seed(41)
    k_nope = torch.randn((loc.numel(), 1, 512), dtype=torch.bfloat16, device=device)
    k_rope = torch.randn((loc.numel(), 1, 64), dtype=torch.bfloat16, device=device)
    k_nope[:dcp_world_size] = float("nan")
    owned = (loc % dcp_world_size == dcp_rank) & (loc // dcp_world_size > 0)
    # Nonpadding rows owned by other ranks must also be ignored without asserting.
    k_nope[(loc // dcp_world_size > 0) & ~owned] = float("nan")
    cache = torch.full((cap, 1, 400), 0xA5, dtype=torch.uint8, device=device)
    expected = cache.clone()
    set_mla_kv_buffer_mxfp4(
        expected,
        loc[owned] // dcp_world_size,
        k_nope[owned],
        k_rope[owned],
    )
    set_mla_kv_buffer_mxfp4(
        cache,
        loc,
        k_nope,
        k_rope,
        dcp_world_size=dcp_world_size,
        dcp_rank=dcp_rank,
    )
    assert torch.equal(cache, expected)


def test_mxfp4_writer_dcp_rejects_invalid_rank():
    from sglang.kernels.ops.kvcache.dsa_quant_mxfp4 import set_mla_kv_buffer_mxfp4

    cache = torch.zeros((4, 1, 400), dtype=torch.uint8, device=_DEVICE)
    loc = torch.tensor([1], dtype=torch.int64, device=_DEVICE)
    k_nope = torch.zeros((1, 1, 512), dtype=torch.bfloat16, device=_DEVICE)
    k_rope = torch.zeros((1, 1, 64), dtype=torch.bfloat16, device=_DEVICE)
    for bad_world, bad_rank in ((4, -1), (4, 4), (0, 0)):
        with pytest.raises(ValueError, match="dcp_rank"):
            set_mla_kv_buffer_mxfp4(
                cache,
                loc,
                k_nope,
                k_rope,
                dcp_world_size=bad_world,
                dcp_rank=bad_rank,
            )


def _decode_reference(qn, qr, idx, kd, sm, mxfp8_q=True):
    """FP32 attention using the production MXFP8 Q quantizer and dequantized KV."""
    R, H, _ = qn.shape
    if not mxfp8_q:
        return _keys_reference(torch.cat([qn.float(), qr.float()], -1), kd, idx, sm)
    q8 = torch.empty(R, H, 512, device=_DEVICE, dtype=torch.float8_e4m3fn)
    qs = torch.empty(R, H, 16, device=_DEVICE, dtype=torch.uint8)
    qrc = torch.empty(R, H, 64, device=_DEVICE, dtype=torch.bfloat16)
    mla_gfx950._mxfp8_quant_kernel[(R, (H + 15) // 16)](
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


def _assert_decode_close(o, lse, o_ref, lse_ref):
    finite = torch.isfinite(lse_ref)
    assert torch.equal(torch.isfinite(lse), finite)
    assert torch.isneginf(lse[~finite]).all() and torch.all(o[0, ~finite] == 0)
    torch.testing.assert_close(lse[finite], lse_ref[finite], rtol=0, atol=1e-3)
    torch.testing.assert_close(o[0].float(), o_ref, rtol=0, atol=3e-2)


def _spy(monkeypatch, mod, name, tag, seen):
    orig = getattr(mod, name)

    def wrapped(*args, **kwargs):
        seen.append(tag)
        return orig(*args, **kwargs)

    monkeypatch.setattr(mod, name, wrapped)


@pytest.mark.skipif(not is_gfx95_supported(), reason="gfx950 kernel")
@pytest.mark.parametrize("num_splits", [1, 8])
def test_sparse_mla_decode_mxfp4_gfx950_reads_counted_slots(num_splits):
    """Row r attends only to valid slots within its first topk_length[r], whole or
    split-K; RoPE-first head-major Q, padded KV stride, holes, and empty shapes."""
    n, topk, stride = 512, 300, 416
    kv, kd = _mxfp4_rows_case(3, _DEVICE, row_stride=stride, n=n, exp_range=(-4, -1))
    lens = [-1, 0, 1, 31, 32, 33, 255, 257, 35]
    R, H = len(lens), 96
    torch.manual_seed(11 + num_splits)
    # RoPE-first head-major Q: non-contiguous row/head strides and non-zero NoPE offset.
    qbuf = torch.randn(H, R, _DV + _DR, device=_DEVICE, dtype=torch.bfloat16).transpose(
        0, 1
    )
    qr, qn = qbuf[..., :_DR], qbuf[..., _DR:]
    # Fill every slot with a valid row index so reading past topk_length[r] fails loudly.
    idx = torch.randint(0, n, (R, topk), dtype=torch.int32, device=_DEVICE)
    idx[4, 5], idx[4, 17] = -1, n
    idx[7, 0], idx[7, 33] = -1, n + 3
    idx[8, :17], idx[8, 17:35] = -1, n  # positive-count row whose prefix is all invalid
    lengths = torch.tensor(lens, dtype=torch.int32, device=_DEVICE)
    sm = (_DV + _DR) ** -0.5

    assert mla_mxfp4_gfx950.supports_sparse_mla_decode_mxfp4_gfx950(qn, qr, kv, _DV)
    o, lse = mla_mxfp4_gfx950.sparse_mla_decode_mxfp4_gfx950(
        qn, qr, kv, idx.unsqueeze(1), sm, lengths, num_splits=num_splits
    )
    clamped = lengths.clamp(0, topk)
    idx_ref = idx.masked_fill(
        (idx >= n) | (torch.arange(topk, device=_DEVICE) >= clamped[:, None]), -1
    )
    o_ref, lse_ref = _decode_reference(qn, qr, idx_ref, kd, sm)
    _assert_decode_close(o, lse, o_ref, lse_ref)

    # Non-multiple-of-16 heads (H=24, S=8) and full 8-wave occupancy (H=128, S=1).
    for h_edge in (1, 24 if num_splits == 8 else 128):
        q_e = torch.randn(
            3,
            h_edge,
            _DV + _DR,
            device=_DEVICE,
            dtype=torch.bfloat16,
        )
        qn_e, qr_e = q_e[..., :_DV], q_e[..., _DV:]
        o_e, lse_e = mla_mxfp4_gfx950.sparse_mla_decode_mxfp4_gfx950(
            qn_e,
            qr_e,
            kv,
            idx[4:7].unsqueeze(1),
            sm,
            lengths[4:7],
            num_splits=num_splits,
        )
        _assert_decode_close(
            o_e, lse_e, *_decode_reference(qn_e, qr_e, idx_ref[4:7], kd, sm)
        )

    # Empty R, empty topk, and empty KV pool.
    o0, l0 = mla_mxfp4_gfx950.sparse_mla_decode_mxfp4_gfx950(
        qn[:0], qr[:0], kv, idx[:0].unsqueeze(1), sm, lengths[:0], num_splits=num_splits
    )
    assert o0.shape == (1, 0, H, _DV) and l0.shape == (0, H)
    for bad_kv, bad_idx in (
        (kv, torch.empty((R, 1, 0), dtype=torch.int32, device=_DEVICE)),
        (
            torch.empty((0, 1, 400), dtype=torch.uint8, device=_DEVICE),
            idx.unsqueeze(1),
        ),
    ):
        oe, le = mla_mxfp4_gfx950.sparse_mla_decode_mxfp4_gfx950(
            qn, qr, bad_kv, bad_idx, sm, lengths, num_splits=num_splits
        )
        assert torch.all(oe == 0) and torch.isneginf(le).all()


@pytest.mark.skipif(not is_gfx95_supported(), reason="gfx950 kernel")
def test_sparse_mla_decode_mxfp4_gfx950_graph_replay():
    """HIP-graph capture and replay updates output when topk_length mutates in place."""
    n = 512
    kv, kd = _mxfp4_rows_case(5, _DEVICE, row_stride=416, n=n, exp_range=(-4, -1))
    sm = (_DV + _DR) ** -0.5
    for rows, heads, topk, initial, replay, policy in (
        (3, 32, 300, [257, 32, 0], [0, 1, 255], {"num_splits": 8}),
        (
            8,
            96,
            2048,
            [256, 64, 32, 1, 0, 128, 255, 257],
            [0, 1, 31, 32, 33, 255, 256, 257],
            {"expected_topk": 256},
        ),
    ):
        q = torch.randn(rows, heads, _DV + _DR, device=_DEVICE, dtype=torch.bfloat16)
        qn, qr = q[..., :_DV], q[..., _DV:]
        idx = torch.randint(n, (rows, topk), dtype=torch.int32, device=_DEVICE)
        lengths = torch.tensor(initial, dtype=torch.int32, device=_DEVICE)

        def call():
            return mla_mxfp4_gfx950.sparse_mla_decode_mxfp4_gfx950(
                qn, qr, kv, idx.unsqueeze(1), sm, lengths, **policy
            )

        call()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            o, lse = call()
        lengths.copy_(torch.tensor(replay, dtype=torch.int32, device=_DEVICE))
        graph.replay()
        idx_ref = idx.masked_fill(
            torch.arange(topk, device=_DEVICE) >= lengths[:, None], -1
        )
        _assert_decode_close(o, lse, *_decode_reference(qn, qr, idx_ref, kd, sm))

    for rows, splits in ((3, 8), (4, 4), (8, 4), (17, 2), (32, 1)):
        assert mla_mxfp4_gfx950._num_splits_for(rows, 96, 256) == splits
    assert mla_mxfp4_gfx950.num_splits_for(8, 256) == 8


def _wide_mxfp4_pool(min_byte, pool=512, stride=416):
    small, _ = _mxfp4_rows_case(
        7, _DEVICE, row_stride=stride, n=pool, exp_range=(-4, -1)
    )
    base = (min_byte + stride - 1) // stride
    wide = torch.empty((base + pool, 1, stride), dtype=torch.uint8, device=_DEVICE)[
        ..., :400
    ]
    wide[base:] = small
    return small, wide, base


@pytest.mark.skipif(not is_gfx95_supported(), reason="gfx950 kernel")
@pytest.mark.parametrize("num_splits", [1, 8])
def test_sparse_mla_decode_mxfp4_gfx950_reads_rows_past_4gib(num_splits):
    """Padded MXFP4 rows past 4 GiB (so uint32 byte offsets wrap) match a small pool bitwise."""
    r, h, topk, pool = 4, 32, 129, 512
    small, big, base = _wide_mxfp4_pool(1 << 32, pool)
    q = torch.randn(r, h, _DV + _DR, dtype=torch.bfloat16, device=_DEVICE)
    idx = torch.randint(pool, (r, topk), dtype=torch.int32, device=_DEVICE)
    idx[0, 1::2] = -1
    big_idx = torch.where(idx >= 0, idx + base, idx)
    idx[1], big_idx[1] = pool, base + pool
    lengths = torch.tensor([topk, topk, 65, 0], dtype=torch.int32, device=_DEVICE)
    sm = (_DV + _DR) ** -0.5

    def run(kv, indices):
        return mla_mxfp4_gfx950.sparse_mla_decode_mxfp4_gfx950(
            q[..., :_DV],
            q[..., _DV:],
            kv,
            indices.unsqueeze(1),
            sm,
            lengths,
            num_splits=num_splits,
        )

    out, lse = run(small, idx)
    big_out, big_lse = run(big, big_idx)
    del big
    assert out.abs().sum() > 0
    assert torch.equal(out, big_out) and torch.equal(lse, big_lse)
    assert torch.all(big_out[0, 1] == 0) and torch.isneginf(big_lse[1]).all()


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
@pytest.mark.parametrize("stride", [400, 416])
def test_sparse_mla_prefill_mxfp4_gfx950(stride):
    """Single-pass and split-K MXFP4 prefill match reference with padded rows and holes."""
    t, h, topk, pool = 24, 12, 129, 512
    kv, keys = _mxfp4_rows_case(
        31, _DEVICE, row_stride=stride, n=pool, exp_range=(-4, -1)
    )
    q = (
        torch.randn(h, t, _DV + _DR, dtype=torch.bfloat16, device=_DEVICE).transpose(
            0, 1
        )
        * 3.0
    )
    idx = torch.randint(pool, (t, topk), dtype=torch.int32, device=_DEVICE)
    idx[0, 1::2] = -1
    idx[1, ::2] = pool
    idx[2] = pool
    sm_scale = (_DV + _DR) ** -0.5
    ref_out, ref_lse = _keys_reference(
        q.float(), keys, idx.masked_fill(idx >= pool, -1), sm_scale
    )
    keep = torch.arange(t, device=_DEVICE) != 2
    out, lse = sparse_mla_prefill_mxfp4_gfx950.sparse_mla_prefill_mxfp4_gfx950(
        q[..., :_DV], q[..., _DV:], kv, idx.unsqueeze(1), sm_scale, return_lse=True
    )
    assert _rel_err(out[0, keep], ref_out[keep]) < 4e-3
    torch.testing.assert_close(lse[keep], ref_lse[keep], rtol=0, atol=1e-4)
    assert torch.all(out[0, 2] == 0) and torch.isneginf(lse[2]).all()
    split_out, split_lse = (
        sparse_mla_prefill_mxfp4_gfx950.sparse_mla_split_mxfp4_gfx950(
            q[..., :_DV],
            q[..., _DV:],
            kv,
            idx.unsqueeze(1),
            sm_scale,
            splits=8,
            return_lse=True,
        )
    )
    assert _rel_err(split_out[0, keep], ref_out[keep]) < 4e-3
    torch.testing.assert_close(split_lse[keep], ref_lse[keep], rtol=0, atol=1e-4)
    assert torch.all(split_out[0, 2] == 0) and torch.isneginf(split_lse[2]).all()


@pytest.mark.skipif(not is_gfx95_supported(), reason="gfx950 only")
@pytest.mark.parametrize("splits", [None, 8])
def test_sparse_mla_mxfp4_gfx950_reads_rows_past_2gib(splits):
    """Padded rows past 2 GiB (single-pass) and 4 GiB (split) match a small pool bitwise."""
    t, h, topk, pool = 24, 12, 129, 512
    small, big, base = _wide_mxfp4_pool(1 << (31 if splits is None else 32), pool)
    q = torch.randn(t, h, _DV + _DR, dtype=torch.bfloat16, device=_DEVICE)
    idx = torch.randint(pool, (t, topk), dtype=torch.int32, device=_DEVICE)
    idx[0, 1::2] = -1
    big_idx = torch.where(idx >= 0, idx + base, idx)
    idx[1] = pool
    big_idx[1] = base + pool
    sm_scale = (_DV + _DR) ** -0.5

    def run(kv, indices):
        args = (q[..., :_DV], q[..., _DV:], kv, indices, sm_scale)
        if splits is None:
            return sparse_mla_prefill_mxfp4_gfx950.sparse_mla_prefill_mxfp4_gfx950(
                *args, return_lse=True
            )
        return sparse_mla_prefill_mxfp4_gfx950.sparse_mla_split_mxfp4_gfx950(
            *args, splits=splits, return_lse=True
        )

    out, lse = run(small, idx)
    big_out, big_lse = run(big, big_idx)
    del big
    assert out.abs().sum() > 0
    assert torch.equal(out, big_out) and torch.equal(lse, big_lse)
    assert torch.all(big_out[0, 1] == 0) and torch.isneginf(big_lse[1]).all()


@pytest.mark.skipif(not is_gfx95_supported(), reason="gfx950 only")
def test_sparse_mla_prefill_mxfp4_gfx950_wide_rows_with_topk_length():
    pool, topk = 512, 129
    small, wide, base = _wide_mxfp4_pool(1 << 31, pool)
    q = torch.randn(3, 12, _DV + _DR, dtype=torch.bfloat16, device=_DEVICE)
    idx = torch.randint(pool, (3, topk), dtype=torch.int32, device=_DEVICE)
    lengths = torch.tensor([33, 0, 65], dtype=torch.int32, device=_DEVICE)
    masked = idx.masked_fill(torch.arange(topk, device=_DEVICE) >= lengths[:, None], -1)
    for run, policy in (
        (sparse_mla_prefill_mxfp4_gfx950.sparse_mla_prefill_mxfp4_gfx950, {}),
        (sparse_mla_prefill_mxfp4_gfx950.sparse_mla_split_mxfp4_gfx950, {"splits": 8}),
    ):
        args = (q[..., :_DV], q[..., _DV:])
        sm = (_DV + _DR) ** -0.5
        expected, expected_lse = run(
            *args, small, masked, sm, return_lse=True, topk_length=lengths, **policy
        )
        out, lse = run(
            *args, wide, idx + base, sm, return_lse=True, topk_length=lengths, **policy
        )
        assert expected.abs().sum() > 0
        assert torch.equal(out, expected) and torch.equal(lse, expected_lse)


@pytest.mark.skipif(not is_gfx95_supported(), reason="gfx950 only")
def test_triton_sparse_mla_fwd_mxfp4_hip_dispatch(monkeypatch):
    monkeypatch.setattr(tsm, "_cu_count", lambda *_: 256)
    seen = []
    _spy(
        monkeypatch,
        sparse_mla_prefill_mxfp4_gfx950,
        "sparse_mla_split_mxfp4_gfx950",
        "hip_split",
        seen,
    )
    _spy(
        monkeypatch,
        sparse_mla_prefill_mxfp4_gfx950,
        "sparse_mla_prefill_mxfp4_gfx950",
        "hip_single",
        seen,
    )
    _spy(monkeypatch, tsm, "_triton_sparse_mla_fwd_splitk", "triton_splitk", seen)
    _spy(monkeypatch, tsm, "_triton_sparse_mla_fwd_single", "triton_single", seen)

    kv, keys = _mxfp4_rows_case(13, _DEVICE, row_stride=416, exp_range=(-4, -1))
    sm_scale = (_DV + _DR) ** -0.5
    for t, h, topk, want in (
        (15, 4, 33, "triton_splitk"),
        (16, 4, 33, "hip_split"),
        (512, 4, 33, "hip_split"),
        (513, 4, 33, "hip_single"),
        (24, 24, 33, "triton_splitk"),
    ):
        seen.clear()
        q = torch.randn(t, h, _DV + _DR, dtype=torch.bfloat16, device=_DEVICE)
        idx = torch.randint(96, (t, topk), dtype=torch.int32, device=_DEVICE)
        out = triton_sparse_mla_fwd(
            q[..., :_DV],
            q[..., _DV:],
            kv,
            idx.unsqueeze(1),
            sm_scale,
            kv_format="mxfp4",
        )
        assert seen == [want]
        if h <= 16:
            expected, _ = _keys_reference(q.float(), keys, idx, sm_scale)
            assert _rel_err(out[0], expected) < 4e-3

    # Singleton-dim indices [T, 1, 1] with noncanonical inner stride, and topk == 0 fallback.
    seen.clear()
    q1 = torch.randn(24, 4, _DV + _DR, dtype=torch.bfloat16, device=_DEVICE)
    idx1 = torch.zeros((1, 24), dtype=torch.int32, device=_DEVICE).T.unsqueeze(1)
    out1 = triton_sparse_mla_fwd(
        q1[..., :_DV], q1[..., _DV:], kv, idx1, sm_scale, kv_format="mxfp4"
    )
    assert seen == ["hip_split"]
    expected1, _ = _keys_reference(q1.float(), keys, idx1.squeeze(1), sm_scale)
    assert _rel_err(out1[0], expected1) < 4e-3

    seen.clear()
    empty_idx = torch.empty((24, 1, 0), dtype=torch.int32, device=_DEVICE)
    empty_out, empty_lse = triton_sparse_mla_fwd(
        q1[..., :_DV],
        q1[..., _DV:],
        kv,
        empty_idx,
        sm_scale,
        return_lse=True,
        kv_format="mxfp4",
    )
    assert seen == ["triton_splitk"]
    assert torch.all(empty_out == 0) and torch.isneginf(empty_lse).all()


@pytest.mark.skipif(not is_gfx95_supported(), reason="gfx950 only")
def test_mxfp4_decode_uses_gfx950_forward(monkeypatch):
    """Ordinary MXFP4 DCP1 decode (H=12, topk=2048, 1..64 rows) routes through
    triton_sparse_mla_fwd; negative controls and explicit overrides stay on decode."""
    seen = []
    _spy(
        monkeypatch,
        sparse_mla_prefill_mxfp4_gfx950,
        "sparse_mla_split_mxfp4_gfx950",
        "hip_split",
        seen,
    )
    _spy(monkeypatch, tsm, "_triton_sparse_mla_fwd_splitk", "unified_triton", seen)

    pool, topk = 256, 2048
    kv, keys = _mxfp4_rows_case(17, _DEVICE, row_stride=416, n=pool, exp_range=(-4, -1))
    sm_scale = (_DV + _DR) ** -0.5

    for t, want in (
        (8, "unified_triton"),
        (16, "hip_split"),
        (32, "hip_split"),
        (64, "hip_split"),
    ):
        seen.clear()
        q = torch.randn(t, 12, _DV + _DR, dtype=torch.bfloat16, device=_DEVICE)
        idx = torch.randint(pool, (t, topk), dtype=torch.int32, device=_DEVICE)
        idx[0] = -1
        idx[1, :-1] = -1
        idx[2, 1::2] = -1
        out = triton_sparse_mla_decode.triton_sparse_mla_decode_splitk(
            q[..., :_DV],
            q[..., _DV:],
            kv,
            idx.unsqueeze(1),
            sm_scale,
            kv_format="mxfp4",
        )
        assert seen == [want]
        assert out.shape == (1, t, 12, _DV) and torch.all(out[0, 0] == 0)
        ref, _ = _keys_reference(q.float(), keys, idx, sm_scale)
        assert _rel_err(out[0, 1:], ref[1:]) < 4e-3

    # Negative controls: outside row/head/dtype/alignment/override contracts.
    q16 = torch.randn(16, 12, _DV + _DR, dtype=torch.bfloat16, device=_DEVICE)
    idx16 = torch.randint(pool, (16, topk), dtype=torch.int32, device=_DEVICE)
    q_mis = torch.randn(16, 12, _DV + _DR + 2, dtype=torch.bfloat16, device=_DEVICE)
    kv_402, _ = _mxfp4_rows_case(
        18, _DEVICE, row_stride=402, n=pool, exp_range=(-4, -1)
    )
    q65 = torch.randn(65, 12, _DV + _DR, dtype=torch.bfloat16, device=_DEVICE)
    idx65 = torch.randint(pool, (65, topk), dtype=torch.int32, device=_DEVICE)
    q24 = torch.randn(16, 24, _DV + _DR, dtype=torch.bfloat16, device=_DEVICE)
    lens16 = torch.full((16,), 256, dtype=torch.int32, device=_DEVICE)
    base = dict(
        q_nope=q16[..., :_DV], q_rope=q16[..., _DV:], kv=kv, indices=idx16.unsqueeze(1)
    )
    for override in (
        dict(q_nope=q65[..., :_DV], q_rope=q65[..., _DV:], indices=idx65.unsqueeze(1)),
        dict(q_nope=q24[..., :_DV], q_rope=q24[..., _DV:]),
        dict(
            q_nope=q_mis[..., 1 : 1 + _DV], q_rope=q_mis[..., 1 + _DV : 1 + _DV + _DR]
        ),
        dict(kv=kv_402),
        dict(kv_splits=4),
        dict(lengths=lens16),
        dict(return_lse=True),
        dict(indices=idx16.to(torch.int64).unsqueeze(1)),
    ):
        seen.clear()
        triton_sparse_mla_decode.triton_sparse_mla_decode_splitk(
            sm_scale=sm_scale, kv_format="mxfp4", **(base | override)
        )
        assert seen == []

    # HIP-graph capture + in-place mutation replay on both T=1 (unified Triton) and T=16 (HIP).
    for t, want in ((1, "unified_triton"), (16, "hip_split")):
        q = torch.randn(t, 12, _DV + _DR, dtype=torch.bfloat16, device=_DEVICE)
        idx = torch.randint(pool, (t, topk), dtype=torch.int32, device=_DEVICE)

        def call():
            return triton_sparse_mla_decode.triton_sparse_mla_decode_splitk(
                q[..., :_DV],
                q[..., _DV:],
                kv,
                idx.unsqueeze(1),
                sm_scale,
                kv_format="mxfp4",
            )

        seen.clear()
        call()
        assert seen == [want]
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            g_out = call()
        idx.fill_(-1)
        graph.replay()
        assert torch.all(g_out == 0)
        q.copy_(torch.randn_like(q))
        idx.copy_(torch.randint(pool, (t, topk), dtype=torch.int32, device=_DEVICE))
        idx[0, ::2] = -1
        graph.replay()
        eager_out = call()
        assert torch.equal(g_out, eager_out)
        ref, _ = _keys_reference(q.float(), keys, idx, sm_scale)
        assert _rel_err(g_out[0], ref) < 4e-3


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
@pytest.mark.parametrize("kv_format", ["fp8", "mxfp4"])
def test_dcp_partial_reads_the_indexer_local_slots(kv_format, monkeypatch):
    """Sharded index-K hands the backend this rank's compact slots and their counts
    (dcp_local_topk); localizing them again reads other requests' KV. DCP8 decode
    attends with the group's 96 gathered heads on the gfx950 split-K kernel."""
    seen = []
    _spy(monkeypatch, dsa_backend_hip, "sparse_mla_decode_gfx950", "hip_fp8", seen)
    _spy(
        monkeypatch,
        dsa_backend_hip,
        "sparse_mla_decode_mxfp4_gfx950",
        "hip_mxfp4",
        seen,
    )
    _spy(
        monkeypatch,
        triton_sparse_mla_decode,
        "triton_sparse_mla_decode_splitk",
        "triton_splitk",
        seen,
    )

    if kv_format == "fp8":
        kv, kd = _scaled_fp8_ds_mla_kv(_N, seed=0)
        kv = kv.view(torch.float8_e4m3fn)
    else:
        kv, kd = _mxfp4_rows_case(0, _DEVICE, n=_N)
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
        dsa_kv_cache_store_mxfp4=(kv_format == "mxfp4"),
        forward_metadata=SimpleNamespace(dcp_topk_length=lengths),
    )
    layer = SimpleNamespace(scaling=sm, v_head_dim=_DV)
    o, lse = dsa_backend_hip.forward_triton_dcp_partial(backend, qn, qr, kv, idx, layer)
    assert seen == ["hip_mxfp4" if kv_format == "mxfp4" else "hip_fp8"]
    # the slots past each row's count hold -1, so the reference reads only its keys
    o_ref, lse_ref = _decode_reference(qn, qr, idx, kd, sm)
    finite = torch.isfinite(lse_ref)
    assert torch.equal(torch.isfinite(lse), finite)
    assert torch.isneginf(lse[~finite]).all()
    torch.testing.assert_close(lse[finite], lse_ref[finite], rtol=0, atol=1e-3)
    torch.testing.assert_close(o.float(), o_ref, rtol=0, atol=3e-2)

    if kv_format == "mxfp4":
        seen.clear()
        q_mis = torch.randn(R, H, _DV + _DR + 2, device=_DEVICE, dtype=torch.bfloat16)
        qn_m = q_mis[..., 1 : 1 + _DV]
        qr_m = q_mis[..., 1 + _DV : 1 + _DV + _DR]
        o_m, lse_m = dsa_backend_hip.forward_triton_dcp_partial(
            backend, qn_m, qr_m, kv, idx, layer
        )
        assert seen == ["triton_splitk"]
        o_mref, lse_mref = _decode_reference(qn_m, qr_m, idx, kd, sm, mxfp8_q=False)
        assert torch.equal(torch.isfinite(lse_m), finite)
        assert torch.isneginf(lse_m[~finite]).all()
        torch.testing.assert_close(lse_m[finite], lse_mref[finite], rtol=0, atol=1e-3)
        torch.testing.assert_close(o_m.float(), o_mref, rtol=0, atol=3e-2)


@pytest.mark.skipif(not is_gfx95_supported(), reason="gfx950 only")
@pytest.mark.parametrize(
    "splits,stride", [(None, 400), (None, 416), (4, 416), (8, 400)]
)
def test_sparse_mla_prefill_mxfp4_gfx950_topk_length(splits, stride):
    """Per-row topk_length bounds native MXFP4 prefill/split-K without reading past it."""
    torch.manual_seed(202612)
    pool, topk, heads = 160, 256, 12
    kv, keys = _mxfp4_rows_case(
        21, _DEVICE, row_stride=stride, n=pool, exp_range=(-4, -1)
    )
    lens_list = [-5, 0, 1, 31, 32, 33, 64, 65, 128, 129, topk + 17, 35]
    t = len(lens_list)
    q = torch.randn(t, heads, _DV + _DR, dtype=torch.bfloat16, device=_DEVICE)
    # Poison every slot with valid KV row ids so reading past topk_length[r] fails loudly.
    idx = torch.randint(pool, (t, topk), dtype=torch.int32, device=_DEVICE)
    idx[6, [3, 17, 48]] = -1
    idx[8, [5, 63]] = pool + 3  # OOB positive slots inside active prefix
    idx[11, :35] = -1  # all masked inside active prefix, poisoned valid tail after 35
    topk_length = torch.tensor(lens_list, dtype=torch.int32, device=_DEVICE)
    sm_scale = (_DV + _DR) ** -0.5

    if splits is None:
        launch, split_kwargs = (
            sparse_mla_prefill_mxfp4_gfx950.sparse_mla_prefill_mxfp4_gfx950,
            {},
        )
    else:
        launch, split_kwargs = (
            sparse_mla_prefill_mxfp4_gfx950.sparse_mla_split_mxfp4_gfx950,
            {"splits": splits},
        )

    def run(q, idx, lengths, return_lse=True):
        return launch(
            q[..., :_DV],
            q[..., _DV:],
            kv,
            idx.unsqueeze(1),
            sm_scale,
            return_lse=return_lse,
            topk_length=lengths,
            **split_kwargs,
        )

    out, lse = run(q, idx, topk_length)
    eff = idx.clone()
    eff[eff >= pool] = -1
    for r, n in enumerate(lens_list):
        eff[r, max(0, min(n, topk)) :] = -1
    ref, ref_lse = _keys_reference(q.float(), keys, eff, sm_scale)
    finite = torch.isfinite(ref_lse)
    assert torch.equal(torch.isfinite(lse), finite)
    assert torch.all(out[0, ~finite] == 0)
    assert torch.isneginf(lse[~finite]).all()
    assert _rel_err(out[0, finite], ref[finite]) < 4e-3
    torch.testing.assert_close(lse[finite], ref_lse[finite], rtol=0, atol=1e-4)

    # T=0 with empty topk_length succeeds cleanly.
    out0, lse0 = run(q[:0], idx[:0], topk_length[:0])
    assert out0.shape == (1, 0, heads, _DV) and lse0.shape == (0, heads)

    # Negative validation controls on topk_length.
    bad_lengths = (
        topk_length.unsqueeze(0),
        topk_length[:-1],
        torch.zeros((t + 1,), dtype=torch.int32, device=_DEVICE),
        topk_length.to(torch.int64),
        torch.zeros((t * 2,), dtype=torch.int32, device=_DEVICE)[::2],
        topk_length.cpu(),
    )
    for bad in bad_lengths:
        with pytest.raises(ValueError, match="topk_length"):
            run(q, idx, bad, return_lse=False)


@pytest.mark.skipif(not is_gfx95_supported(), reason="gfx950 only")
def test_triton_sparse_mla_fwd_mxfp4_short_prefix_dispatch(monkeypatch):
    """Short-prefix MXFP4 forward bounds HIP and high-CTA Triton without hurting T<16."""
    monkeypatch.setattr(tsm, "_cu_count", lambda *_: 256)
    calls = []

    def spy(mod, name, record):
        launch = getattr(mod, name)

        def wrapped(*args, **kwargs):
            calls.append(record(args, kwargs))
            return launch(*args, **kwargs)

        monkeypatch.setattr(mod, name, wrapped)

    prefill = sparse_mla_prefill_mxfp4_gfx950
    spy(
        prefill,
        "sparse_mla_split_mxfp4_gfx950",
        lambda a, k: (
            "hip_split",
            a[5] if len(a) > 5 else k["splits"],
            k.get("topk_length") is not None,
        ),
    )
    spy(
        prefill,
        "sparse_mla_prefill_mxfp4_gfx950",
        lambda a, k: (
            "hip_single",
            k.get("topk_length") is not None,
        ),
    )
    spy(
        tsm,
        "_triton_sparse_mla_fwd_splitk",
        lambda a, k: (
            "triton_splitk",
            a[6] if len(a) > 6 else k["kv_splits"],
            k.get("use_topk_length", False),
        ),
    )
    spy(tsm, "q8kv8_topk_length_from_indices", lambda a, k: ("backscan",))

    pool = 256
    kv, keys = _mxfp4_rows_case(22, _DEVICE, row_stride=416, n=pool, exp_range=(-4, -1))
    sm_scale = (_DV + _DR) ** -0.5

    def _short_idx(t, k):
        idx = torch.full((t, k), -1, dtype=torch.int32, device=_DEVICE)
        for r in range(t):
            n = 32 if r == 1 else 1 + r % 128
            idx[r, :n] = torch.randint(pool, (n,), dtype=torch.int32, device=_DEVICE)
        if t >= 3:
            idx[0] = -1  # all masked
            idx[1, [2, 19]] = -1  # interior holes
        return idx

    def query(rows, heads):
        return torch.randn(rows, heads, _DV + _DR, dtype=torch.bfloat16, device=_DEVICE)

    def run(q, idx, max_topk_length=128, **kwargs):
        calls.clear()
        return triton_sparse_mla_fwd(
            q[..., :_DV],
            q[..., _DV:],
            kv,
            idx,
            sm_scale,
            max_topk_length=max_topk_length,
            kv_format="mxfp4",
            **kwargs,
        )

    q64, idx64 = query(64, 12), _short_idx(64, 2048)
    out, lse = run(q64, idx64.unsqueeze(1), return_lse=True)
    assert calls == [("backscan",), ("hip_split", 4, True)]
    ref, ref_lse = _keys_reference(q64.float(), keys, idx64, sm_scale)
    finite = torch.isfinite(ref_lse)
    assert torch.all(out[0, ~finite] == 0) and torch.isneginf(lse[~finite]).all()
    assert _rel_err(out[0, finite], ref[finite]) < 4e-3

    run(q64, idx64.unsqueeze(1), 64)
    assert calls == [("backscan",), ("hip_split", 2, True)]

    q513, idx513 = query(513, 12), _short_idx(513, 2048)
    out513 = run(q513, idx513.unsqueeze(1))
    assert calls == [("backscan",), ("hip_single", True)]
    ref513, _ = _keys_reference(q513[:8].float(), keys, idx513[:8], sm_scale)
    assert torch.all(out513[0, 0] == 0)
    assert _rel_err(out513[0, 1:8], ref513[1:8]) < 4e-3

    # H=24 falls back to bounded Triton, including a padded noncontiguous 2D view.
    q24 = query(64, 24)
    idx24 = torch.empty((64, 2064), dtype=torch.int32, device=_DEVICE)[:, :2048]
    idx24.copy_(idx64)
    out24, lse24 = run(q24, idx24, return_lse=True)
    assert calls == [("backscan",), ("triton_splitk", 1, True)]
    ref24, ref24_lse = _keys_reference(q24[:6].float(), keys, idx24[:6], sm_scale)
    fin24 = torch.isfinite(ref24_lse)
    assert (
        torch.all(out24[0, :6][~fin24] == 0) and torch.isneginf(lse24[:6][~fin24]).all()
    )
    assert _rel_err(out24[0, :6][fin24], ref24[fin24]) < 4e-3

    # Explicit lengths bypass the backscan and mask the otherwise live tail.
    idx_exp = torch.randint(pool, (64, 128), dtype=torch.int32, device=_DEVICE)
    tl_exp = torch.full((64,), 48, dtype=torch.int32, device=_DEVICE)
    out_exp = run(q64, idx_exp.unsqueeze(1), None, topk_length=tl_exp)
    assert calls == [("hip_split", 4, True)]
    eff_exp = idx_exp.clone()
    eff_exp[:, 48:] = -1
    ref_exp, _ = _keys_reference(q64[:8].float(), keys, eff_exp[:8], sm_scale)
    assert _rel_err(out_exp[0, :8], ref_exp) < 4e-3

    for rows, heads in ((1, 12), (8, 12), (15, 12), (16, 24)):
        run(query(rows, heads), _short_idx(rows, 2048).unsqueeze(1))
        assert len(calls) == 1 and calls[0][0] == "triton_splitk"
        assert calls[0][1] > 1 and calls[0][2] is False

    for idx_case, bound in (
        (idx64, 513),
        (idx64, None),
        (_short_idx(64, 2050), 128),
        (idx64.to(torch.int64), 128),
        (idx64[:, :1024], 128),
    ):
        run(q64, idx_case.unsqueeze(1), bound)
        assert calls == [("hip_split", 8, False)]

    # Triton accepts lengths with extra rows; native prefill requires exactly T.
    run(q64, idx_exp.unsqueeze(1), topk_length=torch.cat((tl_exp, tl_exp[:1])))
    assert calls == [("triton_splitk", 1, True)]


@pytest.mark.skipif(not is_gfx95_supported(), reason="gfx950 only")
def test_triton_sparse_mla_fwd_mxfp4_short_prefix_graph_replay():
    """Capturing with max_topk_length=128 still attends all 2048 keys on replay growth."""
    torch.manual_seed(202613)
    pool, t, heads, topk = 256, 64, 12, 2048
    kv, keys = _mxfp4_rows_case(23, _DEVICE, row_stride=416, n=pool, exp_range=(-4, -1))
    q = torch.randn(t, heads, _DV + _DR, dtype=torch.bfloat16, device=_DEVICE)
    idx = torch.full((t, 1, topk), -1, dtype=torch.int32, device=_DEVICE)
    idx[:, 0, :96] = torch.randint(pool, (t, 96), dtype=torch.int32, device=_DEVICE)
    sm_scale = (_DV + _DR) ** -0.5

    # Warmup before capture
    triton_sparse_mla_fwd(
        q[..., :_DV],
        q[..., _DV:],
        kv,
        idx,
        sm_scale,
        max_topk_length=128,
        return_lse=True,
        kv_format="mxfp4",
    )
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        out_g, lse_g = triton_sparse_mla_fwd(
            q[..., :_DV],
            q[..., _DV:],
            kv,
            idx,
            sm_scale,
            max_topk_length=128,
            return_lse=True,
            kv_format="mxfp4",
        )

    # Replay 1: short prefix with interior holes and an all-masked row.
    idx.fill_(-1)
    idx[1:, 0, :128] = torch.randint(
        pool, (t - 1, 128), dtype=torch.int32, device=_DEVICE
    )
    idx[1, 0, [4, 33, 99]] = -1
    g.replay()
    ref1, ref1_lse = _keys_reference(q[:6].float(), keys, idx[:6, 0], sm_scale)
    assert torch.all(out_g[0, 0] == 0) and torch.isneginf(lse_g[0]).all()
    assert _rel_err(out_g[0, 1:6], ref1[1:6]) < 4e-3
    torch.testing.assert_close(lse_g[1:6], ref1_lse[1:6], rtol=0, atol=1e-4)

    # Replay 2: grow past captured max_topk_length=128 to full 2048 live keys.
    idx.copy_(torch.randint(pool, (t, 1, topk), dtype=torch.int32, device=_DEVICE))
    g.replay()
    ref2, ref2_lse = _keys_reference(q[:6].float(), keys, idx[:6, 0], sm_scale)
    assert _rel_err(out_g[0, :6], ref2) < 4e-3
    torch.testing.assert_close(lse_g[:6], ref2_lse, rtol=0, atol=1e-4)

    # Replay 3: all masked.
    idx.fill_(-1)
    g.replay()
    assert torch.all(out_g == 0) and torch.isneginf(lse_g).all()


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
