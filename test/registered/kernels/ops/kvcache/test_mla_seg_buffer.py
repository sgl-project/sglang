"""Seg-packed MLA KV pages for the gfx1250 asm MLA decode (mla_seg_buffer)."""

import sys
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from sglang.kernels.ops.kvcache.mla_buffer import set_mla_kv_buffer_triton
from sglang.kernels.ops.kvcache.mla_seg_buffer import (
    build_mla_page_table,
    mask_empty_mla_rows,
    quant_pad_mla_q,
    seg_get_mla_kv_buffer,
    seg_set_mla_kv_buffer,
)
from sglang.kernels.ops.quantization.fp8_kernel import is_fp8_fnuz
from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=15, stage="base-a-jit-kernel-unit", runner_config="amd")

DEVICE = "cuda"
PAGE = 64
NOPE = 512
ROPE = 64
DIM = NOPE + ROPE
NUM_PAGES = 32
FP8 = torch.float8_e4m3fnuz if is_fp8_fnuz() else torch.float8_e4m3fn


def _seg_ref_write(kv_buffer, loc, nope, rope):
    """Token rows -> seg-packed pages, one token at a time."""
    flat = kv_buffer.view(-1)
    for i, t in enumerate(loc.tolist()):
        if t == 0:
            continue
        page, slot = divmod(t, PAGE)
        base = page * PAGE * DIM
        flat[base + slot * NOPE : base + (slot + 1) * NOPE] = nope[i].reshape(-1)
        rope_base = base + PAGE * NOPE + slot * ROPE
        flat[rope_base : rope_base + ROPE] = rope[i].reshape(-1)


def _rows(n, dtype=torch.uint8):
    nope = torch.randint(1, 255, (n, 1, NOPE), dtype=torch.uint8, device=DEVICE)
    rope = torch.randint(1, 255, (n, 1, ROPE), dtype=torch.uint8, device=DEVICE)
    return nope.view(dtype), rope.view(dtype)


def _empty_pool():
    return torch.zeros((NUM_PAGES * PAGE, 1, DIM), dtype=torch.uint8, device=DEVICE)


# One full page, a partial page, and a scattered set that skips the dummy slot.
LOCS = [
    list(range(PAGE, 2 * PAGE)),
    list(range(3 * PAGE, 3 * PAGE + 10)),
    [0, 5, 70, 191, 640, 1000, 2047],
]


@pytest.mark.parametrize("locs", LOCS)
def test_seg_write_matches_reference_layout(locs):
    loc = torch.tensor(locs, dtype=torch.int64, device=DEVICE)
    nope, rope = _rows(len(locs))
    out, ref = _empty_pool(), _empty_pool()

    seg_set_mla_kv_buffer(out, loc, nope, rope, PAGE)
    _seg_ref_write(ref, loc, nope, rope)

    torch.testing.assert_close(out, ref, rtol=0, atol=0)


@pytest.mark.parametrize("locs", LOCS)
def test_seg_read_roundtrip(locs):
    loc = torch.tensor([t for t in locs if t != 0], dtype=torch.int64, device=DEVICE)
    nope, rope = _rows(loc.numel())
    kv = _empty_pool()
    seg_set_mla_kv_buffer(kv, loc, nope, rope, PAGE)

    got_nope = torch.empty_like(nope)
    got_rope = torch.empty_like(rope)
    seg_get_mla_kv_buffer(kv, loc, got_nope, got_rope, PAGE)

    torch.testing.assert_close(got_nope, nope, rtol=0, atol=0)
    torch.testing.assert_close(got_rope, rope, rtol=0, atol=0)


@pytest.mark.parametrize("locs", LOCS)
def test_seg_read_matches_token_major_path(locs):
    loc = torch.tensor(locs, dtype=torch.int64, device=DEVICE)
    nope, rope = _rows(len(locs))
    token_major, seg = _empty_pool(), _empty_pool()
    set_mla_kv_buffer_triton(token_major, loc, nope, rope)
    seg_set_mla_kv_buffer(seg, loc, nope, rope, PAGE)

    got_nope = torch.empty_like(nope)
    got_rope = torch.empty_like(rope)
    seg_get_mla_kv_buffer(seg, loc, got_nope, got_rope, PAGE)

    want = token_major[loc]
    torch.testing.assert_close(got_nope, want[..., :NOPE], rtol=0, atol=0)
    torch.testing.assert_close(got_rope, want[..., NOPE:], rtol=0, atol=0)


def test_seg_read_casts_to_output_dtype():
    loc = torch.arange(PAGE + 1, 2 * PAGE + 7, dtype=torch.int64, device=DEVICE)
    nope = torch.randn((loc.numel(), 1, NOPE), device=DEVICE).to(FP8)
    rope = torch.randn((loc.numel(), 1, ROPE), device=DEVICE).to(FP8)
    kv = _empty_pool()
    seg_set_mla_kv_buffer(kv, loc, nope.view(torch.uint8), rope.view(torch.uint8), PAGE)

    got_nope = torch.empty(nope.shape, dtype=torch.bfloat16, device=DEVICE)
    got_rope = torch.empty(rope.shape, dtype=torch.bfloat16, device=DEVICE)
    seg_get_mla_kv_buffer(kv.view(FP8), loc, got_nope, got_rope, PAGE)

    torch.testing.assert_close(got_nope, nope.to(torch.bfloat16), rtol=0, atol=0)
    torch.testing.assert_close(got_rope, rope.to(torch.bfloat16), rtol=0, atol=0)


def test_pool_cpu_backup_keeps_partial_page():
    """The retraction backup path: rows gathered out of a partly filled page
    and scattered back must keep their rope segment."""
    from sglang.srt.mem_cache.memory_pool import MLATokenToKVPool

    pool = SimpleNamespace(kv_cache_dim=DIM, kv_lora_rank=NOPE, page_size=PAGE)
    loc = torch.arange(2 * PAGE, 3 * PAGE + 10, dtype=torch.int64, device=DEVICE)
    nope, rope = _rows(loc.numel())
    src = _empty_pool()
    seg_set_mla_kv_buffer(src, loc, nope, rope, PAGE)

    rows = MLATokenToKVPool._seg_gather_rows(pool, src, loc).cpu().to(DEVICE)
    dst = _empty_pool()
    MLATokenToKVPool._seg_write(pool, dst, loc, rows[..., :NOPE], rows[..., NOPE:])

    torch.testing.assert_close(dst, src, rtol=0, atol=0)


def _page_table_ref(req_to_token, req_pool_indices, seq_lens, dcp_world=1, dcp_rank=0):
    span = PAGE * dcp_world
    indptr, indices, last = [0], [], []
    for rp, seq in zip(req_pool_indices.tolist(), seq_lens.tolist()):
        seq = max((max(seq, 0) + dcp_world - 1 - dcp_rank) // dcp_world, 1)
        n = -(-seq // PAGE)
        indices += (req_to_token[rp, torch.arange(n) * span] // span).tolist()
        indptr.append(indptr[-1] + n)
        last.append(seq - (n - 1) * PAGE)
    return indptr, indices, last


def _make_req_to_token(num_reqs, max_tokens, span=PAGE):
    """Each request's ids fill whole pages of ``span`` ids (PAGE * DCP world)."""
    req_to_token = torch.zeros((num_reqs, max_tokens), dtype=torch.int32)
    pages = torch.randperm(NUM_PAGES * 8 - 1)[: num_reqs * (max_tokens // span)] + 1
    pages = pages.view(num_reqs, -1)
    slots = torch.arange(span, dtype=torch.int32)
    for r in range(num_reqs):
        req_to_token[r] = (pages[r, :, None] * span + slots).reshape(-1).int()
    return req_to_token.to(DEVICE)


def _page_table_buffers(num_reqs, max_tokens):
    return (
        torch.zeros(num_reqs + 1, dtype=torch.int32, device=DEVICE),
        torch.zeros(num_reqs * (max_tokens // PAGE), dtype=torch.int32, device=DEVICE),
        torch.ones(num_reqs, dtype=torch.int32, device=DEVICE),
    )


@pytest.mark.parametrize(
    "seq_lens", [[1], [64], [65, 1, 300], [0, 129, 640, 63, 64, 1000]]
)
def test_page_table_matches_reference(seq_lens):
    num_reqs, max_tokens = 8, 1024
    req_to_token = _make_req_to_token(num_reqs, max_tokens)
    bs = len(seq_lens)
    req_pool_indices = torch.randperm(num_reqs)[:bs].to(DEVICE)
    seq = torch.tensor(seq_lens, dtype=torch.int64, device=DEVICE)
    kv_indptr, kv_indices, last_page_len = _page_table_buffers(num_reqs, max_tokens)

    build_mla_page_table(
        req_to_token, req_pool_indices, seq, PAGE, kv_indptr, kv_indices, last_page_len
    )

    indptr, indices, last = _page_table_ref(req_to_token.cpu(), req_pool_indices, seq)
    assert kv_indptr[: bs + 1].tolist() == indptr
    assert kv_indices[: indptr[-1]].tolist() == indices
    assert last_page_len[:bs].tolist() == last


def test_page_table_cuda_graph_replay():
    """Built from graph-static inputs, a replay must follow the new batch."""
    num_reqs, max_tokens, bs = 8, 1024, 4
    req_to_token = _make_req_to_token(num_reqs, max_tokens)
    req_pool_indices = torch.arange(bs, device=DEVICE)
    seq = torch.tensor([1, 64, 65, 300], dtype=torch.int64, device=DEVICE)
    kv_indptr, kv_indices, last_page_len = _page_table_buffers(num_reqs, max_tokens)

    def build():
        build_mla_page_table(
            req_to_token,
            req_pool_indices,
            seq,
            PAGE,
            kv_indptr,
            kv_indices,
            last_page_len,
        )

    build()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        build()

    req_pool_indices.copy_(torch.tensor([7, 2, 5, 0], device=DEVICE))
    seq.copy_(torch.tensor([1000, 1, 129, 64], device=DEVICE))
    graph.replay()
    torch.cuda.synchronize()

    indptr, indices, last = _page_table_ref(req_to_token.cpu(), req_pool_indices, seq)
    assert kv_indptr[: bs + 1].tolist() == indptr
    assert kv_indices[: indptr[-1]].tolist() == indices
    assert last_page_len[:bs].tolist() == last


@pytest.mark.parametrize("dcp_rank", [0, 1])
@pytest.mark.parametrize("seq_lens", [[1], [2, 128, 129], [0, 1, 257, 2047, 2048]])
def test_page_table_dcp_covers_rank_shard(seq_lens, dcp_rank):
    dcp_world = 2
    num_reqs, max_tokens = 8, 2048
    req_to_token = _make_req_to_token(num_reqs, max_tokens, span=PAGE * dcp_world)
    bs = len(seq_lens)
    req_pool_indices = torch.randperm(num_reqs)[:bs].to(DEVICE)
    seq = torch.tensor(seq_lens, dtype=torch.int64, device=DEVICE)
    kv_indptr, kv_indices, last_page_len = _page_table_buffers(num_reqs, max_tokens)

    build_mla_page_table(
        req_to_token,
        req_pool_indices,
        seq,
        PAGE,
        kv_indptr,
        kv_indices,
        last_page_len,
        dcp_world_size=dcp_world,
        dcp_rank=dcp_rank,
    )

    indptr, indices, last = _page_table_ref(
        req_to_token.cpu(), req_pool_indices, seq, dcp_world, dcp_rank
    )
    assert kv_indptr[: bs + 1].tolist() == indptr
    assert kv_indices[: indptr[-1]].tolist() == indices
    assert last_page_len[:bs].tolist() == last


@pytest.mark.parametrize("dcp_rank", [0, 1])
def test_seg_write_dcp_keeps_owned_rows(dcp_rank):
    """Widened ids: a rank stores only the ids it owns, at id // DCP world."""
    dcp_world = 2
    locs = [0, 4, 5, 70, 191, 640, 1000, 2047, 3000, 4095]
    loc = torch.tensor(locs, dtype=torch.int64, device=DEVICE)
    nope, rope = _rows(len(locs))
    out, ref = _empty_pool(), _empty_pool()

    seg_set_mla_kv_buffer(
        out, loc, nope, rope, PAGE, dcp_world_size=dcp_world, dcp_rank=dcp_rank
    )
    owned = (loc != 0) & (loc % dcp_world == dcp_rank)
    _seg_ref_write(ref, loc[owned] // dcp_world, nope[owned], rope[owned])

    torch.testing.assert_close(out, ref, rtol=0, atol=0)


@pytest.mark.parametrize("tokens,heads", [(1, 16), (5, 128), (0, 64)])
def test_quant_pad_q_static_scale(tokens, heads):
    q = torch.randn((tokens, heads, DIM), dtype=torch.bfloat16, device=DEVICE) * 4
    scale = torch.ones(1, dtype=torch.float32, device=DEVICE)

    q_fp8, q_scale = quant_pad_mla_q(q, FP8, scale)

    assert q_fp8.shape == q.shape and q_fp8.dtype == FP8
    assert q_fp8.stride(1) == 768 and q_scale is scale
    fp8_max = torch.finfo(FP8).max
    ref = q.float().clamp(-fp8_max, fp8_max).to(FP8)
    torch.testing.assert_close(q_fp8.float(), ref.float(), rtol=0, atol=0)


def test_quant_pad_q_dynamic_scale():
    q = torch.randn((3, 16, DIM), dtype=torch.bfloat16, device=DEVICE) * 1000

    q_fp8, q_scale = quant_pad_mla_q(q, FP8, None)

    fp8_max = torch.finfo(FP8).max
    expected_scale = q.abs().amax().float() / fp8_max
    torch.testing.assert_close(q_scale.reshape(()), expected_scale)
    assert q_fp8.float().abs().max() <= fp8_max
    torch.testing.assert_close(
        q_fp8.float() * q_scale, q.float(), rtol=0.07, atol=q_scale.item()
    )


@pytest.mark.parametrize(
    "empty",
    [[False] * 5, [True] * 5, [True, False, False, True, False], [True], [False], []],
)
@pytest.mark.parametrize("heads", [16, 64])
def test_mask_empty_rows_matches_masked_fill(empty, heads):
    """An empty DCP shard's rows become (0, -inf); the other rows are untouched."""
    t = len(empty)
    mask = torch.tensor(empty, dtype=torch.bool, device=DEVICE)
    # Unmasked rows hold a NaN and an inf, which the kernel must not disturb.
    o = torch.randn((t, heads, NOPE), dtype=torch.bfloat16, device=DEVICE)
    lse = torch.randn((t, heads), dtype=torch.float32, device=DEVICE)
    o[:, 0, 0], lse[:, -1] = float("nan"), float("inf")
    want_o = o.masked_fill(mask[:, None, None], 0.0)
    want_lse = lse.masked_fill(mask[:, None], float("-inf"))

    # One spare row on each side catches a write outside the batch.
    pool_o = torch.full((t + 2, heads, NOPE), 7.0, dtype=o.dtype, device=DEVICE)
    pool_lse = torch.full((t + 2, heads), 7.0, dtype=lse.dtype, device=DEVICE)
    pool_o[1 : t + 1], pool_lse[1 : t + 1] = o, lse
    mask_empty_mla_rows(pool_o[1 : t + 1], pool_lse[1 : t + 1], mask)

    exact = dict(rtol=0, atol=0, equal_nan=True)
    torch.testing.assert_close(pool_o[1 : t + 1], want_o, **exact)
    torch.testing.assert_close(pool_lse[1 : t + 1], want_lse, **exact)
    for pool in (pool_o, pool_lse):
        assert (pool[0] == 7.0).all() and (pool[-1] == 7.0).all()


def _startup_guard(
    backends=("aiter", "aiter"),
    hicache=False,
    offload=False,
    backup=None,
    decode_backend="asm",
    dcp=False,
    pd_mode="null",
):
    from sglang.srt.environ import envs
    from sglang.srt.mem_cache import memory_pool

    memory = SimpleNamespace(enable_hierarchical_cache=hicache)
    disagg = SimpleNamespace(
        disaggregation_mode=pd_mode,
        disaggregation_decode_enable_offload_kvcache=offload,
        disaggregation_decode_retraction_backup=backup,
    )
    parallel = SimpleNamespace(dcp_enabled=dcp)
    with (
        envs.SGLANG_AITER_MLA_DECODE_BACKEND.override(decode_backend),
        mock.patch.object(memory_pool, "_is_hip", True),
        mock.patch.object(memory_pool, "is_gfx1250_supported", lambda: True),
        mock.patch.object(memory_pool, "attention_backends", lambda: backends),
        mock.patch.object(memory_pool, "get_memory", lambda: memory),
        mock.patch.object(memory_pool, "get_disagg", lambda: disagg),
        mock.patch.object(memory_pool, "get_parallel", lambda: parallel),
    ):
        return memory_pool.want_mla_seg_page_layout(
            memory_pool.MLATokenToKVPool,
            dtype=torch.float8_e4m3fn,
            page_size=PAGE,
            kv_lora_rank=NOPE,
            qk_rope_head_dim=ROPE,
            use_dsa=False,
            kv_cache_dim=DIM,
        )


def test_startup_guard_accepts_aiter():
    assert _startup_guard() is True


@pytest.mark.parametrize("decode_backend", ["auto", "triton", "gluon"])
def test_other_decode_backends_keep_token_rows(decode_backend):
    assert _startup_guard(decode_backend=decode_backend) is False


def test_dcp_asm_uses_seg_pages():
    assert _startup_guard(dcp=True) is True


@pytest.mark.parametrize(
    "backends", [("triton", "triton"), ("triton", "aiter"), ("aiter", "triton")]
)
def test_startup_guard_rejects_other_backends(backends):
    with pytest.raises(ValueError, match="--attention-backend aiter"):
        _startup_guard(backends=backends)


@pytest.mark.parametrize(
    "kwargs",
    [dict(hicache=True), dict(offload=True), dict(backup="host_pool")],
)
def test_startup_guard_rejects_host_pools(kwargs):
    with pytest.raises(ValueError, match="host KV pools"):
        _startup_guard(**kwargs)


@pytest.mark.parametrize("pd_mode", ["prefill", "decode"])
def test_startup_guard_rejects_pd(pd_mode):
    with pytest.raises(ValueError, match="PD disaggregation"):
        _startup_guard(pd_mode=pd_mode)


def _backend_asm_init(env_value, dcp_world_size):
    """The backend's asm-decode init on gfx1250 with a resolved "asm" backend
    and a token-major pool."""
    from sglang.srt.environ import envs
    from sglang.srt.layers.attention import aiter_backend

    backend = SimpleNamespace(
        token_to_kv_pool=SimpleNamespace(mla_seg_page_layout=False),
        use_mla=True,
        mla_decode_backend="asm",
        dcp_world_size=dcp_world_size,
    )
    with (
        envs.SGLANG_AITER_MLA_DECODE_BACKEND.override(env_value),
        mock.patch.object(aiter_backend, "is_gfx1250_supported", lambda: True),
    ):
        return aiter_backend.AiterAttnBackend._init_gfx1250_mla_asm_decode(
            backend, None
        )


def test_backend_dcp_auto_keeps_token_major_decode():
    # Under DCP "auto" resolves to "asm" without asking for seg-packed pages.
    assert _backend_asm_init("auto", dcp_world_size=2) is False


@pytest.mark.parametrize(
    "env_value,dcp_world_size", [("asm", 1), ("asm", 2), ("auto", 1)]
)
def test_backend_asm_needs_seg_pool(env_value, dcp_world_size):
    with pytest.raises(ValueError, match="seg-packed MLA KV pool"):
        _backend_asm_init(env_value, dcp_world_size)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
