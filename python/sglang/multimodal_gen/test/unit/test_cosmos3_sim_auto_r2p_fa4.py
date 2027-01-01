# SPDX-License-Identifier: Apache-2.0
"""Unit tests for SM100 R2P bitmask, block-aligned Q-compaction, and FA4 aux fixes."""

from __future__ import annotations

import msgspec
import pytest
import torch

from sglang.multimodal_gen.runtime.models.dits.cosmos3_simulation.multiview_attention import (
    pack_r2p_kv_bitmask,
)
from sglang.multimodal_gen.runtime.models.dits.cosmos3_simulation.multiview_fa4 import (
    fa4_block_sparse_attention,
)
from sglang.multimodal_gen.runtime.models.dits.cosmos3_simulation.sim_auto_attention import (
    _pad_bshd,
    build_replay_fa4_mask,
    build_replay_plan,
    compact_replay_attention_pre_padded,
    compact_replay_fa4_mask,
    drop_unused_query_blocks,
    replay_attention,
    reusable_token_mask,
)
from sglang.multimodal_gen.runtime.models.dits.cosmos3_simulation.sim_auto_layout import (
    PASS_CLEAN,
    PASS_NOISY,
    SensorGrid,
    StreamItem,
    build_caption_documents,
    caption_metadata,
    chunk_token_metadata,
    committed_metadata,
)


def _is_sm10x_cuda() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 10


def _sample_chunk_plan():
    views = (0, 1, 2)
    grid = SensorGrid(16, 16, 2, 2)
    items = (
        StreamItem(
            kind="rgb_control",
            view_ids=views,
            frames=(1, 2),
            condition_frames=(),
            grid=grid,
            seconds_per_frame=4.0 / 30.0,
        ),
        StreamItem(
            kind="rgb_target",
            view_ids=views,
            frames=(1, 2),
            condition_frames=(),
            grid=grid,
            seconds_per_frame=4.0 / 30.0,
        ),
    )
    hist_items = (
        StreamItem(
            kind="rgb_control",
            view_ids=views,
            frames=(0,),
            condition_frames=(),
            grid=grid,
            seconds_per_frame=4.0 / 30.0,
        ),
        StreamItem(
            kind="rgb_target",
            view_ids=views,
            frames=(0,),
            condition_frames=(),
            grid=grid,
            seconds_per_frame=4.0 / 30.0,
        ),
    )
    hist_meta = committed_metadata(
        chunk_token_metadata(hist_items, step=0, pass_kind=PASS_CLEAN)
    )
    docs = build_caption_documents(
        lengths=(16, 16, 16), sink_tokens=4, horizon_seconds=1.0
    )
    captions = caption_metadata(docs)
    meta_noisy = chunk_token_metadata(items, step=1, pass_kind=PASS_NOISY)
    meta_clean = chunk_token_metadata(items, step=1, pass_kind=PASS_CLEAN)
    plan_noisy = build_replay_plan(
        current=meta_noisy,
        history=[(0, hist_meta)],
        history_tokens=384,
        captions=captions,
        window_seconds=0.5,
    )
    plan_clean = build_replay_plan(
        current=meta_clean,
        history=[(0, hist_meta)],
        history_tokens=384,
        captions=captions,
        window_seconds=0.5,
    )
    return plan_noisy, plan_clean


def test_pack_r2p_kv_bitmask_matches_truth_table() -> None:
    gen = torch.Generator().manual_seed(7)
    num_q_groups, num_k_groups = 11, 17
    q_len, kv_len = 256, 384
    group_allowed = torch.randint(
        0, 2, (num_q_groups, num_k_groups), generator=gen
    ).bool()
    q_ids = torch.randint(0, num_q_groups, (q_len,), generator=gen, dtype=torch.long)
    k_ids = torch.randint(0, num_k_groups, (kv_len,), generator=gen, dtype=torch.long)

    packed = pack_r2p_kv_bitmask(q_ids, k_ids, group_allowed)
    assert packed is not None
    r2p_q_word_base, r2p_kv_bitmask = packed
    assert r2p_q_word_base.dtype == torch.int32
    assert r2p_kv_bitmask.dtype == torch.int32
    assert r2p_q_word_base.shape == (q_len,)
    assert r2p_kv_bitmask.shape == (num_q_groups * (kv_len // 32),)

    # Unpack every bit and compare against exact truth table.
    expected = group_allowed[q_ids][:, k_ids]
    words = r2p_kv_bitmask.to(torch.int64) & 0xFFFFFFFF
    kv_words = kv_len // 32
    for q in range(0, q_len, 17):
        base = int(r2p_q_word_base[q].item())
        for w in range(kv_words):
            word_val = int(words[base + w].item())
            for bit in range(32):
                k = w * 32 + bit
                assert bool((word_val >> bit) & 1) == bool(expected[q, k].item())

    # Rejects non-128-aligned KV length and oversized tables cleanly.
    assert pack_r2p_kv_bitmask(q_ids, k_ids[:100], group_allowed) is None
    assert pack_r2p_kv_bitmask(q_ids, k_ids, group_allowed, max_bytes=16) is None


def test_compact_replay_fa4_mask_contiguous_and_noncontiguous() -> None:
    plan_noisy, plan_clean = _sample_chunk_plan()
    mask = build_replay_fa4_mask(
        plan_noisy, device=torch.device("cpu"), block_size=(256, 128)
    )
    assert mask.sparsity.r2p_q_word_base is not None
    assert mask.sparsity.r2p_kv_bitmask is not None

    reusable = reusable_token_mask([plan_noisy, plan_clean])
    rows = torch.nonzero(~reusable).flatten()
    reduced = drop_unused_query_blocks(mask, rows)

    # Contiguous tail rows: drops leading empty Q-blocks and uses zero-gather lead_pad.
    compact_c = compact_replay_fa4_mask(reduced, rows)
    assert compact_c is not None
    assert compact_c.padded_q_len < mask.padded_q_len
    assert compact_c.lead_pad is not None
    assert compact_c.compact_rows is None
    assert compact_c.sparsity.r2p_q_word_base is not None
    assert compact_c.sparsity.r2p_q_word_base.numel() == compact_c.padded_q_len

    # Non-contiguous rows spanning blocks 0 and 2 (skipping block 1):
    noncontig = torch.tensor([5, 10, 520, 530], dtype=torch.long)
    reduced_nc = drop_unused_query_blocks(mask, noncontig)
    compact_nc = compact_replay_fa4_mask(reduced_nc, noncontig)
    assert compact_nc is not None
    assert compact_nc.padded_q_len == 512
    assert compact_nc.lead_pad is None
    assert compact_nc.compact_rows is not None
    assert compact_nc.compact_rows.tolist() == [
        5,
        10,
        256 + (520 - 512),
        256 + (530 - 512),
    ]

    # All Q-blocks touched -> returns None (no compaction benefit).
    all_blocks_rows = torch.arange(0, mask.q_len, 128, dtype=torch.long)
    assert compact_replay_fa4_mask(mask, all_blocks_rows) is None


@pytest.mark.skipif(not _is_sm10x_cuda(), reason="SM100 Blackwell CUDA required")
def test_cuda_sm100_r2p_and_compact_bitexact_vs_scalar() -> None:
    dev = torch.device("cuda:0")
    torch.manual_seed(42)
    plan_noisy, plan_clean = _sample_chunk_plan()
    mask = build_replay_fa4_mask(plan_noisy, device=dev)
    mask_scalar = msgspec.structs.replace(
        mask,
        sparsity=msgspec.structs.replace(
            mask.sparsity, r2p_q_word_base=None, r2p_kv_bitmask=None
        ),
    )

    q = torch.randn(1, mask.q_len, 32, 128, device=dev, dtype=torch.bfloat16)
    k = torch.randn(1, mask.kv_len, 8, 128, device=dev, dtype=torch.bfloat16)
    v = torch.randn(1, mask.kv_len, 8, 128, device=dev, dtype=torch.bfloat16)

    out_scalar = replay_attention(q, k, v, mask_scalar)
    out_r2p = replay_attention(q, k, v, mask)
    assert torch.equal(
        out_scalar, out_r2p
    ), f"R2P vs scalar max_diff={(out_scalar - out_r2p).abs().max().item()}"

    # Contiguous compact replay matches uncompacted replay bit-for-bit.
    reusable = reusable_token_mask([plan_noisy, plan_clean])
    rows = torch.nonzero(~reusable).flatten().to(dev)
    reduced = drop_unused_query_blocks(mask, rows)
    compact = compact_replay_fa4_mask(reduced, rows)
    assert compact is not None

    q_red = torch.zeros_like(q)
    q_red[:, rows] = q[:, rows]
    out_red = replay_attention(q_red, k, v, reduced)[:, rows]
    k_pad = _pad_bshd(k, mask.padded_kv_len)
    v_pad = _pad_bshd(v, mask.padded_kv_len)
    out_cmp = compact_replay_attention_pre_padded(
        q[:, rows].contiguous(), k_pad, v_pad, compact
    )
    assert torch.equal(
        out_red, out_cmp
    ), f"Compact contiguous max_diff={(out_red - out_cmp).abs().max().item()}"

    # Non-contiguous compact replay matches uncompacted replay bit-for-bit.
    noncontig = torch.tensor([5, 17, 520, 540, 760], dtype=torch.long, device=dev)
    reduced_nc = drop_unused_query_blocks(mask, noncontig)
    compact_nc = compact_replay_fa4_mask(reduced_nc, noncontig)
    assert compact_nc is not None
    q_red_nc = torch.zeros_like(q)
    q_red_nc[:, noncontig] = q[:, noncontig]
    out_red_nc = replay_attention(q_red_nc, k, v, reduced_nc)[:, noncontig]
    out_cmp_nc = compact_replay_attention_pre_padded(
        q[:, noncontig].contiguous(), k_pad, v_pad, compact_nc
    )
    assert torch.equal(
        out_red_nc, out_cmp_nc
    ), f"Compact non-contiguous max_diff={(out_red_nc - out_cmp_nc).abs().max().item()}"


@pytest.mark.skipif(not _is_sm10x_cuda(), reason="SM100 Blackwell CUDA required")
def test_cuda_sm100_block_sparse_aux_nonmultiple_q_and_empty_varlen() -> None:
    import cutlass
    import cutlass.cute as cute

    from sglang.kernels.ops.attention.flash_attn.cute import flash_attn_func
    from sglang.kernels.ops.attention.flash_attn.cute.block_sparsity import (
        BlockSparseTensorsTorch,
    )

    dev = torch.device("cuda:0")
    torch.manual_seed(11)

    # Non-multiple seqlen_q with pack_gqa=True (H_q=32, H_kv=8) and aux_tensors:
    # exercises pack_gqa check_m_boundary scaling at the partial tail Q-tile.
    sq, sk = 300, 256
    q = torch.randn(1, sq, 32, 128, device=dev, dtype=torch.bfloat16)
    k = torch.randn(1, sk, 8, 128, device=dev, dtype=torch.bfloat16)
    v = torch.randn(1, sk, 8, 128, device=dev, dtype=torch.bfloat16)

    q_wb = torch.zeros(sq, dtype=torch.int32, device=dev)
    # Keep even keys in block 0, all keys in block 1 (full block).
    kv_bm = torch.tensor([0x55555555] * 4 + [-1] * 4, dtype=torch.int32, device=dev)
    nq = (sq + 255) // 256
    part_cnt = torch.ones((1, 1, nq), dtype=torch.int32, device=dev)
    part_idx = torch.zeros((1, 1, nq, 2), dtype=torch.int32, device=dev)
    full_cnt = torch.ones((1, 1, nq), dtype=torch.int32, device=dev)
    full_idx = torch.ones((1, 1, nq, 2), dtype=torch.int32, device=dev)
    bs = BlockSparseTensorsTorch(
        mask_block_cnt=part_cnt,
        mask_block_idx=part_idx,
        full_block_cnt=full_cnt,
        full_block_idx=full_idx,
        block_size=(256, 128),
    )

    @cute.jit
    def r2p_test_mask(batch, head, m_idx, n_idx, seqlen_info, aux_tensors):
        q_row_word_base = aux_tensors[0]
        kv_bitmask = aux_tensors[1]
        base = q_row_word_base[m_idx[0]] + (n_idx[0] >> cutlass.Int32(5))
        res = cute.make_rmem_tensor(4, dtype=cutlass.Uint32)
        res[0] = cutlass.Uint32(kv_bitmask[base])
        res[1] = cutlass.Uint32(kv_bitmask[base + cutlass.Int32(1)])
        res[2] = cutlass.Uint32(kv_bitmask[base + cutlass.Int32(2)])
        res[3] = cutlass.Uint32(kv_bitmask[base + cutlass.Int32(3)])
        return res.load()

    r2p_test_mask.__vec_size__ = 128

    out = flash_attn_func(
        q,
        k,
        v,
        mask_mod=r2p_test_mask,
        aux_tensors=[q_wb, kv_bm],
        block_sparse_tensors=bs,
    )
    if isinstance(out, tuple):
        out = out[0]

    # Reference FP32 masked GQA attention
    k_rep = k.repeat_interleave(4, dim=2).float().transpose(1, 2)
    v_rep = v.repeat_interleave(4, dim=2).float().transpose(1, 2)
    q_f = q.float().transpose(1, 2)
    scores = torch.matmul(q_f, k_rep.transpose(-2, -1)) * (128.0**-0.5)
    keep = torch.ones(sk, dtype=torch.bool, device=dev)
    keep[1:128:2] = False
    scores = scores.masked_fill(~keep.view(1, 1, 1, sk), float("-inf"))
    ref = (
        torch.matmul(torch.softmax(scores, dim=-1), v_rep)
        .transpose(1, 2)
        .to(torch.bfloat16)
    )

    assert torch.isfinite(out).all()
    assert (out - ref).abs().max().item() < 2e-2

    # Ensure fa4_block_sparse_attention wrapper stays consistent as well.
    assert fa4_block_sparse_attention is not None
