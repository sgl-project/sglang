"""CUDA parity tests for DFlash-2 calibrated Tree-16 kernels, masking, and compaction.

Guards: Triton vs reference parity for build_dflash_tree and select_dflash_chain_dp,
GPU tree_speculative_sampling_target_only losslessness, Triton extend_attention_fwd
and FlashInfer custom_mask exactness against single-path causal attention (including
sliding-window WindowRead.tree_mask), winning-path KV and aux-hidden compaction, and
CUDA graph capture/replay stability without stale mask bits.
"""

from __future__ import annotations

import math
import sys

import pytest
import torch

from sglang.kernels.ops.attention.extend_attention import extend_attention_fwd
from sglang.kernels.ops.speculative.dflash_tree import (
    build_dflash_tree,
    select_dflash_chain_dp,
    write_tree_full_mask,
)
from sglang.kernels.ops.speculative.eagle import fill_accept_out_cache_loc_func
from sglang.kernels.ops.speculative.sampling import (
    tree_speculative_sampling_target_only,
)
from sglang.kernels.ops.speculative.spec_tree import TreeMaskMode
from sglang.srt.mem_cache.kv.alloc.id_space import WindowRead
from sglang.srt.speculative.dflash_tree import (
    bellman_from_scores_ref,
    build_tree_from_scores_ref,
    emit_tree_verify_metadata_ref,
    verify_tree_sampled_target_only_torch,
)
from sglang.srt.speculative.eagle_worker_common import _compact_accept_to_front
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="1-gpu-small")

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def _random_inputs(bs, width, top_k, vocab, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    r_dim = width - 1
    cand_ids = torch.randint(
        0, vocab, (bs, r_dim, top_k), generator=g, device="cuda", dtype=torch.int64
    )
    scores = torch.randn(
        (bs, r_dim, top_k, top_k), generator=g, device="cuda", dtype=torch.float32
    )
    anchor_ids = torch.randint(
        0, vocab, (bs,), generator=g, device="cuda", dtype=torch.int64
    )
    prefix_lens = torch.randint(
        1, 40, (bs,), generator=g, device="cuda", dtype=torch.int64
    )
    return cand_ids, scores, anchor_ids, prefix_lens


@pytest.mark.parametrize("bs", [1, 4, 8])
@pytest.mark.parametrize("width", [4, 8, 16])
@pytest.mark.parametrize("top_k", [4, 16, 32])
@pytest.mark.parametrize(
    "mask_mode",
    [
        TreeMaskMode.QLEN_ONLY,
        TreeMaskMode.FULL_MASK,
        TreeMaskMode.QLEN_ONLY_BITPACKING,
    ],
)
def test_build_dflash_tree_triton_matches_reference(bs, width, top_k, mask_mode):
    vocab = 512
    cand_ids, scores, anchor_ids, prefix_lens = _random_inputs(
        bs, width, top_k, vocab, seed=100 * bs + 10 * width + top_k
    )
    got = build_dflash_tree(
        cand_ids=cand_ids,
        scores=scores,
        anchor_ids=anchor_ids,
        prefix_lens=prefix_lens,
        vocab_size=vocab,
        tau=1.5,
        gamma=0.95,
        tau_ramp=0.05,
        mask_mode=mask_mode,
    )
    c_list = cand_ids.cpu().tolist()
    s_list = scores.cpu().tolist()
    anc_list = anchor_ids.cpu().tolist()
    pref_list = prefix_lens.cpu().tolist()
    dummy_cs = [[0.0] * top_k for _ in range(width - 1)]
    plans = [
        build_tree_from_scores_ref(
            cand_ids=c_list[b],
            cand_scores=dummy_cs,
            scores=s_list[b],
            anchor_id=anc_list[b],
            vocab_size=vocab,
            tau=1.5,
            gamma=0.95,
            tau_ramp=0.05,
            max_w=width,
        )
        for b in range(bs)
    ]
    ref = emit_tree_verify_metadata_ref(
        plans=plans,
        prefix_lens=pref_list,
        mask_mode=mask_mode,
        width=width,
        device="cpu",
    )
    for key in (
        "draft_tokens",
        "positions",
        "retrieve_index",
        "retrieve_next_token",
        "retrieve_next_sibling",
        "custom_mask",
    ):
        assert torch.equal(got[key].cpu(), ref[key]), f"mismatch on {key}"


def test_build_dflash_tree_edge_cases_nans_ties_logz_cnt():
    bs, width, top_k, vocab = 2, 16, 16, 128
    cand_ids, scores, anchor_ids, prefix_lens = _random_inputs(
        bs, width, top_k, vocab, seed=77
    )
    # Row 0 all tied for deterministic tie-break check.
    scores[0, 0, :, :] = 0.0
    cand_ids[0, 0] = torch.arange(top_k, device="cuda") * 3
    cand_ids[0, 0, 0], cand_ids[0, 0, 5] = (
        cand_ids[0, 0, 5].clone(),
        cand_ids[0, 0, 0].clone(),
    )
    # Inject NaNs, infs, OOB IDs, and partial cand_cnt on batch item 1.
    scores[1, 1, :, 2] = float("nan")
    scores[1, 2, :, 3] = float("inf")
    cand_ids[1, 0, 4] = vocab + 5
    cand_cnt = torch.full((bs, width - 1), top_k, dtype=torch.int32, device="cuda")
    cand_cnt[1, 0] = 6
    cand_cnt[1, 2] = 0
    row_alpha = torch.full((bs, width - 1), 0.75, dtype=torch.float32, device="cuda")
    row_alpha[1, 0] = 0.36
    cand_scores = torch.zeros(
        (bs, width - 1, top_k), dtype=torch.float32, device="cuda"
    )
    cand_scores[1, 0, 1] = float("nan")

    got = build_dflash_tree(
        cand_ids=cand_ids,
        scores=scores,
        anchor_ids=anchor_ids,
        prefix_lens=prefix_lens,
        vocab_size=vocab,
        tau=1.5,
        logz_power=0.5,
        row_alpha=row_alpha,
        cand_cnt=cand_cnt,
        cand_scores=cand_scores,
        mask_mode=TreeMaskMode.QLEN_ONLY,
    )
    c_list = cand_ids.cpu().tolist()
    s_list = scores.cpu().tolist()
    cs_list = cand_scores.cpu().tolist()
    al_list = row_alpha.cpu().tolist()
    cn_list = cand_cnt.cpu().tolist()
    anc_list = anchor_ids.cpu().tolist()
    pref_list = prefix_lens.cpu().tolist()
    plans = [
        build_tree_from_scores_ref(
            cand_ids=c_list[b],
            cand_scores=cs_list[b],
            scores=s_list[b],
            anchor_id=anc_list[b],
            vocab_size=vocab,
            tau=1.5,
            logz_power=0.5,
            row_alpha=al_list[b],
            cand_cnt=cn_list[b],
            max_w=width,
        )
        for b in range(bs)
    ]
    ref = emit_tree_verify_metadata_ref(
        plans=plans,
        prefix_lens=pref_list,
        mask_mode=TreeMaskMode.QLEN_ONLY,
        width=width,
        device="cpu",
    )
    for key in (
        "draft_tokens",
        "positions",
        "retrieve_index",
        "retrieve_next_token",
        "retrieve_next_sibling",
        "custom_mask",
    ):
        assert torch.equal(got[key].cpu(), ref[key]), f"edge mismatch on {key}"


@pytest.mark.parametrize("viterbi_log", [False, True])
def test_select_dflash_chain_dp_triton_matches_reference(viterbi_log):
    bs, width, top_k, vocab = 4, 16, 16, 256
    cand_ids, scores, anchor_ids, _ = _random_inputs(
        bs, width, top_k, vocab, seed=901 if viterbi_log else 902
    )
    got = select_dflash_chain_dp(
        cand_ids=cand_ids,
        scores=scores,
        anchor_ids=anchor_ids,
        vocab_size=vocab,
        tau=1.5,
        viterbi_log=viterbi_log,
    )
    dummy_cs = [[0.0] * top_k for _ in range(width - 1)]
    c_list = cand_ids.cpu().tolist()
    s_list = scores.cpu().tolist()
    anc_list = anchor_ids.cpu().tolist()
    expected = []
    for b in range(bs):
        ids, _ = bellman_from_scores_ref(
            cand_ids=c_list[b],
            cand_scores=dummy_cs,
            scores=s_list[b],
            anchor_id=anc_list[b],
            vocab_size=vocab,
            tau=1.5,
            viterbi_log=viterbi_log,
        )
        expected.append(ids[1:])
    assert torch.equal(got.cpu(), torch.tensor(expected, dtype=torch.int64))


def test_gpu_tree_sampling_matches_torch_ref_and_is_lossless():
    bs, width, vocab = 4, 16, 64
    cand_ids, scores, anchor_ids, prefix_lens = _random_inputs(
        bs, width, 16, vocab, seed=555
    )
    meta = build_dflash_tree(
        cand_ids=cand_ids,
        scores=scores,
        anchor_ids=anchor_ids,
        prefix_lens=prefix_lens,
        vocab_size=vocab,
        mask_mode=TreeMaskMode.QLEN_ONLY,
    )
    g = torch.Generator(device="cuda").manual_seed(2026)
    logits = torch.randn((bs, width, vocab), generator=g, device="cuda")
    target_probs = torch.softmax(logits, dim=-1)
    coins = torch.rand((bs, width), generator=g, device="cuda")
    coins_final = torch.rand((bs,), generator=g, device="cuda")

    p_gpu = torch.zeros((bs * width,), dtype=torch.int32, device="cuda")
    ai_gpu = torch.full((bs, width), -1, dtype=torch.int32, device="cuda")
    an_gpu = torch.zeros((bs,), dtype=torch.int32, device="cuda")
    tree_speculative_sampling_target_only(
        predicts=p_gpu,
        accept_index=ai_gpu,
        accept_token_num=an_gpu,
        candidates=meta["draft_tokens"],
        retrive_index=meta["retrieve_index"],
        retrive_next_token=meta["retrieve_next_token"],
        retrive_next_sibling=meta["retrieve_next_sibling"],
        uniform_samples=coins,
        uniform_samples_for_final_sampling=coins_final,
        target_probs=target_probs,
        draft_probs=torch.zeros_like(target_probs),
        threshold_single=1.0,
        threshold_acc=1.0,
        deterministic=True,
    )

    p_ref = torch.zeros_like(p_gpu)
    ai_ref = torch.full_like(ai_gpu, -1)
    an_ref = torch.zeros_like(an_gpu)
    verify_tree_sampled_target_only_torch(
        predicts=p_ref,
        accept_index=ai_ref,
        accept_token_num=an_ref,
        candidates=meta["draft_tokens"],
        retrieve_index=meta["retrieve_index"],
        retrieve_next_token=meta["retrieve_next_token"],
        retrieve_next_sibling=meta["retrieve_next_sibling"],
        uniform_samples=coins,
        uniform_samples_for_final_sampling=coins_final,
        target_probs=target_probs,
    )
    assert torch.equal(an_gpu, an_ref)
    assert torch.equal(ai_gpu, ai_ref)
    for b in range(bs):
        n = int(an_gpu[b].item()) + 1
        idxs = ai_gpu[b, :n].long()
        assert torch.equal(p_gpu[idxs], p_ref[idxs])


def _single_path_causal_ref(q, k_pref, v_pref, k_ext, v_ext, parent_list, scale):
    n_q, n_h, d = q.shape
    n_kv = k_pref.shape[1]
    rep = n_h // n_kv
    kp = k_pref.repeat_interleave(rep, dim=1).float()
    vp = v_pref.repeat_interleave(rep, dim=1).float()
    ke = k_ext.repeat_interleave(rep, dim=1).float()
    ve = v_ext.repeat_interleave(rep, dim=1).float()
    out = torch.empty((n_q, n_h, d), dtype=torch.float32, device=q.device)
    for node in range(n_q):
        anc = []
        cur = node
        while cur >= 0:
            anc.append(cur)
            cur = parent_list[cur]
        anc.reverse()
        k_cat = torch.cat([kp, ke[anc]], dim=0)
        v_cat = torch.cat([vp, ve[anc]], dim=0)
        scores = torch.einsum("hd,shd->hs", q[node].float(), k_cat) * scale
        attn = torch.softmax(scores, dim=-1)
        out[node] = torch.einsum("hs,shd->hd", attn, v_cat)
    return out


def test_triton_extend_attention_tree_mask_matches_single_path():
    torch.manual_seed(11)
    bs, width = 2, 16
    pref_lens = [19, 31]
    n_q_heads, n_kv_heads, head_dim = 8, 2, 64
    scale = 1.0 / math.sqrt(head_dim)
    cand_ids, scores, anchor_ids, _ = _random_inputs(bs, width, 16, 100, seed=17)
    pref_t = torch.tensor(pref_lens, dtype=torch.int64, device="cuda")

    meta = build_dflash_tree(
        cand_ids=cand_ids,
        scores=scores,
        anchor_ids=anchor_ids,
        prefix_lens=pref_t,
        vocab_size=100,
        mask_mode=TreeMaskMode.FULL_MASK,
    )
    c_list = cand_ids.cpu().tolist()
    s_list = scores.cpu().tolist()
    anc_list = anchor_ids.cpu().tolist()
    dummy_cs = [[0.0] * 16 for _ in range(width - 1)]
    plans = [
        build_tree_from_scores_ref(
            cand_ids=c_list[b],
            cand_scores=dummy_cs,
            scores=s_list[b],
            anchor_id=anc_list[b],
            vocab_size=100,
            max_w=width,
        )
        for b in range(bs)
    ]

    total_pref = sum(pref_lens)
    total_q = bs * width
    k_buf = torch.randn(
        (total_pref + total_q, n_kv_heads, head_dim),
        device="cuda",
        dtype=torch.bfloat16,
    )
    v_buf = torch.randn_like(k_buf)
    q = torch.randn((total_q, n_q_heads, head_dim), device="cuda", dtype=torch.bfloat16)
    k_ext = k_buf[total_pref:].contiguous()
    v_ext = v_buf[total_pref:].contiguous()
    o = torch.empty_like(q)

    qo_indptr = torch.tensor([0, width, 2 * width], dtype=torch.int32, device="cuda")
    kv_indptr = torch.tensor(
        [0, pref_lens[0], total_pref],
        dtype=torch.int32,
        device="cuda",
    )
    kv_indices = torch.arange(0, total_pref, dtype=torch.int64, device="cuda")
    mask_lens = torch.tensor(
        [width * (pref_lens[0] + width), width * (pref_lens[1] + width)],
        dtype=torch.int64,
        device="cuda",
    )
    mask_indptr = torch.zeros((bs + 1,), dtype=torch.int64, device="cuda")
    mask_indptr[1:] = torch.cumsum(mask_lens, dim=0)
    custom_mask_u8 = meta["custom_mask"].to(torch.uint8)

    extend_attention_fwd(
        q,
        k_ext,
        v_ext,
        o,
        k_buf,
        v_buf,
        qo_indptr,
        kv_indptr,
        kv_indices,
        custom_mask_u8,
        False,
        mask_indptr,
        width,
        k_scale=1.0,
        v_scale=1.0,
        sm_scale=scale,
        skip_prefix_custom_mask=False,
    )

    p_off = 0
    for b, pl in enumerate(pref_lens):
        ref = _single_path_causal_ref(
            q[b * width : (b + 1) * width],
            k_buf[p_off : p_off + pl],
            v_buf[p_off : p_off + pl],
            k_ext[b * width : (b + 1) * width],
            v_ext[b * width : (b + 1) * width],
            plans[b].parent,
            scale,
        )
        torch.testing.assert_close(
            o[b * width : (b + 1) * width].float(), ref, atol=2e-2, rtol=2e-2
        )
        p_off += pl


def test_flashinfer_tree_mask_and_swa_depth_exactness():
    import flashinfer

    torch.manual_seed(29)
    bs, width = 2, 16
    pref_lens = [15, 25]
    n_q_heads, n_kv_heads, head_dim = 8, 2, 64
    scale = 1.0 / math.sqrt(head_dim)
    cand_ids, scores, anchor_ids, _ = _random_inputs(bs, width, 16, 100, seed=33)
    pref_t = torch.tensor(pref_lens, dtype=torch.int64, device="cuda")
    meta = build_dflash_tree(
        cand_ids=cand_ids,
        scores=scores,
        anchor_ids=anchor_ids,
        prefix_lens=pref_t,
        vocab_size=100,
        mask_mode=TreeMaskMode.FULL_MASK,
    )
    c_list = cand_ids.cpu().tolist()
    s_list = scores.cpu().tolist()
    anc_list = anchor_ids.cpu().tolist()
    dummy_cs = [[0.0] * 16 for _ in range(width - 1)]
    plans = [
        build_tree_from_scores_ref(
            cand_ids=c_list[b],
            cand_scores=dummy_cs,
            scores=s_list[b],
            anchor_id=anc_list[b],
            vocab_size=100,
            max_w=width,
        )
        for b in range(bs)
    ]

    total_pref = sum(pref_lens)
    total_q = bs * width
    k_buf = torch.randn(
        (total_pref + total_q, n_kv_heads, head_dim),
        device="cuda",
        dtype=torch.bfloat16,
    )
    v_buf = torch.randn_like(k_buf)
    q = torch.randn((total_q, n_q_heads, head_dim), device="cuda", dtype=torch.bfloat16)
    qo_indptr = torch.tensor([0, width, 2 * width], dtype=torch.int32, device="cuda")
    kv_indptr = torch.tensor(
        [0, pref_lens[0] + width, total_pref + 2 * width],
        dtype=torch.int32,
        device="cuda",
    )
    kv_indices = torch.cat(
        [
            torch.arange(0, pref_lens[0], device="cuda"),
            torch.arange(total_pref, total_pref + width, device="cuda"),
            torch.arange(pref_lens[0], total_pref, device="cuda"),
            torch.arange(total_pref + width, total_pref + 2 * width, device="cuda"),
        ]
    ).to(torch.int32)
    last_page = torch.ones((bs,), dtype=torch.int32, device="cuda")

    ws = torch.empty(16 * 1024 * 1024, dtype=torch.uint8, device="cuda")
    wrapper = flashinfer.BatchPrefillWithPagedKVCacheWrapper(ws, "NHD", backend="fa2")
    wrapper.plan(
        qo_indptr,
        kv_indptr,
        kv_indices,
        last_page,
        n_q_heads,
        n_kv_heads,
        head_dim,
        1,
        q_data_type=torch.bfloat16,
        kv_data_type=torch.bfloat16,
        custom_mask=meta["custom_mask"],
    )
    o = wrapper.run(q, (k_buf, v_buf))
    p_off = 0
    for b, pl in enumerate(pref_lens):
        ref = _single_path_causal_ref(
            q[b * width : (b + 1) * width],
            k_buf[p_off : p_off + pl],
            v_buf[p_off : p_off + pl],
            k_buf[total_pref + b * width : total_pref + (b + 1) * width],
            v_buf[total_pref + b * width : total_pref + (b + 1) * width],
            plans[b].parent,
            scale,
        )
        torch.testing.assert_close(
            o[b * width : (b + 1) * width].float(), ref, atol=2e-2, rtol=2e-2
        )
        p_off += pl

    # Verify logical-depth windowing via WindowRead.tree_mask.
    win = WindowRead(
        window=4,
        window_left=-1,
        start=torch.tensor(
            [max(0, pl - 4) for pl in pref_lens], dtype=torch.int32, device="cuda"
        ),
        lens=torch.tensor(
            [min(4, pl) for pl in pref_lens], dtype=torch.int32, device="cuda"
        ),
    )
    read_sum = int(win.lens.sum().item())
    wmask = win.tree_mask(meta["custom_mask"], width=width, read_lens_sum=read_sum)
    assert wmask.numel() == read_sum * width + bs * width * width


def test_gpu_winning_path_compaction_and_graph_replay():
    bs, width, h = 4, 16, 32
    cand_ids, scores, anchor_ids, prefix_lens = _random_inputs(
        bs, width, 16, 100, seed=404
    )
    buf_mask = torch.zeros(
        (bs * width * (128 + width),), dtype=torch.bool, device="cuda"
    )
    prob_buf = torch.empty((bs, width - 1, 16, 16), dtype=torch.float32, device="cuda")
    valid_buf = torch.empty((bs, width - 1, 16), dtype=torch.int8, device="cuda")
    dt_buf = torch.empty((bs, width), dtype=torch.int64, device="cuda")
    pos_buf = torch.empty((bs * width,), dtype=torch.int64, device="cuda")
    ri_buf = torch.empty((bs, width), dtype=torch.int64, device="cuda")
    rnt_buf = torch.empty((bs, width), dtype=torch.int64, device="cuda")
    rns_buf = torch.empty((bs, width), dtype=torch.int64, device="cuda")
    am_buf = torch.empty((bs, width), dtype=torch.int32, device="cuda")
    mi_buf = torch.zeros((bs + 1,), dtype=torch.int64, device="cuda")

    # Warmup then capture CUDA graph for tree builder + FULL_MASK writer.
    def _run():
        build_dflash_tree(
            cand_ids=cand_ids,
            scores=scores,
            anchor_ids=anchor_ids,
            prefix_lens=prefix_lens,
            vocab_size=100,
            mask_mode=TreeMaskMode.FULL_MASK,
            full_mask_buf=buf_mask,
            prob_buf=prob_buf,
            valid_buf=valid_buf,
            draft_tokens_out=dt_buf,
            positions_out=pos_buf,
            retrieve_index_out=ri_buf,
            retrieve_next_token_out=rnt_buf,
            retrieve_next_sibling_out=rns_buf,
            attn_mask_out=am_buf,
            mask_indptr_out=mi_buf,
        )

    _run()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _run()

    # Replay with completely different scores and prefix lengths to check zero stale bits.
    for seed in (1001, 1002):
        c2, s2, a2, p2 = _random_inputs(bs, width, 16, 100, seed=seed)
        cand_ids.copy_(c2)
        scores.copy_(s2)
        anchor_ids.copy_(a2)
        prefix_lens.copy_(p2)
        buf_mask.fill_(True)
        graph.replay()
        torch.cuda.synchronize()
        ref = build_dflash_tree(
            cand_ids=c2,
            scores=s2,
            anchor_ids=a2,
            prefix_lens=p2,
            vocab_size=100,
            mask_mode=TreeMaskMode.FULL_MASK,
        )
        n = ref["custom_mask"].numel()
        assert torch.equal(dt_buf, ref["draft_tokens"])
        assert torch.equal(pos_buf, ref["positions"])
        assert torch.equal(rnt_buf, ref["retrieve_next_token"])
        assert torch.equal(rns_buf, ref["retrieve_next_sibling"])
        assert torch.equal(buf_mask[:n], ref["custom_mask"])

    # Verify winning-path KV slot gather and aux-hidden compaction.
    accept_index = torch.tensor(
        [
            [0, 2, 5, 9] + [-1] * 12,
            [16, 19, -1] + [-1] * 13,
            [32, 33, 36, 40, 45] + [-1] * 11,
            [48] + [-1] * 15,
        ],
        dtype=torch.int32,
        device="cuda",
    )
    hidden = torch.arange(bs * width * h, dtype=torch.float32, device="cuda").view(
        bs * width, h
    )
    compacted = _compact_accept_to_front(
        hidden, accept_index, bs, num_draft_tokens=width
    ).view(bs, width, h)
    out_cache_loc = torch.arange(
        1000, 1000 + bs * width, dtype=torch.int64, device="cuda"
    )
    accept_locs = torch.zeros((bs * width,), dtype=torch.int64, device="cuda")
    fill_accept_out_cache_loc_func(accept_index, out_cache_loc, accept_locs, bs * width)
    cursor = 0
    for b in range(bs):
        valid = [int(x) for x in accept_index[b].tolist() if x >= 0]
        for j, src in enumerate(valid):
            assert torch.equal(compacted[b, j], hidden[src])
            assert int(accept_locs[cursor].item()) == int(out_cache_loc[src].item())
            cursor += 1


def test_build_dflash_tree_noncontiguous_anchor_and_prefix_bs_gt_1():
    bs, width, top_k, vocab_size = 4, 16, 16, 100
    cand_ids, scores, _, _ = _random_inputs(bs, width, top_k, vocab_size, seed=777)

    block_ids = torch.full((bs, width), 99, dtype=torch.int64, device="cuda")
    anchors = torch.tensor([11, 22, 33, 44], dtype=torch.int64, device="cuda")
    block_ids[:, 0] = anchors
    anchor_slice = block_ids[:, 0]
    assert not anchor_slice.is_contiguous()

    prefix_table = torch.full((bs, 4), 777, dtype=torch.int64, device="cuda")
    prefixes = torch.tensor([17, 65, 130, 5], dtype=torch.int64, device="cuda")
    prefix_table[:, 0] = prefixes
    prefix_slice = prefix_table[:, 0]
    assert not prefix_slice.is_contiguous()

    keys = (
        "draft_tokens",
        "positions",
        "retrieve_index",
        "retrieve_next_token",
        "retrieve_next_sibling",
        "attn_mask",
        "custom_mask",
    )
    full_got = None
    for mode in (
        TreeMaskMode.FULL_MASK,
        TreeMaskMode.QLEN_ONLY,
        TreeMaskMode.QLEN_ONLY_BITPACKING,
    ):
        got = build_dflash_tree(
            cand_ids=cand_ids,
            scores=scores,
            anchor_ids=anchor_slice,
            prefix_lens=prefix_slice,
            vocab_size=vocab_size,
            mask_mode=mode,
        )
        expected = build_dflash_tree(
            cand_ids=cand_ids,
            scores=scores,
            anchor_ids=anchor_slice.contiguous(),
            prefix_lens=prefix_slice.contiguous(),
            vocab_size=vocab_size,
            mask_mode=mode,
        )
        ref_cpu = build_dflash_tree(
            cand_ids=cand_ids.cpu(),
            scores=scores.cpu(),
            anchor_ids=anchor_slice.cpu(),
            prefix_lens=prefix_slice.cpu(),
            vocab_size=vocab_size,
            mask_mode=mode,
        )
        assert torch.equal(got["draft_tokens"][:, 0], anchors)
        for key in keys:
            assert torch.equal(got[key], expected[key]), (
                f"{mode} mismatch vs contig: {key}"
            )
            if key in ref_cpu:
                assert torch.equal(got[key].cpu(), ref_cpu[key]), (
                    f"{mode} mismatch vs cpu: {key}"
                )
        if mode == TreeMaskMode.FULL_MASK:
            full_got = got

    assert full_got is not None
    total = int((prefix_slice.to(torch.int64) + width).sum().item()) * width
    out_nc = torch.empty((total,), dtype=torch.bool, device="cuda")
    out_c = torch.empty((total,), dtype=torch.bool, device="cuda")
    indptr_nc = write_tree_full_mask(
        attn_mask=full_got["attn_mask"],
        prefix_lens=prefix_slice,
        out_mask=out_nc,
        width=width,
    )
    indptr_c = write_tree_full_mask(
        attn_mask=full_got["attn_mask"],
        prefix_lens=prefix_slice.contiguous(),
        out_mask=out_c,
        width=width,
    )
    assert torch.equal(indptr_nc, indptr_c)
    assert torch.equal(out_nc, out_c)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
