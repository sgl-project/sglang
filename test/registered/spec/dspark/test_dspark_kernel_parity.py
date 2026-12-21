"""Seeded triton-vs-torch parity sweep for the DSpark kernels.

Guards against toolchain drift (triton/torch upgrades) silently diverging
the triton implementations from their torch references. Every method calls
the production kernel pair directly via `Cls.torch(...)` / `Cls.triton(...)`
(no env-var dispatch) on a small set of adversarial inputs and compares
exactly, or with the tolerance the kernel is specified to meet.
"""

import types
import unittest

import torch

from sglang.kernels.ops.attention.dsv4 import attn_metadata_kernels
from sglang.kernels.ops.quantization.mxfp8_input import Mxfp8SwizzledInput
from sglang.kernels.ops.speculative import ragged_verify_kernels
from sglang.kernels.ops.speculative.dspark import (
    dspark_accept,
    dspark_attn_metadata,
    dspark_draft_model,
    dspark_schedule,
    dspark_verify_window,
)
from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_context, reset_context
from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo, SamplingFacts
from sglang.srt.speculative.dspark_components.dspark_planner import (
    DSparkScheduleConfig,
)
from sglang.srt.speculative.ragged_verify import RaggedVerifyLayout
from sglang.srt.utils import get_device
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=14, stage="base-b", runner_config="1-gpu-small")
# backend-specific: HIP top-p uses the dense verify probability builder.
register_amd_ci(est_time=20, stage="base-b", runner_config="1-gpu-small-amd")

DEVICE = get_device()
VOCAB = 129280


def _ri(lo, hi, shape, dtype=torch.int64, g=None):
    return torch.randint(lo, hi, shape, device=DEVICE, dtype=dtype, generator=g)


def _layout(verify_lens, graph_num_tokens):
    return RaggedVerifyLayout.from_verify_lens_device(
        verify_lens=verify_lens, graph_num_tokens=graph_num_tokens
    )


class _Bf16Linear(torch.nn.Module):
    quant_method = None

    def __init__(self, weight):
        super().__init__()
        self.weight = weight

    def forward(self, x):
        return torch.nn.functional.linear(x, self.weight), None


def _case_accept_greedy(tc):
    torch.manual_seed(0)
    bs, t = 8, 6
    candidates = _ri(0, 200, (bs, t))
    target_logits = torch.randn(bs * t, 200, device=DEVICE)
    for cutoff in (None, _ri(1, t + 1, (bs,), torch.int32)):
        got, _ = tc._parity(
            dspark_accept.AcceptGreedy,
            candidates=candidates,
            target_logits=target_logits,
            verify_num_draft_tokens=t,
            cutoff_verify_lens=cutoff,
        )
        # A caller holding the argmax ids passes them instead of the logits.
        from_ids, _ = tc._parity(
            dspark_accept.AcceptGreedy,
            candidates=candidates,
            target_logits=None,
            target_predict=target_logits.argmax(dim=-1),
            verify_num_draft_tokens=t,
            cutoff_verify_lens=cutoff,
        )
        tc._eq(from_ids, got)
    # gather_row_bonus: bonus token at a per-row column index.
    table, idx = _ri(0, VOCAB, (64, t)), _ri(0, t, (64,), torch.int32)
    ref = table[torch.arange(64, device=DEVICE), idx.long()]
    tc._eq(dspark_accept.gather_row_bonus_triton(table=table, idx=idx), ref)


def _case_accept_sampling(tc):
    torch.manual_seed(1)
    bs, t = 64, 6
    accept_index = _ri(0, bs * t, (bs, t))
    predicts = _ri(0, VOCAB, (bs * t,))
    correct_len = _ri(0, t, (bs,), torch.int32)
    rows = torch.arange(bs, device=DEVICE)
    ref = predicts[accept_index[rows, correct_len.long()].long()]
    got = dspark_accept.gather_two_level_bonus_triton(
        accept_index=accept_index, predicts=predicts, correct_len=correct_len
    )
    tc._eq(got, ref)
    # The chain-verify buffers are int32. One row, then every column with a
    # second program's masked tail.
    for bs in (1, 257):
        kw = dict(
            accept_index=_ri(0, bs * t, (bs, t), torch.int32),
            predicts=_ri(0, VOCAB, (bs * t,), torch.int32),
            correct_len=(torch.arange(bs, device=DEVICE) % t).to(torch.int32),
        )
        tc._eq(
            dspark_accept.gather_two_level_bonus_triton(**kw),
            dspark_accept._gather_two_level_bonus_torch(**kw),
        )


def _case_accept_sampling_row_split(tc):
    # Each rank runs _accept_sampling_rows on its slice with the full batch's coins;
    # the slices must reassemble the full-batch result bitwise.
    reset_context()
    tc.addCleanup(reset_context)
    g = torch.Generator(device=DEVICE).manual_seed(21)
    bs, t = 13, 6
    gamma = t - 1
    logits = torch.randn(bs * t, VOCAB, device=DEVICE, generator=g) * 2.0
    candidates = _ri(0, VOCAB, (bs, t), g=g)
    # Peak each verify row on the next draft so most drafts are accepted.
    hit = torch.rand(bs, gamma, device=DEVICE, generator=g) < 0.8
    for i in range(gamma):
        rows = hit[:, i].nonzero().flatten()
        logits.view(bs, t, VOCAB)[rows, i, candidates[rows, i + 1]] += 16.0
    draft_ids = torch.cat(
        [candidates[:, 1:, None], _ri(0, VOCAB, (bs, gamma, 3), g=g)], dim=-1
    )
    draft_probs = torch.zeros(bs, gamma, VOCAB, device=DEVICE)
    draft_probs.scatter_(
        -1, draft_ids, torch.rand(bs, gamma, 4, device=DEVICE, generator=g).softmax(-1)
    )
    rows = dict(
        vocab_size=VOCAB,
        temperatures=torch.rand(bs, 1, device=DEVICE, generator=g) + 0.5,
        top_ps=torch.full((bs,), 0.9, device=DEVICE),
        top_ks=torch.zeros(bs, dtype=torch.int32, device=DEVICE),
        sampling_seeds=None,
    )
    sampling_infos = (
        SamplingBatchInfo(**rows, min_ps=None, facts=SamplingFacts(need_top_p=True)),
        # Top-p with min-p: each slice must carry its rows' min_ps.
        SamplingBatchInfo(
            **rows,
            min_ps=torch.rand(bs, device=DEVICE, generator=g) * 0.2,
            facts=SamplingFacts(need_top_p=True, need_min_p=True),
        ),
    )
    draft_input = types.SimpleNamespace(max_top_k=None, uniform_top_k_value=None)
    cutoff = _ri(1, t + 1, (bs,), torch.int32, g=g)
    # tp_size > 1 selects the deterministic top-p renorm, as on the split ranks.
    with get_context().override_server_args(tp_size=2):
        for sampling_info in sampling_infos:
            for block_verification in (False, True):
                for cutoff_verify_lens in (None, cutoff):
                    kw = dict(
                        candidates=candidates,
                        target_logits=logits,
                        draft_probs=draft_probs,
                        sampling_info=sampling_info,
                        draft_input=draft_input,
                        gamma=gamma,
                        verify_num_draft_tokens=t,
                        cutoff_verify_lens=cutoff_verify_lens,
                        block_verification=block_verification,
                    )
                    torch.manual_seed(5)
                    ref = tuple(x.clone() for x in dspark_accept.accept_sampling(**kw))
                    ref_next = torch.rand(1, device=DEVICE)
                    # The Triton entry point differs in the bonus gather alone.
                    torch.manual_seed(5)
                    tc._eq(dspark_accept.accept_sampling_triton(**kw), ref)
                    # A one-rank group runs the split's own coin draws and packing.
                    one_rank = types.SimpleNamespace(
                        world_size=1,
                        rank_in_group=0,
                        broadcast=lambda x, src: x,
                        all_gather_into_tensor=lambda out, x: out.copy_(x),
                    )
                    torch.manual_seed(5)
                    split = dspark_accept._accept_sampling_split(group=one_rank, **kw)
                    split_next = torch.rand(1, device=DEVICE)
                    tc._eq(split, ref)
                    tc.assertTrue(torch.equal(split_next, ref_next))
                    torch.manual_seed(5)
                    uniform_samples = torch.rand((bs, gamma), device=DEVICE)
                    uniform_samples_final = torch.rand((bs,), device=DEVICE)
                    for world in (3, 8):
                        chunk = (bs + world - 1) // world
                        parts = []
                        for rank in range(world):
                            start = min(rank * chunk, bs)
                            end = min(start + chunk, bs)
                            if end > start:
                                parts.append(
                                    [
                                        x.clone()
                                        for x in dspark_accept._accept_sampling_rows(
                                            start=start,
                                            end=end,
                                            uniform_samples=uniform_samples,
                                            uniform_samples_final=uniform_samples_final,
                                            **kw,
                                        )
                                    ]
                                )
                        tc._eq(
                            tuple(torch.cat([p[k] for p in parts]) for k in range(3)),
                            ref,
                        )


def _case_accept_sampling_split_gate(tc):
    dense = SamplingBatchInfo(vocab_size=VOCAB, facts=SamplingFacts(need_top_p=True))
    group = types.SimpleNamespace(world_size=4)
    gate = dspark_accept._split_eligible
    # Far above any threshold, so only the group and sampling checks can refuse.
    many = 10**12
    filtered = SamplingBatchInfo(
        vocab_size=VOCAB,
        facts=dense.facts,
        request_filtered_rows=torch.tensor([1], device=DEVICE),
    )
    tc.assertFalse(gate(group=group, sampling_info=filtered, num_logits=many))
    seeded = SamplingBatchInfo(
        vocab_size=VOCAB, facts=SamplingFacts(need_top_p=True, seeded=True)
    )
    tc.assertFalse(gate(group=group, sampling_info=seeded, num_logits=many))
    tc.assertFalse(gate(group=None, sampling_info=dense, num_logits=many))
    tc.assertFalse(
        gate(
            group=types.SimpleNamespace(world_size=1),
            sampling_info=dense,
            num_logits=many,
        )
    )
    with envs.SGLANG_OPT_DSPARK_SPLIT_ACCEPT_MIN_LOGITS.override(0):
        tc.assertFalse(gate(group=group, sampling_info=dense, num_logits=0))
    with envs.SGLANG_OPT_DSPARK_SPLIT_ACCEPT_MIN_LOGITS.override(1000):
        # The threshold counts the batch's logits, whatever the group size.
        for world_size in (2, 8):
            sized = types.SimpleNamespace(world_size=world_size)
            tc.assertFalse(gate(group=sized, sampling_info=dense, num_logits=999))
            tc.assertTrue(gate(group=sized, sampling_info=dense, num_logits=1000))
    tc.assertFalse(
        gate(
            group=group,
            sampling_info=SamplingBatchInfo(
                vocab_size=VOCAB, facts=SamplingFacts(need_top_k=True, need_top_p=True)
            ),
            num_logits=many,
        )
    )
    tc.assertFalse(
        gate(
            group=group,
            sampling_info=SamplingBatchInfo(vocab_size=VOCAB),
            num_logits=many,
        )
    )
    tc.assertFalse(
        gate(
            group=group,
            sampling_info=dense,
            num_logits=many,
            has_predrawn_coins=True,
        )
    )


def _case_build_block_seq_lens_causal(tc):
    torch.manual_seed(2)
    seq_lens = _ri(1, 100000, (128,))
    for block_size in (1, 5, 7):
        tc._parity(
            dspark_attn_metadata.BuildBlockSeqLensCausal,
            seq_lens=seq_lens,
            block_size=block_size,
            device=DEVICE,
        )


def _case_build_out_tokens(tc):
    torch.manual_seed(3)
    bs, gamma = 64, 5
    for cl_dtype in (torch.int32, torch.int64):
        # Bonus insertion swept through every position 0..gamma.
        cl = (torch.arange(bs, device=DEVICE) % (gamma + 1)).to(cl_dtype)
        # Rejected drafts (id beyond the target vocab) must not reach out_tokens.
        draft_tokens = _ri(0, VOCAB, (bs, gamma))
        draft_tokens[:, -1] = VOCAB + 10_000
        got, _ = tc._parity(
            dspark_verify_window.BuildOutTokens,
            draft_tokens=draft_tokens,
            correct_len=cl,
            bonus=_ri(0, VOCAB, (bs,)),
            verify_num_draft_tokens=gamma + 1,
            gamma=gamma,
        )
        # Slots past the bonus position (rejected drafts / tail) must be 0.
        pos = torch.arange(gamma + 1, device=DEVICE)[None, :]
        rejected = pos > cl.to(torch.int64)[:, None]
        tc.assertTrue((got[rejected] == 0).all().item())


def _case_build_ragged_verify_window(tc):
    torch.manual_seed(4)
    gamma, t, bs = 5, 6, 8
    verify_lens = _ri(1, t + 1, (bs,), torch.int32)
    batch = types.SimpleNamespace(
        seq_lens=_ri(1, 20, (bs,)),
        req_pool_indices=torch.randperm(bs + 3, device=DEVICE)[:bs],
    )
    model_runner = types.SimpleNamespace(
        req_to_token_pool=types.SimpleNamespace(
            req_to_token=_ri(0, 1_000_000, (bs + 3, 64), torch.int32)
        )
    )
    # tight and bucket padding; DSpark's gamma-wide anchor block and DFLASH's
    # gamma + 1 wide one (anchor and drafts)
    for graph_num_tokens in (bs * t, (bs + 3) * t):
        for block_width in (gamma, t):
            tc._parity(
                dspark_verify_window.BuildRaggedVerifyWindow,
                batch=batch,
                layout=_layout(verify_lens, graph_num_tokens),
                draft_block_ids=_ri(0, VOCAB, (bs, block_width)),
                draft_tokens=_ri(0, VOCAB, (bs, gamma)),
                bs=bs,
                device=DEVICE,
                verify_num_draft_tokens=t,
                model_runner=model_runner,
            )


def _case_cap_correct_len(tc):
    torch.manual_seed(6)
    bs, nd = 64, 6
    # verify_lens == 0 (padded graph rows) must clamp to 0, never -1.
    verify_lens = _ri(0, nd + 1, (bs,), torch.int32)
    for cl_dtype in (torch.int32, torch.int64):
        cl = (torch.arange(bs, device=DEVICE) % (nd + 1)).to(cl_dtype)
        (capped, _trim), _ = tc._parity(
            dspark_accept.CapCorrectLen, correct_len=cl, verify_lens=verify_lens
        )
        tc.assertGreaterEqual(int(capped.min().item()), 0)


def _case_causal_swa_page_indices(tc):
    swa, num_pool, pool_len, num_q = 128, 64, 600, 40
    g = torch.Generator(device=DEVICE).manual_seed(7)
    kw = dict(
        req_to_token=_ri(0, 40000, (num_pool, pool_len), torch.int32, g),
        full_to_swa_mapping=_ri(0, 1 << 20, (40000,), torch.int64, g),
        req_pool_indices_repeated=_ri(0, num_pool, (num_q,), torch.int32, g),
        swa_window=swa,
        page_index_aligned_size=96,
    )
    # Lens short of / straddling / beyond the SWA window boundary.
    for lo, hi in ((1, swa), (swa - 4, swa + 4), (swa + 1, pool_len)):
        lens = _ri(lo, hi, (num_q,), torch.int32, g)
        cls = attn_metadata_kernels.BuildCausalSwaPageIndices
        ref = cls.torch(seq_lens_casual=lens, **kw)
        got = cls.triton(seq_lens_casual=lens, **kw)
        tc.assertEqual(got.shape, ref.shape)
        tc.assertEqual(got.dtype, ref.dtype)
        # Parity holds on the attended region; padding slots must be -1.
        col = torch.arange(ref.shape[1], device=DEVICE).view(1, -1)
        attended = col < torch.clamp(lens, max=swa).view(-1, 1)
        tc.assertTrue(torch.equal(got[attended], ref[attended]))
        tc.assertTrue(bool((got[~attended] == -1).all()))


def _case_commit_inject_layout(tc):
    stride, num_pool, pool_len, n_full, bs = 7, 300, 400, 50000, 64
    g = torch.Generator(device=DEVICE).manual_seed(8)
    pool_perm = torch.randperm(num_pool, device=DEVICE, generator=g)
    kw = dict(
        req_pool_indices=pool_perm[:bs],
        req_to_token=_ri(0, n_full, (num_pool, pool_len), torch.int64, g),
        prefix_lens=_ri(1, pool_len - stride, (bs,), torch.int64, g),
        block_pos_offsets=torch.arange(stride, device=DEVICE),
        full_to_swa_mapping=_ri(0, 1 << 20, (n_full,), torch.int64, g),
        commit_lens=_ri(0, stride + 1, (bs,), torch.int32, g),
        stride=stride,
    )
    tc._parity(dspark_verify_window.BuildCommitInjectLayout, **kw)
    # commit_len edges: 0 masks the whole row to -1, stride keeps it all.
    # The uncommitted row holds out-of-range entries that must not be loaded.
    rp0, p0 = int(kw["req_pool_indices"][0]), int(kw["prefix_lens"][0])
    kw["req_to_token"][rp0, p0 : p0 + stride] = 1 << 40
    kw.update(
        req_pool_indices=kw["req_pool_indices"][:2],
        prefix_lens=kw["prefix_lens"][:2],
        commit_lens=torch.tensor([0, stride], device=DEVICE, dtype=torch.int32),
    )
    edge, _ = tc._parity(dspark_verify_window.BuildCommitInjectLayout, **kw)
    swa_2d = edge.swa_loc.view(2, stride)
    tc.assertTrue(bool((swa_2d[0] == -1).all()))
    tc.assertTrue(bool((swa_2d[1] >= 0).all()))


def _case_commit_kv_proj(tc):
    hidden, head_dim, num_stages = 1024, 576, 3
    g = torch.Generator(device=DEVICE).manual_seed(9)
    linears = [
        _Bf16Linear(
            (torch.randn(head_dim, hidden, device=DEVICE, generator=g) * 0.02).to(
                torch.bfloat16
            )
        )
        for _ in range(num_stages)
    ]
    main_x = (torch.randn(56, hidden, device=DEVICE, generator=g) * 0.5).to(
        torch.bfloat16
    )
    cls = dspark_draft_model.CommitKvProj
    ref = cls.torch(main_x=main_x, wkv_linears=linears)
    # A BF16 projection cannot consume swizzled scales or recover a dense input.
    quantized = Mxfp8SwizzledInput(
        main_x.to(torch.float8_e4m3fn),
        torch.zeros(128 * (hidden // 32), device=DEVICE, dtype=torch.uint8),
    )
    with tc.assertRaisesRegex(ValueError, "Prequantized commit KV input"):
        cls.execute(main_x=quantized, wkv_linears=linears)
    got = cls.triton(main_x=main_x, wkv_linears=linears)
    tc.assertEqual(len(got), num_stages)
    for kv_got, kv_ref in zip(got, ref):
        tc.assertEqual(kv_got.shape, kv_ref.shape)
        tc.assertTrue(kv_got.is_contiguous())
        torch.testing.assert_close(kv_got.float(), kv_ref.float(), rtol=2e-2, atol=2e-3)
    # fp8 blockwise weight dequant path (2x3 grid of 128x128 blocks).
    out_dim, in_dim, block = 192, 384, 128
    w8 = torch.randn(out_dim, in_dim, device=DEVICE, generator=g).to(
        torch.float8_e4m3fn
    )
    scale = torch.rand(2, 3, device=DEVICE, generator=g) + 0.5
    sf = scale.repeat_interleave(block, 0)[:out_dim]
    sf = sf.repeat_interleave(block, 1)[:, :in_dim]
    expected = (w8.to(torch.float32) * sf).to(torch.bfloat16)
    stub = types.SimpleNamespace(weight=w8, weight_scale_inv=scale)
    tc._eq(dspark_draft_model._dequant_linear_weight(stub), expected)


def _case_swa_page_indices(tc):
    torch.manual_seed(11)
    block_size, num_q, max_reqs, n_full = 5, 320, 300, 50000
    seq_lens_casual = _ri(1, 300, (num_q,), torch.int32)
    req_pool_indices_repeated = _ri(0, max_reqs, (num_q,))
    _, gather = tc._parity(
        dspark_attn_metadata.ComputeDsparkWindowGather,
        seq_lens_casual=seq_lens_casual,
        req_pool_indices_repeated=req_pool_indices_repeated,
        block_size=block_size,
        swa_window=128,
    )
    tc._parity(
        dspark_attn_metadata.ComputeDsparkWindowGather,
        seq_lens_casual=seq_lens_casual,
        req_pool_indices_repeated=req_pool_indices_repeated,
        block_size=block_size,
        swa_window=128,
        valid_from=_ri(0, 300, (max_reqs,)),
    )
    tc._parity(
        dspark_attn_metadata.BuildDsparkSwaPageIndices,
        req_to_token=_ri(0, n_full, (max_reqs, 400), torch.int32),
        full_to_swa_mapping=_ri(0, 20000, (n_full,), torch.int32),
        req_pool_indices_per_request=gather.req_pool_indices_per_request,
        offsets=gather.offsets,
        invalid=gather.invalid,
        out_loc=_ri(0, n_full, (num_q,)),
        context_lens=gather.context_lens,
        block_size=block_size,
        swa_window=128,
        page_index_aligned_size=64,
    )


def _case_expand_prefill_causally(tc):
    torch.manual_seed(12)
    # Vectorized branch: ragged extends with padded token count.
    bs = 64
    extend = _ri(1, 8, (bs,))
    num_tokens = int(extend.sum())
    req_pool_indices = torch.randperm(512, device=DEVICE)[:bs]
    seq_lens = _ri(8, 500, (bs,))
    tc._parity(
        attn_metadata_kernels.ExpandPrefillCausally,
        req_pool_indices=req_pool_indices,
        seq_lens=seq_lens,
        extend_seq_lens=extend,
        extend_start_loc=torch.cumsum(extend, dim=0) - extend,
        seq_lens_cpu=None,
        extend_seq_lens_cpu=None,
        num_tokens=num_tokens,
        padded_num_tokens=num_tokens + 5,
    )
    # Large decode-verify batch: a 16-token BLOCK against a 256-wide request tile.
    bs_large = 223
    seq_lens_large = _ri(8, 500, (bs_large,))
    extend_large = torch.full((bs_large,), 4, device=DEVICE)
    tc._parity(
        attn_metadata_kernels.ExpandPrefillCausally,
        req_pool_indices=torch.randperm(512, device=DEVICE)[:bs_large],
        seq_lens=seq_lens_large,
        extend_seq_lens=extend_large,
        extend_start_loc=torch.cumsum(extend_large, dim=0) - extend_large,
        seq_lens_cpu=None,
        extend_seq_lens_cpu=None,
        num_tokens=bs_large * 4,
        padded_num_tokens=bs_large * 4 + 61,
    )
    # Loop branch: uniform extend with CPU lens and no padding.
    bs2, block = 8, 6
    tc._parity(
        attn_metadata_kernels.ExpandPrefillCausally,
        req_pool_indices=req_pool_indices[:bs2],
        seq_lens=seq_lens[:bs2],
        extend_seq_lens=torch.full((bs2,), block, device=DEVICE),
        extend_start_loc=None,
        seq_lens_cpu=[int(x) for x in seq_lens[:bs2].tolist()],
        extend_seq_lens_cpu=[block] * bs2,
        num_tokens=bs2 * block,
        padded_num_tokens=None,
    )
    # Device lengths only: the DSpark draft block without host lens.
    tc._parity(
        attn_metadata_kernels.ExpandPrefillCausally,
        req_pool_indices=req_pool_indices[:bs2],
        seq_lens=seq_lens[:bs2],
        extend_seq_lens=torch.full((bs2,), block, device=DEVICE),
        extend_start_loc=None,
        seq_lens_cpu=None,
        extend_seq_lens_cpu=[block] * bs2,
        num_tokens=bs2 * block,
        padded_num_tokens=None,
    )


def _case_finalize_accept_lens(tc):
    torch.manual_seed(13)
    bs = 64
    for prefix_dtype in (torch.int32, torch.int64):
        tc._parity(
            dspark_accept.FinalizeAcceptLens,
            correct_len=_ri(0, 7, (bs,), torch.int32),
            cap_trim_lens=_ri(0, 4, (bs,)),
            prefix_lens=_ri(1, 4000, (bs,), prefix_dtype),
        )


def _case_mixed_accept_select(tc):
    torch.manual_seed(14)
    bs = 64
    # Mixed dtypes between the greedy and sampling lanes.
    tc._parity(
        dspark_accept.SelectMixedAccept,
        greedy_mask=torch.rand(bs, device=DEVICE) < 0.5,
        greedy_len=_ri(0, 7, (bs,)),
        greedy_bonus=_ri(0, 100000, (bs,)),
        greedy_trim=_ri(0, 4, (bs,)),
        sampling_len=_ri(0, 7, (bs,), torch.int32),
        sampling_bonus=_ri(0, 100000, (bs,)),
        sampling_trim=_ri(0, 4, (bs,), torch.int32),
    )


def _case_padded_to_bucket(tc):
    torch.manual_seed(15)
    for bs, padded_bs, graph_num_tokens in (
        (3, 6, 16),
        (2, 8, 16),
        (8, 128, 768),
        (8, 8, 48),
    ):
        verify_lens = _ri(1, 7, (bs,), torch.int32)
        if int(verify_lens.sum()) > graph_num_tokens:
            verify_lens = torch.ones(bs, dtype=torch.int32, device=DEVICE)
        for cap in (None, 6):
            got, _ = tc._parity(
                ragged_verify_kernels.PadVerifyLayout,
                verify_lens=verify_lens,
                graph_num_tokens=graph_num_tokens,
                padded_bs=padded_bs,
                cap=cap,
            )
            if cap is None:
                # Padding rows must absorb exactly the leftover budget.
                tc.assertEqual(
                    int(got.verify_lens.to(torch.int64).sum()), graph_num_tokens
                )
            if padded_bs > bs:
                tc.assertTrue(torch.equal(got.verify_lens[:bs], verify_lens))
            out = ragged_verify_kernels.PaddedLayout(
                verify_lens=torch.full(
                    (padded_bs,), -1, dtype=torch.int32, device=DEVICE
                ),
                qo_indptr=torch.full(
                    (padded_bs + 1,), -1, dtype=torch.int32, device=DEVICE
                ),
                extend_start_loc=torch.full(
                    (padded_bs,), -1, dtype=torch.int32, device=DEVICE
                ),
            )
            staged = ragged_verify_kernels.PadVerifyLayout.triton(
                verify_lens=verify_lens,
                graph_num_tokens=graph_num_tokens,
                padded_bs=padded_bs,
                cap=cap,
                out=out,
            )
            tc.assertIs(staged, out)
            tc._eq(out, got)


def _case_page_table_positions(tc):
    num_pool, pool_len = 128, 4096
    g = torch.Generator(device=DEVICE).manual_seed(16)
    req_to_token = _ri(0, 1 << 20, (num_pool, pool_len), torch.int32, g)
    # Large page + non-pool-aligned max_seq_len, then page_size 1.
    for num_q, page_size, max_seq_len in ((300, 64, 4000), (56, 1, 4096)):
        tc._parity(
            attn_metadata_kernels.BuildPageTablePositions,
            req_to_token=req_to_token,
            req_pool_indices_repeated=_ri(0, num_pool, (num_q,), torch.int32, g),
            seq_lens_casual=_ri(1, pool_len, (num_q,), torch.int64, g),
            max_seq_len=max_seq_len,
            page_size=page_size,
            swa_window=128,
        )


def _case_qo_indptr(tc):
    torch.manual_seed(17)
    cls = ragged_verify_kernels.BuildQoIndptr
    for dtype in (torch.int32, torch.int64):
        for bs in (129, 600):
            verify_lens = _ri(1, 8, (bs,), dtype)
            ref = cls.torch(verify_lens=verify_lens)
            got = cls.triton(verify_lens=verify_lens.to(torch.int32))
            tc._eq(got, ref)
    # Aliasing regression: the two outputs must not share storage.
    vl = torch.tensor([3, 1, 5], device=DEVICE, dtype=torch.int32)
    got = cls.triton(verify_lens=vl)
    got.extend_start_loc.fill_(-7)
    tc.assertEqual(got.qo_indptr[:2].tolist(), [0, 3])


def _case_scatter_compact_to_strided(tc):
    torch.manual_seed(19)
    t, bs, dim = 6, 8, 4096
    verify_lens = _ri(1, t + 1, (bs,), torch.int32)
    total = int(verify_lens.sum().item())
    for graph_num_tokens in (total, bs * t):  # exact and bucket padding
        compact = torch.randn(
            graph_num_tokens, dim, dtype=torch.bfloat16, device=DEVICE
        )
        for fill_value, point_mass_fill in ((0.0, False), (-1.0e4, True)):
            tc._parity(
                dspark_verify_window.ScatterCompactToStrided,
                compact=compact,
                layout=_layout(verify_lens, graph_num_tokens),
                fill_value=fill_value,
                verify_num_draft_tokens=t,
                point_mass_fill=point_mass_fill,
            )


def _case_schedule_verify_lens_topk(tc):
    torch.manual_seed(20)
    gamma, bs = 5, 64
    cfg = DSparkScheduleConfig(gamma=gamma)
    cls = dspark_schedule.ScheduleVerifyLensTopk
    base = torch.rand(bs, gamma, device=DEVICE)
    confidences = (
        torch.full((bs, gamma), 0.5, device=DEVICE),  # all-ties
        (base * 4).floor() / 4,  # coarse quantization
        torch.where(base < 0.3, torch.zeros_like(base), base),  # invalid zeros
    )
    for confidence in confidences:
        for budget in (0, 1, 3, 7, 1000):
            tc._parity(cls, confidence=confidence, budget=budget, cfg=cfg)


def _case_softmax_temp(tc):
    g = torch.Generator(device=DEVICE).manual_seed(21)
    cls = dspark_accept.SoftmaxTemp
    # bf16 logits, non-power-of-two rows_per_request, full vocab.
    logits = (torch.randn(56, VOCAB, device=DEVICE, generator=g) * 8.0).to(
        torch.bfloat16
    )
    temps = (torch.rand(8, device=DEVICE, generator=g) * 1.5 + 0.05).float()
    ref = cls.torch(logits=logits, temperatures=temps, rows_per_request=7)
    got = cls.triton(logits=logits, temperatures=temps, rows_per_request=7)
    tc.assertEqual(got.dtype, torch.float32)
    torch.testing.assert_close(got, ref, rtol=1e-4, atol=1e-6)
    torch.testing.assert_close(
        got.sum(dim=-1), torch.ones_like(got.sum(dim=-1)), rtol=1e-5, atol=1e-5
    )
    # Column-shaped (bs, 1) temperatures.
    logits2 = torch.randn(6, 512, device=DEVICE, generator=g).to(torch.bfloat16)
    temps2 = (torch.rand(2, 1, device=DEVICE, generator=g) + 0.3).float()
    ref2 = cls.torch(logits=logits2, temperatures=temps2, rows_per_request=3)
    got2 = cls.triton(logits=logits2, temperatures=temps2, rows_per_request=3)
    torch.testing.assert_close(got2, ref2, rtol=1e-5, atol=1e-7)


_CASES = [
    ("accept_greedy", _case_accept_greedy),
    ("accept_sampling", _case_accept_sampling),
    ("accept_sampling_row_split", _case_accept_sampling_row_split),
    ("accept_sampling_split_gate", _case_accept_sampling_split_gate),
    ("build_block_seq_lens_causal", _case_build_block_seq_lens_causal),
    ("build_out_tokens", _case_build_out_tokens),
    ("build_ragged_verify_window", _case_build_ragged_verify_window),
    ("cap_correct_len", _case_cap_correct_len),
    ("causal_swa_page_indices", _case_causal_swa_page_indices),
    ("commit_inject_layout", _case_commit_inject_layout),
    ("commit_kv_proj", _case_commit_kv_proj),
    ("swa_page_indices", _case_swa_page_indices),
    ("expand_prefill_causally", _case_expand_prefill_causally),
    ("finalize_accept_lens", _case_finalize_accept_lens),
    ("mixed_accept_select", _case_mixed_accept_select),
    ("padded_to_bucket", _case_padded_to_bucket),
    ("page_table_positions", _case_page_table_positions),
    ("qo_indptr", _case_qo_indptr),
    ("scatter_compact_to_strided", _case_scatter_compact_to_strided),
    ("schedule_verify_lens_topk", _case_schedule_verify_lens_topk),
    ("softmax_temp", _case_softmax_temp),
]


class TestDsparkKernelParity(CustomTestCase):
    def _eq(self, got, ref):
        """Exact comparison of tensors, tuples, and msgspec result structs."""
        if isinstance(ref, tuple):
            for g, r in zip(got, ref):
                self._eq(g, r)
        elif hasattr(ref, "__struct_fields__"):
            for name in ref.__struct_fields__:
                self._eq(getattr(got, name), getattr(ref, name))
        elif isinstance(ref, torch.Tensor):
            self.assertEqual(got.dtype, ref.dtype)
            self.assertTrue(torch.equal(got, ref))
        else:
            self.assertEqual(got, ref)

    def _parity(self, cls, **kw):
        got, ref = cls.triton(**kw), cls.torch(**kw)
        self._eq(got, ref)
        return got, ref

    def test_all_kernels_triton_matches_torch(self):
        for name, case in _CASES:
            with self.subTest(kernel=name):
                case(self)


if __name__ == "__main__":
    unittest.main()
