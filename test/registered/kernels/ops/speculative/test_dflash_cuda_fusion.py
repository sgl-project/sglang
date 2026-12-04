"""Unit tests for CUDA DFlash2 grouped-conv add-RMSNorm and lazy CandidateSelector."""

import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.nn.functional as F

from sglang.kernels.ops.speculative.dflash import (
    dflash_grouped_conv,
    lazy_selector_applies,
    lazy_selector_walk_triton,
)
from sglang.kernels.ops.speculative.dflash_grouped_conv import (
    dflash_grouped_conv_finish_add_rmsnorm,
    dflash_grouped_conv_finish_applies,
)
from sglang.srt.environ import envs
from sglang.srt.layers.layernorm import RMSNorm
from sglang.srt.models.dflash import CandidateSelector, DFlashGroupedConv
from sglang.srt.sampling import sampling_params_pool as sp_pool
from sglang.srt.sampling.sampling_batch_info import SamplingFacts
from sglang.srt.speculative import dflash_worker_v2 as worker_mod
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-small")

_require_cuda = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA required"
)


def _lazy_selector_ref(
    *,
    h_proj: torch.Tensor,
    predecessor_codebook: torch.Tensor,
    successor_codebook: torch.Tensor,
    candidate_ids: torch.Tensor,
    unary_logits: torch.Tensor,
    anchor_token_ids: torch.Tensor,
    uniforms: torch.Tensor,
    temperatures: torch.Tensor,
    greedy_mask: torch.Tensor,
):
    batch, slots, top_k = candidate_ids.shape
    device = candidate_ids.device
    h_f = h_proj.float()
    temps = temperatures.float().view(batch, 1)
    prev_tok = anchor_token_ids.long()

    tokens_out = torch.empty((batch, slots), dtype=torch.int64, device=device)
    q_out = torch.empty((batch, slots, top_k), dtype=torch.float32, device=device)
    walked_out = torch.empty((batch, slots, top_k), dtype=torch.float32, device=device)

    for slot in range(slots):
        pred_vec = predecessor_codebook[prev_tok].float() * h_f[:, slot, :]
        keys = successor_codebook[candidate_ids[:, slot, :]].float()
        row_scores = unary_logits[:, slot, :].float() + torch.einsum(
            "br,bkr->bk", pred_vec, keys
        )
        walked_out[:, slot, :] = row_scores

        probs = torch.softmax(row_scores / temps, dim=-1)
        samp_idx = (
            uniforms[:, slot : slot + 1]
            .ge(probs.cumsum(dim=-1))
            .sum(dim=-1)
            .clamp_max(top_k - 1)
        )
        greedy_idx = row_scores.argmax(dim=-1)
        idx = torch.where(greedy_mask, greedy_idx, samp_idx)
        q_row = torch.where(greedy_mask[:, None], F.one_hot(idx, top_k).float(), probs)
        prev_tok = candidate_ids[:, slot, :].gather(-1, idx[:, None])[:, 0]
        tokens_out[:, slot] = prev_tok
        q_out[:, slot, :] = q_row

    return tokens_out, q_out, walked_out


def test_applies_guards_reject_cpu_and_invalid_shapes():
    hidden = torch.randn(8, 256, dtype=torch.bfloat16)
    deltas = torch.randn(8, 2, 16, dtype=torch.bfloat16)
    residual = torch.randn(8, 256, dtype=torch.bfloat16)
    assert not dflash_grouped_conv_finish_applies(
        hidden, deltas, residual, block_size=8, taps=2, num_groups=16
    )

    cand_ids = torch.randint(0, 64, (2, 7, 16))
    pred_cb = torch.randn(64, 32, dtype=torch.bfloat16)
    succ_cb = torch.randn(64, 32, dtype=torch.bfloat16)
    assert not lazy_selector_applies(cand_ids, pred_cb, succ_cb)


def test_sample_path_lazy_cpu_fallback_matches_lattice():
    torch.manual_seed(7)
    bs, slots, top_k, hidden_size, vocab_size, rank = 3, 5, 4, 16, 64, 8
    selector = CandidateSelector(
        hidden_size=hidden_size,
        vocab_size=vocab_size,
        state_rank=rank,
        top_k=top_k,
    )
    with torch.no_grad():
        selector.predecessor_codebook.normal_(0, 0.2)
        selector.successor_codebook.normal_(0, 0.2)

    candidate_ids = torch.stack(
        [
            torch.randperm(vocab_size)[: slots * top_k].view(slots, top_k)
            for _ in range(bs)
        ]
    )
    unary_logits = torch.randn(bs, slots, top_k)
    hidden_states = torch.randn(bs, slots, hidden_size)
    anchor_token_ids = torch.randint(0, vocab_size, (bs,))
    uniforms = torch.rand(bs, slots)
    temperatures = torch.tensor([0.7, 1.2, 1.0])
    greedy_mask = torch.tensor([False, False, True])

    scores = selector.build_lattice(
        candidate_ids=candidate_ids,
        unary_logits=unary_logits,
        hidden_states=hidden_states,
        anchor_token_ids=anchor_token_ids,
    )
    ref_tokens, ref_q = selector.sample_path(
        candidate_ids=candidate_ids,
        scores=scores,
        uniforms=uniforms,
        temperatures=temperatures,
        greedy_mask=greedy_mask,
    )
    lazy_tokens, lazy_q, walked_scores = selector.sample_path_lazy(
        candidate_ids=candidate_ids,
        unary_logits=unary_logits,
        hidden_states=hidden_states,
        anchor_token_ids=anchor_token_ids,
        uniforms=uniforms,
        temperatures=temperatures,
        greedy_mask=greedy_mask,
        return_walked_scores=True,
    )
    assert torch.equal(lazy_tokens, ref_tokens)
    torch.testing.assert_close(lazy_q, ref_q, rtol=0, atol=0)
    assert walked_scores is not None
    assert walked_scores.shape == (bs, slots, top_k)


@_require_cuda
@pytest.mark.parametrize("num_tokens", [0, 8, 32, 256])
@pytest.mark.parametrize("block_size,taps", [(8, 2), (5, 3)])
@pytest.mark.parametrize("hidden_size", [2048, 4096])
def test_conv_finish_add_rmsnorm_matches_unfused(
    num_tokens, block_size, taps, hidden_size
):
    group_size = 16
    num_groups = hidden_size // group_size
    eps = 1e-6
    gen = torch.Generator(device="cuda").manual_seed(
        num_tokens * 17 + block_size * 3 + taps
    )
    hidden = torch.randn(
        num_tokens, hidden_size, device="cuda", dtype=torch.bfloat16, generator=gen
    )
    # Zero-copy strided side-1 slice matching DFlashGroupedConv.prepare().
    proj = torch.randn(
        num_tokens,
        2,
        taps,
        num_groups,
        device="cuda",
        dtype=torch.bfloat16,
        generator=gen,
    )
    deltas = proj[:, 1, :, :]
    assert not deltas.is_contiguous() or num_tokens == 0
    base = torch.randn(
        taps, hidden_size, device="cuda", dtype=torch.bfloat16, generator=gen
    )
    residual = torch.randn(
        num_tokens, hidden_size, device="cuda", dtype=torch.bfloat16, generator=gen
    )
    weight = torch.randn(
        hidden_size, device="cuda", dtype=torch.bfloat16, generator=gen
    )

    assert dflash_grouped_conv_finish_applies(
        hidden,
        deltas,
        residual,
        block_size=block_size,
        taps=taps,
        num_groups=num_groups,
    )
    y_fused, r_fused = dflash_grouped_conv_finish_add_rmsnorm(
        hidden, deltas, base, residual, weight, eps, block_size=block_size
    )
    if num_tokens == 0:
        assert y_fused.shape == hidden.shape and r_fused.shape == residual.shape
        return

    conv_out = dflash_grouped_conv(hidden, deltas, base, block_size, group_size, taps)
    s_f32 = conv_out.float() + residual.float()
    r_ref = s_f32.to(torch.bfloat16)
    rstd = torch.rsqrt(s_f32.pow(2).mean(dim=-1, keepdim=True) + eps)
    y_ref = (s_f32 * rstd * weight.float()).to(torch.bfloat16)

    if taps == 2:
        torch.testing.assert_close(r_fused, r_ref, rtol=0, atol=0)
    else:
        torch.testing.assert_close(r_fused, r_ref, rtol=1e-2, atol=2e-2)
    torch.testing.assert_close(y_fused, y_ref, rtol=1e-2, atol=3.2e-2)


@_require_cuda
def test_conv_finish_add_rmsnorm_cuda_graph_replay():
    m, h, taps, block_size, group_size = 64, 2048, 2, 8, 16
    num_groups = h // group_size
    eps = 1e-6

    hidden = torch.randn(m, h, device="cuda", dtype=torch.bfloat16)
    proj = torch.randn(m, 2, taps, num_groups, device="cuda", dtype=torch.bfloat16)
    deltas = proj[:, 1, :, :]
    base = torch.randn(taps, h, device="cuda", dtype=torch.bfloat16)
    residual = torch.randn(m, h, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(h, device="cuda", dtype=torch.bfloat16)

    # Warmup before capture.
    dflash_grouped_conv_finish_add_rmsnorm(
        hidden, deltas, base, residual, weight, eps, block_size=block_size
    )
    torch.cuda.synchronize()

    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        y_graph, r_graph = dflash_grouped_conv_finish_add_rmsnorm(
            hidden, deltas, base, residual, weight, eps, block_size=block_size
        )

    for seed in (11, 23):
        gen = torch.Generator(device="cuda").manual_seed(seed)
        hidden.copy_(
            torch.randn(m, h, device="cuda", dtype=torch.bfloat16, generator=gen)
        )
        proj.copy_(
            torch.randn(
                m,
                2,
                taps,
                num_groups,
                device="cuda",
                dtype=torch.bfloat16,
                generator=gen,
            )
        )
        residual.copy_(
            torch.randn(m, h, device="cuda", dtype=torch.bfloat16, generator=gen)
        )
        g.replay()
        y_eager, r_eager = dflash_grouped_conv_finish_add_rmsnorm(
            hidden, deltas, base, residual, weight, eps, block_size=block_size
        )
        torch.testing.assert_close(y_graph, y_eager, rtol=0, atol=0)
        torch.testing.assert_close(r_graph, r_eager, rtol=0, atol=0)


@_require_cuda
def test_dflash_grouped_conv_finish_add_norm_and_env_opt_out():
    h, block_size, taps, group_size = 2048, 8, 2, 16
    m = 32
    conv = DFlashGroupedConv(h, block_size, taps, group_size).to(
        device="cuda", dtype=torch.bfloat16
    )
    assert conv.fused_finish_norm is True
    norm = RMSNorm(h, eps=1e-6).to(device="cuda", dtype=torch.bfloat16)

    gen = torch.Generator(device="cuda").manual_seed(42)
    with torch.no_grad():
        conv.kernel_projection.weight.normal_(0.0, 0.02, generator=gen)
        conv.base_kernel.normal_(0.0, 0.1, generator=gen)
        norm.weight.normal_(1.0, 0.05, generator=gen)

    with envs.SGLANG_DFLASH_CUDA_FUSED_CONV_NORM.override(False):
        conv_unfused = DFlashGroupedConv(h, block_size, taps, group_size).to(
            device="cuda", dtype=torch.bfloat16
        )
        assert conv_unfused.fused_finish_norm is False
    conv_unfused.load_state_dict(conv.state_dict())

    x_in = torch.randn(m, h, device="cuda", dtype=torch.bfloat16, generator=gen)
    sub_out = torch.randn(m, h, device="cuda", dtype=torch.bfloat16, generator=gen)
    res_a = torch.randn(m, h, device="cuda", dtype=torch.bfloat16, generator=gen)
    res_b = res_a.clone()

    _, coef_a = conv.prepare(x_in)
    _, coef_b = conv_unfused.prepare(x_in)
    y_fused, r_fused = conv.finish_add_norm(sub_out, coef_a, res_a, norm)
    y_unfused, r_unfused = conv_unfused.finish_add_norm(sub_out, coef_b, res_b, norm)

    torch.testing.assert_close(r_fused, r_unfused, rtol=1e-2, atol=2e-2)
    torch.testing.assert_close(y_fused, y_unfused, rtol=1e-2, atol=3.2e-2)


@_require_cuda
@pytest.mark.parametrize(
    "batch_size,slots,top_k,state_rank",
    [
        (0, 7, 16, 256),
        (1, 7, 16, 256),
        (32, 7, 16, 256),
        (4, 5, 6, 24),
        (3, 4, 12, 100),
    ],
)
@pytest.mark.parametrize("return_walked_scores", [False, True])
def test_lazy_selector_walk_matches_reference(
    batch_size, slots, top_k, state_rank, return_walked_scores
):
    vocab_size = 4096
    gen = torch.Generator(device="cuda").manual_seed(
        batch_size * 31 + top_k * 7 + state_rank
    )
    h_proj = torch.randn(
        batch_size,
        slots,
        state_rank,
        device="cuda",
        dtype=torch.bfloat16,
        generator=gen,
    )
    pred_cb = (
        torch.randn(
            vocab_size, state_rank, device="cuda", dtype=torch.bfloat16, generator=gen
        )
        * 0.1
    )
    succ_cb = (
        torch.randn(
            vocab_size, state_rank, device="cuda", dtype=torch.bfloat16, generator=gen
        )
        * 0.1
    )
    cand_ids = torch.randint(
        0, vocab_size, (batch_size, slots, top_k), device="cuda", generator=gen
    )
    unary_logits = torch.randn(
        batch_size, slots, top_k, device="cuda", dtype=torch.float32, generator=gen
    )
    anchor_ids = torch.randint(
        0, vocab_size, (batch_size,), device="cuda", generator=gen
    )
    uniforms = torch.rand(
        batch_size, slots, device="cuda", dtype=torch.float32, generator=gen
    )
    temperatures = torch.empty(batch_size, device="cuda", dtype=torch.float32).uniform_(
        0.4, 1.5, generator=gen
    )
    greedy_mask = torch.arange(batch_size, device="cuda") % 2 == 0

    assert lazy_selector_applies(cand_ids, pred_cb, succ_cb)
    tokens, q_rows, walked_scores = lazy_selector_walk_triton(
        h_proj=h_proj,
        predecessor_codebook=pred_cb,
        successor_codebook=succ_cb,
        candidate_ids=cand_ids,
        unary_logits=unary_logits,
        anchor_token_ids=anchor_ids,
        uniforms=uniforms,
        temperatures=temperatures,
        greedy_mask=greedy_mask,
        return_walked_scores=return_walked_scores,
    )

    if batch_size == 0:
        assert tokens.shape == (0, slots)
        assert q_rows.shape == (0, slots, top_k)
        assert (walked_scores is None) != return_walked_scores
        return

    ref_tokens, ref_q, ref_walked = _lazy_selector_ref(
        h_proj=h_proj,
        predecessor_codebook=pred_cb,
        successor_codebook=succ_cb,
        candidate_ids=cand_ids,
        unary_logits=unary_logits,
        anchor_token_ids=anchor_ids,
        uniforms=uniforms,
        temperatures=temperatures,
        greedy_mask=greedy_mask,
    )
    assert torch.equal(tokens, ref_tokens)
    torch.testing.assert_close(q_rows, ref_q, rtol=1e-5, atol=1e-5)
    if return_walked_scores:
        assert walked_scores is not None
        torch.testing.assert_close(walked_scores, ref_walked, rtol=1e-5, atol=1e-5)
    else:
        assert walked_scores is None


@_require_cuda
def test_lazy_selector_nan_and_tie_breaking_matches_argmax():
    bs, slots, top_k, rank, vocab = 2, 3, 6, 8, 64
    h_proj = torch.zeros(bs, slots, rank, device="cuda", dtype=torch.bfloat16)
    pred_cb = torch.zeros(vocab, rank, device="cuda", dtype=torch.bfloat16)
    succ_cb = torch.zeros(vocab, rank, device="cuda", dtype=torch.bfloat16)
    cand_ids = torch.arange(bs * slots * top_k, device="cuda").view(bs, slots, top_k)
    cand_ids = cand_ids % vocab
    unary = torch.tensor(
        [
            [
                [1.0, 3.0, 3.0, 2.0, 0.0, -1.0],  # tie at idx 1, 2 -> first max (1)
                [0.0, float("nan"), 5.0, float("nan"), 1.0, 2.0],  # first NaN (1)
                [-float("inf")] * 6,  # all -inf -> first index (0)
            ],
            [
                [0.5, 0.5, 0.5, 0.5, 0.5, 0.5],  # all tied -> first max (0)
                [-2.0, -1.0, -1.0, -3.0, -4.0, -5.0],  # first max (1)
                [1.0, 2.0, 3.0, float("nan"), 4.0, 5.0],  # first NaN (3)
            ],
        ],
        device="cuda",
        dtype=torch.float32,
    )
    anchor_ids = torch.zeros(bs, dtype=torch.int64, device="cuda")
    uniforms = torch.zeros(bs, slots, dtype=torch.float32, device="cuda")
    temperatures = torch.ones(bs, dtype=torch.float32, device="cuda")
    greedy_mask = torch.ones(bs, dtype=torch.bool, device="cuda")

    tokens, q_rows, _ = lazy_selector_walk_triton(
        h_proj=h_proj,
        predecessor_codebook=pred_cb,
        successor_codebook=succ_cb,
        candidate_ids=cand_ids,
        unary_logits=unary,
        anchor_token_ids=anchor_ids,
        uniforms=uniforms,
        temperatures=temperatures,
        greedy_mask=greedy_mask,
    )
    expected_idx = unary.argmax(dim=-1)
    expected_tokens = cand_ids.gather(-1, expected_idx.unsqueeze(-1))[:, :, 0]
    expected_q = F.one_hot(expected_idx, top_k).float()
    assert torch.equal(tokens, expected_tokens)
    torch.testing.assert_close(q_rows, expected_q, rtol=0, atol=0)


@_require_cuda
def test_lazy_selector_worker_and_cuda_graph_parity():
    torch.manual_seed(13)
    bs, block_size, top_k, hidden_size, vocab_size, rank = 4, 8, 16, 64, 512, 32
    slots = block_size - 1
    selector = CandidateSelector(
        hidden_size=hidden_size,
        vocab_size=vocab_size,
        state_rank=rank,
        top_k=top_k,
    ).to(device="cuda", dtype=torch.bfloat16)
    with torch.no_grad():
        selector.predecessor_codebook.normal_(0, 0.05)
        selector.successor_codebook.normal_(0, 0.05)

    # Distinct top-k candidate IDs per slot so _walked_confidence can recover the path.
    cand_ids = torch.stack(
        [
            torch.randperm(vocab_size, device="cuda")[: slots * top_k].view(
                slots, top_k
            )
            for _ in range(bs)
        ]
    )
    unary_logits = torch.randn(bs, slots, top_k, device="cuda", dtype=torch.float32)
    full_hidden = torch.randn(
        bs * block_size, hidden_size, device="cuda", dtype=torch.bfloat16
    )
    input_ids = torch.randint(0, vocab_size, (bs * block_size,), device="cuda")

    class _RecordingEstimator:
        def __init__(self):
            self.logits = None
            self.temperatures = None

        def predict(
            self, *, logits, temperatures, features_out=None, predictions_out=None
        ):
            self.logits = logits.clone()
            self.temperatures = temperatures.clone()
            feat = logits.amax(dim=-1)
            conf = feat.sigmoid()
            if features_out is not None:
                features_out.copy_(feat)
            if predictions_out is not None:
                predictions_out.copy_(conf)
            return feat, conf

    draft_model = SimpleNamespace(
        lm_head=object(),
        shift_label=False,
        candidate_selector=selector,
        compute_candidates=lambda hidden: (
            cand_ids.reshape(-1, top_k),
            unary_logits.reshape(-1, top_k),
        ),
    )

    with patch.object(sp_pool, "num_watermark_fields", return_value=0):
        table = sp_pool.SamplingParamsTable(bs + 2, "cuda")
    req_slots = torch.arange(bs, device="cuda", dtype=torch.int64)
    temps_init = torch.tensor([0.7, 1.0, 1.3, 1.0], device="cuda", dtype=torch.float32)
    top_ks_init = torch.tensor([8, 1, 16, 1], device="cuda", dtype=torch.int32)
    table.values.view(torch.float32)[table.TEMPERATURE, :bs] = temps_init
    table.values[table.TOP_K, :bs] = top_ks_init

    est_lazy = _RecordingEstimator()
    est_ref = _RecordingEstimator()
    sampler_lazy = worker_mod._SelectorDraftSampler(
        draft_model=draft_model,
        block_size=block_size,
        max_bs=bs,
        device="cuda",
        sampling_enabled=True,
        sampling_params_table=table,
        acceptance_estimator=est_lazy,
    )
    sampler_ref = worker_mod._SelectorDraftSampler(
        draft_model=draft_model,
        block_size=block_size,
        max_bs=bs,
        device="cuda",
        sampling_enabled=True,
        sampling_params_table=table,
        acceptance_estimator=est_ref,
    )

    # Compare eager _SelectorDraftSampler lazy vs lattice with identical RNG state.
    torch.cuda.manual_seed(1234)
    sampler_lazy(full_hidden, input_ids, req_slots)
    with envs.SGLANG_DFLASH_CUDA_LAZY_SELECTOR.override(False):
        torch.cuda.manual_seed(1234)
        sampler_ref(full_hidden, input_ids, req_slots)

    assert torch.equal(sampler_lazy.out, sampler_ref.out)
    assert torch.equal(sampler_lazy.candidate_out, sampler_ref.candidate_out)
    torch.testing.assert_close(
        sampler_lazy.q_out, sampler_ref.q_out, rtol=1e-3, atol=1e-3
    )
    torch.testing.assert_close(est_lazy.logits, est_ref.logits, rtol=1e-2, atol=2e-2)
    torch.testing.assert_close(
        est_lazy.temperatures, est_ref.temperatures, rtol=0, atol=0
    )

    # Verify _SelectorDraftSampler captures and replays cleanly inside a CUDA graph.
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        sampler_lazy(full_hidden, input_ids, req_slots)
    sampler_lazy.out.zero_()
    g.replay()
    torch.cuda.synchronize()
    # Greedy rows (rows 1 and 3) must remain bit-exact after graph replay;
    # sampling rows (rows 0 and 2) must stay normalized probabilities.
    out_2d = sampler_lazy.out.view(bs, slots)
    ref_2d = sampler_ref.out.view(bs, slots)
    assert torch.equal(out_2d[1], ref_2d[1])
    assert torch.equal(out_2d[3], ref_2d[3])
    torch.testing.assert_close(
        sampler_lazy.q_out.sum(dim=-1),
        torch.ones((bs, slots), device="cuda", dtype=torch.float32),
        rtol=1e-5,
        atol=1e-5,
    )

    # Also check eager fallback _propose_selector_block with acceptance_estimator.
    sampling_info = SimpleNamespace(
        temperatures=temps_init.unsqueeze(-1),
        top_ks=top_ks_init.unsqueeze(-1),
        facts=SamplingFacts(all_greedy=False),
    )
    est_eager_lazy = _RecordingEstimator()
    est_eager_ref = _RecordingEstimator()
    worker_lazy = SimpleNamespace(
        draft_model=draft_model,
        selector=selector,
        block_size=block_size,
        _selector_sampling_enabled=True,
        _fused_select=None,
        _selector_sample=None,
        _acceptance_estimator=est_eager_lazy,
        _draft_feature=None,
        _draft_confidence=None,
    )
    worker_ref = SimpleNamespace(
        draft_model=draft_model,
        selector=selector,
        block_size=block_size,
        _selector_sampling_enabled=True,
        _fused_select=None,
        _selector_sample=None,
        _acceptance_estimator=est_eager_ref,
        _draft_feature=None,
        _draft_confidence=None,
    )
    draft_out = SimpleNamespace(hidden_states=full_hidden)
    anchor = input_ids.view(bs, block_size)[:, 0]

    torch.cuda.manual_seed(5678)
    toks_lazy = worker_mod.DFlashWorkerV2._propose_selector_block(
        worker_lazy,
        draft_logits_output=draft_out,
        bs=bs,
        lm_head=draft_model.lm_head,
        anchor_token_ids=anchor,
        sampling_info=sampling_info,
    )
    with envs.SGLANG_DFLASH_CUDA_LAZY_SELECTOR.override(False):
        torch.cuda.manual_seed(5678)
        toks_ref = worker_mod.DFlashWorkerV2._propose_selector_block(
            worker_ref,
            draft_logits_output=draft_out,
            bs=bs,
            lm_head=draft_model.lm_head,
            anchor_token_ids=anchor,
            sampling_info=sampling_info,
        )

    assert torch.equal(toks_lazy, toks_ref)
    torch.testing.assert_close(
        worker_lazy._selector_sample[1],
        worker_ref._selector_sample[1],
        rtol=1e-3,
        atol=1e-3,
    )
    torch.testing.assert_close(
        est_eager_lazy.logits, est_eager_ref.logits, rtol=1e-2, atol=2e-2
    )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
