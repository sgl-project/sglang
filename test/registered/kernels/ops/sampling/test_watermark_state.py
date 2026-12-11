import sys
from types import SimpleNamespace

import pytest
import torch

from sglang.srt.sampling.sampling_batch_info import SamplingFacts
from sglang.srt.sampling.verify_accept import BlockAccept, TreeAccept
from sglang.srt.sampling.verify_rows import VerifyRows
from sglang.srt.sampling.watermarking.config import (
    normalize_watermark_request,
    parse_watermark_key,
)
from sglang.srt.sampling.watermarking.gumbel.adapter import (
    GumbelEngine,
    GumbelPrefill,
    GumbelRows,
    build_prefill,
)
from sglang.srt.sampling.watermarking.gumbel.detector import hash_context
from sglang.srt.sampling.watermarking.gumbel.state import WatermarkState
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci

register_cuda_ci(est_time=10, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_amd_ci(
    est_time=20,
    stage="base-a-jit-kernel-unit",
    runner_config="amd",
    disabled="dspark non-block accept regressed on ROCm after 11-04, under investigation",
)

_FEATURES = SimpleNamespace(
    watermark_key="0123456789abcdef",
    watermark_context_window=2,
    watermark_default_enabled=True,
    watermark_enforce_all=False,
)


def _server_rows(batch_size, context_window, device="cuda"):
    return GumbelRows(
        keys=torch.full(
            (batch_size,),
            parse_watermark_key(_FEATURES.watermark_key),
            dtype=torch.int64,
            device=device,
        ),
        context_windows=torch.full(
            (batch_size,), context_window, dtype=torch.int32, device=device
        ),
        enabled=torch.ones(batch_size, dtype=torch.bool, device=device),
        candidates_host=[True] * batch_size,
    )


def _force(state, logits, req_pool_indices, sampling_info, rows):
    state.force(
        logits,
        req_pool_indices,
        sampling_info,
        rows.keys,
        rows.context_windows,
        rows.enabled,
    )


def test_repeated_context_and_greedy_bypass():
    device = "cuda"
    state = WatermarkState(
        max_num_reqs=2,
        context_window=2,
        max_contexts_per_req=8,
        device=device,
    )
    engine = GumbelEngine(state)
    req_pool_indices = torch.tensor([0, 1], device=device, dtype=torch.int32)
    sampling_info = SimpleNamespace(
        temperatures=torch.ones((2, 1), device=device),
        top_ks=torch.tensor([64, 1], device=device, dtype=torch.int32),
        top_ps=torch.ones(2, device=device),
        min_ps=torch.zeros(2, device=device),
        facts=SamplingFacts(max_top_k=64),
        watermark=_server_rows(2, 2),
    )

    def forward_batch(prefill=None):
        return SimpleNamespace(
            sampling_info=SimpleNamespace(
                **vars(sampling_info), watermark_prefill=prefill
            ),
            req_pool_indices=req_pool_indices,
        )

    first_logits = torch.zeros((2, 64), device=device)
    seed = GumbelPrefill(
        prompt_tails=[[10, 11], [20, 21]], histories=None, commit_rows=None
    )
    logprob_logits = engine.bind_sample(forward_batch(seed)).apply(
        first_logits, keep_logits=True
    )

    assert torch.equal(logprob_logits, torch.zeros_like(first_logits))
    assert torch.isfinite(first_logits[0]).sum().item() == 1
    assert torch.equal(first_logits[1], torch.zeros(64, device=device))
    assert state.num_watermarked_contexts.tolist() == [1, 0]

    # Row 0 samples 10 then 11, back to the context it was forced in.
    for token in (10, 11):
        engine.bind_sample(forward_batch()).commit(
            torch.tensor([token], device=device, dtype=torch.int32)
        )
    repeated_logits = torch.zeros((2, 64), device=device)
    engine.bind_sample(forward_batch()).apply(repeated_logits, keep_logits=False)

    assert torch.equal(repeated_logits, torch.zeros_like(repeated_logits))
    assert state.num_watermarked_contexts.tolist() == [1, 0]


def test_low_entropy_bypass_does_not_consume_context():
    state = WatermarkState(
        max_num_reqs=1,
        context_window=2,
        max_contexts_per_req=8,
        device="cuda",
        max_probability=0.5,
    )
    req_pool_indices = torch.tensor([0], device="cuda", dtype=torch.int32)
    state.init_from_prompt(req_pool_indices, [[10, 11]])
    sampling_info = SimpleNamespace(
        temperatures=torch.ones((1, 1), device="cuda"),
        top_ks=torch.tensor([2], device="cuda", dtype=torch.int32),
        top_ps=torch.ones(1, device="cuda"),
        min_ps=torch.zeros(1, device="cuda"),
        facts=SamplingFacts(max_top_k=2),
    )

    low_entropy_logits = torch.full((1, 64), -torch.inf, device="cuda")
    low_entropy_logits[0, :2] = torch.tensor([1.0, 0.0], device="cuda")
    original = low_entropy_logits.clone()
    rows = _server_rows(1, 2)
    _force(state, low_entropy_logits, req_pool_indices, sampling_info, rows)

    assert torch.equal(low_entropy_logits, original)
    assert state.num_watermarked_contexts[0].item() == 0

    boundary_logits = torch.full((1, 64), -torch.inf, device="cuda")
    boundary_logits[0, :2] = 0
    _force(state, boundary_logits, req_pool_indices, sampling_info, rows)

    assert torch.isfinite(boundary_logits).sum().item() == 1
    assert state.num_watermarked_contexts[0].item() == 1


def test_retracted_request_restores_context_history():
    device = "cuda"
    state = WatermarkState(
        max_num_reqs=2,
        context_window=2,
        max_contexts_per_req=8,
        device=device,
    )
    req_pool_indices = torch.tensor([1], device=device, dtype=torch.int32)
    request = SimpleNamespace(
        retracted_stain=True,
        origin_input_ids=[10, 11],
        output_ids=[10, 11],
        sampling_params=SimpleNamespace(
            watermark=normalize_watermark_request(
                {"enabled": True, "context_window": 2}
            ),
            top_k=64,
        ),
        extend_is_final=True,
        get_fill_ids=lambda: [10, 11, 10, 11],
    )
    prefill = build_prefill(_server_rows(1, 2), [request], 1, features=_FEATURES)
    prompt_tails, history = prefill.prompt_tails, prefill.histories
    assert prefill.commit_rows is None
    assert history is not None
    expected_hashes = {
        hash_context([10, 11]),
        hash_context([11, 10]),
    }
    assert {
        value if value >= 0 else value + 2**32 for value in history[0]
    } == expected_hashes
    state.init_from_prompt(req_pool_indices, prompt_tails, history)
    sampling_info = SimpleNamespace(
        temperatures=torch.ones((1, 1), device=device),
        top_ks=torch.tensor([64], device=device, dtype=torch.int32),
        top_ps=torch.ones(1, device=device),
        min_ps=torch.zeros(1, device=device),
        facts=SamplingFacts(max_top_k=64),
    )
    logits = torch.zeros((1, 64), device=device)
    _force(state, logits, req_pool_indices, sampling_info, _server_rows(1, 2))

    assert torch.equal(logits, torch.zeros_like(logits))
    assert state.num_watermarked_contexts[1].item() == 2


def _gumbel_state(state, slot):
    """The slot's state, its recorded contexts cut at their count."""
    count = state.num_watermarked_contexts[slot].item()
    return (
        state.token_ids[slot].tolist(),
        state.lengths[slot].item(),
        state.write_positions[slot].item(),
        state.watermarked_context_hashes[slot, :count].tolist(),
    )


def test_chunked_prefill_state_equals_a_single_seed_from_the_prompt():
    """A chunked prefill, with a decode row beside it, leaves the state that
    seeding once from the whole prompt and committing the first token does."""
    device = "cuda"
    states = [
        WatermarkState(
            max_num_reqs=2, context_window=2, max_contexts_per_req=8, device=device
        )
        for _ in range(2)
    ]
    for state in states:
        # Slot 0 holds a finished request's state; slot 1 decodes.
        state.init_from_prompt(
            torch.tensor([0, 1], device=device), [[30, 31], [20, 21]]
        )
    state, reference = states
    engine = GumbelEngine(state)
    rows = _server_rows(2, 2)
    sampling_info = dict(
        temperatures=torch.ones((2, 1), device=device),
        top_ks=torch.tensor([64, 64], device=device, dtype=torch.int32),
        top_ps=torch.ones(2, device=device),
        min_ps=torch.zeros(2, device=device),
        facts=SamplingFacts(max_top_k=64),
        watermark=rows,
    )
    prefilling = SimpleNamespace(
        retracted_stain=False, get_fill_ids=lambda: [10, 11, 12, 13]
    )
    req_pool_indices = torch.tensor([0, 1], device=device, dtype=torch.int32)
    torch.manual_seed(0)
    logits = torch.randn((2, 2, 64), device=device)
    token_ids = torch.tensor([[7, 8], [9, 10]], device=device, dtype=torch.int32)

    def step(i, extend_is_final):
        prefilling.extend_is_final = extend_is_final
        prefill = build_prefill(
            rows, [prefilling, SimpleNamespace()], 1, features=_FEATURES
        )
        sample = engine.bind_sample(
            SimpleNamespace(
                sampling_info=SimpleNamespace(
                    **sampling_info, watermark_prefill=prefill
                ),
                req_pool_indices=req_pool_indices,
            )
        )
        sample.apply(logits[i].clone(), keep_logits=False)
        sample.commit(token_ids[i])

    before = _gumbel_state(state, 0)
    step(0, False)  # a non-final chunk: row 0 drops its token
    assert _gumbel_state(state, 0)[:3] == before[:3]
    step(1, True)

    # The reference: row 1 decodes alone, then row 0 seeds once from its prompt.
    one_row = {
        name: value[1:] if isinstance(value, torch.Tensor) else value
        for name, value in sampling_info.items()
    }
    _force(
        reference,
        logits[0, 1:].clone(),
        req_pool_indices[1:],
        SimpleNamespace(**one_row),
        _server_rows(1, 2),
    )
    reference.append(req_pool_indices[1:], token_ids[0, 1:])
    reference.init_from_prompt(req_pool_indices[:1], [[12, 13]])
    _force(
        reference,
        logits[1].clone(),
        req_pool_indices,
        SimpleNamespace(**sampling_info),
        rows,
    )
    reference.append(req_pool_indices, token_ids[1])
    for slot in (0, 1):
        assert _gumbel_state(state, slot) == _gumbel_state(reference, slot)


def test_speculative_record_stops_at_context_capacity():
    state = WatermarkState(
        max_num_reqs=1,
        context_window=2,
        max_contexts_per_req=2,
        device="cuda",
    )
    state.num_watermarked_contexts[0] = 1
    state.watermarked_context_hashes[0, 0] = 10

    state.record_speculative(
        torch.tensor([0], dtype=torch.int32, device="cuda"),
        torch.tensor([20, 30, 40], dtype=torch.int64, device="cuda"),
        torch.ones(3, dtype=torch.bool, device="cuda"),
        torch.tensor([[0, 1, 2]], dtype=torch.int64, device="cuda"),
        torch.tensor([3], dtype=torch.int32, device="cuda"),
    )

    assert state.num_watermarked_contexts[0].item() == 2
    assert state.watermarked_context_hashes[0].tolist() == [10, 20]


def test_speculative_tree_paths_match_tensor_reference():
    draft_token_num = 4
    req_pool_indices = torch.tensor([1, 3], dtype=torch.int32, device="cuda")
    prompt_tails = [[10, 11, 12, 13], [20, 21, 22, 23]]
    states = [
        WatermarkState(
            max_num_reqs=4,
            context_window=4,
            max_contexts_per_req=16,
            key_b="fedcba9876543210",
            mixing_probability=0.5,
            device="cuda",
        )
        for _ in range(3)
    ]
    for state in states:
        state.init_from_prompt(req_pool_indices, prompt_tails)

    draft_tokens = torch.tensor(
        [[30, 31, 31, 33], [40, 41, 41, 43]],
        dtype=torch.int32,
        device="cuda",
    ).flatten()
    positions = torch.tensor(
        [[6, 7, 7, 8], [4, 5, 5, 6]], dtype=torch.int64, device="cuda"
    ).flatten()
    tree_rows = (
        (True, False, False, False),
        (True, True, False, False),
        (True, False, True, False),
        (True, True, False, True),
    )
    custom_mask = torch.tensor(
        [
            value
            for prefix_length in (6, 4)
            for row in tree_rows
            for value in (True,) * prefix_length + row
        ],
        dtype=torch.bool,
        device="cuda",
    )
    sampling_info = SimpleNamespace(
        temperatures=torch.tensor([[0.7], [1.3]], device="cuda"),
        top_ks=torch.tensor([20, 31], dtype=torch.int32, device="cuda"),
        top_ps=torch.tensor([0.95, 0.8], device="cuda"),
        min_ps=torch.tensor([0.0, 0.05], device="cuda"),
        facts=SamplingFacts(max_top_k=31),
    )
    keys = torch.tensor(
        [0x0123456789ABCDEF, 0x1111222233334444],
        dtype=torch.int64,
        device="cuda",
    )
    context_windows = torch.tensor([4, 3], dtype=torch.int32, device="cuda")
    watermark_enabled = torch.ones(2, dtype=torch.bool, device="cuda")
    logits = torch.randn(
        (8, 257), generator=torch.Generator("cuda").manual_seed(9), device="cuda"
    )
    reference_logits = logits.clone()
    contexts, context_lengths = states[0].speculative_contexts(
        req_pool_indices,
        draft_tokens,
        custom_mask,
        positions,
        draft_token_num,
        True,
        context_windows,
    )
    reference_hashes, reference_selected = states[0].force_speculative(
        reference_logits,
        req_pool_indices,
        contexts,
        context_lengths,
        sampling_info,
        draft_token_num,
        keys,
        watermark_enabled,
    )
    fused_logits = logits.clone()
    fused_hashes, fused_selected = states[1].force_speculative_from_tree(
        fused_logits,
        req_pool_indices,
        draft_tokens,
        custom_mask,
        positions,
        sampling_info,
        draft_token_num,
        True,
        keys,
        context_windows,
        watermark_enabled,
    )

    assert torch.equal(fused_hashes, reference_hashes)
    assert torch.equal(fused_selected, reference_selected)
    assert torch.equal(fused_logits, reference_logits)
    assert fused_selected.view(2, draft_token_num)[:, 1].all()
    assert fused_selected.view(2, draft_token_num)[:, 2].logical_not().all()

    rows = GumbelRows(
        keys=keys,
        context_windows=context_windows,
        enabled=watermark_enabled,
        candidates_host=[True, True],
    )
    verify = GumbelEngine(states[2]).bind_verify(rows)
    verify_logits = verify.apply(
        logits,
        sampling_info=sampling_info,
        req_pool_indices=req_pool_indices,
        verify_rows=VerifyRows(
            draft_tokens=draft_tokens.view(2, draft_token_num),
            positions=positions,
            # The tree of `tree_rows`: 0 -> 1 -> 3 and 0 -> 2.
            next_child=torch.tensor([[1, 3, -1, -1]] * 2, device="cuda"),
            next_sibling=torch.tensor([[-1, 2, -1, -1]] * 2, device="cuda"),
            custom_mask=custom_mask,
            full_mask=True,
        ),
        keep_logits=True,
    )
    assert torch.equal(verify_logits, reference_logits)
    assert torch.isfinite(logits).all()

    # Accepted paths 0 -> 1 -> 3 and 4 -> 5; row 1's 7 is past its length.
    accept_index = torch.tensor(
        [[0, 1, 3], [4, 5, 7]], dtype=torch.int32, device="cuda"
    )
    accept_lens = torch.tensor([3, 2], dtype=torch.int32, device="cuda")
    verify.commit(
        TreeAccept(
            tokens=draft_tokens, accept_lens=accept_lens, accept_index=accept_index
        )
    )
    states[0].record_speculative(
        req_pool_indices,
        reference_hashes,
        reference_selected,
        accept_index,
        accept_lens,
    )
    assert (states[2].num_watermarked_contexts[req_pool_indices] > 0).all()
    assert torch.equal(
        states[2].num_watermarked_contexts, states[0].num_watermarked_contexts
    )
    # Slots past each row's count are uninitialized (torch.empty).
    for row, count in enumerate(states[0].num_watermarked_contexts.tolist()):
        assert torch.equal(
            states[2].watermarked_context_hashes[row, :count],
            states[0].watermarked_context_hashes[row, :count],
        )


@pytest.mark.parametrize("block_verification", [False, True])
def test_dspark_chain_commits_non_speculative_contexts(block_verification):
    from sglang.kernels.ops.speculative.dspark.dspark_accept import AcceptSampling

    vocab_size = 64
    req_pool_indices = torch.tensor([0], dtype=torch.int32, device="cuda")
    sampling_info = SimpleNamespace(
        temperatures=torch.ones((1, 1), device="cuda"),
        top_ks=torch.tensor([vocab_size], dtype=torch.int32, device="cuda"),
        top_ps=torch.ones(1, device="cuda"),
        min_ps=torch.zeros(1, device="cuda"),
        facts=SamplingFacts(max_top_k=vocab_size),
    )
    states = [
        WatermarkState(
            max_num_reqs=1,
            context_window=2,
            max_contexts_per_req=8,
            device="cuda",
        )
        for _ in range(2)
    ]
    reference, state = states
    for each in states:
        each.init_from_prompt(req_pool_indices, [[10, 11]])
    logits = torch.randn(
        (4, vocab_size), generator=torch.Generator("cuda").manual_seed(3), device="cuda"
    )

    forced = []
    rows = _server_rows(1, 2)
    for row in range(2):
        row_logits = logits[row : row + 1].clone()
        _force(reference, row_logits, req_pool_indices, sampling_info, rows)
        forced.append(int(torch.isfinite(row_logits[0]).nonzero().item()))
        reference.append(
            req_pool_indices,
            torch.tensor([forced[-1]], dtype=torch.int32, device="cuda"),
        )

    chain_tokens = torch.tensor(
        [[11, forced[0], (forced[1] + 1) % vocab_size, 7]],
        dtype=torch.int64,
        device="cuda",
    )
    engine = GumbelEngine(state)
    verify = engine.bind_verify(rows)
    target_logits = verify.apply(
        logits.clone(),
        sampling_info=sampling_info,
        req_pool_indices=req_pool_indices,
        verify_rows=VerifyRows.block(
            chain_tokens, positions=torch.arange(4, device="cuda").view(1, 4)
        ),
        keep_logits=False,
    )
    draft_probs = torch.softmax(
        torch.randn(
            (1, 3, vocab_size),
            generator=torch.Generator("cuda").manual_seed(5),
            device="cuda",
        ),
        dim=-1,
    )
    correct_len, bonus, _ = AcceptSampling.execute(
        candidates=chain_tokens,
        target_logits=target_logits,
        draft_probs=draft_probs,
        sampling_info=sampling_info,
        draft_input=SimpleNamespace(max_top_k=None, uniform_top_k_value=None),
        gamma=3,
        verify_num_draft_tokens=4,
        block_verification=block_verification,
    )
    assert correct_len.tolist() == [1]
    assert bonus.tolist() == [forced[1]]

    accept_lens = torch.tensor([2], dtype=torch.int32, device="cuda")
    verify.commit(
        BlockAccept(
            num_correct_drafts=correct_len,
            bonus_tokens=bonus,
            accept_lens=accept_lens,
            tokens=torch.tensor(
                [[forced[0], forced[1], 0, 0]], dtype=torch.int64, device="cuda"
            ),
            new_seq_lens=2 + accept_lens,
        )
    )
    assert torch.equal(
        state.contexts_tail(req_pool_indices)[0],
        reference.contexts_tail(req_pool_indices)[0],
    )
    assert state.num_watermarked_contexts.tolist() == [2]
    assert torch.equal(
        state.watermarked_context_hashes[0, :2],
        reference.watermarked_context_hashes[0, :2],
    )


@pytest.mark.parametrize(
    ("max_top_k", "top_p", "min_p", "keep_logits", "strided"),
    [
        (64, 1.0, 0.0, True, False),
        (8, 0.9, 0.05, False, True),
    ],
)
def test_dflash_sampling_verify_commits_non_speculative_contexts(
    max_top_k, top_p, min_p, keep_logits, strided
):
    from sglang.srt.runtime_context import publish, reset_context
    from sglang.srt.server_args import ServerArgs
    from sglang.srt.speculative.dflash_utils import (
        block_accept_tokens,
        compute_dflash_sampling_correct_drafts_and_bonus,
        is_dflash_sampling_verify_available,
    )

    if not is_dflash_sampling_verify_available():
        pytest.skip("DFLASH sampling verification kernel is unavailable")

    publish(ServerArgs(model_path="dummy"), role="test")
    try:
        vocab_size = 64
        padded_vocab = 80 if strided else vocab_size
        req_pool_indices = torch.tensor([0, 1], dtype=torch.int32, device="cuda")
        sampling_info = SimpleNamespace(
            temperatures=torch.ones((2, 1), device="cuda"),
            top_ks=torch.tensor(
                [max_top_k, max_top_k], dtype=torch.int32, device="cuda"
            ),
            top_ps=torch.tensor([top_p, top_p], device="cuda"),
            min_ps=torch.tensor([min_p, min_p], device="cuda"),
            facts=SamplingFacts(
                need_top_k=max_top_k < vocab_size,
                need_top_p=top_p < 1.0,
                need_min_p=min_p > 0.0,
                max_top_k=max_top_k,
            ),
        )
        ref_sampling_info = SimpleNamespace(
            temperatures=sampling_info.temperatures[:1],
            top_ks=sampling_info.top_ks[:1],
            top_ps=sampling_info.top_ps[:1],
            min_ps=sampling_info.min_ps[:1],
            facts=sampling_info.facts,
        )
        states = [
            WatermarkState(
                max_num_reqs=2,
                context_window=2,
                max_contexts_per_req=8,
                device="cuda",
            )
            for _ in range(2)
        ]
        reference, state = states
        for each in states:
            each.init_from_prompt(req_pool_indices, [[10, 11], [20, 21]])

        gen = torch.Generator("cuda").manual_seed(11)
        round_storages = [
            torch.randn((8, padded_vocab), generator=gen, device="cuda")
            for _ in range(2)
        ]
        rows = GumbelRows(
            keys=torch.tensor(
                [parse_watermark_key("0123456789abcdef")] * 2,
                dtype=torch.int64,
                device="cuda",
            ),
            context_windows=torch.tensor([2, 2], dtype=torch.int32, device="cuda"),
            enabled=torch.tensor([True, False], dtype=torch.bool, device="cuda"),
            candidates_host=[True, False],
        )
        ref_rows = _server_rows(1, 2)
        prev_bonus = 11
        expected_contexts = 0

        for storage in round_storages:
            logits = storage[:, :vocab_size]
            original_storage = storage.clone()
            forced = []
            for row in range(2):
                row_logits = logits[row : row + 1].clone()
                _force(
                    reference,
                    row_logits,
                    req_pool_indices[:1],
                    ref_sampling_info,
                    ref_rows,
                )
                forced.append(int(torch.isfinite(row_logits[0]).nonzero().item()))
                reference.append(
                    req_pool_indices[:1],
                    torch.tensor([forced[-1]], dtype=torch.int32, device="cuda"),
                )
            expected_contexts += 2

            chain_tokens = torch.tensor(
                [
                    [prev_bonus, forced[0], (forced[1] + 1) % vocab_size, 7],
                    [21, 1, 2, 3],
                ],
                dtype=torch.int64,
                device="cuda",
            )
            verify = GumbelEngine(state).bind_verify(rows)
            target_logits = verify.apply(
                logits,
                sampling_info=sampling_info,
                req_pool_indices=req_pool_indices,
                verify_rows=VerifyRows.block(
                    chain_tokens,
                    positions=torch.arange(4, device="cuda").view(1, 4).expand(2, 4),
                ),
                keep_logits=keep_logits,
            )
            if keep_logits:
                assert torch.equal(logits, original_storage[:, :vocab_size])
            # Disabled neighbor request (rows 4..7) and padded columns stay untouched.
            assert torch.equal(target_logits[4:], original_storage[4:, :vocab_size])
            if strided:
                assert torch.equal(
                    storage[:, vocab_size:], original_storage[:, vocab_size:]
                )

            correct_len, bonus = compute_dflash_sampling_correct_drafts_and_bonus(
                candidates=chain_tokens,
                next_token_logits=target_logits,
                sampling_info=sampling_info,
                max_top_k=max_top_k if max_top_k < vocab_size else None,
                threshold_single=1.0,
                threshold_acc=1.0,
            )
            assert correct_len[0].item() == 1
            assert bonus[0].item() == forced[1]

            out_tokens, commit_lens = block_accept_tokens(
                chain_tokens, correct_len, bonus
            )
            verify.commit(
                BlockAccept(
                    tokens=out_tokens,
                    accept_lens=commit_lens,
                    num_correct_drafts=correct_len,
                    bonus_tokens=bonus,
                    new_seq_lens=2 + commit_lens,
                )
            )
            assert torch.equal(
                state.contexts_tail(req_pool_indices[:1])[0],
                reference.contexts_tail(req_pool_indices[:1])[0],
            )
            assert state.num_watermarked_contexts.tolist() == [expected_contexts, 0]
            assert torch.equal(
                state.watermarked_context_hashes[0, :expected_contexts],
                reference.watermarked_context_hashes[0, :expected_contexts],
            )
            prev_bonus = int(bonus[0].item())
    finally:
        reset_context()


@pytest.mark.parametrize("max_top_k", [8, 64])
def test_speculative_budget_and_entropy_gate_match_non_speculative(max_top_k):
    vocab_size = 64
    req_pool_indices = torch.tensor([0], dtype=torch.int32, device="cuda")
    sampling_info = SimpleNamespace(
        temperatures=torch.ones((1, 1), device="cuda"),
        top_ks=torch.tensor([max_top_k], dtype=torch.int32, device="cuda"),
        top_ps=torch.ones(1, device="cuda"),
        min_ps=torch.zeros(1, device="cuda"),
        facts=SamplingFacts(
            need_top_k=max_top_k < vocab_size,
            max_top_k=max_top_k,
        ),
    )
    rows = _server_rows(1, context_window=1)

    # Case 1: only one context slot remains before a 4-row chain.
    ref_budget = WatermarkState(
        max_num_reqs=1, context_window=1, max_contexts_per_req=2, device="cuda"
    )
    spec_budget = WatermarkState(
        max_num_reqs=1, context_window=1, max_contexts_per_req=2, device="cuda"
    )
    for st in (ref_budget, spec_budget):
        st.init_from_prompt(req_pool_indices, [[10]])
        st.watermarked_context_hashes[0, 0] = 999
        st.num_watermarked_contexts[0] = 1

    logits = torch.randn(
        (4, vocab_size),
        generator=torch.Generator("cuda").manual_seed(31),
        device="cuda",
    )
    draft_tokens = torch.tensor([[10, 11, 12, 13]], dtype=torch.int64, device="cuda")
    verify_budget = GumbelEngine(spec_budget).bind_verify(rows)
    spec_logits = verify_budget.apply(
        logits.clone(),
        sampling_info=sampling_info,
        req_pool_indices=req_pool_indices,
        verify_rows=VerifyRows.block(
            draft_tokens, positions=torch.arange(4, device="cuda").view(1, 4)
        ),
        keep_logits=False,
    )
    # Row 0 consumes the final slot; rows 1..3 remain unforced.
    assert int(torch.isfinite(spec_logits[0]).sum().item()) == 1
    for row in range(1, 4):
        assert torch.equal(spec_logits[row], logits[row])

    # Case 2: row 0 is skipped by max_probability=0.8; row 1 repeats the same
    # 1-token context with uniform logits and must still be forced.
    spec_gate = WatermarkState(
        max_num_reqs=1,
        context_window=1,
        max_contexts_per_req=8,
        max_probability=0.8,
        device="cuda",
    )
    spec_gate.init_from_prompt(req_pool_indices, [[10]])
    gate_logits = torch.zeros((4, vocab_size), dtype=torch.float32, device="cuda")
    gate_logits[0, 5] = 20.0  # concentrated (> 0.8), skipped by probability gate
    gate_draft = torch.tensor([[10, 10, 12, 13]], dtype=torch.int64, device="cuda")
    verify_gate = GumbelEngine(spec_gate).bind_verify(rows)
    gated_logits = verify_gate.apply(
        gate_logits.clone(),
        sampling_info=sampling_info,
        req_pool_indices=req_pool_indices,
        verify_rows=VerifyRows.block(
            gate_draft, positions=torch.arange(4, device="cuda").view(1, 4)
        ),
        keep_logits=False,
    )
    assert torch.equal(gated_logits[0], gate_logits[0])
    assert int(torch.isfinite(gated_logits[1]).sum().item()) == 1

    # Case 3: EAGLE tree with 2 remaining slots and two distinct sibling children
    # off root 0; sibling 1 must not consume sibling 2's per-path budget.
    tree_state = WatermarkState(
        max_num_reqs=1, context_window=1, max_contexts_per_req=2, device="cuda"
    )
    tree_state.init_from_prompt(req_pool_indices, [[10]])
    tree_mask = torch.tensor(
        [
            [True, False, False],
            [True, True, False],
            [True, False, True],
        ],
        dtype=torch.bool,
        device="cuda",
    ).flatten()
    tree_draft = torch.tensor([10, 11, 12], dtype=torch.int32, device="cuda")
    tree_pos = torch.tensor([1, 2, 2], dtype=torch.int64, device="cuda")
    tree_logits = torch.randn(
        (3, vocab_size),
        generator=torch.Generator("cuda").manual_seed(37),
        device="cuda",
    )
    verify_tree = GumbelEngine(tree_state).bind_verify(rows)
    tree_out = verify_tree.apply(
        tree_logits.clone(),
        sampling_info=sampling_info,
        req_pool_indices=req_pool_indices,
        verify_rows=VerifyRows(
            draft_tokens=tree_draft.view(1, 3),
            positions=tree_pos,
            next_child=torch.tensor([[1, -1, -1]], device="cuda"),
            next_sibling=torch.tensor([[-1, 2, -1]], device="cuda"),
            custom_mask=tree_mask,
            full_mask=False,
        ),
        keep_logits=False,
    )
    assert [int(torch.isfinite(tree_out[i]).sum().item()) for i in range(3)] == [
        1,
        1,
        1,
    ]


def test_chain_commit_matches_explicit_accept_index():
    draft_token_num = 4
    req_pool_indices = torch.tensor([2, 0], dtype=torch.int32, device="cuda")
    sampling_info = SimpleNamespace(
        temperatures=torch.ones((2, 1), device="cuda"),
        top_ks=torch.tensor([64, 64], dtype=torch.int32, device="cuda"),
        top_ps=torch.ones(2, device="cuda"),
        min_ps=torch.zeros(2, device="cuda"),
        facts=SamplingFacts(max_top_k=64),
    )
    draft_tokens = torch.tensor(
        [[30, 31, 32, 33], [40, 41, 42, 43]], dtype=torch.int64, device="cuda"
    )
    logits = torch.randn(
        (2 * draft_token_num, 64),
        generator=torch.Generator("cuda").manual_seed(7),
        device="cuda",
    )
    rows = _server_rows(2, 2)
    states = []
    for accept_index in (
        None,
        torch.arange(2 * draft_token_num, dtype=torch.int32, device="cuda").view(
            2, draft_token_num
        ),
    ):
        state = WatermarkState(
            max_num_reqs=3, context_window=2, max_contexts_per_req=8, device="cuda"
        )
        state.init_from_prompt(req_pool_indices, [[10, 11], [20, 21]])
        verify = GumbelEngine(state).bind_verify(rows)
        verify.apply(
            logits.clone(),
            sampling_info=sampling_info,
            req_pool_indices=req_pool_indices,
            verify_rows=VerifyRows.block(
                draft_tokens, positions=torch.arange(2, 6, device="cuda").repeat(2, 1)
            ),
            keep_logits=False,
        )
        accept_lens = torch.tensor([3, 2], dtype=torch.int32, device="cuda")
        if accept_index is None:
            accept = BlockAccept(
                num_correct_drafts=accept_lens - 1,
                bonus_tokens=torch.tensor([32, 41], device="cuda"),
                accept_lens=accept_lens,
                tokens=draft_tokens,
                new_seq_lens=2 + accept_lens,
            )
        else:
            accept = TreeAccept(
                tokens=draft_tokens.view(-1),
                accept_lens=accept_lens,
                accept_index=accept_index,
            )
        verify.commit(accept)
        states.append(state)

    for chain, indexed in zip(
        states[0].contexts_tail(req_pool_indices),
        states[1].contexts_tail(req_pool_indices),
    ):
        assert torch.equal(chain, indexed)
    counts = states[1].num_watermarked_contexts.tolist()
    assert counts == [2, 0, 3]
    assert states[0].num_watermarked_contexts.tolist() == counts
    for row, count in enumerate(counts):
        assert torch.equal(
            states[0].watermarked_context_hashes[row, :count],
            states[1].watermarked_context_hashes[row, :count],
        )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
