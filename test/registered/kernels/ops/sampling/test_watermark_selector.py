import sys

import pytest
import torch

from sglang.kernels.ops.sampling.textseal_selector import (
    can_use_finite_topk_watermark,
    force_watermark_tokens_triton,
    prepare_watermark_contexts_triton,
)
from sglang.srt.sampling.watermarking.gumbel.algorithm import (
    _truncate_probabilities,
    _watermark_hash32_torch,
    hash_contexts,
    select_watermark_tokens_torch,
)
from sglang.srt.sampling.watermarking.gumbel.state import WatermarkState
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci

register_cuda_ci(est_time=15, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_amd_ci(est_time=25, stage="base-a-jit-kernel-unit", runner_config="amd")


def test_hash_near_uint32_max_does_not_override_probability():
    vocab_size = 149050
    probabilities = torch.zeros((1, vocab_size), dtype=torch.float32)
    probabilities[0, 0] = 1.0 - 1e-9
    probabilities[0, 149049] = 1e-9
    context_hashes = torch.tensor([704711416], dtype=torch.int64)
    keys = torch.tensor([120], dtype=torch.int64)
    boundary_hash = _watermark_hash32_torch(
        keys, context_hashes, torch.tensor([149049])
    ).item()

    assert boundary_hash >= (1 << 32) - 128
    assert (
        select_watermark_tokens_torch(probabilities, context_hashes, keys).item() == 0
    )

    logits = probabilities.log().cuda()
    expected_logits = torch.full_like(logits, -torch.inf)
    expected_logits[0, 0] = 0.0
    temperatures = torch.ones((1, 1), device="cuda")
    top_ks = torch.tensor([2], dtype=torch.int32, device="cuda")
    top_ps = torch.ones(1, device="cuda")
    min_ps = torch.zeros(1, device="cuda")
    eligible = torch.ones(1, dtype=torch.bool, device="cuda")

    for max_top_k in (2, None):
        actual_logits = logits.clone()
        selected = force_watermark_tokens_triton(
            actual_logits,
            context_hashes.cuda(),
            eligible,
            temperatures,
            top_ks,
            top_ps,
            min_ps,
            keys.cuda(),
            max_top_k=max_top_k,
        )

        assert selected.item() == 0
        assert torch.equal(actual_logits, expected_logits)


@pytest.mark.parametrize(
    ("dtype", "vocab_size", "dual_key"),
    [
        (torch.bfloat16, 8192, False),
        (torch.bfloat16, 8193, False),
        (torch.bfloat16, 151936, False),
        (torch.float32, 16397, False),
        (torch.float16, 16397, True),
    ],
)
def test_fused_force_matches_torch_truncation(dtype, vocab_size, dual_key):
    generator = torch.Generator(device="cuda").manual_seed(7)
    logits = torch.randn((5, vocab_size), generator=generator, device="cuda").to(dtype)
    temperatures = torch.tensor([[0.7], [1.0], [1.3], [0.9], [1.1]], device="cuda")
    top_ks = torch.tensor(
        [1, 7, min(100, vocab_size), vocab_size, vocab_size],
        dtype=torch.int32,
        device="cuda",
    )
    top_ps = torch.tensor([1.0, 0.95, 0.5, 0.01, 1.0], device="cuda")
    min_ps = torch.tensor([0.0, 0.0, 0.05, 0.0, 0.2], device="cuda")
    context_hashes = torch.tensor(
        [0, 1, 2**31 - 1, 2**32 - 1, 1145416960],
        dtype=torch.int64,
        device="cuda",
    )
    keys = torch.tensor(
        [0, 1, -1, -(2**63), 0x0123456789ABCDEF],
        dtype=torch.int64,
        device="cuda",
    )
    keys_b = torch.tensor(
        [1, -1, 0, 0x1111222233334444, -(2**63)],
        dtype=torch.int64,
        device="cuda",
    )
    mixing_thresholds = torch.tensor(
        [1, 1 << 30, 1 << 31, 3 << 30, (1 << 32) - 1],
        dtype=torch.int64,
        device="cuda",
    )
    eligible = torch.tensor([False, True, True, True, True], device="cuda")

    expected_logits = logits.clone()
    probabilities = _truncate_probabilities(
        expected_logits, temperatures, top_ks, top_ps, min_ps
    )
    rows = eligible.nonzero(as_tuple=True)[0]
    expected = torch.full((5,), -1, dtype=torch.int64, device="cuda")
    expected[rows] = select_watermark_tokens_torch(
        probabilities[rows].float(),
        context_hashes[rows],
        keys[rows],
        keys_b[rows] if dual_key else None,
        mixing_thresholds[rows] if dual_key else None,
    )
    expected_logits[rows] = -torch.inf
    expected_logits[rows, expected[rows]] = 0.0

    actual_logits = logits.clone()
    actual = force_watermark_tokens_triton(
        actual_logits,
        context_hashes,
        eligible,
        temperatures,
        top_ks,
        top_ps,
        min_ps,
        keys,
        keys_b if dual_key else None,
        mixing_thresholds if dual_key else None,
    )

    assert torch.equal(actual.to(torch.int64), expected)
    assert torch.equal(actual_logits, expected_logits)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("max_probability", [0.7, 1.0])
def test_finite_top_k_fast_path_matches_sort_with_ties(dtype, max_probability):
    vocab_size = 8193
    token_ids = torch.arange(vocab_size, device="cuda", dtype=torch.float32)
    logits = torch.stack(
        (
            torch.zeros_like(token_ids),
            token_ids.remainder(5),
            torch.round(torch.sin(token_ids) * 8),
            torch.where(token_ids < 5, torch.ones_like(token_ids), -torch.inf),
        )
    ).to(dtype)
    temperatures = torch.tensor([[0.7], [1.0], [1.3], [0.9]], device="cuda")
    top_ks = torch.tensor([2, 7, 20, 64], dtype=torch.int32, device="cuda")
    top_ps = torch.tensor([1.0, 0.95, 0.5, 1.0], device="cuda")
    min_ps = torch.tensor([0.0, 0.0, 0.05, 0.2], device="cuda")
    context_hashes = torch.tensor(
        [0, 1, 2**32 - 1, 1145416960], dtype=torch.int64, device="cuda"
    )
    keys = torch.tensor(
        [0, 1, -1, 0x0123456789ABCDEF], dtype=torch.int64, device="cuda"
    )
    eligible = torch.ones(4, dtype=torch.bool, device="cuda")

    sort_logits = logits.clone()
    sort_selected = force_watermark_tokens_triton(
        sort_logits,
        context_hashes,
        eligible,
        temperatures,
        top_ks,
        top_ps,
        min_ps,
        keys,
        max_probability=max_probability,
    )
    fast_logits = logits.clone()
    fast_selected = force_watermark_tokens_triton(
        fast_logits,
        context_hashes,
        eligible,
        temperatures,
        top_ks,
        top_ps,
        min_ps,
        keys,
        max_top_k=64,
        max_probability=max_probability,
    )

    assert torch.equal(fast_selected, sort_selected)
    assert torch.equal(fast_logits, sort_logits)

    keys_b = torch.tensor(
        [1, -1, 0x1111222233334444, -(2**63)], dtype=torch.int64, device="cuda"
    )
    mixing_thresholds = torch.tensor(
        [1, 1 << 30, 1 << 31, (1 << 32) - 1],
        dtype=torch.int64,
        device="cuda",
    )
    dual_sort_logits = logits.clone()
    dual_sort_selected = force_watermark_tokens_triton(
        dual_sort_logits,
        context_hashes,
        eligible,
        temperatures,
        top_ks,
        top_ps,
        min_ps,
        keys,
        keys_b,
        mixing_thresholds,
        max_probability=max_probability,
    )
    dual_fast_logits = logits.clone()
    dual_fast_selected = force_watermark_tokens_triton(
        dual_fast_logits,
        context_hashes,
        eligible,
        temperatures,
        top_ks,
        top_ps,
        min_ps,
        keys,
        keys_b,
        mixing_thresholds,
        max_top_k=64,
        max_probability=max_probability,
    )

    assert torch.equal(dual_fast_selected, dual_sort_selected)
    assert torch.equal(dual_fast_logits, dual_sort_logits)


@pytest.mark.parametrize("max_top_k", [8191, 8192])
def test_finite_top_k_boundary_matches_sort_with_ties(max_top_k):
    vocab_size = 8193
    token_ids = torch.arange(vocab_size, device="cuda", dtype=torch.float32)
    logits = torch.stack((torch.zeros_like(token_ids), token_ids.remainder(7))).to(
        torch.bfloat16
    )
    temperatures = torch.tensor([[0.7], [1.3]], device="cuda")
    top_ks = torch.full((2,), max_top_k, dtype=torch.int32, device="cuda")
    top_ps = torch.tensor([0.95, 0.5], device="cuda")
    min_ps = torch.tensor([0.0, 0.05], device="cuda")
    context_hashes = torch.tensor([1, 1145416960], dtype=torch.int64, device="cuda")
    keys = torch.tensor([1, 0x0123456789ABCDEF], dtype=torch.int64, device="cuda")
    eligible = torch.ones(2, dtype=torch.bool, device="cuda")

    assert can_use_finite_topk_watermark(max_top_k, vocab_size)
    assert not can_use_finite_topk_watermark(8193, 8194)

    sort_logits = logits.clone()
    sort_selected = force_watermark_tokens_triton(
        sort_logits,
        context_hashes,
        eligible,
        temperatures,
        top_ks,
        top_ps,
        min_ps,
        keys,
    )
    fast_logits = logits.clone()
    fast_selected = force_watermark_tokens_triton(
        fast_logits,
        context_hashes,
        eligible,
        temperatures,
        top_ks,
        top_ps,
        min_ps,
        keys,
        max_top_k=max_top_k,
    )

    assert torch.equal(fast_selected, sort_selected)
    assert torch.equal(fast_logits, sort_logits)


def test_fused_context_state_matches_torch():
    max_contexts = 2048
    reference = WatermarkState(
        max_num_reqs=8,
        context_window=4,
        max_contexts_per_req=max_contexts,
        device="cuda",
    )
    actual = WatermarkState(
        max_num_reqs=8,
        context_window=4,
        max_contexts_per_req=max_contexts,
        device="cuda",
    )
    req_pool_indices = torch.tensor([1, 3, 5, 7], dtype=torch.int32, device="cuda")
    tails = [[10, 11, 12, 13], [20, 21], [30, 31, 32, 33], [40, 41, 42]]
    reference.init_from_prompt(req_pool_indices, tails)
    actual.init_from_prompt(req_pool_indices, tails)
    counts = torch.tensor([0, 1, 1025, 1500], dtype=torch.int32, device="cuda")
    reference.num_watermarked_contexts[req_pool_indices.long()] = counts
    actual.num_watermarked_contexts.copy_(reference.num_watermarked_contexts)
    generator = torch.Generator(device="cuda").manual_seed(9)
    history = torch.randint(
        -(2**31),
        2**31 - 1,
        reference.watermarked_context_hashes.shape,
        dtype=torch.int32,
        device="cuda",
        generator=generator,
    )
    reference.watermarked_context_hashes.copy_(history)
    actual.watermarked_context_hashes.copy_(history)
    context_windows = torch.tensor([4, 1, 3, 2], dtype=torch.int32, device="cuda")
    watermark_enabled = torch.tensor([True, True, True, True], device="cuda")
    top_ks = torch.tensor([64, 64, 64, 1], dtype=torch.int32, device="cuda")

    contexts, context_lengths = reference.contexts_tail(
        req_pool_indices, context_windows
    )
    expected_hashes = hash_contexts(contexts, context_lengths)
    reference.watermarked_context_hashes[req_pool_indices[1], 0] = expected_hashes[
        1
    ].to(torch.int32)
    reference.watermarked_context_hashes[req_pool_indices[2], 1024] = expected_hashes[
        2
    ].to(torch.int32)
    actual.watermarked_context_hashes.copy_(reference.watermarked_context_hashes)
    initial_counts = reference.num_watermarked_contexts.clone()
    expected_eligible = reference._new_context_mask(
        req_pool_indices,
        expected_hashes,
        watermark_enabled & (top_ks > 1) & (context_lengths > 0),
    )
    reference._record_contexts(req_pool_indices, expected_hashes, expected_eligible)

    actual_hashes = torch.empty(4, dtype=torch.int64, device="cuda")
    actual_eligible = torch.empty(4, dtype=torch.bool, device="cuda")
    prepare_watermark_contexts_triton(
        actual.token_ids,
        actual.lengths,
        actual.write_positions,
        actual.watermarked_context_hashes,
        actual.num_watermarked_contexts,
        req_pool_indices,
        context_windows,
        watermark_enabled,
        top_ks,
        actual_hashes,
        actual_eligible,
    )

    torch.testing.assert_close(actual_hashes, expected_hashes)
    torch.testing.assert_close(actual_eligible, expected_eligible)
    torch.testing.assert_close(
        actual.num_watermarked_contexts, reference.num_watermarked_contexts
    )
    for row, pool_index in enumerate(req_pool_indices.tolist()):
        if expected_eligible[row]:
            position = initial_counts[pool_index]
            assert (
                actual.watermarked_context_hashes[pool_index, position]
                == reference.watermarked_context_hashes[pool_index, position]
            )


@pytest.mark.parametrize("max_top_k", [8, None])
def test_strided_padded_logits_do_not_overwrite_neighbor_rows(max_top_k):
    vocab_size = 100
    padded_vocab = 128
    generator = torch.Generator(device="cuda").manual_seed(23)
    storage = torch.randn((3, padded_vocab), generator=generator, device="cuda")
    original_storage = storage.clone()
    logits = storage[:, :vocab_size]
    assert not logits.is_contiguous()
    assert logits.stride(0) == padded_vocab

    temperatures = torch.ones((3, 1), device="cuda")
    top_ks = torch.full((3,), max_top_k or vocab_size, dtype=torch.int32, device="cuda")
    top_ps = torch.ones(3, device="cuda")
    min_ps = torch.zeros(3, device="cuda")
    context_hashes = torch.tensor([11, 22, 33], dtype=torch.int64, device="cuda")
    keys = torch.full((3,), 0x0123456789ABCDEF, dtype=torch.int64, device="cuda")
    eligible = torch.tensor([True, False, True], device="cuda")

    contiguous_logits = logits.clone()
    expected = force_watermark_tokens_triton(
        contiguous_logits,
        context_hashes,
        eligible,
        temperatures,
        top_ks,
        top_ps,
        min_ps,
        keys,
        max_top_k=max_top_k,
    )
    actual = force_watermark_tokens_triton(
        logits,
        context_hashes,
        eligible,
        temperatures,
        top_ks,
        top_ps,
        min_ps,
        keys,
        max_top_k=max_top_k,
    )

    assert torch.equal(actual, expected)
    assert torch.equal(logits, contiguous_logits)
    # Disabled middle row and padded tail columns stay untouched.
    assert torch.equal(logits[1], original_storage[1, :vocab_size])
    assert torch.equal(storage[:, vocab_size:], original_storage[:, vocab_size:])


@pytest.mark.parametrize("max_top_k", [8, None])
def test_empty_support_all_neginf_does_not_force_token_zero(max_top_k):
    vocab_size = 64
    logits = torch.full((2, vocab_size), -torch.inf, dtype=torch.float32, device="cuda")
    logits[1] = torch.linspace(-1.0, 1.0, vocab_size, device="cuda")
    original_row0 = logits[0].clone()
    temperatures = torch.ones((2, 1), device="cuda")
    top_ks = torch.full((2,), max_top_k or vocab_size, dtype=torch.int32, device="cuda")
    top_ps = torch.ones(2, device="cuda")
    min_ps = torch.zeros(2, device="cuda")
    context_hashes = torch.tensor([101, 202], dtype=torch.int64, device="cuda")
    keys = torch.full((2,), 0x0123456789ABCDEF, dtype=torch.int64, device="cuda")
    eligible = torch.tensor([True, True], device="cuda")

    selected = force_watermark_tokens_triton(
        logits,
        context_hashes,
        eligible,
        temperatures,
        top_ks,
        top_ps,
        min_ps,
        keys,
        max_top_k=max_top_k,
    )

    assert selected[0].item() == -1
    assert torch.equal(logits[0], original_row0)
    assert selected[1].item() >= 0
    assert torch.isfinite(logits[1]).nonzero().item() == selected[1].item()


def test_dspark_split_accept_emits_forced_watermark_token():
    from sglang.kernels.ops.speculative.dspark.dspark_accept_split import (
        chain_speculative_sampling_split,
    )

    vocab_size = 512
    forced_0, forced_1 = 17, 305
    logits = torch.full((4, vocab_size), -torch.inf, dtype=torch.float32, device="cuda")
    logits[0, forced_0] = 0.0
    logits[1, forced_1] = 0.0
    logits[2, 5] = 0.0
    logits[3, 6] = 0.0

    candidates = torch.tensor(
        [[11, forced_0, (forced_1 + 1) % vocab_size, 7]],
        dtype=torch.int64,
        device="cuda",
    )
    retrieve_index = torch.arange(4, dtype=torch.int32, device="cuda").view(1, 4)
    predicts = torch.full((4,), -1, dtype=torch.int32, device="cuda")
    accept_index = torch.full((1, 4), -1, dtype=torch.int32, device="cuda")
    accept_token_num = torch.zeros(1, dtype=torch.int32, device="cuda")
    draft_probs = torch.full(
        (1, 3, vocab_size), 1.0 / vocab_size, dtype=torch.float32, device="cuda"
    )
    chain_speculative_sampling_split(
        predicts=predicts,
        accept_index=accept_index,
        accept_token_num=accept_token_num,
        candidates=candidates,
        retrive_index=retrieve_index,
        uniform_samples=torch.full((1, 3), 0.5, dtype=torch.float32, device="cuda"),
        uniform_samples_for_final_sampling=torch.full(
            (1,), 0.5, dtype=torch.float32, device="cuda"
        ),
        target_logits=logits,
        temperatures=torch.ones((1, 1), dtype=torch.float32, device="cuda"),
        draft_probs=draft_probs,
    )
    assert accept_token_num.tolist() == [1]
    assert predicts[0].item() == forced_0
    assert predicts[1].item() == forced_1


@pytest.mark.parametrize("max_top_k", [8, None])
def test_chunked_batch_exceeding_chunk_rows_matches_cpu_reference(max_top_k):
    from sglang.kernels.ops.sampling.textseal_selector import (
        watermark_full_sort_chunk_rows,
    )

    draft_token_num = 4
    chunk_rows = watermark_full_sort_chunk_rows(draft_token_num)
    num_reqs = (chunk_rows // draft_token_num) + 3
    num_rows = num_reqs * draft_token_num
    vocab_size = 64
    padded_vocab = 80
    gen = torch.Generator(device="cuda").manual_seed(123)
    storage = torch.randn((num_rows, padded_vocab), generator=gen, device="cuda")
    logits = storage[:, :vocab_size]
    logits_ref = logits.cpu().clone()
    pad_before = storage[:, vocab_size:].clone()

    temperatures = torch.ones((num_rows, 1), device="cuda")
    top_ks = torch.full(
        (num_rows,), max_top_k or vocab_size, dtype=torch.int32, device="cuda"
    )
    top_ps = torch.full((num_rows,), 0.95, device="cuda")
    min_ps = torch.zeros(num_rows, device="cuda")
    context_hashes = torch.arange(100, 100 + num_rows, dtype=torch.int64, device="cuda")
    keys = torch.full((num_rows,), 0x0123456789ABCDEF, dtype=torch.int64, device="cuda")
    eligible = torch.ones(num_rows, dtype=torch.bool, device="cuda")
    req_pool_indices = torch.arange(num_reqs, dtype=torch.int32, device="cuda")
    num_watermarked_contexts = torch.zeros(num_reqs, dtype=torch.int32, device="cuda")
    tree_mask = (
        torch.tril(
            torch.ones(
                (draft_token_num, draft_token_num), dtype=torch.bool, device="cuda"
            )
        )
        .unsqueeze(0)
        .expand(num_reqs, -1, -1)
        .contiguous()
    )

    selected = force_watermark_tokens_triton(
        logits,
        context_hashes,
        eligible,
        temperatures,
        top_ks,
        top_ps,
        min_ps,
        keys,
        max_top_k=max_top_k,
        max_probability=0.99,
        draft_token_num=draft_token_num,
        req_pool_indices=req_pool_indices,
        num_watermarked_contexts=num_watermarked_contexts,
        max_contexts_per_req=2,
        tree_mask=tree_mask,
    )

    # First 2 rows of each 4-row request are admitted; trailing 2 stay untouched.
    selected_2d = selected.view(num_reqs, draft_token_num).cpu()
    assert (selected_2d[:, :2] >= 0).all()
    assert (selected_2d[:, 2:] == -1).all()
    assert torch.equal(storage[:, vocab_size:], pad_before)

    expected_probs = _truncate_probabilities(
        logits_ref,
        temperatures.cpu(),
        top_ks.cpu(),
        top_ps.cpu(),
        min_ps.cpu(),
    )
    expected_ids = select_watermark_tokens_torch(
        expected_probs, context_hashes.cpu(), keys.cpu()
    ).view(num_reqs, draft_token_num)
    assert torch.equal(selected_2d[:, :2], expected_ids[:, :2])


@pytest.mark.parametrize("full_mask", [False, True])
def test_chunked_speculative_fast_topk_matches_cpu_reference(full_mask):
    from sglang.kernels.ops.sampling.textseal_selector import (
        force_speculative_watermark_tokens_triton,
        watermark_full_sort_chunk_rows,
    )

    draft_token_num = 4
    chunk_rows = watermark_full_sort_chunk_rows(draft_token_num)
    num_reqs = (chunk_rows // draft_token_num) + 3
    num_rows = num_reqs * draft_token_num
    vocab_size = 64
    max_top_k = 8
    gen = torch.Generator(device="cuda").manual_seed(321)
    logits = torch.randn((num_rows, vocab_size), generator=gen, device="cuda")
    logits_ref = logits.cpu().clone()

    temperatures = torch.ones((num_reqs, 1), device="cuda")
    top_ks = torch.full((num_reqs,), max_top_k, dtype=torch.int32, device="cuda")
    top_ps = torch.full((num_reqs,), 0.95, device="cuda")
    min_ps = torch.zeros(num_reqs, device="cuda")
    context_hashes = torch.arange(500, 500 + num_rows, dtype=torch.int64, device="cuda")
    keys = torch.full((num_reqs,), 0x0123456789ABCDEF, dtype=torch.int64, device="cuda")
    eligible = torch.ones(num_rows, dtype=torch.bool, device="cuda")
    req_pool_indices = torch.arange(num_reqs, dtype=torch.int32, device="cuda")
    num_watermarked_contexts = torch.zeros(num_reqs, dtype=torch.int32, device="cuda")
    out_ids = torch.full((num_rows,), -1, dtype=torch.int32, device="cuda")

    # Branching tree: root 0 -> siblings 1 and 2, plus child 3 under 1.
    # With max_contexts_per_req=2, sibling branches (0,1) and (0,2) both fit
    # while grandchild 3 exceeds path budget 2 (admitted: 0, 1, 2; rejected: 3).
    base_tree = torch.tensor(
        [
            [True, False, False, False],
            [True, True, False, False],
            [True, False, True, False],
            [True, True, False, True],
        ],
        dtype=torch.bool,
        device="cuda",
    )
    if full_mask:
        prefix_lens = [3 + (r % 5) for r in range(num_reqs)]
        positions = torch.cat(
            [
                torch.arange(p, p + draft_token_num, dtype=torch.int64, device="cuda")
                for p in prefix_lens
            ]
        )
        mask_parts = []
        for p in prefix_lens:
            prefix_part = torch.ones(
                (draft_token_num, p), dtype=torch.bool, device="cuda"
            )
            mask_parts.append(torch.cat([prefix_part, base_tree], dim=1).reshape(-1))
        custom_mask = torch.cat(mask_parts)
    else:
        positions = None
        custom_mask = base_tree.unsqueeze(0).expand(num_reqs, -1, -1).reshape(-1)

    selected = force_speculative_watermark_tokens_triton(
        logits,
        context_hashes,
        eligible,
        temperatures,
        top_ks,
        top_ps,
        min_ps,
        keys,
        None,
        None,
        draft_token_num,
        max_top_k,
        out_ids,
        max_probability=0.99,
        req_pool_indices=req_pool_indices,
        num_watermarked_contexts=num_watermarked_contexts,
        max_contexts_per_req=2,
        custom_mask=custom_mask,
        positions=positions,
        full_mask=full_mask,
    )

    selected_2d = selected.view(num_reqs, draft_token_num).cpu()
    assert (selected_2d[:, :3] >= 0).all()
    assert (selected_2d[:, 3] == -1).all()
    expected_probs = _truncate_probabilities(
        logits_ref,
        temperatures.cpu().repeat_interleave(draft_token_num, dim=0),
        top_ks.cpu().repeat_interleave(draft_token_num),
        top_ps.cpu().repeat_interleave(draft_token_num),
        min_ps.cpu().repeat_interleave(draft_token_num),
    )
    expected_ids = select_watermark_tokens_torch(
        expected_probs,
        context_hashes.cpu(),
        keys.cpu().repeat_interleave(draft_token_num),
    ).view(num_reqs, draft_token_num)
    assert torch.equal(selected_2d[:, :3], expected_ids[:, :3])


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
