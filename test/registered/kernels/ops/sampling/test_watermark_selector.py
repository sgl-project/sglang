import sys

import pytest
import torch

from sglang.kernels.ops.sampling.textseal_selector import (
    can_use_finite_topk_watermark,
    force_watermark_tokens_sort_free_triton,
    force_watermark_tokens_triton,
    prepare_watermark_contexts_triton,
)
from sglang.srt.layers.sampling_renorm import top_p_renorm_prob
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


@pytest.mark.parametrize(
    ("dtype", "vocab_size", "dual_key", "rows_per_config"),
    [
        (torch.bfloat16, 8192, False, 1),
        (torch.float32, 16397, False, 3),
        (torch.float16, 151936, True, 1),
        (torch.float32, 16397, True, 3),
    ],
)
def test_sort_free_force_matches_torch_on_support(
    dtype, vocab_size, dual_key, rows_per_config
):
    num_configs = 2
    num_rows = num_configs * rows_per_config
    generator = torch.Generator(device="cuda").manual_seed(11)
    logits = torch.randn((num_rows, vocab_size), generator=generator, device="cuda").to(
        dtype
    )
    probabilities = torch.softmax(logits.float(), dim=-1)
    keep = torch.rand(
        (num_rows, vocab_size), generator=generator, device="cuda"
    ) < torch.linspace(0.001, 1.0, num_rows, device="cuda").view(-1, 1)
    keep[:, 0] = True
    support = torch.where(keep, probabilities, 0.0)
    support /= support.sum(dim=-1, keepdim=True)
    context_hashes = torch.randint(
        0, 2**32, (num_rows,), generator=generator, device="cuda"
    )
    keys = torch.tensor([1, 0x0123456789ABCDEF], dtype=torch.int64, device="cuda")
    keys_b = torch.tensor([-1, -(2**63)], dtype=torch.int64, device="cuda")
    mixing_thresholds = torch.tensor(
        [1 << 31, (1 << 32) - 1], dtype=torch.int64, device="cuda"
    )
    eligible = torch.ones(num_rows, dtype=torch.bool, device="cuda")
    eligible[-1] = False

    rows = eligible.nonzero(as_tuple=True)[0]
    expected = torch.full((num_rows,), -1, dtype=torch.int64, device="cuda")
    config_rows = rows // rows_per_config
    expected[rows] = select_watermark_tokens_torch(
        support[rows],
        context_hashes[rows],
        keys[config_rows],
        keys_b[config_rows] if dual_key else None,
        mixing_thresholds[config_rows] if dual_key else None,
    )
    expected_logits = logits.clone()
    expected_logits[rows] = -torch.inf
    expected_logits[rows, expected[rows]] = 0.0

    actual_logits = logits.clone()
    actual = force_watermark_tokens_sort_free_triton(
        actual_logits,
        support,
        context_hashes,
        eligible,
        keys,
        keys_b if dual_key else None,
        mixing_thresholds if dual_key else None,
        rows_per_config=rows_per_config,
    )

    assert torch.equal(actual.to(torch.int64), expected)
    assert torch.equal(actual_logits, expected_logits)


@pytest.mark.parametrize("vocab_size", [4096, 151936])
@pytest.mark.parametrize("top_p", [0.5, 0.9, 0.99])
def test_top_p_support_matches_sorted_cumsum_outside_rounding(vocab_size, top_p):
    # The sort-free selector takes top-p from the sampler's renorm, which keeps
    # every token at or above a pivot. Away from fp32 rounding at the cutoff it
    # must keep exactly the tokens the sorted cumulative sum keeps.
    generator = torch.Generator(device="cuda").manual_seed(5)
    scales = torch.tensor([[0.5], [2.0], [4.0], [8.0]], device="cuda")
    logits = torch.randn((4, vocab_size), generator=generator, device="cuda") * scales
    probabilities = torch.softmax(logits, dim=-1)
    top_ps = torch.full((4,), top_p, device="cuda")

    support = top_p_renorm_prob(probabilities, top_ps, deterministic=True) > 0

    sorted_probabilities, sorted_token_ids = probabilities.double().sort(
        dim=-1, descending=True
    )
    exclusive_mass = sorted_probabilities.cumsum(dim=-1) - sorted_probabilities
    tolerance = 1e-4
    must_keep = torch.zeros_like(support).scatter_(
        -1, sorted_token_ids, exclusive_mass < top_p - tolerance
    )
    must_drop = torch.zeros_like(support).scatter_(
        -1, sorted_token_ids, exclusive_mass > top_p + tolerance
    )
    assert support[must_keep].all()
    assert not support[must_drop].any()


def test_top_p_support_keeps_ties_at_cutoff():
    probabilities = torch.tensor(
        [[0.4, 0.2, 0.2, 0.2, 0.0, 0.0, 0.0, 0.0]], device="cuda"
    )
    top_ps = torch.tensor([0.5], device="cuda")

    support = top_p_renorm_prob(probabilities, top_ps, deterministic=True)

    assert (support[0, :4] > 0).all()
    assert (support[0, 4:] == 0).all()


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


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
