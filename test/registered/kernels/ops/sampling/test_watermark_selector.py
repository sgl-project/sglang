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


def test_unsorted_fast_path_matches_reference_single_and_dual_key():
    from sglang.kernels.ops.sampling.textseal_selector import (
        force_watermark_tokens_unsorted_triton,
    )

    generator = torch.Generator(device="cuda").manual_seed(42)
    vocab_size = 20000
    batch_size = 3
    rows_per_config = 4
    num_rows = batch_size * rows_per_config
    logits = (
        torch.randn((num_rows, vocab_size), generator=generator, device="cuda") * 2.0
    ).to(torch.bfloat16)
    logits[1, :100] = -torch.inf
    logits[4, 15000:] = -torch.inf

    temperatures = torch.tensor([[0.6], [1.0], [1.4]], device="cuda")
    top_ks = torch.full((batch_size,), vocab_size, dtype=torch.int32, device="cuda")
    top_ps = torch.ones(batch_size, device="cuda")
    min_ps = torch.zeros(batch_size, device="cuda")
    keys = torch.tensor([17, 0x0123456789ABCDEF, -1], dtype=torch.int64, device="cuda")
    context_hashes = torch.randint(
        0, 2**32 - 1, (num_rows,), dtype=torch.int64, device="cuda", generator=generator
    )
    eligible = torch.tensor(
        [True, True, False, True, True, False, True, True, True, True, True, False],
        device="cuda",
    )

    ref_logits = logits.clone()
    ref_selected = force_watermark_tokens_triton(
        ref_logits,
        context_hashes,
        eligible,
        temperatures.repeat_interleave(rows_per_config, dim=0),
        top_ks.repeat_interleave(rows_per_config),
        top_ps.repeat_interleave(rows_per_config),
        min_ps.repeat_interleave(rows_per_config),
        keys.repeat_interleave(rows_per_config),
    )
    fast_logits = logits.clone()
    fast_selected = force_watermark_tokens_unsorted_triton(
        fast_logits,
        context_hashes,
        eligible,
        temperatures,
        keys,
        rows_per_config=rows_per_config,
    )
    assert torch.equal(fast_selected, ref_selected)
    assert torch.equal(fast_logits, ref_logits)

    keys_b = torch.tensor(
        [99, 0x1111222233334444, -(2**63)], dtype=torch.int64, device="cuda"
    )
    mixing_thresholds = torch.tensor(
        [1 << 30, 1 << 31, (1 << 32) - 1], dtype=torch.int64, device="cuda"
    )
    dual_ref_logits = logits.clone()
    dual_ref_selected = force_watermark_tokens_triton(
        dual_ref_logits,
        context_hashes,
        eligible,
        temperatures.repeat_interleave(rows_per_config, dim=0),
        top_ks.repeat_interleave(rows_per_config),
        top_ps.repeat_interleave(rows_per_config),
        min_ps.repeat_interleave(rows_per_config),
        keys.repeat_interleave(rows_per_config),
        keys_b.repeat_interleave(rows_per_config),
        mixing_thresholds.repeat_interleave(rows_per_config),
    )
    dual_fast_logits = logits.clone()
    dual_fast_selected = force_watermark_tokens_unsorted_triton(
        dual_fast_logits,
        context_hashes,
        eligible,
        temperatures,
        keys,
        keys_b,
        mixing_thresholds,
        rows_per_config=rows_per_config,
    )
    assert torch.equal(dual_fast_selected, dual_ref_selected)
    assert torch.equal(dual_fast_logits, dual_ref_logits)


def test_draft_watermark_coupling_matches_target_selector():
    from sglang.kernels.ops.speculative.dspark.markov_sample import MarkovSampleStep
    from sglang.srt.sampling.watermarking.gumbel.adapter import GumbelEngine, GumbelRows

    device = "cuda"
    vocab_size = 16384
    state = WatermarkState(
        max_num_reqs=4,
        context_window=4,
        max_contexts_per_req=16,
        key_b="fedcba9876543210",
        mixing_probability=0.5,
        device=device,
    )
    req_pool_indices = torch.tensor([0, 1, 2], dtype=torch.int32, device=device)
    prompts = [[11, 12, 13, 14], [20, 21], [30, 31, 32, 33]]
    state.init_from_prompt(req_pool_indices, prompts)

    keys = torch.tensor([101, 202, 303], dtype=torch.int64, device=device)
    context_windows = torch.tensor([4, 2, 4], dtype=torch.int32, device=device)
    enabled = torch.tensor([True, True, False], device=device)
    rows = GumbelRows(
        keys=keys,
        context_windows=context_windows,
        enabled=enabled,
        candidates_host=[True, True, False],
    )
    temps = torch.tensor([[0.8], [1.2], [1.0]], device=device)
    top_ks = torch.full((3,), vocab_size, dtype=torch.int32, device=device)
    sampling_info = type(
        "Info",
        (),
        {
            "temperatures": temps,
            "top_ks": top_ks,
            "top_ps": torch.ones(3, device=device),
            "min_ps": torch.zeros(3, device=device),
            "watermark": rows,
        },
    )()

    coupler = GumbelEngine(state).make_draft_coupler(max_bs=4)
    assert coupler is not None
    assert coupler.stage(req_pool_indices, sampling_info)

    gen = torch.Generator(device=device).manual_seed(123)
    history = [list(p) for p in prompts]
    for step in range(4):
        step_logits = torch.randn((3, vocab_size), generator=gen, device=device).to(
            torch.bfloat16
        )
        _, topk_idx = coupler.select_topk1(
            step_logits,
            positions=None,
            draft_tokens=None,
            draft_token_column=0,
            step=step,
        )
        drafted = topk_idx.reshape(-1)
        markov_tokens = MarkovSampleStep.execute(
            base_logits=step_logits,
            bias=torch.zeros_like(step_logits),
            temperatures=temps.reshape(-1),
            key=0,
            offset=torch.zeros(1, dtype=torch.int64, device=device),
            step=step,
            step_dtype=torch.bfloat16,
            has_sampled_rows=False,
            wm_prefix=coupler.buffers.prefix[:3],
            wm_active=coupler.buffers.active[:3],
        )
        assert torch.equal(markov_tokens, drafted)

        expected_hashes = torch.tensor(
            [
                hash_contexts(
                    torch.tensor(
                        [history[r][-int(context_windows[r]) :]],
                        dtype=torch.int32,
                        device=device,
                    ),
                    torch.tensor(
                        [min(len(history[r]), int(context_windows[r]))],
                        dtype=torch.int32,
                        device=device,
                    ),
                )[0].item()
                for r in range(3)
            ],
            dtype=torch.int64,
            device=device,
        )
        keys_b, mixing_thresholds = state._dual_key_rows(req_pool_indices)
        ref_selected = force_watermark_tokens_triton(
            step_logits.clone(),
            expected_hashes,
            enabled,
            temps,
            top_ks,
            torch.ones(3, device=device),
            torch.zeros(3, device=device),
            keys,
            keys_b,
            mixing_thresholds,
        )
        assert drafted[0].item() == ref_selected[0].item()
        assert drafted[1].item() == ref_selected[1].item()
        assert drafted[2].item() == torch.argmax(step_logits[2]).item()
        for r in range(3):
            history[r].append(int(drafted[r].item()))


@pytest.mark.parametrize("max_probability", [1.0, 0.7])
def test_pivot_fast_path_matches_reference_all_regimes(max_probability):
    from sglang.kernels.ops.sampling.textseal_selector import (
        force_watermark_tokens_pivot_triton,
    )

    device = "cuda"
    vocab_size = 20000
    gen = torch.Generator(device=device).manual_seed(77)
    logits = (torch.randn((6, vocab_size), generator=gen, device=device) * 2.0).to(
        torch.bfloat16
    )
    logits[0].zero_()
    logits[1] = (torch.arange(vocab_size, device=device) % 7).to(torch.bfloat16)
    logits[2, :200] = -torch.inf
    # Row 5: untruncated top prob 0.5 <= 0.7, but after top_k=2 top prob is 0.833 > 0.7.
    logits[5].fill_(-torch.inf)
    logits[5, 0] = torch.log(torch.tensor(0.5))
    logits[5, 1:6] = torch.log(torch.tensor(0.1))

    temps = torch.tensor([[0.8], [1.1], [0.7], [1.0], [1.3], [1.0]], device=device)
    top_ks = torch.tensor(
        [50, 120, 5000, vocab_size, 64, 2], dtype=torch.int32, device=device
    )
    top_ps = torch.tensor([1.0, 0.9, 0.95, 0.85, 0.5, 1.0], device=device)
    min_ps = torch.tensor([0.0, 0.05, 0.0, 0.02, 0.0, 0.0], device=device)
    ctx_hashes = torch.tensor(
        [11, 22, 33, 44, 55, 66], dtype=torch.int64, device=device
    )
    keys = torch.tensor(
        [1, 2, 0x0123456789ABCDEF, -1, 99, 123], dtype=torch.int64, device=device
    )
    keys_b = torch.tensor(
        [9, 8, 0x1111222233334444, 7, 6, 5], dtype=torch.int64, device=device
    )
    mix = torch.full((6,), 1 << 31, dtype=torch.int64, device=device)
    eligible = torch.tensor([True, True, True, True, False, True], device=device)

    ref_logits = logits.clone()
    ref_sel = force_watermark_tokens_triton(
        ref_logits,
        ctx_hashes,
        eligible,
        temps,
        top_ks,
        top_ps,
        min_ps,
        keys,
        keys_b,
        mix,
        max_probability=max_probability,
    )
    piv_logits = logits.clone()
    piv_sel = force_watermark_tokens_pivot_triton(
        piv_logits,
        ctx_hashes,
        eligible,
        temps,
        keys,
        keys_b,
        mix,
        top_ks=top_ks,
        top_ps=top_ps,
        min_ps=min_ps,
        max_probability=max_probability,
    )
    assert torch.equal(piv_sel, ref_sel)
    assert torch.equal(piv_logits, ref_logits)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
