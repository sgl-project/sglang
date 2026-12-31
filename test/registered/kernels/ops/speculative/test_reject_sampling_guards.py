import os
import sys

import pytest
import torch
import triton

from sglang.kernels.ops.speculative.reject_sampling import (
    _chain_speculative_sampling_block_split,
    _split_cdf_kernel,
    _split_sum_kernel,
    chain_speculative_sampling_triton,
    speculative_sampling_classic_kernel,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-small")


def _get_device():
    if os.environ.get("TRITON_INTERPRET") == "1":
        return "cpu"
    if torch.cuda.is_available():
        return "cuda"
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return "xpu"
    pytest.skip("Requires CUDA, XPU, or TRITON_INTERPRET=1")


def _sync(device):
    if device == "cuda":
        torch.cuda.synchronize()
    elif device == "xpu":
        torch.xpu.synchronize()


def _run_kernel(
    target, draft, candidates, coins, final_coins, *, block_verification
):
    device = target.device
    batch, slots = candidates.shape
    indices = torch.arange(batch * slots, device=device, dtype=torch.int64).view(
        batch, slots
    )
    predicts = torch.full((batch * slots,), -1, dtype=torch.int32, device=device)
    accepted = torch.full((batch, slots), -1, dtype=torch.int32, device=device)
    lengths = torch.empty(batch, dtype=torch.int32, device=device)
    chain_speculative_sampling_triton(
        predicts,
        accepted,
        lengths,
        candidates,
        indices,
        None,
        None,
        coins,
        final_coins,
        target,
        draft,
        1.0,
        1.0,
        True,
        block_verification=block_verification,
    )
    _sync(device.type)
    final_tokens = predicts[indices[torch.arange(batch, device=device), lengths.long()]]
    return lengths, predicts.view(batch, slots), final_tokens


def _run_classic_kernel(
    target, draft, candidates, coins, final_coins, *, block_verification
):
    device = target.device
    batch, slots = candidates.shape
    vocab_size = target.shape[-1]
    block_reduce = min(triton.next_power_of_2(vocab_size), 32768)
    num_warps = 8 if block_verification and block_reduce > 4096 else 4
    block_v = 4096
    indices = torch.arange(batch * slots, device=device, dtype=torch.int64).view(
        batch, slots
    )
    predicts = torch.full((batch * slots,), -1, dtype=torch.int32, device=device)
    accepted = torch.full((batch, slots), -1, dtype=torch.int32, device=device)
    lengths = torch.empty(batch, dtype=torch.int32, device=device)
    speculative_sampling_classic_kernel[(batch,)](
        predicts,
        accepted,
        lengths,
        candidates,
        indices,
        coins,
        final_coins,
        target,
        draft,
        candidates.stride(0),
        candidates.stride(1),
        indices.stride(0),
        indices.stride(1),
        coins.stride(0),
        coins.stride(1),
        target.stride(0),
        target.stride(1),
        target.stride(2),
        draft.stride(0),
        draft.stride(1),
        draft.stride(2),
        NUM_SLOTS=slots,
        VOCAB_SIZE=vocab_size,
        BLOCK_V=block_v,
        BLOCK_VERIFICATION=block_verification,
        BLOCK_REDUCE=block_reduce,
        num_warps=num_warps,
    )
    _sync(device.type)
    final_tokens = predicts[indices[torch.arange(batch, device=device), lengths.long()]]
    return lengths, predicts.view(batch, slots), final_tokens


def _run_block_split_kernels(target, draft, candidates, coins, final_coins):
    device = target.device
    batch, slots = candidates.shape
    vocab_size = target.shape[-1]
    block_reduce = min(triton.next_power_of_2(vocab_size), 32768)
    num_warps = 8 if block_reduce > 4096 else 4
    block_v = 4096
    indices = torch.arange(batch * slots, device=device, dtype=torch.int64).view(
        batch, slots
    )
    predicts = torch.full((batch * slots,), -1, dtype=torch.int32, device=device)
    accepted = torch.full((batch, slots), -1, dtype=torch.int32, device=device)
    lengths = torch.empty(batch, dtype=torch.int32, device=device)
    _chain_speculative_sampling_block_split(
        predicts,
        accepted,
        lengths,
        candidates,
        indices,
        coins,
        final_coins,
        target,
        draft,
        block_reduce=block_reduce,
        block_v=block_v,
        num_warps=num_warps,
    )
    _sync(device.type)
    final_tokens = predicts[indices[torch.arange(batch, device=device), lengths.long()]]
    return lengths, predicts.view(batch, slots), final_tokens


def _run_split_kernels(target, draft, candidates, coins, final_coins):
    device = target.device
    batch, slots = candidates.shape
    vocab_size = target.shape[-1]
    block_v = 4096
    num_tiles = triton.cdiv(vocab_size, block_v)
    indices = torch.arange(batch * slots, device=device, dtype=torch.int64).view(
        batch, slots
    )
    predicts = torch.full((batch * slots,), -1, dtype=torch.int32, device=device)
    accepted = torch.full((batch, slots), -1, dtype=torch.int32, device=device)
    lengths = torch.empty(batch, dtype=torch.int32, device=device)

    tile_sums = torch.empty((batch, num_tiles), dtype=torch.float32, device=device)
    tile_last_pos = torch.empty((batch, num_tiles), dtype=torch.int32, device=device)
    tile_best_p_val = torch.empty(
        (batch, num_tiles), dtype=torch.float32, device=device
    )
    tile_best_p_idx = torch.empty((batch, num_tiles), dtype=torch.int32, device=device)
    result = torch.empty((batch,), dtype=torch.int32, device=device)
    arrived = torch.zeros((batch,), dtype=torch.int32, device=device)

    strides = (
        candidates.stride(0),
        candidates.stride(1),
        indices.stride(0),
        indices.stride(1),
        coins.stride(0),
        coins.stride(1),
        target.stride(0),
        target.stride(1),
        target.stride(2),
        draft.stride(0),
        draft.stride(1),
        draft.stride(2),
    )
    consts = dict(
        NUM_SLOTS=slots,
        VOCAB_SIZE=vocab_size,
        BLOCK_V=block_v,
        NUM_TILES=num_tiles,
    )
    grid = (batch, num_tiles)
    _split_sum_kernel[grid](
        predicts,
        accepted,
        lengths,
        candidates,
        indices,
        coins,
        target,
        draft,
        tile_sums,
        tile_last_pos,
        tile_best_p_val,
        tile_best_p_idx,
        result,
        *strides,
        **consts,
        num_warps=4,
    )
    _split_cdf_kernel[grid](
        predicts,
        candidates,
        indices,
        coins,
        final_coins,
        target,
        draft,
        tile_sums,
        tile_last_pos,
        tile_best_p_val,
        tile_best_p_idx,
        result,
        arrived,
        *strides,
        **consts,
        num_warps=4,
    )
    _sync(device.type)
    assert int(arrived.max()) == 0
    final_tokens = predicts[indices[torch.arange(batch, device=device), lengths.long()]]
    return lengths, predicts.view(batch, slots), final_tokens


@pytest.mark.parametrize("block_verification", [False, True])
@pytest.mark.parametrize(
    "bad_val", [-10.0, float("nan"), float("inf"), float("-inf"), 2.0]
)
def test_mechanism1_corrupted_draft_probs_never_emits_vocab_minus_1(
    block_verification, bad_val
):
    """Mechanism #1: corrupted q_next in BLOCK_VERIFICATION residual_mass loop
    must be guarded identically to Pass 1 / Pass 2 and never emit VOCAB_SIZE - 1."""
    device = _get_device()
    torch.manual_seed(0)
    batch, slots, vocab = 32, 8, 16384

    target = torch.zeros((batch, slots, vocab), dtype=torch.float32, device=device)
    support = torch.rand((batch, slots, 64), device=device).softmax(-1)
    target[:, :, :64] = support

    draft = torch.zeros((batch, slots - 1, vocab), dtype=torch.float32, device=device)
    draft[:, :, :64] = torch.rand((batch, slots - 1, 64), device=device).softmax(-1)
    # Poison slot 2 at the last vocab index (triggers unguarded q_next in BLOCK_VERIFICATION).
    draft[:, 2, vocab - 1] = bad_val

    candidates = torch.randint(0, 64, (batch, slots), dtype=torch.int64, device=device)
    coins = torch.rand((batch, slots), device=device)
    final_coins = torch.rand((batch,), device=device)

    _, _, final_tokens = _run_kernel(
        target,
        draft,
        candidates,
        coins,
        final_coins,
        block_verification=block_verification,
    )
    assert (final_tokens != vocab - 1).all()
    assert ((final_tokens >= 0) & (final_tokens < 64)).all()


@pytest.mark.parametrize("block_verification", [False, True])
@pytest.mark.parametrize("bad_p", [float("nan"), float("inf"), float("-inf"), -1.0, 2.0])
def test_mechanism1_corrupted_target_probs_in_accept_ratio(block_verification, bad_p):
    """Non-probability p at candidate draft tokens must be rejected safely."""
    device = _get_device()
    batch, slots, vocab = 8, 4, 8192

    target = torch.zeros((batch, slots, vocab), dtype=torch.float32, device=device)
    target[:, :, 17] = 1.0
    # Candidate draft token is 5; poison p at token 5 in step 0.
    target[:, 0, 5] = bad_p

    draft = torch.zeros((batch, slots - 1, vocab), dtype=torch.float32, device=device)
    draft[:, :, 5] = 0.5
    draft[:, :, 6] = 0.5

    candidates = torch.full((batch, slots), 5, dtype=torch.int64, device=device)
    coins = torch.full((batch, slots), 0.1, dtype=torch.float32, device=device)
    final_coins = torch.full((batch,), 0.5, dtype=torch.float32, device=device)

    lengths, _, final_tokens = _run_kernel(
        target,
        draft,
        candidates,
        coins,
        final_coins,
        block_verification=block_verification,
    )
    assert (lengths == 0).all()
    assert (final_tokens == 17).all()


@pytest.mark.parametrize("block_verification", [False, True])
def test_mechanism2_coin_final_near_one_falls_back_to_last_positive(
    block_verification,
):
    """Mechanism #2: FP32 reduction drift between Pass 1 / BLOCK_REDUCE and Pass 2
    tl.cumsum at coin_final ~= 1.0 must land on last_pos_idx, never VOCAB_SIZE - 1."""
    device = _get_device()
    torch.manual_seed(1)
    batch, slots, vocab = 32, 8, 154880

    # Dense clean probabilities over [0, vocab - 1), with vocab - 1 explicitly 0.0.
    logits = torch.randn((batch, slots, vocab - 1), device=device)
    target = torch.zeros((batch, slots, vocab), dtype=torch.float32, device=device)
    target[:, :, : vocab - 1] = logits.softmax(-1)

    draft = torch.zeros((batch, slots - 1, vocab), dtype=torch.float32, device=device)
    draft[:, :, :64] = torch.rand((batch, slots - 1, 64), device=device).softmax(-1)

    candidates = torch.randint(0, 64, (batch, slots), dtype=torch.int64, device=device)
    coins = torch.rand((batch, slots), device=device)

    near_one = torch.nextafter(
        torch.tensor(1.0, dtype=torch.float32), torch.tensor(0.0, dtype=torch.float32)
    ).item()
    for c in (near_one, 1.0 - 2e-7, 1.0 - 5e-7, 1.0 - 1e-6):
        final_coins = torch.full((batch,), c, dtype=torch.float32, device=device)
        _, _, final_tokens = _run_kernel(
            target,
            draft,
            candidates,
            coins,
            final_coins,
            block_verification=block_verification,
        )
        assert (final_tokens != vocab - 1).all(), f"Hit VOCAB_SIZE-1 at coin={c}"
        assert ((final_tokens >= 0) & (final_tokens < vocab - 1)).all()


@pytest.mark.parametrize("block_verification", [False, True])
def test_mechanism3_nan_target_probs_guarded(block_verification):
    """Mechanism #3: NaN / non-finite / out-of-range p_val in bonus or rejection
    rows must be zeroed out; all-NaN rows must fall back to token 0."""
    device = _get_device()
    batch, slots, vocab = 8, 4, 8192

    # Case A: all drafts accepted (bonus slot has NaN/inf/out-of-range + valid token 42).
    target = torch.zeros((batch, slots, vocab), dtype=torch.float32, device=device)
    target[:, : slots - 1, 7] = 1.0
    target[:, slots - 1, 42] = 0.5
    target[:, slots - 1, 0] = float("nan")
    target[:, slots - 1, 100] = float("inf")
    target[:, slots - 1, 4097] = float("-inf")
    target[:, slots - 1, 4098] = -0.25
    target[:, slots - 1, 4099] = 1.5

    draft = torch.zeros((batch, slots - 1, vocab), dtype=torch.float32, device=device)
    draft[:, :, 7] = 1.0

    candidates = torch.full((batch, slots), 7, dtype=torch.int64, device=device)
    coins = torch.zeros((batch, slots), dtype=torch.float32, device=device)
    final_coins = torch.full((batch,), 0.5, dtype=torch.float32, device=device)

    lengths, _, final_tokens = _run_kernel(
        target,
        draft,
        candidates,
        coins,
        final_coins,
        block_verification=block_verification,
    )
    assert (lengths == slots - 1).all()
    assert (final_tokens == 42).all()

    # Case B: all-NaN bonus row -> falls back cleanly to token 0, never VOCAB_SIZE - 1.
    target[:, slots - 1, :] = float("nan")
    _, _, final_tokens = _run_kernel(
        target,
        draft,
        candidates,
        coins,
        final_coins,
        block_verification=block_verification,
    )
    assert (final_tokens == 0).all()


@pytest.mark.parametrize("block_verification", [False, True])
@pytest.mark.parametrize(
    "bad_coin", [float("nan"), -0.5, 1.0, 1.5, float("inf"), float("-inf")]
)
def test_mechanism3_invalid_coin_final_guarded(block_verification, bad_coin):
    """Mechanism #3: coin_final outside [0.0, 1.0) or NaN must be guarded."""
    device = _get_device()
    batch, slots, vocab = 4, 3, 8192

    target = torch.zeros((batch, slots, vocab), dtype=torch.float32, device=device)
    target[:, :, 123] = 0.4
    target[:, :, 5000] = 0.6
    draft = torch.zeros((batch, slots - 1, vocab), dtype=torch.float32, device=device)
    draft[:, :, 0] = 1.0

    candidates = torch.zeros((batch, slots), dtype=torch.int64, device=device)
    coins = torch.full((batch, slots), 0.99, dtype=torch.float32, device=device)
    final_coins = torch.full((batch,), bad_coin, dtype=torch.float32, device=device)

    _, _, final_tokens = _run_kernel(
        target,
        draft,
        candidates,
        coins,
        final_coins,
        block_verification=block_verification,
    )
    assert (final_tokens != vocab - 1).all()
    assert ((final_tokens == 123) | (final_tokens == 5000)).all()


@pytest.mark.parametrize("block_verification", [False, True])
def test_mechanism4_zero_residual_falls_back_to_argmax_p(block_verification):
    """Mechanism #4: degenerate norm_sum == 0.0 (p == q on rejection, or
    residual_scale * p <= q everywhere) must fall back to argmax(p_val)."""
    device = _get_device()
    batch, slots, vocab = 8, 4, 12288

    # Case A: exact p == q on rejection, peak at token 5000 (in tile 1).
    target = torch.zeros((batch, slots, vocab), dtype=torch.float32, device=device)
    target[:, :, 10] = 0.3
    target[:, :, 5000] = 0.7
    draft = target[:, : slots - 1].clone()

    candidates = torch.full((batch, slots), 10, dtype=torch.int64, device=device)
    # Force rejection at step 0.
    coins = torch.full((batch, slots), 1.0, dtype=torch.float32, device=device)
    final_coins = torch.full((batch,), 0.5, dtype=torch.float32, device=device)

    lengths, _, final_tokens = _run_kernel(
        target,
        draft,
        candidates,
        coins,
        final_coins,
        block_verification=block_verification,
    )
    assert (lengths == 0).all()
    assert (final_tokens == 5000).all()

    # Case B: stale draft_probs = 0.99 everywhere, peak p at token 8500 (in tile 2).
    target.zero_()
    target[:, :, 10] = 0.2
    target[:, :, 8500] = 0.8
    draft.fill_(0.99)
    _, _, final_tokens = _run_kernel(
        target,
        draft,
        candidates,
        coins,
        final_coins,
        block_verification=block_verification,
    )
    assert (final_tokens == 8500).all()


def _build_mixed_edge_case_batch(device, vocab=12288, slots=4):
    """Builds an 8-row batch covering clean inputs and Mechanisms #1-#4."""
    torch.manual_seed(7)
    batch = 8
    target = torch.zeros((batch, slots, vocab), dtype=torch.float32, device=device)
    draft = torch.zeros((batch, slots - 1, vocab), dtype=torch.float32, device=device)
    candidates = torch.zeros((batch, slots), dtype=torch.int64, device=device)
    coins = torch.full((batch, slots), 1.0, dtype=torch.float32, device=device)
    final_coins = torch.full((batch,), 0.5, dtype=torch.float32, device=device)

    # Row 0: clean multi-tile distribution + poisoned draft_probs in slot 1 (Mechanism #1)
    target[0, :, : vocab - 1] = torch.rand((slots, vocab - 1), device=device).softmax(
        -1
    )
    draft[0, :, :64] = torch.rand((slots - 1, 64), device=device).softmax(-1)
    draft[0, 1, vocab - 1] = -10.0
    candidates[0] = torch.randint(0, 64, (slots,), device=device)
    coins[0] = torch.rand((slots,), device=device)
    final_coins[0] = 0.37

    # Row 1: Mechanism #2 (coin_final = nextafter(1.0, 0.0), vocab-1 has 0 prob)
    target[1, :, : vocab - 1] = torch.rand((slots, vocab - 1), device=device).softmax(
        -1
    )
    draft[1, :, :64] = torch.rand((slots - 1, 64), device=device).softmax(-1)
    candidates[1] = torch.randint(0, 64, (slots,), device=device)
    coins[1] = 0.99
    final_coins[1] = torch.nextafter(
        torch.tensor(1.0, dtype=torch.float32), torch.tensor(0.0, dtype=torch.float32)
    ).item()

    # Row 2: Mechanism #3 (all accepted, bonus slot has NaN + valid token 42)
    target[2, : slots - 1, 7] = 1.0
    target[2, slots - 1, 42] = 0.5
    target[2, slots - 1, 100] = float("nan")
    draft[2, :, 7] = 1.0
    candidates[2] = 7
    coins[2] = 0.0

    # Row 3: Mechanism #3 (all accepted, bonus slot all-NaN -> fallback 0)
    target[3, : slots - 1, 7] = 1.0
    target[3, slots - 1, :] = float("nan")
    draft[3, :, 7] = 1.0
    candidates[3] = 7
    coins[3] = 0.0

    # Row 4 & 5: Mechanism #3 (invalid coin_final: NaN and 1.0)
    target[4:6, :, 123] = 0.4
    target[4:6, :, 5000] = 0.6
    draft[4:6, :, 0] = 1.0
    final_coins[4] = float("nan")
    final_coins[5] = 1.0

    # Row 6: Mechanism #4 (p == q -> argmax(p) = 5000)
    target[6, :, 10] = 0.3
    target[6, :, 5000] = 0.7
    draft[6] = target[6, : slots - 1].clone()
    candidates[6] = 10

    # Row 7: Mechanism #4 (draft = 0.99 -> argmax(p) = 8500)
    target[7, :, 10] = 0.2
    target[7, :, 8500] = 0.8
    draft[7].fill_(0.99)
    candidates[7] = 10

    return target, draft, candidates, coins, final_coins


def test_split_kernels_mechanisms_and_bitwise_parity():
    """Split kernels (_split_sum_kernel + _split_cdf_kernel) must guard p_val /
    coin_final, use last_pos_idx / best_p_idx fallback, never emit VOCAB_SIZE - 1,
    and match speculative_sampling_classic_kernel bit-for-bit."""
    device = _get_device()
    vocab = 12288
    target, draft, candidates, coins, final_coins = _build_mixed_edge_case_batch(
        device, vocab=vocab
    )

    stock_len, stock_pred, stock_final = _run_classic_kernel(
        target, draft, candidates, coins, final_coins, block_verification=False
    )
    split_len, split_pred, split_final = _run_split_kernels(
        target, draft, candidates, coins, final_coins
    )

    assert torch.equal(stock_len, split_len)
    assert torch.equal(stock_pred, split_pred)
    assert (split_final != vocab - 1).all()
    assert split_final[2].item() == 42
    assert split_final[3].item() == 0
    assert split_final[6].item() == 5000
    assert split_final[7].item() == 8500


def test_block_split_kernels_mechanisms_and_bitwise_parity():
    """Block-split kernels (_block_split_mass_kernel + _block_split_tile_kernel +
    _block_split_final_kernel) must guard p/q/coin_final, use last_pos_idx /
    best_p_idx fallback, never emit VOCAB_SIZE - 1, and match
    speculative_sampling_classic_kernel(BLOCK_VERIFICATION=True) bit-for-bit."""
    device = _get_device()
    vocab = 12288
    target, draft, candidates, coins, final_coins = _build_mixed_edge_case_batch(
        device, vocab=vocab
    )

    classic_len, classic_pred, classic_final = _run_classic_kernel(
        target, draft, candidates, coins, final_coins, block_verification=True
    )
    bsplit_len, bsplit_pred, bsplit_final = _run_block_split_kernels(
        target, draft, candidates, coins, final_coins
    )

    assert torch.equal(classic_len, bsplit_len)
    assert torch.equal(classic_pred, bsplit_pred)
    assert (bsplit_final != vocab - 1).all()
    assert bsplit_final[2].item() == 42
    assert bsplit_final[3].item() == 0
    assert bsplit_final[6].item() == 5000
    assert bsplit_final[7].item() == 8500


@pytest.mark.parametrize("block_verification", [False, True])
def test_clean_distribution_sanity(block_verification):
    """Sanity check: clean inputs still sample accurately within CDF bounds."""
    device = _get_device()
    torch.manual_seed(42)
    batch, slots, vocab = 16, 5, 8192

    target = torch.rand((batch, slots, vocab), device=device).softmax(-1)
    draft = torch.rand((batch, slots - 1, vocab), device=device).softmax(-1)
    candidates = torch.randint(0, vocab, (batch, slots), device=device)
    coins = torch.rand((batch, slots), device=device)
    final_coins = torch.rand((batch,), device=device)

    lengths, _, final_tokens = _run_kernel(
        target,
        draft,
        candidates,
        coins,
        final_coins,
        block_verification=block_verification,
    )
    assert ((lengths >= 0) & (lengths < slots)).all()
    assert ((final_tokens >= 0) & (final_tokens < vocab)).all()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
