import sys

import pytest
import torch

from sglang.kernels.ops.embeddings.qwen4_ngram import (
    can_fuse_qwen4_ngram_hash,
    fused_qwen4_ngram_hash,
)
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci

register_cuda_ci(est_time=15, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_amd_ci(est_time=8, stage="base-a-jit-kernel-unit", runner_config="amd")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA is required for this test."
)


def _make_hash_params(device: torch.device):
    multipliers = torch.tensor(
        [13154239111231, 26544357619873, 31415926535897],
        dtype=torch.long,
        device=device,
    )
    vocab_sizes = torch.tensor(
        [
            100003,
            100019,
            100043,
            100049,
            100057,
            100069,
            100103,
            100109,
            100129,
            100151,
            100153,
            100169,
            100183,
            100189,
            100193,
            100207,
        ],
        dtype=torch.long,
        device=device,
    )
    offsets = torch.cat(
        [torch.zeros(1, dtype=torch.long, device=device), vocab_sizes.cumsum(0)[:-1]]
    )
    return multipliers, vocab_sizes, offsets


def _shift_right_ignore_eos(
    tensor: torch.Tensor, n: int, eos_token_id: int
) -> torch.Tensor:
    if n == 0:
        return tensor
    batch_size, seq_len = tensor.shape
    idx = torch.arange(seq_len, device=tensor.device, dtype=torch.long)
    eos_mask = tensor == eos_token_id
    eos_pos = torch.where(eos_mask, idx, -1)
    prev_eos_inclusive = torch.cummax(eos_pos, dim=1).values
    prev_eos = torch.cat(
        [eos_pos.new_full((batch_size, 1), -1), prev_eos_inclusive[:, :-1]],
        dim=1,
    )
    segment_start = prev_eos + 1
    pos_in_segment = idx.unsqueeze(0) - segment_start
    src_idx = idx - n
    gather_idx = torch.clamp(src_idx, min=0).unsqueeze(0).expand(batch_size, -1)
    shifted = tensor.gather(dim=1, index=gather_idx)
    valid_mask = (pos_in_segment >= n) & (src_idx.unsqueeze(0) >= 0)
    return torch.where(valid_mask, shifted, tensor.new_full((), eos_token_id))


def _reference_hash_contexts(
    contexts: torch.Tensor,
    multipliers: torch.Tensor,
    vocab_sizes: torch.Tensor,
    offsets: torch.Tensor,
    eos_token_id: int,
) -> torch.Tensor:
    shifted_tokens = [
        contexts,
        _shift_right_ignore_eos(contexts, 1, eos_token_id),
        _shift_right_ignore_eos(contexts, 2, eos_token_id),
    ]
    blocks = []
    for ngram in (2, 3):
        start_idx = (ngram - 2) * 8
        end_idx = start_idx + 8
        mix = shifted_tokens[0] * multipliers[0]
        for pos in range(1, ngram):
            mix = torch.bitwise_xor(mix, shifted_tokens[pos] * multipliers[pos])
        ngram_ids = torch.remainder(
            mix[:, -1:].unsqueeze(-1), vocab_sizes[start_idx:end_idx].view(1, 1, -1)
        )
        ngram_ids = ngram_ids + offsets[start_idx:end_idx].view(1, 1, -1)
        blocks.append(ngram_ids[:, 0])
    return torch.cat(blocks, dim=-1)


@pytest.mark.parametrize("num_tokens", [0, 1, 7, 64, 512, 4096, 8192])
def test_fused_qwen4_ngram_hash_matches_reference(num_tokens: int) -> None:
    device = torch.device("cuda")
    eos_id = 151645
    gen = torch.Generator(device=device).manual_seed(num_tokens + 17)
    contexts = torch.randint(
        0, 248320, (num_tokens, 3), dtype=torch.long, device=device, generator=gen
    )
    if num_tokens >= 8:
        # Exercise all 8 (t0 == eos, t1 == eos, t2 == eos) combinations.
        for bits in range(8):
            for col in range(3):
                if (bits >> col) & 1:
                    contexts[bits, col] = eos_id
    elif num_tokens > 0:
        contexts[0, 1] = eos_id

    multipliers, vocab_sizes, offsets = _make_hash_params(device)
    expected = _reference_hash_contexts(
        contexts, multipliers, vocab_sizes, offsets, eos_id
    )
    actual = fused_qwen4_ngram_hash(contexts, multipliers, vocab_sizes, offsets, eos_id)
    assert torch.equal(actual, expected)


def test_fused_qwen4_ngram_hash_matches_torch_remainder_on_negative_hash() -> None:
    device = torch.device("cuda")
    eos_id = 151645
    # Force int64 wraparound to negative mixed values so C-style signed `%`
    # would produce negative remainders while torch.remainder stays non-negative.
    contexts = torch.tensor(
        [
            [1, 2, (1 << 62) + 7],
            [-5, 11, 13],
            [eos_id, -3, (1 << 61) + 9],
        ],
        dtype=torch.long,
        device=device,
    )
    multipliers = torch.tensor([3, 5, 7], dtype=torch.long, device=device)
    _, vocab_sizes, offsets = _make_hash_params(device)

    expected = _reference_hash_contexts(
        contexts, multipliers, vocab_sizes, offsets, eos_id
    )
    actual = fused_qwen4_ngram_hash(contexts, multipliers, vocab_sizes, offsets, eos_id)
    assert torch.equal(actual, expected)
    assert (actual >= 0).all()


def test_can_fuse_qwen4_ngram_hash_validation() -> None:
    device = torch.device("cuda")
    contexts = torch.zeros((4, 3), dtype=torch.long, device=device)
    multipliers, vocab_sizes, offsets = _make_hash_params(device)
    assert can_fuse_qwen4_ngram_hash(contexts, multipliers, vocab_sizes, offsets)
    assert not can_fuse_qwen4_ngram_hash(
        contexts.cpu(), multipliers, vocab_sizes, offsets
    )
    assert not can_fuse_qwen4_ngram_hash(
        contexts.to(torch.int32), multipliers, vocab_sizes, offsets
    )
    assert not can_fuse_qwen4_ngram_hash(
        contexts.t().contiguous().t(), multipliers, vocab_sizes, offsets
    )
    assert not can_fuse_qwen4_ngram_hash(
        torch.zeros((4, 4), dtype=torch.long, device=device),
        multipliers,
        vocab_sizes,
        offsets,
    )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
