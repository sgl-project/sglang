"""Regression tests for the LoRA embedding-A kernels: OOV / negative token ids
must yield exact 0.0 (never alias the last vocab token via a clamp) and never
read out of bounds; int64 ids / strides must not wrap."""

import pytest
import torch

from sglang.kernels.ops.lora.dense.chunked_embedding_lora_a import (
    chunked_embedding_lora_a_forward,
)
from sglang.kernels.ops.lora.dense.embedding_lora_a import (
    embedding_lora_a_fwd,
    embedding_lora_a_tokens_fwd,
)
from sglang.srt.lora.utils import LoRABatchInfo
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=10, stage="base-b", runner_config="1-gpu-small")

VOCAB, RANK, NUM_LORAS = 128, 16, 2
IDS = [0, 5, 128, 262145, -1]  # valid, OOV, huge OOV, negative sentinel
VALID = {0, 5}
INVALID = {128, 262145, -1}


def _weights(device):
    w = torch.randn(NUM_LORAS, RANK, VOCAB, device=device, dtype=torch.float32)
    w[:, :, VOCAB - 1] = 5.0  # last-vocab-token poison for the old clamp
    return w.contiguous()


def _check(out, ids, weights):
    assert out.shape == (len(ids), RANK), out.shape
    for row, tid in enumerate(ids):
        expected = (
            weights[0, :, tid] if tid in VALID else torch.zeros(RANK, device=out.device)
        )
        torch.testing.assert_close(out[row], expected, rtol=0, atol=0)


def _batch_info(ids, device, permutation=True):
    s = len(ids)
    return LoRABatchInfo(
        use_cuda_graph=False,
        bs=1,
        num_segments=1,
        seg_indptr=torch.tensor([0, s], dtype=torch.int32, device=device),
        weight_indices=torch.tensor([0], dtype=torch.int32, device=device),
        lora_ranks=torch.tensor([RANK], dtype=torch.int32, device=device),
        scalings=None,
        max_len=s,
        seg_lens=torch.tensor([s], dtype=torch.int32, device=device),
        permutation=(
            torch.arange(s, dtype=torch.int64, device=device) if permutation else None
        ),
    )


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_chunked_embedding_lora_a_bounds(dtype):
    device = "cuda"
    weights = _weights(device)
    ids = torch.tensor(IDS, dtype=dtype, device=device)
    out = chunked_embedding_lora_a_forward(
        ids, weights, _batch_info(IDS, device), VOCAB
    )
    _check(out, IDS, weights)


@pytest.mark.parametrize("dtype", [torch.int32, torch.int64])
def test_embedding_lora_a_fwd_bounds(dtype):
    device = "cuda"
    weights = _weights(device)
    ids = torch.tensor(IDS, dtype=dtype, device=device)
    out = embedding_lora_a_fwd(ids, weights, _batch_info(IDS, device), VOCAB)
    _check(out, IDS, weights)


def test_embedding_lora_a_tokens_fwd_bounds():
    device = "cuda"
    weights = _weights(device)
    ids = torch.tensor(IDS, dtype=torch.int64, device=device)
    slot_map = torch.zeros(len(IDS), dtype=torch.int32, device=device)
    slot_map[-1] = -1  # inactive slot must also give an exact zero row
    ranks = torch.tensor([RANK], dtype=torch.int32, device=device)
    out = embedding_lora_a_tokens_fwd(ids, weights, slot_map, ranks, VOCAB)
    _check(out, IDS, weights)


def test_empty_batch_all_wrappers():
    device = "cuda"
    weights = _weights(device)
    ids = torch.empty(0, dtype=torch.int64, device=device)
    info = _batch_info([], device)
    info.seg_indptr = torch.zeros(1, dtype=torch.int32, device=device)
    info.seg_lens = torch.zeros(0, dtype=torch.int32, device=device)
    out = chunked_embedding_lora_a_forward(ids, weights, info, VOCAB)
    assert out.shape == (0, RANK)
    out = embedding_lora_a_fwd(ids, weights, info, VOCAB)
    assert out.shape == (0, RANK)
    out = embedding_lora_a_tokens_fwd(
        ids,
        weights,
        torch.empty(0, dtype=torch.int32, device=device),
        torch.tensor([RANK], dtype=torch.int32, device=device),
        VOCAB,
    )
    assert out.shape == (0, RANK)
