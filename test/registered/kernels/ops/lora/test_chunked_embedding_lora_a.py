# Copyright 2023-2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================

"""Chunked-backend LoRA A embedding lookup."""

import pytest
import torch

from sglang.kernels.ops.lora.dense.chunked_embedding_lora_a import (
    chunked_embedding_lora_a_forward,
)
from sglang.kernels.ops.lora.dense.embedding_lora_a import embedding_lora_a_fwd
from sglang.srt.lora.utils import LoRABatchInfo
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=10, stage="base-b-kernel-unit", runner_config="1-gpu-small")

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")

VOCAB = 1000
RANK = 8
NUM_LORAS = 2


def _batch_info(seg_lens, weight_indices, lora_ranks, permutation):
    device = "cuda"
    seg_lens = torch.tensor(seg_lens, dtype=torch.int32, device=device)
    seg_indptr = torch.zeros(len(seg_lens) + 1, dtype=torch.int32, device=device)
    seg_indptr[1:] = torch.cumsum(seg_lens, dim=0)
    return LoRABatchInfo(
        use_cuda_graph=False,
        bs=len(seg_lens),
        num_segments=len(seg_lens),
        seg_indptr=seg_indptr,
        weight_indices=torch.tensor(weight_indices, dtype=torch.int32, device=device),
        lora_ranks=torch.tensor(lora_ranks, dtype=torch.int32, device=device),
        scalings=torch.ones(len(lora_ranks), device=device),
        max_len=int(seg_lens.max()),
        seg_lens=seg_lens,
        permutation=torch.tensor(permutation, dtype=torch.int32, device=device),
    )


def _weights():
    # Distinct values per (lora, rank, token) so a read from a neighbouring
    # rank row or adapter shows up as a wrong number, not a lucky match.
    return torch.arange(
        NUM_LORAS * RANK * VOCAB, dtype=torch.float32, device="cuda"
    ).reshape(NUM_LORAS, RANK, VOCAB)


def _reference(input_ids, weights, token_loras, lora_ranks):
    out = torch.zeros(input_ids.numel(), weights.shape[1], device="cuda")
    for i, (token, lora) in enumerate(zip(input_ids.tolist(), token_loras)):
        rank = min(lora_ranks[lora], weights.shape[1])
        out[i, :rank] = weights[lora, :rank, min(token, VOCAB - 1)]
    return out


def test_matches_reference_across_adapters_and_permutation():
    weights = _weights()
    input_ids = torch.tensor([3, 999, 0, 512, 7], dtype=torch.int32, device="cuda")
    # Tokens 4, 0, 2 belong to adapter 1 (rank 4); tokens 1, 3 to adapter 0.
    info = _batch_info([3, 2], [1, 0], [RANK, 4], [4, 0, 2, 1, 3])
    token_loras = [1, 0, 1, 0, 1]

    out = chunked_embedding_lora_a_forward(input_ids, weights, info, VOCAB)

    torch.testing.assert_close(
        out, _reference(input_ids, weights, token_loras, [RANK, 4])
    )


def test_added_tokens_do_not_read_past_the_vocab():
    weights = _weights()
    # Ids at and past vocab_size come from adapters with added tokens.
    input_ids = torch.tensor([5, VOCAB, VOCAB + 3], dtype=torch.int32, device="cuda")
    info = _batch_info([3], [0], [RANK, RANK], [0, 1, 2])

    out = chunked_embedding_lora_a_forward(input_ids, weights, info, VOCAB)

    torch.testing.assert_close(out, _reference(input_ids, weights, [0, 0, 0], [RANK]))
    # Same answer as the non-chunked backend's kernel.
    info.permutation = None
    torch.testing.assert_close(
        out, embedding_lora_a_fwd(input_ids, weights, info, VOCAB)
    )


def test_rank_larger_than_the_pool_stays_in_its_row():
    weights = _weights()
    input_ids = torch.tensor([10, 20], dtype=torch.int32, device="cuda")
    # Adapter 0 claims rank 2 * RANK in a pool sized for RANK.
    info = _batch_info([1], [0], [2 * RANK, 0], [0])

    out = chunked_embedding_lora_a_forward(input_ids, weights, info, VOCAB)

    torch.testing.assert_close(out[0], weights[0, :, 10])
    # Row 1 is not in any segment and must stay zero.
    torch.testing.assert_close(out[1], torch.zeros(RANK, device="cuda"))
