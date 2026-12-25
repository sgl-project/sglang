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

"""Replay and split-K fixtures for chunked-SGMV LoRA."""

import torch

from sglang.srt.lora.utils import LoRABatchInfo

BS = 8
NUM_LORAS = 5
MAX_RANK = 8


def make_batch_info():
    return LoRABatchInfo(
        use_cuda_graph=True,
        bs=BS,
        num_segments=None,
        max_len=16,
        seg_lens=None,
        seg_indptr=torch.zeros(BS + 1, dtype=torch.int32, device="cuda"),
        weight_indices=torch.zeros(BS, dtype=torch.int32, device="cuda"),
        lora_ranks=torch.zeros(NUM_LORAS, dtype=torch.int32, device="cuda"),
        scalings=torch.ones(NUM_LORAS, dtype=torch.float, device="cuda"),
        permutation=torch.arange(BS, dtype=torch.int32, device="cuda"),
    )


def set_segment_state(batch_info, *, active):
    if active:
        lora_ranks = [MAX_RANK] * NUM_LORAS
        weight_indices = [1, 2, 3, 4]
        seg_indptr = [0, 2, 4, 6, BS]
    else:
        lora_ranks = [0] * NUM_LORAS
        weight_indices = [0]
        seg_indptr = [0, BS]

    num_segments = len(weight_indices)
    batch_info.lora_ranks.copy_(
        torch.tensor(lora_ranks, dtype=torch.int32, device="cuda")
    )
    batch_info.weight_indices.zero_()
    batch_info.weight_indices[:num_segments].copy_(
        torch.tensor(weight_indices, dtype=torch.int32, device="cuda")
    )
    batch_info.seg_indptr.fill_(seg_indptr[-1])
    batch_info.seg_indptr[: num_segments + 1].copy_(
        torch.tensor(seg_indptr, dtype=torch.int32, device="cuda")
    )
    batch_info.num_segments = num_segments


def set_mixed_segment_state(batch_info, *, active):
    set_segment_state(batch_info, active=active)
    if active:
        batch_info.lora_ranks.copy_(
            torch.tensor([0, 8, 16, 32, 0], dtype=torch.int32, device="cuda")
        )
    batch_info.permutation.copy_(
        torch.tensor([0, 4, 1, 5, 2, 6, 3, 7], dtype=torch.int32, device="cuda")
    )
    batch_info.scalings.copy_(torch.tensor([1.0, -0.7, 1.0, 1.5, 0.3], device="cuda"))
