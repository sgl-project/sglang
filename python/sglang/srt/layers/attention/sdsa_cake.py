# Copyright 2026 SGLang Team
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
"""Whether SDSA can attend an NVFP4 KV cache directly with FlashInfer's Cake
kernels (``flashinfer.sdsa.core_attention_nvfp4``).

Those kernels read one fused tensor per layer, ``[pages, 2, 64, 144]`` uint8
(K data, K scales, V data, V scales of a 64-token page), so the choice is made
when the KV pool is allocated. Without them SDSA keeps converting the NVFP4
pages to FP8 for trtllm-gen.
"""

from __future__ import annotations

import functools
import inspect
import logging

import torch

logger = logging.getLogger(__name__)

CAKE_PAGE_SIZE = 64
CAKE_HEAD_DIM = 256
CAKE_HEADS = 32
CAKE_TOP_K = 2048


@functools.cache
def _cake_kernels_loaded(device_index: int) -> bool:
    """Whether the installed FlashInfer has the LSE-capable Cake wrapper and the
    SM103 kernels load (they need CUDA 13.4 or newer to build)."""
    try:
        from flashinfer import cake_sdsa_nvfp4
        from flashinfer.sdsa import core_attention_nvfp4

        params = inspect.signature(core_attention_nvfp4).parameters
        if not {"lse", "lengths", "shared_block_table"} <= params.keys():
            return False
        device = torch.device("cuda", device_index)
        return (
            cake_sdsa_nvfp4.target_of(device) == "sm103"
            and cake_sdsa_nvfp4.module("sm103") is not None
        )
    except Exception as error:  # an old or partial FlashInfer
        logger.info("Cake NVFP4 attention is unavailable: %s", error)
        return False


def cake_nvfp4_available(
    device: torch.device,
    *,
    head_dim: int,
    num_heads: int,
    index_topk: int,
    page_size: int,
) -> bool:
    """Whether SDSA runs its NVFP4 attention on Cake for this model on ``device``:
    an SM103 GPU with the kernels, 64-token pages and Cake's shapes (one KV head
    of 256, at most 32 query heads, ``index_topk`` 2048)."""
    if (
        head_dim != CAKE_HEAD_DIM
        or page_size != CAKE_PAGE_SIZE
        or not 0 < num_heads <= CAKE_HEADS
        or index_topk != CAKE_TOP_K
    ):
        return False
    if device.type != "cuda":
        return False
    return _cake_kernels_loaded(
        device.index if device.index is not None else torch.cuda.current_device()
    )
