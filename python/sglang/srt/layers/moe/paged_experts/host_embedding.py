"""Input embedding tables in pinned host memory under Paged Experts.

A step looks up one row per token, so the table does not have to be in VRAM: the GPU reads just
those rows from pinned host memory, through its device address, with the stock embedding kernel.
On a card that pages experts, every byte of VRAM is expert slots; the table moved out (0.6 GB on
Qwen3-30B-A3B, 1 GB on DeepSeek-V4) goes to them, through auto-sizing or the KV cache.

Done once after loading, before the KV cache and the slots are sized, for the token input
embedding: the ``VocabParallelEmbedding`` that is not an LM head and has the config's vocabulary
and hidden size. Other tables stay: one that is read densely (a vision position table is
interpolated over nearly all of its rows per image) would be slow from host memory, and they are
small. The table moves only if it has the unquantized method, is not sharded and shares its
weight with no other parameter of the model (an LM head tied to it reads the whole table per
token, which pinned memory would serve at link speed).

The weight itself becomes the device view of the pinned table. There is one copy of the table,
and whatever uses the weight (the layer's embedding method, a weight loader writing new values,
a draft model handed the target's table) reads and writes that copy as it would the GPU table.
Each process decides from its own parameters, so pipeline ranks need no shared view of a tie.

Where the experts have a host budget (the disk tier's flags), the table's pinned memory comes
out of it (``planned_bytes``), so a host that pins as much as it may still does, and the table
moves only if it was reserved there. If the experts fit in that budget only without the table,
it stays on the GPU: a few slots are not worth sending experts to disk. Without a budget the
experts are pinned first, and the table moves only if what the host has left (within the
container's limit, less the reserve HiCache leaves) holds it. If pinning fails, the table stays
on the GPU too.

CUDA (and ROCm, which reports cuda) only: the device view needs the pinned pages' device address.
On other accelerators every table stays in device memory and nothing is reserved.
"""

from __future__ import annotations

import logging
from typing import List, Tuple

import torch

from sglang.srt.layers.moe.paged_experts.store import _pin_until_freed, accelerator_type

logger = logging.getLogger(__name__)

_GIB = 1 << 30


class _DeviceView:
    """``__cuda_array_interface__`` of a pinned host buffer at its device address (int16 rows:
    the interface has no bfloat16). The tensor made from it keeps it alive, and it keeps
    ``host`` (whose pages stay registered while it lives) alive in turn."""

    def __init__(self, host: torch.Tensor, address: int):
        self.host = host
        self.__cuda_array_interface__ = {
            "shape": tuple(host.shape),
            "typestr": {2: "<i2", 4: "<i4"}[host.element_size()],
            "data": (address, False),
            "strides": None,
            "version": 3,
        }


def host_table(weight: torch.Tensor) -> torch.Tensor:
    """A copy of ``weight`` in pinned host memory, as a tensor on ``weight``'s device that
    reads and writes the host pages."""
    from sglang.kernels.ops.moe.paged_experts import paged_experts_host_device_pointer

    host = _pin_until_freed(weight.shape, weight.dtype)
    host.copy_(weight)
    view = _DeviceView(host, paged_experts_host_device_pointer(host))
    return torch.as_tensor(view, device=weight.device).view(weight.dtype)


def _supported() -> bool:
    """Whether this accelerator can read pinned host memory through a device address."""
    return accelerator_type() == "cuda"


def _main_table_stays() -> bool:
    """The config ties the LM head to the input embedding: on one GPU they share one
    parameter, which stays (see ``_why_not``), so nothing is reserved for it."""
    from sglang.srt.runtime_context import process_model_config

    text = getattr(process_model_config(), "hf_text_config", None)
    return bool(getattr(text, "tie_word_embeddings", False))


def _kept_for_experts() -> bool:
    """The host budget found that every expert fits in host memory only without the table
    (``disk_tier.host_memory_budget_bytes``), so the tables stay on the GPU."""
    from sglang.srt.layers.moe.paged_experts.disk_tier import current_model

    return current_model().embedding_stays


def _token_table() -> Tuple[int, int, torch.dtype]:
    """Vocabulary, hidden size and dtype of the token input embedding, from the model config."""
    from sglang.srt.runtime_context import process_model_config

    config = process_model_config()
    text = getattr(config, "hf_text_config", None)
    vocab = getattr(config, "vocab_size", 0) or getattr(text, "vocab_size", 0)
    hidden = getattr(config, "hidden_size", 0) or getattr(text, "hidden_size", 0)
    dtype = getattr(config, "dtype", torch.bfloat16)
    if not isinstance(dtype, torch.dtype):
        dtype = torch.bfloat16
    return int(vocab), int(hidden), dtype


def planned_bytes() -> int:
    """Pinned host memory the input embedding will take once moved (0 if it will stay on the
    GPU), from the model config: the host budget for the experts is measured before the table
    exists, so the table is reserved out of it. A tied table or one sharded across GPUs stays."""
    from sglang.srt.runtime_context import get_parallel

    if (
        not _supported()
        or get_parallel().tp_size != 1
        or _main_table_stays()
        or _kept_for_experts()
    ):
        return 0
    vocab, hidden, dtype = _token_table()
    return vocab * hidden * dtype.itemsize


def _why_not(module, shared: set) -> str:
    from sglang.srt.layers.quantization.unquant import UnquantizedEmbeddingMethod

    weight = module.weight
    if type(module.quant_method) is not UnquantizedEmbeddingMethod:
        return "a quantized embedding"
    if module.tp_size != 1:
        return "sharded across GPUs"
    if not weight.is_cuda or weight.dim() != 2:
        return "no 2D table on the GPU"
    if weight.element_size() not in (2, 4):
        return f"dtype {weight.dtype}"
    if weight.untyped_storage().data_ptr() in shared:
        return "its weight is shared with another parameter (e.g. a tied LM head)"
    return ""


def _host_room_bytes() -> int:
    """Host memory the process may still pin (within the container's limit, less the reserve
    HiCache also leaves), measured now, after the experts were pinned; 0 if it cannot be read."""
    from sglang.srt.mem_cache.pool_host.base import host_memory_budget_plain_hugetlb
    from sglang.srt.mem_cache.storage.mmap.mmap_allocator import HUGEPAGE_MODE_OFF

    try:
        budget, _ = host_memory_budget_plain_hugetlb(
            auto_size=True, page_size_and_mode=(0, HUGEPAGE_MODE_OFF)
        )
    except (RuntimeError, ValueError, KeyError):
        return 0
    return max(0, int(budget))


def move_input_embeddings_to_host(model: torch.nn.Module) -> List[str]:
    """Move the token input embedding of ``model`` to pinned host memory; returns the names of
    the layers moved (at most one)."""
    from sglang.srt.layers.vocab_parallel_embedding import (
        ParallelLMHead,
        VocabParallelEmbedding,
    )

    if not _supported():
        logger.info(
            "Paged experts: input embeddings stay in device memory on %s",
            accelerator_type(),
        )
        return []
    if _kept_for_experts():
        logger.info(
            "Paged experts: input embeddings stay on the GPU: every expert fits in "
            "host memory only without them"
        )
        return []

    from sglang.srt.layers.moe.paged_experts.disk_tier import current_model

    # Storages that more than one parameter name points at (tied weights).
    seen, shared = set(), set()
    for _, param in model.named_parameters(remove_duplicate=False):
        ptr = param.untyped_storage().data_ptr()
        (shared if ptr in seen else seen).add(ptr)

    vocab, hidden, _ = _token_table()
    budgeted = current_model().budget_measured
    reserved = current_model().embedding_reserved
    for name, module in model.named_modules():
        if not isinstance(module, VocabParallelEmbedding) or isinstance(
            module, ParallelLMHead
        ):
            continue
        if module.org_vocab_size != vocab or module.embedding_dim != hidden:
            logger.info(
                "Paged experts: the embedding %s stays on the GPU (not the token input "
                "embedding)",
                name,
            )
            continue
        why = _why_not(module, shared)
        weight = module.weight
        nbytes = weight.numel() * weight.element_size()
        if not why and budgeted and not reserved:
            why = "no host memory was reserved for it in the experts' budget"
        if not why and not budgeted:
            room = _host_room_bytes()
            if nbytes > room:
                why = (
                    f"{nbytes / _GIB:.2f} GiB, the host has {room / _GIB:.2f} GiB left "
                    "to pin after the experts"
                )
        if why:
            logger.info(
                "Paged experts: the embedding %s stays on the GPU (%s)", name, why
            )
            return []
        try:
            table = host_table(weight.data)
        except RuntimeError as e:  # e.g. the host cannot pin more memory
            logger.warning(
                "Paged experts: the embedding %s stays on the GPU: %s", name, e
            )
            return []
        weight.data = table
        torch.cuda.empty_cache()
        logger.info(
            "Paged experts: input embedding %s (%.2f GiB) read from pinned host memory "
            "(%s)",
            name,
            nbytes / _GIB,
            (
                f"{reserved / _GIB:.2f} GiB reserved in the experts' host budget"
                if budgeted
                else "no expert host budget; it fits what the host has left"
            ),
        )
        return [name]
    return []
