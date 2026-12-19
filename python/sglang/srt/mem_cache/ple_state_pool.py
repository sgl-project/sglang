"""Per-request PLE side states (short-conv window, N-gram context),
addressed by the request's MambaPool slot and registered on that pool,
so every slot lifecycle event carries them along."""

from __future__ import annotations

import math
from contextlib import nullcontext
from typing import Any, List, Optional, Protocol, Tuple

import torch

from sglang.srt.constants import GPU_MEMORY_TYPE_KV_CACHE
from sglang.srt.mem_cache.utils import maybe_init_custom_mem_pool
from sglang.srt.utils.torch_memory_saver_adapter import TorchMemorySaverAdapter

# State layer IDs are serialized as uint32 by the disaggregation protocols.
# Reserve the largest value for PLE's request-wide N-gram state, which is not
# owned by any model layer.
PLE_NGRAM_STATE_LAYER_ID = (1 << 32) - 1

# The parts a KV pool's layer router names these states by.
SHORT_CONV_PART = "short_conv"
NGRAM_PART = "ngram"


def slot_state_bytes_per_slot(
    *,
    short_conv_layer_ids,
    short_conv_state_shape,
    conv_dtype: torch.dtype,
    ngram_context_len: int,
) -> int:
    """Bytes the PLE side-state pools allocate for one Mamba slot.

    Mirrors ``ShortConvPool.__init__`` / ``NGramPool.__init__`` exactly (keep the
    two in sync); the pools' padding row is not a slot and is priced separately.
    The KV budget runs before the pools exist, so it prices the same declaration
    the pools are built from rather than a second model-side constant.
    """
    total = 0
    if short_conv_layer_ids and short_conv_state_shape is not None:
        total += (
            len(short_conv_layer_ids)
            * math.prod(short_conv_state_shape)
            * conv_dtype.itemsize
        )
    if ngram_context_len:
        total += ngram_context_len * torch.int64.itemsize
    return total


def slot_state_spec_scratch_bytes_per_row(
    *,
    short_conv_layer_ids,
    short_conv_state_shape,
    conv_dtype: torch.dtype,
    ngram_context_len: int,
    speculative_num_draft_tokens: Optional[int],
) -> int:
    """Bytes of ``intermediate_conv_state`` / ``intermediate_context`` per row.

    A row is one request of the verify batch (the pools size this scratch by
    ``spec_state_size``, not by the slot count), so it is priced per request row
    as ``memory_pool.spec_intermediate_bytes_per_req`` does for the GDN scratch
    (#42388) -- not per slot, and not over the request-row count a PD decode or
    attn_dp > 1 would get wrong.
    """
    if speculative_num_draft_tokens is None:
        return 0
    return int(speculative_num_draft_tokens) * slot_state_bytes_per_slot(
        short_conv_layer_ids=short_conv_layer_ids,
        short_conv_state_shape=short_conv_state_shape,
        conv_dtype=conv_dtype,
        ngram_context_len=ngram_context_len,
    )


class SlotIndexedState(Protocol):
    """Per-request state addressed by MambaPool slot index,
    carried through every slot handoff;
    every method must be a no-op when the backing tensor is None (a disabled pool)."""

    def reset_slots(self, indices: torch.Tensor) -> None: ...

    def copy_slots(self, src_index: torch.Tensor, dst_index: torch.Tensor) -> None: ...

    def get_cpu_slots(self, indices: torch.Tensor) -> Any: ...

    def load_cpu_slots(self, data: Any, indices: torch.Tensor) -> None: ...

    def iter_transfer_state_entries(self): ...

    def slot_state_bytes_per_slot(self) -> int: ...

    def slot_state_spec_scratch_bytes_per_row(self) -> int: ...


class ShortConvPool:
    def __init__(
        self,
        *,
        size: int,
        state_shape: Optional[Tuple[int, int]],
        layer_ids: List[int],
        dtype: torch.dtype,
        device: str,
        spec_state_size: int = 0,
        enable_memory_saver: bool = False,
        speculative_num_draft_tokens: Optional[int] = None,
    ):
        self.size = size
        self.device = device
        self.layer_map = {layer_id: i for i, layer_id in enumerate(layer_ids)}
        self.conv_state = None
        self.intermediate_conv_state = None
        if not layer_ids or state_shape is None:
            return

        self.memory_saver_adapter = TorchMemorySaverAdapter.create(
            enable=enable_memory_saver
        )
        self.enable_custom_mem_pool, self.custom_mem_pool, _ = (
            maybe_init_custom_mem_pool(device=self.device)
        )
        with (
            self.memory_saver_adapter.region(GPU_MEMORY_TYPE_KV_CACHE),
            (
                torch.cuda.use_mem_pool(self.custom_mem_pool)
                if self.enable_custom_mem_pool
                else nullcontext()
            ),
        ):
            self.conv_state = torch.zeros(
                size=(len(layer_ids), size + 1) + state_shape,
                dtype=dtype,
                device=device,
            )
            if speculative_num_draft_tokens is not None:
                self.intermediate_conv_state = torch.zeros(
                    size=(
                        len(layer_ids),
                        spec_state_size + 1,
                        speculative_num_draft_tokens,
                    )
                    + state_shape,
                    dtype=dtype,
                    device=device,
                )

    @property
    def enabled(self) -> bool:
        return self.conv_state is not None

    def slot_state_bytes_per_slot(self) -> int:
        """What this pool really allocated per slot (padding row excluded)."""
        if self.conv_state is None:
            return 0
        return int(self.conv_state.numel() * self.conv_state.element_size()) // (
            self.size + 1
        )

    def slot_state_spec_scratch_bytes_per_row(self) -> int:
        if self.intermediate_conv_state is None:
            return 0
        rows = self.intermediate_conv_state.shape[1]
        return (
            int(
                self.intermediate_conv_state.numel()
                * self.intermediate_conv_state.element_size()
            )
            // rows
        )

    def layer_cache(self, layer_id: int) -> torch.Tensor:
        assert self.conv_state is not None
        assert layer_id in self.layer_map
        return self.conv_state[self.layer_map[layer_id]]

    def layer_intermediate_cache(self, layer_id: int) -> Optional[torch.Tensor]:
        if self.intermediate_conv_state is None:
            return None
        assert layer_id in self.layer_map
        return self.intermediate_conv_state[self.layer_map[layer_id]]

    def clear(self):
        # Deliberate no-op: flush_cache() can run while GPU_MEMORY_TYPE_KV_CACHE is
        # paused, and conv_state lives under that tag; reset_slots owns per-slot init.
        pass

    # SlotIndexedState: slot is dim 1, behind the layer dim.

    def reset_slots(self, indices: torch.Tensor) -> None:
        if self.conv_state is not None and indices.numel() > 0:
            self.conv_state[:, indices] = 0

    def copy_slots(self, src_index: torch.Tensor, dst_index: torch.Tensor) -> None:
        if self.conv_state is not None:
            self.conv_state[:, dst_index] = self.conv_state[:, src_index]

    def get_cpu_slots(self, indices: torch.Tensor) -> Any:
        if self.conv_state is None:
            return None
        return self.conv_state[:, indices].to("cpu", non_blocking=True)

    def load_cpu_slots(self, data: Any, indices: torch.Tensor) -> None:
        if self.conv_state is None or data is None:
            return
        self.conv_state[:, indices] = data.to(self.conv_state.device, non_blocking=True)

    def iter_transfer_state_entries(self):
        """Yield replicated per-layer state for PD transfer."""
        if self.conv_state is None:
            return
        for layer_id, layer_index in self.layer_map.items():
            yield (
                "ple_short_conv",
                self.conv_state[layer_index],
                None,
                layer_id,
            )


class NGramPool:
    def __init__(
        self,
        *,
        size: int,
        context_len: int,
        eos_token_id: int,
        device: str,
        spec_state_size: int = 0,
        enable_memory_saver: bool = False,
        speculative_num_draft_tokens: Optional[int] = None,
    ):
        self.size = size
        self.context_len = context_len
        self.eos_token_id = eos_token_id
        self.device = device
        self.context = None
        self.intermediate_context = None
        if context_len <= 0:
            return

        self.memory_saver_adapter = TorchMemorySaverAdapter.create(
            enable=enable_memory_saver
        )
        self.enable_custom_mem_pool, self.custom_mem_pool, _ = (
            maybe_init_custom_mem_pool(device=self.device)
        )
        with (
            self.memory_saver_adapter.region(GPU_MEMORY_TYPE_KV_CACHE),
            (
                torch.cuda.use_mem_pool(self.custom_mem_pool)
                if self.enable_custom_mem_pool
                else nullcontext()
            ),
        ):
            self.context = torch.full(
                (size + 1, context_len),
                eos_token_id,
                dtype=torch.long,
                device=device,
            )
            if speculative_num_draft_tokens is not None:
                self.intermediate_context = torch.full(
                    (spec_state_size + 1, speculative_num_draft_tokens, context_len),
                    eos_token_id,
                    dtype=torch.long,
                    device=device,
                )

    @property
    def enabled(self) -> bool:
        return self.context is not None

    def slot_state_bytes_per_slot(self) -> int:
        """What this pool really allocated per slot (padding row excluded)."""
        if self.context is None:
            return 0
        return int(self.context.numel() * self.context.element_size()) // (
            self.size + 1
        )

    def slot_state_spec_scratch_bytes_per_row(self) -> int:
        if self.intermediate_context is None:
            return 0
        rows = self.intermediate_context.shape[0]
        return (
            int(
                self.intermediate_context.numel()
                * self.intermediate_context.element_size()
            )
            // rows
        )

    def get_context(self, indices: torch.Tensor) -> torch.Tensor:
        assert self.context is not None
        return self.context.index_select(0, indices.to(dtype=torch.long))

    def set_context(self, indices: torch.Tensor, context: torch.Tensor):
        if self.context is not None and indices.numel() > 0:
            self.context[indices.to(dtype=torch.long)] = context.to(
                device=self.context.device, dtype=self.context.dtype
            )

    def set_intermediate_context(
        self, context: torch.Tensor, indices: Optional[torch.Tensor] = None
    ):
        if self.intermediate_context is not None and context.numel() > 0:
            context = context.to(device=self.context.device, dtype=self.context.dtype)
            if indices is None:
                self.intermediate_context[: context.shape[0], : context.shape[1]].copy_(
                    context
                )
            else:
                self.intermediate_context[
                    indices.to(device=self.context.device, dtype=torch.long),
                    : context.shape[1],
                ] = context

    def clear(self):
        # Deliberate no-op: see ShortConvPool.clear(). reset_slots restores the EOS
        # fill per slot.
        pass

    # SlotIndexedState: slot is dim 0, no layer dim.

    def reset_slots(self, indices: torch.Tensor) -> None:
        if self.context is not None and indices.numel() > 0:
            self.context[indices.to(dtype=torch.long)] = self.eos_token_id

    def copy_slots(self, src_index: torch.Tensor, dst_index: torch.Tensor) -> None:
        if self.context is not None:
            src = src_index.to(dtype=torch.long)
            dst = dst_index.to(dtype=torch.long)
            self.context[dst] = self.context[src]

    def get_cpu_slots(self, indices: torch.Tensor) -> Any:
        if self.context is None:
            return None
        return self.context[indices.to(dtype=torch.long)].to("cpu", non_blocking=True)

    def load_cpu_slots(self, data: Any, indices: torch.Tensor) -> None:
        if self.context is None or data is None:
            return
        self.context[indices.to(dtype=torch.long)] = data.to(
            self.context.device, non_blocking=True
        )

    def iter_transfer_state_entries(self):
        """Yield replicated request-wide N-gram history for PD transfer."""
        if self.context is not None:
            yield "ple_ngram", self.context, None, PLE_NGRAM_STATE_LAYER_ID
