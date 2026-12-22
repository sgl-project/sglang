"""Per-request PLE side states (short-conv window, N-gram context),
addressed by the request's MambaPool slot and registered on that pool,
so every slot lifecycle event carries them along."""

from __future__ import annotations

from contextlib import nullcontext
from typing import TYPE_CHECKING, Any, List, Optional, Protocol, Tuple

import torch

from sglang.srt.constants import GPU_MEMORY_TYPE_KV_CACHE
from sglang.srt.mem_cache.utils import maybe_init_custom_mem_pool
from sglang.srt.utils.torch_memory_saver_adapter import TorchMemorySaverAdapter

if TYPE_CHECKING:
    from sglang.srt.mem_cache.state_vmm_backing import SlotStateVmmOwner

# State layer IDs are serialized as uint32 by the disaggregation protocols.
# Reserve the largest value for PLE's request-wide N-gram state, which is not
# owned by any model layer.
PLE_NGRAM_STATE_LAYER_ID = (1 << 32) - 1

# The parts a KV pool's layer router names these states by.
SHORT_CONV_PART = "short_conv"
NGRAM_PART = "ngram"


class SlotIndexedState(Protocol):
    """Per-request state addressed by MambaPool slot index,
    carried through every slot handoff;
    every method must be a no-op when the backing tensor is None (a disabled pool)."""

    def reset_slots(self, indices: torch.Tensor) -> None: ...

    def copy_slots(self, src_index: torch.Tensor, dst_index: torch.Tensor) -> None: ...

    def get_cpu_slots(self, indices: torch.Tensor) -> Any: ...

    def load_cpu_slots(self, data: Any, indices: torch.Tensor) -> None: ...

    def iter_transfer_state_entries(self): ...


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
        slot_backing: Optional[SlotStateVmmOwner] = None,
        slot_scale: int = 1,
    ):
        self.size = size
        self.device = device
        self._slot_backing = slot_backing
        self.track_pool = None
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
            conv_shape = (len(layer_ids), size + 1) + state_shape
            self.conv_state = (
                torch.zeros(size=conv_shape, dtype=dtype, device=device)
                if slot_backing is None
                else slot_backing.alloc(
                    conv_shape, dtype, slot_dim=1, slot_scale=slot_scale
                )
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

    def finalize_slots(self, size: int) -> None:
        """Serve ``size`` slots once the backing owner backed them."""
        if self.conv_state is not None and self._slot_backing is not None:
            self.conv_state = self._slot_backing.live_view(self.conv_state)
        self.size = size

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
        slot_backing: Optional[SlotStateVmmOwner] = None,
        slot_scale: int = 1,
    ):
        self.size = size
        self._slot_backing = slot_backing
        self.track_pool = None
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
            self.context = (
                torch.full(
                    (size + 1, context_len),
                    eos_token_id,
                    dtype=torch.long,
                    device=device,
                )
                if slot_backing is None
                else slot_backing.alloc(
                    (size + 1, context_len),
                    torch.long,
                    slot_dim=0,
                    fill=eos_token_id,
                    slot_scale=slot_scale,
                )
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

    def finalize_slots(self, size: int) -> None:
        """Serve ``size`` slots once the backing owner backed them."""
        if self.context is not None and self._slot_backing is not None:
            self.context = self._slot_backing.live_view(self.context)
        self.size = size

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


class PLECheckpoint:
    """Native PLE snapshots indexed by the same slots as the compressed GDN state."""

    def __init__(
        self,
        short_conv: ShortConvPool,
        ngram: NGramPool,
        size: int,
        slot_backing: Optional[SlotStateVmmOwner] = None,
    ):
        self.active_conv = short_conv
        self.active_ngram = ngram
        conv = short_conv.conv_state
        self.conv = ShortConvPool(
            size=size,
            state_shape=tuple(conv.shape[2:]) if conv is not None else None,
            layer_ids=list(short_conv.layer_map),
            dtype=conv.dtype if conv is not None else torch.bfloat16,
            device=short_conv.device,
            slot_backing=slot_backing,
            slot_scale=2,
        )
        self.ngram = NGramPool(
            size=size,
            context_len=ngram.context_len,
            eos_token_id=ngram.eos_token_id,
            device=ngram.device,
            slot_backing=slot_backing,
            slot_scale=2,
        )

    def enable_direct_tracking(self) -> None:
        # Keep reads and working writes on the active pools. Tracking indices
        # address the checkpoint pools even when the two slot IDs coincide.
        self.active_conv.track_pool = self.conv
        self.active_ngram.track_pool = self.ngram

    def finalize_slots(self, size: int) -> None:
        self.conv.finalize_slots(size)
        self.ngram.finalize_slots(size)

    def store(self, active: torch.Tensor, checkpoint: torch.Tensor) -> None:
        if self.conv.enabled:
            self.conv.conv_state[:, checkpoint] = self.active_conv.conv_state[:, active]
        if self.ngram.enabled:
            self.ngram.set_context(checkpoint, self.active_ngram.get_context(active))

    def restore(self, checkpoint: torch.Tensor, active: torch.Tensor) -> None:
        if self.conv.enabled:
            self.active_conv.conv_state[:, active] = self.conv.conv_state[:, checkpoint]
        if self.ngram.enabled:
            self.active_ngram.set_context(active, self.ngram.get_context(checkpoint))

    def mem_usage_bytes(self) -> int:
        return sum(
            t.nbytes
            for t in (self.conv.conv_state, self.ngram.context)
            if t is not None
        )
