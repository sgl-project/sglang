"""Token boundaries for block diffusion. All ends are exclusive."""

from __future__ import annotations

from typing import TYPE_CHECKING

import msgspec

from sglang.srt.dllm.config import uses_multi_block_prefill
from sglang.srt.model_executor.forward_mode import ForwardMode

if TYPE_CHECKING:
    from sglang.srt.dllm.config import DllmConfig


def match_limit(
    config: DllmConfig, *, key_limit: int, committed_end: int, context_end: int
) -> int:
    # A partial bidirectional block depends on the rest of the block. Synthetic
    # masks cannot match even when a cached prompt contains literal mask IDs.
    if config.requires_separate_context_encoding:
        key_limit = min(key_limit, context_end)
    return min(key_limit, committed_end) // config.block_size * config.block_size


class OutputBlocks(msgspec.Struct, frozen=True):
    """Output positions relative to the start of the first denoising block."""

    width: int
    used: int

    @classmethod
    def at_input(cls, config: DllmConfig, input_tokens: int) -> OutputBlocks:
        # A mixed block can already contain the end of the prompt.
        used = (
            0
            if config.requires_separate_context_encoding
            else input_tokens % config.block_size
        )
        return cls(width=config.block_size, used=used)

    def span(self, requested: int) -> int:
        """KV positions through the final block, including its unused tail."""
        end = self.used + max(1, requested)
        return -(-end // self.width) * self.width - self.used

    def clip(self, requested: int, available: int) -> int | None:
        """Keep the logical limit if it fits. Even zero output needs a first block."""
        capacity = (self.used + available) // self.width * self.width - self.used
        return min(requested, capacity) if capacity > 0 else None


class DllmStep(msgspec.Struct, frozen=True, kw_only=True):
    """One logical step at a known prefix, before any causal context cut."""

    start: int
    end: int
    is_prefill: bool
    mode: ForwardMode

    @property
    def width(self) -> int:
        return self.end - self.start

    @classmethod
    def at_prefix(
        cls, config: DllmConfig, *, start: int, committed_end: int, context_end: int
    ) -> DllmStep:
        separate = config.requires_separate_context_encoding
        if separate:
            causal = start < context_end
            end = context_end if causal else start + config.block_size
            return cls(
                start=start,
                end=end,
                is_prefill=causal,
                mode=ForwardMode.EXTEND if causal else ForwardMode.DLLM_EXTEND,
            )
        pure_prefill_end = committed_end // config.block_size * config.block_size
        is_prefill = start + config.block_size <= pure_prefill_end
        if is_prefill and uses_multi_block_prefill(config):
            end = min(pure_prefill_end, start + config.prefill_block_size)
            return cls(
                start=start,
                end=end,
                is_prefill=True,
                mode=ForwardMode.EXTEND,
            )
        return cls(
            start=start,
            end=start + config.block_size,
            is_prefill=is_prefill,
            mode=ForwardMode.DLLM_EXTEND,
        )
