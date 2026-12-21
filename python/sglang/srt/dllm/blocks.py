"""Token boundaries for block diffusion. All ends are exclusive."""

from __future__ import annotations

from typing import TYPE_CHECKING

import msgspec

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
        causal = separate and start < context_end
        end = context_end if causal else start + config.block_size
        # A mixed step can replay a full block of committed output in DLLM_EXTEND.
        return cls(
            start=start,
            end=end,
            is_prefill=causal if separate else end <= committed_end,
            mode=ForwardMode.EXTEND if causal else ForwardMode.DLLM_EXTEND,
        )
