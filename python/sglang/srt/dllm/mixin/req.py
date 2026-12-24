from __future__ import annotations

import enum
from array import array
from typing import TYPE_CHECKING, Optional

from sglang.srt.dllm.blocks import DllmStep, match_limit
from sglang.srt.dllm.config import DllmConfig
from sglang.srt.model_executor.forward_mode import ForwardMode

if TYPE_CHECKING:
    from sglang.srt.dllm.overlap import DllmBlock
    from sglang.srt.managers.req import Req


class DllmReqPhase(str, enum.Enum):
    STAGING_PREFILL = "staging_prefill"
    STAGING_DECODE = "staging_decode"
    INCOMING_PREFILL = "incoming_prefill"
    INCOMING_DECODE = "incoming_decode"


class ReqDllmMixin:
    def init_diffusion_llm(self: Req, dllm_config: DllmConfig):
        self.dllm_config = dllm_config
        self.dllm_block_offset = 0
        self.reset_dllm_progress()

    def reset_dllm_progress(self: Req):
        self.dllm_initialized = False
        self.dllm_has_literal_mask: Optional[bool] = None
        self.dllm_block: Optional[DllmBlock] = None
        self.dllm_incomplete_ids = array("q")
        self.dllm_algo_state = None
        self.dllm_pair_pending = None
        self.dllm_pair_applied_offset = None
        self.dllm_pair_future_width = None
        self.dllm_phase: Optional[DllmReqPhase] = None
        if self.dllm_config is None:
            return
        # A retracted request re-encodes its output too.
        if (
            self.dllm_config.requires_separate_context_encoding
            or self.seqlen >= self.dllm_config.block_size
        ):
            self.dllm_phase = DllmReqPhase.INCOMING_PREFILL
        else:
            self.dllm_phase = DllmReqPhase.INCOMING_DECODE

    def is_dllm(self: Req) -> bool:
        return self.dllm_config is not None

    def is_dllm_prefill(self: Req) -> bool:
        return self.dllm_phase in [
            DllmReqPhase.STAGING_PREFILL,
            DllmReqPhase.INCOMING_PREFILL,
        ]

    def dllm_match_limit(self: Req, key_limit: int) -> int:
        return match_limit(
            self.dllm_config,
            key_limit=key_limit,
            committed_end=self.seqlen,
            context_end=self.dllm_block_offset,
        )

    def next_dllm_step(self: Req) -> DllmStep:
        if self.dllm_incomplete_ids:
            return DllmStep(
                start=self.prefix_len,
                end=self.prefix_len + self.dllm_config.block_size,
                is_prefill=False,
                mode=ForwardMode.DLLM_EXTEND,
            )
        return DllmStep.at_prefix(
            self.dllm_config,
            start=self.prefix_len,
            committed_end=self.seqlen,
            context_end=self.dllm_block_offset,
        )

    def determine_dllm_phase(self: Req):
        if not self.dllm_initialized:
            # A host load may have extended the prefix since matching.
            self._update_block_offset_for_dllm()
            self.dllm_initialized = True
        if self.dllm_incomplete_ids:
            self.dllm_phase = DllmReqPhase.STAGING_DECODE
            return

        step = self.next_dllm_step()
        if not self.dllm_config.requires_separate_context_encoding and step.end > len(
            self.full_untruncated_fill_ids
        ):
            return
        self.dllm_phase = (
            DllmReqPhase.STAGING_PREFILL
            if step.is_prefill
            else DllmReqPhase.STAGING_DECODE
        )

    def commit_dllm_block(self: Req, token_ids: list[int]) -> list[int]:
        """Restore the cache key and return only the newly generated suffix."""
        self.dllm_incomplete_ids = array("q")
        self.dllm_algo_state = None
        # Admission can leave a synthetic tail beyond the launched block.
        start = self.extend_end - len(token_ids)
        self.full_untruncated_fill_ids[start : self.extend_end] = array("q", token_ids)
        if self.extend_end <= self.seqlen:
            return []
        if start < self.seqlen:
            return token_ids[self.seqlen - start :]
        return token_ids

    def _init_fill_ids_for_dllm(self: Req):
        if self.dllm_incomplete_ids:
            prefix_len = self.prefix_len
            assert len(self.dllm_incomplete_ids) == self.dllm_config.block_size
            self.full_untruncated_fill_ids = (
                self.full_untruncated_fill_ids[:prefix_len] + self.dllm_incomplete_ids
            )
            # Admission sets extend_end, including on a revisit.
            return

        if self.dllm_has_literal_mask is None:
            # Retries rematch a changing prefix over the same committed tokens.
            # Retraction starts a new prompt that also includes generated output.
            mask_id = self.dllm_config.mask_id
            self.dllm_has_literal_mask = (
                mask_id in self.origin_input_ids or mask_id in self.output_ids
            )

        if self.dllm_config.requires_separate_context_encoding:
            self.refresh_fill_ids()
            self.dllm_block_offset = self.seqlen
            if self.dllm_initialized:
                self.full_untruncated_fill_ids.extend([0] * self.dllm_config.block_size)
        else:
            self.dllm_block_offset = (
                0
                if not self.dllm_initialized
                else self.dllm_block_offset + self.dllm_config.block_size
            )
            self.full_untruncated_fill_ids = (
                self.origin_input_ids
                + self.output_ids
                + array(
                    "q",
                    [self.dllm_config.mask_id] * self.dllm_config.block_size,
                )
            )
        if self.dllm_pair_pending is not None:
            from sglang.srt.dllm.refresh_pair_serving import apply_prefetch

            apply_prefetch(self)

    def _update_block_offset_for_dllm(self):
        prefix_len = self.prefix_len
        if self.dllm_config.requires_separate_context_encoding:
            assert prefix_len <= self.dllm_block_offset
        else:
            assert prefix_len % self.dllm_config.block_size == 0, (
                f"Unexpected prefix len: {prefix_len}"
            )
            if prefix_len > self.dllm_block_offset:
                self.dllm_block_offset = prefix_len
