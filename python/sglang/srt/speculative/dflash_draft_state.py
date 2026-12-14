from __future__ import annotations

from typing import TYPE_CHECKING, List, Optional

import torch

from sglang.srt.mem_cache.kv.decl import STATE_PART
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_context import ForwardContext, forward_context
from sglang.srt.speculative.dflash_kda_forward import FusedKDAForwardHelper

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import ScheduleBatch
    from sglang.srt.mem_cache.kv.alloc.iteration_ids import IterationIds
    from sglang.srt.model_executor.model_runner import ModelRunner
    from sglang.srt.models.dflash import DFlashDecoderLayer


class DFlashDraftState:
    def __init__(
        self,
        *,
        draft_runner: ModelRunner,
        kda_layers: List[DFlashDecoderLayer],
    ) -> None:
        self._runner = draft_runner
        self._kda_layers = kda_layers
        self._helper: Optional[FusedKDAForwardHelper] = None

    def prepare_prefill_state_forward(
        self, batch: ScheduleBatch, iteration_ids: IterationIds
    ) -> ForwardBatch:
        forward_batch = ForwardBatch.init_new(
            batch,
            self._runner,
            return_hidden_states_before_norm=False,
            iteration_ids=iteration_ids,
        )
        self._clear_and_copy_slots(batch)
        self._init_state_metadata(forward_batch)
        return forward_batch

    def prepare_verify_state_forward(
        self, block_batch: ForwardBatch, batch: ScheduleBatch
    ) -> ForwardBatch:
        block_batch.mamba_track_indices = batch.mamba_track_indices
        self._init_state_metadata(block_batch)
        return block_batch

    def forward_update_state(
        self, *, ctx_hidden: torch.Tensor, forward_batch: ForwardBatch
    ) -> None:
        if self._helper is None:
            self._helper = FusedKDAForwardHelper(
                [layer.self_attn for layer in self._kda_layers]
            )
        with forward_context(ForwardContext(attn_backend=self._runner.attn_backend)):
            for layer, mixed_qkv, forget_gate, beta in zip(
                self._kda_layers, *self._helper.project(ctx_hidden)
            ):
                layer.self_attn.update_state(
                    forward_batch,
                    mixed_qkv=mixed_qkv,
                    forget_gate=forget_gate,
                    beta=beta,
                )

    def _init_state_metadata(self, forward_batch: ForwardBatch) -> None:
        self._runner.attn_backend.linear_attn_backend.init_forward_metadata(
            forward_batch
        )

    def _state_pool(self):
        return self._runner.token_to_kv_pool.layer_router.part_view(STATE_PART)

    def _state_ids(self):
        return self._runner.runner_ids.state_ids(
            self._runner.req_to_token_pool.state_sub_pool
        )

    def _clear_and_copy_slots(self, batch: ScheduleBatch) -> None:
        pool = self._state_pool()
        state_ids = self._state_ids()
        if batch.mamba_clear_indices is not None:
            pool.clear_slots(state_ids.ids(batch.mamba_clear_indices))
        if batch.mamba_cow_src_indices is not None:
            pool.copy_from(
                state_ids.ids(batch.mamba_cow_src_indices),
                state_ids.ids(batch.mamba_cow_dst_indices),
            )


class NoDraftState:
    def prepare_prefill_state_forward(self, batch, iteration_ids) -> None:
        return None

    def prepare_verify_state_forward(self, block_batch, batch) -> None:
        return None

    def forward_update_state(self, *, ctx_hidden, forward_batch) -> None:
        pass
