from __future__ import annotations

from typing import TYPE_CHECKING, Optional

from sglang.kernels.ops.speculative.cache_locs import (
    assign_extend_cache_locs_uniform_func,
)
from sglang.srt.configs.draft_parallel import DraftParallelSpec, DraftTPExecution
from sglang.srt.runtime_context import get_spec
from sglang.srt.speculative.draft_parallel import resolve_draft_parallel_layout
from sglang.srt.speculative.eagle_draft_extend import _run_draft_extend_for_prefill
from sglang.srt.speculative.eagle_worker_v2 import EAGLEWorkerV2
from sglang.srt.speculative.standalone_utils import (
    decode_batch_past_bonus,
    prefill_batch_with_bonus,
)

if TYPE_CHECKING:
    import torch

    from sglang.srt.managers.schedule_batch import ScheduleBatch
    from sglang.srt.managers.utils import GenerationBatchResult
    from sglang.srt.mem_cache.kv.alloc.iteration_ids import IterationIds
    from sglang.srt.speculative.adaptive_runtime_state import AdaptiveController
    from sglang.srt.speculative.eagle_info import EagleDraftInput


class StandaloneWorkerV2(EAGLEWorkerV2):
    """EAGLEWorkerV2 variant whose draft model keeps its own embeddings and lm_head."""

    def _resolve_draft_parallel_layout(self):
        # Retain the target's attention topology when swapping TP groups.
        return resolve_draft_parallel_layout(
            DraftParallelSpec(tp_execution=DraftTPExecution.TARGET_LAYOUT)
        )

    def _init_dsa_index_share_state(self) -> None:
        self.index_share_for_mtp_iteration = (
            getattr(
                self.draft_runner.model_config.hf_config,
                "index_share_for_mtp_iteration",
                False,
            )
            and self.topk == 1
        )
        self.dsa_seed_topk_width = None
        self.seed_dsa_topk_from_draft_extend = False

    def _can_split_prefill_draft_extend(self) -> bool:
        # The KV-only prefill split is for NextN drafts.
        return False

    def _maybe_share_embed_before_pool_sizing(self) -> None:
        pass

    def _share_target_embed_and_head(self) -> None:
        if get_spec().speculative_token_map is not None:
            raise ValueError(
                "--speculative-token-map is not supported for STANDALONE "
                "speculative decoding because the draft model uses its own "
                "full-vocabulary embedding and lm_head."
            )
        self.target_embed_and_head_shared = True

    def init_lm_head(self) -> None:
        # Standalone drafts use their own embeddings and lm_head.
        pass

    def _draft_extend_for_prefill(
        self,
        batch: ScheduleBatch,
        target_hidden_states: Optional[torch.Tensor],
        next_token_ids: torch.Tensor,
        mm_input_embeds: Optional[torch.Tensor] = None,
        iteration_ids: Optional[IterationIds] = None,
    ) -> EagleDraftInput:
        self.draft_runtime.note_draft_extend()
        if not batch.forward_mode.is_idle():
            batch = prefill_batch_with_bonus(
                batch,
                bonus_tokens=next_token_ids,
                req_to_token=self.req_to_token_pool.req_to_token,
            )
        # mm_input_embeds and iteration_ids describe the target's rows.
        return _run_draft_extend_for_prefill(
            batch,
            draft_runner=self.draft_runner,
            target_hidden_states=target_hidden_states,
            next_token_ids=next_token_ids,
            speculative_algorithm=self.speculative_algorithm,
            topk=self.topk,
            use_fused_draft_sample=self.use_fused_draft_sample,
            mm_input_embeds=None,
        )

    def _prepare_draft_decode_batch(self, batch: ScheduleBatch) -> ScheduleBatch:
        if batch.forward_mode.is_idle():
            return batch
        return decode_batch_past_bonus(batch)

    def _draft_extend_for_decode(
        self,
        batch: ScheduleBatch,
        batch_result: GenerationBatchResult,
        *,
        iteration_ids: Optional[IterationIds] = None,
    ) -> None:
        if not batch.forward_mode.is_idle():
            batch = decode_batch_past_bonus(batch)
            batch.out_cache_loc = assign_extend_cache_locs_uniform_func(
                req_pool_indices=batch.req_pool_indices,
                req_to_token=self.req_to_token_pool.req_to_token,
                start_offset=batch.seq_lens,
                batch_size=len(batch.seq_lens),
                draft_token_num=self.speculative_num_draft_tokens,
                device=self.device,
            )
        # iteration_ids describe the target's window.
        super()._draft_extend_for_decode(batch, batch_result)

    def _validate_draft_model_config(self) -> None:
        self._validate_vocab_compatibility(
            target_vocab_size=self.target_worker.model_runner.model_config.vocab_size,
        )

    def _init_adaptive_controller(self) -> Optional[AdaptiveController]:
        # TODO: Adaptive speculative
        return None

    def _validate_vocab_compatibility(
        self,
        target_vocab_size: int,
    ) -> None:
        """Raise ValueError if the draft and target vocabularies are incompatible."""
        draft_vocab_size = self.draft_runner.model_config.vocab_size
        if target_vocab_size != draft_vocab_size:
            raise ValueError(
                f"STANDALONE speculative decoding requires the draft model to share the "
                f"same vocabulary as the target model, but got "
                f"target vocab_size={target_vocab_size} and "
                f"draft vocab_size={draft_vocab_size}. "
                f"Use a draft model with a matching vocabulary, or a speculative "
                f"algorithm that supports heterogeneous vocabularies."
            )
