from __future__ import annotations

from typing import TYPE_CHECKING, Optional

from sglang.srt.configs.draft_parallel import DraftParallelSpec, DraftTPExecution
from sglang.srt.runtime_context import get_spec
from sglang.srt.speculative.draft_parallel import resolve_draft_parallel_layout
from sglang.srt.speculative.draft_utils import is_short_conv_hybrid_config
from sglang.srt.speculative.eagle_worker_v2 import EAGLEWorkerV2

if TYPE_CHECKING:
    from sglang.srt.speculative.adaptive_runtime_state import AdaptiveController


def validate_standalone_draft_model_config(
    draft_model_config,
    *,
    target_vocab_size: int,
) -> None:
    """Raise ValueError if a draft model config is incompatible with STANDALONE."""
    draft_vocab_size = draft_model_config.vocab_size
    if target_vocab_size != draft_vocab_size:
        raise ValueError(
            f"STANDALONE speculative decoding requires the draft model to share the "
            f"same vocabulary as the target model, but got "
            f"target vocab_size={target_vocab_size} and "
            f"draft vocab_size={draft_vocab_size}. "
            f"Use a draft model with a matching vocabulary, or a speculative "
            f"algorithm that supports heterogeneous vocabularies."
        )

    draft_hf_config = getattr(draft_model_config, "hf_config", None)
    if is_short_conv_hybrid_config(draft_hf_config):
        raise ValueError(
            "STANDALONE speculative decoding does not support short-conv "
            f"hybrid draft model ({type(draft_hf_config).__name__}) because "
            "speculative draft attention backends do not carry its "
            "conv-state sidecar (conv_state_metadata). Use an attention-only "
            "draft model or disable speculative decoding."
        )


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

    def _validate_draft_model_config(self) -> None:
        validate_standalone_draft_model_config(
            self.draft_runner.model_config,
            target_vocab_size=self.target_worker.model_runner.model_config.vocab_size,
        )

    def _init_adaptive_controller(self) -> Optional[AdaptiveController]:
        # TODO: Adaptive speculative
        return None
