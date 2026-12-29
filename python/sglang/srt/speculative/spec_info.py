from __future__ import annotations

from abc import ABC
from enum import Enum, IntEnum, auto
from typing import TYPE_CHECKING, Callable, List, Optional, Tuple, Type, Union

import torch

from sglang.srt.arg_groups.model_override_base import model_config_of, resolving_view
from sglang.srt.runtime_context import get_spec as get_spec_config
from sglang.srt.speculative.dfly_validation import dfly_targets_hy4_flash
from sglang.srt.speculative.spec_registry import (
    _RESERVED_ALIASES,
    CustomSpecAlgo,
    ServerArgsValidator,
    WorkerFactory,
)
from sglang.srt.speculative.spec_registry import get_spec as _get_registered_spec
from sglang.srt.speculative.spec_registry import (
    register_algorithm as _register_algorithm,
)

if TYPE_CHECKING:
    from sglang.srt.managers.overlap_utils import FutureMap
    from sglang.srt.managers.schedule_batch import ScheduleBatch
    from sglang.srt.managers.tp_worker import TpModelWorker
    from sglang.srt.server_args import ServerArgs
    from sglang.srt.speculative.base_spec_worker import BaseSpecWorker
    from sglang.srt.speculative.ngram_worker import NGRAMWorker


def eagle_family_draft_moe_backends(algorithm) -> tuple[bool, bool]:
    """The draft MoE build policy of EAGLE-style workers: EAGLE, frozen-KV MTP
    and STANDALONE drafts take their own runner and all-to-all backend,
    multi-layer EAGLE drafts their own runner only, and every other draft the
    target's."""
    from sglang.srt.runtime_context import get_spec

    if algorithm.is_frozen_kv_mtp() or algorithm.is_standalone():
        return True, True
    if algorithm.is_eagle():
        return True, not get_spec().enable_multi_layer_eagle
    return False, False


class SpeculativeAlgorithm(Enum):
    """Builtin speculative decoding algorithms. Plugin-registered ones are
    ``CustomSpecAlgo`` instances; ``from_string`` returns either type, and
    both expose the same ``is_*()`` / ``create_worker`` interface so callers
    dispatch uniformly without isinstance checks.
    """

    DFLASH = auto()
    UNO = auto()
    DSPARK = auto()
    DFLY = auto()
    EAGLE = auto()
    EAGLE3 = auto()
    FROZEN_KV_MTP = auto()
    STANDALONE = auto()
    NGRAM = auto()
    NONE = auto()
    CLOVER = auto()

    @classmethod
    def from_string(
        cls, name: Optional[str]
    ) -> Union[SpeculativeAlgorithm, CustomSpecAlgo]:
        if name is None:
            return cls.NONE
        upper = name.upper()
        if upper == "DSPINE":
            return cls.DFLASH
        try:
            return cls[upper]
        except KeyError:
            pass
        if upper in _RESERVED_ALIASES:
            return cls.EAGLE
        spec = _get_registered_spec(upper)
        if spec is not None:
            return spec
        raise ValueError(f"Unknown speculative algorithm name: {name}")

    @classmethod
    def register(
        cls,
        name: str,
        *,
        supports_overlap: bool = False,
        validate_server_args: Optional[ServerArgsValidator] = None,
        spec_class: Type[CustomSpecAlgo] = CustomSpecAlgo,
    ) -> Callable[[WorkerFactory], WorkerFactory]:
        """Decorator to register a plugin speculative algorithm. The factory
        takes ``server_args`` and returns the worker class. Pass a
        ``CustomSpecAlgo`` subclass via ``spec_class`` to override any
        ``is_*()`` / ``create_worker`` method.

        Example:
            @SpeculativeAlgorithm.register("MY_SPEC", supports_overlap=False)
            def _factory(server_args):
                return MySpecWorker
        """
        return _register_algorithm(
            name,
            supports_overlap=supports_overlap,
            validate_server_args=validate_server_args,
            spec_class=spec_class,
        )

    def is_some(self) -> bool:
        return self != SpeculativeAlgorithm.NONE

    def is_none(self) -> bool:
        return self == SpeculativeAlgorithm.NONE

    def is_speculative(self) -> bool:
        return self != SpeculativeAlgorithm.NONE

    def is_eagle(self) -> bool:
        # FIXME(kpham_sgl): Remove FROZEN_KV_MTP here once we
        # have established support for it in the scheduler.
        return self in (
            SpeculativeAlgorithm.EAGLE,
            SpeculativeAlgorithm.EAGLE3,
            SpeculativeAlgorithm.FROZEN_KV_MTP,
        )

    def is_eagle3(self) -> bool:
        return self == SpeculativeAlgorithm.EAGLE3

    def is_frozen_kv_mtp(self) -> bool:
        return self == SpeculativeAlgorithm.FROZEN_KV_MTP

    def is_clover(self) -> bool:
        return self == SpeculativeAlgorithm.CLOVER

    def is_dflash(self) -> bool:
        return self == SpeculativeAlgorithm.DFLASH

    def is_uno(self) -> bool:
        return self == SpeculativeAlgorithm.UNO

    def is_dspark(self) -> bool:
        return self == SpeculativeAlgorithm.DSPARK

    def is_dflash_family(self) -> bool:
        return self.is_dflash() or self.is_dspark()

    def is_dfly(self) -> bool:
        return self == SpeculativeAlgorithm.DFLY

    def uses_block_verify(self) -> bool:
        return self.is_dflash_family() or self.is_dfly()

    def is_standalone(self) -> bool:
        return self == SpeculativeAlgorithm.STANDALONE

    def is_ngram(self) -> bool:
        return self == SpeculativeAlgorithm.NGRAM

    def supports_target_verify_for_draft(self) -> bool:
        return self.is_dflash_family()

    def supports_prefill_shared_read_done(self) -> bool:
        """Whether target EXTEND has no later speculative shared-buffer reader.

        The backend must still declare a pre-replay read end.
        """
        # DSPARK's draft KV inject runs after the target prefill, but on write
        # locations it computes before the target forward.
        return self.is_none() or self.is_dflash_family()

    def supports_mixed_chunk(self) -> bool:
        """Whether mixed chunk prefill may stay enabled with this algorithm.

        ngram cannot join as is: its overlap relay skips output_tokens_buf,
        which the mixed input resolve reads.
        """
        return self in (
            SpeculativeAlgorithm.EAGLE,
            SpeculativeAlgorithm.EAGLE3,
            SpeculativeAlgorithm.DFLASH,
            SpeculativeAlgorithm.DSPARK,
        )

    def supports_decode_radix_cache(self) -> bool:
        """Whether a PD decode server may run this algorithm with
        --disaggregation-decode-enable-radix-cache: its draft keeps no KV the
        decode prefix tree does not account for."""
        return self in (
            SpeculativeAlgorithm.DFLASH,
            SpeculativeAlgorithm.DSPARK,
            SpeculativeAlgorithm.EAGLE,
            SpeculativeAlgorithm.EAGLE3,
        )

    def supports_ragged_verify(self) -> bool:
        """Whether this algorithm's verify step may carry a RaggedVerifyLayout
        (per-request verify lengths); gates the token-bucket-keyed verify
        graphs in the decode cuda graph runner."""
        return self.is_dflash_family()

    def supports_watermark_block_verify(self) -> bool:
        """Whether this algorithm supports both Gumbel and SynthID block verification."""
        return self.is_dflash()

    def supports_sampling_barrier(self) -> bool:
        # Whether verify() calls the sampling barrier. Needs a GPU draft phase to
        # hide its CPU work under: NGRAM drafts on the host, so it stays sync.
        # STANDALONE inherits the EAGLE V2 worker's verify path, barrier included.
        return (
            self.is_eagle()
            or self.is_standalone()
            or self.is_dflash_family()
            or self.is_dfly()
        )

    def has_draft_kv(self) -> bool:
        """Whether the draft phase writes KV chains. NGRAM does not (its tree
        lives only in the verify mask), so per-decode KV sizing needs no
        per-topk page rounding; see get_decode_ahead."""
        return not self.is_ngram()

    def carries_draft_hidden_states(self) -> bool:
        """Whether the disagg prefill->decode transfer carries draft hidden
        states (EAGLE-family only; STANDALONE's vanilla draft ignores them)."""
        return self.is_eagle()

    def has_draft_model(self) -> bool:
        """Whether the worker builds a draft model runner. NGRAM, UNO, DFLY,
        and CLOVER propose without a draft model of their own."""
        return not (
            self.is_none()
            or self.is_ngram()
            or self.is_uno()
            or self.is_dfly()
            or self.is_clover()
        )

    def draft_builds_with_own_moe_backends(self) -> tuple[bool, bool]:
        """(own runner, own all-to-all): whether the worker builds its draft
        with the draft's own MoE runner and all-to-all backend
        (``--speculative-moe-*``) instead of the target's."""
        return eagle_family_draft_moe_backends(self)

    def create_future_map(
        self,
        device: torch.device,
        req_to_token_pool,
        needs_cpu_seq_lens: bool = True,
        needs_confidence_relay: bool = False,
    ) -> FutureMap:
        from sglang.srt.managers.overlap_utils import FutureMap

        return FutureMap(
            device,
            self,
            req_to_token_pool,
            needs_cpu_seq_lens,
            needs_confidence_relay,
        )

    def build_disagg_draft_input(
        self,
        batch: ScheduleBatch,
        last_tokens_tensor: torch.Tensor,
        future_map: FutureMap,
    ) -> Optional[SpecInput]:
        if self.is_eagle():
            from sglang.srt.speculative.eagle_disaggregation import (
                build_eagle_disagg_draft_input,
            )

            return build_eagle_disagg_draft_input(batch, last_tokens_tensor, future_map)
        if self.is_dspark():
            from sglang.srt.speculative.dspark_disaggregation import (
                build_dspark_disagg_draft_input,
            )

            return build_dspark_disagg_draft_input(
                batch, last_tokens_tensor, future_map
            )
        if self.is_dflash():
            from sglang.srt.speculative.dflash_disaggregation import (
                build_dflash_disagg_draft_input,
            )

            return build_dflash_disagg_draft_input(
                batch, last_tokens_tensor, future_map
            )
        if self.is_ngram():
            from sglang.srt.speculative.ngram_disaggregation import (
                build_ngram_disagg_draft_input,
            )

            return build_ngram_disagg_draft_input(batch, last_tokens_tensor, future_map)
        return None

    def need_topk(self) -> bool:
        return self.is_eagle() or self.is_standalone()

    def handle_server_args(self, server_args: ServerArgs) -> None:
        """Hook for per-algorithm server args mutation.

        In-place updated.
        """
        from sglang.srt.arg_groups.speculative_hook import (
            _handle_dflash,
            _handle_dfly,
            _handle_dspark,
            _handle_eagle_family,
            _handle_frozen_kv_mtp,
            _handle_ngram,
            _handle_uno,
        )

        # Validate for every algorithm at startup: the metrics paths read the
        # ragged-verify mode env and must not be where a typo'd value raises.
        from sglang.srt.speculative.ragged_verify import read_ragged_verify_mode

        read_ragged_verify_mode()

        if self.is_clover():
            from sglang.srt.speculative.clover_config import configure_clover

            configure_clover(server_args)
        elif self.is_dflash():
            _handle_dflash(server_args)
        elif self.is_dfly():
            _handle_dfly(server_args)
        elif self.is_uno():
            _handle_uno(server_args)
        elif self.is_dspark():
            _handle_dspark(server_args)
        elif self.is_frozen_kv_mtp():
            _handle_frozen_kv_mtp(server_args)
        elif self.is_eagle() or self.is_standalone():
            _handle_eagle_family(server_args)
        elif self.is_ngram():
            _handle_ngram(server_args)

    def resolve_max_speculative_num_draft_tokens(
        self, server_args: ServerArgs
    ) -> Optional[int]:
        """Return the largest draft-token width this algorithm may use."""
        from sglang.srt.arg_groups.model_override_base import resolving_view
        from sglang.srt.arg_groups.overrides import resolution_result

        cfg = resolving_view(server_args)
        if cfg.speculative_num_draft_tokens is None:
            return None
        if bool(resolution_result(server_args, "enable_bispec", False)):
            from sglang.srt.speculative.bispec_config import (
                bispec_max_verify_width_from_values,
            )

            return bispec_max_verify_width_from_values(
                base_draft_tokens=int(cfg.speculative_num_draft_tokens),
                max_chain_tokens=int(
                    resolution_result(
                        server_args, "speculative_bispec_max_chain_tokens", 36
                    )
                ),
                enable_hedge=bool(
                    resolution_result(
                        server_args, "speculative_bispec_enable_hedge", True
                    )
                ),
            )
        if not cfg.speculative_adaptive:
            return cfg.speculative_num_draft_tokens

        from sglang.srt.speculative.adaptive_spec_params import (
            resolve_candidate_steps_from_config,
        )

        candidate_steps = resolve_candidate_steps_from_config(
            cfg_path=cfg.speculative_adaptive_config,
        )
        # Adaptive spec requires topk=1 today, so each runtime state needs
        # steps + 1 draft-token slots. Revisit this if topk>1 is supported.
        return max(candidate_steps) + 1

    def get_num_tokens_per_req_for_target_verify(
        self, num_draft_tokens: int, is_draft_worker: bool
    ) -> int:
        # FIXME: Remove this after the forward mode refactor. Target verify is
        # essentially a fixed sequence length prefill/extend with full cuda
        # graph support. We can use it for target verify, or we can use it for
        # other cases which is not target verify but fixed length prefill.
        # Here, we expose this interface to allow the other use cases.
        if self.is_dspark() and is_draft_worker:
            return num_draft_tokens - 1
        return num_draft_tokens

    def get_platform_worker_cls(self) -> Optional[type]:
        """Out-of-tree platform's replacement worker, or None for the built-in one."""
        from sglang.srt.platforms import current_platform

        if not current_platform.is_out_of_tree():
            return None
        return current_platform.get_speculative_worker_cls(algorithm=self.name)

    def create_worker(
        self, server_args: ServerArgs
    ) -> Optional[Union[Type[BaseSpecWorker], Type[TpModelWorker], Type[NGRAMWorker]]]:
        cfg = resolving_view(server_args)
        assert not self.is_none(), (
            "Cannot create worker for NONE speculative algorithm."
        )

        platform_worker_cls = self.get_platform_worker_cls()
        if platform_worker_cls is not None:
            return platform_worker_cls

        if self.is_clover():
            from sglang.srt.speculative.clover_worker import CloverWorker

            return CloverWorker

        if self.is_dflash():
            # V2 worker drives both overlap and non-overlap (scheduler runs it
            # synchronously when overlap is disabled), same as EAGLE.
            from sglang.srt.hf_transformers import get_config
            from sglang.srt.speculative.dflash_utils import is_dmtp_draft_config
            from sglang.srt.speculative.dflash_worker_v2 import DFlashWorkerV2

            draft_hf_config = get_config(
                cfg.speculative_draft_model_path,
                trust_remote_code=cfg.trust_remote_code,
                revision=cfg.speculative_draft_model_revision,
            )
            if is_dmtp_draft_config(draft_hf_config):
                from sglang.srt.speculative.dmtp_worker import DMTPWorkerV2

                return DMTPWorkerV2
            return DFlashWorkerV2

        if self.is_dfly():
            from sglang.srt.speculative.dfly_worker_v2 import (
                DFlyWorkerV2,
                HY4DFlyWorkerV2,
            )

            if dfly_targets_hy4_flash(
                model_config_of(server_args).hf_config.architectures
            ):
                return DFlyWorkerV2
            return HY4DFlyWorkerV2

        if self.is_uno():
            from sglang.srt.speculative.uno_worker_v2 import UnoWorkerV2

            return UnoWorkerV2

        if self.is_dspark():
            from sglang.srt.configs.inkling2 import INKLING2_ARCHS

            if model_config_of(server_args).hf_config.architectures in [
                [a] for a in INKLING2_ARCHS
            ]:
                from sglang.srt.speculative.inkling2_mtp_worker import Inkling2MTPWorker

                return Inkling2MTPWorker
            from sglang.srt.speculative.dspark_components.dspark_worker_v2 import (
                DSparkWorkerV2,
            )

            return DSparkWorkerV2

        if self.is_frozen_kv_mtp():
            # V2 worker drives both overlap and non-overlap (scheduler runs it
            # synchronously when overlap is disabled), same as EAGLE.
            from sglang.srt.speculative.frozen_kv_mtp_worker_v2 import (
                FrozenKVMTPWorkerV2,
            )

            return FrozenKVMTPWorkerV2

        # EAGLE / EAGLE3 / STANDALONE / MULTI_LAYER always use the V2 worker,
        # even with overlap disabled (scheduler drives it synchronously).
        if self.is_eagle() and cfg.enable_multi_layer_eagle:
            from sglang.srt.speculative.multi_layer_eagle_worker_v2 import (
                MultiLayerEagleWorkerV2,
            )

            return MultiLayerEagleWorkerV2

        elif self.is_eagle() and cfg.enable_bispec:
            from sglang.srt.speculative.bispec_worker import BiSpecWorkerV2

            return BiSpecWorkerV2

        elif self.is_eagle():
            from sglang.srt.speculative.eagle_worker_v2 import EAGLEWorkerV2

            return EAGLEWorkerV2
        elif self.is_standalone():
            from sglang.srt.speculative.standalone_worker_v2 import StandaloneWorkerV2

            return StandaloneWorkerV2
        elif self.is_ngram():
            from sglang.srt.speculative.ngram_worker import NGRAMWorker

            return NGRAMWorker

        raise ValueError("Unreachable code path in create_worker.")


class SpecInputType(IntEnum):
    # NOTE: introduce this to distinguish the SpecInput types of multiple algorithms when asserting in attention backends.
    # If all algorithms can share the same datastrucutre of draft_input and verify_input, consider simplify it
    EAGLE_DRAFT = auto()
    EAGLE_DRAFT_EXTEND = auto()
    EAGLE_VERIFY = auto()
    FROZEN_KV_MTP_DRAFT = auto()
    FROZEN_KV_MTP_VERIFY = auto()
    DFLASH_DRAFT = auto()
    DFLASH_VERIFY = auto()
    NGRAM_VERIFY = auto()
    UNO_STATE = auto()
    UNO_DRAFT = auto()
    UNO_VERIFY = auto()
    CLOVER_DRAFT = auto()
    CLOVER_VERIFY = auto()


class SpecInput(ABC):
    # Whether this input carries all state required for CUDA graph replay.
    # Algorithm-specific dataclass subclasses can override this per input.
    cuda_graph_compatible: bool = True

    # Uniform per-request token width of this forward (and its logits-row
    # counterpart). Doubles as the DP-attention global_num_tokens multiplier
    # (ragged forwards carry 1 there). -1 = not set by this flow.
    num_tokens_per_req: int = -1
    num_tokens_for_logprob_per_req: int = -1

    # Dataclasses assign fields before __post_init__ calls this base's __init__;
    # assigning None there would overwrite the constructor's custom_mask.
    custom_mask: Optional[torch.Tensor] = None

    # Optional relay fields; only EAGLE-family inputs populate them.
    # Class-level defaults, same rationale as custom_mask.
    draft_probs: Optional[torch.Tensor] = None
    dsa_topk_indices: Optional[torch.Tensor] = None
    dsa_seed_topk_capture: Optional[torch.Tensor] = None

    # A multi-step draft's per-step sliding-window read rail; only the
    # multi-step draft backend of a sliding-window KV pool builds it.
    window_kv_indptr: Optional[torch.Tensor] = None
    window_kv_indices: Optional[torch.Tensor] = None

    def __init__(self, spec_input_type: SpecInputType):
        self.spec_input_type = spec_input_type

    # Cross-algorithm phase guards. Used by attention backends and
    # ForwardBatch padding logic to dispatch on phase without hardcoding the
    # specific algo class (EAGLE / FROZEN_KV_MTP / DFLASH / NGRAM each have
    # their own draft / verify SpecInput subclasses).
    def is_draft_input(self) -> bool:
        return self.spec_input_type in {
            SpecInputType.CLOVER_DRAFT,
            SpecInputType.EAGLE_DRAFT,
            SpecInputType.EAGLE_DRAFT_EXTEND,
            SpecInputType.FROZEN_KV_MTP_DRAFT,
            SpecInputType.DFLASH_DRAFT,
            SpecInputType.UNO_DRAFT,
        }

    def is_verify_input(self) -> bool:
        return self.spec_input_type in {
            SpecInputType.CLOVER_VERIFY,
            SpecInputType.EAGLE_VERIFY,
            SpecInputType.FROZEN_KV_MTP_VERIFY,
            SpecInputType.DFLASH_VERIFY,
            SpecInputType.NGRAM_VERIFY,
            SpecInputType.UNO_VERIFY,
        }

    def pad_batch(
        self,
        pad_tensor_to_size: Callable[..., torch.Tensor],
        batch_size: int,
    ) -> None:
        return None


def spec_scale_global_num_tokens(
    spec_info: SpecInput,
    global_num_tokens: List[int],
    global_num_tokens_for_logprob: List[int],
) -> Tuple[List[int], List[int]]:
    """Scale the raw per-rank sync values (request counts on decode-family
    rounds) into this forward's token units using the spec input's uniform
    per-request widths."""
    return (
        [x * spec_info.num_tokens_per_req for x in global_num_tokens],
        [
            x * spec_info.num_tokens_for_logprob_per_req
            for x in global_num_tokens_for_logprob
        ],
    )


def create_dummy_verify_input(
    spec_algorithm: SpeculativeAlgorithm,
    custom_mask: torch.Tensor,
    num_tokens_per_req: int,
    is_draft_worker: bool,
) -> Optional[SpecInput]:
    """Dummy verify ``SpecInput`` for CUDA-graph capture (per-algorithm dispatch).

    The tree shape comes from the bags so the dummy matches the step config
    being captured; adaptive spec captures each candidate with that config's
    leaves overridden.
    """
    from sglang.srt.model_executor.forward_mode import CaptureHiddenMode

    spec = get_spec_config()

    spec_info = None
    if spec_algorithm.is_clover():
        from sglang.srt.speculative.clover_info import CloverVerifyInput

        spec_info = CloverVerifyInput(
            draft_token=None, positions=None, draft_token_num=num_tokens_per_req
        )
    elif spec_algorithm.is_eagle() or spec_algorithm.is_standalone():
        from sglang.srt.speculative.eagle_info import EagleVerifyInput

        if is_draft_worker:
            raise RuntimeError("This should not happen.")
        else:
            spec_info = EagleVerifyInput(
                draft_token=None,
                custom_mask=custom_mask,
                positions=None,
                retrieve_index=None,
                retrieve_next_token=None,
                retrieve_next_sibling=None,
                retrieve_cum_len=None,
                spec_steps=spec.speculative_num_steps,
                topk=spec.speculative_eagle_topk,
                draft_token_num=spec.speculative_num_draft_tokens,
                capture_hidden_mode=CaptureHiddenMode.FULL,
                seq_lens_sum=None,
                seq_lens_cpu=None,
            )
    elif spec_algorithm.uses_block_verify():
        from sglang.srt.speculative.dflash_info import DFlashVerifyInput

        # Dummy warmup only needs shape metadata; avoid forcing custom-mask mode.
        spec_info = DFlashVerifyInput(
            draft_token=None,
            positions=None,
            draft_token_num=spec.speculative_num_draft_tokens,
            custom_mask=None,
            capture_hidden_mode=(
                CaptureHiddenMode.NULL if is_draft_worker else CaptureHiddenMode.FULL
            ),
        )

    elif spec_algorithm.is_ngram():
        from sglang.srt.speculative.ngram_info import NgramVerifyInput

        spec_info = NgramVerifyInput(
            draft_token=None,
            custom_mask=custom_mask,
            positions=None,
            retrieve_index=None,
            retrieve_next_token=None,
            retrieve_next_sibling=None,
            draft_token_num=num_tokens_per_req,
        )
        spec_info.capture_hidden_mode = CaptureHiddenMode.NULL

    return spec_info
