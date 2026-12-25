"""Internal storage backing ``SpeculativeAlgorithm.register`` (plugin Gate A).

Boundary rules (enforced by ``scripts/lint/check_spec_boundaries.py``):
- ``CustomSpecAlgo`` mirrors every public method on ``SpeculativeAlgorithm``
  so core layers dispatch uniformly without algorithm-name branches or
  ``isinstance`` checks.
- Plugins should register through ``SpeculativeAlgorithm.register`` rather
  than importing internal helpers from this module directly.
"""

from __future__ import annotations

import inspect
import logging
from typing import TYPE_CHECKING, Any, Callable, Dict, Optional, Type

import torch

from sglang.srt.arg_groups.model_override_base import resolving_view

if TYPE_CHECKING:
    from sglang.srt.managers.overlap_utils import FutureMap
    from sglang.srt.managers.schedule_batch import ScheduleBatch
    from sglang.srt.server_args import ServerArgs
    from sglang.srt.speculative.spec_info import SpecInput

WorkerFactory = Callable[["ServerArgs"], Type]
ServerArgsValidator = Callable[["ServerArgs"], None]

logger = logging.getLogger(__name__)


class CustomSpecAlgo:
    """A plugin-registered speculative algorithm. Duck-types
    ``SpeculativeAlgorithm`` enum values (same ``is_*()`` / ``create_worker``
    interface).

    Plugins may subclass this to override any ``is_*()`` / ``supports_*()`` /
    ``create_worker`` method (e.g. to integrate with builtin-specific
    branches like ``if spec_algorithm.is_eagle():`` in scheduler /
    model_runner). Pass the subclass via ``spec_class=...`` at registration.

    Defaults: all ``is_*()`` return ``False`` except ``is_speculative``.

    ``supports_overlap=False`` is deprecated: the spec V1 worker path has been
    removed, so such algorithms run on the V2 scheduler schema with overlap
    disabled (synchronous). Migrate plugin workers to the V2 schema and
    overlap scheduling.
    """

    def __init__(
        self,
        name: str,
        factory: WorkerFactory,
        *,
        supports_overlap: bool = False,
        validate_server_args: Optional[ServerArgsValidator] = None,
    ):
        self.name = name
        self.factory = factory
        self.supports_overlap = supports_overlap
        self.validate_server_args = validate_server_args

    def __repr__(self) -> str:
        return f"CustomSpecAlgo({self.name!r})"

    def is_some(self) -> bool:
        return True

    def is_none(self) -> bool:
        return False

    def is_speculative(self) -> bool:
        return True

    def is_eagle(self) -> bool:
        return False

    def supports_mixed_chunk(self) -> bool:
        return False

    def is_eagle3(self) -> bool:
        return False

    def is_frozen_kv_mtp(self) -> bool:
        return False

    def is_clover(self) -> bool:
        return False

    def is_dflash(self) -> bool:
        return False

    def is_uno(self) -> bool:
        return False

    def is_dspark(self) -> bool:
        return False

    def is_dflash_family(self) -> bool:
        return False

    def is_dfly(self) -> bool:
        return False

    def uses_block_verify(self) -> bool:
        return False

    def is_standalone(self) -> bool:
        return False

    def is_ngram(self) -> bool:
        return False

    def supports_target_verify_for_draft(self) -> bool:
        return False

    def supports_prefill_shared_read_done(self) -> bool:
        # Whether target EXTEND has no later speculative shared-buffer reader.
        return False

    def supports_decode_radix_cache(self) -> bool:
        # Opt in once the draft's KV is known to stay inside the target pool.
        return False

    def supports_ragged_verify(self) -> bool:
        return False

    def supports_watermark_block_verify(self) -> bool:
        """Whether block verification samples from VerifyStep.adjust's target
        distribution and passes the emitted draft prefix and bonus through
        VerifyStep.commit. A sampled proposal must retain its own probability.
        """
        return False

    def supports_sampling_barrier(self) -> bool:
        return False

    def has_draft_kv(self) -> bool:
        # Conservative default: the larger KV reserve.
        return True

    def carries_draft_hidden_states(self) -> bool:
        return False

    def has_draft_model(self) -> bool:
        """Whether this algorithm's worker builds a draft model runner.

        Default: a draft model path is set, or a trait says the worker builds a
        draft (EAGLE, EAGLE3, frozen-KV MTP, STANDALONE, DFlash, DSpark, which
        may use the target's checkpoint). Override when that is wrong.
        """
        from sglang.srt.runtime_context import get_spec as get_spec_config

        return get_spec_config().speculative_draft_model_path is not None or (
            self.is_eagle()
            or self.is_eagle3()
            or self.is_frozen_kv_mtp()
            or self.is_standalone()
            or self.is_dflash()
            or self.is_dspark()
            or self.is_dflash_family()
        )

    def draft_builds_with_own_moe_backends(self) -> tuple[bool, bool]:
        """(own runner, own all-to-all): whether this algorithm's worker builds
        its draft with the draft's own MoE runner and all-to-all backend.

        The draft's MoE choices and shared-expert layout are resolved from this
        answer, and a draft built in ``draft_model_scope()`` (or its runner's
        model scope) builds with them. Default: the EAGLE-family rule applied to
        this class's ``is_*()`` answers; override for a worker that builds
        otherwise.
        """
        from sglang.srt.speculative.spec_info import eagle_family_draft_moe_backends

        return eagle_family_draft_moe_backends(self)

    def need_topk(self) -> bool:
        return False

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

    def get_platform_worker_cls(self) -> Optional[type]:
        # The registered factory already names the plugin's worker class.
        return None

    def handle_server_args(self, server_args: ServerArgs) -> None:
        pass

    def resolve_max_speculative_num_draft_tokens(
        self, server_args: ServerArgs
    ) -> Optional[int]:
        """Return the largest draft-token width this algorithm may use.

        The default covers static algorithms and adaptive algorithms whose
        runtime states never exceed their startup width. Overrides must not
        return less than ``server_args.speculative_num_draft_tokens``.
        """
        from sglang.srt.arg_groups.model_override_base import resolving_view

        return resolving_view(server_args).speculative_num_draft_tokens

    def create_worker(self, server_args: ServerArgs) -> Type:

        cfg = resolving_view(server_args)
        if not cfg.disable_overlap_schedule and not self.supports_overlap:
            raise ValueError(
                f"Speculative algorithm {self.name} does not support overlap scheduling."
            )
        if not self.supports_overlap:
            # Reached only when overlap is disabled, so the algorithm really
            # does run synchronously on the V2 schema below.
            logger.warning(
                "Speculative algorithm %s is registered with "
                "supports_overlap=False, which is deprecated: the spec V1 "
                "worker path has been removed, and the algorithm now runs on "
                "the V2 scheduler schema with overlap disabled (synchronous). "
                "Migrate the plugin worker to support overlap scheduling.",
                self.name,
            )
        return self.factory(server_args)

    def get_num_tokens_per_req_for_target_verify(
        self, num_draft_tokens: int, is_draft_worker: bool
    ) -> int:
        # FIXME: Remove this after the forward mode refactor. Target verify is
        # essentially a fixed sequence length prefill/extend with full cuda
        # graph support. We can use it for target verify, or we can use it for
        # other cases which is not target verify but fixed length prefill.
        # Here, we expose this interface to allow the other use cases.
        return num_draft_tokens

    def build_disagg_draft_input(
        self,
        batch: ScheduleBatch,
        last_tokens_tensor: torch.Tensor,
        future_map: FutureMap,
    ) -> Optional[SpecInput]:
        """Build the disaggregation draft input for ``batch``, or ``None``.

        The speculative config comes from ``runtime_context.get_spec()``, which
        follows a runtime override where the startup record does not.
        """
        return None

    def reject_invalid_request_immediately(self) -> bool:
        return False

    def validate_request(
        self,
        req: Any,
        *,
        model_config: Any,
        has_bound_runtime: bool = False,
    ) -> Optional[str]:
        return None

    def build_verify_capture_input(
        self,
        *,
        model_runner: Any,
        custom_mask: Optional[torch.Tensor],
        num_tokens: int,
        captured_req_width: int,
        speculative_num_steps: int,
        speculative_num_draft_tokens: int,
        ragged_verify_layout: Any = None,
    ) -> Optional[SpecInput]:
        from sglang.srt.speculative.spec_info import _build_verify_capture_input

        return _build_verify_capture_input(
            self,
            model_runner=model_runner,
            custom_mask=custom_mask,
            num_tokens=num_tokens,
            captured_req_width=captured_req_width,
            speculative_num_steps=speculative_num_steps,
            speculative_num_draft_tokens=speculative_num_draft_tokens,
            ragged_verify_layout=ragged_verify_layout,
        )

    def build_staged_spec_input(
        self,
        *,
        device: torch.device,
        future_indices: torch.Tensor,
        future_dsa_topk_indices_available: bool,
    ) -> SpecInput:
        from sglang.srt.speculative.spec_info import _build_staged_spec_input

        return _build_staged_spec_input(
            self,
            device=device,
            future_indices=future_indices,
            future_dsa_topk_indices_available=future_dsa_topk_indices_available,
        )


_REGISTRY: Dict[str, CustomSpecAlgo] = {}

# CLI spellings that are not ``SpeculativeAlgorithm`` members but still resolve
# to a builtin (e.g. NEXTN -> EAGLE). Reserved alongside the enum members so
# plugins cannot shadow them.
_RESERVED_ALIASES = frozenset({"NEXTN"})


def _reserved_names() -> frozenset:
    """Names plugins cannot register under: every ``SpeculativeAlgorithm``
    member plus ``_RESERVED_ALIASES``.

    Derived from the enum (lazily, to avoid a circular import — ``spec_info``
    imports this module) so any new builtin is reserved automatically without
    editing a second list.
    """
    from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

    return frozenset(algo.name for algo in SpeculativeAlgorithm) | _RESERVED_ALIASES


def _assert_custom_spec_algo_conforms(spec_class: Type[CustomSpecAlgo]) -> None:
    """Fail fast if ``spec_class`` drifts from the ``SpeculativeAlgorithm``
    duck-typing contract.

    ``from_string`` returns either type and callers dispatch on the shared
    interface without isinstance checks, so every public method on the enum
    must also exist on the registered spec class; otherwise a plugin-registered
    algo hits ``AttributeError`` at a call site. New methods are covered
    automatically; no second list to maintain.

    Called from ``register_algorithm`` rather than at import time because
    ``spec_info`` imports this module, so ``SpeculativeAlgorithm`` does not yet
    exist while this module is loading; at registration time it is fully
    defined.
    """
    # NOTE: use ``vars()`` not ``dir()`` for the enum — ``EnumMeta.__dir__``
    # hides instance methods, so ``dir(SpeculativeAlgorithm)`` would yield an
    # empty interface and turn this guard into a silent no-op.
    from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

    # Plain functions only: the classmethods (from_string, register) are not
    # part of the per-algorithm surface.
    interface = {
        name
        for name, member in vars(SpeculativeAlgorithm).items()
        if inspect.isfunction(member) and not name.startswith("_")
    }
    missing = sorted(interface - set(dir(spec_class)))
    if missing:
        raise TypeError(
            f"{spec_class.__name__} is missing duck-typed methods from "
            f"SpeculativeAlgorithm: {missing}. Add them to {spec_class.__name__} "
            "so plugin-registered algorithms stay dispatchable."
        )


def register_algorithm(
    name: str,
    *,
    supports_overlap: bool = False,
    validate_server_args: Optional[ServerArgsValidator] = None,
    spec_class: Type[CustomSpecAlgo] = CustomSpecAlgo,
) -> Callable[[WorkerFactory], WorkerFactory]:
    """Return a decorator that registers a plugin algorithm under ``name``.

    Pass a ``spec_class`` subclass of ``CustomSpecAlgo`` to override any
    ``is_*()`` / ``supports_*()`` / ``create_worker`` method.
    """
    upper = name.upper()
    if upper in _reserved_names():
        raise ValueError(
            f"'{upper}' is a reserved speculative algorithm name; cannot be re-registered."
        )
    if upper in _REGISTRY:
        raise ValueError(f"Speculative algorithm '{upper}' already registered.")
    _assert_custom_spec_algo_conforms(spec_class)

    def decorator(factory: WorkerFactory) -> WorkerFactory:
        _REGISTRY[upper] = spec_class(
            name=upper,
            factory=factory,
            supports_overlap=supports_overlap,
            validate_server_args=validate_server_args,
        )
        return factory

    return decorator


def get_spec(name: Optional[str]) -> Optional[CustomSpecAlgo]:
    """Return the registered spec for ``name``, or ``None`` for builtin /
    unknown names."""
    if name is None:
        return None
    return _REGISTRY.get(name.upper())
