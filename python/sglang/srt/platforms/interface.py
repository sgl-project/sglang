"""
SGLang SRT Hardware Platform Abstraction.

Defines SRTPlatform — the base class for SRT (LLM inference) platform
backends.  SRTPlatform inherits DeviceMixin for shared device operations
and adds SRT-specific subsystem factory methods, a capability declaration,
and configuration lifecycle hooks.

Out-of-tree platforms register via setuptools entry_points under the
"sglang.srt.platforms" group and should subclass SRTPlatform.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, Callable, Literal, Optional, Type

import msgspec

from sglang.srt.platforms.device_mixin import DeviceMixin, PlatformEnum

if TYPE_CHECKING:
    import torch

    from sglang.srt.layers.moe.expert_executor import MoeExpertExecutorContext
    from sglang.srt.layers.quantization.base_config import QuantizationConfig
    from sglang.srt.managers.io_struct import ProfileReq
    from sglang.srt.model_executor.runner_backend.base_breakable_graph_backend import (
        BaseBreakableGraphBackend,
    )

# Re-export for convenience
__all__ = [
    "AttentionBackendRequest",
    "AttentionPhase",
    "KVPoolKind",
    "PlatformCapabilities",
    "SRTPlatform",
    "PlatformEnum",
    "require_out_of_tree_impl",
    "reject_out_of_tree_path",
]

logger = logging.getLogger(__name__)

AttentionPhase = Literal["both", "prefill", "decode"]
KVPoolKind = Literal["mha", "mla", "dsa"]

_LEGACY_KV_POOL_HOOKS: dict[str, str] = {
    "mha": "get_mha_kv_pool_cls",
    "mla": "get_mla_kv_pool_cls",
    "dsa": "get_dsa_kv_pool_cls",
}
_warned_legacy_kv_pool_hooks: set[tuple[type, str]] = set()


class PlatformCapabilities(msgspec.Struct, frozen=True, kw_only=True):
    """What the platform can do.

    Core reads these before it constructs anything and picks a code path
    the platform can serve, instead of announcing a decision and asking the
    platform to honor it. Every field defaults to the conservative answer.

    ``supports_triton``: Triton kernels can launch on this device. When
    False, core uses the torch-native allocator and req-to-token writers.
    ``graph_capture``: the decode graph runner (``get_graph_runner_cls``)
    runs. ``piecewise_graph``: the prefill piecewise compilation backend
    runs.
    ``hicache_device_kernels``: the sgl_kernel HiCache transfer / write-back
    kernels are available; otherwise the host pools skip their staging
    buffers.
    ``supports_pynccl``: model-parallel groups create a PyNccl communicator
    when the caller does not choose. Read for out-of-tree platforms; in-tree
    devices decide in ``parallel_state``.
    ``supports_megakernel``: allow ``--enable-megakernel`` to select a
    target-specific provider on this out-of-tree platform.
    ``supports_flashinfer``: FlashInfer can run on this platform when the
    package is installed and enabled.
    ``supports_decode_context_parallel``: SRT can create decode context-parallel
    groups on this platform.
    ``prefill_only_noop_kv_pool``: the platform builds its plain MHA KV pool
    through core's ``_build_mha_kv_pool``, so ``--prefill-only-disable-kv-cache``
    can swap in ``NoOpMHATokenToKVPool``. Read for out-of-tree platforms;
    in-tree devices qualify by construction.
    ``supported_speculative_algorithms``: canonical uppercase names of the
    built-in algorithms accepted by the default ``supports_speculative_algorithm`` hook.
    """

    supports_triton: bool = False
    graph_capture: bool = False
    piecewise_graph: bool = False
    hicache_device_kernels: bool = False
    supports_pynccl: bool = False
    supports_megakernel: bool = False
    supports_flashinfer: bool = False
    supports_decode_context_parallel: bool = False
    prefill_only_noop_kv_pool: bool = False
    supported_speculative_algorithms: frozenset[str] = frozenset()


class AttentionBackendRequest(msgspec.Struct, frozen=True, kw_only=True):
    """Model and launch context passed to platform attention-backend hooks.

    Constructed during server-argument resolution before any model or backend
    is instantiated, so it carries config-level facts only and stays
    import-safe.
    """

    model_arch: Optional[str] = None
    attention_arch: Optional[str] = None
    phase: AttentionPhase = "both"
    has_sliding_window: bool = False
    has_attention_sinks: bool = False
    is_mla: bool = False
    is_dsa: bool = False
    is_dsv4: bool = False
    is_hybrid_linear: bool = False
    is_diffusion: bool = False
    head_dim: Optional[int] = None
    v_head_dim: Optional[int] = None
    swa_head_dim: Optional[int] = None
    swa_v_head_dim: Optional[int] = None
    kv_cache_dtype: str = "auto"
    is_speculative: bool = False
    is_deterministic: bool = False


class SRTPlatform(DeviceMixin):
    """
    Base class for SRT hardware platform backends.

    Inherits device identity queries and operations from DeviceMixin.
    Adds SRT-specific factory methods, a capability declaration, and
    lifecycle hooks.

    OOT platforms subclass SRTPlatform and override the methods relevant to
    their hardware.
    """

    # SRT-specific class-level attributes
    supported_quantization: list[str] = []
    capabilities: PlatformCapabilities = PlatformCapabilities()

    # ------------------------------------------------------------------
    # Configuration lifecycle
    # ------------------------------------------------------------------

    def apply_server_args_defaults(self, server_args) -> None:
        """Apply platform-specific default values to server arguments.

        Called after ServerArgs is parsed.
        """
        pass

    def get_megakernel_target(self) -> str | None:
        """Return the registration target, identically in launcher and workers.

        An opted-in platform must provide a target without initializing its
        device runtime. This is also called from the tokenizer process.
        """
        return None

    def apply_profile_request_defaults(self, req: ProfileReq) -> None:
        """Fill platform defaults for fields a profile request leaves unset.

        Called in the tokenizer process at the start of ``start_profile``,
        before core fills unset ``with_stack`` and ``record_shapes`` from
        ``SGLANG_PROFILE_WITH_STACK`` and ``SGLANG_PROFILE_RECORD_SHAPES``.
        Mutate ``req`` in place and leave explicitly set fields unchanged.
        """
        pass

    # ------------------------------------------------------------------
    # Subsystem factory methods
    # ------------------------------------------------------------------

    def get_default_attention_backend(self) -> str:
        """Return the default attention backend name for this platform."""
        raise NotImplementedError

    def resolve_attention_backend(
        self, request: AttentionBackendRequest
    ) -> Optional[str]:
        """Return the default attention backend for ``request``, or None.

        Consulted during server-argument resolution whenever an attention
        backend is unset (both in generic selection and in per-model override
        providers). Returning ``None`` defers to SGLang's built-in selection
        (or to per-phase ``"prefill"``/``"decode"`` resolution when
        ``request.phase == "both"`` on an out-of-tree platform).

        By default, in-tree platforms return ``None`` (preserving built-in
        per-device / CUDA selection unchanged), while out-of-tree platforms
        fall back to ``get_default_attention_backend()`` for non-diffusion
        requests so existing plugins continue to work without overriding this
        method. An out-of-tree platform that overrides neither method raises
        ``NotImplementedError`` when no backend is specified.
        """
        if not self.is_out_of_tree() or request.is_diffusion:
            return None
        return self.get_default_attention_backend()

    def supports_attention_backend(
        self, backend: str, request: AttentionBackendRequest
    ) -> Optional[bool]:
        """Whether this platform supports ``backend`` for ``request``.

        Return ``True`` to admit ``backend`` past model-specific built-in
        allowlists (for example an out-of-tree backend registered via
        ``register_attention_backend``), ``False`` to reject ``backend`` even
        when a built-in allowlist would accept it, or ``None`` to defer to
        SGLang's built-in check.

        By default, in-tree platforms return ``None``. Out-of-tree platforms
        return ``True`` when ``backend`` matches
        ``resolve_attention_backend(request)`` (falling back to
        ``phase="both"`` when a per-phase call returns ``None``), and ``None``
        otherwise. ``NotImplementedError`` from ``resolve_attention_backend``
        is treated as ``None`` so an explicit built-in ``--attention-backend``
        does not require a platform default.
        """
        if not self.is_out_of_tree():
            return None
        try:
            resolved = self.resolve_attention_backend(request)
            if resolved is None and request.phase != "both":
                resolved = self.resolve_attention_backend(
                    msgspec.structs.replace(request, phase="both")
                )
        except NotImplementedError:
            return None
        if resolved is not None and backend == resolved:
            return True
        return None

    def get_default_speculative_draft_attention_backend(self, algorithm: str) -> str:
        """Return the default draft attention backend for an algorithm."""
        raise NotImplementedError

    def get_dsv4_model_ops(self):
        """Optional DeepSeek V4 model operations; None keeps the native model path."""
        return None

    def get_dwdp_manager_cls(self) -> type:
        """Return the manager class used when DWDP is enabled."""
        from sglang.srt.layers.moe.dwdp.dwdp_manager import DwdpManager

        return DwdpManager

    def get_graph_runner_cls(self) -> Optional[type]:
        """Return the graph runner class, or None for the in-tree default.

        ``None`` means "no platform opinion": the caller falls back to the
        in-tree device-keyed selection. Adaptive speculative decoding also
        builds one target verify runner per step count from this class, passing
        ``attn_backend``, ``speculative_num_steps`` and
        ``speculative_num_draft_tokens`` as keyword arguments.
        """
        return None

    def get_full_graph_backend_cls(self) -> type[Any]:
        """Return the full device-graph backend class for this platform."""
        return None

    def get_breakable_graph_backend_cls(
        self, phase: Literal["decode", "prefill"]
    ) -> type[BaseBreakableGraphBackend] | None:
        """Return the breakable device-graph backend class for ``phase``.

        ``None`` keeps the built-in ``BreakableCudaGraphBackend``. A returned
        class must implement ``BaseBreakableGraphBackend`` and accept the same
        construction arguments as the built-in backend for the selected phase.
        """
        return None

    def get_moe_expert_executor_cls(
        self, context: MoeExpertExecutorContext
    ) -> Optional[type[torch.nn.Module]]:
        """Return a platform-specific MoE expert executor class.

        Returning ``None`` keeps SGLang's built-in MoE implementation. The
        returned class must accept the model's standard expert constructor
        arguments, expose a ``runner_backend`` attribute compatible with
        ``MoeRunnerBackendLike`` (or ``None``), and support the
        ``forward(hidden_states, topk_output)`` call. The model binds that
        backend to its ``TopK`` instance and remains responsible for producing
        ``topk_output``. Existing model loaders remain responsible for
        checkpoint loading, so the class must preserve the ``FusedMoE`` expert
        parameter ABI (``w13_*``/``w2_*`` names and their ``weight_loader``
        callbacks).

        Models opt into this hook individually; Gemma4 is currently the only
        caller that supplies ``MoeExpertExecutorContext``.
        """
        return None

    def get_default_kda_prefill_backend(self) -> Optional[str]:
        """A supported platform KDA prefill default, or None for shared policy."""
        return None

    def supports_linear_attn_extra_buffer(self, backend: str, hf_config: Any) -> bool:
        """Whether this backend writes the model's tracked recurrent states."""
        return backend == "triton"

    def get_weight_update_handlers(self) -> dict[str, Callable[..., Any]]:
        """Weight transports this platform serves through /plugin_weight_update, by name.

        A handler is the receive half of a weight update, like
        ``receive_weights_from_distributed``: ``handler(context=PluginWeightUpdateContext,
        payload=dict)`` runs on every TP rank inside a begin/end_weight_update session and
        returns the ``(name, tensor)`` pairs it received. The core loads them into the
        selected runners exactly as /update_weights_from_distributed does. A handler that
        writes parameters itself (through ``context.runners``) returns ``[]``, so
        end_weight_update runs post_load_weights, as after peer (p2p) writes. An exception
        on any rank fails the request on all ranks, after the ranks that succeeded have
        loaded their share, so the caller redoes the bucket or retires the engine; the
        transport owns its timeouts.
        """
        return {}

    def get_kv_pool_cls(self, *, kind: KVPoolKind) -> Optional[type]:
        """Return this platform's KV pool class for ``kind``, or None.

        The class must subclass the in-tree pool for that kind
        (``MHATokenToKVPool`` / ``MLATokenToKVPool`` / ``DSATokenToKVPool``)
        and is constructed by the configurator with exactly the keyword
        arguments the in-tree class receives, at every site the in-tree
        class is built (standalone, the SWA composite, the hybrid-linear
        full-attention leaf). Override ``_create_buffers`` to change how the
        backing storage is carved; the rest of the pool (addressing, index
        translation, PD registration) stays core's. ``None`` (the default)
        means the in-tree class, which allocates on ``device`` and is
        correct for any torch device.

        A platform that still overrides the removed
        ``get_{mha,mla,dsa}_kv_pool_cls`` hooks is served from them, with a
        deprecation warning.
        """
        hook = _LEGACY_KV_POOL_HOOKS[kind]
        legacy = getattr(self, hook, None)
        if legacy is None:
            return None
        key = (type(self), hook)
        if key not in _warned_legacy_kv_pool_hooks:
            _warned_legacy_kv_pool_hooks.add(key)
            logger.warning(
                "%s.%s() is deprecated and will be removed; override "
                "get_kv_pool_cls(kind=%r) instead.",
                type(self).__name__,
                hook,
                kind,
            )
        return legacy()

    def get_paged_allocator_cls(self) -> Optional[type]:
        """Return the paged allocator class, or None for the in-tree default.

        Honored at every paged-allocator construction site, including
        inside ``SWATokenToKVPoolAllocator``. The in-tree allocator already
        falls back to torch-native kernels when ``capabilities.supports_triton``
        is False, so most platforms need no override.
        """
        return None

    def get_compile_backend(self, mode: str | None = None) -> str:
        """Return the compilation backend identifier.

        ``mode`` is an optional hint for the platform (e.g. "npugraph_ex").
        """
        return "inductor"

    def get_piecewise_backend_cls(self) -> Optional[type]:
        """Return the piecewise compilation backend class, or None for the
        in-tree device-keyed default."""
        return None

    def get_speculative_cache_locs_fn(
        self,
    ) -> Optional[Callable[..., torch.Tensor]]:
        """Return a platform implementation for speculative KV-cache locations."""
        return None

    def get_speculative_worker_cls(self, algorithm: str) -> Optional[type]:
        """Return a worker class replacing the built-in one, or None to keep it.

        Consulted for every speculative algorithm on out-of-tree platforms. The
        class is constructed with the built-in worker's keyword arguments, must
        expose the same scheduler-facing interface, and must reject flags it
        cannot serve (for example multi-layer EAGLE).
        """
        return None

    def get_speculative_graph_runner_cls(
        self, algorithm: str, phase: str
    ) -> Optional[type]:
        """Return the EAGLE draft graph runner for ``phase``; None runs it eagerly.

        ``phase`` is ``"draft_decode"`` or ``"draft_extend"``; the class is
        constructed like the built-in runner for that phase. Not consulted when
        ``capabilities.graph_capture`` is False.
        """
        return None

    def get_quantization_config(
        self, quantization: str
    ) -> Optional[Type[QuantizationConfig]]:
        """Return hardware-specific quantization config for the specific
        quantization scheme, raise an error if not supported or return None
        to use the default config."""
        return None

    # ------------------------------------------------------------------
    # Speculative decoding support (safe conservative defaults)
    # ------------------------------------------------------------------

    def supports_speculative_algorithm(self, algorithm: str) -> bool:
        """Check a built-in algorithm after alias resolution (e.g. NEXTN -> EAGLE).

        Model and configuration checks still apply. Platforms whose answer
        depends on the launch can override this method.
        """
        algorithm = algorithm.upper()
        if algorithm == "DFLASH":
            return self.supports_dflash()
        return algorithm in self.capabilities.supported_speculative_algorithms

    def supports_dflash(self) -> bool:
        """Allow a DFlash-specific override of the declared platform capability."""
        return "DFLASH" in self.capabilities.supported_speculative_algorithms

    def supports_speculative_draft_attention_backend(
        self, algorithm: str, backend: str
    ) -> bool:
        """Whether this platform supports a draft backend for an algorithm."""
        return False

    def support_mamba_cache_extra_buffer(self) -> bool:
        """Whether this out-of-tree platform supports Mamba cache snapshots."""
        return False

    def supports_kv_cache_dtype(self, kv_cache_dtype: str) -> bool:
        """Whether this out-of-tree platform serves a platform-registered KV
        cache dtype.

        Consulted only for ``--kv-cache-dtype`` values added with
        ``register_kv_cache_dtype`` and only on out-of-tree platforms; in-tree
        platforms always reject those values, and built-in dtypes are validated
        as before. Return True only if the pools this platform returns from
        ``get_kv_pool_cls`` store the format and its own attention backend reads
        it: in-tree pools and attention backends have no path for it. The pool
        is constructed with the registered storage dtype and reads the format
        from the ``kv_cache_dtype`` server argument. Core rejects a model that
        builds a pool kind this platform does not provide (a hybrid DSA model
        with sliding-window layers builds both ``dsa`` and ``mla`` pools), and PD
        disaggregation, hierarchical cache, LMCache and
        ``--prefill-only-disable-kv-cache``. The platform must reject any pool
        kind it provides but cannot serve with the format, which core cannot
        detect, and any head size or feature it cannot serve.
        """
        return False

    # ------------------------------------------------------------------
    # Distributed
    # ------------------------------------------------------------------

    def get_group_coordinator_device(self, local_rank: int) -> torch.device:
        """Return the device a ``GroupCoordinator`` binds to on this rank.

        Consulted only for out-of-tree platforms; in-tree devices are resolved
        in ``parallel_state``. The default is CPU, which is what an unknown
        device got before this hook existed.
        """
        import torch

        return torch.device("cpu")

    # ------------------------------------------------------------------
    # Initialization
    # ------------------------------------------------------------------

    def init_backend(self) -> None:
        """One-time backend initialization.  Called in each worker."""
        pass

    def post_load_model(self, model: torch.nn.Module) -> None:
        """Called once after the model's weights are loaded, in the worker.

        The place to relocate parameters, swap quant methods, or install
        forward hooks on an in-tree model class; mutate ``model`` in place.
        """
        pass

    # ------------------------------------------------------------------
    # Teardown
    # ------------------------------------------------------------------

    def on_destroy_model_parallel(self) -> None:
        """Platform teardown that must run before the model-parallel groups die.

        Release platform-owned resources (e.g. symmetric communicator buffers)
        that are tied to those groups.
        """
        pass

    # ------------------------------------------------------------------
    # BaseFusedOp integration
    # ------------------------------------------------------------------

    def get_dispatch_key_name(self) -> str:
        """Return the dispatch key name for BaseFusedOp
        (``sglang.kernels.fused_op``).

        Determines which ``forward_<key>()`` method is selected on an
        out-of-tree platform. E.g. "cuda", "npu", "hip", "xpu", "cpu".
        Forwards registered via ``BaseFusedOp.register_oot_forward`` with
        this key take precedence over the method lookup.
        """
        return "native"


def require_out_of_tree_impl(
    platform: SRTPlatform, *, hook: str, subsystem: str
) -> None:
    """Reject "no platform opinion" from an out-of-tree platform; no-op in-tree."""
    if not platform.is_out_of_tree():
        return
    raise NotImplementedError(
        f"Out-of-tree platform {type(platform).__name__} (device "
        f"{platform.device_name!r}) provides no {subsystem}. Override "
        f"{hook} on your SRTPlatform subclass: the in-tree fallback is "
        f"device-keyed and would hand this device the CUDA implementation."
    )


def reject_out_of_tree_path(platform: SRTPlatform, *, subsystem: str) -> None:
    """Reject an in-tree-only path that has no platform seam; no-op in-tree."""
    if not platform.is_out_of_tree():
        return
    raise NotImplementedError(
        f"Out-of-tree platform {type(platform).__name__} (device "
        f"{platform.device_name!r}) reached {subsystem}, which has no platform "
        f"seam yet and would otherwise build in-tree classes that assume CUDA."
    )
