from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Protocol, runtime_checkable

import msgspec

from sglang.srt.configs.speculators import required_dspark_aux_hidden_stream
from sglang.srt.environ import envs
from sglang.srt.kernel_plugins.nvidia.binding import configure_megakernel_aux
from sglang.srt.layers.attention.attention_registry import (
    ATTENTION_BACKENDS,
    attn_backend_wrapper,
)
from sglang.srt.layers.attention.tbo_backend import TboAttnBackend
from sglang.srt.runtime_context import get_parallel, get_platform
from sglang.srt.utils import init_cublas

if TYPE_CHECKING:
    from sglang.srt.layers.attention.base_attn_backend import AttentionBackend
    from sglang.srt.model_executor.model_runner import ModelRunner

from sglang.srt.runtime_context import (
    attention_backends,
    get_exec,
    get_memory,
    get_spec,
)

logger = logging.getLogger(__name__)


class ResolvedAttentionBackendStr(msgspec.Struct, frozen=True, kw_only=True):
    prefill: str
    decode: str
    is_draft_override: bool = False


class AttentionBackends(msgspec.Struct, frozen=True, kw_only=True):
    attn_backend: AttentionBackend
    prefill_attention_backend_str: str
    decode_attention_backend_str: str


@runtime_checkable
class _SupportsDSparkAuxStream(Protocol):
    def set_dspark_aux_hidden_stream(self, draft_hf_config) -> None: ...


def configure_dspark_aux_stream(
    *, model, dflash_use_aux_hidden_state: bool, is_dspark: bool, draft_hf_config
) -> None:
    if not (dflash_use_aux_hidden_state and is_dspark) or draft_hf_config is None:
        return
    if isinstance(model, _SupportsDSparkAuxStream):
        model.set_dspark_aux_hidden_stream(draft_hf_config)
        return
    # Targets without a setter capture layer outputs, the prefix stream; only another
    # required stream (an explicit attn_res) goes unserved.
    stream = required_dspark_aux_hidden_stream(draft_hf_config.to_dict())
    if stream is not None and stream != "prefix":
        logger.warning(
            "Model %s cannot select a DSPARK aux hidden stream; the draft requires "
            "the %r stream, so its hidden states may not match what it was trained on",
            model.__class__.__name__,
            stream,
        )


def configure_aux_hidden_state_capture(
    *,
    model,
    eagle_use_aux_hidden_state: bool,
    eagle_aux_hidden_state_layer_ids,
    dflash_use_aux_hidden_state: bool,
    dflash_target_layer_ids,
    is_dspark: bool,
) -> None:
    """Configure auxiliary hidden state capture for speculative decoding.

    Must be called before CUDA graph capture so the captured graphs
    include aux hidden state output paths.
    """
    if eagle_use_aux_hidden_state:
        if not hasattr(model, "set_eagle3_layers_to_capture"):
            raise ValueError(
                f"Model {model.__class__.__name__} does not implement "
                "set_eagle3_layers_to_capture, which EAGLE3 aux hidden-state "
                "capture requires."
            )
        model.set_eagle3_layers_to_capture(eagle_aux_hidden_state_layer_ids)
    if dflash_use_aux_hidden_state:
        if is_dspark and hasattr(model, "set_dspark_layers_to_capture"):
            model.set_dspark_layers_to_capture(dflash_target_layer_ids)
        elif hasattr(model, "set_dflash_layers_to_capture"):
            model.set_dflash_layers_to_capture(dflash_target_layer_ids)
        else:
            raise ValueError(
                f"Model {model.__class__.__name__} implements neither "
                "set_dspark_layers_to_capture nor set_dflash_layers_to_capture, "
                "one of which is required for DFLASH/DSPARK."
            )
    if dflash_use_aux_hidden_state:
        configure_megakernel_aux(model, dflash_target_layer_ids)


def build_attention_backends(*, model_runner: ModelRunner) -> AttentionBackends:
    """Init attention kernel backend."""
    from sglang.srt.configs.model_config import AttentionArch

    # TODO: Refactor device-specific init branches into platform interface (separate PR).
    # Must run before the SSM early-return below; Mamba mixers still issue GEMMs.
    if model_runner.device in ("cuda", "musa"):
        init_cublas()

    # SSM models use the Mamba backend, not attention. Import inside the branch so
    # non-SSM models don't load the Mamba-specific backend deps.
    if model_runner.model_config.attention_arch == AttentionArch.SSM:
        from sglang.srt.layers.attention.hybrid_linear_attn_backend import (
            Mamba2AttnBackend,
        )

        mamba_backend = Mamba2AttnBackend(model_runner)
        return AttentionBackends(
            attn_backend=mamba_backend,
            prefill_attention_backend_str="mamba2",
            decode_attention_backend_str="mamba2",
        )

    # Already resolved and stamped on the runner before this call.
    resolved = ResolvedAttentionBackendStr(
        prefill=model_runner.prefill_attention_backend_str,
        decode=model_runner.decode_attention_backend_str,
        is_draft_override=bool(
            model_runner.is_draft_worker and model_runner.draft_attention_backend
        ),
    )

    if get_exec().overlap.enable_two_batch_overlap and not model_runner.is_draft_worker:
        attn_backend = TboAttnBackend.init_new(
            lambda: _build_resolved_backend(
                model_runner=model_runner,
                resolved=resolved,
                init_new_workspace=False,
            )
        )
    else:
        attn_backend = _build_resolved_backend(
            model_runner=model_runner, resolved=resolved, init_new_workspace=False
        )

    if (
        model_runner.device == "npu"
        and envs.SGLANG_ZBAL_LOCAL_MEM_SIZE.get() > 0
        and not model_runner.is_draft_worker
    ):
        # lazy init for zbal with mix mode (before graph capture when enable_cuda_graph)
        from sglang.srt.hardware_backend.npu.utils import lazy_init_zbal_gva_mem

        lazy_init_zbal_gva_mem(
            model_runner.device,
            model_runner.gpu_id,
            get_parallel().world_group.rank_in_group,
            get_parallel().launch_world_size,
            get_parallel().world_group.cpu_group,
        )

    # Record resolved per-mode backends on the backend for model dispatch.
    attn_backend.prefill_attention_backend_str = resolved.prefill
    attn_backend.decode_attention_backend_str = resolved.decode

    return AttentionBackends(
        attn_backend=attn_backend,
        prefill_attention_backend_str=resolved.prefill,
        decode_attention_backend_str=resolved.decode,
    )


def get_attention_backend(
    *, model_runner: ModelRunner, init_new_workspace: bool = False
) -> AttentionBackend:
    """Init attention kernel backend."""
    resolved = resolve_attention_backend_strs(model_runner=model_runner)
    return _build_resolved_backend(
        model_runner=model_runner,
        resolved=resolved,
        init_new_workspace=init_new_workspace,
    )


def resolve_attention_backend_strs(
    *, model_runner: ModelRunner
) -> ResolvedAttentionBackendStr:
    """The (prefill, decode) backends this runner runs.

    A draft runner's backend is its own (``ModelRunner.draft_attention_backend``):
    target and draft coexist in one process, so it cannot come from the
    process-wide config.
    """
    is_draft_worker = model_runner.is_draft_worker
    draft_attn_backend = model_runner.draft_attention_backend
    if is_draft_worker and draft_attn_backend:
        logger.warning(f"Overriding draft attention backend to {draft_attn_backend}.")
        # Single backend for all draft modes (no prefill/decode split).
        return ResolvedAttentionBackendStr(
            prefill=draft_attn_backend,
            decode=draft_attn_backend,
            is_draft_override=True,
        )
    prefill, decode = attention_backends()
    return ResolvedAttentionBackendStr(prefill=prefill, decode=decode)


def _build_resolved_backend(
    *,
    model_runner: ModelRunner,
    resolved: ResolvedAttentionBackendStr,
    init_new_workspace: bool,
) -> AttentionBackend:
    if resolved.is_draft_override:
        attn_backend = attn_backend_wrapper(
            model_runner,
            _build_full_attention_backend_from_str(
                model_runner=model_runner,
                backend_str=resolved.prefill,
                init_new_workspace=init_new_workspace,
            ),
        )
    elif resolved.decode != resolved.prefill:
        if get_platform().is_sail:
            from sglang.srt.hardware_backend.sail.attention.hybrid_attn_backend import (
                SailHybridAttnBackend as HybridAttnBackend,
            )
        else:
            from sglang.srt.layers.attention.hybrid_attn_backend import (
                HybridAttnBackend,
            )

        # Compose the two full-attention backends first, then apply model-level
        # wrappers once.  Wrapping each child independently duplicates the
        # linear/sparse side backend for hybrid models (for example, two GDN
        # dispatchers for Qwen3.5 when prefill and decode use different MHA
        # backends), duplicating initialization and associated state while only
        # one side backend can be active in a forward pass.
        hybrid = HybridAttnBackend(
            model_runner=model_runner,
            decode_backend=_build_full_attention_backend_from_str(
                model_runner=model_runner,
                backend_str=resolved.decode,
                init_new_workspace=init_new_workspace,
            ),
            prefill_backend=_build_full_attention_backend_from_str(
                model_runner=model_runner,
                backend_str=resolved.prefill,
                init_new_workspace=init_new_workspace,
            ),
        )
        _require_dcp_target_verify(model_runner, hybrid.target_verify_backend())
        attn_backend = attn_backend_wrapper(model_runner, hybrid)
        logger.info(
            f"Using hybrid attention backend for decode and prefill: "
            f"decode_backend={resolved.decode}, "
            f"prefill_backend={resolved.prefill}."
        )
        logger.warning(
            "Warning: Attention backend specified by --attention-backend or default backend might be overridden."
            "The feature of hybrid attention backend is experimental and unstable. Please raise an issue if you encounter any problem."
        )
    else:
        full = _build_full_attention_backend_from_str(
            model_runner=model_runner,
            backend_str=resolved.prefill,
            init_new_workspace=init_new_workspace,
        )
        _require_dcp_target_verify(model_runner, full)
        attn_backend = attn_backend_wrapper(model_runner, full)
    _require_dcp_decode(model_runner, attn_backend)
    return attn_backend


def _require_dcp_target_verify(
    model_runner: ModelRunner, verify_backend: AttentionBackend
) -> None:
    """Under decode context parallelism a unified pool's target verify reads
    each rank's shard of DCP-widened pages and merges across ranks. The backend
    that runs it, as speculative_attention_mode selects, must declare that it
    can; one that cannot would fail at the first verify."""
    if (
        model_runner.is_draft_worker
        or model_runner.spec_algorithm.is_none()
        or not get_parallel().dcp_enabled
        or not get_memory().enable_unified_memory
    ):
        return
    if not verify_backend.supports_dcp_target_verify:
        raise ValueError(
            "--enable-unified-memory with --dcp-size > 1 runs target verify on "
            f"{type(verify_backend).__name__} (speculative_attention_mode "
            f"{get_spec().speculative_attention_mode!r}), which does not "
            "implement target verify under decode context parallelism. Use a "
            "backend that does (cutedsl_mla) for the side that verifies."
        )


def _require_dcp_decode(
    model_runner: ModelRunner, attn_backend: AttentionBackend
) -> None:
    """Defense in depth for the arg-resolution DCP-decode guard
    (arg_groups.attention_hook._check_dcp_decode_capability).

    The startup guard works on resolved backend *strings*; a model whose
    registry factory substitutes a non-DCP backend under a DCP-capable string
    (Qwen compressed-QSA always runs QwenSparseAttnBackend, even under
    --attention-backend triton) slips past it. Re-check the capability off the
    *instantiated* decode backend so the substitution cannot reach the first
    forward. MLA carries DCP through the arch path (mla_attention_dcp_size), so
    only non-MLA backends are gated by supports_dcp_decode; platforms with their
    own DCP contract (XPU/NPU/ROCm) are excluded like the startup guard.
    """
    if (
        model_runner.is_draft_worker
        or not get_parallel().dcp_enabled
        or not get_platform().is_cuda
    ):
        return
    from sglang.srt.configs.model_config import AttentionArch
    from sglang.srt.model_executor.forward_mode import ForwardMode

    if model_runner.model_config.attention_arch == AttentionArch.MLA:
        return
    decode_backend = attn_backend.resolve(ForwardMode.DECODE)
    if not decode_backend.supports_dcp_decode:
        raise ValueError(
            "--dcp-size > 1 runs decode on "
            f"{type(decode_backend).__name__}, which does not implement DCP "
            "decode (read-id translation, rank-local masked KV write, "
            "cross-rank merge) while the KV pool is widened by dcp_size. This "
            "produces silently wrong outputs. Drop --dcp-size or use a backend "
            "that implements DCP decode (triton for GQA/MHA)."
        )


def _build_full_attention_backend_from_str(
    *, model_runner: ModelRunner, backend_str: str, init_new_workspace: bool
) -> AttentionBackend:
    if backend_str not in ATTENTION_BACKENDS:
        raise ValueError(f"Invalid attention backend: {backend_str}")
    model_runner.init_new_workspace = init_new_workspace
    return ATTENTION_BACKENDS[backend_str](model_runner)
