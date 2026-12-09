from __future__ import annotations

import gc
import hashlib
import logging
from collections import defaultdict
from collections.abc import Callable, Collection
from typing import TYPE_CHECKING, Any, Iterable, Optional, Protocol, runtime_checkable

import msgspec
import torch
import torch.distributed as dist

from sglang.srt.configs.model_config import ModelImpl
from sglang.srt.distributed.device_communicators.pynccl_allocator import (
    prealloc_symmetric_memory_pool,
)
from sglang.srt.distributed.utils import all_gather_single
from sglang.srt.environ import envs
from sglang.srt.hardware_backend.xpu.graph_runner.xpu_graph_runner import XPUGraphRunner
from sglang.srt.kernel_plugins.megakernel import model_forward_enabled
from sglang.srt.layers.dp_attention import get_cuda_graph_batch_size_alignment
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.model_executor.cpu_graph_runner import CPUGraphRunner
from sglang.srt.model_executor.cuda_graph_config import (
    Backend,
    Phase,
    check_cuda_graph_backend,
)
from sglang.srt.model_executor.forward_batch_info import (
    get_server_return_hidden_states_mode,
)
from sglang.srt.model_executor.forward_mode import CaptureHiddenMode, ForwardMode
from sglang.srt.model_executor.graph_memory_usage import measure_graph_capture
from sglang.srt.model_executor.graph_shared_output import GraphSharedOutput
from sglang.srt.model_executor.hook_manager import register_forward_hooks
from sglang.srt.model_executor.runner import (
    BaseCudaGraphRunner,
    BaseRunner,
    EagerRunner,
    PrefillCudaGraphRunner,
    get_batch_sizes_to_capture,
    set_global_graph_memory_pool,
)
from sglang.srt.model_loader.utils import resolve_language_model
from sglang.srt.platforms import current_platform
from sglang.srt.platforms.interface import require_out_of_tree_impl
from sglang.srt.runtime_context import (
    get_disagg,
    get_exec,
    get_flags,
    get_model,
    get_observability,
    get_parallel,
    get_schedule,
)
from sglang.srt.utils import get_available_gpu_memory, log_info_on_rank0

if TYPE_CHECKING:
    from sglang.srt.model_executor.model_runner import ModelRunner

logger = logging.getLogger(__name__)
_deep_gemm_layout_memory_budget_initialized = False


def _align_pipeline_layers(layers: list, layer_model) -> list:
    has_start_layer = hasattr(layer_model, "start_layer")
    has_end_layer = hasattr(layer_model, "end_layer")
    assert has_start_layer == has_end_layer, (
        "pipeline layer ranges must define start_layer and end_layer together"
    )
    start_layer = layer_model.start_layer if has_start_layer else 0
    end_layer = layer_model.end_layer if has_end_layer else len(layer_model.layers)
    assert isinstance(start_layer, int) and isinstance(end_layer, int), (
        "pipeline layer ranges must define integer start_layer and end_layer"
    )
    assert 0 <= start_layer <= end_layer <= len(layer_model.layers), (
        f"invalid pipeline layer range [{start_layer}, {end_layer}) for "
        f"{len(layer_model.layers)} layers"
    )
    if len(layers) == len(layer_model.layers):
        return layers
    assert len(layers) <= end_layer - start_layer, (
        f"found {len(layers)} layers in PP range [{start_layer}, {end_layer})"
    )
    return (
        [None] * start_layer + layers + [None] * (len(layer_model.layers) - end_layer)
    )


def has_standard_gqa_for_all_local_layers(
    *, attention_layer_count: int, start_layer: int, end_layer: int
) -> bool:
    """Check the layers materialized on this pipeline rank, not the full model."""
    return attention_layer_count >= end_layer - start_layer


# Matches models that list the layer indices with neither attention nor MoE
# (dense MLP-only layers), so the hybrid prefill graph check does not treat
# them as missing handlers.
@runtime_checkable
class _DeclaresDenseGraphLayers(Protocol):
    hybrid_prefill_graph_dense_layers: frozenset[int]


def has_hybrid_graph_handlers(
    *,
    attention_layers: list[Any],
    moe_layers: list[Any],
    start_layer: int,
    end_layer: int,
    dense_layers: Collection[int] = (),
) -> bool:
    """Accept pure MoE layers while rejecting gaps in the local decoder range.
    ``dense_layers`` are layer ids the model declares as plain MLP blocks, which
    have nothing to hand to the graph."""
    return (
        0 <= start_layer < end_layer
        and end_layer <= len(attention_layers)
        and end_layer <= len(moe_layers)
        and all(
            attention_layers[i] is not None
            or moe_layers[i] is not None
            or i in dense_layers
            for i in range(start_layer, end_layer)
        )
    )


def _graph_layer_id(layer) -> int:
    if isinstance(layer, RadixAttention):
        return int(layer.graph_layer_id)
    return int(layer.layer_id)


def index_attention_layers_by_global_id(
    attention_layers: list[Any],
    mha_companion_layers: list[Any],
    layer_model=None,
) -> tuple[list[Any], list[Any]]:
    """Index attention by execution layer, independently of shared KV cache IDs.

    Models that re-execute layers pre-expand these lists into position-indexed
    lookup tables (the same layer at several positions); such tables are
    returned unchanged.
    """
    if len(attention_layers) != len(mha_companion_layers):
        raise ValueError("attention and MHA companion metadata must be parallel")
    populated = [layer for layer in attention_layers if layer is not None]
    if not populated or any(not hasattr(layer, "layer_id") for layer in populated):
        if layer_model is not None:
            return (
                _align_pipeline_layers(attention_layers, layer_model),
                _align_pipeline_layers(mha_companion_layers, layer_model),
            )
        return attention_layers, mha_companion_layers
    max_layer_id = max(_graph_layer_id(layer) for layer in populated)
    # Keep trailing pure MoE layers represented as well. Their graph handler
    # lives in moe_layers, and shrinking this list loses decoder alignment.
    indexed_size = max(
        max_layer_id + 1, len(layer_model.layers) if layer_model is not None else 0
    )
    indexed_attention = [None] * indexed_size
    indexed_companions = [None] * indexed_size
    has_reused_layers = False
    for attention, companion in zip(attention_layers, mha_companion_layers):
        if attention is None:
            if companion is not None:
                raise ValueError("MHA companion has no primary attention layer")
            continue
        layer_id = _graph_layer_id(attention)
        if layer_id < 0:
            raise ValueError(f"invalid or duplicate attention layer_id: {layer_id}")
        if indexed_attention[layer_id] is not None:
            if (
                indexed_attention[layer_id] is not attention
                or indexed_companions[layer_id] is not companion
            ):
                raise ValueError(f"invalid or duplicate attention layer_id: {layer_id}")
            has_reused_layers = True
            continue
        indexed_attention[layer_id] = attention
        indexed_companions[layer_id] = companion
    if has_reused_layers:
        return attention_layers, mha_companion_layers
    return indexed_attention, indexed_companions


class CudaGraphsCapture(msgspec.Struct, frozen=True, kw_only=True):
    eager_runner: EagerRunner
    prefill_runner: Optional[BaseRunner]
    decode_runner: Optional[BaseRunner]


class ElasticCudaGraphConfig(msgspec.Struct, frozen=True, kw_only=True):
    decode_backend: Backend
    capture_bs: tuple[int, ...] = ()
    compile_bs: tuple[int, ...] = ()
    attn_tp_size: int = 1
    attn_cp_size: int = 1
    attention_backend: str = ""
    disable_padding: bool = False
    enable_two_batch_overlap: bool = False
    capture_hidden_mode: CaptureHiddenMode = CaptureHiddenMode.NULL
    prefill_signature: tuple = ()

    def signature(self) -> tuple:
        if self.decode_backend != Backend.FULL:
            return (self.decode_backend,)
        return (
            self.decode_backend,
            self.capture_bs,
            self.compile_bs,
            self.attn_tp_size,
            self.attn_cp_size,
            self.attention_backend,
            self.disable_padding,
            self.enable_two_batch_overlap,
            self.capture_hidden_mode,
            self.prefill_signature,
        )


def validate_elastic_cuda_graph_recapture() -> None:
    if check_cuda_graph_backend(Phase.PREFILL, Backend.DISABLED):
        return
    if (
        not get_exec().moe.elastic_ep_reuse_cuda_graph
        or not check_cuda_graph_backend(Phase.DECODE, Backend.FULL)
        or get_exec().graph.cuda_graph_config.prefill.backend
        not in (Backend.FULL, Backend.BREAKABLE)
    ):
        raise ValueError(
            "Elastic EP prefill graphs require graph reuse, FULL decode "
            "and a full or breakable prefill backend."
        )


def resolve_elastic_cuda_graph_config(
    model_runner: ModelRunner,
) -> ElasticCudaGraphConfig:
    decode_backend = (
        Backend.FULL
        if check_cuda_graph_backend(Phase.DECODE, Backend.FULL)
        else Backend.DISABLED
    )
    capture_bs: tuple[int, ...] = ()
    compile_bs: tuple[int, ...] = ()
    if decode_backend == Backend.FULL:
        resolved_capture_bs, resolved_compile_bs = get_batch_sizes_to_capture(
            model_runner, model_runner.decode_num_tokens_per_req()
        )
        capture_bs = tuple(resolved_capture_bs)
        compile_bs = tuple(resolved_compile_bs)

    prefill = get_exec().graph.cuda_graph_config.prefill
    prefill_signature = (prefill.backend,)
    if prefill.backend != Backend.DISABLED:
        from sglang.srt.model_executor.runner.prefill_cuda_graph_runner import (
            get_prefill_num_tokens_to_capture,
        )

        slots, tokens = resolve_prefill_capture_shape(model_runner)
        prefix_geometry = None
        if prefill.backend == Backend.FULL:
            enabled = (
                not get_schedule().disable_chunked_prefix_cache
                and model_runner.attn_backend.dllm_attention is None
            )
            prefix_geometry = (
                enabled,
                PrefillCudaGraphRunner._max_addressable_prefix_len(model_runner),
                PrefillCudaGraphRunner._resolve_prefix_chunk_shape(model_runner, slots)
                if enabled
                else None,
            )
        prefill_signature += (
            tuple(get_prefill_num_tokens_to_capture(tokens)),
            # BCG replays live request metadata outside its token-shaped body.
            # Its automatically sized request pool may differ across cohorts.
            slots if prefill.backend == Backend.FULL else None,
            prefill.max_context_size,
            prefill.max_seq_len,
            prefix_geometry,
            model_runner.prefill_attention_backend_str,
        )

    return ElasticCudaGraphConfig(
        decode_backend=decode_backend,
        prefill_signature=prefill_signature,
        capture_bs=capture_bs,
        compile_bs=compile_bs,
        attn_tp_size=get_parallel().attn_tp_size,
        attn_cp_size=get_parallel().attn_cp_size,
        attention_backend=model_runner.decode_attention_backend_str,
        disable_padding=get_exec().graph.disable_cuda_graph_padding,
        enable_two_batch_overlap=get_exec().overlap.enable_two_batch_overlap,
        capture_hidden_mode=get_server_return_hidden_states_mode(),
    )


def sync_elastic_cuda_graph_config(
    *, config: ElasticCudaGraphConfig, device: torch.device, world_group: Any
) -> None:
    signature = config.signature()
    digest = hashlib.sha256(repr(signature).encode()).digest()
    signature_hash = int.from_bytes(digest[:8], "little") & ((1 << 63) - 1)
    local_hash = torch.tensor([signature_hash], dtype=torch.int64, device=device)
    gathered_hashes = torch.empty(
        dist.get_world_size(world_group), dtype=torch.int64, device=device
    )
    all_gather_single(gathered_hashes, local_hash, group=world_group)
    hashes = gathered_hashes.cpu().tolist()
    if any(value != hashes[0] for value in hashes[1:]):
        raise RuntimeError(
            "Elastic EP scale-up requires matching CUDA graph configuration "
            "and effective capture sizes on every rank; "
            f"local_signature={signature}, gathered_hashes={hashes}."
        )


def _uses_deep_gemm_moe_runner(
    moe_runner_backend: str, moe_a2a_backend: str, quantization: Optional[str]
) -> bool:
    """Whether a model with these MoE choices and quantization runs DeepGEMM."""
    if moe_runner_backend == "deep_gemm":
        return True
    if moe_runner_backend != "auto" or quantization not in ("fp8", "mxfp8"):
        return False
    from sglang.srt.layers.moe.utils import MoeA2ABackend, MoeRunnerBackend
    from sglang.srt.layers.quantization.fp8 import Fp8MoEMethod

    return Fp8MoEMethod.is_deepgemm_moe_runner_backend_enabled(
        MoeRunnerBackend(moe_runner_backend), MoeA2ABackend(moe_a2a_backend)
    )


def refresh_deep_gemm_layout_memory_budget(
    model_runner: ModelRunner,
    *,
    only_if_initialized: bool = False,
    joined: bool = False,
) -> None:
    """Set the all-rank budget before capture, then refresh after startup."""
    global _deep_gemm_layout_memory_budget_initialized
    if (
        model_runner.device != "cuda"
        or envs.SGLANG_DEEPGEMM_STANDARD_LAYOUT.get().lower() != "auto"
    ):
        return

    if only_if_initialized:
        if not _deep_gemm_layout_memory_budget_initialized:
            return
        # Scale joiners refresh with all expanded ranks during recapture.
        if get_exec().moe.ep_join_mode == "scale":
            return
        # Target and draft share the budget. Its pre-capture initialization
        # already used a world-wide collective, so this guard is rank-uniform
        # and also covers a draft-only DeepGEMM backend outside draft context.
    else:
        from sglang.srt.configs.model_execution import (
            ModelRole,
            draft_moe_backend_names,
            model_execution_config,
        )
        from sglang.srt.runtime_context import model_execution_configs_installed

        if model_runner.is_draft_worker:
            if (
                _deep_gemm_layout_memory_budget_initialized
                or model_execution_configs_installed()
            ):
                # A draft may live on the last pipeline stage only, so it never
                # reduces over WORLD itself; the target and the scheduler set
                # and refresh the shared budget with every rank.
                return
            uses_deep_gemm_moe_runner = _uses_deep_gemm_moe_runner(
                *draft_moe_backend_names(), model_runner.model_config.quantization
            )
        else:
            uses_deep_gemm_moe_runner = _uses_deep_gemm_moe_runner(
                get_exec().moe.moe_runner_backend,
                get_exec().moe.moe_a2a_backend,
                model_runner.model_config.quantization,
            )
            draft = model_execution_config(ModelRole.DRAFT)
            if (
                not uses_deep_gemm_moe_runner
                and draft is not None
                and draft.moe_backends is not None
            ):
                # Every rank resolved the draft, so this decision is rank-uniform.
                uses_deep_gemm_moe_runner = _uses_deep_gemm_moe_runner(
                    draft.moe_backends.runner_backend.value,
                    draft.moe_backends.a2a_backend.value,
                    draft.quantization,
                )
        if not uses_deep_gemm_moe_runner:
            return

    from sglang.srt.layers.moe.moe_runner.deep_gemm import (
        set_masked_standard_layout_memory_budget,
    )

    world_group = get_parallel().world_group
    # No WORLD peers to all_reduce with until joined.
    solo_join = get_exec().moe.is_ep_offset_joiner and not joined
    available_memory_gb = get_available_gpu_memory(
        model_runner.device,
        model_runner.gpu_id,
        distributed=not solo_join and get_parallel().launch_world_size > 1,
        cpu_group=world_group.cpu_group,
    )
    budget_bytes = set_masked_standard_layout_memory_budget(
        int(available_memory_gb * (1 << 30)), all_rank=not solo_join
    )
    _deep_gemm_layout_memory_budget_initialized = True
    logger.info(
        "DeepGEMM masked layout budget: %.2f GiB from %.2f GiB free.",
        budget_bytes / (1 << 30),
        available_memory_gb,
    )


def recapture_elastic_cuda_graph(*, model_runner: ModelRunner) -> CudaGraphsCapture:
    refresh_deep_gemm_layout_memory_budget(model_runner, joined=True)
    # Warmup may communicate, so every rank repeats it after the rendezvous.
    model_runner._kernel_warmed_up = False
    return capture_elastic_cuda_graphs(model_runner=model_runner)


def capture_elastic_cuda_graphs(*, model_runner: ModelRunner) -> CudaGraphsCapture:
    """Capture prefill before decode, sharing the eager runner's buffers."""
    if not check_cuda_graph_backend(Phase.PREFILL, Backend.DISABLED):
        model_runner.eager_runner.warmup()
    prefill_runner = capture_prefill_graph(
        model_runner=model_runner,
        eager_runner=model_runner.eager_runner,
        elastic_recapture=True,
    )
    if get_exec().moe.elastic_ep_reuse_cuda_graph:
        validate_elastic_prefill_runner(prefill_runner, model_runner.eager_runner)
    decode_runner = capture_decode_graph(
        model_runner=model_runner, prefill_runner=prefill_runner
    )
    if decode_runner is None:
        raise RuntimeError(
            "Elastic EP CUDA graph recapture did not create a decode graph runner."
        )
    current_platform.synchronize()
    return CudaGraphsCapture(
        eager_runner=model_runner.eager_runner,
        prefill_runner=prefill_runner,
        decode_runner=decode_runner,
    )


def validate_elastic_prefill_runner(
    runner: Optional[BaseRunner], eager_runner: EagerRunner
) -> None:
    if not check_cuda_graph_backend(Phase.PREFILL, Backend.DISABLED) and (
        runner is None or runner is eager_runner
    ):
        raise ValueError(
            "Elastic EP prefill graphs are enabled but this model/attention "
            "configuration did not produce a prefill graph runner."
        )


def release_decode_cuda_graph(
    *, decode_runner: Optional[BaseRunner], eager_runner: EagerRunner
) -> None:
    """Free a decode runner's captured graphs before it is replaced; the runner
    and its backend reference each other, so dropping it alone leaves them to
    the cyclic GC, which never frees them once the heap is frozen."""
    current_platform.synchronize()
    if decode_runner is not None and decode_runner is not eager_runner:
        decode_runner.backend.cleanup()
        current_platform.synchronize()


@runtime_checkable
class _CleanableGraphRunner(Protocol):
    def cleanup(self) -> None: ...


def release_graph_runners(
    *, runners: Iterable[Optional[BaseRunner | _CleanableGraphRunner]]
) -> int:
    """Free the captured graphs of every graph runner in ``runners``, once each,
    and return how many were freed. Eager and CPU runners hold none; anything
    else is reported, not skipped silently."""
    cleanups: dict[int, Callable[[], None]] = {}
    for runner in runners:
        if isinstance(runner, BaseCudaGraphRunner):
            cleanups[id(runner)] = runner.backend.cleanup
        elif isinstance(runner, _CleanableGraphRunner):
            cleanups[id(runner)] = runner.cleanup
        elif runner is not None and not isinstance(
            runner, (BaseRunner, CPUGraphRunner)
        ):
            logger.warning(
                "Not releasing graphs held by %s: not a graph runner",
                type(runner).__name__,
            )
    if not cleanups:
        return 0
    current_platform.synchronize()
    for cleanup in cleanups.values():
        cleanup()
    current_platform.synchronize()
    return len(cleanups)


def drop_elastic_cuda_graph_state(
    *,
    decode_runner: Optional[BaseRunner],
    eager_runner: EagerRunner,
    prefill_runner: Optional[BaseRunner] = None,
) -> None:
    release_decode_cuda_graph(decode_runner=decode_runner, eager_runner=eager_runner)
    if prefill_runner is not decode_runner:
        release_decode_cuda_graph(
            decode_runner=prefill_runner, eager_runner=eager_runner
        )
    set_global_graph_memory_pool(None)
    gc.collect()
    current_platform.empty_cache()


def capture_cuda_graphs(
    *,
    model_runner: ModelRunner,
    capture_decode_cuda_graph: bool = True,
    finalize: bool = True,
    defer_distributed_setup: bool = False,
) -> CudaGraphsCapture:
    """Capture cuda graphs. Requires init_attention_backends() to have run.

    Spec draft runners pass capture_decode_cuda_graph=False
    because they capture their own decode-style graphs separately.

    """

    model_runner.graph_shared_output = GraphSharedOutput.create_for_model_runner(
        model_runner
    )

    # The eager (no-cuda-graph) phase runner, built AFTER the attention
    # backend so its __init__ can warm up kernels (run-once) and allocate the
    # fixed-max static buffer — both before the cuda-graph runners, so that
    # buffer is canonical in the shared pool and the cg runners coalesce onto
    # it. Always built: it serves both the fully-disabled case (decode/prefill
    # runners point at it) and the eager fallback when a cg runner can't run a
    # batch.
    eager_runner = EagerRunner(model_runner, run_warmup=not defer_distributed_setup)

    if not defer_distributed_setup:
        refresh_deep_gemm_layout_memory_budget(model_runner)

    # cuda-graph capture: prefill before decode, so both coalesce onto the
    # eager buffer allocated above. (capture_prefill_graph routes prefill
    # to the eager runner when the prefill graph is disabled.)
    prefill_runner = (
        capture_prefill_graph(model_runner=model_runner, eager_runner=eager_runner)
        if not defer_distributed_setup
        else eager_runner
    )

    decode_runner: Optional[BaseRunner] = None
    if capture_decode_cuda_graph:
        if current_platform.capabilities.graph_capture:
            decode_runner = capture_decode_graph(
                model_runner=model_runner, prefill_runner=prefill_runner
            )
    else:
        decode_runner = eager_runner

    if finalize:
        finalize_cuda_graph_capture(model_runner)

    return CudaGraphsCapture(
        eager_runner=eager_runner,
        prefill_runner=prefill_runner,
        decode_runner=decode_runner,
    )


def finalize_cuda_graph_capture(model_runner: ModelRunner) -> None:
    """Run setup that must happen after the final graph capture."""
    # Register forward hooks AFTER cuda-graph capture so their tensor ops are
    # not traced into any captured graph — capture stays hook-free and hooks
    # fire only on the eager forward path (capture replay never runs Python
    # hooks anyway).
    if get_observability().forward_hooks:
        register_forward_hooks(model_runner.model, get_observability().forward_hooks)

    prealloc_symmetric_memory_pool(
        is_draft_worker=model_runner.is_draft_worker,
        enable_symm_mem=get_exec().comm.enable_symm_mem,
        device=model_runner.device,
        forward_stream=model_runner.forward_stream,
    )

    if model_runner.canary_manager is not None and not model_runner.is_draft_worker:
        model_runner.canary_manager.mark_init_finished()


def resolve_prefill_capture_shape(model_runner: ModelRunner) -> tuple[int, list[int]]:
    """Resolve the same effective shapes before and after deferred joiner capture."""
    config = get_exec().graph.cuda_graph_config.prefill
    context_length = model_runner.model_config.context_len
    if config.backend == Backend.FULL:
        max_capture_requests = config.full_prefill_max_req
        if max_capture_requests is None:
            max_capture_requests = max(get_schedule().chunked_prefill_size // 512, 1)
        max_capture_requests = min(
            max_capture_requests, model_runner.req_to_token_pool.size
        )
    else:
        max_capture_requests = model_runner.req_to_token_pool.size
    # The capture dummy batch has at most max_capture_requests rows, and
    # each row can contain at most context_length tokens. Their product is
    # therefore the largest aggregate-token bucket capture can represent.
    max_capture_tokens = max_capture_requests * context_length
    prefill_attn_backend = model_runner.attn_backend.resolve(ForwardMode.EXTEND)
    token_limit = prefill_attn_backend.prefill_cuda_graph_max_tokens
    if token_limit is not None:
        # The runner rounds each capture bucket up to the shard alignment.
        alignment = get_cuda_graph_batch_size_alignment()
        max_capture_tokens = min(
            max_capture_tokens, token_limit - token_limit % alignment
        )
    capture_num_tokens = sorted(
        num_tokens for num_tokens in config.bs if num_tokens <= max_capture_tokens
    )
    return max_capture_requests, capture_num_tokens


def capture_prefill_graph(
    *,
    model_runner: ModelRunner,
    eager_runner: EagerRunner,
    force_for_draft_worker: bool = False,
    elastic_recapture: bool = False,
) -> Optional[BaseRunner]:
    """Initialize a prefill graph runner and attach its capture usage."""

    memory_phase = "draft_prefill" if model_runner.is_draft_worker else "prefill"
    role = "draft" if model_runner.is_draft_worker else "target"

    # CPU prefill graph capture is owned by CPUGraphRunner; keep the shared
    # setup path eager for unsupported CPU configurations.
    if getattr(model_runner, "device", None) == "cpu":
        if not get_flags().capture.enable_torch_compile:
            return None
        if model_runner.is_draft_worker and not force_for_draft_worker:
            return None
        if (
            not hasattr(model_runner, "_uses_cpu_graph_attention_backend")
            or not model_runner._uses_cpu_graph_attention_backend()
        ):
            return None
        if check_cuda_graph_backend(Phase.PREFILL, Backend.DISABLED):
            return None
        prefill_backend = get_exec().graph.cuda_graph_config.prefill.backend
        if prefill_backend is not None and prefill_backend != Backend.FULL:
            raise ValueError(
                f"Unsupported CPU prefill graph backend: {prefill_backend!r}; "
                "only 'full' is supported on CPU."
            )
        return CPUGraphRunner(model_runner)

    if check_cuda_graph_backend(Phase.PREFILL, Backend.DISABLED):
        logger.info(
            "Disable prefill CUDA graph because cuda_graph_config "
            "resolved prefill.backend='disabled' (e.g. via "
            "--cuda-graph-backend-prefill=disabled or auto-disable rules)."
        )
        # Prefill cuda graph disabled: route eager prefill through the
        # EagerRunner (its can_run_graph returns False, so _forward_raw's
        # extend branch falls through to the eager path).
        if not model_runner.is_draft_worker:
            return eager_runner
        return None

    # Draft models skip here during __init__; the eagle worker calls
    # this method explicitly (force_for_draft_worker=True) after
    # init_lm_head so graphs capture the final embedding weights.
    if model_runner.is_draft_worker and not force_for_draft_worker:
        return None

    if model_runner.is_draft_worker and get_parallel().enable_prefill_cp:
        from sglang.srt.layers.cp.base import is_interleave

        if is_interleave():
            # EagleWorkerV2 requests capture again with force_for_draft_worker=True
            # after init_lm_head, bypassing the guard above. The interleave adapter
            # supports only target prefill; draft CP must stay eager on that call too.
            return None

    if model_runner.is_draft_worker and model_forward_enabled():
        # The graph would run SGLang's layers and the eager steps the provider's.
        raise ValueError(
            "--model-forward-backend cannot run a draft prefill graph; "
            "set --cuda-graph-backend-prefill disabled"
        )

    # Skip prefill CG for EAGLE target on tc_piecewise when the fixed server
    # capture ceiling is below FULL. EAGLE target prefill requests FULL, so a
    # NULL or LAST graph is dead; capturing it can perturb FP4/TRTLLM-MoE
    # state and corrupt decode replay (see #28386 and #28870). BCG and FullCG
    # capture FULL for EAGLE targets in PrefillCudaGraphRunner.__init__, so
    # they do not need this skip.
    if (
        model_runner.spec_algorithm.is_eagle()
        and not model_runner.is_draft_worker
        and get_server_return_hidden_states_mode() < CaptureHiddenMode.FULL
        and check_cuda_graph_backend(Phase.PREFILL, Backend.TC_PIECEWISE)
    ):
        logger.info(
            "Disable prefill CUDA graph for EAGLE target on tc_piecewise "
            "to avoid FP4/MoE decode-replay corruption (#28386)."
        )
        return eager_runner

    if (
        model_runner.lora_manager is not None
        and not model_runner.lora_manager.supports_prefill_cuda_graph
    ):
        logger.warning(
            "Disable prefill CUDA graph because the current LoRA "
            "configuration does not support it (unsupported LoRA backend, "
            "MoE LoRA without full or breakable capture, or DP attention)."
        )
        return eager_runner

    # Resolve the decoder once. Some VLM wrappers (for example Kimi-VL)
    # expose it as ``language_model`` rather than ``model``.
    try:
        language_model = resolve_language_model(model_runner.model)
    except AttributeError:
        logger.warning(
            "Disable prefill CUDA graph because the model is not a language model"
        )
        return None

    # Disable prefill CUDA graph for non capture size
    if not get_exec().graph.cuda_graph_config.prefill.bs:
        logger.warning("Disable prefill CUDA graph because the capture size is not set")
        return None

    prefill_config = get_exec().graph.cuda_graph_config.prefill
    prefill_backend = prefill_config.backend
    parallel = get_parallel()
    from sglang.srt.layers.cp.bcg import supports_prefill_cp_bcg

    if (
        prefill_backend == Backend.BREAKABLE
        and parallel.enable_prefill_cp
        and parallel.pp_size > 1
        and not supports_prefill_cp_bcg(model_runner.server_args)
    ):
        logger.warning(
            "Disable prefill CUDA graph because pipeline parallelism combined "
            "with prefill context parallelism is not validated."
        )
        return eager_runner
    context_length = model_runner.model_config.context_len
    max_capture_requests, capture_num_tokens = resolve_prefill_capture_shape(
        model_runner
    )
    if prefill_backend == Backend.FULL:
        prefill_config.full_prefill_max_req = max_capture_requests
    max_capture_tokens = max_capture_requests * context_length
    # Resolve the context- and request-capacity-bounded buckets once before
    # constructing the runner so every backend consumes the same config.
    prefill_config.bs = capture_num_tokens
    if not capture_num_tokens:
        logger.warning(
            "Disable prefill CUDA graph capture because no configured "
            "capture size fits backend=%s with max_capture_tokens=%s "
            "(max_capture_requests=%s, context_length=%s, request-pool size=%s).",
            prefill_backend,
            max_capture_tokens,
            max_capture_requests,
            context_length,
            model_runner.req_to_token_pool.size,
        )
        return eager_runner

    # Collect attention layers and moe layers from the model. Keep a VLM
    # wrapper that exposes ``language_model`` unchanged: assigning it to
    # ``model`` would register a duplicate module alias and duplicate the
    # model's state-dict namespace.
    if hasattr(model_runner.model, "model"):
        model_runner.model.model = language_model

    # Find the module that owns the decoder `layers`. Models wrap it at
    # varying depths: a direct text model exposes `.layers`, a CausalLM
    # wraps it as `.model.layers`, and some multimodal models add another
    # level (e.g. DeepSeek-OCR: OCR wrapper -> Deepseek*ForCausalLM ->
    # text model -> `.layers`). Descend the `.model` chain until we find it.
    layer_model = language_model
    while not hasattr(layer_model, "layers") and hasattr(layer_model, "model"):
        layer_model = layer_model.model

    if not hasattr(layer_model, "layers"):
        log_info_on_rank0(
            logger,
            f"Disable {role} prefill CUDA graph because the {role} model does "
            "not have a 'layers' attribute",
        )
        return None

    (
        model_runner.attention_layers,
        model_runner.moe_layers,
        model_runner.moe_fusions,
        model_runner.dsa_indexers,
        model_runner.mha_companion_layers,
    ) = model_runner.get_cuda_graph_layers(layer_model)
    (
        model_runner.attention_layers,
        model_runner.mha_companion_layers,
    ) = index_attention_layers_by_global_id(
        model_runner.attention_layers,
        model_runner.mha_companion_layers,
        layer_model,
    )

    supports_hybrid_graph = (
        getattr(layer_model, "supports_hybrid_prefill_graph", False)
        and prefill_backend == Backend.BREAKABLE
        and has_hybrid_graph_handlers(
            attention_layers=model_runner.attention_layers,
            moe_layers=model_runner.moe_layers,
            start_layer=model_runner.layer_info.start_layer,
            end_layer=model_runner.layer_info.end_layer,
            dense_layers=(
                layer_model.hybrid_prefill_graph_dense_layers
                if isinstance(layer_model, _DeclaresDenseGraphLayers)
                else ()
            ),
        )
    )
    # A decoder may own fewer attention layers than the runner's layer range,
    # e.g. looped passes that share KV cache layers but keep per-visit states.
    attention_start_layer = getattr(
        layer_model, "start_layer", model_runner.layer_info.start_layer
    )
    attention_end_layer = getattr(
        layer_model, "end_layer", model_runner.layer_info.end_layer
    )
    if not supports_hybrid_graph and not has_standard_gqa_for_all_local_layers(
        attention_layer_count=sum(
            layer is not None for layer in model_runner.attention_layers
        ),
        start_layer=attention_start_layer,
        end_layer=attention_end_layer,
    ):
        # TODO(yuwei): support Non-Standard GQA
        log_info_on_rank0(
            logger,
            "Disable prefill CUDA graph because some layers do not apply Standard GQA",
        )
        return None

    capture_name = f"{role} prefill"
    with measure_graph_capture(
        memory_phase, model_runner.device, model_runner.gpu_id
    ) as capture:
        logger.info(
            f"Capture {capture_name} CUDA graph begin. "
            f"backend={prefill_backend}, num_tokens={capture_num_tokens}, "
            f"avail mem={capture.before_mem_gb:.2f} GB"
        )
        prefill_runner = PrefillCudaGraphRunner(
            model_runner, elastic_recapture=elastic_recapture
        )

    prefill_runner.capture_usage = capture.usage
    logger.info(
        f"Capture {capture_name} CUDA graph end. "
        f"elapsed={capture.usage.time_s:.2f} s, "
        f"mem usage={capture.usage.memory_gb:.2f} GB, "
        f"avail mem={capture.after_mem_gb:.2f} GB."
    )
    return prefill_runner


def capture_decode_graph(
    *, model_runner: ModelRunner, prefill_runner: Optional[BaseRunner] = None
) -> Optional[BaseRunner]:
    """Capture device graphs."""
    if get_exec().moe.enable_paged_experts and not model_runner.is_draft_worker:
        from sglang.srt.layers.moe.paged_experts.precopy import install

        # The paged executors are final (sizing ran with the memory pool): link the
        # pre-copies before any decode capture.
        install(model_runner.model)
    if model_runner.is_draft_worker:
        memory_phase = "draft_decode"
    elif model_runner.spec_algorithm.is_speculative():
        memory_phase = "target_verify"
    else:
        memory_phase = "decode"

    # A PD prefill server never replays the target-verify graph, and its pool
    # is built without the spec-verify scratch the capture would need.
    if (
        model_runner.spec_algorithm.is_speculative()
        and not model_runner.is_draft_worker
        and get_disagg().disaggregation_mode == "prefill"
    ):
        return None
    if not model_runner.is_generation:
        # TODO: Currently, cuda graph only captures decode steps, which only exists for generation models
        return None

    if get_model().model_impl.lower() == ModelImpl.MINDSPORE:
        return None
    if check_cuda_graph_backend(Phase.DECODE, Backend.DISABLED):
        return None

    if getattr(model_runner, "device", None) == "cpu":
        if not get_flags().capture.enable_torch_compile:
            return None
        if (
            not hasattr(model_runner, "_uses_cpu_graph_attention_backend")
            or not model_runner._uses_cpu_graph_attention_backend()
        ):
            return None
        decode_backend = get_exec().graph.cuda_graph_config.decode.backend
        if decode_backend != Backend.FULL:
            raise ValueError(
                f"Unsupported CPU decode graph backend: {decode_backend!r}; "
                "only 'full' is supported on CPU."
            )
        runner = (
            prefill_runner
            if isinstance(prefill_runner, CPUGraphRunner)
            else CPUGraphRunner(model_runner)
        )
        return runner

    graph_backend = defaultdict(
        lambda: f"{current_platform.device_name} graph",
        {
            "cuda": "CUDA graph",
            "musa": "CUDA graph",
            "npu": "NPU graph",
            "xpu": "XPU graph",
        },
    )
    role = "draft" if model_runner.is_draft_worker else "target"
    if model_runner.spec_algorithm.is_speculative():
        capture_name = f"{role} verify"
        num_tokens_per_req = model_runner.decode_num_tokens_per_req()
    else:
        capture_name = f"{role} decode"
        num_tokens_per_req = 1
    decode_backend = get_exec().graph.cuda_graph_config.decode.backend
    with measure_graph_capture(
        memory_phase, model_runner.device, model_runner.gpu_id
    ) as capture:
        logger.info(
            f"Capture {capture_name} {graph_backend[model_runner.device]} begin. "
            f"backend={decode_backend}, num_tokens_per_req={num_tokens_per_req}, "
            f"avail mem={capture.before_mem_gb:.2f} GB"
        )

        GraphRunnerCls = current_platform.get_graph_runner_cls()
        if GraphRunnerCls is None:
            require_out_of_tree_impl(
                current_platform,
                hook="get_graph_runner_cls()",
                subsystem="CUDA graph runner",
            )
            graph_runners = defaultdict(
                model_runner._decode_cuda_graph_runner_cls,
                {
                    "xpu": XPUGraphRunner,
                },
            )
            GraphRunnerCls = graph_runners[model_runner.device]
        runner = GraphRunnerCls(model_runner)

    runner.capture_usage = capture.usage
    # The runner owns the bucket list: a dp-local draft aligns by its local
    # batch, which a global re-derivation here would reject as empty.
    logger.info(
        f"Capture {capture_name} {graph_backend[model_runner.device]} end. "
        f"bs={runner.capture_bs}, "
        f"elapsed={capture.usage.time_s:.2f} s, "
        f"mem usage={capture.usage.memory_gb:.2f} GB, "
        f"avail mem={capture.after_mem_gb:.2f} GB."
    )
    return runner
