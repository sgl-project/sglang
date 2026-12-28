# Copyright 2023-2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""PrefillCudaGraphRunner — runs the EXTEND phase under a pluggable backend.

Backend selection comes from cuda_graph_config.prefill:
  - "breakable"    — default on CUDA, BreakableCudaGraphBackend:
                      segmented capture (no torch.compile). Captures the
                      transformer body with one request slot, then replays it
                      with live batch metadata; multi-request prefill is
                      supported by running attention metadata and the
                      LM-head/logits tail outside the captured body.
  - "full"         — FullCudaGraphBackend: one graph per num_tokens bucket
                      for the captured transformer body. Capture uses
                      cuda_graph_config.prefill.full_prefill_max_req request
                      slots (auto-derived when unset); replay pads num_tokens
                      to the nearest bucket and pads unused request slots with
                      zero-length sentinels. bs > slots falls back to eager.
                      Attention metadata is refreshed out-of-graph against the
                      slot-padded batch before capture/replay.
  - "tc_piecewise" — TcPiecewiseCudaGraphBackend: torch.compile
                      wraps the model; per-shape compiled/captured pieces live
                      in torch.compile's internal cache. Multi-request prefill
                      is supported.
  - "disabled"     — handled at the model_runner level; runner not constructed.
"""

from __future__ import annotations

import copy
import dataclasses
import inspect
import logging
import sys
import time
from collections.abc import Mapping, Sequence
from contextlib import contextmanager, nullcontext
from dataclasses import dataclass
from types import MappingProxyType
from typing import (
    TYPE_CHECKING,
    Any,
    Dict,
    Optional,
    Protocol,
    Union,
    runtime_checkable,
)

import msgspec
import torch
import tqdm

from sglang.kernels.ops.attention.kv_indices import (
    create_chunked_prefix_cache_kv_indices,
)
from sglang.srt.configs.model_config import is_kimi_k31, is_qwen4_exp
from sglang.srt.distributed.parallel_state import graph_capture
from sglang.srt.layers.attention.base_attn_backend import SharedReadEnds
from sglang.srt.layers.attention.dsa.utils import is_dsa_enable_prefill_cp
from sglang.srt.layers.cp.bcg import supports_prefill_cp_bcg
from sglang.srt.layers.cp.bcg.bcg import (
    PrefillCPBCGInput,
    execute_prefill_cp_bcg,
    filter_prefill_cp_bcg_capture_num_tokens,
)
from sglang.srt.layers.cp.utils import (
    is_cp_active,
    is_mla_cp_enabled,
)
from sglang.srt.layers.dp_attention import (
    DpPaddingMode,
    dp_slot_in,
    set_dp_buffer_len,
    set_is_extend_in_batch,
)
from sglang.srt.layers.layer_boundary.layout import input_scattered_configured
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.layers.pooler import EmbeddingPoolerOutput
from sglang.srt.mem_cache.dsa_cache_layer_split import LayerSplitDSATokenToKVPool
from sglang.srt.mem_cache.kv.decl import STATE_PART
from sglang.srt.model_executor.cuda_graph_buffer_registry import (
    CudaGraphBufferRegistry,
    build_prefill_registry,
)
from sglang.srt.model_executor.cuda_graph_config import Backend
from sglang.srt.model_executor.forward_batch_info import (
    ForwardBatch,
    NgramEmbeddingInfo,
    PPProxyTensors,
    compute_local_num_token_non_padded,
    enable_num_token_non_padded,
    prefill_graph_tolerates_sum_len,
)
from sglang.srt.model_executor.forward_context import (
    ForwardContext,
    forward_context,
    get_req_to_token_pool,
    get_token_to_kv_pool,
)
from sglang.srt.model_executor.forward_mode import CaptureHiddenMode, ForwardMode
from sglang.srt.model_executor.runner.base_cuda_graph_runner import (
    BaseCudaGraphRunner,
    freeze_gc,
)
from sglang.srt.model_executor.runner.flashinfer_autotune import (
    flashinfer_tactics_cache_for_persistence,
)
from sglang.srt.model_executor.runner.shape_key import ShapeKey
from sglang.srt.model_executor.runner_backend.full_cuda_graph_backend import (
    FullCudaGraphBackend,
)
from sglang.srt.model_executor.runner_backend.utils import (
    resolve_prefill_backend,
)


def _full_graph_backend_types() -> tuple[type, ...]:
    from sglang.srt.hardware_backend.xpu.graph_runner.xpu_full_graph_backend import (
        FullXPUGraphBackend,
    )

    return (FullCudaGraphBackend, FullXPUGraphBackend)


def _is_full_graph_backend(backend: Any) -> bool:
    return isinstance(backend, _full_graph_backend_types())


def _has_chunked_local_attn(model_runner: Any) -> bool:
    return any(
        getattr(owner, "attention_chunk_size", None) is not None
        for owner in (
            model_runner,
            getattr(model_runner, "model_config", None),
            getattr(model_runner, "attn_backend", None),
        )
    )


from sglang.srt.layers.dp_attention import (
    get_cuda_graph_max_batch_size,
    require_attn_tp_gather,
    require_gathered_buffer,
    require_mlp_tp_gather,
)
from sglang.srt.model_executor.runner_backend_utils import (
    PREFILL_CUDA_GRAPH_CAPTURE_FAILED_MSG,
)
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.context import (
    BCG_FAILURE_HINT,
)
from sglang.srt.model_executor.runner_backend_utils.tc_piecewise_cuda_graph import (
    TCPCG_FAILURE_HINT,
    set_tc_piecewise_forward_context,
)
from sglang.srt.model_executor.runner_utils.buffers import (
    PrefillInputBuffers,
)
from sglang.srt.model_executor.runner_utils.capture_mode import model_capture_mode
from sglang.srt.model_executor.runner_utils.forward_batch import set_forward_batch
from sglang.srt.model_executor.runner_utils.pool import (
    get_or_create_global_graph_capture_stream,
)
from sglang.srt.model_executor.runner_utils.pp_proxy import pack_mm_input_embeds
from sglang.srt.model_executor.runner_utils.prefill_graph import (
    PrefillAttentionBreaks,
    captured_mha_companion_layers,
    prefill_attention_replay_scope,
    prefill_graph_scope,
    record_prefill_attention_breaks,
    restoring_prefill_attention_breaks,
)
from sglang.srt.model_executor.runner_utils.shared_read_event import (
    maybe_publish_prefill_shared_read_done,
)
from sglang.srt.model_loader.utils import resolve_language_model
from sglang.srt.runtime_context import (
    get_context,
    get_exec,
    get_flags,
    get_forward,
    get_memory,
    get_parallel,
    get_platform,
    get_schedule,
)
from sglang.srt.speculative.dfly_validation import dfly_targets_hy4_flash
from sglang.srt.speculative.eagle_utils import get_draft_input_from_target_hidden_dim
from sglang.srt.utils import (
    get_available_gpu_memory,
    is_cuda,
    is_gfx95_supported,
    is_npu,
)
from sglang.srt.utils.aiter import maybe_pre_warm_aiter_chip_info
from sglang.srt.utils.foundry_adapter import get_foundry_adapter

if TYPE_CHECKING:
    from sglang.srt.layers.attention.base_attn_backend import AttentionBackend
    from sglang.srt.model_executor.model_runner import ModelRunner
    from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

logger = logging.getLogger(__name__)

# A replay executes every padded token in its capture bucket. Sparse bucket
# lists can otherwise turn the lower launch overhead into substantially more
# model work than an exact-shape eager forward.
_MAX_PREFILL_CUDA_GRAPH_PADDING_FACTOR = 2
# Prefix attention adds one loop body per chunk to the captured topology, so
# capture a small geometric set and round each replay up to the nearest one.
_CHUNKED_PREFIX_VARIANTS = (1, 2, 4, 8, 16)


def _uses_gdn_linear_attention(attn_backend: Any) -> bool:
    from sglang.srt.layers.attention.hybrid_linear_attn_backend import (
        HybridLinearAttnBackend,
    )
    from sglang.srt.layers.attention.linear.gdn_backend import GDNAttnBackend

    return isinstance(attn_backend, GDNAttnBackend) or (
        isinstance(attn_backend, HybridLinearAttnBackend)
        and isinstance(attn_backend.linear_attn_backend, GDNAttnBackend)
    )


class _GdnPrefillNormLayout(msgspec.Struct, frozen=True):
    rows_per_token: int
    width: int
    dtype: torch.dtype
    device: torch.device
    activation: str
    fused: bool

    def row_tile(self, num_tokens: int) -> int:
        rows = num_tokens * self.rows_per_token
        if self.fused:
            from sglang.kernels.ops.attention.fla.fused_norm_gate import (
                layer_norm_gated_launch_config,
            )

            return layer_norm_gated_launch_config(
                rows,
                self.width,
                self.dtype,
                is_rms_norm=True,
                activation=self.activation,
            )[0]
        from sglang.kernels.ops.attention.fla.layernorm_gated import calc_rows_per_block

        return calc_rows_per_block(rows, self.device)


def _gdn_prefill_norm_layouts(
    model_runner: ModelRunner,
) -> Optional[tuple[_GdnPrefillNormLayout, ...]]:
    if not is_cuda() or not _uses_gdn_linear_attention(model_runner.attn_backend):
        return ()
    gdn_types = _loaded_gdn_module_types()
    if not gdn_types:
        return ()
    from sglang.kernels.ops.attention.fla.fused_norm_gate import FusedRMSNormGated
    from sglang.kernels.ops.attention.fla.layernorm_gated import RMSNorm

    layouts = set()
    for module in _resolve_transformer_layer_model(model_runner.model).modules():
        if isinstance(module, gdn_types):
            norm = module.norm
            if type(norm) not in (RMSNorm, FusedRMSNormGated):
                return None
            layouts.add(
                _GdnPrefillNormLayout(
                    rows_per_token=module.num_v_heads // module.attn_tp_size,
                    width=module.head_v_dim,
                    dtype=module.in_proj_qkvz.params_dtype,
                    device=norm.weight.device,
                    activation=norm.activation,
                    fused=type(norm) is FusedRMSNormGated,
                )
            )
    return tuple(layouts)


def _deterministic_inference_enabled() -> bool:
    return (
        get_context().is_config_namespace_published("exec")
        and get_exec().deterministic.enable_deterministic_inference
    )


def _gdn_projection_is_m_invariant(projection: torch.nn.Module) -> bool:
    """Qualify the selected loaded method, not a checkpoint's precision label."""
    from sglang.srt.layers.quantization.fp4_utils import get_fp4_gemm_runner_backend
    from sglang.srt.layers.quantization.modelopt_quant import (
        ModelOptFp4LinearMethod,
        ModelOptFp8LinearMethod,
    )

    method = projection.quant_method
    if projection.bias is not None:
        return False
    if type(method) is ModelOptFp8LinearMethod:
        if (
            method.use_marlin
            or projection.input_scale is None
            or projection.weight.dtype != torch.float8_e4m3fn
        ):
            return False
        if method.use_sm120_fp8:
            # The normal SM12x facade/BMM is M-dependent. Main's existing
            # deterministic implementation has a fixed reduction schedule.
            return _deterministic_inference_enabled()
        return get_platform().is_sm100 and projection.use_flashinfer_bmm
    if type(method) is ModelOptFp4LinearMethod:
        return (
            get_platform().is_sm100
            and method.quant_mode == "w4a4"
            and get_fp4_gemm_runner_backend().is_flashinfer()
            and projection.weight.dtype == torch.uint8
        )
    return False


def _layer_model_requires_exact_gdn_prefill_bucket(
    layer_model: torch.nn.Module,
    *,
    has_external_body: bool = False,
) -> bool:
    if not is_cuda():
        return False
    if (
        get_flags().sp.enabled
        or has_external_body
        or external_prefill_body(layer_model) is not None
    ):
        # Loaded Python projection methods do not describe an external body.
        return True

    from sglang.srt.layers.linear import LinearBase, MergedColumnParallelLinear
    from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod

    gdn_types = _loaded_gdn_module_types()
    skipped = set()
    found_gdn = False
    for module in layer_model.modules():
        if gdn_types and isinstance(module, gdn_types):
            found_gdn = True
            # conv1d stores a convolution weight in a LinearBase wrapper.
            skipped.add(module.conv1d)
            ba = module.in_proj_ba
            if (
                type(ba) is MergedColumnParallelLinear
                and isinstance(ba.quant_method, UnquantizedLinearMethod)
                and ba.params_dtype == torch.bfloat16
                and ba.weight.dtype == torch.bfloat16
                and ba.bias is None
                and not ba.gather_output
            ):
                # _forward_ba_proj uses the persistent, row-invariant matmul.
                skipped.add(ba)
        if (
            isinstance(module, LinearBase)
            and module not in skipped
            and not _gdn_projection_is_m_invariant(module)
        ):
            return True
    # Includes MHA and FFN projections, but not the eager LM head or vision tower.
    return not found_gdn


def _requires_exact_gdn_prefill_bucket(model_runner: ModelRunner) -> bool:
    if not is_cuda() or not _uses_gdn_linear_attention(model_runner.attn_backend):
        return False
    layer_model = _resolve_transformer_layer_model(model_runner.model)
    return _layer_model_requires_exact_gdn_prefill_bucket(
        layer_model,
        has_external_body=external_prefill_body(model_runner.model) is not None,
    )


def _loaded_gdn_module_types() -> tuple[type[torch.nn.Module], ...]:
    types = []
    for mod_name, cls_name in (
        ("sglang.srt.models.qwen3_5", "Qwen3_5GatedDeltaNet"),
        ("sglang.srt.models.qwen3_next", "Qwen3GatedDeltaNet"),
    ):
        mod = sys.modules.get(mod_name)
        cls = getattr(mod, cls_name, None) if mod is not None else None
        if isinstance(cls, type):
            types.append(cls)
    return tuple(types)


def _stamp_gdn_prefill_max_tokens(
    gdn_modules: Sequence[torch.nn.Module], max_tokens: Optional[int]
) -> None:
    for module in gdn_modules:
        module._gdn_prefill_max_tokens = max_tokens
        module.in_proj_ba._gdn_prefill_max_tokens = max_tokens


def configure_gdn_prefill_model(
    model: torch.nn.Module,
    *,
    attn_backend: Any = None,
) -> Optional[int]:
    """Synchronize per-module prefill invariance with the loaded bucket policy."""
    if not isinstance(model, torch.nn.Module):
        return 0
    gdn_types = _loaded_gdn_module_types()
    if not gdn_types:
        return 0
    try:
        layer_model = _resolve_transformer_layer_model(model)
    except RuntimeError:
        layer_model = model
    gdn_modules = [m for m in layer_model.modules() if isinstance(m, gdn_types)]
    if not gdn_modules:
        return 0
    has_external = (
        external_prefill_body(model) is not None
        or external_prefill_body(layer_model) is not None
    )
    if not is_cuda() or (
        attn_backend is not None and not _uses_gdn_linear_attention(attn_backend)
    ):
        max_tokens: Optional[int] = 0
    elif has_external or get_flags().sp.enabled:
        max_tokens = 0
    elif _deterministic_inference_enabled():
        max_tokens = None
    elif _layer_model_requires_exact_gdn_prefill_bucket(
        layer_model, has_external_body=has_external
    ):
        max_tokens = 0
    else:
        from sglang.kernels.ops.attention.fla.fused_norm_gate import FusedRMSNormGated
        from sglang.kernels.ops.attention.fla.layernorm_gated import RMSNorm

        max_tokens = (
            None
            if all(
                type(module.norm) in (RMSNorm, FusedRMSNormGated)
                for module in gdn_modules
            )
            else 0
        )
    _stamp_gdn_prefill_max_tokens(gdn_modules, max_tokens)
    return max_tokens


def get_prefill_num_tokens_to_capture(capture_tokens: Sequence[int]) -> list[int]:
    """Align capture and replay buckets to the same TP/CP token-shard widths.

    Dummy capture batches bypass eager padding. Unequal shards can mismatch
    collectives when a dense FFN runs with moe_dense_tp_size=1.
    """
    return sorted({get_cuda_graph_max_batch_size(n) for n in capture_tokens})


def prefill_capture_hidden_mode(
    *,
    spec_algorithm: SpeculativeAlgorithm,
    is_draft_worker: bool,
    is_breakable: bool,
    architectures: Sequence[str],
    server_mode: CaptureHiddenMode,
) -> CaptureHiddenMode:
    """The hidden-state mode a prefill graph captures; a forward needing more
    runs eagerly. Breakable EAGLE drafts need LAST, EAGLE targets and DFlash
    FULL, and an HY4 DFly target LAST to seed each request's first draft."""
    is_eagle = spec_algorithm.is_eagle()
    if is_breakable and is_eagle and is_draft_worker:
        return CaptureHiddenMode.LAST
    if (is_eagle and not is_draft_worker) or spec_algorithm.is_dflash_family():
        return CaptureHiddenMode.FULL
    # Hy4-Flash prefill is not graph-validated; its DFly prefill stays eager.
    if (
        spec_algorithm.is_dfly()
        and not is_draft_worker
        and not dfly_targets_hy4_flash(architectures)
    ):
        return max(CaptureHiddenMode.LAST, server_mode)
    return server_mode


def _chunked_prefix_variant(num_chunks: int) -> str:
    return f"chunked_prefix:{num_chunks}"


def _ceil_div(a: int, b: int) -> int:
    return -(-a // b)


def _resolve_transformer_layer_model(model: torch.nn.Module) -> torch.nn.Module:
    """Find the module that owns decoder layers behind language/model wrappers."""
    try:
        layer_model = resolve_language_model(model)
    except AttributeError:
        layer_model = getattr(model, "language_model", model)

    seen = set()
    while not hasattr(layer_model, "layers") and hasattr(layer_model, "model"):
        obj_id = id(layer_model)
        if obj_id in seen:
            break
        seen.add(obj_id)
        layer_model = layer_model.model

    if not hasattr(layer_model, "layers"):
        raise RuntimeError(
            f"could not resolve inner layer_model on {type(model).__name__}; "
            f"resolved to {type(layer_model).__name__} without layers."
        )
    return layer_model


def set_external_prefill_body(model: torch.nn.Module, body: Any) -> None:
    """Mark the transformer body prefill graphs capture as a kernel plugin's
    (spec.SupportsPrefillBody), which reads the pools inside the graph."""
    model.__dict__["_external_prefill_body"] = body
    try:
        layer_model = _resolve_transformer_layer_model(model)
    except RuntimeError:
        layer_model = None
    if layer_model is not None:
        layer_model.__dict__["_external_prefill_body"] = body
    configure_gdn_prefill_model(model)


def external_prefill_body(model: torch.nn.Module) -> Optional[Any]:
    return model.__dict__.get("_external_prefill_body")


def _build_layer_model_forward_kwargs(
    layer_model: torch.nn.Module,
    forward_batch: ForwardBatch,
    pp_proxy_tensors: Optional[PPProxyTensors],
) -> Dict[str, Any]:
    """Bind optional transformer inputs by name across model signatures."""
    parameters = inspect.signature(layer_model.forward).parameters
    kwargs = {}
    for embeds_name in ("input_embeds", "inputs_embeds"):
        if embeds_name in parameters:
            kwargs[embeds_name] = forward_batch.input_embeds
            break
    if pp_proxy_tensors is not None and "pp_proxy_tensors" in parameters:
        kwargs["pp_proxy_tensors"] = pp_proxy_tensors
    return kwargs


def _slice_output_rows(output: Any, num_tokens: int) -> Any:
    """Slice every tensor leaf in a transformer-body output by token rows.

    Full prefill graphs replay at a padded token bucket. Most models return a
    single hidden-state tensor, while auxiliary-hidden-state models (for
    example DFLASH targets) return nested tuple/list structures. Slicing the
    outer sequence would change its structure instead of removing padded rows.
    """
    if output is None:
        return None
    if torch.is_tensor(output) or isinstance(output, PPProxyTensors):
        return output[:num_tokens]
    if isinstance(output, tuple):
        return tuple(_slice_output_rows(item, num_tokens) for item in output)
    if isinstance(output, list):
        return [_slice_output_rows(item, num_tokens) for item in output]
    raise TypeError(f"Unsupported full prefill CUDA graph output: {type(output)}")


@runtime_checkable
class _SupportsDeepStackReplay(Protocol):
    def get_num_deepstack_embeddings(self) -> int: ...


def _resolve_deepstack_replay_width(
    *, model: Any, hidden_size: int, uses_eager_prefill_tail: bool
) -> int:
    # Only the eager-tail backends (BREAKABLE/FULL) bind and refresh this slot;
    # tc_piecewise captures the outer forward and never reads it.
    if not uses_eager_prefill_tail:
        return 0
    if isinstance(model, _SupportsDeepStackReplay):
        return hidden_size * model.get_num_deepstack_embeddings()
    return 0


def _refresh_deepstack_replay_slot(
    slot: torch.Tensor, deepstack_embeds: Optional[torch.Tensor]
) -> None:
    """Sync the captured DeepStack slot for this replay.

    Absence zeroes the slot so previous rows cannot bleed through the LM's
    ``add_``; a non-empty tensor that does not fit raises instead — replaying
    with zeros would silently serve the request without its visual part.
    """
    if deepstack_embeds is None or deepstack_embeds.numel() == 0:
        slot.zero_()
        return

    num_tokens = slot.shape[0]
    if (
        deepstack_embeds.ndim != slot.ndim
        or deepstack_embeds.shape[0] > num_tokens
        or deepstack_embeds.shape[1:] != slot.shape[1:]
        or deepstack_embeds.dtype != slot.dtype
        or deepstack_embeds.device != slot.device
    ):
        raise RuntimeError(
            "input_deepstack_embeds does not fit the captured BCG replay slot: "
            f"got shape={tuple(deepstack_embeds.shape)}, "
            f"dtype={deepstack_embeds.dtype}, device={deepstack_embeds.device}; "
            f"slot holds up to {num_tokens} rows of {tuple(slot.shape[1:])} "
            f"{slot.dtype} on {slot.device}."
        )

    num_rows = deepstack_embeds.shape[0]
    slot[:num_rows].copy_(deepstack_embeds)
    slot[num_rows:].zero_()


@dataclass(frozen=True)
class _ChunkedPrefixCaptureBuffers:
    """Runner-owned tensors shared by every prefix and token-bucket variant.

    ``starts`` / ``starts_cpu`` are constant (chunk ``c`` always starts at
    ``c * prefix_chunk_len``) and filled once at allocation.
    """

    starts: torch.Tensor  # (max_chunks, req_slots)
    seq_lens: torch.Tensor  # (max_chunks, req_slots)
    cu_seq_lens: torch.Tensor  # (max_chunks, req_slots + 1)
    starts_cpu: torch.Tensor
    seq_lens_cpu: torch.Tensor
    kv_indices: torch.Tensor  # (max_chunks, prefix_chunk_capacity)


def prefill_failure_msg(backend_name: str) -> str:
    """Render PREFILL_CUDA_GRAPH_CAPTURE_FAILED_MSG with a backend-specific
    numbered suggestion list. The runner is only constructed for BREAKABLE
    or TC_PIECEWISE; other values fall back to a generic OOM-style list."""
    if backend_name == Backend.BREAKABLE:
        hint = BCG_FAILURE_HINT
    elif backend_name == Backend.TC_PIECEWISE:
        hint = TCPCG_FAILURE_HINT
    else:
        hint = (
            "1. disable the prefill CUDA graph by --cuda-graph-backend-prefill=disabled\n"
            "2. if it is an OOM problem, set --mem-fraction-static to a smaller value "
            "(e.g., 0.8 or 0.7) or set --cuda-graph-max-bs-prefill to a smaller value "
            "(e.g., 2048)\n"
        )
    return PREFILL_CUDA_GRAPH_CAPTURE_FAILED_MSG.format(
        backend=backend_name, suggestions=hint
    )


# Static prefill input tensors owned by captured-body backends (Breakable and
# Full). Each is a 1-D int64 tensor of length max_bs; captured graphs read
# these stable addresses during replay.
_PREFILL_STATIC_FIELDS = (
    "seq_lens",
    "extend_seq_lens",
    "extend_prefix_lens",
    "extend_start_loc",
    "req_pool_indices",
    "orig_seq_lens",
)


def _stage_engram_history(
    static: torch.Tensor,
    sequence_start: torch.Tensor,
    history: Optional[torch.Tensor],
    bs: int,
    req_slots: int,
) -> None:
    """Copy a replay's engram history rows (the ids before each request's
    chunk) into the rows a full graph captured; the padded request slots read a
    sequence start."""
    if history is None:
        raise RuntimeError(
            "A full prefill graph replay needs the extend batch's engram_history"
        )
    static[:bs].copy_(history)
    static[bs:req_slots].copy_(sequence_start.expand(req_slots - bs, -1))


class PrefillCudaGraphRunner(BaseCudaGraphRunner):
    """Prefill-phase CUDA graph runner.

    Owns: PrefillInputBuffers, capture-num-tokens list, attention layers
    snapshot, and the pluggable self.backend. The backend handles capture
    + replay mechanics; this runner handles dummy ForwardBatch construction,
    buffer population, attention metadata init, and output slicing.
    """

    _use_draft_input_embeds = False
    _fa4_prefill = False
    _backend_can_run_prefill_cuda_graph = None
    # The backend's batch-dependent check, judged from a ScheduleBatch for the DP vote.
    _backend_vote_prefill_cuda_graph = None
    _backend_prefill_graph_replay_matches_eager = None
    _captured_attn_metadata_max_bs: Optional[int] = None
    _dcp_extend_active = False
    _kimi_k31_rocm_bcg = False
    _is_breakable_backend = False
    # The BCG graphs whose replay restores attention state at its breaks, with
    # the state each break saw at capture. A graph absent here replays directly.
    _attention_breaks: Mapping[ShapeKey, PrefillAttentionBreaks] = MappingProxyType({})
    _captured_mha_companion = False
    # Full graphs of a model with an engram hasher: its staged history rows.
    _engram_history: Optional[torch.Tensor] = None
    _requires_exact_prefill_bucket: bool = False
    _gdn_norm_layouts: tuple[_GdnPrefillNormLayout, ...] = ()
    dllm_attention = None

    def _init_gdn_prefill_policy(self, model_runner: ModelRunner) -> None:
        self._requires_exact_prefill_bucket = _requires_exact_gdn_prefill_bucket(
            model_runner
        )
        self._gdn_norm_layouts = ()
        if not self._requires_exact_prefill_bucket:
            layouts = _gdn_prefill_norm_layouts(model_runner)
            if layouts is None:
                self._requires_exact_prefill_bucket = True
            else:
                self._gdn_norm_layouts = layouts
        model = getattr(model_runner, "model", None)
        if isinstance(model, torch.nn.Module):
            configure_gdn_prefill_model(
                model, attn_backend=getattr(model_runner, "attn_backend", None)
            )

    @property
    def captured_mha_companion(self) -> bool:
        """Whether BCG capture took the MHA companion, whose prefix pass is
        per-batch Python that a replay skips: prefix batches then run eagerly."""
        return self._captured_mha_companion

    def __init__(self, model_runner: ModelRunner):
        if get_schedule().enable_mixed_chunk:
            backend = get_exec().graph.cuda_graph_config.prefill.backend
            assert backend in (Backend.BREAKABLE, Backend.FULL), (
                "Mixed chunk prefill requires a padded prefill CUDA graph "
                f"backend; got '{backend}'."
            )
        super().__init__(model_runner)
        self.dllm_attention = model_runner.attn_backend.dllm_attention
        self._backend_can_run_prefill_cuda_graph = (
            self.dllm_attention.can_run_prefill_cuda_graph
            if self.dllm_attention is not None
            else getattr(model_runner.attn_backend, "can_run_prefill_cuda_graph", None)
        )
        self._backend_vote_prefill_cuda_graph = getattr(
            model_runner.attn_backend, "vote_prefill_cuda_graph", None
        )
        self._backend_prefill_graph_replay_matches_eager = getattr(
            model_runner.attn_backend, "prefill_graph_replay_matches_eager", None
        )
        prefill_attn_backend = getattr(
            model_runner.attn_backend, "prefill_backend", model_runner.attn_backend
        )
        self._fa4_prefill = getattr(
            prefill_attn_backend, "fa_impl_ver", None
        ) == 4 or getattr(prefill_attn_backend, "fa3_upgrades_to_fa4", False)
        # --- model flags ----------------------------------------------
        self.quant_config = getattr(model_runner.model, "quant_config", None)
        self.is_multimodal = model_runner.model_config.is_multimodal
        self.is_dsv41_model = (
            model_runner.model_config.hf_config.model_type == "deepseek_v41"
        )
        self.enable_lora = model_runner.lora_manager is not None
        # Classification/reward forwards branch on return_pooled_hidden_states;
        # capture must use the same flag value as replay for those models.
        self.capture_return_pooled_hidden_states = not model_runner.is_generation

        # --- prefill graph config -------------------------------------
        prefill_config = get_exec().graph.cuda_graph_config.prefill
        self.prefill_backend_name = prefill_config.backend
        self._is_breakable_backend = self.prefill_backend_name == Backend.BREAKABLE
        qwen_bcg = self.prefill_backend_name == Backend.BREAKABLE and is_qwen4_exp(
            model_runner.model_config.hf_config
        )
        # Keep mixed vision batches eager in both the DP vote and local replay.
        mistral5_bcg = (
            self._is_breakable_backend
            and model_runner.model_config.hf_config.model_type == "mistral_large_5"
        )
        self._text_only_bcg = qwen_bcg or mistral5_bcg
        self._qwen_bcg_hc_sidechannel = qwen_bcg and not model_runner.is_draft_worker
        self._qwen_bcg_mtp_draft = qwen_bcg and model_runner.is_draft_worker
        self.prefer_eager_mixed_prefill = (
            self.prefill_backend_name == Backend.BREAKABLE
            and get_parallel().attn_dp_enabled
            and getattr(
                model_runner.attn_backend,
                "prefer_eager_mixed_prefill_under_dp_attention",
                False,
            )
        )
        self._init_gdn_prefill_policy(model_runner)
        # bs in prefill carries the captured shape (token count for
        # tc_piecewise) — one shape knob per phase.
        capture_tokens = prefill_config.bs
        assert capture_tokens is not None, "cuda_graph_config[prefill].bs is not set"
        self.capture_num_tokens = get_prefill_num_tokens_to_capture(capture_tokens)
        assert self.capture_num_tokens, "cuda_graph_config[prefill].bs is empty"

        # --- runner bounds --------------------------------------------
        self.max_num_tokens = max(self.capture_num_tokens)
        self.max_bs = model_runner.req_to_token_pool.size
        self.max_context_size = prefill_config.max_context_size
        self.max_seq_len = prefill_config.max_seq_len
        if self.max_seq_len is None:
            self.max_seq_len = (
                model_runner.attn_backend.prefill_cuda_graph_default_max_seq_len
            )
            if self.max_seq_len is not None:
                logger.info(
                    "Prefill CUDA graph replays contexts up to %d tokens, the "
                    "attention backend's default; longer contexts run eager prefill.",
                    self.max_seq_len,
                )
        self._validate_max_context_capacity(
            max_context_size=self.max_context_size,
            req_to_token_row_width=model_runner.req_to_token_pool.row_width,
        )
        if (
            self.prefill_backend_name == Backend.TC_PIECEWISE
            and self.max_context_size is not None
        ):
            # TODO(SYChen123): Plumb max_seq_len_override through TcPiecewise
            # metadata preparation before enabling the fixed context limit here.
            self._ignore_max_context_size("tc_piecewise prefill CUDA graph")

        # --- capture modes --------------------------------------------
        self.capture_forward_mode = ForwardMode.EXTEND
        is_breakable_eagle_draft = (
            self.prefill_backend_name == Backend.BREAKABLE
            and model_runner.spec_algorithm.is_eagle()
            and model_runner.is_draft_worker
        )
        # A multimodal target prepares the EAGLE3 draft inputs as a merged
        # embedding sequence, so capture that path instead of baking
        # embed_tokens(input_ids). EAGLE(MTP) drafts are excluded since
        # they handle embeds in their own forward and reject an explicit
        # input_embeds argument.
        self._use_draft_input_embeds = (
            is_breakable_eagle_draft and model_runner.spec_algorithm.is_eagle3()
        )
        self.capture_hidden_mode = prefill_capture_hidden_mode(
            spec_algorithm=model_runner.spec_algorithm,
            is_draft_worker=model_runner.is_draft_worker,
            is_breakable=self.prefill_backend_name == Backend.BREAKABLE,
            architectures=model_runner.model_config.hf_config.architectures,
            server_mode=self.return_hidden_states_mode,
        )

        self.mamba_track_enabled = self._is_mamba_track_enabled()

        deepstack_replay_width = _resolve_deepstack_replay_width(
            model=self.model_runner.model,
            hidden_size=self.model_runner.model_config.hidden_size,
            uses_eager_prefill_tail=self._uses_eager_prefill_tail(),
        )

        # --- buffers ---------------------------------------------------
        # `hidden_size` here sizes only the multimodal `input_embeds` buffer,
        # which `general_mm_embed_routine` copies the merged text+media
        # embeddings into. A model whose merge happens above the embedding width
        # (e.g. a residual-stream merge) writes a wider tensor than
        # `config.hidden_size`, so let it declare that width.
        input_embeds_hidden_size = self._input_embeds_hidden_size()
        input_embeds_dtype = self._input_embeds_dtype()
        need_input_embeds = (
            self.is_multimodal and self.model_runner.pp_group.is_first_rank
        ) or self._use_draft_input_embeds
        self.buffers: PrefillInputBuffers = PrefillInputBuffers.create(
            device=self.device,
            max_bs=self.max_bs,
            max_num_tokens=self.max_num_tokens,
            cache_loc_dtype=self._cache_loc_dtype(),
            is_multimodal=self.is_multimodal,
            hidden_size=input_embeds_hidden_size,
            dtype=self.model_runner.dtype,
            enable_mamba_track=self.mamba_track_enabled,
            deepstack_replay_width=deepstack_replay_width,
            enable_input_embeds=need_input_embeds,
            pp_size=self.pp_size,
            is_first_pp_rank=self.model_runner.pp_group.is_first_rank,
            hc_hidden_size=getattr(
                self.model_runner.model_config, "hc_hidden_size", None
            ),
            pp_proxy_topk_size=self.model_runner.get_pp_proxy_topk_size(),
            pp_proxy_residual_num_blocks=(
                self.model_runner.get_pp_proxy_residual_num_blocks()
            ),
            pp_proxy_dspark_hidden_size=(
                self.model_runner.get_pp_proxy_dspark_hidden_size()
            ),
            input_embeds_dtype=input_embeds_dtype,
            max_proxy_tokens=self._max_pp_proxy_tokens(),
            pp_proxy_include_hidden_states=self._pp_proxy_include_hidden_states(),
        )
        self.buffers.share_buffers()
        # Token-axis FB-shared slot registry adopting PrefillInputBuffers
        # storage; same physical tensors, stable data_ptr for capture vs replay.
        self.buffer_registry: CudaGraphBufferRegistry = build_prefill_registry(
            device=self.device,
            max_bs=self.max_bs,
            max_num_token=self.max_num_tokens,
            cache_loc_dtype=self._cache_loc_dtype(),
            is_multimodal=self.is_multimodal,
            hidden_size=input_embeds_hidden_size,
            embed_dtype=input_embeds_dtype,
            deepstack_replay_width=deepstack_replay_width,
            enable_mamba_track=self.mamba_track_enabled,
            # FullCG always pads to a capture bucket. Models that mask padded
            # hidden rows need the live boundary even without expert parallelism.
            enable_num_token_non_padded=(
                enable_num_token_non_padded()
                or self.prefill_backend_name == Backend.FULL
            ),
            require_gathered_buffer=require_gathered_buffer(),
            enable_prefill_cp=(is_dsa_enable_prefill_cp() or is_mla_cp_enabled()),
            attn_tp_sharded_fn=self.model_runner.attn_tp_sequence_sharded,
            register_input_embeds=need_input_embeds,
            source=self.buffers,
        )

        self.attention_layers = self.model_runner.attention_layers
        self.mha_companion_layers = self.model_runner.mha_companion_layers
        self.moe_layers = self.model_runner.moe_layers
        self.moe_fusions = self.model_runner.moe_fusions
        self.dsa_indexers = getattr(self.model_runner, "dsa_indexers", None)

        self.require_mlp_tp_gather = require_mlp_tp_gather()
        self.require_attn_tp_gather = require_attn_tp_gather()

        # --- backend ---------------------------------------------------
        # TcPiecewise resolves by running a compile pass that calls back into
        # capture_prepare / _run_forward, so these fields must exist first.
        self._prefill_static_buffers: Optional[Dict[str, torch.Tensor]] = None
        self.static_draft_hidden_states: Optional[torch.Tensor] = None
        self.layer_model = None
        self._capture_req_slots = 1
        # Same rationale: _run_compile_pass runs a dummy _run_forward before
        # resolve_prefill_backend returns, and that forward reads
        # self._is_full_backend. The compile-pass backend is never Full, so
        # default False; the assignment below sets the real value once the
        # backend type is known.
        self._is_full_backend = False
        # Same ordering requirement: capture_prepare reads this.
        self._capture_lora = False
        self.enable_cp_bcg_capture = False
        self.prefill_cp_bcg_input: Optional[PrefillCPBCGInput] = None
        # TcPiecewise does its compile pass during backend construction.
        # Wrap only that path with the prefill CUDA graph failure hint.
        try:
            self.backend = resolve_prefill_backend(self)
        except RuntimeError as e:
            if self.prefill_backend_name != Backend.TC_PIECEWISE:
                raise
            raise RuntimeError(
                f"Capture prefill CUDA graph failed: {e}\n"
                f"{prefill_failure_msg(self.prefill_backend_name)}"
            ) from e

        self._is_full_backend = _is_full_graph_backend(self.backend)
        if self._is_full_backend:
            if not isinstance(
                self.backend, FullCudaGraphBackend
            ) and _has_chunked_local_attn(model_runner):
                raise ValueError(
                    "Full prefill XPU graph does not support models with "
                    "attention_chunk_size or use_irope (chunked local attention / iRoPE)"
                )
            max_req = prefill_config.full_prefill_max_req
            assert max_req is not None, "full_prefill_max_req must be resolved"
            self._capture_req_slots = max_req
            if self.dllm_attention is not None:
                self.dllm_attention.init_prefill_graph_state(
                    max_req, self.capture_num_tokens
                )

        # BCG/Full record LoRA kernels, so the metadata they read must live in
        # static buffers refreshed in place per batch; unsupported LoRA
        # configs were already routed to the eager runner.
        self._capture_lora = self.enable_lora and (
            self._is_full_backend or self._is_breakable_backend
        )
        if self._capture_lora:
            model_runner.lora_manager.init_prefill_cuda_graph_batch_info(
                max_num_tokens=self.max_num_tokens,
                max_num_requests=(
                    self._capture_req_slots
                    if self._is_full_backend
                    else min(self.max_num_tokens, self.max_bs)
                ),
                decode_max_num_tokens=self._widest_decode_rows(),
            )
        self._full_cg_seq_lens_cpu = (
            torch.zeros((self._capture_req_slots,), dtype=torch.int64, device="cpu")
            if self._is_full_backend
            else None
        )
        # This flag controls whether the model dispatches through the distinct
        # chunked-prefix topology; backend capability is validated separately.
        self._capture_chunked_prefix = (
            self._is_full_backend
            and not get_schedule().disable_chunked_prefix_cache
            and self.dllm_attention is None
        )
        self._prefix_chunk_len = 0
        self._prefix_chunk_capacity = 0
        self._prefix_max_len = 0
        self._prefix_capture_variants: tuple[int, ...] = ()
        self._prefix_capture_batches: Dict[ShapeKey, ForwardBatch] = {}
        self._prefix_capture_buffers: Optional[_ChunkedPrefixCaptureBuffers] = None
        if self._capture_chunked_prefix:
            attn_backend = model_runner.attn_backend
            assert attn_backend.supports_full_cuda_graph_chunked_prefix, (
                f"{type(attn_backend).__name__} does not support chunked-prefix "
                "Full prefill CUDA graphs"
            )
            prefix_config = get_exec().graph.cuda_graph_config.prefill
            (
                self._prefix_chunk_len,
                self._prefix_chunk_capacity,
            ) = self._resolve_prefix_chunk_shape(model_runner, self._capture_req_slots)
            self._prefix_max_len = self._max_addressable_prefix_len(model_runner)
            max_real_chunks = _ceil_div(self._prefix_max_len, self._prefix_chunk_len)
            # Variants are geometric, so n // 2 is the next-smaller variant; keep
            # n only if the smaller variant does not already cover the max prefix.
            self._prefix_capture_variants = tuple(
                n for n in _CHUNKED_PREFIX_VARIANTS if n // 2 < max_real_chunks
            )
            self._prefix_capture_buffers = self._create_chunked_prefix_buffers()
            logger.info(
                "Full prefill CUDA graph cached-prefix chunks: "
                "%d aggregate tokens/chunk (%d/request x %d slots), "
                "variants=%s (%s)",
                self._prefix_chunk_capacity,
                self._prefix_chunk_len,
                self._capture_req_slots,
                self._prefix_capture_variants,
                (
                    "configured"
                    if prefix_config.full_prefill_prefix_chunk_tokens is not None
                    else "auto from chunked_prefill_size"
                ),
            )
        if self._is_full_backend or self._is_breakable_backend:
            with torch.device(self.device):
                self._prefill_static_buffers = {
                    name: torch.zeros((self.max_bs,), dtype=torch.int64)
                    for name in _PREFILL_STATIC_FIELDS
                }
        engram_hasher = model_runner.ngram_embedding_manager.engram_hasher
        if self._is_full_backend and engram_hasher is not None:
            # A full graph reads each request's engram history from these rows,
            # not from the per-batch tensor the scheduler stages.
            self._engram_sequence_start = torch.tensor(
                engram_hasher.history_row([]), dtype=torch.int32, device=self.device
            )
            self._engram_history = self._engram_sequence_start.repeat(self.max_bs, 1)

        server_args = model_runner.server_args
        self.enable_cp_bcg_capture = (
            self._is_breakable_backend and supports_prefill_cp_bcg(server_args)
        )
        if self.enable_cp_bcg_capture:
            self.capture_num_tokens = filter_prefill_cp_bcg_capture_num_tokens(
                self.capture_num_tokens, server_args
            )
            self.prefill_cp_bcg_input = PrefillCPBCGInput.create(self)
            if (
                self.max_context_size is not None
                and not self.prefill_cp_bcg_input.supports_max_context_size
            ):
                self._ignore_max_context_size("CP breakable prefill CUDA graph")
            logger.info(
                "Prefill CP breakable CUDA graph enabled: strategy=%s, cp_size=%d",
                get_parallel().cp_strategy,
                get_parallel().attn_cp_size,
            )

        if self.max_context_size is not None and not (
            model_runner.attn_backend.supports_prefill_cuda_graph_max_context_size
        ):
            raise ValueError(
                "--cuda-graph-prefill-max-context is only supported by attention "
                "backends that implement fixed-context prefill graph metadata; "
                f"got {type(model_runner.attn_backend).__name__}"
            )

        # Static hidden_states buffer giving the captured graph a stable
        # address; load_batch refreshes it from live spec_info at replay.
        # Draft consumes aux-concatenated hidden states from the target
        # (e.g. EAGLE3 stacks 3 target layers), so capture the pre-reduction
        # width when the draft model exposes it.
        if (
            self._is_breakable_backend
            and model_runner.is_draft_worker
            and model_runner.spec_algorithm.is_eagle()
        ):
            hidden_dim = get_draft_input_from_target_hidden_dim(model_runner)
            with torch.device(self.device):
                self.static_draft_hidden_states = torch.zeros(
                    (self.max_num_tokens, hidden_dim),
                    dtype=model_runner.dtype,
                )

        # Some attention backends (e.g. DSV4) opt into a captured-metadata
        # contract under BCG: capture-time builds a per-bucket metadata
        # object the backend then refreshes in place at replay. We honor
        # the contract only when the backend is Breakable; FullCG and
        # TC_PIECEWISE use the eager init_forward_metadata path.
        if self._is_breakable_backend:
            self.use_captured_attn_metadata = model_runner.attn_backend.use_captured_forward_metadata_for_breakable_cuda_graph
        else:
            self.use_captured_attn_metadata = False
        self._captured_attn_metadata_max_bs = (
            model_runner.attn_backend.prefill_cuda_graph_max_batch_size
            if self.use_captured_attn_metadata
            else None
        )
        self.attn_metadata_buffers: Optional[Dict[ShapeKey, object]] = (
            {} if self.use_captured_attn_metadata else None
        )

        # BCG and Full CG capture only the transformer body (layer_model.forward),
        # not the LM head + logits_processor — the eager tail keeps the captured
        # graph bs-invariant so req_slots is not bound by an (req_slots, vocab) buffer.
        if self._is_full_backend or self._is_breakable_backend:
            try:
                self.layer_model = _resolve_transformer_layer_model(
                    self.model_runner.model
                )
            except RuntimeError as exc:
                raise RuntimeError(
                    f"{type(self.backend).__name__} {exc} This backend is "
                    f"unsupported for this model architecture."
                ) from exc
            params = list(inspect.signature(self.layer_model.forward).parameters)
            self._input_embeds_arg_idx = next(
                (
                    params.index(name)
                    for name in ("input_embeds", "inputs_embeds")
                    if name in params
                ),
                None,
            )

        # DCP extend attention reads KV through a gather buffer in attn_dcp_metadata.
        self._dcp_extend_active = get_parallel().attn_dcp_size > 1 and hasattr(
            model_runner.model, "prepare_context_parallel_metadata_for_dcp"
        )
        if is_gfx95_supported() and is_kimi_k31(model_runner.model_config.hf_config):
            self._kimi_k31_rocm_bcg = True
            # Kimi-K3.1's DSA layers never read that gather buffer.
            self._dcp_extend_active = False

        # --- aiter chip info pre-warming (AMD) -------------------------
        maybe_pre_warm_aiter_chip_info()

        if self._is_full_backend:
            self.model_runner.attn_backend.init_prefill_cuda_graph_state(
                max_num_tokens=self.max_num_tokens,
                max_req_slots=self._capture_req_slots,
            )

        # --- capture --------------------------------------------------
        # Captured shapes whose graphs hold breaks that capture behind
        # TP-group barriers (note_rank_barrier_in_prefill_graph).
        self._rank_barrier_shapes: frozenset[int] = frozenset()
        # Replays need the unscattered scope only when eager extends scatter.
        self._input_scattered_configured = input_scattered_configured()
        if (
            mistral5_bcg
            and is_cuda()
            and not model_runner.is_draft_worker
            and hasattr(torch, "_foreach_copy_")
        ):
            # Large replay batches bypass the small-field copy path. Load the
            # CUDA foreach module before serving, even if warmup used one row.
            src, dst = torch.zeros((2, 8), dtype=torch.int64, device=self.device)
            torch._foreach_copy_([dst], [src])
        self.device_module.synchronize()
        get_parallel().tp_group.barrier()
        self.capture()

        self.raw_num_tokens = 0
        self.raw_bs = 0

    def _is_mamba_track_enabled(self) -> bool:
        return get_exec().mamba.enable_mamba_extra_buffer and (
            not get_memory().disable_radix_cache
        )

    def _cache_loc_dtype(self):
        return torch.int64 if not is_npu() else torch.int32

    def _input_embeds_hidden_size(self) -> int:
        """Width of the `input_embeds` the model writes inside the graph.

        Defaults to `config.hidden_size`; a model that merges multimodal
        embeddings at a wider width declares it via `input_embeds_hidden_size`.

        `getattr` with a default rather than an always-present field: the
        property exists only on the handful of model classes whose merge width
        differs, and adding it to every model in the registry to satisfy a
        `None` check is not worth it. Same shape as the `hc_hidden_size`
        opt-in already threaded through `base_runner` and
        `decode_cuda_graph_runner`.
        """
        return getattr(
            self.model_runner.model,
            "input_embeds_hidden_size",
            self.model_runner.model_config.hidden_size,
        )

    def _input_embeds_dtype(self) -> torch.dtype:
        """Use the model's declared embedding dtype, defaulting to its weight dtype."""
        return getattr(
            self.model_runner.model, "input_embeds_dtype", self.model_runner.dtype
        )

    def _next_token_logits_buffer(self, rows: int) -> Optional[torch.Tensor]:
        if not self.model_runner.pp_group.is_last_rank:
            return None
        graph_shared_output = self.model_runner.graph_shared_output
        # Fall back to eager logits when the shared buffer can't hold prefill rows.
        if graph_shared_output is None or rows > graph_shared_output.max_rows:
            return None
        return graph_shared_output.get_logits_buffer(
            self.model_runner.model_config.vocab_size, rows=rows
        )

    def _uses_eager_prefill_tail(self) -> bool:
        return self.prefill_backend_name in (Backend.BREAKABLE, Backend.FULL)

    def _prefill_logits_buffer_rows(self, forward_batch: ForwardBatch) -> int:
        if not forward_batch.return_logprob:
            return forward_batch.batch_size
        assert self._uses_eager_prefill_tail(), (
            "Prefill return_logprob requires an eager logits tail."
        )

        global_num_tokens = forward_batch.global_num_tokens_for_logprob_cpu
        if global_num_tokens is not None:
            return int(global_num_tokens[dp_slot_in(global_num_tokens)])

        return sum(
            max(int(seq_len) - int(start_len), 1)
            for start_len, seq_len in zip(
                forward_batch.extend_logprob_start_lens_cpu,
                forward_batch.extend_seq_lens_cpu,
            )
        )

    def _capture_num_token_non_padded(self, num_tokens: int) -> Optional[torch.Tensor]:
        if not self.buffer_registry.has_slot("num_token_non_padded"):
            return None

        buf = self.buffer_registry.get_slot("num_token_non_padded").buffer
        buf.fill_(num_tokens)
        # Localize the count when this bucket is attn-TP sharded (SP on).
        if self.model_runner.attn_tp_sequence_sharded(num_tokens):
            local = compute_local_num_token_non_padded(
                global_num_token_non_padded=buf,
                num_tokens_per_dp=num_tokens,
                sharded=True,
            )
            buf.copy_(local)
        return buf

    def _get_layer_model_positions(self, forward_batch: ForwardBatch) -> torch.Tensor:
        """Mirror outer multimodal wrappers when BCG captures layer_model directly."""
        if self.enable_cp_bcg_capture:
            cp_positions = self.prefill_cp_bcg_input.model_positions(forward_batch)
            if cp_positions is not None:
                return cp_positions
        if forward_batch.mrope_positions is None:
            return forward_batch.positions

        model = self.model_runner.model
        if getattr(model, "is_mrope_enabled", False):
            return forward_batch.mrope_positions

        language_model = getattr(model, "language_model", None)
        if getattr(language_model, "is_mrope_enabled", False):
            return forward_batch.mrope_positions

        return forward_batch.positions

    def _capture_pp_proxy_tensors(self, num_tokens: int) -> Optional[PPProxyTensors]:
        buffers = self.buffers.pp_proxy_tensors
        if buffers is None or self.model_runner.pp_group.is_first_rank:
            return None
        rows = self._pp_proxy_rows(num_tokens)
        return PPProxyTensors({name: buffer[:rows] for name, buffer in buffers.items()})

    def _pp_proxy_rows(self, num_tokens: int) -> int:
        """Rows of the stage-to-stage proxy for a global token bucket: CP
        pipeline stages exchange CP-local rows (see execute_prefill_cp_bcg)."""
        if getattr(self, "enable_cp_bcg_capture", False):
            local_tokens = self.prefill_cp_bcg_input.bucket_local_tokens.get(num_tokens)
            if local_tokens is not None:
                return local_tokens
        return num_tokens

    def _max_pp_proxy_tokens(self) -> int:
        """Largest per-rank incoming PP proxy row count across captured buckets."""
        if not self.capture_num_tokens:
            return self.max_num_tokens
        return max(self._pp_proxy_rows(n) for n in self.capture_num_tokens)

    def _pp_proxy_include_hidden_states(self) -> bool:
        """Whether incoming PP proxy buffers include the flat ``hidden_states`` slot."""
        return True

    def _zero_padded_tail(self) -> bool:
        # The padded attention tail is uninitialized graph-pool memory. Skipping
        # its zeroing is safe only when everything after attention is row-local:
        # MoE routing/collectives and per-tensor dynamic activation quantization
        # (amax over all rows) read padded rows, and other devices are unaudited.
        model_config = getattr(self.model_runner, "model_config", None)
        return (
            not is_cuda()
            or any(self.moe_layers or ())
            or self.quant_config is not None
            or getattr(model_config, "quantization", None) is not None
        )

    @contextmanager
    def _prefill_forward_context(
        self,
        forward_batch: ForwardBatch,
        *,
        num_tokens: Optional[int] = None,
        raw_num_tokens: Optional[int] = None,
    ):
        with (
            set_forward_batch(forward_batch),
            prefill_graph_scope(
                full_graph=self._is_full_backend,
                raw_num_tokens=raw_num_tokens,
                zero_padded_tail=self._zero_padded_tail(),
            ),
            forward_context(
                ForwardContext(attn_backend=self.model_runner.attn_backend),
                forward_batch=forward_batch,
            ),
            set_tc_piecewise_forward_context(
                forward_batch,
                self.attention_layers,
                self.quant_config,
                self.moe_layers,
                self.moe_fusions,
                dsa_indexers=self.dsa_indexers,
                mha_companion_layers=self.mha_companion_layers,
                num_tokens=num_tokens,
                raw_num_tokens=raw_num_tokens,
                full_graph=self._is_full_backend,
            ),
        ):
            yield

    @torch.no_grad()
    def _run_forward(self, forward_batch: ForwardBatch, num_tokens: int):
        """Run forward inside the prefill set_tc_piecewise_forward_context.

        BCG path: captures only the inner layer_model.forward (transformer
        stack), excluding the outer model.forward tail (logits_processor /
        pooler). The captured output is bs=1 hidden states; replay then runs
        the outer tail eagerly with live multi-req metadata.

        TC_PIECEWISE path: captures the outer model.forward; torch.compile
        FX-traces produce bs-invariant kernels.

        ``@torch.no_grad`` mirrors the decorator on the outer
        ``*ForCausalLM.forward``. For BCG, calling ``layer_model.forward``
        directly skips that decorator, so we apply it here — without it
        some MoE ``@torch.compile`` kernels (``torch.sum(out=...)``) fail
        dynamo with "out= doesn't support autograd", and mamba state ops
        can spuriously track gradients.
        """
        forward_batch.dp_local_start_pos = forward_batch.dp_local_num_tokens = None
        set_dp_buffer_len(
            forward_batch.global_dp_buffer_len,
            num_tokens,
            forward_batch.dp_padding_mode.is_max_len(),
            forward_batch.global_num_tokens_cpu,
        )
        set_is_extend_in_batch(False)

        with self._prefill_forward_context(forward_batch):
            if self._is_full_backend:
                # Record device metadata updates before attention reads them.
                self.model_runner.attn_backend.init_forward_metadata_in_graph(
                    forward_batch
                )
            pp_proxy_tensors = self._capture_pp_proxy_tensors(num_tokens)
            if self._uses_eager_prefill_tail():
                # BCG / Full: capture the transformer body only.
                positions = self._get_layer_model_positions(forward_batch)
                input_ids = forward_batch.input_ids
                if self.enable_cp_bcg_capture:
                    input_ids = self.prefill_cp_bcg_input.model_input_ids(forward_batch)
                kwargs = _build_layer_model_forward_kwargs(
                    self.layer_model, forward_batch, pp_proxy_tensors
                )
                # DeepStack replay slot: bound by name like the other optional
                # transformer inputs above, but sourced from the runner's
                # capture buffer rather than the forward batch.
                buffer_registry = getattr(self, "buffer_registry", None)
                if buffer_registry is not None and buffer_registry.has_slot(
                    "input_deepstack_embeds"
                ):
                    kwargs["input_deepstack_embeds"] = buffer_registry.get_slot(
                        "input_deepstack_embeds"
                    ).slice_for(1, num_tokens)
                if pp_proxy_tensors is not None:
                    input_ids = None
                    for embeds_name in ("input_embeds", "inputs_embeds"):
                        if embeds_name in kwargs:
                            kwargs[embeds_name] = None
                            break
                output = self.layer_model.forward(
                    input_ids,
                    positions,
                    forward_batch,
                    **kwargs,
                )
                return self._pack_qwen_bcg_hc_output(output)
            # tc_piecewise: compile/capture the outer model.forward path.
            pp_kwargs = self.model_runner._pp_kwargs(pp_proxy_tensors)
            return self.model_runner.model.forward(
                forward_batch.input_ids,
                forward_batch.positions,
                forward_batch,
                **pp_kwargs,
            )

    def _run_dummy_forward(self, num_tokens: int) -> None:
        """Build a dummy ForwardBatch at this shape, init attn metadata,
        run forward once. Used by TcPiecewiseCudaGraphBackend.prepare
        for both the JIT-activate forward (single shape, before
        torch.compile install) and the compile-loop pass (every shape,
        inside enable_torch_compile_warmup).
        """
        fb, attn_backend = self.capture_prepare(num_tokens)
        attn_backend.init_forward_metadata(fb)
        self._run_forward(fb, num_tokens)

    def run_dummy_multimodal_deepstack_forward(
        self, language_model: torch.nn.Module, num_tokens: int
    ) -> bool:
        """Warm the tensor-valued deepstack branch before serving requests.

        The regular PCG dummy is text-only. Qwen3-VL only provides
        ``input_deepstack_embeds`` after visual encoding, so leaving this
        branch cold makes the first image request synchronously recompile the
        language model. The model/signature checks keep this a no-op for
        non-deepstack architectures.
        """
        if (
            "input_deepstack_embeds"
            not in inspect.signature(language_model.forward).parameters
        ):
            return False

        num_deepstack = getattr(self.model_runner.model, "num_deepstack_embeddings", 0)
        if num_deepstack <= 0:
            return False

        hidden_size = (
            getattr(getattr(language_model, "config", None), "hidden_size", None)
            or self.model_runner.model_config.hidden_size
        )
        fb, attn_backend = self.capture_prepare(num_tokens)
        attn_backend.init_forward_metadata(fb)
        deepstack_embeds = torch.zeros(
            (num_tokens, hidden_size * num_deepstack),
            dtype=self.model_runner.dtype,
            device=self.device,
        )
        torch._dynamo.maybe_mark_dynamic(deepstack_embeds, 0)

        fb.dp_local_start_pos = fb.dp_local_num_tokens = None
        set_dp_buffer_len(
            fb.global_dp_buffer_len,
            num_tokens,
            fb.dp_padding_mode.is_max_len(),
            fb.global_num_tokens_cpu,
        )
        set_is_extend_in_batch(False)

        with (
            set_forward_batch(fb),
            prefill_graph_scope(
                full_graph=self._is_full_backend,
                zero_padded_tail=self._zero_padded_tail(),
            ),
            forward_context(
                ForwardContext(attn_backend=self.model_runner.attn_backend),
                forward_batch=fb,
            ),
            set_tc_piecewise_forward_context(
                fb,
                self.attention_layers,
                self.quant_config,
                self.moe_layers,
                self.moe_fusions,
                dsa_indexers=self.dsa_indexers,
            ),
        ):
            language_model.forward(
                fb.input_ids,
                self._get_layer_model_positions(fb),
                fb,
                input_embeds=fb.input_embeds,
                input_deepstack_embeds=deepstack_embeds,
            )
        return True

    def _has_inactive_dp_rank(self, forward_batch: ForwardBatch) -> bool:
        # DSV4 DP attention / DeepEP collectives need every DP rank to enter
        # the same replay path. Sparse-DP batches (one or more ranks with
        # zero local tokens) fall back to eager to avoid hanging ranks.
        # MegaMoE graphs without a captured DP gather tolerate per-rank buckets
        # and an eager idle rank, as their rank-barrier breaks skip capture on
        # a step some rank does not reach (_every_rank_reaches_rank_barrier).
        global_num_tokens = forward_batch.global_num_tokens_cpu
        if global_num_tokens is None:
            return False
        if prefill_graph_tolerates_sum_len():
            return False
        return len(global_num_tokens) > 1 and any(
            int(num_tokens) == 0 for num_tokens in global_num_tokens
        )

    @staticmethod
    def _max_addressable_prefix_len(model_runner) -> int:
        req_to_token_row_width = model_runner.req_to_token_pool.row_width
        # This runner's own resolved context (a draft runs at the target's
        # positions), not the launcher's flag, which may be unset.
        configured_context = model_runner.model_config.context_len
        return (
            min(req_to_token_row_width, configured_context)
            if configured_context is not None and configured_context > 0
            else req_to_token_row_width
        )

    @staticmethod
    def _validate_max_context_capacity(
        *, max_context_size: Optional[int], req_to_token_row_width: int
    ) -> None:
        if max_context_size is not None and max_context_size > req_to_token_row_width:
            raise ValueError(
                "--cuda-graph-prefill-max-context exceeds the request-to-token "
                f"pool capacity: requested size {max_context_size} > {req_to_token_row_width}"
            )

    def _ignore_max_context_size(self, execution_path: str) -> None:
        if self.max_context_size is None:
            return
        logger.warning(
            "Ignoring prefill CUDA graph max context size %d for %s; this path "
            "does not yet preserve the fixed metadata extent.",
            self.max_context_size,
            execution_path,
        )
        self.max_context_size = None

    @staticmethod
    def _batch_max_context_len(forward_batch: ForwardBatch) -> Optional[int]:
        seq_lens_cpu = forward_batch.seq_lens_cpu
        if seq_lens_cpu is not None:
            if torch.is_tensor(seq_lens_cpu):
                return int(seq_lens_cpu.max().item()) if seq_lens_cpu.numel() > 0 else 0
            return max((int(value) for value in seq_lens_cpu), default=0)
        seq_lens = forward_batch.seq_lens
        if seq_lens is None or seq_lens.numel() == 0:
            return None
        # Prefill normally has seq_lens_cpu. This fallback is for hand-built
        # batches and intentionally synchronizes rather than guessing a bucket.
        return int(seq_lens.max().item())

    @staticmethod
    def _resolve_prefix_chunk_shape(
        model_runner, capture_req_slots: int
    ) -> tuple[int, int]:
        """Resolve per-request length and aggregate capacity of one chunk."""
        prefix_config = get_exec().graph.cuda_graph_config.prefill
        requested_capacity = prefix_config.full_prefill_prefix_chunk_tokens
        if requested_capacity is None:
            requested_capacity = get_schedule().chunked_prefill_size
            if requested_capacity is None or requested_capacity <= 0:
                requested_capacity = prefix_config.max_bs
        if requested_capacity is None or requested_capacity <= 0:
            raise ValueError("full_prefill_prefix_chunk_tokens must be positive")
        max_addressable_prefix_tokens = (
            PrefillCudaGraphRunner._max_addressable_prefix_len(model_runner)
            * capture_req_slots
        )
        requested_capacity = min(requested_capacity, max_addressable_prefix_tokens)
        # Divide before allocating so increasing the number of request slots
        # does not multiply the aggregate workspace represented by one chunk.
        prefix_chunk_len = max(requested_capacity // capture_req_slots, 1)
        return prefix_chunk_len, prefix_chunk_len * capture_req_slots

    def _select_prefix_capture_chunks(self, max_prefix_len: int) -> Optional[int]:
        """Smallest captured variant covering max_prefix_len, or None."""
        real_n = _ceil_div(max_prefix_len, self._prefix_chunk_len)
        return next((n for n in self._prefix_capture_variants if n >= real_n), None)

    def _has_uncapturable_chunked_prefix(
        self, prefix_lens: Sequence[int] | None
    ) -> bool:
        if not self._capture_chunked_prefix or prefix_lens is None:
            return False
        max_prefix_len = max(prefix_lens, default=0)
        return (
            max_prefix_len > 0
            and self._select_prefix_capture_chunks(max_prefix_len) is None
        )

    def _shape_key(self, num_tokens: int, forward_batch: ForwardBatch) -> ShapeKey:
        variant = None
        if self._capture_chunked_prefix:
            prefix_lens = forward_batch.extend_prefix_lens_cpu
            local_max_prefix_len = (
                max(prefix_lens, default=0) if prefix_lens is not None else 0
            )
            max_prefix_len = max(
                local_max_prefix_len,
                forward_batch.dp_prefill_cuda_graph_max_prefix_len,
            )
            if max_prefix_len > 0:
                captured_n = self._select_prefix_capture_chunks(max_prefix_len)
                assert captured_n is not None, (
                    "prefix batch has no captured FullCG variant"
                )
                variant = _chunked_prefix_variant(captured_n)
        return ShapeKey(size=num_tokens, variant_label=variant)

    def _create_chunked_prefix_buffers(self) -> _ChunkedPrefixCaptureBuffers:
        """Allocate the stable chunk-metadata tensors shared by all variants."""
        max_chunks = max(self._prefix_capture_variants)
        bs = self._capture_req_slots
        starts_cpu = (
            (torch.arange(max_chunks, dtype=torch.int32) * self._prefix_chunk_len)
            .unsqueeze(1)
            .repeat(1, bs)
        )
        return _ChunkedPrefixCaptureBuffers(
            starts=starts_cpu.to(self.device, copy=True),
            seq_lens=torch.zeros(
                (max_chunks, bs), dtype=torch.int32, device=self.device
            ),
            cu_seq_lens=torch.zeros(
                (max_chunks, bs + 1), dtype=torch.int32, device=self.device
            ),
            starts_cpu=starts_cpu,
            seq_lens_cpu=torch.zeros((max_chunks, bs), dtype=torch.int32),
            kv_indices=torch.zeros(
                (max_chunks, self._prefix_chunk_capacity),
                dtype=torch.int32,
                device=self.device,
            ),
        )

    def _prepare_chunked_prefix_capture(
        self,
        forward_batch: ForwardBatch,
        shape_key: ShapeKey,
        captured_n: int,
    ) -> None:
        """Attach fixed-capacity, runner-owned prefix buffers for capture."""
        assert self._prefill_static_buffers is not None
        buffers = self._prefix_capture_buffers
        assert buffers is not None
        bs = self._capture_req_slots
        prefix_len = min(self._prefix_chunk_len * captured_n, self._prefix_max_len)
        prefix_lens_cpu = [prefix_len] * bs
        self._prefill_static_buffers["extend_prefix_lens"][:bs].fill_(prefix_len)

        self._populate_chunked_prefix_buffers(
            captured_n=captured_n, prefix_lens_cpu=prefix_lens_cpu
        )

        forward_batch.extend_prefix_lens_cpu = prefix_lens_cpu
        forward_batch.prefix_chunk_len = self._prefix_chunk_len
        forward_batch.num_prefix_chunks = captured_n
        forward_batch.prefix_chunk_idx = -1
        forward_batch.prefix_chunk_starts = buffers.starts
        forward_batch.prefix_chunk_starts_cpu = buffers.starts_cpu
        forward_batch.prefix_chunk_seq_lens = buffers.seq_lens
        forward_batch.prefix_chunk_seq_lens_cpu = buffers.seq_lens_cpu
        forward_batch.prefix_chunk_cu_seq_lens = buffers.cu_seq_lens
        forward_batch.prefix_chunk_max_seq_lens = [self._prefix_chunk_len] * captured_n
        # Replay may pad request slots with zero-length prefixes. Capture the
        # conservative branch needed by backends that fix up zero-KV rows.
        forward_batch.prefix_chunk_has_zero_kv = [True] * captured_n
        forward_batch.prefix_chunk_num_tokens = [
            self._prefix_chunk_capacity
        ] * captured_n
        forward_batch.prefix_chunk_kv_indices = list(
            buffers.kv_indices[:captured_n].unbind(0)
        )
        self._prefix_capture_batches[shape_key] = forward_batch
        self.model_runner.attn_backend.prepare_full_cuda_graph_chunked_prefix(
            forward_batch, in_capture=True
        )

    def _populate_chunked_prefix_buffers(
        self,
        *,
        captured_n: int,
        prefix_lens_cpu: list[int],
    ) -> None:
        """Refresh shared metadata/KV indices and zero rounded-up chunks."""
        assert self._prefill_static_buffers is not None
        buffers = self._prefix_capture_buffers
        assert buffers is not None
        bs = self._capture_req_slots
        assert len(prefix_lens_cpu) == bs
        real_n = _ceil_div(max(prefix_lens_cpu), self._prefix_chunk_len)
        assert real_n <= captured_n

        # Chunk starts are constant; only the lengths change. Compute once on
        # CPU and copy into the stable CPU/GPU buffers the graph reads.
        prefix_lens = torch.tensor(prefix_lens_cpu, dtype=torch.int32)
        seq_lens = (prefix_lens - buffers.starts_cpu[:captured_n]).clamp(
            min=0, max=self._prefix_chunk_len
        )
        cu_seq_lens = torch.zeros((captured_n, bs + 1), dtype=torch.int32)
        cu_seq_lens[:, 1:] = seq_lens.cumsum(dim=1)
        buffers.seq_lens_cpu[:captured_n].copy_(seq_lens)
        buffers.seq_lens[:captured_n].copy_(seq_lens)
        buffers.cu_seq_lens[:captured_n].copy_(cu_seq_lens)

        req_to_token = self.model_runner.req_to_token_pool.req_to_token
        # The kernel reads all request slots, so use the slot-padded static
        # buffer (arange at capture, live indices + zeroed tail at replay).
        req_pool_indices = self._prefill_static_buffers["req_pool_indices"][:bs]
        buffers.kv_indices[:captured_n].zero_()
        for chunk_idx in range(real_n):
            create_chunked_prefix_cache_kv_indices[(bs,)](
                req_to_token,
                req_pool_indices,
                buffers.starts[chunk_idx],
                buffers.seq_lens[chunk_idx],
                buffers.cu_seq_lens[chunk_idx],
                buffers.kv_indices[chunk_idx],
                req_to_token.shape[1],
            )

    def _prepare_chunked_prefix_replay(
        self, shape_key: ShapeKey, forward_batch: ForwardBatch
    ) -> None:
        """Refresh stable buffers for the selected rounded-up chunk variant."""
        capture_batch = self._prefix_capture_batches[shape_key]
        raw_bs = forward_batch.batch_size
        prefix_lens_cpu = [
            int(length) for length in forward_batch.extend_prefix_lens_cpu[:raw_bs]
        ] + [0] * (self._capture_req_slots - raw_bs)

        self._populate_chunked_prefix_buffers(
            captured_n=capture_batch.num_prefix_chunks,
            prefix_lens_cpu=prefix_lens_cpu,
        )
        # Kept in sync for backend diagnostics; replay kernels read the stable
        # GPU/CPU chunk tensors above, not this Python list.
        capture_batch.extend_prefix_lens_cpu = prefix_lens_cpu
        self.model_runner.attn_backend.prepare_full_cuda_graph_chunked_prefix(
            capture_batch, in_capture=False
        )

    def _plan_dcp_metadata(self, forward_batch: ForwardBatch):
        """Plan DCP extend metadata as the eager runner does; the planner needs a
        forward context, which capture has not entered yet."""
        model_runner = self.model_runner
        with forward_context(ForwardContext(attn_backend=model_runner.attn_backend)):
            return model_runner.model.prepare_context_parallel_metadata_for_dcp(
                forward_batch.seq_lens,
                forward_batch.extend_prefix_lens,
                forward_batch.extend_prefix_lens_cpu,
                forward_batch.extend_seq_lens,
                forward_batch.req_pool_indices,
                get_req_to_token_pool().req_to_token,
                forward_batch.seq_lens_sum,
                get_token_to_kv_pool().get_kv_buffer_shape()[0],
                model_runner.kv_cache_dtype,
                model_runner.device,
                create_chunked_prefix_cache_kv_indices,
            )

    def _init_forward_metadata_for_capture(
        self, forward_batch: ForwardBatch, shape_key: ShapeKey
    ) -> None:
        """Capture-time metadata init for the BCG-with-captured-metadata
        contract. For opt-in backends (DSV4), call the BCG-specific entry
        and stash the returned per-bucket metadata object; otherwise fall
        back to the generic eager init that BCG/TC_PIECEWISE use today."""
        if self._dcp_extend_active:
            forward_batch.attn_dcp_metadata = self._plan_dcp_metadata(forward_batch)
        attn_backend = self.model_runner.attn_backend
        with forward_context(
            ForwardContext(attn_backend=attn_backend), forward_batch=forward_batch
        ):
            if not self.use_captured_attn_metadata:
                attn_backend.init_forward_metadata(forward_batch)
                return
            metadata = (
                attn_backend.init_forward_metadata_for_breakable_cuda_graph_capture(
                    forward_batch
                )
            )
            assert self.attn_metadata_buffers is not None
            self.attn_metadata_buffers[shape_key] = metadata
            body = external_prefill_body(self.model_runner.model)
            if body is not None and metadata is not None:
                body.refill_prefill_graph(metadata, forward_batch)

    def _prepare_forward_metadata_for_replay(
        self,
        forward_batch: ForwardBatch,
        static_forward_batch: ForwardBatch,
        shape_key: ShapeKey,
    ) -> SharedReadEnds:
        """Replay-time metadata refresh for the BCG-with-captured-metadata
        contract. For opt-in backends, refresh the stashed per-bucket
        metadata in place against the current batch; otherwise fall back
        to the generic eager init. Full CG instead refreshes the
        capture-stable wrapper state planned at capture time with the
        real seq_lens / prefix_lens; the captured kernels read the
        updated state at replay."""
        if self._dcp_extend_active:
            # The gather and the attention are breaks reading the live batch, so
            # its plan (live-sized buffer, prefix included) serves any prefix.
            metadata = self._plan_dcp_metadata(forward_batch)
            forward_batch.attn_dcp_metadata = metadata
            static_forward_batch.attn_dcp_metadata = metadata
        attn_backend = self.model_runner.attn_backend
        build_snapshot = False
        if self._is_full_backend:
            # Slot-padded shallow view: plan() must see exactly req_slots
            # entries (real values in [:bs], sentinels in [bs:req_slots]
            # already populated by replay_prepare).
            r = self._capture_req_slots
            bs = forward_batch.batch_size
            s = self._prefill_static_buffers
            self._full_cg_seq_lens_cpu.zero_()
            self._full_cg_seq_lens_cpu[:bs].copy_(forward_batch.seq_lens_cpu)
            padded_view = copy.copy(forward_batch)
            padded_view.batch_size = r
            padded_view.seq_lens = s["seq_lens"][:r]
            padded_view.seq_lens_cpu = self._full_cg_seq_lens_cpu
            padded_view.req_pool_indices = s["req_pool_indices"][:r]
            if getattr(forward_batch, "req_pool_indices_cpu", None) is not None:
                padded_view.req_pool_indices_cpu = padded_view._pad_tensor_to_size(
                    forward_batch.req_pool_indices_cpu, r
                )
            padded_view.extend_seq_lens = s["extend_seq_lens"][:r]
            padded_view.extend_prefix_lens = s["extend_prefix_lens"][:r]
            padded_view.max_seq_len_override = static_forward_batch.max_seq_len_override
            padded_view.input_ids = static_forward_batch.input_ids
            attn_backend.init_forward_metadata_out_graph(padded_view)
        elif not self.use_captured_attn_metadata:
            # An idle DP rank retains the padded graph shape for collective
            # participation, but has no real sparse queries or KV writes.
            if not (
                attn_backend.skips_prefill_metadata_on_idle_dp_rank
                and getattr(forward_batch, "global_num_token_non_padded_cpu", None) == 0
            ):
                attn_backend.init_forward_metadata(forward_batch)
                build_snapshot = True
        else:
            assert self.attn_metadata_buffers is not None
            metadata = self.attn_metadata_buffers[shape_key]
            attn_backend.prepare_forward_metadata_for_breakable_cuda_graph_replay(
                metadata,
                forward_batch,
                static_forward_batch=static_forward_batch,
            )
            body = external_prefill_body(self.model_runner.model)
            if body is not None and metadata is not None:
                body.refill_prefill_graph(metadata, forward_batch)

        return attn_backend.resolve_prefill_shared_read_ends(
            forward_batch, build_snapshot=build_snapshot
        )

    def can_replay_locally(
        self,
        *,
        batch_size: int,
        num_tokens: Optional[int],
        input_embeds,
        replace_embeds,
        prefix_lens,
        is_target_verify: bool,
        capture_hidden_mode,
        return_logprob: bool,
        lora_ineligible: bool = False,
        is_mixed: bool = False,
        batch_max_context_len: Optional[int] = None,
        contains_mm_inputs: bool = False,
        has_bidir_blocks: bool = False,
    ) -> bool:
        """Rank-local replay eligibility: the single source of truth for
        ``can_run_graph`` (ForwardBatch, forward time) and the dp mlp-sync
        vote (ScheduleBatch, schedule time) — all dp ranks must reach the
        same replay-vs-eager decision or their collectives mismatch. Pass
        ``capture_hidden_mode=None`` when unknown at the call site (it is
        rank-uniform; forward-time-only checking cannot split the group).
        """
        if getattr(
            self, "enable_cp_bcg_capture", False
        ) and not self.prefill_cp_bcg_input.allows_replay(
            batch_size, num_tokens, prefix_lens, contains_mm_inputs
        ):
            return False
        if contains_mm_inputs and self._text_only_bcg:
            return False
        # Full replay bypasses forward_extend's Python image-mask guard.
        # Keep FA4 multimodal prefill eager until its full-graph path is
        # supported; both forward dispatch and the DP vote use this policy.
        if self._is_full_backend and self._fa4_prefill and contains_mm_inputs:
            return False
        if self._is_full_backend and batch_size > self._capture_req_slots:
            return False
        if (
            self._captured_attn_metadata_max_bs is not None
            and batch_size > self._captured_attn_metadata_max_bs
        ):
            return False
        # LoRA replays need prepare_lora_batch's static metadata. lora_manager
        # keeps LoRA prefill eager on every rank under dp attention, so the
        # schedule-time vote derives this from enable_lora alone.
        if lora_ineligible:
            return False
        if is_mixed and getattr(self, "prefer_eager_mixed_prefill", False):
            return False
        if input_embeds is not None:
            return False
        if replace_embeds is not None:
            return False
        if has_bidir_blocks:
            return False
        # Per runner, not per graph: this reads the rank's own prefix, and
        # under a captured DP gather every rank replays the peers' max bucket,
        # which this rank's vote cannot see.
        if (
            self._captured_mha_companion
            and prefix_lens is not None
            and any(prefix_lens)
        ):
            return False
        # FullCG's chunked-prefix topology covers a bounded prefix. Its capture
        # flag is FullCG-only, so this is inert for the BreakableCG vote path.
        if self._has_uncapturable_chunked_prefix(prefix_lens):
            return False
        # tc_piecewise captures with ForwardMode.EXTEND and spec_info=None.
        if is_target_verify:
            return False
        if (
            capture_hidden_mode is not None
            and self.capture_hidden_mode < capture_hidden_mode
        ):
            return False
        if return_logprob and not self._uses_eager_prefill_tail():
            return False
        # Vote on both bounds so DP ranks agree on graph versus eager.
        for context_limit in (self.max_context_size, self.max_seq_len):
            if context_limit is not None and (
                batch_max_context_len is None or batch_max_context_len > context_limit
            ):
                return False
        if num_tokens is None:
            return True
        if num_tokens > self.max_num_tokens:
            return False
        padded_num_tokens = self._pad_to_bucket(num_tokens, self.capture_num_tokens)
        route_matches = self._backend_prefill_graph_replay_matches_eager
        if route_matches is not None and not route_matches(
            batch_size, num_tokens, padded_num_tokens
        ):
            return False
        if padded_num_tokens != num_tokens and not self._gdn_padding_matches_eager(
            num_tokens, padded_num_tokens
        ):
            return False
        is_below_minimum_capture = 0 < num_tokens < self.capture_num_tokens[0]
        if (
            not is_below_minimum_capture
            and padded_num_tokens > num_tokens * _MAX_PREFILL_CUDA_GRAPH_PADDING_FACTOR
        ):
            return False
        return True

    def _gdn_padding_matches_eager(self, num_tokens: int, bucket_tokens: int) -> bool:
        if self._requires_exact_prefill_bucket:
            return False
        for layout in self._gdn_norm_layouts:
            if layout.row_tile(num_tokens) != layout.row_tile(bucket_tokens):
                return False
        return True

    def _can_replay_gdn_dp_padding(
        self, logical_counts: Sequence[int], bucket_tokens: int
    ) -> bool:
        if self._requires_exact_prefill_bucket or self._gdn_norm_layouts:
            for count in logical_counts:
                if not count or count == bucket_tokens:
                    continue
                if not self._gdn_padding_matches_eager(count, bucket_tokens):
                    return False
        return True

    def can_replay_dp_tokens(self, global_num_tokens: Sequence[int]) -> bool:
        """Check gathered DP rank counts against their shared GDN replay bucket."""
        max_tokens = max(global_num_tokens, default=0)
        if not 0 < max_tokens <= self.max_num_tokens:
            return False
        if not (self._requires_exact_prefill_bucket or self._gdn_norm_layouts):
            return True
        bucket = self._pad_to_bucket(max_tokens, self.capture_num_tokens)
        return self._can_replay_gdn_dp_padding(global_num_tokens, bucket)

    def can_replay_dp_padding(self, logical_counts, bucket_tokens) -> bool:
        if not self._can_replay_gdn_dp_padding(logical_counts, bucket_tokens):
            return False
        route_matches = self._backend_prefill_graph_replay_matches_eager
        # Request-count checks already passed the local votes. Recheck every
        # rank's reduction route against the shared bucket before DP padding.
        return route_matches is None or all(
            route_matches(None, count, bucket_tokens) for count in logical_counts
        )

    def served_replay_batch(self, num_tokens: int, *, replay_graph: bool):
        """The capture batch at ``num_tokens`` as a served text extend batch.

        A served batch carries token ids only (the capture batch points
        input_embeds at the runner's static slot, which marks it as not
        replayable). Under MLP sync it also carries the scheduler's DP verdict:
        ``replay_graph`` is the min-reduced prefill graph vote, so False gives
        the step every rank runs eagerly when one rank cannot replay."""
        forward_batch, _ = self.capture_prepare(num_tokens)
        forward_batch.input_embeds = None
        # A served extend batch carries each request's final-chunk flag; the
        # capture batch has none. Every request ends its prefill here, the
        # largest served form of the shape.
        forward_batch.extend_is_final_cpu = [True] * forward_batch.batch_size
        if forward_batch.global_num_tokens_cpu is not None:
            num_ranks = len(forward_batch.global_num_tokens_cpu)
            forward_batch.original_global_num_tokens_cpu = list(
                forward_batch.global_num_tokens_cpu
            )
            # Without logprobs a request contributes its last token only.
            forward_batch.global_num_tokens_for_logprob_cpu = [
                forward_batch.batch_size
            ] * num_ranks
            forward_batch.global_num_tokens_for_logprob_gpu = torch.tensor(
                forward_batch.global_num_tokens_for_logprob_cpu,
                dtype=torch.int32,
                device=self.device,
            )
            forward_batch.is_extend_in_batch = True
            forward_batch.global_forward_mode = ForwardMode.EXTEND
            forward_batch.can_run_dp_prefill_cuda_graph = replay_graph
        return forward_batch

    def can_run_graph(self, forward_batch: ForwardBatch) -> bool:
        # DP check: group verdict from the schedule-time all-gather
        # (min-reduced votes; also requires every rank to hold tokens).
        if (
            forward_batch.global_num_tokens_cpu is not None
            and not forward_batch.can_run_dp_prefill_cuda_graph
        ):
            return False

        # Every dp rank must hold tokens this forward (reads the synced
        # table post dp-padding; idle ranks vote permissively upstream).
        if self._has_inactive_dp_rank(forward_batch):
            return False

        raw_dp_tokens = (
            getattr(forward_batch, "original_global_num_tokens_cpu", None)
            or forward_batch.global_num_tokens_cpu
        )
        if (
            (self._requires_exact_prefill_bucket or self._gdn_norm_layouts)
            and not getattr(forward_batch, "_dp_prefill_padding_checked", False)
            and raw_dp_tokens is not None
            and len(raw_dp_tokens) > 1
            and not prefill_graph_tolerates_sum_len()
            and not self.can_replay_dp_tokens(raw_dp_tokens)
        ):
            return False

        # A batch can be too small to activate CP. Its unsharded inputs must
        # not replay a model body captured with CP-local rows.
        if getattr(self, "enable_cp_bcg_capture", False) and not is_cp_active(
            forward_batch
        ):
            return False

        # Non-DP local check (sole decision for tp-only).
        batch_max_context_len = (
            self._batch_max_context_len(forward_batch)
            if self.max_context_size is not None or self.max_seq_len is not None
            else None
        )
        if not self.can_replay_locally(
            batch_size=forward_batch.batch_size,
            num_tokens=len(forward_batch.input_ids),
            input_embeds=forward_batch.input_embeds,
            replace_embeds=forward_batch.replace_embeds,
            prefix_lens=forward_batch.extend_prefix_lens_cpu,
            is_target_verify=forward_batch.forward_mode.is_target_verify(),
            capture_hidden_mode=forward_batch.capture_hidden_mode,
            return_logprob=forward_batch.return_logprob,
            contains_mm_inputs=forward_batch.contains_mm_inputs(),
            lora_ineligible=self.enable_lora
            and not (
                self._capture_lora
                and self.model_runner.lora_manager.can_use_prefill_cuda_graph(
                    forward_batch
                )
            ),
            is_mixed=any(
                getattr(forward_batch, field, None) == ForwardMode.MIXED
                for field in (
                    "forward_mode",
                    "global_forward_mode",
                    "_original_forward_mode",
                )
            ),
            batch_max_context_len=batch_max_context_len,
            has_bidir_blocks=forward_batch.bidir_blocks is not None,
        ):
            return False
        if getattr(self, "enable_cp_bcg_capture", False):
            if not is_cp_active(forward_batch):
                return False
            # CP BCG embeds tokens before replay. Image spans need the vision
            # encoder and ID normalization performed by the eager CP runner.
            if (
                getattr(self.model_runner.model, "vision", None) is not None
                and forward_batch.mm_inputs is not None
                and any(item is not None for item in forward_batch.mm_inputs)
            ):
                return False
            assert self.prefill_cp_bcg_input is not None
            if (
                self.prefill_cp_bcg_input.select_replay_bucket_for_batch(
                    num_tokens=len(forward_batch.input_ids),
                    extend_seq_lens=forward_batch.extend_seq_lens_cpu,
                    capture_num_tokens=self.capture_num_tokens,
                    max_padding_factor=_MAX_PREFILL_CUDA_GRAPH_PADDING_FACTOR,
                )
                is None
            ):
                return False
        backend_can_run = self._backend_can_run_prefill_cuda_graph
        if backend_can_run is not None and not backend_can_run(forward_batch):
            return False
        # Multi-req replay is supported by body-capture backends via the
        # layer_model.forward monkey-patch in replay(): the captured graph runs
        # the transformer stack, then the outer model.forward runs
        # logits_processor eagerly on top with live request metadata.
        return True

    def _build_capture_spec_info(self, num_tokens: int):
        if self.static_draft_hidden_states is None:
            return None
        from sglang.srt.speculative.eagle_info import EagleDraftInput

        return EagleDraftInput(
            hidden_states=self.static_draft_hidden_states[:num_tokens],
        )

    def capture_prepare(self, num_tokens: int) -> tuple[ForwardBatch, AttentionBackend]:
        """Build a dummy prefill ForwardBatch for capture/warmup at this shape.

        Default tensor inputs are fresh literals; under a Breakable
        backend, we swap in slices of our static buffers so captured
        segments read from stable addresses.

        Returns ``(forward_batch, attn_backend)`` to mirror decode's
        capture_prepare signature.
        """
        model_context_length = self.model_runner.model_config.context_len
        context_length = min(
            self.max_context_size or model_context_length, model_context_length
        )
        if self.dllm_attention is not None and self._is_full_backend:
            query_limit = self.dllm_attention.get_prefill_cuda_graph_max_query_len(
                num_tokens, self._capture_req_slots
            )
            if query_limit is not None:
                context_length = min(context_length, query_limit)
        # A prefill bucket is an aggregate token count. Capture it as the
        # fewest synthetic requests, with every request containing no more
        # than context_length tokens.
        capture_seq_lens = [
            min(context_length, num_tokens - start)
            for start in range(0, num_tokens, context_length)
        ]
        if self.prefill_backend_name == Backend.FULL:
            # Full captures a fixed request-axis shape; unused slots are
            # zero-length sentinels after the context-bounded real requests.
            capture_seq_lens += [0] * (self._capture_req_slots - len(capture_seq_lens))
        bs = len(capture_seq_lens)
        assert bs <= self.max_bs, (
            f"Capture batch needs {bs} request slots for {num_tokens} tokens, "
            f"but the request pool has only {self.max_bs}."
        )
        capture_start_locs = [0]
        for seq_len in capture_seq_lens[:-1]:
            capture_start_locs.append(capture_start_locs[-1] + seq_len)
        if self._kimi_k31_rocm_bcg:
            from sglang.srt.layers.attention.dsa.dsa_dcp_sharded_hip import (
                fill_capture_slots_by_dcp_owner,
            )

            fill_capture_slots_by_dcp_owner(self.model_runner, capture_seq_lens)

        with torch.device(self.device):
            shape_inputs = {
                "req_pool_indices": torch.arange(bs, device=self.device),
                "seq_lens": torch.tensor(capture_seq_lens, device=self.device),
                "orig_seq_lens": torch.tensor(capture_seq_lens, device=self.device),
                "extend_seq_lens": torch.tensor(capture_seq_lens, device=self.device),
                "extend_prefix_lens": torch.zeros((bs,), dtype=torch.int64),
                "extend_start_loc": torch.tensor(
                    capture_start_locs, device=self.device
                ),
            }
        if self._prefill_static_buffers is not None:
            s = self._prefill_static_buffers
            s["seq_lens"][:bs].copy_(shape_inputs["seq_lens"])
            s["extend_seq_lens"][:bs].copy_(shape_inputs["extend_seq_lens"])
            s["extend_prefix_lens"][:bs].zero_()
            s["extend_start_loc"][:bs].copy_(shape_inputs["extend_start_loc"])
            s["req_pool_indices"][:bs].copy_(
                torch.arange(bs, device=s["req_pool_indices"].device)
            )
            s["orig_seq_lens"][:bs].copy_(shape_inputs["orig_seq_lens"])
            for name in _PREFILL_STATIC_FIELDS:
                shape_inputs[name] = s[name][:bs]

        registry = self.buffer_registry

        def _slot(name):
            return registry.get_slot(name).slice_for(bs, num_tokens)

        if self.require_mlp_tp_gather:
            global_num_tokens_cpu = [num_tokens] * self.num_dp_ranks
        elif self.require_attn_tp_gather:
            global_num_tokens_cpu = [num_tokens]
        else:
            global_num_tokens_cpu = None

        if global_num_tokens_cpu is not None:
            global_dp_buffer_len = sum(global_num_tokens_cpu)
            num_tokens_tensor = torch.tensor(
                global_num_tokens_cpu, dtype=torch.int32, device=self.device
            )
            global_num_tokens_gpu = num_tokens_tensor
            global_num_tokens_for_logprob_gpu = num_tokens_tensor
        else:
            global_dp_buffer_len = None
            global_num_tokens_gpu = None
            global_num_tokens_for_logprob_gpu = None

        with torch.device(self.device):
            forward_batch = ForwardBatch(
                forward_mode=ForwardMode.EXTEND,
                batch_size=bs,
                input_ids=_slot("input_ids"),
                input_embeds=(
                    _slot("input_embeds") if registry.has_slot("input_embeds") else None
                ),
                req_pool_indices=shape_inputs["req_pool_indices"],
                seq_lens=shape_inputs["seq_lens"],
                next_token_logits_buffer=self._next_token_logits_buffer(bs),
                orig_seq_lens=shape_inputs["orig_seq_lens"],
                seq_lens_cpu=torch.tensor(capture_seq_lens, device="cpu"),
                out_cache_loc=_slot("out_cache_loc"),
                seq_lens_sum=num_tokens,
                mamba_track_indices=(
                    _slot("mamba_track_indices")
                    if registry.has_slot("mamba_track_indices")
                    else None
                ),
                mamba_track_mask=(
                    _slot("mamba_track_mask")
                    if registry.has_slot("mamba_track_mask")
                    else None
                ),
                mamba_track_seqlens=(
                    _slot("mamba_track_seqlens")
                    if registry.has_slot("mamba_track_seqlens")
                    else None
                ),
                encoder_lens=None,
                return_logprob=False,
                extend_num_tokens=num_tokens,
                extend_seq_lens=shape_inputs["extend_seq_lens"],
                extend_prefix_lens=shape_inputs["extend_prefix_lens"],
                extend_start_loc=shape_inputs["extend_start_loc"],
                extend_prefix_lens_cpu=[0] * bs,
                extend_seq_lens_cpu=list(capture_seq_lens),
                extend_logprob_start_lens_cpu=list(capture_seq_lens),
                positions=_slot("positions"),
                global_num_tokens_gpu=global_num_tokens_gpu,
                global_num_tokens_for_logprob_gpu=global_num_tokens_for_logprob_gpu,
                global_num_tokens_cpu=global_num_tokens_cpu,
                dp_padding_mode=DpPaddingMode.get_default_mode_in_cuda_graph(),
                global_dp_buffer_len=global_dp_buffer_len,
                mrope_positions=(
                    _slot("mrope_positions")
                    if registry.has_slot("mrope_positions")
                    else None
                ),
                spec_algorithm=None,
                spec_info=self._build_capture_spec_info(num_tokens),
                # Use self.capture_hidden_mode so dflash spec (which needs
                # FULL aux hidden states) captures with the right mode.
                # Ported from main #27468.
                capture_hidden_mode=self.capture_hidden_mode,
                num_token_non_padded=self._capture_num_token_non_padded(num_tokens),
                global_num_token_non_padded_cpu=num_tokens,
                attn_tp_sequence_sharded=self.model_runner.attn_tp_sequence_sharded(
                    num_tokens
                ),
                global_forward_mode=ForwardMode.EXTEND,
                # All-None ids are safe: kernels no-op at rank 0 and replay
                # refreshes the static batch info with live values.
                lora_ids=([None] * bs if self._capture_lora else None),
                return_pooled_hidden_states=self.capture_return_pooled_hidden_states,
                max_seq_len_override=self.max_context_size,
                full_prefill_cuda_graph_capture=(
                    self.prefill_backend_name == Backend.FULL
                ),
            )
            self.model_runner.runner_ids.bind_runner_slots(forward_batch)
            ngram_manager = self.model_runner.ngram_embedding_manager
            if ngram_manager.enabled:
                forward_batch.ngram_embedding_info = NgramEmbeddingInfo.create(
                    ngram_manager.table,
                    bs,
                    self.device,
                    column_starts=0,
                    req_lens=shape_inputs["extend_seq_lens"],
                )
            if self._engram_history is not None:
                forward_batch.engram_history = self._engram_history[:bs]
            forward_batch = self.model_runner.prepare_dummy_forward_batch(forward_batch)
            self.tbo_plugin.capture_one_batch_size(forward_batch, num_tokens=num_tokens)
        return forward_batch, self.model_runner.attn_backend

    def capture(self) -> None:
        # Foundry: SAVE archives the graphs this loop captures, LOAD restores them.
        with (
            self.model_context(),
            get_foundry_adapter().capture_scope(
                phase="prefill",
                model=self.model_runner.model,
                # Read only when active: a test may drive capture() on a stand-in.
                req_slots=self._capture_req_slots
                if get_foundry_adapter().enabled
                else None,
                flashinfer_tactics=flashinfer_tactics_cache_for_persistence(
                    self.model_runner
                ),
            ),
        ):
            self._capture()
            self._prime_rank_barrier_breaks()

    def _capture(self) -> None:
        # Warm up + autotune kernels once before capture (run-once across the
        # decode + prefill runners; see BaseRunner.warmup).
        self.warmup()
        self._attention_breaks = {}
        dp_flags = get_flags().dp
        dp_flags.capturing_prefill_graph = True
        pool = getattr(self.model_runner, "token_to_kv_pool", None)
        kv_view_ctx = (
            pool.backed_prefix_view(pool.page_size)
            if pool is not None and getattr(pool, "post_capture_active", False)
            else nullcontext()
        )
        try:
            with kv_view_ctx, freeze_gc(get_exec().graph.enable_cudagraph_gc):
                with graph_capture(
                    stream=get_or_create_global_graph_capture_stream()
                ) as graph_capture_context:
                    self.stream = graph_capture_context.stream
                    with self.backend.capture_session(self.stream):
                        self._capture_one_stream()
        finally:
            dp_flags.capturing_prefill_graph = False
        if self._is_breakable_backend:
            self._publish_attention_breaks()
        if dp_flags.prefill_graph_has_dp_gather:
            logger.info(
                "Prefill CUDA graph captured a DP gather/scatter; "
                "DP ranks will replay a shared MAX_LEN bucket."
            )

    def _publish_attention_breaks(self) -> None:
        captured = self._attention_breaks
        restoring = restoring_prefill_attention_breaks(captured)
        self._attention_breaks = MappingProxyType(restoring)
        companion_layers = captured_mha_companion_layers(
            captured, self.mha_companion_layers
        )
        self._captured_mha_companion = bool(companion_layers)
        if restoring:
            logger.info(
                "Breakable prefill: %d of %d captured graphs restore attention "
                "state (mha_one_shot, mha_return_lse, attn_attend_prefix_cache) "
                "at their attention breaks on replay.",
                len(restoring),
                len(captured),
            )
        if companion_layers:
            logger.info(
                "Breakable prefill capture took the MHA companion at %d attention "
                "layers (%s); batches with a cached prefix run eagerly, because "
                "the companion's prefix pass is not captured.",
                len(companion_layers),
                type(self.model_runner.attn_backend).__name__,
            )

    def _capture_one_stream(self) -> None:
        avail_mem = get_available_gpu_memory(
            self.model_runner.device,
            self.model_runner.gpu_id,
            empty_cache=False,
        )
        capture_shapes = list(reversed(self.capture_num_tokens))
        if self.max_context_size is not None:
            logger.info(
                "Capturing %d prefill CUDA graph token shapes with fixed "
                "max_context_size=%d (before execution variants).",
                len(capture_shapes),
                self.max_context_size,
            )
        capture_range = (
            tqdm.tqdm(capture_shapes) if get_parallel().tp_rank == 0 else capture_shapes
        )
        for num_tokens in capture_range:
            if get_parallel().tp_rank == 0:
                avail_mem = get_available_gpu_memory(
                    self.model_runner.device,
                    self.model_runner.gpu_id,
                    empty_cache=False,
                )
                capture_range.set_description(
                    f"Capturing prefill shape ({num_tokens=} {avail_mem=:.2f} GB)"
                )
            self._capture_shape(num_tokens)

    def _capture_shape(self, num_tokens: int) -> None:
        """Captures one token shape and its variants, noting whether its graphs
        hold rank-barrier breaks."""
        dp_flags = get_flags().dp
        dp_flags.prefill_graph_shape_has_rank_barrier = False
        self.capture_one_shape(num_tokens)
        if self._capture_chunked_prefix:
            for captured_n in self._prefix_capture_variants:
                self.capture_one_shape(
                    num_tokens,
                    prefix_num_chunks=captured_n,
                )
        if dp_flags.prefill_graph_shape_has_rank_barrier:
            self._rank_barrier_shapes = self._rank_barrier_shapes | {num_tokens}

    def _prime_rank_barrier_breaks(self) -> None:
        """Runs the smallest rank-barrier shape once eagerly on every rank together,
        so its breaks capture their graphs now rather than while serving."""
        if not self._rank_barrier_shapes or self.enable_cp_bcg_capture:
            return
        num_tokens = min(self._rank_barrier_shapes)
        start = time.perf_counter()
        forward_batch, attn_backend = self.capture_prepare(num_tokens)
        self._prepare_model_for_capture_batch(forward_batch)
        if forward_batch.lora_ids is not None:
            self.model_runner.lora_manager.prepare_lora_batch(forward_batch)
        with forward_context(
            ForwardContext(attn_backend=attn_backend), forward_batch=forward_batch
        ):
            if self.use_captured_attn_metadata:
                # A fresh object: each captured shape keeps reading its own.
                attn_backend.init_forward_metadata_for_breakable_cuda_graph_capture(
                    forward_batch
                )
            else:
                attn_backend.init_forward_metadata(forward_batch)
        self.device_module.synchronize()
        get_parallel().tp_group.barrier()
        with self.backend.replay_session(), self._rank_barrier_scope(True):
            self._run_forward(forward_batch, num_tokens)
        self.device_module.synchronize()
        if get_parallel().tp_rank == 0:
            logger.info(
                "Primed the rank-barrier breaks of prefill shapes %s with one "
                "%d-token eager forward in %.2f s.",
                sorted(self._rank_barrier_shapes),
                num_tokens,
                time.perf_counter() - start,
            )

    def _every_rank_reaches_rank_barrier(self, forward_batch: ForwardBatch) -> bool:
        """Whether every DP rank replays a shape holding rank-barrier breaks this
        step, which every rank decides alike from the synced token counts."""
        if not self._rank_barrier_shapes or self.enable_cp_bcg_capture:
            return False
        # prepare_mlp_sync_batch sets each rank's entry to its padded input length.
        counts = forward_batch.global_num_tokens_cpu
        if counts is None:
            counts = [len(forward_batch.input_ids)]
        return all(
            0 < n <= self.capture_num_tokens[-1]
            and self._pad_to_bucket(n, self.capture_num_tokens)
            in self._rank_barrier_shapes
            for n in counts
        )

    @contextmanager
    def _rank_barrier_scope(self, every_rank: bool):
        dp_flags = get_flags().dp
        dp_flags.every_rank_reaches_rank_barrier = every_rank
        try:
            yield
        finally:
            dp_flags.every_rank_reaches_rank_barrier = False

    def _prepare_model_for_capture_batch(self, forward_batch: ForwardBatch) -> None:
        # Recapture can follow decode replay, which may change model-owned storage.
        prepare = getattr(self.model_runner.model, "prepare_for_forward", None)
        if prepare is not None:
            prepare(forward_batch)

    def capture_one_shape(self, size: int, *, prefix_num_chunks: int = 0) -> None:
        """Per-shape capture: build dummy ForwardBatch + run_once,
        delegate to backend. size is the prefill token count.
        """
        num_tokens = size
        forward_batch, attn_backend = self.capture_prepare(num_tokens)
        self._prepare_model_for_capture_batch(forward_batch)
        if self.enable_cp_bcg_capture:
            assert self.prefill_cp_bcg_input is not None
            self.prefill_cp_bcg_input.prepare(
                self,
                forward_batch,
                static_num_tokens=num_tokens,
                capture=True,
            )
        if forward_batch.lora_ids is not None:
            # Fill the static prefill LoRA batch info the captured kernels
            # will read (all-None ids: ranks stay 0, kernels no-op).
            lora_manager = self.model_runner.lora_manager
            assert lora_manager.can_use_prefill_cuda_graph(forward_batch), (
                f"Capture batch (req slots {self._capture_req_slots}, bucket "
                f"{num_tokens}) exceeds the LoRA backend's prefill CUDA graph "
                "limits; the graph would read stale LoRA metadata at replay."
            )
            lora_manager.prepare_lora_batch(forward_batch)
        shape_key = ShapeKey(
            size=num_tokens,
            variant_label=(
                _chunked_prefix_variant(prefix_num_chunks)
                if prefix_num_chunks
                else None
            ),
        )
        if prefix_num_chunks:
            self._prepare_chunked_prefix_capture(
                forward_batch, shape_key, prefix_num_chunks
            )
        if self._is_full_backend:
            if not prefix_num_chunks:
                attn_backend.init_forward_metadata_out_graph(
                    forward_batch, in_capture=True
                )
            # The prefix variant intentionally reuses the capture-stable
            # metadata object initialized by the suffix-only variant above.
            # Reaching into a backend-specific metadata cache here would make
            # this path incompatible with the OSS FlashAttention backend.
        else:
            self._init_forward_metadata_for_capture(forward_batch, shape_key)

        def run_once():
            if forward_batch.lora_ids is not None:
                self.model_runner.lora_manager.reset_routing_cache()
            # Record LoRA kernels even when capture uses base-model requests.
            with (
                model_capture_mode()
                if self._is_full_backend and self._capture_lora
                else nullcontext()
            ):
                return self._run_forward(forward_batch, num_tokens)

        # Main's monolithic BCG runner never invokes
        # on_after_cuda_graph_warmup between warmup iterations — the BCG
        # contract is to keep warmup metadata untouched and let
        # init_forward_metadata_in_graph (recorded inside the captured
        # forward) do any raw->full upgrade. cg-refactor's runner_backend
        # abstraction exposes a post_warmup_hook for backends that need
        # workspace cleanup between iterations; suppress it for BCG so
        # DSV4's hook (which restores forward_metadata to a stale
        # _current_capture_raw left over from decode CG capture) doesn't
        # corrupt warmup iter 2's metadata read.
        if self._is_breakable_backend:
            post_warmup_hook = None
            req_pool = self.model_runner.req_to_token_pool
            mamba_pool = self.model_runner.token_to_kv_pool.layer_router.part_view(
                STATE_PART
            )
            if mamba_pool is not None and not prefix_num_chunks:
                state_ids = self.model_runner.runner_ids.state_ids(
                    req_pool.state_sub_pool
                )
                capture_state_indices = state_ids.ids(
                    req_pool.get_mamba_indices(forward_batch.req_pool_indices)
                ).unique()

                def post_warmup_hook():
                    mamba_pool.clear_slots(capture_state_indices)

                post_warmup_hook()
        else:
            post_warmup_hook = getattr(attn_backend, "on_after_cuda_graph_warmup", None)
        with (
            record_prefill_attention_breaks()
            if self._is_breakable_backend
            else nullcontext()
        ) as attn_breaks:
            self.backend.capture_one(
                shape_key,
                run_once,
                # DP padding can install capture-only tensors on this dummy batch;
                # BCG retains it so their recorded addresses remain valid.
                capture_inputs=(
                    forward_batch
                    if forward_batch.global_num_tokens_gpu is not None
                    else None
                ),
                post_warmup_hook=post_warmup_hook,
            )
        if attn_breaks is not None:
            self._attention_breaks = {**self._attention_breaks, shape_key: attn_breaks}

    def load_batch(
        self, forward_batch: ForwardBatch, **kwargs
    ) -> tuple[ForwardBatch, SharedReadEnds]:
        """Pad, fill static buffers, and prepare replay metadata and its read end."""
        num_tokens = len(forward_batch.input_ids)
        static_num_tokens = self._pad_to_bucket(num_tokens, self.capture_num_tokens)
        if getattr(self, "enable_cp_bcg_capture", False) and is_cp_active(
            forward_batch
        ):
            assert self.prefill_cp_bcg_input is not None
            static_num_tokens = (
                self.prefill_cp_bcg_input.select_replay_bucket_for_batch(
                    num_tokens=num_tokens,
                    extend_seq_lens=forward_batch.extend_seq_lens_cpu,
                    capture_num_tokens=self.capture_num_tokens,
                    max_padding_factor=_MAX_PREFILL_CUDA_GRAPH_PADDING_FACTOR,
                )
            )
            if static_num_tokens is None:
                raise RuntimeError(
                    "Prefill CUDA graph replay was admitted without a fitting bucket"
                )
        self.raw_num_tokens = num_tokens

        if self.max_context_size is not None:
            batch_max_context_len = self._batch_max_context_len(forward_batch)
            if (
                batch_max_context_len is None
                or batch_max_context_len > self.max_context_size
            ):
                raise RuntimeError(
                    "Prefill CUDA graph replay was admitted without a fitting "
                    "maximum context size"
                )

        bs = forward_batch.batch_size
        self.raw_bs = bs

        self.buffer_registry.fill_from(
            forward_batch,
            raw_bs=bs,
            padded_bs=bs,
            raw_num_tokens=num_tokens,
            padded_num_tokens=static_num_tokens,
            pp_proxy_tensors=kwargs.get("pp_proxy_tensors"),
        )

        if self._use_draft_input_embeds:
            # Keep one address-stable embedding input for the captured draft
            # body. Multimodal requests use the target-composed embeds with
            # the tail-token row replaced, and text requests use an
            # embed_tokens lookup.
            draft_input_embeds = forward_batch.mm_input_embeds
            if draft_input_embeds is not None:
                # Replace each request's last row with the embedding of its
                # sampled tail token, mirroring the native EAGLE drafts.
                last_indices = (
                    forward_batch.extend_start_loc + forward_batch.extend_seq_lens - 1
                ).long()
                draft_input_embeds[last_indices] = self.layer_model.embed_tokens(
                    forward_batch.input_ids[last_indices]
                )
            else:
                draft_input_embeds = self.layer_model.embed_tokens(
                    forward_batch.input_ids
                )
            self.buffer_registry.get_slot("input_embeds").buffer[:num_tokens].copy_(
                draft_input_embeds
            )

        registry = self.buffer_registry

        def _slot(name):
            return registry.get_slot(name).slice_for(bs, static_num_tokens)

        mamba_track_indices = (
            _slot("mamba_track_indices")
            if registry.has_slot("mamba_track_indices")
            else None
        )
        mamba_track_mask = (
            _slot("mamba_track_mask") if registry.has_slot("mamba_track_mask") else None
        )
        mamba_track_seqlens = (
            _slot("mamba_track_seqlens")
            if registry.has_slot("mamba_track_seqlens")
            else None
        )

        input_ids = _slot("input_ids")
        input_embeds = (
            _slot("input_embeds") if registry.has_slot("input_embeds") else None
        )
        positions = _slot("positions")
        out_cache_loc = _slot("out_cache_loc")
        mrope_positions = (
            _slot("mrope_positions")
            if registry.has_slot("mrope_positions")
            and forward_batch.mrope_positions is not None
            else None
        )
        num_token_non_padded = (
            _slot("num_token_non_padded")
            if registry.has_slot("num_token_non_padded")
            else forward_batch.num_token_non_padded
        )

        # MIXED replays the EXTEND-captured graphs.
        pcg_forward_mode = (
            ForwardMode.EXTEND
            if forward_batch.forward_mode == ForwardMode.MIXED
            else forward_batch.forward_mode
        )
        pcg_global_forward_mode = (
            ForwardMode.EXTEND
            if forward_batch.global_forward_mode == ForwardMode.MIXED
            else forward_batch.global_forward_mode
        )

        # The draft tail concatenates hidden states with padded input embeddings;
        # expose the bucket-sized static view and refresh its live prefix below.
        padded_spec_info = forward_batch.spec_info
        if (
            self.static_draft_hidden_states is not None
            and padded_spec_info is not None
            and getattr(padded_spec_info, "hidden_states", None) is not None
        ):
            padded_spec_info = dataclasses.replace(
                padded_spec_info,
                hidden_states=self.static_draft_hidden_states[:static_num_tokens],
            )

        static_forward_batch = ForwardBatch(
            forward_mode=pcg_forward_mode,
            # Eager breaks need the logical mode before DP's dummy EXTEND relabel.
            _original_forward_mode=forward_batch._original_forward_mode,
            batch_size=bs,
            retained_recurrent_state=getattr(
                forward_batch, "retained_recurrent_state", None
            ),
            input_ids=input_ids,
            input_embeds=input_embeds,
            req_pool_indices=forward_batch.req_pool_indices,
            seq_lens=forward_batch.seq_lens,
            next_token_logits_buffer=self._next_token_logits_buffer(
                self._prefill_logits_buffer_rows(forward_batch)
            ),
            orig_seq_lens=forward_batch.orig_seq_lens,
            seq_lens_cpu=forward_batch.seq_lens_cpu,
            out_cache_loc=out_cache_loc,
            seq_lens_sum=forward_batch.seq_lens_sum,
            mamba_track_indices=mamba_track_indices,
            mamba_track_mask=mamba_track_mask,
            mamba_track_seqlens=mamba_track_seqlens,
            # CP replay plans attention against this static view, including
            # KDA's host-side checkpoint plan for the current request.
            mamba_prefill_track_mask_cpu=forward_batch.mamba_prefill_track_mask_cpu,
            mamba_track_seqlens_cpu=forward_batch.mamba_track_seqlens_cpu,
            encoder_lens=forward_batch.encoder_lens,
            return_logprob=(
                forward_batch.return_logprob if self._is_breakable_backend else False
            ),
            is_prefill_only=forward_batch.is_prefill_only,
            extend_seq_lens=forward_batch.extend_seq_lens,
            extend_prefix_lens=forward_batch.extend_prefix_lens,
            extend_start_loc=forward_batch.extend_start_loc,
            extend_prefix_lens_cpu=forward_batch.extend_prefix_lens_cpu,
            extend_seq_lens_cpu=forward_batch.extend_seq_lens_cpu,
            extend_logprob_start_lens_cpu=forward_batch.extend_logprob_start_lens_cpu,
            top_logprobs_nums=forward_batch.top_logprobs_nums,
            input_candidate_selectors=forward_batch.input_candidate_selectors,
            token_ids_logprobs=forward_batch.token_ids_logprobs,
            multi_item_delimiter_indices=forward_batch.multi_item_delimiter_indices,
            extend_num_tokens=forward_batch.extend_num_tokens,
            extend_input_logprob_token_ids_gpu=forward_batch.extend_input_logprob_token_ids_gpu,
            positions=positions,
            global_num_tokens_gpu=forward_batch.global_num_tokens_gpu,
            global_num_tokens_for_logprob_gpu=forward_batch.global_num_tokens_for_logprob_gpu,
            global_num_tokens_for_logprob_cpu=forward_batch.global_num_tokens_for_logprob_cpu,
            dp_padding_mode=forward_batch.dp_padding_mode,
            global_dp_buffer_len=forward_batch.global_dp_buffer_len,
            mrope_positions=mrope_positions,
            spec_algorithm=forward_batch.spec_algorithm,
            spec_info=padded_spec_info,
            capture_hidden_mode=forward_batch.capture_hidden_mode,
            num_token_non_padded=num_token_non_padded,
            global_num_token_non_padded_cpu=forward_batch.global_num_token_non_padded_cpu,
            attn_tp_sequence_sharded=self.model_runner.attn_tp_sequence_sharded(
                static_num_tokens
            ),
            global_forward_mode=pcg_global_forward_mode,
            lora_ids=forward_batch.lora_ids,
            rids=forward_batch.rids,
            sampling_info=forward_batch.sampling_info,
            mm_inputs=forward_batch.mm_inputs,
            # Multimodal preparation consumes mm_inputs but retains embeddings for
            # later MTP draft extend, so copy that side channel into the replay view.
            mm_input_embeds=forward_batch.mm_input_embeds,
            temperature=forward_batch.temperature,
            top_p=forward_batch.top_p,
            dimensions=forward_batch.dimensions,
            return_pooled_hidden_states=(
                self.capture_return_pooled_hidden_states
                or forward_batch.return_pooled_hidden_states
            ),
            max_seq_len_override=self.max_context_size,
        )
        forward_batch.iteration_ids.bind_replay(
            static_forward_batch,
            self.model_runner.runner_ids,
            slots=out_cache_loc,
        )
        # The n-gram hasher runs outside the graph and reads this at replay.
        static_forward_batch.ngram_embedding_info = forward_batch.ngram_embedding_info
        static_forward_batch.engram_history = forward_batch.engram_history
        # The engram lookup break reads the staged rows at replay.
        static_forward_batch.engram_staged_rows = forward_batch.engram_staged_rows
        # The encoder replay fold: a replay builds the same window floors and
        # compressor slots as an eager prefill.
        static_forward_batch.encoder_swa_replay = forward_batch.encoder_swa_replay
        static_forward_batch.encoder_swa_row_floor = forward_batch.encoder_swa_row_floor
        static_forward_batch.encoder_swa_compress_rows = (
            forward_batch.encoder_swa_compress_rows
        )
        static_forward_batch = self.model_runner.prepare_dummy_forward_batch(
            static_forward_batch
        )
        if self._is_full_backend:
            forward_batch.next_token_logits_buffer = (
                static_forward_batch.next_token_logits_buffer
            )

        # Under Breakable / Full, copy serving-time values into the static
        # buffers so the addresses captured segments hold stay live with
        # current data.
        if self._prefill_static_buffers is not None:
            bs = forward_batch.batch_size
            s = self._prefill_static_buffers
            s["seq_lens"][:bs].copy_(forward_batch.seq_lens)
            s["extend_seq_lens"][:bs].copy_(forward_batch.extend_seq_lens)
            s["extend_prefix_lens"][:bs].copy_(forward_batch.extend_prefix_lens)
            s["extend_start_loc"][:bs].copy_(forward_batch.extend_start_loc)
            s["req_pool_indices"][:bs].copy_(forward_batch.req_pool_indices)
            if forward_batch.orig_seq_lens is not None:
                s["orig_seq_lens"][:bs].copy_(forward_batch.orig_seq_lens)
            if self._is_full_backend and bs < self._capture_req_slots:
                # Sentinel tail for slots [bs:req_slots]: the captured graph
                # reads all req_slots entries (e.g. the logits-processor
                # cumsum), so stale values from the previous replay must be
                # cleared. Zero lengths make the sentinels no-ops;
                # extend_start_loc sentinels sit at the flat end of the real
                # tokens.
                r = self._capture_req_slots
                s["seq_lens"][bs:r].zero_()
                s["extend_seq_lens"][bs:r].zero_()
                s["extend_prefix_lens"][bs:r].zero_()
                s["extend_start_loc"][bs:r].fill_(self.raw_num_tokens)
                s["req_pool_indices"][bs:r].zero_()
                s["orig_seq_lens"][bs:r].zero_()
                # The captured track scatter reads these rows too, and a stale
                # mask row still carries a live destination slot: it would land
                # this replay's window in an earlier request's checkpoint.
                registry = self.buffer_registry
                for name in ("mamba_track_mask", "mamba_track_indices"):
                    if registry.has_slot(name):
                        registry.get_slot(name).buffer[bs:r].zero_()
            if self._engram_history is not None:
                _stage_engram_history(
                    self._engram_history,
                    self._engram_sequence_start,
                    forward_batch.engram_history,
                    bs,
                    self._capture_req_slots,
                )

        # Refresh the static buffer the captured graph reads from.
        if (
            self.static_draft_hidden_states is not None
            and forward_batch.spec_info is not None
        ):
            self.static_draft_hidden_states[:num_tokens].copy_(
                forward_batch.spec_info.hidden_states
            )

        metadata_forward_batch = forward_batch
        if self.enable_cp_bcg_capture:
            assert self.prefill_cp_bcg_input is not None
            self.prefill_cp_bcg_input.prepare(
                self,
                static_forward_batch,
                static_num_tokens=static_num_tokens,
                capture=False,
            )
            metadata_forward_batch = static_forward_batch
            self._zero_stale_cp_pp_proxy_rows(
                kwargs.get("pp_proxy_tensors"), static_num_tokens
            )

        shape_key = self._shape_key(static_num_tokens, forward_batch)
        shared_read_ends = self._prepare_forward_metadata_for_replay(
            metadata_forward_batch, static_forward_batch, shape_key
        )

        return static_forward_batch, shared_read_ends

    def _zero_stale_cp_pp_proxy_rows(
        self, pp_proxy_tensors: Optional[PPProxyTensors], static_num_tokens: int
    ) -> None:
        """Clear CP-local proxy rows past the received shard.

        The registry pads the proxy over the global token range, but a CP
        stage reads ``bucket_local_tokens`` rows; rows beyond the sender's
        shard would otherwise keep a previous replay's values.
        """
        buffers = self.buffers.pp_proxy_tensors
        if pp_proxy_tensors is None or buffers is None:
            return
        captured_rows = self.prefill_cp_bcg_input.bucket_local_tokens[static_num_tokens]
        for name, buffer in buffers.items():
            received = pp_proxy_tensors.tensors.get(name)
            received_rows = 0 if received is None else int(received.shape[0])
            if received_rows < captured_rows:
                buffer[received_rows:captured_rows].zero_()

    def _fill_input_embeds_slot(self, args, layer_kwargs, static_num_tokens: int):
        """A text-only batch would otherwise replay the captured input_embeds."""
        ie_idx = self._input_embeds_arg_idx
        ie = layer_kwargs.get("input_embeds")
        if ie is None:
            ie = layer_kwargs.get("inputs_embeds")
        if ie is None and ie_idx is not None and len(args) > ie_idx:
            ie = args[ie_idx]
        if ie is None:
            input_ids = layer_kwargs.get("input_ids")
            if input_ids is None and len(args) > 0:
                input_ids = args[0]
            embed = getattr(self.model_runner.model, "get_input_embeddings", None)
            assert input_ids is not None and embed is not None, (
                "prefill CUDA graph replay needs input_embeds for the static "
                "slot, and the model exposes no get_input_embeddings()"
            )
            ie = embed()(input_ids)
        slot_slice = self.buffer_registry.get_slot("input_embeds").slice_for(
            1, static_num_tokens
        )[: ie.shape[0]]
        if slot_slice.data_ptr() != ie.data_ptr():
            slot_slice.copy_(ie)

    def _pack_qwen_bcg_hc_output(self, output):
        if self._qwen_bcg_hc_sidechannel:
            # Replay cannot repeat the model's Python assignment of HC state.
            return output, self.layer_model.last_hc_hidden_states
        return output

    def _restore_qwen_bcg_hc_output(self, output):
        if self._qwen_bcg_hc_sidechannel:
            output, self.layer_model.last_hc_hidden_states = output
        return output

    def _execute_body_capture(
        self,
        forward_batch: ForwardBatch,
        static_forward_batch: ForwardBatch,
        static_num_tokens: int,
        raw_num_tokens: int,
        shape_key: ShapeKey,
        **kwargs,
    ):
        # BCG / Full: replay the captured body, run the LM head +
        # logits_processor eagerly.
        full_path = self._is_full_backend

        def replay_layer_forward(*args, **layer_kwargs):
            prepared_ids = layer_kwargs.get("input_ids", args[0] if args else None)
            # TODO: Add general multimodal replay tests before enabling for other models.
            if self.is_dsv41_model and prepared_ids is not None:
                static_forward_batch.input_ids[: prepared_ids.shape[0]].copy_(
                    prepared_ids
                )
            # The captured body graph reads activations from the static
            # input_embeds slot. The outer model.forward (run eagerly)
            # passes the live embeddings into layer_model.forward as the
            # 4th positional arg (or input_embeds kwarg): for multimodal
            # batches these are the composed text+vision embeds, for
            # text-only batches they are get_input_embeddings()(input_ids).
            # Copy them into the slot before replay so the graph sees the
            # current request's embeddings (mirrors main's BCG closure).
            # The Qwen MTP draft passes its HC stream as inputs_embeds;
            # its slot is registered at hidden_size * hc_count width.
            if (
                self.model_runner.pp_group.is_first_rank
                and self.buffer_registry.has_slot("input_embeds")
            ):
                self._fill_input_embeds_slot(args, layer_kwargs, static_num_tokens)
            if self.buffer_registry.has_slot("input_deepstack_embeds"):
                _refresh_deepstack_replay_slot(
                    slot=self.buffer_registry.get_slot(
                        "input_deepstack_embeds"
                    ).slice_for(1, static_num_tokens),
                    deepstack_embeds=layer_kwargs.get("input_deepstack_embeds"),
                )
            with prefill_attention_replay_scope(self._attention_breaks, shape_key):
                hs = self.backend.replay(shape_key, static_forward_batch, **kwargs)
            hs = self._restore_qwen_bcg_hc_output(hs)
            return _slice_output_rows(hs, raw_num_tokens) if full_path else hs

        original_layer_forward = self.layer_model.forward
        self.layer_model.forward = replay_layer_forward
        if full_path:
            # Run the eager tail against the raw user-facing batch so it uses
            # real request metadata instead of padded slots. Its SP verdict came
            # from the unpadded count, though, while the captured body froze one
            # at the padded bucket count; the two can differ, so carry the body's
            # on a private view rather than mutating the caller's batch.
            tail_batch = copy.copy(forward_batch)
            tail_batch.attn_tp_sequence_sharded = (
                static_forward_batch.attn_tp_sequence_sharded
            )
        else:
            # BCG has no request-slot padding, so static_forward_batch is
            # already the serving batch and already holds the body's verdict.
            tail_batch = static_forward_batch
        if not full_path:
            # MTP consumes the target model's live multimodal embeddings in its
            # eager wrapper before the captured transformer body is replayed.
            tail_batch.mm_input_embeds = forward_batch.mm_input_embeds
        model_kwargs = kwargs
        if self._use_draft_input_embeds:
            # Draft forwards that accept `input_embeds` (all current EAGLE
            # draft classes) route it into the draft transformer, selecting
            # the same explicit-embedding branch as capture instead of
            # replaying the captured token lookup.
            model_kwargs = {
                **kwargs,
                "input_embeds": static_forward_batch.input_embeds,
            }
        try:
            with self._prefill_forward_context(
                static_forward_batch,
                num_tokens=static_num_tokens,
                raw_num_tokens=raw_num_tokens,
            ):
                output = self.model_runner.model.forward(
                    tail_batch.input_ids,
                    tail_batch.positions,
                    tail_batch,
                    **model_kwargs,
                )
                return pack_mm_input_embeds(output=output, batch=tail_batch)
        finally:
            self.layer_model.forward = original_layer_forward

    def _execute_tc_piecewise(
        self,
        static_forward_batch: ForwardBatch,
        static_num_tokens: int,
        raw_num_tokens: int,
        **kwargs,
    ):
        assert self.max_context_size is None, (
            "tc_piecewise replay does not support a fixed prefill context size"
        )
        with self._prefill_forward_context(
            static_forward_batch,
            num_tokens=static_num_tokens,
            raw_num_tokens=raw_num_tokens,
        ):
            return self.backend.replay(
                ShapeKey(size=static_num_tokens),
                static_forward_batch,
                **kwargs,
            )

    def _trim_logits_output(
        self, output: LogitsProcessorOutput
    ) -> LogitsProcessorOutput:
        # Preserve mm_input_embeds for speculative decoding.
        mm_input_embeds = None
        if (
            self.model_runner.spec_algorithm.is_speculative()
            and output.mm_input_embeds is not None
        ):
            mm_input_embeds = output.mm_input_embeds[: self.raw_num_tokens]
        logits_rows = self.raw_bs if self._is_full_backend else self.raw_num_tokens
        return LogitsProcessorOutput(
            next_token_logits=(
                output.next_token_logits[:logits_rows]
                if output.next_token_logits is not None
                else None
            ),
            hidden_states=(
                output.hidden_states[: self.raw_num_tokens]
                if output.hidden_states is not None
                else None
            ),
            last_hidden_states=(
                output.last_hidden_states[: self.raw_num_tokens]
                if output.last_hidden_states is not None
                else None
            ),
            input_token_logprobs=output.input_token_logprobs,
            input_top_logprobs_val=output.input_top_logprobs_val,
            input_top_logprobs_idx=output.input_top_logprobs_idx,
            input_top_logprobs_weights=output.input_top_logprobs_weights,
            input_logprob_columns=output.input_logprob_columns,
            input_token_ids_logprobs_val=output.input_token_ids_logprobs_val,
            input_token_ids_logprobs_idx=output.input_token_ids_logprobs_idx,
            input_logprobs_copy_done=output.input_logprobs_copy_done,
            customized_info=output.customized_info,
            mm_input_embeds=mm_input_embeds,
            # Bounded SWA replay returns the late layers' tail rows plus the
            # extend indices they came from; the DSpark injector needs both.
            hidden_states_token_indices=output.hidden_states_token_indices,
        )

    def _finalize_execute_output(
        self, output
    ) -> Optional[Union[LogitsProcessorOutput, PPProxyTensors, EmbeddingPoolerOutput]]:
        if output is None:
            return None
        if isinstance(output, LogitsProcessorOutput):
            return self._trim_logits_output(output)
        if isinstance(output, EmbeddingPoolerOutput):
            return output
        assert isinstance(output, PPProxyTensors)
        return _slice_output_rows(output, self.raw_num_tokens)

    def _wait_for_layer_loads(self) -> None:
        # Captured DSA broadcasts lack live load waits; BCG's dynamic KDA
        # events do not cover them or Full/external-body pool reads.
        pool = self.model_runner.token_to_kv_pool
        if not (
            self._is_full_backend
            or isinstance(pool, LayerSplitDSATokenToKVPool)
            or external_prefill_body(self.model_runner.model) is not None
        ):
            return
        counter = pool.layer_transfer_counter
        if counter is not None and counter.consumer_index >= 0:
            counter.wait_until(counter.num_layers - 1)

    def execute(
        self, forward_batch: ForwardBatch, **kwargs
    ) -> Optional[Union[LogitsProcessorOutput, PPProxyTensors, EmbeddingPoolerOutput]]:
        self._validate_capture_hidden_mode(forward_batch)
        with (
            self.model_context(),
            self.backend.replay_session(),
            self._rank_barrier_scope(
                self._every_rank_reaches_rank_barrier(forward_batch)
            ),
            # The body was captured outside maybe_input_scattered; keep the
            # replay's eager embedding unscattered to match it.
            (
                get_forward().scoped(prefill_graph_replay=True)
                if self._input_scattered_configured
                else nullcontext()
            ),
        ):
            static_forward_batch, shared_read_ends = self.load_batch(
                forward_batch, **kwargs
            )
            static_num_tokens = len(static_forward_batch.input_ids)
            raw_num_tokens = self.raw_num_tokens
            shape_key = self._shape_key(static_num_tokens, forward_batch)
            # The only variants this runner records are chunked-prefix ones.
            if shape_key.variant_label is not None:
                self._prepare_chunked_prefix_replay(shape_key, forward_batch)
            # Publish after replay prep, including the chunked-prefix gather
            # above, which also reads the shared tables.
            maybe_publish_prefill_shared_read_done(
                self.model_runner, shared_read_ends, self.device_module
            )
            self._wait_for_layer_loads()

            if self.enable_cp_bcg_capture:
                # assert self.max_context_size is None, (
                #     "CP-v2 BCG replay does not support a fixed prefill context size"
                # )
                output = execute_prefill_cp_bcg(
                    self,
                    forward_batch,
                    static_forward_batch,
                    static_num_tokens,
                    raw_num_tokens,
                    **kwargs,
                )
            elif self._uses_eager_prefill_tail():
                output = self._execute_body_capture(
                    forward_batch,
                    static_forward_batch,
                    static_num_tokens,
                    raw_num_tokens,
                    shape_key,
                    **kwargs,
                )
                return self._finalize_execute_output(output)
            else:
                output = self._execute_tc_piecewise(
                    static_forward_batch,
                    static_num_tokens,
                    raw_num_tokens,
                    **kwargs,
                )
            output = pack_mm_input_embeds(output=output, batch=static_forward_batch)
            return self._finalize_execute_output(output)
