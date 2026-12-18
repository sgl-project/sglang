# SPDX-License-Identifier: Apache-2.0
"""SGLang's binding to the NVIDIA megakernel plugins behind --enable-nvidia-megakernel.

It checks a plugin's spec against the resolved configuration at startup, builds it
once the model is prepared, and installs the whole-step dispatch on the model. It is
also the one place a megakernel reads SGLang's runtime state: the KV pool, the
attention metadata of the running forward, the DSA (sparse MLA) backend's layout and
buffers and the Engram tables. A spec's build gets a ``MegakernelBinding`` as
``BuildContext.binding``; a covered forward gets the running forward's
``ForwardView`` as ``Step.view`` (a draft entry asks ``binding.forward_view()``).
Everything else a megakernel touches is the model it replaces, SGLang's kernel ops,
and the reads listed below.
"""

from __future__ import annotations

import collections
import dataclasses
import functools
import importlib
import logging
import time
from dataclasses import dataclass
from importlib.metadata import entry_points
from types import MappingProxyType
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Collection,
    Mapping,
    Optional,
    Sequence,
)

import msgspec
import torch
import torch.distributed as dist

from sglang.kernels.plugin_kernels.megakernel.spec import (
    ENTRIES,
    GRAPH_VARIANT_RUNNERS,
    BuildContext,
    BuiltMegakernel,
    KvSideRowQuery,
    MegakernelSpec,
    SpeculativeRuntimeHooks,
    Step,
    SupportsDecodeTensorEntry,
    SupportsKvSideRows,
    SupportsPrefillBody,
    SupportsPrefixReady,
    SupportsStateSlotReset,
    WeightRelayout,
    find_spec,
    find_spec_with_path,
    registered_architectures,
    spec_registered,
)
from sglang.srt.arg_groups.model_override_base import model_config_of, resolving_view
from sglang.srt.environ import envs
from sglang.srt.kernel_plugins.amd.binding import msa_serves
from sglang.srt.kernel_plugins.nvidia.eagle_binding import EagleBinding
from sglang.srt.kernel_plugins.nvidia.settings import ENTRY_POINT, FLAG, FLAG_SETS_ENV
from sglang.srt.layers.attention.linear.utils import (
    pp_spec_stable_rows_enabled,
    select_verify_intermediate_state_indices,
)
from sglang.srt.model_executor.cuda_graph_config import Backend
from sglang.srt.model_executor.forward_context import get_attn_backend
from sglang.srt.plugins import GENERAL_PLUGINS_GROUP
from sglang.srt.runtime_context import (
    get_context,
    get_device,
    get_disagg,
    get_exec,
    get_memory,
    get_model,
    get_parallel,
    get_schedule,
    get_spec,
)

if TYPE_CHECKING:
    from transformers import PretrainedConfig

    from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout
    from sglang.srt.layers.attention.base_attn_backend import AttentionBackend
    from sglang.srt.layers.attention.graph_variants import AttentionGraphVariants
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch
    from sglang.srt.model_executor.model_runner import ModelRunner
    from sglang.srt.model_executor.runner.decode_cuda_graph_runner import (
        DecodeCudaGraphRunner,
    )

logger = logging.getLogger(__name__)

# HF architecture -> the binding its megakernel gets; every other architecture gets
# MegakernelBinding.
_BINDINGS: dict[str, type] = {
    arch: EagleBinding
    for arch in (
        "Qwen3_5ForConditionalGeneration",
        "Qwen3_5MoeForConditionalGeneration",
        "Qwen3_5ForCausalLM",
        "Qwen3_5MoeForCausalLM",
        "Qwen3_5ForCausalLMMTP",
    )
}

# Called by a megakernel, tolerated until offered as data (its contract test pins
# both lists).
TOLERATED_CALLABLES = (
    "ForwardView.attention",  # the attention backend's own forward
    "ForwardView.store_cache",  # the KV write
    "ForwardView.swa_out_cache_loc",
    "ForwardView.low_ratio_sources",  # compressor / indexer inputs
    "ForwardView.core_compressor",
    "KdaStepView.track_decode_state",  # host snapshots after the fused forward
    "KvPoolView.set_swa_key_buffer_radix_fused_norm_rope",  # the fused SWA key write
    "KvPoolView.pool",  # passed back to SGLang's own draft KV store only
    "Dsv4PoolView.translate_full_to_swa",  # the pool's full-to-SWA loc mapping
    "sglang.kernels.ops",  # SGLang's kernel ops
    "the replaced model's modules, weights and quant methods",
)
# Written into SGLang's objects, tolerated until SGLang owns these buffers.
TOLERATED_WRITES = (
    "ForwardView.metadata.q_pad_buffer",
    "ForwardView.metadata.low_ratio_req_indices",
    "ForwardView.metadata.low_ratio_pos_i64",
)
# Read, tolerated: configuration, not runtime state.
TOLERATED_READS = (
    "runtime_context getters (get_parallel, get_exec, get_spec, get_platform)",
    "capture-mode queries (get_is_capture_mode, is_in_breakable_cuda_graph)",
    "MegakernelBinding.engram_host_table",  # the per-layer host table object
)
# Called by a megakernel on a DSA (sparse MLA) backend, tolerated until offered as
# data.
TOLERATED_DSA_CALLABLES = (
    "KvPoolView.set_mla_kv_buffer",  # the MLA key write
    "DsaView.indexer_metadata",  # the indexer's metadata of the running forward
)
# Written into the DSA pool by a megakernel (the step's rows, at its out_cache_loc),
# tolerated until SGLang owns the writes.
TOLERATED_DSA_WRITES = (
    "KvPoolView.get_key_buffer",  # the MLA key rows
    "KvPoolView.get_index_k_with_scale_buffer",  # the index-K rows and their scales
)


_VIEW_DTYPES = {
    0: torch.uint8,
    1: torch.float8_e4m3fn,
    2: torch.bfloat16,
    3: torch.float16,
}


@dataclass(frozen=True)
class MlaPoolView:
    reserved_capacity: int
    serving_capacity: int
    post_capture_active: bool
    page_size: int
    logical_dtype_code: int
    storage_dtype_code: int
    layer_mapping: dict[int, int]
    caches: dict[int, torch.Tensor]

    @property
    def logical_dtype(self) -> torch.dtype:
        return _VIEW_DTYPES[self.logical_dtype_code]

    @property
    def storage_dtype(self) -> torch.dtype:
        return _VIEW_DTYPES[self.storage_dtype_code]

    def cache(self, layer_id: int) -> torch.Tensor:
        return self.caches[layer_id]


@dataclass(frozen=True)
class KdaStateView:
    conv: tuple[torch.Tensor, ...]
    temporal: torch.Tensor
    # The target-verify scratch (one convolution window and the per-draft-token SSM
    # states), indexed by KdaStepView.verify_scratch_indices; empty without it.
    intermediate_conv_window: tuple[torch.Tensor, ...] = ()
    intermediate_ssm: Optional[torch.Tensor] = None


@dataclass(frozen=True)
class KdaPoolView:
    capacity: int
    layer_mapping: dict[int, int]
    states: dict[int, KdaStateView]

    def state(self, layer_id: int) -> KdaStateView:
        return self.states[layer_id]


@dataclass(frozen=True)
class IndexerPoolView:
    page_size: int
    caches: dict[int, torch.Tensor]


@dataclass(frozen=True)
class HybridPoolView:
    mla: MlaPoolView
    kda: KdaPoolView
    indexer: Optional[IndexerPoolView] = None


@dataclass(frozen=True)
class Dsv4PoolView:
    """A DeepSeek-V4 family target pool, for a build that allocates rows beside it
    (SupportsKvSideRows). Layer ids are the target's; buffers are the pool's own."""

    kv_layout: str  # KVLayout name: "V4", "V41", ...
    # SWA rows are paged slots (KvSideRowQuery.paged_swa, as the budget was asked)
    paged_swa: bool
    sliding_window: int
    swa_page_size: int  # 0 without a paged SWA pool
    # target layer id -> its SWA KV buffer, rows = shape[0] * swa_page_size
    swa_buffers: Mapping[int, torch.Tensor]
    compressed_page_size: Mapping[int, int]  # compress ratio -> its pool's page size
    # compress ratio -> its pool's buffers, by compress layer index
    compressed_buffers: Mapping[int, tuple[torch.Tensor, ...]]
    # target layer id -> (compress ratio, compress layer index) of the compressed
    # storage it reads, or None
    layer_source: Mapping[int, Optional[tuple[int, int]]]
    compress_ratios: Mapping[int, int]  # target layer id -> compress ratio
    # full-pool locs (int64) -> SWA-pool locs
    translate_full_to_swa: Callable[[torch.Tensor], torch.Tensor]
    # the build's kv_side_row_bytes applied to these buffers' rows (0 without it)
    side_bytes_charged: int


@dataclass(frozen=True)
class PreparationView:
    hybrid: Optional[HybridPoolView] = None
    dsv4: Optional[Dsv4PoolView] = None


@dataclass(frozen=True)
class MlaStepView:
    block_table: torch.Tensor
    sequence_lengths: torch.Tensor
    write_slots: torch.Tensor
    # Token rows per request: 1 for a decode step, the draft tokens for a target verify.
    tokens_per_request: int = 1


@dataclass(frozen=True)
class KdaStepView:
    state_indices: torch.Tensor
    # [requests] int32: each request's row in the verify scratch; None outside a
    # target verify.
    verify_scratch_indices: Optional[torch.Tensor] = None

    def track_decode_state(self, layer_id: int) -> None:
        # SGLang snapshots the completed states once after the fused forward.
        pass


@dataclass(frozen=True)
class HybridStepView:
    mla: MlaStepView
    kda: KdaStepView
    # [tokens, width] the DFlash-family draft's input taps a target verify writes;
    # None outside a target verify.
    aux_hidden_states: Optional[torch.Tensor] = None


@dataclass(frozen=True)
class HybridForwardView:
    hybrid: HybridStepView


class KvPoolView:
    """The running forward's KV pool, under the pool's own names: its layout and
    per-layer key buffers (a pool offers the ones of its kind)."""

    def __init__(self, pool: Any, seal_cache: Optional[Callable] = None):
        self.pool = pool
        self._seal_cache = seal_cache

    def get_key_buffer(self, layer_id: int) -> torch.Tensor:
        value = self.pool.get_key_buffer(layer_id)
        if self._seal_cache is not None:
            self._seal_cache(layer_id, value)
        return value

    @property
    def uniform_fp8(self) -> bool:
        return self.pool.uniform_fp8

    @property
    def request_window(self) -> Any:
        return self.pool.request_window

    def get_swa_key_buffer_radix(self, layer_id: int) -> torch.Tensor:
        return self.pool.get_swa_key_buffer_radix(layer_id)

    def get_swa_key_layout(self) -> KVLayout:
        return self.pool.get_swa_key_layout()

    def get_swa_key_page_size(self) -> int:
        return self.pool.get_swa_key_page_size()

    def get_swa_key_bytes_per_token(self) -> int:
        return self.pool.get_swa_key_bytes_per_token()

    def get_extra_key_buffer(self, layer_id: int) -> Optional[torch.Tensor]:
        return self.pool.get_extra_key_buffer(layer_id)

    def get_extra_key_page_size(self, layer_id: int) -> int:
        return self.pool.get_extra_key_page_size(layer_id)

    def get_extra_key_bytes_per_token(self, layer_id: int) -> int:
        return self.pool.get_extra_key_bytes_per_token(layer_id)

    @property
    def set_swa_key_buffer_radix_fused_norm_rope(self) -> Callable[..., None]:
        return self.pool.set_swa_key_buffer_radix_fused_norm_rope

    # MLA / DSA pools
    def get_index_k_with_scale_buffer(self, layer_id: int) -> torch.Tensor:
        return self.pool.get_index_k_with_scale_buffer(layer_id)

    @property
    def index_page_size(self) -> Optional[int]:
        """Tokens per page of the index-K buffer; None for a pool without one."""
        return getattr(self.pool, "index_page_size", None)

    def set_mla_kv_buffer(self, *args: Any, **kwargs: Any) -> None:
        # Forwards the loc argument untouched, as a pool write door must.
        return self.pool.set_mla_kv_buffer(*args, **kwargs)


class DsaView:
    """The running DSA (sparse MLA) backend's layout and the buffers its decode
    uses, under names a megakernel can rely on."""

    def __init__(self, backend: Any):
        self._backend = backend

    @property
    def kv_lora_rank(self) -> int:
        return self._backend.kv_lora_rank

    @property
    def qk_nope_head_dim(self) -> int:
        return self._backend.qk_nope_head_dim

    @property
    def qk_rope_head_dim(self) -> int:
        return self._backend.qk_rope_head_dim

    @property
    def kv_cache_dim(self) -> int:
        return self._backend.kv_cache_dim

    @property
    def physical_page_size(self) -> int:
        return self._backend.physical_page_size

    @property
    def decode_impl(self) -> str:
        return self._backend.dsa_decode_impl

    @property
    def use_mha(self) -> bool:
        """Whether the running forward takes the MHA path instead of MLA."""
        return self._backend.use_mha

    @property
    def kv_cache_dtype(self) -> torch.dtype:
        return self._backend.kv_cache_dtype

    @property
    def use_fused_topk(self) -> bool:
        return self._backend.use_fused_topk

    @property
    def topk_backend(self) -> Any:
        return self._backend.dsa_topk_backend

    @property
    def dcp_size(self) -> int:
        return self._backend.attn_dcp_size

    @property
    def index_kpool(self) -> int:
        return self._backend.dsa_index_kpool

    @property
    def hisparse(self) -> bool:
        return self._backend.hisparse_coordinator is not None

    @property
    def workspace_buffer(self) -> Optional[torch.Tensor]:
        """The decode kernels' workspace, or None when the backend has none."""
        return self._backend.workspace_buffer

    @property
    def multi_ctas_kv_counter_buffer(self) -> Optional[torch.Tensor]:
        """The TRT-LLM decode's multi-CTA KV counter, sized before the decode graphs
        are captured; None when the backend has none."""
        return self._backend._multi_ctas_kv_counter_buffer

    @property
    def indexer_metadata(self) -> Callable[[int, Any], Any]:
        """The backend's indexer metadata of the running forward, by
        (layer_id, forward_batch)."""
        return self._backend.get_indexer_metadata

    @property
    def kv_store_layout(self) -> KvStoreLayoutView:
        """The byte layout of one token's KV row in the pool."""
        backend = self._backend
        return kv_store_layout(
            nope=backend.kv_lora_rank,
            rope=backend.qk_rope_head_dim,
            row_elements=backend.kv_cache_dim,
            dtype=backend.kv_cache_dtype,
            scaled=backend.dsa_kv_cache_store_fp8,
            scale_ue8m0=backend.kv_scale_ue8m0,
        )


class KvStoreLayoutView(msgspec.Struct, frozen=True):
    """One token's MLA KV row, in bytes: [nope | per-group scales | rope]."""

    row_bytes: int
    nope_width: int
    nope_dtype: torch.dtype
    rope_width: int
    rope_dtype: torch.dtype
    rope_offset: int  # bytes
    scale_count: int  # 0 without per-group scales (raw FP8 or BF16 rows)
    scale_group: int  # nope values per scale, 0 without scales
    scale_dtype: Optional[torch.dtype]
    scale_offset: int  # bytes
    scale_ue8m0: bool  # scales rounded to powers of two
    raw_fp8: bool  # FP8 rows without scales


def kv_store_layout(
    *,
    nope: int,
    rope: int,
    row_elements: int,
    dtype: torch.dtype,
    scaled: bool,
    scale_ue8m0: bool,
) -> KvStoreLayoutView:
    """The layout of a pool row of row_elements elements of dtype. Scaled rows are
    fp8_ds_mla: FP8 nope, one FP32 scale per group of nope values, BF16 rope; the
    group follows from the row width."""
    if scaled:
        scale_count, rest = divmod(row_elements - nope - 2 * rope, 4)
        if rest or scale_count <= 0 or nope % scale_count:
            raise ValueError(
                f"a {row_elements}-byte fp8_ds_mla row does not hold {nope} nope "
                f"values with per-group FP32 scales and {rope} BF16 rope values"
            )
        return KvStoreLayoutView(
            row_bytes=row_elements,
            nope_width=nope,
            nope_dtype=torch.float8_e4m3fn,
            rope_width=rope,
            rope_dtype=torch.bfloat16,
            rope_offset=nope + 4 * scale_count,
            scale_count=scale_count,
            scale_group=nope // scale_count,
            scale_dtype=torch.float32,
            scale_offset=nope,
            scale_ue8m0=scale_ue8m0,
            raw_fp8=False,
        )
    if row_elements != nope + rope:
        raise ValueError(
            f"a {row_elements}-element KV row is not {nope} nope + {rope} rope values"
        )
    return KvStoreLayoutView(
        row_bytes=row_elements * dtype.itemsize,
        nope_width=nope,
        nope_dtype=dtype,
        rope_width=rope,
        rope_dtype=dtype,
        rope_offset=nope * dtype.itemsize,
        scale_count=0,
        scale_group=0,
        scale_dtype=None,
        scale_offset=0,
        scale_ue8m0=False,
        raw_fp8=dtype == torch.float8_e4m3fn,
    )


class WriteView(msgspec.Struct, frozen=True):
    """Where the running forward writes its KV rows: one pool slot a token. Index-K
    rows go to the same slots, paged by KvPoolView.index_page_size."""

    out_cache_loc: Optional[torch.Tensor]
    physical: bool  # slots address the physical pool rather than virtual pages


class ForwardView:
    """The running forward's attention data, read from its attention backend; built
    at capture for a graph step, so its tensors are the ones the graph replays.
    Without a forward batch (an eager prefill, a draft entry) write is None."""

    def __init__(
        self,
        backend: Any,
        seal_cache: Optional[Callable] = None,
        *,
        forward_batch: Any = None,
    ):
        self._backend = backend
        self.kv_pool = KvPoolView(backend.token_to_kv_pool, seal_cache)
        self.write: Optional[WriteView] = (
            None
            if forward_batch is None
            else WriteView(
                out_cache_loc=forward_batch.out_cache_loc,
                physical=bool(forward_batch.out_cache_loc_is_physical),
            )
        )

    @property
    def metadata(self) -> Any:
        # Read on use: a composite backend keeps it in its children.
        return self._backend.forward_metadata

    @property
    def use_fused_topk(self) -> bool:
        return bool(getattr(self._backend, "use_fused_topk", False))

    @property
    def trtllm_attn(self) -> bool:
        return self._backend.trtllm_attn

    @property
    def attention(self) -> Callable[..., Any]:
        return self._backend.forward

    @property
    def store_cache(self) -> Callable[..., None]:
        return self._backend.store_cache

    @property
    def swa_out_cache_loc(self) -> Callable[[Any], torch.Tensor]:
        return self._backend.get_swa_out_cache_loc

    @property
    def low_ratio_sources(self) -> Callable[..., Any]:
        return self._backend.forward_low_ratio_sources

    @property
    def core_compressor(self) -> Callable[..., Any]:
        return self._backend.forward_core_compressor

    @property
    def dsa(self) -> Optional[DsaView]:
        """The DSA backend's view, or None when the running backend is not DSA."""
        return _dsa_view(self._backend)


class MegakernelBinding:
    """Built at install, before the KV pools exist; read at build or forward. Each
    source is sealed at the first read that finds it; ``assert_live`` (after the
    decode graphs are captured) raises once one was reallocated."""

    def __init__(self, *, model: torch.nn.Module, role: str = "target"):
        self.model = model
        self.role = role  # "target" or "draft"
        self._sealed: dict[str, tuple] = {}
        self._cache_sources: dict[int, tuple] = {}
        # (pool, req_pool) and their tensor identities
        self._hybrid_sources: Optional[tuple] = None
        self._hybrid_identity: Optional[tuple] = None
        # a sealed source assert_live does not re-read itself -> its re-read
        self._sources: dict[str, Callable[[], Any]] = {}
        self._dsa_backends: list[AttentionBackend] = []
        self._verify_backend = None
        self._verify_aux_width = 0
        self._verify_dtype = None
        self._verify_scratch_identity: Optional[tuple] = None
        self._verify_captures: dict[str, tuple[torch.Tensor, Callable]] = {}

    def forward_view(
        self, forward_batch: Any = None
    ) -> ForwardView | HybridForwardView:
        """The view of the forward running now (a target step or a draft step)."""
        # imported here: hybrid_linear_attn_backend imports model_runner, which
        # imports this module
        from sglang.srt.layers.attention.dsa_backend import DSAMetadata
        from sglang.srt.layers.attention.hybrid_linear_attn_backend import (
            HybridLinearAttnBackend,
        )

        backend = get_attn_backend()
        self._seal("kv_pool", backend.token_to_kv_pool)
        if forward_batch is not None and isinstance(backend, HybridLinearAttnBackend):
            from sglang.srt.layers.attention.trtllm_mla_backend import TRTLLMMLABackend

            full_backend = backend.full_attn_backend
            full = (
                full_backend.forward_decode_metadata
                if isinstance(full_backend, TRTLLMMLABackend)
                else full_backend.forward_metadata
            )
            linear = backend.linear_attn_backend.forward_metadata
            if isinstance(full, DSAMetadata):
                block_table = full.real_page_table
                lengths = full.cache_seqlens_int32
            else:
                block_table = full.block_kv_indices
                lengths = full.seq_lens_k
            q, scratch, aux = 1, None, None
            if forward_batch.forward_mode.is_target_verify():
                q, scratch, aux = self._verify_step(backend, forward_batch, full)
            return HybridForwardView(
                hybrid=HybridStepView(
                    mla=MlaStepView(
                        block_table=block_table,
                        sequence_lengths=lengths,
                        write_slots=forward_batch.out_cache_loc,
                        tokens_per_request=q,
                    ),
                    kda=KdaStepView(
                        state_indices=linear.mamba_cache_indices,
                        verify_scratch_indices=scratch,
                    ),
                    aux_hidden_states=aux,
                )
            )
        view = ForwardView(backend, self._seal_cache, forward_batch=forward_batch)
        dsa = view.dsa
        if dsa is not None:
            self._seal_dsa_buffers(backend, dsa)
        return view

    def prefill_view(self) -> ForwardView:
        """The view for an eager prefill step, without graph-static decode metadata."""
        return self.forward_view(forward_batch=None)

    def relayout_weights(self, specs: Sequence[WeightRelayout]) -> list[torch.Tensor]:
        """Per spec, a new [sum of rows, cols + row_pad] storage holding its parameters'
        rows in order, the pad zero, and each parameter rebound to its rows' first cols
        columns, so the model's own forward reads the same values. Only during the
        build, which precedes KV sizing and graph capture; once installed, online weight
        updates are refused, so the views stay the parameters. Refused under
        remote-instance weight transfer, which registers the parameters' addresses
        first. Moves one spec at a time, so the extra memory is one spec's storage;
        raises naming a parameter that cannot move."""
        if _installed(self.model) is not None:
            raise RuntimeError(
                "relayout_weights runs only while the megakernel builds, before it is "
                "installed"
            )
        if _weight_addresses_published(self.role):
            raise RuntimeError(
                "relayout_weights: remote-instance weight transfer registers parameter "
                "addresses before the build, and moved weights would leave them stale"
            )
        params = _relayout_params(self.model, specs)
        storages = []
        for spec in specs:
            moved = [params[name] for name in spec.params]
            cols = moved[0].shape[1]
            storage = moved[0].new_empty(
                (sum(param.shape[0] for param in moved), cols + spec.row_pad)
            )
            storage[:, cols:].zero_()
            row = 0
            for param in moved:
                rows = param.shape[0]
                storage[row : row + rows, :cols].copy_(param.data)
                param.data = storage[row : row + rows, :cols]
                row += rows
            storages.append(storage)
        return storages

    def preparation_view(self, model_runner: ModelRunner) -> PreparationView:
        view = self.pool_view(
            model_runner.token_to_kv_pool, model_runner.req_to_token_pool
        )
        if view.hybrid is not None and any(
            state.intermediate_ssm is not None
            for state in view.hybrid.kda.states.values()
        ):
            if any(
                state.intermediate_ssm is None
                for state in view.hybrid.kda.states.values()
            ):
                raise ValueError("megakernel verify state is incomplete")
            self._verify_backend = model_runner.attn_backend.linear_attn_backend
            self._check_verify_ownership()
            self._verify_aux_width = int(model_runner.get_aux_hidden_states_width())
            self._verify_dtype = model_runner.dtype
            indices = self._verify_backend.verify_intermediate_state_indices
            if (
                self._verify_aux_width <= 0
                or indices.dtype != torch.int32
                or indices.ndim != 1
            ):
                raise ValueError(
                    "megakernel verify needs auxiliary storage and int32 scratch rows"
                )
            self._verify_scratch_identity = _identity(indices)
        return view

    def _check_verify_ownership(self) -> None:
        if (
            pp_spec_stable_rows_enabled()
            or self._verify_backend.accept_count is not None
        ):
            raise ValueError(
                "megakernel hybrid verify does not support PP-stable rows or fused acceptance"
            )

    def _verify_step(self, backend, batch, full):
        linear = backend.linear_attn_backend
        if linear is not self._verify_backend or self._verify_aux_width <= 0:
            raise RuntimeError(
                "megakernel hybrid verify was not prepared for this backend"
            )
        self._check_verify_ownership()
        spec, metadata = batch.spec_info, linear.forward_metadata
        if (
            spec is None
            or spec.draft_token_num not in (4, 5, 6, 7, 8)
            or batch.ragged_verify_layout is not None
            or metadata.retrieve_parent_token is not None
        ):
            raise ValueError("megakernel hybrid verify requires uniform q4-8 metadata")
        q, requests = int(spec.draft_token_num), int(batch.batch_size)
        rows = requests * q
        if (
            batch.input_ids.shape != (rows,)
            or batch.out_cache_loc.shape != (rows,)
            or metadata.mamba_cache_indices.shape != (requests,)
            or full.seq_lens_k.shape != (requests,)
            or full.block_kv_indices.shape[0] != requests
            or metadata.query_start_loc is None
            or metadata.query_start_loc.shape != (requests + 1,)
        ):
            raise ValueError("megakernel hybrid verify request/token metadata differs")
        scratch = select_verify_intermediate_state_indices(
            linear.verify_intermediate_state_indices,
            batch.req_pool_indices,
            None,
            linear.req_to_token_pool.size,
        )[:requests]
        if scratch.shape != (requests,):
            raise ValueError("megakernel verify scratch table is too small")
        aux = batch.aux_hidden_states_buffer
        shape = (rows, self._verify_aux_width)
        capturing = torch.cuda.is_current_stream_capturing()
        if aux is None:
            if capturing:
                raise RuntimeError(
                    "megakernel capture requires the runner auxiliary buffer"
                )
            aux = torch.empty(
                shape, dtype=self._verify_dtype, device=batch.input_ids.device
            )
            batch.aux_hidden_states_buffer = aux
        if (
            aux.shape != shape
            or aux.dtype != self._verify_dtype
            or aux.device != batch.input_ids.device
            or not aux.is_contiguous()
        ):
            raise ValueError("megakernel verify auxiliary buffer layout differs")
        if capturing:
            # Retain each bucket's owners; switching metadata for another bucket
            # must not conceal replacement of a captured tensor.
            for name, tensor, current in (
                ("block_table", full.block_kv_indices, lambda: full.block_kv_indices),
                ("lengths", full.seq_lens_k, lambda: full.seq_lens_k),
                ("write_slots", batch.out_cache_loc, lambda: batch.out_cache_loc),
                (
                    "state_indices",
                    metadata.mamba_cache_indices,
                    lambda: metadata.mamba_cache_indices,
                ),
                ("aux", aux, lambda: batch.aux_hidden_states_buffer),
            ):
                key = f"q{q}/b{requests}/{name}"
                previous = self._verify_captures.get(key)
                if previous is not None and _identity(previous[0]) != _identity(tensor):
                    raise RuntimeError(f"megakernel captured verify {key} changed")
                self._verify_captures[key] = tensor, current
        return q, scratch, aux

    def check_capture_aux(self, runner) -> None:
        for name, (tensor, _) in self._verify_captures.items():
            if name.endswith("/aux"):
                owner = runner.buffers.aux_hidden_states
                if owner is None or _identity(owner[: tensor.shape[0]]) != _identity(
                    tensor
                ):
                    raise RuntimeError(
                        "megakernel captured auxiliary buffer differs from runner"
                    )

    def pool_view(self, pool: Any, req_pool: Any) -> PreparationView:
        from sglang.srt.mem_cache.memory_pool import HybridLinearKVPool

        if not (isinstance(pool, HybridLinearKVPool) and pool.use_mla):
            return PreparationView()
        full = pool.full_kv_pool
        mapping = dict(pool.full_attention_layer_id_mapping)
        mamba_mapping = dict(req_pool.mamba_map)
        caches = {
            layer: full.kv_buffer[index].view(-1, pool.page_size, full.kv_cache_dim)
            for layer, index in mapping.items()
        }
        states = {}
        for layer in mamba_mapping:
            states[layer] = _hybrid_kda_state(pool, layer)
        indexer = None
        if pool.use_dsa:
            indexer = IndexerPoolView(
                page_size=full.index_page_size,
                caches={
                    layer: full.get_index_k_with_scale_buffer(index)
                    for layer, index in mapping.items()
                },
            )
        hybrid = HybridPoolView(
            mla=MlaPoolView(
                reserved_capacity=full.size,
                serving_capacity=full.size,
                post_capture_active=full.post_capture_active,
                page_size=pool.page_size,
                logical_dtype_code=next(
                    code for code, dtype in _VIEW_DTYPES.items() if dtype == full.dtype
                ),
                storage_dtype_code=next(
                    code
                    for code, dtype in _VIEW_DTYPES.items()
                    if dtype == full.store_dtype
                ),
                layer_mapping=mapping,
                caches=caches,
            ),
            kda=KdaPoolView(
                capacity=req_pool.mamba_pool.size,
                layer_mapping=mamba_mapping,
                states=states,
            ),
            indexer=indexer,
        )
        self._hybrid_sources = pool, req_pool
        self._hybrid_identity = self._pool_identity(pool, req_pool)
        return PreparationView(hybrid=hybrid)

    @staticmethod
    def _pool_identity(pool: Any, req_pool: Any) -> tuple:
        full = pool.full_kv_pool
        tensors = list(full.kv_buffer)
        if pool.use_dsa:
            tensors.extend(full.index_k_with_scale_buffer)
        for layer in req_pool.mamba_map:
            state = _hybrid_kda_state(pool, layer)
            tensors.extend((*state.conv, state.temporal))
            tensors.extend(state.intermediate_conv_window)
            if state.intermediate_ssm is not None:
                tensors.append(state.intermediate_ssm)
        return tuple(_identity(tensor) for tensor in tensors)

    def finish_step(self, forward_batch: Any) -> None:
        # Prefix-cache snapshot; runs once every layer's state is final.
        from sglang.srt.layers.attention.hybrid_linear_attn_backend import (
            HybridLinearAttnBackend,
        )

        backend = get_attn_backend()
        if not isinstance(backend, HybridLinearAttnBackend):
            return
        linear = backend.linear_attn_backend
        req_pool = linear.req_to_token_pool
        last_layer = max(req_pool.mamba_map)
        state = linear.state_layer_cache(last_layer)
        linear.track_mamba_state_decode(
            forward_batch,
            state.conv[0],
            state.temporal,
            linear.forward_metadata.mamba_cache_indices,
            layer_id=last_layer,
        )

    def engram_history(self) -> Optional[torch.Tensor]:
        """The model's Engram hash history ``[slots + 1, width]`` int32, or None."""
        history = self._history()
        if history is None or history.shape[1] == 0:
            return None
        self._seal("engram_history", history)
        return history

    def engram_host_table(self, engram: torch.nn.Module) -> Any:
        """The host table of one of the model's Engram layers, or None."""
        return engram.embed.host_table

    def assert_live(self) -> None:
        if (
            self._hybrid_sources is not None
            and self._pool_identity(*self._hybrid_sources) != self._hybrid_identity
        ):
            raise RuntimeError("megakernel hybrid buffers changed after preparation")
        if self._verify_backend is not None:
            self._check_verify_ownership()
            if (
                _identity(self._verify_backend.verify_intermediate_state_indices)
                != self._verify_scratch_identity
            ):
                raise RuntimeError(
                    "megakernel verify scratch indices changed after preparation"
                )
        for name, (tensor, current) in self._verify_captures.items():
            if _identity(current()) != _identity(tensor):
                raise RuntimeError(f"megakernel captured verify {name} changed")
        current = {
            "kv_pool": self._current_pool,
            "engram_history": self._history,
            **self._sources,
        }
        for name, sealed in self._sealed.items():
            if _identity(current[name]()) != sealed:
                raise RuntimeError(
                    f"megakernel binding: {name} was reallocated after its first read"
                )

        for layer_id, identity in self._cache_sources.items():
            value = self._current_pool().get_key_buffer(layer_id)
            if _identity(value) != identity:
                raise RuntimeError(
                    f"megakernel binding: kv_cache[{layer_id}] was reallocated "
                    "after its first read"
                )

    def _seal_cache(self, layer_id: int, value: torch.Tensor) -> None:
        identity = _identity(value)
        if self._cache_sources.setdefault(layer_id, identity) != identity:
            raise RuntimeError(
                f"megakernel binding: kv_cache[{layer_id}] was reallocated "
                "after its first read"
            )

    def _seal(
        self, name: str, value: Any, current: Optional[Callable[[], Any]] = None
    ) -> None:
        self._sealed.setdefault(name, _identity(value))
        if current is not None:
            self._sources.setdefault(name, current)

    def _current_pool(self) -> Any:
        return get_attn_backend().token_to_kv_pool

    def _seal_dsa_buffers(self, backend: AttentionBackend, dsa: DsaView) -> None:
        # An EAGLE draft runs one DSA backend per step and one for draft extend,
        # each owning its KV counter; each backend's buffers are sealed by its index.
        index = next(
            (i for i, known in enumerate(self._dsa_backends) if known is backend), None
        )
        if index is None:
            index = len(self._dsa_backends)
            self._dsa_backends.append(backend)
        for name, buffer in _dsa_buffers(dsa).items():
            if buffer is not None:
                self._seal(
                    f"{name}[{index}]",
                    buffer,
                    lambda name=name: _dsa_buffers(dsa)[name],
                )

    def _history(self) -> Optional[torch.Tensor]:
        # only models with Engram layers have a hasher
        hasher = getattr(self.model, "engram_hasher", None)
        return None if hasher is None else hasher.history


def _weight_addresses_published(role: str) -> bool:
    """Whether remote-instance weight transfer may have registered this model's
    parameter addresses before the build: a transfer-engine seed, or a model loaded by
    remote_instance (ModelExpress registers the weights it loads in its own loader)."""
    cfg = get_model()
    load_format = get_spec().speculative_draft_load_format if role == "draft" else None
    return bool(cfg.remote_instance_weight_loader_start_seed_via_transfer_engine) or (
        (load_format or cfg.load_format) == "remote_instance"
    )


def _relayout_params(
    model: torch.nn.Module, specs: Sequence[WeightRelayout]
) -> dict[str, torch.nn.Parameter]:
    """The model's parameters by name, once every spec names movable ones: each named
    once, contiguous dense 2-D and non-empty, alone on its storage (not tied or a view
    of another), and alike in dtype, device and columns within its spec."""
    params: dict[str, torch.nn.Parameter] = {}
    on_storage: dict[int, set[str]] = {}
    for name, param in model.named_parameters(remove_duplicate=False):
        params[name] = param
        on_storage.setdefault(param.untyped_storage().data_ptr(), set()).add(name)
    seen: set[str] = set()
    for spec in specs:
        if not spec.params or spec.row_pad < 0:
            raise ValueError(f"weight relayout {spec}: no parameters or row_pad < 0")
        head = None
        for name in spec.params:
            param = params.get(name)
            if param is None:
                raise ValueError(f"weight relayout: {name} is not a parameter")
            if name in seen:
                raise ValueError(f"weight relayout: {name} is named more than once")
            seen.add(name)
            if (
                param.layout != torch.strided
                or param.dim() != 2
                or param.numel() == 0
                or not param.is_contiguous()
            ):
                raise ValueError(
                    f"weight relayout: {name} is not a contiguous dense non-empty 2-D "
                    f"tensor (shape {tuple(param.shape)}, strides {param.stride()})"
                )
            sharing = on_storage[param.untyped_storage().data_ptr()] - {name}
            if sharing:
                raise ValueError(
                    f"weight relayout: {name} shares its storage with {sorted(sharing)}"
                )
            head = param if head is None else head
            if (param.dtype, param.device, param.shape[1]) != (
                head.dtype,
                head.device,
                head.shape[1],
            ):
                raise ValueError(
                    f"weight relayout: {name} ({param.dtype}, {param.device}, "
                    f"{param.shape[1]} columns) differs from {spec.params[0]} "
                    f"({head.dtype}, {head.device}, {head.shape[1]} columns)"
                )
    return params


def _dsa_view(backend: Any) -> Optional[DsaView]:
    # only the DSA backend resolves a DSA decode implementation
    if getattr(backend, "dsa_decode_impl", None) is None:
        return None
    return DsaView(backend)


def _dsa_buffers(dsa: DsaView) -> dict[str, Optional[torch.Tensor]]:
    """The DSA backend's buffers a captured step reads by address, sealed per backend."""
    return {
        "dsa_workspace": dsa.workspace_buffer,
        "dsa_kv_counter": dsa.multi_ctas_kv_counter_buffer,
    }


def _hybrid_kda_state(pool: Any, layer: int) -> KdaStateView:
    from sglang.srt.mem_cache.kv.decl import STATE_PART
    from sglang.srt.mem_cache.memory_pool import MambaPool

    route = pool.layer_router.read(layer, STATE_PART)
    state = route.view.mamba2_layer_cache(route.view_layer_id)
    if not pool.use_dsa and (
        state.replayssm_d is not None or state.replayssm_rawv is not None
    ):
        raise ValueError("megakernel MLA/KDA state view does not support ReplaySSM")
    windows, checkpoints = (), None
    if isinstance(state, MambaPool.SpeculativeState):
        windows = tuple(state.intermediate_conv_window)
        checkpoints = state.intermediate_ssm
    return KdaStateView(tuple(state.conv), state.temporal, windows, checkpoints)


def _identity(value: Any) -> tuple:
    if isinstance(value, torch.Tensor):
        return (value.data_ptr(), tuple(value.shape), value.dtype, value.stride())
    return (id(value),)


PLUGIN_URL = "https://github.com/sgl-project/sgl-nvidia-mega"

# Leave time for peers to abort before the process watchdog fires.
MAX_DEADLINE_S, MIN_DEADLINE_S = 60.0, 5.0


def get_device_target(gpu_id: Optional[int] = None) -> Optional[str]:
    """Return the supplied CUDA device target, defaulting to the current device."""
    if not torch.cuda.is_available():
        return None
    props = torch.cuda.get_device_properties(gpu_id)
    return f"sm_{props.major}{props.minor}"


def deadline_s(watchdog_timeout: Optional[float]) -> float:
    """The deadline of every cross-GPU wait: half the watchdog, at most MAX_DEADLINE_S."""
    if not watchdog_timeout or watchdog_timeout <= 0:
        return MAX_DEADLINE_S
    return min(MAX_DEADLINE_S, 0.5 * float(watchdog_timeout))


# Reject active launch options unless the provider overrides that argument.
# Predicates preserve the launcher's unset and disabled values.
_DEFAULT_LAUNCH_REJECTIONS = {
    "pp_size": lambda value: value > 1,
    "nnodes": lambda value: value > 1,
    "attn_dp_size": lambda value: (value or 1) > 1,
    "ep_size": lambda value: (value or 1) > 1,
    "enable_eplb": bool,
    "attn_cp_size": lambda value: (value or 1) > 1,
    "dcp_size": lambda value: (value or 1) > 1,
    "enable_prefill_cp": bool,
    "speculative_algorithm": lambda value: value is not None,
    "enable_two_batch_overlap": bool,
    "enable_single_batch_overlap": bool,
    "enable_lora": bool,
    "lora_paths": bool,
    "disaggregation_mode": lambda value: (value or "null") != "null",
    "enable_return_routed_experts": bool,
    "enable_return_indexer_topk": bool,
    "enable_hierarchical_cache": bool,
    "disaggregation_decode_enable_offload_kvcache": bool,
    "enable_lmcache": bool,
    "enable_flexkv": bool,
    "enable_hisparse": bool,
    "enable_memory_saver": bool,
    "enable_weights_cpu_backup": bool,
    "cpu_offload_gb": lambda value: (value or 0) > 0,
    "offload_group_size": lambda value: (value or 0) > 0,
    "enable_torch_compile": bool,
    "enable_deterministic_inference": bool,
    "rl_on_policy_target": bool,
}


def _launch_arg_value(cfg: Any, arg: str) -> Any:
    value = getattr(cfg, arg)
    if arg == "enable_lora" and value is None and cfg.lora_paths:
        # Match the implicit enablement in check_lora_server_args.
        return True
    return value


def megakernel_launch_disable_reasons(cfg: Any, spec: MegakernelSpec) -> list[str]:
    """Check shared megakernel admission against the resolving config."""
    requires = spec.requires
    reasons = [
        f"{arg}={value!r} is in use and {spec.name} does not accept it"
        for arg, rejects in _DEFAULT_LAUNCH_REJECTIONS.items()
        if arg not in requires.server_args
        and rejects(value := _launch_arg_value(cfg, arg))
    ]
    if cfg.speculative_algorithm is not None and requires.ragged_verify_modes:
        mode = envs.SGLANG_RAGGED_VERIFY_MODE.get().lower()
        if mode not in requires.ragged_verify_modes:
            reasons.append(
                f"SGLANG_RAGGED_VERIFY_MODE={mode!r} is not one of "
                f"{sorted(requires.ragged_verify_modes)}"
            )
    return reasons


def plugin_reasons() -> list[str]:
    """Why the plugin that registers the specs will not load ([] when it will)."""
    if ENTRY_POINT not in {ep.name for ep in entry_points(group=GENERAL_PLUGINS_GROUP)}:
        return [
            f"the {ENTRY_POINT!r} plugin is not installed; install sgl-nvidia-mega "
            f"({PLUGIN_URL})"
        ]
    allowed = envs.SGLANG_PLUGINS.get()
    if allowed and ENTRY_POINT not in {x.strip() for x in allowed.split(",")}:
        return [f"SGLANG_PLUGINS={allowed!r} does not list the {ENTRY_POINT!r} plugin"]
    return []


def megakernel_disable_reasons(
    *, cfg: Any, hf_config: Any, isa: Optional[str]
) -> tuple[Optional[MegakernelSpec], list[str]]:
    """The spec for this model and every reason it cannot serve this configuration."""
    if isa is None:
        return None, ["no GPU is visible"]
    spec, why = find_spec(architectures=hf_config.architectures, isa=isa)
    if spec is None and not registered_architectures():
        # the plugin loader logs and skips a plugin that fails, so nothing registered
        why = (
            f"the {ENTRY_POINT!r} plugin is installed but registered no spec; see "
            "'Failed to load plugin' or 'Failed to execute general plugin' above"
        )
    if spec is None:
        return None, [why]
    req = spec.requires
    reasons = megakernel_launch_disable_reasons(cfg, spec)
    one_of = [
        ("tp_size", cfg.tp_size, req.tp_sizes),
        (
            "decode CUDA graphs",
            cfg.cuda_graph_config.decode.backend,
            req.decode_graph_backends,
        ),
    ] + [(arg, _launch_arg_value(cfg, arg), ok) for arg, ok in req.server_args.items()]
    exactly = [
        # another model's config may not have the field at all
        (f"config.{key}", getattr(hf_config, key, None), want)
        for key, want in req.hf_config.items()
    ] + [(name, getattr(envs, name).get(), want) for name, want in req.env.items()]
    reasons += [
        f"{what} {value!r} is not one of {sorted(map(str, allowed))}"
        for what, value, allowed in one_of
        if allowed and value not in allowed
    ]
    reasons += [
        f"{what} {value!r} is not {want!r}"
        for what, value, want in exactly
        if value != want
    ]
    watchdog = cfg.watchdog_timeout
    if watchdog and deadline_s(watchdog) < MIN_DEADLINE_S:
        reasons.append(
            f"--watchdog-timeout {watchdog:g} s leaves the waits a deadline under "
            f"{MIN_DEADLINE_S:g} s"
        )
    if spec.config_disable_reasons is not None:
        reasons += spec.config_disable_reasons(cfg, hf_config)
    return spec, reasons


def _dtype_reasons(spec: Optional[MegakernelSpec], model_config: Any) -> list[str]:
    # the resolved dtype, which the HF config alone does not give
    dtype = str(model_config.dtype).replace("torch.", "")
    if spec is None or not spec.requires.dtypes or dtype in spec.requires.dtypes:
        return []
    return [f"dtype {dtype!r} is not one of {sorted(spec.requires.dtypes)}"]


def set_flag_env(spec: Optional[MegakernelSpec]) -> list[str]:
    """Set each variable of FLAG_SETS_ENV that the spec requires and the user left
    unset to the spec's value; return their names."""
    if spec is None:
        return []
    names = [
        name
        for name in spec.requires.env
        if name in FLAG_SETS_ENV and not getattr(envs, name).is_set()
    ]
    for name in names:
        getattr(envs, name).set(spec.requires.env[name])
    return names


def handle_nvidia_megakernel(server_args: Any) -> None:
    """Resolution step: fail before the weights load when the flag cannot be served,
    listing every reason. The model processes, started after it, inherit what it sets
    for the spec (FLAG_SETS_ENV)."""
    cfg = resolving_view(server_args)
    if not cfg.enable_nvidia_megakernel:
        return
    archs = model_config_of(server_args).hf_config.architectures
    if msa_serves(archs) and not cfg.enable_amd_monokernel:
        return  # handle_monokernel checks the MSA plugin's spec
    env_set = []
    reasons = plugin_reasons()
    if not reasons:
        model_config = model_config_of(server_args)
        hf_config = model_config.hf_config
        target = get_device_target(cfg.base_gpu_id)
        selected, path, _ = find_spec_with_path(
            architectures=hf_config.architectures, isa=target
        )
        env_set = set_flag_env(selected)
        spec, reasons = megakernel_disable_reasons(
            cfg=cfg, hf_config=hf_config, isa=target
        )
        reasons += _dtype_reasons(spec, model_config)
    if cfg.enable_amd_monokernel:
        # both replace the model's forward, which would fail only after weights load
        reasons.append("--enable-amd-monokernel is also set; use one of the two")
    if reasons:
        # a refused setup leaves the environment as it was
        for name in env_set:
            getattr(envs, name).clear()
        raise ValueError(
            f"{FLAG} cannot run this setup:\n  - " + "\n  - ".join(reasons)
        )
    logger.warning("%s is experimental. Its kernels and coverage may change.", FLAG)
    server_args._nvidia_megakernel_provider = (path, spec.name, spec.api_version)
    logger.info("%s: %s on %s", FLAG, spec.name, target)
    for name in env_set:
        logger.info(
            "%s: set %s=%s for %s", FLAG, name, getattr(envs, name).get(), spec.name
        )


class _InstalledMegakernel(msgspec.Struct, frozen=True):
    built: BuiltMegakernel
    binding: Any
    prepare: Optional[Callable[[BuiltMegakernel, PreparationView], None]]
    # the TENSOR_ENTRY_KINDS adapter the build runs through, else None
    tensor_entry: Any = None
    # (request row, kv len) noted for SupportsPrefixReady, drained by the forward
    prefix_ready_queue: collections.deque = msgspec.field(
        default_factory=collections.deque
    )


def megakernel_enabled() -> bool:
    """Whether this server runs with --enable-nvidia-megakernel."""
    # the model loader also runs without a server's config (tools, unit tests)
    if not get_context().is_config_namespace_published("exec"):
        return False
    return get_exec().kernel.enable_nvidia_megakernel


def _kimi_build_widths(
    max_rows: int, tokens: int, architectures: Any, *, is_draft: bool
) -> tuple[int, ...]:
    """Omit unreachable q6 widths without changing eager or graph dispatch.

    Preparation precedes KV sizing. For ordinary TP8, the resolved request
    limit bounds the eventual pool, and unaligned graph buckets are clamped
    to that pool. Keep every intervening width for eager execution and buckets
    added during sizing. Unknown bounds or other layouts retain full preparation.
    """
    widths = tuple(range(tokens, max_rows + 1, tokens))
    if is_draft or tuple(architectures or ()) != ("KimiK3ForConditionalGeneration",):
        return widths
    from sglang.srt.layers.dp_attention import get_cuda_graph_batch_size_alignment

    config, parallel, disagg = get_spec(), get_parallel(), get_disagg()
    graph = get_exec().graph.cuda_graph_config
    request_limit = get_schedule().max_running_requests
    if (
        tokens == 6
        and config.speculative_algorithm == "DSPARK"
        and not config.speculative_adaptive
        and type(request_limit) is int
        and request_limit > 0
        and parallel.tp_size == 8
        and parallel.pp_size
        == parallel.dp_size
        == parallel.attn_cp_size
        == parallel.dcp_size
        == 1
        and disagg.disaggregation_mode == "null"
        and not disagg.enable_pd_role_switch
        and graph is not None
        and graph.decode.backend == Backend.FULL
        and get_cuda_graph_batch_size_alignment() == 1
    ):
        widths = tuple(range(tokens, min(max_rows, request_limit * tokens) + 1, tokens))
    # Every target rank participates, including ranks retaining full preparation.
    megakernel_agree(widths, what="Kimi preparation widths")
    return widths


def install_megakernel(
    *,
    model: torch.nn.Module,
    hf_config: PretrainedConfig,
    capture_tail_hooks: list[Callable[..., None]],
    is_draft: bool,
    launch_provider: tuple[str, str, int] | None = None,
) -> None:
    """Build the model's spec and install its forward; runs before KV cache sizing."""
    if not megakernel_enabled() or msa_serves(hf_config.architectures):
        return
    spec = _find_spec_on_every_rank(
        hf_config=hf_config, is_draft=is_draft, launch_provider=launch_provider
    )
    if spec is None:
        return
    # Argument resolution checks the target against launch settings. Installation
    # checks the selected provider against this worker and its loaded model.
    tokens = _tokens_per_request()
    tensor_verify = tokens > 1 and spec.tensor_verify_build is not None
    reasons = _requirement_reasons(spec=spec, hf_config=hf_config)
    # The draft's own forward serves a draft spec this server or GPU does not meet; all
    # ranks decline together, skipping the collectives below.
    if is_draft and (
        unmet := sorted(set().union(*_gather_tp(reasons + _residency_reasons(spec))))
    ):
        if get_parallel().tp_rank == 0:
            logger.info(
                "NVIDIA megakernel: %s does not serve this setup (%s); the draft "
                "keeps its own forward",
                spec.name,
                "; ".join(unmet),
            )
        return
    reasons += _layout_reasons()
    if not tensor_verify:
        reasons += _model_disable_reasons(spec=spec, model=model, hf_config=hf_config)
    _refuse(_gather_reasons(reasons))

    binding = _binding_class(hf_config.architectures, kind=spec.binding)(
        model=model, role="draft" if is_draft else "target"
    )
    context = BuildContext(
        widths=_kimi_build_widths(
            spec.max_rows, tokens, hf_config.architectures, is_draft=is_draft
        ),
        tokens_per_request=tokens,
        deadline_s=deadline_s(get_device().watchdog_timeout),
        binding=None if tokens > 1 and spec.tensor_verify_binding_kind else binding,
    )
    start, free_before = time.perf_counter(), torch.cuda.mem_get_info()[0]
    tensor_entry = None
    if tensor_verify:
        tensor_entry = _tensor_entry(spec.tensor_verify_binding_kind, binding)
        weights = tensor_entry.weights_view(
            int(get_model().context_length), query_width=tokens
        )
        built = spec.tensor_verify_build(weights, float(context.deadline_s))
    else:
        built = spec.build(model, hf_config, context)
    if tensor_entry is None and _decode_entry_kind(built):
        tensor_entry = _tensor_entry(built.tensor_binding_kind, binding)
    # Keep plugin resources outside the model's module/state tree.
    model.__dict__["_megakernel"] = _InstalledMegakernel(
        built=built, binding=binding, prepare=spec.prepare, tensor_entry=tensor_entry
    )
    _note_installed_hooks(built)
    # Different widths would leave ranks waiting in different collectives, and
    # different entries would run different code around them.
    megakernel_agree(tuple(built.widths), what=f"widths {spec.name} built")
    entries = _offered_entries(built)
    megakernel_agree(entries, what=f"entries {spec.name} offers")
    variants = _offered_graph_variants(built)
    megakernel_agree(
        sorted((runner, tuple(v.capture_labels)) for runner, v in variants.items()),
        what=f"graph variants {spec.name} offers",
    )
    _refuse(
        [
            f"graph_variants names {runner!r}, not a runner of "
            f"{list(GRAPH_VARIANT_RUNNERS)}"
            for runner in sorted(variants)
            if runner not in GRAPH_VARIANT_RUNNERS
        ]
    )
    if spec.max_rows > 0 and not built.widths:
        _refuse([f"{spec.name} built no width of {list(context.widths)}"])
    # Captured kernels keep state derived from the weights that updates cannot refresh.
    model._derived_weight_cache_error = (
        f"Online weight updates are not supported with {FLAG} ({spec.name})"
    )
    built_s = time.perf_counter() - start
    used_mib = (free_before - torch.cuda.mem_get_info()[0]) / 2**20
    if not built.widths:
        # A spec may cover no step while offering only draft-side entries.
        if built.draft_sampler is not None:
            offers = "draft sampler"
        elif entries:
            offers = "entries " + ", ".join(entries)
        else:
            offers = "no step and no draft sampler"
        logger.info("NVIDIA megakernel: %s: %s", spec.name, offers)
        return
    logger.info(
        "NVIDIA megakernel: active (%s: %s; widths %s; %s numerics; built in %.1f s, "
        "%.1f MiB; wait deadline %.0f s)",
        spec.name,
        built.summary(),
        list(built.widths),
        spec.numerics.kind.value,
        built_s,
        used_mib,
        context.deadline_s,
    )
    dispatch = _Dispatch(
        built=built,
        original=model.forward,
        binding=binding,
        tensor_entry=tensor_entry,
    )
    model.forward = dispatch.wrapped()
    if spec.prefill_graph:
        _install_prefill_body(model, spec=spec, dispatch=dispatch)
    if _decode_graphs_enabled():
        capture_tail_hooks.append(_CaptureCheck(spec=spec, dispatch=dispatch))


def _installed(model: Optional[torch.nn.Module]) -> Optional[_InstalledMegakernel]:
    return None if model is None else model.__dict__.get("_megakernel")


def built_megakernel(model: Optional[torch.nn.Module]) -> Optional[BuiltMegakernel]:
    """The object the spec built for this model, or None."""
    installed = _installed(model)
    return None if installed is None else installed.built


def prepare_megakernel(model_runner: ModelRunner) -> None:
    """Prepare installed plugin resources after model preparation, before capture."""
    installed = _installed(model_runner.model)
    if installed is not None and installed.prepare is not None:
        entry = installed.tensor_entry
        view = (
            installed.binding.preparation_view(model_runner)
            if entry is None
            else entry.pool_view(
                model_runner.token_to_kv_pool, model_runner.req_to_token_pool
            )
        )
        if isinstance(view, PreparationView) and not model_runner.is_draft_worker:
            dsv4 = _dsv4_pool_view(model_runner.token_to_kv_pool, installed.built)
            if dsv4 is not None:
                view = dataclasses.replace(view, dsv4=dsv4)
        installed.prepare(installed.built, view)
        _check_kv_side_rows(installed.built, view)
    own_state = megakernel_state(model_runner.model)
    if own_state is not None:
        model_runner.token_to_kv_pool_allocator.state.own_state = own_state


# Whether this process installed a target build that implements the protocol. The
# scheduler and runner hooks below return on it before reading any of their state, so
# native SGLang pays one lookup.
_INSTALLED_HOOKS = {"prefix_ready": False, "kv_side_rows": False}


def _note_installed_hooks(built: Any) -> None:
    if isinstance(built, SupportsPrefixReady):
        _INSTALLED_HOOKS["prefix_ready"] = True
    if isinstance(built, SupportsKvSideRows):
        _INSTALLED_HOOKS["kv_side_rows"] = True


def _reset_installed_hooks() -> None:
    """Tests: forget every installed build's hooks."""
    _INSTALLED_HOOKS.update(prefix_ready=False, kv_side_rows=False)


def megakernel_kv_side_rows(model: torch.nn.Module) -> Optional[SupportsKvSideRows]:
    """The installed build when it keeps KV side rows, else None."""
    if not _INSTALLED_HOOKS["kv_side_rows"]:
        return None
    built = built_megakernel(model)
    return built if isinstance(built, SupportsKvSideRows) else None


def _dsv4_pool_view(pool: Any, built: Any) -> Optional[Dsv4PoolView]:
    """The view of a DeepSeek-V4 family target pool, or None for another pool."""
    from sglang.srt.mem_cache.deepseek_v4_memory_pool import (
        DeepSeekV4TokenToKVPool,
    )

    if not isinstance(pool, DeepSeekV4TokenToKVPool):
        return None
    swa = pool.swa_kv_pool
    paged_swa = (
        swa is not None
        and pool.request_window is None
        and pool.swa_req_ring_size is None
        and not pool._unified_kv
        and not pool.uniform_fp8
    )
    stage = tuple(pool.stage_layer_ids)
    swa_layers = set(pool.swa_layer_ids()) if paged_swa else set()
    swa_buffers = {
        layer: swa.kv_buffer[pool._swa_local_layer_id(layer)]
        for layer in stage
        if layer in swa_layers
    }
    compressed = {r: p for r, p in pool.kv_pools.items() if p is not None}
    layer_source = {}
    for layer in stage:
        item = pool.layer_mapping[layer]
        layer_source[layer] = (
            None
            if item is None or item.compress_kv_pool is None
            else (item.compress_ratio, item.compress_layer_id)
        )
    view = Dsv4PoolView(
        kv_layout=pool.kv_layout.name,
        paged_swa=paged_swa,
        sliding_window=pool.sliding_window,
        swa_page_size=swa.page_size if paged_swa else 0,
        swa_buffers=MappingProxyType(swa_buffers),
        compressed_page_size=MappingProxyType(
            {r: p.page_size for r, p in compressed.items()}
        ),
        compressed_buffers=MappingProxyType(
            {r: tuple(p.kv_buffer) for r, p in compressed.items()}
        ),
        layer_source=MappingProxyType(layer_source),
        compress_ratios=MappingProxyType(
            {layer: pool.compression_ratios[layer] for layer in stage}
        ),
        translate_full_to_swa=pool.translate_loc_from_full_to_swa,
        side_bytes_charged=0,
    )
    if not isinstance(built, SupportsKvSideRows):
        return view
    return dataclasses.replace(view, side_bytes_charged=_side_bytes(view, built))


def _side_bytes(view: Dsv4PoolView, built: SupportsKvSideRows) -> int:
    """The build's declared side rows applied to the view's buffers: per SWA row of
    each layer, and per compressed row of each compressed pool buffer."""

    def row_bytes(ratio: int) -> tuple[int, int]:
        query = KvSideRowQuery(
            pool="dsv4",
            kv_layout=view.kv_layout,
            paged_swa=view.paged_swa,
            compress_ratio=ratio,
        )
        return tuple(map(int, built.kv_side_row_bytes(query)))

    total = 0
    for layer, buf in view.swa_buffers.items():
        total += row_bytes(view.compress_ratios[layer])[0] * (
            buf.shape[0] * view.swa_page_size
        )
    for ratio, bufs in view.compressed_buffers.items():
        page_size = view.compressed_page_size[ratio]
        total += row_bytes(ratio)[1] * sum(buf.shape[0] * page_size for buf in bufs)
    return total


def _check_kv_side_rows(built: Any, view: Any) -> None:
    if not isinstance(built, SupportsKvSideRows):
        return
    dsv4 = view.dsv4 if isinstance(view, PreparationView) else None
    charged = 0 if dsv4 is None else dsv4.side_bytes_charged
    allocated = int(built.kv_side_bytes_allocated)
    if allocated > charged:
        _refuse(
            [
                f"the megakernel allocated {allocated} bytes of KV side rows, more "
                f"than the {charged} its kv_side_row_bytes declared for this pool"
            ]
        )


def note_prefix_ready(scheduler: Any, reqs: Sequence[Any]) -> None:
    """The scheduler's join points (the PD decode prebuilt batch, the merge of a
    prefill into the running batch): these requests' KV rows [0, kv_len) were written
    outside the target build (a prefill, a PD transfer, a mixed chunk) and are in the
    pool now, kv_len = their input plus output length (or one more). Queued for the
    next target forward; returns at once unless an installed build implements
    SupportsPrefixReady."""
    if not _INSTALLED_HOOKS["prefix_ready"] or not reqs:
        return
    installed = _installed(scheduler.tp_worker.model_runner.model)
    if installed is None or not isinstance(installed.built, SupportsPrefixReady):
        return
    for req in reqs:
        row, n = req.kv.req_pool_idx, len(req.origin_input_ids) + len(req.output_ids)
        if row is not None and n > 0:
            installed.prefix_ready_queue.append((int(row), int(n)))


def drain_prefix_ready(model_runner: ModelRunner) -> None:
    """ModelRunner.forward, eager on the forward stream, outside every CUDA graph:
    hand the target build the requests noted since its last forward."""
    if not _INSTALLED_HOOKS["prefix_ready"]:
        return
    installed = _installed(model_runner.model)
    if installed is None or not installed.prefix_ready_queue:
        return
    if torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        return
    queue = installed.prefix_ready_queue
    items = [queue.popleft() for _ in range(len(queue))]
    installed.built.prefix_ready(
        [row for row, _ in items],
        [n for _, n in items],
        model_runner.req_to_token_pool.req_to_token,
    )


def megakernel_state(model: torch.nn.Module) -> Optional[SupportsStateSlotReset]:
    """The installed build when it keeps recurrent state of its own, else None."""
    built = built_megakernel(model)
    return built if isinstance(built, SupportsStateSlotReset) else None


def bind_speculative_runtime_hooks(
    model: torch.nn.Module,
    defaults: SpeculativeRuntimeHooks,
) -> SpeculativeRuntimeHooks:
    """Resolve the target-side speculative runtime hooks once, at binding.

    The caller's stock hooks are returned by identity when the runtime master
    switch is off or the built provider has no factory. Provider presence must agree
    across ranks before any rank can call it.
    """
    if not envs.SGLANG_ENABLE_NV_MEGA_RUNTIME_OPTIMIZATION.get():
        return defaults

    built = built_megakernel(model)
    factory = None if built is None else built.speculative_runtime_hooks
    megakernel_agree(
        factory is not None,
        what="speculative runtime hooks factory presence",
    )
    if factory is None:
        return defaults

    hooks = factory(defaults)
    if not isinstance(hooks, SpeculativeRuntimeHooks):
        raise TypeError(
            "speculative runtime hooks factory must return SpeculativeRuntimeHooks"
        )
    if not callable(hooks.local_keys):
        raise TypeError("local_keys must be callable")
    return hooks


def megakernel_agree(value: Any, *, what: str, group: Any = None) -> None:
    """Raise on every rank unless every rank of group (default: the TP group) holds
    the same value; ranks that differ would wait in different collectives."""
    values = _gather_tp(value, group=group)
    if any(v != value for v in values):
        raise RuntimeError(
            f"{FLAG}: the ranks' {what} differ: "
            + "; ".join(f"rank {rank}: {v}" for rank, v in enumerate(values))
        )


def megakernel_draft_sampler(draft_model: torch.nn.Module) -> Optional[Callable]:
    """The built draft spec's draft_sampler factory, or None for SGLang's proposal."""
    built = built_megakernel(draft_model)
    return None if built is None else built.draft_sampler


def megakernel_entry(model: torch.nn.Module, name: str) -> Optional[Callable]:
    """The offered entry, or None for SGLang's own path."""
    assert name in ENTRIES, name
    built = built_megakernel(model)
    return None if built is None else _entries(built)[name]


def megakernel_graph_variants(
    model: torch.nn.Module, runner: str, *, batch_sizes: Collection[int]
) -> Optional[AttentionGraphVariants]:
    """Return the variants captured for a runner's megakernel batch sizes."""
    assert runner in GRAPH_VARIANT_RUNNERS, runner
    variants = _offered_graph_variants(built_megakernel(model)).get(runner)
    if variants is None or not batch_sizes:
        return None
    logger.info(
        "NVIDIA megakernel: the %s graphs of batch sizes %s capture the attention "
        "variants %s",
        runner,
        sorted(batch_sizes),
        list(variants.capture_labels),
    )
    return variants


def megakernel_verify_variants(
    model: torch.nn.Module, *, capture_bs: Collection[int], tokens_per_request: int
) -> tuple[Optional[AttentionGraphVariants], Optional[frozenset[int]]]:
    """Return target-verify variants and the captured batch sizes that use them."""
    built = built_megakernel(model)
    if built is None:
        return None, None
    sizes = frozenset(
        bs for bs in capture_bs if bs * tokens_per_request in built.widths
    )
    variants = megakernel_graph_variants(model, "target_verify", batch_sizes=sizes)
    return (None, None) if variants is None else (variants, sizes)


def _entries(built: BuiltMegakernel) -> Mapping[str, Optional[Callable]]:
    return {
        "draft_sampler": built.draft_sampler,
        "draft_loop": built.draft_loop,
        "draft_extend": built.draft_extend,
        "begin_draft_round": built.begin_draft_round,
        "draft_step_fold": getattr(built, "draft_step_fold", None),  # optional
    }


def _offered_entries(built: BuiltMegakernel) -> tuple[str, ...]:
    return tuple(name for name, entry in _entries(built).items() if entry is not None)


def _offered_graph_variants(
    built: Optional[BuiltMegakernel],
) -> Mapping[str, AttentionGraphVariants]:
    return {} if built is None or built.graph_variants is None else built.graph_variants


# MegakernelSpec.binding -> the binding SGLang builds for that spec.
BINDING_KINDS: Mapping[str, type] = MappingProxyType(
    {"default": MegakernelBinding, "eagle_hybrid": EagleBinding}
)

# Tensor-entry kind (a spec's tensor_verify_binding_kind or a build's
# tensor_binding_kind) -> "module:class" of its host adapter, imported lazily.
TENSOR_ENTRY_KINDS: Mapping[int, str] = MappingProxyType(
    {
        31: "sglang.srt.kernel_plugins.nvidia.kimi_k31_verify_dsa_binding"
        ":K31SparseVerifyHostBinding",
        32: "sglang.srt.kernel_plugins.nvidia.kimi_k31_decode_binding"
        ":K31DecodeHostBinding",
    }
)


def _decode_entry_kind(built: BuiltMegakernel) -> int:
    return (
        built.tensor_binding_kind if isinstance(built, SupportsDecodeTensorEntry) else 0
    )


def _tensor_entry(kind: int, binding: MegakernelBinding) -> Any:
    if kind not in TENSOR_ENTRY_KINDS:
        raise ValueError(f"unknown megakernel tensor binding {kind}")
    module, name = TENSOR_ENTRY_KINDS[kind].split(":")
    return getattr(importlib.import_module(module), name)(binding)


def _binding_class(architectures: Optional[list[str]], kind: str = "") -> type:
    """Return the binding the spec names, else that of the first known architecture."""
    if kind:
        return BINDING_KINDS[kind]
    for arch in architectures or ():
        if arch in _BINDINGS:
            return _BINDINGS[arch]
    return MegakernelBinding


def _find_spec_on_every_rank(
    *,
    hf_config: PretrainedConfig,
    is_draft: bool,
    launch_provider: tuple[str, str, int] | None = None,
) -> Optional[MegakernelSpec]:
    """The spec every rank found; for a draft model, None when no rank has one
    registered; else raise on every rank."""
    archs = hf_config.architectures
    gpu_id = get_device().gpu_id
    target = get_device_target(gpu_id)
    spec, path, why = find_spec_with_path(architectures=archs, isa=target)
    identity = None if spec is None else (path, spec.name, spec.api_version)
    if (
        identity is not None
        and not is_draft
        and launch_provider not in (None, identity)
    ):
        why = (
            f"GPU {gpu_id} ({target}) selected {identity!r}, "
            f"but launch validated {launch_provider!r}"
        )
        identity = None
    # Ranks branch together; one skipping the collectives below would hang its peers.
    lookups = _gather_tp(
        (
            spec_registered(archs, target=target) or spec_registered(archs),
            why,
            identity,
        )
    )
    if not any(is_registered for is_registered, _, _ in lookups):
        if is_draft:
            # A draft model may have no registered spec.
            logger.info("NVIDIA megakernel: %s; %s keeps its own forward", why, archs)
            return None
        # resolution found the target's spec, so the plugin failed to load here
        _refuse(
            [
                f"{why} in the model workers, though argument resolution found it; "
                "see 'Failed to load plugin' or 'Failed to execute general plugin' "
                "above"
            ]
        )
    _refuse(
        [
            f"rank {rank}: {why}"
            for rank, (_, why, identity) in enumerate(lookups)
            if identity is None
        ]
    )
    if len({identity for *_, identity in lookups}) > 1:
        raise ValueError(
            f"{FLAG}: the ranks load different specs: "
            + "; ".join(f"rank {r}: {ident}" for r, (*_, ident) in enumerate(lookups))
        )
    return spec


def _requirement_reasons(
    *, spec: MegakernelSpec, hf_config: PretrainedConfig
) -> list[str]:
    """The spec's requirements this runner can check without the server arguments."""
    req, tp_size = spec.requires, get_parallel().tp_size
    reasons = []
    if spec.binding and spec.binding not in BINDING_KINDS:
        reasons.append(
            f"binding {spec.binding!r} is not one of {sorted(BINDING_KINDS)}"
        )
    # an empty set accepts any TP size, as at argument resolution
    if req.tp_sizes and tp_size not in req.tp_sizes:
        reasons.append(f"tp_size {tp_size} is not one of {sorted(req.tp_sizes)}")
    graph = get_exec().graph.cuda_graph_config
    backend = Backend.DISABLED if graph is None else graph.decode.backend
    if req.decode_graph_backends and backend not in req.decode_graph_backends:
        reasons.append(
            f"decode CUDA graphs {backend!r} are not one of "
            f"{sorted(req.decode_graph_backends)}"
        )
    exactly = [
        (f"config.{key}", getattr(hf_config, key, None), want)
        for key, want in req.hf_config.items()
    ] + [(name, getattr(envs, name).get(), want) for name, want in req.env.items()]
    reasons += [
        f"{what} {v!r} is not {want!r}" for what, v, want in exactly if v != want
    ]
    return reasons


def _layout_reasons() -> list[str]:
    """Pool layouts no megakernel can address, whichever steps or entries it
    offers: a target step reads the same pools as the draft entries."""
    if (
        get_memory().enable_unified_memory
        and get_exec().mamba.enable_linear_replayssm_spec
    ):
        # A megakernel addresses the ReplaySSM speculative ring by request slot and
        # its cursors with unit stride; unified memory keeps the ring in units of its
        # request sub-pool and the cursors strided inside each unit.
        return [
            "the ReplaySSM speculative ring of --enable-linear-replayssm-spec is "
            "not addressable under --enable-unified-memory"
        ]
    return []


def _model_disable_reasons(
    *, spec: MegakernelSpec, model: torch.nn.Module, hf_config: PretrainedConfig
) -> list[str]:
    """This rank's reasons the loaded model cannot run the spec."""
    reasons = []
    if spec.model_disable_reasons is not None:
        reasons += spec.model_disable_reasons(model, hf_config)
    if "forward" in model.__dict__:
        reasons.append("the model's forward is already replaced on this instance")
    return reasons + _residency_reasons(spec)


def _residency_reasons(spec: MegakernelSpec) -> list[str]:
    """This rank's GPU cannot keep the spec's persistent grids resident."""
    sms = torch.cuda.get_device_properties(get_device().gpu_id).multi_processor_count
    if sms < spec.requires.resident_blocks:
        return [
            f"partitioned GPUs: {sms} SMs, the persistent grids need "
            f"{spec.requires.resident_blocks}"
        ]
    return []


class _Dispatch:
    """The installed forward: covered steps run the built megakernel."""

    def __init__(
        self,
        *,
        built: BuiltMegakernel,
        original: Callable,
        binding: Any,
        tensor_entry: Any = None,
    ):
        # MegakernelBinding, or the model-specific binding in _BINDINGS.
        self.built, self.original, self.binding = built, original, binding
        self.tensor_entry = tensor_entry
        # batch size -> the step planned while capturing its decode graphs; plan reads
        # only the mode and rows, so every graph variant of a batch size plans alike
        self.captured: dict[int, Optional[Step]] = {}

    def wrapped(self) -> Callable:
        # Graph runners and supports_pp inspect the original forward's signature.
        @functools.wraps(self.original)
        def forward(input_ids, positions, forward_batch, *args, **kwargs):
            entry = self.tensor_entry
            if entry is None:
                step = self.built.plan(input_ids, forward_batch, *args, **kwargs)
            else:
                step = entry.plan(self.built, input_ids, forward_batch, *args, **kwargs)
            if torch.cuda.is_current_stream_capturing():
                self.captured[int(forward_batch.batch_size)] = step
            if step is None:
                return self.original(
                    input_ids, positions, forward_batch, *args, **kwargs
                )
            if entry is not None:
                return entry.forward(
                    self.built,
                    step,
                    input_ids,
                    positions,
                    forward_batch,
                    *args,
                    **kwargs,
                )
            view = (
                self.binding.prefill_view()
                if step.mode == "prefill"
                else self.binding.forward_view(forward_batch)
            )
            out = self.built.forward(
                msgspec.structs.replace(step, view=view),
                self.original,
                input_ids,
                positions,
                forward_batch,
                *args,
                **kwargs,
            )
            if step.mode == "decode" and isinstance(self.binding, MegakernelBinding):
                self.binding.finish_step(forward_batch)
            return out

        return forward

    def wrapped_body(self, original: Callable) -> Callable:
        # The prefill graph runner inspects the layer module's forward signature.
        @functools.wraps(original)
        def forward(input_ids, positions, forward_batch, *args, **kwargs):
            step = self.built.plan_body(input_ids, forward_batch, *args, **kwargs)
            if step is None:
                return original(input_ids, positions, forward_batch, *args, **kwargs)
            return self.built.forward_body(
                msgspec.structs.replace(step, view=self.binding.prefill_view()),
                original,
                input_ids,
                positions,
                forward_batch,
                *args,
                **kwargs,
            )

        return forward


def _install_prefill_body(
    model: torch.nn.Module, *, spec: MegakernelSpec, dispatch: _Dispatch
) -> None:
    """Route the layer module's forward, as the prefill graph runner resolves it."""
    from sglang.srt.model_executor.runner.prefill_cuda_graph_runner import (
        _resolve_transformer_layer_model,
        set_external_prefill_body,
    )

    if not isinstance(dispatch.built, SupportsPrefillBody):
        _refuse([f"{spec.name} sets prefill_graph without SupportsPrefillBody"])
    layer_model = _resolve_transformer_layer_model(model)
    layer_model.forward = dispatch.wrapped_body(layer_model.forward)
    set_external_prefill_body(model, dispatch.built)
    logger.info("NVIDIA megakernel: %s plans the prefill body", spec.name)


class _CaptureCheck:
    """Once every decode graph is captured, log the ones that run the megakernel and
    refuse a runner none of whose graphs do."""

    def __init__(self, *, spec: MegakernelSpec, dispatch: _Dispatch):
        self.spec, self.dispatch = spec, dispatch
        self.is_done = False

    def __call__(
        self,
        runner: DecodeCudaGraphRunner,
        out: Any,
        forward_batch: ForwardBatch,
        num_tokens: int,
    ) -> None:
        captured = self.dispatch.captured
        if self.is_done or not set(runner.capture_bs) <= set(captured):
            return
        self.is_done = True
        if isinstance(self.dispatch.binding, MegakernelBinding):
            self.dispatch.binding.check_capture_aux(runner)
        self.dispatch.binding.assert_live()
        routed = sorted(bs for bs, step in captured.items() if step is not None)
        if not routed:
            raise ValueError(
                f"{FLAG}: none of the {len(captured)} captured decode graphs "
                f"(batch sizes {sorted(captured)}) runs {self.spec.name}"
            )
        logger.info(
            "NVIDIA megakernel: %s runs the decode graphs of batch sizes %s (%d of "
            "%d); every other step runs the standard forward",
            self.spec.name,
            routed,
            len(routed),
            len(captured),
        )


def _tokens_per_request() -> int:
    """Tokens per request of this server's decode-phase steps."""
    spec_config = get_spec()
    if spec_config.speculative_algorithm is None:
        return 1
    return int(spec_config.speculative_num_draft_tokens or 1)


def _decode_graphs_enabled() -> bool:
    graph = get_exec().graph.cuda_graph_config
    return graph is not None and graph.decode.backend != Backend.DISABLED


def _gather_tp(obj: Any, group: Any = None) -> list[Any]:
    """Gather a value from every rank of group (default: TP) through its CPU group."""
    group = get_parallel().tp_group if group is None else group
    if group.world_size == 1:
        return [obj]
    out: list[Any] = [None] * group.world_size
    dist.all_gather_object(out, obj, group=group.cpu_group)
    return out


def _gather_reasons(reasons: list[str]) -> list[str]:
    return [
        f"rank {rank}: {reason}"
        for rank, rank_reasons in enumerate(_gather_tp(reasons))
        for reason in rank_reasons
    ]


def _refuse(reasons: list[str]) -> None:
    if reasons:
        raise ValueError(
            f"{FLAG} cannot run this setup:\n  - " + "\n  - ".join(reasons)
        )


def megakernel_tensor_graph_variants(
    model: torch.nn.Module, existing: Optional[AttentionGraphVariants]
) -> Optional[AttentionGraphVariants]:
    installed = _installed(model)
    entry = None if installed is None else installed.tensor_entry
    return (
        entry.graph_variants() if existing is None and entry is not None else existing
    )


def megakernel_can_run_graph(
    model: torch.nn.Module, forward_batch: ForwardBatch
) -> bool:
    installed = _installed(model)
    if (
        installed is None
        or installed.tensor_entry is None
        or not _decode_entry_kind(installed.built)
    ):
        return True
    return installed.tensor_entry.can_run_graph(installed.built, forward_batch)


def configure_megakernel_aux(model: torch.nn.Module, layer_ids: Any) -> None:
    installed = _installed(model)
    if installed is not None and installed.tensor_entry is not None:
        installed.tensor_entry.configure_aux(installed.built, layer_ids)
