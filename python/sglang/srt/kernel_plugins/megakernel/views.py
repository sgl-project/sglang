# SPDX-License-Identifier: Apache-2.0
"""Runtime views of model pools, attention metadata and individual steps."""

from __future__ import annotations

from dataclasses import dataclass
from typing import (
    TYPE_CHECKING,
    Any,
    Callable,
    Optional,
)

import msgspec
import torch

if TYPE_CHECKING:
    from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout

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
class PreparationView:
    hybrid: Optional[HybridPoolView] = None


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


def _dsa_view(backend: Any) -> Optional[DsaView]:
    # only the DSA backend resolves a DSA decode implementation
    if getattr(backend, "dsa_decode_impl", None) is None:
        return None
    return DsaView(backend)
