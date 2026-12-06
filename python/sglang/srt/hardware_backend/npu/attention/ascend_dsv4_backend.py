from __future__ import annotations

import copy
import functools
import logging
import math
from contextlib import contextmanager
from types import SimpleNamespace
from typing import TYPE_CHECKING, Optional

import torch
import torch.nn.functional as F
import torch_npu
from sgl_kernel_npu.operators import attention as npu_attention_ops
from sgl_kernel_npu.operators import indexer as npu_indexer_ops
from sgl_kernel_npu.operators import mem_cache as npu_cache_ops

from sglang.kernels.ops.attention.dsv4.attn_metadata_kernels import (
    late_layer_tail_layout,
)
from sglang.srt.environ import envs
from sglang.srt.hardware_backend.npu.attention.ascend_backend import (
    AscendAttnBackend,
    ForwardMetadata,
)
from sglang.srt.hardware_backend.npu.attention.dsv4_prefill_graph import (
    MAX_PREFILL_GRAPH_REQS,
    Dsv4PrefillGraphMetadata,
    Dsv41PrefillGraphMetadata,
)
from sglang.srt.hardware_backend.npu.dsv4.dsv4_rope import Dsv4NpuRoPE, rope_cos_sin
from sglang.srt.hardware_backend.npu.dsv4.npu_request_window import (
    NPURequestWindowController,
)
from sglang.srt.hardware_backend.npu.dsv4.ring_layout import (
    RingPageTableCache,
    ring_req_positions,
    ring_row_loc,
)
from sglang.srt.hardware_backend.npu.utils import is_npu_arch35
from sglang.srt.layers.attention.deepseek_v4_backend import (
    SWA_WINDOW,
    LateLayerTail,
    _tail_rows,
    late_layer_num_tokens,
    late_layer_whole_extend,
)
from sglang.srt.layers.cp.base import get_cp_strategy
from sglang.srt.layers.cp.utils import cp_materialize_global_token_order
from sglang.srt.model_executor.cuda_graph_config import (
    Backend,
    Phase,
    check_cuda_graph_backend,
)
from sglang.srt.model_executor.forward_batch_info import DSV4OutCacheLoc
from sglang.srt.model_executor.forward_context import get_attn_backend
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_exec, get_parallel
from sglang.srt.speculative.ragged_verify import (
    RaggedVerifyMode,
    read_ragged_verify_mode,
)
from sglang.srt.speculative.spec_info import SpecInputType
from sglang.srt.state_capturer.indexer_topk import maybe_capture_indexer_topk
from sglang.srt.utils.device import async_h2d

if TYPE_CHECKING:
    from sglang.srt.layers.radix_attention import RadixAttention
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch
    from sglang.srt.model_executor.model_runner import ModelRunner

logger = logging.getLogger(__name__)


# Ascend 950 kv-quant KV layout: nope is quantized in groups of 64 and the RoPE half is
# stored unquantized, so the kernels need both dimensions spelled out.
_NPU_ARCH35_KV_ROPE_HEAD_DIM = 64


def _sparse_attn_ops():
    """(metadata op, attention op) for the DSV4 shared-KV sparse attention."""
    if is_npu_arch35():
        return (
            npu_attention_ops.mixed_quant_sparse_flash_mla_metadata,
            npu_attention_ops.mixed_quant_sparse_flash_mla,
        )
    return (
        npu_attention_ops.sparse_flash_mla_metadata,
        npu_attention_ops.sparse_flash_mla,
    )


def _sparse_attn_kv_quant_kwargs() -> dict:
    """Extra kwargs the A5 kv-quant kernels need to interpret the KV layout."""
    if is_npu_arch35():
        return {
            "quant_mode": 1,
            "rope_head_dim": _NPU_ARCH35_KV_ROPE_HEAD_DIM,
        }
    return {}


@torch.no_grad()
def prewarm_dsv4_aicpu(attn_backend, device) -> None:
    """Initialize custom AiCPU after HCCL and before L3 Host memory registration."""
    # A single-token metadata request does not read or write KV cache pages.
    cu_q_cpu = torch.arange(2, dtype=torch.int32, device="cpu")
    kv_len_cpu = torch.ones(1, dtype=torch.int32, device="cpu")
    metadata = ForwardMetadata(
        actual_seq_lengths_q_pa=cu_q_cpu.to(device),
        actual_seq_lengths_q_pa_cpu=cu_q_cpu,
        actual_seq_lengths_kv=kv_len_cpu.to(device),
        seq_lens_cpu_int=kv_len_cpu,
    )
    metadata.ori_sparse_indices = None
    metadata.ori_topk_length = None
    metadata.ori_mask_mode = 4
    metadata.ori_win_left = attn_backend._dsv4_sliding_window_size - 1
    metadata.ori_win_right = 0
    previous_metadata = attn_backend.forward_metadata
    try:
        attn_backend.forward_metadata = metadata
        # Retain outputs until all C1/C4/C128 and indexer tasks have completed.
        metadata.kernel_metadata = attn_backend._kernel_metadata_from_parts(
            bs=1,
            actual_seq_lengths_q_pa=metadata.actual_seq_lengths_q_pa,
            actual_seq_lengths_kv=metadata.actual_seq_lengths_kv,
        )
        torch.npu.synchronize(device)
    finally:
        attn_backend.forward_metadata = previous_metadata


def _dspark_sparse_width(swa_window: int, block_size: int) -> int:
    """128-aligned width of the DSpark sparse-index rows."""
    return -(-(swa_window + block_size) // 128) * 128


def _seqused_kv_kwargs(
    seqused_kv: torch.Tensor,
    *,
    cmp_ratio: int,
    has_cmp_kv: bool,
) -> dict:
    """Map the shared per-batch KV length tensor to the op args."""
    kwargs = {"seqused_ori_kv": seqused_kv}
    if has_cmp_kv and cmp_ratio != 1:
        kwargs["seqused_cmp_kv"] = seqused_kv // cmp_ratio
        kwargs["cmp_residual_kv"] = seqused_kv % cmp_ratio
    return kwargs


def _seqused_q_kwargs(cu_seqlens_q: Optional[torch.Tensor]) -> dict:
    """Per-request q lengths for the sparse-attention ops."""
    if cu_seqlens_q is None:
        return {}
    return {"seqused_q": (cu_seqlens_q[1:] - cu_seqlens_q[:-1]).to(torch.int32)}


@functools.cache
def _ds41_ops():
    """Resolve the DSV4.1 DSL operator APIs (``_dsl`` suffix, sgl-kernel-npu
    #2fd12542) and the ops-transformer compressor wrapper (whose CANN backend is
    the vendored ds41 compressor). Both A5 attention paths use these operators."""
    from sgl_kernel_npu.operators.attention import compressor_v2
    from sgl_kernel_npu.operators.indexer import (
        indexer_prologue_k_dsl,
        quant_lightning_indexer_dsl,
        quant_lightning_indexer_metadata_dsl,
        quant_sparse_lightning_indexer_dsl,
        quant_sparse_lightning_indexer_metadata_dsl,
    )

    return SimpleNamespace(
        compressor=compressor_v2,
        indexer_prologue_k_dsl=indexer_prologue_k_dsl,
        quant_lightning_indexer_dsl=quant_lightning_indexer_dsl,
        quant_lightning_indexer_metadata_dsl=quant_lightning_indexer_metadata_dsl,
        quant_sparse_lightning_indexer_dsl=quant_sparse_lightning_indexer_dsl,
        quant_sparse_lightning_indexer_metadata_dsl=quant_sparse_lightning_indexer_metadata_dsl,
    )


@functools.cache
def _dsv41_mqsmla_ops():
    from sgl_kernel_npu.operators.attention import (
        mixed_quant_sparse_flash_mla_dsl,
        mixed_quant_sparse_flash_mla_metadata_dsl,
    )

    return SimpleNamespace(
        mixed_quant_sparse_flash_mla_dsl=mixed_quant_sparse_flash_mla_dsl,
        mixed_quant_sparse_flash_mla_metadata_dsl=mixed_quant_sparse_flash_mla_metadata_dsl,
    )


def _fused_metadata_ready(*tensors) -> bool:
    """Whether the fused metadata builders can take this call unchanged.

    The kernels address every buffer as dense rows, so a strided view or an
    unexpected dtype keeps the torch path rather than mis-addressing silently.
    """
    for tensor in tensors:
        if tensor is None:
            continue
        if not tensor.is_contiguous():
            return False
        if tensor.dtype not in (torch.bool, torch.int32, torch.int64):
            return False
    return True


def _dsv41_flashmla_failfast() -> None:
    """Fail fast when the FlashMLA attention stack is missing on A5.

    Workers using FlashMLA need flash_mla (the Ascend wheel
    built from DeepInfer's vendor/FlashMLA submodule with
    FLASH_MLA_BUILD_TARGET_PLATFORM=ASCEND) plus tilelang/tile_kernels (the
    vendored KV operators) are hard requirements.
    """
    missing = []
    for module in ("flash_mla", "tilelang", "tile_kernels"):
        from importlib.util import find_spec

        if find_spec(module) is None:
            missing.append(module)
    if missing:
        raise ImportError(
            "DeepSeek-V4.1 FlashMLA requires the vendored DeepInfer KV operators. Missing "
            f"module(s): {', '.join(missing)}. Install the flash_mla Ascend "
            "wheel (built from DeepInfer's vendor/FlashMLA submodule) and the "
            "tilelang / tile_kernels packages."  # noqa: E501
        )


@functools.cache
def _dsv41_a3_ops():
    """Use the paired BF16 A3 operators bundled by sgl-kernel-npu."""
    from sgl_kernel_npu.operators.attention import (
        sparse_flash_mla,
        sparse_flash_mla_metadata,
    )
    from sgl_kernel_npu.operators.indexer import (
        lightning_indexer_v2,
        sparse_lightning_indexer,
    )

    return SimpleNamespace(
        attention=sparse_flash_mla,
        metadata=sparse_flash_mla_metadata,
        indexer=lightning_indexer_v2,
        sparse_indexer=sparse_lightning_indexer,
    )


@functools.cache
def _dsv41_a3_compressor_kernel():
    from sgl_kernel_npu.operators.attention import compressor_v2

    return compressor_v2


@torch.library.custom_op("sglang::dsv41_a3_compressor", mutates_args=("state_cache",))
def _dsv41_a3_compressor(
    x: torch.Tensor,
    wkv: torch.Tensor,
    wgate: torch.Tensor,
    state_cache: torch.Tensor,
    state_block_table: torch.Tensor,
    cu_seqlens: torch.Tensor,
    seqused: torch.Tensor,
    start_pos: torch.Tensor,
    cmp_ratio: int,
) -> torch.Tensor:
    # Keep the cycle-bank mutation visible to graph tracing while using the
    # public sgl-kernel-npu entry point (including its input validation).
    return _dsv41_a3_compressor_kernel()(
        x,
        wkv,
        wgate,
        state_cache,
        cmp_ratio,
        state_block_table=state_block_table,
        cu_seqlens=cu_seqlens,
        seqused=seqused,
        start_pos=start_pos,
    )


@_dsv41_a3_compressor.register_fake
def _dsv41_a3_compressor_fake(
    x,
    wkv,
    wgate,
    state_cache,
    state_block_table,
    cu_seqlens,
    seqused,
    start_pos,
    cmp_ratio,
):
    rows = min(x.shape[0], x.shape[0] // cmp_ratio + cu_seqlens.shape[0] - 1)
    return x.new_empty((rows, wkv.shape[0]))


def _walsh_hadamard_matrix(n: int, dtype: torch.dtype, device) -> torch.Tensor:
    # n**-0.5 norm is baked in via the sqrt(2) division per doubling; _apply_hadamard is a plain matmul
    cache = _walsh_hadamard_matrix._cache
    key = (n, str(device))
    cached = cache.get(key)
    if cached is not None:
        return cached
    if not ((n & (n - 1) == 0) and (n > 0)):
        raise ValueError(f"n must be a positive power of 2, got {n}")
    had = torch.ones(1, 1, dtype=torch.bfloat16, device=device)
    while had.shape[0] != n:
        had = torch.cat((torch.cat([had, had], 1), torch.cat([had, -had], 1)), 0)
        had /= math.sqrt(2)
    had = had.contiguous()
    cache[key] = had
    return had


_walsh_hadamard_matrix._cache = {}


def _apply_hadamard(inp: torch.Tensor, hadamard_matrix: torch.Tensor) -> torch.Tensor:
    init_shape = inp.shape
    flat = inp.view(-1, hadamard_matrix.shape[0])
    return flat.matmul(hadamard_matrix).view(init_shape).to(torch.bfloat16)


def _build_explicit_state_block_table(
    *,
    compress_ratio: int,
    coff: int,
    state_pool,
    token_to_kv_pool,
    req_to_token: torch.Tensor,
    req_pool_indices: torch.Tensor,
    start_pos: torch.Tensor,
    cu_seqlens: torch.Tensor,
    seqused: torch.Tensor,
    max_input_capacity: int,
) -> torch.Tensor:
    """Map logical positions to state rows for the explicit cache_mode=2 ABI."""
    req_pool_indices = req_pool_indices.to(torch.int64)
    capacities = cu_seqlens[1:] - cu_seqlens[:-1]
    history_size = coff * compress_ratio
    width = history_size + max_input_capacity
    columns = torch.arange(width, dtype=torch.int64, device=req_to_token.device)
    positions = start_pos[:, None] - history_size + columns
    within_capacity = columns[None, :] < history_size + capacities[:, None]
    valid = (seqused[:, None] > 0) & within_capacity & (positions >= 0)

    if compress_ratio == 4:
        # Masked history/ragged columns are still indexed before torch.where.
        safe_positions = positions.clamp(0, req_to_token.shape[1] - 1)
        full_locs = req_to_token[req_pool_indices[:, None], safe_positions]
        swa_locs = token_to_kv_pool.translate_loc_from_full_to_swa(full_locs)
        state_locs = state_pool.translate_from_swa_loc_to_state_loc(swa_locs)
    else:
        state_locs = state_pool.translate_from_req_position_to_state_loc(
            req_pool_indices[:, None], positions
        )

    return torch.where(
        valid,
        state_locs.to(torch.int32),
        state_pool.dummy_state_loc,
    ).contiguous()


def _build_cycle_state_block_table(req_pool_indices: torch.Tensor) -> torch.Tensor:
    """C2 takes one cycle-bank ID per request, not an explicit per-token table."""
    if req_pool_indices.ndim != 1:
        raise ValueError(
            "C2 compressor requires a 1-D request-bank table, got "
            f"shape={tuple(req_pool_indices.shape)}"
        )
    return req_pool_indices.to(dtype=torch.int32).contiguous()


@functools.lru_cache(maxsize=1)
def _loc_pad_value() -> int:
    """Slot-map skip sentinel: mqsmla writers skip -1, legacy writers skip 0."""
    return -1 if is_npu_arch35() else 0


class CompressorAscendBackendMixin:
    def _dspark_ragged_verify_layout(self, forward_batch: ForwardBatch):
        if not self._is_dspark_algorithm:
            return None

        layout = forward_batch.ragged_verify_layout
        if layout is None:
            return None

        padded_bs = forward_batch.batch_size
        if layout.bs == padded_bs and layout.cap is not None:
            return layout

        spec_info = forward_batch.spec_info
        cached = getattr(spec_info, "_npu_ragged_verify_bucket_cache", None)
        if cached is not None and cached[0] is layout and cached[1] == padded_bs:
            return cached[2]

        padded = layout.padded_to_bucket(
            padded_bs=padded_bs,
            cap=spec_info.draft_token_num,
        )
        # Retain the source object so a recycled Python id cannot collide with
        # a later layout. A new source or padded geometry replaces the cache.
        setattr(
            spec_info,
            "_npu_ragged_verify_bucket_cache",
            (layout, padded_bs, padded),
        )
        return padded

    @staticmethod
    def _to_cpu_int_list(values) -> Optional[list[int]]:
        if values is None:
            return None
        if isinstance(values, torch.Tensor):
            values = values.cpu().tolist()
        return [int(v) for v in values]

    def _extend_prefix_lens_cpu(
        self, forward_batch: ForwardBatch
    ) -> Optional[list[int]]:
        prefix_lens = self._to_cpu_int_list(
            getattr(forward_batch, "extend_prefix_lens_cpu", None)
        )
        if prefix_lens is not None:
            return prefix_lens

        seq_lens = self._to_cpu_int_list(getattr(forward_batch, "seq_lens_cpu", None))
        extend_lens = self._to_cpu_int_list(
            getattr(forward_batch, "extend_seq_lens_cpu", None)
        )
        if seq_lens is None or extend_lens is None or len(seq_lens) != len(extend_lens):
            # Mirrorless extend: prefix lens live only on device.
            prefix_lens = getattr(forward_batch, "extend_prefix_lens", None)
            return self._to_cpu_int_list(prefix_lens)
        return [
            max(0, seq_len - extend_len)
            for seq_len, extend_len in zip(seq_lens, extend_lens)
        ]

    def _build_v4_compress_metadata(self, forward_batch: ForwardBatch) -> None:
        """V4 c4/c128 eager metadata: allocator-bundle locs, page tables and
        per-mode compression paddings."""
        fm = self.forward_metadata
        forward_mode = forward_batch.forward_mode
        is_decode = forward_mode.is_decode()
        is_verify = forward_mode.is_target_verify()
        _verify_compress = is_verify and bool(self._dsv4_compress_ratios)
        _seq_lens = forward_batch.seq_lens.to(torch.int32)
        ragged_layout = self._dspark_ragged_verify_layout(forward_batch)
        if _verify_compress:
            n_draft = int(forward_batch.spec_info.draft_token_num)
            _seq_lens = _seq_lens + (
                ragged_layout.verify_lens if ragged_layout is not None else n_draft
            )
        result = self._compute_compress_locs(
            pool=self.token_to_kv_pool,
            req_to_token=self.req_to_token,
            req_pool_indices=forward_batch.req_pool_indices,
            seq_lens=_seq_lens,
            out_cache_loc=forward_batch.out_cache_loc,
            is_decode=is_decode,
            bs=forward_batch.batch_size,
            device=forward_batch.seq_lens.device,
            req_to_token_pool=self.req_to_token_pool,
            out_cache_loc_dsv4=forward_batch.out_cache_loc_dsv4,
        )
        for k, v in result.items():
            setattr(fm, k, v)
        if is_decode:
            self._build_seq_metadata_decode(_seq_lens)
        if not is_decode:
            for ratio in self._dsv4_compress_ratios:
                if ratio in (4, 128):
                    if f"c{ratio}_loc" not in result:
                        setattr(fm, f"c{ratio}_loc", None)
            # Non-decode modes have no decode rows: clear the locs unless a
            # builder below fills them. Only plain extend runs the prefill
            # builder -- speculative modes may be graph-captured, and its
            # cu.cpu() host read must not run there.
            if forward_mode.is_extend_without_speculative():
                self._build_npu_compress_metadata_prefill(forward_batch)

        if _verify_compress:
            self._build_npu_compress_metadata_verify(forward_batch)

    def _build_npu_compress_metadata_prefill(self, forward_batch: ForwardBatch) -> None:
        # eager-only: prefill is never graph-captured, host reads (cu_cpu) are safe here
        fm = self.forward_metadata
        device = forward_batch.seq_lens.device
        positions = forward_batch.positions
        t = positions.shape[0]
        bs = forward_batch.batch_size
        cu_cpu, prefix_cpu = self._build_seq_metadata_prefill(forward_batch)
        ratio_lists: dict = {
            r: [] for r in self._dsv4_unique_compress_ratios if r in (4, 128)
        }
        for idx in range(bs):
            start = int(cu_cpu[idx])
            end = int(cu_cpu[idx + 1])
            if end == start:
                continue
            prefix = (
                int(prefix_cpu[idx])
                if prefix_cpu is not None and idx < len(prefix_cpu)
                else 0
            )
            total = prefix + (end - start)
            for ratio in ratio_lists:
                first_k = prefix // ratio
                last_k = total // ratio
                if last_k > first_k:
                    ratio_lists[ratio].append(
                        torch.arange(first_k, last_k, device=device, dtype=torch.int64)
                        * ratio
                    )

        for ratio in (4, 128):
            if ratio not in ratio_lists:
                continue
            padding_size = min(t, t // ratio + bs)
            padding = torch.zeros(padding_size, dtype=torch.int64, device=device)
            if ratio_lists[ratio]:
                cat = torch.cat(ratio_lists[ratio], dim=0).to(torch.int64)
                assert cat.numel() <= padding.numel(), (
                    f"positions_cmp_padding_c{ratio} overflow: "
                    f"{cat.numel()} > {padding.numel()}"
                )
                padding[: cat.shape[0]].copy_(cat)
            setattr(fm, f"positions_cmp_padding_c{ratio}", padding)

        # bundle out_c*_loc = the NEW c-pool slots allocated this extend (incremental),
        # densely packed in batch order to match cmp_kv. Valid under chunked prefill:
        # each chunk writes only the ratio-blocks it newly completed.
        bundle = forward_batch.out_cache_loc_dsv4
        for ratio in (4, 128):
            if ratio not in ratio_lists:
                continue
            bundle_loc = (
                (bundle.out_c4_loc if ratio == 4 else bundle.out_c128_loc)
                if bundle is not None
                else None
            )
            setattr(
                fm,
                f"c{ratio}_loc",
                bundle_loc.to(torch.int32) if bundle_loc is not None else None,
            )

    def _compute_compress_locs(
        self,
        *,
        pool,
        req_to_token: torch.Tensor,
        req_pool_indices: torch.Tensor,
        seq_lens: torch.Tensor,
        out_cache_loc: torch.Tensor,
        is_decode: bool,
        bs: int,
        device: torch.device,
        req_to_token_pool,
        out_cache_loc_dsv4,
        is_graph: bool = False,
        seq_lens_max_override: Optional[int] = None,
    ) -> dict:
        result: dict = {}
        req_pool = req_pool_indices
        req_pool_64 = req_pool.to(torch.int64)

        if seq_lens_max_override is not None:
            seq_lens_max = int(seq_lens_max_override)
        else:
            seq_lens_max = int(seq_lens.max().item()) if bs > 0 else 0
        for ratio in self._dsv4_unique_compress_ratios:
            if ratio not in (4, 128):
                continue
            bundle_loc = None

            if is_decode:
                # bundle_loc and cmp_kv are both densely packed in batch order, so
                # write them densely; indexing by batch slot would misalign them.
                if out_cache_loc_dsv4 is not None:
                    bundle_loc = (
                        out_cache_loc_dsv4.out_c4_loc
                        if ratio == 4
                        else out_cache_loc_dsv4.out_c128_loc
                    )

                compress_out_loc = torch.full(
                    (bs,),
                    _loc_pad_value(),
                    dtype=torch.int32,
                    device=device,
                )
                if bundle_loc is not None:
                    n_compress = bundle_loc.numel()
                    if n_compress > 0:
                        compress_out_loc[:n_compress] = bundle_loc.to(torch.int32)
                result[f"c{ratio}_loc"] = compress_out_loc

            # graph: keep shape aligned with the preallocated buffer; eager: clamp >=1 so kernels see a column
            if is_graph:
                n_c_tokens = seq_lens_max // ratio
            else:
                n_c_tokens = max(1, seq_lens_max // ratio)
            if ratio == 4:
                col_idx = torch.arange(
                    0,
                    n_c_tokens * ratio,
                    self.page_size,
                    device=req_to_token.device,
                )
                slots = torch.index_select(
                    torch.index_select(req_to_token, 1, col_idx), 0, req_pool_64
                )
                c_page_table = (slots // self.page_size).to(torch.int32)
            else:
                c128_page_size = req_to_token_pool.c128_page_size
                n_groups = (n_c_tokens + c128_page_size - 1) // c128_page_size
                c_page_table = req_to_token_pool.req_to_c128_sidecar[
                    req_pool_64, :n_groups
                ].to(torch.int32)
            result[f"c{ratio}_page_table"] = c_page_table

        if is_decode:
            valid = seq_lens > 0
            positions_last = torch.clamp(seq_lens - 1, min=0)
            for ratio in self._dsv4_unique_compress_ratios:
                if ratio not in (4, 128):
                    continue
                padding_size = min(bs, bs // ratio + bs)
                should_compress = ((seq_lens % ratio) == 0) & valid
                padding = torch.zeros(padding_size, dtype=torch.int64, device=device)
                # Async static-shape compact: the boolean-indexed output's
                # dynamic shape (numel()/slicing) would force a D2H sync per
                # decode step.
                self._stable_compact_1d(
                    padding,
                    positions_last.to(torch.int64) + (1 - ratio),
                    should_compress,
                )
                result[f"positions_cmp_padding_c{ratio}"] = padding

        return result

    def forward_core_compressor(
        self,
        x: torch.Tensor,
        forward_batch: ForwardBatch,
        layer_id: int,
        compressor,
    ) -> None:
        if forward_batch.forward_mode.is_idle():
            return
        # The compressor reads the per-forward compress metadata
        # (start_pos/seqused/positions_cmp_padding/c*_loc); join it here so
        # callers that skip the indexer still see the side-stream build.
        self._join_metadata_stream()
        compressor(x, forward_batch)

    # The NPU fused compressor writes c4/indexer payloads identically.
    forward_indexer_compressor = forward_core_compressor

    def forward_compress(
        self,
        compressor,
        x: torch.Tensor,
        forward_batch: ForwardBatch,
    ) -> None:

        # Direct entry (some callers bypass forward_core_compressor).
        self._join_metadata_stream()
        ratio = compressor.ratio
        coff = 1 + int(compressor.overlap)
        device = x.device
        self._ensure_compressor_hadamard(compressor, device)
        self._ensure_fused_caches(compressor)

        fm = self.forward_metadata
        pool = self.token_to_kv_pool
        state_pool = pool._get_state_pool(compressor.layer_id, compressor.is_in_indexer)
        state_cache = state_pool.state_cache_3d
        # The V4 compressor op (upstream ABI) consumes the explicit per-token
        # location table on every arch. Only V4.1's ds41.compressor uses the
        # cycle request-bank table, and it reads fm.dsv4_cycle_state_block_table
        # directly (see _low_ratio_compress).
        table_cache = fm.dsv4_explicit_state_block_tables
        if ratio not in table_cache:
            table_cache[ratio] = _build_explicit_state_block_table(
                compress_ratio=ratio,
                coff=coff,
                state_pool=state_pool,
                token_to_kv_pool=pool,
                req_to_token=self.req_to_token,
                req_pool_indices=forward_batch.req_pool_indices,
                start_pos=fm.start_pos,
                cu_seqlens=fm.actual_seq_lengths_q_pa,
                seqused=fm.seqused,
                max_input_capacity=fm.dsv4_max_input_capacity,
            )
        state_block_table = table_cache[ratio]

        cos, sin = Dsv4NpuRoPE.for_freqs(
            compressor.freqs_cis, getattr(compressor, "rotary_emb", None)
        ).get_cos_sin(
            getattr(fm, f"positions_cmp_padding_c{ratio}"),
            torch.float32,
            view_4d=False,
            allow_build=False,
        )

        cmp_kv = npu_attention_ops.compressor(
            x,
            compressor._fused_wkv_w,
            compressor._fused_wgate_w,
            state_cache,
            compressor.ape,
            compressor._fused_norm_weight_fp32,
            rope_sin=sin,
            rope_cos=cos,
            rope_head_dim=compressor.rope_head_dim,
            cmp_ratio=ratio,
            state_block_table=state_block_table,
            cu_seqlens=fm.actual_seq_lengths_q_pa,
            seqused=fm.seqused,
            start_pos=fm.start_pos,
            coff=coff,
            norm_eps=compressor.norm.variance_epsilon,
            rotary_mode=2,
            cache_mode=2,
        )

        # prefill output may be padded; trim to loc length
        loc = getattr(fm, f"c{ratio}_loc", None)
        is_prefill = (
            forward_batch.forward_mode.is_prefill()
            and not forward_batch.forward_mode.is_target_verify()
        )
        if loc is not None:
            if is_prefill and loc.numel() < cmp_kv.shape[0]:
                cmp_kv = cmp_kv[: loc.numel()]
            elif loc.numel() != cmp_kv.shape[0]:
                raise RuntimeError(
                    "DSV4 NPU fused compressor loc/kv length mismatch before "
                    f"epilog: mode={forward_batch.forward_mode}, ratio={ratio}, "
                    f"loc={loc.numel()}, kv={cmp_kv.shape[0]}"
                )

        if self.graph_mode or cmp_kv.shape[0] > 0:
            if compressor.rotate:
                cmp_kv = _apply_hadamard(cmp_kv, compressor.hadamard_matrix)
            self._compressor_epilog_npu(compressor, cmp_kv, forward_batch)

    def _ensure_compressor_hadamard(self, compressor, device: torch.device) -> None:
        if getattr(compressor, "hadamard_matrix", None) is None:
            H = _walsh_hadamard_matrix(compressor.head_dim, torch.float32, device)
            compressor.register_buffer("hadamard_matrix", H, persistent=False)

    def _ensure_fused_caches(self, compressor) -> None:
        if getattr(compressor, "_fused_wkv_w", None) is not None:
            return
        coff = 1 + int(compressor.overlap)
        split = coff * compressor.head_dim
        w = compressor.wkv_gate.weight
        assert w.shape[0] == 2 * split, (
            f"wkv_gate.weight rows={w.shape[0]} != 2*coff*head_dim={2 * split}"
        )
        compressor._fused_wkv_w = w[:split]
        compressor._fused_wgate_w = w[split:]
        compressor._fused_norm_weight_fp32 = compressor.norm.weight.to(torch.float32)

    def _compressor_epilog_npu(
        self,
        compressor,
        kv: torch.Tensor,
        forward_batch: ForwardBatch,
        override_loc: Optional[torch.Tensor] = None,
    ) -> None:
        kv_scale: Optional[torch.Tensor] = None
        li_kv_dtype = getattr(compressor, "li_kv_dtype", "bf16")
        # A5 quantizes and scatters in one fused kernel, so the dequant scale is
        # produced inside indexer_quant_cache rather than here.
        fused_fp8_indexer_write = li_kv_dtype == "float8" and compressor.is_in_indexer
        if li_kv_dtype == "int8" and compressor.is_in_indexer:
            kv, kv_scale = torch_npu.npu_dynamic_quant(kv)
            kv_scale = kv_scale.to(torch.float16)

        if override_loc is not None:
            loc = override_loc
        else:
            backend_fm = self.forward_metadata
            loc = backend_fm.c4_loc if compressor.ratio == 4 else backend_fm.c128_loc
        if loc is not None:
            if loc.numel() != kv.shape[0]:
                raise RuntimeError(
                    "DSV4 NPU fused compressor epilog loc/kv length mismatch: "
                    f"mode={forward_batch.forward_mode}, "
                    f"ratio={compressor.ratio}, loc={loc.numel()}, kv={kv.shape[0]}"
                )
            if forward_batch.forward_mode.is_target_verify():
                # mqsmla pads the slot map with -1; slot 0 is a real slot.
                valid = loc >= 0 if is_npu_arch35() else loc != 0
                if self.graph_mode:
                    kv_mask = valid.to(kv.dtype).view(
                        valid.shape[0], *([1] * (kv.dim() - 1))
                    )
                    kv = kv * kv_mask
                    if kv_scale is not None:
                        scale_mask = valid.to(kv_scale.dtype).view(
                            valid.shape[0], *([1] * (kv_scale.dim() - 1))
                        )
                        kv_scale = kv_scale * scale_mask
                else:
                    loc = loc[valid]
                    kv = kv[valid]
                    if kv_scale is not None:
                        kv_scale = kv_scale[valid]

        # Eager verify keeps no row when no request completed a compression block
        # this step (loc is then all-zero, the skip sentinel), and prefill can hand
        # us an empty chunk. Nothing to write: the pre-Ascend 950 scatter treated that as a
        # no-op, while both Ascend 950 fused epilog kernels reject a zero-row input. Unlike
        # the `loc is None` check below (missing metadata = a bug), an empty write is
        # a legitimate step outcome. Static shape read, so graph capture is unaffected.
        if kv.shape[0] == 0:
            return

        if fused_fp8_indexer_write:
            if loc is None:
                raise RuntimeError(
                    "DSV4 Ascend 950 fused indexer epilog needs a slot mapping, but "
                    f"loc is None (mode={forward_batch.forward_mode}, "
                    f"ratio={compressor.ratio}). Writing nothing here would "
                    "leave the indexer KV cache stale."
                )
            # Fused epilog: fp8 per-token quant with an fp32 scale.
            npu_cache_ops.indexer_quant_cache(
                self.token_to_kv_pool.get_compress_buffer(compressor.layer_id, True),
                self.token_to_kv_pool.get_compress_dequant_scale_buffer(
                    compressor.layer_id, True
                ),
                kv,
                loc.to(torch.int32),
                quant_mode="fp8",
            )
            return

        self.token_to_kv_pool.set_compress_buffer(
            compressor.layer_id,
            loc,
            kv,
            kv_scale,
            compressor.is_in_indexer,
        )

    # ---- V4 verify rows (c4/c128 only; V4.1 plans its own) ------------------
    def _build_npu_compress_metadata_verify(self, forward_batch: ForwardBatch) -> None:
        fm = self.forward_metadata
        device = forward_batch.seq_lens.device
        positions = forward_batch.positions
        t = positions.shape[0]
        bs = forward_batch.batch_size
        ragged_layout = self._dspark_ragged_verify_layout(forward_batch)
        n_draft = int(forward_batch.spec_info.draft_token_num)
        # The parent backend normalizes this to final KV lengths for every
        # algorithm: it adds n_draft for EAGLE/NGRAM, while DSpark/DFLASH
        # already pass expanded lengths and are not incremented again.
        verify_seq_lens_cpu = fm.seq_lens_cpu_int[:bs]
        if ragged_layout is not None:
            verify_lens_cpu = ragged_layout.verify_lens.to("cpu").to(torch.int64)
            live_seq_lens_cpu = forward_batch.spec_info.live_seq_lens_cpu.to(
                torch.int64
            ).flatten()[:bs]
            live_seq_lens_cpu = F.pad(
                live_seq_lens_cpu,
                (0, bs - live_seq_lens_cpu.numel()),
            )
            verify_seq_lens_cpu = live_seq_lens_cpu + verify_lens_cpu

        padding_sizes = {}
        for ratio in (4, 128):
            if ratio not in self._dsv4_compress_ratios:
                continue
            padding_size = max(1, min(t, t // ratio + bs))
            padding_sizes[ratio] = padding_size
            padding = torch.zeros(padding_size, dtype=torch.int64, device=device)
            if ragged_layout is None:
                self._fill_verify_positions_cmp_padding_one(
                    positions, padding, ratio, verify_seq_lens_cpu, n_draft=n_draft
                )
            else:
                self._fill_ragged_verify_positions_cmp_padding_one(
                    positions=positions,
                    dst=padding,
                    ratio=ratio,
                    final_seq_lens_cpu=verify_seq_lens_cpu,
                    verify_lens_cpu=verify_lens_cpu,
                )
            setattr(fm, f"positions_cmp_padding_c{ratio}", padding)
        self._build_seq_metadata_verify(forward_batch)
        _bundle = getattr(forward_batch, "out_cache_loc_dsv4", None)
        if _bundle is not None:
            for ratio in self._dsv4_unique_compress_ratios:
                if ratio not in (4, 128):
                    continue
                bl = _bundle.out_c4_loc if ratio == 4 else _bundle.out_c128_loc
                if bl is None:
                    loc = None
                else:
                    padding_size = padding_sizes[ratio]
                    loc = torch.full(
                        (padding_size,),
                        _loc_pad_value(),
                        dtype=torch.int32,
                        device=device,
                    )
                    if bl.numel() > 0:
                        assert bl.numel() <= padding_size, (
                            f"verify c{ratio}_loc overflow: "
                            f"{bl.numel()} > {padding_size}"
                        )
                        loc[: bl.numel()].copy_(bl.to(torch.int32))
                setattr(fm, f"c{ratio}_loc", loc)

    def _fill_ragged_verify_positions_cmp_padding_one(
        self,
        *,
        positions: torch.Tensor,
        dst: torch.Tensor,
        ratio: int,
        final_seq_lens_cpu: torch.Tensor,
        verify_lens_cpu: torch.Tensor,
    ) -> None:
        """Select packed verify rows that complete a compressed block.

        Compact verify stores a variable number of consecutive rows for each
        request, so the uniform ``request_id * n_draft`` mapping cannot be
        used. Build flattened row indices from each request's verify length
        and gather the corresponding position values into the fixed graph
        metadata buffer.
        """
        dst.zero_()
        if ratio not in self._dsv4_compress_ratios or positions.numel() == 0:
            return
        # Device inputs (mirrorless replay) are tolerated; tolist() needs host values.
        final_seq_lens_cpu = final_seq_lens_cpu.cpu()
        verify_lens_cpu = verify_lens_cpu.cpu()

        indices: list[torch.Tensor] = []
        row_offset = 0
        for final_len, verify_len in zip(
            final_seq_lens_cpu.tolist(), verify_lens_cpu.tolist()
        ):
            verify_len = int(verify_len)
            if verify_len <= 0:
                continue

            # Position zero completes sequence length one. Convert the final
            # sequence length back to the sequence-number range represented by
            # this request's packed verify rows.
            first_seq_number = int(final_len) - verify_len + 1
            seq_numbers = torch.arange(
                first_seq_number,
                first_seq_number + verify_len,
                dtype=torch.int64,
            )
            local = torch.nonzero(seq_numbers % ratio == 0, as_tuple=False).flatten()
            if local.numel() > 0:
                indices.append(local + row_offset)
            row_offset += verify_len

        if not indices:
            return
        gather = torch.cat(indices)[: dst.numel()].to(device=positions.device)
        dst[: gather.numel()].copy_(torch.gather(positions, 0, gather))

    def _fill_verify_positions_cmp_padding_one(
        self,
        positions: torch.Tensor,
        dst: torch.Tensor,
        ratio: int,
        seq_lens_cpu: torch.Tensor,
        n_draft: int,
    ) -> None:
        dst.zero_()
        if ratio not in self._dsv4_compress_ratios or positions.numel() == 0:
            return

        n_draft = int(n_draft)
        request_num = positions.shape[0] // n_draft
        if request_num == 0:
            return
        seq_lens_cpu = seq_lens_cpu[:request_num]
        if seq_lens_cpu.device.type != "cpu":
            seq_lens_cpu = seq_lens_cpu.cpu()

        start_positions = seq_lens_cpu - n_draft + 1
        abs_positions = start_positions.view(-1, 1) + torch.arange(
            n_draft, dtype=start_positions.dtype
        ).view(1, -1)
        boundary_mask = (abs_positions % ratio == 0) & (seq_lens_cpu.view(-1, 1) > 0)
        indices = torch.nonzero(boundary_mask.flatten(), as_tuple=False).flatten()

        if indices.numel() == 0:
            return
        # This tiny H2D copy runs on the verify metadata path. Keep it blocking:
        # on NPU, a non-blocking copy from a short-lived pinned CPU tensor can
        # surface later as an unrelated CopyKernel stream failure.
        indices = indices[: dst.numel()].to(device=positions.device)
        # ``indices`` selects the final token of each newly completed group.
        # The compressed KV applies RoPE at the group's first token, matching
        # the decode path and ``comp_pos = (position // ratio) * ratio``.
        compressed_positions = torch.gather(positions, 0, indices) + (1 - ratio)
        dst[: indices.numel()].copy_(compressed_positions)

    def _fill_verify_positions_cmp_padding_one_device(
        self,
        positions: torch.Tensor,
        dst: torch.Tensor,
        ratio: int,
        live_seq_lens: torch.Tensor,
        n_draft: int,
    ) -> None:
        """Device-only fixed-shape equivalent of the eager CPU reference path."""
        if ratio not in self._dsv4_compress_ratios or positions.numel() == 0:
            dst.zero_()
            return

        n_draft = int(n_draft)
        request_num = positions.shape[0] // n_draft
        if request_num == 0:
            dst.zero_()
            return
        if live_seq_lens.device != positions.device:
            raise ValueError(
                "device verify compression metadata requires live_seq_lens and "
                "positions on the same device"
            )

        live_seq_lens = live_seq_lens[:request_num]
        token_offsets = torch.arange(
            1,
            n_draft + 1,
            dtype=live_seq_lens.dtype,
            device=live_seq_lens.device,
        )
        absolute_lengths = live_seq_lens.view(-1, 1) + token_offsets.view(1, -1)
        boundary_mask = ((absolute_lengths % ratio) == 0) & (
            live_seq_lens.view(-1, 1) > 0
        )
        # Match the CPU reference exactly: select the boundary token from the
        # request-major positions array, then move RoPE to the group's first token.
        values = positions[: request_num * n_draft].reshape(-1) + (1 - ratio)
        self._stable_compact_1d(dst, values, boundary_mask.reshape(-1))

    # ---- V4 host mirrors and graph replay refresh ------------------------------
    #
    # Everything in this section consumes the ctx.v4 host mirrors
    # (seq_lens_cpu_int, the live/final/verify length mirrors) that only the
    # c4/c128 generations have; the ctx builder sets ctx.v4 to None for V4.1
    # and the ratio-less draft worker. See _build_dsv4_graph_replay_ctx for
    # the namespace contract.

    _SEQ_LENS_CPU_BUF_ROWS = 512

    def _seq_lens_cpu_int_view(self, rows: int) -> torch.Tensor:
        """Prefix view of one persistent CPU storage for ``seq_lens_cpu_int``
        (V4-only: read out-of-graph by the host-ABI metadata op and the verify
        buffer refresh, refreshed in place by replay; no captured graph binds
        this CPU address)."""
        buf = getattr(self, "_dsv41_seq_lens_cpu_buf", None)
        if buf is None or buf.numel() < rows:
            if rows > self._SEQ_LENS_CPU_BUF_ROWS:
                # No captured graph binds this CPU address; the replay mirror
                # refresh rebinds a view of the new storage next step.
                logger.warning(
                    "DSV4 seq_lens_cpu_int buffer grew to %d rows; "
                    "persistent storage reallocated.",
                    rows,
                )
                size = max(rows, 2 * (buf.numel() if buf is not None else rows))
            else:
                size = self._SEQ_LENS_CPU_BUF_ROWS
            self._dsv41_seq_lens_cpu_buf = torch.zeros(size, dtype=torch.int32)
            buf = self._dsv41_seq_lens_cpu_buf
        return buf[:rows]

    def _refresh_v4_seq_lens_mirror(self, ctx) -> None:
        """V4 replay maintenance of the ``seq_lens_cpu_int`` mirror read by
        the host-ABI metadata op: verify stores the final lengths gated by
        live rows, decode stores them directly. V4.1 never runs here."""
        v4 = ctx.v4
        if v4 is None:
            return
        fm = ctx.fm
        if ctx.graph_mode.is_target_verify():
            if self.needs_cpu_seq_lens:
                mirror = self._seq_lens_cpu_int_view(int(v4.final_host.numel()))
                mirror.copy_(torch.where(v4.live_host > 0, v4.final_host, v4.live_host))
                fm.seq_lens_cpu_int = mirror
            else:
                # Mirrorless: rebind to the device tensors themselves
                # (upstream 4d200ca form) — zero cross-device copies.
                fm.seq_lens_cpu_int = torch.where(
                    v4.live_host > 0,
                    v4.final_host.int(),
                    v4.live_host.int(),
                )
        elif self.needs_cpu_seq_lens:
            # CPU mirror of the kv buffer the caller writes below, so the
            # host metadata op reads it instead of syncing D2H.
            mirror = self._seq_lens_cpu_int_view(ctx.bs)
            mirror.copy_(v4.final_host[: ctx.bs].clamp(min=1))
            fm.seq_lens_cpu_int = mirror
        else:
            # Mirrorless: device rebind, zero copy.
            fm.seq_lens_cpu_int = v4.final_host[: ctx.bs].int().clamp(min=1)

    def _refresh_v4_compress_page_tables(self, ctx) -> None:
        if ctx.v4 is None:
            # V4.1 has no c4/c128 pools; its index page tables refresh elsewhere.
            return
        # The verify page-table pass plans over the FINAL verify lengths.
        verify_plans_rows = ctx.graph_mode.is_target_verify() and not ctx.is_idle_replay
        seq_lens = ctx.final_seq_lens if verify_plans_rows else ctx.live_seq_lens
        if ctx.mirrorless:
            # max_seq_len_host hint (+1 page overlap-lag slack) bounds the
            # refresh width; no hint: the full captured width.
            hint = getattr(ctx.forward_batch, "max_seq_len_host", None)
            full_width = (
                int(self.graph_metadata["block_tables"].shape[1]) * self.page_size
            )
            if hint:
                hint_pages = (hint + 2 * self.page_size - 1) // self.page_size
                seq_lens_max = min(hint_pages * self.page_size, full_width)
            else:
                seq_lens_max = full_width
        else:
            # ctx builder guarantees an int here (0 for empty batches).
            seq_lens_max = ctx.final_max_len
        result = self._compute_compress_locs(
            pool=self.token_to_kv_pool,
            req_to_token=self.req_to_token,
            req_pool_indices=ctx.forward_batch.req_pool_indices[: ctx.bs],
            seq_lens=seq_lens,
            out_cache_loc=ctx.forward_batch.out_cache_loc,
            is_decode=False,
            bs=ctx.bs,
            device=ctx.device,
            req_to_token_pool=self.req_to_token_pool,
            out_cache_loc_dsv4=getattr(ctx.forward_batch, "out_cache_loc_dsv4", None),
            is_graph=True,
            seq_lens_max_override=seq_lens_max,
        )
        for key in ("c4_page_table", "c128_page_table"):
            if key in result:
                self._copy_page_table_into_graph(key, result[key])

    def _refresh_v4_decode_compress_1d(self, ctx, valid, positions_last) -> None:
        """V4 c4/c128 decode rows: slots from the allocator bundle, paddings
        from the compression-boundary mask."""
        fm = ctx.fm
        bundle = getattr(ctx.forward_batch, "out_cache_loc_dsv4", None)
        for ratio in self._dsv4_unique_compress_ratios:
            if ratio not in (4, 128):
                continue
            loc = None
            if bundle is not None:
                loc = bundle.out_c4_loc if ratio == 4 else bundle.out_c128_loc
            self._copy_1d_with_zero_tail(getattr(fm, f"c{ratio}_loc"), loc)
            should_compress = ((ctx.live_seq_lens % ratio) == 0) & valid
            dst = getattr(fm, f"positions_cmp_padding_c{ratio}")
            self._stable_compact_1d(
                dst,
                positions_last.to(torch.int64) + (1 - ratio),
                should_compress,
            )

    def _refresh_v4_verify_compress_1d(self, ctx) -> None:
        """V4 c4/c128 verify rows: paddings from the verify geometry, slots
        from the allocator bundle."""
        fm = ctx.fm
        v4 = ctx.v4
        if ctx.ragged_layout is not None:
            verify_seq_lens_cpu = torch.where(
                v4.live_host > 0, v4.final_host, v4.live_host
            )
            # Ghost rows beyond raw_bs contribute no verify window.
            effective_verify_lens_cpu = v4.verify_lens_host.clone()
            effective_verify_lens_cpu[ctx.raw_bs :].zero_()
            self._fill_ragged_verify_positions_cmp_padding_one(
                positions=ctx.forward_batch.positions,
                dst=fm.positions_cmp_padding_c4,
                ratio=4,
                final_seq_lens_cpu=verify_seq_lens_cpu,
                verify_lens_cpu=effective_verify_lens_cpu,
            )
            self._fill_ragged_verify_positions_cmp_padding_one(
                positions=ctx.forward_batch.positions,
                dst=fm.positions_cmp_padding_c128,
                ratio=128,
                final_seq_lens_cpu=verify_seq_lens_cpu,
                verify_lens_cpu=effective_verify_lens_cpu,
            )
        elif self._is_eagle_algorithm or ctx.mirrorless:
            self._fill_verify_positions_cmp_padding_one_device(
                ctx.forward_batch.positions,
                fm.positions_cmp_padding_c4,
                4,
                ctx.live_seq_lens,
                n_draft=ctx.tokens_per_bs,
            )
            self._fill_verify_positions_cmp_padding_one_device(
                ctx.forward_batch.positions,
                fm.positions_cmp_padding_c128,
                128,
                ctx.live_seq_lens,
                n_draft=ctx.tokens_per_bs,
            )
        else:
            verify_seq_lens_cpu = torch.where(
                v4.live_host > 0, v4.final_host, v4.live_host
            )
            self._fill_verify_positions_cmp_padding_one(
                ctx.forward_batch.positions,
                fm.positions_cmp_padding_c4,
                4,
                verify_seq_lens_cpu,
                n_draft=ctx.tokens_per_bs,
            )
            self._fill_verify_positions_cmp_padding_one(
                ctx.forward_batch.positions,
                fm.positions_cmp_padding_c128,
                128,
                verify_seq_lens_cpu,
                n_draft=ctx.tokens_per_bs,
            )
        bundle = getattr(ctx.forward_batch, "out_cache_loc_dsv4", None)
        # Reused storage: a missing bundle must clear the previous request's
        # locations (compressor state refreshes via the explicit block tables).
        for ratio in self._dsv4_unique_compress_ratios:
            if ratio not in (4, 128):
                continue
            loc = None
            if bundle is not None:
                loc = bundle.out_c4_loc if ratio == 4 else bundle.out_c128_loc
            self._copy_1d_with_zero_tail(getattr(fm, f"c{ratio}_loc"), loc)

    @staticmethod
    def _clear_v4_verify_metadata(ctx) -> None:
        fm = ctx.fm
        for tensor in (
            fm.positions_cmp_padding_c4,
            fm.positions_cmp_padding_c128,
        ):
            if tensor is not None:
                tensor.zero_()
        for tensor in (fm.c4_loc, fm.c128_loc):
            if tensor is not None:
                tensor.fill_(_loc_pad_value())
        fm.start_pos.zero_()
        fm.seqused.zero_()

    def _v4_actual_seq_lens_kv(self, forward_batch: ForwardBatch, fm) -> torch.Tensor:
        """Eager final KV lengths, V4 mirror-aware derivation."""
        if fm.seq_lens_cpu_int is not None:
            # Mirror mode: the mirror already carries the final lengths
            # (the base applied the speculative verify offset).
            return fm.seq_lens_cpu_int.to(
                device=forward_batch.seq_lens.device, dtype=torch.int32
            )
        if forward_batch.forward_mode.is_target_verify():
            # Mirrorless verify: derive on device so consumers do not
            # under-count by the window width.
            n_draft = int(forward_batch.spec_info.draft_token_num)
            return (forward_batch.seq_lens + n_draft).to(torch.int32).clamp_min_(1)
        return forward_batch.seq_lens.to(torch.int32)


class C4IndexerAscendBackendMixin:
    def init_forward_metadata_indexer(self, core_attn_metadata):
        # li_quant_metadata is built in _compute_kernel_metadata; None satisfies the mixin contract
        return None

    def _forward_prepare(
        self,
        c4_indexer,
        x: torch.Tensor,
        q_lora: torch.Tensor,
        forward_batch: ForwardBatch,
        skip_compressor: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        q = self._compute_q_npu(c4_indexer, q_lora, forward_batch)
        weights, _ = c4_indexer.weights_proj(x)
        weights = weights * (c4_indexer.softmax_scale * c4_indexer.n_heads**-0.5)
        if not skip_compressor:
            c4_indexer.compressor(x, forward_batch)
        return q, weights

    def _can_use_indexer_multi_stream(self) -> bool:
        return envs.SGLANG_NPU_USE_MULTI_STREAM.get()

    def _get_npu_indexer_q_stream(self):
        s = getattr(self, "_npu_indexer_q_stream_obj", None)
        if s is None:
            s = torch.npu.Stream()
            self._npu_indexer_q_stream_obj = s
        return s

    def _forward_prepare_multi_stream(
        self,
        c4_indexer,
        x: torch.Tensor,
        q_lora: torch.Tensor,
        forward_batch: ForwardBatch,
        q_lora_ready,
        skip_compressor: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        from sglang.srt.hardware_backend.npu.utils import (
            get_indexer_weight_stream,
        )

        cur = torch.npu.current_stream()
        stream_q = self._get_npu_indexer_q_stream()
        stream_w = get_indexer_weight_stream()

        # q_lora/x are produced on cur; workers wait for them.
        stream_q.wait_stream(cur)
        stream_w.wait_stream(cur)

        # route-KV write on cur; ordered before the topk read by cur's program order.
        if not skip_compressor:
            c4_indexer.compressor(x, forward_batch)

        # weights_proj + scale on stream_w.
        with torch.npu.stream(stream_w):
            weights = c4_indexer.weights_proj(x)[0]
            weights = weights * (c4_indexer.softmax_scale * c4_indexer.n_heads**-0.5)
            weights.record_stream(stream_w)

        # q (wq_b + rope + hadamard) on stream_q.
        with torch.npu.stream(stream_q):
            if q_lora_ready is not None:
                stream_q.wait_event(q_lora_ready)
            q = self._compute_q_npu(c4_indexer, q_lora, forward_batch)
            q.record_stream(stream_q)

        cur.wait_stream(stream_w)
        cur.wait_stream(stream_q)
        return q, weights

    def _forward_indexer(
        self,
        c4_indexer,
        x: torch.Tensor,
        q: torch.Tensor,
        weights: torch.Tensor,
        forward_batch: ForwardBatch,
    ) -> torch.Tensor:
        ratio = c4_indexer.compressor.ratio
        device = x.device
        bs = x.shape[0]
        is_prefill = (
            forward_batch.forward_mode.is_extend()
            and not forward_batch.forward_mode.is_target_verify()
        )

        li_kv_dtype = getattr(c4_indexer.compressor, "li_kv_dtype", "bf16")
        if li_kv_dtype in ("int8", "float8"):
            # Empty/idle rank (T=0) must skip the indexer kernel; test is_idle
            # rather than .item() since a host sync is illegal during capture.
            if bs == 0 or forward_batch.forward_mode.is_idle():
                return torch.full(
                    (bs, self._dsv4_index_topk),
                    -1,
                    dtype=torch.int32,
                    device=device,
                )
            li_cmp_kv = self.token_to_kv_pool.get_compress_buffer(
                c4_indexer.layer_id, True
            )
            li_kv_scale = self.token_to_kv_pool.get_compress_dequant_scale_buffer(
                c4_indexer.layer_id, True
            )
            return self._forward_npu_fused(
                c4_indexer, q, li_cmp_kv, li_kv_scale, weights, forward_batch
            )

        # bf16 fallback: per-request einsum + topk, slow but architecture-faithful
        seqlens_cpu = forward_batch.seq_lens_cpu
        end_pos = forward_batch.seq_lens.cumsum(dim=0)
        page_table = self.forward_metadata.c4_page_table
        attn_tp_size = get_parallel().attn_tp_size
        topk_idxs: list[torch.Tensor] = []
        for i, _end_token in enumerate(end_pos):
            seq_i = int(seqlens_cpu[i])
            kv_indices = _get_kv_indices(
                forward_batch,
                seq_i // ratio,
                page_table,
                i,
                seq_i // ratio,
                page_size=self.page_size // ratio,
            )
            kv_cache_value = self.token_to_kv_pool.get_compress_buffer(
                c4_indexer.layer_id, True, kv_indices
            )
            if is_prefill:
                start = 0 if i == 0 else int(end_pos[i - 1])
                end = int(end_pos[i])
                index_score = torch.einsum(
                    "shd,td->sht",
                    q[start:end, ...],
                    kv_cache_value.squeeze(1),
                )
                index_score = (
                    index_score.relu_() * weights.unsqueeze(-1)[start:end, ...]
                ).sum(dim=1)
                if attn_tp_size > 1 and getattr(c4_indexer, "enable_indexer_tp", False):
                    get_parallel().attn_tp_group.all_reduce(index_score)
                arange_kv = torch.arange(seq_i // ratio, device=device)
                arange_q = torch.arange(1, seq_i + 1, device=device).unsqueeze(1)
                causal = arange_kv.repeat(seq_i, 1) >= (arange_q // ratio)
                index_score += torch.where(
                    causal, float("-inf"), torch.zeros((), device=device)
                )
                topk_idx = index_score.topk(
                    min(self._dsv4_index_topk, seq_i // ratio), dim=-1
                )[1]
                drop = topk_idx >= (
                    torch.arange(1, seq_i + 1, device=device).unsqueeze(1) // ratio
                )
                topk_idx = torch.where(drop, -1, topk_idx)
            else:
                index_score = torch.einsum(
                    "shd,td->sht",
                    q[i : i + 1, ...],
                    kv_cache_value.squeeze(1),
                )
                index_score = (index_score.relu_() * weights.unsqueeze(-1)[i]).sum(
                    dim=1
                )
                topk_idx = index_score.topk(
                    min(self._dsv4_index_topk, seq_i // ratio), dim=-1
                )[1]
            topk_idx = F.pad(
                topk_idx,
                (0, self._dsv4_index_topk - topk_idx.shape[-1]),
                mode="constant",
                value=-1,
            )
            topk_idxs.append(topk_idx)
        return torch.cat(topk_idxs, dim=0).to(dtype=torch.int32)

    def _ensure_npu_c4_indexer(self, c4_indexer, device: torch.device) -> None:
        # Ascend 950's lightning indexer consumes FP8 K + fp32 scales; pre-Ascend 950 stays int8.
        c4_indexer.compressor.li_kv_dtype = "float8" if is_npu_arch35() else "int8"
        if getattr(c4_indexer, "hadamard_matrix", None) is None:
            H = _walsh_hadamard_matrix(c4_indexer.head_dim, torch.float32, device)
            c4_indexer.register_buffer("hadamard_matrix", H, persistent=False)

    def _compute_q_npu(
        self, c4_indexer, q_lora: torch.Tensor, forward_batch: ForwardBatch
    ) -> torch.Tensor:

        positions = self._cp_local_positions(forward_batch)
        bs = q_lora.shape[0]
        q, _ = c4_indexer.wq_b(q_lora)
        q = q.view(bs, c4_indexer.n_local_heads, c4_indexer.head_dim)
        qk_nope = c4_indexer.head_dim - c4_indexer.rope_head_dim
        # Per-forward memo keyed on the c4 layers' freqs_cis (the indexer
        # shares it), so every c4 layer reads one gather instead of its own.
        cos4, sin4 = rope_cos_sin(
            c4_indexer.freqs_cis,
            getattr(c4_indexer, "rotary_emb", None),
            forward_batch,
            positions,
            q.dtype,
        )
        Dsv4NpuRoPE.apply_rotary_mul_inplace(
            q,
            None,
            cos4,
            sin4,
            qk_nope_dim=qk_nope,
        )
        return _apply_hadamard(q, c4_indexer.hadamard_matrix)

    def _forward_npu_fused(
        self,
        c4_indexer,
        q: torch.Tensor,
        k: torch.Tensor,
        k_scale: torch.Tensor,
        weights: torch.Tensor,
        forward_batch: ForwardBatch,
    ) -> torch.Tensor:
        if k.dtype == torch.float8_e4m3fn:
            # Ascend 950: block-quantize Q to FP8 so it matches the FP8 K buffer; scales
            # stay fp32 and the kernel wants one scale per (token, head).
            q_quant, q_scale = torch_npu.npu_dynamic_block_quant(
                q.view(-1, q.shape[-1]), dst_type=k.dtype
            )
            q_quant = q_quant.view(-1, c4_indexer.n_heads, c4_indexer.head_dim)
            q_scale = q_scale.view(-1, c4_indexer.n_heads)
        else:
            q_quant, q_scale = torch_npu.npu_dynamic_quant(q)
            q_scale = q_scale.to(torch.float16)

        fm = self.forward_metadata
        li_quant_metadata = fm.kernel_metadata["li_quant_metadata"]
        # v2 takes the compressed K length plus the tail remainder.
        cmp_ratio = int(c4_indexer.compressor.ratio)
        kv_len = fm.actual_seq_lengths_kv.to(torch.int32)
        seqused_k = (kv_len // cmp_ratio).to(torch.int32)
        topk_idxs, _ = npu_indexer_ops.quant_lightning_indexer(
            q_quant,
            k,
            weights.to(q_scale.dtype),
            q_scale,
            k_scale.squeeze(-2).to(q_scale.dtype),
            self._dsv4_index_topk,
            1 if k.dtype == torch.float8_e4m3fn else 2,
            cu_seqlens_q=fm.actual_seq_lengths_q_pa,
            seqused_k=seqused_k,
            cmp_residual_k=(kv_len % cmp_ratio).to(torch.int32),
            block_table=fm.c4_page_table,
            metadata=li_quant_metadata,
            layout_q="TND",
            layout_k="PA_BBND",
            mask_mode=3,
            cmp_ratio=cmp_ratio,
            return_value=0,
        )
        return topk_idxs.view(-1, self._dsv4_index_topk)

    def forward_c4_indexer(
        self,
        *,
        x: torch.Tensor,
        q_lora: torch.Tensor,
        forward_batch: ForwardBatch,
        c4_indexer=None,
        alt_streams=None,
        enable_multi_stream: bool = False,
        q_lora_ready=None,
        skip_compressor: bool = False,
    ) -> None:
        if forward_batch.forward_mode.is_idle():
            return
        # First consumer of the per-forward metadata (compressor + indexer).
        self._join_metadata_stream()
        # skip_compressor=True is the CP full-metadata protocol: the compressor
        # already ran via forward_indexer_compressor.
        self._ensure_npu_c4_indexer(c4_indexer, x.device)
        if enable_multi_stream and self._can_use_indexer_multi_stream():
            q, weights = self._forward_prepare_multi_stream(
                c4_indexer, x, q_lora, forward_batch, q_lora_ready, skip_compressor
            )
        else:
            q, weights = self._forward_prepare(
                c4_indexer, x, q_lora, forward_batch, skip_compressor
            )
        topk_idxs = self._forward_indexer(c4_indexer, x, q, weights, forward_batch)
        graph_state = getattr(self.forward_metadata, "dsv4_prefill_graph_state", None)
        if graph_state is not None:
            # The indexer runs inside the captured segment while the attention
            # break runs eagerly at replay.  Keep this layer's capture-time
            # output object so the break reads the right buffer per layer.
            topk_idxs = graph_state.stage_topk(c4_indexer.layer_id, topk_idxs)
        else:
            compress_layer_id = self.token_to_kv_pool.layer_mapping[
                c4_indexer.layer_id
            ].compress_layer_id
            maybe_capture_indexer_topk(compress_layer_id, topk_idxs)
        self.forward_metadata.c4_topk_indices = topk_idxs

    def _cp_local_positions(self, forward_batch: ForwardBatch) -> torch.Tensor:
        """Per-rank positions under CP-v2 (the batch keeps full-length ones)."""
        local = getattr(forward_batch, "dsv4_cp_local_positions", None)
        return local if local is not None else forward_batch.positions


class LowRatioCompressAscendBackendMixin:
    """NPU implementation of the DeepSeek-V4.1 low-ratio (1 / 2) source path.

    Mirrors ``DeepseekV4AttnBackend.forward_low_ratio_sources`` but keeps its own
    orchestration: ``deepseek_v4_backend`` imports Triton kernels at module scope,
    and the two generations differ in kernels and cache row formats. CP uses full-sequence
    compression and rank-local index queries.  The prefill-graph contract is
    enabled on NPU by the concrete backend once the V4.1 fixed metadata is
    complete; when enabled, sources and attention are captured as one flow.

    Unlike CUDA, the compress step hands its pre-RoPE ``latent`` to the index
    step, because ``indexer_prologue_k`` projects the index K from that latent.
    """

    # Instance value when the V4.1 prefill-graph contract is active; this class
    # default keeps sources at an eager break.  ``_low_ratio_sources_break``
    # reads it only inside a breakable graph scope.
    low_ratio_prefill_graph = False
    use_dsv41_flashmla = False
    # Set by write_tail_source_kv; forward_low_ratio_sources skips the
    # compressor for this layer inside the tail.
    tail_source_kv_layer_id: Optional[int] = None
    request_window_controller = None

    def forward_low_ratio_sources(
        self,
        *,
        layer,
        x,
        q_lora,
        positions,
        forward_batch,
        run_compressor: bool = True,
        run_indexer: bool = True,
        index_q_b: Optional[torch.Tensor] = None,
    ) -> None:
        """Runs on every ratio 1/2 layer before its attention."""
        if forward_batch.forward_mode.is_idle():
            return
        # First consumer of the per-forward metadata (compressor + indexer).
        self._join_metadata_stream()
        if forward_batch.encoder_swa_replay:
            run_compressor = False
        if layer.layer_id == self.tail_source_kv_layer_id:
            run_compressor = False

        if getattr(self.forward_metadata, "dsv41_cp_kv_lens", None) is not None:
            self._forward_low_ratio_sources_cp(
                layer=layer,
                x=x,
                q_lora=q_lora,
                positions=positions,
                forward_batch=forward_batch,
                run_compressor=run_compressor,
                run_indexer=run_indexer,
                index_q_b=index_q_b,
            )
            return

        query_tokens = self._dsv41_query_row_count(forward_batch)
        if query_tokens is not None:
            # TP-only padding is not an extra query in the last request. Keep
            # compressor, indexer Q and candidate rows on the same TND geometry.
            x = x[:query_tokens]
            q_lora = None if q_lora is None else q_lora[:query_tokens]
            index_q_b = None if index_q_b is None else index_q_b[:query_tokens]
            positions = positions[:query_tokens]
        pos = positions
        latent = None
        if run_compressor and layer.compressor is not None:
            latent = self._low_ratio_compress(layer, x, pos, forward_batch)
        if run_indexer and layer.indexer is not None:
            # latent may be None here: the index step checks it (a tail layer
            # whose compressor was skipped only scores against the stored K).
            self._low_ratio_index_topk(
                layer, latent, x, q_lora, pos, forward_batch, index_q_b=index_q_b
            )

    def _forward_low_ratio_sources_cp(
        self,
        *,
        layer,
        x,
        q_lora,
        positions,
        forward_batch,
        run_compressor,
        run_indexer,
        index_q_b=None,
    ) -> None:
        # C2 pairs are adjacent in the logical sequence, not in a CP shard.
        # Replicate the compressed history and pending pair state on every rank,
        # so decode/verify can use the ordinary request-major cache layout.
        if run_compressor and layer.compressor is not None:
            x_global = cp_materialize_global_token_order(
                x.contiguous(), forward_batch, torch.cuda.current_stream()
            )
            with self.use_dsv4_cp_full_metadata(forward_batch):
                # Match the row extent used by _build_dsv41_ratio_metadata,
                # including any physical rows required by the compressor ABI.
                target_rows = min(
                    forward_batch.positions.numel(), forward_batch.out_cache_loc.numel()
                )
                query_tokens = self._dsv41_query_row_count(forward_batch)
                if query_tokens is not None:
                    target_rows = min(target_rows, query_tokens)
                if x_global.shape[0] < target_rows:
                    x_global = F.pad(
                        x_global, (0, 0, 0, target_rows - x_global.shape[0])
                    )
                latent = self._low_ratio_compress(
                    layer,
                    x_global[:target_rows],
                    forward_batch.positions,
                    forward_batch,
                )
                if run_indexer and layer.indexer is not None and layer.indexer.owns_k:
                    self._dsv41_index_k_store(layer, latent)
        elif run_indexer and layer.indexer is not None and layer.indexer.owns_k:
            raise RuntimeError("DeepSeek-V4.1 CP index K requires its compressor")

        if run_indexer and layer.indexer is not None:
            self._low_ratio_index_topk(
                layer,
                None,
                x,
                q_lora,
                positions,
                forward_batch,
                store_index_k=False,
                index_q_b=index_q_b,
            )

    def write_tail_source_kv(self, *, layer, x, positions, forward_batch) -> None:
        """Write the tail source layer's compressed KV and index K on the full
        extend; NPU's index step owns the K store CUDA does in compress."""
        if layer.compress_ratio not in (1, 2) or layer.compressor is None:
            raise RuntimeError(
                "decoder SWA bounded replay needs a ratio-1/2 source layer with "
                f"a compressor, got layer {layer.layer_id}"
            )
        query_tokens = self._dsv41_query_row_count(forward_batch)
        if query_tokens is not None:
            # Keep the full-extend source pass on the logical TND rows, like
            # the normal low-ratio source path; the tail may include padding.
            x = x[:query_tokens]
            positions = positions[:query_tokens]
        if x.shape[0] > 0:
            latent = self._low_ratio_compress(layer, x, positions, forward_batch)
            if layer.indexer is not None and layer.indexer.owns_k:
                self._dsv41_index_k_store(layer, latent)
        self.tail_source_kv_layer_id = layer.layer_id

    def _low_ratio_compress(self, layer, x, pos, forward_batch):
        """Project, normalize and RoPE one ratio-1/2 compressed latent, then
        write it into the ratio's compressed pool. Returns the pre-RoPE latent
        for the index step.
        """
        ratio = layer.compress_ratio
        compressor = layer.compressor
        fm = self.forward_metadata
        if ratio == 1:
            # No gate and no pairing for ratio 1.
            kv, _ = compressor.project(x)
        else:
            # NPU needs the two separate projections below; fail here rather
            # than with an AttributeError deep inside the forward.
            assert not compressor.use_fused_gate, (
                "DeepSeek-V4.1 ratio-2 compression on NPU needs the unfused "
                "compressor (separate wkv/wgate), but the module has wkv_gate."
            )
            pool = self.token_to_kv_pool
            # arch35 cache_mode=2 (CYCLE): one request bank per row, the in-bank
            # offset comes from start_pos. Second arg False: the attention
            # state pool, never the nested c4-indexer one.
            state_pool = pool._get_state_pool(layer.layer_id, False)
            compress = (
                _ds41_ops().compressor if is_npu_arch35() else _dsv41_a3_compressor
            )
            kv = compress(
                x=x.view(-1, x.shape[-1]),
                wkv=compressor.wkv.weight,
                wgate=compressor.wgate.weight,
                seqused=fm.seqused,
                start_pos=fm.start_pos,
                cmp_ratio=ratio,
                cu_seqlens=fm.actual_seq_lengths_q_pa,
                state_cache=state_pool.state_cache_3d,
                state_block_table=fm.dsv4_cycle_state_block_table,
            )
        out_dim = kv.shape[-1]
        kv = torch_npu.npu_rms_norm(kv, compressor.norm.weight, compressor.norm.eps)[0]
        latent = kv.clone()

        from sglang.srt.hardware_backend.npu.dsv4.dsv4_rope import Dsv4NpuRoPE

        # DeepseekV41Compressor carries no freqs_cis; the layer's table (built
        # with compress_rope_theta + YaRN) ropes the latents and the indexer K/Q.
        freqs_cis = layer.freqs_cis
        table = Dsv4NpuRoPE.for_freqs(freqs_cis, getattr(layer, "rotary_emb", None))
        rope_dim = freqs_cis.shape[-1] * 2
        cos, sin = table.get_cos_sin(
            getattr(fm, f"positions_cmp_padding_c{ratio}"),
            kv.dtype,
            view_4d=True,
            # the fp32 table is built at model init; never build one inside
            # a captured decode graph.
            allow_build=False,
            cache_dtype=torch.float32,
        )
        Dsv4NpuRoPE.apply_rotary_mul_inplace(
            kv.view(-1, 1, out_dim),
            None,
            cos,
            sin,
            qk_nope_dim=out_dim - rope_dim,
        )

        slot = getattr(fm, f"c{ratio}_loc", None)
        if slot is None:
            raise RuntimeError(
                f"DeepSeek-V4.1 ratio {ratio} has no c-pool slot metadata: "
                "the compress-loc builder has not been run for this mode yet."
            )
        self.token_to_kv_pool.set_compress_buffer(layer.layer_id, slot, kv, None, False)
        return latent

    def _low_ratio_index_topk(
        self,
        layer,
        latent,
        x,
        q_lora,
        pos,
        forward_batch,
        *,
        rows_per_request=None,
        store_index_k: bool = True,
        index_q_b=None,
    ) -> None:
        """Store the indexer K from ``latent`` and score it with QLI.

        Anchors: DeepseekV4AttnBackend._low_ratio_index_topk for the role
        dispatch; the vendor reference ``indexer.py`` for the NPU operator ABI.
        """
        indexer = layer.indexer
        ratio = layer.compress_ratio
        fm = self.forward_metadata
        if indexer.owns_k and store_index_k:
            self._dsv41_index_k_store(layer, latent)
        if indexer.is_candidate_source:
            # Level one: the plain top-k this layer attends with, plus the
            # block candidates later indexer layers rescore inside.
            topk, blocks = self._dsv41_index_full_topk(
                layer, x, q_lora, pos, forward_batch, candidate=True,
                index_q_b=index_q_b,
            )
            fm.dsv41_candidate_blocks = blocks
        elif indexer.uses_candidates:
            topk = self._dsv41_index_qsli_topk(
                layer, x, q_lora, pos, forward_batch, index_q_b=index_q_b
            )
        else:
            topk, _ = self._dsv41_index_full_topk(
                layer, x, q_lora, pos, forward_batch, index_q_b=index_q_b
            )
        if self.use_dsv41_flashmla:
            # FlashMLA consumes physical pool slots: rewrite in place right
            # where QLI produced them, inheriting the capture topology.
            self._dsv41_physicalize_cmp_indices(topk, ratio, forward_batch)
        graph_state = getattr(fm, "dsv4_prefill_graph_state", None)
        if graph_state is not None:
            # One output per layer; the shared attribute only remembers the
            # last capture-time assignment.  Attention reads this map back by
            # layer id when its body runs at replay (or at an eager break).
            topk = graph_state.stage_topk(layer.layer_id, topk)
        setattr(fm, f"c{ratio}_topk_indices", topk)
        # No indexer-topk capture: the capturer is sized from ratio-4 layers,
        # which V4.1 has none of, and compress_layer_id collides across ratios.

    def _dsv41_physicalize_cmp_indices(
        self, topk: torch.Tensor, ratio: int, forward_batch: ForwardBatch
    ) -> None:
        """Rewrite QLI's compressed logical indices into physical pool slots.

        The vendored convert kernel maps each logical compressed token through
        the ratio page table (one ``page_size // ratio``-row page per full
        page), turning the trailing -1 pad into -1 physical holes. Rows keep
        request-major order: decode maps the ``[bs, 1, k]`` view straight onto
        the request table, fixed-width verify the ``[bs, W, k]`` view, ragged
        verify and prefill gather one table row per query row. The valid
        prefix comes from ``dsv41_cmp_topk_length_c{ratio}``, refreshed by the
        metadata pass before the layers run.
        """
        from sglang.srt.hardware_backend.npu.dsv4.flashmla_kv_ops.flash_mla_utils import (
            convert_kv_index,
        )

        fm = self.forward_metadata
        lengths = getattr(fm, f"dsv41_cmp_topk_length_c{ratio}", None)
        page_table = getattr(fm, f"c{ratio}_page_table", None)
        if lengths is None or page_table is None:
            raise RuntimeError(
                f"DeepSeek-V4.1 ratio-{ratio} FlashMLA physicalization is missing "
                "the cmp length or page-table metadata; the kernel-metadata "
                "builder must run before the index layers."
            )
        t = int(topk.shape[0])
        bs = int(forward_batch.batch_size)
        if bs <= 0:
            return
        # CP source passes may leave QLI rows past the trimmed query rows;
        # those extra rows are dead (zero length).
        m = int(lengths.shape[0])
        if m < t:
            lengths = torch.cat(
                (lengths, lengths.new_zeros((t - m, 1)))
            )
        elif m > t:
            lengths = lengths[:t]
        lengths = lengths.reshape(t, 1).to(torch.int32).contiguous()
        width = topk.shape[-1]
        if t == bs:
            idx = topk.view(bs, 1, width)
            tables = page_table
        elif (
            t % bs == 0
            and forward_batch.forward_mode.is_target_verify()
            and self._dspark_ragged_verify_layout(forward_batch) is None
        ):
            idx = topk.view(bs, t // bs, width)
            tables = page_table
            lengths = lengths.view(bs, t // bs)
        else:
            cu_q = fm.actual_seq_lengths_q_pa
            req_rows = torch.bucketize(
                torch.arange(t, device=topk.device), cu_q[1:], right=True
            )
            tables = page_table.index_select(0, req_rows).contiguous()
            idx = topk.view(t, 1, width)
        convert_kv_index(idx, int(self.page_size) // ratio, lengths, tables)

    def _dsv41_index_k_store(self, layer, latent) -> None:
        """Project, norm, RoPE and quantize the index K into the split index
        pool shared by QLI and QSLI.
        """
        if latent is None:
            if layer.layer_id == self.tail_source_kv_layer_id:
                # write_tail_source_kv already stored every row's K.
                return
            # NPU always folds encoder replay, so None latent means the caller
            # skipped the compressor without a source pass.
            raise RuntimeError(
                "DeepSeek-V4.1 index K needs the compressor latent, but the "
                f"compressor did not run for layer {layer.layer_id}."
            )

        indexer = layer.indexer
        ratio = layer.compress_ratio
        fm = self.forward_metadata
        pool = self.token_to_kv_pool
        # -1 rows are the compressor's padding rows; the operator skips them.
        cache_index = getattr(fm, f"c{ratio}_loc", None)
        if cache_index is None:
            raise RuntimeError(
                f"DeepSeek-V4.1 index K for layer {layer.layer_id} has no "
                f"c{ratio}_loc slot metadata to write into."
            )
        positions = getattr(fm, f"positions_cmp_padding_c{ratio}", None)
        if positions is None:
            raise RuntimeError(
                f"DeepSeek-V4.1 index K for layer {layer.layer_id} has no "
                f"positions_cmp_padding_c{ratio} metadata."
            )
        from sglang.srt.hardware_backend.npu.dsv4.dsv4_rope import Dsv4NpuRoPE

        # indexer_prologue_k wants flat FP32 [T, Dr] RoPE tensors, unlike
        # inplace_partial_rotary_mul's [T, 1, 1, Dr] bf16.
        cos, sin = Dsv4NpuRoPE.for_freqs(
            layer.freqs_cis, getattr(layer, "rotary_emb", None)
        ).get_cos_sin(
            positions,
            torch.float32,
            view_4d=False,
            allow_build=False,
            cache_dtype=torch.float32,
        )
        if not is_npu_arch35():
            # This checkpoint does not require FP4 rounding. Store ordinary
            # BF16 index keys, using the same pre-RoPE compressed latent.
            index_k = indexer.k_norm(indexer.wk(latent)).to(torch.bfloat16)
            Dsv4NpuRoPE.apply_rotary_mul_inplace(
                index_k.view(-1, 1, indexer.index_head_dim),
                None,
                cos.view(-1, 1, 1, cos.shape[-1]),
                sin.view(-1, 1, 1, sin.shape[-1]),
                qk_nope_dim=indexer.index_head_dim - indexer.rope_head_dim,
            )
            pool.set_compress_buffer(layer.layer_id, cache_index, index_k, None, True)
            return
        ds41 = _ds41_ops()
        # Keep the NZ cast inside the traced region: hoisting it into a cached
        # attribute makes aclgraph clone an NZ graph input back to ND.
        ds41.indexer_prologue_k_dsl(
            latent=latent.reshape(-1, latent.shape[-1]),
            wk=torch_npu.npu_format_cast(
                indexer.wk.weight, torch_npu.Format.FRACTAL_NZ
            ),
            norm_weight=indexer.k_norm.weight.to(torch.float32),
            rope_sin=sin,
            rope_cos=cos,
            cache_index=cache_index.to(torch.int64),
            norm_eps=indexer.k_norm.eps,
            k_cache=pool.get_index_k(layer.layer_id),
            k_scale_cache=pool.get_index_scale(layer.layer_id),
            storage_mode=0,
        )

    def _dsv41_index_q(self, layer, x, q_lora, pos, index_q_b=None):
        """Packed MXFP4 Q, its E8M0 scales and the head weights, for both
        indexers (QLI and QSLI share the same Q side).
        """

        indexer = layer.indexer
        if index_q_b is not None:
            # The fused v41f kernel already projected the indexer Q (the
            # trailing index_q_dim columns of its 36864-wide q_b output). It is
            # a split view with the q_b row stride, so materialize it first.
            q = index_q_b.contiguous()
            t = q.shape[0]
        else:
            t = q_lora.shape[0]
            q, _ = indexer.wq_b(q_lora)
        packed_dim = indexer.index_head_dim // 2
        q = q.view(t, indexer.n_heads, indexer.index_head_dim)
        from sglang.srt.hardware_backend.npu.dsv4.dsv4_rope import Dsv4NpuRoPE

        # DeepseekV41Indexer is built without its own freqs_cis/rotary_emb, so
        # the layer's own table (compress_rope_theta + YaRN) ropes its Q and
        # the index K.
        table = Dsv4NpuRoPE.for_freqs(
            layer.freqs_cis, getattr(layer, "rotary_emb", None)
        )
        cos, sin = table.get_cos_sin(
            pos,
            torch.bfloat16,
            view_4d=True,
            allow_build=False,
            cache_dtype=torch.bfloat16,
        )
        Dsv4NpuRoPE.apply_rotary_mul_inplace(
            q,
            None,
            cos,
            sin,
            qk_nope_dim=indexer.index_head_dim - indexer.rope_head_dim,
        )
        if not is_npu_arch35():
            return q, None, indexer.head_weights(x).view(-1, indexer.n_heads).float()
        q_packed, q_scale = torch_npu.npu_dynamic_mx_quant(
            q, dst_type=torch_npu.float4_e2m1fn_x2
        )
        q_packed = q_packed.view(torch.uint8).view(t, indexer.n_heads, packed_dim)
        # QLI wants the E8M0 scales observed as [..., 2, 2]; pure reshape.
        descale_q = q_scale.view(torch.uint8).view(t, indexer.n_heads, 2, 2)
        w = indexer.head_weights(x).view(-1, indexer.n_heads).float()
        return q_packed, descale_q, w

    def _dsv41_index_full_topk(
        self,
        layer,
        x,
        q_lora,
        pos,
        forward_batch,
        *,
        candidate: bool = False,
        index_q_b=None,
    ):
        """Score the compressed history with ``quant_lightning_indexer``.

        With ``candidate`` the same operator call also emits the level-one
        block candidates in its third and fourth returns.
        """
        indexer = layer.indexer
        ratio = layer.compress_ratio
        fm = self.forward_metadata
        pool = self.token_to_kv_pool
        t = (index_q_b if index_q_b is not None else q_lora).shape[0]
        packed_dim = indexer.index_head_dim // 2
        q_packed, descale_q, w = self._dsv41_index_q(
            layer, x, q_lora, pos, index_q_b=index_q_b
        )

        k = pool.get_index_k(layer.layer_id)
        if not is_npu_arch35():
            kwargs = self._dsv41_a3_index_kwargs(forward_batch, ratio)
            if candidate:
                indices, _, blocks, lengths = _dsv41_a3_ops().indexer(
                    q_packed,
                    k,
                    w,
                    self._dsv4_index_topk,
                    candidate_topk_blocks=indexer.candidate_topk_blocks,
                    candidate_block_size=indexer.candidate_block_size,
                    **kwargs,
                )
                # A3 V3 reserves candidate lengths (empty tensor); consumers
                # use -1 padded block IDs, not the A5 length array.
                return indices.view(t, -1), (blocks, lengths)
            indices, _ = _dsv41_a3_ops().indexer(
                q_packed, k, w, self._dsv4_index_topk, **kwargs
            )
            return indices.view(t, -1), None
        k_scale = pool.get_index_scale(layer.layer_id)
        # PA_ND rows are [pages, page_rows, 1, dim]; both views are pure
        # reshapes of the buffers the prologue wrote.
        pages, page_rows = k.shape[0], k.shape[1]
        k = k.view(pages, page_rows, 1, packed_dim)
        descale_k = k_scale.view(torch.uint8).view(pages, page_rows, 1, 2, 2)

        page_table = getattr(fm, f"c{ratio}_index_page_table", None)
        if page_table is None:
            raise RuntimeError(
                f"DeepSeek-V4.1 QLI for layer {layer.layer_id} is missing the "
                "compressed index page table."
            )
        # seqused_k is the compressed history length, cmp_residual_k its
        # unfinished-group remainder. Verify must derive both from the batch's
        # FINAL KV length (it includes the rows this block writes); decode
        # keeps reading seq_lens. Both are graph inputs refreshed every replay,
        # never a captured metadata buffer.
        kv_lens = self._dsv41_qli_kv_lens(forward_batch)
        # Same index_topk the metadata op and the graph buffer are sized with.
        topk = self._dsv4_index_topk
        key = (
            f"c{ratio}a_qli_candidate_metadata"
            if candidate
            else f"c{ratio}a_qli_metadata"
        )
        metadata = fm.kernel_metadata.get(key)
        if metadata is None:
            raise RuntimeError(
                f"DeepSeek-V4.1 QLI for layer {layer.layer_id} has no {key}; the "
                "kernel-metadata builder must run before the source layers."
            )
        seqused_k = (kv_lens // ratio).to(torch.int32)
        cmp_residual_k = None if ratio == 1 else (kv_lens % ratio).to(torch.int32)
        block_table = page_table.to(torch.int32)
        self.join_verify_index_metadata()
        result = _ds41_ops().quant_lightning_indexer_dsl(
            q=q_packed,
            k=k,
            w=w,
            descale_q=descale_q,
            descale_k=descale_k,
            cu_seqlens_q=fm.actual_seq_lengths_q_pa,
            cu_seqlens_k=None,
            seqused_q=None,
            seqused_k=seqused_k,
            cmp_residual_k=cmp_residual_k,
            block_table=block_table,
            output_idx_offset=None,
            metadata=metadata,
            topk=topk,
            quant_mode=1,
            max_seqlen_q=-1,
            mask_mode=3,
            cmp_ratio=ratio,
            layout_q="TND",
            layout_k="PA_BBND",
            return_value=False,
            # -1 leaves the operator's third and fourth returns empty.
            candidate_topk_blocks=indexer.candidate_topk_blocks if candidate else -1,
            candidate_block_size=indexer.candidate_block_size if candidate else -1,
        )
        indices, _, candidate_indices, candidate_lengths = result
        scored = indices.view(t, topk).to(torch.int32)
        if not candidate:
            return scored, None
        return scored, (candidate_indices, candidate_lengths)

    def _dsv41_a3_index_kwargs(self, forward_batch, ratio):
        seq_lens = self._dsv41_a3_kv_lengths(forward_batch)
        return dict(
            cu_seqlens_q=self.forward_metadata.actual_seq_lengths_q_pa,
            seqused_k=seq_lens // ratio,
            cmp_residual_k=seq_lens % ratio if ratio > 1 else None,
            block_table=getattr(self.forward_metadata, f"c{ratio}_index_page_table").to(
                torch.int32
            ),
            layout_q="TND",
            layout_k="PA_BBND",
            mask_mode=3,
            cmp_ratio=ratio,
        )

    def _dsv41_index_qsli_topk(
        self, layer, x, q_lora, pos, forward_batch, index_q_b=None
    ):
        """Level two: rescore the published candidate blocks with this layer's Q.

        The candidates are logical ``candidate_block_size`` blocks of
        compressed tokens; the operator expands them itself, so the block ids
        pass through unchanged.
        """
        indexer = layer.indexer
        ratio = layer.compress_ratio
        fm = self.forward_metadata
        t = (index_q_b if index_q_b is not None else q_lora).shape[0]
        blocks = getattr(fm, "dsv41_candidate_blocks", None)
        if blocks is None:
            raise RuntimeError(
                f"DeepSeek-V4.1 QSLI for layer {layer.layer_id} has no published "
                "candidate blocks; the candidate source layer must run before "
                "its consumers."
            )
        candidate_indices, candidate_lengths = blocks
        if candidate_indices.shape[0] != t:
            raise RuntimeError(
                "DeepSeek-V4.1 QSLI candidate blocks are stale: "
                f"{candidate_indices.shape[0]} rows published, {t} needed."
            )
        q_packed, descale_q, w = self._dsv41_index_q(
            layer, x, q_lora, pos, index_q_b=index_q_b
        )
        if not is_npu_arch35():
            indices, _ = _dsv41_a3_ops().sparse_indexer(
                q_packed,
                self.token_to_kv_pool.get_index_k(layer.layer_id),
                w,
                self._dsv4_index_topk,
                candidate_indices,
                candidate_block_size=indexer.candidate_block_size,
                **self._dsv41_a3_index_kwargs(forward_batch, ratio),
            )
            return indices.view(t, -1)
        page_table = getattr(fm, f"c{ratio}_index_page_table", None)
        if page_table is None:
            raise RuntimeError(
                f"DeepSeek-V4.1 QSLI for layer {layer.layer_id} is missing the "
                "compressed index page table."
            )
        metadata = fm.kernel_metadata.get(f"c{ratio}a_qsli_metadata")
        if metadata is None:
            raise RuntimeError(
                f"DeepSeek-V4.1 QSLI for layer {layer.layer_id} has no "
                f"c{ratio}a_qsli_metadata; the kernel-metadata builder must run "
                "before the index layers."
            )
        topk = self._dsv4_index_topk
        pool = self.token_to_kv_pool
        seqused_k = (self._dsv41_qli_kv_lens(forward_batch) // ratio).to(torch.int32)
        block_table = page_table.to(torch.int32)
        self.join_verify_index_metadata()
        indices, _ = _ds41_ops().quant_sparse_lightning_indexer_dsl(
            q=q_packed,
            k=pool.get_index_k(layer.layer_id),
            descale_k=pool.get_index_scale(layer.layer_id),
            w=w,
            descale_q=descale_q,
            candidate_block_indices=candidate_indices,
            candidate_block_length=candidate_lengths,
            cu_seqlens_q=fm.actual_seq_lengths_q_pa,
            cu_seqlens_k=None,
            seqused_q=None,
            seqused_k=seqused_k,
            # Only mask_mode=3 with cmp_ratio != 1 needs it; consumers are
            # ratio-1 layers.
            cmp_residual_k=None,
            block_table=block_table,
            output_idx_offset=None,
            metadata=metadata,
            topk=topk,
            candidate_block_size=indexer.candidate_block_size,
            quant_mode=1,
            max_seqlen_q=-1,
            mask_mode=3,
            cmp_ratio=ratio,
            layout_q="TND",
            layout_k="PA_BBND",
            return_value=False,
        )
        scored = indices.view(t, topk).to(torch.int32)
        return scored

    def _dsv41_qli_kv_lens(self, forward_batch: ForwardBatch) -> torch.Tensor:
        """Per-request FINAL KV length for the QLI/QSLI ``seqused_k`` bound.

        The compressed K length is ``final_len // ratio`` where final_len
        counts every KV row this forward can see. Decode satisfies that with
        device ``seq_lens``; a verify window does not (device seq_lens stays at
        the prefix length), so it reads ``actual_seq_lengths_kv``, which the
        seq refresh writes with the final lengths on both the eager path and
        graph replay. This runs inside graph capture too, so it may only touch
        device tensors whose addresses replay refreshes (the captured
        ``actual_seq_lengths_kv`` buffer / the ``seq_lens`` graph input) —
        never a host mirror.
        """
        local_lens = getattr(self.forward_metadata, "dsv41_cp_kv_lens", None)
        if local_lens is not None:
            return local_lens.to(torch.int64)
        mode = getattr(forward_batch, "forward_mode", None)
        if mode is None or not mode.is_target_verify():
            return forward_batch.seq_lens.to(torch.int64)
        bs = int(forward_batch.batch_size)
        # Graph-refreshed device inputs only: the seq refresh writes the final
        # lengths into the captured buffer (replay: _refresh_graph_seq_metadata;
        # eager: init_forward_metadata) before the layers run.
        final = getattr(self.forward_metadata, "actual_seq_lengths_kv", None)
        if final is not None and 0 < bs <= int(final.numel()):
            return final[:bs].to(torch.int64)
        return forward_batch.seq_lens.to(torch.int64)

    def _dsv41_actual_seq_lens_kv(self, forward_batch: ForwardBatch) -> torch.Tensor:
        """Eager final KV lengths, device-only (the AICPU metadata chain must
        not depend on the host mirror). Verify adds the window: device
        seq_lens is the committed live prefix."""
        if forward_batch.forward_mode.is_target_verify():
            n_draft = int(forward_batch.spec_info.draft_token_num)
            return (forward_batch.seq_lens + n_draft).to(torch.int32).clamp_min_(1)
        return forward_batch.seq_lens.to(torch.int32)

    def _dsv41_index_kernel_metadata(
        self, forward_batch: ForwardBatch, *, kv_lens: Optional[torch.Tensor] = None
    ) -> dict:
        """QLI dispatch tables, one per low ratio (the ``[1024]`` int32 tensor
        the compute entry point requires). Built from the batch's final KV
        lengths so it does not depend on the compress-metadata pass running
        first.
        """
        if not is_npu_arch35():
            # arch22 LI V2/V3 and SLI do not consume a metadata tensor.
            return {}
        fm = self.forward_metadata
        if kv_lens is None:
            kv_lens = self._dsv41_qli_kv_lens(forward_batch)
        cu_seqlens_q = fm.actual_seq_lengths_q_pa
        if cu_seqlens_q is None:
            return {}
        out = self._dsv41_index_dispatch_metadata(
            cu_seqlens_q=cu_seqlens_q,
            kv_lens=kv_lens,
            positions=forward_batch.positions.reshape(-1),
            batch_size=int(forward_batch.batch_size),
        )
        kept: dict = {}
        for key, value in out.items():
            # aclgraph binds the address at capture: refresh in place.
            buf = fm.kernel_metadata.get(key)
            if buf is not None and buf.shape == value.shape:
                buf.copy_(value)
                value = buf
            kept[key] = value
        return kept

    def _dsv41_index_dispatch_metadata(
        self,
        *,
        cu_seqlens_q: torch.Tensor,
        kv_lens: torch.Tensor,
        positions: torch.Tensor,
        batch_size: int,
    ) -> dict:
        """Build the QLI/QSLI/candidate dispatch tables from explicit tensors.

        ``positions`` and ``kv_lens`` may be live-sized (eager) or the
        capacity-sized buffers of a captured bucket (prefill replay); the
        caller decides.  Keeping this pure lets both paths share one formula
        instead of relying on ``ForwardMetadata`` side effects.
        """
        ds41 = _ds41_ops()
        out: dict = {}
        for ratio in self._dsv41_low_ratios():
            cmp_lens = (kv_lens // ratio).to(torch.int32)
            out[f"c{ratio}a_qli_metadata"] = ds41.quant_lightning_indexer_metadata_dsl(
                cu_seqlens_q=cu_seqlens_q,
                seqused_q=None,
                seqused_k=cmp_lens,
                # mask_mode=3 + cmp_ratio != 1 requires the residual (README).
                cmp_residual_k=(
                    None if ratio == 1 else (kv_lens % ratio).to(torch.int32)
                ),
                batch_size=batch_size,
                num_heads_q=self._dsv4_index_n_heads,
                num_heads_k=1,
                head_dim=self._dsv4_index_head_dim,
                topk=self._dsv4_index_topk,
                mask_mode=3,
                cmp_ratio=ratio,
                layout_q="TND",
                layout_k="PA_BBND",
            )
        candidate_ratio = self._dsv41_candidate_ratio()
        if candidate_ratio is None:
            return out
        block = int(self._dsv41_candidate_block_size)
        if block <= 0 or self._dsv41_candidate_topk_blocks <= 0:
            raise RuntimeError(
                "DeepSeek-V4.1 has a candidate source layer but no "
                f"candidate_topk_blocks/candidate_block_size "
                f"({self._dsv41_candidate_topk_blocks}/{block})."
            )
        cmp_lens = (kv_lens // candidate_ratio).to(torch.int32)
        # Level one publishes blocks, so its dispatch table is a separate
        # instance from the plain per-ratio one.
        out[f"c{candidate_ratio}a_qli_candidate_metadata"] = (
            ds41.quant_lightning_indexer_metadata_dsl(
                cu_seqlens_q=cu_seqlens_q,
                seqused_q=None,
                seqused_k=cmp_lens,
                cmp_residual_k=(
                    None
                    if candidate_ratio == 1
                    else (kv_lens % candidate_ratio).to(torch.int32)
                ),
                batch_size=batch_size,
                num_heads_q=self._dsv4_index_n_heads,
                num_heads_k=1,
                head_dim=self._dsv4_index_head_dim,
                topk=self._dsv4_index_topk,
                mask_mode=3,
                cmp_ratio=candidate_ratio,
                layout_q="TND",
                layout_k="PA_BBND",
                candidate_topk_blocks=self._dsv41_candidate_topk_blocks,
                candidate_block_size=block,
            )
        )
        if self._dsv41_has_candidate_consumers():
            # QSLI only needs a scheduling bound: the visible block count per row.
            visible_blocks = (
                torch.div(
                    positions.reshape(-1) + candidate_ratio * block,
                    candidate_ratio * block,
                    rounding_mode="floor",
                )
                .clamp_min(1)
                .clamp_max(self._dsv41_candidate_topk_blocks)
            )
            out[f"c{candidate_ratio}a_qsli_metadata"] = (
                ds41.quant_sparse_lightning_indexer_metadata_dsl(
                    candidate_block_length=visible_blocks.to(torch.int32).view(-1, 1),
                    cu_seqlens_q=cu_seqlens_q,
                    seqused_q=None,
                    seqused_k=(kv_lens // candidate_ratio).to(torch.int32),
                    cmp_residual_k=None,
                    batch_size=batch_size,
                    num_heads_q=self._dsv4_index_n_heads,
                    num_heads_k=1,
                    head_dim=self._dsv4_index_head_dim,
                    topk=self._dsv4_index_topk,
                    quant_mode=1,
                    candidate_block_size=block,
                    mask_mode=3,
                    cmp_ratio=candidate_ratio,
                    layout_q="TND",
                    layout_k="PA_BBND",
                )
            )
        return out

    def _refresh_graph_dsv41_kernel_metadata(self, ctx) -> None:
        """V4.1 replay refresh of the ds41 dispatch tables: the builders
        recompute from the batch and overwrite, in place, the captured
        buffers they look up via the active fm's ``kernel_metadata``."""
        assert ctx.fm is self.forward_metadata, (
            "ds41 replay refresh requires the bucket fm to be the active "
            "forward_metadata (see _apply_dsv4_graph_metadata)"
        )
        self._dsv41_attention_kernel_metadata(ctx.forward_batch)
        self._dsv41_index_kernel_metadata(ctx.forward_batch)

    # ---- mixed-quant sparse MLA -----------------------------------------------
    #
    # V4.1 A5 attends with FlashMLA (see dsv41_flashmla_adapter): the window
    # and compressed sides are passed purely as explicit physical sparse
    # indices + per-row lengths, over the pools built in dsv4_memory_pool.py
    # (win 528B, cmp 288B). A3 keeps the BF16 SMLA operators.

    @staticmethod
    def _dsv41_live_row_mask(
        forward_batch: ForwardBatch,
        t: int,
        final_kv_lens_cpu: Optional[torch.Tensor] = None,
    ) -> Optional[torch.Tensor]:
        """Per-flat-row liveness for the dead-row rule, or None when unknown.

        Rows with no KV must read a zero length: the operator skips a
        zero-length side while an in-prefix -1 violates its contract.
        decode-shaped metadata (``t == numel``) resolves directly; verify-shaped
        metadata expands per row, covering the graph bucket's padding rows. For
        verify rows the per-request test is ``final > W`` on the FINAL KV
        length, not ``seq_lens > 0``: the latter misreads an idle DP rank's
        dummy verify batch (seq_lens == 1 < W) as live. Anything else returns
        None and leaves the lengths untouched.
        """
        seq_lens = getattr(forward_batch, "seq_lens", None)
        if seq_lens is None:
            return None
        seq_lens = seq_lens.reshape(-1)
        n = int(seq_lens.numel())
        if n == t:
            return seq_lens > 0
        mode = getattr(forward_batch, "forward_mode", None)
        if n > 0 and t % n == 0 and mode is not None and mode.is_target_verify():
            # Verify rows repeat each request's window in request-major order.
            w = getattr(getattr(forward_batch, "spec_info", None), "draft_token_num", 0)
            if final_kv_lens_cpu is not None and w and int(w) > 1:
                final_cpu = final_kv_lens_cpu.reshape(-1)
                if final_cpu.numel() >= n:
                    per_req = final_cpu[:n].to(seq_lens.device) > int(w)
                    return per_req.repeat_interleave(t // n)
            return seq_lens.repeat_interleave(t // n) > 0
        return None

    def _dsv41_live_rows_for(self, fm, forward_batch, t: int):
        """Live rows for this step, from the replay-refreshed graph buffer.

        Captured verify graphs must not trace the mask formula: at capture
        time ``fm.seq_lens_cpu_int`` is None, so the traced fallback would
        mark an idle dummy's rows live. The graph metadata instead carries one
        persistent bool buffer that the eager refresh fills per replay (see
        ``_refresh_graph_seq_metadata``); both the in-graph and eager recompute
        read it.
        """
        if getattr(fm, "dsv41_cp_live_mask", None) is not None:
            return fm.dsv41_cp_live_mask
        precomputed = getattr(fm, "dsv41_live_mask_buf", None)
        if precomputed is not None and int(precomputed.numel()) == t:
            return precomputed
        # Eager path: the seq refresh has already written the device final
        # lengths by the time the kernel metadata builds, so feed them
        # directly instead of H2D-ing the host mirror inside
        # _dsv41_live_row_mask.
        final_dev = getattr(fm, "actual_seq_lengths_kv", None)
        if final_dev is not None:
            return self._dsv41_live_row_mask(forward_batch, t, final_dev)
        return self._dsv41_live_row_mask(
            forward_batch, t, getattr(fm, "seq_lens_cpu_int", None)
        )

    def _dsv41_window_indices(self, forward_batch: ForwardBatch):
        """Explicit causal sliding-window indices + lengths for the window side.

        Pure device arithmetic (aclgraph-safe); results are written into
        stable buffers because the captured graph holds their addresses.
        """
        fm = self.forward_metadata
        positions = forward_batch.positions.reshape(-1)
        t = int(positions.numel())
        topk = int(self._dsv4_sliding_window_size)
        indices = getattr(fm, "dsv41_win_sparse_indices", None)
        lengths = getattr(fm, "dsv41_win_topk_length", None)
        layout = getattr(fm, "request_window_layout", None)
        if layout is not None:
            # Layout indices address staged workspace rows, independently of
            # the tokens' absolute positions in their request.
            assert indices is not None and lengths is not None, (
                "request-window layout must bind its sparse indices and lengths"
            )
            # MLP-sync padding leaves positions longer than the staged rows.
            t = int(layout.indices.shape[0])
            live_rows = self._dsv41_live_rows_for(fm, forward_batch, t)
            if live_rows is not None:
                lengths.copy_(
                    torch.where(
                        live_rows.reshape(-1, 1),
                        lengths,
                        torch.zeros_like(lengths),
                    )
                )
            return indices, lengths
        if indices is None or indices.shape[0] != t:
            indices = torch.empty(
                (t, 1, topk), dtype=torch.int32, device=positions.device
            )
            lengths = torch.empty((t, 1), dtype=torch.int32, device=positions.device)
            setattr(fm, "dsv41_win_sparse_indices", indices)
            setattr(fm, "dsv41_win_topk_length", lengths)
        floor = getattr(fm, "dsv41_win_floor", None)
        self._dsv41_fill_window_buffers(
            positions=positions,
            live_mask=self._dsv41_live_rows_for(fm, forward_batch, t),
            indices=indices,
            lengths=lengths,
            floor=floor if floor is not None and floor.numel() == t else None,
        )
        return indices, lengths

    @staticmethod
    def _dsv41_fill_window_buffers(
        *,
        positions: torch.Tensor,
        live_mask: Optional[torch.Tensor],
        indices: torch.Tensor,
        lengths: torch.Tensor,
        floor: Optional[torch.Tensor] = None,
    ) -> None:
        """Fill capacity-sized window buffers from positions and a live mask.

        ``positions`` covers the whole captured bucket; rows past the live
        prefix get a zero length and an all -1 index row, which the attention
        operator skips.  Shared by the eager build, the aclgraph refresh and
        the prefill-graph refresh so all see one formula.  ``floor`` is the
        bounded-replay lower bound on the window start.
        """
        t = int(positions.numel())
        if indices.shape[0] != t or lengths.shape[0] != t:
            raise RuntimeError(
                "DSV4.1 window buffer capacity mismatch: "
                f"indices={tuple(indices.shape)} lengths={tuple(lengths.shape)} "
                f"positions={t}"
            )
        if envs.SGLANG_NPU_DSV41_FUSED_METADATA.get() and _fused_metadata_ready(
            positions, indices, lengths, live_mask, floor
        ):
            from sglang.srt.hardware_backend.npu.attention.dsv41_win_meta import (
                fill_window_metadata,
            )

            fill_window_metadata(positions, live_mask, indices, lengths, floor)
            return
        topk = int(indices.shape[-1])
        offsets = torch.arange(topk, dtype=positions.dtype, device=positions.device)
        valid_len = torch.clamp(positions + 1, max=topk)
        window_start = positions - valid_len + 1
        if floor is not None:
            # Bounded replay: rows older than one window back have no late-layer
            # SWA KV, so the window is floored at seq_len - SWA_WINDOW.
            window_start = torch.maximum(
                window_start, floor.reshape(-1).to(window_start.dtype)
            )
            valid_len = torch.clamp(positions - window_start + 1, min=0)
        if live_mask is not None:
            valid_len = torch.where(live_mask, valid_len, torch.zeros_like(valid_len))
        ids = window_start.unsqueeze(1) + offsets.unsqueeze(0)
        valid = offsets.unsqueeze(0) < valid_len.unsqueeze(1)
        ids = torch.where(valid, ids, ids.new_full((), -1))
        indices.copy_(ids.unsqueeze(1).to(torch.int32))
        lengths.copy_(valid_len.to(torch.int32).unsqueeze(1))

    def _dsv41_cmp_topk_length(self, forward_batch: ForwardBatch, ratio: int):
        """Per-query valid compressed top-k length, ``min((p+1)//ratio, index_topk)``."""
        fm = self.forward_metadata
        positions = forward_batch.positions.reshape(-1)
        rows = self._dsv41_query_row_count(forward_batch)
        if rows is not None:
            positions = positions[:rows]
        t = int(positions.numel())
        buf = getattr(fm, f"dsv41_cmp_topk_length_c{ratio}", None)
        if buf is None or buf.shape[0] != t:
            buf = torch.empty((t, 1), dtype=torch.int32, device=positions.device)
            setattr(fm, f"dsv41_cmp_topk_length_c{ratio}", buf)
        # Same dead-row rule as _dsv41_window_indices: a row with no live KV
        # has length 0, not (0 + 1)//ratio.
        self._dsv41_fill_cmp_lengths(
            positions=positions,
            live_mask=self._dsv41_live_rows_for(fm, forward_batch, t),
            dst=buf,
            ratio=ratio,
        )
        return buf

    def _dsv41_fill_cmp_lengths(
        self,
        *,
        positions: torch.Tensor,
        live_mask: Optional[torch.Tensor],
        dst: torch.Tensor,
        ratio: int,
    ) -> None:
        """Fill one capacity-sized compressed top-k length buffer."""
        if dst.shape[0] != positions.numel():
            raise RuntimeError(
                "DSV4.1 compressed length capacity mismatch: "
                f"dst={tuple(dst.shape)} positions={positions.numel()}"
            )
        if envs.SGLANG_NPU_DSV41_FUSED_METADATA.get() and _fused_metadata_ready(
            positions, dst, live_mask
        ):
            from sglang.srt.hardware_backend.npu.attention.dsv41_win_meta import (
                fill_cmp_lengths,
            )

            fill_cmp_lengths(
                positions, live_mask, dst, ratio, int(self._dsv4_index_topk)
            )
            return
        lens = ((positions + 1) // ratio).clamp_max(int(self._dsv4_index_topk))
        if live_mask is not None:
            lens = torch.where(live_mask, lens, torch.zeros_like(lens))
        dst.copy_(lens.to(torch.int32).view(-1, 1))

    def _dsv41_attention_kernel_metadata(self, forward_batch: ForwardBatch) -> dict:
        """Prepare per-row geometry and dispatch tables for the active attention ABI."""
        fm = self.forward_metadata
        if not is_npu_arch35():
            out = {}
            for ratio in (0, *self._dsv41_low_ratios()):
                key = "win_metadata" if ratio == 0 else f"c{ratio}a_metadata"
                metadata = _dsv41_a3_ops().metadata(
                    self._dsv4_q_head_num,
                    1,
                    self._dsv4_head_dim,
                    batch_size=forward_batch.batch_size,
                    has_ori_kv=True,
                    has_cmp_kv=ratio > 0,
                    cmp_topk=self._dsv4_index_topk if ratio else 0,
                    **self._dsv41_a3_attention_kwargs(forward_batch, ratio),
                )
                buf = fm.kernel_metadata.get(key)
                if buf is not None:
                    buf.copy_(metadata)
                    metadata = buf
                out[key] = metadata
            return out
        if self.use_dsv41_flashmla:
            self._dsv41_window_indices(forward_batch)
            for ratio in self._dsv41_low_ratios():
                self._dsv41_cmp_topk_length(forward_batch, ratio)
            return {}
        _, win_lengths = self._dsv41_window_indices(forward_batch)
        cmp_lengths_by_ratio = {
            ratio: self._dsv41_cmp_topk_length(forward_batch, ratio)
            for ratio in self._dsv41_low_ratios()
        }
        out = self._dsv41_attention_dispatch_metadata(
            cu_seqlens_q=fm.actual_seq_lengths_q_pa,
            win_lengths=win_lengths,
            cmp_lengths_by_ratio=cmp_lengths_by_ratio,
        )
        kept: dict = {}
        for key, metadata in out.items():
            # aclgraph binds the address at capture: refresh in place.
            buf = fm.kernel_metadata.get(key)
            if buf is not None and buf.shape == metadata.shape:
                buf.copy_(metadata)
                metadata = buf
            kept[key] = metadata
        return kept

    def _dsv41_attention_dispatch_metadata(
        self,
        *,
        cu_seqlens_q: torch.Tensor,
        win_lengths: torch.Tensor,
        cmp_lengths_by_ratio: dict,
    ) -> dict:
        """Build the MQSMLA dispatch tables from explicit capacity buffers.

        ``win_lengths`` and each ``cmp_lengths_by_ratio`` entry cover the full
        captured bucket; rows past the live prefix carry length 0.  The eager
        path and the prefill replay refresh both call this, so the captured
        kernels read one schedule shape for every live T.
        """
        ds41 = _dsv41_mqsmla_ops()
        head_num = int(self._dsv4_q_head_num)
        # The DSV4 pool exposes qk_nope/qk_rope head dims but no ``head_dim``
        # attribute (an AttributeError); take the width from the backend config.
        head_dim = int(self._dsv4_head_dim)
        out = {}
        for ratio in (0, *self._dsv41_low_ratios()):
            attention_type = "win" if ratio == 0 else f"c{ratio}a"
            if ratio == 0:
                cmp_lengths = torch.zeros_like(win_lengths)
            else:
                cmp_lengths = cmp_lengths_by_ratio[ratio]
            key = f"{attention_type}_metadata"
            out[key] = ds41.mixed_quant_sparse_flash_mla_metadata_dsl(
                ori_topk_length=win_lengths,
                cmp_topk_length=cmp_lengths,
                cu_seqlens_q=cu_seqlens_q,
                num_heads_q=head_num,
                num_heads_kv=1,
                head_dim=head_dim,
                quant_mode=1,
                layout_q="TND",
                layout_kv="PA_BBND",
                has_ori_kv=True,
                has_cmp_kv=ratio > 0,
            )
        return out

    def _dsv41_query_row_count(self, forward_batch) -> int | None:
        """Operator query rows; None keeps the full input, including padding."""
        mode = getattr(forward_batch, "forward_mode", None)
        if mode is None:
            return None
        is_a5 = is_npu_arch35()
        if not is_a5:
            local_lens = getattr(self.forward_metadata, "dsv41_cp_kv_lens", None)
            if local_lens is not None:
                return local_lens.numel()
        if not is_a5 and mode.is_target_verify():
            # Fixed-width verify may be graph-captured: use host geometry.
            width = int(forward_batch.spec_info.draft_token_num)
            return int(forward_batch.batch_size) * width
        if mode in (ForwardMode.EXTEND, ForwardMode.MIXED):
            if not is_a5:
                # Eager prefill: packed TND rows must end at cu_q[-1], even when
                # MLP sync padded the token axis for attention TP.
                return int(self.forward_metadata.actual_seq_lengths_q_pa_cpu[-1])
            layout = getattr(self.forward_metadata, "request_window_layout", None)
            if layout is not None:
                return int(layout.pos.numel())
        return None

    def _dsv41_a3_kv_lengths(self, forward_batch, *, metadata=None):
        fm = self.forward_metadata if metadata is None else metadata
        cp_kv_lens = getattr(fm, "dsv41_cp_kv_lens", None)
        if cp_kv_lens is not None:
            return cp_kv_lens
        mode = getattr(forward_batch, "forward_mode", None)
        # DSpark keeps committed lengths on the device batch during verification.
        # The backend normalizes actual_seq_lengths_kv to include all query rows;
        # causal masking then hides the later draft tokens from earlier queries.
        if mode is not None and mode.is_target_verify():
            return fm.actual_seq_lengths_kv.to(torch.int32)
        return forward_batch.seq_lens.to(torch.int32)

    def _dsv41_a3_attention_kwargs(self, forward_batch, ratio, *, metadata=None):
        # Unlike MQSMLA, the BF16 A3 kernel derives causal windows and the
        # compressed prefix from lengths, masks and the unfinished C2 pair.
        seq_lens = self._dsv41_a3_kv_lengths(forward_batch, metadata=metadata)
        fm = self.forward_metadata if metadata is None else metadata
        # Window positions are relative to the staged span; the compressed
        # side still addresses the full sequence.
        ori_lens = getattr(fm, "dsv41_window_kv_lens", None)
        if ori_lens is not None:
            ori_lens = ori_lens.to(device=seq_lens.device, dtype=torch.int32)
        else:
            ori_lens = seq_lens
        return dict(
            cu_seqlens_q=fm.actual_seq_lengths_q_pa,
            seqused_ori_kv=ori_lens,
            seqused_cmp_kv=seq_lens // ratio if ratio else None,
            cmp_residual_kv=seq_lens % ratio if ratio > 1 else None,
            cmp_ratio=ratio or 1,
            ori_mask_mode=4,
            cmp_mask_mode=3 if ratio else 0,
            ori_win_left=self._dsv4_sliding_window_size - 1,
            ori_win_right=0,
            layout_q="TND",
            layout_kv="PA_BBND",
        )

    def _dsv41_attention_sinks(self, attn_sink, device, head_num: int):
        """MQSMLA always needs a float32 ``(N1,)`` sink."""
        if attn_sink is None:
            cached = getattr(self, "_dsv41_zero_sinks", None)
            if cached is None or cached.numel() != head_num:
                cached = torch.zeros(head_num, dtype=torch.float32, device=device)
                setattr(self, "_dsv41_zero_sinks", cached)
            return cached
        return attn_sink.reshape(-1).to(torch.float32)

    def _forward_low_ratio_attention(
        self,
        q: torch.Tensor,
        layer,
        forward_batch: ForwardBatch,
        attn_sink: Optional[torch.Tensor],
        compress_ratio: int,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """The V4.1 attention body: window side always, compressed side when
        ``compress_ratio > 0``.
        """
        fm = self.forward_metadata
        pool = self.token_to_kv_pool
        if not is_npu_arch35():
            metadata = fm.kernel_metadata.get(
                "win_metadata" if compress_ratio == 0 else f"c{compress_ratio}a_metadata"
            )
            if metadata is None:
                raise RuntimeError(
                    "DeepSeek-V4.1 attention metadata missing for "
                    f"layer_id={layer.layer_id} compress_ratio={compress_ratio}; "
                    f"available: {list(fm.kernel_metadata.keys())}."
                )
            query_tokens = self._dsv41_query_row_count(forward_batch)
            attention_q = q if query_tokens is None else q[:query_tokens]
            kwargs = self._dsv41_a3_attention_kwargs(forward_batch, compress_ratio)
            if compress_ratio:
                topk = getattr(fm, f"c{compress_ratio}_topk_indices")
                kwargs.update(
                    cmp_kv=pool.get_compress_buffer(layer.layer_id, False),
                    cmp_sparse_indices=topk.view(-1, 1, self._dsv4_index_topk),
                    cmp_block_table=getattr(fm, f"c{compress_ratio}_page_table").to(
                        torch.int32
                    ),
                )
            attn_out, _ = _dsv41_a3_ops().attention(
                attention_q,
                ori_kv=pool.get_swa_buffer(layer.layer_id),
                ori_block_table=fm.swa_page_table.to(torch.int32),
                sinks=None if attn_sink is None else attn_sink.reshape(-1).float(),
                metadata=metadata,
                softmax_scale=layer.scaling,
                **kwargs,
            )
            # Padded graph rows have no real cache slot, even if an operator
            # leaves the result of a zero-length request unspecified.
            live = getattr(fm, "dsv41_cp_live_mask", None)
            if live is None:
                live = (
                    forward_batch.out_cache_loc.reshape(-1)[: attention_q.shape[0]]
                    >= self.page_size
                )
            attn_out = attn_out.masked_fill(~live[:, None, None], 0)
            if attn_out.shape[0] < q.shape[0]:
                attn_out = F.pad(
                    attn_out, (0, 0, 0, 0, 0, q.shape[0] - attn_out.shape[0])
                )
            return attn_out
        if not self.use_dsv41_flashmla:
            return self._dsv41_mqsmla_attention(
                q, layer, forward_batch, attn_sink, compress_ratio
            )
        # A5 FlashMLA: decode/verify flatten the query rows into the paged
        # decode API over both quantized pools; prefill gathers both sides
        # into one BF16 buffer and calls the varlen sparse kernel.
        mode = getattr(forward_batch, "forward_mode", None)
        if mode is not None and mode.is_extend_without_speculative():
            attn_out = self._dsv41_flashmla_prefill(
                q, layer, forward_batch, attn_sink, compress_ratio
            )
        else:
            attn_out = self._dsv41_flashmla_decode(
                q, layer, forward_batch, attn_sink, compress_ratio
            )
        if isinstance(attn_out, tuple):
            # Fused FlashMLA decode returns (fp8, sf); pad both to the padded
            # graph row count the same way the bf16 path pads its output.
            fp8, sf = attn_out
            pad = q.shape[0] - fp8.shape[0]
            if pad > 0:
                fp8 = F.pad(fp8, (0, 0, 0, 0, 0, pad))
                sf = F.pad(sf, (0, 0, 0, 0, 0, pad))
            return fp8, sf
        if attn_out.shape[0] < q.shape[0]:
            attn_out = F.pad(attn_out, (0, 0, 0, 0, 0, q.shape[0] - attn_out.shape[0]))
        return attn_out

    def _dsv41_mqsmla_attention(
        self, q, layer, forward_batch, attn_sink, compress_ratio
    ) -> torch.Tensor:
        fm = self.forward_metadata
        pool = self.token_to_kv_pool
        metadata = fm.kernel_metadata[
            "win_metadata" if compress_ratio == 0 else f"c{compress_ratio}a_metadata"
        ]
        # The metadata pass owns A5's explicit window geometry.
        query_tokens = self._dsv41_query_row_count(forward_batch)
        attention_q = q if query_tokens is None else q[:query_tokens]
        win_indices = fm.dsv41_win_sparse_indices
        win_lengths = fm.dsv41_win_topk_length
        attn_kwargs = dict(
            ori_kv=pool.get_swa_buffer(layer.layer_id).view(torch.uint8),
            ori_sparse_indices=win_indices,
            ori_topk_length=win_lengths,
            ori_block_table=fm.swa_page_table.to(torch.int32),
            cu_seqlens_q=fm.actual_seq_lengths_q_pa,
            seqused_q=None,
            # Reserved by the operator: accepted, not consumed.
            seqused_ori_kv=fm.actual_seq_lengths_kv,
            sinks=self._dsv41_attention_sinks(
                attn_sink, q.device, int(self._dsv4_q_head_num)
            ),
            metadata=metadata,
            quant_mode=1,
            # ``layer`` is the model's RadixAttention (it carries ``scaling``),
            # not the MQALayer, which has no ``softmax_scale``.
            softmax_scale=layer.scaling,
            layout_q="TND",
            layout_kv="PA_BBND",
            return_softmax_lse=False,
        )
        if compress_ratio > 0:
            # Only index_source_layer_ids layers own an indexer; consumers in
            # between reuse the most recent same-ratio source's output.
            topk = self._dsv41_topk_for_layer(fm, layer.layer_id, compress_ratio)
            if topk is None:
                raise RuntimeError(
                    f"DeepSeek-V4.1 ratio-{compress_ratio} attention has no "
                    f"c{compress_ratio}_topk_indices; the indexer source layer "
                    "must run before this layer."
                )
            if query_tokens is not None:
                topk = topk[:query_tokens]
            # Reserved by the operator; derived so the value stays live.
            kv_lens = getattr(fm, "dsv41_cp_kv_lens", None)
            if kv_lens is None:
                kv_lens = forward_batch.seq_lens
            compressed_lens = (kv_lens // compress_ratio).to(torch.int32)
            cmp_kv = pool.get_compress_buffer(layer.layer_id, False).view(torch.uint8)
            cmp_bt = getattr(fm, f"c{compress_ratio}_page_table").to(torch.int32)
            attn_kwargs.update(
                cmp_kv=cmp_kv,
                cmp_sparse_indices=topk.view(-1, 1, topk.shape[-1]).to(torch.int32),
                cmp_block_table=cmp_bt,
                # Reserved by the operator.
                seqused_cmp_kv=compressed_lens,
                # One length per query row, from the position, capped by
                # index_topk; the trailing -1 pad is skipped by the operator.
                # Refreshed by the metadata pass (see _dsv41_cmp_topk_length);
                # capture reads the zero-length seeding, which skips the side.
                cmp_topk_length=getattr(fm, f"dsv41_cmp_topk_length_c{compress_ratio}"),
            )
        # The DSL attention is caller-allocated: pass the output and the
        # (unused, empty) softmax-lse tensors explicitly.
        attn_out = torch.empty(
            attention_q.shape, dtype=torch.bfloat16, device=attention_q.device
        )
        lse = torch.empty((0,), dtype=torch.float32, device=attention_q.device)
        _dsv41_mqsmla_ops().mixed_quant_sparse_flash_mla_dsl(
            attention_q, out=attn_out, lse=lse, **attn_kwargs
        )
        if attn_out.shape[0] < q.shape[0]:
            attn_out = F.pad(attn_out, (0, 0, 0, 0, 0, q.shape[0] - attn_out.shape[0]))
        return attn_out

    def _dsv41_flashmla_decode(
        self,
        q: torch.Tensor,
        layer,
        forward_batch: ForwardBatch,
        attn_sink: Optional[torch.Tensor],
        compress_ratio: int,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """A5 decode/verify attention through FlashMLA's paged decode API.

        The window side reads the staged request-window buffer (already
        physical workspace row indices); the compressed side reads the pool
        through QLI's in-place physicalized indices. Both sides carry one
        real length per query row.
        """
        from sglang.srt.hardware_backend.npu.attention.dsv41_flashmla_adapter import (
            dsv41_flashmla_decode,
        )

        fm = self.forward_metadata
        pool = self.token_to_kv_pool
        query_tokens = self._dsv41_query_row_count(forward_batch)
        attention_q = q if query_tokens is None else q[:query_tokens]
        t = int(attention_q.shape[0])
        win_indices = fm.dsv41_win_sparse_indices[:t]
        win_lengths = fm.dsv41_win_topk_length[:t]
        extra_kwargs = {}
        if compress_ratio > 0:
            # Only index_source_layer_ids layers own an indexer; consumers in
            # between reuse the most recent same-ratio source's output.
            topk = self._dsv41_topk_for_layer(fm, layer.layer_id, compress_ratio)
            if topk is None:
                raise RuntimeError(
                    f"DeepSeek-V4.1 ratio-{compress_ratio} attention has no "
                    f"c{compress_ratio}_topk_indices; the indexer source layer "
                    "must run before this layer."
                )
            extra_kwargs = dict(
                extra_k_cache=pool.get_compress_buffer(
                    layer.layer_id, False
                ).view(torch.uint8),
                extra_indices=topk[:t].view(-1, 1, topk.shape[-1]),
                extra_topk_length=getattr(
                    fm, f"dsv41_cmp_topk_length_c{compress_ratio}"
                )[:t].reshape(-1),
            )
        if getattr(layer, "_v41f_fused_flashmla_call", False):
            from sglang.srt.hardware_backend.npu.attention.dsv41_flashmla_adapter import (
                dsv41_flashmla_mega_decode,
            )

            return dsv41_flashmla_mega_decode(
                attention_q,
                k_cache=pool.get_swa_buffer(layer.layer_id).view(torch.uint8),
                indices=win_indices,
                topk_length=win_lengths.reshape(-1),
                positions=getattr(layer, "_v41f_positions", forward_batch.positions)[:t],
                cos_sin_cache=layer._v41f_cos_sin,
                sinks=self._dsv41_attention_sinks(
                    attn_sink, q.device, int(self._dsv4_q_head_num)
                ),
                softmax_scale=layer.scaling,
                live_rows=self._dsv41_live_rows_for(fm, forward_batch, t),
                gate_masks_dead_rows=(
                    envs.SGLANG_OPT_DEEPGEMM_MEGA_GATE.get()
                    and (
                        forward_batch.forward_mode.is_decode()
                        or forward_batch.forward_mode.is_target_verify()
                    )
                    and forward_batch.moe_num_token_non_padded() is not None
                ),
                n_wv_group=int(getattr(layer, "_v41f_n_wv_group", 8)),
                enable_q_norm=bool(getattr(layer, "_v41f_enable_q_norm", False)),
                rms_norm_eps=float(getattr(layer, "_v41f_rms_norm_eps", 0.0)),
                **extra_kwargs,
            )
        return dsv41_flashmla_decode(
            attention_q,
            k_cache=pool.get_swa_buffer(layer.layer_id).view(torch.uint8),
            indices=win_indices,
            topk_length=win_lengths.reshape(-1),
            sinks=self._dsv41_attention_sinks(
                attn_sink, q.device, int(self._dsv4_q_head_num)
            ),
            softmax_scale=layer.scaling,
            live_rows=self._dsv41_live_rows_for(fm, forward_batch, t),
            **extra_kwargs,
        )

    def _dsv41_flashmla_prefill(
        self,
        q: torch.Tensor,
        layer,
        forward_batch: ForwardBatch,
        attn_sink: Optional[torch.Tensor],
        compress_ratio: int,
    ) -> torch.Tensor:
        """A5 prefill: gather both pools into one BF16 buffer + sparse_fwd.

        The request-window workspace already holds [history | current] rows
        for the layer, so the window section is its dequantized [0, size)
        prefix and the layout indices address it unchanged. The compressed
        section gathers the layer's segment pool rows that QLI's physicalized
        top-k selected, deduplicated through a pool-wide mark buffer, and the
        combined index concatenates both sides (cmp entries offset past the
        window section, -1 holes kept). One gathered buffer is shared by the
        whole share-KV segment: only the window section is rewritten per
        layer, the compressed section and the combined index are built once
        per source. The gather is eager-only (data-dependent shapes).
        """
        from sglang.srt.hardware_backend.npu.attention.dsv41_flashmla_adapter import (
            dedup_slots,
            dsv41_flashmla_sparse_prefill,
            segments_from_sorted,
        )
        from sglang.srt.hardware_backend.npu.dsv4.flashmla_kv_ops.load_paged_kv_cache import (
            load_paged_kv_cache,
        )

        fm = self.forward_metadata
        pool = self.token_to_kv_pool
        query_tokens = self._dsv41_query_row_count(forward_batch)
        attention_q = q if query_tokens is None else q[:query_tokens]
        t = int(attention_q.shape[0])
        layout = getattr(fm, "request_window_layout", None)
        if layout is None:
            raise RuntimeError(
                "DeepSeek-V4.1 A5 FlashMLA prefill requires the request-window "
                "layout; it is built by the eager metadata pass."
            )
        win_size = int(layout.size)
        win_cache = pool.get_swa_buffer(layer.layer_id).view(torch.uint8)
        page = int(win_cache.shape[1])
        cmp_gather = None
        cmp_remapped = None
        cmp_size = 0
        if compress_ratio > 0:
            topk = getattr(fm, f"c{compress_ratio}_topk_indices", None)
            if topk is None:
                raise RuntimeError(
                    f"DeepSeek-V4.1 ratio-{compress_ratio} prefill has no "
                    f"c{compress_ratio}_topk_indices; the indexer source layer "
                    "must run before this layer."
                )
            item = pool.layer_mapping[layer.layer_id]
            key = (int(compress_ratio), int(item.compress_layer_id))
            cached = self._dsv41_prefill_gather.get(key)
            if cached is not None and cached["topk"] is topk:
                cmp_gather = cached["kv"]
                cmp_remapped = cached["index"]
                cmp_size = int(cmp_gather.shape[0])
            else:
                cmp_cache = pool.get_compress_buffer(
                    layer.layer_id, False
                ).view(torch.uint8)
                cmp_rows = int(cmp_cache.shape[0]) * int(cmp_cache.shape[1])
                scratch = self._dsv41_dedup_scratch.get(compress_ratio)
                if scratch is None or scratch.numel() < cmp_rows:
                    scratch = torch.zeros(
                        cmp_rows, dtype=torch.int32, device=cmp_cache.device
                    )
                    self._dsv41_dedup_scratch[compress_ratio] = scratch
                unique, cmp_remapped = dedup_slots(topk[:t], scratch)
                cmp_size = int(unique.numel())
                cmp_gather = torch.empty(
                    (cmp_size, 1, attention_q.shape[-1]),
                    dtype=torch.bfloat16,
                    device=attention_q.device,
                )
                if cmp_size:
                    segments = segments_from_sorted(
                        unique, int(cmp_cache.shape[1])
                    )
                    load_paged_kv_cache(
                        cmp_cache,
                        segments,
                        cmp_size,
                        out=cmp_gather.view(cmp_size, -1),
                    )
                self._dsv41_prefill_gather[key] = {
                    "topk": topk,
                    "kv": cmp_gather,
                    "index": cmp_remapped,
                }
        kv = torch.empty(
            (win_size + cmp_size, 1, attention_q.shape[-1]),
            dtype=torch.bfloat16,
            device=attention_q.device,
        )
        # Window section: the whole staged [0, size) prefix, one segment per
        # page (the last page is partial).
        win_pages = -(-win_size // page)
        win_arange = torch.arange(
            win_pages, dtype=torch.int64, device=kv.device
        ).unsqueeze(1)
        win_segments = torch.cat(
            (
                win_arange,
                torch.zeros_like(win_arange),
                torch.minimum(
                    torch.full_like(win_arange, page),
                    torch.full_like(win_arange, win_size) - win_arange * page,
                ),
                win_arange * page,
            ),
            dim=1,
        ).to(torch.int32).contiguous()
        load_paged_kv_cache(
            win_cache, win_segments, win_size, out=kv[:win_size].view(win_size, -1)
        )
        if cmp_size:
            kv[win_size:].copy_(cmp_gather)
        win_index = fm.dsv41_win_sparse_indices[:t]
        if cmp_size:
            cmp_index = torch.where(
                cmp_remapped[:t] >= 0,
                cmp_remapped[:t] + win_size,
                cmp_remapped[:t],
            )
            kv_index = torch.cat(
                (win_index.reshape(t, -1), cmp_index), dim=-1
            ).contiguous()
        else:
            kv_index = win_index.reshape(t, -1).contiguous()
        out = dsv41_flashmla_sparse_prefill(
            attention_q,
            kv,
            kv_index,
            sinks=self._dsv41_attention_sinks(
                attn_sink, q.device, int(self._dsv4_q_head_num)
            ),
            softmax_scale=layer.scaling,
        )
        # Dead rows (zero window length and no compressed side) read an empty
        # softmax; zero them like the decode path.
        dead = fm.dsv41_win_topk_length[:t].reshape(-1) == 0
        if compress_ratio > 0:
            dead = dead & (
                getattr(fm, f"dsv41_cmp_topk_length_c{compress_ratio}")[:t].reshape(-1)
                == 0
            )
        return out.masked_fill(dead[:, None, None], 0)

    # ---- V4.1 metadata assembly ------------------------------------------------
    #
    # ``ds41.compressor`` emits ``min(T, T // ratio + B)`` rows: live rows
    # first, pad last. Positions and slots handed to the compress step carry
    # exactly that many rows; slots use -1 as the filler (the epilog's skip
    # sentinel) and positions 0 (its row is skipped).
    #
    # V4.1 has no allocator bundle, so a slot is derived as full_loc // ratio,
    # matching how the compressed pools are sized and addressed.

    _DSV41_SLOT_SKIP = -1

    def _dsv41_low_ratios(self) -> list:
        return [r for r in self._dsv4_unique_compress_ratios if r in (1, 2)]

    def _dsv41_topk_source_for(self, layer_id: int, ratio: int) -> Optional[int]:
        """The last same-ratio index-source layer at or before ``layer_id``.

        Only ``index_source_layer_ids`` layers carry an indexer.  Consumer
        layers in between read the shared top-k published by that source, so
        a per-layer lookup must resolve to the owning source rather than the
        consumer's own id.
        """
        source = None
        for candidate in self._dsv41_index_source_layers:
            if candidate > layer_id:
                continue
            if not (0 <= candidate < len(self._dsv4_compress_ratios)):
                continue
            if self._dsv4_compress_ratios[candidate] != ratio:
                continue
            if source is None or candidate > source:
                source = candidate
        return source

    def _dsv41_topk_for_layer(self, fm, layer_id: int, ratio: int):
        """This layer's top-k: the owning source's staged buffer, else shared."""
        graph_state = getattr(fm, "dsv4_prefill_graph_state", None)
        topk = None
        if graph_state is not None:
            source_id = self._dsv41_topk_source_for(layer_id, ratio)
            if source_id is not None:
                topk = graph_state.topk_by_layer.get(source_id)
        if topk is None:
            topk = getattr(fm, f"c{ratio}_topk_indices", None)
        return topk

    def _dsv41_candidate_ratio(self) -> Optional[int]:
        """The compression ratio of the layer that publishes candidate blocks."""
        layer_id = self._dsv41_candidate_source_layer
        if layer_id < 0 or layer_id >= len(self._dsv4_compress_ratios):
            return None
        return self._dsv4_compress_ratios[layer_id]

    def _dsv41_has_candidate_consumers(self) -> bool:
        """Whether any later index source layer rescoring inside the candidates."""
        source = self._dsv41_candidate_source_layer
        return self._dsv41_candidate_ratio() is not None and any(
            layer > source for layer in self._dsv41_index_source_layers
        )

    def _build_low_ratio_compress_metadata(self, forward_batch: ForwardBatch) -> None:
        """Eager half of the V4.1 metadata contract (V4 ``_compute_compress_locs``
        counterpart). aclgraph allocates these buffers at capture and refreshes
        them in place on replay, so this runs eager-only.

        Target verify is included (same request-major row layout; start_pos and
        seqused come from _build_seq_metadata_verify). draft_extend is excluded:
        its producers never run, so the locs would anchor on a stale chunk start.
        """
        ratios = self._dsv41_low_ratios()
        if not ratios:
            return
        forward_mode = forward_batch.forward_mode
        if (
            forward_mode.is_decode()
            or forward_mode.is_extend_without_speculative()
            or forward_mode.is_target_verify()
        ):
            for ratio in ratios:
                self._build_dsv41_ratio_metadata(forward_batch, ratio)

    def _dsv41_ratio_row_values(
        self,
        positions: torch.Tensor,
        out_loc: torch.Tensor,
        ratio: int,
        page_size: int,
        row_live: Optional[torch.Tensor] = None,
        write_rows: Optional[torch.Tensor] = None,
    ):
        """Select compressed rows, aligned group starts and cache slots.
        Keep compressor order while write_rows filters writes for folded replay."""
        if write_rows is not None and ratio > 1:
            keep = (positions % ratio) == (ratio - 1)
            writable = (out_loc >= page_size) & write_rows
            if row_live is not None:
                keep = keep & (row_live > 0)
                writable = writable & (row_live > 0)
            slot_values = torch.where(
                writable,
                out_loc // ratio,
                torch.full_like(out_loc, self._DSV41_SLOT_SKIP),
            )
            return keep, (positions // ratio) * ratio, slot_values
        keep = ((positions % ratio) == (ratio - 1)) & (out_loc >= page_size)
        if row_live is not None:
            keep = keep & (row_live > 0)
        if ratio == 1:
            return keep, positions, out_loc
        return keep, (positions // ratio) * ratio, out_loc // ratio

    def _dsv41_fill_ratio_rows(
        self,
        *,
        ratio: int,
        positions: torch.Tensor,
        out_loc: torch.Tensor,
        live_mask: Optional[torch.Tensor],
        pos_dst: torch.Tensor,
        loc_dst: torch.Tensor,
        write_rows: Optional[torch.Tensor] = None,
    ) -> None:
        """Fill capacity-sized ratio-1/2 rows from one live token layout.

        Ratio 1 keeps token order (mask in place); ratio 2 stable-compacts
        completed groups.  Eager build, aclgraph replay and prefill-graph
        refresh all pass their fixed destination buffers here, so every caller
        produces identical row layouts over the whole capacity, with dead rows
        carrying the skip sentinel.  ``write_rows`` filters compressor writes
        for a folded encoder-SWA replay.
        """
        if positions.numel() != out_loc.numel():
            raise RuntimeError(
                "DSV4.1 ratio rows need one position and one slot per token: "
                f"positions={positions.numel()} out_loc={out_loc.numel()}"
            )
        if pos_dst.shape[0] != loc_dst.shape[0]:
            raise RuntimeError(
                "DSV4.1 ratio row buffers disagree: "
                f"pos_dst={tuple(pos_dst.shape)} loc_dst={tuple(loc_dst.shape)}"
            )
        if ratio == 1 and pos_dst.shape[0] != positions.numel():
            # Ratio 1 is token-indexed: one row per token, no compaction.
            raise RuntimeError(
                "DSV4.1 ratio-1 rows need one row per token: "
                f"positions={positions.numel()} dst={pos_dst.shape[0]}"
            )
        if pos_dst.shape[0] == 0 or pos_dst.shape[0] > positions.numel():
            raise RuntimeError(
                "DSV4.1 ratio row capacity out of range: "
                f"positions={positions.numel()} dst={pos_dst.shape[0]}"
            )
        keep, pos_values, slot_values = self._dsv41_ratio_row_values(
            positions,
            out_loc,
            ratio,
            int(self.page_size),
            row_live=live_mask,
            write_rows=write_rows,
        )
        if ratio == 1:
            # Ratio 1 has no fused compressor: row i is token i, so mask in
            # place instead of compacting to keep the row order.
            pos_dst.copy_(torch.where(keep, pos_values, torch.zeros_like(pos_values)))
            loc_dst.copy_(
                torch.where(
                    keep,
                    slot_values,
                    torch.full_like(slot_values, self._DSV41_SLOT_SKIP),
                ).to(loc_dst.dtype)
            )
            return
        self._stable_compact_1d(pos_dst, pos_values, keep, fill=0)
        self._stable_compact_1d(loc_dst, slot_values, keep, fill=self._DSV41_SLOT_SKIP)

    def _build_dsv41_ratio_metadata(
        self, forward_batch: ForwardBatch, ratio: int
    ) -> None:
        fm = self.forward_metadata
        device = forward_batch.positions.device
        positions = forward_batch.positions.reshape(-1).to(torch.int64)
        out_loc = forward_batch.out_cache_loc.reshape(-1).to(torch.int64)
        query_tokens = self._dsv41_query_row_count(forward_batch)
        is_a3_verify = (
            query_tokens is not None and forward_batch.forward_mode.is_target_verify()
        )
        if is_a3_verify and out_loc.numel() < positions.numel():
            # Fixed-width A3 verify needs one slot per query row. Fill missing
            # slots with the dummy page and keep the shared full-slot mapping.
            out_loc = F.pad(out_loc, (0, positions.numel() - out_loc.numel()))
        n = min(int(positions.numel()), int(out_loc.numel()))
        if query_tokens is not None:
            n = min(n, query_tokens)
        positions, out_loc = positions[:n], out_loc[:n]
        fold_rows = getattr(forward_batch, "encoder_swa_compress_rows", None)
        write_rows = None
        if fold_rows is not None:
            if ratio == 1:
                # Ratio 1 is per-row: zeroing the replay rows keeps its row
                # order and masks the write below.
                out_loc = torch.zeros_like(out_loc).index_copy_(
                    0, fold_rows, out_loc[fold_rows]
                )
            else:
                write_rows = torch.zeros(n, dtype=torch.bool, device=device)
                if fold_rows.numel():
                    write_rows[fold_rows.to(device=device, dtype=torch.int64)] = True
        bs = int(forward_batch.batch_size)
        if is_a3_verify:
            # A3 verification uses fixed-width blocks. Keep ghost request rows
            # out of both compressed pools without a device-side indptr search.
            width = int(forward_batch.spec_info.draft_token_num)
            rows = torch.arange(n, device=device)
            req = rows // width
            safe_req = req.clamp(max=bs - 1)
            valid = (req < bs) & (rows % width < fm.seqused[safe_req])
            out_loc = torch.where(valid, out_loc, torch.zeros_like(out_loc))
        if ratio == 1:
            # Ratio 1 has no fused compressor: one row per token.
            pos_row = torch.empty(n, dtype=torch.int64, device=device)
            slot_row = torch.empty(n, dtype=torch.int32, device=device)
        else:
            # The fused compressor emits min(n, n // ratio + bs) rows.
            pad = min(n, n // ratio + bs)
            pos_row = torch.empty(pad, dtype=torch.int64, device=device)
            slot_row = torch.empty(pad, dtype=torch.int32, device=device)
        if pos_row.numel():
            self._dsv41_fill_ratio_rows(
                ratio=ratio,
                positions=positions,
                out_loc=out_loc,
                live_mask=None,
                pos_dst=pos_row,
                loc_dst=slot_row,
                write_rows=write_rows,
            )
        setattr(fm, f"positions_cmp_padding_c{ratio}", pos_row)
        setattr(fm, f"c{ratio}_loc", slot_row)
        # Compressed pages carry the full pool's page ids (compressed page j is
        # full page j), so the full page table doubles as the compressed page
        # table read with page_size // ratio.
        block_tables = getattr(fm, "block_tables", None)
        setattr(fm, f"c{ratio}_page_table", block_tables)
        # Indexer-K pool pages at DSV41_INDEX_PAGE_SIZE slots: expand the full
        # page table so full page p owns index pages [k*p, k*p + k),
        # k = (page_size // ratio) // DSV41_INDEX_PAGE_SIZE. The index-K write
        # path (cache_index = full_loc // ratio) depends on this mapping.
        index_page_table = None
        if block_tables is not None:
            from sglang.srt.layers.attention.dsv4.metadata import (
                expand_index_page_table,
            )
            from sglang.srt.mem_cache.deepseek_v4_memory_pool import (
                DSV41_INDEX_PAGE_SIZE,
            )

            index_page_table = expand_index_page_table(
                block_tables,
                full_page_size=int(self.page_size),
                compress_ratio=ratio,
                index_page_size=DSV41_INDEX_PAGE_SIZE,
            )
        setattr(fm, f"c{ratio}_index_page_table", index_page_table)

    def _init_dsv41_graph_metadata(
        self, metadata, bs: int, tokens_per_req: int, device, *, forward_batch=None
    ) -> None:
        """Allocate the aclgraph-persistent low-ratio buffers for one bs bucket."""
        t = bs * tokens_per_req
        for ratio in self._dsv41_low_ratios():
            pad = min(t, t // ratio + bs)
            setattr(
                metadata,
                f"positions_cmp_padding_c{ratio}",
                torch.zeros(pad, dtype=torch.int64, device=device),
            )
            setattr(
                metadata,
                f"c{ratio}_loc",
                torch.full(
                    (pad,),
                    self._DSV41_SLOT_SKIP,
                    dtype=torch.int32,
                    device=device,
                ),
            )
            setattr(
                metadata,
                f"c{ratio}_page_table",
                getattr(metadata, "block_tables", None),
            )
            setattr(
                metadata,
                f"c{ratio}_index_page_table",
                self.graph_metadata[f"dsv41_index_page_table_c{ratio}"][:bs, :],
            )
            setattr(
                metadata,
                f"dsv41_cmp_topk_length_c{ratio}",
                torch.zeros((t, 1), dtype=torch.int32, device=device),
            )
        # Fixed buffers the replay refresh writes into. Capture consumes the
        # seeding directly: zero lengths plus a legal first index keep the
        # skipped sides safe.
        setattr(
            metadata,
            "dsv41_win_sparse_indices",
            torch.zeros(
                (t, 1, int(self._dsv4_sliding_window_size)),
                dtype=torch.int32,
                device=device,
            ),
        )
        setattr(
            metadata,
            "dsv41_win_topk_length",
            torch.zeros((t, 1), dtype=torch.int32, device=device),
        )
        if not hasattr(metadata, "kernel_metadata") or metadata.kernel_metadata is None:
            metadata.kernel_metadata = {}
        if not is_npu_arch35():
            # BF16 SMLA and its AICPU metadata have a fixed, shared ABI. Do not
            # probe MQSMLA/QLI or allocate packed-index metadata on A3.
            probe_batch = (
                forward_batch
                if forward_batch is not None
                else SimpleNamespace(seq_lens=metadata.actual_seq_lengths_kv)
            )
            for ratio in (0, *self._dsv41_low_ratios()):
                attention_type = "win" if ratio == 0 else f"c{ratio}a"
                key = f"kernel_metadata_{attention_type}"
                buf = self.graph_metadata.get(key)
                if buf is None or buf.numel() != 2048:
                    buf = torch.zeros(2048, dtype=torch.int32, device=device)
                    self.graph_metadata[key] = buf
                # Warmup/capture uses this table before the first replay
                # refresh; an all-zero allocation is not a valid schedule.
                buf.copy_(
                    _dsv41_a3_ops().metadata(
                        self._dsv4_q_head_num,
                        1,
                        self._dsv4_head_dim,
                        batch_size=bs,
                        has_ori_kv=True,
                        has_cmp_kv=ratio > 0,
                        cmp_topk=self._dsv4_index_topk if ratio else 0,
                        **self._dsv41_a3_attention_kwargs(
                            probe_batch, ratio, metadata=metadata
                        ),
                    )
                )
                metadata.kernel_metadata[f"{attention_type}_metadata"] = buf
            return
        # MQSMLA needs stable attention dispatch buffers across decode replays.
        ds41 = _ds41_ops()
        cu_seqlens_q = (
            torch.arange(bs + 1, dtype=torch.int32, device=device) * tokens_per_req
        )
        if not self.use_dsv41_flashmla:
            probe_cmp_lengths = torch.zeros((t, 1), dtype=torch.int32, device=device)
            for ratio in (0, *self._dsv41_low_ratios()):
                attention_type = "win" if ratio == 0 else f"c{ratio}a"
                probe = _dsv41_mqsmla_ops().mixed_quant_sparse_flash_mla_metadata_dsl(
                    ori_topk_length=metadata.dsv41_win_topk_length,
                    cmp_topk_length=probe_cmp_lengths,
                    cu_seqlens_q=cu_seqlens_q,
                    num_heads_q=int(self._dsv4_q_head_num),
                    num_heads_kv=1,
                    head_dim=int(self._dsv4_head_dim),
                    quant_mode=1,
                    layout_q="TND",
                    layout_kv="PA_BBND",
                    has_ori_kv=True,
                    has_cmp_kv=ratio > 0,
                )
                key = f"kernel_metadata_{attention_type}"
                buf = self.graph_metadata.get(key)
                if buf is None or buf.shape != probe.shape:
                    buf = torch.zeros_like(probe)
                    self.graph_metadata[key] = buf
                metadata.kernel_metadata[f"{attention_type}_metadata"] = buf
        for ratio in self._dsv41_low_ratios():
            probe = ds41.quant_lightning_indexer_metadata_dsl(
                cu_seqlens_q=cu_seqlens_q,
                seqused_q=None,
                seqused_k=torch.zeros(bs, dtype=torch.int32, device=device),
                cmp_residual_k=(
                    None
                    if ratio == 1
                    else torch.zeros(bs, dtype=torch.int32, device=device)
                ),
                batch_size=bs,
                num_heads_q=int(self._dsv4_index_n_heads),
                num_heads_k=1,
                head_dim=int(self._dsv4_index_head_dim),
                topk=int(self._dsv4_index_topk),
                mask_mode=3,
                cmp_ratio=ratio,
                layout_q="TND",
                layout_k="PA_BBND",
            )
            key = f"kernel_metadata_c{ratio}a_qli"
            buf = self.graph_metadata.get(key)
            if buf is None or buf.shape != probe.shape:
                buf = torch.zeros_like(probe)
                self.graph_metadata[key] = buf
            metadata.kernel_metadata[f"c{ratio}a_qli_metadata"] = buf

        # The candidate/QSLI tables are separate metadata instances: capture
        # must seed them too or the candidate source layer fails on its first
        # forward. Replay refreshes them in place by the same key match.
        candidate_ratio = self._dsv41_candidate_ratio()
        if candidate_ratio is None:
            return
        block = int(self._dsv41_candidate_block_size)
        if block <= 0 or self._dsv41_candidate_topk_blocks <= 0:
            raise RuntimeError(
                "DeepSeek-V4.1 has a candidate source layer but no "
                f"candidate_topk_blocks/candidate_block_size "
                f"({self._dsv41_candidate_topk_blocks}/{block})."
            )
        local_cmp_lens = torch.zeros(bs, dtype=torch.int32, device=device)
        probe = ds41.quant_lightning_indexer_metadata_dsl(
            cu_seqlens_q=cu_seqlens_q,
            seqused_q=None,
            seqused_k=local_cmp_lens,
            cmp_residual_k=(
                None
                if candidate_ratio == 1
                else torch.zeros(bs, dtype=torch.int32, device=device)
            ),
            batch_size=bs,
            num_heads_q=int(self._dsv4_index_n_heads),
            num_heads_k=1,
            head_dim=int(self._dsv4_index_head_dim),
            topk=int(self._dsv4_index_topk),
            mask_mode=3,
            cmp_ratio=candidate_ratio,
            layout_q="TND",
            layout_k="PA_BBND",
            candidate_topk_blocks=int(self._dsv41_candidate_topk_blocks),
            candidate_block_size=block,
        )
        key = f"kernel_metadata_c{candidate_ratio}a_qli_candidate"
        buf = self.graph_metadata.get(key)
        if buf is None or buf.shape != probe.shape:
            buf = torch.zeros_like(probe)
            self.graph_metadata[key] = buf
        metadata.kernel_metadata[f"c{candidate_ratio}a_qli_candidate_metadata"] = buf

        if self._dsv41_has_candidate_consumers():
            # One candidate length per query row, including every verify token.
            probe_candidate_lengths = torch.ones(
                (t, 1), dtype=torch.int32, device=device
            )
            probe = ds41.quant_sparse_lightning_indexer_metadata_dsl(
                candidate_block_length=probe_candidate_lengths,
                cu_seqlens_q=cu_seqlens_q,
                seqused_q=None,
                seqused_k=local_cmp_lens,
                cmp_residual_k=None,
                batch_size=bs,
                num_heads_q=int(self._dsv4_index_n_heads),
                num_heads_k=1,
                head_dim=int(self._dsv4_index_head_dim),
                topk=int(self._dsv4_index_topk),
                quant_mode=1,
                candidate_block_size=block,
                mask_mode=3,
                cmp_ratio=candidate_ratio,
                layout_q="TND",
                layout_k="PA_BBND",
            )
            key = f"kernel_metadata_c{candidate_ratio}a_qsli"
            buf = self.graph_metadata.get(key)
            if buf is None or buf.shape != probe.shape:
                buf = torch.zeros_like(probe)
                self.graph_metadata[key] = buf
            metadata.kernel_metadata[f"c{candidate_ratio}a_qsli_metadata"] = buf

    def _refresh_graph_dsv41_1d(self, ctx) -> None:
        """Decode replay refresh: derive the rows from ``out_cache_loc``."""
        fm = ctx.fm
        n = int(ctx.bs)
        live = ctx.live_seq_lens[:n].to(torch.int64)
        raw_out_loc = ctx.forward_batch.out_cache_loc.reshape(-1).to(torch.int64)
        # The replay view's out_cache_loc is UNPADDED (raw rows) while live/n
        # span the padded bucket, so scatter it into a padded vector and let the
        # slot filter below skip the tail rows.
        out_loc = torch.zeros_like(live)
        if raw_out_loc.numel() > 0:
            m = min(int(raw_out_loc.numel()), n)
            out_loc[:m] = raw_out_loc[:m]
        positions = torch.clamp(live - 1, min=0)
        for ratio in self._dsv41_low_ratios():
            self._dsv41_fill_ratio_rows(
                ratio=ratio,
                positions=positions,
                out_loc=out_loc,
                live_mask=live,
                pos_dst=getattr(fm, f"positions_cmp_padding_c{ratio}"),
                loc_dst=getattr(fm, f"c{ratio}_loc"),
            )

    def _refresh_graph_dsv41_index_page_tables(self, fm) -> None:
        """Re-derive the indexer-K page-table expansion into the captured buffers.

        Runs after the shared ``block_tables`` view is refreshed in place, on
        every live replay regardless of mode. Idle replays skip it: the live
        mask gates all consumption.
        """
        block_tables = getattr(fm, "block_tables", None)
        if block_tables is None:
            return
        from sglang.srt.layers.attention.dsv4.metadata import (
            expand_index_page_table,
        )
        from sglang.srt.mem_cache.deepseek_v4_memory_pool import (
            DSV41_INDEX_PAGE_SIZE,
        )

        for ratio in self._dsv41_low_ratios():
            dst = getattr(fm, f"c{ratio}_index_page_table", None)
            if dst is None:
                continue
            dst.copy_(
                expand_index_page_table(
                    block_tables,
                    full_page_size=int(self.page_size),
                    compress_ratio=ratio,
                    index_page_size=DSV41_INDEX_PAGE_SIZE,
                )
            )

    def _refresh_graph_dsv41_verify_1d(self, ctx) -> None:
        """Verify-shaped replay refresh for the V4.1 low-ratio metadata.

        Decode's refresh hard-codes one row per request, which a request-major
        verify window would truncate and misalign; this variant feeds the whole
        window through the shared row formulas, matching the eager verify path
        element for element.
        """
        fm = ctx.fm
        w = int(ctx.tokens_per_bs)
        n = int(ctx.bs) * w
        positions = ctx.forward_batch.positions.reshape(-1).to(torch.int64)
        if not is_npu_arch35():
            # Attention TP pads only the flat token axis, not request/cu geometry.
            positions = positions[:n]
        if positions.numel() != n:
            raise RuntimeError(
                "V4.1 verify replay rows do not match the bucket width: "
                f"positions={positions.numel()} vs bs*tokens_per_req={n}."
            )
        # The replay view's out_cache_loc is UNPADDED: scatter it into the
        # padded window; padding rows keep 0 and the slot filter drops them.
        raw_out_loc = ctx.forward_batch.out_cache_loc.reshape(-1).to(torch.int64)
        out_loc = torch.zeros(n, dtype=torch.int64, device=ctx.device)
        if raw_out_loc.numel() > 0:
            m = min(int(raw_out_loc.numel()), n)
            out_loc[:m] = raw_out_loc[:m]
        # A3 uses the query mask to exclude TP-padded request rows. Preserve
        # the upstream A5 live-prefix convention.
        row_live = (
            ctx.live_seq_lens[: ctx.bs].to(torch.int64)
            if is_npu_arch35()
            else fm.seqused
        )
        self._write_dsv41_verify_rows(fm, positions, out_loc, row_live, w)

    def _write_dsv41_verify_rows(
        self,
        fm,
        positions: torch.Tensor,
        out_loc: torch.Tensor,
        live_rows: torch.Tensor,
        width: int,
    ) -> None:
        row_live = live_rows.repeat_interleave(width)
        for ratio in self._dsv41_low_ratios():
            self._dsv41_fill_ratio_rows(
                ratio=ratio,
                positions=positions,
                out_loc=out_loc,
                live_mask=row_live,
                pos_dst=getattr(fm, f"positions_cmp_padding_c{ratio}"),
                loc_dst=getattr(fm, f"c{ratio}_loc"),
            )

    def _clear_graph_dsv41_verify_metadata(self, ctx) -> None:
        """DP-idle verify replay: neutralize the V4.1 metadata.

        Without this the idle replay would run with the previous step's locs
        and scatter compressed rows into freed slots.
        """
        fm = ctx.fm
        fm.start_pos.zero_()
        fm.seqused.zero_()
        if getattr(fm, "dsv41_verify_metadata_in_graph", False):
            # The graph recomputes the row metadata from the zero live lengths.
            return
        for ratio in self._dsv41_low_ratios():
            pos_dst = getattr(fm, f"positions_cmp_padding_c{ratio}", None)
            if pos_dst is not None:
                pos_dst.zero_()
            slot_dst = getattr(fm, f"c{ratio}_loc", None)
            if slot_dst is not None:
                slot_dst.fill_(self._DSV41_SLOT_SKIP)
            cmp_len = getattr(fm, f"dsv41_cmp_topk_length_c{ratio}", None)
            if cmp_len is not None:
                cmp_len.zero_()
        win_indices = getattr(fm, "dsv41_win_sparse_indices", None)
        if win_indices is not None:
            # Zero length but a legal first index: the window side skips
            # instead of reading an in-prefix -1.
            win_indices.fill_(-1)
            win_indices[:, :, 0] = 0
        win_len = getattr(fm, "dsv41_win_topk_length", None)
        if win_len is not None:
            win_len.zero_()


class DeepseekV4AscendAttnBackend(
    AscendAttnBackend,
    C4IndexerAscendBackendMixin,
    CompressorAscendBackendMixin,
    LowRatioCompressAscendBackendMixin,
):
    _window_in_graph = False
    _DSV4_CP_LOCAL_FIELDS = (
        "actual_seq_lengths_q",
        "actual_seq_lengths_q_pa",
        "actual_seq_lengths_kv",
        "block_tables",
        "swa_page_table",
        "c4_page_table",
        "c128_page_table",
        "kernel_metadata",
        "c4_topk_indices",
        "positions_cmp_padding_c4",
        "positions_cmp_padding_c128",
        "c4_state_page_table",
        "c128_state_page_table",
        "c4_loc",
        "c128_loc",
        "c4_state_loc",
        "c128_state_loc",
        "start_pos",
        "seqused",
        "c1_page_table",
        "c2_page_table",
        "c1_index_page_table",
        "c2_index_page_table",
        "c1_topk_indices",
        "c2_topk_indices",
        "dsv41_cp_kv_lens",
        "dsv41_cp_live_mask",
    )

    supports_ragged_verify_graph = True
    _is_dsv41_a3_dspark_draft = False

    def __init__(
        self,
        model_runner: ModelRunner,
        speculative_step_id: int = 0,
    ):
        super().__init__(model_runner, speculative_step_id=speculative_step_id)
        self.use_graph_swa_mask = False
        cfg = model_runner.model_config
        self._dsv4_config = cfg
        tp_size = get_parallel().attn_tp_size
        self._dsv4_q_head_num = cfg.num_attention_heads // tp_size
        self._dsv4_kv_head_num = 1  # V4 MQA / latent
        self._dsv4_head_dim = cfg.head_dim
        hf = getattr(cfg, "hf_config", cfg)
        self._dsv4_index_topk = hf.index_topk
        self._dsv4_index_n_heads = hf.index_n_heads
        self._dsv4_index_head_dim = hf.index_head_dim
        self._dsv4_compress_ratios = hf.compress_ratios
        # Two-level indexer: the layer that publishes candidate blocks and the
        # consumer layers that rescore inside them. -1 / 0 on a plain V4 model.
        self._dsv41_candidate_source_layer = int(
            getattr(hf, "candidate_source_layer_id", -1)
        )
        self._dsv41_candidate_topk_blocks = int(getattr(hf, "candidate_topk_blocks", 0))
        self._dsv41_candidate_block_size = int(getattr(hf, "candidate_block_size", 0))
        # A candidate publisher is only useful with a later consumer layer;
        # resolved lazily because a draft worker empties the ratio list below.
        self._dsv41_index_source_layers = tuple(
            getattr(hf, "index_source_layer_ids", ())
        )
        # Generation, read from the model's own ratios: a draft worker empties
        # the list below, while the spec-support gate must still classify it.
        self._dsv4_is_v41_model = any(ratio in (1, 2) for ratio in hf.compress_ratios)
        if getattr(model_runner, "is_draft_worker", False):
            self._dsv4_compress_ratios = type(hf.compress_ratios)()
        self._dsv4_has_c4 = 4 in self._dsv4_compress_ratios
        self._dsv4_has_c128 = 128 in self._dsv4_compress_ratios
        # DeepSeek-V4.1 generation signal. Both generations report KVLayout.V4
        # on NPU, so the ratios themselves are the only discriminator.
        # Instance-level counterpart of ``_dsv4_is_v41_model`` above: a draft
        # worker empties the ratio list, so it stays a V4.1-family instance
        # (device arm, spec gate, mirror pin) yet owns no low-ratio compressor
        # rows to refresh.
        self._dsv4_has_low_ratio = any(
            ratio in (1, 2) for ratio in self._dsv4_compress_ratios
        )
        if self._dsv4_is_v41_model and (self._dsv4_has_c4 or self._dsv4_has_c128):
            raise ValueError(
                "DeepSeek-V4 generation mixes ratio 1/2 with ratio 4/128; the "
                "prefill-graph metadata contracts are generation-exclusive: "
                f"compress_ratios={list(self._dsv4_compress_ratios)}."
            )
        # V4.1 is device-truth-only (no host mirror consumers): pin the
        # scheduler-side seq_lens_cpu publish off for the whole model family
        # (decide_needs_cpu_seq_lens ORs backend flags — a V4 machine's
        # target backend keeps it on).
        if self._dsv4_is_v41_model:
            self.needs_cpu_seq_lens = False
        self.use_dsv41_flashmla = (
            self._dsv4_has_low_ratio
            and is_npu_arch35()
            and not self.token_to_kv_pool.v41_uses_mqsmla
        )
        if self._dsv4_has_low_ratio:
            if is_npu_arch35():
                assert self._dsv4_q_head_num == 64, (
                    "DeepSeek-V4.1 on NPU needs all 64 query heads on every rank "
                    f"(got {self._dsv4_q_head_num}): check num_attention_heads and "
                    "the attention TP size."
                )
                if self.use_dsv41_flashmla:
                    _dsv41_flashmla_failfast()
                else:
                    _dsv41_mqsmla_ops()
            else:
                try:
                    _dsv41_a3_ops()
                    _dsv41_a3_compressor_kernel()
                except ImportError as exc:
                    raise ImportError(
                        "DeepSeek-V4.1 on Ascend A3 requires sgl-kernel-npu built "
                        "with the ops_transformer bundle for CANN 9.2.0. "
                        f"Failed to import an A3 operator: {exc}"
                    ) from exc
        # FlashMLA prefill gather state: one dedup scratch per ratio pool and
        # one gathered segment cache, reset every forward.
        self._dsv41_dedup_scratch = {}
        self._dsv41_prefill_gather = {}
        self._dsv4_sliding_window_size = (
            cfg.sliding_window_size if cfg.sliding_window_size is not None else 128
        )
        self._dsv4_unique_compress_ratios = list(
            dict.fromkeys(self._dsv4_compress_ratios)
        )
        self._is_dspark_algorithm = bool(
            model_runner.spec_algorithm is not None
            and model_runner.spec_algorithm.is_dspark()
        )
        self._is_eagle_algorithm = bool(
            model_runner.spec_algorithm is not None
            and model_runner.spec_algorithm.is_eagle()
            and not model_runner.spec_algorithm.is_frozen_kv_mtp()
        )
        self._is_dspark_draft_worker = bool(
            getattr(model_runner, "is_draft_worker", False)
            and self._is_dspark_algorithm
        )
        self._is_dsv41_a3_dspark_draft = (
            self._is_dspark_draft_worker
            and self._dsv4_is_v41_model
            and not is_npu_arch35()
        )
        self._validate_spec_support(model_runner.spec_algorithm)
        if getattr(model_runner, "is_draft_worker", False):
            self._validate_draft_window_rows()
        self._dsv4_graph_tokens_per_req = int(model_runner.decode_num_tokens_per_req())
        # Draft workers run their own extend path; only the target trims late layers.
        self.enable_decoder_swa_bounded_replay: bool = (
            get_exec().features.enable_decoder_swa_bounded_replay
            and not self.is_draft_worker
        )
        # Tail metadata for the current extend; the model switches onto it at
        # late_layer_start and restores the full metadata in exit_late_layer_tail.
        self.tail_forward_metadata: Optional[ForwardMetadata] = None
        self.tail_source_kv_layer_id: Optional[int] = None
        # Prefill-graph tail: the late layers run from one eager break, so the
        # switch and the tail rows run on the live batch at every replay.  The
        # held scatter buffer maps the bucket-sized tail block back into the
        # extend layout; the captured scatter reads it by address.
        self.prefill_graph_replay_batch: Optional[ForwardBatch] = None
        self.prefill_graph_prepared_tail: Optional[ForwardMetadata] = None
        self._prefill_tail_graph_metadata: dict[tuple, Dsv41PrefillGraphMetadata] = {}
        self.tail_attention_uses_fixed_metadata = False
        self.prefill_graph_late_layer_saved: Optional[tuple] = None
        self._prefill_graph_tail_bucket_rows: Optional[int] = None
        self._bcg_tail_scatter: dict = {}
        # Encoder SWA bounded replay keeps SWA in a per-request row window; the
        # pool creates one only when the feature is resolved on.
        self.request_window = self.token_to_kv_pool.request_window
        self.enable_encoder_swa_bounded_replay = (
            self.request_window is not None and not self.is_draft_worker
        )
        # The shared worker folds the replay rows into the extend; the row
        # window then rebuilds the SWA window in one forward.
        self.folds_encoder_swa_replay = self.enable_encoder_swa_bounded_replay
        self.request_window_controller = (
            NPURequestWindowController(
                window=self.request_window,
                page_size=self.page_size,
                sliding_window=self._dsv4_sliding_window_size,
                device=self.device,
                graph_metadata=lambda: self.graph_metadata,
                graph_tokens_per_req=self._dsv4_graph_tokens_per_req,
            )
            if self.request_window is not None
            else None
        )
        self._dsv4_state_pools_by_ratio = {
            pool.ratio: pool
            for pool in self.token_to_kv_pool.compress_state_pools
            if pool is not None
        }
        # High-water mark of written page-table columns per shared graph
        # buffer; see _copy_page_table_into_graph.
        self._graph_table_high_water: dict[str, int] = {}
        # Draft-ring page table reused across steps.
        self._draft_page_tables = RingPageTableCache()
        # The prefill graph records compressor / indexer kernels, so their
        # metadata must live in stable, capacity-sized buffers.  See
        # dsv4_prefill_graph.py for the refresh contract.
        self.use_captured_forward_metadata_for_breakable_cuda_graph = (
            self._supports_dsv4_prefill_graph_capture()
        )
        # The source break and the attention call must switch together: a
        # captured attention reading a bridge written by an eager source (or
        # the reverse) is not a supported contract.  See dsv4_prefill_graph.py.
        self.low_ratio_prefill_graph = (
            self._dsv4_is_v41_model
            and self.use_captured_forward_metadata_for_breakable_cuda_graph
        )
        if self.use_captured_forward_metadata_for_breakable_cuda_graph:
            self.prefill_cuda_graph_max_batch_size = MAX_PREFILL_GRAPH_REQS
            logger.info(
                "DSV4%s NPU breakable prefill graph: %s captured, "
                "max %d request(s) per replay.",
                ".1" if self._dsv4_is_v41_model else "",
                (
                    "low-ratio sources + attention"
                    if self._dsv4_is_v41_model
                    else "compressor/indexer"
                ),
                MAX_PREFILL_GRAPH_REQS,
            )
        elif self._dsv4_is_v41_model:
            logger.info(
                "DeepSeek-V4.1 NPU prefill graph not enabled: low-ratio sources "
                "and attention stay at eager breaks."
            )

    def _supports_dsv4_prefill_graph_capture(self) -> bool:
        if not check_cuda_graph_backend(Phase.PREFILL, Backend.BREAKABLE):
            return False
        # Draft workers keep the eager prefill metadata path; their graph
        # coverage is handled by the speculative runner.
        if self.is_draft_worker:
            return False
        # A3's captured prefill state has no C1/C2 index or candidate buffers.
        if self._dsv4_has_low_ratio and not is_npu_arch35():
            return False
        parallel = get_parallel()
        if parallel.attn_cp_size != 1 or parallel.attn_dcp_size != 1:
            raise ValueError(
                "DSV4 breakable prefill graph captures the compressor and "
                "indexer and requires a model without CP/DCP. Disable "
                "--cuda-graph-backend-prefill=breakable for this model."
            )
        if self._dsv4_is_v41_model:
            return self._supports_dsv41_prefill_graph_capture()
        # Ascend 950 shares the explicit cache_mode=2 compressor state table
        # and npu.compressor with A3; its arch-specific KV / indexer fused
        # epilogs write through the same fixed loc buffers inside the segment.
        return True

    def _prefill_graph_metadata_cls(self):
        """The fixed-metadata protocol owned by this model generation."""
        if self._dsv4_is_v41_model:
            return Dsv41PrefillGraphMetadata
        return Dsv4PrefillGraphMetadata

    def _supports_dsv41_prefill_graph_capture(self) -> bool:
        """V4.1: capture the low-ratio source and attention as one dataflow.

        The caller has already rejected non-arch35 devices; this method owns
        the remaining topology and candidate-spec constraints.
        """
        parallel = get_parallel()
        if parallel.pp_size != 1:
            raise ValueError(
                "DeepSeek-V4.1 prefill graph requires PP=1 (the mHC "
                "pre-mix hand-off across pipeline stages is not wired)."
            )
        if self.request_window is not None and self._is_dspark_algorithm:
            raise ValueError(
                "NPU V4.1 breakable prefill with encoder SWA replay requires "
                "DSpark to be disabled."
            )
        self._validate_v41_candidate_spec()
        return True

    def _validate_v41_candidate_spec(self) -> None:
        ratio = self._dsv41_candidate_ratio()
        if ratio is None:
            return
        block = int(self._dsv41_candidate_block_size)
        topk_blocks = int(self._dsv41_candidate_topk_blocks)
        if block <= 0 or topk_blocks <= 0:
            raise ValueError(
                "DeepSeek-V4.1 candidate source layer is configured without "
                f"candidate_block_size/candidate_topk_blocks ({block}/{topk_blocks})."
            )
        needed = -(-int(self._dsv4_index_topk) // block)
        if needed > topk_blocks:
            logger.warning(
                "DeepSeek-V4.1 candidate blocks cover %d of the %d top-k "
                "slots (block=%d, blocks=%d); the candidate chain is a "
                "configuration-level approximation.",
                needed * block,
                self._dsv4_index_topk,
                block,
                topk_blocks,
            )

    def can_run_prefill_cuda_graph(self, forward_batch: ForwardBatch) -> bool:
        if not self._dsv4_has_low_ratio:
            return True
        # A MIXED batch replays the EXTEND graph with decode rows; V4.1's
        # extend/decode source and attention metadata are not interchangeable.
        if forward_batch.forward_mode.is_mixed():
            return False
        original = forward_batch._original_forward_mode
        if original is not None and original.is_decode():
            # A decode batch converted into a 1-token EXTEND is not the
            # verified V4.1 prefill topology; keep it eager.
            return False
        if forward_batch.forward_mode.is_idle():
            return True
        seq_lens_cpu = forward_batch.seq_lens_cpu
        if seq_lens_cpu is not None and seq_lens_cpu.numel():
            if int(seq_lens_cpu.max()) > int(self.max_kv_len):
                return False
        return True

    def vote_prefill_cuda_graph(self, batch) -> bool:
        if not self._dsv4_has_low_ratio:
            return True
        if batch.forward_mode.is_mixed():
            return False
        seq_lens_cpu = batch.seq_lens_cpu
        if seq_lens_cpu is not None and seq_lens_cpu.numel():
            if int(seq_lens_cpu.max()) > int(self.max_kv_len):
                return False
        return True

    def _validate_spec_support(self, spec_algorithm) -> None:
        """The gate for every speculative-decoding constraint of this backend.

        DeepSeek-V4.1 (ratios 1/2) runs DSpark on the STATIC verify layout only.
        Its low-ratio rows assume the STATIC request-major rectangle, so another
        spec algorithm, or a ragged mode (CAP_ACCEPT / COMPACT), would scatter
        this step's compressed rows to stale slots; both are rejected at startup.
        The generation is read from ``_dsv4_is_v41_model`` rather than the ratio
        list, which a draft worker empties.

        DSV4 (ratios 4/128) runs EAGLE / NGRAM / DSpark / DFLASH. A DFLASH verify
        batch's ``seq_lens`` already carry the draft block, so the graph max_len
        skips the draft add for it (``_is_dflash_verify``).
        """
        if spec_algorithm is None or spec_algorithm.is_none():
            return
        if not self._dsv4_is_v41_model:
            return
        # ``is_dflash_family()`` also covers DSpark (the family shares
        # DFlashVerifyInfo); gate on ``is_dspark()`` so DSpark passes.
        if not spec_algorithm.is_dspark():
            raise ValueError(
                "DeepSeek-V4.1 on NPU supports only DSpark speculative "
                f"decoding (static mode), got {spec_algorithm!r}."
            )
        ragged_mode = read_ragged_verify_mode()
        if ragged_mode is not RaggedVerifyMode.STATIC:
            raise ValueError(
                "DeepSeek-V4.1 on NPU supports only DSpark speculative "
                "decoding in static mode (SGLANG_RAGGED_VERIFY_MODE=static), "
                f"got SGLANG_RAGGED_VERIFY_MODE={ragged_mode.value!r}."
            )

    def _validate_draft_window_rows(self) -> None:
        """A draft worker's window rows must match the V4 sparse-attention op.

        The pool builder pins a draft worker to the V4 generation while the
        dispatch above infers it from the emptied ratio list; a mismatch otherwise
        surfaces inside the op at the first graph capture.
        """
        if not is_npu_arch35():
            return
        swa_pool = getattr(self.token_to_kv_pool, "swa_kv_pool", None)
        if swa_pool is None:
            return
        from sglang.srt.hardware_backend.npu.dsv4.dsv4_kv_layout import (
            NPUDSV4KVLayout,
        )

        expected = swa_pool.dsv4_arch35_packed_kv_dim
        layout = getattr(swa_pool, "layout", None)
        rows = getattr(swa_pool, "kv_cache_total_dim", None)
        if layout is not NPUDSV4KVLayout.V4_FP8 or rows != expected:
            raise ValueError(
                "draft SWA pool must use the V4 row format the V4 sparse-attention "
                f"op reads (V4_FP8/{expected}B), got {layout} with {rows}B rows"
            )

    def _is_dspark_draft_block(self, forward_batch: ForwardBatch) -> bool:
        spec_algorithm = forward_batch.spec_algorithm
        return (
            self._is_dspark_draft_worker
            and forward_batch.forward_mode.is_target_verify()
            and spec_algorithm is not None
            and spec_algorithm.is_dspark()
        )

    def _init_dspark_sparse_metadata(self, forward_batch: ForwardBatch) -> None:
        """Build block-noncausal SWA positions for a DSpark draft forward.

        Each draft token attends to the trailing window and the whole block.
        """
        fm = self.forward_metadata
        fm.ori_sparse_indices = None
        fm.ori_topk_length = None
        fm.ori_mask_mode = 4
        fm.ori_win_left = self._dsv4_sliding_window_size - 1
        fm.ori_win_right = 0

        if not self._is_dspark_draft_block(forward_batch):
            return

        block_size = int(forward_batch.spec_info.draft_token_num)
        if self._is_dsv41_a3_dspark_draft:
            # The device batch carries committed prefixes even when there is
            # no CPU mirror; the full noncausal draft block is already in KV.
            fm.actual_seq_lengths_kv = (
                forward_batch.seq_lens.to(torch.int32) + block_size
            )

        ori_sparse_indices, ori_topk_length = self._build_dspark_sparse_metadata(
            seq_lens=forward_batch.seq_lens,
            block_size=block_size,
            req_pool_indices=forward_batch.req_pool_indices,
        )
        # The query is padded to an attn_tp multiple (prepare_mlp_sync_batch),
        # but seq_lens is not, so pad the tail with -1/0 to match.
        num_padded_tokens = forward_batch.out_cache_loc.shape[0]
        if (
            not self._is_dsv41_a3_dspark_draft
            and ori_sparse_indices.shape[0] < num_padded_tokens
        ):
            pad_rows = num_padded_tokens - ori_sparse_indices.shape[0]
            indices_pad = torch.full(
                (pad_rows, ori_sparse_indices.shape[1]),
                -1,
                dtype=ori_sparse_indices.dtype,
                device=ori_sparse_indices.device,
            )
            ori_sparse_indices = torch.cat([ori_sparse_indices, indices_pad], dim=0)
            ori_topk_length = torch.cat(
                [ori_topk_length, ori_topk_length.new_zeros(pad_rows)], dim=0
            )

        fm.ori_sparse_indices = ori_sparse_indices.unsqueeze(1).contiguous()
        fm.ori_topk_length = ori_topk_length.unsqueeze(1).contiguous()
        fm.ori_mask_mode = 0
        # Keep the logical window for the legacy DSpark ABI. The kernel
        # adapter maps explicit A5 sparse attention to the released -1/-1 ABI.
        fm.ori_win_left = self._dsv4_sliding_window_size + block_size - 1
        fm.ori_win_right = 0
        if self._draft_swa_ring_size is not None:
            # Both generations index the draft ring through this per-request
            # table; the default table targets the full paged pool.
            fm.swa_page_table = self._draft_ring_page_table(
                req_pool_indices=forward_batch.req_pool_indices,
                logical_pages=self._draft_logical_pages(
                    forward_batch.seq_lens_cpu,
                    block_size,
                    seq_lens=forward_batch.seq_lens,
                ),
            )

    @property
    def _draft_swa_ring_size(self) -> Optional[int]:
        return getattr(self.token_to_kv_pool, "swa_req_ring_size", None)

    def _seed_draft_graph_page_table(self, bs, tokens_per_req) -> None:
        if not self._is_dspark_draft_worker:
            return
        if self._draft_swa_ring_size is None:
            return
        # Seed through the same per-request ring table the replay refreshes, so
        # capture and replay share one addressing path.
        table = self._draft_ring_page_table(
            req_pool_indices=torch.arange(bs, device=self.device),
            logical_pages=self._draft_logical_pages(None, tokens_per_req),
        )
        self._copy_page_table_into_graph("swa_page_table", table)

    def _draft_logical_pages(
        self,
        seq_lens_cpu,
        block_size: int,
        *,
        seq_lens: Optional[torch.Tensor] = None,
    ) -> int:
        """Logical page-table width of the draft ring; host lengths first."""
        max_seq = 0
        if seq_lens_cpu is not None:
            if torch.is_tensor(seq_lens_cpu):
                max_seq = int(seq_lens_cpu.max()) if seq_lens_cpu.numel() else 0
            else:
                values = list(seq_lens_cpu)
                max_seq = max(values) if values else 0
        if max_seq <= 0 and seq_lens is not None and seq_lens.numel():
            # No host mirror; the device read is what this path did before.
            max_seq = int(seq_lens.max())
        max_seq = max(1, max_seq)
        # The scan bound already carries the whole draft block, and the captured
        # graph table holds exactly ceil((max_context + draft) / page) pages.
        return max(1, -(-(max_seq + block_size) // self.page_size))

    def _draft_ring_page_table(self, *, req_pool_indices, logical_pages):
        ring = self._draft_swa_ring_size
        if ring is None:
            return None
        return self._draft_page_tables.table(
            req_pool_indices=req_pool_indices,
            ring_pages=ring // self.page_size,
            logical_pages=logical_pages,
        )

    def _build_dspark_sparse_metadata(
        self,
        *,
        seq_lens: torch.Tensor,
        block_size: int,
        req_pool_indices: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return [bs * block_size, K] logical KV positions and row lengths.

        Positions resolve through the paged block table; graph replay owns
        the destination buffers.
        """
        seq_lens = seq_lens.to(torch.int32)
        bs = int(seq_lens.shape[0])
        device = seq_lens.device
        swa_window = self._dsv4_sliding_window_size
        width = _dspark_sparse_width(swa_window, block_size)
        context_lens = seq_lens.clamp(max=swa_window)
        start = seq_lens - context_lens
        if req_pool_indices is not None:
            # The draft ring is empty below swa_valid_from; the window must not
            # reach past it. PD passes the prefill's mark as request-row state.
            valid_from = getattr(self.token_to_kv_pool, "swa_valid_from", None)
            if valid_from is not None:
                start = torch.maximum(
                    start.to(torch.int64),
                    valid_from.index_select(
                        0, req_pool_indices.reshape(-1).to(torch.int64)
                    ),
                ).to(torch.int32)
                # A stale PD mark can exceed the committed length; keep the
                # block addressable instead of indexing with a negative length.
                context_lens = (seq_lens.to(torch.int32) - start).clamp(min=0)

        positions = torch.full((bs, width), -1, dtype=torch.int32, device=device)
        window_col = torch.arange(swa_window, dtype=torch.int32, device=device)
        window_pos = start.unsqueeze(1) + window_col
        window_valid = window_col.unsqueeze(0) < context_lens.unsqueeze(1)
        positions[:, :swa_window] = torch.where(window_valid, window_pos, -1)

        block_off = torch.arange(block_size, dtype=torch.int32, device=device)
        block_row = torch.arange(bs, device=device).unsqueeze(1)
        positions[block_row, context_lens.unsqueeze(1) + block_off] = (
            seq_lens.unsqueeze(1) + block_off
        )

        indices = (
            positions.view(bs, 1, width)
            .expand(bs, block_size, width)
            .reshape(bs * block_size, width)
        )
        row_valid = seq_lens.repeat_interleave(block_size) > 0
        lengths = (context_lens + block_size).repeat_interleave(block_size)
        return indices, torch.where(row_valid, lengths, 0)

    def prepare_dsv4_cp_metadata(self, forward_batch: ForwardBatch) -> None:
        if getattr(self.forward_metadata, "dsv4_cp_full_fields", None) is not None:
            return
        if getattr(forward_batch, "attn_cp_metadata", None) is None:
            return
        if not forward_batch.forward_mode.is_context_parallel_extend():
            return
        if forward_batch.forward_mode.is_target_verify():
            return

        strategy = get_cp_strategy()
        if strategy is None or strategy.cp_size <= 1:
            return

        fm = self.forward_metadata
        global_positions = forward_batch.positions
        if global_positions is None:
            return

        device = global_positions.device
        num_tokens = int(global_positions.shape[0])
        local_idx = strategy.local_q_indices(num_tokens, forward_batch).to(
            device=device, dtype=torch.long
        )
        if local_idx.numel() > 0:
            # Same bound the runner uses to shard model inputs (x[:total_seq_lens]).
            shard_bound = int(
                getattr(forward_batch.attn_cp_metadata, "total_seq_lens", num_tokens)
            )
            local_idx = local_idx[local_idx < shard_bound]
        local_positions = global_positions.index_select(0, local_idx)
        # Sharded model inputs are padded to per_rank_actual_token; pad rows get
        # position 0 so per-token metadata matches the sharded q length.
        from sglang.srt.layers.cp.padding import pad_local_rows

        local_positions = pad_local_rows(
            local_positions, forward_batch.attn_cp_metadata, dim=0
        )

        extend_lens = getattr(forward_batch, "extend_seq_lens_cpu", None)
        if extend_lens is None:
            seq_lens_cpu = getattr(forward_batch, "seq_lens_cpu", None)
            if seq_lens_cpu is not None:
                extend_lens = seq_lens_cpu.tolist()
            else:
                extend_lens = [num_tokens]
        extend_lens = [int(x) for x in extend_lens]
        real_num_tokens = min(sum(extend_lens), num_tokens)

        batch_ids_parts = []
        for batch_id, length in enumerate(extend_lens):
            if length <= 0:
                continue
            batch_ids_parts.append(
                torch.full((length,), batch_id, dtype=torch.long, device=device)
            )
        if batch_ids_parts:
            batch_ids = torch.cat(batch_ids_parts, dim=0)
        else:
            batch_ids = torch.empty(0, dtype=torch.long, device=device)
        if batch_ids.shape[0] < num_tokens:
            pad_len = num_tokens - batch_ids.shape[0]
            batch_ids = torch.cat(
                [batch_ids, torch.zeros(pad_len, dtype=torch.long, device=device)],
                dim=0,
            )
        elif batch_ids.shape[0] > num_tokens:
            batch_ids = batch_ids[:num_tokens]

        local_batch_ids = batch_ids.index_select(0, local_idx)
        valid_rows = local_idx < real_num_tokens
        # Pad rows reuse request 0's page table (in-bounds) and stay invalid.
        pad_rows = local_positions.shape[0] - local_batch_ids.shape[0]
        if pad_rows > 0:
            local_batch_ids = torch.cat(
                [local_batch_ids, local_batch_ids.new_zeros(pad_rows)]
            )
            valid_rows = torch.cat([valid_rows, valid_rows.new_zeros(pad_rows)])
        seqused_kv = torch.where(
            valid_rows,
            local_positions.to(torch.int32) + 1,
            torch.ones_like(local_positions, dtype=torch.int32),
        ).clamp(min=1)

        full_fields = {
            field: getattr(fm, field, None) for field in self._DSV4_CP_LOCAL_FIELDS
        }
        setattr(fm, "dsv4_cp_full_fields", full_fields)

        def _select_rows(table: Optional[torch.Tensor]):
            if table is None:
                return None
            if local_batch_ids.numel() == 0:
                return table.new_empty((0, *table.shape[1:]))
            return table.index_select(0, local_batch_ids)

        fm.block_tables = _select_rows(full_fields["block_tables"])
        fm.swa_page_table = _select_rows(full_fields["swa_page_table"])
        if self._dsv4_has_c4:
            fm.c4_page_table = _select_rows(full_fields["c4_page_table"])
        if self._dsv4_has_c128:
            fm.c128_page_table = _select_rows(full_fields["c128_page_table"])

        local_t = int(local_positions.shape[0])
        fm.actual_seq_lengths_q = torch.arange(
            1, local_t + 1, dtype=torch.int32, device=device
        )
        fm.actual_seq_lengths_q_pa = torch.arange(
            0, local_t + 1, dtype=torch.int32, device=device
        )
        fm.actual_seq_lengths_kv = seqused_kv
        if self._dsv4_has_low_ratio:
            # Each strided query is a one-token sequence ending at its actual
            # position. This preserves both SWA and compressed causal bounds.
            slots = forward_batch.out_cache_loc.reshape(-1)
            slot_live = F.pad(
                slots >= self.page_size, (0, max(0, num_tokens - slots.numel()))
            )
            live = valid_rows.clone()
            live[: local_idx.numel()] &= slot_live.index_select(0, local_idx)
            fm.dsv41_cp_live_mask = live
            fm.dsv41_cp_kv_lens = torch.where(live, seqused_kv, 1)
            fm.actual_seq_lengths_kv = fm.dsv41_cp_kv_lens
            # Padding must never dereference an unallocated request page. Page
            # zero is reserved; the resulting query output is masked to zero.
            fm.swa_page_table = torch.where(live[:, None], fm.swa_page_table, 0)
            for ratio in self._dsv41_low_ratios():
                for suffix in ("page_table", "index_page_table"):
                    field = f"c{ratio}_{suffix}"
                    table = _select_rows(full_fields[field])
                    setattr(fm, field, torch.where(live[:, None], table, 0))
            fm.kernel_metadata = {}
            # Builders consume positions and sequence lengths in the same
            # one-query-per-row geometry as the local page tables.
            local_batch = copy.copy(forward_batch)
            local_batch.positions = local_positions
            local_batch.batch_size = local_t
            local_batch.seq_lens = fm.actual_seq_lengths_kv
            fm.kernel_metadata = self._compute_kernel_metadata(local_batch)
        else:
            fm.kernel_metadata = self._kernel_metadata_from_parts(
                bs=local_t,
                actual_seq_lengths_q_pa=fm.actual_seq_lengths_q_pa,
                actual_seq_lengths_kv=fm.actual_seq_lengths_kv,
            )
        if self._dsv4_has_c4:
            fm.c4_topk_indices = torch.full(
                (local_t, self._dsv4_index_topk),
                -1,
                dtype=torch.int32,
                device=device,
            )

        forward_batch.dsv4_cp_global_positions = global_positions
        forward_batch.dsv4_cp_local_positions = local_positions

    @contextmanager
    def use_dsv4_cp_full_metadata(self, forward_batch: ForwardBatch):
        fm = self.forward_metadata
        full_fields = getattr(fm, "dsv4_cp_full_fields", None)
        if not full_fields:
            yield
            return

        local_fields = {
            field: getattr(fm, field, None) for field in self._DSV4_CP_LOCAL_FIELDS
        }
        previous_positions = getattr(forward_batch, "positions", None)
        try:
            for field, value in full_fields.items():
                setattr(fm, field, value)
            global_positions = getattr(forward_batch, "dsv4_cp_global_positions", None)
            if global_positions is not None:
                forward_batch.positions = global_positions
            yield
        finally:
            for field, value in local_fields.items():
                setattr(fm, field, value)
            forward_batch.positions = previous_positions

    def _init_dsv4_graph_buffers(self, *, max_bs: int, max_num_tokens: int) -> None:
        device = self.device
        block_tables_shape = self.graph_metadata["block_tables"].shape
        max_pages = block_tables_shape[1]

        # -1 = invalid-page sentinel; full max_pages width keeps the replay
        # in-place copy shape-aligned across seq lengths.
        swa_max_pages = max_pages
        window = getattr(self, "request_window", None)
        if window is not None and not window.segmented:
            swa_max_pages = max(
                max_pages,
                -(
                    -(max_bs * self._dsv4_sliding_window_size + max_num_tokens)
                    // self.page_size
                ),
            )
        self.graph_metadata["swa_page_table"] = torch.full(
            (max_bs, swa_max_pages), -1, dtype=torch.int32, device=device
        )

        if self._dsv4_has_c4:
            self.graph_metadata["c4_page_table"] = torch.full(
                (max_bs, max_pages), -1, dtype=torch.int32, device=device
            )
            self.graph_metadata["c128_page_table"] = torch.full(
                (max_bs, max_pages), -1, dtype=torch.int32, device=device
            )

        # V4.1 low-ratio indexer page tables: the FULL table expanded to the
        # index pool's page granularity (full page p -> index pages
        # [k*p, k*p + k), k = blocks_per_page). One shared buffer per ratio,
        # row-sliced into each bucket's metadata and rewritten in place by the
        # replay refresh -- the same lifecycle as the page tables above.
        if self._dsv4_has_low_ratio:
            from sglang.srt.mem_cache.deepseek_v4_memory_pool import (
                DSV41_INDEX_PAGE_SIZE,
            )

            for ratio in self._dsv41_low_ratios():
                slots_per_page = self.page_size // ratio
                assert slots_per_page % DSV41_INDEX_PAGE_SIZE == 0, (
                    f"ratio-{ratio} index pages of {DSV41_INDEX_PAGE_SIZE} slots do "
                    f"not tile a FULL page of {slots_per_page} slots"
                )
                blocks_per_page = slots_per_page // DSV41_INDEX_PAGE_SIZE
                self.graph_metadata[f"dsv41_index_page_table_c{ratio}"] = torch.full(
                    (max_bs, max_pages * blocks_per_page),
                    -1,
                    dtype=torch.int32,
                    device=device,
                )

        # Sizes come from the V4 kernels' ABI rather than from probing synthetic
        # inputs. c1a/c4a/c128a/li_quant serve the V4 kernels; V4.1 sizes its own
        # buffers through the ds41 probes.
        if self._dsv4_has_c4 or self.is_draft_worker:
            attention_metadata_size = (
                npu_attention_ops.get_mixed_quant_sparse_flash_mla_metadata_size()
                if is_npu_arch35()
                else npu_attention_ops.get_sparse_flash_mla_metadata_size()
            )
        if self._dsv4_has_c4:
            for key in (
                "kernel_metadata_c1a",
                "kernel_metadata_c4a",
                "kernel_metadata_c128a",
            ):
                self.graph_metadata[key] = torch.zeros(
                    attention_metadata_size, dtype=torch.int32, device=device
                )
            self.graph_metadata["kernel_metadata_li_quant"] = torch.zeros(
                npu_indexer_ops.get_quant_lightning_indexer_metadata_size(),
                dtype=torch.int32,
                device=device,
            )

            self.graph_metadata["c4_topk_indices"] = torch.full(
                (max_num_tokens, self._dsv4_index_topk),
                -1,
                dtype=torch.int32,
                device=device,
            )
        elif self.is_draft_worker:
            # A draft worker empties the ratio list, so it matches neither
            # generation gate -- but its decode graphs still run the SWA
            # kernels, whose one dispatch table is c1a_metadata.
            self.graph_metadata["kernel_metadata_c1a"] = torch.zeros(
                attention_metadata_size, dtype=torch.int32, device=device
            )

        if self._is_dspark_draft_worker:
            block_size = self._dsv4_graph_tokens_per_req
            sparse_width = _dspark_sparse_width(
                self._dsv4_sliding_window_size, block_size
            )
            self.graph_metadata["ori_sparse_indices"] = torch.full(
                (
                    max_bs * block_size,
                    self._dsv4_kv_head_num,
                    sparse_width,
                ),
                -1,
                dtype=torch.int32,
                device=device,
            )
            self.graph_metadata["ori_topk_length"] = torch.zeros(
                (max_bs * block_size, self._dsv4_kv_head_num),
                dtype=torch.int32,
                device=device,
            )

    def init_forward_metadata_out_graph(
        self,
        forward_batch: ForwardBatch,
        in_capture: bool = False,
    ):
        bs = forward_batch.batch_size
        ragged_layout = self._dspark_ragged_verify_layout(forward_batch)
        metadata_key = (
            ("ragged_verify", int(ragged_layout.graph_num_tokens))
            if ragged_layout is not None
            else bs
        )
        if in_capture:
            self._init_dsv4_graph_metadata(
                metadata_key=metadata_key,
                forward_batch=forward_batch,
                ragged_layout=ragged_layout,
            )
        self._apply_dsv4_graph_metadata(
            metadata_key=metadata_key,
            forward_batch=forward_batch,
            in_capture=in_capture,
        )

    def init_forward_metadata_in_graph(self, forward_batch: ForwardBatch) -> None:
        fm = self.forward_metadata
        controller = self.request_window_controller
        layout = getattr(fm, "request_window_layout", None)
        window_in_graph = (
            controller is not None
            and layout is not None
            # A3 metadata is an AICPU op; keep it out of graph capture.
            and is_npu_arch35()
            and (
                forward_batch.forward_mode.is_decode()
                or forward_batch.forward_mode.is_target_verify()
            )
        )
        if window_in_graph:
            controller.refresh_graph_in_graph(layout, forward_batch)

        if getattr(fm, "dsv41_verify_metadata_in_graph", False):
            if not fm.dsv41_verify_metadata_multi_stream:
                self._build_in_graph_verify_attention_metadata(forward_batch)
                self._build_in_graph_verify_index_metadata(forward_batch)
        elif window_in_graph:
            self._refresh_graph_kernel_metadata(
                SimpleNamespace(
                    fm=fm,
                    forward_batch=forward_batch,
                    bs=int(forward_batch.batch_size),
                    graph_mode=forward_batch.forward_mode,
                )
            )
        if window_in_graph and torch.npu.is_current_stream_capturing():
            self._window_in_graph = True

    def _build_in_graph_verify_attention_metadata(
        self, forward_batch: ForwardBatch
    ) -> None:
        fm = self.forward_metadata
        # Replay stages positions, slots and seqused at fixed addresses.
        self._write_dsv41_verify_rows(
            fm,
            forward_batch.positions.reshape(-1).to(torch.int64),
            forward_batch.out_cache_loc.reshape(-1).to(torch.int64),
            fm.seqused,
            self._dsv4_graph_tokens_per_req,
        )
        self._refresh_graph_dsv41_index_page_tables(fm)
        self._dsv41_attention_kernel_metadata(forward_batch)

    def _build_in_graph_verify_index_metadata(
        self, forward_batch: ForwardBatch
    ) -> None:
        fm = self.forward_metadata
        # QLI needs unclamped final lengths, including zero for idle rows.
        kv_lens = fm.actual_seq_lengths_kv.masked_fill(fm.seqused == 0, 0)
        self._dsv41_index_kernel_metadata(forward_batch, kv_lens=kv_lens)

    def fork_layer0_verify_metadata(self, forward_batch: ForwardBatch) -> None:
        # Window refresh stays ahead of QKV because its KV store reads write_loc.
        # Prepare compression and attention metadata alongside the input mHC.
        current = torch.npu.current_stream()
        stream = getattr(self, "_npu_verify_metadata_stream", None)
        if stream is None:
            # Rehearsal initializes this handle before real graph capture.
            stream = self._npu_verify_metadata_stream = torch.npu.Stream()
        stream.wait_stream(current)
        with torch.npu.stream(stream):
            self._build_in_graph_verify_attention_metadata(forward_batch)
            self._npu_metadata_ready_event = stream.record_event()
            # QLI/QSLI uses the replay metadata already ready on this stream.
            self._build_in_graph_verify_index_metadata(forward_batch)
            self._npu_verify_index_metadata_ready_event = stream.record_event()

    def join_verify_index_metadata(self) -> None:
        """Wait for the dispatch tables just before the first indexer reads them."""
        event = getattr(self, "_npu_verify_index_metadata_ready_event", None)
        if event is not None:
            torch.npu.current_stream().wait_event(event)
            self._npu_verify_index_metadata_ready_event = None

    def _init_dsv4_graph_metadata(
        self,
        *,
        metadata_key,
        forward_batch: ForwardBatch,
        ragged_layout,
    ) -> None:
        bs = forward_batch.batch_size
        forward_mode = forward_batch.forward_mode
        device = self.device
        metadata = ForwardMetadata()
        metadata.block_tables = self.graph_metadata["block_tables"][:bs, :]
        if self.is_hybrid_swa:
            metadata.block_tables_swa = self.graph_metadata["block_tables_swa"][:bs, :]

        if forward_mode.is_target_verify() or forward_mode.is_draft_extend_v2():
            tokens_per_req = self._dsv4_graph_tokens_per_req
        else:
            tokens_per_req = 1

        if ragged_layout is not None:
            metadata.actual_seq_lengths_q_pa = ragged_layout.qo_indptr_device
            n_tok = int(ragged_layout.graph_num_tokens)
        else:
            metadata.actual_seq_lengths_q_pa = torch.arange(
                0,
                bs * tokens_per_req + tokens_per_req,
                tokens_per_req,
                dtype=torch.int32,
                device=device,
            )
            # The draft-worker host metadata op consumes this fixed graph
            # geometry without introducing a replay-time D2H synchronization.
            metadata.actual_seq_lengths_q_pa_cpu = torch.arange(
                0,
                bs * tokens_per_req + tokens_per_req,
                tokens_per_req,
                dtype=torch.int32,
            )
            n_tok = bs * tokens_per_req
        metadata.actual_seq_lengths_q = metadata.actual_seq_lengths_q_pa[1:]

        # init >=1 so the captured kernel records valid attention work; replay overwrites in-place
        metadata.actual_seq_lengths_kv = torch.ones(
            bs,
            dtype=torch.int32,
            device=device,
        )

        metadata.swa_page_table = self.graph_metadata["swa_page_table"][:bs, :]
        metadata.swa_loc = torch.zeros(n_tok, dtype=torch.int64, device=device)
        self._seed_draft_graph_page_table(bs, tokens_per_req)
        metadata.dsv4_max_input_capacity = tokens_per_req
        # C2 addresses a bank per request; C4/C128 use explicit token locations.
        metadata.dsv4_cycle_state_block_table = (
            torch.zeros(bs, dtype=torch.int32, device=device)
            if 2 in self._dsv4_compress_ratios
            else None
        )
        metadata.dsv4_explicit_state_block_tables = {
            ratio: torch.full(
                (bs, (2 if ratio == 4 else 1) * ratio + tokens_per_req),
                state_pool.dummy_state_loc,
                dtype=torch.int32,
                device=device,
            )
            for ratio, state_pool in self._dsv4_state_pools_by_ratio.items()
            if ratio in (4, 128)
        }

        metadata.start_pos = torch.zeros(bs, dtype=torch.int32, device=device)
        metadata.seqused = torch.zeros(bs, dtype=torch.int32, device=device)
        metadata.dsv41_verify_metadata_in_graph = (
            self._dsv4_has_low_ratio
            and self._is_dspark_algorithm
            and not self.is_draft_worker
            and forward_mode.is_target_verify()
            and ragged_layout is None
            and is_npu_arch35()
        )
        metadata.dsv41_verify_metadata_multi_stream = (
            metadata.dsv41_verify_metadata_in_graph
            and envs.SGLANG_NPU_DSV41_VERIFY_METADATA_MULTI_STREAM.get()
            # Other PP stages have no local layer 0 to issue the fork.
            and get_parallel().pp_size == 1
        )
        metadata.kernel_metadata = {}
        if (
            not is_npu_arch35()
            and self._dsv4_has_low_ratio
            and forward_mode.is_target_verify()
        ):
            capture_prefix = forward_batch.seq_lens.to(torch.int32)
            metadata.actual_seq_lengths_kv.copy_(
                torch.where(
                    capture_prefix > 0,
                    capture_prefix + tokens_per_req,
                    torch.zeros_like(capture_prefix),
                )
            )

        T = n_tok
        if self._dsv4_has_c4:
            c4_pad = min(n_tok, n_tok // 4 + bs)
            c128_pad = min(n_tok, n_tok // 128 + bs)
            metadata.c4_page_table = self.graph_metadata["c4_page_table"][:bs, :]
            metadata.c128_page_table = self.graph_metadata["c128_page_table"][:bs, :]
            # Slot-map seeds follow the writer ABI: mqsmla (Ascend 950) skips
            # -1, the legacy writers skip 0 (see _loc_pad_value).
            metadata.c4_loc = torch.full(
                (c4_pad,), _loc_pad_value(), dtype=torch.int64, device=device
            )
            metadata.c128_loc = torch.full(
                (c128_pad,), _loc_pad_value(), dtype=torch.int64, device=device
            )
            metadata.positions_cmp_padding_c4 = torch.zeros(
                c4_pad, dtype=torch.int64, device=device
            )
            metadata.positions_cmp_padding_c128 = torch.zeros(
                c128_pad, dtype=torch.int64, device=device
            )
            # c1a/c4a/c128a/li_quant are the V4 kernels' metadata buffers only.
            metadata.kernel_metadata.update(
                {
                    "c1a_metadata": self.graph_metadata["kernel_metadata_c1a"],
                    "c4a_metadata": self.graph_metadata["kernel_metadata_c4a"],
                    "c128a_metadata": self.graph_metadata["kernel_metadata_c128a"],
                    "li_quant_metadata": self.graph_metadata[
                        "kernel_metadata_li_quant"
                    ],
                }
            )
            metadata.c4_topk_indices = self.graph_metadata["c4_topk_indices"][:T, :]
        elif self.is_draft_worker:
            # Draft worker decode graphs run the SWA kernels only; c1a is the
            # one dispatch table they read. Replay refreshes it in place via
            # _refresh_graph_kernel_metadata.
            metadata.kernel_metadata["c1a_metadata"] = self.graph_metadata[
                "kernel_metadata_c1a"
            ]

        if self._dsv4_has_low_ratio:
            # The live-row mask the captured graphs read; filled per replay by
            # _refresh_graph_seq_metadata (never traced inside the graph).
            metadata.dsv41_live_mask_buf = torch.zeros(
                bs * tokens_per_req, dtype=torch.bool, device=device
            )
            # V4.1: MQSMLA/QLI dispatch tables plus window/topk-length buffers.
            self._init_dsv41_graph_metadata(
                metadata, bs, tokens_per_req, device, forward_batch=forward_batch
            )

        # Bind the request-window layout after _init_dsv41_graph_metadata,
        # which allocates its window buffers and would otherwise overwrite it.
        if self.request_window_controller is not None:
            self.request_window_controller.init_graph_metadata(metadata, forward_batch)

        metadata.ori_sparse_indices = None
        metadata.ori_topk_length = None
        metadata.ori_mask_mode = 4
        metadata.ori_win_left = self._dsv4_sliding_window_size - 1
        metadata.ori_win_right = 0
        if self._is_dspark_draft_worker and forward_mode.is_target_verify():
            metadata.ori_sparse_indices = self.graph_metadata["ori_sparse_indices"][:T]
            metadata.ori_sparse_indices.fill_(-1)
            metadata.ori_sparse_indices[:, :, 0] = 0
            metadata.ori_topk_length = self.graph_metadata["ori_topk_length"][:T]
            metadata.ori_topk_length.zero_()
            metadata.ori_mask_mode = 0
            # Match eager metadata: preserve the logical window until the
            # kernel adapter selects the released or legacy operator ABI.
            metadata.ori_win_left = self._dsv4_sliding_window_size + tokens_per_req - 1
            metadata.ori_win_right = 0

        if self._is_dsv41_a3_dspark_draft:
            metadata.kernel_metadata["c1a_metadata"].copy_(
                self._dsv41_a3_draft_kernel_metadata(bs, metadata=metadata)
            )

        self.graph_metadata[metadata_key] = metadata

    def _copy_page_table_into_graph(self, key: str, src: torch.Tensor) -> None:
        # Graph page tables live in buffers shared across bs buckets (each
        # bucket's metadata holds a row slice), refreshed in place on replay.
        full = self.graph_metadata[key]
        r, c = src.shape
        full[:r, :c].copy_(src)
        high = self._graph_table_high_water.get(key, 0)
        if c < high:
            # Full height, not just this replay's slice: other buckets'
            # replays may have written rows beyond this bucket's row count.
            full[:, c:high].fill_(-1)
        elif c > high:
            self._graph_table_high_water[key] = c

    @staticmethod
    def _copy_1d_with_zero_tail(dst: torch.Tensor, src: Optional[torch.Tensor]) -> None:
        if src is None:
            dst.zero_()
            return
        n = src.numel()
        assert n <= dst.shape[0], (
            f"graph replay 1D metadata overflow: src={n} > dst={dst.shape[0]}"
        )
        if n > 0:
            if src.dtype != dst.dtype:
                src = src.to(dst.dtype)
            dst[:n].copy_(src)
        if n < dst.shape[0]:
            dst[n:].fill_(_loc_pad_value())

    @staticmethod
    def _stable_compact_1d(
        dst: torch.Tensor,
        values: torch.Tensor,
        keep: torch.Tensor,
        fill: int = 0,
    ) -> None:
        """Compact selected values into a fixed graph buffer without NonZero.

        For every selected element, ``cumsum(keep) - 1`` is exactly its ordinal
        in ``nonzero(keep)``.  Selected elements therefore have unique scatter
        destinations, while rejected elements contribute integer zero only.
        This preserves the stable boolean-index order without a dynamic output
        shape or a device-to-host size read.

        The scatter *adds* into ``dst``, so it must start at zero: filling it
        with ``fill`` first would corrupt every written slot.  The tail rows
        beyond the written count are masked in with ``fill`` afterwards (V4.1
        passes its ``_DSV41_SLOT_SKIP``); device-only, aclgraph-safe.
        """
        values = values.reshape(-1)
        keep = keep.reshape(-1)
        if values.numel() != keep.numel():
            raise ValueError(
                "stable compact requires value/mask size equality, got "
                f"{values.numel()} and {keep.numel()}"
            )
        dst.zero_()
        if dst.numel() == 0 or values.numel() == 0:
            if fill != 0:
                dst.fill_(fill)
            return

        ranks = torch.cumsum(keep.to(torch.int64), dim=0) - 1
        in_bounds = keep & (ranks < dst.numel())
        safe_ranks = ranks.clamp(min=0, max=dst.numel() - 1)
        compact_values = torch.where(
            in_bounds,
            values.to(dst.dtype),
            torch.zeros_like(values, dtype=dst.dtype),
        )
        dst.scatter_add_(0, safe_ranks, compact_values)
        if fill != 0:
            # Written slots are exactly [0, kept); summing keeps the count
            # on device.
            kept = in_bounds.to(torch.int64).sum()
            tail = torch.arange(dst.numel(), device=dst.device) >= kept
            dst.masked_fill_(tail, fill)

    def _resolve_replay_lengths(
        self,
        forward_batch: ForwardBatch,
        *,
        graph_mode,
        runtime_mode,
        bs: int,
        raw_bs: int,
        tokens_per_bs: int,
        ragged_layout,
        verify_lens: Optional[torch.Tensor],
        mirrorless: bool,
        device,
    ):
        """Replay length derivation: ``(live, live_host, final_host,
        verify_lens_host)`` — the single home of the mirror-availability x
        spec-algorithm matrix. ``live`` is the device truth both generations
        consume. V4.1 instances (``_dsv4_is_v41_model`` — the target and its
        draft worker, read from the model's own ratios) own no mirror
        consumers and take the device arm below whether or not the batch
        carries a CPU mirror; the ``*_host`` tensors feed the c4/c128 mirror
        pipeline — except final_host, whose max feeds final_max_len (the SWA
        copy width) on non-mirrorless replays."""
        is_idle_replay = runtime_mode.is_idle()
        if self._dsv4_is_v41_model:
            # Device seq_lens is the live (committed-prefix) length. Rows
            # beyond raw_bs (padding/ghosts) are forced to live=0 — operators
            # bound their fetches by the seq lens, so a ghost row's value
            # never feeds a real read.
            if is_idle_replay:
                return (
                    torch.zeros(bs, dtype=torch.int32, device=device),
                    None,
                    None,
                    None,
                )
            if graph_mode.is_target_verify():
                live = torch.zeros(bs, dtype=torch.int32, device=device)
                live[:raw_bs].copy_(forward_batch.seq_lens[:raw_bs])
            else:
                live = forward_batch.seq_lens[:bs].to(torch.int32)
            return live, None, None, None
        # Host mirror of the ragged verify lengths for compressor position
        # planning; the graph-owned Q indptr stays device-side. Replaceable
        # by an NPU metadata kernel without changing the captured interface.
        verify_lens_host = (
            None
            if ragged_layout is None
            else (verify_lens if mirrorless else verify_lens.cpu())
        )
        if mirrorless:
            # Device seq_lens is the live (committed-prefix) length; final is
            # derived on device. Rows beyond raw_bs (padding/ghosts) are forced
            # to live=0, matching the replay idle semantics.
            raw_seq_lens = forward_batch.seq_lens[:bs].to(torch.int64)
            if is_idle_replay:
                live_host = torch.zeros_like(raw_seq_lens)
                final_host = live_host
            elif graph_mode.is_target_verify():
                live_host = torch.zeros_like(raw_seq_lens)
                live_host[:raw_bs] = raw_seq_lens[:raw_bs]
                if ragged_layout is not None:
                    # Query rows beyond raw_bs are graph-tier ghosts: no
                    # compressor state is allocated for them.
                    window = verify_lens_host.clone()
                    window[raw_bs:].zero_()
                    final_host = live_host + window
                else:
                    final_host = live_host + int(tokens_per_bs)
            else:
                live_host = raw_seq_lens
                final_host = live_host
            live = live_host.to(device=device, dtype=torch.int32)
            return live, live_host, final_host, verify_lens_host

        raw_seq_lens_cpu = forward_batch.seq_lens_cpu[:bs]
        if graph_mode.is_target_verify():
            explicit_live_cpu = getattr(
                getattr(forward_batch, "spec_info", None),
                "live_seq_lens_cpu",
                None,
            )
            if is_idle_replay:
                live_host = torch.zeros_like(raw_seq_lens_cpu)
                final_host = live_host
            elif self._is_dspark_algorithm or explicit_live_cpu is not None:
                # DSpark/DFLASH temporarily expand seq_lens_cpu to the final
                # target-verify length and carry the committed/live prefix
                # separately. Graph replay batches are lightweight namespace
                # views and do not necessarily retain spec_algorithm.
                final_host = raw_seq_lens_cpu
                live_host = None
                if explicit_live_cpu is None:
                    # DSpark draft-block forward uses TARGET_VERIFY mode
                    # but its reusable spec_info does not carry
                    # live_seq_lens_cpu. Recover the committed/live
                    # prefix from the expanded KV lengths.
                    live_host = torch.clamp(final_host - int(tokens_per_bs), min=0)
                else:
                    explicit_live_cpu = torch.as_tensor(
                        explicit_live_cpu,
                        dtype=final_host.dtype,
                        device=final_host.device,
                    ).flatten()

                    live_host = torch.zeros_like(final_host)
                    num_live_rows = min(
                        raw_bs if ragged_layout is not None else bs,
                        explicit_live_cpu.numel(),
                    )
                    if num_live_rows > 0:
                        live_host[:num_live_rows].copy_(
                            explicit_live_cpu[:num_live_rows]
                        )

                if ragged_layout is not None:
                    # Query rows beyond raw_bs are graph-tier ghosts. Keep
                    # their Q indptr geometry intact, but do not allocate/write
                    # target compressor state for them.
                    window = verify_lens_host.clone()
                    window[raw_bs:].zero_()
                    final_host = live_host + window
            else:
                # EAGLE and the other uniform verify callers keep seq_lens_cpu
                # at the committed/live prefix length.
                live_host = raw_seq_lens_cpu
                final_host = live_host + int(tokens_per_bs)
            if is_idle_replay:
                # Idle dummies carry seq_lens == 1 (see _dsv41_live_row_mask);
                # the CPU path zeroes live rows, so mirror that on device.
                live = torch.zeros(bs, dtype=torch.int32, device=device)
            else:
                live = live_host.to(device=device, dtype=torch.int32)
        else:
            live_host = raw_seq_lens_cpu
            final_host = live_host
            if (
                forward_batch.seq_lens is not None
                and forward_batch.seq_lens.device.type != "cpu"
            ):
                live = forward_batch.seq_lens[:bs].to(dtype=torch.int32)
            else:
                live = live_host.to(device=device, dtype=torch.int32)
        return live, live_host, final_host, verify_lens_host

    def _build_dsv4_graph_replay_ctx(self, forward_batch: ForwardBatch):
        graph_mode = forward_batch.forward_mode
        runtime_mode = getattr(forward_batch, "actual_forward_mode", None) or graph_mode
        bs = forward_batch.batch_size
        num_padding = int(getattr(forward_batch, "num_padding", 0) or 0)

        raw_bs = bs - num_padding
        # Mirrorless replay: no host mirror; live/final derivations stay on
        # device and the ctx.v4 host fields alias device tensors.
        mirrorless = forward_batch.seq_lens_cpu is None

        device = forward_batch.seq_lens.device
        tokens_per_bs = (
            self._dsv4_graph_tokens_per_req
            if graph_mode.is_target_verify() or graph_mode.is_draft_extend_v2()
            else 1
        )
        ragged_layout = self._dspark_ragged_verify_layout(forward_batch)
        verify_lens = (
            ragged_layout.verify_lens.to(device=device, dtype=torch.int32)
            if ragged_layout is not None
            else None
        )
        is_idle_replay = runtime_mode.is_idle()

        live_seq_lens, live_host, final_host, verify_lens_host = (
            self._resolve_replay_lengths(
                forward_batch,
                graph_mode=graph_mode,
                runtime_mode=runtime_mode,
                bs=bs,
                raw_bs=raw_bs,
                tokens_per_bs=tokens_per_bs,
                ragged_layout=ragged_layout,
                verify_lens=verify_lens,
                mirrorless=mirrorless,
                device=device,
            )
        )

        # Device truth of the final (window-inclusive) KV lengths, derived
        # once: decode/idle alias live; ragged verify masks the ghost rows'
        # window; static verify adds the window width. Byte-equal to the host
        # derivations it replaces (a DSpark static-verify padding row is
        # where-guarded on live>0 or bounded by final_max_len).
        if not graph_mode.is_target_verify() or is_idle_replay:
            final_seq_lens = live_seq_lens
        elif ragged_layout is not None:
            window = verify_lens.clone()
            window[raw_bs:].zero_()
            final_seq_lens = live_seq_lens + window
        else:
            final_seq_lens = live_seq_lens + int(tokens_per_bs)

        return SimpleNamespace(
            forward_batch=forward_batch,
            fm=self.forward_metadata,
            graph_mode=graph_mode,
            runtime_mode=runtime_mode,
            is_idle_replay=is_idle_replay,
            mirrorless=mirrorless,
            bs=bs,
            raw_bs=raw_bs,
            tokens_per_bs=tokens_per_bs,
            ragged_layout=ragged_layout,
            verify_lens=verify_lens,
            device=device,
            # Shared device truth: the only block V4.1 refreshes may read.
            live_seq_lens=live_seq_lens,
            final_seq_lens=final_seq_lens,
            # Live lengths as ``_resolve_replay_lengths`` derived them: a host
            # tensor when the mirror exists, a device tensor mirrorless, None
            # for V4.1 instances (device-only). Feeds the draft ring's
            # logical-page planning host-first, without a device read.
            live_host=live_host,
            # Host scalar of max(final_host), a c4/c128 non-mirrorless
            # replay's SWA copy width; None otherwise (width consumers fall
            # back to the hint or the captured width).
            final_max_len=(
                None
                if mirrorless or self._dsv4_is_v41_model
                else (int(final_host.max()) if bs > 0 else 0)
            ),
            # V4-only host mirrors (device tensors under mirrorless); None
            # for V4.1 and the ratio-less draft worker.
            v4=(
                None
                if not (self._dsv4_has_c4 or self._dsv4_has_c128)
                else SimpleNamespace(
                    live_host=live_host,
                    final_host=final_host,
                    verify_lens_host=verify_lens_host,
                )
            ),
        )

    def _refresh_graph_seq_metadata(self, ctx) -> None:
        fm = ctx.fm
        if ctx.ragged_layout is not None:
            fm.actual_seq_lengths_q_pa.copy_(
                ctx.ragged_layout.qo_indptr_device.to(
                    device=ctx.device, dtype=torch.int32
                )
            )
        attn_seq_lens = ctx.live_seq_lens
        if ctx.graph_mode.is_target_verify():
            # ctx.final_seq_lens is the device truth derived once in the ctx
            # builder (window-inclusive for verify; a live row's final length
            # is never its live prefix length, so the where never picks live).
            attn_seq_lens = torch.where(
                ctx.live_seq_lens > 0, ctx.final_seq_lens, ctx.live_seq_lens
            )
        self._refresh_v4_seq_lens_mirror(ctx)
        # Refresh the live-row mask the captured graphs read; this is the only
        # live mask the replay's in-graph length recompute sees. V4.1 only
        # (the buffer does not exist otherwise).
        mask_buf = getattr(fm, "dsv41_live_mask_buf", None)
        if mask_buf is not None:
            if ctx.graph_mode.is_target_verify():
                per_req = ctx.final_seq_lens[: ctx.bs] > int(ctx.tokens_per_bs)
                mask = per_req.repeat_interleave(int(ctx.tokens_per_bs))
            else:
                # Seq-len liveness, distinct from the window's slot mask; keep
                # both until the combined semantics are validated on hardware.
                mask = ctx.live_seq_lens[: ctx.bs] > 0
            mask_buf.copy_(mask.to(mask_buf.dtype))
        fm.actual_seq_lengths_kv.copy_(attn_seq_lens.clamp(min=1))

    def _refresh_cycle_state_block_table(self, ctx) -> None:
        """Cycle request-bank table: one bank id per request."""
        table = ctx.fm.dsv4_cycle_state_block_table
        if table is not None:
            table.copy_(ctx.forward_batch.req_pool_indices[: ctx.bs])

    def _refresh_graph_decode_rows(self, ctx) -> None:
        """Decode replay rows: shared seq scalars (start_pos = last live
        position, seqused = live flag), then each generation's slots and
        paddings. Idle replays feed zero-length rows through the same
        formulas; the draft worker (empty ratio list) skips both halves.
        """
        fm = ctx.fm
        valid = ctx.live_seq_lens > 0
        positions_last = torch.clamp(ctx.live_seq_lens - 1, min=0)
        fm.start_pos.copy_(positions_last.to(torch.int32))
        fm.seqused.copy_(valid.to(torch.int32))
        if ctx.v4 is not None:
            self._refresh_v4_decode_compress_1d(ctx, valid, positions_last)
        if self._dsv4_has_low_ratio:
            self._refresh_graph_dsv41_1d(ctx)

    def _refresh_graph_verify_rows(self, ctx) -> None:
        """Verify replay rows for the compression-owning generation. The DSpark
        draft worker (empty ratio list) plans none: its block forward is served
        by _refresh_graph_dspark_sparse_metadata. Idle replays neutralize the
        owner's buffers; live replays write the shared verify scalars
        (start_pos = live prefix, seqused = live rows x window, or per-request
        verify lengths under a ragged layout) then the owner's rows.
        """
        if not (ctx.v4 is not None or self._dsv4_has_low_ratio):
            return
        if ctx.is_idle_replay:
            if self._dsv4_has_low_ratio:
                self._clear_graph_dsv41_verify_metadata(ctx)
            else:
                self._clear_v4_verify_metadata(ctx)
            return
        fm = ctx.fm
        valid = ctx.live_seq_lens[: ctx.bs] > 0
        if self._dsv4_has_low_ratio and not is_npu_arch35():
            valid &= torch.arange(ctx.bs, device=ctx.device) < ctx.raw_bs
            fm.start_pos.copy_(
                torch.where(
                    valid, ctx.live_seq_lens, torch.zeros_like(ctx.live_seq_lens)
                )
            )
        else:
            fm.start_pos.copy_(ctx.live_seq_lens.to(torch.int32))
        if ctx.ragged_layout is not None:
            fm.seqused.copy_(
                torch.where(valid, ctx.verify_lens, torch.zeros_like(ctx.verify_lens))
            )
        else:
            fm.seqused.copy_(
                (valid.to(torch.int32) * int(ctx.tokens_per_bs)).to(device=ctx.device)
            )
        if self._dsv4_has_low_ratio:
            if not getattr(fm, "dsv41_verify_metadata_in_graph", False):
                self._refresh_graph_dsv41_verify_1d(ctx)
        else:
            self._refresh_v4_verify_compress_1d(ctx)

    def _refresh_graph_explicit_state_block_tables(self, ctx) -> None:
        fm = ctx.fm
        for ratio, fixed_table in fm.dsv4_explicit_state_block_tables.items():
            fixed_table.copy_(
                _build_explicit_state_block_table(
                    compress_ratio=ratio,
                    coff=2 if ratio == 4 else 1,
                    state_pool=self._dsv4_state_pools_by_ratio[ratio],
                    token_to_kv_pool=self.token_to_kv_pool,
                    req_to_token=self.req_to_token,
                    req_pool_indices=ctx.forward_batch.req_pool_indices[: ctx.bs],
                    start_pos=fm.start_pos,
                    cu_seqlens=fm.actual_seq_lengths_q_pa,
                    seqused=fm.seqused,
                    max_input_capacity=fm.dsv4_max_input_capacity,
                )
            )

    def _refresh_graph_swa_metadata_direct(self, ctx) -> None:
        fm = ctx.fm
        layout = getattr(fm, "request_window_layout", None)
        if layout is not None:
            # fm.swa_loc aliases layout.write_loc, refreshed in place; the
            # window page table is fixed per bucket and bound at capture.
            return
        ring = self._draft_swa_ring_size
        if ring is not None:
            req, positions = ring_req_positions(
                ctx.forward_batch.req_pool_indices, ctx.forward_batch.positions
            )
            self._copy_1d_with_zero_tail(fm.swa_loc, ring_row_loc(req, positions, ring))
            # The ring page table is refreshed with the draft sparse indices.
            return
        swa_loc = self.token_to_kv_pool.translate_loc_from_full_to_swa(
            ctx.forward_batch.out_cache_loc
        ).to(torch.int64)
        self._copy_1d_with_zero_tail(fm.swa_loc, swa_loc)

        swa_src = (
            fm.block_tables_swa if fm.block_tables_swa is not None else fm.block_tables
        )
        max_seq_len_host = getattr(ctx.forward_batch, "max_seq_len_host", None)
        if ctx.bs > 0 and ctx.final_max_len is not None:
            max_len = ctx.final_max_len
            max_seq_pages = (max_len + self.page_size - 1) // self.page_size
            if 0 < max_seq_pages < swa_src.shape[1]:
                swa_src = swa_src[:, :max_seq_pages]
        elif ctx.bs > 0 and max_seq_len_host:
            # No CPU mirror width (mirrorless replay, or a mirror-less
            # generation): bound by the scheduler's hint, else the full
            # captured width.
            max_seq_pages = min(
                (max_seq_len_host + 2 * self.page_size - 1) // self.page_size,
                swa_src.shape[1],
            )
            if 0 < max_seq_pages < swa_src.shape[1]:
                swa_src = swa_src[:, :max_seq_pages]
        # Without a hint or a mirror width: copy the full captured width (stale
        # columns are never read beyond each request's seq lens).
        self._copy_page_table_into_graph("swa_page_table", swa_src)

    def _refresh_graph_dspark_sparse_metadata(self, ctx) -> None:
        if not (self._is_dspark_draft_worker and ctx.graph_mode.is_target_verify()):
            return

        dst = ctx.fm.ori_sparse_indices
        topk_dst = ctx.fm.ori_topk_length
        if dst is None or topk_dst is None:
            raise RuntimeError(
                "DSpark NPU graph replay is missing its captured "
                "ori_sparse_indices/ori_topk_length buffers."
            )

        if ctx.is_idle_replay:
            dst.fill_(-1)
            dst[:, :, 0] = 0
            topk_dst.zero_()
            return

        # The graph replay view leaves ``out_cache_loc`` unpadded, so metadata is
        # built for real requests only.
        src, src_len = self._build_dspark_sparse_metadata(
            seq_lens=ctx.live_seq_lens[: ctx.raw_bs],
            block_size=ctx.tokens_per_bs,
            req_pool_indices=ctx.forward_batch.req_pool_indices[: ctx.raw_bs],
        )
        src = src.unsqueeze(1)
        if (
            src.ndim != dst.ndim
            or src.shape[0] > dst.shape[0]
            or src.shape[1:] != dst.shape[1:]
        ):
            raise RuntimeError(
                "DSpark NPU graph sparse-index shape mismatch: "
                f"runtime={tuple(src.shape)}, captured={tuple(dst.shape)}."
            )
        # A graph bucket can contain padded request rows.  Keep those rows
        # valid for capture/replay while replacing only the live prefix.
        dst.fill_(-1)
        dst[: src.shape[0]].copy_(src)
        if src.shape[0] < dst.shape[0]:
            dst[src.shape[0] :, :, 0] = 0
        topk_dst.zero_()
        topk_dst[: src_len.shape[0], 0].copy_(src_len)

        if self._draft_swa_ring_size is not None:
            table = self._draft_ring_page_table(
                req_pool_indices=ctx.forward_batch.req_pool_indices[: ctx.raw_bs],
                logical_pages=self._draft_logical_pages(
                    ctx.live_host[: ctx.raw_bs] if ctx.live_host is not None else None,
                    ctx.tokens_per_bs,
                    seq_lens=ctx.live_seq_lens[: ctx.raw_bs],
                ),
            )
            self._copy_page_table_into_graph("swa_page_table", table)

    def _refresh_graph_kernel_metadata(self, ctx) -> None:
        fm = ctx.fm
        if self._dsv4_has_low_ratio:
            # V4.1: the ds41 metadata ops recompute and refresh the graph
            # buffers in place (kernel_metadata.get(key) refresh).
            self._refresh_graph_dsv41_kernel_metadata(ctx)
            return
        kernel_metadata_new = self._kernel_metadata_from_parts(
            bs=ctx.bs,
            actual_seq_lengths_q_pa=fm.actual_seq_lengths_q_pa,
            actual_seq_lengths_kv=fm.actual_seq_lengths_kv,
        )
        for key in (
            "c1a_metadata",
            "c4a_metadata",
            "c128a_metadata",
            "li_quant_metadata",
        ):
            if key in kernel_metadata_new:
                fm.kernel_metadata[key].copy_(kernel_metadata_new[key])
        if self._dsv4_has_c4:
            fm.c4_topk_indices.fill_(-1)

    def _stage_dsv4_graph_block_tables(
        self,
        metadata_key,
        forward_batch: ForwardBatch,
        in_capture: bool,
    ):
        """Stage the bucket's request page tables (capture and replay): the
        widest live/final KV length bounds the copied column range, so the
        zeroed tail never carries stale page ids into a replay."""
        metadata = self.graph_metadata[metadata_key]
        bs = forward_batch.batch_size
        req_pool_indices = forward_batch.req_pool_indices
        seq_lens_cpu = (
            forward_batch.seq_lens.cpu() if in_capture else forward_batch.seq_lens_cpu
        )
        forward_mode = forward_batch.forward_mode
        spec_info = forward_batch.spec_info

        if seq_lens_cpu is not None:
            max_len = seq_lens_cpu[:bs].max().item()
            is_dflash_verify = (
                spec_info is not None
                and spec_info.spec_input_type == SpecInputType.DFLASH_VERIFY
            )
            if forward_mode.is_target_verify() and not is_dflash_verify:
                max_len += self.speculative_num_draft_tokens
            elif forward_mode.is_decode_or_idle() and spec_info is not None:
                max_len += self.speculative_step_id + 1
            max_seq_pages = (max_len + self.page_size - 1) // self.page_size
        else:
            # Mirrorless: bound by the scheduler's max_seq_len_host hint
            # (+1 page overlap-lag slack) when available, else the full
            # captured width.
            hint = getattr(forward_batch, "max_seq_len_host", None)
            max_len = (
                hint + self.page_size
                if hint
                else metadata.block_tables.shape[1] * self.page_size
            )
            max_seq_pages = min(
                (max_len + self.page_size - 1) // self.page_size,
                metadata.block_tables.shape[1],
            )

        if self.is_hybrid_swa and self.full_to_swa_index_mapping is not None:
            full_page_locs = self.req_to_token[
                req_pool_indices[:bs],
                0 : max_len : self.page_size,
            ]
            swa_page_table = (
                self.full_to_swa_index_mapping[full_page_locs] // self.page_size
            )
            metadata.block_tables_swa[:bs, :max_seq_pages].copy_(swa_page_table)
            metadata.block_tables_swa[:bs, max_seq_pages:].fill_(0)

        metadata.block_tables[:bs, :max_seq_pages].copy_(
            self.req_to_token[req_pool_indices[:bs], 0 : max_len : self.page_size]
            // self.page_size
        )
        metadata.block_tables[:bs, max_seq_pages:].fill_(0)
        return metadata

    def _refresh_dsv4_graph_replay(self, ctx) -> None:
        """Replay refresh pipeline in dependency order: shared request bank
        and sequence lengths, generation page tables, mode-specific rows, then
        the shared tail. Dispatch only — the bodies live in the owning class
        or mixin."""
        # Shared: request bank + sequence lengths/masks (both generations).
        self._refresh_cycle_state_block_table(ctx)
        self._refresh_graph_seq_metadata(ctx)
        window_layout = getattr(ctx.fm, "request_window_layout", None)
        if (
            window_layout is not None
            and not self._window_in_graph
            and self.request_window_controller is not None
        ):
            # Eager fallback for capture paths without the in-graph hook.
            self.request_window_controller.refresh_graph_in_graph(
                window_layout, ctx.forward_batch
            )

        # Generation page tables.
        self._refresh_v4_compress_page_tables(ctx)
        verify_metadata_in_graph = getattr(
            ctx.fm, "dsv41_verify_metadata_in_graph", False
        )
        if (
            self._dsv4_has_low_ratio
            and not verify_metadata_in_graph
            and not ctx.is_idle_replay
        ):
            self._refresh_graph_dsv41_index_page_tables(ctx.fm)

        # Mode-specific row planning: shared seq scalars, then the owning
        # generation's slots and compression paddings.
        if ctx.graph_mode.is_decode():
            self._refresh_graph_decode_rows(ctx)
        elif ctx.graph_mode.is_target_verify():
            self._refresh_graph_verify_rows(ctx)

        # Tail refresh shared by both generations.
        self._refresh_graph_explicit_state_block_tables(ctx)
        self._refresh_graph_swa_metadata_direct(ctx)
        self._refresh_graph_dspark_sparse_metadata(ctx)
        if not verify_metadata_in_graph and (
            window_layout is None or not self._window_in_graph
        ):
            self._refresh_graph_kernel_metadata(ctx)

        self.forward_metadata = ctx.fm

    def _apply_dsv4_graph_metadata(
        self,
        *,
        metadata_key,
        forward_batch: ForwardBatch,
        in_capture: bool,
    ) -> None:
        """Capture/replay entry: stage the bucket's request page tables and
        bind it as the active metadata; replays then refresh in place every
        buffer the captured graphs read by address."""
        self.forward_metadata = self._stage_dsv4_graph_block_tables(
            metadata_key, forward_batch, in_capture
        )
        self.graph_mode = True
        if in_capture:
            return
        ctx = self._build_dsv4_graph_replay_ctx(forward_batch)
        self._refresh_dsv4_graph_replay(ctx)

    def _init_cycle_state_block_table(self, forward_batch: ForwardBatch) -> None:
        # Ratio-2 compressors address one cycle bank per request on A3 and A5.
        self.forward_metadata.dsv4_cycle_state_block_table = (
            _build_cycle_state_block_table(forward_batch.req_pool_indices)
            if 2 in self._dsv4_compress_ratios
            else None
        )

    def _build_npu_compress_metadata(self, forward_batch: ForwardBatch) -> None:
        """Eager compress-metadata dispatch: shared fm fields first, then the
        compression-owning generation's builder."""
        fm = self.forward_metadata
        forward_mode = forward_batch.forward_mode
        is_decode = forward_mode.is_decode()
        self._init_cycle_state_block_table(forward_batch)
        fm.dsv4_explicit_state_block_tables = {}
        fm.dsv4_max_input_capacity = 1 if is_decode else None
        if self._dsv4_has_c4 or self._dsv4_has_c128:
            self._build_v4_compress_metadata(forward_batch)
            return
        # V4.1: no allocator bundle and no c4/c128 tables; only the shared
        # seq scalars. Ratio 1/2 slots derive per token and are planned by
        # _build_low_ratio_compress_metadata's own mode gate.
        if is_decode:
            self._build_seq_metadata_decode(forward_batch.seq_lens.to(torch.int32))
        elif forward_mode.is_extend_without_speculative():
            self._build_seq_metadata_prefill(forward_batch)
        elif forward_mode.is_target_verify():
            self._build_seq_metadata_verify(forward_batch)
        self._build_low_ratio_compress_metadata(forward_batch)

    def init_forward_metadata(self, forward_batch: ForwardBatch) -> None:
        self._init_extend_and_tail_metadata(forward_batch)

    def _init_extend_and_tail_metadata(
        self, forward_batch: ForwardBatch, *, for_prefill_graph_refresh: bool = False
    ) -> None:
        self._join_metadata_stream()
        self.forward_metadata = self._build_npu_forward_metadata(
            forward_batch, for_prefill_graph_refresh=for_prefill_graph_refresh
        )
        self.tail_forward_metadata = (
            self._build_late_layer_tail_metadata(forward_batch)
            if self.enable_decoder_swa_bounded_replay
            and forward_batch.forward_mode.is_extend_without_speculative()
            else None
        )
        # Building the tail metadata activates its request-window layout as a
        # side effect; rebind the full one before any layer's SWA prewrite.
        self._activate_request_window()

    @staticmethod
    def _tail_forward_batch_view(
        forward_batch: ForwardBatch,
        *,
        positions: torch.Tensor,
        out_cache_loc: torch.Tensor,
        tail_lens_cpu: list[int],
        tail_start_lens: list[int],
    ) -> ForwardBatch:
        view = copy.copy(forward_batch)
        view.positions = positions
        view.out_cache_loc = out_cache_loc
        view.extend_seq_lens = torch.tensor(
            tail_lens_cpu, dtype=torch.int32, device=positions.device
        )
        view.extend_seq_lens_cpu = list(tail_lens_cpu)
        view.extend_prefix_lens = torch.tensor(
            tail_start_lens, dtype=torch.int64, device=positions.device
        )
        view.extend_prefix_lens_cpu = list(tail_start_lens)
        return view

    def _build_late_layer_tail_metadata(
        self, forward_batch: ForwardBatch
    ) -> Optional[ForwardMetadata]:
        if self._decoder_tail_needs_full_extend(forward_batch):
            return None
        extend_lens_cpu = forward_batch.extend_seq_lens_cpu
        seq_lens_cpu = forward_batch.seq_lens_cpu
        if extend_lens_cpu is None or seq_lens_cpu is None:
            return None
        if not isinstance(extend_lens_cpu, list):
            extend_lens_cpu = extend_lens_cpu.tolist()
        if not isinstance(seq_lens_cpu, list):
            seq_lens_cpu = seq_lens_cpu.tolist()
        assert self._dsv4_sliding_window_size == SWA_WINDOW, (
            "decoder SWA bounded replay needs a 128-token sliding window, got "
            f"{self._dsv4_sliding_window_size}"
        )
        device = forward_batch.out_cache_loc.device
        whole_extend = late_layer_whole_extend(
            forward_batch, dspark=self._is_dspark_algorithm
        )
        token_indices, tail_lens_cpu, swa_replay_start = late_layer_tail_layout(
            extend_lens_cpu=extend_lens_cpu,
            seq_lens_cpu=seq_lens_cpu,
            tail_len=SWA_WINDOW,
            device=device,
            whole_extend=whole_extend,
        )
        row_floor = forward_batch.encoder_swa_row_floor
        if row_floor is not None:
            # Folded hits: a tail row never reads below its request's replay start.
            swa_replay_start = torch.maximum(
                swa_replay_start, row_floor[token_indices].to(swa_replay_start.dtype)
            )
        if sum(tail_lens_cpu) == 0:
            return None
        contiguous_start = (
            extend_lens_cpu[0] - tail_lens_cpu[0] if len(extend_lens_cpu) == 1 else None
        )

        def tail_rows(t: torch.Tensor) -> torch.Tensor:
            return _tail_rows(
                t, token_indices=token_indices, contiguous_start=contiguous_start
            )

        positions = tail_rows(forward_batch.positions)
        out_cache_loc = tail_rows(forward_batch.out_cache_loc)
        tail_start_lens = [
            seq_len - tail_len for seq_len, tail_len in zip(seq_lens_cpu, tail_lens_cpu)
        ]
        tail_view = self._tail_forward_batch_view(
            forward_batch,
            positions=positions,
            out_cache_loc=out_cache_loc,
            tail_lens_cpu=tail_lens_cpu,
            tail_start_lens=tail_start_lens,
        )
        # Tail rows may read only from swa_replay_start (decoder + fold floor);
        # without this floor the layout stages never-written ring rows.
        tail_view.encoder_swa_row_floor = swa_replay_start
        parent_floor_cpu = getattr(forward_batch, "encoder_swa_row_floor_cpu", None)
        tail_view.encoder_swa_row_floor_cpu = [
            max(
                0,
                (
                    s - t - SWA_WINDOW
                    if whole_extend is not None and whole_extend[i]
                    else s - SWA_WINDOW
                ),
                0 if parent_floor_cpu is None else parent_floor_cpu[i],
            )
            for i, (s, t) in enumerate(zip(seq_lens_cpu, tail_lens_cpu))
        ]
        # Compress-row indices address the full folded extend; remap them onto
        # the tail rows, or the ratio metadata gathers out of bounds.
        tail_view.encoder_swa_compress_rows = self._tail_compress_rows(
            forward_batch.encoder_swa_compress_rows,
            token_indices,
            num_rows=int(forward_batch.input_ids.shape[0]),
            extend_lens_cpu=extend_lens_cpu,
            replay_lens_cpu=getattr(forward_batch, "encoder_swa_replay_lens_cpu", None),
            tail_lens_cpu=tail_lens_cpu,
        )
        saved = self.forward_metadata
        try:
            tail_metadata = self._build_npu_forward_metadata(
                tail_view, win_floor=swa_replay_start
            )
        finally:
            self.forward_metadata = saved

        # With encoder replay the target keeps SWA in the request window (the
        # tail metadata carries its layout), so there is no paged mapping.
        swa_out_cache_loc = (
            self.token_to_kv_pool.translate_loc_from_full_to_swa(out_cache_loc).to(
                torch.int64
            )
            if self.token_to_kv_pool.full_to_swa_index_mapping is not None
            else out_cache_loc
        )
        scatter_indices = None
        if self._prefill_graph_tail_bucket_rows is not None:
            scatter_indices = self._prefill_graph_tail_scatter_indices(
                token_indices, int(self._prefill_graph_tail_bucket_rows)
            )
        tail_metadata.late_layer_tail = LateLayerTail(
            token_indices=token_indices,
            positions=positions,
            extend_seq_lens=tail_view.extend_seq_lens,
            extend_seq_lens_cpu=tail_lens_cpu,
            swa_out_cache_loc=swa_out_cache_loc,
            contiguous_start=contiguous_start,
            scatter_indices=scatter_indices,
        )
        tail_metadata.full_out_cache_loc = out_cache_loc
        return tail_metadata

    def _prefill_graph_tail_scatter_indices(
        self, token_indices: torch.Tensor, bucket_rows: int
    ) -> torch.Tensor:
        """Persistent tail -> extend scatter, refreshed in place every step.

        The prefill graph captures the tail output scatter, so its index buffer
        must keep one address across a bucket's replays.  Rows past the live
        tail land on the dummy row past the bucket, which the captured
        ``[:num_tokens]`` slice drops.
        """
        if token_indices.numel() > bucket_rows:
            raise RuntimeError(
                "DSV4 tail rows exceed the captured bucket: "
                f"tail={token_indices.numel()} bucket={bucket_rows}"
            )
        scatter = self._bcg_tail_scatter.get(bucket_rows)
        if scatter is None:
            scatter = self._bcg_tail_scatter[bucket_rows] = torch.empty(
                bucket_rows, dtype=torch.int64, device=token_indices.device
            )
        live = int(token_indices.numel())
        if live:
            scatter[:live].copy_(token_indices[:live].to(torch.int64))
        if live < bucket_rows:
            scatter[live:].fill_(bucket_rows)
        return scatter

    @staticmethod
    def _tail_compress_rows(
        compress_rows,
        token_indices,
        *,
        num_rows: int,
        extend_lens_cpu=None,
        replay_lens_cpu=None,
        tail_lens_cpu=None,
    ):
        """Remap the extend's keep rows onto the tail's rows; both address the
        folded extend, so its row count bounds the mask (no device max())."""
        if compress_rows is None:
            return None
        if replay_lens_cpu is not None:
            # Folded requests replay a leading run and keep the suffix. The
            # host lengths determine exactly which tail rows are original;
            # avoid a device NonZero (and its stream synchronization).
            kept = []
            off = 0
            for n, r, tail in zip(extend_lens_cpu, replay_lens_cpu, tail_lens_cpu):
                kept.extend(range(off + max(0, tail - (n - r)), off + tail))
                off += tail
            return async_h2d(kept, dtype=torch.int64, device=token_indices.device)
        rows = token_indices.to(torch.int64)
        if rows.numel() == 0:
            return rows
        keep = compress_rows.to(torch.int64)
        non_replay = torch.zeros(int(num_rows), dtype=torch.bool, device=rows.device)
        if keep.numel():
            non_replay[keep] = True
        return torch.nonzero(non_replay[rows], as_tuple=False).flatten()

    def late_layer_num_tokens(self, forward_batch: ForwardBatch) -> Optional[int]:
        if not self.enable_decoder_swa_bounded_replay:
            return None
        if self._decoder_tail_needs_full_extend(forward_batch):
            # All rows run late here, but the DP row exchange still needs this
            # rank's count so peers run the same collectives and size buffers.
            return forward_batch.input_ids.shape[0]
        return late_layer_num_tokens(
            forward_batch,
            dspark=self._is_dspark_algorithm,
        )

    def _decoder_tail_needs_full_extend(self, forward_batch: ForwardBatch) -> bool:
        """Whether this extend must run the late layers over every row: A3
        paged SWA cannot express the tail floor; A5 and window layouts can."""
        if self.request_window is not None:
            return False
        if is_npu_arch35():
            # A5 carries the floor into explicit window indices; A3 needs a
            # relocated ORI page table, so it keeps the full-extend fallback.
            return False
        seq_lens_cpu = forward_batch.seq_lens_cpu
        extend_lens_cpu = forward_batch.extend_seq_lens_cpu
        if seq_lens_cpu is None or extend_lens_cpu is None:
            return True
        if torch.is_tensor(seq_lens_cpu):
            seq_lens_cpu = seq_lens_cpu.tolist()
        if torch.is_tensor(extend_lens_cpu):
            extend_lens_cpu = extend_lens_cpu.tolist()
        whole_extend = late_layer_whole_extend(
            forward_batch, dspark=self._is_dspark_algorithm
        )
        for i, (seq_len, extend_len) in enumerate(zip(seq_lens_cpu, extend_lens_cpu)):
            # Whole-extend rows were all computed by this forward, so only the
            # rows before their replay start can be missing.
            if whole_extend is not None and whole_extend[i]:
                floor = max(0, int(seq_len) - int(extend_len) - SWA_WINDOW)
            else:
                floor = max(0, int(seq_len) - SWA_WINDOW)
            if floor > 0:
                return True
        return False

    def enter_late_layer_tail(self, forward_batch: ForwardBatch) -> tuple:
        tail_metadata = self.tail_forward_metadata
        assert tail_metadata is not None, "no tail metadata for this forward"
        tail = tail_metadata.late_layer_tail
        assert tail is not None, "tail metadata carries no LateLayerTail"
        assert tail_metadata.full_out_cache_loc is not None, (
            "the NPU tail metadata needs the tail rows' full-pool write locations"
        )
        saved = (
            self.forward_metadata,
            forward_batch.positions,
            forward_batch.out_cache_loc,
        )
        forward_batch.positions = tail.positions
        forward_batch.out_cache_loc = tail_metadata.full_out_cache_loc
        self.forward_metadata = tail_metadata
        # Late-layer SWA prewrites must stage through the tail layout too.
        self._activate_request_window()
        return saved

    def exit_late_layer_tail(self, saved: tuple, forward_batch: ForwardBatch) -> None:
        (
            self.forward_metadata,
            forward_batch.positions,
            forward_batch.out_cache_loc,
        ) = saved
        self.tail_source_kv_layer_id = None
        # The restored full metadata carries its own window layout.
        self._activate_request_window()

    # The prefill graph runs the tail from one eager break: this pair only
    # brackets it.  The tail break builds and enters its own metadata from the
    # pristine batch, so switching here would hand it the swapped tail rows
    # instead of the full extend it must derive them from.
    def prefill_graph_enter_late_layer_tail(self, forward_batch: ForwardBatch) -> None:
        self.prefill_graph_late_layer_saved = (
            self.forward_metadata,
            forward_batch.positions,
            forward_batch.out_cache_loc,
        )

    def prefill_graph_exit_late_layer_tail(self, forward_batch: ForwardBatch) -> None:
        (
            self.forward_metadata,
            forward_batch.positions,
            forward_batch.out_cache_loc,
        ) = self.prefill_graph_late_layer_saved
        self.prefill_graph_late_layer_saved = None
        self.tail_source_kv_layer_id = None
        # The restored full metadata carries its own window layout.
        self._activate_request_window()

    def _build_npu_forward_metadata(
        self,
        forward_batch: ForwardBatch,
        *,
        win_floor=None,
        for_prefill_graph_refresh: bool = False,
    ) -> ForwardMetadata:
        super().init_forward_metadata(forward_batch)
        fm = self.forward_metadata

        # V4 only: route the base class's fresh CPU mirror through the
        # persistent storage so the eager host-ABI metadata op and the verify
        # buffer refresh read one stable buffer instead of a per-step realloc.
        # V4.1's AICPU ops take device tensors only and its mirror has no
        # reader, so leave it untouched. No captured graph binds this CPU
        # address: the captured H2Ds this view once served (the live-row mask
        # and the QLI/QSLI kv lens) now read the device dsv41_live_mask_buf /
        # actual_seq_lengths_kv that replay refreshes in place.
        mirror = getattr(fm, "seq_lens_cpu_int", None)
        if mirror is not None and (self._dsv4_has_c4 or self._dsv4_has_c128):
            view = self._seq_lens_cpu_int_view(int(mirror.numel()))
            if mirror.data_ptr() != view.data_ptr():
                view.copy_(mirror)
                fm.seq_lens_cpu_int = view

        # Idle DP-attention ranks have zero seq_lens, which the metadata kernel
        # cannot handle; skip it and leave the fields cleared but well-typed.
        if forward_batch.forward_mode.is_idle():
            fm.actual_seq_lengths_q = None
            fm.actual_seq_lengths_q_pa = None
            fm.kernel_metadata = {}
            return fm

        device = forward_batch.seq_lens.device
        ragged_layout = self._dspark_ragged_verify_layout(forward_batch)
        # cu_seqlens_q must hold per-request QUERY token counts, not KV lengths.
        if (
            forward_batch.forward_mode.is_extend()
            and not forward_batch.forward_mode.is_draft_extend_v2()
            and not forward_batch.forward_mode.is_target_verify()
        ):
            seq_lens_cpu = forward_batch.extend_seq_lens_cpu
            if isinstance(seq_lens_cpu, list):
                seq_lens_cpu = torch.tensor(seq_lens_cpu, dtype=torch.int32)
            else:
                seq_lens_cpu = seq_lens_cpu.int()
            actual_q_cpu = torch.cumsum(seq_lens_cpu, dim=0).int()
            actual_q = actual_q_cpu.to(device)
            fm.actual_seq_lengths_q = actual_q
            fm.actual_seq_lengths_q_pa = torch.cat(
                [torch.zeros(1, dtype=torch.int32, device=device), actual_q],
                dim=0,
            )
            fm.actual_seq_lengths_q_pa_cpu = torch.cat(
                [torch.zeros(1, dtype=torch.int32), actual_q_cpu],
                dim=0,
            )
        elif forward_batch.forward_mode.is_decode():
            B = forward_batch.batch_size
            fm.actual_seq_lengths_q = torch.arange(
                1, B + 1, dtype=torch.int32, device=device
            )
            fm.actual_seq_lengths_q_pa = torch.arange(
                0, B + 1, dtype=torch.int32, device=device
            )
            fm.actual_seq_lengths_q_pa_cpu = torch.arange(0, B + 1, dtype=torch.int32)
        elif (
            forward_batch.forward_mode.is_target_verify() and ragged_layout is not None
        ):
            fm.actual_seq_lengths_q_pa = ragged_layout.qo_indptr_device.to(
                device=device, dtype=torch.int32
            )
            fm.actual_seq_lengths_q = fm.actual_seq_lengths_q_pa[1:]
        elif (
            forward_batch.forward_mode.is_target_verify()
            or forward_batch.forward_mode.is_draft_extend_v2()
        ):
            B = forward_batch.batch_size
            n_draft = (
                int(forward_batch.spec_info.draft_token_num)
                if forward_batch.forward_mode.is_target_verify()
                else self.speculative_num_draft_tokens
            )
            actual_q = torch.arange(
                n_draft, B * n_draft + 1, n_draft, dtype=torch.int32, device=device
            )
            fm.actual_seq_lengths_q = actual_q
            fm.actual_seq_lengths_q_pa = torch.cat(
                [torch.zeros(1, dtype=torch.int32, device=device), actual_q],
                dim=0,
            )
            fm.actual_seq_lengths_q_pa_cpu = torch.cat(
                [
                    torch.zeros(1, dtype=torch.int32),
                    torch.arange(n_draft, B * n_draft + 1, n_draft, dtype=torch.int32),
                ],
                dim=0,
            )
        else:
            fm.actual_seq_lengths_q = None
            fm.actual_seq_lengths_q_pa = None
            fm.actual_seq_lengths_q_pa_cpu = None

        if self.enable_encoder_swa_bounded_replay:
            self.request_window_controller.init_forward(fm, forward_batch)
        if ragged_layout is not None:
            fm.actual_seq_lengths_kv = (
                (
                    forward_batch.seq_lens[: ragged_layout.bs]
                    + ragged_layout.verify_lens.to(forward_batch.seq_lens.dtype)
                )
                .to(torch.int32)
                .clamp_min_(1)
            )
            if self._dsv4_has_c4 or self._dsv4_has_c128:
                # V4 host-ABI compress metadata reads this mirror; V4.1's
                # AICPU metadata ops take device tensors only, so skip the
                # D2H for it.
                fm.seq_lens_cpu_int = fm.actual_seq_lengths_kv.cpu().int()
        elif fm.actual_seq_lengths_kv is None:
            # Generation-owned derivations: V4.1 is device-only (verify adds
            # the window); V4 (and the ratio-less draft worker, which is a
            # V4-architecture instance) is mirror-aware.
            if self._dsv4_has_low_ratio:
                if (
                    fm.seq_lens_cpu_int is None
                    and forward_batch.forward_mode.is_target_verify()
                    and not is_npu_arch35()
                ):
                    # Mirrorless A3 DSpark verify: the committed device prefix
                    # plus the window, except request slot 0, which is padding
                    # and owns no rows of the verify block.
                    prefix = forward_batch.seq_lens.to(torch.int32)
                    fm.actual_seq_lengths_kv = torch.where(
                        forward_batch.req_pool_indices != 0, prefix + n_draft, prefix
                    )
                    if self.is_hybrid_swa and self.full_to_swa_index_mapping is not None:
                        # The base built only full pages. As in graph replay,
                        # leave one page of slack for the potentially lagging
                        # host bound.
                        hint = forward_batch.max_seq_len_host
                        max_len = hint + self.page_size if hint else None
                        full_locs = self.req_to_token[
                            forward_batch.req_pool_indices, : max_len : self.page_size
                        ]
                        fm.block_tables_swa = (
                            self.full_to_swa_index_mapping[full_locs] // self.page_size
                        ).to(torch.int32)
                else:
                    fm.actual_seq_lengths_kv = self._dsv41_actual_seq_lens_kv(
                        forward_batch
                    )
            else:
                fm.actual_seq_lengths_kv = self._v4_actual_seq_lens_kv(
                    forward_batch, fm
                )

        if not self.enable_encoder_swa_bounded_replay:
            fm.swa_page_table = (
                fm.block_tables_swa
                if fm.block_tables_swa is not None
                else fm.block_tables
            )
        self._init_dspark_sparse_metadata(forward_batch)
        if win_floor is not None:
            fm.dsv41_win_floor = win_floor
        if for_prefill_graph_refresh:
            # The V4.1 fixed outer graph builds ratio rows and dispatch from
            # these sequence scalars and page tables, not from eager tensors.
            self._init_cycle_state_block_table(forward_batch)
            self._build_seq_metadata_prefill(forward_batch)
            return fm
        if self._metadata_multi_stream_enabled(forward_batch):
            self._launch_metadata_stream(forward_batch)
        else:
            self._build_kernel_and_compress_metadata(forward_batch)

        return self.forward_metadata

    def _build_kernel_and_compress_metadata(self, forward_batch: ForwardBatch) -> None:
        self.forward_metadata.kernel_metadata = self._compute_kernel_metadata(
            forward_batch
        )
        if self._dsv4_compress_ratios:
            self._build_npu_compress_metadata(forward_batch)

    def _metadata_multi_stream_enabled(self, forward_batch: ForwardBatch) -> bool:
        # Eager decode and target verify have a QKV prelude that can overlap
        # with the metadata build. Graph capture uses its own ordering.
        mode = forward_batch.forward_mode
        return (
            envs.SGLANG_NPU_DSV4_METADATA_MULTI_STREAM.get()
            and (mode.is_decode() or mode.is_target_verify())
            and not torch.npu.is_current_stream_capturing()
        )

    def _launch_metadata_stream(self, forward_batch: ForwardBatch) -> None:
        # Base metadata and cache locations are produced on the forward stream.
        # Layer 0 can enqueue its dense prelude before waiting for these builders.
        current = torch.npu.current_stream()
        metadata_stream = getattr(self, "_npu_metadata_stream", None)
        if metadata_stream is None:
            metadata_stream = self._npu_metadata_stream = torch.npu.Stream()
        fields = vars(self.forward_metadata)
        before = fields.copy()
        metadata_stream.wait_stream(current)
        with torch.npu.stream(metadata_stream):
            self._build_kernel_and_compress_metadata(forward_batch)
            self._npu_metadata_ready_event = metadata_stream.record_event()

        # Eager metadata lives only as long as this forward's metadata object.
        # Keep side-stream allocations valid until the forward stream is done.
        for name, value in fields.items():
            if value is before.get(name):
                continue
            tensors = value.values() if isinstance(value, dict) else (value,)
            for tensor in tensors:
                if isinstance(tensor, torch.Tensor) and tensor.device.type == "npu":
                    tensor.record_stream(current)

    def _join_metadata_stream(self) -> None:
        """Join the side-stream metadata build before its first consumer."""
        event = getattr(self, "_npu_metadata_ready_event", None)
        if event is not None:
            torch.npu.current_stream().wait_event(event)
            self._npu_metadata_ready_event = None

    def init_forward_metadata_for_breakable_cuda_graph_capture(
        self, forward_batch: ForwardBatch
    ) -> ForwardMetadata:
        """Build the capacity-sized metadata a prefill bucket captures.

        The eager builder is still the source of the capture values; this
        hook copies them into fixed tensors and replaces every field a
        captured kernel reads by address.
        """
        if forward_batch.batch_size > MAX_PREFILL_GRAPH_REQS:
            raise RuntimeError(
                "DSV4 prefill graph capture batch has "
                f"{forward_batch.batch_size} requests, capacity is "
                f"{MAX_PREFILL_GRAPH_REQS}. Reduce the prefill token bucket or "
                "raise MAX_PREFILL_GRAPH_REQS after verifying zero-length "
                "request slots."
            )
        if forward_batch.can_run_tbo:
            raise RuntimeError(
                "DSV4 prefill graph does not support TBO; disable "
                "--enable-two-batch-overlap or --cuda-graph-backend-prefill=breakable."
            )
        if self.use_dsv41_flashmla:
            raise RuntimeError(
                "The V4.1 A5 FlashMLA prefill gather has data-dependent shapes "
                "(dedup + segment tables); breakable prefill graphs are not "
                "supported for it."
            )
        if self.request_window is not None:
            # The workspace layout assumes consecutive query positions.
            positions = forward_batch.positions
            positions.copy_(torch.arange(positions.numel(), device=positions.device))
            forward_batch.out_cache_loc.zero_()
        # The late-layer tail runs from one eager break.  Build its metadata
        # with the bucket-sized scatter buffer captured into the graph, so the
        # replay refresh writes the live tail rows into the same addresses.
        self._prefill_graph_tail_bucket_rows = int(forward_batch.positions.shape[0])
        try:
            self.init_forward_metadata(forward_batch)
        finally:
            self._prefill_graph_tail_bucket_rows = None
        # allocate() refreshes the eager metadata in place, so this object is
        # also the one the capture forward reads.
        self._prefill_graph_metadata_cls().allocate(
            backend=self,
            seed=self.forward_metadata,
            num_tokens=int(forward_batch.positions.shape[0]),
        )
        self._activate_request_window()
        return self.forward_metadata

    @contextmanager
    def breakable_prefill_replay_scope(self):
        try:
            yield
        finally:
            self.prefill_graph_replay_batch = None
            self.prefill_graph_prepared_tail = None
            self.prefill_graph_late_layer_saved = None
            self.tail_source_kv_layer_id = None

    def _can_reuse_prefill_tail_metadata(self, state, batch: ForwardBatch) -> bool:
        # The break's unpadding must not change the view used to plan the tail.
        return (
            isinstance(state, Dsv41PrefillGraphMetadata)
            and is_npu_arch35()
            and self.enable_decoder_swa_bounded_replay
            and self.request_window is None
            and not self._is_dspark_algorithm
            and batch.logical_forward_mode is ForwardMode.EXTEND
            and not batch.encoder_swa_replay
            and batch.batch_size == 1
            and batch.extend_seq_lens_cpu == [state.num_tokens]
            and batch.positions.numel() == state.num_tokens
            and batch.out_cache_loc.numel() == state.num_tokens
        )

    def can_capture_prefill_tail_attention(self, *, outer_rows: int) -> bool:
        if not envs.SGLANG_OPT_DSV41_CAPTURE_TAIL_ATTENTION.get():
            return False
        batch = self.prefill_graph_replay_batch
        if batch is None:
            return False
        parallel = get_parallel()
        dp_size = parallel.attn_dp_size
        # Use exchanged, unpadded counts so peers select the same recording.
        # A live KV transfer requires the eager path's per-layer wait.
        return (
            self.low_ratio_prefill_graph
            and not self._is_dspark_algorithm
            and self.request_window is None
            and self.token_to_kv_pool.layer_transfer_counter is None
            and dp_size > 1
            and parallel.tp_size == dp_size == parallel.moe_ep_size
            and parallel.attn_cp_size == parallel.attn_dcp_size == parallel.pp_size == 1
            and batch.original_global_num_tokens_cpu == [outer_rows] * dp_size
            and batch.global_late_layer_tail_graph_compatible
            and batch.global_late_layer_num_tokens_cpu == [SWA_WINDOW] * dp_size
        )

    def refresh_prefill_tail_graph_metadata(
        self, key: tuple
    ) -> Dsv41PrefillGraphMetadata:
        live = self.forward_metadata
        state = self._prefill_tail_graph_metadata.get(key)
        if state is None:
            state = Dsv41PrefillGraphMetadata.allocate_exact_tail(
                backend=self, live=live
            )
            self._prefill_tail_graph_metadata[key] = state
        state.refresh_exact_tail(live)
        return state

    @contextmanager
    def prefill_tail_graph_scope(
        self, state: Dsv41PrefillGraphMetadata, batch: ForwardBatch
    ):
        saved = self.forward_metadata, batch.out_cache_loc, batch.seq_lens
        self.forward_metadata = state.metadata
        batch.out_cache_loc = state.out_loc_scratch
        batch.seq_lens = state.actual_kv
        self.tail_attention_uses_fixed_metadata = True
        try:
            yield
        finally:
            self.tail_attention_uses_fixed_metadata = False
            self.forward_metadata, batch.out_cache_loc, batch.seq_lens = saved

    def prepare_forward_metadata_for_breakable_cuda_graph_replay(
        self,
        capture_metadata,
        forward_batch: ForwardBatch,
        *,
        static_forward_batch: Optional[ForwardBatch] = None,
    ) -> None:
        state = getattr(capture_metadata, "dsv4_prefill_graph_state", None)
        if state is None:
            raise RuntimeError(
                "DSV4 prefill graph replay is missing its captured metadata"
            )
        # The static batch does not carry tbo_split_seq_index, so read the
        # live one.
        if forward_batch.can_run_tbo:
            raise RuntimeError("DSV4 prefill graph does not support TBO")
        reuse_tail = self._can_reuse_prefill_tail_metadata(state, forward_batch)
        self._prefill_graph_tail_bucket_rows = int(state.num_tokens)
        try:
            if reuse_tail:
                self._init_extend_and_tail_metadata(
                    forward_batch, for_prefill_graph_refresh=True
                )
            else:
                self.init_forward_metadata(forward_batch)
        finally:
            self._prefill_graph_tail_bucket_rows = None
        state.refresh(
            backend=self,
            live=self.forward_metadata,
            forward_batch=forward_batch,
        )
        self.forward_metadata = capture_metadata
        self._activate_request_window()
        self.prefill_graph_replay_batch = forward_batch
        self.prefill_graph_prepared_tail = (
            self.tail_forward_metadata if reuse_tail else None
        )

    def _build_dsv4_prefill_graph_state_table(
        self,
        *,
        ratio: int,
        req_pool_indices: torch.Tensor,
        start_pos: torch.Tensor,
        cu_seqlens: torch.Tensor,
        seqused: torch.Tensor,
        max_input_capacity: int,
    ) -> torch.Tensor:
        # Matches Compressor.coff = 1 + overlap; only ratio 4 overlaps.
        return _build_explicit_state_block_table(
            compress_ratio=ratio,
            coff=2 if ratio == 4 else 1,
            state_pool=self._dsv4_state_pools_by_ratio[ratio],
            token_to_kv_pool=self.token_to_kv_pool,
            req_to_token=self.req_to_token,
            req_pool_indices=req_pool_indices,
            start_pos=start_pos,
            cu_seqlens=cu_seqlens,
            seqused=seqused,
            max_input_capacity=max_input_capacity,
        )

    def _compute_kernel_metadata(self, forward_batch: ForwardBatch) -> dict:
        fm = self.forward_metadata
        # The V4.1 builders refresh previous graph buffers by key and shape, so
        # kernel_metadata must exist before init_forward_metadata assigns it.
        if getattr(fm, "kernel_metadata", None) is None:
            fm.kernel_metadata = {}
        if self._dsv4_has_low_ratio:
            if self.use_dsv41_flashmla:
                # FlashMLA shares one gathered KV workspace per source layer.
                self._dsv41_prefill_gather.clear()
            return self._dsv41_attention_kernel_metadata(
                forward_batch
            ) | self._dsv41_index_kernel_metadata(forward_batch)
        return self._kernel_metadata_from_parts(
            bs=forward_batch.batch_size,
            actual_seq_lengths_q_pa=fm.actual_seq_lengths_q_pa,
            actual_seq_lengths_kv=fm.actual_seq_lengths_kv,
        )

    def _kernel_metadata_from_parts(
        self,
        *,
        bs: int,
        actual_seq_lengths_q_pa: torch.Tensor,
        actual_seq_lengths_kv: torch.Tensor,
    ) -> dict:
        fm = self.forward_metadata
        if self._is_dsv41_a3_dspark_draft:
            return {"c1a_metadata": self._dsv41_a3_draft_kernel_metadata(bs)}
        common = {
            **_sparse_attn_kv_quant_kwargs(),
            "cu_seqlens_q": actual_seq_lengths_q_pa,
            **_seqused_kv_kwargs(
                actual_seq_lengths_kv,
                cmp_ratio=1,
                has_cmp_kv=False,
            ),
            "cmp_ratio": 1,
            "ori_mask_mode": fm.ori_mask_mode,
            # The metadata ops reject cmp_mask_mode=3 while cmp_kv is
            # absent (c1a).
            "cmp_mask_mode": 0,
            "ori_win_left": fm.ori_win_left,
            "ori_win_right": fm.ori_win_right,
            "layout_q": "TND",
            "layout_kv": "PA_BBND",
            **_seqused_q_kwargs(actual_seq_lengths_q_pa),
        }
        base_kwargs = {
            "batch_size": bs,
            "num_heads_q": self._dsv4_q_head_num,
            "num_heads_kv": self._dsv4_kv_head_num,
            "head_dim": self._dsv4_head_dim,
            "has_ori_kv": True,
            "has_cmp_kv": False,
            # Supply existing host mirrors for kernel backends that require
            # CPU metadata; the kernel selects the ABI before graph capture.
            # Mirrorless: skip so warmup and replay agree on the device ABI.
            "cu_seqlens_q_cpu": (
                getattr(fm, "actual_seq_lengths_q_pa_cpu", None)
                if self.needs_cpu_seq_lens
                else None
            ),
            "seqused_ori_kv_cpu": (
                getattr(fm, "seq_lens_cpu_int", None)
                if self.needs_cpu_seq_lens
                else None
            ),
        }
        shared_kwargs = base_kwargs | common
        c1a_kwargs = shared_kwargs
        ori_sparse_indices = fm.ori_sparse_indices
        if ori_sparse_indices is not None:
            c1a_kwargs = c1a_kwargs | {
                "ori_topk": ori_sparse_indices.shape[-1],
                "ori_topk_length": fm.ori_topk_length,
            }
        metadata_op, _ = _sparse_attn_ops()
        c1a_metadata = metadata_op(**c1a_kwargs)
        kernel_metadata = {"c1a_metadata": c1a_metadata}

        if self._dsv4_has_c4:
            c4a_overrides = {
                "cmp_ratio": 4,
                "has_cmp_kv": True,
                "cmp_topk": self._dsv4_index_topk,
                "cmp_mask_mode": 3,
                **_seqused_kv_kwargs(
                    actual_seq_lengths_kv,
                    cmp_ratio=4,
                    has_cmp_kv=True,
                ),
            }
            c4a_kwargs = shared_kwargs | c4a_overrides
            kernel_metadata["c4a_metadata"] = metadata_op(**c4a_kwargs)

            kernel_metadata["li_quant_metadata"] = self._build_li_quant_metadata(
                actual_seq_lengths_q_pa, actual_seq_lengths_kv
            )

        if self._dsv4_has_c128:
            c128a_overrides = {
                "cmp_ratio": 128,
                "has_cmp_kv": True,
                "cmp_mask_mode": 3,
                **_seqused_kv_kwargs(
                    actual_seq_lengths_kv,
                    cmp_ratio=128,
                    has_cmp_kv=True,
                ),
            }
            c128a_kwargs = shared_kwargs | c128a_overrides
            kernel_metadata["c128a_metadata"] = metadata_op(**c128a_kwargs)

        return kernel_metadata

    def _build_li_quant_metadata(
        self,
        actual_seq_lengths_q_pa: Optional[torch.Tensor],
        actual_seq_lengths_kv: torch.Tensor,
    ) -> torch.Tensor:
        """Top-k metadata for the c4 indexer (v2 op)."""
        cmp_ratio = 4
        kv_len = actual_seq_lengths_kv.to(torch.int32)
        if actual_seq_lengths_q_pa is not None:
            cu_q = actual_seq_lengths_q_pa
        else:
            cu_q = torch.cat(
                [
                    torch.zeros(1, dtype=torch.int32, device=kv_len.device),
                    kv_len.cumsum(0).to(torch.int32),
                ]
            )
        return npu_indexer_ops.quant_lightning_indexer_metadata(
            self._dsv4_index_n_heads,
            1,
            self._dsv4_index_head_dim,
            self._dsv4_index_topk,
            1 if is_npu_arch35() else 2,
            cu_seqlens_q=cu_q,
            seqused_k=kv_len // cmp_ratio,
            cmp_residual_k=kv_len % cmp_ratio,
            layout_q="TND",
            layout_k="PA_BBND",
            mask_mode=3,
            cmp_ratio=cmp_ratio,
        ).to(cu_q.device)

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        *,
        compress_ratio: int = 0,
        attn_sink: Optional[torch.Tensor] = None,
        save_kv_cache: bool = True,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        # Generation-exclusive: V4.1 declares compress_ratios in (0, 1, 2),
        # V4 in (0, 4, 128); mixing them would route a ratio to an operator
        # that has no metadata for it.
        if compress_ratio not in (
            (0, 1, 2) if self._dsv4_has_low_ratio else (0, 4, 128)
        ):
            raise ValueError(
                "V4 attention expects compress_ratio in (0, 4, 128); "
                f"V4.1 in (0, 1, 2); got {compress_ratio}"
            )
        # idle ranks only feed the MoE collectives; skip attn + store_cache and return zeros
        if forward_batch.forward_mode.is_idle():
            return torch.zeros_like(q)
        # Catch-all join for paths whose indexer/compressor did not already
        # consume the side-stream metadata (e.g. ratio-0 SWA-only layers).
        self._join_metadata_stream()
        # The full extend and the decoder tail build separate window layouts;
        # bind the one this layer's metadata addresses before any SWA access.
        self._activate_request_window()
        # MQALayer prepass already stores K and passes save_kv_cache=False; True callers still get the write
        if save_kv_cache:
            self.store_cache(
                layer_id=layer.layer_id, swa_k=k, forward_batch=forward_batch
            )
        if self._dsv4_has_low_ratio:
            # V4.1 runs every ratio through the low-ratio body (A5 FlashMLA /
            # A3 SMLA): both sides are explicit sparse indices, ratio 0 included.
            out = self._forward_low_ratio_attention(
                q, layer, forward_batch, attn_sink, compress_ratio
            )
        elif compress_ratio == 0:
            out = self._forward_swa(q, layer, forward_batch, attn_sink)
        else:
            out = self._forward_compressed(
                q, layer, forward_batch, attn_sink, compress_ratio
            )
        layout = getattr(self.forward_metadata, "request_window_layout", None)
        if layout is not None:
            # Persist the new rows in the request ring.
            local = self.token_to_kv_pool._swa_local_layer_id(layer.layer_id)
            self.request_window.commit(local)
        return out

    def _dsv41_a3_draft_attention_kwargs(self, metadata=None):
        fm = self.forward_metadata if metadata is None else metadata
        indices = getattr(fm, "ori_sparse_indices", None)
        kwargs = dict(
            cu_seqlens_q=fm.actual_seq_lengths_q_pa,
            seqused_ori_kv=fm.actual_seq_lengths_kv,
            cmp_ratio=1,
            ori_mask_mode=0 if indices is not None else 4,
            cmp_mask_mode=0,
            ori_win_left=getattr(
                fm, "ori_win_left", self._dsv4_sliding_window_size - 1
            ),
            ori_win_right=0,
            layout_q="TND",
            layout_kv="PA_BBND",
        )
        if indices is not None:
            kwargs["ori_topk_length"] = fm.ori_topk_length
        return kwargs

    def _dsv41_a3_draft_kernel_metadata(self, bs, metadata=None):
        fm = self.forward_metadata if metadata is None else metadata
        indices = getattr(fm, "ori_sparse_indices", None)
        return _dsv41_a3_ops().metadata(
            self._dsv4_q_head_num,
            1,
            self._dsv4_head_dim,
            batch_size=bs,
            has_ori_kv=True,
            has_cmp_kv=False,
            ori_topk=0 if indices is None else indices.shape[-1],
            **self._dsv41_a3_draft_attention_kwargs(metadata=fm),
        )

    def _forward_swa(
        self,
        q: torch.Tensor,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        attn_sink: Optional[torch.Tensor],
    ) -> torch.Tensor:
        fm = self.forward_metadata
        pool = self.token_to_kv_pool
        ori_kv = pool.get_swa_buffer(layer.layer_id)
        if self._is_dsv41_a3_dspark_draft:
            indices = getattr(fm, "ori_sparse_indices", None)
            num_rows = q.shape[0] if indices is None else indices.shape[0]
            # Attention TP may pad the projected Q (e.g. five rows to six for
            # TP2); do not expose that non-query row as part of a draft block.
            out, _ = _dsv41_a3_ops().attention(
                q[:num_rows],
                ori_kv=ori_kv,
                ori_sparse_indices=indices,
                ori_block_table=fm.swa_page_table.to(torch.int32),
                sinks=attn_sink,
                metadata=fm.kernel_metadata["c1a_metadata"],
                softmax_scale=layer.scaling,
                **self._dsv41_a3_draft_attention_kwargs(),
            )
            if out.shape[0] < q.shape[0]:
                out = F.pad(out, (0, 0, 0, 0, 0, q.shape[0] - out.shape[0]))
            return out

        attn_kwargs = dict(
            **_sparse_attn_kv_quant_kwargs(),
            cu_seqlens_q=fm.actual_seq_lengths_q_pa,
            **_seqused_kv_kwargs(
                fm.actual_seq_lengths_kv,
                cmp_ratio=1,
                has_cmp_kv=False,
            ),
            ori_mask_mode=fm.ori_mask_mode,
            ori_win_left=fm.ori_win_left,
            ori_win_right=fm.ori_win_right,
            layout_q="TND",
            layout_kv="PA_BBND",
            q=q,
            ori_kv=ori_kv,
            ori_block_table=fm.swa_page_table,
            sinks=attn_sink,
            metadata=fm.kernel_metadata["c1a_metadata"],
            softmax_scale=layer.scaling,
            cmp_ratio=1,
        )
        attn_kwargs |= _seqused_q_kwargs(fm.actual_seq_lengths_q_pa)
        ori_sparse_indices = fm.ori_sparse_indices
        if ori_sparse_indices is not None:
            attn_kwargs["ori_sparse_indices"] = ori_sparse_indices
            attn_kwargs["ori_topk_length"] = fm.ori_topk_length
        _, attn_op = _sparse_attn_ops()
        q_arg = attn_kwargs.pop("q")
        out, _ = attn_op(q_arg, **attn_kwargs)
        return out

    def _forward_compressed(
        self,
        q: torch.Tensor,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        attn_sink: Optional[torch.Tensor],
        compress_ratio: int,
    ) -> torch.Tensor:
        fm = self.forward_metadata
        pool = self.token_to_kv_pool
        metadata = fm.kernel_metadata.get(f"c{compress_ratio}a_metadata")
        cmp_kv = pool.get_compress_buffer(layer.layer_id, False)

        if metadata is None or cmp_kv is None:
            raise RuntimeError(
                "DeepseekV4AscendAttnBackend._forward_compressed: missing "
                f"required state for layer_id={layer.layer_id} "
                f"compress_ratio={compress_ratio}. "
                f"metadata({'present' if metadata is not None else 'MISSING'}), "
                f"cmp_kv({'present' if cmp_kv is not None else 'MISSING'}). "
                f"Available kernel_metadata keys: {list(fm.kernel_metadata.keys())}. "
                "This indicates a configuration / pool-init bug; returning "
                "zeros would corrupt model output."
            )

        ori_kv = pool.get_swa_buffer(layer.layer_id)

        ori_page_size = ori_kv.shape[1]
        cmp_native_page_size = cmp_kv.shape[1]
        cmp_block_table = getattr(fm, f"c{compress_ratio}_page_table")
        expected_cmp_page_size = (
            ori_page_size // 4
            if compress_ratio == 4
            else pool.c128_kv_pool.kernel_page_size
        )
        assert cmp_native_page_size == expected_cmp_page_size, (
            f"c{compress_ratio} page_size={cmp_native_page_size} != "
            f"expected={expected_cmp_page_size} for ori page_size={ori_page_size}; "
            "C4 and C128 must use their configured native page layouts "
            "(see NPUDeepSeekV4SingleKVPool.kernel_page_size)"
        )

        attn_kwargs = dict(
            **_sparse_attn_kv_quant_kwargs(),
            **_seqused_kv_kwargs(
                fm.actual_seq_lengths_kv,
                cmp_ratio=compress_ratio,
                has_cmp_kv=True,
            ),
            cu_seqlens_q=fm.actual_seq_lengths_q_pa,
            ori_mask_mode=4,
            ori_win_left=self._dsv4_sliding_window_size - 1,
            ori_win_right=0,
            layout_q="TND",
            layout_kv="PA_BBND",
            q=q,
            ori_kv=ori_kv,
            ori_block_table=fm.swa_page_table,
            sinks=attn_sink,
            metadata=metadata,
            softmax_scale=layer.scaling,
            cmp_ratio=compress_ratio,
            cmp_mask_mode=3,
            cmp_kv=cmp_kv,
            cmp_block_table=cmp_block_table,
        )
        attn_kwargs |= _seqused_q_kwargs(fm.actual_seq_lengths_q_pa)
        # c4 attends via indexer topk; c128 reads the full compressed history
        topk = None
        attn_kwargs["cmp_sparse_indices"] = None
        if compress_ratio == 4:
            topk = fm.c4_topk_indices
            graph_state = getattr(fm, "dsv4_prefill_graph_state", None)
            if graph_state is not None:
                # The shared attribute only remembers the last layer assigned
                # during capture; each eager attention break needs its own.
                topk = graph_state.topk_by_layer[layer.layer_id]
                real_tokens = forward_batch.global_num_token_non_padded_cpu
                if real_tokens is not None and 0 < real_tokens < topk.shape[0]:
                    # The captured buffer is capacity-sized; q was already
                    # sliced to the live rows by the break.
                    topk = topk[:real_tokens]
            attn_kwargs["cmp_sparse_indices"] = topk.view(-1, 1, topk.shape[-1])
        q_arg = attn_kwargs.pop("q")
        _, attn_op = _sparse_attn_ops()
        try:
            out, _ = attn_op(q_arg, **attn_kwargs)
        except RuntimeError as exc:
            # The op's own error names neither the layer nor the sparse
            # metadata, which is what distinguishes the failure modes here.
            raise RuntimeError(
                f"DSV4 sparse attention failed: layer={layer.layer_id} "
                f"ratio={compress_ratio} q={tuple(q_arg.shape)} "
                f"cmp_kv={tuple(cmp_kv.shape)} "
                f"topk={None if topk is None else tuple(topk.shape)}"
            ) from exc
        return out

    def _activate_request_window(self) -> None:
        if self.request_window_controller is not None:
            self.request_window_controller.activate(self.forward_metadata)

    def get_swa_out_cache_loc(self, forward_batch: ForwardBatch) -> torch.Tensor:
        """Return the SWA KV write locations used by DeepSeek-V4 draft layers.

        During NPU graph capture/replay, ``swa_loc`` is stable graph storage
        refreshed by ``_apply_dsv4_graph_metadata``. Eager forwards may not build
        that metadata, so fall back to translating the current full-pool
        locations.
        """
        out_cache_loc = forward_batch.out_cache_loc
        metadata = self.forward_metadata
        window_layout = getattr(metadata, "request_window_layout", None)
        if window_layout is not None:
            return window_layout.write_loc
        if self.request_window is not None and forward_batch.forward_mode.is_idle():
            # Idle rows stage into the workspace and are never committed.
            return self.request_window.activate_idle(out_cache_loc.numel())
        tail = getattr(metadata, "late_layer_tail", None)
        if tail is not None:
            return tail.swa_out_cache_loc
        cached = getattr(metadata, "swa_loc", None)
        if (
            cached is not None
            and not forward_batch.forward_mode.is_idle()
            and cached.shape[0] == out_cache_loc.shape[0]
        ):
            # Graph capture/replay: the scatter must target the graph-owned
            # buffer, which the replay refresh fills (ring rows included).
            return cached
        ring = self._draft_swa_ring_size
        if ring is not None:
            # The DSpark draft stores each row in its request ring, keyed by
            # (slot, position); there is no paged full-to-SWA mapping.
            req, positions = ring_req_positions(
                forward_batch.req_pool_indices, forward_batch.positions
            )
            return ring_row_loc(req, positions, ring)
        return self.token_to_kv_pool.translate_loc_from_full_to_swa(out_cache_loc).to(
            torch.int64
        )

    def store_cache(self, *, layer_id: int, swa_k: torch.Tensor, forward_batch):
        pool = self.token_to_kv_pool
        swa_loc = self.get_swa_out_cache_loc(forward_batch)
        fm = self.forward_metadata
        layout = getattr(fm, "request_window_layout", None)
        # Eager layouts carry workspace addresses; graph padding still uses
        # the scratch-row mapping.
        all_valid = (
            swa_loc.numel() == swa_k.shape[0]
            and layout is not None
            and not self.graph_mode
        )
        pool.set_swa_buffer(
            layer_id=layer_id,
            loc=swa_loc,
            cache=swa_k,
            all_valid=all_valid,
        )

    # ---- shared eager seq scalars ---------------------------------------------
    #
    # ``start_pos``/``seqused`` are consumed by both generations' compressors
    # (V4 forward_compress, V4.1 _low_ratio_compress), so these mode builders
    # live on the concrete class next to their replay counterparts
    # (_refresh_graph_decode_rows / _refresh_graph_verify_rows), not in either
    # generation's mixin.

    def _build_seq_metadata_decode(self, seq_lens: torch.Tensor) -> None:
        """``start_pos``/``seqused`` for eager decode; the shared seq scalars
        both generations' compressors consume (last live position, live flag).
        """
        fm = self.forward_metadata
        fm.start_pos = torch.clamp(seq_lens - 1, min=0).to(torch.int32)
        fm.seqused = (seq_lens > 0).to(torch.int32)

    def _build_seq_metadata_prefill(self, forward_batch: ForwardBatch):
        """``start_pos``/``seqused``/``dsv4_max_input_capacity`` for eager
        prefill; the shared seq scalars both generations' compressors consume.

        Returns ``(cu_cpu, prefix_cpu)`` for the V4 ratio-block builders that
        need the same host mirrors.
        """
        fm = self.forward_metadata
        device = forward_batch.seq_lens.device
        bs = forward_batch.batch_size
        cu = fm.actual_seq_lengths_q_pa

        cu_cpu_t = getattr(fm, "actual_seq_lengths_q_pa_cpu", None)
        if cu_cpu_t is None or cu_cpu_t.numel() != cu.numel():
            cu_cpu_t = cu.cpu()
        cu_cpu = cu_cpu_t.tolist()
        fm.dsv4_max_input_capacity = max(
            1,
            max(
                (int(cu_cpu[idx + 1]) - int(cu_cpu[idx]) for idx in range(bs)),
                default=0,
            ),
        )
        prefix_cpu = self._extend_prefix_lens_cpu(forward_batch)
        # start_pos is each request's global chunk start. cache_mode=2 uses it
        # together with the explicit table to align history/current columns.
        if forward_batch.extend_prefix_lens is not None:
            fm.start_pos = forward_batch.extend_prefix_lens.to(
                device=device, dtype=torch.int32
            )
        elif prefix_cpu is not None:
            fm.start_pos = torch.tensor(
                prefix_cpu[:bs] + [0] * max(0, bs - len(prefix_cpu)),
                dtype=torch.int32,
                device=device,
            )
        else:
            fm.start_pos = torch.zeros(bs, dtype=torch.int32, device=device)
        fm.seqused = (cu[1:] - cu[:-1]).to(torch.int32)
        return cu_cpu, prefix_cpu

    def _build_seq_metadata_verify(self, forward_batch: ForwardBatch) -> None:
        """``start_pos``/``seqused``/``dsv4_max_input_capacity`` for eager
        verify; the shared seq scalars both generations' compressors consume.
        """
        fm = self.forward_metadata
        bs = forward_batch.batch_size
        n_draft = int(forward_batch.spec_info.draft_token_num)
        fm.start_pos = forward_batch.seq_lens[:bs].to(torch.int32)
        ragged_layout = self._dspark_ragged_verify_layout(forward_batch)
        if ragged_layout is not None:
            fm.seqused = ragged_layout.verify_lens.to(
                device=forward_batch.seq_lens.device, dtype=torch.int32
            )
        else:
            valid = forward_batch.seq_lens[:bs] > 0
            fm.seqused = valid.to(torch.int32) * int(n_draft)
        fm.dsv4_max_input_capacity = max(1, n_draft)

    def update_verify_buffers_to_fill_after_draft(
        self, spec_info, cuda_graph_bs: Optional[int]
    ):
        # V4-only: V4.1 keeps no c4/c128 verify buffers. This must stay on
        # the concrete class: AscendAttnBackend defines the same name and
        # precedes the mixins in the MRO, so a mixin override would be
        # shadowed by its no-op.
        if not (self._dsv4_has_c4 or self._dsv4_has_c128):
            return
        fm = self.forward_metadata
        positions = spec_info.positions
        c4_positions = getattr(fm, "positions_cmp_padding_c4", None)
        c128_positions = getattr(fm, "positions_cmp_padding_c128", None)
        if c4_positions is None or c128_positions is None:
            return

        n_draft = int(spec_info.draft_token_num)
        if not self.needs_cpu_seq_lens:
            # Mirrorless: fm.seq_lens_cpu_int is stale here and is refilled by
            # the eager init or replay refresh afterwards; skip this stale fill.
            return
        seq_lens_cpu = getattr(fm, "seq_lens_cpu_int", None)
        if seq_lens_cpu is None:
            seq_lens_cpu = getattr(spec_info, "seq_lens_cpu", None)
            if seq_lens_cpu is None:
                raise RuntimeError(
                    "DSV4 verify buffer refresh requires seq_lens_cpu_int on "
                    "forward metadata or seq_lens_cpu on spec_info."
                )
            seq_lens_cpu = seq_lens_cpu + n_draft

        self._fill_verify_positions_cmp_padding_one(
            positions, c4_positions, 4, seq_lens_cpu, n_draft=n_draft
        )
        self._fill_verify_positions_cmp_padding_one(
            positions, c128_positions, 128, seq_lens_cpu, n_draft=n_draft
        )


def _get_kv_indices(
    forward_batch: ForwardBatch,
    kv_len: int,
    page_table: torch.Tensor,
    req_idx: int,
    seqlen: int,
    page_size: Optional[int] = None,
) -> torch.Tensor:
    logic_start = max(0, seqlen - kv_len)
    logic_end = seqlen
    if page_size is None:
        page_size = get_attn_backend().page_size
    if page_size == 1:
        return page_table[req_idx, logic_start:logic_end]
    logic_pos = torch.arange(logic_start, logic_end, device=page_table.device)
    block_id = logic_pos // page_size
    offset_in_block = logic_pos % page_size
    return page_table[req_idx, block_id] * page_size + offset_in_block


class DeepseekV4AscendMultiStepDraftBackend:
    def __init__(
        self,
        model_runner: ModelRunner,
        topk: int,
        speculative_num_steps: int,
    ):
        self.topk = topk
        self.speculative_num_steps = speculative_num_steps
        self.attn_backends = [
            DeepseekV4AscendAttnBackend(model_runner, speculative_step_id=step_id)
            for step_id in range(speculative_num_steps)
        ]

    def common_template(self, forward_batch: ForwardBatch, call_fn):
        assert forward_batch.spec_info is not None

        for i in range(self.speculative_num_steps - 1):
            call_fn(i, forward_batch)

    def _step_out_cache_loc(self, forward_batch: ForwardBatch, step_id: int):
        out_cache_loc = forward_batch.out_cache_loc
        if out_cache_loc is None:
            return None

        single_step_width = forward_batch.batch_size * self.topk
        if out_cache_loc.numel() <= single_step_width:
            return out_cache_loc

        step_layout_width = self.topk * self.speculative_num_steps
        if step_layout_width == 0 or out_cache_loc.numel() % step_layout_width != 0:
            return out_cache_loc

        from sglang.srt.speculative.eagle_utils import per_step_draft_out_cache_loc

        batch_size = out_cache_loc.numel() // step_layout_width
        return per_step_draft_out_cache_loc(
            out_cache_loc,
            batch_size,
            self.topk,
            self.speculative_num_steps,
        )[step_id]

    def _step_out_cache_loc_dsv4(self, forward_batch: ForwardBatch, step_id: int):
        bundle = forward_batch.out_cache_loc_dsv4
        if bundle is None or forward_batch.out_cache_loc is None:
            return None

        step_width = forward_batch.batch_size * self.topk
        total_width = step_width * self.speculative_num_steps
        raw_total_width = bundle.out_full_loc.numel()
        if (
            raw_total_width < total_width
            and raw_total_width % self.speculative_num_steps == 0
            and (raw_total_width // self.speculative_num_steps) % self.topk == 0
        ):
            step_width = raw_total_width // self.speculative_num_steps
            total_width = raw_total_width
        if step_width == 0 or bundle.out_full_loc.numel() < total_width:
            return bundle

        full_steps = bundle.out_full_loc[:total_width].reshape(
            step_width // self.topk, self.topk, self.speculative_num_steps
        )
        full_steps = full_steps.permute((2, 0, 1)).reshape(
            self.speculative_num_steps, -1
        )
        swa_steps = bundle.out_swa_loc[:total_width].reshape(
            step_width // self.topk, self.topk, self.speculative_num_steps
        )
        swa_steps = swa_steps.permute((2, 0, 1)).reshape(self.speculative_num_steps, -1)

        return DSV4OutCacheLoc(
            out_full_loc=full_steps[step_id],
            out_swa_loc=swa_steps[step_id],
            out_c4_loc=(
                None if bundle.out_c4_loc is None else bundle.out_c4_loc.new_empty((0,))
            ),
            out_c128_loc=(
                None
                if bundle.out_c128_loc is None
                else bundle.out_c128_loc.new_empty((0,))
            ),
        )

    def _with_step_cache_locs(self, forward_batch: ForwardBatch, step_id: int, call_fn):
        old_out_cache_loc = forward_batch.out_cache_loc
        old_out_cache_loc_dsv4 = forward_batch.out_cache_loc_dsv4
        step_out_cache_loc = self._step_out_cache_loc(forward_batch, step_id)
        if step_out_cache_loc is not None:
            forward_batch.out_cache_loc = step_out_cache_loc
        forward_batch.out_cache_loc_dsv4 = self._step_out_cache_loc_dsv4(
            forward_batch, step_id
        )
        try:
            return call_fn()
        finally:
            forward_batch.out_cache_loc = old_out_cache_loc
            forward_batch.out_cache_loc_dsv4 = old_out_cache_loc_dsv4

    def _build_step_forward_batch(
        self, forward_batch: ForwardBatch, step_id: int
    ) -> ForwardBatch:
        from sglang.srt.model_executor.forward_batch_info import build_inner_fb_view

        step_fb = build_inner_fb_view(
            forward_batch,
            bs=forward_batch.batch_size,
            forward_mode=ForwardMode.DECODE,
        )
        old_bundle = forward_batch.out_cache_loc_dsv4
        step_out_cache_loc = self._step_out_cache_loc(forward_batch, step_id)
        step_bundle = self._step_out_cache_loc_dsv4(forward_batch, step_id)
        step_fb.out_cache_loc_dsv4 = step_bundle
        step_fb.global_forward_mode = getattr(
            forward_batch, "global_forward_mode", None
        )
        if (
            step_bundle is not None
            and step_bundle is not old_bundle
            and step_bundle.out_full_loc is not None
        ):
            step_fb.out_cache_loc = step_bundle.out_full_loc
        elif step_out_cache_loc is not None:
            step_fb.out_cache_loc = step_out_cache_loc
        return step_fb

    def init_forward_metadata(self, forward_batch: ForwardBatch):
        def call_fn(i, forward_batch):
            self._with_step_cache_locs(
                forward_batch,
                i,
                lambda: self.attn_backends[i].init_forward_metadata(forward_batch),
            )

        self.common_template(forward_batch, call_fn)

    def init_cuda_graph_state(self, max_bs, max_num_tokens):
        for i in range(self.speculative_num_steps):
            self.attn_backends[i].init_cuda_graph_state(max_bs, max_num_tokens)

    def init_forward_metadata_out_graph(
        self,
        forward_batch: ForwardBatch,
        in_capture: bool = False,
    ):
        def call_fn(i, forward_batch):
            self.attn_backends[i].init_forward_metadata_out_graph(
                self._build_step_forward_batch(forward_batch, i),
                in_capture=in_capture,
            )

        self.common_template(forward_batch, call_fn)

    def init_forward_metadata_in_graph(self, forward_batch: ForwardBatch) -> None:
        def call_fn(i, forward_batch):
            self.attn_backends[i].init_forward_metadata_in_graph(forward_batch)

        self.common_template(forward_batch, call_fn)

    def init_forward_metadata_replay_cuda_graph(
        self, forward_batch: ForwardBatch, bs: int
    ):
        def call_fn(i, forward_batch):
            old_oc = forward_batch.out_cache_loc
            old_bundle = forward_batch.out_cache_loc_dsv4
            step_bundle = self._step_out_cache_loc_dsv4(forward_batch, i)
            forward_batch.out_cache_loc_dsv4 = step_bundle
            if (
                step_bundle is not None
                and step_bundle is not old_bundle
                and step_bundle.out_full_loc is not None
            ):
                forward_batch.out_cache_loc = step_bundle.out_full_loc
            self.attn_backends[i]._replay_forward_batch = forward_batch
            try:
                self.attn_backends[i].init_forward_metadata_replay_cuda_graph(
                    bs,
                    forward_batch.req_pool_indices,
                    forward_batch.seq_lens,
                    seq_lens_sum=-1,
                    encoder_lens=None,
                    forward_mode=ForwardMode.DECODE,
                    spec_info=forward_batch.spec_info,
                    seq_lens_cpu=forward_batch.seq_lens_cpu,
                )
            finally:
                self.attn_backends[i]._replay_forward_batch = None
                forward_batch.out_cache_loc = old_oc
                forward_batch.out_cache_loc_dsv4 = old_bundle

        self.common_template(forward_batch, call_fn)
