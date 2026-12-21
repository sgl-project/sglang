"""gfx950 DSA paths: Kimi-K3.1 partials over this rank's fp8_ds_mla shard, and
the target-verify sparse-attention input pack."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.ops.attention.dsa.sparse_mla_decode_gfx950 import (
    sparse_mla_decode_gfx950,
    supports_sparse_mla_decode_gfx950,
)
from sglang.kernels.ops.attention.dsa.verify_input_pack import (
    bf16_cast_table,
    dsa_verify_input_pack,
)
from sglang.srt.utils import is_gfx95_supported

if TYPE_CHECKING:
    from sglang.srt.layers.attention.dsa_backend import (
        DeepseekSparseAttnBackend,
        DSAMetadata,
    )
    from sglang.srt.layers.radix_attention import RadixAttention
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch
    from sglang.srt.model_executor.forward_mode import ForwardMode

_is_gfx95 = is_gfx95_supported()

logger = logging.getLogger(__name__)

# Not a correctness bound: the pack is exact for any row count. This is the
# largest verify batch it was measured at: 96 requests of 6 draft tokens.
# Measured on MI355X under CUDA-graph replay, in the layout target verify hands
# over (a heads-first query and a separate zero-width q_rope), at contexts of
# 2100 to 70000 tokens: 10 to 18 us per layer ahead of the separate launches at
# every size from 6 to 576 rows. For a contiguous query passed whole, where
# main has no concat to save, it is ahead up to 288 rows and behind from 336
# rows at context 8192. Larger batches keep the separate launches.
_VERIFY_INPUT_PACK_MAX_ROWS = 576
# TileLang reads the index table in blocks of this many columns, see _forward_tilelang.
_TILELANG_INDEX_BLOCK = 64
# Row counts whose first packed call was logged. A packed call runs in Python
# once per captured graph and per eager step, so the log holds one line per
# verify batch size the server captured.
_logged_pack_rows: set[int] = set()


def sharded_index_k_ctx_lens(
    backend: DeepseekSparseAttnBackend,
    forward_mode: ForwardMode,
    cache_seqlens_int32: torch.Tensor,
    seqlens_expanded: torch.Tensor,
    bs: int,
) -> Optional[torch.Tensor]:
    """The paged_mqa_ctx_lens_2d of a decode or target-verify batch on a sharded
    index-K: this rank's index-K lengths, without DeepGEMM's schedule; else None."""
    if not (
        backend.dsa_shards_index_k
        and (forward_mode.is_decode_or_idle() or forward_mode.is_target_verify())
    ):
        return None
    return backend._build_paged_mqa_schedule_2d_ctx_lens(
        forward_mode, cache_seqlens_int32, seqlens_expanded, bs
    )


def forward_triton_dcp_partial(
    backend: DeepseekSparseAttnBackend,
    q_nope: torch.Tensor,
    q_rope: torch.Tensor,
    kv_cache: torch.Tensor,
    page_table_1: torch.Tensor,
    layer: RadixAttention,
) -> tuple[torch.Tensor, torch.Tensor]:
    """A decode or target-verify layer over this rank's KV shard: (o [T, H, D],
    natural-log lse [T, H]) for the merge, as _forward_flashmla_kv's
    dcp_partial returns."""
    # the indexer's local slots (dcp_local_topk) and their counts
    topk_length = backend.forward_metadata.dcp_topk_length
    pad = page_table_1.shape[0] - topk_length.shape[0]
    if pad > 0:  # padded rows (DP / attention-TP padding) select nothing
        topk_length = torch.nn.functional.pad(topk_length, (0, pad))
    # Each rank holds about 1/N of the global top-k; bound rows by their share.
    expected_topk = -(-page_table_1.shape[-1] // backend.attn_dcp_size)
    # gfx950: the MXFP8 opus port instead of Triton split-K for fp8_ds_mla decode
    if _is_gfx95 and supports_sparse_mla_decode_gfx950(
        q_nope, kv_cache, layer.v_head_dim
    ):
        o, lse = sparse_mla_decode_gfx950(
            q_nope=q_nope,
            q_rope=q_rope,
            kv=kv_cache,
            indices=page_table_1.unsqueeze(1),
            sm_scale=layer.scaling,
            topk_length=topk_length,
            expected_topk=expected_topk,
        )
        return o.squeeze(0), lse

    from sglang.kernels.ops.attention.dsa.triton_sparse_mla_decode import (
        triton_sparse_mla_decode_splitk,
    )

    stream_id = int(torch.cuda.current_stream(q_nope.device).cuda_stream)
    workspace = backend._triton_sparse_mla_workspaces.setdefault(stream_id, [])
    o, lse = triton_sparse_mla_decode_splitk(
        q_nope=q_nope,
        q_rope=q_rope,
        kv=kv_cache,
        indices=page_table_1.unsqueeze(1),
        sm_scale=layer.scaling,
        d_v=layer.v_head_dim,
        workspace=workspace,
        return_lse=True,
        lengths=topk_length,
        expected_topk=expected_topk,
        natural_lse=True,
    )
    return o.squeeze(0), lse


def dcp_gather_kv_cache(
    backend: DeepseekSparseAttnBackend,
    kv_cache: torch.Tensor,
    forward_batch: ForwardBatch,
    metadata: DSAMetadata,
) -> torch.Tensor:
    """``DeepseekSparseAttnBackend.dcp_gather_kv_cache``: the send buffer is read
    straight from this rank's cache rows and the output is page-padded in place."""
    from sglang.srt.layers.attention.dsa.dsa_dcp_sharded_hip import (
        dcp_gather_request_rows,
    )

    assert metadata.dcp_local_kv_rows is not None
    rows = kv_cache.view(torch.uint8).view(-1, backend.kv_cache_dim)
    gathered = dcp_gather_request_rows(
        rows,
        forward_batch.seq_lens_cpu,
        row_ids=metadata.dcp_local_kv_rows,
        page_size=backend.physical_page_size,
    )
    return gathered.view(kv_cache.dtype)


def init_verify_input_pack(
    backend: DeepseekSparseAttnBackend,
) -> Optional[torch.Tensor]:
    """The BF16 -> FP8 cast table of the target-verify input pack, or None for a
    backend whose verify layers keep the separate launches.

    Only the chain of an unfused PAGED top-k feeding TileLang over an FP8
    latent cache is packed, and only for a NoPE query, which is one tensor
    whether or not the caller concatenated it.
    """
    if not (
        _is_gfx95
        and backend.dsa_decode_impl == "tilelang"
        # gfx950's FP8 KV cache dtype
        and backend.kv_cache_dtype == torch.float8_e4m3fn
        and backend.qk_rope_head_dim == 0
        and backend.speculative_num_draft_tokens
        # fused top-k hands over physical slots; hisparse and DCP remap them
        and not backend.use_fused_topk
        and backend.hisparse_coordinator is None
        and backend.attn_dcp_size == 1
        and not backend.dsa_shards_index_k
    ):
        return None
    return bf16_cast_table(backend.device, backend.kv_cache_dtype)


def pack_tilelang_verify_inputs(
    backend: DeepseekSparseAttnBackend,
    q_nope: torch.Tensor,
    q_rope: torch.Tensor,
    kv_cache: torch.Tensor,
    topk_indices: Optional[torch.Tensor],
    metadata: DSAMetadata,
) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
    """(q_all in the cache's FP8 dtype, page_table_1 padded for TileLang) of a
    PAGED target-verify layer in one launch, exactly as forward_extend's
    transform_index_page_table_prefill and query concat, _forward_tilelang's
    padding and tilelang_sparse_fwd's query cast produce them; None to run
    those instead."""
    cast_table = backend._verify_input_pack_table
    page_table = metadata.page_table_1
    cu_seqlens_q = metadata.cu_seqlens_q
    extend_lens = metadata.dsa_extend_seq_lens_list
    if (
        cast_table is None
        or topk_indices is None
        or page_table is None
        or cu_seqlens_q is None
        or extend_lens is None
    ):
        return None
    rows = q_nope.shape[0]
    if not (
        0 < rows <= _VERIFY_INPUT_PACK_MAX_ROWS
        # NoPE: q_nope is all of q_all
        and q_rope.shape[-1] == 0
        and q_nope.dtype == torch.bfloat16
        # any dense layout: the absorbed query arrives as a rows-first view
        # of a [heads, rows, dim] tensor
        and q_nope.ndim == 3
        and kv_cache.dtype == backend.kv_cache_dtype
        and topk_indices.ndim == 2
        and topk_indices.shape[0] == rows
        and topk_indices.dtype == torch.int32
        and page_table.ndim == 2
        and page_table.shape[0] >= rows
        and page_table.dtype == torch.int32
        and cu_seqlens_q.ndim == 1
        and cu_seqlens_q.dtype == torch.int32
        and cu_seqlens_q.is_contiguous()
        # Every row a live verify row. The pack reads only cu_seqlens_q[-1]
        # where the transform walks each [cu[i], cu[i + 1]); the two agree
        # because target-verify metadata builds cu_seqlens_q as arange(rows + 1)
        # (init_forward_metadata and _build_forward_metadata_cuda_graph), which
        # the entry count stands for here: the values are not read on the host.
        and cu_seqlens_q.numel() == rows + 1
        and sum(extend_lens) == rows
        and q_nope.device
        == topk_indices.device
        == page_table.device
        == cu_seqlens_q.device
        == cast_table.device
    ):
        return None
    packed = dsa_verify_input_pack(
        q_nope,
        topk_indices,
        page_table,
        cu_seqlens_q,
        cast_table,
        kv_cache.dtype,
        index_block=_TILELANG_INDEX_BLOCK,
    )
    if rows not in _logged_pack_rows:
        _logged_pack_rows.add(rows)
        logger.info(
            "DSA verify input pack: rows=%d topk=%d padded_topk=%d, "
            "page table and FP8 query of TileLang target verify in one launch",
            rows,
            topk_indices.shape[1],
            packed[1].shape[1],
        )
    return packed
