from __future__ import annotations

import math
from typing import List, Optional, Tuple

import msgspec
import torch

from sglang.kernels.ops.attention.dcp_kernels import _lse_pack_dim
from sglang.kernels.ops.attention.dsa.transform_index import (
    transform_index_page_table_dcp,
)
from sglang.kernels.ops.attention.fixup_zero_kv import fixup_zero_kv_rows
from sglang.srt.layers.dcp.layout import dsa_shards_index_k
from sglang.srt.runtime_context import get_parallel

TRTLLM_MAX_BATCH_ROWS = 65535
# trtllm-gen and Prims-TS sparse MLA launch with the row count in a grid dimension
# (at most 65535): one launch of 65536 rows fails, trtllm-gen without raising.
SPARSE_MLA_MAX_ROWS_PER_LAUNCH = 32768
# FlashInfer carves heads * rows * 256 float2 softmax slots out of the workspace per call;
# the rest is kernel scratch.
_SOFTMAX_BYTES_PER_ROW_HEAD = 256 * 8
_SCRATCH_RESERVE_BYTES = 128 << 20
_LOG2E = math.log2(math.e)


def trtllm_rows_per_call(*, workspace_bytes: int, heads: int) -> int:
    rows = (workspace_bytes - _SCRATCH_RESERVE_BYTES) // (
        heads * _SOFTMAX_BYTES_PER_ROW_HEAD
    )
    return max(1, min(TRTLLM_MAX_BATCH_ROWS, rows))


class DcpPageTableCache(msgspec.Struct):
    """NOTE(vincentzed): GLM-5.2/5.3 reuse the previous layer's top-k tensor in
    57 of 78 layers; remapping once per fresh top-k cuts 78 launches/step to 21.
    """

    metadata: object = None
    layer_id: int = -1
    topk_indices: Optional[torch.Tensor] = None
    page_table: Optional[torch.Tensor] = None
    counts: Optional[torch.Tensor] = None
    csr_indptr: Optional[torch.Tensor] = None
    csr_indices: Optional[torch.Tensor] = None


def localize_dcp_page_table(
    cache: DcpPageTableCache,
    *,
    metadata: object,
    layer_id: int,
    topk_indices: Optional[torch.Tensor],
    page_table: torch.Tensor,
    dcp_size: int,
    dcp_rank: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    assert not dsa_shards_index_k(), "the sharded indexer already returns local slots"
    reuse = (
        topk_indices is not None
        and cache.metadata is metadata
        and cache.layer_id == layer_id - 1
        and cache.topk_indices is topk_indices
    )
    if not reuse:
        cache.metadata = metadata
        cache.topk_indices = topk_indices
        cache.page_table, cache.counts = transform_index_page_table_dcp(
            page_table, dcp_size, dcp_rank
        )
        cache.csr_indptr = cache.csr_indices = None
    cache.layer_id = layer_id
    return cache.page_table, cache.counts


def dcp_owned_csr(cache: DcpPageTableCache) -> tuple[torch.Tensor, torch.Tensor]:
    """CSR form of the owned slots last localized into ``cache``, built once
    per fresh top-k like the page table itself."""
    if cache.csr_indptr is None:
        from sglang.kernels.ops.attention.dsa.asm_sparse_mla_dcp import build_dcp_csr

        cache.csr_indptr, cache.csr_indices = build_dcp_csr(
            cache.page_table, cache.counts
        )
    return cache.csr_indptr, cache.csr_indices


def dcp_trtllm_sparse_attention(
    *,
    query: torch.Tensor,
    block_tables: torch.Tensor,
    seq_lens: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    **attention_kwargs,
) -> tuple[torch.Tensor, torch.Tensor]:
    import flashinfer.decode

    rows, _, heads, _ = query.shape
    out_dtype = torch.bfloat16
    if rows == 0:
        return (
            torch.empty(
                (0, 1, heads, attention_kwargs["kv_lora_rank"]),
                dtype=out_dtype,
                device=query.device,
            ),
            torch.empty((0, heads), dtype=torch.float32, device=query.device),
        )
    lse = torch.empty((rows, heads), dtype=torch.float32, device=query.device)
    workspace = attention_kwargs["workspace_buffer"]
    step = trtllm_rows_per_call(
        workspace_bytes=workspace.numel() * workspace.element_size(), heads=heads
    )
    if rows > step:
        attention_kwargs["enable_pdl"] = False
    top_k_lens = attention_kwargs.pop("sparse_mla_top_k_lens", None)
    outputs = []
    for start in range(0, rows, step):
        end = min(start + step, rows)
        output, _ = flashinfer.decode.trtllm_batch_decode_with_kv_cache_mla(
            query=query[start:end],
            block_tables=block_tables[start:end],
            seq_lens=seq_lens[start:end],
            return_lse=True,
            lse=lse[start:end],
            sparse_mla_top_k_lens=(
                None if top_k_lens is None else top_k_lens[start:end]
            ),
            **attention_kwargs,
        )
        output = output.view(end - start, heads, -1)
        fixup_zero_kv_rows(
            output,
            lse[start:end],
            seq_lens[start:end],
            cu_seqlens_q[: end - start + 1],
            1,
        )
        outputs.append(output)
    output = outputs[0] if len(outputs) == 1 else torch.cat(outputs)
    return output.view(rows, 1, heads, -1), lse


def fold_attention_sink(
    output: torch.Tensor,
    lse: torch.Tensor,
    sink: torch.Tensor,
    *,
    head_offset: int,
) -> None:
    """Fold sink logits in place into heads ``[head_offset, +len(sink))`` of a partial
    with base-2 LSE; each head must be folded on exactly one DCP rank."""
    heads = slice(head_offset, head_offset + sink.numel())
    partial_lse = lse[:, heads]
    folded_lse = torch.logaddexp2(partial_lse, sink * _LOG2E)
    scale = torch.exp2(partial_lse - folded_lse).unsqueeze(-1)
    output[:, heads] = (output[:, heads].float() * scale).to(output.dtype)
    lse[:, heads] = folded_lse


def dcp_gathered_prefill_crossover(
    *,
    v_head_dim: int,
    kv_lora_rank: int,
    qk_rope_head_dim: int,
    partial_dtype: torch.dtype,
    kv_dtype: torch.dtype,
    project_before_merge: bool,
    q_all_gather: bool,
    ag_rs_merge: bool,
    dcp_size: int,
) -> float:
    """Prefix tokens per extend token and gathered head at which the two DCP
    prefill routes put the same bytes on the wire. Every collective but the
    ag_rs LSE gather moves (W-1)/W of its volume, so the bandwidth cancels and
    the width ``dcp_size`` survives only under ``ag_rs_merge``."""
    latent = kv_lora_rank + qk_rope_head_dim
    partial_width = v_head_dim if project_before_merge else kv_lora_rank
    if ag_rs_merge:
        # cp_lse_ag_out_rs_mla reduce-scatters the partials in fp32 and
        # all-gathers the fp32 LSE on its own: a rank receives W-1 whole LSE
        # copies, W times the (W-1)/W share every other term is counted in.
        fp32 = torch.float32.itemsize
        owned = (partial_width + dcp_size) * fp32
    else:
        owned = (partial_width + _lse_pack_dim(partial_dtype)) * partial_dtype.itemsize
    if q_all_gather:
        # The query crosses in the KV dtype (see "Gather the DSA DCP Q in the
        # FP8 KV dtype"), one latent-wide row per head per extend token.
        owned += latent * kv_dtype.itemsize
    return owned / (latent * kv_dtype.itemsize)


def dcp_use_gathered_prefill(
    extend_prefix_lens_cpu: List[int],
    extend_num_tokens: int,
    gathered_heads: int,
    crossover: float,
    dcp_size: int,
) -> bool:
    """Whether this DCP prefill gathers the cached prefix instead of the query.
    The gather reads position p from rank p % W, so prefixes must be page-whole."""
    if any(p % dcp_size for p in extend_prefix_lens_cpu):
        return False
    prefix = sum(extend_prefix_lens_cpu)
    return prefix < crossover * gathered_heads * extend_num_tokens


def dcp_gathered_page_table(
    dcp_kv_indptr: torch.Tensor,
    dcp_kv_indices: torch.Tensor,
    seq_lens: torch.Tensor,
    width: int,
) -> torch.Tensor:
    """[bs, width] sequence position -> row of the all-gathered ``dcp_kv_buffer``."""
    cols = torch.arange(width, device=seq_lens.device)
    valid = cols < seq_lens[:, None]
    flat = torch.where(valid, dcp_kv_indptr[:-1, None].long() + cols, 0)
    return torch.where(valid, dcp_kv_indices[flat], 0).to(torch.int32)


def dcp_split_rows(rows: int) -> Tuple[int, int, int, int]:
    """``(per, slot, lo, hi)``: every rank owns a stride of ``per`` rows starting
    at ``slot``, and scores the rows ``[lo, hi)`` of it that exist.

    The uniform stride makes the rank-major concatenation of the strides land
    row ``i`` back at row ``i``. ``slot`` is not clamped to ``rows``: the
    in-place all-gather needs this rank's own slot even when it has no rows.
    """
    group = get_parallel().dcp_group
    per = -(-rows // group.world_size)
    slot = group.rank_in_group * per
    return per, slot, min(slot, rows), min(slot + per, rows)


def dcp_all_gather_rows_(buf: torch.Tensor, per: int, slot: int) -> None:
    """In-place inverse of ``dcp_split_rows`` on ``world_size * per`` rows of
    ``buf``. Rows at and past the real row count are left unspecified."""
    group = get_parallel().dcp_group
    out = buf[: group.world_size * per]
    if out.dtype == torch.int32:
        # Bit copy: lets the int32 top-k take the float-only custom all-gather.
        out = out.view(torch.float32)
    group.all_gather_into_tensor(out, out[slot : slot + per])
