"""The 8 index layers of a DSpark verify step on SM90, through
``kernels/ops/attention/dsv4/indexer_decode_sm90``: the rows of a request share
one key load, and the four consumer layers score only the union of the
request's candidate blocks.

Which calls take the kernels depends on the backend's ``prepare`` result and
host-side shapes only (``_unsupported_reason``), so the source and the
consumers of one step always agree and a CUDA graph is captured with one path.
Verify batches of 4 or 6 rows per request (the process's DSpark block) and at
most 96 requests per rank take them; plain decode, other block sizes, ragged
verify, larger batches and the operand layouts the kernels refuse keep the
generic path. The kernels select by themselves (ties to the smaller position),
so they replace only the sgl-kernel selector; a FlashInfer selector keeps the
generic path. The kernels rely on what a dense verify batch is by construction
(``token_req_indices``): the rows of a request are consecutive, share the
request's page table row and have consecutive positions; padding groups have
request row 0 and position 0.

Each process logs once whether its backends take the kernels, and once per
reason when a layer keeps the generic path for its operands.
"""

from __future__ import annotations

import functools
import logging
from typing import TYPE_CHECKING, List, Optional

import msgspec
import torch

from sglang.kernels.ops.attention.dsv4 import indexer_decode_sm90 as kernels

from .types import CandidateMetadata, DecodeInputs

if TYPE_CHECKING:
    from sglang.srt.mem_cache.deepseek_v4_memory_pool import DeepSeekV4TokenToKVPool

    from .selector import TopKSelector

logger = logging.getLogger(__name__)

# Reasons that follow the batch of a step; every other reason is the same in
# every step and is logged once.
_STEP_REASONS = frozenset(("not_verify", "rows_per_request", "rows", "too_many_rows"))


@functools.lru_cache(maxsize=None)
def _log_once(level: int, msg: str) -> None:
    logger.log(level, msg)


class Published(CandidateMetadata, msgspec.Struct, frozen=True):
    """What the source layer hands to the consumers of the same step."""

    candidates: List[kernels.PublishedCandidates]
    rows: int


def _covers_context(req_to_token: torch.Tensor) -> bool:
    """Whether every position a context can reach is inside the whole index-K pages the kernels read."""
    from sglang.srt.mem_cache.allocation_sizing import (
        get_alloc_page_size,
        get_max_decode_ahead,
    )

    cols = req_to_token.shape[1]
    reach = cols - get_max_decode_ahead(get_alloc_page_size())
    page = kernels.INDEX_K_PAGE_SIZE
    return all(
        min(cols // ratio, kernels.MAX_CONTEXT) // page * page * ratio >= reach
        for ratio in (1, 2)
    )


def _off_reason(
    *,
    rows_per_request: Optional[int],
    candidate_topk_blocks: int,
    candidate_block_size: int,
    req_to_token: torch.Tensor,
    selector: TopKSelector,
) -> Optional[str]:
    """Why an SM90 process's backend takes no verify batch, or None."""
    from sglang.srt.runtime_context import get_disagg

    if get_disagg().disaggregation_mode == "prefill":
        return "a prefill server"
    if not selector.backend.is_sgl_kernel():
        return f"the {selector.backend.value} top-k selector"
    if (candidate_topk_blocks, candidate_block_size) != (
        kernels.CANDIDATE_BLOCKS,
        kernels.CANDIDATE_BLOCK_SIZE,
    ):
        return f"{candidate_topk_blocks} x {candidate_block_size} candidate blocks"
    if rows_per_request not in kernels.ROWS_PER_REQUEST:
        return (
            f"speculative_num_draft_tokens={rows_per_request}, "
            f"not one of {kernels.ROWS_PER_REQUEST}"
        )
    if not _covers_context(req_to_token):
        return f"a context past {kernels.MAX_CONTEXT} positions"
    return None


def prepare(
    *,
    candidate_topk_blocks: int,
    candidate_block_size: int,
    req_to_token: torch.Tensor,
    selector: TopKSelector,
) -> Optional[int]:
    """The verify rows per request a backend's kernels take, compiled before any graph capture; None: none."""
    from sglang.srt.runtime_context import get_platform, get_spec

    if not get_platform().is_sm90:
        return None
    rows_per_request = get_spec().speculative_num_draft_tokens
    reason = _off_reason(
        rows_per_request=rows_per_request,
        candidate_topk_blocks=candidate_topk_blocks,
        candidate_block_size=candidate_block_size,
        req_to_token=req_to_token,
        selector=selector,
    )
    if reason is not None:
        _log_once(
            logging.INFO,
            f"DeepSeek-V4.1 SM90 verify indexer kernels: off ({reason})",
        )
        return None
    kernels.prepare(rows_per_request)
    _log_once(
        logging.INFO,
        f"DeepSeek-V4.1 SM90 verify indexer kernels: on, {rows_per_request} rows "
        f"per request, at most {kernels.MAX_REQUESTS} requests per step",
    )
    return rows_per_request


def _unsupported_reason(
    inputs: DecodeInputs,
    *,
    mode: str,
    rows_per_request: Optional[int],
    table: torch.Tensor,
    req_to_token: torch.Tensor,
) -> Optional[str]:
    """Why a call of ``mode`` (full, source, consume) keeps the generic path; None when the kernels take it."""
    ratio = 2 if mode == "full" else 1
    md, rows = inputs.paged_metadata, inputs.req_rows.shape[0]
    nr = md.rows_per_request
    if not inputs.is_verify:
        return "not_verify"
    if nr != rows_per_request:  # 1 for ragged verify graphs
        return "rows_per_request"
    if inputs.compress_ratio != ratio:
        return "compress_ratio"
    if rows == 0 or rows % nr or inputs.positions.shape[0] != rows:
        return "rows"
    if rows > kernels.MAX_REQUESTS * nr:
        return "too_many_rows"
    ix = inputs.indexer
    if (ix.index_topk, ix.n_heads, ix.index_head_dim) != (
        kernels.INDEX_TOPK,
        kernels.INDEX_HEADS,
        kernels.INDEX_HEAD_DIM,
    ):
        return "model_shape"
    page = kernels.INDEX_K_PAGE_SIZE
    if (
        md.compressed_page_size != page
        or table.shape[1] != page * (kernels.INDEX_HEAD_DIM // 2 + 4)
        or table.dtype != torch.uint8
        or not table.is_contiguous()
    ):
        return "index_k_layout"
    if (
        min(
            md.page_table.shape[1] * page,
            req_to_token.shape[1] // inputs.compress_ratio,
        )
        < kernels.CANDIDATE_BLOCKS * kernels.CANDIDATE_BLOCK_SIZE
    ):
        return "narrow_context"
    if (
        md.page_table.dtype != torch.int32
        or not md.page_table.is_contiguous()
        or md.page_table.shape[0] < rows
    ):
        return "page_table_layout"
    if req_to_token.dtype != torch.int32 or not req_to_token.is_contiguous():
        return "req_to_token_layout"
    out = inputs.out_page_indices
    if (
        out.dtype != torch.int32
        or out.shape[1] != kernels.INDEX_TOPK
        or not out.is_contiguous()
    ):
        return "output_layout"
    return kernels.unsupported_operands(mode, table, md.page_table)


def _take(
    inputs: DecodeInputs,
    *,
    mode: str,
    rows_per_request: Optional[int],
    pool: DeepSeekV4TokenToKVPool,
    req_to_token: torch.Tensor,
) -> Optional[torch.Tensor]:
    """The layer's index-K table if the kernels take this call, else None."""
    if rows_per_request is None:
        return None
    table = pool.get_index_k_with_scale_buffer(inputs.layer_id)
    reason = _unsupported_reason(
        inputs,
        mode=mode,
        rows_per_request=rows_per_request,
        table=table,
        req_to_token=req_to_token,
    )
    if reason is None:
        return table
    if reason not in _STEP_REASONS:
        _log_once(
            logging.WARNING,
            f"DeepSeek-V4.1 SM90 verify indexer kernels: {mode} layers keep the "
            f"generic path on this rank ({reason})",
        )
    return None


def _operands(
    inputs: DecodeInputs, table: torch.Tensor, req_to_token: torch.Tensor
) -> dict:
    ix, rows, pos = inputs.indexer, inputs.req_rows.shape[0], inputs.positions
    return dict(
        q=ix.queries(inputs.q_lora, inputs.freqs_cis[pos]).contiguous(),
        weights=ix.head_weights(inputs.x).contiguous(),
        req=inputs.req_rows.to(torch.int64),
        pos=pos.to(torch.int64),
        req_to_token=req_to_token,
        table=table,
        page_table=inputs.paged_metadata.page_table[:rows],
        out=inputs.out_page_indices[:rows],
        rows_per_request=inputs.paged_metadata.rows_per_request,
    )


def full(
    inputs: DecodeInputs,
    *,
    rows_per_request: Optional[int],
    pool: DeepSeekV4TokenToKVPool,
    req_to_token: torch.Tensor,
) -> bool:
    """Full top-k of a ratio-2 layer. False: the caller runs the generic path."""
    table = _take(
        inputs,
        mode="full",
        rows_per_request=rows_per_request,
        pool=pool,
        req_to_token=req_to_token,
    )
    if table is None:
        return False
    kernels.dsv41_indexer_decode_full(**_operands(inputs, table, req_to_token))
    return True


def source(
    inputs: DecodeInputs,
    *,
    rows_per_request: Optional[int],
    pool: DeepSeekV4TokenToKVPool,
    req_to_token: torch.Tensor,
) -> Optional[Published]:
    """Top-k and candidates of a ratio-1 source layer. None: the caller runs the generic path."""
    table = _take(
        inputs,
        mode="source",
        rows_per_request=rows_per_request,
        pool=pool,
        req_to_token=req_to_token,
    )
    if table is None:
        return None
    candidates = kernels.dsv41_indexer_decode_source(
        **_operands(inputs, table, req_to_token)
    )
    return Published(candidates=candidates, rows=inputs.req_rows.shape[0])


def consume(
    inputs: DecodeInputs,
    published: Published,
    *,
    rows_per_request: Optional[int],
    pool: DeepSeekV4TokenToKVPool,
    req_to_token: torch.Tensor,
) -> None:
    """A ratio-1 consumer layer whose source took the kernels: there is no generic path to fall back to."""
    table = pool.get_index_k_with_scale_buffer(inputs.layer_id)
    reason = _unsupported_reason(
        inputs,
        mode="consume",
        rows_per_request=rows_per_request,
        table=table,
        req_to_token=req_to_token,
    )
    if reason is None and published.rows != inputs.req_rows.shape[0]:
        reason = f"the source published {published.rows} rows"
    if reason is not None:
        raise RuntimeError(
            f"layer {inputs.layer_id} cannot consume the SM90 verify candidates "
            f"of its source: {reason}"
        )
    kernels.dsv41_indexer_decode_consume(
        published=published.candidates, **_operands(inputs, table, req_to_token)
    )
