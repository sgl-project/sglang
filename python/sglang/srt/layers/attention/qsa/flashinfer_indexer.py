"""QSA indexer selection on FlashInfer's SM90 kernels (flashinfer.dsa_indexer).

Selected by --qsa-indexer-backend (``auto`` on SM90). FlashInfer's ``backend="sm90"``
scorer computes ``sum_h relu(q_h . k)`` in fp32, bit-identical to the TileLang
scorers before their 1/sqrt(128) scale (which does not change the selection),
and ``top_k_ragged_transform`` picks the top 512 blocks per row with a
sampled-threshold kernel on SM90. The result is the TileLang + SGLang top-k
selection up to exact ties at the cutoff, which are broken arbitrarily:
request-relative block ids in arbitrary order, -1 padded, every block when a
row sees at most 512.

* Prefill: a warp-specialized WGMMA scorer over each row's window of the packed
  compressed keys, in balanced row chunks within the logits budget.
* Decode / target verify: a paged scorer that reads a request's compressed keys
  once for all of its verify rows (CUDA-graph capturable).

A process on another GPU or with a FlashInfer that lacks the SM90 kernels, and
calls outside their envelope (an fp8 indexer cache, block top-k != 512,
batch-invariant mode), keep the TileLang path.
"""

from __future__ import annotations

import functools
import logging

import torch

from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
from sglang.srt.runtime_context import get_exec
from sglang.srt.utils import is_cuda, is_sm90_supported

logger = logging.getLogger(__name__)

_BLOCK_TOPK = 512
_NUM_HEADS = 4
_HEAD_DIM = 128
_PAGE_SIZE = 16
# The paged scorer shares a request's key reads across at most four rows.
_MAX_ROWS_PER_REQUEST = 4
# The prefill scorer's CTA tile is 64 query rows.
_ROW_TILE = 64


@functools.lru_cache(maxsize=None)
def _flashinfer_ops():
    try:
        from flashinfer import top_k_ragged_transform
        from flashinfer.cute_dsl.availability import is_cute_dsl_available
        from flashinfer.dsa_indexer import dsa_indexer_logits
        from flashinfer.experimental.sm90_dsa_indexer import logits_width
    except ImportError:
        return None
    if not is_cute_dsl_available():
        return None
    return dsa_indexer_logits, logits_width, top_k_ragged_transform


def runtime_ok() -> bool:
    """Whether this process runs the QSA indexer on FlashInfer: an SM90 device and
    a FlashInfer that ships the SM90 kernels, unless --qsa-indexer-backend is
    tilelang. Declines are logged, as a warning when flashinfer is asked for by
    name."""
    if not is_cuda():
        return False
    return _runtime_ok(get_exec().kernel.qsa_indexer_backend)


@functools.lru_cache(maxsize=None)
def _runtime_ok(backend: str) -> bool:
    if backend == "tilelang":
        return False
    log = logger.warning if backend == "flashinfer" else logger.info
    if not is_sm90_supported():
        if backend == "flashinfer":
            log("QSA FlashInfer indexer disabled: it requires an SM90 GPU")
        return False
    if _flashinfer_ops() is None:
        log(
            "QSA FlashInfer indexer disabled: FlashInfer does not ship the SM90 "
            "DSA indexer kernels"
        )
        return False
    logger.info("QSA FlashInfer indexer enabled")
    return True


def _enabled(q: torch.Tensor, block_topk: int, num_heads: int) -> bool:
    return (
        q.is_cuda
        and q.dtype == torch.bfloat16
        and q.shape[-1] == _HEAD_DIM
        and num_heads == _NUM_HEADS
        and block_topk == _BLOCK_TOPK
        and not is_batch_invariant_mode_enabled()
        and _flashinfer_ops() is not None
    )


def prefill_supported(q, compressed_keys, block_topk, num_heads, max_row_keys) -> bool:
    return (
        _enabled(q, block_topk, num_heads)
        and q.shape[1] == _NUM_HEADS
        and compressed_keys.dtype == torch.bfloat16
        and compressed_keys.shape[-1] == _HEAD_DIM
        and compressed_keys.shape[0] > 0
        and max_row_keys is not None
        and max_row_keys > 0
    )


def decode_supported(q, compressed_cache, page_table, block_topk, num_heads) -> bool:
    # Decode q carries the indexer heads first, zero-padded to the TileLang width.
    return (
        _enabled(q, block_topk, num_heads)
        and q.shape[1] >= _NUM_HEADS
        and compressed_cache.dtype == torch.bfloat16
        and compressed_cache.dim() == 4
        and compressed_cache.shape[1] == _PAGE_SIZE
        and compressed_cache.shape[2] == 1
        and page_table.shape[1] > 0
    )


def select_prefill_blocks(
    q: torch.Tensor,
    compressed_keys: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    max_row_keys: int,
    logits_budget_bytes: int,
) -> torch.Tensor:
    """[rows, 512] int32 block ids relative to each row's start, -1 padded.

    Row ``r`` selects among keys ``[row_starts[r], row_ends[r])`` of the packed
    ``compressed_keys``; ``max_row_keys`` (host int) bounds every window."""
    dsa_indexer_logits, logits_width, top_k_ragged_transform = _flashinfer_ops()
    rows = q.shape[0]
    width = logits_width(max_row_keys)
    max_chunk = max(
        _ROW_TILE, logits_budget_bytes // (width * 4) // _ROW_TILE * _ROW_TILE
    )
    # Equal chunks of whole row tiles, so the last chunk is not a sliver.
    num_chunks = -(-rows // max_chunk)
    chunk = min(rows, -(-rows // (num_chunks * _ROW_TILE)) * _ROW_TILE)

    starts = row_starts.to(torch.int32)
    ends = row_ends.to(torch.int32)
    lengths = (ends - starts).contiguous()
    logits = torch.empty((chunk, width), dtype=torch.float32, device=q.device)
    offsets = torch.zeros(chunk, dtype=torch.int32, device=q.device)
    output = torch.empty((rows, _BLOCK_TOPK), dtype=torch.int32, device=q.device)
    for row_start in range(0, rows, chunk):
        row_end = min(row_start + chunk, rows)
        n = row_end - row_start
        # Rows that fit the top-k are selected whole without reading their scores.
        chunk_logits, col_starts = dsa_indexer_logits(
            q[row_start:row_end],
            compressed_keys,
            None,
            starts[row_start:row_end],
            ends[row_start:row_end],
            max_row_keys=max_row_keys,
            min_scored_len=_BLOCK_TOPK,
            out=logits[:n],
            backend="sm90",
        )
        output[row_start:row_end] = top_k_ragged_transform(
            chunk_logits,
            offsets[:n],
            lengths[row_start:row_end],
            _BLOCK_TOPK,
            row_starts=col_starts,
        )
    return output


def select_decode_blocks(
    q: torch.Tensor,
    compressed_cache: torch.Tensor,
    page_table: torch.Tensor,
    compressed_lengths: torch.Tensor,
    rows_per_request: int,
) -> torch.Tensor:
    """[rows, 512] int32 block ids for decode / target-verify rows, -1 padded.

    ``page_table`` and ``compressed_lengths`` have one entry per row. With
    ``rows_per_request`` > 1 (target verify under a CUDA graph) the rows of a
    request are consecutive and share its page table, so the scorer reads the
    request's keys once for all of them."""
    dsa_indexer_logits, _, top_k_ragged_transform = _flashinfer_ops()
    rows = q.shape[0]
    group = rows_per_request
    if not (1 < group <= _MAX_ROWS_PER_REQUEST and rows % group == 0):
        group = 1
    lengths = compressed_lengths.to(torch.int32).reshape(rows // group, group)
    table = page_table.to(torch.int32)
    if group > 1:
        table = table[::group]
    logits, _ = dsa_indexer_logits(
        q[:, :_NUM_HEADS].unflatten(0, (rows // group, group)),
        compressed_cache,
        None,
        None,
        None,
        block_table=table.contiguous(),
        context_lens=lengths,
        backend="sm90",
    )
    return top_k_ragged_transform(
        logits,
        torch.zeros(rows, dtype=torch.int32, device=q.device),
        lengths.reshape(rows),
        _BLOCK_TOPK,
        dsa_graph_safe=True,
    )
