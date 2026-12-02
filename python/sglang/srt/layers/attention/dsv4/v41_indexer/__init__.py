"""The top-k selection of the DeepSeek V4.1 ratio-1/2 index layers: the full top-k
(``full_topk``), and the candidate schemes split by what a source publishes, a
DeepGEMM sparse table (``sparse_table``) or dense block ids (``dense_blocks``)."""

from __future__ import annotations

import functools
import logging
from typing import TYPE_CHECKING, Tuple

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.ops.attention.dsa.litetopk_prefill import is_fp4_indexer_supported
from sglang.kernels.ops.attention.dsv4.candidate_table import CANDIDATE_BLOCK_SIZE
from sglang.kernels.ops.attention.dsv4.index_logits import (
    flat_index_logits_widen_to_fp8,
    index_weights_dtype,
)
from sglang.srt.environ import envs
from sglang.srt.utils.device import get_device_sm, is_sail

from .full_topk import FullTopKIndexer
from .types import (
    CandidateMetadata,
    CapturedPrefillInputs,
    DecodeCandidates,
    DecodeInputs,
    PrefillCandidates,
    PrefillInputs,
    RowShard,
)

if TYPE_CHECKING:
    from sglang.srt.mem_cache.deepseek_v4_memory_pool import DeepSeekV4TokenToKVPool

logger = logging.getLogger(__name__)

__all__ = [
    "CandidateMetadata",
    "CapturedPrefillInputs",
    "DecodeCandidates",
    "DecodeInputs",
    "FullTopKIndexer",
    "PrefillCandidates",
    "PrefillInputs",
    "RowShard",
    "has_dense_fp4_indexer",
    "has_dense_int8_indexer",
    "is_sm100",
    "is_sm100_or_newer",
    "make_candidate_indexer",
    "make_full_topk_indexer",
]


@functools.cache
def is_sm100() -> bool:
    # Strict SM100 only. DeepGEMM's *sparse* mqa-logits kernels (and the
    # paged sparse metadata) assert arch == 10, so only the
    # candidate/sparse-table path is gated on this; see #49173.
    return current_arch().is_sm(10)


@functools.cache
def is_sm100_or_newer() -> bool:
    # The *dense* DeepGEMM fp8_fp4 mqa-logits kernels support SM100 and newer
    # (sgl-deep-gemm 0.2.6 dispatches arch 12 with the fp32 weights/logits
    # contract, see kernels/ops/attention/dsv4/index_logits.py); Hopper prefill
    # takes _use_sm90_prefill_scores and non-CUDA devices take the torch indexer.
    return current_arch().is_sm_at_least(10)


def use_deep_gemm_fp4_indexer() -> bool:
    return is_sail() or is_sm100_or_newer()


@functools.cache
def has_dense_fp4_indexer() -> bool:
    if not torch.cuda.is_available() or torch.version.cuda is None:
        return False
    try:
        import deep_gemm
    except (ImportError, OSError, RuntimeError):
        return False
    return hasattr(deep_gemm, "fp8_fp4_mqa_logits")


@functools.cache
def has_dense_int8_indexer() -> bool:
    if not torch.cuda.is_available() or torch.version.cuda is None:
        return False
    try:
        import deep_gemm
    except (ImportError, OSError, RuntimeError):
        return False
    return callable(getattr(deep_gemm, "int8_mqa_logits", None))


@functools.cache
def _use_deep_gemm_prefill() -> bool:
    from sglang.srt.layers.attention.dsv4.indexer_quant import use_dsv41_int8_indexer

    if use_dsv41_int8_indexer():
        return is_sail() and has_dense_int8_indexer()
    return use_deep_gemm_fp4_indexer() and has_dense_fp4_indexer()


@functools.cache
def _use_sm90_prefill_scores() -> bool:
    # The batched prefill with flat_index_logits_tiles on DeepGEMM's fp8 kernel.
    return flat_index_logits_widen_to_fp8() and has_dense_fp4_indexer()


def make_full_topk_indexer(
    *,
    token_to_kv_pool: DeepSeekV4TokenToKVPool,
    req_to_token: torch.Tensor,
    index_heads: int,
    index_topk: int,
) -> FullTopKIndexer:
    from sglang.srt.layers.attention.dsv4.indexer_quant import use_dsv41_int8_indexer

    # Prefill top-k from the sampled-threshold fp4 indexer (kernels/ops/attention/dsa/litetopk_prefill) where it
    # reproduces the DeepGEMM path: bf16 head weights, 32 or 64 index heads, a supported top-k.
    use_prefill_lite_topk = (
        envs.SGLANG_OPT_USE_PREFILL_LITE_TOPK.get()
        and not use_dsv41_int8_indexer()
        and _use_deep_gemm_prefill()
        and is_fp4_indexer_supported()
        and index_weights_dtype() == torch.bfloat16
        and index_heads in (32, 64)
        and index_topk in (512, 1024, 2048)
    )
    return FullTopKIndexer(
        token_to_kv_pool=token_to_kv_pool,
        req_to_token=req_to_token,
        use_deep_gemm_prefill=_use_deep_gemm_prefill() or _use_sm90_prefill_scores(),
        use_deep_gemm_decode=use_deep_gemm_fp4_indexer(),
        use_prefill_lite_topk=use_prefill_lite_topk,
    )


def make_candidate_indexer(
    *,
    token_to_kv_pool: DeepSeekV4TokenToKVPool,
    req_to_token: torch.Tensor,
    page_size: int,
    candidate_topk_blocks: int,
    candidate_block_size: int,
    index_n_heads: int | None = None,
    index_head_dim: int | None = None,
) -> Tuple[PrefillCandidates, DecodeCandidates]:
    from sglang.srt.layers.attention.dsv4.indexer_quant import (
        use_dsv41_int8_indexer,
    )
    from sglang.srt.runtime_context import get_parallel

    from .dense_blocks import DenseBlocksBackend

    use_deep_gemm_prefill = _use_deep_gemm_prefill()
    use_sm90_prefill_scores = not use_deep_gemm_prefill and _use_sm90_prefill_scores()
    dense_blocks = DenseBlocksBackend(
        token_to_kv_pool=token_to_kv_pool,
        req_to_token=req_to_token,
        candidate_topk_blocks=candidate_topk_blocks,
        candidate_block_size=candidate_block_size,
        use_deep_gemm_publish=use_deep_gemm_prefill or use_sm90_prefill_scores,
        use_deep_gemm_consume=use_deep_gemm_prefill,
        use_sm90_deep_gemm_consume=(
            use_sm90_prefill_scores
            and candidate_block_size == CANDIDATE_BLOCK_SIZE
            and envs.SGLANG_OPT_DSV41_SM90_DEEPGEMM_PREFILL.get()
        ),
    )
    # Without candidate blocks no layer is a candidate source or consumer.
    # Native sparse-table kernels remain strict SM100; SAIL uses vendor SM89+
    # for FP4, or 810E (SM 8.0) with H=32, D=128 and a 512-byte-aligned index-K
    # page stride (page_size % 128 == 0) for int8_paged_sparse_mqa_logits.
    if is_sail():
        sm = get_device_sm()
        if use_dsv41_int8_indexer():
            supports_sparse = (
                sm == 80
                and index_n_heads in (None, 32)
                and index_head_dim in (None, 128)
            )
            if supports_sparse and token_to_kv_pool is not None:
                index_pools = getattr(token_to_kv_pool, "index_pools", None) or {}
                for ratio in (1, 2):
                    pool = index_pools.get(ratio)
                    if pool is not None and (pool.page_size * 132) % 512 != 0:
                        logger.warning(
                            "INT8 sparse indexer requires a 512-byte-aligned "
                            "page stride (got ratio=%d page_size=%d); falling "
                            "back to dense blocks.",
                            ratio,
                            pool.page_size,
                        )
                        supports_sparse = False
                        break
        else:
            supports_sparse = sm >= 89
    else:
        supports_sparse = is_sm100() and not use_dsv41_int8_indexer()
    if not supports_sparse or candidate_topk_blocks <= 0:
        return dense_blocks, dense_blocks
    # SparseTableBackend requires block_size=8; DeepGEMM sparse metadata requires
    # topk_blocks % 4 == 0, and sort_candidate_blocks / topk_transform_sparse cap
    # topk_blocks at 2048.
    if (
        candidate_block_size != 8
        or candidate_topk_blocks % 4 != 0
        or candidate_topk_blocks > 2048
    ):
        logger.warning(
            "Sparse candidate indexer requires block_size=8 and "
            "topk_blocks in (0, 2048] divisible by 4 (got block_size=%d, "
            "topk_blocks=%d); falling back to dense blocks.",
            candidate_block_size,
            candidate_topk_blocks,
        )
        return dense_blocks, dense_blocks

    from sglang.srt.layers.deep_gemm_wrapper.configurer import (
        DEEPGEMM_PAGED_SPARSE_MQA_LOGITS,
    )

    if not DEEPGEMM_PAGED_SPARSE_MQA_LOGITS:
        logger.warning(
            "Candidate indexer requested but DeepGEMM has no paged sparse MQA "
            "logits API (sgl-deep-gemm >= 0.2.0 with "
            "SGLANG_ENABLE_JIT_DEEPGEMM on); falling back to dense blocks."
        )
        return dense_blocks, dense_blocks
    from .sparse_table import SparseTableBackend

    sparse_table = SparseTableBackend(
        token_to_kv_pool=token_to_kv_pool,
        page_size=page_size,
        candidate_topk_blocks=candidate_topk_blocks,
        candidate_block_size=candidate_block_size,
    )
    # A CP rank's rows are an interleaved subset of the batch, and without the dense
    # indexer prefill scores on torch: both keep the sparse table on decode only.
    if not use_deep_gemm_prefill or get_parallel().attn_cp_size > 1:
        return dense_blocks, sparse_table
    return sparse_table, sparse_table
