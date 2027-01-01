"""The top-k selection of the DeepSeek V4.1 ratio-1/2 index layers: the full top-k
(``full_topk``), and the candidate schemes split by what a source publishes, a
DeepGEMM sparse table (``sparse_table``) or dense block ids (``dense_blocks``)."""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING, Tuple

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.ops.attention.dsa.litetopk_prefill import is_fp4_indexer_supported
from sglang.kernels.ops.attention.dsv4.candidate_table import CANDIDATE_BLOCK_SIZE
from sglang.kernels.ops.attention.dsv4.fp4_sparse_mqa_logits_sm120 import (
    is_sm120_fp4_sparse_mqa_supported,
    preload_fp4_sparse_mqa_logits_sm120,
)
from sglang.kernels.ops.attention.dsv4.index_logits import (
    flat_index_logits_widen_to_fp8,
    index_weights_dtype,
)
from sglang.srt.environ import envs

from .full_topk import FullTopKIndexer
from .selector import TopKSelector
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

__all__ = [
    "CandidateMetadata",
    "CapturedPrefillInputs",
    "DecodeCandidates",
    "DecodeInputs",
    "FullTopKIndexer",
    "PrefillCandidates",
    "PrefillInputs",
    "RowShard",
    "TopKSelector",
    "has_dense_fp4_indexer",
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


@functools.cache
def has_dense_fp4_indexer() -> bool:
    if not torch.cuda.is_available() or torch.version.cuda is None:
        return False
    try:
        import deep_gemm
    except ImportError:
        return False
    return hasattr(deep_gemm, "fp8_fp4_mqa_logits")


@functools.cache
def _use_deep_gemm_prefill() -> bool:
    return is_sm100_or_newer() and has_dense_fp4_indexer()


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
    selector: TopKSelector,
) -> FullTopKIndexer:
    # Prefill top-k from the sampled-threshold fp4 indexer (kernels/ops/attention/dsa/litetopk_prefill) where it
    # reproduces and beats the DeepGEMM + DeepSelect path: bf16 head weights, 32 index heads, a supported top-k.
    # 64 heads remains supported by the kernel but is disabled here until it beats dense DeepGEMM + DeepSelect at long context.
    # It fuses its own selection, so FlashInfer keeps the dense path.
    use_prefill_lite_topk = (
        selector.backend.is_sgl_kernel()
        and envs.SGLANG_OPT_USE_PREFILL_LITE_TOPK.get()
        and _use_deep_gemm_prefill()
        and is_fp4_indexer_supported()
        and index_weights_dtype() == torch.bfloat16
        and index_heads == 32
        and index_topk in (512, 1024, 2048)
    )
    return FullTopKIndexer(
        token_to_kv_pool=token_to_kv_pool,
        req_to_token=req_to_token,
        use_deep_gemm_prefill=_use_deep_gemm_prefill() or _use_sm90_prefill_scores(),
        use_deep_gemm_decode=is_sm100_or_newer(),
        selector=selector,
        use_prefill_lite_topk=use_prefill_lite_topk,
    )


def make_candidate_indexer(
    *,
    token_to_kv_pool: DeepSeekV4TokenToKVPool,
    req_to_token: torch.Tensor,
    page_size: int,
    candidate_topk_blocks: int,
    candidate_block_size: int,
    selector: TopKSelector,
) -> Tuple[PrefillCandidates, DecodeCandidates]:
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
        selector=selector,
    )
    # Without candidate blocks no layer is a candidate source or consumer.
    if candidate_topk_blocks <= 0:
        return dense_blocks, dense_blocks
    if (
        is_sm120_fp4_sparse_mqa_supported()
        and candidate_topk_blocks <= 2048
        and candidate_block_size == CANDIDATE_BLOCK_SIZE
    ):
        if not use_deep_gemm_prefill or get_parallel().attn_cp_size > 1:
            return dense_blocks, dense_blocks
        from .sparse_table import SparseTableBackend

        preload_fp4_sparse_mqa_logits_sm120()
        sparse_table = SparseTableBackend(
            token_to_kv_pool=token_to_kv_pool,
            page_size=page_size,
            candidate_topk_blocks=candidate_topk_blocks,
            candidate_block_size=candidate_block_size,
            selector=selector,
        )
        return sparse_table, dense_blocks
    # DeepGEMM's paged sparse mqa-logits kernels assert arch == 10 (see #49173).
    if not is_sm100():
        return dense_blocks, dense_blocks

    from sglang.srt.layers.deep_gemm_wrapper.configurer import (
        DEEPGEMM_PAGED_SPARSE_MQA_LOGITS,
    )

    if not DEEPGEMM_PAGED_SPARSE_MQA_LOGITS:
        raise RuntimeError(
            "the candidate indexer needs DeepGEMM's paged sparse MQA logits "
            "(sgl-deep-gemm >= 0.2.0 with SGLANG_ENABLE_JIT_DEEPGEMM on)"
        )
    from .sparse_table import SparseTableBackend

    sparse_table = SparseTableBackend(
        token_to_kv_pool=token_to_kv_pool,
        page_size=page_size,
        candidate_topk_blocks=candidate_topk_blocks,
        candidate_block_size=candidate_block_size,
        selector=selector,
    )
    # A CP rank's rows are an interleaved subset of the batch, and without the dense
    # fp4 indexer prefill scores on torch: both keep the sparse table on decode only.
    if not use_deep_gemm_prefill or get_parallel().attn_cp_size > 1:
        return dense_blocks, sparse_table
    return sparse_table, sparse_table
