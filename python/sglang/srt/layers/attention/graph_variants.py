from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar, Optional, Protocol

import msgspec

if TYPE_CHECKING:
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch


logger = logging.getLogger(__name__)

DSA_DENSE = "dense"
DSA_SPARSE = "sparse"


class AttentionGraphVariants(Protocol):
    # Capture order is significant when variants share a graph memory pool.
    capture_labels: ClassVar[tuple[str, ...]]

    def select(self, forward_batch: ForwardBatch) -> str:
        """Select one of capture_labels for the batch."""
        ...


@dataclass(frozen=True)
class DsaGraphVariants:
    index_topk: int
    # Dense comes first: the sparse capture peak subsumes its shared-pool storage.
    capture_labels: ClassVar[tuple[str, ...]] = (DSA_DENSE, DSA_SPARSE)

    def select(self, forward_batch: ForwardBatch) -> str:
        seq_lens_cpu = forward_batch.seq_lens_cpu
        if seq_lens_cpu is not None and seq_lens_cpu.numel() > 0:
            # Plain decode maintains this host mirror without a D2H sync.
            batch_max_kv_len = int(seq_lens_cpu.max().item())
        elif forward_batch.seq_lens is not None and forward_batch.seq_lens.numel() > 0:
            # Fallback: a single scalar reduction d2h (cheap, per-step).
            batch_max_kv_len = int(forward_batch.seq_lens.max().item())
        else:
            # No length info: be safe and use the correct-for-all sparse graph.
            return DSA_SPARSE
        return DSA_DENSE if batch_max_kv_len <= self.index_topk else DSA_SPARSE


class SeqLenBucketGraphVariants(msgspec.Struct, frozen=True):
    """Graphs keyed by the batch's longest request: the first bucket whose limit
    covers it, else the fallback, which must serve any length."""

    # (label, max_seq_len it serves), ascending.
    graph_limits: tuple[tuple[str, int], ...]
    fallback_label: str

    @property
    def capture_labels(self) -> tuple[str, ...]:
        return tuple(label for label, _ in self.graph_limits) + (self.fallback_label,)

    def select(self, forward_batch: ForwardBatch) -> str:
        # Only the host mirror is read: a device max would sync every replay.
        lengths = forward_batch.seq_lens_cpu
        if lengths is not None and lengths.device.type == "cpu" and lengths.numel() > 0:
            max_seq_len = int(lengths.max())
            for label, limit in self.graph_limits:
                if max_seq_len <= limit:
                    return label
        return self.fallback_label


def create_attention_graph_variants(hf_config) -> Optional[AttentionGraphVariants]:
    from sglang.srt.configs.model_config import (
        get_dsa_index_kpool,
        get_dsa_index_topk,
        is_deepseek_dsa,
    )
    from sglang.srt.utils import is_hip

    if is_hip() and is_deepseek_dsa(hf_config):
        # KPool has no dense-skip path: both variants run the full indexer.
        # Capture it once, keeping the regular DSA dense/sparse split intact.
        if get_dsa_index_kpool(hf_config) > 1:
            return None

        index_topk = get_dsa_index_topk(hf_config)
        logger.info(
            "[dense-decode] DSA dual-graph enabled: capturing "
            "dense (k-only) + sparse (full indexer) decode graphs; "
            "dispatch on batch_max_kv_len vs index_topk=%d.",
            index_topk,
        )
        return DsaGraphVariants(index_topk)
    return None


DSV41_CANDIDATE_FILTERED = "candidate_filtered"
DSV41_CANDIDATE_UNFILTERED = "candidate_unfiltered"
# SGLANG_OPT_DSV41_TARGET_METADATA_EARLY serves these target verify variants.
DSV41_EARLY_VERIFY_VARIANTS = frozenset(
    {DSV41_CANDIDATE_UNFILTERED, DSV41_CANDIDATE_FILTERED}
)


@dataclass(frozen=True)
class Dsv41CandidateGraphVariants:
    """Candidate-indexer graphs keyed by the batch's longest request; a variant
    below its limit skips low-ratio scoring or candidate filtering."""

    # (label, max_seq_len it serves), ascending; the last label is the fallback.
    graph_limits: tuple[tuple[str, int], ...]
    capture_labels: tuple[str, ...]
    verify_extra_tokens: int = 0

    def select(self, forward_batch: ForwardBatch) -> str:
        lengths = getattr(forward_batch, "seq_lens_cpu", None)
        max_seq_len = None
        if lengths is not None and lengths.device.type == "cpu" and lengths.numel() > 0:
            max_seq_len = int(lengths.max())
        if max_seq_len is None and self.verify_extra_tokens:
            # Includes acceptance still in flight, without a GPU-to-CPU copy.
            max_seq_len = getattr(
                getattr(forward_batch, "spec_info", None),
                "candidate_max_seq_len_upper_bound",
                None,
            )
        return self.select_for_max_seq_len(max_seq_len)

    def select_for_max_seq_len(self, max_seq_len: Optional[int]) -> str:
        """The variant for a batch whose longest request (before this step's verify
        tokens) is ``max_seq_len``; None, when unknown, takes the fallback."""
        if max_seq_len is not None:
            max_seq_len += self.verify_extra_tokens
            for variant, limit in self.graph_limits:
                if max_seq_len <= limit:
                    return variant
        return DSV41_CANDIDATE_FILTERED


def create_dsv41_candidate_graph_variants(
    model_runner, capture_forward_mode, captured_req_width: int = 0
) -> Optional[Dsv41CandidateGraphVariants]:
    import torch

    from sglang.srt.model_executor.forward_mode import ForwardMode
    from sglang.srt.utils import is_gfx95_supported, is_hip

    text_config = model_runner.model_config.hf_text_config
    dspark_target_verify = (
        capture_forward_mode == ForwardMode.TARGET_VERIFY
        and model_runner.spec_algorithm.is_dspark()
        and not model_runner.is_draft_worker
        and captured_req_width > 0
    )
    if not (
        (capture_forward_mode == ForwardMode.DECODE or dspark_target_verify)
        and model_runner.device == "cuda"
        and (
            is_gfx95_supported()
            if is_hip()
            else torch.cuda.get_device_capability(model_runner.gpu_id)[0] >= 10
        )
        and getattr(text_config, "model_type", None) == "deepseek_v41"
        and getattr(text_config, "candidate_source_layer_id", -1) >= 0
    ):
        return None
    span = text_config.candidate_topk_blocks * text_config.candidate_block_size
    if span <= 0:
        return None
    ratios = set(text_config.compress_ratios) & {1, 2}
    topk = text_config.index_topk
    variants = []
    # Verify needs per-query causal top-k, so it always keeps candidate filtering.
    if topk > 0 and ratios and not dspark_target_verify:
        variants.append(("candidate_all", topk * min(ratios)))
        if ratios == {1, 2}:
            variants.append(("candidate_c2_all", topk * 2))
    variants.append((DSV41_CANDIDATE_UNFILTERED, span))
    graph_limits = []
    for variant, limit in variants:
        graph_limits.append((variant, min(limit, span)))
        if limit >= span:
            break
    logger.info(
        "Candidate indexer graph limits: %s; use full filtering above %s.",
        graph_limits,
        span,
    )
    return Dsv41CandidateGraphVariants(
        graph_limits=tuple(graph_limits),
        capture_labels=tuple(v for v, _ in graph_limits) + (DSV41_CANDIDATE_FILTERED,),
        # The verify backend adds this width to committed CPU lengths.
        verify_extra_tokens=captured_req_width if dspark_target_verify else 0,
    )


KPOOL_TOPK_ONE_BLOCK = "kpool_topk_one_block"
KPOOL_TOPK_SPLIT = "kpool_topk_split"

# Pooled length above which the split launch beats one block per row at 1 to 8
# rows (measured on MI355X; break-even sits between 48128 and 57344 depending
# on the row count). It must stay at or above split_floor(batch_size <= 8) of
# deepseek_v4/topk_v2.cuh, 40960: a shorter row runs in one block regardless.
KPOOL_SPLIT_TOPK_MIN_POOL_LEN = 57344
# Not measured for wider verify steps, where split_floor is higher too.
KPOOL_SPLIT_TOPK_MAX_ROWS = 8


class KpoolSplitTopkGraphVariants(msgspec.Struct, frozen=True):
    """One-request MTP verify graphs of a k-pool DSA indexer on ROCm, keyed by the
    request's length: the long-context graph launches the split top-k. Both
    graphs are correct at any length."""

    # Tokens; a request at least this long replays the split graph.
    min_split_seq_len: int
    # The length bound select() reads exists for one-request batches only.
    capture_batch_sizes: frozenset[int] = frozenset({1})

    @property
    def capture_labels(self) -> tuple[str, ...]:
        # The split graph comes second: its capture also allocates the split scratch.
        return (KPOOL_TOPK_ONE_BLOCK, KPOOL_TOPK_SPLIT)

    def select(self, forward_batch: ForwardBatch) -> str:
        # Host state every TP rank shares; a lower bound on the committed length.
        kv_len = forward_batch.attention_kv_len_lower_bound
        if kv_len is not None and kv_len >= self.min_split_seq_len:
            return KPOOL_TOPK_SPLIT
        return KPOOL_TOPK_ONE_BLOCK


def create_kpool_split_topk_graph_variants(
    *,
    index_kpool: int,
    max_seq_len: int,
    is_draft_runner: bool,
    capture_forward_mode,
    captured_req_width: int,
) -> Optional[KpoolSplitTopkGraphVariants]:
    from sglang.srt.environ import envs
    from sglang.srt.runtime_context import get_parallel
    from sglang.srt.speculative.ragged_verify import ragged_verify_compact_enabled
    from sglang.srt.utils import is_gfx95_supported

    if not (
        index_kpool > 1
        and capture_forward_mode.is_target_verify()
        and not is_draft_runner
        # The length threshold was measured only up to this many rows.
        and 0 < captured_req_width <= KPOOL_SPLIT_TOPK_MAX_ROWS
        and max_seq_len // index_kpool > KPOOL_SPLIT_TOPK_MIN_POOL_LEN
        and is_gfx95_supported()
        # The v1 k-pool kernel has no split.
        and envs.SGLANG_OPT_USE_TOPK_V2.get()
        # DP-attention ranks hold different requests and would pick differently.
        and not get_parallel().attn_dp_enabled
        # Compact ragged verify keys its graphs by token count, not batch size.
        and not ragged_verify_compact_enabled()
    ):
        return None
    min_split_seq_len = (KPOOL_SPLIT_TOPK_MIN_POOL_LEN + 1) * index_kpool
    logger.info(
        "K-pool indexer: capturing a split top-k verify graph at batch size 1 "
        "for requests of at least %d tokens.",
        min_split_seq_len,
    )
    return KpoolSplitTopkGraphVariants(min_split_seq_len=min_split_seq_len)
