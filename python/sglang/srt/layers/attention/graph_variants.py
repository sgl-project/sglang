from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, ClassVar, Optional, Protocol

import msgspec

from sglang.srt.model_executor.cuda_graph_config import Backend

if TYPE_CHECKING:
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch
    from sglang.srt.model_executor.forward_mode import ForwardMode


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
        # Only read the host mirror: a device max would stall the host every step.
        seq_lens_cpu = forward_batch.seq_lens_cpu
        if (
            seq_lens_cpu is not None
            and seq_lens_cpu.device.type == "cpu"
            and seq_lens_cpu.numel() > 0
        ):
            batch_max_kv_len = int(seq_lens_cpu.max().item())
            return DSA_DENSE if batch_max_kv_len <= self.index_topk else DSA_SPARSE
        # No host length mirror: stay on the correct-for-all sparse graph without syncing.
        return DSA_SPARSE


def k3_mla_verify_max_kv_len(
    forward_batch: ForwardBatch, num_draft_tokens: int
) -> Optional[int]:
    """Longest verify KV length from the host mirror, or None without one (a
    device max would sync every step)."""
    seq_lens_cpu = forward_batch.seq_lens_cpu
    if (
        seq_lens_cpu is None
        or seq_lens_cpu.device.type != "cpu"
        or seq_lens_cpu.numel() == 0
    ):
        return None
    return int(seq_lens_cpu.max()) + num_draft_tokens


K3_MLA_VERIFY_GLUON = "gluon"
K3_MLA_VERIFY_HK = "hk"

# batch * max_kv_len from which AITER's HipKittens verify kernel beats
# mla_gluon, keyed by the largest batch size each threshold covers (the default
# covers larger batches). CUDA graphs on MI355X, QLEN 8, 12 heads, FP8 KV.
_K3_MLA_VERIFY_HK_THRESHOLDS = {
    1: 17000,
    2: 22000,
    3: 16000,
    4: 25000,
    5: 20000,
    6: 19500,
    7: 23000,
    8: 26000,
    10: 24000,
    12: 21500,
    16: 30000,
    24: 30000,
    32: 45000,
    48: 36000,
    64: 49000,
}
_K3_MLA_VERIFY_HK_DEFAULT_THRESHOLD = 49000


def k3_mla_verify_hk_threshold(batch_size: int) -> int:
    for bs in sorted(_K3_MLA_VERIFY_HK_THRESHOLDS):
        if batch_size <= bs:
            return _K3_MLA_VERIFY_HK_THRESHOLDS[bs]
    return _K3_MLA_VERIFY_HK_DEFAULT_THRESHOLD


def select_k3_mla_verify_kernel(
    forward_batch: ForwardBatch, num_draft_tokens: int
) -> str:
    """Host pick of the K3 verify kernel. HipKittens serves any length, so it is
    the pick when the host lengths are missing."""
    max_kv_len = k3_mla_verify_max_kv_len(forward_batch, num_draft_tokens)
    if max_kv_len is None:
        return K3_MLA_VERIFY_HK
    bs = forward_batch.batch_size
    if bs > 0 and bs * max_kv_len >= k3_mla_verify_hk_threshold(bs):
        return K3_MLA_VERIFY_HK
    return K3_MLA_VERIFY_GLUON


@dataclass(frozen=True)
class K3MlaVerifyGraphVariants:
    """One target-verify graph per AITER MLA verify kernel (Gluon, HipKittens)."""

    num_draft_tokens: int
    capture_labels: ClassVar[tuple[str, ...]] = (K3_MLA_VERIFY_GLUON, K3_MLA_VERIFY_HK)

    def select(self, forward_batch: ForwardBatch) -> str:
        return select_k3_mla_verify_kernel(forward_batch, self.num_draft_tokens)


def create_k3_mla_verify_graph_variants(
    attn_backend, capture_forward_mode
) -> Optional[K3MlaVerifyGraphVariants]:
    if not capture_forward_mode.is_target_verify():
        return None
    backend = getattr(attn_backend, "full_attn_backend", attn_backend)
    if not getattr(backend, "use_k3_mla_verify", False):
        return None
    return K3MlaVerifyGraphVariants(backend.num_draft_tokens)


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


def create_attention_graph_variants(
    hf_config,
    *,
    capture_forward_mode: ForwardMode,
    decode_graph_backend: str = Backend.FULL,
) -> Optional[AttentionGraphVariants]:
    from sglang.srt.configs.model_config import (
        get_dsa_index_kpool,
        get_dsa_index_topk,
        is_deepseek_dsa,
    )
    from sglang.srt.utils import is_hip

    if is_hip() and is_deepseek_dsa(hf_config):
        from sglang.srt.layers.dcp.layout import dsa_shards_index_k

        # Skip dual capture whenever dense-skip is inactive; both graphs would match.
        if (
            not capture_forward_mode.is_decode_or_idle()
            or decode_graph_backend == Backend.BREAKABLE
            or dsa_shards_index_k()
            or get_dsa_index_kpool(hf_config) > 1
        ):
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
