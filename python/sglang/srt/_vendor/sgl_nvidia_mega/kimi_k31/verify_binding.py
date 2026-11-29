# SPDX-License-Identifier: Apache-2.0
"""K31 verify ABI: immutable tensor/numeric records, no host execution objects."""

from __future__ import annotations

import os
from dataclasses import dataclass

import torch

from .verify_contract import served_request_batches

# Read by SGLang's sparse verify binding (optional read, False when absent): pack each MLA layer's indexer wk
# [128, 7168] and weights_proj [32, 7168] after [qkv-a | gate] in the verify projection's one allocation (padded to
# FOLDED_ROW_ALIGN rows), so one GEMM produces the index key and the head gate (dsa/verify.py's folded index front).
# SGLANG_NVIDIA_MEGAKERNEL_INDEX_FRONT=0 keeps the unfolded [qkv-a | gate] packing and the separate index chain
# (development A/B switch).
FOLD_INDEX_PROJECTION = os.environ.get("SGLANG_NVIDIA_MEGAKERNEL_INDEX_FRONT", "1") != "0"
# "2": the DCP q-mailbox step runs the index front, scoring and top-k exchange on main right behind the projection (PDL)
# and the MLA query on the index stream; otherwise the front runs on the index stream beside the MLA query.
FRONT_ON_MAIN = os.environ.get("SGLANG_NVIDIA_MEGAKERNEL_INDEX_FRONT", "1") == "2"
# SmallIndexFront widths (17-32 rows) also run front on main (SGLANG_NVIDIA_MEGAKERNEL_INDEX_FRONT_SMALL_MAIN, default
# "1"; "0" keeps the index stream). Beside the main-stream MLA query (96 CTAs, 119 KB of shared memory, 206 registers)
# the front's 64 CTAs (~210 KB each) do not all fit the SMs, so its last clusters start only as query CTAs exit and the
# front takes two waves; on main it launches first (PDL behind the projection, staging wq_b while the projection
# drains) and the query, which has slack until the core, takes the SMs left. Same kernels and inputs, stream order only
# (bitwise). GB300 TP8/DCP8 K5, ~100k context, in-engine nsys per MLA layer at 24 rows: front 18.6 -> 13.6 us,
# projection end -> top-k push end 31.4 -> 29.1 us (R9-MK-ROW-FRONTS C2, ARIA 6f0cb8cd). FusedIndexFront widths
# (<= 16 rows) keep the index stream.
FRONT_ON_MAIN_SMALL = (
    FOLD_INDEX_PROJECTION and os.environ.get("SGLANG_NVIDIA_MEGAKERNEL_INDEX_FRONT_SMALL_MAIN", "1") == "1"
)
# With the front on main at SmallIndexFront widths, the MLA query forks after the index score
# (SGLANG_NVIDIA_MEGAKERNEL_INDEX_FRONT_SMALL_QUERY_LATE, default "1"; "0" forks it behind the projection as C2 did). Beside
# the 96-CTA query the score (152 CTAs, after the front) ran ~9.6 us past the front's end at 24 rows instead of ~4.4;
# the query has ~20 us of slack before the core and runs beside the top-k push / exchange. Stream order only (bitwise).
QUERY_AFTER_SCORE_SMALL = os.environ.get("SGLANG_NVIDIA_MEGAKERNEL_INDEX_FRONT_SMALL_QUERY_LATE", "1") == "1"
FOLDED_ROW_ALIGN = 64  # the projection's M tile: no partial weight tile
# Verify widths (rows) up to which the folded projection and the index front run; wider widths project the
# [qkv-a | gate] rows only and run the separate index chain. With FusedIndexFront alone, 16: in serving (GB300 TP8/DCP8,
# ~100k context, golden AL, within-job A/B vs v11mk) the front gains 0.06-0.13 ms per step at 5-16 rows, is neutral at
# 20-32 and costs 0.14-0.22 ms at 40-64 rows (there it runs 18 us beside the MLA query, against 10 us alone). 32 (v13mk):
# 17-32 rows run SmallIndexFront (below), whose chain to the tcgen05 score ends 3-6 us per MLA layer before
# FusedIndexFront's at 20-32 rows (single-GPU stamps, eca5566c). "16" restores the FusedIndexFront-only range (A/B knob).
FRONT_MAX_ROWS = int(os.environ.get("SGLANG_NVIDIA_MEGAKERNEL_INDEX_FRONT_ROWS", "32"))
# Which front kernel a folded width runs: FusedIndexFront (256 CTAs) or SmallIndexFront (sm103/dsa/index_front_s: 64
# CTAs, wq_b streamed through a cp.async ring, leaving the other SMs to the MLA query and the score; 1-32 rows).
# SGLANG_NVIDIA_MEGAKERNEL_INDEX_FRONT_SMALL: "2" (default) SmallIndexFront above FUSED_FRONT_MAX_ROWS rows only, so
# every width FusedIndexFront served before keeps it; "1" SmallIndexFront at every folded width <= 32 (at 5 rows beside
# the real MailboxMlaQuery it was not faster with the mma.sync score, 13.6 vs 13.0 us); "0" FusedIndexFront everywhere.
FRONT_SMALL_MODE = os.environ.get("SGLANG_NVIDIA_MEGAKERNEL_INDEX_FRONT_SMALL", "2")
FRONT_SMALL = FRONT_SMALL_MODE == "1"
FUSED_FRONT_MAX_ROWS = 16


def small_front(rows: int, max_rows: int = 32) -> bool:
    """Whether the folded index front of a ``rows``-row verify width runs as SmallIndexFront (``max_rows``: its cap)."""
    if FRONT_SMALL_MODE == "1":
        return rows <= max_rows
    if FRONT_SMALL_MODE == "2":
        return FUSED_FRONT_MAX_ROWS < rows <= max_rows
    return False
# The sparse verify's index score as the MK IndexerScore (sm103/dsa/index_score: one PDL kernel launched behind the
# index query on its stream, staging the settled index-K pages before its wait) instead of DeepGEMM's
# fp8_paged_mqa_logits, for verify widths up to INDEX_SCORE_ROWS with <= 8 rows per request. Off by default: on GB300
# it matches DeepGEMM's logits (rel <= 3e-7, top-2048 sets identical) but runs slower at every width (5 rows: 6.9 vs
# 5.3 us alone, +9.7 vs +5.8 us behind the front; legacy mma.sync vs DeepGEMM's tcgen05, and the front's CTAs hold
# the SMs its pre-wait staging needs). SGLANG_NVIDIA_MEGAKERNEL_INDEX_SCORE=1 selects it (development A/B switch).
INDEX_SCORE = os.environ.get("SGLANG_NVIDIA_MEGAKERNEL_INDEX_SCORE", "2") == "1"
# "2" (default): the tcgen05 IndexerScore (sm103/dsa/index_score_tc: DeepGEMM's FP8 paged MQA logits bit for bit, one Q
# block per request, PDL with the settled index-K pages staged before its wait) for verify widths up to INDEX_SCORE_ROWS
# with 1-8 rows per request, built for every served block (dsa/verify.VERIFY_SCORE_WIDTHS). On by default: bitwise
# DeepGEMM's logits, and alone 3.4 vs 5.3 us at 5 rows, 4.9 vs 7.0 us at 20 rows on GB300. "0" keeps DeepGEMM's
# fp8_paged_mqa_logits (A/B switch).
INDEX_SCORE_TC = os.environ.get("SGLANG_NVIDIA_MEGAKERNEL_INDEX_SCORE", "2") == "2"
INDEX_SCORE_ROWS = int(os.environ.get("SGLANG_NVIDIA_MEGAKERNEL_INDEX_SCORE_ROWS", "64"))


def folded_index_layout(mla_rows: int) -> tuple[int, int, int]:
    """(key row, gate row, packed rows) of the folded [qkv-a | gate | wk | weights_proj | pad] projection after
    ``mla_rows`` rows of [qkv-a | gate]: (3648, 3776, 3840) at TP8, (2880, 3008, 3072) at TP16."""
    key, gate = mla_rows, mla_rows + 128
    rows = gate + 32
    return key, gate, rows + (-rows % FOLDED_ROW_ALIGN)


@dataclass(frozen=True)
class KdaVerifyWeights:
    conv_weight: torch.Tensor
    conv_bias: torch.Tensor
    f_b: torch.Tensor
    a_log: torch.Tensor
    dt_bias: torch.Tensor
    norm_weight: torch.Tensor
    has_bias: int
    lower_bound: float
    scale: float
    norm_eps: float


@dataclass(frozen=True)
class KdaVerifyPools:
    temporal: torch.Tensor
    conv: torch.Tensor
    rawv: torch.Tensor
    rawk: torch.Tensor
    log_g: torch.Tensor
    beta: torch.Tensor
    conv_windows: torch.Tensor


@dataclass(frozen=True)
class KdaVerifyStep:
    state_slots: torch.Tensor
    scratch_rows: torch.Tensor
    valid_requests: torch.Tensor
    batch_requests: int
    query_width: int
    row_count: int
    abi_version: int = 1

    def validate(self):
        b, q, r = self.batch_requests, self.query_width, self.row_count
        if self.abi_version != 1 or b < 1 or q < 1 or r != b * q:
            raise ValueError("KDA verify request/query axes disagree")
        for tensor in (self.state_slots, self.scratch_rows, self.valid_requests):
            if tensor.shape != (b,) or tensor.dtype != torch.int32:
                raise ValueError("KDA verify metadata must be int32[Breq]")


@dataclass(frozen=True)
class VerifyLayerPools:
    layer_id: int
    # Empty tuple on MLA; single per-layer record on KDA.
    kda: tuple[KdaVerifyPools, ...]
    # Empty tuple on KDA; (raw FP8 MLA cache, uint8 index-K cache) on MLA.
    mla: tuple[torch.Tensor, ...]


@dataclass(frozen=True)
class VerifyPoolView:
    layers: tuple[VerifyLayerPools, ...]
    page_size: int
    context_capacity: int
    abi_version: int = 1


@dataclass(frozen=True)
class VerifyStepView:
    block_table: torch.Tensor
    sequence_lengths: torch.Tensor
    write_slots: torch.Tensor
    kda: KdaVerifyStep
    aux_hidden: torch.Tensor
    batch_requests: int
    query_width: int
    row_count: int
    abi_version: int = 1

    def validate(self, *, auxiliary_width: int | None = None) -> None:
        b, q, r = self.batch_requests, self.query_width, self.row_count
        if self.abi_version != 1 or b < 1 or q < 1 or r != b * q:
            raise ValueError("K31 verify ABI or request/query/row axes disagree")
        self.kda.validate()
        if (self.kda.batch_requests, self.kda.query_width, self.kda.row_count) != (
            b,
            q,
            r,
        ):
            raise ValueError("K31 and KDA verify axes must match")
        if (
            self.block_table.dtype != torch.int32
            or self.sequence_lengths.dtype != torch.int32
        ):
            raise ValueError("verify page table and sequence lengths must be int32")
        if self.write_slots.dtype != torch.int64:
            raise ValueError("verify cache write slots must be int64[R]")
        if self.sequence_lengths.shape != (b,) or self.block_table.shape[0] != b:
            raise ValueError("K31 verify MLA metadata must have request rows")
        if (
            self.write_slots.shape != (r,)
            or self.aux_hidden.ndim != 2
            or self.aux_hidden.shape[0] != r
        ):
            raise ValueError("K31 verify cache writes/aux must have token rows")
        if auxiliary_width is not None and self.aux_hidden.shape[1] != auxiliary_width:
            raise ValueError(
                "K31 verify aux width must match the configured capture layers"
            )
        if self.aux_hidden.dtype != torch.bfloat16 or self.aux_hidden.stride(1) != 1:
            raise ValueError("K31 verify aux must have contiguous BF16 feature rows")


@dataclass(frozen=True)
class VerifyLayerWeights:
    layer_id: int
    attention_kind: int  # 0 MLA, 1 KDA
    is_moe: int
    attention: tuple[torch.Tensor, ...]
    attention_scalars: tuple[float, ...]
    residual: tuple[torch.Tensor, ...]
    residual_eps: tuple[float, ...]
    feed_forward: tuple[torch.Tensor, ...]
    feed_forward_scalars: tuple[float, ...]
    previous_blocks: int
    writes_block: int


@dataclass(frozen=True)
class VerifyWeights:
    layers: tuple[VerifyLayerWeights, ...]
    embedding: torch.Tensor
    final_weights: tuple[torch.Tensor, ...]
    final_eps: tuple[float, ...]
    full_attention_ids: tuple[int, ...]
    linear_attention_ids: tuple[int, ...]
    attn_res_block_size: int
    rms_eps: float
    situ_beta: float
    situ_linear_beta: float
    moe_renormalize: int
    context_length: int
    abi_version: int = 1
    query_width: int = 8
    # None: the buckets K31 verify serves at query_width, so the host never names them.
    request_batches: tuple[int, ...] | None = None

    def __post_init__(self):
        if self.request_batches is None:
            object.__setattr__(
                self, "request_batches", served_request_batches(self.query_width)
            )
