# SPDX-License-Identifier: Apache-2.0
"""Host side of the low-batch sparse decode attention.

``SGLANG_MINIMAX_M3_LOW_BATCH_SPARSE_ATTN=1`` runs the sparse decode attention
of 1-32 row steps of a MiniMax-M3.1 rank (16 query heads at TP4, 8 at
TP8) through :class:`LowBatchSparseAttention`; any other shape, cache layout or device
keeps the MSA-v1 indexer + top-k + Q8KV4 path. It writes o_proj's MXFP8 input,
so it needs ``SGLANG_MINIMAX_M3_LOW_BATCH_OPROJ=1`` as its consumer.
``SGLANG_MINIMAX_M3_LOW_BATCH_SPARSE_ATTN_COMPARE=1`` also runs the MSA-v1 path
on eager (non-captured) calls and logs the output error.
"""

from __future__ import annotations

import logging
import math
from functools import cache
from typing import Any, NamedTuple, Optional, Tuple

import torch

from sglang.srt.environ import envs
from sglang.srt.models.minimax_common.nvidia.low_batch_attn_out.layer import (
    dequant_mxfp8,
)

from .shapes import (
    ATTENTION_CTAS,
    CODE_BYTES,
    HEAD_DIM,
    HEADS,
    INDEX_CTAS_PER_SM,
    MAX_PAGES,
    MAX_QUERY_LEN,
    MAX_REQS,
    MAX_ROWS,
    PAGE,
    PARTIAL_BYTES,
    Q_SIZE,
    QUERY_HEADS,
    RECORD_BYTES,
    SCORE_STRIDE,
    SLOT_BYTES,
    work_entries,
)

logger = logging.getLogger(__name__)

_compare_calls = 0
_announced = False


def _current_cu_stream():
    import cuda.bindings.driver as cuda

    return cuda.CUstream(torch.cuda.current_stream().cuda_stream)


def enabled() -> bool:
    return envs.SGLANG_MINIMAX_M3_LOW_BATCH_SPARSE_ATTN.get()


def cluster_enabled() -> bool:
    return envs.SGLANG_MINIMAX_M3_LOW_BATCH_SPARSE_ATTN_CLUSTER.get()


def compare_enabled() -> bool:
    return envs.SGLANG_MINIMAX_M3_LOW_BATCH_SPARSE_ATTN_COMPARE.get()


def unsupported_reason(
    *, num_q_heads: int, num_kv_heads: int, num_index_heads: int, device: torch.device
) -> Optional[str]:
    """Why a rank of this shape cannot take the kernels; None when it can."""
    if device.type != "cuda":
        return "not a CUDA device"
    if torch.cuda.get_device_capability(device)[0] != 10:
        return "not an SM100 GPU"
    if num_q_heads not in QUERY_HEADS or (num_kv_heads, num_index_heads) != (1, 1):
        return (
            f"{num_q_heads} query heads on {num_kv_heads} KV heads with "
            f"{num_index_heads} index heads (TP4 and TP8 only)"
        )
    return None


def accepts(num_reqs: int, query_len: int, max_pages: int) -> bool:
    """Whether a step of ``num_reqs`` requests of ``query_len`` queries over
    page tables ``max_pages`` wide fits the kernels."""
    return (
        0 < query_len <= MAX_QUERY_LEN
        and 0 < num_reqs <= MAX_REQS
        and num_reqs * query_len <= MAX_ROWS
        and 0 < max_pages <= MAX_PAGES
    )


class Step(NamedTuple):
    """One decode step's page list and row records, shared by every layer."""

    num_reqs: int
    query_len: int
    work: torch.Tensor
    records: torch.Tensor

    @property
    def rows(self) -> int:
        return self.num_reqs * self.query_len


class _Kernels(NamedTuple):
    index_ctas: int
    page_list: Any
    index_scores: Any
    attention: Any
    cluster: bool  # the attention's CTAs of a row form a cluster


@cache
def _step_kernels(device_index: int) -> Tuple[int, Any, Any]:
    """The kernels every head count shares: the step's page list and the
    index scores."""
    import cutlass.cute as cute
    from cutlass import Int32, Int64
    from cutlass.cute.runtime import make_fake_stream

    from .index_cute import IndexScores, PageList

    sms = torch.cuda.get_device_properties(device_index).multi_processor_count
    index_ctas = INDEX_CTAS_PER_SM * sms
    address = Int64(0)
    with torch.cuda.device(device_index):
        page_list = cute.compile(
            PageList(),
            address,
            Int32(0),
            *(address,) * 3,
            Int32(1),
            Int32(1),
            make_fake_stream(),
        )
        index_scores = cute.compile(
            IndexScores(index_ctas),
            *(address,) * 5,
            Int32(1),
            make_fake_stream(),
        )
    return index_ctas, page_list, index_scores


@cache
def _kernels(device_index: int, heads: int = HEADS, cluster: bool = False) -> _Kernels:
    """The compiled kernels of a rank with ``heads`` query heads; with
    ``cluster`` the attention's CTAs of a row form a thread block cluster.
    A cluster kernel that does not compile falls back to the per-CTA one."""
    import cutlass.cute as cute
    from cutlass import Float32, Int32, Int64
    from cutlass.cute.runtime import make_fake_stream

    from .attend_cute import SparseAttention

    if cluster:
        from .cluster_cute import CLUSTER, ClusterSparseAttention

        assert CLUSTER == ATTENTION_CTAS
        kernel = ClusterSparseAttention(heads)
    else:
        kernel = SparseAttention(ATTENTION_CTAS, heads)
    address = Int64(0)
    try:
        with torch.cuda.device(device_index):
            attention = cute.compile(
                kernel,
                *(address,) * 11,
                Float32(0.0),
                *(address, Int32(0)) * 2,
                Int32(1),
                make_fake_stream(),
            )
    except Exception:
        if not cluster:
            raise
        logger.exception(
            "MiniMax-M3 low-batch sparse attention: the cluster kernel did not "
            "compile; using the per-CTA kernel."
        )
        return _kernels(device_index, heads, False)
    return _Kernels(*_step_kernels(device_index), attention, cluster)


class _Scratch(NamedTuple):
    """Buffers every layer of a device reuses in turn."""

    # (FP32 index score, int32 physical page) [rows, pages].
    scores: torch.Tensor
    # o_proj's MXFP8 input and its UE8M0 scales (128x4 layout).
    act: torch.Tensor
    act_scale: torch.Tensor
    # The attention CTAs' partials of a row, and per row the CTAs done.
    partial: torch.Tensor
    counters: torch.Tensor


@cache
def _scratch(device: torch.device) -> _Scratch:
    def zeros(*shape, dtype=torch.uint8):
        return torch.zeros(*shape, dtype=dtype, device=device)

    return _Scratch(
        scores=zeros(MAX_ROWS, SCORE_STRIDE, 2, dtype=torch.int32),
        act=zeros(MAX_ROWS, Q_SIZE),
        act_scale=zeros(128 * Q_SIZE // 32),
        partial=zeros(PARTIAL_BYTES),
        counters=zeros(MAX_ROWS, dtype=torch.int32),
    )


def _slot_layout_ok(codes: torch.Tensor, scales: torch.Tensor, heads: int) -> bool:
    """Whether ``codes`` [pages, (1,) 128, 64] and ``scales`` [pages, (1,) 128,
    8] are the two halves of one linear NVFP4 page slot, page rows a multiple
    of 16 bytes apart."""
    tail = ((heads,) if heads else ()) + (PAGE,)
    return (
        codes.dtype == torch.uint8
        and scales.element_size() == 1
        and tuple(codes.shape[1:]) == (*tail, HEAD_DIM // 2)
        and tuple(scales.shape[1:]) == (*tail, HEAD_DIM // 16)
        and codes.shape[0] > 0
        and codes[0].is_contiguous()
        and scales[0].is_contiguous()
        and scales.data_ptr() - codes.data_ptr() == CODE_BYTES
        and codes.stride(0) == scales.stride(0)
        and codes.stride(0) % 16 == 0
        and codes.data_ptr() % 16 == 0
    )


class LowBatchSparseAttention:
    """The low-batch sparse attention of one device (module docstring)."""

    def __init__(
        self,
        device: torch.device,
        sm_scale: float,
        global_scale: torch.Tensor,
        heads: int = HEADS,
        cluster: bool = False,
    ) -> None:
        """Compiles the kernels and allocates the scratch; call outside CUDA
        graph capture. ``global_scale`` is the main pool's FP32 outer scale
        (one element, read in place for both K and V). ``heads`` is the
        rank's query heads: 16, or 8 (TP8), which is also o_proj's input
        width in units of 128. ``cluster`` selects ``cluster_cute``'s
        attention kernel (same output)."""
        assert global_scale.dtype == torch.float32 and global_scale.numel() == 1
        assert heads in QUERY_HEADS
        self.device = device
        self.heads = heads
        self.q_size = heads * HEAD_DIM
        self.logit_scale = float(sm_scale) * math.log2(math.e)
        self.global_scale = global_scale
        self.kernels = _kernels(device.index, heads, cluster)
        self.scratch = _scratch(device)

    def new_step(self, num_reqs: int, query_len: int) -> Step:
        """Address-stable step buffers for one graph bucket."""
        work = torch.zeros(
            work_entries(self.kernels.index_ctas),
            2,
            dtype=torch.int32,
            device=self.device,
        )
        records = torch.zeros(
            MAX_ROWS, RECORD_BYTES, dtype=torch.uint8, device=self.device
        )
        return Step(num_reqs, query_len, work, records)

    def prepare(
        self, step: Step, page_table: torch.Tensor, seq_lens: torch.Tensor
    ) -> None:
        """Lists the step's pages and writes its row records on the current
        stream. ``page_table`` int32 [requests, pages] and ``seq_lens`` int32
        [requests] (each including its queries) are read in place."""
        from cutlass import Int32, Int64

        assert page_table.dtype == torch.int32 and seq_lens.dtype == torch.int32
        assert page_table.shape[0] == seq_lens.shape[0] == step.num_reqs
        assert page_table.stride(1) == 1 and seq_lens.is_contiguous()
        assert accepts(step.num_reqs, step.query_len, page_table.shape[1])
        self.kernels.page_list(
            Int64(page_table.data_ptr()),
            Int32(page_table.stride(0)),
            Int64(seq_lens.data_ptr()),
            Int64(step.work.data_ptr()),
            Int64(step.records.data_ptr()),
            Int32(step.num_reqs),
            Int32(step.query_len),
            _current_cu_stream(),
        )

    def run(
        self,
        step: Step,
        q: torch.Tensor,
        index_q: torch.Tensor,
        kv: Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
        index: Tuple[torch.Tensor, torch.Tensor],
        o_proj_weights: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Optional[Tuple[torch.Tensor, torch.Tensor]]:
        """o_proj's MXFP8 input ``(E4M3 [rows, heads x 128], 128x4 UE8M0 scales)`` of
        the E4M3 queries ``q`` [rows, heads, 128] and index queries ``index_q``
        [rows, 1, 128] (request-major), on the current stream.

        ``kv`` is the layer's NVFP4 ``(K codes, K scales, V codes, V scales)``
        and ``index`` its ``(index K codes, scales)``. Returns None, launching
        nothing, when they are not page rows of linear slots. Both outputs are
        device scratch the next layer overwrites. ``o_proj_weights`` (weight,
        swizzled scale) are prefetched into L2 past eight rows.
        """
        from cutlass import Float32, Int32, Int64

        rows = step.rows
        k_codes, k_scales, v_codes, v_scales = kv
        index_codes, index_scales = index
        if not (
            _slot_layout_ok(k_codes, k_scales, 1)
            and _slot_layout_ok(v_codes, v_scales, 1)
            and _slot_layout_ok(index_codes, index_scales, 0)
            and v_codes.data_ptr() - k_codes.data_ptr() == SLOT_BYTES
            and v_codes.stride(0) == k_codes.stride(0)
        ):
            return None
        assert q.dtype == torch.float8_e4m3fn and q.is_contiguous()
        assert q.numel() == rows * self.q_size and q.data_ptr() % 16 == 0
        assert index_q.dtype == torch.float8_e4m3fn and index_q.is_contiguous()
        assert index_q.numel() == rows * HEAD_DIM and index_q.data_ptr() % 16 == 0
        weight_args = (Int64(0), Int32(0), Int64(0), Int32(0))
        if o_proj_weights is not None:
            weight, weight_scale = o_proj_weights
            if all(
                t.data_ptr() % 16 == 0 and t.nbytes % 16 == 0 for t in o_proj_weights
            ):
                weight_args = (
                    Int64(weight.data_ptr()),
                    Int32(weight.nbytes),
                    Int64(weight_scale.data_ptr()),
                    Int32(weight_scale.nbytes),
                )
        scratch = self.scratch
        stream = _current_cu_stream()
        self.kernels.index_scores(
            Int64(index_q.data_ptr()),
            Int64(index_codes.data_ptr()),
            Int64(index_codes.stride(0)),
            Int64(step.work.data_ptr()),
            Int64(scratch.scores.data_ptr()),
            Int32(step.query_len),
            stream,
        )
        self.kernels.attention(
            Int64(q.data_ptr()),
            Int64(k_codes.data_ptr()),
            Int64(k_codes.stride(0)),
            Int64(step.records.data_ptr()),
            Int64(scratch.scores.data_ptr()),
            Int64(self.global_scale.data_ptr()),
            Int64(self.global_scale.data_ptr()),
            Int64(scratch.act.data_ptr()),
            Int64(scratch.act_scale.data_ptr()),
            Int64(scratch.partial.data_ptr()),
            Int64(scratch.counters.data_ptr()),
            Float32(self.logit_scale),
            *weight_args,
            Int32(rows),
            stream,
        )
        global _announced
        if not _announced:
            _announced = True
            logger.info(
                "MiniMax-M3 low-batch sparse decode attention runs on the CuTe "
                "DSL kernels (first: %d rows, %d query heads, %s)",
                rows,
                self.heads,
                "one cluster a row" if self.kernels.cluster else "separate CTAs",
            )
        # The scratch is sized for 16 heads; 8 heads use its first bytes.
        act = scratch.act.view(-1)[: rows * self.q_size].view(rows, self.q_size)
        act_scale = scratch.act_scale[: 128 * self.q_size // 32]
        return act.view(torch.float8_e4m3fn), act_scale


def log_compare(layer_id: int, out, ref) -> None:
    """Log the low-batch attention against the MSA-v1 path (eager calls
    only); both are o_proj's MXFP8 input or the BF16 attention output."""
    global _compare_calls
    _compare_calls += 1
    if _compare_calls > 400 and _compare_calls % 100:
        return

    def value(x):
        if isinstance(x, tuple):
            return dequant_mxfp8(x[0].reshape(x[0].shape[0], -1), x[1])
        return x.float().reshape(x.shape[0], -1)

    a, b = value(out), value(ref)
    # A row with no live page is all zeros on both sides.
    cos = torch.nn.functional.cosine_similarity(a, b, dim=1).nan_to_num(1.0)
    logger.info(
        "m3_lowbatch_sparse_attn compare layer=%s rows=%d min_row_cos=%.6f "
        "max_abs=%.4g ref_max=%.4g",
        layer_id,
        a.shape[0],
        cos.min().item(),
        (a - b).abs().max().item(),
        b.abs().max().item(),
    )
