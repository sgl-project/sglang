"""FlashInfer Prims-TS sparse MLA for the DSA backend (``prims_ts``).

The kernel reads the raw FP8 MLA cache rows that the ``trtllm`` DSA backend writes
(576 B/token: 512 NoPE + 64 RoPE E4M3, one per-tensor scale) with an E4M3 query
and FP8 QK/PV MMA, and returns BF16 output with a natural-log LSE. It shares the
``trtllm`` route's query preparation, KV store, top-k transforms and DCP slot
localization; only the attention kernel differs.
"""

from __future__ import annotations

import logging
import time
from typing import Optional

import torch

from sglang.srt.layers.attention.dsa.dsa_dcp import SPARSE_MLA_MAX_ROWS_PER_LAUNCH

logger = logging.getLogger(__name__)

# Each row count up to this gets its own kept plan, for graph shapes and eager
# batches alike; larger batches share power-of-two capacity plans.
_EXACT_PLAN_MAX_ROWS = 1024

# A padded single-bank call: planned with an empty second pool this wide, for
# exact plans of at least _PAD_MIN_ROWS rows at _PAD_MIN_HEADS heads or more.
_PAD_WIDTH = 128
_PAD_MIN_ROWS = 512
_PAD_MIN_HEADS = 64

# B200, B300/GB300 and Rubin; SM107 needs flashinfer-ai/flashinfer#8186.
_SUPPORTED_DEVICE_CAPABILITIES = ((10, 0), (10, 3), (10, 7))


def _plan_capacity(rows: int) -> Optional[int]:
    """None plans exactly ``rows`` fixed rows; otherwise the packed row capacity."""
    if rows <= _EXACT_PLAN_MAX_ROWS:
        return None
    return 1 << (rows - 1).bit_length()


def check_prims_ts_sparse_mla_support(
    *, device: torch.device, num_heads: int, kv_lora_rank: int, qk_rope_head_dim: int
) -> None:
    """Fail at startup, not at the first forward, when the installed FlashInfer
    cannot plan the D576 native-E4M3 sparse MLA this backend needs."""
    if (kv_lora_rank, qk_rope_head_dim) != (512, 64):
        raise ValueError(
            "--dsa-*-backend prims_ts supports D576 MLA "
            f"(kv_lora_rank 512, qk_rope_head_dim 64); got {kv_lora_rank}, "
            f"{qk_rope_head_dim}."
        )
    if torch.cuda.get_device_capability(device) not in _SUPPORTED_DEVICE_CAPABILITIES:
        raise ValueError("Prims-TS sparse MLA requires SM100, SM103 or SM107.")
    try:
        from flashinfer.attention.prims_ts import (
            get_prims_ts_sparse_mla_decode_workspace_size,
        )

        get_prims_ts_sparse_mla_decode_workspace_size(
            device,
            1,
            num_heads,
            max_topk=2048,
            q_dtype=torch.float8_e4m3fn,
            qk_rope_head_dim=qk_rope_head_dim,
            kv_cache_format="native",
            return_lse=True,
        )
    except (ImportError, TypeError, ValueError, NotImplementedError) as exc:
        raise RuntimeError(
            "--dsa-*-backend prims_ts needs FlashInfer Prims-TS with D576 native-FP8 "
            "sparse MLA (flashinfer-ai/flashinfer#7410 and #7984; #8186 on SM107): "
            f"{exc}"
        ) from exc


class PrimsTSSparseMLA:
    """Planned Prims-TS sparse MLA launches, keyed by row plan, heads and top-k width.

    Plans compile and allocate, so they are made on eager calls; the CUDA graph
    runner's eager warmups plan every captured row count before its capture.
    prepare() compiles the kernels those plans need before serving.
    """

    def __init__(self, device: torch.device):
        # Plans compare tensor devices with this one, so it carries the index.
        if device.index is None:
            device = torch.device(device.type, torch.cuda.current_device())
        self.device = device
        self._plans: dict[tuple[int, int, int, bool, int], object] = {}
        # packed plans' [0, rows] query offsets, keyed like _plans
        self._qo_indptr: dict[tuple[int, int, int, bool, int], torch.Tensor] = {}
        # Pad single-bank calls with an empty second pool (see _PAD_*).
        self.pad_single_bank = False
        # zero lengths and -1 slots of that pool, sliced to each call's rows
        self._empty_pool: Optional[tuple[torch.Tensor, torch.Tensor]] = None

    def _plan_args(self, *, rows: int, heads: int, width: int, extra_width: int):
        """The plan key and FlashInfer plan arguments of a ``rows``-row launch."""
        capacity = _plan_capacity(rows)
        packed = capacity is not None
        key = (capacity if packed else rows, heads, width, packed, extra_width)
        args = (self.device, 1 if packed else rows, heads)
        kwargs = dict(
            max_topk=width,
            max_extra_topk=extra_width,
            max_q_len=capacity if packed else 1,
            packed_query=packed,
            q_dtype=torch.float8_e4m3fn,
            qk_rope_head_dim=64,
            kv_cache_format="native",
            return_lse=True,
        )
        return key, args, kwargs

    def prepare(self, *, heads: int, max_rows: int, width: int) -> None:
        """Compile every kernel a launch of up to ``max_rows`` rows can plan."""
        from flashinfer.attention.prims_ts import BatchSparseMLADecodePagedTSWrapper

        start = time.perf_counter()
        last_rows = _plan_capacity(max_rows) or max_rows
        rows = 1
        while rows <= last_rows:
            _, args, kwargs = self._plan_args(
                rows=rows, heads=heads, width=width, extra_width=0
            )
            # FlashInfer caches the compiled kernel; the plan itself is dropped.
            BatchSparseMLADecodePagedTSWrapper().plan(*args, **kwargs)
            # Rows past the exact limit share one plan per power-of-two capacity.
            rows = rows + 1 if rows < _EXACT_PLAN_MAX_ROWS else 2 * rows
        logger.info(
            "Prims-TS sparse MLA: compiled the %d-head kernels for up to %d rows in %.1f s",
            heads,
            last_rows,
            time.perf_counter() - start,
        )

    def _wrapper(self, *, rows: int, heads: int, width: int, extra_width: int):
        from flashinfer.attention.prims_ts import BatchSparseMLADecodePagedTSWrapper

        key, args, kwargs = self._plan_args(
            rows=rows, heads=heads, width=width, extra_width=extra_width
        )
        wrapper = self._plans.get(key)
        if wrapper is not None:
            return wrapper, self._qo_indptr.get(key)
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                f"Prims-TS sparse MLA has no plan for {rows} rows x {heads} heads; "
                "graph capture must follow an eager run of the same shape."
            )
        wrapper = BatchSparseMLADecodePagedTSWrapper()
        wrapper.plan(*args, **kwargs)
        self._plans[key] = wrapper
        if kwargs["packed_query"]:
            self._qo_indptr[key] = torch.zeros(2, dtype=torch.int32, device=self.device)
        return wrapper, self._qo_indptr.get(key)

    def forward(
        self,
        *,
        q: torch.Tensor,
        kv_cache: torch.Tensor,
        indices: torch.Tensor,
        lengths: torch.Tensor,
        sm_scale: float,
        kv_scale: float,
        extra_kv_cache: Optional[torch.Tensor] = None,
        extra_indices: Optional[torch.Tensor] = None,
        extra_lengths: Optional[torch.Tensor] = None,
        out: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """q [rows, H, 576] E4M3; kv_cache raw rows viewable as [N, 576] E4M3;
        indices [rows, K] int32 cache rows (-1 holes); lengths [rows] int32 <= K.
        Returns BF16 [rows, H, 512] and natural-log LSE [rows, H] (-inf, zero
        output for a row with no keys).

        ``extra_*`` is a second pool read in the same softmax: its own raw rows,
        [rows, W] row ids and [rows] lengths <= W. When ``out`` is provided, the
        kernel writes directly into that contiguous BF16 ``[rows, H, 512]`` buffer.
        """
        rows, heads, _ = q.shape
        if out is None:
            out = torch.empty((rows, heads, 512), dtype=torch.bfloat16, device=q.device)
        elif (
            out.shape != (rows, heads, 512)
            or out.dtype != torch.bfloat16
            or out.device != q.device
            or not out.is_contiguous()
        ):
            raise ValueError(
                f"Prims-TS output buffer must be contiguous bfloat16 {(rows, heads, 512)} "
                f"on {q.device}; got {tuple(out.shape)} {out.dtype} on {out.device}"
            )
        lse = torch.empty((rows, heads), dtype=torch.float32, device=q.device)
        for start in range(0, rows, SPARSE_MLA_MAX_ROWS_PER_LAUNCH):
            end = min(start + SPARSE_MLA_MAX_ROWS_PER_LAUNCH, rows)
            self._launch(
                q=q[start:end],
                kv_cache=kv_cache,
                indices=indices[start:end],
                lengths=lengths[start:end],
                sm_scale=sm_scale,
                kv_scale=kv_scale,
                extra_kv_cache=extra_kv_cache,
                extra_indices=(
                    None if extra_indices is None else extra_indices[start:end]
                ),
                extra_lengths=(
                    None if extra_lengths is None else extra_lengths[start:end]
                ),
                out=out[start:end],
                lse=lse[start:end],
            )
        return out, lse

    def _launch(
        self,
        *,
        q: torch.Tensor,
        kv_cache: torch.Tensor,
        indices: torch.Tensor,
        lengths: torch.Tensor,
        sm_scale: float,
        kv_scale: float,
        extra_kv_cache: Optional[torch.Tensor],
        extra_indices: Optional[torch.Tensor],
        extra_lengths: Optional[torch.Tensor],
        out: torch.Tensor,
        lse: torch.Tensor,
    ) -> None:
        """One Prims-TS launch of at most ``SPARSE_MLA_MAX_ROWS_PER_LAUNCH`` rows into
        ``out`` / ``lse``."""
        rows, heads, head_dim = q.shape
        width = indices.shape[1]
        if (
            extra_indices is None
            and self.pad_single_bank
            and heads >= _PAD_MIN_HEADS
            and _PAD_MIN_ROWS <= rows <= _EXACT_PLAN_MAX_ROWS
        ):
            extra_kv_cache = kv_cache
            extra_lengths, extra_indices = self._empty_second_pool(rows)
        extra_width = 0 if extra_indices is None else extra_indices.shape[1]
        wrapper, qo_indptr = self._wrapper(
            rows=rows, heads=heads, width=width, extra_width=extra_width
        )
        kv_rows = kv_cache.view(torch.float8_e4m3fn).view(-1, head_dim)
        if extra_kv_cache is not None:
            extra_kv_cache = extra_kv_cache.view(torch.float8_e4m3fn).view(-1, head_dim)
        # The per-tensor KV descale multiplies both the QK logits and the
        # weighted V sum; the query is cast unscaled.
        kwargs = dict(
            softmax_scale=sm_scale * kv_scale,
            output_scale=kv_scale,
            validate=False,
            extra_kv_cache=extra_kv_cache,
            extra_indices=extra_indices,
            extra_lengths=extra_lengths,
        )
        if qo_indptr is not None:
            qo_indptr[1:].fill_(rows)
            wrapper.run(
                q,
                kv_rows,
                indices,
                lengths,
                qo_indptr=qo_indptr,
                out=out,
                lse=lse,
                **kwargs,
            )
        else:
            wrapper.run(
                q.view(rows, 1, heads, head_dim),
                kv_rows,
                indices,
                lengths,
                out=out.view(rows, 1, heads, 512),
                lse=lse.view(rows, 1, heads),
                **kwargs,
            )

    def _empty_second_pool(self, rows: int) -> tuple[torch.Tensor, torch.Tensor]:
        if self._empty_pool is None:
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    "Prims-TS has no empty second pool yet; graph capture must "
                    "follow an eager padded call."
                )
            self._empty_pool = (
                torch.zeros(
                    _EXACT_PLAN_MAX_ROWS, dtype=torch.int32, device=self.device
                ),
                torch.full(
                    (_EXACT_PLAN_MAX_ROWS, _PAD_WIDTH),
                    -1,
                    dtype=torch.int32,
                    device=self.device,
                ),
            )
        lengths, slots = self._empty_pool
        return lengths[:rows], slots[:rows]
