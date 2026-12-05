"""Selection and scratch of the SM90 MiniMax-M3.1 sparse-attention kernels.

The kernels serve one configuration, MiniMax-M3.1 at attention TP8 or TP4 (8 or 16 query
heads on one KV head per rank) on H200 with float8_e4m3fn
KV and index-K caches (what ``--kv-cache-dtype auto`` gives the FP8 checkpoint on
Hopper): ``union_tile_fp8_sm90`` (prefill) and ``grouped_verify_fp8_sm90`` (DSpark
verify). ``resolve_sm90_sparse_attn`` admits a backend only when every property of
that configuration holds; anything else, bf16 caches included, keeps the generic
Triton path unchanged. KV scales other than 1 fall back per call (the kernels read
stored values as is).
"""

from __future__ import annotations

from typing import Optional, Tuple

import msgspec
import torch

from sglang.kernels.ops.attention.minimax_sparse.decode.grouped_verify_fp8_sm90 import (
    grouped_verify_fp8_buffer_numels,
    grouped_verify_fp8_score_cols,
)
from sglang.kernels.ops.attention.minimax_sparse.prefill.union_tile_fp8_sm90 import (
    MAX_CONTEXT_TOKENS as FP8_MAX_CONTEXT_TOKENS,
)
from sglang.kernels.ops.attention.minimax_sparse.prefill.union_tile_fp8_sm90 import (
    SCRATCH_DTYPES as FP8_PREFILL_SCRATCH_DTYPES,
)
from sglang.kernels.ops.attention.minimax_sparse.prefill.union_tile_fp8_sm90 import (
    UnionTileFp8Plan,
    UnionTileFp8Scratch,
    union_tile_fp8_capacity,
    union_tile_fp8_plan,
    union_tile_fp8_precompile,
)

NUM_DRAFT = 8
NUM_Q_HEADS = 8  # attention TP8; attention TP4 serves 16 as two groups


class Sm90SparseAttnGate(msgspec.Struct, frozen=True):
    prefill: bool
    verify: bool
    # Name of the first failed condition, "" when the path is enabled.
    prefill_reason: str
    verify_reason: str


def _first_failure(conditions: list[tuple[str, bool]]) -> str:
    return next((name for name, ok in conditions if not ok), "")


def resolve_sm90_sparse_attn(
    *,
    enable_prefill: bool,
    enable_verify: bool,
    is_hip: bool,
    device_capability: Tuple[Optional[int], Optional[int]],
    model_dtype: torch.dtype,
    kv_dtype: torch.dtype,
    index_k_dtype: Optional[torch.dtype],
    fp8_attn_gemm: bool,
    num_q_heads: int,
    num_kv_heads: int,
    num_idx_heads: int,
    head_dim: int,
    idx_head_dim: int,
    block_size_q: int,
    block_size_k: int,
    page_size: int,
    topk_blocks: int,
    init_blocks: int,
    local_blocks: int,
    score_type: str,
    all_sparse_layers_disable_value: bool,
    hisparse: bool,
    use_msa: bool,
    msa_decode: bool,
    dense_sparse_decode: bool,
    indexer_cp: bool,
    linear_verify: bool,
    num_draft_tokens: Optional[int],
    two_batch_overlap: bool,
) -> Sm90SparseAttnGate:
    common = [
        # gfx90a also reports capability (9, 0)
        ("cuda_sm90", not is_hip and tuple(device_capability) == (9, 0)),
        ("bf16_model", model_dtype == torch.bfloat16 and not fp8_attn_gemm),
        ("kv_cache_fp8_e4m3", kv_dtype == torch.float8_e4m3fn),
        ("index_k_cache_fp8_e4m3", index_k_dtype == torch.float8_e4m3fn),
        # attention TP8 (8 heads per KV head) or TP4 (16, two groups of 8)
        ("num_q_heads_8_or_16", num_q_heads in (8, 16)),
        ("num_kv_heads_1", num_kv_heads == 1),
        ("num_idx_heads_1", num_idx_heads == 1),
        ("head_dims_128", head_dim == 128 and idx_head_dim == 128),
        ("block_size_q_1", block_size_q == 1),
        ("block_size_k_128", block_size_k == 128),
        ("page_size_128", page_size == 128),
        ("topk_16", topk_blocks == 16),
        ("init_0_local_1", init_blocks == 0 and local_blocks == 1),
        ("score_max", score_type == "max"),
        ("no_index_value", all_sparse_layers_disable_value),
        ("no_hisparse", not hisparse),
    ]
    prefill = common + [
        ("enabled", enable_prefill),
        ("no_msa_prefill", not use_msa),
    ]
    verify = common + [
        ("enabled", enable_verify),
        ("no_msa_decode", not msa_decode),
        ("no_dense_sparse_decode", not dense_sparse_decode),
        ("no_indexer_cp", not indexer_cp),
        ("linear_verify", linear_verify),
        ("num_draft_8", num_draft_tokens == NUM_DRAFT),
        # one scratch workspace is shared by every layer call on the stream
        ("no_two_batch_overlap", not two_batch_overlap),
    ]
    prefill_reason = _first_failure(prefill)
    verify_reason = _first_failure(verify)
    return Sm90SparseAttnGate(
        prefill=not prefill_reason,
        verify=not verify_reason,
        prefill_reason=prefill_reason,
        verify_reason=verify_reason,
    )


def _num_sms(device: torch.device) -> int:
    return torch.cuda.get_device_properties(device).multi_processor_count


class Sm90VerifyWorkspace:
    """Scratch of the grouped verify kernel, shared by every sparse layer.

    ``reserve`` sizes it before CUDA-graph capture; captured graphs keep pointers
    into the buffers, so a larger reservation allocates new ones and keeps the old
    ones alive. Eager calls beyond the reservation get per-call buffers.
    """

    # grouped_verify_fp8_buffer_numels order
    _DTYPES = (
        torch.float32,
        torch.int32,
        torch.bfloat16,
        torch.float32,
        torch.int32,
        torch.int32,
        torch.int64,
    )

    def __init__(
        self, row_width: int, device: torch.device, num_q_heads: int = NUM_Q_HEADS
    ):
        self._device = torch.device(device)
        self._num_q_heads = num_q_heads
        self._max_cols = grouped_verify_fp8_score_cols(row_width, row_width)
        self._num_sms = _num_sms(self._device)
        self._rows = 0
        self._buffers: Optional[tuple[torch.Tensor, ...]] = None
        self._retired: list[tuple[torch.Tensor, ...]] = []

    def reserve(self, num_rows: int) -> None:
        if num_rows <= self._rows:
            return
        if self._buffers is not None:
            self._retired.append(self._buffers)
        self._buffers = self._allocate(num_rows)
        self._rows = num_rows

    def buffers(self, num_rows: int) -> tuple[torch.Tensor, ...]:
        if self._buffers is not None and num_rows <= self._rows:
            return self._buffers
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                f"MiniMax SM90 verify workspace holds {self._rows} rows but a "
                f"captured batch needs {num_rows}; init_cuda_graph_state must reserve it"
            )
        return self._allocate(num_rows)

    def _numels(self, num_rows: int) -> tuple[int, ...]:
        # the layout is not monotone in the rows (union vs item attention):
        # cover every batch up to num_rows
        sizes = [
            grouped_verify_fp8_buffer_numels(
                r, self._max_cols, self._num_sms, self._num_q_heads
            )
            for r in range(NUM_DRAFT, num_rows + NUM_DRAFT, NUM_DRAFT)
        ]
        return tuple(max(col) for col in zip(*sizes))

    def _allocate(self, num_rows: int) -> tuple[torch.Tensor, ...]:
        return tuple(
            torch.empty(max(n, 1), dtype=dtype, device=self._device)
            for n, dtype in zip(self._numels(num_rows), self._DTYPES)
        )


class Sm90Fp8PrefillWorkspace:
    """Scratch of the fp8 fused prefill, allocated once and shared by every layer.

    Sized for batches of up to ``max_tokens`` extend tokens in any split over
    requests (the kernels number attention tiles ragged, one per 8 tokens of a
    request) and contexts up to ``max_context_tokens``; ``plan`` returns None for a
    call it cannot hold (the caller then takes the generic path). The zero buffer starts all-zero and
    every kernel call restores it. Prefill is eager and stream-ordered on one stream.
    """

    def __init__(
        self,
        *,
        max_tokens: int,
        max_context_tokens: int,
        device,
        num_q_heads: int = NUM_Q_HEADS,
    ):
        self._device = torch.device(device)
        self._num_q_heads = num_q_heads
        self._num_sms = _num_sms(self._device)
        self.max_tokens = max_tokens
        self.max_context_tokens = min(max_context_tokens, FP8_MAX_CONTEXT_TOKENS)
        caps = union_tile_fp8_capacity(
            max_tokens=max_tokens,
            max_seqlen_k=self.max_context_tokens,
            num_sms=self._num_sms,
            num_q_heads=num_q_heads,
        )
        # zeros for all: the select bitmaps and counters must start all-zero
        self.scratch = UnionTileFp8Scratch(
            *(
                torch.zeros(max(n, 1), dtype=dtype, device=self._device)
                for n, dtype in zip(caps, FP8_PREFILL_SCRATCH_DTYPES)
            ),
            caps=caps,
        )
        self._caps = caps

    def nbytes(self) -> int:
        return sum(
            b.numel() * b.element_size()
            for b in self.scratch
            if isinstance(b, torch.Tensor)
        )

    def precompile(self, req_to_token: torch.Tensor) -> int:
        """Compile every kernel variant a call this workspace admits can launch (the
        launches prepared are returned); call once before serving."""
        return union_tile_fp8_precompile(
            req_to_token=req_to_token,
            scratch=self.scratch,
            max_tokens=self.max_tokens,
            max_seqlen_k=self.max_context_tokens,
            num_q_heads=self._num_q_heads,
        )

    def plan(
        self, *, num_tokens: int, batch: int, max_seqlen_q: int, max_seqlen_k: int
    ) -> Optional[UnionTileFp8Plan]:
        if max_seqlen_k > self.max_context_tokens or num_tokens > self.max_tokens:
            return None
        plan = union_tile_fp8_plan(
            num_tokens=num_tokens,
            batch=batch,
            max_seqlen_q=max_seqlen_q,
            max_seqlen_k=max_seqlen_k,
            num_sms=self._num_sms,
            num_q_heads=self._num_q_heads,
        )
        if any(n > cap for n, cap in zip(plan.numels, self._caps)):
            return None
        return plan
