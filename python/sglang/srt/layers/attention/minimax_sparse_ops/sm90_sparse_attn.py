"""Selection and scratch of the SM90 MiniMax-M3.1 sparse-attention kernels.

The kernels serve one configuration, MiniMax-M3.1 at TP8 on H200 with float8_e4m3fn
KV and index-K caches (what ``--kv-cache-dtype auto`` gives the FP8 checkpoint on
Hopper): ``union_tile_fp8_sm90`` (prefill). ``resolve_sm90_sparse_attn`` admits a backend only when every property of
that configuration holds; anything else, bf16 caches included, keeps the generic
Triton path unchanged. KV scales other than 1 fall back per call (the kernels read
stored values as is).
"""

from __future__ import annotations

from typing import Optional, Tuple

import msgspec
import torch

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


class Sm90SparseAttnGate(msgspec.Struct, frozen=True):
    prefill: bool
    # Name of the first failed condition, "" when the path is enabled.
    prefill_reason: str


def _first_failure(conditions: list[tuple[str, bool]]) -> str:
    return next((name for name, ok in conditions if not ok), "")


def resolve_sm90_sparse_attn(
    *,
    deterministic: bool,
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
) -> Sm90SparseAttnGate:
    common = [
        # gfx90a also reports capability (9, 0)
        ("cuda_sm90", not is_hip and tuple(device_capability) == (9, 0)),
        ("bf16_model", model_dtype == torch.bfloat16 and not fp8_attn_gemm),
        ("kv_cache_fp8_e4m3", kv_dtype == torch.float8_e4m3fn),
        ("index_k_cache_fp8_e4m3", index_k_dtype == torch.float8_e4m3fn),
        ("num_q_heads_8", num_q_heads == 8),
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
        # The kernel and the softmax's split over a tile's blocks depend on the batch,
        # so a request's bf16 output can change with the requests beside it.
        ("not_deterministic_mode", not deterministic),
        ("no_msa_prefill", not use_msa),
    ]
    prefill_reason = _first_failure(prefill)
    return Sm90SparseAttnGate(prefill=not prefill_reason, prefill_reason=prefill_reason)


def _num_sms(device: torch.device) -> int:
    return torch.cuda.get_device_properties(device).multi_processor_count


class Sm90Fp8PrefillWorkspace:
    """Scratch of the fp8 fused prefill, allocated once and shared by every layer.

    Sized for batches of up to ``max_tokens`` extend tokens in any split over
    requests (the kernels number attention tiles ragged, one per 8 tokens of a
    request) and contexts up to ``max_context_tokens``; ``plan`` returns None for a
    call it cannot hold (the caller then takes the generic path). The zero buffer starts all-zero and
    every kernel call restores it. Prefill is eager and stream-ordered on one stream.
    """

    def __init__(self, *, max_tokens: int, max_context_tokens: int, device):
        self._device = torch.device(device)
        self._num_sms = _num_sms(self._device)
        self.max_tokens = max_tokens
        self.max_context_tokens = min(max_context_tokens, FP8_MAX_CONTEXT_TOKENS)
        caps = union_tile_fp8_capacity(
            max_tokens=max_tokens,
            max_seqlen_k=self.max_context_tokens,
            num_sms=self._num_sms,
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
        )
        if plan is None or any(n > cap for n, cap in zip(plan.numels, self._caps)):
            return None
        return plan
