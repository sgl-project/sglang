"""GLM LoopLM sparse MLA decode over one or two fp8 KV banks at 64 heads per rank (DP
attention), on the SM10x tensor cores: one launch per call, one softmax over bank A's
Top-K and bank B's window.

Coverage: SM100 / SM103 / SM107; KV fp8 e4m3 at unit scale, 576 bytes per key (V = the first 512
dims); an e4m3 query of 576 dims; 64 heads; 1 to 16 splits (CTAs per row, one cluster),
each taking a balanced share of every bank's Top-K in 4-key groups; Top-K counts are
multiples of 4. A CTA runs its share in tiles of 64 or 128 keys, ``stages`` of them in
flight; more than 256 keys in flight (128 x 3) needs SM107's oversized shared memory and
CUDA 13.4.
Numerics follow trtllm-gen's fp8 sparse MLA kernels (e4m3 Q, K, V and P).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import cache_once, load_jit, make_cpp_args

if TYPE_CHECKING:
    from tvm_ffi.module import Module

_HEADS = 64
_D_LATENT = 512


@cache_once
def _jit_module(splits: int, tile_keys: int, stages: int, use_pdl: bool) -> Module:
    arch = current_arch()
    if not (arch.is_sm(10, 0) or arch.is_sm(10, 3) or arch.is_sm(10, 7)):
        raise RuntimeError(
            "glm_loop_fp8_dual_bank_decode_h64 needs SM100 / SM103 / SM107"
        )
    args = make_cpp_args(splits, tile_keys, stages, use_pdl)
    return load_jit(
        "glm_loop_fp8_dual_bank_decode_h64",
        *args,
        cuda_files=["attention/glm_loop_fp8_dual_bank_decode_h64.cuh"],
        cuda_wrappers=[("run", f"GlmLoopFp8DualBankDecodeH64<{args}>::run")],
        extra_cuda_cflags=["--use_fast_math"],
    )


@cache_once
def _partials(rows: int, splits: int, device: torch.device) -> tuple:
    # Up to 6 splits merge straight from peers' shared memory (or directly for 1 split).
    if splits <= 6:
        return (
            torch.empty(0, dtype=torch.bfloat16, device=device),
            torch.empty(0, dtype=torch.float32, device=device),
        )
    # Every rank's unnormalized O and (max, sum), for the cluster merge; one pair per call
    # shape, as a CUDA graph captures their addresses.
    return (
        torch.empty(
            rows * splits * _HEADS * _D_LATENT, dtype=torch.bfloat16, device=device
        ),
        torch.empty(rows * splits * _HEADS * 2, dtype=torch.float32, device=device),
    )


def sparse_mla_dual_bank_decode_fp8_h64(
    *,
    q: torch.Tensor,
    kv_a: torch.Tensor,
    idx_a: torch.Tensor,
    kv_b: Optional[torch.Tensor],
    idx_b: Optional[torch.Tensor],
    sm_scale: float,
    valid_rows: Optional[torch.Tensor] = None,
    splits: int = 8,
    tile_keys: int = 64,
    stages: int = 4,
    out: Optional[torch.Tensor] = None,
    use_pdl: bool = False,
) -> torch.Tensor:
    """``[rows, 64, 512]`` bf16: softmax(q . k * sm_scale) . v over bank A's ``idx_a`` slots and
    bank B's ``idx_b`` slots (-1 masked). ``q`` is ``[rows, 64, 576]`` e4m3; ``kv_*`` are
    ``[slots, 576]`` e4m3 (or a ``[slots, 1, 576]`` view).

    ``use_pdl`` launches it with PDL behind the previous kernel on the stream, which may
    write ``q`` and the KV rows of bank B (of bank A too on a single-bank call), but
    none of the slot lists, ``valid_rows`` or a later cycle's bank A."""
    rows = q.shape[0]
    if out is None:
        out = torch.empty(
            (rows, _HEADS, _D_LATENT), dtype=torch.bfloat16, device=q.device
        )
    partial_o, partial_max_sum = _partials(rows, splits, q.device)
    _jit_module(splits, tile_keys, stages, use_pdl).run(
        q,
        kv_a.reshape(kv_a.shape[0], -1),
        idx_a,
        None if kv_b is None else kv_b.reshape(kv_b.shape[0], -1),
        idx_b,
        None if valid_rows is None else valid_rows.view(torch.uint8),
        out,
        partial_o,
        partial_max_sum,
        sm_scale,
    )
    return out
