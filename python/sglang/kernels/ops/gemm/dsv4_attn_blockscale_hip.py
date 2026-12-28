"""gfx950 DeepSeek-V4 attention block-fp8 GEMM variants (aiter, bpreshuffled weights).

Each entry point serves a few (N, K, M) shapes of aiter ``gemm_a8w8_blockscale_bpreshuffle``
and returns None for every other shape, so the caller keeps the stock dispatch there.
Coverage: fp8 e4m3 activations and (16, 16)-preshuffled weights with fp32 1x128 / 128x128
block scales, bf16 output, gfx950 only.

- ``wqkv_a_split_k_partials``: wqkv_a (N 2048, K 7168) at the rows where aiter's tuned table
  runs the Triton preshuffle GEMM, launched with ``skip_reduce=True`` (same kernel, same
  config) so the reduce can be fused with q_norm (``attention.dsv4.q_front_fused_hip``).
- ``prefill_tile_gemm``: a ck_tile instance for row buckets where the tuned table picks a
  slower CK instance. Rows are independent and both use the same 128-wide K-block
  accumulate order, so the output is bit-equal (measured max|diff| 0.0 on MI355X).
"""

from typing import Dict, List, Optional, Tuple

import torch

_CKTILE_192x256x128 = (
    "a8w8_blockscale_cktile_192x256x128_4x2x1_16x16x128_intrawave_0x1x0_%d"
)

# (N, K) -> [(M_lo, M_hi, row_parts, ck_tile kernelName)]
TileTable = Dict[Tuple[int, int], List[Tuple[int, int, int, str]]]

# DeepSeek-V4-Pro attention wo_b (K 16384) prefill: the tuned table picks CK at
# M 1024-1152 (164-167 us) and 1756-2048 (296-315 us) vs this ck_tile 137-141 / 263-268 us
# (hot weights, 1x MI355X); elsewhere it already picks this family.
WO_B_PREFILL_TILES: TileTable = {
    (7168, 16384): [
        (1000, 1180, 1, _CKTILE_192x256x128 % 2),
        (1700, 2240, 1, _CKTILE_192x256x128 % 2),
    ],
}
# DeepSeek-V4-Pro wq_b with 128 local heads (DP attention), 16384-row prefill: the tuned
# table picks CK 256x64x256x128 (2.53 ms); ck_tile rejects M 16384 at N 65536 (2 GiB
# output), so two 8192-row calls (1.86 ms).
WQ_B_16K_TILES: TileTable = {
    (65536, 1536): [(15360, 16384, 2, _CKTILE_192x256x128 % 3)],
}


def _fp8(t: torch.Tensor) -> torch.Tensor:
    from aiter.utility import dtypes

    return t.view(dtypes.fp8) if t.dtype == torch.uint8 else t


def wqkv_a_split_k_partials(
    xq: torch.Tensor,
    wq: torch.Tensor,
    x_scale: torch.Tensor,
    w_scale: torch.Tensor,
) -> Optional[torch.Tensor]:
    """fp32 split-K partials [KSPLIT, M, N] of the Triton preshuffle GEMM aiter's tuned
    table would run for this shape, the full bf16 [M, N] result when that kernel does not
    split K, or None when the table does not pick the Triton GEMM here."""
    from aiter.ops.gemm_op_a8w8 import AITER_CONFIGS, get_CKGEMM_config
    from aiter.ops.triton.gemm.basic.gemm_a8w8_blockscale import (
        gemm_a8w8_blockscale_preshuffle,
    )

    m, k = xq.shape
    n = wq.shape[0]
    config = get_CKGEMM_config(
        m, n, k, AITER_CONFIGS.AITER_CONFIG_GEMM_A8W8_BLOCKSCALE_BPRESHUFFLE_FILE
    )
    if config is None or config["libtype"] != "triton":
        return None
    kernel_name = str(config.get("kernelName", ""))
    return gemm_a8w8_blockscale_preshuffle(
        _fp8(xq),
        _fp8(wq).reshape(n // 16, k * 16),
        x_scale,
        w_scale,
        dtype=torch.bfloat16,
        skip_reduce=True,
        is_x_scale_tranposed=x_scale.stride(0) != 1,
        backend=kernel_name if kernel_name in ("triton", "gluon") else None,
    )


def _lookup(table: TileTable, m: int, n: int, k: int):
    for lo, hi, parts, kernel_name in table.get((n, k), ()):
        if lo <= m <= hi:
            return parts, kernel_name
    return None


def has_tile(table: TileTable, m: int, n: int, k: int) -> bool:
    return _lookup(table, m, n, k) is not None


def prefill_tile_gemm(
    xq: torch.Tensor,
    wq: torch.Tensor,
    x_scale: torch.Tensor,
    w_scale: torch.Tensor,
    table: TileTable,
) -> Optional[torch.Tensor]:
    """bf16 [M, N] from the ck_tile instance ``table`` names for this shape, or None."""
    m, k = xq.shape
    n = wq.shape[0]
    hit = _lookup(table, m, n, k)
    if hit is None or x_scale.dtype != torch.float32:
        return None
    parts, kernel_name = hit
    if parts > 1 and not (
        x_scale.dim() == 2 and x_scale.stride(0) == 1 and xq.is_contiguous()
    ):
        return None
    from aiter.ops.gemm_op_a8w8 import gemm_a8w8_blockscale_bpreshuffle_cktile

    y = torch.empty((m, n), dtype=torch.bfloat16, device=xq.device)
    if parts == 1:
        return gemm_a8w8_blockscale_bpreshuffle_cktile(
            xq, wq, x_scale, w_scale, y, kernelName=kernel_name
        )
    step = (m + parts - 1) // parts
    for r0 in range(0, m, step):
        r1 = min(m, r0 + step)
        # ck_tile reads x_scale column-major with its own M as the leading dim
        sx = x_scale[r0:r1].t().contiguous().t()
        gemm_a8w8_blockscale_bpreshuffle_cktile(
            xq[r0:r1], wq, sx, w_scale, y[r0:r1], kernelName=kernel_name
        )
    return y
