"""SM90 AWQ int4 linear (4-bit, zero points, group 128, bf16 activations) through quack's
``gemm_w4a16`` on weights from ``quantization.awq_to_quack_w4a16``; every batch size M >= 0.
SM90 only: the configs below are measured on H100. Marlin (``awq_marlin``) covers the
other architectures and fp16 activations.
"""

from __future__ import annotations

import torch

from sglang.kernels.jit.utils import cache_once

_TILE_K = 64  # quack int4awq k-tile


def quack_w4a16_enabled() -> bool:
    """Whether AWQ int4 linears load as QuACK weights in this process (SM90 + flag).

    Depends only on the env flag and the GPU, so it is the same on every TP / PP
    rank, including a pipeline stage that holds no AWQ layer.
    """
    from sglang.kernels.arch import current_arch
    from sglang.srt.environ import envs

    return envs.SGLANG_USE_QUACK_W4A16.get() and current_arch().is_sm(9, 0)


@cache_once
def _num_sms(device_index: int) -> int:
    return torch.cuda.get_device_properties(device_index).multi_processor_count


def _pick_config(m: int, n: int, k: int, num_sms: int) -> tuple[int, int, int]:
    """(tile_m, tile_n, split_k) for gemm_w4a16 on H100; tile_m tiles N (quack's
    weight-stationary layout), tile_n tiles the token rows.

    Measured on H100 for the Qwen3-8B / 32B AWQ linears at M = 1..256 (CUDA graph, cold L2):
    the fastest config takes 128-row weight tiles for K >= 5120 and 64-row tiles below, the
    smallest token tile that covers M, and serial split-k (at most 4, each split keeping at
    least 16 k-tiles) to bring a starved grid to about one CTA per SM. M > 256 keeps quack's prefill default (128, 256, 1).
    """
    if m > 256:
        return 128, 256, 1
    tile_m = 128 if k >= 5120 else 64
    tile_n = next(t for t in (16, 32, 64, 128, 192, 256) if m <= t)
    ctas = -(-n // tile_m) * -(-m // tile_n)
    split_k = (
        1 if ctas >= 80 else max(1, min(4, k // (16 * _TILE_K), round(num_sms / ctas)))
    )
    return tile_m, tile_n, split_k


def quack_w4a16_awq(
    x: torch.Tensor,
    blob: torch.Tensor,
    sf: torch.Tensor,
    n: int,
    split_k_ok: bool = True,
) -> torch.Tensor:
    """(M, K) bf16 @ int4awq weights -> (M, n) bf16."""
    from quack.gemm_w4 import gemm_w4a16

    m = x.shape[0]
    if m == 0:  # 0 rows kill the process in quack's launcher
        return x.new_empty(0, n)
    tile_m, tile_n, split_k = _pick_config(m, n, x.shape[1], _num_sms(x.device.index))
    out = gemm_w4a16(
        x,
        blob,
        sf,
        wformat="int4awq",
        tile_m=tile_m,
        tile_n=tile_n,
        split_k=split_k if split_k_ok else 1,
    )
    return out if out.shape[1] == n else out[:, :n]
