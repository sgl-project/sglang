"""SM120 and SM100 / SM90 gate_up GEMM with SwiGLU fused into its epilogue (quack).

The activation reads the fp32 accumulator, so gate and up are not rounded to bf16
first, unlike ``SiluAndMul`` after a separate GEMM.
"""

from __future__ import annotations

import torch

from sglang.kernels.arch import current_arch
from sglang.kernels.jit.utils import cache_once
from sglang.srt.utils.common import ceil_div

# quack 0.6.4's SM120 tile widths, widest first so ties keep it.
_TILE_N_CHOICES = (192, 160, 128)


@cache_once
def _swiglu_epilogue_mod():
    from quack.epilogue.library import linear_act_mod

    return linear_act_mod(
        "swiglu", gated=True, has_c=False, has_rowvec=False, has_colvec=False
    )


@cache_once
def _tile_shape(m: int, n: int, num_sms: int) -> tuple[int, int]:
    # Least wave-quantized work per SM. 64-row tiles only within one wave: slower past it.
    def num_tiles(tile_m: int, tile_n: int) -> int:
        return ceil_div(m, tile_m) * ceil_div(n, tile_n)

    shapes = [(128, tile_n) for tile_n in _TILE_N_CHOICES]
    shapes += [
        (64, tile_n) for tile_n in _TILE_N_CHOICES if num_tiles(64, tile_n) <= num_sms
    ]

    def work_per_sm(shape: tuple[int, int]) -> int:
        return ceil_div(num_tiles(*shape), num_sms) * shape[0] * shape[1]

    return min(shapes, key=work_per_sm)


def quack_swiglu_gemm_supported(x: torch.Tensor, weight: torch.Tensor) -> bool:
    return (
        x.dim() == 2
        # 0 rows kill the process in quack's launcher (SIGFPE, quack-kernels 0.6.5).
        and x.shape[0] > 0
        and x.dtype == torch.bfloat16
        and weight.dtype == torch.bfloat16
        and x.is_contiguous()
        and weight.is_contiguous()
        # TMA needs 16-byte rows; the epilogue splits each tile into gate/up halves.
        and x.shape[1] % 8 == 0
        and weight.shape[0] % 32 == 0
    )


def quack_swiglu_gemm(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    m, n = x.shape[0], weight.shape[0]
    out = x.new_empty(m, n // 2)
    tile_m, tile_n = _tile_shape(m, n, current_arch().num_sms)
    _swiglu_epilogue_mod().gemm(
        x,
        weight,
        None,
        None,
        epi_args={"mAuxOut": out},
        tile_M=tile_m,
        tile_N=tile_n,
        cluster_M=1,
        cluster_N=1,
        pingpong=False,
        persistent=True,
        is_dynamic_persistent=True,
        concat_layout=("B",),
    )
    return out


# B200 / B300 sweep, quack's default SM10x config: batches whose cluster tiles fill
# less than 3/4 of the waves they take lose 8-40 % to cuBLAS + silu_and_mul.
_MIN_PREFILL_WAVE_EFFICIENCY = 0.75
# A last wave under 1/10 full still costs a whole wave. QuACK's ~1/8 lead per full
# wave only absorbs that over 8+ waves; below that such batches lose 2-20 %.
_MIN_PREFILL_LAST_WAVE_FILL = 0.1
_MIN_PREFILL_WAVES_FOR_SHORT_LAST_WAVE = 8


@cache_once
def _prefill_tiling(device_index: int) -> tuple[int, int, int]:
    """(tile_m, tile_n, clusters resident per wave) of the prefill op's config."""
    from quack.gemm_config import default_config

    config = default_config(torch.device("cuda", device_index))
    clusters = current_arch().num_sms // (config.cluster_m * config.cluster_n)
    return config.tile_m, config.tile_n, clusters


def quack_swiglu_gemm_prefill_fills_waves(
    x: torch.Tensor, weight: torch.Tensor
) -> bool:
    """Whether the prefill op's tiles keep the GPU busy enough to beat the unfused
    path. Measured on SM10x only; SM90 is not gated."""
    if not current_arch().is_sm(10):
        return True
    return _prefill_fills_waves(x.shape[0], weight.shape[0], x.device.index)


@cache_once
def _prefill_fills_waves(m: int, n: int, device_index: int) -> bool:
    # Cached: every MLP of a step asks with the same shape.
    tile_m, tile_n, clusters = _prefill_tiling(device_index)
    tiles = ceil_div(m, tile_m) * ceil_div(n, tile_n)
    waves = ceil_div(tiles, clusters)
    if tiles < _MIN_PREFILL_WAVE_EFFICIENCY * waves * clusters:
        return False
    last_wave_tiles = tiles - (waves - 1) * clusters
    return (
        last_wave_tiles >= _MIN_PREFILL_LAST_WAVE_FILL * clusters
        or waves >= _MIN_PREFILL_WAVES_FOR_SHORT_LAST_WAVE
    )


def quack_swiglu_gemm_prefill(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """SM100 / SM90 prefill path: quack's default config (no runtime autotuning, so it is
    safe under CUDA-graph capture). It only wins at prefill sizes; DualGemm gates
    it by ``QUACK_PREFILL_MIN_TOKENS`` and to the modes ``ForwardMode.is_prefill_cuda_graph()``
    covers."""
    from quack.gemm_interface import gemm_act

    # concat_layout=("B",): weight rows are [gate; up], as MergedColumnParallelLinear stores them.
    _, out = gemm_act(
        x,
        weight.T,
        activation="swiglu",
        store_preact=False,
        concat_layout=("B",),
        tuned=False,
    )
    return out
