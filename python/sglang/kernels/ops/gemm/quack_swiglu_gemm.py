"""SM120 and SM100 / SM90 gate_up GEMM with SwiGLU (or GeGLU, SM100 / SM90 prefill) fused
into its epilogue (quack).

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


# Gated activations the prefill path fuses: quack's name for SiluAndMul and for
# GeluAndMul(approximate="tanh").
QUACK_GATED_ACTIVATIONS = ("swiglu", "geglu")


def quack_swiglu_gemm_prefill(
    x: torch.Tensor, weight: torch.Tensor, activation: str = "swiglu"
) -> torch.Tensor:
    """SM100 / SM90 prefill path: quack's default config (no runtime autotuning, so it is
    safe under CUDA-graph capture). It only wins at prefill sizes; DualGemm gates
    it by ``QUACK_PREFILL_MIN_TOKENS`` and to the modes ``ForwardMode.is_prefill_cuda_graph()``
    covers. ``activation`` is "swiglu" (silu(gate) * up) or "geglu" (gelu_tanh(gate) * up)."""
    from quack.gemm_interface import gemm_act

    assert activation in QUACK_GATED_ACTIVATIONS, activation
    # concat_layout=("B",): weight rows are [gate; up], as MergedColumnParallelLinear stores them.
    _, out = gemm_act(
        x,
        weight.T,
        activation=activation,
        store_preact=False,
        concat_layout=("B",),
        tuned=False,
    )
    return out
