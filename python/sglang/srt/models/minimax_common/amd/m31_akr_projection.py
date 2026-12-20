# SPDX-License-Identifier: Apache-2.0
"""MiniMax M3.1 TP4 native MXFP8 projections on gfx950.

Install after the model loads checkpoint weights and SP copies the full O
projection, before the generic loader walks linear methods. Preserve the
existing RowParallelLinear / MergedColumnParallelLinear and TP collectives.
"""
from __future__ import annotations

import functools
import logging

import torch

from sglang.srt.layers.quantization.base_config import LinearMethodBase
from sglang.srt.layers.quantization.fp8 import Fp8LinearMethod

O = (6144, 2048)
GATE_UP = (6144, 6144)
DOWN = (6144, 3072)


@functools.cache
def _report(shape: tuple[int, int]) -> None:
    logging.getLogger(__name__).info("M3.1 gfx950 native MXFP8 projection %s", shape)


@functools.cache
def _report_consumed(kind: str) -> None:
    logging.getLogger(__name__).info("M3.1 consuming %s", kind)


def _check(proj, shape):
    n, k = shape
    w = getattr(proj, "weight", None)
    s = getattr(proj, "weight_scale_inv", None)
    if (
        getattr(proj, "orig_dtype", None) != torch.bfloat16
        or getattr(proj, "bias", None) is not None
        or w is None
        or w.dtype != torch.float8_e4m3fn
        or tuple(w.shape) != (n, k)
        or s is None
        or s.dtype != torch.uint8
        or tuple(s.shape) != (n, k // 32)
        or not w.is_cuda
        or w.device != s.device
        or not w.is_contiguous()
        or not s.is_contiguous()
        or hasattr(w, "_ptpc_weight")
    ):
        raise ValueError(
            f"M3.1 requires row-major E4M3 {shape} and UE8M0 [1,32] scales"
        )


def _install(proj, shape):
    qm = getattr(proj, "quant_method", None)
    if isinstance(qm, AkrProjection):
        if qm.shape != shape:
            raise ValueError("M3.1 projection shape changed after loading")
        return
    if not isinstance(qm, Fp8LinearMethod) or not qm.use_mxfp8:
        raise ValueError("M3.1 native MXFP8 requires the MXFP8 checkpoint method")
    _check(proj, shape)
    proj.quant_method = AkrProjection(shape)


def install_o(attn):
    from sglang.srt.environ import envs

    _install(attn.o_proj, O)
    attn.o_proj._m31_mxfp8_decode = envs.SGLANG_MINIMAX_M3_AMD_MXFP8_O_FUSE.get()


@functools.cache
def _warm_target_swiglu(device):
    import os as _v14_os
    from sglang.kernels.plugin_kernels.amd.ops import require_op as _require_amd_op
    warmup_swiglu_oai_mxfp8 = _require_amd_op("activation.minimax_m31.mxfp8.swiglu_oai_i3072").warmup_swiglu_oai_mxfp8

    warmup_swiglu_oai_mxfp8(device=device, forms=("fp32",))
    if _v14_os.getenv("M31_V14_TARGET_SWIGLU_SMALL", "1") != "0":
        from sglang.kernels.plugin_kernels.amd.ops import require_op as _require_amd_op
        warmup_mxfp8_gateup_swiglu_bf16 = _require_amd_op("gemm.minimax_m31.mxfp8.gateup_swiglu_n6144_k6144_i3072").warmup_mxfp8_gateup_swiglu_bf16
        q16 = torch.zeros((16, 6144), dtype=torch.float8_e4m3fn, device=device)
        s32 = torch.full((32, 192), 127, dtype=torch.uint8, device=device)
        w = torch.zeros((6144, 6144), dtype=torch.float8_e4m3fn, device=device)
        ws = torch.full((6144, 192), 127, dtype=torch.uint8, device=device)
        warmup_mxfp8_gateup_swiglu_bf16(q16, s32, w, ws, forms=("fp32",))


def install_dense(mlp, *, target_swiglu=False):
    if not mlp.fuse_swiglu_oai_mxfp8:
        raise ValueError("M3.1 native MXFP8 dense MLP requires SwiGLU-OAI")
    _install(mlp.gate_up_proj, GATE_UP)
    _install(mlp.down_proj, DOWN)
    mlp.down_proj._m31_target_swiglu = target_swiglu
    if target_swiglu:
        if not mlp.down_proj.input_is_parallel:
            raise ValueError("M3.1 target SwiGLU requires TP-local down inputs")
        _warm_target_swiglu(mlp.down_proj.weight.device)


def target_swiglu(mlp, gate_up):
    """AKR target form computes in FP32 and rounds once to BF16 before MXFP8."""
    from sglang.kernels.plugin_kernels.amd.ops import require_op as _require_amd_op
    swiglu_oai_mxfp8 = _require_amd_op("activation.minimax_m31.mxfp8.swiglu_oai_i3072").swiglu_oai_mxfp8
    from sglang.kernels.plugin_kernels.amd.ops import require_op as _require_amd_op
    gemm = _require_amd_op("gemm.common.mxfp8")

    if (
        gate_up.ndim != 2
        or not 8 < gate_up.shape[0] <= 2048
        or gate_up.shape[1] != GATE_UP[0]
        or gate_up.dtype != torch.bfloat16
        or gate_up.device != mlp.down_proj.weight.device
        or gate_up.stride(1) != 1
    ):
        raise ValueError("M3.1 SwiGLU requires split BF16 gate/up [M,6144]")
    m = gate_up.shape[0]
    tile = gemm.prequant_code_tile_rows(m, *DOWN, torch.bfloat16)
    # M3.1 has beta = 1.0, identical to SGLang's existing up + 1.
    codes, scales = swiglu_oai_mxfp8(
        gate_up, mlp.swiglu_alpha, 1.0, mlp.swiglu_limit, tile, form="fp32"
    )
    return codes, scales, m


class AkrProjection(LinearMethodBase):
    """For checkpoint-loaded TP4 projections. No FP8 block fallback after packing."""

    def __init__(self, shape):
        self.shape = shape
        self._packed = False

    def restore_weights_before_loading(self, layer):
        # Checkpoint tensors are reloaded in-place and retain row-major shapes.
        self._packed = False

    def process_weights_after_loading(self, layer):
        if self._packed:
            raise RuntimeError("M3.1 MXFP8 projection already shuffled")
        _check(layer, self.shape)
        from sglang.kernels.plugin_kernels.amd.ops import require_op as _require_amd_op
        gemm = _require_amd_op("gemm.common.mxfp8")

        w, s = layer.weight.data, layer.weight_scale_inv.data
        if not gemm.preshuffle_mxfp8_weight_(w, s):
            raise ValueError(f"amd-kernels rejected MXFP8 projection {self.shape}")
        self._packed = True
        gemm.warmup_mxfp8_gemm_weight(w, s, 32768, torch.bfloat16)
        _report(self.shape)

    def apply(self, layer, x, bias=None):
        return self.apply_into(layer, x, None, bias=bias)

    def apply_into(self, layer, x, output_tensor, bias=None):
        if self.shape == (1280, 6144):
            _report_consumed("stacked five-layer draft KV MXFP8")
        if not self._packed or bias is not None:
            raise ValueError("M3.1 MXFP8 requires a packed projection without bias")
        if isinstance(x, tuple) and len(x) == 3 and (
            getattr(layer, "_m31_accepts_prequant", False)
            or (self.shape == O and getattr(layer, "_m31_mxfp8_decode", False))
            or (self.shape == DOWN and getattr(layer, "_m31_target_swiglu", False))
        ):
            from sglang.kernels.plugin_kernels.amd.ops import require_op as _require_amd_op
            gemm = _require_amd_op("gemm.common.mxfp8")

            codes, scales, m = x
            if (
                type(m) is not int
                or m <= 0
                or codes.dtype != torch.float8_e4m3fn
                or codes.device != layer.weight.device
                or scales.device != layer.weight.device
                or scales.dtype != torch.uint8
                or output_tensor is not None
            ):
                raise ValueError("M3.1 expected MXFP8 codes and UE8M0 scales")
            tile = gemm.prequant_code_tile_rows(m, *self.shape)
            rows = (m + tile - 1) // tile * tile if tile else m
            if (
                codes.shape != (rows, self.shape[1])
                or scales.shape != ((rows + 31) // 32 * 32, self.shape[1] // 32)
                or not codes.is_contiguous()
                or not scales.is_contiguous()
            ):
                raise ValueError("M3.1 projection MXFP8 layout mismatch")
            _report_consumed(
                "fused attention MXFP8 codes and scales"
                if self.shape == O
                else "target SwiGLU-OAI MXFP8 codes and scales"
            )
            return gemm.mxfp8_gemm_prequant(
                codes, scales, layer.weight, layer.weight_scale_inv, torch.bfloat16, m
            )
        if (
            not isinstance(x, torch.Tensor)
            or x.dtype != torch.bfloat16
            or x.ndim != 2
            or x.shape[1] != self.shape[1]
            or x.device != layer.weight.device
        ):
            raise ValueError(f"M3.1 MXFP8 expected BF16 [M,{self.shape[1]}]")
        if output_tensor is not None and self.shape != O:
            raise ValueError("Only M3.1 O projection supports an output arena")
        from sglang.kernels.plugin_kernels.amd.ops import require_op as _require_amd_op
        gemm = _require_amd_op("gemm.common.mxfp8")

        return gemm.mxfp8_linear(
            x, layer.weight, layer.weight_scale_inv, torch.bfloat16, out=output_tensor
        )
