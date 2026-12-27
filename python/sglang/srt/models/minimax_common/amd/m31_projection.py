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

from sglang.kernels.plugin_kernels.amd import minimax_m31 as mono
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
    if isinstance(qm, MXFP8Projection):
        if qm.shape != shape:
            raise ValueError("M3.1 projection shape changed after loading")
        return
    if not isinstance(qm, Fp8LinearMethod) or not qm.use_mxfp8:
        raise ValueError("M3.1 native MXFP8 requires the MXFP8 checkpoint method")
    _check(proj, shape)
    proj.quant_method = MXFP8Projection(shape)


def install_o(attn):
    _install(attn.o_proj, O)
    attn.o_proj._m31_mxfp8_decode = True


def install_dense(mlp):
    if not mlp.fuse_swiglu_oai_mxfp8:
        raise ValueError("MiniMax MXFP8 dense layers require SwiGLU-OAI")
    _install(mlp.gate_up_proj, GATE_UP)
    _install(mlp.down_proj, DOWN)


class MXFP8Projection(LinearMethodBase):
    """For checkpoint-loaded TP4 projections. No FP8 block fallback after packing."""

    def __init__(self, shape):
        self.linear = None
        self.shape = shape

    def restore_weights_before_loading(self, layer):
        self.linear = None

    def process_weights_after_loading(self, layer):
        if self.linear is not None:
            raise RuntimeError("M3.1 MXFP8 projection already shuffled")
        _check(layer, self.shape)
        self.linear = mono.prepare(
            "mxfp8_linear",
            layer.weight.data,
            layer.weight_scale_inv.data,
            max_rows=32768,
            inplace=True,
        )
        self.linear.warm_up()
        _report(self.shape)

    def apply(self, layer, x, bias=None):
        return self.apply_into(layer, x, None, bias=bias)

    def apply_into(self, layer, x, output_tensor, bias=None):
        if self.shape == (1280, 6144):
            _report_consumed("stacked five-layer draft KV MXFP8")
        if self.linear is None or bias is not None:
            raise ValueError("M3.1 MXFP8 requires a packed projection without bias")
        if isinstance(x, tuple):
            if not (
                getattr(layer, "_m31_accepts_prequant", False)
                or (self.shape == O and getattr(layer, "_m31_mxfp8_decode", False))
            ):
                raise ValueError("Projection does not accept prequantized input")
            _report_consumed(
                "fused attention MXFP8 codes and scales"
                if self.shape == O
                else "draft MXFP8 codes and scales"
            )
        return self.linear(x, out=output_tensor)
