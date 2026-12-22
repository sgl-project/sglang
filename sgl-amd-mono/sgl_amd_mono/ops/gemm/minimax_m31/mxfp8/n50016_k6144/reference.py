# SPDX-License-Identifier: Apache-2.0
"""Reference for the MiniMax M3.1 MXFP8 lm_head shard GEMM (N=50016, K=6144)."""
import torch

N = 50016
K = 6144


def mxfp8_quantize_ref(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-32-element MXFP8 (E4M3FN + E8M0) quantization matching Triton / FlyDSL _e8m0_bf16."""
    assert x.ndim == 2 and x.shape[1] % 32 == 0
    xb = x.to(torch.bfloat16)
    g = xb.view(xb.shape[0], xb.shape[1] // 32, 32)
    bits = g.view(torch.uint16).to(torch.int32) & 0x7FFF
    amax_bits = bits.amax(dim=-1)
    t = (amax_bits + 0x1F) >> 7
    sb = torch.clamp(t, min=8) - 8
    scale_exp = torch.clamp(t, min=9) - 8
    scale = (scale_exp << 23).to(torch.int32).view(torch.float32)
    q = (g.to(torch.float32) / scale.unsqueeze(-1)).to(torch.float8_e4m3fn)
    return q.reshape_as(xb), sb.to(torch.uint8)


def mxfp8_dequantize_ref(q: torch.Tensor, sb: torch.Tensor) -> torch.Tensor:
    scale = (sb.to(torch.int32) << 23).view(torch.float32)
    return (q.to(torch.float32).view(q.shape[0], -1, 32) * scale.unsqueeze(-1)).reshape(q.shape)


def reference_mxfp8_gemm_n50016_k6144(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    """Reference BF16 output from MXFP8-quantized x and w."""
    xq, xs = mxfp8_quantize_ref(x)
    wq, ws = mxfp8_quantize_ref(w)
    xf = mxfp8_dequantize_ref(xq, xs)
    wf = mxfp8_dequantize_ref(wq, ws)
    return (xf @ wf.t()).to(torch.bfloat16)
