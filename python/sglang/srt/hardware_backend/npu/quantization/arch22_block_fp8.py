# Copyright 2023-2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Block-FP8 support for Ascend A2/A3 (arch22 / 910B & 910C) NPUs.

Ascend arch22 devices lack native FP8 E4M3 Cube GEMMs and direct
``float8_e4m3fn -> float32`` casts (aclnnInplaceCopy 561103 / aclnnCast 161002).
This module isolates:
1. Per-device 256-entry LUT decoding of E4M3 weights to FP32.
2. Load-time BF16 dequantization for 2D block-FP8 linear layers.
3. Active-expert BF16 ``npu_grouped_matmul`` execution for block-FP8 MoE
   layers, keeping quantized weights in HBM and combining routed expert outputs
   deterministically via collision-free ``index_copy_`` + ``sum(dim=1)``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Dict, Optional

import torch
import torch.nn.functional as F
from torch.nn import Module

from sglang.srt.layers.moe.moe_runner.base import MoeRunnerBackend, MoeRunnerConfig
from sglang.srt.layers.moe.token_dispatcher import (
    CombineInput,
    DispatchOutput,
    StandardCombineInput,
)
from sglang.srt.layers.quantization.fp8 import Fp8Config, Fp8LinearMethod, Fp8MoEMethod

if TYPE_CHECKING:
    pass

_NPU_FP8_E4M3_LUT_CACHE: Dict[torch.device, torch.Tensor] = {}


def npu_fp8_e4m3_to_float32(x: torch.Tensor) -> torch.Tensor:
    """Decode ``float8_e4m3fn`` (or raw ``uint8`` view) to FP32 on NPU via LUT."""
    dev = x.device
    lut = _NPU_FP8_E4M3_LUT_CACHE.get(dev)
    if lut is None:
        lut = (
            torch.arange(256, dtype=torch.uint8)
            .view(torch.float8_e4m3fn)
            .to(torch.float32)
            .to(dev)
        )
        _NPU_FP8_E4M3_LUT_CACHE[dev] = lut
    idx = x.contiguous().view(torch.uint8).to(torch.int32).reshape(-1)
    return torch.index_select(lut, 0, idx).view(x.shape)


def _decode_fp8_to_float32(w: torch.Tensor) -> torch.Tensor:
    if w.device.type == "npu" and w.dtype in (torch.float8_e4m3fn, torch.uint8):
        return npu_fp8_e4m3_to_float32(w)
    return w.to(torch.float32)


def npu_dequant_block_fp8_2d(
    w_fp8: torch.Tensor,
    s_f32: torch.Tensor,
    block_n: int,
    block_k: int,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Dequantize ``[N, K]`` block-FP8 weights with ``[rn, ck]`` FP32 scales."""
    if w_fp8.ndim != 2:
        raise ValueError(
            f"Expected 2D block-FP8 weight for NPU arch22 dequant, got {tuple(w_fp8.shape)}"
        )
    rows, cols = w_fp8.shape
    w_f32 = _decode_fp8_to_float32(w_fp8)
    pad_r = (block_n - rows % block_n) % block_n
    pad_c = (block_k - cols % block_k) % block_k
    if pad_r or pad_c:
        w_f32 = F.pad(w_f32, (0, pad_c, 0, pad_r))
    n_pad, k_pad = w_f32.shape
    rn, ck = n_pad // block_n, k_pad // block_k
    scale = s_f32.to(torch.float32).view(rn, 1, ck, 1)
    out = (w_f32.view(rn, block_n, ck, block_k) * scale).reshape(n_pad, k_pad)
    if pad_r or pad_c:
        out = out[:rows, :cols]
    return out.to(out_dtype)


def npu_dequant_block_fp8_3d(
    w_fp8: torch.Tensor,
    s_f32: torch.Tensor,
    block_n: int,
    block_k: int,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Dequantize ``[C, N, K]`` block-FP8 weights with ``[C, rn, ck]`` FP32 scales."""
    if w_fp8.ndim != 3:
        raise ValueError(
            f"Expected 3D block-FP8 weight for NPU arch22 dequant, got {tuple(w_fp8.shape)}"
        )
    c, n, k = w_fp8.shape
    w_f32 = _decode_fp8_to_float32(w_fp8)
    pad_n = (block_n - n % block_n) % block_n
    pad_k = (block_k - k % block_k) % block_k
    if pad_n or pad_k:
        w_f32 = F.pad(w_f32, (0, pad_k, 0, pad_n))
    n_pad, k_pad = w_f32.shape[1], w_f32.shape[2]
    rn, ck = n_pad // block_n, k_pad // block_k
    scale = s_f32.to(torch.float32).view(c, rn, 1, ck, 1)
    out = (w_f32.view(c, rn, block_n, ck, block_k) * scale).reshape(c, n_pad, k_pad)
    if pad_n or pad_k:
        out = out[:, :n, :k]
    return out.to(out_dtype)


class NPUArch22BlockFp8LinearMethod(Fp8LinearMethod):
    """Load-time BF16 dequantized block-FP8 linear method for Ascend A2/A3."""

    def __init__(self, quant_config: Fp8Config):
        super().__init__(quant_config)
        # Dequantized BF16 weights execute via F.linear without Triton FP8 kernels.
        self.w8a8_block_fp8_linear = None

    def process_weights_after_loading_block_quant(self, layer: Module) -> None:
        block_n, block_k = self.weight_block_size
        target_dtype = getattr(layer, "orig_dtype", torch.bfloat16) or torch.bfloat16
        dequant = npu_dequant_block_fp8_2d(
            layer.weight.data,
            layer.weight_scale_inv.data,
            block_n,
            block_k,
            target_dtype,
        )
        layer.weight.data = dequant.contiguous()
        layer._npu_block_fp8_dequantized = True

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if getattr(layer, "_npu_block_fp8_dequantized", False):
            return F.linear(x.to(layer.weight.dtype), layer.weight, bias)
        return super().apply(layer, x, bias)


class NPUArch22BlockFp8MoEMethod(Fp8MoEMethod):
    """Deterministic active-expert BF16 grouped-matmul MoE for Ascend A2/A3."""

    def __init__(self, quant_config: Fp8Config):
        super().__init__(quant_config)
        self._chunk_size = 64

    def process_weights_after_loading_block_quant(self, layer: Module) -> None:
        # Keep quantized block-FP8 expert weights in HBM; dequantize active
        # experts on the fly per chunk inside apply().
        return

    def create_moe_runner(
        self, layer: torch.nn.Module, moe_runner_config: MoeRunnerConfig
    ) -> None:
        self.moe_runner_config = moe_runner_config
        self.runner = None
        self._moe_runner_backend = MoeRunnerBackend.TRITON

    def apply(
        self,
        layer: torch.nn.Module,
        dispatch_output: DispatchOutput,
    ) -> CombineInput:
        import torch_npu

        x = dispatch_output.hidden_states
        if x.shape[0] == 0:
            return StandardCombineInput(hidden_states=torch.empty_like(x))

        topk_weights, topk_ids, _ = dispatch_output.topk_output
        cfg = self.moe_runner_config
        num_tokens, hidden_size = x.shape
        top_k = topk_ids.shape[1]
        num_experts = layer.w13_weight.shape[0]

        flat_ids = topk_ids.reshape(-1).to(torch.int64)
        flat_w = topk_weights.reshape(-1)
        flat_tok = (
            torch.arange(num_tokens, device=x.device, dtype=torch.int64)
            .unsqueeze(1)
            .expand(num_tokens, top_k)
            .reshape(-1)
        )
        valid = (flat_ids >= 0) & (flat_ids < num_experts)
        all_valid = bool(valid.all().item())
        if not all_valid:
            if not bool(valid.any().item()):
                return StandardCombineInput(hidden_states=torch.zeros_like(x))
            valid_pos = torch.nonzero(valid, as_tuple=False).squeeze(-1)
            flat_ids = flat_ids.index_select(0, valid_pos)
            flat_w = flat_w.index_select(0, valid_pos)
            flat_tok = flat_tok.index_select(0, valid_pos)
        else:
            valid_pos = None

        unique_experts, inverse = torch.unique(
            flat_ids, sorted=True, return_inverse=True
        )
        # Float32 cast avoids AiCpu fallback warning for int64 ArgSort on Ascend.
        order = torch.argsort(inverse.to(torch.float32))
        sorted_tok = flat_tok.index_select(0, order)
        sorted_w = flat_w.index_select(0, order)
        counts = torch.bincount(inverse, minlength=unique_experts.numel()).to(
            torch.int64
        )
        counts_cpu = counts.cpu().tolist()

        # Collision-free deterministic combine: NPU FP32 index_add_ uses
        # non-deterministic atomics whose 1-ULP jitter compounds across dozens
        # of MoE layers. Each destination index in ``dst_slice`` is strictly
        # unique, so index_copy_ + sum(dim=1) is bit-exact across runs.
        if all_valid:
            contrib_f32 = torch.empty(
                (num_tokens * top_k, hidden_size),
                dtype=torch.float32,
                device=x.device,
            )
        else:
            contrib_f32 = torch.zeros(
                (num_tokens * top_k, hidden_size),
                dtype=torch.float32,
                device=x.device,
            )

        block_n, block_k = self.weight_block_size
        w2_bn, w2_bk = self.w2_weight_block_size or self.weight_block_size
        tok_off = 0
        num_unique = unique_experts.numel()
        for c0 in range(0, num_unique, self._chunk_size):
            c1 = min(c0 + self._chunk_size, num_unique)
            n_tok = sum(counts_cpu[c0:c1])
            e_ids = unique_experts[c0:c1]
            e_counts = counts[c0:c1]
            ord_slice = order[tok_off : tok_off + n_tok]
            tok_slice = sorted_tok[tok_off : tok_off + n_tok]
            w_slice = sorted_w[tok_off : tok_off + n_tok]
            x_chunk = x.index_select(0, tok_slice)
            if cfg.apply_router_weight_on_input:
                x_chunk = (x_chunk.float() * w_slice.float().unsqueeze(-1)).to(x.dtype)

            w13_bf16 = npu_dequant_block_fp8_3d(
                layer.w13_weight.view(torch.uint8).index_select(0, e_ids),
                layer.w13_weight_scale_inv.index_select(0, e_ids),
                block_n,
                block_k,
                x.dtype,
            )
            g1 = torch_npu.npu_grouped_matmul(
                [x_chunk],
                [w13_bf16.transpose(-1, -2)],
                bias=None,
                group_list=e_counts,
                split_item=2,
                group_type=0,
                group_list_type=1,
            )[0]
            del w13_bf16

            gate, up = g1.chunk(2, dim=-1)
            if cfg.gemm1_clamp_limit is not None and cfg.gemm1_clamp_limit > 0:
                lim = float(cfg.gemm1_clamp_limit)
                act = (
                    F.silu(gate.float()).clamp(max=lim)
                    * up.float().clamp(min=-lim, max=lim)
                ).to(x.dtype)
            elif cfg.swiglu_limit is not None and cfg.swiglu_limit > 0:
                lim = float(cfg.swiglu_limit)
                act = (
                    F.silu(gate.float().clamp(max=lim))
                    * up.float().clamp(min=-lim, max=lim)
                ).to(x.dtype)
            else:
                act = (F.silu(gate.float()) * up.float()).to(x.dtype)
            del g1, gate, up

            w2_bf16 = npu_dequant_block_fp8_3d(
                layer.w2_weight.view(torch.uint8).index_select(0, e_ids),
                layer.w2_weight_scale_inv.index_select(0, e_ids),
                w2_bn,
                w2_bk,
                x.dtype,
            )
            g2 = torch_npu.npu_grouped_matmul(
                [act],
                [w2_bf16.transpose(-1, -2)],
                bias=None,
                group_list=e_counts,
                split_item=2,
                group_type=0,
                group_list_type=1,
            )[0]
            del w2_bf16, act

            g2_f32 = g2.float()
            if not cfg.apply_router_weight_on_input:
                g2_f32 = g2_f32 * w_slice.float().unsqueeze(-1)
            dst_slice = (
                ord_slice if valid_pos is None else valid_pos.index_select(0, ord_slice)
            )
            contrib_f32.index_copy_(0, dst_slice, g2_f32)
            tok_off += n_tok

        out_f32 = contrib_f32.view(num_tokens, top_k, hidden_size).sum(dim=1)
        del contrib_f32

        if cfg.routed_scaling_factor is not None and cfg.routed_scaling_factor != 1.0:
            out_f32 = out_f32 * float(cfg.routed_scaling_factor)

        return StandardCombineInput(hidden_states=out_f32.to(x.dtype))
