# SPDX-License-Identifier: Apache-2.0
"""GPTQ int4 dense linear for Intel XPU."""

from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch
import torch.nn.functional as F

from sglang.srt.hardware_backend.xpu.quantization.int4pack_utils import (
    SUPPORTED_GROUP_SIZES,
    pack_int4_to_uint8,
    unpack_gptq_qweight,
    unpack_gptq_qzeros,
    xpu_int4pack_mm,
)
from sglang.srt.layers.quantization.utils import replace_parameter

if TYPE_CHECKING:
    from sglang.srt.layers.quantization.base_config import QuantizationConfig


class GPTQXPULinearKernel:
    def __init__(self, quant_config: Optional[QuantizationConfig] = None):
        self.quant_config = quant_config
        self.use_v2_format = getattr(quant_config, "checkpoint_format", "") == "gptq_v2"
        self.is_sym = quant_config.is_sym

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        weight_bits = self.quant_config.weight_bits
        if weight_bits == 4:
            self._process_int4pack(layer)
        elif 32 % weight_bits == 0:
            self._process_dequant(layer, weight_bits=weight_bits)
        else:
            raise ValueError(
                f"GPTQ on XPU supports 2/4/8-bit weights, got {weight_bits}-bit."
            )

    def _zero_points(self, qzeros: torch.Tensor, weight_bits: int) -> torch.Tensor:
        """``[K // gs, N // pf]`` packed qzeros -> ``[K // gs, N]`` int32 zero-points."""
        num_groups = qzeros.shape[0]
        n = qzeros.shape[1] * (32 // weight_bits)
        if self.is_sym:
            # Symmetric zero is 2^(bits - 1) by construction. Ignore stored qzeros
            # as Marlin does; GPTQModel 8-bit sym checkpoints can store bad ones.
            return torch.full(
                (num_groups, n),
                1 << (weight_bits - 1),
                dtype=torch.int32,
                device=qzeros.device,
            )
        zp = unpack_gptq_qzeros(qzeros, bits=weight_bits).to(torch.int32)
        # GPTQ v1 stores zero - 1.
        return zp if self.use_v2_format else zp + 1

    def _process_dequant(self, layer: torch.nn.Module, weight_bits: int) -> None:
        # The XPU int4pack op is 4-bit only and _weight_int8pack_mm has no
        # group scales/zeros, so other bit widths run as a dense weight.
        scales = layer.scales.data  # [K // gs, N]
        codes = unpack_gptq_qweight(layer.qweight.data, bits=weight_bits)  # [K, N]
        zp = self._zero_points(layer.qzeros.data, weight_bits=weight_bits)
        if self.quant_config.desc_act:
            # Act-order scales are not sharded, so the global g_idx indexes them.
            g_idx = layer.g_idx.data.to(torch.int64)  # [K]
        else:
            # Row-parallel layers shard scales to this rank's K;
            # the loaded g_idx keeps global ids, so index groups locally.
            group_size = self.quant_config.group_size
            k = codes.shape[0]
            g_idx = torch.arange(k, device=codes.device) // (
                group_size if group_size != -1 else k
            )
        weight = (codes - zp[g_idx]).to(scales.dtype) * scales[g_idx]  # [K, N]

        replace_parameter(layer, "qweight", weight.t().contiguous())  # [N, K]
        del layer.qzeros
        del layer.scales
        del layer.g_idx
        layer.xpu_dense = True

    def _process_int4pack(self, layer: torch.nn.Module) -> None:
        group_size = self.quant_config.group_size
        if group_size not in SUPPORTED_GROUP_SIZES:
            raise ValueError(
                f"GPTQ on XPU requires group_size in {SUPPORTED_GROUP_SIZES}, "
                f"got {group_size}. The native XPU INT4 operator does not "
                "support this group size (per-channel/-1 is out of scope)."
            )

        qweight = layer.qweight.data  # [K // 8, N] int32
        qzeros = layer.qzeros.data  # [K // gs, N // 8] int32
        scales = layer.scales.data  # [K // gs, N]
        desc_act = bool(self.quant_config.desc_act)

        codes = unpack_gptq_qweight(qweight)  # [K, N]
        k, n = codes.shape

        zp = self._zero_points(qzeros, weight_bits=4)  # [num_groups, N]

        act_perm = None
        if desc_act:
            g_idx = layer.g_idx.data
            if g_idx.numel() != k:
                raise ValueError(
                    "GPTQ act_order on XPU expects a per-channel g_idx of length "
                    f"K={k}, got {g_idx.numel()}."
                )
            # Sort K by group id so groups become contiguous gs-blocks.
            act_perm = torch.argsort(g_idx, stable=True).to(torch.int64)
            codes = codes[act_perm, :]
            sorted_g = g_idx[act_perm].to(torch.int64)
            blocks = sorted_g.view(-1, group_size)
            if not torch.equal(blocks, blocks[:, :1].expand_as(blocks)):
                from sglang.srt.layers.linear import LinearBase

                if isinstance(layer, LinearBase):
                    tp_size = (
                        layer.tp_group.world_size if layer.tp_group is not None else 1
                    )
                else:
                    tp_size = layer.tp_size
                tp_hint = (
                    f" Got tp_size={tp_size}; please use --tp-size 1."
                    if tp_size > 1
                    else ""
                )
                raise NotImplementedError(
                    "GPTQ act_order on XPU requires each group_size block of "
                    "input channels to map to a single group, but this shard "
                    "splits a group across the K boundary." + tp_hint
                )
            # Reorder scales/zeros to follow the block group order.
            block_gid = blocks[:, 0]  # [num_blocks]
            scales = scales[block_gid]
            zp = zp[block_gid]

        codes = codes.t().contiguous()  # [N, K]
        qweight_uint8 = pack_int4_to_uint8(codes)  # [N, K // 2]
        qweight_packed = torch.ops.aten._convert_weight_to_int4pack(
            qweight_uint8, 8
        )  # [N, K // 8] int32

        replace_parameter(layer, "qweight", qweight_packed)
        layer.register_parameter(
            "xpu_scales",
            torch.nn.Parameter(scales.contiguous(), requires_grad=False),
        )
        layer.register_parameter(
            "xpu_zero_points",
            torch.nn.Parameter(zp.to(torch.int8).contiguous(), requires_grad=False),
        )
        if act_perm is not None:
            layer.register_buffer(
                "xpu_act_perm", act_perm.to(qweight_packed.device), persistent=False
            )
        else:
            layer.xpu_act_perm = None
        del layer.qzeros
        del layer.scales
        if hasattr(layer, "g_idx"):
            del layer.g_idx

        layer.xpu_out_features = n
        layer.xpu_group_size = group_size
        layer.xpu_dense = False

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if layer.xpu_dense:
            return F.linear(x, layer.qweight, bias)
        act_perm = getattr(layer, "xpu_act_perm", None)
        if act_perm is not None:
            x = x.index_select(-1, act_perm)
        return xpu_int4pack_mm(
            x,
            layer.qweight,
            layer.xpu_group_size,
            layer.xpu_scales,
            layer.xpu_zero_points,
            layer.xpu_out_features,
            bias,
        )
