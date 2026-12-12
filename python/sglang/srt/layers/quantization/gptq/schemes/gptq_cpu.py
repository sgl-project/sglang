# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from sglang.srt.hardware_backend.cpu.quantization.gptq_kernels import (
    GPTQIntelAMXLinearKernel,
    GPTQIntelAMXMoEKernel,
)
from sglang.srt.layers.moe import MoeRunnerConfig
from sglang.srt.layers.parameter import (
    GroupQuantScaleParameter,
    PackedvLLMParameter,
    RowvLLMParameter,
)
from sglang.srt.layers.utils.common import set_weight_attrs

from .gptq_linear import GPTQLinearScheme
from .gptq_scheme import GPTQMoESchemeBase

if TYPE_CHECKING:
    from sglang.srt.layers.moe.token_dispatcher import StandardDispatchOutput
    from sglang.srt.layers.quantization.gptq.gptq import GPTQConfig

__all__ = ["GPTQIntelAMXLinearScheme", "GPTQIntelAMXMoEScheme"]


def _check_cpu_amx_support(quant_config: GPTQConfig, *, is_moe: bool = False) -> None:
    if quant_config.weight_bits == 8 and quant_config.desc_act:
        raise ValueError(
            "8-bit weights with desc_act=True are not supported on CPU with AMX. "
            "W8 load-time requantization assumes sequential groups and does not "
            "apply GPTQ g_idx."
        )
    if quant_config.desc_act and not (
        quant_config.true_sequential and quant_config.static_groups
    ):
        raise ValueError(
            "Currently, desc_act (True) is only supported with sequential "
            "and static group on CPU with AMX."
        )
    if quant_config.weight_bits not in (4, 8):
        raise ValueError(
            "Currently, only 4-bit and 8-bit weights are supported on CPU with AMX."
        )
    if is_moe and quant_config.weight_bits != 4:
        raise ValueError("Currently, only 4-bit MoE is supported on CPU with AMX.")
    if quant_config.checkpoint_format == "gptq_v2":
        raise ValueError("Currently, gptq_v2 is not supported on CPU with AMX.")


class GPTQIntelAMXLinearScheme(GPTQLinearScheme):
    """Linear scheme for GPTQ on Intel CPU with AMX."""

    def _init_kernel(self, quant_config: GPTQConfig):
        return GPTQIntelAMXLinearKernel(quant_config)

    def create_weights(
        self,
        layer: torch.nn.Module,
        input_size_per_partition: int,
        output_partition_sizes: list[int],
        input_size: int,
        params_dtype: torch.dtype,
        weight_loader,
        **kwargs,
    ):
        _check_cpu_amx_support(self.quant_config)

        if input_size_per_partition % self.quant_config.group_size != 0:
            raise ValueError(
                "The input size is not aligned with the quantized "
                "weight shape. This can be caused by too large "
                "tensor parallel size."
            )
        output_size_per_partition = sum(output_partition_sizes)
        if output_size_per_partition % self.quant_config.pack_factor.numerator != 0:
            raise ValueError(
                "The output size is not aligned with the quantized "
                "weight shape. This can be caused by too large "
                "tensor parallel size."
            )

        if self.quant_config.group_size != -1:
            group_size = self.quant_config.group_size
        else:
            group_size = input_size

        scale_and_zero_size = input_size_per_partition // group_size

        qweight = PackedvLLMParameter(
            data=torch.empty(
                input_size_per_partition // self.quant_config.pack_factor,
                output_size_per_partition,
                dtype=torch.int32,
            ),
            input_dim=0,
            output_dim=1,
            packed_dim=0,
            packed_factor=self.quant_config.pack_factor,
            weight_loader=weight_loader,
        )

        g_idx = RowvLLMParameter(
            data=torch.tensor(
                [
                    i // self.quant_config.group_size
                    for i in range(input_size_per_partition)
                ],
                dtype=torch.int32,
            ),
            input_dim=0,
            weight_loader=weight_loader,
        )
        qzeros_args = {
            "data": torch.empty(
                scale_and_zero_size,
                output_size_per_partition // self.quant_config.pack_factor,
                dtype=torch.int32,
            ),
            "weight_loader": weight_loader,
        }
        weight_scale_args = {
            "data": torch.empty(
                scale_and_zero_size,
                output_size_per_partition,
                dtype=params_dtype,
            ),
            "weight_loader": weight_loader,
        }
        scales = GroupQuantScaleParameter(
            output_dim=1, input_dim=0, **weight_scale_args
        )
        qzeros = PackedvLLMParameter(
            input_dim=0,
            output_dim=1,
            packed_dim=1,
            packed_factor=self.quant_config.pack_factor,
            **qzeros_args,
        )

        layer.register_parameter("qweight", qweight)
        layer.register_parameter("g_idx", g_idx)
        layer.register_parameter("qzeros", qzeros)
        layer.register_parameter("scales", scales)


class _GroupAlignedShard:
    """Per-rank layout for a TP shard of the MoE intermediate dim that is not
    aligned to the quant group size.

    The rank owns checkpoint rows [start, start + shard_size). They are stored
    at offset ``start - g0 * group_size`` of a buffer of ``num_groups`` whole
    groups starting at checkpoint group ``g0``. w2 scales/qzeros are loaded for
    exactly those groups. Padded w13 columns get scale 0 (output exactly 0), so
    the matching padded w2 rows only ever multiply zero activations.
    """

    def __init__(self, start, shard_size, group_size, is_gated):
        self.start = start
        self.shard_size = shard_size
        self.group_size = group_size
        self.is_gated = is_gated
        self.g0 = start // group_size
        g1 = -(-(start + shard_size) // group_size)
        self.num_groups = g1 - self.g0
        self.padded_size = self.num_groups * group_size
        self.offset = start - self.g0 * group_size

    @classmethod
    def maybe_create(cls, layer, shard_size, group_size):
        tp_size = getattr(layer, "moe_tp_size", 1)
        if group_size is None or group_size <= 0 or tp_size <= 1:
            return None
        if getattr(layer, "use_presharded_weights", False):
            return None
        start = shard_size * layer.moe_tp_rank
        if shard_size % group_size == 0 and start % group_size == 0:
            return None
        pack_factor = 8
        offset = start - (start // group_size) * group_size
        if start % pack_factor or shard_size % pack_factor or offset % pack_factor:
            raise ValueError(
                "GPTQ CPU MoE: TP shard of the intermediate dim must be a "
                f"multiple of {pack_factor} (start={start}, size={shard_size})."
            )

        moe_runner_config = getattr(layer, "moe_runner_config", None)
        is_gated = moe_runner_config is None or moe_runner_config.is_gated
        return cls(start, shard_size, group_size, is_gated)

    def wrap_weight_loader(self, layer, base_loader):
        def weight_loader(param, loaded_weight, weight_name, shard_id, expert_id):
            if not self._handles(weight_name):
                return base_loader(
                    param, loaded_weight, weight_name, shard_id, expert_id
                )
            for local_id in layer._weight_loader_expert_ids(param, expert_id):
                self._load(param.data[local_id], loaded_weight, weight_name, shard_id)

        return weight_loader

    @staticmethod
    def _handles(weight_name):
        return any(s in weight_name for s in ("qweight", "scales", "qzeros"))

    def _load(self, dst, src, weight_name, shard_id):
        src = src.to(dst.device)
        s, n, o, pf = self.start, self.shard_size, self.offset, 8
        if shard_id in ("w1", "w3"):
            # w13 tensors: intermediate dim is the last (output) dim.
            if self.is_gated and shard_id == "w3":
                base = self.padded_size
            else:
                base = 0
            if "qzeros" in weight_name:
                s, n, o, base = s // pf, n // pf, o // pf, base // pf
            width = dst.size(-1) // (2 if self.is_gated else 1)
            region = dst.narrow(-1, base, width)
            region.zero_()
            region.narrow(-1, o, n).copy_(src.narrow(-1, s, n))
        elif shard_id == "w2":
            # w2 tensors: intermediate dim is dim 0 (rows / groups).
            if "qweight" in weight_name:
                dst.zero_()
                dst.narrow(0, o // pf, n // pf).copy_(src.narrow(0, s // pf, n // pf))
            else:
                dst.copy_(src.narrow(0, self.g0, self.num_groups))
        else:
            raise ValueError(f"unexpected shard_id {shard_id}")


class GPTQIntelAMXMoEScheme(GPTQMoESchemeBase):
    """MoE scheme for GPTQ on Intel CPU with AMX."""

    def __init__(self, quant_config: GPTQConfig):
        self.quant_config = quant_config
        self.kernel = GPTQIntelAMXMoEKernel(quant_config)

    def create_weights(
        self,
        layer: torch.nn.Module,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        from sglang.srt.layers.moe.fused_moe_triton import FusedMoeWeightScaleSupported

        _check_cpu_amx_support(self.quant_config, is_moe=True)
        pack_factor = self.quant_config.pack_factor

        if self.quant_config.group_size != -1:
            scales_size13 = hidden_size // self.quant_config.group_size
            w2_scales_size = intermediate_size_per_partition
            scales_size2 = w2_scales_size // self.quant_config.group_size
            strategy = FusedMoeWeightScaleSupported.GROUP.value
        else:
            scales_size13 = 1
            scales_size2 = 1
            strategy = FusedMoeWeightScaleSupported.CHANNEL.value

        extra_weight_attrs.update({"quant_method": strategy, "is_transposed": True})

        # If the TP shard boundary falls inside a quant group (e.g. 1856 / TP2 =
        # 928 = 14.5 groups of 64), widen this rank's intermediate dim to the
        # whole groups it straddles and load real rows at an in-group offset.
        # Padded rows/cols are zero, so the result is exact and AMX-packable.
        pad = _GroupAlignedShard.maybe_create(
            layer, intermediate_size_per_partition, self.quant_config.group_size
        )
        if pad is not None:
            layer._gptq_group_aligned_shard = pad
            intermediate_size_per_partition = pad.padded_size
            scales_size2 = pad.num_groups
            extra_weight_attrs["weight_loader"] = pad.wrap_weight_loader(
                layer, extra_weight_attrs["weight_loader"]
            )

        # Non-gated activations (e.g. relu2) have no gate half in w13. Size w13
        # to the real up_proj width so the loader shards it per TP rank.
        moe_runner_config = getattr(layer, "moe_runner_config", None)
        is_gated = moe_runner_config is None or moe_runner_config.is_gated
        w13_n = (
            2 * intermediate_size_per_partition
            if is_gated
            else intermediate_size_per_partition
        )

        w13_qweight = torch.nn.Parameter(
            torch.empty(
                num_experts,
                hidden_size // pack_factor,
                w13_n,
                dtype=torch.int32,
            ),
            requires_grad=False,
        )
        layer.register_parameter("w13_qweight", w13_qweight)
        set_weight_attrs(w13_qweight, extra_weight_attrs)

        w2_qweight = torch.nn.Parameter(
            torch.empty(
                num_experts,
                intermediate_size_per_partition // pack_factor,
                hidden_size,
                dtype=torch.int32,
            ),
            requires_grad=False,
        )
        layer.register_parameter("w2_qweight", w2_qweight)
        set_weight_attrs(w2_qweight, extra_weight_attrs)

        w13_scales = torch.nn.Parameter(
            torch.empty(
                num_experts,
                scales_size13,
                w13_n,
                dtype=params_dtype,
            ),
            requires_grad=False,
        )
        layer.register_parameter("w13_scales", w13_scales)
        set_weight_attrs(w13_scales, extra_weight_attrs)

        w2_scales = torch.nn.Parameter(
            torch.empty(num_experts, scales_size2, hidden_size, dtype=params_dtype),
            requires_grad=False,
        )
        layer.register_parameter("w2_scales", w2_scales)
        set_weight_attrs(w2_scales, extra_weight_attrs)

        w13_qzeros = torch.nn.Parameter(
            torch.empty(
                num_experts,
                scales_size13,
                w13_n // pack_factor,
                dtype=torch.int32,
            ),
            requires_grad=False,
        )
        layer.register_parameter("w13_qzeros", w13_qzeros)
        set_weight_attrs(w13_qzeros, extra_weight_attrs)

        w2_qzeros = torch.nn.Parameter(
            torch.empty(
                num_experts,
                scales_size2,
                hidden_size // pack_factor,
                dtype=torch.int32,
            ),
            requires_grad=False,
        )
        layer.register_parameter("w2_qzeros", w2_qzeros)
        set_weight_attrs(w2_qzeros, extra_weight_attrs)

        w13_g_idx = torch.nn.Parameter(
            torch.empty(num_experts, hidden_size, dtype=torch.int32),
            requires_grad=False,
        )
        layer.register_parameter("w13_g_idx", w13_g_idx)
        set_weight_attrs(w13_g_idx, extra_weight_attrs)

        w2_g_idx = torch.nn.Parameter(
            torch.empty(
                num_experts,
                intermediate_size_per_partition,
                dtype=torch.int32,
            ),
            requires_grad=False,
        )
        layer.register_parameter("w2_g_idx", w2_g_idx)
        set_weight_attrs(w2_g_idx, extra_weight_attrs)

    def create_moe_runner(
        self, layer: torch.nn.Module, moe_runner_config: MoeRunnerConfig
    ):
        self.kernel.create_moe_runner(layer, moe_runner_config)

    def get_moe_runner_backend(self, layer):
        return None

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        self.kernel.process_weights_after_loading(layer)

    def apply_weights(
        self,
        layer: torch.nn.Module,
        dispatch_output: StandardDispatchOutput,
    ):
        return self.kernel.apply(layer, dispatch_output)
