from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch

from sglang.srt.layers.moe import MoeRunner
from sglang.srt.layers.moe.moe_runner.marlin import MarlinMoeQuantInfo
from sglang.srt.layers.quantization.marlin_utils import (
    apply_awq_marlin_linear,
    awq_to_marlin_zero_points,
    marlin_make_empty_g_idx,
    marlin_make_workspace,
    marlin_moe_permute_scales,
    marlin_permute_scales,
    moe_awq_to_marlin_zero_points,
)
from sglang.srt.layers.quantization.utils import replace_parameter
from sglang.srt.utils import is_hip, is_xpu

if TYPE_CHECKING:
    from sglang.srt.layers.moe.token_dispatcher import (
        CombineInput,
        StandardDispatchOutput,
    )
    from sglang.srt.layers.quantization.base_config import QuantizationConfig

awq_marlin_moe_repack = None
awq_marlin_repack = None


def _unsupported_awq_dequantize(*args, **kwargs):
    raise RuntimeError("AWQ GPU kernels are unavailable on the current platform.")


awq_dequantize = _unsupported_awq_dequantize

if is_xpu():
    try:
        from sgl_kernel import awq_dequantize
    except ImportError:
        pass
elif is_hip():
    try:
        from sglang.kernels.ops.quantization.awq_triton import (
            awq_dequantize_triton as awq_dequantize,
        )
    except ImportError:
        pass
else:
    try:
        from sglang.kernels.ops.quantization.awq_dequantize import awq_dequantize
        from sglang.kernels.ops.quantization.awq_marlin_repack import (
            awq_marlin_moe_repack,
            awq_marlin_repack,
        )
        from sglang.srt.utils.custom_op import register_custom_op_from_extern

        awq_dequantize = register_custom_op_from_extern(
            awq_dequantize,
            fake_impl=lambda qweight, scales, qzeros: qweight.new_empty(
                qweight.shape[:-1] + (qweight.shape[-1] * 8,), dtype=scales.dtype
            ),
        )
    except ImportError:
        try:
            from sglang.kernels.ops.quantization.awq_triton import (
                awq_dequantize_triton as awq_dequantize,
            )
        except ImportError:
            pass


class AWQLinearKernel:
    def __init__(self, quant_config: Optional[QuantizationConfig] = None):
        self.quant_config = quant_config

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        layer.qweight = torch.nn.Parameter(layer.qweight.data, requires_grad=False)
        layer.qzeros = torch.nn.Parameter(layer.qzeros.data, requires_grad=False)
        layer.scales = torch.nn.Parameter(layer.scales.data, requires_grad=False)

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        qweight = layer.qweight
        scales = layer.scales
        qzeros = layer.qzeros
        pack_factor = self.quant_config.pack_factor
        out_shape = x.shape[:-1] + (qweight.shape[-1] * pack_factor,)
        reshaped_x = x.reshape(-1, x.shape[-1])
        out = awq_dequantize(qweight, scales, qzeros)
        out = torch.matmul(reshaped_x, out)

        if bias is not None:
            out.add_(bias)
        return out.reshape(out_shape)


def _quack_w4a16_wanted(layer, quant_config) -> bool:
    """True when SGLANG_USE_QUACK_W4A16 is set; raises if this layer cannot take that path."""
    from sglang.kernels.arch import current_arch
    from sglang.srt.environ import envs

    if not envs.SGLANG_USE_QUACK_W4A16.get():
        return False
    unsupported = [
        reason
        for ok, reason in (
            (current_arch().is_sm(9, 0), "an SM90 GPU"),
            (
                layer.scales.dtype == torch.bfloat16,
                f"bf16 scales (got {layer.scales.dtype}; launch with --dtype bfloat16)",
            ),
            (
                quant_config.quant_type.size_bits == 4,
                f"4-bit weights (got {quant_config.quant_type.size_bits})",
            ),
            (quant_config.zero_point, "zero points"),
            (
                quant_config.group_size == 128,
                f"group size 128 (got {quant_config.group_size})",
            ),
        )
        if not ok
    ]
    if unsupported:
        raise ValueError(
            "SGLANG_USE_QUACK_W4A16 needs "
            + ", ".join(unsupported)
            + "; unset it to use Marlin."
        )
    return True


def _quack_w4a16_load(layer: torch.nn.Module) -> None:
    """Replace the AWQ tensors of one layer by quack int4awq weights; no Marlin copy is built.

    The quack blob and scale strip take over the ``qweight`` and ``scales`` slots, as
    the Marlin path does, so post-load staging puts them back where those tensors were
    (e.g. ``qweight`` on the host under ``--cpu-offload-gb``).
    """
    from sglang.kernels.ops.quantization.awq_quack_repack import awq_to_quack_w4a16
    from sglang.srt.runtime_context import get_exec

    device = layer.qweight.device
    blob, sf = awq_to_quack_w4a16(
        layer.qweight.data, layer.qzeros.data, layer.scales.data
    )
    # quack's weights are 1.083x the AWQ tensors, so they never fit the holes the AWQ
    # tensors leave; staging through the host frees both before the final allocation.
    blob, sf = blob.cpu(), sf.cpu()
    del layer.qweight, layer.qzeros, layer.scales
    torch.cuda.empty_cache()
    layer.qweight = torch.nn.Parameter(blob.to(device), requires_grad=False)
    layer.scales = torch.nn.Parameter(sf.to(device), requires_grad=False)
    # quack 0.6.5 shares one split-k semaphore per shape across callers: safe for the
    # serial replays of one stream, not for two micro-batches in flight together.
    layer.quack_w4_split_k_ok = not get_exec().overlap.enable_two_batch_overlap


_QUACK_W4A16_UPDATE_ERROR = (
    "Online weight updates are not supported with SGLANG_USE_QUACK_W4A16: "
    "AWQ weights are repacked into quack's layout at load (qweight / scales "
    "hold the repacked tensors and qzeros is gone). Unset it to update "
    "weights online."
)


def _repacked_on_any_rank(models, groups) -> bool:
    """Whether any of ``models`` holds a QuACK-repacked layer on any rank of ``groups``.

    Reduced over each group in turn (TP, then PP gives the whole model's ranks), on
    CPU and at load only. Each rank contributes whether it actually repacked (False
    off SM90 or with the flag unset).
    """
    used = any(
        getattr(m, "quack_w4", False) for model in models for m in model.modules()
    )
    flag = torch.tensor([int(used)], dtype=torch.int32, device="cpu")
    for group in groups:
        if group is not None and group.world_size > 1:
            torch.distributed.all_reduce(
                flag, op=torch.distributed.ReduceOp.MAX, group=group.cpu_group
            )
    return bool(flag.item())


def mark_quack_w4a16_model(
    model: torch.nn.Module, groups, quantization: Optional[str]
) -> None:
    """Reject online weight updates for a model whose AWQ weights were repacked for QuACK.

    Decided per model runner, so a bf16 draft next to a repacked AWQ target can still
    be updated. The result is shared across ``groups`` (the target's TP and PP
    groups), so a rank that holds no repacked layer rejects together with the ranks
    that do, and every rank of a TP group takes the same branch.
    """
    # Gate the collective on whether the model is quantized at all, which comes from
    # the model config and is the same on every rank. Neither the GPU nor the env
    # flag (both checked per layer by _quack_w4a16_wanted) is: a mixed pipeline, or
    # nodes launched with different environments, would leave one rank in the
    # all-reduce while its peer returned early. Any quantized label may route to
    # the AWQ kernel (awq, awq_marlin, auto-round, ...), so none is listed.
    if quantization is None:
        return
    if _repacked_on_any_rank((model,), groups):
        model._derived_weight_cache_error = _QUACK_W4A16_UPDATE_ERROR


def quack_w4a16_draft_update_error(draft_models, groups) -> Optional[str]:
    """Why a session that selects the draft must be rejected, agreed by every rank.

    The draft lives on the last pipeline stage only, so the other stages cannot see
    its marker; this shares it across ``groups`` (TP, then PP) once both models are
    loaded. Every rank must call it, with no draft models where it holds none.
    """
    if _repacked_on_any_rank(draft_models, groups):
        return _QUACK_W4A16_UPDATE_ERROR
    return None


class AWQMarlinLinearKernel:
    def __init__(self, quant_config: Optional[QuantizationConfig] = None):
        self.quant_config = quant_config

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        device = layer.qweight.device
        layer.qweight = torch.nn.Parameter(layer.qweight.data, requires_grad=False)
        layer.qzeros = torch.nn.Parameter(layer.qzeros.data, requires_grad=False)
        layer.scales = torch.nn.Parameter(layer.scales.data, requires_grad=False)

        layer.quack_w4 = _quack_w4a16_wanted(layer, self.quant_config)
        if layer.quack_w4:
            _quack_w4a16_load(layer)
            return

        layer.workspace = marlin_make_workspace(device)

        marlin_qweight = awq_marlin_repack(
            layer.qweight,
            size_k=layer.input_size_per_partition,
            size_n=layer.output_size_per_partition,
            num_bits=self.quant_config.quant_type.size_bits,
        )
        replace_parameter(layer, "qweight", marlin_qweight)

        marlin_scales = marlin_permute_scales(
            layer.scales,
            size_k=layer.input_size_per_partition,
            size_n=layer.output_size_per_partition,
            group_size=self.quant_config.group_size,
        )
        replace_parameter(layer, "scales", marlin_scales)

        marlin_zp = awq_to_marlin_zero_points(
            layer.qzeros,
            size_k=layer.num_groups,
            size_n=layer.output_size_per_partition,
            num_bits=self.quant_config.quant_type.size_bits,
        )
        replace_parameter(layer, "qzeros", marlin_zp)

        layer.g_idx = marlin_make_empty_g_idx(device)
        layer.g_idx_sort_indices = marlin_make_empty_g_idx(device)

    def apply(
        self,
        layer: torch.nn.Module,
        x: torch.Tensor,
        bias: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if layer.quack_w4:
            from sglang.kernels.ops.gemm import quack_w4a16_awq

            n = layer.output_size_per_partition
            out = quack_w4a16_awq(
                x.reshape(-1, x.shape[-1]).contiguous(),
                layer.qweight,
                layer.scales,
                n,
                layer.quack_w4_split_k_ok,
            )
            if bias is not None:
                out = out + bias
            return out.reshape(*x.shape[:-1], n)
        return apply_awq_marlin_linear(
            input=x,
            weight=layer.qweight,
            weight_scale=layer.scales,
            weight_zp=layer.qzeros,
            g_idx=layer.g_idx,
            g_idx_sort_indices=layer.g_idx_sort_indices,
            workspace=layer.workspace,
            quant_type=self.quant_config.quant_type,
            output_size_per_partition=layer.output_size_per_partition,
            input_size_per_partition=layer.input_size_per_partition,
            bias=bias,
        )


class AWQMoEKernel:
    def __init__(self, quant_config: Optional[QuantizationConfig] = None):
        self.quant_config = quant_config
        self.runner: Optional[MoeRunner] = None

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        num_experts = layer.w13_qweight.shape[0]
        device = layer.w13_qweight.device

        layer.w13_g_idx_sort_indices = torch.nn.Parameter(
            torch.empty((num_experts, 0), dtype=torch.int32, device=device),
            requires_grad=False,
        )
        layer.w2_g_idx_sort_indices = torch.nn.Parameter(
            torch.empty((num_experts, 0), dtype=torch.int32, device=device),
            requires_grad=False,
        )

        marlin_w13_qweight = awq_marlin_moe_repack(
            layer.w13_qweight,
            layer.w13_g_idx_sort_indices,
            size_k=layer.w13_qweight.shape[1],
            size_n=layer.w13_qweight.shape[2] * self.quant_config.pack_factor,
            num_bits=self.quant_config.weight_bits,
        )
        replace_parameter(layer, "w13_qweight", marlin_w13_qweight)

        marlin_w2_qweight = awq_marlin_moe_repack(
            layer.w2_qweight,
            layer.w2_g_idx_sort_indices,
            size_k=layer.w2_qweight.shape[1],
            size_n=layer.w2_qweight.shape[2] * self.quant_config.pack_factor,
            num_bits=self.quant_config.weight_bits,
        )
        replace_parameter(layer, "w2_qweight", marlin_w2_qweight)

        # w13 is (hidden_size -> 2 * intermediate_size_per_partition), so its
        # scale permutation must key off the *input* dim, not the w2 K dim.
        marlin_w13_scales = marlin_moe_permute_scales(
            s=layer.w13_scales,
            size_k=layer.hidden_size,
            size_n=layer.w13_scales.shape[2],
            group_size=self.quant_config.group_size,
        )
        replace_parameter(layer, "w13_scales", marlin_w13_scales)

        marlin_w2_scales = marlin_moe_permute_scales(
            s=layer.w2_scales,
            size_k=layer.intermediate_size_per_partition,
            size_n=layer.w2_scales.shape[2],
            group_size=self.quant_config.group_size,
        )
        replace_parameter(layer, "w2_scales", marlin_w2_scales)

        marlin_w13_zp = moe_awq_to_marlin_zero_points(
            layer.w13_qzeros,
            size_k=layer.w13_qzeros.shape[1],
            size_n=layer.w13_qzeros.shape[2] * self.quant_config.pack_factor,
            num_bits=self.quant_config.weight_bits,
        )
        replace_parameter(layer, "w13_qzeros", marlin_w13_zp)

        marlin_w2_zp = moe_awq_to_marlin_zero_points(
            layer.w2_qzeros,
            size_k=layer.w2_qzeros.shape[1],
            size_n=layer.w2_qzeros.shape[2] * self.quant_config.pack_factor,
            num_bits=self.quant_config.weight_bits,
        )
        replace_parameter(layer, "w2_qzeros", marlin_w2_zp)

    def apply(
        self,
        layer: torch.nn.Module,
        dispatch_output: StandardDispatchOutput,
    ) -> CombineInput:
        if self.runner is None:
            raise RuntimeError("moe runner is not initialized")

        quant_info = MarlinMoeQuantInfo(
            w13_qweight=layer.w13_qweight,
            w2_qweight=layer.w2_qweight,
            w13_scales=layer.w13_scales,
            w2_scales=layer.w2_scales,
            w13_g_idx_sort_indices=layer.w13_g_idx_sort_indices,
            w2_g_idx_sort_indices=layer.w2_g_idx_sort_indices,
            w13_qzeros=layer.w13_qzeros,
            w2_qzeros=layer.w2_qzeros,
            weight_bits=self.quant_config.weight_bits,
        )
        return self.runner.run(dispatch_output, quant_info)
