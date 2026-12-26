"""Opt-in DualCol layout for BF16 activations and packed MXFP4 experts."""

import torch
from torch.nn import Parameter

from sglang.srt.layers.quantization.mxfp4_humming_moe import Mxfp4HummingMoEMethod


class Mxfp4DualColMethod(Mxfp4HummingMoEMethod):
    # The loader must keep FC1 in [up; gate] order.
    load_up_proj_weight_first = True
    fuse_routed_scaling_factor_in_topk = True

    def create_moe_runner(self, layer, moe_runner_config):
        config = moe_runner_config
        if (
            config.activation != "silu"
            or not config.is_gated
            or config.params_dtype != torch.bfloat16
            or config.apply_router_weight_on_input
            or config.no_combine
            or config.no_combine_rows
            or config.silu_mul_keep_fp32
            or config.paged_expert_info is not None
            or any(
                value is not None
                for value in (
                    config.gemm1_alpha,
                    config.gemm1_beta,
                    config.gemm1_clamp_limit,
                )
            )
        ):
            raise ValueError(
                "DualCol supports BF16 gated SiLU with output routing weights"
            )
        self.moe_runner_config = config
        # FusedMoE and model capability checks require the native runner interface.
        super().create_moe_runner(layer, config)

    def create_weights(
        self,
        layer,
        num_experts,
        hidden_size,
        intermediate_size_per_partition,
        params_dtype,
        **attrs,
    ):
        if layer.moe_ep_size != 1:
            raise ValueError("DualCol requires replicated experts (EP1)")
        if params_dtype != torch.bfloat16 or attrs.get("with_bias", False):
            raise ValueError("DualCol requires bias-free experts and BF16 activations")
        if (
            hidden_size % layer.moe_tp_size
            or (hidden_size // layer.moe_tp_size) % 8
            or hidden_size % 32
            or intermediate_size_per_partition % 32
        ):
            raise ValueError(
                "DualCol requires aligned, evenly partitioned hidden/intermediate sizes"
            )
        self._fp8.create_weights(
            layer,
            num_experts,
            hidden_size,
            intermediate_size_per_partition,
            params_dtype,
            fp4_scale_dtype=torch.float8_e8m0fnu,
            **attrs,
        )
        layer._experimental_dualcol = True
        h = hidden_size // layer.moe_tp_size
        i = intermediate_size_per_partition * layer.moe_tp_size
        for name, shape in [
            ("w2_weight", (num_experts, h, i // 2)),
            ("w2_weight_scale_inv", (num_experts, h, i // 32)),
        ]:
            old = getattr(layer, name)
            p = Parameter(
                torch.empty(shape, dtype=old.dtype, device=old.device),
                requires_grad=False,
            )
            p.__dict__.update(old.__dict__)
            setattr(layer, name, p)

    def process_weights_after_loading(self, layer):
        from sglang.srt.layers.moe.dualcol import (
            HummingProjection,
            prepare_fused_gather,
        )

        layer.dualcol_projections = torch.nn.ModuleList()
        for name in ("w13", "w2"):
            layer.dualcol_projections.append(
                HummingProjection(
                    getattr(layer, name + "_weight"),
                    getattr(layer, name + "_weight_scale_inv"),
                )
            )
            # Install and release FC1 before preparing FC2.
            delattr(layer, name + "_weight")
            delattr(layer, name + "_weight_scale_inv")
            torch.cuda.empty_cache()
        layer._dsv4_mxfp4_backend = "experimental_dualcol_humming_w4a16"
        self.fused_gather = prepare_fused_gather(
            layer.dualcol_projections[0].output_size // 2,
        )

    def apply(self, layer, dispatch_output):
        from sglang.srt.layers.moe.dualcol import dualcol_moe
        from sglang.srt.layers.moe.token_dispatcher.standard import StandardCombineInput
        from sglang.srt.layers.moe.topk import TopKOutputChecker
        from sglang.srt.runtime_context import get_parallel

        topk = dispatch_output.topk_output
        if TopKOutputChecker.format_is_bypassed(topk):
            topk = topk.to_standard()
        if dispatch_output.hidden_states_scale is not None:
            raise ValueError("DualCol W4A16 requires BF16 dispatch")
        y = dualcol_moe(
            dispatch_output.hidden_states,
            topk.topk_ids,
            topk.topk_weights,
            layer.dualcol_projections,
            get_parallel().moe_tp_group.device_group,
            layer.moe_tp_size,
            self.moe_runner_config.swiglu_limit,
            self.fused_gather,
        )
        return StandardCombineInput(y)
