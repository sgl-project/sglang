"""Ascend 950 MegaMoE inputs for a replicated MXFP8 shared MLP."""

from dataclasses import dataclass

import torch

from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_buffer, get_forward


@dataclass
class MegaMoEForward:
    # None keeps the separate shared MLP when only fast preparation is enabled.
    shared_args: dict | None
    fast_prep: bool
    padding: torch.Tensor | None = None
    valid_ids: torch.Tensor | None = None

    def mask_weights(self, weights, count):
        size, device = weights.shape[0], weights.device
        # Bucket by powers of two so variable prefill lengths cannot retain
        # an arange for every distinct batch size.
        capacity = 1 << (max(1, size) - 1).bit_length()
        rows = get_buffer(
            f"npu_mega_moe_rows_{device}_{capacity}",
            lambda: torch.arange(capacity, dtype=torch.int32, device=device),
        )
        self.padding = (rows[:size] >= count)[:, None]
        weights.masked_fill_(self.padding, 0)
        return self.padding

    def prepare_inputs(self, x, ids, weights):
        # Built-in NPU TopK returns distinct valid IDs even on padding. Keep
        # those IDs distributed instead of directing all padding to experts 0..K.
        # Zero routing weights alone cannot suppress the unweighted shared MLP.
        if self.padding is not None:
            x = x.masked_fill(self.padding, 0)
        return x.contiguous(), ids.int().contiguous(), weights.float().contiguous(), None


def shared_expert_args(shared, config, format_cast):
    """Restore [1, N, K] weights and [1, N, K/64, 2] paired E8M0 scales.

    Keep the linear views for unfused calls. Apply the routed path's NZ
    conversion so both sets of weights use the same format.
    """
    gate_up, down = shared.gate_up_proj, shared.down_proj
    # The MXFP8 loader replaces the Parameters when reloading a checkpoint.
    # Invalidate the packed copy if it replaces either weight or scale.
    sources = (
        gate_up.weight,
        getattr(gate_up, "weight_scale_inv", None),
        down.weight,
        getattr(down, "weight_scale_inv", None),
    )
    cached = getattr(shared, "_mega_moe_cache", None)
    if cached is not None and all(a is b for a, b in zip(sources, cached[0])):
        return cached[1]

    hidden = config.hidden_size
    inter = config.intermediate_size_per_partition
    args = {}
    projections = ((gate_up, 2 * inter, hidden), (down, hidden, inter))
    for i, (proj, n, k) in enumerate(projections, 1):
        weight = proj.weight
        scale = getattr(proj, "weight_scale_inv", None)
        if (
            proj.bias is not None
            or weight is None
            or weight.dtype != torch.float8_e4m3fn
            or weight.shape != (k, n)
            or k % 64
            or scale is None
            or scale.dtype not in (torch.uint8, torch.float8_e8m0fnu)
            or scale.shape != (k // 64, n, 2)
            or scale.device != weight.device
        ):
            raise ValueError(f"Incompatible MegaMoE shared MXFP8 projection {i}")
        w = weight.T.unsqueeze(0)
        sf = scale.transpose(0, 1).unsqueeze(0)
        if not w.is_contiguous() or not sf.is_contiguous():
            raise ValueError(f"Expected transposed shared MXFP8 projection {i}")
        args[f"shared_l{i}_weights"] = [format_cast(w)]
        args[f"shared_l{i}_weights_sf"] = [sf.view(torch.float8_e8m0fnu)]
    shared._mega_moe_cache = (sources, args)
    return args


def try_mega_moe_forward(moe, hidden_states, forward_batch) -> torch.Tensor | None:
    """Return None to use the model's normal dispatch and shared MLP."""
    if torch.compiler.is_compiling():
        return None
    shared_enabled = envs.SGLANG_ENABLE_NPU_MEGA_MOE_SHARED.get()
    fast_prep = envs.SGLANG_NPU_MEGA_MOE_FAST_PREP.get()
    if (
        not (shared_enabled or fast_prep)
        or getattr(moe.config, "model_type", None) != "glm5_next_text"
        or moe.is_nextn
        or moe.is_hash
        or moe._fuse_shared_experts_inside_sbo
        or not moe._shared_expert_tp1
        or moe.n_shared_experts != 1
    ):
        return None

    # Match the dispatcher's batch-wide phase, including ranks with no rows.
    layer = moe.experts
    ops = layer.dispatcher.moe_ascend_ops_config
    mode = ops.prefill if get_forward().is_extend_in_batch else ops.decode
    if mode != "fused_op":
        return None

    from sglang.srt.hardware_backend.npu.quantization.moe_methods import (
        NPUMXFP8MoEMethod,
    )
    from sglang.srt.hardware_backend.npu.utils import is_npu_arch35, npu_format_cast
    from sglang.srt.layers.moe.topk import routing_simulation_enabled
    from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.context import (
        is_in_breakable_cuda_graph,
    )
    from sglang.srt.model_executor.runner_backend_utils.tc_piecewise_cuda_graph import (
        is_in_tc_piecewise_cuda_graph,
    )
    from sglang.srt.model_executor.runner_utils.prefill_graph import (
        is_in_prefill_graph_scope,
    )

    router = moe.topk.topk_config
    if (
        is_in_prefill_graph_scope()
        or is_in_tc_piecewise_cuda_graph()
        or is_in_breakable_cuda_graph()
        or not is_npu_arch35()
        or not isinstance(layer.w13_kernel, NPUMXFP8MoEMethod)
        or not isinstance(layer.w2_kernel, NPUMXFP8MoEMethod)
        or router.scoring_func != "sigmoid"
        or router.custom_routing_function is not None
        or router.num_shared_topk_slots
        or routing_simulation_enabled()
    ):
        return None

    args = None
    if shared_enabled:
        config = layer.moe_runner_config
        shared = moe.shared_experts
        if (
            config.activation != "silu"
            or config.gemm1_clamp_limit is not None
            or shared.swiglu_limit != config.swiglu_limit
        ):
            raise ValueError("MegaMoE requires matching routed and shared SwiGLU")
        args = shared_expert_args(shared, config, npu_format_cast)

    with get_forward().scoped(npu_mega_moe_forward=MegaMoEForward(args, fast_prep)):
        if not shared_enabled:
            return moe.forward_deepep(hidden_states, forward_batch)

        # Native combine includes the shared MLP. Do not launch its side stream
        # or scale the combined output a second time.
        if hidden_states.shape[0]:
            logits = moe.gate(hidden_states, forward_batch=forward_batch)
            topk = moe.topk(hidden_states, logits)
        else:
            topk = moe.topk.empty_topk_output(hidden_states.device)
        return moe.experts(hidden_states=hidden_states, topk_output=topk)
