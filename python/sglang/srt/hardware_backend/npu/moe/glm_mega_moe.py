"""GLM-5.3's local shared FFN and routed experts in the 261205 Ascend kernel."""
import os
from pathlib import Path

import torch
import torch.distributed as dist
import torch.nn.functional as F

from sglang.srt.hardware_backend.npu.moe.mega_moe import _prepare_inputs
from sglang.srt.layers.cp.interleave import is_interleave_extend
from sglang.srt.layers.moe.utils import get_moe_a2a_backend
from sglang.srt.layers.quantization.modelslim.schemes.modelslim_mxfp8 import (
    ModelSlimMXFP8Scheme,
)
from sglang.srt.layers.quantization.modelslim.schemes.modelslim_mxfp8_moe import (
    ModelSlimMXFP8MoEScheme,
)
from sglang.srt.models.deepseek_v2 import DeepseekV2MoE
from sglang.srt.runtime_context import (
    get_buffer,
    get_parallel,
    get_schedule,
    max_prefill_buffer_tokens,
    max_speculative_num_draft_tokens,
)


BUFFER_NAME = "glm_mega_moe"


class GlmAscendMegaMoE(DeepseekV2MoE):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        cfg = self.config
        parallel = get_parallel()
        if not (
            get_moe_a2a_backend().is_ascend_ops()
            and self.tp_size == self.moe_ep_size >= 2
            and parallel.attn_dp_size == 1
            and cfg.swiglu_limit == 10.0
            and cfg.n_shared_experts == 1
            and self.shared_experts is not None
            and self.num_fused_shared_experts == 0
            and self.experts.num_local_experts * self.moe_ep_size == cfg.n_routed_experts
        ):
            raise ValueError("GLM MegaMoe requires TP=EP>=2, DP1, one replicated shared expert and SwiGLU limit 10")
        self.coordinator = parallel.moe_ep_group
        self.ep_matches_attn_cp = (
            parallel.attn_cp_size == self.moe_ep_size
            and self.coordinator.ranks == parallel.attn_cp_group.ranks
        )
        gate_up = self.shared_experts.gate_up_proj
        down = self.shared_experts.down_proj
        if not all(isinstance(s, ModelSlimMXFP8MoEScheme) for s in (
            self.experts.w13_scheme, self.experts.w2_scheme
        )) or not all(isinstance(p.scheme, ModelSlimMXFP8Scheme) for p in (gate_up, down)):
            raise ValueError("GLM MegaMoe requires ModelSlim MXFP8 for routed and shared experts")
        h, i, e = cfg.hidden_size, cfg.moe_intermediate_size, self.experts.num_local_experts
        for module, name, shape in (
            (self.experts, "w13_weight", (e, 2 * i, h)),
            (self.experts, "w2_weight", (e, h, i)),
            (gate_up, "weight", (2 * i, h)),
            (down, "weight", (h, i)),
        ):
            weight = getattr(module, name)
            scale = getattr(module, name + "_scale")
            if (weight.dtype != torch.float8_e4m3fn or weight.shape != shape
                    or scale.dtype != torch.uint8 or shape[-1] % 64
                    or scale.shape != (*shape[:-1], shape[-1] // 32)):
                raise ValueError(f"Unexpected checkpoint layout for MegaMoe {name}: {weight.shape}, {scale.shape}")
            module.use_glm_mega_moe_nd = True

        from npu_ops_transformer.ops.comm_context import comm_context_op_builder
        from npu_ops_transformer.ops.mega_moe import get_symm_buffer_for_mega_moe

        group = self.coordinator.device_group
        buffers = get_buffer(BUFFER_NAME, dict)
        if group not in buffers:
            if not any(
                (Path(path) / "glm_swiglu_limit_10.sha256").is_file()
                for path in os.environ.get("ASCEND_CUSTOM_OPP_PATH", "").split(os.pathsep)
                if path
            ):
                raise RuntimeError("Load the GLM limit-10 MegaMoe vendor with ottxTool/950pr/common/env.sh")
            group._get_backend(torch.device("npu")).get_hccl_comm_name(
                dist.get_rank(group), init_comm=True
            )
            comm_context_op_builder.load()
            dist.barrier(group=group)
            torch.npu.synchronize()
            schedule = get_schedule()
            # Register one context for the largest forward, including MTP verification.
            capacity = max(
                max_prefill_buffer_tokens(),
                schedule.max_prefill_tokens or 0,
                (schedule.max_running_requests or 0)
                * (max_speculative_num_draft_tokens() or 1),
            )
            buffers[group] = get_symm_buffer_for_mega_moe(
                group, cfg.n_routed_experts, capacity, self.top_k, h, i,
                dispatch_quant_mode=4, dispatch_quant_out_dtype=24,
            )
            dist.barrier(group=group)
            torch.npu.synchronize()
        self.sym_buffer = buffers[group]
        self.stage_timer = None
        if os.environ.get("SGLANG_GLM_MEGA_MOE_TIMER_DIR"):
            from .glm_mega_moe_timer import reserve_timer

            self.stage_timer = reserve_timer

    @staticmethod
    def _weight_args(module, name, shared=False):
        weight = getattr(module, name)
        scale = getattr(module, name + "_scale")
        scale = scale.view(torch.float8_e8m0fnu).unflatten(-1, (-1, 2))
        if shared:
            weight, scale = weight.unsqueeze(0), scale.unsqueeze(0)
        return [weight], [scale]

    def forward(self, hidden_states, forward_batch, gemm_output_zero_allocator=None):
        from npu_ops_transformer.ops.mega_moe import mega_moe

        rows = hidden_states.size(0)
        interleave = forward_batch is not None and is_interleave_extend(forward_batch)
        meta = forward_batch.attn_cp_metadata if interleave else None
        row_count_work = None
        if interleave and self.ep_matches_attn_cp and meta.per_rank_logical_token is not None:
            # Padded interleave metadata describes the physical rows on every EP rank.
            # All ranks select this branch from the same topology and batch metadata.
            common_rows = max(meta.per_rank_actual_token)
            if rows > common_rows:
                raise ValueError(f"MegaMoe received {rows} rows beyond the CP extent {common_rows}")
        else:
            count = torch.tensor(rows, dtype=torch.int64, device="cpu")
            row_count_work = dist.all_reduce(
                count, op=dist.ReduceOp.MAX, group=self.coordinator.cpu_group, async_op=True
            )
        w1, s1 = self._weight_args(self.experts, "w13_weight")
        w2, s2 = self._weight_args(self.experts, "w2_weight")
        sw1, ss1 = self._weight_args(self.shared_experts.gate_up_proj, "weight", True)
        sw2, ss2 = self._weight_args(self.shared_experts.down_proj, "weight", True)
        if row_count_work is not None:
            row_count_work.wait()
            common_rows = count.item()
        if not common_rows:
            return hidden_states
        if common_rows > self.sym_buffer.num_max_tokens_per_rank:
            raise ValueError(
                f"MegaMoe received {common_rows} rows per rank, exceeding the "
                f"registered capacity {self.sym_buffer.num_max_tokens_per_rank}"
            )
        if rows:
            logits = self.gate(hidden_states, forward_batch=forward_batch)
            if interleave:
                # The fused input kernel zeros the padded weights using the same CP bound.
                routing = self.topk(hidden_states, logits, mask_padded_weights=False)
            else:
                routing = self.topk(hidden_states, logits)
        else:
            routing = self.topk.empty_topk_output(hidden_states.device)
        weights = routing.topk_weights
        scale = (
            1.0 if self.topk.topk_config.apply_routed_scaling_factor_on_output
            else self.routed_scaling_factor
        )
        if interleave:
            # Interleave CP owns a contiguous prefix of real rows on each EP rank.
            # The shared expert also consumes x, so padded x rows must be zero.
            lengths = meta.per_rank_logical_token or meta.per_rank_actual_token
            live = lengths[get_parallel().attn_cp_rank]
            if not 0 <= live <= rows:
                raise ValueError(f"Invalid interleave MoE prefix: {live} live rows for {rows} inputs")
            from .glm_mega_moe_inputs import prepare_glm_moe_inputs

            x, ids, weights = prepare_glm_moe_inputs(
                hidden_states, routing.topk_ids, weights, live, common_rows, scale
            )
        else:
            if scale != 1.0:
                weights = weights * scale
            x, ids, weights, _ = _prepare_inputs(
                hidden_states, routing.topk_ids, weights, common_rows, True
            )
            pad = common_rows - x.size(0)
            if pad:
                x = F.pad(x, (0, 0, 0, pad))
                dummy = torch.arange(self.top_k, dtype=ids.dtype, device=ids.device)
                ids = torch.cat((ids, dummy.expand(pad, -1)))
                weights = F.pad(weights, (0, 0, 0, pad))
            weights = weights.to(torch.bfloat16)
        timer = None
        if getattr(self, "stage_timer", None) is not None:
            timer = self.stage_timer(self.layer_id, 0, common_rows, x.device)
        out, _ = mega_moe(
            x, ids, weights, w1, w2, self.sym_buffer,
            timer=timer, l1_weights_sf=s1, l2_weights_sf=s2, l1_weights_shared=sw1,
            l2_weights_shared=sw2, l1_weights_shared_sf=ss1, l2_weights_shared_sf=ss2,
        )
        return out[:rows]
