# Copyright 2026 Baidu ERNIE Team and The SGLang Team. All rights reserved.
#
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
from __future__ import annotations

from typing import Optional

import torch
from sglang.kernels.ops.gemm.bf16_fp32 import linear_bf16_fp32
from sglang.kernels.ops.moe.ep_moe_kernels import (
    ep_scatter,
    fused_moe_dispatch_index,
    post_reorder_deepgemm,
)
from sglang.kernels.ops.moe.ernie55_low_latency_moe_ops import (
    moe_combine_push_allreduce,
    moe_quant_g32_sfatom_scatter,
    moe_rmsnorm_situ_concat_quant,
    multi_router_topk_dispatch,
)
from sglang.kernels.ops.moe.triton_pad_expert_counts import pad_expert_counts
from sglang.srt.distributed.communication_op import tensor_model_parallel_all_reduce
from sglang.srt.environ import envs
from sglang.srt.layers.dp_attention import get_is_extend_in_batch
from sglang.srt.layers.moe.moe_runner.deep_gemm import _get_compact_all_tokens
from sglang.srt.layers.moe.token_dispatcher import StandardCombineInput
from sglang.srt.layers.quantization.ernie55_low_latency_gemm import (
    Ernie5_5LowLatencyGemm,
)
from sglang.srt.layers.quantization.halops_mxfp8 import (
    HALOPS_MODE,
    swizzle_scale_to_sfatom,
)
from sglang.srt.layers.quantization.halops_mxfp8_linear import (
    halops_w8a8_mxfp8_linear_with_fallback,
)
from sglang.srt.runtime_context import get_parallel
from sglang.srt.utils import print_info_once

_W4A8_MOE_OPS = None


def _get_w4a8_moe_ops():
    global _W4A8_MOE_OPS
    if _W4A8_MOE_OPS is None:
        try:
            import halops

            fn_fused = getattr(halops, "w4a8_group_masked_gemm_fused_act", None)
            fn_plain = getattr(halops, "w4a8_group_masked_gemm", None)
            _W4A8_MOE_OPS = (
                (fn_fused, fn_plain)
                if callable(fn_fused) and callable(fn_plain)
                else False
            )
        except Exception:
            _W4A8_MOE_OPS = False
    return _W4A8_MOE_OPS or None


class Ernie5_5LowLatencyMoE:
    """HALOps mega_ll_moe adapter for ERNIE 5.5 low-latency decode."""

    NARROW_TOKENS = 8
    CHUNK_TOKENS = 16
    MAX_TOKENS = 32
    _workspaces: tuple = ()
    _side_streams: dict = {}

    def __init__(self, moe: torch.nn.Module):
        self.moe = moe
        self.prepared = False
        self._unpair: dict = {}
        self._fc1_shared_plan: Optional[Ernie5_5LowLatencyGemm] = None
        self._fc2_shared_plan: Optional[Ernie5_5LowLatencyGemm] = None
        self._fc2_k_offset: int = 0
        self._fc2_latent_shard: int = 0
        self._fc2_shared_d: int = 0
        self._fc1_latent_dim: int = 0
        self._masked_m_buf: Optional[torch.Tensor] = None
        self._router_done: Optional[torch.cuda.Event] = None
        if not moe._shared_sharded:
            return
        from halops import get_workspace_for_moe

        if not self._workspaces:
            group = get_parallel().tp_group
            Ernie5_5LowLatencyMoE._workspaces = tuple(
                get_workspace_for_moe(
                    num_tokens,
                    group.cpu_group.group_name,
                    group.rank_in_group,
                    group.world_size,
                )
                for num_tokens in (
                    self.NARROW_TOKENS,
                    self.CHUNK_TOKENS,
                    self.CHUNK_TOKENS,
                )
            )
        if torch.cuda.is_available():
            self._router_done = torch.cuda.Event()
        shared = moe.shared_experts
        owners = {
            "experts": moe.experts,
            "shared_up": shared.gate_up_proj,
            "shared_dn": shared.down_proj,
            "fc1": moe.fc1_latent_proj,
            "fc2": moe.fc2_latent_proj,
        }
        self._q = dict.fromkeys(owners)
        for key, owner in owners.items():
            qm = owner.quant_method
            orig = qm.process_weights_after_loading

            def wrapped(layer, *a, _orig=orig, _key=key, **k):
                if _key != "experts":
                    _orig(layer, *a, **k)
                self._convert_weights(_key, layer)

            qm.process_weights_after_loading = wrapped
        moe.experts.quant_method.apply = self._apply_experts
        shared.gate_up_proj.quant_method.apply = self._apply_shared_up

    @staticmethod
    def enabled(quant_config) -> bool:
        if not envs.SGLANG_ERNIE55_LOW_LATENCY_DECODE.get():
            return False
        par = get_parallel()
        enabled = (
            getattr(quant_config, "is_fp4_experts", False)
            and par.moe_tp_size == par.tp_size
            and par.tp_size in (1, 4)
        )
        if not enabled:
            print_info_once(
                "ERNIE5.5 mega_ll_moe: stock path (needs MXFP4 experts, MoE TP == TP, "
                "and TP 1 or 4)"
            )
        return enabled

    def _convert_weights(self, key: str, layer: torch.nn.Module) -> None:
        if key == "experts":
            for name in ("w13_weight_scale_inv", "w2_weight_scale_inv"):
                scale = getattr(layer, name)
                bits = scale.data.to(torch.float32).contiguous().view(torch.int32)
                plain = ((bits >> 23) & 0xFF).to(torch.uint8)
                scale.data = swizzle_scale_to_sfatom(plain.flatten(0, -2)).view(
                    plain.shape
                )
            self._q[key] = (
                layer.w13_weight.data.view(torch.uint8),
                layer.w13_weight_scale_inv.data,
                layer.w2_weight.data.view(torch.uint8),
                layer.w2_weight_scale_inv.data,
            )
        else:
            plan = getattr(layer, Ernie5_5LowLatencyGemm.PLAN_ATTR)
            if key == "shared_up":
                delattr(layer, Ernie5_5LowLatencyGemm.PLAN_ATTR)
            self._q[key] = (layer.weight.data, plan.sfb)
        if all(q is not None for q in self._q.values()):
            self._interleave_up_weights()
            self._build_w4a8_fused_plans()
            self._operands = tuple(t for q in self._q.values() for t in q)
            self.prepared = True

    def _build_w4a8_fused_plans(self) -> None:
        if _get_w4a8_moe_ops() is None:
            return
        fc1_w, fc1_s = self._q["fc1"]
        up_w, up_s = self._q["shared_up"]
        fc2_w, fc2_s = self._q["fc2"]
        dn_w, dn_s = self._q["shared_dn"]
        if (
            fc1_w.shape[1] != up_w.shape[1]
            or fc1_w.shape[0] % 128 != 0
            or up_w.shape[0] % 128 != 0
            or fc2_w.shape[0] != dn_w.shape[0]
            or fc2_w.shape[0] % 128 != 0
        ):
            return
        tp_group = get_parallel().tp_group
        tp_size = int(tp_group.world_size)
        tp_rank = int(tp_group.rank_in_group)
        latent_dim = int(fc2_w.shape[1])
        shared_d = int(dn_w.shape[1])
        if latent_dim % (tp_size * 128) != 0 or shared_d % 128 != 0:
            return
        latent_shard = latent_dim // tp_size
        k_offset = tp_rank * latent_shard

        fc1_s_swz = swizzle_scale_to_sfatom(fc1_s)
        up_s_swz = swizzle_scale_to_sfatom(up_s)
        w1_cat = torch.cat([fc1_w, up_w], dim=0).contiguous()
        s1_cat = torch.cat([fc1_s_swz, up_s_swz], dim=0).contiguous()
        self._fc1_shared_plan = Ernie5_5LowLatencyGemm(w1_cat, s1_cat, s1_cat)
        self._fc1_latent_dim = int(fc1_w.shape[0])
        sms = (
            torch.cuda.get_device_properties(fc1_w.device).multi_processor_count
            if fc1_w.is_cuda
            else 0
        )
        self._fc1_sm_count = max(1, sms * 11 // 19) if sms > 0 else 0

        fc2_w_shard = fc2_w[:, k_offset : k_offset + latent_shard]
        fc2_s_shard = fc2_s[:, k_offset // 32 : (k_offset + latent_shard) // 32]
        w2_cat = torch.cat([fc2_w_shard, dn_w], dim=1).contiguous()
        s2_plain = torch.cat([fc2_s_shard, dn_s], dim=1).contiguous()
        s2_swz = swizzle_scale_to_sfatom(s2_plain)
        self._fc2_shared_plan = Ernie5_5LowLatencyGemm(w2_cat, s2_swz, s2_swz)
        self._fc2_k_offset = k_offset
        self._fc2_latent_shard = latent_shard
        self._fc2_shared_d = shared_d
        num_experts = int(self._q["experts"][0].shape[0])
        self._masked_m_buf = torch.zeros(
            num_experts, dtype=torch.int32, device=fc1_w.device
        )

    def _interleave_up_weights(self) -> None:
        from halops import transform_weights_for_moe

        (w13, s13, w2, s2), (up, s_up) = self._q["experts"], self._q["shared_up"]
        packed_w13, s13, packed_up, s_up = transform_weights_for_moe(
            w13, s13, up, s_up, routed_use_swizzle=True, shared_use_swizzle=False
        )
        w13.copy_(packed_w13)
        up.copy_(packed_up)
        self.moe.experts.w13_weight_scale_inv.data = s13
        self._q["experts"] = (w13, s13, w2, s2)
        self._q["shared_up"] = (up, s_up)
        orders = [
            torch.arange(w.shape[-2], device=w.device).view(-1, 1) for w in (w13, up)
        ]
        no_scale = torch.empty(0, device=w13.device)
        probe = transform_weights_for_moe(
            orders[0][None], no_scale, orders[1], no_scale
        )
        self._unpair["experts"] = probe[0].flatten().argsort()
        self._unpair["shared_up"] = probe[2].flatten().argsort()

    def should_run(self, num_tokens: int) -> bool:
        return (
            self.prepared
            and 1
            <= num_tokens
            <= min(self.MAX_TOKENS, Ernie5_5LowLatencyGemm.max_tokens())
            and not get_is_extend_in_batch()
        )

    def _run_chunk(self, hidden_states: torch.Tensor, out: torch.Tensor, ws) -> None:
        from halops import mega_ll_moe

        moe, cfg = self.moe, self.moe.config
        mega_ll_moe(
            hidden_states,
            moe.gate_weight,
            *self._operands,
            moe.latent_norm.weight,
            moe.e_score_correction_bias,
            moe.per_expert_scale,
            out,
            ws,
            moe.topk.topk_config.top_k,
            scoring_func="sigmoid",
            renormalize=bool(moe.topk.topk_config.renormalize),
            activation="situ",
            situ_beta=float(cfg.activation_situ_beta),
            situ_linear_beta=float(cfg.activation_situ_linear_beta),
            eps=float(cfg.rms_norm_eps),
            routed_use_swizzle=True,
            shared_use_swizzle=False,
            latent_use_swizzle=False,
        )

    @classmethod
    def _get_side_stream(cls, device: torch.device) -> torch.cuda.Stream:
        stream = cls._side_streams.get(device)
        if stream is None:
            stream = cls._side_streams[device] = torch.cuda.Stream(device=device)
        return stream

    def _can_run_w4a8_t32(self, m: int) -> bool:
        if m <= self.CHUNK_TOKENS or m > self.MAX_TOKENS:
            return False
        if _get_w4a8_moe_ops() is None:
            return False
        return (
            getattr(self, "_fc1_shared_plan", None) is not None
            and getattr(self, "_fc2_shared_plan", None) is not None
            and getattr(self, "_router_done", None) is not None
        )

    def can_defer_all_reduce(self, m: int) -> bool:
        """Whether this MoE call supports deferring its final TP all-reduce."""
        return self.should_run(m) and self._can_run_w4a8_t32(m)

    def _run_w4a8_t32(
        self,
        x: torch.Tensor,
        x_quant: Optional[tuple] = None,
        *,
        defer_all_reduce: bool = False,
        after_gemm2_fn=None,
    ) -> torch.Tensor:
        from halops import group_wise_quant

        w4a8_gemm1_fused, w4a8_gemm2 = _get_w4a8_moe_ops()
        moe, cfg = self.moe, self.moe.config
        m = int(x.shape[0])
        top_k = int(moe.topk.topk_config.top_k)
        renormalize = bool(moe.topk.topk_config.renormalize)
        beta = float(cfg.activation_situ_beta)
        linear_beta = float(cfg.activation_situ_linear_beta)
        eps = float(cfg.rms_norm_eps)
        w13, s13, w2, s2 = self._q["experts"]
        num_experts = int(w13.shape[0])
        inter_size = int(w13.shape[1]) // 2
        latent_size = int(w2.shape[1])
        m_max = self.MAX_TOKENS

        if x_quant is None:
            x_quant = group_wise_quant(x, mode=HALOPS_MODE, use_swizzle=True)

        main = torch.cuda.current_stream()
        side = self._get_side_stream(x.device)
        side.wait_stream(main)
        for t in x_quant:
            t.record_stream(side)

        with torch.cuda.stream(side):
            fc1_shared = self._fc1_shared_plan.run(
                x_quant, sm_count=getattr(self, "_fc1_sm_count", 0)
            )
            self._router_done.record(side)

        fc1_shared.record_stream(main)
        logits = linear_bf16_fp32(x, moe.gate_weight)
        topk_weights, topk_ids, masked_m, src2dst = multi_router_topk_dispatch(
            logits,
            moe.e_score_correction_bias,
            moe.per_expert_scale,
            top_k,
            renormalize,
            m_max,
            num_routers=2,
            masked_m=self._masked_m_buf,
        )
        main.wait_event(self._router_done)
        a1_q, a1_sf = moe_quant_g32_sfatom_scatter(
            fc1_shared,
            src2dst,
            topk_ids,
            top_k,
            num_experts,
            m_max,
            latent_dim=self._fc1_latent_dim,
            early_pdl=True,
        )
        a2_q = torch.empty(
            (num_experts * m_max, inter_size),
            dtype=torch.float8_e4m3fn,
            device=x.device,
        )
        a2_sf = torch.empty(
            (num_experts * 128, inter_size // 32),
            dtype=torch.uint8,
            device=x.device,
        )
        w4a8_gemm1_fused(
            a1_q,
            w13,
            a1_sf,
            s13,
            masked_m,
            a2_q,
            a2_sf,
            beta,
            linear_beta,
            m_max,
            next_weight=w2,
            next_sfb=s2,
        )
        down_out = torch.empty(
            (num_experts * m_max, latent_size),
            dtype=torch.bfloat16,
            device=x.device,
        )
        w4a8_gemm2(a2_q, w2, a2_sf, s2, masked_m, down_out, m_max)
        if after_gemm2_fn is not None:
            after_gemm2_fn()

        routed_latent = torch.empty(
            (m, latent_size), dtype=torch.bfloat16, device=x.device
        )
        tp_group = get_parallel().tp_group
        comm = getattr(tp_group, "ca_comm", None) if tp_group.world_size > 1 else None
        can_push = (
            comm is not None
            and not getattr(comm, "disabled", True)
            and getattr(comm, "_lease", None) is not None
        )
        if can_push:
            moe_combine_push_allreduce(
                comm,
                down_out,
                src2dst,
                topk_ids,
                topk_weights,
                routed_latent,
            )
        else:
            moe_combine_push_allreduce(
                None,
                down_out,
                src2dst,
                topk_ids,
                topk_weights,
                routed_latent,
            )
            if tp_group.world_size > 1:
                routed_latent = tensor_model_parallel_all_reduce(routed_latent)

        concat_q, concat_sf = moe_rmsnorm_situ_concat_quant(
            routed_latent,
            moe.latent_norm.weight,
            fc1_shared,
            self._fc2_k_offset,
            self._fc2_latent_shard,
            self._fc1_latent_dim,
            self._fc2_shared_d,
            eps,
            beta,
            linear_beta,
            reset_masked_m=self._masked_m_buf,
        )
        out_partial = self._fc2_shared_plan.run((concat_q, concat_sf))
        if tp_group.world_size > 1 and not defer_all_reduce:
            return tensor_model_parallel_all_reduce(out_partial)
        return out_partial

    def run(
        self,
        hidden_states: torch.Tensor,
        x_quant: Optional[tuple] = None,
        *,
        defer_all_reduce: bool = False,
        after_gemm2_fn=None,
    ) -> torch.Tensor:
        x = hidden_states.contiguous()
        m, hidden = x.shape
        if self._can_run_w4a8_t32(m):
            return self._run_w4a8_t32(
                x,
                x_quant=x_quant,
                defer_all_reduce=defer_all_reduce,
                after_gemm2_fn=after_gemm2_fn,
            )
        if after_gemm2_fn is not None:
            after_gemm2_fn()
        out = torch.empty(m, hidden, dtype=torch.bfloat16, device=x.device)
        if m <= self.CHUNK_TOKENS:
            self._run_chunk(x, out, self._workspaces[m > self.NARROW_TOKENS])
            return out
        half = (m + 1) // 2
        self._run_chunk(x[:half], out[:half], self._workspaces[1])
        ws2 = (
            self._workspaces[2]
            if (m - half) > self.NARROW_TOKENS
            else self._workspaces[0]
        )
        self._run_chunk(x[half:], out[half:], ws2)
        return out

    def _apply_experts(self, layer, dispatch_output) -> StandardCombineInput:
        x = dispatch_output.hidden_states
        topk_weights, topk_ids, _ = dispatch_output.topk_output
        w13, s13, w2, s2 = self._q["experts"]
        num_experts = w13.shape[0]
        num_tokens = topk_ids.numel()
        block_e = 64
        rows = num_experts * block_e
        if _get_compact_all_tokens(num_tokens, num_experts, block_e) > rows:
            block_e = 128
            rows = _get_compact_all_tokens(num_tokens, num_experts, block_e)
            if -(-rows // (num_experts * block_e)) % 2 == 0:
                block_e = 256
                rows = _get_compact_all_tokens(num_tokens, num_experts, block_e)
            align = num_experts * block_e
            rows = -(-rows // align) * align
        valid, _ = fused_moe_dispatch_index(topk_ids, num_experts, 1)
        packed = x.new_empty(rows, x.shape[1])
        expert_ids = torch.empty(rows, dtype=torch.int32, device=x.device)
        src2dst = torch.empty_like(topk_ids, dtype=torch.int32)
        ep_scatter(
            x,
            None,
            topk_ids,
            pad_expert_counts(valid, block_e, rows),
            valid,
            torch.empty_like(valid),
            packed,
            torch.empty(rows, 1, dtype=torch.float32, device=x.device),
            expert_ids,
            src2dst,
            expert_alignment=block_e,
        )
        gate_up = self._grouped_gemm(packed, w13, s13, expert_ids.clamp_min_(0))
        act = self.moe.shared_experts.act_fn(
            gate_up.index_select(1, self._unpair["experts"])
        )
        out = torch.empty_like(x)
        post_reorder_deepgemm(
            self._grouped_gemm(act, w2, s2, expert_ids),
            out,
            src2dst,
            topk_ids,
            topk_weights,
            topk_ids.shape[1],
            x.shape[0],
            x.shape[1],
            layer.moe_runner_config.routed_scaling_factor or 1.0,
        )
        return StandardCombineInput(hidden_states=out)

    def _apply_shared_up(self, layer, x, bias=None) -> torch.Tensor:
        out = halops_w8a8_mxfp8_linear_with_fallback(
            x, layer.weight, self._q["shared_up"][1]
        )
        return out.index_select(-1, self._unpair["shared_up"])

    @staticmethod
    def _grouped_gemm(x, weight, scale, expert_ids) -> torch.Tensor:
        from halops import group_contiguous_gemm, group_wise_quant

        q, sfa = group_wise_quant(x, mode=HALOPS_MODE, use_swizzle=True)
        out = x.new_empty(x.shape[0], weight.shape[1])
        group_contiguous_gemm(q, weight, sfa, scale, expert_ids, out, mode="w4a8-mxfp4")
        return out
