"""Unit tests for MuseSpark1xMoE DP-attention local projection, NVFP4 gather, and RS."""

import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.nn as nn

from sglang.srt.layers.muse_spark import muse_spark_dp_comm as dp_comm
from sglang.srt.models import muse_spark as ms
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=12, stage="base-a", runner_config="cpu")


def _pack_topk_ids(topk_ids: torch.Tensor, topk_scores: torch.Tensor) -> torch.Tensor:
    weight_bits = topk_scores.to(torch.bfloat16).view(torch.uint16).to(torch.int32)
    return (topk_ids.to(torch.int32) << 16) | weight_bits


class _FakePaddingMode:
    def __init__(self, max_len: bool):
        self._max_len = max_len

    def is_max_len(self) -> bool:
        return self._max_len


class _FakeRouter(nn.Module):
    def __init__(self, hidden_size: int, num_experts: int):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(num_experts, hidden_size) * 0.05)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.float() @ self.weight.t()


class _FakeRoutingOp:
    def __init__(self, expert_bias: torch.Tensor, route_scale: float = 1.0):
        self.expert_bias = expert_bias
        self.route_scale = route_scale

    def __call__(
        self,
        _hidden_states,
        router_logits: torch.Tensor,
        topk: int,
        renormalize: bool,
        want_packed: bool = False,
    ):
        assert renormalize
        scores = torch.sigmoid(router_logits.float())
        _, topk_ids = torch.topk(scores + self.expert_bias, topk, dim=-1)
        topk_ids = topk_ids.to(torch.int32)
        topk_scores = scores.gather(1, topk_ids.long())
        topk_scores = (
            topk_scores / topk_scores.sum(dim=-1, keepdim=True) * self.route_scale
        )
        packed = _pack_topk_ids(topk_ids, topk_scores)
        if want_packed:
            return topk_scores, topk_ids, packed
        return topk_scores, topk_ids


class _FakeLinear(nn.Module):
    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.weight = nn.Parameter(
            (torch.randn(out_features, in_features) * 0.05).to(torch.bfloat16)
        )

    def forward(self, x: torch.Tensor):
        return (x @ self.weight.t(), None)


class _DummyMuseSpark1xMoE(ms.MuseSpark1xMoE):
    """Minimal MuseSpark1xMoE subclass exercising _forward_dp_attention on CPU."""

    def __init__(
        self,
        *,
        hidden_size: int,
        expert_hidden_size: int,
        num_experts: int,
        top_k: int,
        tp_size: int,
        packed_only: bool,
        with_proj: bool = True,
    ):
        nn.Module.__init__(self)
        self.layer_idx = 1
        self.hidden_size = hidden_size
        self.expert_hidden_size = expert_hidden_size
        self.num_experts = num_experts
        self.top_k = top_k
        self.tp_size = tp_size
        self.moe_tp_size = 1
        self.nvfp4_checkpoint = packed_only
        self.router_in_fp32 = True
        self.pre_expert_norm = None
        self.side_stream = None
        self.experts = SimpleNamespace(
            use_marlin=not packed_only, use_trtllm=packed_only
        )
        self.pre_expert_proj = (
            _FakeLinear(hidden_size, expert_hidden_size) if with_proj else None
        )
        self.post_expert_proj = (
            _FakeLinear(expert_hidden_size, hidden_size) if with_proj else None
        )
        self.gate = _FakeRouter(hidden_size, num_experts)
        self._fake_routing = _FakeRoutingOp(torch.randn(num_experts) * 0.02)
        self.expert_weights = (
            torch.randn(num_experts, expert_hidden_size, expert_hidden_size).to(
                torch.bfloat16
            )
            * 0.05
        )
        self.rank_id = 0
        self.packed_only_override = packed_only

    def _routing_op(self):
        return self._fake_routing

    def _run_local_experts(
        self,
        expert_input: torch.Tensor,
        topk_scores: torch.Tensor,
        topk_ids: torch.Tensor,
        *,
        prepared_input=None,
        packed_topk_ids=None,
        pre_normed: bool = False,
        ar_workspace=None,
    ) -> torch.Tensor:
        del prepared_input, pre_normed, ar_workspace
        num_tokens = expert_input.shape[0]
        out = torch.zeros(
            (num_tokens, self.expert_hidden_size),
            dtype=expert_input.dtype,
            device=expert_input.device,
        )
        experts_per_rank = self.num_experts // self.tp_size
        start_e = self.rank_id * experts_per_rank
        end_e = start_e + experts_per_rank

        if self.packed_only_override:
            assert packed_topk_ids is not None
            ids = packed_topk_ids >> 16
            weights = (
                (packed_topk_ids & 0xFFFF)
                .to(torch.uint16)
                .view(torch.bfloat16)
                .float()
            )
        else:
            ids = topk_ids
            weights = topk_scores.float()

        for tok in range(num_tokens):
            acc = torch.zeros(self.expert_hidden_size, dtype=torch.float32)
            x = expert_input[tok].float()
            for slot in range(self.top_k):
                eid = int(ids[tok, slot].item())
                if start_e <= eid < end_e:
                    w = float(weights[tok, slot].item())
                    acc += w * (x @ self.expert_weights[eid].float().t())
            out[tok] = acc.to(expert_input.dtype)
        return out


class TestMuseSparkDpAttentionCpu(CustomTestCase):
    def _run_simulated_dp(
        self,
        *,
        sizes: list[int],
        is_max_len: bool,
        packed_only: bool,
        with_proj: bool = True,
        pass_router_input: bool = False,
    ):
        torch.manual_seed(42)
        dp_size = len(sizes)
        hidden_size = 64
        expert_hidden_size = 32 if with_proj else 64
        num_experts = 16
        top_k = 4

        moe = _DummyMuseSpark1xMoE(
            hidden_size=hidden_size,
            expert_hidden_size=expert_hidden_size,
            num_experts=num_experts,
            top_k=top_k,
            tp_size=dp_size,
            packed_only=packed_only,
            with_proj=with_proj,
        )
        local_inputs = [
            torch.randn((sz, hidden_size), dtype=torch.bfloat16) for sz in sizes
        ]
        global_input = torch.cat(local_inputs, dim=0)
        global_len = global_input.shape[0]
        offsets = []
        cursor = 0
        for sz in sizes:
            offsets.append((cursor, cursor + sz))
            cursor += sz

        # Reference: global gather -> proj/router/experts -> AR -> post_proj -> scatter
        ref_pre = (
            global_input
            if moe.pre_expert_proj is None
            else moe.pre_expert_proj(global_input)[0]
        )
        ref_logits = moe.gate(global_input.float())
        ref_scores, ref_ids, ref_packed = moe._routing_op()(
            None, ref_logits, top_k, True, want_packed=True
        )
        ref_partials = []
        for rank in range(dp_size):
            moe.rank_id = rank
            ref_partials.append(
                moe._run_local_experts(
                    ref_pre, ref_scores, ref_ids, packed_topk_ids=ref_packed
                )
            )
        ref_reduced = sum(ref_partials)
        ref_post = (
            ref_reduced
            if moe.post_expert_proj is None
            else moe.post_expert_proj(ref_reduced)[0]
        )
        ref_locals = [ref_post[s:e] for s, e in offsets]

        # Test new _forward_dp_attention by simulating the 2 collective stages.
        # Stage 1: local proj + route -> gather across ranks.
        gathered_act = [None] * dp_size
        gathered_rt = [None] * dp_size
        for rank in range(dp_size):
            x = local_inputs[rank]
            if x.shape[0] == 0:
                act = x.new_empty((0, expert_hidden_size))
                sc = torch.empty((0, top_k), dtype=torch.float32)
                ids = torch.empty((0, top_k), dtype=torch.int32)
                pk = torch.empty((0, top_k), dtype=torch.int32)
            else:
                act = (
                    x.contiguous()
                    if moe.pre_expert_proj is None
                    else moe.pre_expert_proj(x)[0].contiguous()
                )
                r_in = x.float()
                sc, ids, pk = moe._routing_op()(
                    None, moe.gate(r_in), top_k, True, want_packed=True
                )
            gathered_act[rank] = act
            gathered_rt[rank] = dp_comm.pack_routing(
                sc, ids, pk, packed_only=packed_only
            )

        global_act_all = torch.cat(gathered_act, dim=0)
        global_rt_all = torch.cat(gathered_rt, dim=0)

        # Stage 2: run local experts on every rank -> collect partials -> RS.
        rank_expert_outputs = []
        for rank in range(dp_size):
            moe.rank_id = rank
            if packed_only:
                pk_g = global_rt_all
                ids_g = global_rt_all
                sc_g = global_rt_all.view(torch.float32)
            else:
                ids_g = global_rt_all[:, :top_k].contiguous()
                sc_g = (
                    global_rt_all[:, top_k : 2 * top_k]
                    .contiguous()
                    .view(torch.float32)
                )
                pk_g = global_rt_all[:, 2 * top_k :].contiguous()
            rank_expert_outputs.append(
                moe._run_local_experts(
                    global_act_all, sc_g, ids_g, packed_topk_ids=pk_g
                )
            )
        reduced_all = sum(rank_expert_outputs)

        # Verify _forward_dp_attention end-to-end with mocked collectives per rank.
        for rank in range(dp_size):
            moe.rank_id = rank
            start, end = offsets[rank]
            local_len = sizes[rank]
            forward_batch = SimpleNamespace(
                dp_padding_mode=_FakePaddingMode(is_max_len)
            )
            fake_tp_group = SimpleNamespace(
                ca_comm=None,
                get_available_pynccl_comm=lambda: None,
            )
            fake_parallel = SimpleNamespace(
                tp_group=fake_tp_group,
                tp_size=dp_size,
                tp_rank=rank,
                attn_dp_size=dp_size,
                attn_tp_size=1,
                attn_cp_size=1,
            )

            def fake_dp_gather_replicate(global_buf, local_buf, _fb):
                if global_buf.dtype == torch.bfloat16:
                    global_buf.copy_(global_act_all)
                else:
                    global_buf.copy_(global_rt_all)

            def fake_dp_rs(local_buf, _global_buf):
                local_buf.copy_(reduced_all[start:end])

            def fake_tp_ar(_tensor):
                return reduced_all.clone()

            def fake_dp_scatter(local_buf, global_buf, _fb):
                local_buf.copy_(global_buf[start:end])

            def fake_get_local_dp_buffer(_group, hidden_size=None):
                h = hidden_size if hidden_size is not None else moe.hidden_size
                return torch.empty((local_len, h), dtype=torch.bfloat16)

            with (
                patch.object(ms, "_is_cpu", True),
                patch.object(dp_comm, "_is_cpu", False),
                patch.object(dp_comm, "get_dp_mnnvl_lease", return_value=None),
                patch.object(ms, "get_parallel", return_value=fake_parallel),
                patch.object(ms, "get_global_dp_buffer_len", return_value=global_len),
                patch.object(ms, "get_local_dp_buffer_len", return_value=local_len),
                patch.object(dp_comm, "is_dp_max_padding", return_value=is_max_len),
                patch.object(dp_comm, "world_dp_gather_enabled", return_value=False),
                patch.object(dp_comm, "can_use_dp_reduce_scatter", return_value=True),
                patch.object(
                    dp_comm, "dp_gather_replicate", side_effect=fake_dp_gather_replicate
                ),
                patch.object(
                    dp_comm, "dp_reduce_scatter_tensor", side_effect=fake_dp_rs
                ),
                patch.object(
                    dp_comm, "tensor_model_parallel_all_reduce", side_effect=fake_tp_ar
                ),
                patch.object(dp_comm, "dp_scatter", side_effect=fake_dp_scatter),
                patch.object(
                    dp_comm, "get_local_dp_buffer", side_effect=fake_get_local_dp_buffer
                ),
                patch.object(ms, "get_global_experts_capturer", return_value=None),
            ):
                r_in = local_inputs[rank].float() if pass_router_input else None
                out = moe._forward_dp_attention(
                    local_inputs[rank], forward_batch, router_input=r_in
                )
            self.assertEqual(out.shape, ref_locals[rank].shape)
            torch.testing.assert_close(out, ref_locals[rank], atol=0.0, rtol=0.0)

    def test_max_len_packed_only_exact_parity(self):
        self._run_simulated_dp(
            sizes=[5, 5, 5, 5], is_max_len=True, packed_only=True, with_proj=True
        )

    def test_max_len_full_routing_exact_parity(self):
        self._run_simulated_dp(
            sizes=[7, 7, 7, 7],
            is_max_len=True,
            packed_only=False,
            with_proj=True,
            pass_router_input=True,
        )

    def test_sum_len_uneven_and_idle_rank_exact_parity(self):
        self._run_simulated_dp(
            sizes=[6, 0, 11, 3], is_max_len=False, packed_only=True, with_proj=True
        )

    def test_no_proj_exact_parity(self):
        self._run_simulated_dp(
            sizes=[4, 4, 4, 4], is_max_len=True, packed_only=False, with_proj=False
        )


if __name__ == "__main__":
    unittest.main()
