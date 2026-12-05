"""Shared-expert layout regression: DWDP owns local tokens, not TP partials."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from sglang.srt.layers import linear
from sglang.srt.models import qwen2_moe as qwen
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=8, suite="base-a-test-cpu")


class _Experts(nn.Module):
    def __init__(self, **kwargs):
        super().__init__()
        self.runner_backend = None
        self.routing_method_type = kwargs["routing_method_type"]


class _TopK(nn.Module):
    def __init__(self, **kwargs):
        super().__init__()

    def bind_runner_backend(self, *args, **kwargs):
        pass


class _Backend:
    def __init__(self, name):
        self.name = name

    def __getattr__(self, name):
        if name.startswith("is_"):
            return lambda: name[3:] == self.name
        raise AttributeError(name)


class TestQwenDwdpSharedExpert(CustomTestCase):
    def _build(self, *, backend="none", dwdp_size=1, rank=0):
        parallel = SimpleNamespace(
            tp_size=8,
            tp_rank=rank,
            tp_group=None,
            attn_tp_size=1,
            attn_tp_rank=0,
            attn_tp_group=None,
            moe_ep_size=8,
            moe_dense_tp_size=1,
            dwdp_size=dwdp_size,
        )
        config = SimpleNamespace(
            hidden_size=16,
            moe_intermediate_size=8,
            shared_expert_intermediate_size=8,
            hidden_act="silu",
            num_experts=256,
            num_experts_per_tok=8,
            norm_topk_prob=True,
            model_type="qwen3_5_moe_text",
        )
        execution = SimpleNamespace(moe=SimpleNamespace(ep_num_redundant_experts=0))
        with (
            patch.object(qwen, "get_parallel", return_value=parallel),
            patch.object(linear, "get_parallel", return_value=parallel),
            patch.object(qwen, "get_exec", return_value=execution),
            patch.object(qwen, "get_moe_a2a_backend", return_value=_Backend(backend)),
            patch.object(qwen, "get_moe_impl_class", return_value=_Experts),
            patch.object(qwen, "TopK", _TopK),
            patch.object(qwen, "uses_cutedsl_ar_fusion", return_value=False),
            patch.object(qwen, "_use_aiter", False),
            patch.object(qwen, "_is_cpu", False),
            torch.device("cpu"),
        ):
            return qwen.Qwen2MoeSparseMoeBlock(0, config, reduce_results=False)

    def test_dwdp_keeps_complete_shared_weights_on_every_rank(self):
        for rank in range(8):
            with self.subTest(rank=rank):
                shared = self._build(dwdp_size=8, rank=rank).shared_expert
                self.assertEqual(shared.gate_up_proj.parallel_group, "replicated")
                self.assertEqual(tuple(shared.gate_up_proj.weight.shape), (16, 16))
                self.assertEqual(tuple(shared.down_proj.weight.shape), (16, 8))
                self.assertFalse(shared.down_proj.reduce_results)

    def test_ordinary_tp_stays_sharded(self):
        shared = self._build().shared_expert
        self.assertEqual(shared.gate_up_proj.parallel_group, "tp")
        self.assertEqual(tuple(shared.gate_up_proj.weight.shape), (2, 16))
        self.assertEqual(tuple(shared.down_proj.weight.shape), (16, 1))

    def test_deepep_stays_replicated(self):
        shared = self._build(backend="deepep").shared_expert
        self.assertEqual(shared.gate_up_proj.parallel_group, "replicated")
        self.assertEqual(tuple(shared.down_proj.weight.shape), (16, 8))

    def test_dwdp_real_weight_loaders_preserve_full_shared_function(self):
        generator = torch.Generator().manual_seed(42)
        gate = torch.randn(8, 16, generator=generator)
        up = torch.randn(8, 16, generator=generator)
        down = torch.randn(16, 8, generator=generator)
        hidden = torch.randn(3, 16, generator=generator)
        expected = (
            torch.nn.functional.silu(hidden @ gate.T) * (hidden @ up.T)
        ) @ down.T
        for rank in range(8):
            with self.subTest(rank=rank):
                shared = self._build(dwdp_size=8, rank=rank).shared_expert
                shared.gate_up_proj.weight_loader(shared.gate_up_proj.weight, gate, 0)
                shared.gate_up_proj.weight_loader(shared.gate_up_proj.weight, up, 1)
                shared.down_proj.weight_loader(shared.down_proj.weight, down)
                loaded_gate, loaded_up = (hidden @ shared.gate_up_proj.weight.T).chunk(
                    2, -1
                )
                actual = (
                    torch.nn.functional.silu(loaded_gate) * loaded_up
                ) @ shared.down_proj.weight.T
                torch.testing.assert_close(actual, expected)


if __name__ == "__main__":
    unittest.main()
