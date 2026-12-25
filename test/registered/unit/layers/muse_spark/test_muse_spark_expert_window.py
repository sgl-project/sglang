"""Muse expert relocation and the BF16 expert window.

FlashInfer is replaced by a fake: these cases pin which tensors move and which
reach the kernel call, not the kernels themselves.
"""

import types
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from sglang.srt.layers.muse_spark import muse_spark_bf16_moe as bf16_moe
from sglang.srt.layers.muse_spark import muse_spark_megamoe as megamoe
from sglang.srt.layers.muse_spark.muse_spark_bf16_moe import (
    MuseSpark1xBf16Experts,
    TrtllmExpertWindow,
)
from sglang.srt.layers.muse_spark.muse_spark_fp4_moe import (
    relocate_local_expert_parameters,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, stage="base-a", runner_config="cpu")


def _bound_bf16_experts(local=2, rows=4, cols=3):
    experts = nn.Module()
    experts.num_local_experts = local
    experts.num_experts = local
    experts.expert_hidden_size = cols
    experts.intermediate_size = rows // 2
    experts.top_k = 1
    experts.gate_up_proj = nn.Parameter(
        torch.randn(local, rows, cols, dtype=torch.bfloat16), requires_grad=False
    )
    experts.down_proj = nn.Parameter(
        torch.randn(local, cols, rows // 2, dtype=torch.bfloat16), requires_grad=False
    )
    experts._megamoe_metadata_prepared = True
    experts._megamoe_weights_built = False
    megamoe.bind_megamoe_shared_weights(experts, "bf16xbf16")
    return experts


def _expert_params(experts):
    return {"gate_up_proj": experts.gate_up_proj, "down_proj": experts.down_proj}


class TestExpertRelocation(CustomTestCase):
    def _stacks(self, experts, extra=2):
        return {
            name: torch.zeros(
                (experts.num_local_experts + extra,) + tuple(p.shape[1:]),
                dtype=p.dtype,
            )
            for name, p in _expert_params(experts).items()
        }

    def test_relocation_keeps_values_and_rebinds_megamoe(self):
        experts = _bound_bf16_experts()
        before = {n: p.detach().clone() for n, p in _expert_params(experts).items()}
        stacks = self._stacks(experts)
        relocate_local_expert_parameters(experts, stacks)
        local = experts.num_local_experts
        params = _expert_params(experts)
        for name, stack in stacks.items():
            param = params[name]
            self.assertEqual(param.data_ptr(), stack.data_ptr())
            torch.testing.assert_close(param.detach(), before[name])
            torch.testing.assert_close(stack[:local], before[name])
        self.assertEqual(
            experts.megamoe_l1_weights.data_ptr(), stacks["gate_up_proj"].data_ptr()
        )
        self.assertEqual(
            experts.megamoe_l2_weights.data_ptr(), stacks["down_proj"].data_ptr()
        )

    def test_rebind_leaves_unbound_layers_alone(self):
        layer = SimpleNamespace(_megamoe_weights_built=False)
        megamoe.rebind_megamoe_shared_weights(layer)
        self.assertEqual(vars(layer), {"_megamoe_weights_built": False})

    def test_a_bad_stack_moves_nothing(self):
        experts = _bound_bf16_experts()
        ptrs = {n: p.data_ptr() for n, p in _expert_params(experts).items()}
        stacks = self._stacks(experts)
        stacks["down_proj"] = stacks["down_proj"].float()
        with self.assertRaisesRegex(ValueError, "Cannot relocate down_proj"):
            relocate_local_expert_parameters(experts, stacks)
        with self.assertRaises(KeyError):
            relocate_local_expert_parameters(experts, {"w13": stacks["gate_up_proj"]})
        params = _expert_params(experts)
        for name, ptr in ptrs.items():
            self.assertEqual(params[name].data_ptr(), ptr)

    def test_relocation_is_refused_during_capture(self):
        experts = _bound_bf16_experts()
        with (
            patch("torch.cuda.is_available", return_value=True),
            patch("torch.cuda.is_current_stream_capturing", return_value=True),
        ):
            with self.assertRaisesRegex(RuntimeError, "before CUDA graph capture"):
                relocate_local_expert_parameters(experts, self._stacks(experts))


class TestBf16ExpertWindow(CustomTestCase):
    def setUp(self):
        self.calls = []

        def trtllm_bf16_routed_moe(**kwargs):
            self.calls.append(kwargs)
            n = kwargs["hidden_states"].shape[0]
            return torch.zeros(n, 4), torch.zeros(n, 1), torch.zeros(n, 1)

        fused_moe = types.ModuleType("flashinfer.fused_moe")
        fused_moe.trtllm_bf16_routed_moe = trtllm_bf16_routed_moe
        flashinfer = types.ModuleType("flashinfer")
        flashinfer.fused_moe = fused_moe
        for p in (
            patch.dict(
                "sys.modules",
                {"flashinfer": flashinfer, "flashinfer.fused_moe": fused_moe},
            ),
            patch.object(
                bf16_moe,
                "finalize_with_post_expert_norm",
                side_effect=lambda **kw: torch.zeros(kw["num_tokens"], 4),
            ),
        ):
            p.start()
            self.addCleanup(p.stop)
        self.experts = MuseSpark1xBf16Experts(
            num_experts=8,
            num_local_experts=2,
            local_expert_offset=4,
            expert_hidden_size=4,
            intermediate_size=2,
            top_k=2,
        )
        self.experts.use_trtllm = True
        self.args = (
            torch.zeros(3, 4, dtype=torch.bfloat16),
            torch.ones(3, 2),
            torch.zeros(3, 2, dtype=torch.int64),
            None,
        )

    def test_no_window_runs_the_own_block(self):
        self.experts.forward(*self.args)
        call = self.calls[-1]
        self.assertIs(call["gemm1_weights"], self.experts.gate_up_proj)
        self.assertIs(call["gemm2_weights"], self.experts.down_proj)
        self.assertEqual(call["local_expert_offset"], 4)
        self.assertEqual(call["local_num_experts"], 2)
        self.assertEqual(call["num_experts"], 8)

    def test_a_window_replaces_only_the_weights_and_their_range(self):
        window = TrtllmExpertWindow(
            gate_up_proj=torch.zeros(4, 4, 4, dtype=torch.bfloat16),
            down_proj=torch.zeros(4, 4, 2, dtype=torch.bfloat16),
            local_expert_offset=0,
            num_local_experts=4,
        )
        self.experts.forward(*self.args, window=window)
        self.experts.forward(*self.args)
        windowed, own = self.calls[-2], self.calls[-1]
        self.assertIs(windowed["gemm1_weights"], window.gate_up_proj)
        self.assertIs(windowed["gemm2_weights"], window.down_proj)
        self.assertEqual(windowed["local_expert_offset"], 0)
        self.assertEqual(windowed["local_num_experts"], 4)
        changed = {
            "gemm1_weights",
            "gemm2_weights",
            "local_expert_offset",
            "local_num_experts",
            "topk_ids",
            "hidden_states",
        }
        for key in own.keys() - changed:
            self.assertEqual(windowed[key], own[key], key)

    def test_a_window_needs_its_rows(self):
        stack = torch.zeros(4, 4, 4, dtype=torch.bfloat16)
        with self.assertRaisesRegex(ValueError, "at least that many rows"):
            TrtllmExpertWindow(
                gate_up_proj=stack,
                down_proj=torch.zeros(2, 4, 2, dtype=torch.bfloat16),
                local_expert_offset=0,
                num_local_experts=4,
            )

    def test_a_window_needs_the_trtllm_backend(self):
        self.experts.use_trtllm = False
        window = TrtllmExpertWindow(
            gate_up_proj=self.experts.gate_up_proj,
            down_proj=self.experts.down_proj,
            local_expert_offset=0,
            num_local_experts=2,
        )
        with self.assertRaisesRegex(RuntimeError, "TRT-LLM BF16"):
            self.experts.forward(*self.args, window=window)


if __name__ == "__main__":
    unittest.main()
