"""Model MLP weight layouts stay fixed across construction and reload scopes."""

import importlib
import inspect
import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
import torch.nn.functional as F

from sglang.srt.runtime_context import SpawnRanks, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.parallel_groups import parallel_scope, publish, rank_size
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=15, stage="weekly", runner_config="cpu")

MODELS = {
    "bailing_moe": "BailingMoEMLP",
    "bailing_moe_v3": "BailingMLP",
    "deepseek_v2": "DeepseekV2MLP",
    "dots3_common.modeling": "Dots3MLP",
    "glm4_moe": "Glm4MoeMLP",
    "glm4_moe_lite": "Glm4MoeLiteMLP",
    "llada2": "LLaDA2MoeMLP",
    "mimo_v2": "MiMoV2MLP",
    "minimax_m3": "MiniMaxM3MLP",
    "sarvam_moe": "SarvamMoEMLP",
    "xllm": "XllmMLP",
}


class TestMLPParallelGroups(CustomTestCase):
    def setUp(self):
        reset_context()
        self.addCleanup(reset_context)
        publish(
            ServerArgs(model_path="dummy", device="cpu", tp_size=4, attn_dp_size=2),
            role="test",
            ranks=SpawnRanks(world_rank=3),
        )
        self.x = torch.arange(16, dtype=torch.float32).reshape(2, 8) / 16

    def test_model_layout_math_reload_and_row_policy(self):
        tp = Mock()
        tp.all_reduce.side_effect = lambda x: x * 2
        for module_name, class_name in MODELS.items():
            cls = getattr(
                importlib.import_module("sglang.srt.models." + module_name), class_name
            )
            for group, rank, size in ((None, 3, 4), ("tp", 3, 4), ("replicated", 0, 1)):
                for reduce in (False, True):
                    for padded in (
                        (False, True) if class_name == "BailingMLP" else (False,)
                    ):
                        with self.subTest(
                            model=module_name, group=group, reduce=reduce, padded=padded
                        ):
                            config = SimpleNamespace(
                                hidden_size=8, hidden_act="silu", use_bias=True
                            )
                            options = dict(
                                hidden_size=8,
                                intermediate_size=8,
                                hidden_act="silu",
                                config=config,
                                parallel_group=group,
                                reduce_results=reduce,
                                padded_intermediate_size=16 if padded else None,
                            )
                            if group is None:
                                options.pop("parallel_group")
                            signature = inspect.signature(cls).parameters
                            mlp = cls(
                                **{k: v for k, v in options.items() if k in signature}
                            )
                            mlp.act_fn._forward_method = mlp.act_fn.forward_native
                            up, down = mlp.gate_up_proj, mlp.down_proj
                            gate = (
                                torch.arange(8 * 8, dtype=torch.float32).reshape(8, 8)
                                / 128
                            )
                            other = gate + 0.25
                            weight = gate.T.contiguous() + 0.5
                            with parallel_scope(
                                tp_rank=0, attn_dp_rank=0, attn_tp_rank=0
                            ):
                                up.weight.weight_loader(up.weight, gate, 0)
                                up.weight.weight_loader(up.weight, other, 1)
                                down.weight.weight_loader(down.weight, weight)
                                if up.bias is not None:
                                    up.bias.data.zero_()
                                    down.bias.data.zero_()
                            full_gate = F.pad(gate, (0, 0, 0, 8)) if padded else gate
                            full_up = F.pad(other, (0, 0, 0, 8)) if padded else other
                            full_weight = F.pad(weight, (0, 8)) if padded else weight
                            local_gate = full_gate.chunk(size)[rank]
                            local_up = full_up.chunk(size)[rank]
                            projected = F.silu(F.linear(self.x, local_gate)) * F.linear(
                                self.x, local_up
                            )
                            expected = F.linear(
                                projected, full_weight.chunk(size, dim=1)[rank]
                            )
                            if reduce and size > 1:
                                expected = expected * 2
                            tp.all_reduce.reset_mock()
                            with (
                                parallel_scope(tp_group=tp),
                                patch(
                                    "sglang.srt.layers.linear.is_allocation_symmetric",
                                    return_value=True,
                                ),
                                patch(
                                    "sglang.srt.layers.linear.use_symmetric_memory",
                                    return_value=nullcontext(),
                                ) as allocator,
                            ):
                                torch.testing.assert_close(mlp(self.x), expected)
                                allocator.assert_called_once_with(
                                    tp, disabled=group == "replicated"
                                )
                                self.assertEqual(
                                    tp.all_reduce.call_count,
                                    1 if reduce and size > 1 else 0,
                                )
                                torch.testing.assert_close(mlp(self.x[:0]), self.x[:0])
                            self.assertEqual(rank_size(up), (rank, size))
                            self.assertEqual(rank_size(down), (rank, size))
                            self.assertEqual(down.reduce_results, reduce)
                            self.assertFalse(down.use_dp_attention_reduce)

    def test_bailing_mlp_padded_tp_parity(self):
        """Padded TP shards must sum to the unsharded intermediate_size MLP output."""
        from sglang.srt.models.bailing_moe_v3 import BailingMLP

        config = SimpleNamespace(hidden_size=8, hidden_act="silu", use_bias=False)
        # 10 channels padded to 16 across TP=4 -> ranks get 4, 4, 2, 0 active channels.
        gate = torch.arange(10 * 8, dtype=torch.float32).reshape(10, 8) / 128
        up_w = gate + 0.25
        down_w = gate.T.contiguous() + 0.5

        for swiglu_limit in (None, 0.5):
            with self.subTest(swiglu_limit=swiglu_limit):
                ref_g = F.linear(self.x, gate)
                ref_u = F.linear(self.x, up_w)
                if swiglu_limit is not None:
                    ref_act = F.silu(ref_g).clamp(max=swiglu_limit) * ref_u.clamp(
                        min=-swiglu_limit, max=swiglu_limit
                    )
                else:
                    ref_act = F.silu(ref_g) * ref_u
                expected = F.linear(ref_act, down_w)

                partials = []
                for rank in range(4):
                    reset_context()
                    publish(
                        ServerArgs(model_path="dummy", device="cpu", tp_size=4),
                        role="test",
                        ranks=SpawnRanks(world_rank=rank),
                    )
                    mlp = BailingMLP(
                        hidden_size=8,
                        intermediate_size=10,
                        config=config,
                        reduce_results=False,
                        swiglu_limit=swiglu_limit,
                        padded_intermediate_size=16,
                        parallel_group="tp",
                    )
                    mlp.act_fn._forward_method = mlp.act_fn.forward_native
                    mlp.gate_up_proj.weight.weight_loader(
                        mlp.gate_up_proj.weight, gate, 0
                    )
                    mlp.gate_up_proj.weight.weight_loader(
                        mlp.gate_up_proj.weight, up_w, 1
                    )
                    mlp.down_proj.weight.weight_loader(mlp.down_proj.weight, down_w)
                    partials.append(mlp(self.x))
                torch.testing.assert_close(sum(partials), expected)


if __name__ == "__main__":
    unittest.main()
