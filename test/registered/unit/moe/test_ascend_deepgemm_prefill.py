# SPDX-License-Identifier: Apache-2.0
"""CPU checks for the DeepGEMM-Ascend provider boundary."""

import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.environ import envs
from sglang.srt.hardware_backend.npu.moe import deepgemm_prefill
from sglang.srt.hardware_backend.npu.moe.config import (
    AscendOpsConfig,
    _validate_deepgemm_prefill,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def _checkpoint_layer():
    layer = torch.nn.Module()
    for prefix, n, k in (("w13", 128, 64), ("w2", 64, 64)):
        for suffix, cols in (("weight", k // 2), ("weight_scale_inv", k // 32)):
            tensor = torch.full((2, n, cols), 127, dtype=torch.uint8)
            setattr(
                layer,
                f"{prefix}_{suffix}",
                torch.nn.Parameter(tensor, requires_grad=False),
            )
    return layer


class TestDeepGemmPrefill(unittest.TestCase):
    def test_provider_is_opt_in_for_the_fused_prefill_mode(self):
        self.assertEqual(AscendOpsConfig().fused_op_provider, "cann")
        ops = AscendOpsConfig.from_json_str(
            '{"prefill":"fused_op","fused_op_provider":"deepgemm"}'
        )
        self.assertEqual(ops.fused_op_provider, "deepgemm")
        with self.assertRaisesRegex(ValueError, "prefill=fused_op"):
            AscendOpsConfig(fused_op_provider="deepgemm")
        with self.assertRaisesRegex(ValueError, "decode=low_latency"):
            AscendOpsConfig(
                prefill="fused_op", decode="fused_op", fused_op_provider="deepgemm"
            )

    def test_workers_that_can_switch_to_decode_are_rejected(self):
        for mode, switchable in (("null", False), ("prefill", True)):
            with (
                self.subTest(mode=mode, switchable=switchable),
                self.assertRaisesRegex(ValueError, "fixed PD Prefill worker"),
            ):
                _validate_deepgemm_prefill(
                    SimpleNamespace(
                        disaggregation_mode=mode, enable_pd_role_switch=switchable
                    )
                )

    def test_requires_packed_mxfp4_experts_at_startup(self):
        view = SimpleNamespace(
            disaggregation_mode="prefill",
            enable_pd_role_switch=False,
            speculative_algorithm=None,
            disable_prefill_cuda_graph=True,
            disable_overlap_schedule=True,
            enable_single_batch_overlap=False,
            enable_two_batch_overlap=False,
            enable_eplb=False,
            ep_dispatch_algorithm="static",
            enable_deterministic_inference=False,
            enable_memory_saver=False,
            weight_cache_mode="off",
            nnodes=1,
            pp_size=1,
            attn_cp_size=1,
            tp_size=8,
            attn_dp_size=8,
            ep_size=8,
        )
        model = SimpleNamespace(
            hf_config=SimpleNamespace(architectures=["DeepseekV4ForCausalLM"]),
            is_fp4_experts=True,
        )
        # Only the checkpoint metadata is needed for this CPU test.
        model_overrides = SimpleNamespace(model_config_of=lambda _view: model)
        with patch.dict(
            sys.modules, {"sglang.srt.arg_groups.model_override_base": model_overrides}
        ):
            with envs.SGLANG_DSV4_FP4_DEQUANT.override(False):
                _validate_deepgemm_prefill(view)
                model.is_fp4_experts = False
                with self.assertRaisesRegex(ValueError, "packed MXFP4 routed experts"):
                    _validate_deepgemm_prefill(view)
            model.is_fp4_experts = True
            with (
                envs.SGLANG_DSV4_FP4_DEQUANT.override(True),
                self.assertRaisesRegex(ValueError, "SGLANG_DSV4_FP4_DEQUANT"),
            ):
                _validate_deepgemm_prefill(view)

    def test_packs_checkpoint_bytes_and_keeps_parameter_ownership(self):
        layer = _checkpoint_layer()
        old_weight = layer.w13_weight

        def pack(gate_up, down):
            self.assertEqual(gate_up[0].dtype, torch.int8)
            self.assertEqual(gate_up[1].dtype, torch.int16)
            self.assertEqual(gate_up[1].shape, (2, 128, 1))
            self.assertEqual(down[1].shape, (2, 64, 1))
            return tuple(t.clone() for t in gate_up), tuple(t.clone() for t in down)

        with patch.object(
            deepgemm_prefill,
            "get_deepgemm_ascend",
            return_value=SimpleNamespace(transform_weights_for_mega_moe=pack),
        ):
            deepgemm_prefill.prepare_deepgemm_prefill_weights(layer, up_first=False)
            self.assertIs(layer.w13_weight, old_weight)
            self.assertEqual(layer.w13_weight_scale_inv.dtype, torch.int16)
            self.assertIn("Online weight updates", layer._derived_weight_cache_error)
            with self.assertRaisesRegex(RuntimeError, "only be packed once"):
                deepgemm_prefill.prepare_deepgemm_prefill_weights(layer, up_first=False)

    def test_stages_live_rows_and_preserves_the_unused_capacity(self):
        x = torch.ones(2, 64, dtype=torch.bfloat16)
        quant = torch.full_like(x, 3)
        scales = torch.tensor([[[127, 128]], [[130, 131]]], dtype=torch.uint8)
        state = SimpleNamespace(
            topk_ids=torch.tensor([[1, 2], [3, 4]]),
            topk_weights=torch.tensor([[0.25, 0.75], [0.125, 0.875]]),
        )
        sym_buffer = SimpleNamespace(
            x=torch.zeros(4, 64),
            x_sf=torch.zeros(4, 1, dtype=torch.int16),
            topk_idx=torch.full((4, 2), -1, dtype=torch.int32),
            topk_weights=torch.zeros(4, 2),
        )
        with (
            patch.object(
                torch.ops.npu,
                "npu_dynamic_mx_quant",
                return_value=(quant, scales),
                create=True,
            ),
            patch.object(
                deepgemm_prefill,
                "get_deepgemm_ascend",
                return_value=SimpleNamespace(
                    fp8_fp4_mega_moe=lambda output, *_args, **_kwargs: output.fill_(5)
                ),
            ),
        ):
            result = deepgemm_prefill.run_deepgemm_prefill(
                x,
                SimpleNamespace(
                    hidden_size=64, layer=_checkpoint_layer(), swiglu_limit=10.0
                ),
                state,
                sym_buffer,
            )
        torch.testing.assert_close(result, torch.full_like(x, 5))
        torch.testing.assert_close(sym_buffer.x[:2], quant.float())
        torch.testing.assert_close(
            sym_buffer.x_sf[:2], scales.view(torch.int16).view(2, 1)
        )
        torch.testing.assert_close(sym_buffer.topk_idx[:2], state.topk_ids.int())
        torch.testing.assert_close(sym_buffer.topk_weights[:2], state.topk_weights)
        self.assertTrue(sym_buffer.topk_idx[2:].eq(-1).all())

    def test_empty_rank_still_calls_the_provider_with_an_ignored_route(self):
        layer = _checkpoint_layer()
        sym_buffer = SimpleNamespace(
            x=torch.ones(4, 64),
            x_sf=torch.ones(4, 1, dtype=torch.int16),
            topk_idx=torch.ones(4, 2, dtype=torch.int32),
            topk_weights=torch.ones(4, 2),
        )

        def run(output, gate_up, down, buffer, *, activation_clamp, low_latency):
            self.assertIs(buffer, sym_buffer)
            self.assertEqual(output.shape, (1, 64))
            self.assertTrue((buffer.topk_idx[0] == -1).all())
            self.assertTrue((buffer.topk_weights[0] == 0).all())
            self.assertTrue((buffer.x[0] == 0).all())
            self.assertTrue((buffer.x_sf[0] == 0).all())
            self.assertEqual(activation_clamp, 10.0)
            self.assertFalse(low_latency)

        with patch.object(
            deepgemm_prefill,
            "get_deepgemm_ascend",
            return_value=SimpleNamespace(fp8_fp4_mega_moe=run),
        ) as provider:
            out = deepgemm_prefill.run_deepgemm_prefill(
                torch.empty(0, 64, dtype=torch.bfloat16),
                SimpleNamespace(hidden_size=64, layer=layer, swiglu_limit=10.0),
                SimpleNamespace(),
                sym_buffer,
            )
        provider.assert_called_once()
        self.assertEqual(out.shape, (0, 64))


if __name__ == "__main__":
    unittest.main()
