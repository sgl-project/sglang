# SPDX-License-Identifier: Apache-2.0
"""CPU checks for the DeepGEMM-Ascend provider boundary."""

import sys
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from sglang.srt.environ import envs
from sglang.srt.hardware_backend.npu.moe import deepgemm_prefill, mega_moe
from sglang.srt.hardware_backend.npu.moe.config import (
    AscendOpsConfig,
    _validate_deepgemm_prefill,
)
from sglang.srt.hardware_backend.npu.moe.mega_moe import run_mega_moe
from sglang.srt.layers.moe.token_dispatcher.ascend_ops import _MegaMoEState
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
    def test_shared_expert_fusion_is_default_on_prefill_and_opt_in_on_decode(self):
        modes = (
            ("deepgemm", "low_latency", False, True),
            ("deepgemm", "low_latency", True, True),
            ("deepgemm", "fused_op", False, False),
            ("deepgemm", "fused_op", True, True),
            ("cann", "fused_op", True, False),
            ("cann", "low_latency", True, False),
        )
        flag = envs.SGLANG_OPT_DEEPGEMM_DECODE_SHARED_EXPERT
        for provider, decode, enabled, expected in modes:
            with (
                self.subTest(provider=provider, decode=decode, enabled=enabled),
                flag.override(enabled),
            ):
                mode = AscendOpsConfig(
                    prefill="fused_op", decode=decode, fused_op_provider=provider
                )
                self.assertEqual(mode.uses_deepgemm_shared_expert, expected)

    def test_shared_expert_fusion_requires_the_matching_vendor_extension(self):
        def wrapper(*, shared_routed_post_scale=None):
            pass

        def moe():
            """fp8_fp4_mega_moe(shared_routed_post_scale=...)"""

        def legacy():
            pass

        check = deepgemm_prefill.require_deepgemm_shared_expert
        self.addCleanup(check.cache_clear)
        for wrapper_api, moe_api, supported in (
            (wrapper, moe, True),
            (legacy, moe, False),
            (wrapper, legacy, False),
        ):
            provider = SimpleNamespace(
                fp8_fp4_mega_moe=wrapper_api,
                _C=SimpleNamespace(fp8_fp4_mega_moe=moe_api),
            )
            with (
                self.subTest(wrapper=wrapper_api, moe=moe_api),
                patch.object(
                    deepgemm_prefill, "get_deepgemm_ascend", return_value=provider
                ),
            ):
                check.cache_clear()
                if supported:
                    check()
                else:
                    with self.assertRaisesRegex(
                        RuntimeError, "Rebuild DeepGEMM-Ascend"
                    ):
                        check()

    def test_optional_mega_gate_checks_the_vendor_once(self):
        check = deepgemm_prefill.has_deepgemm_mega_gate
        self.addCleanup(check.cache_clear)
        for vendor, supported in (
            (None, False),
            (SimpleNamespace(), False),
            (SimpleNamespace(bf16_mega_gate=1), False),
            (SimpleNamespace(bf16_mega_gate=Mock()), True),
        ):
            check.cache_clear()
            with (
                self.subTest(vendor=vendor),
                patch.dict(sys.modules, {"deep_gemm": vendor}),
                patch.object(deepgemm_prefill.logger, "warning") as warn,
            ):
                self.assertEqual(check(), supported)
                self.assertEqual(check(), supported)
                self.assertEqual(check.cache_info().misses, 1)
                self.assertEqual(warn.call_count, int(not supported))

    def test_shared_fp8_scale_pairs_stay_with_the_output_channel(self):
        def linear(k, n):
            data = torch.arange(k * n).remainder(251).byte().reshape(k, n)
            sf = torch.arange(k // 32 * n).byte().reshape(k // 64, n, 2)
            return SimpleNamespace(
                weight=data.view(torch.float8_e4m3fn), weight_scale_inv=sf, bias=None
            )

        shared = SimpleNamespace(
            gate_up_proj=linear(128, 64), down_proj=linear(64, 128)
        )
        provider = SimpleNamespace(transform_weights_for_mega_moe=lambda *pairs: pairs)
        with patch.object(
            deepgemm_prefill, "get_deepgemm_ascend", return_value=provider
        ):
            packed = deepgemm_prefill.pack_shared_weights(shared, 1.75)
            self.assertEqual(packed.routed_post_scale, 1.75)
            for op, (weight, scale) in zip(
                (shared.gate_up_proj, shared.down_proj), (packed.gate_up, packed.down)
            ):
                torch.testing.assert_close(
                    weight.view(torch.uint8), op.weight.view(torch.uint8).T
                )
                torch.testing.assert_close(
                    scale.view(torch.uint8),
                    op.weight_scale_inv.permute(1, 0, 2).flatten(1),
                )
            scales = shared.down_proj.weight_scale_inv
            for invalid in (scales.flatten(), scales.to(device="meta")):
                with self.subTest(shape=invalid.shape, device=invalid.device):
                    shared.down_proj.weight_scale_inv = invalid
                    with self.assertRaisesRegex(ValueError, "paired E8M0 scales"):
                        deepgemm_prefill.pack_shared_weights(shared, 1.0)

    def test_provider_is_opt_in_for_the_fused_prefill_mode(self):
        self.assertEqual(AscendOpsConfig().fused_op_provider, "cann")
        ops = AscendOpsConfig.from_json_str(
            '{"prefill":"fused_op","fused_op_provider":"deepgemm"}'
        )
        self.assertEqual(ops.fused_op_provider, "deepgemm")
        with self.assertRaisesRegex(ValueError, "prefill=fused_op"):
            AscendOpsConfig(fused_op_provider="deepgemm")
        ops = AscendOpsConfig(
            prefill="fused_op", decode="fused_op", fused_op_provider="deepgemm"
        )
        self.assertEqual(ops.decode, "fused_op")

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

    def test_prefill_validates_scheduler_and_checkpoint_metadata(self):
        view = SimpleNamespace(
            disaggregation_mode="prefill",
            enable_pd_role_switch=False,
            speculative_algorithm=None,
            disable_prefill_cuda_graph=True,
            cuda_graph_backend_prefill=None,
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
                for disable_overlap in (True, False):
                    with self.subTest(disable_overlap_schedule=disable_overlap):
                        view.disable_overlap_schedule = disable_overlap
                        _validate_deepgemm_prefill(view)
                for field, value in (
                    ("disable_prefill_cuda_graph", False),
                    ("enable_single_batch_overlap", True),
                    ("enable_two_batch_overlap", True),
                ):
                    with (
                        self.subTest(**{field: value}),
                        self.assertRaisesRegex(ValueError, "requires eager Prefill"),
                    ):
                        unsupported = SimpleNamespace(**(vars(view) | {field: value}))
                        _validate_deepgemm_prefill(unsupported)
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

    def test_stages_routes_and_scales_routed_output_once(self):
        x = torch.ones(2, 64, dtype=torch.bfloat16)
        quant = torch.full_like(x, 3)
        scales = torch.tensor([[[127, 128]], [[130, 131]]], dtype=torch.uint8)
        state = _MegaMoEState(
            group=None,
            buffer_capacity=4,
            topk_ids=torch.tensor([[1, 2], [3, 4]]),
            topk_weights=torch.tensor([[0.25, 0.75], [0.125, 0.875]]),
        )
        sym_buffer = SimpleNamespace(
            x=torch.zeros(4, 64),
            x_sf=torch.zeros(4, 1, dtype=torch.int16),
            topk_idx=torch.full((4, 2), -1, dtype=torch.int32),
            topk_weights=torch.zeros(4, 2),
        )
        layer = _checkpoint_layer()
        layer._ascend_shared_weights = deepgemm_prefill.PackedSharedExpert(
            (torch.ones(1), torch.ones(1)), (torch.zeros(1), torch.ones(1)), 1.75
        )
        layer._deepgemm_prefill_weights_ready = True
        layer.dispatcher = SimpleNamespace(
            moe_ascend_ops_config=AscendOpsConfig(
                prefill="fused_op", decode="fused_op", fused_op_provider="deepgemm"
            )
        )
        config = SimpleNamespace(
            hidden_size=64,
            layer=layer,
            swiglu_limit=10.0,
            num_experts=16,
            intermediate_size_per_partition=64,
            activation="silu",
            gemm1_alpha=None,
            gemm1_clamp_limit=None,
        )
        group = Mock()
        create_buffer = Mock(return_value=sym_buffer)
        run = Mock(side_effect=lambda output, *_args, **_kwargs: output.fill_(5))
        with (
            envs.SGLANG_OPT_DEEPGEMM_DECODE_SHARED_EXPERT.override(True),
            patch.object(mega_moe, "get_buffer", return_value={}),
            patch.object(torch.distributed, "get_rank", return_value=0),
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
                    fp8_fp4_mega_moe=run, SymmBuffer=create_buffer
                ),
            ),
        ):
            pre_scaled = SimpleNamespace(
                topk_ids=sym_buffer.topk_idx[:2],
                topk_weights=sym_buffer.topk_weights[:2],
            )
            for low_latency in (False, True):
                for routing, scale in ((state, 1.75), (pre_scaled, 1.0), (state, 1.75)):
                    with self.subTest(low_latency=low_latency, scale=scale):
                        expected_weights = state.topk_weights
                        if routing is pre_scaled:
                            expected_weights = state.topk_weights * 1.75
                            pre_scaled.topk_weights.copy_(expected_weights)
                        result = run_mega_moe(
                            x,
                            config,
                            _MegaMoEState(
                                topk_ids=routing.topk_ids,
                                topk_weights=routing.topk_weights,
                                group=group,
                                buffer_capacity=4,
                                provider="deepgemm",
                                low_latency=low_latency,
                            ),
                        )
                        self.assertIs(result, run.call_args.args[0])
                        routed_l1, routed_l2 = run.call_args.args[1:3]
                        self.assertIs(routed_l1[0], layer.w13_weight)
                        self.assertIs(routed_l1[1], layer.w13_weight_scale_inv)
                        self.assertIs(routed_l2[0], layer.w2_weight)
                        self.assertIs(routed_l2[1], layer.w2_weight_scale_inv)
                        args = run.call_args.kwargs
                        self.assertEqual(args["low_latency"], low_latency)
                        self.assertEqual(args["shared_routed_post_scale"], scale)
                        self.assertIs(
                            args["shared_l1_weights"],
                            layer._ascend_shared_weights.gate_up,
                        )
                        self.assertIs(
                            args["shared_l2_weights"], layer._ascend_shared_weights.down
                        )
                        torch.testing.assert_close(result, torch.full_like(x, 5))
                        torch.testing.assert_close(
                            sym_buffer.topk_weights[:2], expected_weights
                        )
        create_buffer.assert_called_once_with(
            group,
            num_max_tokens_per_rank=4,
            num_experts=16,
            num_topk=2,
            hidden=64,
            intermediate_hidden=64,
            num_shared_experts=1,
        )
        torch.testing.assert_close(sym_buffer.x[:2], quant.float())
        torch.testing.assert_close(
            sym_buffer.x_sf[:2], scales.view(torch.int16).view(2, 1)
        )
        torch.testing.assert_close(sym_buffer.topk_idx[:2], state.topk_ids.int())
        torch.testing.assert_close(sym_buffer.topk_weights[:2], state.topk_weights)
        self.assertTrue(sym_buffer.topk_idx[2:].eq(-1).all())

    def test_target_and_draft_reuse_separate_buffers_on_the_same_group(self):
        group = Mock()
        x = torch.empty(1, 64, dtype=torch.bfloat16)
        state = _MegaMoEState(
            group=group,
            buffer_capacity=8,
            provider="deepgemm",
            topk_ids=torch.zeros(1, 2, dtype=torch.int32),
            topk_weights=torch.ones(1, 2),
        )
        target, draft = object(), object()
        create_buffer = Mock(side_effect=[target, draft])
        with (
            patch.object(mega_moe, "get_buffer", return_value={}),
            patch.object(torch.distributed, "get_rank", return_value=0),
            patch.object(deepgemm_prefill, "run_deepgemm_mega_moe") as launch,
            patch.object(
                deepgemm_prefill,
                "get_deepgemm_ascend",
                return_value=SimpleNamespace(SymmBuffer=create_buffer),
            ),
        ):
            for is_draft in (False, True, False, True):
                layer = SimpleNamespace(
                    is_draft=is_draft,
                    dispatcher=SimpleNamespace(),
                    _deepgemm_prefill_weights_ready=True,
                )
                if not is_draft:
                    layer._ascend_shared_weights = object()
                config = SimpleNamespace(
                    layer=layer,
                    num_experts=16,
                    hidden_size=64,
                    intermediate_size_per_partition=64,
                    activation="silu",
                    gemm1_alpha=None,
                    gemm1_clamp_limit=None,
                )
                run_mega_moe(x, config, state)
                self.assertIs(launch.call_args.args[3], draft if is_draft else target)
        slots = [
            call.kwargs["num_shared_experts"] for call in create_buffer.call_args_list
        ]
        self.assertEqual(slots, [1, 0])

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
            out = deepgemm_prefill.run_deepgemm_mega_moe(
                torch.empty(0, 64, dtype=torch.bfloat16),
                SimpleNamespace(hidden_size=64, layer=layer, swiglu_limit=10.0),
                _MegaMoEState(
                    group=None,
                    buffer_capacity=4,
                    topk_ids=torch.empty(0, 2, dtype=torch.int32),
                    topk_weights=torch.empty(0, 2),
                ),
                sym_buffer,
            )
        provider.assert_called_once()
        self.assertEqual(out.shape, (0, 64))


if __name__ == "__main__":
    unittest.main()
