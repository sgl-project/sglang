import argparse
import sys
import unittest
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.hardware_backend.npu.moe import fuseep
from sglang.srt.hardware_backend.npu.quantization.moe_methods import (
    NPUUnquantMoEMethod,
    NPUW4A8Int8MoEMethod,
    NPUW8A8Int8MoEMethod,
)
from sglang.srt.layers.moe.moe_runner import MoeRunnerConfig
from sglang.test.ascend.test_ascend_utils import maybe_stub_modules
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def make_layer(w4a8=True, bf16=False, intermediate=1024):
    layer = torch.nn.Module()
    kernel_type = (
        NPUUnquantMoEMethod
        if bf16
        else NPUW4A8Int8MoEMethod
        if w4a8
        else NPUW8A8Int8MoEMethod
    )
    kernel = object.__new__(kernel_type)
    kernel.is_per_channel_weight = True
    kernel.activation_use_clip = False
    layer.w13_kernel = layer.w2_kernel = kernel
    layer.moe_runner_config = MoeRunnerConfig(
        activation="silu",
        swiglu_limit=None,
        gemm1_alpha=None,
        gemm1_clamp_limit=None,
        top_k=1,
        layer=layer,
    )
    layer.num_fused_shared_experts = 0
    layer.moe_ep_size, layer.moe_tp_size = 2, 1
    layer.num_experts, layer.num_local_experts = 2, 1
    layer.hidden_size = 1024
    layer.intermediate_size_per_partition = intermediate
    for prefix, channels, inputs in (
        ("w13", 2 * intermediate, 1024),
        ("w2", 1024, intermediate),
    ):
        shape = (1, channels // (2 if w4a8 and not bf16 else 1), inputs)
        weight = (
            torch.arange(torch.tensor(shape).prod().item())
            .reshape(shape)
            .to(torch.bfloat16 if bf16 else torch.int8)
        )
        setattr(
            layer, prefix + "_weight", torch.nn.Parameter(weight, requires_grad=False)
        )
        if not bf16:
            setattr(
                layer,
                prefix + "_weight_scale",
                torch.nn.Parameter(
                    torch.full((1, channels, 1), 2.0), requires_grad=False
                ),
            )
        if w4a8 and not bf16:
            setattr(
                layer,
                prefix + "_scale_bias",
                torch.nn.Parameter(torch.ones(1, channels, 2), requires_grad=False),
            )
    return layer


class TestA3MegaMoE(CustomTestCase):
    def setUp(self):
        self.capacity = patch.object(
            fuseep.envs.SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK,
            "get",
            return_value=1024,
        )
        self.capacity.start()
        self.addCleanup(self.capacity.stop)

    def prepare(self, layer):
        with (
            patch.object(fuseep, "npu_format_cast", side_effect=lambda x: x),
            patch.object(fuseep, "_check_mega_moe_support"),
        ):
            fuseep._process_mega_moe_weights(layer)

    def test_w4a8_layout_scale_bits_and_compensation(self):
        layer = make_layer()
        expected = layer.w13_weight[0].transpose(-2, -1).contiguous().view(torch.int32)
        bias = layer.w2_scale_bias.data
        bias.copy_(torch.arange(bias.numel(), dtype=torch.float32).reshape_as(bias))
        expected_w2_bias = bias[0].sum(dim=-1)
        self.prepare(layer)
        torch.testing.assert_close(layer.w13_weight[0], expected)
        self.assertEqual(layer.w2_weight[0].shape, (1024, 128))
        self.assertEqual(layer.w13_weight_scale[0].tolist(), [0x40000000] * 2048)
        torch.testing.assert_close(layer.w2_scale_bias[0], expected_w2_bias)
        first = layer.w13_weight
        self.prepare(layer)
        self.assertIs(layer.w13_weight, first)

    def test_w8a8_keeps_int8_weights_without_compensation(self):
        layer = make_layer(w4a8=False)
        expected = layer.w2_weight[0].transpose(-2, -1).contiguous()
        self.prepare(layer)
        torch.testing.assert_close(layer.w2_weight[0], expected)
        self.assertEqual(layer.w13_weight[0].dtype, torch.int8)
        self.assertFalse(hasattr(layer, "w13_scale_bias"))

    def test_missing_compensation_rejected_before_mutation(self):
        layer = make_layer()
        before = layer.w13_weight
        layer.w2_scale_bias.data.fill_(float("nan"))
        with self.assertRaisesRegex(ValueError, "loaded w2_scale_bias"):
            self.prepare(layer)
        self.assertIs(layer.w13_weight, before)
        self.assertFalse(getattr(layer, "_mega_moe_weights_processed", False))

    def test_unsupported_activation_rejected(self):
        layer = make_layer()
        layer.moe_runner_config.gemm1_alpha = 4.0
        with self.assertRaisesRegex(ValueError, "Ordinary SwiGLU"):
            self.prepare(layer)

    def test_groupwise_w4a8_rejected(self):
        layer = make_layer()
        layer.w13_kernel.is_per_channel_weight = False
        with self.assertRaisesRegex(ValueError, "per-channel scales"):
            self.prepare(layer)

    def test_rank_local_plan_requires_matching_ep_ownership_and_padding(self):
        from sglang.srt.layers.attention.dsa.dsa_token_shard_layout import (
            plan_dsa_token_shard,
        )
        from sglang.srt.layers.moe.utils import MoeA2ABackend
        from sglang.srt.model_executor.forward_mode import ForwardMode

        plan = plan_dsa_token_shard([26], [256 + 26], tp_size=16, tp_rank=14)
        attn_group = SimpleNamespace(ranks=list(range(16)))
        parallel = SimpleNamespace(
            attn_dp_size=1,
            attn_cp_size=1,
            moe_tp_size=1,
            attn_tp_size=16,
            dcp_enabled=True,
            dcp_size=16,
            moe_ep_size=16,
            attn_tp_group=attn_group,
            moe_ep_group=attn_group,
        )
        batch = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            input_ids=torch.zeros(32, dtype=torch.int64),
        )
        with (
            patch.object(fuseep, "get_parallel", return_value=parallel),
            patch.object(
                fuseep,
                "get_exec",
                return_value=SimpleNamespace(moe=SimpleNamespace(fuseep_mode=3)),
            ),
            patch(
                "sglang.srt.layers.moe.utils.get_moe_a2a_backend",
                return_value=MoeA2ABackend.ASCEND_FUSEEP,
            ),
            patch(
                "sglang.srt.layers.attention.dsa.dsa_token_shard.get_dsa_token_shard_plan",
                return_value=plan,
            ),
        ):
            self.assertIs(fuseep.a3_megamoe_local_plan(batch), plan)
            with patch.object(
                fuseep,
                "get_exec",
                return_value=SimpleNamespace(moe=SimpleNamespace(fuseep_mode=2)),
            ):
                self.assertIsNone(fuseep.a3_megamoe_local_plan(batch))
            batch.forward_mode = ForwardMode.DECODE
            self.assertIsNone(fuseep.a3_megamoe_local_plan(batch))
            batch.forward_mode = ForwardMode.EXTEND
            batch.input_ids = batch.input_ids[:26]
            self.assertIsNone(fuseep.a3_megamoe_local_plan(batch))
            batch.input_ids = torch.zeros(32, dtype=torch.int64)
            parallel.moe_ep_group = SimpleNamespace(ranks=attn_group.ranks[::-1])
            self.assertIsNone(fuseep.a3_megamoe_local_plan(batch))

    def test_resident_projection_uses_only_nonresident_runtime_reserve(self):
        from sglang.srt.hardware_backend.npu.attention.dcp_memory import (
            local_projection_reserve_bytes,
        )

        layer = SimpleNamespace(
            use_dsa=True,
            w_vc=torch.empty(2, 5, 3, dtype=torch.bfloat16),
            num_local_heads=2,
            v_head_dim=3,
            kv_lora_rank=5,
            o_proj=SimpleNamespace(output_size=7),
        )
        model = SimpleNamespace(modules=lambda: [layer])
        streamed = local_projection_reserve_bytes(model, 5, 2)
        layer._a3_resident_o = torch.empty(12, 7, dtype=torch.bfloat16)
        resident_o = local_projection_reserve_bytes(model, 5, 2)
        layer.w_vc_full = torch.empty(4, 5, 3, dtype=torch.bfloat16)
        resident_vo = local_projection_reserve_bytes(model, 5, 2)
        self.assertEqual(streamed - resident_o, (12 + 6) * 7 * 2)
        self.assertEqual(resident_o - resident_vo, 12 * 5 * 2)
        self.assertEqual(resident_vo, 3 * 12 * 2)

    def test_padding_fast_path_keeps_routing_ids_even_on_an_empty_rank(self):
        maybe_stub_modules("sgl_kernel_npu")
        from sglang.srt.hardware_backend.npu.moe import topk

        ids = torch.tensor([[7, 1], [3, 6], [4, 2]], dtype=torch.int32)
        recorder = Mock()
        for valid_rows, recording in ((2, True), (0, False), (3, False)):
            with self.subTest(valid_rows=valid_rows, recording=recording):
                recorder.reset_mock()
                recorder.needs_selection_ids.return_value = recording
                with (
                    patch.object(
                        topk.envs.SGLANG_NPU_A3_MEGAMOE_ROUTING_PADDING_FAST_PATH,
                        "get",
                        return_value=True,
                    ),
                    patch.object(
                        topk,
                        "get_exec",
                        return_value=SimpleNamespace(
                            moe=SimpleNamespace(fuseep_mode=3)
                        ),
                    ),
                    patch.object(
                        topk,
                        "get_global_expert_distribution_recorder",
                        return_value=recorder,
                    ),
                    patch.object(topk, "capture_routed_experts_if_allowed"),
                    patch.object(
                        topk, "routing_simulation_enabled", return_value=False
                    ),
                ):
                    result = topk._finalize_topk_npu(
                        topk_ids=ids.clone(),
                        topk_weights=torch.full((3, 2), 0.5),
                        router_logits=torch.zeros(3, 8, dtype=torch.float32),
                        topk_config=SimpleNamespace(num_shared_topk_slots=0),
                        num_token_non_padded=valid_rows,
                        expert_location_dispatch_info=None,
                        layer_id=0,
                    )
                torch.testing.assert_close(result.topk_ids, ids)
                torch.testing.assert_close(
                    result.topk_weights[:valid_rows], torch.full((valid_rows, 2), 0.5)
                )
                torch.testing.assert_close(
                    result.topk_weights[valid_rows:], torch.zeros(3 - valid_rows, 2)
                )
                if recording:
                    torch.testing.assert_close(
                        recorder.on_select_experts.call_args.kwargs["topk_ids"],
                        torch.tensor([[7, 1], [3, 6], [-1, -1]], dtype=torch.int32),
                    )
                else:
                    recorder.on_select_experts.assert_not_called()

    def test_rank_local_residual_uses_the_same_tokens_as_attention(self):
        from sglang.srt.layers.attention.dsa.dsa_token_shard_layout import (
            plan_dsa_token_shard,
        )
        from sglang.srt.models import deepseek_v2

        non_glm = SimpleNamespace(config=SimpleNamespace(model_type="deepseek_v32"))
        self.assertIsNone(
            deepseek_v2.DeepseekV2DecoderLayer._a3_local_projection_plan(non_glm, None)
        )
        plan = plan_dsa_token_shard([5], [100], 2, 1)
        residual = torch.arange(12, dtype=torch.float32).reshape(6, 2)
        attention = torch.tensor([[1.0, 2.0], [3.0, 4.0], [0.0, 0.0]])
        expected_residual = (
            torch.cat((torch.zeros_like(attention), attention)) + residual
        )[3:]

        def norm(hidden, previous):
            summed = hidden + previous
            return torch.nn.functional.rms_norm(summed, (2,)), summed

        stage = SimpleNamespace(post_attention_layernorm=norm)
        for incoming in (residual, residual[3:]):
            stream = SimpleNamespace(residual=incoming, write=Mock())
            flags = Mock()
            with (
                patch.object(
                    deepseek_v2.residual_batch, "stream_of", return_value=stream
                ),
                patch.object(deepseek_v2, "get_forward", return_value=flags),
            ):
                result = deepseek_v2.DeepseekV2DecoderLayer._apply_a3_local_residual(
                    stage, attention, SimpleNamespace(), plan
                )
            torch.testing.assert_close(
                result, torch.nn.functional.rms_norm(expected_residual, (2,))
            )
            torch.testing.assert_close(
                stream.write.call_args.args[0], expected_residual
            )
            flags.set.assert_called_once_with("moe_input_attn_tp_sliced", True)

    def test_rank_local_projection_matches_token_slice_of_tp_sum(self):
        maybe_stub_modules("sgl_kernel_npu")
        from sglang.srt.hardware_backend.npu.modules import (
            deepseek_v2_attention_mla_npu as mla,
        )
        from sglang.srt.layers.attention.dsa.dsa_token_shard_layout import (
            plan_dsa_token_shard,
        )

        plan = plan_dsa_token_shard([5], [100], 2, 1)
        latent = (torch.arange(6 * 4 * 3) % 5).reshape(6, 4, 3).to(torch.bfloat16)
        value = (torch.arange(4 * 3 * 2) % 3).reshape(4, 3, 2).to(torch.bfloat16)
        output = (torch.arange(8 * 4) % 3).reshape(8, 4).to(torch.bfloat16)
        expected = sum(
            torch.einsum(
                "rhd,hdv->rhv", latent[:, start : start + 2], value[start : start + 2]
            ).flatten(1)
            @ output[2 * start : 2 * (start + 2)]
            for start in (0, 2)
        )
        expected[5:].zero_()
        local = latent[plan.local_start : plan.local_end_with_pad].clone()
        local[-1].fill_(float("nan"))
        attention = SimpleNamespace(
            num_local_heads=2, kv_lora_rank=3, v_head_dim=2, w_vc=value[2:]
        )
        group = SimpleNamespace(world_size=2, all_gather_into_tensor=Mock())
        group.all_gather_into_tensor.side_effect = lambda result, shard: result.copy_(
            value if shard.ndim == 3 else output
        )
        with (
            patch.object(
                mla, "get_parallel", return_value=SimpleNamespace(attn_tp_group=group)
            ),
            patch.object(
                mla, "a3_local_output_weight", return_value=output[4:].T.contiguous()
            ),
            patch.object(
                mla,
                "batch_matmul_transpose",
                side_effect=lambda inputs, weights, **_: torch.einsum(
                    "rhd,hdv->rhv", inputs, weights
                ),
            ),
        ):
            streamed = mla._project_local_dsa_rows(attention, local, plan).hidden_states
            self.assertEqual(group.all_gather_into_tensor.call_count, 2)
            group.all_gather_into_tensor.reset_mock()
            attention._a3_resident_o = output
            attention.w_vc_full = value
            resident = mla._project_local_dsa_rows(attention, local, plan).hidden_states
            group.all_gather_into_tensor.assert_not_called()
        torch.testing.assert_close(streamed, expected[3:6], rtol=0, atol=0)
        torch.testing.assert_close(resident, streamed, rtol=0, atol=0)

    def test_capacity_and_dtype_rejected_before_buffer_allocation(self):
        layer = SimpleNamespace(moe_ep_size=2, moe_tp_size=1)
        for rows, dtype, message in (
            (1025, torch.bfloat16, "exceeding"),
            (1, torch.float32, "BF16"),
        ):
            with (
                self.subTest(rows=rows, dtype=dtype),
                patch.object(
                    fuseep,
                    "get_exec",
                    return_value=SimpleNamespace(moe=SimpleNamespace(fuseep_mode=3)),
                ),
                patch.object(fuseep, "_get_fuseep_buffer") as allocate,
            ):
                with self.assertRaisesRegex(ValueError, message):
                    fuseep.forward_fuseep(
                        layer, torch.zeros(rows, 1024, dtype=dtype), None
                    )
                allocate.assert_not_called()

    def test_forward_matches_fuse_mode_api_and_uses_swiglu(self):
        received = {}

        class Buffer:
            def fused_deep_moe(
                self,
                *,
                x,
                topk_idx,
                topk_weights,
                gmm1_permuted_weight,
                gmm1_permuted_weight_scale,
                gmm2_weight,
                gmm2_weight_scale,
                num_max_dispatch_tokens_per_rank,
                num_experts,
                fuse_mode,
                quant_mode,
                activation,
                l1_bias,
                l2_bias,
            ):
                received.update(
                    mode=fuse_mode,
                    quant_mode=quant_mode,
                    activation=activation,
                    ids=topk_idx,
                    weights=topk_weights,
                    bias=l2_bias,
                )
                return x, None

        layer = make_layer()
        self.prepare(layer)
        hidden = torch.zeros(2, 1024, dtype=torch.bfloat16)
        topk = SimpleNamespace(
            topk_ids=torch.zeros(2, 1, dtype=torch.int64),
            topk_weights=torch.ones(2, 1, dtype=torch.bfloat16),
        )
        with (
            patch.object(
                fuseep,
                "get_exec",
                return_value=SimpleNamespace(moe=SimpleNamespace(fuseep_mode=3)),
            ),
            patch.object(fuseep, "_get_fuseep_buffer", return_value=Buffer()),
        ):
            self.assertIs(fuseep.forward_fuseep(layer, hidden, topk), hidden)
        self.assertEqual(
            (received["mode"], received["quant_mode"], received["activation"]),
            (3, 1, "swiglu"),
        )
        self.assertEqual(received["ids"].dtype, torch.int32)
        self.assertEqual(received["weights"].dtype, torch.float32)
        self.assertIs(received["bias"], layer.w2_scale_bias)

    def test_activation_and_precision_matrix(self):
        received = {}

        class Buffer:
            def fused_deep_moe(
                self,
                *,
                x,
                topk_idx,
                topk_weights,
                gmm1_permuted_weight,
                gmm1_permuted_weight_scale,
                gmm2_weight,
                gmm2_weight_scale,
                num_max_dispatch_tokens_per_rank,
                num_experts,
                fuse_mode,
                quant_mode,
                activation,
                l1_bias,
                l2_bias,
                beta=4.0,
                linear_beta=25.0,
            ):
                received.update(
                    mode=quant_mode,
                    activation=activation,
                    beta=beta,
                    linear_beta=linear_beta,
                    scale=gmm1_permuted_weight_scale,
                    bias=l1_bias,
                )
                return x, None

        cases = (
            ("silu", None, None, "swiglu", 4.0, 25.0),
            ("swiglu", None, None, "swiglu", 4.0, 25.0),
            ("situ", 2.0, 16.0, "situ", 2.0, 16.0),
            ("situ", None, None, "situ", 4.0, None),
            ("situglu", 3.0, None, "situ", 3.0, None),
        )
        hidden = torch.zeros(1, 1024, dtype=torch.bfloat16)
        topk = SimpleNamespace(
            topk_ids=torch.zeros(1, 1, dtype=torch.int64), topk_weights=torch.ones(1, 1)
        )
        for precision in ("bf16", "w8a8", "w4a8"):
            for activation, alpha, clamp, expected, beta, linear_beta in cases:
                with self.subTest(
                    precision=precision, activation=activation, clamp=clamp
                ):
                    layer = make_layer(
                        w4a8=precision == "w4a8", bf16=precision == "bf16"
                    )
                    layer.moe_runner_config.activation = activation
                    layer.moe_runner_config.gemm1_alpha = alpha
                    layer.moe_runner_config.gemm1_clamp_limit = clamp
                    self.prepare(layer)
                    with (
                        patch.object(
                            fuseep,
                            "get_exec",
                            return_value=SimpleNamespace(
                                moe=SimpleNamespace(fuseep_mode=3)
                            ),
                        ),
                        patch.object(
                            fuseep, "_get_fuseep_buffer", return_value=Buffer()
                        ),
                    ):
                        self.assertIs(
                            fuseep.forward_fuseep(layer, hidden, topk), hidden
                        )
                    self.assertEqual(
                        (
                            received["activation"],
                            received["beta"],
                            received["linear_beta"],
                        ),
                        (expected, beta, linear_beta),
                    )
                    self.assertEqual(received["mode"], 0 if precision == "bf16" else 1)
                    self.assertEqual(received["scale"] is None, precision == "bf16")
                    self.assertEqual(received["bias"] is None, precision != "w4a8")

    def test_bf16_weight_layout_and_post_load_hook(self):
        layer = make_layer(bf16=True)
        first = layer.w13_weight[0].transpose(-2, -1).contiguous()
        second = layer.w2_weight[0].transpose(-2, -1).contiguous()
        kernel = layer.w13_kernel
        with (
            patch(
                "sglang.srt.runtime_context.get_exec",
                return_value=SimpleNamespace(moe=SimpleNamespace(fuseep_mode=3)),
            ),
            patch(
                "sglang.srt.layers.moe.get_moe_a2a_backend",
                return_value=SimpleNamespace(is_ascend_fuseep=lambda: True),
            ),
            patch.object(
                fuseep,
                "get_exec",
                return_value=SimpleNamespace(moe=SimpleNamespace(fuseep_mode=3)),
            ),
            patch.object(fuseep, "npu_format_cast", side_effect=lambda x: x),
            patch.object(fuseep, "_check_mega_moe_support"),
            patch.object(kernel, "_set_moe_dispatch_dtype") as dtype,
        ):
            kernel.process_weights_after_loading(layer, "w13")
            kernel.process_weights_after_loading(layer, "w2")
            dtype.assert_called_once_with(layer, "bf16")
        torch.testing.assert_close(layer.w13_weight[0], first)
        torch.testing.assert_close(layer.w2_weight[0], second)
        self.assertEqual(layer._mega_moe_quant_mode, 0)
        self.assertFalse(hasattr(layer, "w13_weight_scale"))

    def test_bf16_rejects_bias_and_fp16_before_mutation(self):
        for invalid in ("bias", "dtype"):
            with self.subTest(invalid=invalid):
                layer = make_layer(bf16=True)
                before = layer.w13_weight
                if invalid == "bias":
                    layer.w2_weight_bias = torch.nn.Parameter(
                        torch.zeros(1, 1024), requires_grad=False
                    )
                else:
                    layer.w2_weight.data = layer.w2_weight.data.to(torch.float16)
                with self.assertRaises(ValueError):
                    self.prepare(layer)
                self.assertIs(layer.w13_weight, before)
                self.assertFalse(getattr(layer, "_mega_moe_weights_processed", False))

    def test_other_activation_contracts_are_not_silently_reinterpreted(self):
        config = dict(
            activation="silu",
            gemm1_alpha=None,
            gemm1_clamp_limit=None,
            swiglu_limit=None,
        )
        cases = (
            dict(activation="gelu"),
            dict(activation="npu_swiglu_oai"),
            dict(swiglu_limit=7.0),
            dict(is_gated=False),
            dict(gemm1_beta=1.0),
            dict(apply_router_weight_on_input=True),
            dict(no_combine=True),
            dict(activation="situ", gemm1_alpha=float("nan")),
            dict(activation="situ", gemm1_clamp_limit=-1.0),
        )
        for changes in cases:
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                fuseep._mega_moe_activation(SimpleNamespace(**(config | changes)))

    def test_mixed_or_unknown_precision_is_rejected_before_conversion(self):
        for replacement in (object(), object.__new__(NPUUnquantMoEMethod)):
            layer = make_layer()
            before = layer.w13_weight
            layer.w2_kernel = replacement
            with self.assertRaisesRegex(ValueError, "homogeneous"):
                self.prepare(layer)
            self.assertIs(layer.w13_weight, before)

    def test_cann92_a3_intermediate_boundary(self):
        layer = make_layer(intermediate=3584)
        self.prepare(layer)
        self.assertEqual(layer.w13_weight[0].shape, (1024, 896))
        self.assertEqual(layer.w2_weight[0].shape, (3584, 128))
        outside = make_layer(intermediate=4096)
        with self.assertRaisesRegex(ValueError, "Expert geometry"):
            self.prepare(outside)

    def test_identity_swiglu_parameters_are_supported(self):
        config = SimpleNamespace(
            activation="swiglu", gemm1_alpha=1.0, gemm1_clamp_limit=None, swiglu_limit=0
        )
        self.assertEqual(fuseep._mega_moe_activation(config), dict(activation="swiglu"))

    def test_modes_one_and_two_keep_the_existing_invocation(self):
        hidden = torch.zeros(1, 1024, dtype=torch.bfloat16)
        layer = make_layer(w4a8=False)
        topk = SimpleNamespace(
            topk_ids=torch.zeros(1, 1, dtype=torch.int64), topk_weights=torch.ones(1, 1)
        )
        for mode in (1, 2):
            buffer = SimpleNamespace(fused_deep_moe=Mock(return_value=(hidden, None)))
            with (
                self.subTest(mode=mode),
                patch.object(
                    fuseep,
                    "get_exec",
                    return_value=SimpleNamespace(moe=SimpleNamespace(fuseep_mode=mode)),
                ),
                patch.object(fuseep, "_get_fuseep_buffer", return_value=buffer),
            ):
                self.assertIs(fuseep.forward_fuseep(layer, hidden, topk), hidden)
            self.assertEqual(buffer.fused_deep_moe.call_args.kwargs["fuse_mode"], mode)
            self.assertNotIn("activation", buffer.fused_deep_moe.call_args.kwargs)

    def test_native_int_operator_contract_is_checked(self):
        def operator(
            x,
            topk_ids,
            topk_weights,
            l1_weights,
            l2_weights,
            sym_buffer,
            *,
            l1_weights_sf=None,
            l2_weights_sf=None,
            l1_bias=None,
            l2_bias=None,
            x_active_mask=None,
            activation="swiglu",
            activation_params=None,
        ):
            return x

        self.assertIn("activation_params", fuseep._check_mega_moe_operator(operator))

    def test_operator_without_activation_params_requires_cann_update(self):
        def operator(
            x,
            topk_ids,
            topk_weights,
            l1_weights,
            l2_weights,
            sym_buffer,
            *,
            l1_weights_sf=None,
            l2_weights_sf=None,
            l1_bias=None,
            l2_bias=None,
            x_active_mask=None,
            activation="swiglu",
        ):
            return x

        with self.assertRaisesRegex(RuntimeError, "activation_params"):
            fuseep._check_mega_moe_operator(operator)

    def test_dependency_loader_owns_operator_compatibility(self):
        def compatible(**kwargs):
            return None

        def public_operator(x):
            return x

        class Buffer:
            def fused_deep_moe(
                self,
                *,
                fuse_mode,
                quant_mode,
                activation,
                beta,
                linear_beta,
                l1_bias,
                l2_bias,
            ):
                pass

        def module(name, **attributes):
            result = ModuleType(name)
            result.__file__ = "/dependency/" + name + ".py"
            result.__dict__.update(attributes)
            return result

        def loader():
            return lambda: None, compatible

        strategy = module(
            "fused_strategy", MegaMoeStrategy=SimpleNamespace(_load_mega_moe_ops=loader)
        )
        packages = {
            "deep_ep": module("deep_ep", Buffer=Buffer),
            "deep_ep.buffer": module(
                "deep_ep.buffer", FuseMode=SimpleNamespace(MEGA_MOE=3)
            ),
            "deep_ep.strategies": module("deep_ep.strategies", fused_strategy=strategy),
            "cann_ops_transformer": module("cann_ops_transformer"),
            "cann_ops_transformer.ops": module(
                "cann_ops_transformer.ops",
                mega_moe=public_operator,
                get_symm_buffer_for_mega_moe=lambda: None,
            ),
        }
        fuseep._check_mega_moe_support.cache_clear()
        self.addCleanup(fuseep._check_mega_moe_support.cache_clear)
        with (
            patch.dict(sys.modules, packages),
            patch.object(
                torch,
                "npu",
                SimpleNamespace(get_device_name=lambda: "Ascend910_9382"),
                create=True,
            ),
            patch.object(fuseep.importlib.metadata, "version", return_value="test"),
        ):
            _, operator = fuseep._check_mega_moe_support()
        self.assertIs(operator, compatible)

    def test_mode_three_cli_and_unsupported_combinations(self):
        from sglang.srt.arg_groups.overrides import _a2a_fusion_adjustments
        from sglang.srt.server_args import ServerArgs

        parser = argparse.ArgumentParser()
        ServerArgs.add_cli_args(parser)
        args = parser.parse_args(["--model-path", "dummy", "--fuseep-mode", "3"])
        self.assertEqual(args.fuseep_mode, 3)

        valid = dict(
            fuseep_mode=3,
            moe_a2a_backend="ascend_fuseep",
            device="npu",
            quantization="modelslim",
            disable_shared_experts_fusion=True,
            speculative_algorithm=None,
            enable_eplb=False,
        )
        self.assertEqual(_a2a_fusion_adjustments(SimpleNamespace(**valid)), {})
        self.assertEqual(
            _a2a_fusion_adjustments(
                SimpleNamespace(**(valid | dict(quantization=None)))
            ),
            {},
        )
        for changes in (
            dict(device="cuda"),
            dict(moe_a2a_backend="none"),
            dict(quantization="fp8"),
            dict(disable_shared_experts_fusion=False),
            dict(speculative_algorithm="EAGLE"),
            dict(enable_eplb=True),
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                _a2a_fusion_adjustments(SimpleNamespace(**(valid | changes)))


if __name__ == "__main__":
    unittest.main()
