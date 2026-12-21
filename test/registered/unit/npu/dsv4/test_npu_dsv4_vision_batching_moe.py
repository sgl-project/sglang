"""CPU unit coverage for DeepSeek-V4 packed vision and vision-aware MoE routing."""

import ast
import inspect
import textwrap
import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

# Loaded before the NPU stubs below so transformers sees a CPU-only environment.
import sglang.srt.hf_transformers  # noqa: F401
from sglang.test.ascend.test_ascend_utils import maybe_stub_npu
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=40, suite="extra-a-test-npu")

maybe_stub_npu()

from sglang.srt.batch_overlap.operations import _StateDict  # noqa: E402
from sglang.srt.configs.deepseek_v4 import DeepSeekV4Config  # noqa: E402
from sglang.srt.layers.attention.vision import VisionAttention  # noqa: E402
from sglang.srt.layers.layernorm import RMSNorm  # noqa: E402
from sglang.srt.layers.moe.topk import TopKConfig  # noqa: E402
from sglang.srt.layers.quantization.modelslim.modelslim import (  # noqa: E402
    npu_wrapper_rmsnorm_forward,
    npu_wrapper_rmsnorm_init,
)
from sglang.srt.model_executor.runner.prefill_cuda_graph_runner import (  # noqa: E402
    PrefillCudaGraphRunner,
)
from sglang.srt.models.deepseek_v2 import DeepseekV2MoE  # noqa: E402
from sglang.srt.models.deepseek_v4 import (  # noqa: E402
    DeepseekV4ForCausalLM,
    _engram_image_token_id,
)
from sglang.srt.models.deepseek_v41_vit import Aligner, ViT  # noqa: E402
from sglang.srt.multimodal.deepseek_v41_image_processing import (  # noqa: E402
    image_token_types,
)
from sglang.srt.multimodal.dsv41.vl_routing import vision_topk  # noqa: E402
from sglang.srt.runtime_context import get_context, get_parallel  # noqa: E402


def _vision_args():
    return SimpleNamespace(
        vision_patch_size=2,
        vision_dim=16,
        vision_n_heads=4,
        vision_inter_dim=32,
        vision_n_layers=1,
        vision_rope_theta=10000.0,
        vision_downsample_ratio=2,
        dim=8,
        hidden_size=8,
    )


def _image_feature_model(vision, aligner, args):
    return SimpleNamespace(
        vision=vision,
        aligner=aligner,
        config=SimpleNamespace(**vars(args)),
        image_start=torch.full((args.dim,), -1.0),
        image_newline=torch.full((args.dim,), -2.0),
        image_end=torch.full((args.dim,), -3.0),
    )


def _image_item(patches, h, w):
    return SimpleNamespace(
        feature=patches,
        n_vit_h=h,
        n_vit_w=w,
        model_specific_data={},
        reconstruct=lambda device_index: None,
    )


def _runner_is_dsv41_expression():
    tree = ast.parse(
        textwrap.dedent(inspect.getsource(PrefillCudaGraphRunner.__init__))
    )
    assignment = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Attribute) and target.attr == "is_dsv41_model"
            for target in node.targets
        )
    )
    return compile(ast.Expression(assignment.value), "<is_dsv41_model>", "eval")


def _load_weights_skip_group():
    tree = ast.parse(
        textwrap.dedent(inspect.getsource(DeepseekV4ForCausalLM.load_weights))
    )
    initial = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.Assign)
        and any(
            isinstance(target, ast.Name) and target.id == "skip_group"
            for target in node.targets
        )
    )
    decision = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.If)
        and "has_dsv4_vision" in ast.dump(node.test)
        and "skip_group" in ast.dump(node)
    )
    function = ast.FunctionDef(
        name="classify_skip_group",
        args=ast.arguments(
            posonlyargs=[],
            args=[ast.arg(arg="self"), ast.arg(arg="name")],
            kwonlyargs=[],
            kw_defaults=[],
            defaults=[],
        ),
        body=[initial, decision, ast.Return(ast.Name(id="skip_group", ctx=ast.Load()))],
        decorator_list=[],
    )
    module = ast.fix_missing_locations(ast.Module(body=[function], type_ignores=[]))
    namespace = dict(DeepseekV4ForCausalLM.load_weights.__globals__)
    exec(compile(module, "<load_weights skip_group>", "exec"), namespace)
    return namespace["classify_skip_group"]


class TestViTForwardPacked(CustomTestCase):
    def setUp(self):
        self.enterContext(torch.random.fork_rng(devices=[]))
        self.enterContext(
            get_parallel().override(
                tp_group=SimpleNamespace(
                    world_size=1, rank_in_group=0, rank=0, device_group=None
                ),
                tp_size=1,
                tp_rank=0,
            )
        )
        self.enterContext(
            get_context().override_server_args(
                device="cpu", mm_attention_backend="sdpa", mm_process_config={}
            )
        )
        self.enterContext(
            patch.object(
                VisionAttention, "_determine_attention_backend", return_value="sdpa"
            )
        )
        torch.manual_seed(1426)
        self.vit = ViT(_vision_args()).eval()
        with torch.no_grad():
            for param in self.vit.parameters():
                nn.init.normal_(param, mean=0.0, std=0.02)

    def test_empty_grids_return_empty_vision_tensor(self):
        output = self.vit.forward_packed(torch.empty(0, 3, 2, 2), [])
        self.assertEqual(output.shape, (0, 16))
        self.assertEqual(output.dtype, torch.float32)

    def test_single_grid_matches_forward_exactly(self):
        patches = torch.randn(15, 3, 2, 2)
        with torch.no_grad():
            expected = self.vit(patches, 3, 5)
            actual = self.vit.forward_packed(patches, [(3, 5)])
        torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    def test_variable_grids_match_sequential_forward(self):
        grids = [(4, 4), (3, 5), (2, 6), (5, 3)]
        patches = torch.randn(sum(h * w for h, w in grids), 3, 2, 2)
        with torch.no_grad():
            expected = torch.cat(
                [
                    self.vit(image, h, w)
                    for image, (h, w) in zip(
                        patches.split([h * w for h, w in grids]), grids
                    )
                ]
            )
            actual = self.vit.forward_packed(patches, grids)
        torch.testing.assert_close(actual, expected, rtol=0, atol=1e-5)

    def test_invalid_packed_token_counts_raise(self):
        for grids, rows in (([(4, 4), (3, 5)], 30), ([(0, 4), (2, 2)], 4)):
            with self.subTest(grids=grids, rows=rows):
                with self.assertRaises(ValueError):
                    self.vit.forward_packed(torch.randn(rows, 3, 2, 2), grids)


class TestDeepseekV4PackedImageFeature(CustomTestCase):
    def setUp(self):
        self.enterContext(torch.random.fork_rng(devices=[]))
        self.enterContext(
            get_parallel().override(
                tp_group=SimpleNamespace(
                    world_size=1, rank_in_group=0, rank=0, device_group=None
                ),
                tp_size=1,
                tp_rank=0,
            )
        )
        self.enterContext(
            get_context().override_server_args(
                device="cpu", mm_attention_backend="sdpa", mm_process_config={}
            )
        )
        self.enterContext(
            patch.object(
                VisionAttention, "_determine_attention_backend", return_value="sdpa"
            )
        )
        torch.manual_seed(1426)
        args = _vision_args()
        self.model = _image_feature_model(ViT(args).eval(), Aligner(args).eval(), args)
        with torch.no_grad():
            for module in (self.model.vision, self.model.aligner):
                for param in module.parameters():
                    nn.init.normal_(param, mean=0.0, std=0.02)

    def test_packed_spans_match_sequential_single_image_spans(self):
        grids = [(4, 4), (3, 5), (2, 6), (5, 3)]
        items = [_image_item(torch.randn(h * w, 3, 2, 2), h, w) for h, w in grids]
        with (
            patch.object(
                self.model.vision,
                "forward_packed",
                wraps=self.model.vision.forward_packed,
            ) as packed,
            torch.no_grad(),
        ):
            actual = DeepseekV4ForCausalLM.get_image_feature(self.model, items)
        packed.assert_called_once()

        for item, span in zip(items, actual):
            h, w = item.n_vit_h, item.n_vit_w
            features = self.model.aligner(self.model.vision(item.feature, h, w), h, w)
            r = self.model.config.vision_downsample_ratio
            types = image_token_types((h + r - 1) // r, (w + r - 1) // r)
            expected = torch.empty(len(types), self.model.config.hidden_size)
            expected[types == 0] = self.model.image_start
            expected[types == 1] = features
            expected[types == 2] = self.model.image_newline
            expected[types == 3] = self.model.image_end
            torch.testing.assert_close(span, expected, rtol=0, atol=1e-5)

    def test_empty_items_return_no_spans(self):
        self.assertEqual(
            DeepseekV4ForCausalLM.get_image_feature(SimpleNamespace(), []), []
        )


class TestDeepseekV4RegressionClosures(CustomTestCase):
    def test_engram_blocks_images_even_for_language_model_only_v41(self):
        config = DeepSeekV4Config(
            model_type="deepseek_v41",
            vision_n_layers=32,
            language_model_only=True,
        )
        self.assertEqual(_engram_image_token_id(config), config.image_token_id)

    def test_engram_ignores_plain_text_v4(self):
        config = DeepSeekV4Config(model_type="deepseek_v4", vision_n_layers=0)
        self.assertIsNone(_engram_image_token_id(config))

    def test_plain_text_v4_does_not_skip_vision_gate_bias(self):
        classify = _load_weights_skip_group()
        text_model = SimpleNamespace(
            config=DeepSeekV4Config(model_type="deepseek_v4", vision_n_layers=0),
            vision=None,
        )
        name = "model.layers.0.mlp.gate.e_score_correction_bias_vl"
        self.assertIsNone(classify(text_model, name))

    def test_vision_checkpoint_skips_absent_vision_modules(self):
        classify = _load_weights_skip_group()
        vision_model = SimpleNamespace(
            config=DeepSeekV4Config(model_type="deepseek_v41", vision_n_layers=32),
            vision=None,
        )
        self.assertEqual(
            classify(vision_model, "vision.patch_embed.proj.weight"), "vision"
        )
        self.assertEqual(
            classify(
                vision_model, "model.layers.0.mlp.gate.e_score_correction_bias_vl"
            ),
            "gate.bias_vl",
        )


class _CapturingExperts:
    def __call__(self, hidden_states, topk_output):
        self.topk_output = topk_output
        return hidden_states


class _Recorder:
    def with_current_layer(self, layer_id):
        return nullcontext()

    def on_select_experts(self, topk_ids):
        pass


class TestDeepseekV2VisionTopK(CustomTestCase):
    def setUp(self):
        self.input_ids = torch.tensor([99, 1, 99, 1])
        self.logits = torch.tensor(
            [
                [0.1, -0.2, 0.3, 0.4],
                [0.4, 0.3, -0.2, 0.1],
                [-0.3, 0.2, 0.5, 0.0],
                [0.2, 0.2, 0.2, 0.2],
            ]
        )
        self.hidden_states = torch.randn(4, 3)
        router = SimpleNamespace(
            routing_inputs=lambda: (None, None),
            topk_config=TopKConfig(top_k=2, routed_scaling_factor=1.0),
        )
        self.moe = SimpleNamespace(
            topk=router,
            gate=SimpleNamespace(
                e_score_correction_bias=torch.zeros(4),
                e_score_correction_bias_vl=torch.tensor([-2.0, 0.0, 2.0, 1.0]),
            ),
            config=SimpleNamespace(image_token_id=99),
            layer_id=0,
            is_hash=False,
            _fuse_shared_experts_inside_sbo=False,
            is_nextn=False,
            num_fused_shared_experts=1,
            alt_stream=None,
            routed_scaling_factor=1.0,
            routed_scaling_factor_fused_in_topk=True,
            experts=_CapturingExperts(),
        )
        self.moe.gate = lambda hidden_states, forward_batch: self.logits
        self.moe.gate.e_score_correction_bias = torch.zeros(4)
        self.moe.gate.e_score_correction_bias_vl = torch.tensor([-2.0, 0.0, 2.0, 1.0])
        self.enterContext(
            patch(
                "sglang.srt.models.deepseek_v2.get_global_expert_distribution_recorder",
                return_value=_Recorder(),
            )
        )
        self.enterContext(
            patch(
                "sglang.srt.multimodal.dsv41.vl_routing."
                "get_global_expert_distribution_recorder",
                return_value=_Recorder(),
            )
        )
        self.enterContext(
            patch("sglang.srt.multimodal.dsv41.vl_routing.is_cuda", return_value=False)
        )
        self.enterContext(patch("sglang.srt.models.deepseek_v2._is_hip", False))
        self.enterContext(
            patch(
                "sglang.srt.models.deepseek_v2.envs."
                "SGLANG_BLACKWELL_OVERLAP_SHARED_EXPERTS_OUTSIDE_SBO.get",
                return_value=False,
            )
        )
        self.enterContext(
            patch(
                "sglang.srt.multimodal.dsv41.vl_routing.get_moe_a2a_backend",
                return_value=SimpleNamespace(is_megamoe=lambda: False),
            )
        )
        self.enterContext(
            patch(
                "sglang.srt.multimodal.dsv41.vl_routing.routing_simulation_enabled",
                return_value=False,
            )
        )

    def _assert_matches_vision_topk(self, actual):
        expected = vision_topk(self.moe, self.logits, self.input_ids)
        self.assertEqual(int((actual.topk_ids != expected.topk_ids).sum()), 0)
        self.assertEqual(int((actual.topk_weights != expected.topk_weights).sum()), 0)

    def test_forward_deepep_uses_vision_topk(self):
        output = DeepseekV2MoE.forward_deepep(
            self.moe,
            self.hidden_states,
            SimpleNamespace(input_ids=self.input_ids),
            input_ids_global=self.input_ids,
            use_vision_topk=True,
        )
        self.assertIs(output, self.hidden_states)
        self._assert_matches_vision_topk(self.moe.experts.topk_output)

    def test_op_select_experts_uses_vision_topk(self):
        state = _StateDict()
        state.router_logits = self.logits
        state.hidden_states_mlp_input = self.hidden_states
        state.forward_batch = SimpleNamespace(input_ids=self.input_ids)
        DeepseekV2MoE.op_select_experts(self.moe, state)
        self._assert_matches_vision_topk(state.topk_output)

    def test_both_paths_reject_mismatched_input_id_rows(self):
        bad_ids = torch.tensor([99, 1])
        with self.assertRaisesRegex(ValueError, "rows to match"):
            DeepseekV2MoE.forward_deepep(
                self.moe,
                self.hidden_states,
                SimpleNamespace(input_ids=bad_ids),
                input_ids_global=bad_ids,
                use_vision_topk=True,
            )
        state = _StateDict()
        state.router_logits = self.logits
        state.hidden_states_mlp_input = self.hidden_states
        state.forward_batch = SimpleNamespace(input_ids=bad_ids)
        with self.assertRaisesRegex(ValueError, "rows to match"):
            DeepseekV2MoE.op_select_experts(self.moe, state)


class _ModelSlimRMSNorm(RMSNorm):
    # Mirror _patch_rmsnorm_with_bias without changing RMSNorm process-wide.
    __init__ = npu_wrapper_rmsnorm_init(RMSNorm.__init__)
    forward_npu = npu_wrapper_rmsnorm_forward(RMSNorm.forward_npu)


class TestPrefillDsv41AndModelSlimNorm(CustomTestCase):
    def test_runner_model_classification(self):
        expression = _runner_is_dsv41_expression()
        namespace = PrefillCudaGraphRunner.__init__.__globals__
        cases = [
            (DeepSeekV4Config(model_type="deepseek_v4", vision_n_layers=32), True),
            (DeepSeekV4Config(model_type="deepseek_v41", vision_n_layers=32), True),
            (DeepSeekV4Config(model_type="deepseek_v41", vision_n_layers=0), True),
            (
                DeepSeekV4Config(
                    model_type="deepseek_v4",
                    vision_n_layers=32,
                    language_model_only=True,
                ),
                False,
            ),
            (DeepSeekV4Config(model_type="deepseek_v4", vision_n_layers=0), False),
            (SimpleNamespace(), False),
        ]
        for config, expected in cases:
            with self.subTest(config=config):
                actual = eval(expression, namespace, {"hf_cfg": config})
                self.assertEqual(actual, expected)

    def test_modelslim_norm_bias_and_native_delegation(self):
        x = torch.tensor([[1.0, -2.0, 3.0, -4.0]])
        npu = self.enterContext(patch.object(_ModelSlimRMSNorm, "forward_npu"))
        # The constructor binds forward_native, so install the spy first.
        with patch.object(
            _ModelSlimRMSNorm,
            "forward_native",
            autospec=True,
            side_effect=RMSNorm.forward_native,
        ) as native:
            norm = _ModelSlimRMSNorm(4, weight_dtype=torch.float32, force_native=True)
            self.assertTrue(norm.ignore_anti)
            self.assertFalse(hasattr(norm, "bias"))
            self.assertEqual(norm._forward_method, norm.forward_native)
            out = norm(x)
            native.assert_called_once_with(norm, x)
            npu.assert_not_called()
            torch.testing.assert_close(out, RMSNorm.forward_native(norm, x))

    def test_modelslim_norm_bias_free_forward_npu(self):
        norm = _ModelSlimRMSNorm(4, force_native=True)
        x = torch.ones(1, 4)
        residual, post = x * 2, x * 3
        with patch("sglang.srt.layers.layernorm.npu_norm_ops", create=True) as ops:
            expected, expected_residual = x * 4, x * 6
            ops.add_rms_norm.return_value = (expected, None, expected_residual)
            out, residual_out = norm.forward_npu(x, residual, post)
            ops.add_rms_norm.assert_called_once()
            combined, kernel_x, *_ = ops.add_rms_norm.call_args.args
            torch.testing.assert_close(combined, residual + post)
            self.assertIs(kernel_x, x)
            self.assertIs(out, expected)
            self.assertIs(residual_out, expected_residual)

    def test_modelslim_norm_quantized_bias(self):
        norm = _ModelSlimRMSNorm(4, weight_dtype=torch.float32, force_native=False)
        self.assertTrue(norm.ignore_anti)
        self.assertIsInstance(norm.bias, nn.Parameter)
        self.assertFalse(norm.bias.requires_grad)
        torch.testing.assert_close(norm.bias, torch.zeros(4, dtype=torch.float32))

        norm.bias.fill_(2.0)
        x = torch.ones(1, 4)
        with patch(
            "sglang.srt.layers.quantization.modelslim.modelslim.npu_norm_ops",
            create=True,
        ) as ops:
            ops.rms_norm.return_value = (x,)
            torch.testing.assert_close(norm.forward_npu(x), x + 2.0)
            ops.rms_norm.assert_called_once()


if __name__ == "__main__":
    unittest.main()
