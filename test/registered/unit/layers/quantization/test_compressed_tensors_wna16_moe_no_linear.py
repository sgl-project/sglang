import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.layers.moe import MoeRunnerBackend
from sglang.srt.layers.moe.moe_runner import MoeRunnerConfig
from sglang.srt.layers.quantization.compressed_tensors import compressed_tensors
from sglang.srt.layers.quantization.compressed_tensors.compressed_tensors import (
    CompressedTensorsConfig,
)
from sglang.srt.layers.quantization.compressed_tensors.schemes import (
    CompressedTensorsW4AFP8MoE,
    CompressedTensorsWNA16MoE,
    CompressedTensorsWNA16TritonMoE,
    XPUCompressedTensorsWNA16MoE,
)
from sglang.srt.runtime_context import override_platform
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

_WNA16_MOE_SCHEMES = (CompressedTensorsWNA16MoE, CompressedTensorsWNA16TritonMoE)
EXPERTS_LAYER = "model.layers.0.mlp.experts"
PER_LAYER_EXPERT_TARGETS = [
    f"{EXPERTS_LAYER}.0.gate_proj",
    f"{EXPERTS_LAYER}.0.up_proj",
    f"{EXPERTS_LAYER}.0.down_proj",
]


def _make_wna16_moe_config(targets, num_bits, **weight_overrides):
    weights = {
        "num_bits": num_bits,
        "type": "int",
        "symmetric": True,
        "strategy": "group",
        "group_size": 128,
    }
    weights.update(weight_overrides)
    return {
        "quant_method": "compressed-tensors",
        "format": "pack-quantized",
        "config_groups": {
            "group_0": {
                "targets": targets,
                "weights": weights,
                "input_activations": None,
            }
        },
        "ignore": ["lm_head", "re:.*self_attn.*", "re:.*mlp.gate$"],
    }


def _pack_int32_along_k(codes):
    """Pack [E, K, N] 4-bit codes as compressed-tensors does: [E, K // 8, N] int32."""
    experts, k, n = codes.shape
    words = torch.zeros(experts, k // 8, n, dtype=torch.int64)
    for i in range(8):
        words |= codes[:, i::8, :].to(torch.int64) << (4 * i)
    words = torch.where(words >= 2**31, words - 2**32, words)
    return torch.nn.Parameter(words.to(torch.int32), requires_grad=False)


def _signed_nibbles(packed):
    """Decode [E, N, K // 2] uint8, low nibble first, as two's-complement INT4."""
    low, high = (packed & 0xF).to(torch.int64), (packed >> 4).to(torch.int64)
    nibbles = torch.stack((low, high), dim=-1).flatten(-2)
    return torch.where(nibbles >= 8, nibbles - 16, nibbles)


class TestWNA16MoENoLinearGroup(CustomTestCase):
    def setUp(self):
        # The XPU branch keys on a module-level flag, so pin it off unless a test turns it on.
        patcher = mock.patch.object(compressed_tensors, "_is_xpu", False)
        patcher.start()
        self.addCleanup(patcher.stop)

    def _assert_wna16_moe(self, config_dict, expected_bits):
        quant_config = CompressedTensorsConfig.from_config(config_dict)
        self.assertNotIn("Linear", quant_config.target_scheme_map)

        layer = torch.nn.Module()
        scheme = quant_config.get_moe_scheme(layer, layer_name=EXPERTS_LAYER)

        self.assertIsInstance(scheme, _WNA16_MOE_SCHEMES)
        self.assertEqual(scheme.num_bits, expected_bits)
        self.assertEqual(scheme.group_size, 128)

    def test_regex_expert_targets_int4(self):
        config = _make_wna16_moe_config(["re:.*mlp.experts.*"], num_bits=4)
        self._assert_wna16_moe(config, expected_bits=4)

    def test_regex_expert_targets_int8(self):
        config = _make_wna16_moe_config(["re:.*mlp.experts.*"], num_bits=8)
        self._assert_wna16_moe(config, expected_bits=8)

    def test_per_layer_fqn_expert_targets_int4(self):
        config = _make_wna16_moe_config(PER_LAYER_EXPERT_TARGETS, num_bits=4)
        self._assert_wna16_moe(config, expected_bits=4)

    def test_w4afp8_uses_the_matched_expert_group(self):
        config = _make_wna16_moe_config(["re:.*mlp.experts.*"], num_bits=4)
        config["config_groups"]["group_0"]["input_activations"] = {
            "num_bits": 8,
            "type": "float",
            "symmetric": True,
            "strategy": "token",
            "dynamic": True,
        }
        for has_linear in (False, True):
            with self.subTest(has_linear=has_linear):
                if has_linear:
                    config["config_groups"]["linear"] = _make_wna16_moe_config(
                        ["Linear"], num_bits=8, group_size=64
                    )["config_groups"]["group_0"]
                quant_config = CompressedTensorsConfig.from_config(config)
                layer = torch.nn.Module()
                scheme = quant_config.get_moe_scheme(layer, layer_name=EXPERTS_LAYER)

                self.assertIsInstance(scheme, CompressedTensorsW4AFP8MoE)
                scheme.create_weights(layer, 1, 4096, 256, torch.float16)
                self.assertEqual(layer.w13_weight_packed.shape[-1], 512)
                self.assertEqual(layer.w13_weight_scale.shape[-1], 32)
                self.assertEqual(layer.w2_weight_scale.shape[-1], 2)

    def test_w4afp8_rejects_group64_expert_override(self):
        config = _make_wna16_moe_config(["Linear"], num_bits=4)
        expert_group = _make_wna16_moe_config(
            PER_LAYER_EXPERT_TARGETS, num_bits=4, group_size=64
        )["config_groups"]["group_0"]
        expert_group["input_activations"] = {
            "num_bits": 8,
            "type": "float",
            "symmetric": True,
            "strategy": "token",
            "dynamic": True,
        }
        config["config_groups"]["experts"] = expert_group
        quant_config = CompressedTensorsConfig.from_config(config)
        with self.assertRaisesRegex(ValueError, "requires group_size=128, got 64"):
            quant_config.get_moe_scheme(torch.nn.Module(), layer_name=EXPERTS_LAYER)

    def test_blackwell_int4_auto_uses_triton(self):
        for group_size in (32, 128):
            with self.subTest(group_size=group_size):
                quant_config = CompressedTensorsConfig.from_config(
                    _make_wna16_moe_config(
                        ["re:.*mlp.experts.*"],
                        num_bits=4,
                        group_size=group_size,
                    )
                )

                with (
                    mock.patch.object(
                        compressed_tensors,
                        "get_moe_runner_backend",
                        return_value=MoeRunnerBackend.AUTO,
                    ),
                    override_platform(is_sm100=True),
                ):
                    scheme = quant_config.get_moe_scheme(
                        torch.nn.Module(), layer_name=EXPERTS_LAYER
                    )

                self.assertIsInstance(scheme, CompressedTensorsWNA16TritonMoE)

    def test_blackwell_auto_rejects_unvalidated_triton_layouts(self):
        cases = {
            "asymmetric": {"symmetric": False},
            "channel": {"strategy": "channel", "group_size": None},
            "group64": {"group_size": 64},
            "actorder": {"actorder": "group"},
        }
        for name, overrides in cases.items():
            with self.subTest(name=name):
                quant_config = CompressedTensorsConfig.from_config(
                    _make_wna16_moe_config(
                        ["re:.*mlp.experts.*"], num_bits=4, **overrides
                    )
                )
                with (
                    mock.patch.object(
                        compressed_tensors,
                        "get_moe_runner_backend",
                        return_value=MoeRunnerBackend.AUTO,
                    ),
                    override_platform(is_sm100=True),
                ):
                    scheme = quant_config.get_moe_scheme(
                        torch.nn.Module(), layer_name=EXPERTS_LAYER
                    )

                self.assertIsInstance(scheme, CompressedTensorsWNA16MoE)
                self.assertNotIsInstance(scheme, CompressedTensorsWNA16TritonMoE)

    def _xpu_moe_scheme(
        self,
        backend,
        xe2=True,
        num_bits=4,
        runner_overrides=None,
        enable_lora=False,
        lora_paths=None,
        enable_eplb=False,
        with_runner_config=True,
        **weight_overrides,
    ):
        quant_config = CompressedTensorsConfig.from_config(
            _make_wna16_moe_config(
                ["re:.*mlp.experts.*"], num_bits=num_bits, **weight_overrides
            )
        )
        layer = torch.nn.Module()
        if with_runner_config:
            layer.moe_runner_config = MoeRunnerConfig(
                **{"top_k": 2, **(runner_overrides or {})}
            )
        with (
            mock.patch.object(compressed_tensors, "_is_xpu", True),
            mock.patch.object(
                compressed_tensors, "get_moe_runner_backend", return_value=backend
            ),
            mock.patch.object(
                XPUCompressedTensorsWNA16MoE, "is_device_supported", return_value=xe2
            ),
            mock.patch.object(
                compressed_tensors,
                "get_lora",
                return_value=SimpleNamespace(
                    enable_lora=enable_lora, lora_paths=lora_paths
                ),
            ),
            mock.patch.object(
                compressed_tensors,
                "get_exec",
                return_value=SimpleNamespace(
                    moe=SimpleNamespace(enable_eplb=enable_eplb)
                ),
            ),
        ):
            return quant_config.get_moe_scheme(layer, layer_name=EXPERTS_LAYER)

    def test_xpu_int4_auto_uses_the_native_kernel(self):
        for group_size in (32, 64, 128, 256):
            with self.subTest(group_size=group_size):
                scheme = self._xpu_moe_scheme(
                    MoeRunnerBackend.AUTO, group_size=group_size
                )

                self.assertIsInstance(scheme, XPUCompressedTensorsWNA16MoE)

    def test_xpu_explicit_triton_keeps_the_triton_scheme(self):
        scheme = self._xpu_moe_scheme(MoeRunnerBackend.TRITON)

        # The native scheme subclasses the Triton one, so isinstance can't tell them apart.
        self.assertIs(type(scheme), CompressedTensorsWNA16TritonMoE)

    def test_xpu_off_xe2_falls_back_to_triton(self):
        for group_size in (32, 128):
            with self.subTest(group_size=group_size):
                scheme = self._xpu_moe_scheme(
                    MoeRunnerBackend.AUTO, xe2=False, group_size=group_size
                )

                self.assertIs(type(scheme), CompressedTensorsWNA16TritonMoE)

    def test_xpu_options_the_native_kernel_lacks_use_triton(self):
        cases = {
            "gelu_tanh": {"runner_overrides": {"activation": "gelu_tanh"}},
            "no_combine": {"runner_overrides": {"no_combine": True}},
            "router_weight_on_input_top_k_2": {
                "runner_overrides": {"apply_router_weight_on_input": True}
            },
            "clamp_limit_only": {"runner_overrides": {"gemm1_clamp_limit": 7.0}},
            "gpt_oss_swiglu": {
                "runner_overrides": {"gemm1_alpha": 1.702, "gemm1_clamp_limit": 7.0}
            },
            "non_interleaved_swiglu": {
                "runner_overrides": {
                    "gemm1_alpha": 1.702,
                    "gemm1_beta": 1.0,
                    "gemm1_clamp_limit": 7.0,
                    "gate_up_interleaved": False,
                }
            },
            "swiglu_limit": {"runner_overrides": {"swiglu_limit": 10.0}},
            "lora": {"enable_lora": True},
            "lora_paths": {"lora_paths": ["adapter"]},
            "eplb": {"enable_eplb": True},
        }
        for name, kwargs in cases.items():
            with self.subTest(name=name):
                scheme = self._xpu_moe_scheme(MoeRunnerBackend.AUTO, **kwargs)

                self.assertIs(type(scheme), CompressedTensorsWNA16TritonMoE)
        for backend in (MoeRunnerBackend.CUTLASS, MoeRunnerBackend.MARLIN):
            with self.subTest(backend=backend):
                scheme = self._xpu_moe_scheme(backend)

                self.assertIs(type(scheme), CompressedTensorsWNA16TritonMoE)

    def test_xpu_native_kernel_keeps_the_options_it_serves(self):
        cases = {
            "gelu": {"activation": "gelu"},
            "router_weight_on_input_top_k_1": {
                "apply_router_weight_on_input": True,
                "top_k": 1,
            },
        }
        for name, overrides in cases.items():
            with self.subTest(name=name):
                scheme = self._xpu_moe_scheme(
                    MoeRunnerBackend.AUTO, runner_overrides=overrides
                )

                self.assertIsInstance(scheme, XPUCompressedTensorsWNA16MoE)
        scheme = self._xpu_moe_scheme(MoeRunnerBackend.INTEL_XPU)

        self.assertIsInstance(scheme, XPUCompressedTensorsWNA16MoE)

    def test_xpu_layer_without_runner_config_uses_the_native_kernel(self):
        """Selection got no runner config here and crashed; the load-time check decides instead."""
        scheme = self._xpu_moe_scheme(MoeRunnerBackend.AUTO, with_runner_config=False)

        self.assertIsInstance(scheme, XPUCompressedTensorsWNA16MoE)

    def test_xpu_native_scheme_refuses_triton_quant_info(self):
        scheme = self._xpu_moe_scheme(MoeRunnerBackend.AUTO)

        with self.assertRaisesRegex(NotImplementedError, "--moe-runner-backend triton"):
            scheme.get_triton_quant_info(torch.nn.Module())

    def test_xpu_rejects_unvalidated_layouts(self):
        rejected_by_both = {
            "asymmetric": (4, {"symmetric": False}),
            "channel": (4, {"strategy": "channel", "group_size": None}),
            "group16": (4, {"group_size": 16}),
            "actorder": (4, {"actorder": "weight"}),
            "int8": (8, {}),
        }
        # The native kernel takes these group sizes; the Triton scheme isn't validated on them.
        rejected_by_triton = {
            "group64": (4, {"group_size": 64}),
            "group256": (4, {"group_size": 256}),
        }
        for backend, xe2, cases in (
            (MoeRunnerBackend.AUTO, True, rejected_by_both),
            (MoeRunnerBackend.AUTO, False, {**rejected_by_both, **rejected_by_triton}),
            (MoeRunnerBackend.TRITON, True, {**rejected_by_both, **rejected_by_triton}),
        ):
            for name, (num_bits, overrides) in cases.items():
                with (
                    self.subTest(backend=backend, xe2=xe2, name=name),
                    self.assertRaisesRegex(ValueError, "WNA16 MoE on XPU"),
                ):
                    self._xpu_moe_scheme(
                        backend, xe2=xe2, num_bits=num_bits, **overrides
                    )

    def test_xpu_native_scheme_stores_signed_nibbles(self):
        """compressed-tensors stores code + 8; the native kernel reads signed INT4."""
        experts, hidden, intermediate, group_size = 2, 64, 32, 32
        scheme = self._xpu_moe_scheme(MoeRunnerBackend.AUTO, group_size=group_size)
        scheme.create_moe_runner(torch.nn.Module(), MoeRunnerConfig(top_k=2))
        w13_codes = torch.randint(0, 16, (experts, hidden, 2 * intermediate))
        w2_codes = torch.randint(0, 16, (experts, intermediate, hidden))
        layer = torch.nn.Module()
        for name, codes in (("w13", w13_codes), ("w2", w2_codes)):
            k, n = codes.shape[1], codes.shape[2]
            setattr(layer, f"{name}_weight_packed", _pack_int32_along_k(codes))
            setattr(
                layer,
                f"{name}_weight_scale",
                torch.nn.Parameter(
                    torch.ones(experts, k // group_size, n, dtype=torch.bfloat16),
                    requires_grad=False,
                ),
            )

        scheme.process_weights_after_loading(layer)
        scheme.process_weights_after_loading(layer)  # must not flip back

        for name, codes in (("w13", w13_codes), ("w2", w2_codes)):
            with self.subTest(weight=name):
                packed = getattr(layer, f"{name}_weight_packed")
                self.assertEqual(packed.dtype, torch.uint8)
                self.assertTrue(
                    torch.equal(_signed_nibbles(packed), codes.transpose(1, 2) - 8)
                )

    def test_xpu_reload_converts_the_newly_loaded_weights(self):
        """Weights loaded in place after restore_weights_before_loading kept the checkpoint encoding."""
        experts, hidden, intermediate, group_size = 2, 64, 32, 32
        scheme = self._xpu_moe_scheme(MoeRunnerBackend.AUTO, group_size=group_size)
        triton_scheme = self._xpu_moe_scheme(
            MoeRunnerBackend.TRITON, group_size=group_size
        )
        scheme.create_moe_runner(torch.nn.Module(), MoeRunnerConfig(top_k=2))
        layers, new_codes = [], {}
        for each_scheme in (scheme, triton_scheme):
            layer = torch.nn.Module()
            for name, shape in (
                ("w13", (experts, hidden, 2 * intermediate)),
                ("w2", (experts, intermediate, hidden)),
            ):
                codes = torch.randint(0, 16, shape)
                new_codes[name] = codes
                setattr(layer, f"{name}_weight_packed", _pack_int32_along_k(codes))
                setattr(
                    layer,
                    f"{name}_weight_scale",
                    torch.nn.Parameter(
                        torch.ones(
                            experts,
                            shape[1] // group_size,
                            shape[2],
                            dtype=torch.bfloat16,
                        ),
                        requires_grad=False,
                    ),
                )
            each_scheme.process_weights_after_loading(layer)
            layers.append(layer)
        reloaded, checkpoint_layout = layers

        scheme.restore_weights_before_loading(reloaded)
        for name in ("w13_weight_packed", "w2_weight_packed"):
            getattr(reloaded, name).data.copy_(getattr(checkpoint_layout, name).data)
        scheme.process_weights_after_loading(reloaded)

        for name, codes in new_codes.items():
            with self.subTest(weight=name):
                self.assertTrue(
                    torch.equal(
                        _signed_nibbles(getattr(reloaded, f"{name}_weight_packed")),
                        codes.transpose(1, 2) - 8,
                    )
                )

    def test_xpu_clamp_set_after_selection_uses_the_triton_packing(self):
        """A model that sets gemm1_clamp_limit after building FusedMoE got an unclamped native SiLU."""
        experts, hidden, intermediate, group_size = 2, 64, 32, 32
        scheme = self._xpu_moe_scheme(MoeRunnerBackend.AUTO, group_size=group_size)
        triton_scheme = self._xpu_moe_scheme(
            MoeRunnerBackend.TRITON, group_size=group_size
        )
        runner_config = MoeRunnerConfig(top_k=2)
        scheme.create_moe_runner(torch.nn.Module(), runner_config)
        runner_config.gemm1_clamp_limit = 7.0
        layers = []
        w13_codes = torch.randint(0, 16, (experts, hidden, 2 * intermediate))
        w2_codes = torch.randint(0, 16, (experts, intermediate, hidden))
        for each_scheme in (scheme, triton_scheme):
            layer = torch.nn.Module()
            for name, codes in (("w13", w13_codes), ("w2", w2_codes)):
                k, n = codes.shape[1], codes.shape[2]
                setattr(layer, f"{name}_weight_packed", _pack_int32_along_k(codes))
                setattr(
                    layer,
                    f"{name}_weight_scale",
                    torch.nn.Parameter(
                        torch.ones(experts, k // group_size, n, dtype=torch.bfloat16),
                        requires_grad=False,
                    ),
                )
            each_scheme.process_weights_after_loading(layer)
            layers.append(layer)

        self.assertTrue(scheme.runner.runner_backend.is_triton())
        for name in ("w13_weight_packed", "w2_weight_packed"):
            self.assertTrue(
                torch.equal(getattr(layers[0], name), getattr(layers[1], name))
            )

    def test_explicit_triton_rejects_unvalidated_layout(self):
        quant_config = CompressedTensorsConfig.from_config(
            _make_wna16_moe_config(["re:.*mlp.experts.*"], num_bits=4, symmetric=False)
        )

        with (
            mock.patch.object(
                compressed_tensors,
                "get_moe_runner_backend",
                return_value=MoeRunnerBackend.TRITON,
            ),
            self.assertRaisesRegex(ValueError, "only supports symmetric INT4"),
        ):
            quant_config.get_moe_scheme(torch.nn.Module(), layer_name=EXPERTS_LAYER)

    def test_asymmetric_group_actorder_loads_full_w2_zero_points(self):
        quant_config = CompressedTensorsConfig.from_config(
            _make_wna16_moe_config(
                ["re:.*mlp.experts.*"],
                num_bits=4,
                symmetric=False,
                actorder="group",
            )
        )
        with mock.patch.object(
            compressed_tensors,
            "get_moe_runner_backend",
            return_value=MoeRunnerBackend.MARLIN,
        ):
            scheme = quant_config.get_moe_scheme(
                torch.nn.Module(), layer_name=EXPERTS_LAYER
            )

        layer = torch.nn.Module()
        layer.moe_tp_size = 2
        scheme.create_weights(
            layer=layer,
            num_experts=2,
            hidden_size=256,
            intermediate_size_per_partition=128,
            params_dtype=torch.float16,
        )

        self.assertEqual(layer.w2_weight_scale.shape, (2, 2, 256))
        self.assertEqual(layer.w2_weight_zero_point.shape, (2, 2, 32))
        self.assertTrue(layer.w2_weight_scale.load_full_w2)
        self.assertTrue(layer.w2_weight_zero_point.load_full_w2)

    def test_weight_actorder_shards_w2_scales_like_static(self):
        """actorder "weight" is compressed-tensors' alias of "static" and must load like it.

        compressed-tensors keeps the string as written, so a raw comparison with
        "static" treated "weight" as dynamic: at moe_tp_size > 1 it loaded the full
        unsharded w2 scale with no g_idx, and Marlin derived a smaller group from it.
        """

        def w2_scale_layout(actorder):
            quant_config = CompressedTensorsConfig.from_config(
                _make_wna16_moe_config(
                    ["re:.*mlp.experts.*"], num_bits=4, actorder=actorder
                )
            )
            with mock.patch.object(
                compressed_tensors,
                "get_moe_runner_backend",
                return_value=MoeRunnerBackend.MARLIN,
            ):
                scheme = quant_config.get_moe_scheme(
                    torch.nn.Module(), layer_name=EXPERTS_LAYER
                )
            layer = torch.nn.Module()
            layer.moe_tp_size = 4
            scheme.create_weights(
                layer=layer,
                num_experts=2,
                hidden_size=256,
                intermediate_size_per_partition=256,
                params_dtype=torch.float16,
            )
            scale = layer.w2_weight_scale
            return tuple(scale.shape), scale.load_full_w2

        self.assertEqual(w2_scale_layout("static"), ((2, 2, 256), False))
        self.assertEqual(w2_scale_layout("weight"), w2_scale_layout("static"))


if __name__ == "__main__":
    unittest.main()
