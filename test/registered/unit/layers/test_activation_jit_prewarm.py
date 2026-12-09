import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.layers import activation
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _inputs(
    dtype=torch.bfloat16,
    hidden_act="silu",
    *,
    width=256,
    quantization=None,
    arch="Qwen3ForCausalLM",
    moe_width=None,
):
    return SimpleNamespace(
        model_config=SimpleNamespace(
            dtype=dtype,
            model_impl="auto",
            quantization=quantization,
            hf_config=SimpleNamespace(architectures=[arch]),
            hf_text_config=SimpleNamespace(
                hidden_act=hidden_act,
                intermediate_size=width,
                moe_intermediate_size=moe_width,
            ),
        )
    )


class TestActivationJitPrewarmProvider(unittest.TestCase):
    def setUp(self):
        for patch in (
            mock.patch.object(
                activation,
                "get_parallel",
                return_value=SimpleNamespace(tp_size=2, moe_tp_size=1),
            ),
            mock.patch.object(
                activation, "current_arch", return_value=SimpleNamespace(cuda=True)
            ),
            mock.patch.object(activation, "_jit_act_max_vec_bytes", 32),
            mock.patch.object(activation, "publish_role", return_value=None),
            mock.patch.object(
                activation.SiluAndMul,
                "_resolve_forward_method",
                lambda op: op.forward_cuda,
            ),
        ):
            patch.start()
            self.addCleanup(patch.stop)

    def test_builds_fast_math_module_of_model_dtype(self):
        from sglang.kernels.ops.activation.activation import activation_module

        with mock.patch.object(activation, "_is_cuda", True):
            for dtype in (torch.bfloat16, torch.float16):
                with self.subTest(dtype=dtype):
                    (builder,) = activation.activation_jit_prewarm_builders(
                        _inputs(dtype)
                    )
                    self.assertIs(builder.func, activation_module)
                    self.assertEqual(builder.args, (dtype,))
                    self.assertEqual(builder.keywords, {"fast_math": True})

    def test_skips_unsupported_configs(self):
        with mock.patch.object(activation, "_is_cuda", True):
            self.assertEqual(
                activation.activation_jit_prewarm_builders(_inputs(torch.float32)), []
            )
            self.assertEqual(
                activation.activation_jit_prewarm_builders(_inputs(hidden_act=None)),
                [],
            )
            self.assertEqual(
                activation.activation_jit_prewarm_builders(_inputs(width=272)), []
            )
            with mock.patch.object(
                activation.SiluAndMul,
                "_resolve_forward_method",
                lambda op: op.forward_native,
            ):
                self.assertEqual(
                    activation.activation_jit_prewarm_builders(_inputs()), []
                )
        with mock.patch.object(activation, "_is_cuda", False):
            self.assertEqual(activation.activation_jit_prewarm_builders(_inputs()), [])

    def test_quantized_and_moe_widths(self):
        for inputs in (
            _inputs(quantization="fp8"),
            _inputs(quantization="modelopt_fp4"),
            _inputs(arch="Qwen3MoeForCausalLM", width=None, moe_width=144),
            _inputs(
                arch="GlmMoeDsaForCausalLM",
                width=272,
                moe_width=144,
                quantization="modelopt_fp4",
            ),
        ):
            with (
                self.subTest(model=inputs.model_config),
                mock.patch.object(activation, "_is_cuda", True),
            ):
                (builder,) = activation.activation_jit_prewarm_builders(inputs)
                self.assertEqual(builder.args, (torch.bfloat16,))
                self.assertEqual(builder.keywords, {"fast_math": True})


if __name__ == "__main__":
    unittest.main()
