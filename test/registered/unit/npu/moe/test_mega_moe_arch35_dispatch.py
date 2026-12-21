import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.hardware_backend.npu.moe import mega_moe
from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestArch35MegaMoEDispatch(CustomTestCase):
    @patch("sglang.srt.hardware_backend.npu.utils.is_npu_arch35", return_value=True)
    @patch(
        "sglang.srt.hardware_backend.npu.quantization.dtype_utils._get_float4_e2m1fn_x2_dtype",
        return_value=991,
    )
    def test_activation_wire_type_is_independent_of_weight_type(self, *_):
        import sglang.srt.layers.quantization  # noqa: F401
        from sglang.srt.hardware_backend.npu.quantization import moe_methods

        x = torch.ones((1, 64), dtype=torch.bfloat16)
        state = SimpleNamespace(
            buffer_capacity=2,
            group=object(),
            topk_ids=torch.tensor([[0, 1]]),
            topk_weights=torch.tensor([[0.5, 0.5]]),
        )
        operator = Mock(return_value=(x, None))
        for kernel_class, activation_dtype, weight_type in (
            (moe_methods.NPUMXFP8MoEMethod, torch.float8_e4m3fn, None),
            (moe_methods.NPUW4A8MXFP4MoEMethod, torch.float8_e4m3fn, 991),
            (moe_methods.NPUW4A4MXFP4MoEMethod, 991, 991),
        ):
            with (
                self.subTest(kernel=kernel_class.__name__),
                patch.object(
                    moe_methods, "_get_float4_e2m1fn_x2_dtype", return_value=991
                ),
            ):
                kernel = kernel_class(weight_prefix="w2")
                weight = torch.zeros(1, 2, 2, dtype=torch.uint8)
                scale = torch.zeros(1, 2, 2, 2, dtype=torch.uint8)
                config = MoeRunnerConfig(
                    layer=SimpleNamespace(
                        w13_kernel=kernel,
                        w2_kernel=kernel,
                        w13_weight=weight,
                        w2_weight=weight,
                        w13_weight_scale=scale,
                        w2_weight_scale=scale,
                    ),
                    activation="silu",
                )
                with (
                    patch.object(
                        mega_moe, "_mega_moe_ops", return_value=(operator, None)
                    ),
                    patch.object(mega_moe, "_get_symm_buffer") as get_buffer,
                ):
                    torch.testing.assert_close(
                        mega_moe.run_mega_moe(x, config, state), x
                    )
                self.assertEqual(get_buffer.call_args.args[-2:], (4, activation_dtype))
                kwargs = operator.call_args.kwargs
                for key in ("weight1_type", "weight2_type"):
                    self.assertEqual(kwargs.get(key), weight_type)
                self.assertEqual(kwargs["l1_weights_sf"][0].dtype, torch.float8_e8m0fnu)


if __name__ == "__main__":
    unittest.main()
