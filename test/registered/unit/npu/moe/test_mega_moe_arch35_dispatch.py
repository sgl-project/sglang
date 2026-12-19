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

        e8m0 = torch.float8_e8m0fnu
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
                self.assertEqual(
                    operator.call_args.kwargs.get("weight1_type"), weight_type
                )
                self.assertEqual(
                    operator.call_args.kwargs.get("weight2_type"), weight_type
                )
                self.assertEqual(
                    operator.call_args.kwargs["l1_weights_sf"][0].dtype, e8m0
                )

    def test_reused_group_rejects_changed_routing_width(self):
        group = Mock()
        config = MoeRunnerConfig(
            num_experts=16, hidden_size=64, intermediate_size_per_partition=32
        )
        device = torch.device("cpu")
        buffers = {}
        allocate = Mock(return_value=object())
        with (
            patch.object(mega_moe, "get_buffer", return_value=buffers),
            patch.object(mega_moe, "_mega_moe_ops", return_value=(None, allocate)),
            patch.object(torch.distributed, "get_rank", return_value=0),
        ):
            buffer = mega_moe._get_symm_buffer(
                device, config, group, 8, 2, 4, torch.float8_e4m3fn
            )
            self.assertIs(
                mega_moe._get_symm_buffer(
                    device, config, group, 8, 2, 4, torch.float8_e4m3fn
                ),
                buffer,
            )
            with self.assertRaisesRegex(ValueError, "identical symmetric"):
                mega_moe._get_symm_buffer(
                    device, config, group, 8, 3, 4, torch.float8_e4m3fn
                )
        allocate.assert_called_once()


if __name__ == "__main__":
    unittest.main()
