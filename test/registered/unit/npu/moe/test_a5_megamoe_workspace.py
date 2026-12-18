import unittest
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.environ import envs
from sglang.srt.hardware_backend.npu.moe import mega_moe
from sglang.srt.layers.moe.utils import AscendOpsConfig, MoeA2ABackend
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


@contextmanager
def reserve_environment(
    *, override=6, arch35=True, backend=MoeA2ABackend.ASCEND_OPS, prefill="fused_op"
):
    group = Mock()
    buffers = {}
    with (
        envs.SGLANG_NPU_A5_MEGAMOE_WORKSPACE_GIB.override(override),
        patch(
            "sglang.srt.hardware_backend.npu.utils.is_npu_arch35", return_value=arch35
        ),
        patch("sglang.srt.layers.moe.utils.get_moe_a2a_backend", return_value=backend),
        patch(
            "sglang.srt.layers.moe.utils.get_moe_ascend_ops_config",
            return_value=AscendOpsConfig(prefill=prefill),
        ),
        patch(
            "sglang.srt.runtime_context.get_parallel",
            return_value=SimpleNamespace(
                moe_ep_group=SimpleNamespace(device_group=group)
            ),
        ),
        patch.object(
            mega_moe, "get_resources", return_value=SimpleNamespace(buffers=buffers)
        ),
    ):
        yield group, buffers


class TestStartupReserve(unittest.TestCase):
    def test_explicit_override_only_until_provider_allocation(self):
        with reserve_environment() as (group, buffers):
            model = Mock()
            self.assertEqual(
                mega_moe.prepare_arch35_workspace(
                    model, "cpu", allow_preallocation=True
                ),
                6,
            )
            buffers[mega_moe._BUFFER_NAME] = {group: object()}
            self.assertEqual(
                mega_moe.prepare_arch35_workspace(
                    model, "cpu", allow_preallocation=True
                ),
                0,
            )
            model.modules.assert_not_called()

    def test_provider_allocation_uses_loaded_geometry_and_is_reused(self):
        from sglang.srt.hardware_backend.npu.quantization import moe_methods
        from sglang.srt.layers.moe.token_dispatcher import ascend_ops

        override = envs.SGLANG_NPU_A5_MEGAMOE_WORKSPACE_GIB
        with reserve_environment() as (group, buffers):
            override.clear()
            group._get_backend.return_value.get_hccl_comm_name.return_value = "ep"
            config = SimpleNamespace(
                num_experts=256, hidden_size=6144, intermediate_size_per_partition=2048
            )
            dispatcher = SimpleNamespace(
                ep_group=group, _fused_buffer_capacity=8192, top_k=8
            )

            class W4A4Kernel:
                pass

            model = Mock()
            model.modules.return_value = [
                SimpleNamespace(
                    dispatcher=dispatcher,
                    moe_runner_config=config,
                    w2_kernel=W4A4Kernel(),
                )
            ]
            allocate = Mock(return_value=SimpleNamespace(ccl_buffer_size=6 << 30))
            with (
                patch.object(ascend_ops, "AscendOpsDispatcher", SimpleNamespace),
                patch.object(moe_methods, "NPUW4A4MXFP4MoEMethod", W4A4Kernel),
                patch(
                    "sglang.srt.hardware_backend.npu.quantization.dtype_utils._get_float4_e2m1fn_x2_dtype",
                    return_value=296,
                ),
                patch.object(
                    mega_moe,
                    "get_buffer",
                    side_effect=lambda k, f: buffers.setdefault(k, f()),
                ),
                patch.object(mega_moe, "_mega_moe_ops", return_value=(None, allocate)),
                patch.object(torch.distributed, "get_rank", return_value=0),
            ):
                device = torch.device("cpu")
                self.assertEqual(
                    mega_moe.prepare_arch35_workspace(
                        model, device, allow_preallocation=False
                    ),
                    0,
                )
                model.modules.assert_not_called()
                self.assertEqual(
                    mega_moe.prepare_arch35_workspace(
                        model, device, allow_preallocation=True
                    ),
                    0,
                )
                allocate.assert_called_once()
                self.assertIs(
                    mega_moe._get_symm_buffer(device, config, group, 8192, 8, 4, 296),
                    allocate.return_value,
                )
            allocate.assert_called_once_with(
                group,
                num_experts=256,
                num_max_tokens_per_rank=8192,
                num_topk=8,
                hidden=6144,
                intermediate_hidden=2048,
                max_recv_token_num=0,
                dispatch_quant_mode=4,
                dispatch_quant_out_dtype=296,
            )

    def test_negative_override_is_rejected(self):
        with (
            reserve_environment(override=-1),
            self.assertRaisesRegex(ValueError, "nonnegative"),
        ):
            mega_moe.prepare_arch35_workspace(None, "cpu", allow_preallocation=True)

    def test_off_without_arch35_fused_ascend_ops(self):
        cases = (
            dict(override=0),
            dict(override=6, arch35=False),
            dict(override=6, backend=MoeA2ABackend.DEEPEP),
            dict(override=6, prefill="allgather"),
        )
        for case in cases:
            with self.subTest(**case), reserve_environment(**case):
                self.assertEqual(
                    mega_moe.prepare_arch35_workspace(
                        None, "cpu", allow_preallocation=True
                    ),
                    0,
                )


if __name__ == "__main__":
    unittest.main()
