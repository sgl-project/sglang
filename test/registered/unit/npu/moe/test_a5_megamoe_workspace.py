import unittest
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.environ import envs
from sglang.srt.hardware_backend.npu.moe import mega_moe
from sglang.srt.layers.moe.utils import AscendOpsConfig, MoeA2ABackend
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


@contextmanager
def reserve_environment(
    *, override=6, arch35=True, backend=MoeA2ABackend.ASCEND_OPS, prefill="fused_op"
):
    group = object()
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
            self.assertEqual(mega_moe.unallocated_arch35_workspace_gib(), 6)
            buffers[mega_moe._BUFFER_NAME] = {object(): object()}
            self.assertEqual(mega_moe.unallocated_arch35_workspace_gib(), 6)
            buffers[mega_moe._BUFFER_NAME][group] = object()
            self.assertEqual(mega_moe.unallocated_arch35_workspace_gib(), 0)

    def test_negative_override_is_rejected(self):
        with (
            reserve_environment(override=-1),
            self.assertRaisesRegex(ValueError, "nonnegative"),
        ):
            mega_moe.unallocated_arch35_workspace_gib()

    def test_off_without_arch35_fused_ascend_ops(self):
        cases = (
            dict(override=0),
            dict(arch35=False),
            dict(backend=MoeA2ABackend.DEEPEP),
            dict(prefill="allgather"),
        )
        for case in cases:
            with self.subTest(**case), reserve_environment(**case):
                self.assertEqual(mega_moe.unallocated_arch35_workspace_gib(), 0)


if __name__ == "__main__":
    unittest.main()
