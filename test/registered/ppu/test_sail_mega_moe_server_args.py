import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.arg_groups.cp_tp_group_sharing_hook import resolve_cp_tp_group_sharing
from sglang.srt.arg_groups.overrides import declare_resolution, resolution_result
from sglang.srt.configs.glm5_next import Glm5NextConfig
from sglang.srt.environ import envs
from sglang.srt.runtime_context import override_platform
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_ppu_ci
from sglang.test.test_utils import CustomTestCase

register_ppu_ci(est_time=5, suite="extra-test-1-gpu-ppu")


def _resolve_glm_interleave(*, sail=True, npu=False, **overrides):
    model = SimpleNamespace(
        hf_config=Glm5NextConfig(architectures=["Glm5NextForConditionalGeneration"]),
        is_draft_model=False,
    )
    args = ServerArgs(
        model_path="dummy",
        enable_prefill_cp=True,
        cp_strategy="interleave",
        tp_size=8,
        attn_cp_size=8,
        ep_size=8,
        moe_a2a_backend="megamoe",
        disaggregation_mode="prefill",
        disaggregation_transfer_backend="mooncake",
    )
    declare_resolution(args, "test_pd_prefill", **overrides)
    with (
        override_platform(is_sail=sail, is_npu=npu),
        envs.SGLANG_DISAGG_STAGING_BUFFER.override(False),
    ):
        resolve_cp_tp_group_sharing(args, model)
    return resolution_result(args, "enable_cp_tp_group_sharing")


class TestSailMegaMoEServerArgs(CustomTestCase):
    def test_megamoe_requires_sail_sm89_or_newer(self):
        """SAIL admits SM80 for INT8 and SM89+ independently of CUDA emulation."""
        for sm in (80, 88, 89, 90):
            with (
                self.subTest(sm=sm),
                override_platform(
                    is_sail=True,
                    device_sm=sm,
                    is_cuda=True,
                    is_sm90=False,
                    is_sm100=False,
                    is_hip=False,
                ),
                patch(
                    "sglang.srt.hardware_backend.sail.moe.mega_moe.require_precision_apis"
                ),
            ):
                args = ServerArgs(model_path="dummy", moe_a2a_backend="megamoe")
                if sm == 88:
                    with self.assertRaisesRegex(ValueError, "SM89"):
                        args.resolve_once()
                else:
                    args.resolve_once()
                    self.assertEqual(
                        resolution_result(args, "moe_a2a_backend"), "megamoe"
                    )

    def test_glm_interleave_pd_prefill_megamoe_ep(self):
        self.assertTrue(_resolve_glm_interleave())
        for overrides, error in (
            (dict(moe_a2a_backend="deepep"), "ep-size"),
            (dict(disaggregation_mode="decode"), "disaggregation-mode decode"),
            (dict(disaggregation_transfer_backend="nixl"), "transfer-backend"),
            (dict(cp_strategy="zigzag"), "cp-strategy interleave"),
            (dict(pp_size=2), "pp-size"),
            (dict(dp_size=2), "dp-size"),
        ):
            with self.subTest(**overrides), self.assertRaisesRegex(ValueError, error):
                _resolve_glm_interleave(**overrides)

    def test_glm_interleave_pd_prefill_other_platforms(self):
        self.assertTrue(
            _resolve_glm_interleave(sail=False, npu=True, moe_a2a_backend="none")
        )
        with self.assertRaisesRegex(ValueError, "ep-size"):
            _resolve_glm_interleave(sail=False)


if __name__ == "__main__":
    unittest.main()
