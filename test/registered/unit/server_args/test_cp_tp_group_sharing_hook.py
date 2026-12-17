"""CP-TP group sharing gates for integrated and PD prefill."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.arg_groups import cp_tp_group_sharing_hook
from sglang.srt.arg_groups.cp_tp_group_sharing_hook import resolve_cp_tp_group_sharing
from sglang.srt.environ import envs
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

_K31 = SimpleNamespace(
    hf_config=SimpleNamespace(architectures=["KimiK31ForConditionalGeneration"])
)
_QWEN_EXP = SimpleNamespace(
    hf_config=SimpleNamespace(architectures=["Qwen4ExpForConditionalGeneration"])
)

_GLM5 = SimpleNamespace(
    hf_config=SimpleNamespace(architectures=["Glm5NextForConditionalGeneration"])
)


def _args(**kwargs):
    base = dict(
        model_path="dummy",
        tp_size=2,
        attn_cp_size=2,
        enable_prefill_cp=True,
        cp_strategy="interleave",
    )
    return ServerArgs(**(base | kwargs))


def _resolve(args, model):
    hook = cp_tp_group_sharing_hook
    with (
        patch.object(
            hook,
            "mambaish_config",
            return_value=SimpleNamespace(linear_attn_config={"num_heads": 64}),
        ),
        patch.object(hook, "with_phase"),
        patch.object(hook, "declare_resolution") as declare,
    ):
        resolve_cp_tp_group_sharing(args, model)
    return declare


class TestKimiK31CpTpGroupSharing(CustomTestCase):
    def _resolve(self, args):
        return _resolve(args, _K31)

    def test_pd_prefill_with_dflash(self):
        declare = self._resolve(
            _args(disaggregation_mode="prefill", speculative_algorithm="DFLASH")
        )
        self.assertTrue(declare.call_args.kwargs["enable_cp_tp_group_sharing"])

    def test_rejects_decode_node(self):
        with self.assertRaisesRegex(ValueError, "disaggregation-mode decode"):
            self._resolve(_args(disaggregation_mode="decode"))

    def test_integrated_prefill_with_dflash(self):
        declare = self._resolve(_args(speculative_algorithm="DFLASH"))
        self.assertTrue(declare.call_args.kwargs["enable_cp_tp_group_sharing"])

    def test_rejects_other_speculative_algorithms(self):
        with self.assertRaisesRegex(ValueError, "only supports.*DFLASH"):
            self._resolve(
                _args(disaggregation_mode="prefill", speculative_algorithm="EAGLE")
            )


class TestQwenExpCpTpGroupSharing(CustomTestCase):
    def test_qwen_cp_rejects_native_mtp(self):
        args = _args(
            tp_size=4,
            attn_cp_size=4,
            pp_size=4,
            cp_strategy="zigzag",
            disaggregation_mode="prefill",
            moe_a2a_backend="none",
            speculative_algorithm="NEXTN",
            speculative_eagle_topk=1,
        )
        with self.assertRaisesRegex(
            ValueError, "--speculative-algorithm is not supported"
        ):
            _resolve(args, _QWEN_EXP)

    def test_qwen_cp_rejects_dflash(self):
        with self.assertRaisesRegex(
            ValueError, "--speculative-algorithm is not supported"
        ):
            _resolve(
                _args(cp_strategy="zigzag", speculative_algorithm="DFLASH"),
                _QWEN_EXP,
            )

    def test_kimi_linear_keeps_speculation_restriction(self):
        model = SimpleNamespace(
            hf_config=SimpleNamespace(architectures=["KimiLinearForCausalLM"])
        )
        with self.assertRaisesRegex(ValueError, "not supported"):
            _resolve(_args(cp_strategy="zigzag", speculative_algorithm="NEXTN"), model)

    def test_kimi_linear_keeps_pipeline_restriction(self):
        model = SimpleNamespace(
            hf_config=SimpleNamespace(architectures=["KimiLinearForCausalLM"])
        )
        with self.assertRaisesRegex(ValueError, "pp-size > 1"):
            _resolve(_args(cp_strategy="zigzag", pp_size=2), model)


class TestQwenInterleaveCpTpGroupSharing(CustomTestCase):
    """Qwen4Exp CP-TP group sharing uses zigzag on the current base."""

    def _resolve(self, **kwargs):
        config = dict(
            tp_size=4,
            attn_cp_size=4,
            ep_size=4,
            moe_a2a_backend="megamoe",
            disaggregation_mode="prefill",
            disaggregation_transfer_backend="mooncake",
        )
        return _resolve(_args(**(config | kwargs)), _QWEN_EXP)

    def test_pd_prefill_mooncake_direct(self):
        with envs.SGLANG_DISAGG_STAGING_BUFFER.override(False):
            declare = self._resolve(
                cp_strategy="zigzag",
                moe_a2a_backend="none",
            )
        self.assertTrue(declare.call_args.kwargs["enable_cp_tp_group_sharing"])

    def test_pd_prefill_rejects_staging(self):
        with (
            envs.SGLANG_DISAGG_STAGING_BUFFER.override(True),
            self.assertRaisesRegex(ValueError, "SGLANG_DISAGG_STAGING_BUFFER"),
        ):
            self._resolve(
                cp_strategy="zigzag",
                moe_a2a_backend="none",
            )

    def test_pd_prefill_accepts_nixl_transfer_backend(self):
        declare = self._resolve(
            cp_strategy="zigzag",
            moe_a2a_backend="none",
            disaggregation_transfer_backend="nixl",
        )
        self.assertTrue(declare.call_args.kwargs["enable_cp_tp_group_sharing"])

    def test_rejects_decode_node(self):
        with self.assertRaisesRegex(ValueError, "disaggregation-mode decode"):
            self._resolve(
                cp_strategy="zigzag",
                moe_a2a_backend="none",
                disaggregation_mode="decode",
            )

    def test_integrated_prefill(self):
        declare = self._resolve(
            cp_strategy="zigzag",
            moe_a2a_backend="none",
            disaggregation_mode="null",
        )
        self.assertTrue(declare.call_args.kwargs["enable_cp_tp_group_sharing"])

    def test_qwen_cp_rejects_waterfill(self):
        with self.assertRaisesRegex(ValueError, "--enable-waterfill"):
            self._resolve(
                cp_strategy="zigzag",
                moe_a2a_backend="none",
                enable_waterfill=True,
            )

    def test_interleave_requires_megamoe(self):
        with self.assertRaisesRegex(ValueError, "--cp-strategy zigzag"):
            self._resolve(moe_a2a_backend="deepep")

    def test_megamoe_requires_interleave(self):
        with self.assertRaisesRegex(ValueError, "--moe-a2a-backend"):
            self._resolve(cp_strategy="zigzag", ep_size=1)

    def test_qwen_cp_rejects_pipeline_parallelism(self):
        with self.assertRaisesRegex(ValueError, "pp-size > 1"):
            self._resolve(
                cp_strategy="zigzag",
                moe_a2a_backend="none",
                pp_size=2,
            )

    def test_qwen_cp_rejects_native_mtp(self):
        with self.assertRaisesRegex(
            ValueError, "--speculative-algorithm is not supported"
        ):
            self._resolve(
                cp_strategy="zigzag",
                moe_a2a_backend="none",
                speculative_algorithm="NEXTN",
            )


class TestGlm5NextCpTpGroupSharing(CustomTestCase):
    """PD prefill keeps the MegaMoE EP expert partition on SAIL only."""

    def _resolve(self, *, is_sail=True, is_npu=False, **kwargs):
        config = dict(
            tp_size=8,
            attn_cp_size=8,
            ep_size=8,
            moe_a2a_backend="megamoe",
            disaggregation_mode="prefill",
            disaggregation_transfer_backend="mooncake",
        )
        platform = SimpleNamespace(is_sail=is_sail, is_npu=is_npu)
        with patch.object(
            cp_tp_group_sharing_hook, "get_platform", return_value=platform
        ):
            return _resolve(_args(**(config | kwargs)), _GLM5)

    def test_sail_pd_prefill_allows_megamoe_ep(self):
        with envs.SGLANG_DISAGG_STAGING_BUFFER.override(False):
            declare = self._resolve()
        self.assertTrue(declare.call_args.kwargs["enable_cp_tp_group_sharing"])

    def test_npu_pd_prefill_keeps_ep_exemption(self):
        with envs.SGLANG_DISAGG_STAGING_BUFFER.override(False):
            declare = self._resolve(is_sail=False, is_npu=True, moe_a2a_backend="none")
        self.assertTrue(declare.call_args.kwargs["enable_cp_tp_group_sharing"])

    def test_other_platform_pd_prefill_rejects_ep(self):
        with self.assertRaisesRegex(ValueError, "ep-size > 1"):
            self._resolve(is_sail=False)

    def test_sail_rejects_non_megamoe_backend(self):
        with self.assertRaisesRegex(ValueError, "ep-size > 1"):
            self._resolve(moe_a2a_backend="deepep", ep_size=8)

    def test_sail_rejects_zigzag_strategy(self):
        with self.assertRaisesRegex(ValueError, "--cp-strategy interleave"):
            self._resolve(cp_strategy="zigzag")

    def test_sail_rejects_decode_node(self):
        with self.assertRaisesRegex(ValueError, "disaggregation-mode decode"):
            self._resolve(disaggregation_mode="decode")

    def test_sail_keeps_other_topology_restrictions(self):
        with self.assertRaisesRegex(ValueError, "pp-size > 1"):
            self._resolve(pp_size=2)
        with self.assertRaisesRegex(ValueError, "dp-size > 1"):
            self._resolve(dp_size=2)
        with self.assertRaisesRegex(ValueError, "disaggregation-transfer-backend"):
            self._resolve(disaggregation_transfer_backend="nixl")

    def test_sail_integrated_prefill_unchanged(self):
        declare = self._resolve(disaggregation_mode="null")
        self.assertTrue(declare.call_args.kwargs["enable_cp_tp_group_sharing"])


if __name__ == "__main__":
    unittest.main()
