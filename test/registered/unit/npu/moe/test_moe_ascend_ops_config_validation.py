import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.arg_groups import moe_hook
from sglang.srt.layers.moe.utils import AscendOpsConfig
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=5, suite="extra-a-test-npu")
register_npu_ci(est_time=5, suite="full-test-1-npu-a3", nightly=True)


def _view(**overrides):
    fields = dict(
        moe_a2a_backend="ascend_ops",
        speculative_moe_a2a_backend=None,
        moe_ascend_ops_config=None,
    )
    fields.update(overrides)
    return SimpleNamespace(**fields)


class TestMoeAscendOpsConfigValidation(CustomTestCase):
    """Validation boundaries for --moe-ascend-ops-config.

    [Test Category] Parameter
    [Test Target] --moe-ascend-ops-config
    """

    def _validate(self, view, *, is_npu=True):
        with patch.object(
            moe_hook, "get_platform", return_value=SimpleNamespace(is_npu=is_npu)
        ):
            return moe_hook.validate_ascend_ops_config(view)

    def test_requires_ascend_ops_backend(self):
        with self.assertRaises(ValueError) as ctx:
            self._validate(
                _view(
                    moe_a2a_backend="none",
                    moe_ascend_ops_config='{"prefill": "alltoallv"}',
                )
            )
        self.assertIn(
            "--moe-ascend-ops-config requires the main or speculative MoE backend "
            "to be ascend_ops",
            str(ctx.exception),
        )

    def test_rejects_invalid_json(self):
        with self.assertRaises(ValueError) as ctx:
            self._validate(_view(moe_ascend_ops_config="{bad"))
        self.assertIn("moe-ascend-ops-config is not valid JSON", str(ctx.exception))

    def test_rejects_unknown_key(self):
        with self.assertRaises(ValueError) as ctx:
            self._validate(
                _view(moe_ascend_ops_config='{"prefill": "alltoallv", "foo": 1}')
            )
        self.assertIn("unknown keys ['foo']", str(ctx.exception))

    def test_rejects_invalid_prefill_and_decode_modes(self):
        for config, expected in (
            ('{"prefill": "bad"}', "invalid moe-ascend-ops-config prefill mode"),
            ('{"decode": "bad"}', "invalid moe-ascend-ops-config decode mode"),
        ):
            with self.subTest(config=config):
                with self.assertRaises(ValueError) as ctx:
                    self._validate(_view(moe_ascend_ops_config=config))
                self.assertIn(expected, str(ctx.exception))

    def test_rejects_non_npu_platform(self):
        with self.assertRaises(ValueError) as ctx:
            self._validate(_view(moe_ascend_ops_config=None), is_npu=False)
        self.assertIn("is only supported on NPU", str(ctx.exception))

    def test_default_config_values(self):
        cfg = AscendOpsConfig.from_json_str(None)
        self.assertEqual(cfg.prefill, "alltoallv")
        self.assertEqual(cfg.decode, "low_latency")
        self.assertEqual(cfg.ll_dispatch_alg, "fullmesh_v1")
        self.assertEqual(cfg.ll_combine_alg, "")


if __name__ == "__main__":
    unittest.main()
