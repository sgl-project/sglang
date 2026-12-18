import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.arg_groups import qwen4_exp_gb300_hook as hook
from sglang.srt.environ import envs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _server(tp_size, max_running_requests):
    return SimpleNamespace(
        model_path="qwen4-exp",
        trust_remote_code=True,
        revision=None,
        model_config_parser=None,
        disaggregation_mode="null",
        attn_dp_size=1,
        dp_size=1,
        enable_dp_attention=False,
        tp_size=tp_size,
        max_running_requests=max_running_requests,
    )


def _rubin_defaults(cfg):
    with (
        patch.dict(os.environ, {}, clear=True),
        patch.object(hook, "resolving_view", return_value=cfg),
        patch.object(hook, "parse_connector_type", return_value=None),
        patch.object(hook, "get_config", return_value=None),
        patch.object(hook, "is_qwen4_exp", return_value=True),
        patch("sglang.srt.utils.is_sm103", return_value=False),
        patch("sglang.srt.utils.is_sm107", return_value=True),
    ):
        hook.apply_qwen4_exp_gb300_env_defaults(SimpleNamespace())
        return dict(os.environ)


class TestQwen4ExpRubinEnvDefaults(CustomTestCase):
    def test_every_rubin_layout_keeps_fused_routing_above_16_rows(self):
        # FlashInfer reads the same name (unset = auto), so every Rubin layout sets it explicitly.
        layouts = set()
        for tp_size, max_running_requests in ((1, 128), (4, 1), (4, 8)):
            cfg = _server(tp_size, max_running_requests)
            layouts.add(hook._layout(cfg))
            with self.subTest(
                tp_size=tp_size, max_running_requests=max_running_requests
            ):
                env = _rubin_defaults(cfg)
                self.assertEqual(
                    env.get("FLASHINFER_ROUTING_FORCE_BLOCK_PER_TOKEN"), "0"
                )
        self.assertEqual(layouts, set(hook._RUBIN_LAYOUT_DEFAULTS))

    def test_every_rubin_layout_keeps_greedy_only_draft_paths_off(self):
        # Q10: Rubin _TP inherits the GB300 _TP set, where both keys are "1"; the Rubin tables must win.
        for max_running_requests in (1, 8):
            with self.subTest(tp_size=4, max_running_requests=max_running_requests):
                env = _rubin_defaults(_server(4, max_running_requests))
                self.assertEqual(env.get("SGLANG_GREEDY_DRAFT_FASTPATH"), "0")
                self.assertEqual(env.get("SGLANG_SPEC_ROW_ARGMAX"), "0")
        env = _rubin_defaults(_server(1, 128))
        self.assertEqual(env.get("SGLANG_SPEC_ROW_ARGMAX"), "0")
        # No _TP1 table sets the fast path, so its environ default must be off.
        self.assertNotIn("SGLANG_GREEDY_DRAFT_FASTPATH", env)
        with patch.dict(os.environ, env, clear=True):
            self.assertFalse(envs.SGLANG_GREEDY_DRAFT_FASTPATH.get())


if __name__ == "__main__":
    unittest.main()
