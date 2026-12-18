import os
import unittest
from types import SimpleNamespace
from unittest.mock import ANY, patch

from sglang.srt.arg_groups import attention_hook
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


def _ucache_state_dtype_check(mamba_ssm_dtype):
    """_check_gdn_replayssm_ucache's state dtype gate alone (model / spec / cache checks stubbed)."""
    cfg = SimpleNamespace(mamba_ssm_dtype=mamba_ssm_dtype)
    with (
        patch.object(attention_hook, "resolving_view", return_value=cfg),
        patch.object(attention_hook, "_check_gdn_replayssm_ucache_model"),
        patch.object(attention_hook, "_check_gdn_replayssm_ucache_spec"),
        patch.object(attention_hook, "_check_gdn_replayssm_ucache_cache"),
        patch.object(attention_hook, "_check_gdn_replayssm_ucache_megakernel"),
        patch.object(attention_hook, "declare_resolution") as declare,
    ):
        attention_hook._check_gdn_replayssm_ucache(SimpleNamespace())
    return declare


def _ucache_pinned_state_dtype(mamba_ssm_dtype, env):
    cfg = SimpleNamespace(
        mamba_ssm_dtype=mamba_ssm_dtype,
        disable_radix_cache=False,
        radix_cache_skip_decode_insert=False,
    )
    with (
        patch.dict(os.environ, env, clear=True),
        patch.object(
            attention_hook, "gdn_ucache_track_rings_supported", return_value=True
        ),
    ):
        attention_hook._pin_gdn_ucache_state_dtype_env(cfg, flag="--u")
        return os.environ["GDN_UCACHE_STATE_DTYPE"]


class TestQwen4ExpRubinEnvDefaults(CustomTestCase):
    def test_ucache_takes_an_fp16_or_bf16_state_pool(self):
        # The Rubin T point serves the u-cache verify on the precedented bf16 state as well.
        for dtype in ("float16", "bfloat16"):
            with self.subTest(dtype=dtype):
                _ucache_state_dtype_check(dtype).assert_not_called()
        _ucache_state_dtype_check(None).assert_called_once_with(
            ANY, "_handle_linear_attn_backend", mamba_ssm_dtype="float16"
        )
        with self.assertRaisesRegex(ValueError, "float16 or bfloat16"):
            _ucache_state_dtype_check("float32")

    def test_ucache_pins_the_materialize_state_dtype_to_the_pool(self):
        self.assertEqual(_ucache_pinned_state_dtype("float16", {}), "fp16")
        self.assertEqual(_ucache_pinned_state_dtype(None, {}), "fp16")
        self.assertEqual(_ucache_pinned_state_dtype("bfloat16", {}), "bf16")
        with self.assertRaisesRegex(ValueError, "GDN_UCACHE_STATE_DTYPE=bf16"):
            _ucache_pinned_state_dtype("bfloat16", {"GDN_UCACHE_STATE_DTYPE": "fp16"})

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

    def test_every_rubin_layout_keeps_nonbitwise_smallm_routes_off(self):
        # Rubin _TP inherits the GB300 _TP set, where both keys are "1"; the Rubin table must win.
        fields = (
            envs.SGLANG_ENABLE_SM107_BF16_SMALLM_NONBITWISE_ROUTES,
            envs.SGLANG_ENABLE_SM107_BF16_SMALLM_NONBITWISE_LOWM_ROUTES,
        )
        for max_running_requests in (1, 8):
            with self.subTest(tp_size=4, max_running_requests=max_running_requests):
                env = _rubin_defaults(_server(4, max_running_requests))
                for field in fields:
                    self.assertEqual(env.get(field.name), "0")
        # No _TP1 table sets them, so their environ defaults must be off.
        env = _rubin_defaults(_server(1, 128))
        with patch.dict(os.environ, env, clear=True):
            for field in fields:
                self.assertNotIn(field.name, env)
                self.assertFalse(field.get())


if __name__ == "__main__":
    unittest.main()
