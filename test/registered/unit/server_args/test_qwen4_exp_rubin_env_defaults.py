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


def _server(tp_size, max_running_requests, disaggregation_mode="null", extra_slots=None):
    return SimpleNamespace(
        model_path="qwen4-exp",
        trust_remote_code=True,
        revision=None,
        model_config_parser=None,
        disaggregation_mode=disaggregation_mode,
        disaggregation_decode_extra_slots=extra_slots,
        attn_dp_size=1,
        dp_size=1,
        enable_dp_attention=False,
        tp_size=tp_size,
        max_running_requests=max_running_requests,
        gc_threshold=None,
    )


def _pd_server(mode):
    # The measured PD shapes: TP1 prefill; DEP4 decode at 256 running requests (64 per rank).
    cfg = _server(1 if mode == "prefill" else 4, None if mode == "prefill" else 256)
    cfg.disaggregation_mode = mode
    cfg.attn_dp_size = 1 if mode == "prefill" else 4
    return cfg


def _rubin_defaults(cfg, server_args=None):
    with (
        patch.dict(os.environ, {}, clear=True),
        patch.object(hook, "resolving_view", return_value=cfg),
        patch.object(hook, "parse_connector_type", return_value=None),
        patch.object(hook, "get_config", return_value=None),
        patch.object(hook, "is_qwen4_exp", return_value=True),
        patch("sglang.srt.utils.is_sm103", return_value=False),
        patch("sglang.srt.utils.is_sm107", return_value=True),
    ):
        hook.apply_qwen4_exp_gb300_env_defaults(server_args or SimpleNamespace())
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
        for tp_size, max_running_requests, mode in (
            (1, 128, "null"),
            (4, 1, "null"),
            (4, 8, "null"),
            (1, None, "prefill"),
            (1, 1, "decode"),
        ):
            cfg = _server(tp_size, max_running_requests, mode)
            layouts.add(hook._rubin_layout(cfg))
            with self.subTest(
                tp_size=tp_size, max_running_requests=max_running_requests, mode=mode
            ):
                env = _rubin_defaults(cfg)
                self.assertEqual(
                    env.get("FLASHINFER_ROUTING_FORCE_BLOCK_PER_TOKEN"), "0"
                )
        for mode in ("prefill", "decode"):
            cfg = _pd_server(mode)
            layouts.add(hook._layout(cfg))
            with self.subTest(pd=mode):
                env = _rubin_defaults(cfg)
                self.assertEqual(
                    env.get("FLASHINFER_ROUTING_FORCE_BLOCK_PER_TOKEN"), "0"
                )
        self.assertEqual(layouts, set(hook._RUBIN_LAYOUT_DEFAULTS))

    def test_rubin_pd_layouts_take_the_pd_serving_paths(self):
        prefill = _rubin_defaults(_pd_server("prefill"))
        self.assertEqual(hook._layout(_pd_server("prefill")), hook._PREFILL)
        for name, value in (
            ("SGLANG_Q38_RB3", "1"),
            ("SGLANG_HICACHE_WRITE_BACK_VICTIM_FENCE", "1"),
            ("SGLANG_PLE_FUSED_EXTEND_CONV_CUDNN_SHAPES_MAX_ROW", "65536"),
        ):
            self.assertEqual(prefill.get(name), value)
        decode = _rubin_defaults(_pd_server("decode"))
        self.assertEqual(hook._layout(_pd_server("decode")), hook._DP)
        # Lossy FP8D and the deployment's transport / host-tier keys stay in the recipe.
        for env in (prefill, decode):
            for name in ("SGLANG_Q38_FP8D", "SGLANG_DTIER", "SGLANG_MOONCAKE_CUSTOM_MEM_POOL"):
                self.assertNotIn(name, env)
            for pin in ("SGLANG_FLASHINFER_TACTIC_PIN_FILE",):
                self.assertTrue(os.path.isfile(env[pin]), env[pin])

    def test_every_rubin_layout_keeps_greedy_only_draft_paths_off(self):
        # Q10: Rubin _TP inherits the GB300 _TP set, where both keys are "1"; the Rubin tables must win.
        for max_running_requests in (1, 8):
            with self.subTest(tp_size=4, max_running_requests=max_running_requests):
                env = _rubin_defaults(_server(4, max_running_requests))
                self.assertEqual(env.get("SGLANG_GREEDY_DRAFT_FASTPATH"), "0")
                self.assertEqual(env.get("SGLANG_SPEC_ROW_ARGMAX"), "0")
                # Synthetic-acceptance-only pre-draw: also "1" in the GB300 _TP set.
                self.assertEqual(env.get("SGLANG_PERFLL_HOST_SIM_PREDRAW"), "0")
        for cfg in (_server(1, 128), _pd_server("decode")):
            env = _rubin_defaults(cfg)
            self.assertEqual(env.get("SGLANG_SPEC_ROW_ARGMAX"), "0")
            for name in ("SGLANG_Q38C_DRAFT_BF16_TOP1", "SGLANG_Q38_LOOP_GLUE"):
                self.assertNotIn(name, env)
        env = _rubin_defaults(_server(1, 128))
        # No _TP1 table sets the fast path, so its environ default must be off.
        self.assertNotIn("SGLANG_GREEDY_DRAFT_FASTPATH", env)
        with patch.dict(os.environ, env, clear=True):
            self.assertFalse(envs.SGLANG_GREEDY_DRAFT_FASTPATH.get())

    def test_rubin_tep_and_tp1_keep_the_smallm_route_pack_off(self):
        # Rubin _TP inherits the GB300 _TP set, where these keys are "1"; the Rubin table must win.
        fields = (
            envs.SGLANG_ENABLE_SM107_BF16_SMALLM_ROUTES,
            envs.SGLANG_ENABLE_SM107_SHARED_EXPERT_FUSED_ACT,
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

    def test_prefill_stack_serves_tp1_and_pd_prefill_only(self):
        # The V2.1 prefill kernels are defaults on the T c256 server and the PD prefill server; TEP decode keeps
        # the stock prefill path.
        stack = hook._RUBIN_PREFILL_STACK
        for cfg in (_server(1, 128), _server(1, None, "prefill")):
            with self.subTest(layout=hook._layout(cfg)):
                env = _rubin_defaults(cfg)
                self.assertEqual({k: env.get(k) for k in stack}, stack)
        for max_running_requests in (1, 8):
            with self.subTest(tp_size=4, max_running_requests=max_running_requests):
                env = _rubin_defaults(_server(4, max_running_requests))
                self.assertFalse(set(stack) & set(env))

    def test_pd_prefill_takes_the_ple_fold_and_t_does_not(self):
        # The measured PD prefill renders served the PLE fold; the T c256 server and TEP decode ran without it.
        fold = {
            "SGLANG_Q38_PLE_CONV_TAIL": "1",
            "SGLANG_Q38_PLE_SCALE_SCALAR": "1",
            "SGLANG_Q38_PLE_SMALL_CUMMAX": "1",
            "SGLANG_Q38_PLE_GATE_CHAIN": "1",
        }
        env = _rubin_defaults(_server(1, None, "prefill"))
        self.assertEqual({k: env.get(k) for k in fold}, fold)
        for cfg in (_server(1, 128), _server(4, 1), _server(1, 1, "decode"), _pd_server("decode")):
            with self.subTest(layout=hook._rubin_layout(cfg)):
                self.assertFalse(set(fold) & set(_rubin_defaults(cfg)))

    def test_rubin_tp1_decode_takes_the_compliant_c80_set(self):
        # The c80 1P7D decode worker (TP1, cap 1): its own set, not the aggregated _TP1 one.
        cfg = _server(1, 1, "decode")
        self.assertEqual(hook._layout(cfg), hook._TP1)  # GB300 keeps serving it as _TP1
        self.assertEqual(hook._rubin_layout(cfg), hook._TP1_DECODE)
        server_args = SimpleNamespace()
        env = _rubin_defaults(cfg, server_args)
        self.assertEqual(env.get("SGLANG_Q38C_MK_GDN"), "1")
        self.assertEqual(env.get("SGLANG_Q38_LMHEAD_DIE_LOCAL"), "1")
        self.assertNotIn("SGLANG_QSA_FP8_POOL_VERIFY", env)  # aggregated _TP1 only
        self.assertEqual(env.get("SGLANG_PERFLL_HOST_SIM_PREDRAW"), "0")  # synthetic-acceptance-only
        # Same PD handshake tag as the Rubin _PREFILL server it pairs with.
        prefill = _rubin_defaults(_server(1, None, "prefill"))
        self.assertEqual(env.get("SGLANG_ENABLE_GDN_UCACHE_PD"), prefill.get("SGLANG_ENABLE_GDN_UCACHE_PD"))
        # Neither engages with an FP8 KV pool and FP8 indexer.
        self.assertNotIn("SGLANG_Q38C_MK_QSA", env)
        self.assertNotIn("SGLANG_QSA_QPF_KV_PRESTORE", env)
        # Q10, and the low-M route classes that failed the forward-logprob probe.
        for name in (
            "SGLANG_GREEDY_DRAFT_FASTPATH",
            "SGLANG_Q38C_MK_MTP",
            "SGLANG_SPEC_ROW_ARGMAX",
            "SGLANG_ENABLE_SM107_BF16_SMALLM_NONBITWISE_ROUTES",
            "SGLANG_ENABLE_SM107_BF16_SMALLM_NONBITWISE_LOWM_ROUTES",
            "SGLANG_Q38_TP1_LOWM_ROUTES",
            "SGLANG_Q38_QKV_T32",
        ):
            self.assertEqual(env.get(name), "0", name)
        for name in ("Q38_MTP_FULL_INPUT_FOLD", "Q38_MTP_POSTVERIFY_FUSED_ACCEPT", "SGLANG_Q38C_LOOP_GLUE"):
            self.assertNotIn(name, env)
        self.assertEqual(
            server_args._resolved_overrides,
            [("apply_qwen4_exp_gb300_env_defaults", {"disaggregation_decode_extra_slots": 16})],
        )

    def test_rubin_pd_decode_takes_the_measured_gc_threshold(self):
        # The DEP4 PD decode server (_DP): the main-process GC thresholds of the measured C940 / C680 / C375 decodes.
        server_args = SimpleNamespace()
        _rubin_defaults(_pd_server("decode"), server_args)
        self.assertEqual(
            server_args._resolved_overrides,
            [("apply_qwen4_exp_gb300_env_defaults", {"gc_threshold": [50000, 50, 1000]})],
        )
        # An explicit --gc-threshold wins; aggregated DP attention, PD prefill, TEP, T and the c80 decode keep theirs.
        explicit = _pd_server("decode")
        explicit.gc_threshold = [700, 10, 10]
        agg_dp = _pd_server("decode")
        agg_dp.disaggregation_mode = "null"
        self.assertEqual(hook._layout(agg_dp), hook._DP)
        for cfg in (explicit, agg_dp, _pd_server("prefill"), _server(4, 1), _server(1, 128), _server(1, 1, "decode")):
            server_args = SimpleNamespace()
            _rubin_defaults(cfg, server_args)
            declared = getattr(server_args, "_resolved_overrides", [])
            self.assertFalse(any("gc_threshold" in fields for _, fields in declared), declared)

    def test_rubin_pd_decode_keeps_the_ple_table_tp_sharded(self):
        # Each DEP4 decode rank pins its TP shard of the PLE table; the full per-rank table needs the shared /dev/shm one.
        env = _rubin_defaults(_pd_server("decode"))
        self.assertNotIn("SGLANG_USE_ATTN_TP_NGRAM", env)
        with patch.dict(os.environ, env, clear=True):
            self.assertFalse(envs.SGLANG_USE_ATTN_TP_NGRAM.get())

    def test_rubin_tp1_decode_extra_slots_need_cap1_and_keep_an_explicit_value(self):
        server_args = SimpleNamespace()
        env = _rubin_defaults(_server(1, 2, "decode"), server_args)
        self.assertEqual(env.get("SGLANG_Q38C_MK_GDN"), "1")
        self.assertFalse(hasattr(server_args, "_resolved_overrides"))
        server_args = SimpleNamespace()
        _rubin_defaults(_server(1, 1, "decode", extra_slots=4), server_args)
        self.assertFalse(hasattr(server_args, "_resolved_overrides"))


if __name__ == "__main__":
    unittest.main()
