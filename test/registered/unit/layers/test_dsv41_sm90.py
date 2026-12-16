# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for the DeepSeek-V4.1 SM90 single-switch registry and launch env."""

from __future__ import annotations

import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.layers import dsv41_sm90


def _fake_model_config(model_type: str = "deepseek_v41") -> SimpleNamespace:
    return SimpleNamespace(hf_config=SimpleNamespace(model_type=model_type))


def _clear_managed_envs() -> None:
    keys = {spec.name for spec in dsv41_sm90._LAUNCH_ENV}
    keys.update(
        {
            "SGLANG_OPT_DSV41_SM90",
            "SGLANG_OPT_DSV41_SM90_DISABLE",
            "SGLANG_OPT_DSV41_SM90_LOSSY",
            "SGLANG_OPT_DSV41_DP_LOCAL_ROUTER",
            "SGLANG_OPT_DSV41_ROW_INVARIANT_ROUTER",
            "SGLANG_OPT_DSV41_SM90_GLUON_ROUTER",
            "SGLANG_DISAGGREGATION_THREAD_POOL_SIZE",
        }
    )
    for key in keys:
        os.environ.pop(key, None)


class TestDsv41Sm90Registry(unittest.TestCase):
    def setUp(self) -> None:
        self._saved_env = dict(os.environ)
        _clear_managed_envs()

    def tearDown(self) -> None:
        os.environ.clear()
        os.environ.update(self._saved_env)

    def test_launch_env_table_invariants(self) -> None:
        seen: set[tuple[str, str, str]] = set()
        for spec in dsv41_sm90._LAUNCH_ENV:
            self.assertTrue(spec.name)
            self.assertEqual(
                spec.external,
                not spec.name.startswith("SGLANG_"),
                f"external flag mismatch on {spec.name}",
            )
            self.assertTrue(spec.subsystems)
            self.assertTrue(spec.scopes)
            for sub in spec.subsystems:
                self.assertIn(sub, dsv41_sm90.SUBSYSTEMS)
            for scope in spec.scopes:
                self.assertIn(scope, dsv41_sm90.LAUNCH_SCOPES)
                for sub in spec.subsystems:
                    key = (spec.name, sub, scope)
                    self.assertNotIn(key, seen, f"Duplicate _LAUNCH_ENV rule: {key}")
                    seen.add(key)
            for opt in spec.requires_lossy:
                self.assertIn(opt, dsv41_sm90.LOSSY_OPTIONS)

    def test_resolve_off_wrong_model_and_non_sm90(self) -> None:
        sel = dsv41_sm90.resolve_dsv41_sm90(
            enabled=False,
            model_type="deepseek_v41",
            sm90=True,
            disable=(),
            lossy=(),
            disaggregation_mode="null",
            encoder_only=False,
        )
        self.assertEqual(sel.subsystems, frozenset())
        self.assertEqual(sel.off_reason, "")

        sel_model = dsv41_sm90.resolve_dsv41_sm90(
            enabled=True,
            model_type="deepseek_v3",
            sm90=True,
            disable=(),
            lossy=(),
            disaggregation_mode="null",
            encoder_only=False,
        )
        self.assertEqual(sel_model.subsystems, frozenset())
        self.assertIn("deepseek_v3", sel_model.off_reason)

        sel_gpu = dsv41_sm90.resolve_dsv41_sm90(
            enabled=True,
            model_type="deepseek_v41",
            sm90=False,
            disable=(),
            lossy=(),
            disaggregation_mode="null",
            encoder_only=False,
        )
        self.assertEqual(sel_gpu.subsystems, frozenset())
        self.assertIn("SM90", sel_gpu.off_reason)

    def test_unknown_disable_or_lossy_raises(self) -> None:
        with self.assertRaisesRegex(ValueError, "SGLANG_OPT_DSV41_SM90_DISABLE"):
            dsv41_sm90.resolve_dsv41_sm90(
                enabled=True,
                model_type="deepseek_v41",
                sm90=True,
                disable=("not_a_subsystem",),
                lossy=(),
                disaggregation_mode="null",
                encoder_only=False,
            )
        with self.assertRaisesRegex(ValueError, "SGLANG_OPT_DSV41_SM90_LOSSY"):
            dsv41_sm90.resolve_dsv41_sm90(
                enabled=True,
                model_type="deepseek_v41",
                sm90=True,
                disable=(),
                lossy=("not_a_lossy_opt",),
                disaggregation_mode="null",
                encoder_only=False,
            )

    @patch.object(dsv41_sm90, "is_sm90_supported", return_value=True)
    def test_mix_tp8_launch_env_lossless_and_no_pd_leaks(self, _sm90) -> None:
        os.environ["SGLANG_OPT_DSV41_SM90"] = "1"
        mc = _fake_model_config()
        sel = dsv41_sm90.resolve_dsv41_sm90_from_env(
            model_config=mc,
            disaggregation_mode="null",
            encoder_only=False,
            attn_dp_size=1,
        )
        self.assertEqual(sel.role, "mix")
        self.assertEqual(sel.lossy, frozenset())

        dsv41_sm90.apply_dsv41_sm90_launch_env(
            model_config=mc,
            disaggregation_mode="null",
            encoder_only=False,
            attn_dp_size=1,
        )
        self.assertEqual(
            os.environ.get("SGLANG_CUSTOM_ALL_REDUCE_V2_PULL_BLOCKS"), "78"
        )
        self.assertEqual(os.environ.get("SGLANG_HOST_POOL_ASSERTS"), "0")
        self.assertEqual(os.environ.get("NCCL_PROTO"), "LL128")
        for forbidden in (
            "SGLANG_OPT_DSV41_PREFILL_ASYNC_PREP",
            "SGLANG_OPT_DSV41_PARKED_CHUNK_BYPASS",
            "SGLANG_OPT_DSV41_DECODE_ASYNC_PREP",
            "SGLANG_OPT_DSV41_ROW_INVARIANT_ROUTER",
            "SGLANG_DISAGGREGATION_QUEUE_SIZE",
        ):
            self.assertNotIn(forbidden, os.environ)

    @patch.object(dsv41_sm90, "is_sm90_supported", return_value=True)
    def test_mix_dp8_launch_env_and_local_router_opt_in(self, _sm90) -> None:
        os.environ["SGLANG_OPT_DSV41_SM90"] = "1"
        mc = _fake_model_config()
        dsv41_sm90.apply_dsv41_sm90_launch_env(
            model_config=mc,
            disaggregation_mode="null",
            encoder_only=False,
            attn_dp_size=8,
        )
        self.assertEqual(
            os.environ.get("SGLANG_CUSTOM_ALL_REDUCE_V2_PULL_BLOCKS"), "32"
        )
        self.assertEqual(os.environ.get("SGLANG_HOST_POOL_ASSERTS"), "0")
        self.assertEqual(os.environ.get("SGLANG_OPT_DSV41_DP_TOPK_3PLANE_AG"), "1")
        self.assertNotIn("SGLANG_OPT_DSV41_ROW_INVARIANT_ROUTER", os.environ)
        self.assertNotIn("SGLANG_OPT_DSV41_DECODE_ASYNC_PREP", os.environ)
        self.assertNotIn("SGLANG_OPT_DSV41_PREFILL_ASYNC_PREP", os.environ)

        # Opting into dp_local_router activates ROW_INVARIANT_ROUTER on dp_mix.
        _clear_managed_envs()
        os.environ["SGLANG_OPT_DSV41_SM90"] = "1"
        os.environ["SGLANG_OPT_DSV41_DP_LOCAL_ROUTER"] = "1"
        dsv41_sm90.apply_dsv41_sm90_launch_env(
            model_config=mc,
            disaggregation_mode="null",
            encoder_only=False,
            attn_dp_size=8,
        )
        self.assertEqual(os.environ.get("SGLANG_OPT_DSV41_ROW_INVARIANT_ROUTER"), "1")

    @patch.object(dsv41_sm90, "is_sm90_supported", return_value=True)
    def test_prefill_decode_and_encoder_scopes(self, _sm90) -> None:
        mc = _fake_model_config()

        # Prefill: 78 pull blocks, PD & EPD defaults, capped Mooncake queue size, empty SWA override.
        os.environ["SGLANG_OPT_DSV41_SM90"] = "1"
        os.environ["SGLANG_DISAGGREGATION_THREAD_POOL_SIZE"] = "6"
        os.environ["SGLANG_OPT_SWA_WINDOW_EVICTION"] = ""
        dsv41_sm90.apply_dsv41_sm90_launch_env(
            model_config=mc,
            disaggregation_mode="prefill",
            encoder_only=False,
            attn_dp_size=1,
        )
        self.assertEqual(
            os.environ.get("SGLANG_CUSTOM_ALL_REDUCE_V2_PULL_BLOCKS"), "78"
        )
        self.assertEqual(os.environ.get("SGLANG_DISAGGREGATION_QUEUE_SIZE"), "6")
        self.assertEqual(os.environ.get("SGLANG_OPT_SWA_WINDOW_EVICTION"), "1")
        self.assertEqual(os.environ.get("SGLANG_OPT_DSV41_PREFILL_ASYNC_PREP"), "1")
        self.assertEqual(os.environ.get("SGLANG_OPT_DSV41_ENCODER_ZEROCOPY_ZMQ"), "1")
        self.assertNotIn("SGLANG_OPT_DSV41_DECODE_ASYNC_PREP", os.environ)

        # Decode: 32 pull blocks, decode lossy defaults, ROW_INVARIANT_ROUTER=1, user override wins.
        _clear_managed_envs()
        os.environ["SGLANG_OPT_DSV41_SM90"] = "1"
        os.environ["NCCL_PROTO"] = "Simple"
        sel_d = dsv41_sm90.resolve_dsv41_sm90_from_env(
            model_config=mc,
            disaggregation_mode="decode",
            encoder_only=False,
            attn_dp_size=8,
        )
        self.assertEqual(
            sel_d.lossy,
            frozenset({"fp8_lm_head_target", "dp_local_router", "dp_swapab_split"}),
        )
        dsv41_sm90.apply_dsv41_sm90_launch_env(
            model_config=mc,
            disaggregation_mode="decode",
            encoder_only=False,
            attn_dp_size=8,
        )
        self.assertEqual(
            os.environ.get("SGLANG_CUSTOM_ALL_REDUCE_V2_PULL_BLOCKS"), "32"
        )
        self.assertEqual(os.environ.get("SGLANG_OPT_DSV41_ROW_INVARIANT_ROUTER"), "1")
        self.assertEqual(os.environ.get("SGLANG_OPT_DSV41_DECODE_ASYNC_PREP"), "1")
        self.assertEqual(os.environ.get("NCCL_PROTO"), "Simple")
        self.assertNotIn("SGLANG_OPT_DSV41_PREFILL_ASYNC_PREP", os.environ)

        # Explicit empty SGLANG_OPT_DSV41_SM90_LOSSY="" disables decode lossy defaults
        # while keeping lossless decode launch env defaults (including row-invariant router).
        _clear_managed_envs()
        os.environ["SGLANG_OPT_DSV41_SM90"] = "1"
        os.environ["SGLANG_OPT_DSV41_SM90_LOSSY"] = ""
        sel_d_lossless = dsv41_sm90.resolve_dsv41_sm90_from_env(
            model_config=mc,
            disaggregation_mode="decode",
            encoder_only=False,
            attn_dp_size=8,
        )
        self.assertEqual(sel_d_lossless.lossy, frozenset())
        dsv41_sm90.apply_dsv41_sm90_launch_env(
            model_config=mc,
            disaggregation_mode="decode",
            encoder_only=False,
            attn_dp_size=8,
        )
        self.assertEqual(os.environ.get("SGLANG_OPT_DSV41_ROW_INVARIANT_ROUTER"), "1")

        # SGLANG_OPT_DSV41_SM90_GLUON_ROUTER=0 disables row-invariant router helper.
        with patch.object(dsv41_sm90, "dsv41_sm90_on", return_value=True):
            os.environ["SGLANG_OPT_DSV41_SM90_GLUON_ROUTER"] = "0"
            self.assertFalse(dsv41_sm90.dsv41_sm90_row_invariant_router())
            os.environ["SGLANG_OPT_DSV41_SM90_GLUON_ROUTER"] = "1"
            self.assertTrue(dsv41_sm90.dsv41_sm90_row_invariant_router())

        # Encoder-only: exports zero launch env overrides.
        _clear_managed_envs()
        os.environ["SGLANG_OPT_DSV41_SM90"] = "1"
        before = dict(os.environ)
        dsv41_sm90.apply_dsv41_sm90_launch_env(
            model_config=mc,
            disaggregation_mode="null",
            encoder_only=True,
            attn_dp_size=1,
        )
        self.assertEqual(os.environ, before)

    def test_is_decode_or_dp_mix_helper(self) -> None:
        with (
            patch.object(dsv41_sm90, "dsv41_sm90_role", return_value="decode"),
            patch.object(
                dsv41_sm90, "get_parallel", return_value=SimpleNamespace(attn_dp_size=1)
            ),
        ):
            self.assertTrue(dsv41_sm90.dsv41_sm90_is_decode_or_dp_mix())

        with (
            patch.object(dsv41_sm90, "dsv41_sm90_role", return_value="mix"),
            patch.object(
                dsv41_sm90, "get_parallel", return_value=SimpleNamespace(attn_dp_size=8)
            ),
        ):
            self.assertTrue(dsv41_sm90.dsv41_sm90_is_decode_or_dp_mix())

        with (
            patch.object(dsv41_sm90, "dsv41_sm90_role", return_value="mix"),
            patch.object(
                dsv41_sm90, "get_parallel", return_value=SimpleNamespace(attn_dp_size=1)
            ),
        ):
            self.assertFalse(dsv41_sm90.dsv41_sm90_is_decode_or_dp_mix())

        with (
            patch.object(dsv41_sm90, "dsv41_sm90_role", return_value="prefill"),
            patch.object(
                dsv41_sm90, "get_parallel", return_value=SimpleNamespace(attn_dp_size=8)
            ),
        ):
            self.assertFalse(dsv41_sm90.dsv41_sm90_is_decode_or_dp_mix())
