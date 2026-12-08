"""DeepSeek-V4.1 encoder SWA bounded replay resolves on for supported
configurations, off (not an error) for incompatible ones when unset, and an
explicit --enable-encoder-swa-bounded-replay still fails on them."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.arg_groups import deepseek_v4_hook
from sglang.srt.model_executor.cuda_graph_config import Backend
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

_CUDA = SimpleNamespace(is_cuda=True, is_hip=False)
_HIP = SimpleNamespace(is_cuda=False, is_hip=True)


def _cfg(**overrides):
    fields = dict(
        enable_encoder_swa_bounded_replay=None,
        cuda_graph_config=SimpleNamespace(
            prefill=SimpleNamespace(backend=Backend.BREAKABLE)
        ),
        enable_prefill_cp=False,
        attn_cp_size=1,
        enable_unified_memory=False,
        disaggregation_mode="null",
        enable_mixed_chunk=False,
        enable_lora=None,
        lora_paths=None,
        enable_session_radix_cache=False,
        dsv4_attn_backend="flashmla_mega",
        enable_prefill_weight_versions=False,
        max_running_requests=256,
        chunked_prefill_size=16384,
        page_size=256,
    )
    fields.update(overrides)
    return SimpleNamespace(**fields)


class TestEncoderReplayResolution(CustomTestCase):
    def _resolve(self, cfg, platform=_CUDA, gfx95=False, attn_dp=False):
        declared = {}

        def declare(_server_args, _source, **fields):
            declared.update(fields)

        with (
            patch.object(deepseek_v4_hook, "get_platform", return_value=platform),
            patch.object(deepseek_v4_hook, "is_gfx95_supported", return_value=gfx95),
            patch.object(deepseek_v4_hook, "attn_dp_enabled_of", return_value=attn_dp),
            patch.object(deepseek_v4_hook, "declare_resolution", side_effect=declare),
        ):
            deepseek_v4_hook._resolve_deepseek_v41_encoder_replay(object(), cfg)
        return declared.get("enable_encoder_swa_bounded_replay")

    def test_unset_resolves_on_for_supported_cuda_configs(self):
        for overrides in (
            {},
            {
                "cuda_graph_config": SimpleNamespace(
                    prefill=SimpleNamespace(backend=Backend.DISABLED)
                )
            },
            {"disaggregation_mode": "prefill"},
            # The smallest chunk that still admits a hit: 128 replay rows + 1 page.
            {"chunked_prefill_size": 128 + 256},
        ):
            with self.subTest(overrides=overrides):
                self.assertIs(self._resolve(_cfg(**overrides)), True)
        self.assertIs(self._resolve(_cfg(), attn_dp=True), True)

    def test_unset_resolves_off_for_incompatible_configs(self):
        for overrides in (
            {
                "cuda_graph_config": SimpleNamespace(
                    prefill=SimpleNamespace(backend=Backend.FULL)
                )
            },
            {"enable_prefill_cp": True},
            {"attn_cp_size": 2},
            {"enable_unified_memory": True},
            {"disaggregation_mode": "decode"},
            {"enable_mixed_chunk": True},
            {"enable_lora": True},
            {"lora_paths": ["adapter"]},
            {"enable_session_radix_cache": True},
            {"dsv4_attn_backend": "trtllm"},
            {"enable_prefill_weight_versions": True},
            {"chunked_prefill_size": 128 + 255},
            {"chunked_prefill_size": -1},
        ):
            with self.subTest(overrides=overrides):
                self.assertIs(self._resolve(_cfg(**overrides)), False)

    def test_unset_stays_opt_in_off_cuda(self):
        # Image requests are refused off CUDA under encoder replay.
        self.assertIs(self._resolve(_cfg(), platform=_HIP, gfx95=True), False)

    def test_explicit_off_declares_nothing(self):
        cfg = _cfg(enable_encoder_swa_bounded_replay=False, dsv4_attn_backend="trtllm")
        self.assertIsNone(self._resolve(cfg))

    def test_explicit_on_rejects_incompatible_configs(self):
        for overrides in (
            {"disaggregation_mode": "decode"},
            {"enable_prefill_cp": True},
            {"dsv4_attn_backend": "trtllm"},
            {"enable_prefill_weight_versions": True},
        ):
            with self.subTest(overrides=overrides):
                cfg = _cfg(enable_encoder_swa_bounded_replay=True, **overrides)
                with self.assertRaisesRegex(
                    ValueError, "--enable-encoder-swa-bounded-replay does not support"
                ):
                    self._resolve(cfg)

    def test_explicit_on_is_kept_on_gfx950(self):
        cfg = _cfg(
            enable_encoder_swa_bounded_replay=True,
            cuda_graph_config=SimpleNamespace(
                prefill=SimpleNamespace(backend=Backend.DISABLED)
            ),
        )
        self.assertIsNone(self._resolve(cfg, platform=_HIP, gfx95=True))


if __name__ == "__main__":
    unittest.main()
