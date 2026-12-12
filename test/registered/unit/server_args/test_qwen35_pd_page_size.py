"""Qwen3.5 PD roles must derive compatible KV pages from the same input flags."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.arg_groups.model_override_base import resolving_view
from sglang.srt.arg_groups.model_overrides import qwen3_5
from sglang.srt.arg_groups.pd_disaggregation_hook import handle_pd_disaggregation
from sglang.srt.runtime_context import override_platform
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestQwen35PdPageSize(CustomTestCase):
    def _resolve(self, role, *, sm100=True, **flags):
        args = ServerArgs(
            model_path="unused",
            device="cuda",
            disaggregation_mode=role,
            disaggregation_transfer_backend="nixl",
            **flags,
        )
        model = SimpleNamespace(
            has_asymmetric_kv=False,
            head_dim=128,
            v_head_dim=128,
            swa_head_dim=128,
            swa_v_head_dim=128,
            hf_config=SimpleNamespace(
                architectures=["Qwen3_5ForConditionalGeneration"]
            ),
        )
        with (
            override_platform(
                is_cuda=True,
                is_hip=False,
                is_sail=False,
                is_sm100=sm100,
                is_hopper_with_cuda_12_3=not sm100,
                device_sm=100 if sm100 else 90,
            ),
            patch.object(qwen3_5, "model_config_of", return_value=model),
            patch.object(qwen3_5, "use_mla_backend", return_value=False),
        ):
            handle_pd_disaggregation(args)
            result = qwen3_5._qwen3_5_hybrid_overrides(args, model.hf_config)
        return args, result

    def test_same_flags_give_matching_pd_pages(self):
        cases = (
            ({}, "triton", 1),
            (
                {
                    "mamba_radix_cache_strategy": "no_buffer",
                    "disable_overlap_schedule": True,
                },
                "triton",
                1,
            ),
            ({"mamba_radix_cache_strategy": "extra_buffer"}, "trtllm_mha", 64),
            ({"disable_radix_cache": True}, "trtllm_mha", 64),
            (
                {"speculative_algorithm": "EAGLE", "speculative_eagle_topk": 1},
                "trtllm_mha",
                64,
            ),
        )
        for flags, backend, page_size in cases:
            for decode_radix in (False, True):
                for role in ("null", "prefill", "decode"):
                    role_flags = dict(flags)
                    if role == "decode":
                        role_flags["disaggregation_decode_enable_radix_cache"] = (
                            decode_radix
                        )
                    with self.subTest(flags=role_flags, role=role):
                        _, result = self._resolve(role, **role_flags)
                        self.assertEqual(
                            result,
                            {"attention_backend": backend, "page_size": page_size},
                        )

    def test_page_selection_does_not_reenable_decode_radix_cache(self):
        args, _ = self._resolve("decode")
        self.assertFalse(args.disable_radix_cache)
        self.assertTrue(resolving_view(args).disable_radix_cache)

    def test_explicit_backend_is_not_overridden(self):
        for role in ("null", "prefill", "decode"):
            with self.subTest(role=role):
                _, result = self._resolve(
                    role, attention_backend="triton", page_size=64
                )
                self.assertEqual(result, {})

    def test_non_sm100_does_not_get_a_hybrid_override(self):
        _, result = self._resolve("decode", sm100=False)
        self.assertEqual(result, {})


if __name__ == "__main__":
    unittest.main()
