"""quantization="int_exact" refuses what it does not make exact: the startup check lists every
such setting, requests the exact sampler does not implement are refused, and layers without an
exact form raise instead of running their batch-dependent default kernel."""

import unittest
from types import SimpleNamespace

from sglang.srt.arg_groups.int_exact_hook import _int_exact_problems
from sglang.srt.environ import envs
from sglang.srt.layers.quantization.int_exact import request_problem
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


def _cfg(**overrides):
    base = dict(
        attention_backend="int_exact",
        prefill_attention_backend=None,
        decode_attention_backend=None,
        enable_torch_compile=False,
        speculative_algorithm=None,
        tp_size=1,
        pp_size=1,
        dp_size=1,
        ep_size=1,
        enable_hierarchical_cache=False,
        disaggregation_mode="null",
    )
    base.update(overrides)
    return SimpleNamespace(**base)


def _hf(**overrides):
    base = dict(tie_word_embeddings=False)
    base.update(overrides)
    return SimpleNamespace(**base)


class TestIntExactStartupCheck(CustomTestCase):
    def setUp(self):
        self._aiter = envs.SGLANG_USE_AITER.override(False)
        self._aiter.__enter__()

    def tearDown(self):
        self._aiter.__exit__(None, None, None)

    def test_supported_setup_has_no_problem(self):
        self.assertEqual(_int_exact_problems(_cfg(), _hf()), [])

    def test_each_unsupported_setting_is_named(self):
        cases = {
            "attention-backend": (_cfg(attention_backend="triton"), _hf()),
            "decode-attention-backend": (_cfg(decode_attention_backend="aiter"), _hf()),
            "torch-compile": (_cfg(enable_torch_compile=True), _hf()),
            "speculative": (_cfg(speculative_algorithm="EAGLE"), _hf()),
            "tp-size": (_cfg(tp_size=2), _hf()),
            "hierarchical-cache": (_cfg(enable_hierarchical_cache=True), _hf()),
            "disaggregation": (_cfg(disaggregation_mode="prefill"), _hf()),
            "mixture-of-experts": (_cfg(), _hf(num_experts=128)),
            "tied": (_cfg(), _hf(tie_word_embeddings=True)),
        }
        for needle, (cfg, hf) in cases.items():
            with self.subTest(needle=needle):
                problems = _int_exact_problems(cfg, hf)
                self.assertEqual(len(problems), 1, problems)
                self.assertIn(needle, problems[0])

    def test_aiter_is_refused(self):
        with envs.SGLANG_USE_AITER.override(True):
            problems = _int_exact_problems(_cfg(), _hf())
        self.assertEqual(len(problems), 1)
        self.assertIn("AITER", problems[0])

    def test_all_problems_reported_at_once(self):
        problems = _int_exact_problems(
            _cfg(tp_size=2, enable_torch_compile=True), _hf(num_experts=8)
        )
        self.assertEqual(len(problems), 3)


class TestIntExactRequestProblem(CustomTestCase):
    def test_plain_requests_pass(self):
        self.assertIsNone(request_problem(None, {"temperature": 0}))
        self.assertIsNone(request_problem([False, False], [{"temperature": 0.7}, {}]))

    def test_sampling_mask_and_watermark_refused(self):
        self.assertEqual(request_problem(True, {}), "return_sampling_mask")
        self.assertEqual(
            request_problem([False, True], [{}, {}]), "return_sampling_mask"
        )
        self.assertEqual(
            request_problem(None, [{}, {"watermark": {"gamma": 0.25}}]), "watermark"
        )


if __name__ == "__main__":
    unittest.main()
