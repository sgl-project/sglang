"""Sampling-mask admission and speculative policy require no sampler or device."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.sampling.sampling_params import TOP_K_ALL, SamplingParams
from sglang.srt.speculative import spec_sampling_mask
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


class TestSamplingMaskAdmission(CustomTestCase):
    def test_bounded_support_admission(self):
        """A probability threshold alone cannot replace the exact row-size limit."""
        for top_k, top_p, min_p, admitted in (
            (1, 1.0, 0.0, True),
            (64, 0.9, 0.2, True),
            (65, 0.9, 0.0, False),
            (-1, 0.7, 0.0, True),
            (-1, 1.0, 0.0, False),
            (-1, 0.7, 0.1, False),
            (-1, 1.0, 0.1, False),
        ):
            with self.subTest(top_k=top_k, top_p=top_p, min_p=min_p):
                params = SamplingParams(top_k=top_k, top_p=top_p, min_p=min_p)
                error = spec_sampling_mask.validate_sampling_mask_request(params, 64)
                self.assertEqual(error is None, admitted)
                if error:
                    self.assertIn("1 <= top_k <= 64", error)

    def test_dflash_family_capture_still_requires_finite_top_k(self):
        """An admitted ordinary top-p-only row cannot size a finite-k verifier."""
        req = SimpleNamespace(sampling_params=SimpleNamespace(top_k=TOP_K_ALL, min_p=0))
        spec = SimpleNamespace(
            speculative_accept_threshold_single=1.0,
            speculative_accept_threshold_acc=1.0,
        )
        with (
            patch.object(spec_sampling_mask, "get_spec", return_value=spec),
            patch.object(
                spec_sampling_mask,
                "is_dflash_sampling_verify_available",
                return_value=True,
            ),
            spec_sampling_mask.envs.SGLANG_SIMULATE_ACC_LEN.override(0),
        ):
            for algorithm in (SpeculativeAlgorithm.DFLASH, SpeculativeAlgorithm.DSPARK):
                with self.subTest(algorithm=algorithm):
                    self.assertIn(
                        "finite top_k",
                        spec_sampling_mask.validate_spec_sampling_mask_request(
                            req, algorithm
                        ),
                    )


if __name__ == "__main__":
    unittest.main()
