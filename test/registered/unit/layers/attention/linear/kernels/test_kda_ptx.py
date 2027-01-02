"""Unit tests for the PTX KDA prefill routing wrapper."""

import unittest
from unittest.mock import Mock

import torch

from sglang.srt.layers.attention.linear.kernels.kda_ptx import PtxKDAKernel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")
register_cpu_ci(est_time=7, stage="nightly", runner_config="cpu-intel-ut")


class _RejectTriton:
    def extend(self, *args, **kwargs):
        raise AssertionError("native-eligible batch unexpectedly fell back to Triton")


class TestPtxKDATrackRouting(CustomTestCase):
    """Regression: a batch carrying the fp32 track snapshot buffer must not
    take the native PTX path — the kernel cannot write the buffer, and the
    backend copies it into the prefix-cache track slots unconditionally, so an
    unwritten buffer silently corrupts later cache restores.
    """

    def _make_kernel(self):
        kernel = PtxKDAKernel()
        kernel._ensure_loaded = lambda: None
        kernel._fwd = Mock(side_effect=AssertionError("native path must not run"))
        return kernel

    @staticmethod
    def _inputs(seq_lens=(64, 100)):
        total = sum(seq_lens)
        H, D = 2, 128

        def vals(offset):
            return torch.full((1, total, H, D), offset, dtype=torch.bfloat16)

        return {
            "q": vals(0.1),
            "k": vals(0.2),
            "v": vals(0.3),
            "g": vals(0.4),
            "beta": torch.zeros(1, total, H, dtype=torch.bfloat16),
            "ssm_states": torch.zeros(8, H, D, D, dtype=torch.float32),
            "cache_indices": torch.tensor([1, 3], dtype=torch.int32),
            "query_start_loc": torch.tensor(
                [0] + list(torch.tensor(seq_lens).cumsum(0).tolist()),
                dtype=torch.int32,
            ),
            "A_log": torch.zeros(H, dtype=torch.float32),
            "dt_bias": torch.zeros(H * D, dtype=torch.float32),
            # Safe gate; without a lower bound every batch takes Triton.
            "lower_bound": -5.0,
            "extend_seq_lens_cpu": list(seq_lens),
        }

    def test_batch_without_track_state_stays_native(self):
        kernel = self._make_kernel()
        kernel._triton = _RejectTriton()
        h = torch.zeros(3, 2, 128, 128, dtype=torch.float32)
        beta_flags = []

        def fake_fwd(*args, **kwargs):
            beta_flags.append(kwargs["use_beta_sigmoid_in_kernel"])
            return [
                args[2].clone(),  # out == v
                kwargs["initial_state"].clone(),  # final_state
                *([None] * 8),
                h,  # result[10]
            ]

        kernel._fwd = fake_fwd
        x = self._inputs()

        for beta_kwargs in ({"beta_is_raw": True}, {}, {"beta_is_raw": False}):
            out, h_out = kernel.extend(
                **x,
                **beta_kwargs,
                return_intermediate_states=True,
                track_ssm_h_src=torch.empty(0, dtype=torch.long),
            )
            self.assertEqual(tuple(out.shape), (1, 164, 2, 128))
            self.assertIs(h_out, h)
        self.assertEqual(beta_flags, [True, False, False])


if __name__ == "__main__":
    unittest.main()
