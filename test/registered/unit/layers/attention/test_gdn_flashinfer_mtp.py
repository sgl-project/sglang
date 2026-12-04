import sys
import unittest
from types import ModuleType
from unittest import mock

import torch

from sglang.srt.layers.attention.linear.kernels import gdn_flashinfer
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def _kernel(sm_major, fp32_mtp, bf16_mtp):
    # Construction creates a Triton fallback; these tests only exercise aligned
    # CPU tensors through the real FlashInfer adapter and workspace preparation.
    fallback_name = "sglang.srt.layers.attention.linear.kernels.gdn_triton"
    fallback = ModuleType(fallback_name)
    fallback.TritonGDNKernel = mock.Mock()
    with (
        mock.patch.dict(sys.modules, {fallback_name: fallback}),
        mock.patch.object(
            torch.cuda, "get_device_capability", return_value=(sm_major, 0)
        ),
        mock.patch.object(
            gdn_flashinfer,
            "_get_flashinfer_gdn_kernels",
            return_value=(True, mock.Mock(), fp32_mtp, mock.Mock(), bf16_mtp),
        ),
    ):
        return gdn_flashinfer.FlashInferGDNKernel()


def _verify(kernel, states, workspace, batch, *, stable_rows=False, destinations=None):
    steps, heads, dim = 2, 2, 4
    qkv = torch.ones((1, batch * steps, heads, dim), dtype=torch.bfloat16)
    gates = torch.zeros((batch * steps, heads), dtype=torch.bfloat16)
    indices = torch.ones(batch, dtype=torch.int32)
    indices[-1] = -1
    return kernel.target_verify(
        A_log=torch.zeros(heads, dtype=torch.bfloat16),
        dt_bias=torch.zeros(heads, dtype=torch.bfloat16),
        q=qkv,
        k=qkv,
        v=qkv,
        a=gates,
        b=gates,
        ssm_states=states,
        cache_indices=indices,
        query_start_loc=torch.arange(0, (batch + 1) * steps, steps, dtype=torch.int32),
        intermediate_states_buffer=workspace,
        intermediate_state_indices=destinations if stable_rows else indices,
        cache_steps=steps,
        retrieve_parent_token=None,
        stable_rows=stable_rows,
    )


class TestFlashInferMTPStateDtype(CustomTestCase):
    def test_verify_selects_kernel_from_each_calls_state_dtype(self):
        for sm_major in (9, 10):
            captured = {}

            def fp32_mtp(**kwargs):
                self.assertEqual(kwargs["initial_state"].dtype, torch.float32)
                captured.update(kwargs)
                captured["dtype"] = torch.float32
                kwargs["intermediate_states_buffer"][:3].fill_(11)
                return kwargs["v"] + 1, None

            def bf16_mtp(**kwargs):
                self.assertEqual(kwargs["initial_state_source"].dtype, torch.bfloat16)
                self.assertEqual(kwargs["intermediate_states_buffer"].shape[0], 3)
                self.assertEqual(kwargs["A_log"].dtype, torch.float32)
                self.assertTrue(kwargs["use_qk_l2norm_in_kernel"])
                captured.update(kwargs)
                captured["dtype"] = torch.bfloat16
                kwargs["intermediate_states_buffer"].fill_(12)
                return kwargs["v"] + 2

            kernel = _kernel(sm_major, fp32_mtp, bf16_mtp)
            # Reuse one instance so neither the architecture nor the first call
            # can permanently select the wrong state-dtype kernel.
            for dtype in (torch.bfloat16, torch.float32, torch.bfloat16):
                with self.subTest(sm_major=sm_major, dtype=dtype):
                    captured.clear()
                    states = torch.zeros((6, 2, 4, 4), dtype=dtype)
                    workspace = torch.full((5, 2, 2, 4, 4), 19, dtype=dtype)
                    result = _verify(kernel, states, workspace, batch=3)
                    expected = 3 if dtype == torch.bfloat16 else 2
                    torch.testing.assert_close(
                        result, torch.full_like(result, expected)
                    )
                    self.assertEqual(result.shape, (1, 6, 2, 4))
                    self.assertEqual(captured["dtype"], dtype)
                    state_key = (
                        "initial_state_source"
                        if dtype == torch.bfloat16
                        else "initial_state"
                    )
                    self.assertIs(captured[state_key], states)
                    self.assertTrue(captured["disable_state_update"])
                    torch.testing.assert_close(
                        captured["initial_state_indices"],
                        torch.tensor([1, 1, -1], dtype=torch.int32),
                    )
                    value = 12 if dtype == torch.bfloat16 else 11
                    torch.testing.assert_close(
                        workspace[:3], torch.full_like(workspace[:3], value)
                    )
                    torch.testing.assert_close(
                        workspace[3:], torch.full_like(workspace[3:], 19)
                    )

    def test_sm90_bf16_padded_capture_copies_back_only_owned_rows(self):
        pointers = []

        def bf16_mtp(**kwargs):
            scratch = kwargs["intermediate_states_buffer"]
            self.assertEqual(scratch.shape, (8, 2, 2, 4, 4))
            pointers.append(scratch.data_ptr())
            scratch.copy_(torch.arange(1, 9).view(8, 1, 1, 1, 1))
            return kwargs["v"]

        kernel = _kernel(
            9, mock.Mock(side_effect=AssertionError("FP32 kernel selected")), bf16_mtp
        )
        states = torch.zeros((4, 2, 4, 4), dtype=torch.bfloat16)
        workspace = torch.zeros((3, 2, 2, 4, 4), dtype=torch.bfloat16)
        for _ in range(2):
            result = _verify(kernel, states, workspace, batch=8)
            self.assertEqual(result.shape, (1, 16, 2, 4))
            for row in range(3):
                torch.testing.assert_close(
                    workspace[row], torch.full_like(workspace[row], row + 1)
                )
        self.assertEqual(pointers[0], pointers[1])

    def test_sm90_bf16_verify_preserves_stable_destination_rows(self):
        def bf16_mtp(**kwargs):
            scratch = kwargs["intermediate_states_buffer"]
            self.assertEqual(scratch.shape[0], 3)
            scratch.copy_(torch.arange(1, 4).view(3, 1, 1, 1, 1))
            return kwargs["v"]

        kernel = _kernel(
            9, mock.Mock(side_effect=AssertionError("FP32 kernel selected")), bf16_mtp
        )
        states = torch.zeros((6, 2, 4, 4), dtype=torch.bfloat16)
        workspace = torch.full((7, 2, 2, 4, 4), 19, dtype=torch.bfloat16)
        destinations = torch.tensor([4, 2, 5], dtype=torch.int32)
        _verify(
            kernel,
            states,
            workspace,
            batch=3,
            stable_rows=True,
            destinations=destinations,
        )
        for row, expected in enumerate((19, 19, 2, 19, 1, 3, 19)):
            torch.testing.assert_close(
                workspace[row], torch.full_like(workspace[row], expected)
            )


if __name__ == "__main__":
    unittest.main()
