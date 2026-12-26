"""FlashInfer prefix-cache merge must stay numerically valid for unsupported head dims."""

import unittest
from unittest.mock import patch

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.layers.attention import flashinfer_backend as fb  # noqa: E402

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

_SUPPORTED_HEAD_DIMS = (64, 128, 256)
_UNSUPPORTED_HEAD_DIMS = (80, 96, 192)


def _merge_state_log2(v_a, s_a, v_b, s_b):
    """Reference merge for FlashInfer's base-2 LSE convention."""
    s_a = s_a.to(torch.float32)
    s_b = s_b.to(torch.float32)
    max_lse = torch.maximum(s_a, s_b)
    a_scale = torch.exp2(s_a - max_lse)
    b_scale = torch.exp2(s_b - max_lse)
    denom = a_scale + b_scale
    v_merged = v_a * (a_scale / denom).unsqueeze(-1) + v_b * (
        b_scale / denom
    ).unsqueeze(-1)
    s_merged = torch.log2(denom) + max_lse
    return v_merged, s_merged


def _merge_state_ln(v_a, s_a, v_b, s_b):
    """Reference merge for merge_state_triton's natural-log LSE convention."""
    s_a = s_a.to(torch.float32)
    s_b = s_b.to(torch.float32)
    max_lse = torch.maximum(s_a, s_b)
    a_scale = torch.exp(s_a - max_lse)
    b_scale = torch.exp(s_b - max_lse)
    denom = a_scale + b_scale
    v_merged = v_a * (a_scale / denom).unsqueeze(-1) + v_b * (
        b_scale / denom
    ).unsqueeze(-1)
    s_merged = torch.log(denom) + max_lse
    return v_merged, s_merged


def _flashinfer_merge_state(v_a, s_a, v_b, s_b):
    head_dim = v_a.shape[2]
    if head_dim not in fb._FLASHINFER_MERGE_STATE_HEAD_DIMS:
        raise RuntimeError(f"Unsupported head_dim: {head_dim}")
    max_heads = fb._merge_state_max_safe_num_heads(head_dim, v_a.element_size())
    if v_a.shape[1] > max_heads:
        raise RuntimeError("invalid configuration argument")
    return _merge_state_log2(v_a, s_a, v_b, s_b)


def _triton_merge_rejects_log2_lse(v_a, s_a, v_b, s_b):
    """Stand-in for merge_state_triton: natural-log LSE in, natural-log LSE out."""
    return _merge_state_ln(v_a, s_a, v_b, s_b)


def _triton_merge_must_not_run(*_args, **_kwargs):
    raise AssertionError(
        "FlashInfer merge_state should handle supported head dims within the thread-block limit"
    )


def _make_states(head_dim, num_heads=8, num_tokens=4, dtype=torch.bfloat16):
    generator = torch.Generator().manual_seed(head_dim * 1000 + num_heads)
    v_a = torch.randn(num_tokens, num_heads, head_dim, dtype=dtype, generator=generator)
    v_b = torch.randn(num_tokens, num_heads, head_dim, dtype=dtype, generator=generator)
    s_a = torch.randn(num_tokens, num_heads, dtype=torch.float32, generator=generator)
    s_b = torch.randn(num_tokens, num_heads, dtype=torch.float32, generator=generator)
    return v_a, s_a, v_b, s_b


class TestFlashInferSafeMergeState(CustomTestCase):
    def _assert_log2_merge(self, merged_v, merged_s, v_a, s_a, v_b, s_b):
        expected_v, expected_s = _merge_state_log2(v_a, s_a, v_b, s_b)
        torch.testing.assert_close(
            merged_v.float(), expected_v.float(), atol=2e-2, rtol=2e-2
        )
        torch.testing.assert_close(merged_s, expected_s, atol=1e-5, rtol=1e-5)

    def test_unsupported_head_dims_merge_with_flashinfer_log2_lse(self):
        for head_dim in _UNSUPPORTED_HEAD_DIMS:
            with self.subTest(head_dim=head_dim):
                states = _make_states(head_dim)
                with (
                    patch.object(
                        fb, "merge_state", side_effect=_flashinfer_merge_state
                    ),
                    patch.object(
                        fb,
                        "merge_state_triton",
                        side_effect=_triton_merge_rejects_log2_lse,
                    ),
                ):
                    merged_v, merged_s = fb._safe_merge_state(*states)
                self._assert_log2_merge(merged_v, merged_s, *states)

    def test_supported_head_dims_keep_flashinfer_merge_when_heads_fit(self):
        for head_dim in _SUPPORTED_HEAD_DIMS:
            with self.subTest(head_dim=head_dim):
                states = _make_states(head_dim, num_heads=8)
                max_heads = fb._merge_state_max_safe_num_heads(
                    head_dim, states[0].element_size()
                )
                self.assertLessEqual(8, max_heads)
                with (
                    patch.object(
                        fb, "merge_state", side_effect=_flashinfer_merge_state
                    ),
                    patch.object(
                        fb, "merge_state_triton", side_effect=_triton_merge_must_not_run
                    ),
                ):
                    merged_v, merged_s = fb._safe_merge_state(*states)
                self._assert_log2_merge(merged_v, merged_s, *states)

    def test_too_many_heads_falls_back_and_preserves_log2_lse(self):
        head_dim = 128
        probe = _make_states(head_dim, num_heads=8)
        max_heads = fb._merge_state_max_safe_num_heads(
            head_dim, probe[0].element_size()
        )
        states = _make_states(head_dim, num_heads=max_heads + 1)
        with (
            patch.object(fb, "merge_state", side_effect=_flashinfer_merge_state),
            patch.object(
                fb, "merge_state_triton", side_effect=_triton_merge_rejects_log2_lse
            ),
        ):
            merged_v, merged_s = fb._safe_merge_state(*states)
        self._assert_log2_merge(merged_v, merged_s, *states)


if __name__ == "__main__":
    unittest.main()
