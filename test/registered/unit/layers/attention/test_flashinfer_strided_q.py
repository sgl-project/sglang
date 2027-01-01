"""Unit tests for avoiding redundant q.contiguous() copies in FlashInfer."""

import unittest
from types import SimpleNamespace

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.layers.attention.flashinfer_backend import (  # noqa: E402
    _maybe_contiguous_q,
)

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def _wrapper(
    backend: str | None,
    resolved_backend: str | None = None,
    batch_invariant=None,
):
    ns = SimpleNamespace(_backend=backend, _batch_invariant=batch_invariant)
    if resolved_backend is not None:
        ns.resolved_backend = resolved_backend
    return ns


class TestFlashInferMaybeContiguousQ(CustomTestCase):
    def test_skips_copy_for_packed_qkv_slice_on_supported_backends(self):
        qkv = torch.randn(8, 14 * 64 + 4 * 64, dtype=torch.bfloat16)
        q_2d = qkv[:, : 14 * 64]
        self.assertFalse(q_2d.is_contiguous())
        self.assertEqual(q_2d.stride(-1), 1)

        for wrapper in (
            _wrapper("fa2"),
            _wrapper("fa3"),
            _wrapper("auto", resolved_backend="fa2"),
            _wrapper("auto", resolved_backend="fa3"),
        ):
            out = _maybe_contiguous_q(q_2d, wrapper)
            self.assertEqual(out.data_ptr(), q_2d.data_ptr())

        q_3d = q_2d.view(8, 14, 64)
        self.assertFalse(q_3d.is_contiguous())
        self.assertEqual(
            _maybe_contiguous_q(q_3d, _wrapper("fa2")).data_ptr(),
            q_3d.data_ptr(),
        )

    def test_forces_contiguous_on_unsupported_backends_or_strides(self):
        qkv = torch.randn(8, 14 * 64 + 4 * 64, dtype=torch.bfloat16)
        q_2d = qkv[:, : 14 * 64]

        for wrapper in (
            _wrapper("auto"),
            _wrapper("auto", resolved_backend="cudnn"),
            _wrapper("auto", resolved_backend="xqa"),
            _wrapper("auto", resolved_backend="batch_invariant"),
            _wrapper("cudnn"),
            _wrapper("trtllm-gen"),
            _wrapper("cute-dsl"),
            _wrapper("cute-dsl-rubin"),
            _wrapper("cutile"),
            _wrapper("cutlass"),
            _wrapper(None),
        ):
            out = _maybe_contiguous_q(q_2d, wrapper)
            self.assertTrue(out.is_contiguous())
            self.assertNotEqual(out.data_ptr(), q_2d.data_ptr())

        out = _maybe_contiguous_q(q_2d, _wrapper("fa2", batch_invariant=object()))
        self.assertTrue(out.is_contiguous())

        out = _maybe_contiguous_q(q_2d, _wrapper("fa2"), _wrapper("cudnn"))
        self.assertTrue(out.is_contiguous())

        q_last_strided = torch.randn(8, 14 * 64, 2, dtype=torch.bfloat16)[..., 0]
        self.assertNotEqual(q_last_strided.stride(-1), 1)
        self.assertTrue(
            _maybe_contiguous_q(q_last_strided, _wrapper("fa2")).is_contiguous()
        )

        q_head_strided = torch.randn(8, 64, 14, dtype=torch.bfloat16).transpose(1, 2)
        self.assertTrue(
            _maybe_contiguous_q(q_head_strided, _wrapper("fa2")).is_contiguous()
        )


if __name__ == "__main__":
    unittest.main()
