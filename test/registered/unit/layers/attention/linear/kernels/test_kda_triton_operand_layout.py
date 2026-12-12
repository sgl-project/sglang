"""KDA and causal-conv Triton launches on contiguous storage under torch.compile.

The kernels take strides read at trace time. A compiled graph may copy a view
operand into a contiguous buffer, and the kernel then addresses that buffer with
the view's strides. Under capture the kernels launch on contiguous operands, or
on the storage the view's strides describe.
"""

import unittest
from unittest import mock

import torch

from sglang.kernels.ops.attention.fla import kda as kda_module
from sglang.kernels.ops.mamba import causal_conv1d_triton as conv_module
from sglang.kernels.ops.mamba.causal_conv1d_triton import (
    _launch_storage,
    _token_major_conv_operands,
    causal_conv1d_update,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class TestKDATritonOperandLayout(CustomTestCase):
    def setUp(self):
        torch._dynamo.reset()

    def test_kda_gate_launches_on_contiguous_beta_under_capture(self):
        beta = torch.randn(1, 5, 224)[..., :96]
        for compiling, beta_stride_t in ((False, 224), (True, 96)):
            with (
                self.subTest(compiling=compiling),
                mock.patch.object(
                    kda_module, "kda_gate_chunk_cumsum_vector_kernel"
                ) as kernel,
                mock.patch.object(
                    torch.compiler, "is_compiling", return_value=compiling
                ),
            ):
                kda_module.kda_gate_chunk_cumsum(
                    torch.randn(1, 5, 96, 4),
                    torch.randn(96),
                    chunk_size=64,
                    beta=beta,
                )
                launch = kernel.__getitem__.return_value.call_args.kwargs
                self.assertEqual(launch["beta_stride_t"], beta_stride_t)
                self.assertEqual(launch["beta"].stride(1), beta_stride_t)
                torch.testing.assert_close(launch["beta"], beta)

    def test_conv_operands_are_contiguous_token_major_buffers(self):
        """``empty_like`` of the channel-last input fell back to a
        ``Max(1, tokens)`` stride for a symbolic token count."""

        def prepare(mixed_qkv: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            x_tokens, out_tokens = _token_major_conv_operands(mixed_qkv.t())
            for buffer in (x_tokens, out_tokens):
                torch._check(buffer.stride(0) == 12)
                torch._check(buffer.stride(1) == 1)
            return x_tokens, out_tokens

        mixed_qkv = torch.arange(5 * 16, dtype=torch.float32).view(5, 16)[:, :12]
        torch._dynamo.decorators.mark_unbacked(mixed_qkv, 0, min=1, max=64)
        x_tokens, out_tokens = torch.compile(
            prepare, backend="eager", dynamic=True, fullgraph=True
        )(mixed_qkv)
        torch.testing.assert_close(x_tokens, mixed_qkv)
        self.assertEqual(x_tokens.stride(), (12, 1))
        self.assertEqual(out_tokens.shape, (5, 12))
        self.assertEqual(out_tokens.stride(), (12, 1))

    def test_conv_kernels_launch_on_the_conv_state_pool_storage(self):
        # (slots, state_len, dim), passed to the kernels as its transpose.
        pool = torch.arange(2 * 3 * 4, dtype=torch.float32).view(2, 3, 4)
        conv_state = pool.transpose(-1, -2)
        storage = torch.compile(_launch_storage, backend="eager", fullgraph=True)(
            conv_state
        )
        self.assertTrue(storage.is_contiguous())
        self.assertEqual(storage.transpose(-1, -2).stride(), conv_state.stride())
        # A kernel write through the storage must land in the pool, not a copy.
        self.assertEqual(storage.data_ptr(), pool.data_ptr())
        storage[1, 2, 3] = -1.0
        self.assertEqual(pool[1, 2, 3].item(), -1.0)

        self.assertIs(_launch_storage(pool), pool)
        sliced = torch.zeros(2, 3, 8)[..., :4]
        self.assertIs(_launch_storage(sliced), sliced)

    def test_launch_storage_reads_no_layout_that_depends_on_the_token_count(self):
        """Whether a decode input sliced from a wider projection is contiguous
        depends on the token count, which capture leaves unbacked."""
        projection = torch.randn(5, 12)
        torch._dynamo.decorators.mark_unbacked(projection, 0)
        launched = torch.compile(
            lambda p: _launch_storage(p[:, :8].unsqueeze(-1)),
            backend="eager",
            fullgraph=True,
        )(projection)
        self.assertEqual(launched.shape, (5, 8, 1))
        self.assertEqual(launched.stride(), (12, 1, 1))

    def _launch_update(self, compiling, x, conv_state, window=None):
        dim = x.shape[1]
        indices = torch.arange(x.shape[0], dtype=torch.int32)
        with (
            mock.patch.object(conv_module, "_causal_conv1d_update_kernel") as kernel,
            mock.patch.object(torch.compiler, "is_compiling", return_value=compiling),
        ):
            out = causal_conv1d_update(
                x,
                conv_state,
                torch.randn(dim, 4),
                torch.randn(dim),
                activation="silu",
                conv_state_indices=indices,
                intermediate_conv_window=window,
                intermediate_state_indices=None if window is None else indices,
            )
        args = kernel.__getitem__.return_value.call_args.args
        return out, {
            "x": args[0],
            "conv_state": args[3],
            "window": args[7],
            "out": args[12],
        }

    def test_verify_output_keeps_the_layout_its_callers_view(self):
        """GDN and Mamba verify pass the ``(batch, dim, draft)`` transpose of
        token-major input and view the output's transpose as ``(tokens, dim)``."""
        batch, draft, dim = 2, 4, 8
        mixed_qkv = torch.randn(batch * draft, dim)
        x = mixed_qkv.view(batch, draft, dim).transpose(1, 2)
        conv_state = torch.zeros(3, dim, 3 + draft - 1)
        for compiling in (False, True):
            with self.subTest(compiling=compiling):
                out, launched = self._launch_update(compiling, x, conv_state)
                self.assertEqual(out.stride(), x.stride())
                self.assertEqual(
                    out.transpose(1, 2).view(batch * draft, dim).shape,
                    (batch * draft, dim),
                )
                if not compiling:
                    self.assertIs(launched["x"], x)
                    self.assertIs(launched["out"], out)
                    continue
                for name, view in (("x", x), ("out", out)):
                    self.assertTrue(launched[name].is_contiguous())
                    self.assertEqual(launched[name].data_ptr(), view.data_ptr())
                    self.assertEqual(
                        launched[name].transpose(-1, -2).stride(), view.stride()
                    )

    def test_kda_verify_launches_on_the_conv_window_storage(self):
        batch, draft, dim = 2, 4, 8
        pool = torch.zeros(3, 3, dim)
        window_cache = torch.zeros(3, draft, 3, dim)
        x = torch.randn(batch, draft, dim).transpose(1, 2)
        _, launched = self._launch_update(
            True, x, pool.transpose(-1, -2), window_cache.transpose(-1, -2)
        )
        for name, storage in (("conv_state", pool), ("window", window_cache)):
            self.assertTrue(launched[name].is_contiguous())
            self.assertEqual(launched[name].data_ptr(), storage.data_ptr())
            self.assertEqual(launched[name].shape, storage.shape)

    def test_sliced_decode_input_is_copied_under_capture(self):
        """A decode input sliced from a wider projection has no contiguous
        storage of its own."""
        projection = torch.randn(2, 12)
        x = projection[:, :8]
        conv_state = torch.zeros(3, 8, 3)
        for compiling in (False, True):
            with self.subTest(compiling=compiling):
                out, launched = self._launch_update(compiling, x, conv_state)
                self.assertEqual(out.shape, (2, 8))
                if compiling:
                    self.assertTrue(launched["x"].is_contiguous())
                    torch.testing.assert_close(launched["x"].reshape(2, 8), x)
                else:
                    self.assertEqual(launched["x"].stride(), (12, 1, 1))

    def test_sliced_verify_input_keeps_the_layout_its_callers_view(self):
        """Mamba2 verify passes a column slice of a wider projection as the
        ``(batch, dim, draft)`` transpose and views the output's transpose as
        ``(tokens, dim)``."""
        batch, draft, dim = 2, 4, 8
        projection = torch.randn(batch * draft, dim + 6)
        channels = projection[:, 2 : 2 + dim]
        x = channels.view(batch, draft, dim).transpose(1, 2)
        conv_state = torch.zeros(3, dim, 3 + draft - 1)
        for compiling in (False, True):
            with self.subTest(compiling=compiling):
                out, launched = self._launch_update(compiling, x, conv_state)
                self.assertEqual(
                    out.transpose(1, 2).view(batch * draft, dim).shape,
                    (batch * draft, dim),
                )
                if compiling:
                    self.assertTrue(launched["x"].is_contiguous())
                    torch.testing.assert_close(
                        launched["x"].view(batch * draft, dim), channels
                    )


if __name__ == "__main__":
    unittest.main()
