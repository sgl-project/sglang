"""CPU dispatch and boundary-gating tests for the large-M fused Triton mHC path."""

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

import sglang.kernels.ops.layernorm.mhc as mhc
from sglang.srt.environ import envs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class _Glm5BoundaryStub:
    """Lightweight stand-in exercising Glm5NextDecoderLayer.hc_ffn_post_pre."""

    def __init__(self, hc_mult: int = 4, hidden_size: int = 4096):
        self.config = SimpleNamespace(
            mhc=True,
            hc_mult=hc_mult,
            rms_norm_eps=1e-6,
            hc_eps=1e-6,
            hc_sinkhorn_iters=20,
        )
        hc_mult3 = hc_mult * 2 + hc_mult * hc_mult
        self.hc_ffn_fn = torch.empty(hc_mult3, hc_mult * hidden_size, device="meta")
        self.hc_ffn_scale = torch.empty(3, device="meta")
        self.hc_ffn_base = torch.empty(hc_mult3, device="meta")


class TestMhcLargeMFusedDispatch(CustomTestCase):
    def test_disabled_by_default(self):
        with envs.SGLANG_OPT_MHC_LARGE_M_FUSED.override(False):
            self.assertFalse(
                mhc.can_use_large_m_fused_triton(1024, 4, 4096, torch.device("cuda", 0))
            )

    def test_accepts_supported_large_m_cuda_shapes(self):
        with (
            envs.SGLANG_OPT_MHC_LARGE_M_FUSED.override(True),
            mock.patch.object(mhc, "_is_hip", False),
            mock.patch.object(mhc, "is_npu", return_value=False),
            mock.patch.object(
                mhc, "is_batch_invariant_mode_enabled", return_value=False
            ),
        ):
            for num_tokens in (33, 64, 1024, 8192):
                for hidden_size in (512, 2560, 4096, 5120, 7168):
                    self.assertTrue(
                        mhc.can_use_large_m_fused_triton(
                            num_tokens, 4, hidden_size, torch.device("cuda", 0)
                        ),
                        (num_tokens, hidden_size),
                    )

    def test_rejects_unsupported_shapes_devices_and_modes(self):
        cuda = torch.device("cuda", 0)
        with (
            envs.SGLANG_OPT_MHC_LARGE_M_FUSED.override(True),
            mock.patch.object(mhc, "_is_hip", False),
            mock.patch.object(mhc, "is_npu", return_value=False),
            mock.patch.object(
                mhc, "is_batch_invariant_mode_enabled", return_value=False
            ),
        ):
            # Small batches belong to the TileLang scalar-FMA path.
            for num_tokens in (0, 1, 16, 32):
                self.assertFalse(
                    mhc.can_use_large_m_fused_triton(num_tokens, 4, 4096, cuda)
                )
            # Only hc_mult=4 is unrolled in the kernel.
            for hc_mult in (1, 2, 8):
                self.assertFalse(
                    mhc.can_use_large_m_fused_triton(64, hc_mult, 4096, cuda)
                )
            # Hidden size must divide SPLIT_H * BLOCK_H (16 * 32 = 512).
            for hidden_size in (0, 256, 4000, 4095):
                self.assertFalse(
                    mhc.can_use_large_m_fused_triton(64, 4, hidden_size, cuda)
                )
            # Non-CUDA devices must fall back.
            self.assertFalse(
                mhc.can_use_large_m_fused_triton(64, 4, 4096, torch.device("cpu"))
            )
            with mock.patch.object(mhc, "_is_hip", True):
                self.assertFalse(mhc.can_use_large_m_fused_triton(64, 4, 4096, cuda))
            with mock.patch.object(mhc, "is_npu", return_value=True):
                self.assertFalse(mhc.can_use_large_m_fused_triton(64, 4, 4096, cuda))
            with mock.patch.object(
                mhc, "is_batch_invariant_mode_enabled", return_value=True
            ):
                self.assertFalse(mhc.can_use_large_m_fused_triton(64, 4, 4096, cuda))

    def test_glm5_hc_ffn_post_pre_gating(self):
        from sglang.srt.models import glm5_next

        fn = glm5_next.Glm5NextDecoderLayer.hc_ffn_post_pre

        def run_case(num_tokens: int, hidden_size: int):
            layer = _Glm5BoundaryStub(hc_mult=4, hidden_size=hidden_size)
            hidden_states = torch.empty(
                num_tokens, hidden_size, dtype=torch.bfloat16, device="meta"
            )
            residual = torch.empty(
                num_tokens, 4 * hidden_size, dtype=torch.bfloat16, device="meta"
            )
            h_res = torch.empty(num_tokens, 16, dtype=torch.float32, device="meta")
            h_post = torch.empty(num_tokens, 4, dtype=torch.float32, device="meta")
            return fn(layer, hidden_states, residual, h_res, h_post, None, None)

        fake_boundary_result = (
            torch.empty(64, 4, 4096, dtype=torch.bfloat16, device="meta"),
            torch.empty(64, 4096, dtype=torch.bfloat16, device="meta"),
            torch.empty(64, 4, dtype=torch.float32, device="meta"),
            torch.empty(64, 4, 4, dtype=torch.float32, device="meta"),
            True,
        )
        with (
            mock.patch.object(
                glm5_next, "is_batch_invariant_mode_enabled", return_value=False
            ),
            mock.patch.object(
                glm5_next,
                "apply_mhc_post_pre_boundary",
                return_value=fake_boundary_result,
            ) as mock_apply,
        ):
            # Default flag off: tokens above 16 decline without invoking the boundary.
            with envs.SGLANG_OPT_MHC_LARGE_M_FUSED.override(False):
                self.assertIsNone(run_case(64, 4096))
                mock_apply.assert_not_called()

            # Flag on, simulating CUDA eligibility: M=24 (17..32) and non-512-aligned H
            # still decline, while M=64, H=4096 dispatches and reshapes outputs.
            with (
                envs.SGLANG_OPT_MHC_LARGE_M_FUSED.override(True),
                mock.patch.object(
                    glm5_next,
                    "can_use_large_m_fused_triton",
                    side_effect=lambda m, hc, h, _dev: (
                        m > 32 and hc == 4 and h % 512 == 0
                    ),
                ),
            ):
                self.assertIsNone(run_case(24, 4096))
                self.assertIsNone(run_case(64, 4000))
                mock_apply.assert_not_called()

                out = run_case(64, 4096)
                self.assertIsNotNone(out)
                layer_in, next_res, comb, post, norm_fused = out
                self.assertEqual(layer_in.shape, (64, 4096))
                self.assertEqual(next_res.shape, (64, 4 * 4096))
                self.assertEqual(comb.shape, (64, 16))
                self.assertEqual(post.shape, (64, 4))
                self.assertTrue(norm_fused)
                mock_apply.assert_called_once()

            # Batch-invariant mode always declines even when the flag is on.
            mock_apply.reset_mock()
            with (
                envs.SGLANG_OPT_MHC_LARGE_M_FUSED.override(True),
                mock.patch.object(
                    glm5_next, "is_batch_invariant_mode_enabled", return_value=True
                ),
            ):
                self.assertIsNone(run_case(64, 4096))
                mock_apply.assert_not_called()

    def test_mhc_fused_post_pre_dispatches_large_m_triton_kernel(self):
        """Verify mhc_fused_post_pre sizes partials to SPLIT_H and invokes the
        large-M Triton kernel with matching grid and tile constexprs."""
        from contextlib import nullcontext

        num_tokens, hc_mult, hidden_size = 65, 4, 5120
        hc_mult3 = hc_mult * 2 + hc_mult * hc_mult
        x = torch.zeros(num_tokens, hidden_size, dtype=torch.bfloat16)
        residual = torch.zeros(num_tokens, hc_mult, hidden_size, dtype=torch.bfloat16)
        post_prev = torch.zeros(num_tokens, hc_mult, 1, dtype=torch.float32)
        comb_prev = torch.zeros(num_tokens, hc_mult, hc_mult, dtype=torch.float32)
        fn = torch.zeros(hc_mult3, hc_mult * hidden_size, dtype=torch.float32)
        hc_scale = torch.ones(3, dtype=torch.float32)
        hc_base = torch.zeros(hc_mult3, dtype=torch.float32)

        launch_calls = []
        big_fuse_calls = []

        class _FakeTritonKernel:
            def __getitem__(self, grid):
                def _launch(*args, **kwargs):
                    launch_calls.append((grid, args, kwargs))

                return _launch

        def _fake_big_fuse(gemm_out_mul, gemm_out_sqrsum, *args):
            big_fuse_calls.append((gemm_out_mul.shape, gemm_out_sqrsum.shape, args[-3]))

        with (
            mock.patch.object(mhc, "can_use_large_m_fused_triton", return_value=True),
            mock.patch.object(mhc, "_mhc_post_pre_large_m_triton", _FakeTritonKernel()),
            mock.patch.object(
                mhc, "mhc_pre_big_fuse_tilelang", side_effect=_fake_big_fuse
            ),
            mock.patch.object(
                mhc, "use_symmetric_memory", lambda *a, **kw: nullcontext()
            ),
            mock.patch.object(mhc, "is_allocation_symmetric", lambda: False),
            mock.patch.object(
                mhc, "get_parallel", return_value=SimpleNamespace(tp_group=None)
            ),
        ):
            res_out, post_out, comb_out, layer_out = mhc.mhc_fused_post_pre(
                x,
                residual,
                post_prev,
                comb_prev,
                fn,
                hc_scale,
                hc_base,
                1e-6,
                1e-6,
                1e-6,
                2.0,
                20,
            )

        self.assertEqual(len(launch_calls), 1)
        grid, args, kwargs = launch_calls[0]
        self.assertEqual(grid, (3, 16))  # cdiv(65, 32) = 3, SPLIT_H = 16
        self.assertEqual(args[8], num_tokens)
        self.assertEqual(kwargs["H"], 5120)
        self.assertEqual(kwargs["SPLIT_H"], 16)
        self.assertEqual(kwargs["BLOCK_M"], 32)
        self.assertEqual(kwargs["BLOCK_H"], 32)
        self.assertEqual(kwargs["MIX_COLS"], 24)
        self.assertEqual(kwargs["MIX_PAD"], 32)
        self.assertEqual(
            big_fuse_calls,
            [((16, num_tokens, 24), (16, num_tokens), 16)],
        )
        self.assertEqual(res_out.shape, (num_tokens, hc_mult, hidden_size))
        self.assertEqual(post_out.shape, (num_tokens, hc_mult, 1))
        self.assertEqual(comb_out.shape, (num_tokens, hc_mult, hc_mult))
        self.assertEqual(layer_out.shape, (num_tokens, hidden_size))


if __name__ == "__main__":
    unittest.main()
