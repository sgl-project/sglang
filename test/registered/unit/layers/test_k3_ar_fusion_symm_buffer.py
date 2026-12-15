"""Unit tests for Kimi-K3 SymmBuffer capacity guards and regular AR fallback."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

import sglang.srt.runtime_context as ctx
from sglang.srt.layers.communication import k3_ar_fusion, k3_sp_collective
from sglang.srt.layers.communication.k3_moe_front_partials import MoeFrontPartials
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _make_bound_symm_buffer(
    name: str, width: int, max_rows: int
) -> k3_ar_fusion.SymmBuffer:
    region = torch.empty((max_rows, width), dtype=torch.bfloat16)
    rec = k3_ar_fusion._Buffer(
        region=region,
        base=int(region.data_ptr()),
        mc_base=int(region.data_ptr()) + 0x100000000,
        max_rows=max_rows,
        width=width,
    )
    k3_ar_fusion._BUFS.append(rec)
    sb = k3_ar_fusion.SymmBuffer(
        name=name, width=width, group_name="tp", fallback=False
    )
    sb._mapped = True
    sb._buf = rec
    return sb


class TestK3ArFusionSymmBufferOverflow(CustomTestCase):
    def setUp(self):
        self._saved_bufs = list(k3_ar_fusion._BUFS)
        k3_ar_fusion._BUFS.clear()

    def tearDown(self):
        k3_ar_fusion._BUFS[:] = self._saved_bufs

    def test_symm_buffer_fits_rejects_zero_negative_and_overflow(self):
        sb = _make_bound_symm_buffer("moe_latent_shared", 64, max_rows=16)
        with patch.object(k3_ar_fusion, "_max_buffer_rows", return_value=16):
            self.assertFalse(sb.fits(-1))
            self.assertFalse(sb.fits(0))
            self.assertTrue(sb.fits(1))
            self.assertTrue(sb.fits(16))
            self.assertFalse(sb.fits(17))
            self.assertFalse(sb.fits(13848))

        # Even if _max_buffer_rows() reports a higher ceiling, honor _buf.max_rows.
        with patch.object(k3_ar_fusion, "_max_buffer_rows", return_value=32):
            self.assertTrue(sb.fits(16))
            self.assertFalse(sb.fits(17))

    def test_moe_front_partials_flat_falls_back_on_overflow_and_zero_rows(self):
        sb = _make_bound_symm_buffer("moe_latent_shared", 96, max_rows=16)
        fake_parallel = SimpleNamespace(tp_group=SimpleNamespace(world_size=8))
        with (
            patch.object(k3_ar_fusion, "_max_buffer_rows", return_value=16),
            patch.object(k3_ar_fusion, "enabled", return_value=True),
            patch.object(k3_ar_fusion, "request_buffer", return_value=sb),
            patch.object(k3_sp_collective, "request_partial", return_value=sb),
            patch(
                "sglang.srt.layers.communication.k3_moe_front_partials.get_parallel",
                return_value=fake_parallel,
            ),
            patch(
                "sglang.srt.layers.communication.k3_moe_front_partials.is_allocation_symmetric",
                return_value=False,
            ),
        ):
            partials = MoeFrontPartials(latent_size=32, hidden_size=64)

            # In-bounds batch uses the persistent SymmBuffer fast path.
            in_bounds = partials.flat(torch.empty((12, 64), dtype=torch.bfloat16))
            self.assertEqual(in_bounds.shape, (12 * 96,))
            self.assertIsNotNone(k3_ar_fusion.find_mc_ptr(in_bounds))

            # Overflow batch (e.g. DP-gathered prefill > chunked_prefill_size) falls back cleanly.
            overflow = partials.flat(torch.empty((27, 64), dtype=torch.bfloat16))
            self.assertEqual(overflow.shape, (27 * 96,))
            self.assertIsNone(k3_ar_fusion.find_mc_ptr(overflow))

            # Zero-row batch falls back without hitting SymmBuffer.rows assertion.
            empty = partials.flat(torch.empty((0, 64), dtype=torch.bfloat16))
            self.assertEqual(empty.shape, (0,))
            self.assertIsNone(k3_ar_fusion.find_mc_ptr(empty))

    def test_all_reduce_family_falls_back_inplace_for_non_symm_tensors(self):
        fake_state = k3_ar_fusion._State(
            lease=SimpleNamespace(
                request=SimpleNamespace(push_slot_bytes=64),
                rank=0,
                world_size=8,
            ),
            group_name="tp",
        )
        # Simulate TP all-reduce multiplying each element by 2 into a new tensor
        # to verify in-place copy-back semantics for callers ignoring return values.
        ar_calls = []

        def fake_all_reduce(t: torch.Tensor) -> torch.Tensor:
            ar_calls.append(tuple(t.shape))
            return t * 2

        fake_tp = SimpleNamespace(all_reduce=fake_all_reduce)

        with (
            patch.object(k3_ar_fusion, "_get_state", return_value=fake_state),
            patch(
                "sglang.srt.distributed.communication_op.get_tp_group",
                return_value=fake_tp,
            ),
        ):
            # 1) all_reduce with residual on large non-SymmBuffer tensor
            x = torch.full((32, 32), 1.5, dtype=torch.bfloat16)
            res = torch.full((32, 32), 0.5, dtype=torch.bfloat16)
            out = k3_ar_fusion.all_reduce(x, residual=res)
            self.assertIs(out, x)
            torch.testing.assert_close(x, torch.full_like(x, 3.5))

            # 2) all_reduce_low_sm on non-SymmBuffer tensor
            y = torch.full((32, 32), 2.0, dtype=torch.bfloat16)
            out_y = k3_ar_fusion.all_reduce_low_sm(y)
            self.assertIs(out_y, y)
            torch.testing.assert_close(y, torch.full_like(y, 4.0))

            # 3) all_reduce_norm_prefix on non-SymmBuffer [latent | shared] tensor
            torch.manual_seed(42)
            z_orig = torch.randn((48, 32), dtype=torch.bfloat16)
            z = z_orig.clone()
            w = torch.randn((32,), dtype=torch.bfloat16)
            eps = 1e-6
            out_z = k3_ar_fusion.all_reduce_norm_prefix(z, w, eps, num_tokens=16)
            self.assertIs(out_z, z)
            reduced_ref = z_orig * 2
            p_fp32 = reduced_ref[:16].to(torch.float32)
            norm_ref = (
                p_fp32
                * torch.rsqrt(p_fp32.pow(2).mean(dim=-1, keepdim=True) + eps)
                * w.to(torch.float32)
            ).to(torch.bfloat16)
            torch.testing.assert_close(z[:16], norm_ref)
            # Tail rows (shared_output) are reduced but NOT normed.
            torch.testing.assert_close(z[16:], reduced_ref[16:])
            self.assertEqual(len(ar_calls), 3)

    def test_sp_collective_overflow_returns_fallback_instead_of_asserting(self):
        o_buf = _make_bound_symm_buffer(
            k3_sp_collective._O_PROJ, k3_sp_collective._HIDDEN_SIZE, max_rows=16
        )
        ag_buf = _make_bound_symm_buffer(
            k3_sp_collective._ALL_GATHER, k3_sp_collective._HIDDEN_SIZE, max_rows=16
        )
        ar_ag_buf = _make_bound_symm_buffer(
            k3_sp_collective._ATTN_RES_AG, k3_sp_collective._HIDDEN_SIZE, max_rows=16
        )
        fake_state = k3_sp_collective._State(
            group=SimpleNamespace(world_size=4),
            lease=SimpleNamespace(request=SimpleNamespace(push_slot_bytes=64)),
        )
        fake_state.buffers = {
            k3_sp_collective._O_PROJ: o_buf,
            k3_sp_collective._ALL_GATHER: ag_buf,
            k3_sp_collective._ATTN_RES_AG: ar_ag_buf,
        }
        fake_direct = SimpleNamespace(strategy="direct", tuning=None)
        fake_fused_direct = SimpleNamespace(strategy="fused_direct", max_blocks=8)
        with (
            patch.object(k3_ar_fusion, "_max_buffer_rows", return_value=16),
            patch.object(k3_sp_collective, "_init_state", return_value=fake_state),
            patch(
                "sglang.kernels.ops.communication.sp_collective.get_dispatch",
                return_value=fake_direct,
            ),
            patch(
                "sglang.kernels.ops.communication.sp_collective.get_fusion_dispatch",
                return_value=fake_fused_direct,
            ),
            patch.object(
                ctx,
                "get_schedule",
                return_value=SimpleNamespace(chunked_prefill_size=16),
            ),
        ):
            self.assertFalse(
                k3_sp_collective.requires_symmetric_rs(24, torch.device("cpu"), 2)
            )
            # 8 * world_size(4) = 32 > max_rows(16) -> clean None fallback
            shard = torch.empty(
                (8, k3_sp_collective._HIDDEN_SIZE), dtype=torch.bfloat16
            )
            self.assertIsNone(k3_sp_collective.all_gather(shard))
            bank = torch.empty(
                (8, 2, k3_sp_collective._HIDDEN_SIZE), dtype=torch.bfloat16
            )
            w = torch.ones((k3_sp_collective._HIDDEN_SIZE,), dtype=torch.bfloat16)
            with patch.object(
                k3_sp_collective.envs.SGLANG_K3_SP_ATTN_RES, "get", return_value=True
            ):
                self.assertIsNone(
                    k3_sp_collective.attn_res_all_gather(shard, bank, w, w, 2, 1e-6)
                )

    def test_kimi_k3_o_proj_symm_buffer_guard_falls_back_on_overflow(self):
        """Verifies KimiK3DeltaAttention.forward skips SymmBuffer.rows when rows > max_rows."""
        from sglang.srt.models import kimi_k3 as k3

        sb = _make_bound_symm_buffer(k3_ar_fusion.ATTN_O_PROJ, 64, max_rows=16)
        config = SimpleNamespace(
            dtype=torch.bfloat16,
            linear_attn_config={
                "num_heads": 1,
                "head_dim": 64,
                "short_conv_kernel_size": 4,
            },
        )
        with (
            patch.object(k3, "get_parallel", return_value=SimpleNamespace(tp_size=1)),
            patch.object(k3, "linear_attn_parallel_group", return_value="attn_tp"),
            patch.object(k3, "linear_attn_tp_size", return_value=1),
            patch.object(k3, "linear_attn_tp_rank", return_value=0),
            patch.object(k3, "MergedColumnParallelRepeatedLinear"),
            patch.object(k3, "ColumnParallelBatchedLinear"),
            patch.object(k3, "MergedColumnParallelLinear"),
            patch.object(k3, "RowParallelLinear"),
            patch.object(k3, "FusedRMSNormGated"),
            patch.object(k3, "RadixLinearAttention"),
            patch.object(k3, "sharded_weight_loader"),
            patch.object(k3, "_o_proj_takes_output", return_value=True),
            patch.object(k3_ar_fusion, "request_buffer", return_value=sb),
        ):
            attn = k3.KimiK3DeltaAttention(0, 64, config, all_reduce_fusion=True)

        received_output_tensors = []

        def fake_o_proj(x, output_tensor=None):
            received_output_tensors.append(output_tensor)
            out = x if output_tensor is None else output_tensor.copy_(x)
            return out, None

        attn.o_proj = fake_o_proj
        with patch.object(k3_ar_fusion, "_max_buffer_rows", return_value=16):
            # In-bounds: uses SymmBuffer slice as output_tensor.
            attn.forward_pre_o_proj = lambda **kw: torch.ones(
                (8, 64), dtype=torch.bfloat16
            )
            out_in = attn.forward(None, None, None, None)
            self.assertEqual(out_in.shape, (8, 64))
            self.assertIsNotNone(received_output_tensors[-1])
            self.assertIsNotNone(k3_ar_fusion.find_mc_ptr(received_output_tensors[-1]))

            # Overflow (> 16 rows): skips SymmBuffer and calls o_proj without output_tensor.
            attn.forward_pre_o_proj = lambda **kw: torch.ones(
                (24, 64), dtype=torch.bfloat16
            )
            out_over = attn.forward(None, None, None, None)
            self.assertEqual(out_over.shape, (24, 64))
            self.assertIsNone(received_output_tensors[-1])


if __name__ == "__main__":
    unittest.main()
