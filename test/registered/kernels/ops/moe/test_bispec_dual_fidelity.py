# SPDX-License-Identifier: Apache-2.0
"""BiSpec dual-fidelity MoE, survival router, and draft-tree walk GPU kernel contracts."""

import gc
import json
import math
import os
import tempfile
import unittest
import weakref
from types import SimpleNamespace

import torch
import torch.nn.functional as F

from sglang.kernels.ops.moe.bispec_dual_fidelity import (
    _build_narrow_tma_descriptors,
    _reduce_expert_partials,
    bispec_full_moe_forward,
    bispec_narrow_moe_forward,
    pack_bf16_to_8p4_coo,
    reconstruct_bf16_from_8p4_coo,
    resolve_full_gemm_use_kmask,
    safe_fp8_e4m3_to_bf16,
    supports_native_fp8_dot,
    warmup_bispec_moe_kernels,
)
from sglang.kernels.ops.moe.bispec_survival_router import bispec_survival_route
from sglang.kernels.ops.speculative.bispec_tree_walk import (
    bispec_filter_tree_walk,
    bispec_top2_logits_summary,
)
from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
from sglang.srt.model_executor.model_runner_components.weight_exporter import (
    WeightExporter,
)
from sglang.srt.model_executor.weight_checker import WeightChecker
from sglang.srt.runtime_context import SpawnRanks, publish, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative.bispec_moe_runtime import (
    _DERIVED_WEIGHT_CACHE_ERROR_MSG,
    _WEIGHT_CHECKER_ERROR_MSG,
    _WEIGHT_EXPORT_ERROR_MSG,
    maybe_pack_bispec_moe_layer,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=18, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_cuda_ci(est_time=25, stage="base-b-kernel-unit", runner_config="1-gpu-large")


def _reference_swiglu_moe(
    x: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    routed_scaling_factor: float | None = None,
) -> torch.Tensor:
    num_tokens, hidden_dim = x.shape
    inter_dim = w2.shape[2]
    out = torch.zeros((num_tokens, hidden_dim), dtype=torch.float32, device=x.device)
    scale = 1.0 if routed_scaling_factor is None else float(routed_scaling_factor)
    for tok_i in range(num_tokens):
        x_row = x[tok_i].float()
        for slot_j in range(topk_ids.shape[1]):
            exp_id = int(topk_ids[tok_i, slot_j].item())
            if exp_id < 0:
                continue
            weight = float(topk_weights[tok_i, slot_j].item()) * scale
            proj13 = torch.mv(w13[exp_id].float(), x_row)
            gate = proj13[:inter_dim]
            up = proj13[inter_dim:]
            act = (F.silu(gate) * up).to(torch.bfloat16).float()
            out[tok_i] += weight * torch.mv(w2[exp_id].float(), act)
    return out.to(torch.bfloat16)


@unittest.skipUnless(torch.cuda.is_available(), "BiSpec Triton kernels require CUDA")
class TestBiSpecDualFidelityKernels(CustomTestCase):
    def test_full_moe_forward_mode1_mode2_large_k_and_cuda_graph_replay(self):
        torch.manual_seed(101)
        num_experts, hidden_dim, inter_dim, top_k = 8, 128, 64, 2
        w13 = (
            torch.randn(
                (num_experts, 2 * inter_dim, hidden_dim),
                device="cuda",
                dtype=torch.float32,
            )
            * 0.05
        ).to(torch.bfloat16)
        w2 = (
            torch.randn(
                (num_experts, hidden_dim, inter_dim),
                device="cuda",
                dtype=torch.float32,
            )
            * 0.05
        ).to(torch.bfloat16)

        # Inject sparse outliers without subfloor columns so mode-2 K-bitmask is active.
        w13[0, 5, 19] = torch.tensor(7.5, dtype=torch.bfloat16, device="cuda")
        w13[3, 77, 102] = torch.tensor(-6.25, dtype=torch.bfloat16, device="cuda")
        w2[2, 13, 41] = torch.tensor(5.75, dtype=torch.bfloat16, device="cuda")

        w13_coo = pack_bf16_to_8p4_coo(w13)
        w2_coo = pack_bf16_to_8p4_coo(w2)
        sm_major = torch.cuda.get_device_capability()[0]
        if torch.version.hip is None and sm_major in (9, 10):
            self.assertIsNotNone(w13_coo.tma_pa)
            self.assertIsNotNone(w2_coo.tma_pa)
        self.assertEqual(w13_coo.subfloor_u15, 0)
        self.assertEqual(w2_coo.subfloor_u15, 0)
        self.assertTrue(resolve_full_gemm_use_kmask(w13_coo, 2))
        self.assertTrue(resolve_full_gemm_use_kmask(w2_coo, 2))
        self.assertFalse(resolve_full_gemm_use_kmask(w13_coo, 1))
        self.assertFalse(resolve_full_gemm_use_kmask(w2_coo, 1))

        self.assertTrue(
            torch.equal(
                reconstruct_bf16_from_8p4_coo(w13_coo).view(torch.int16),
                w13.view(torch.int16),
            )
        )
        self.assertTrue(
            torch.equal(
                reconstruct_bf16_from_8p4_coo(w2_coo).view(torch.int16),
                w2.view(torch.int16),
            )
        )

        for num_tokens in (1, 7, 33):
            x = torch.randn(
                (num_tokens, hidden_dim), device="cuda", dtype=torch.bfloat16
            )
            logits = torch.randn((num_tokens, num_experts), device="cuda")
            scores, ids = torch.topk(torch.softmax(logits, dim=-1), k=top_k, dim=-1)
            topk_weights = (scores / scores.sum(dim=-1, keepdim=True)).to(torch.float32)
            topk_ids = ids.to(torch.int32)

            ref = _reference_swiglu_moe(
                x, w13, w2, topk_weights, topk_ids, routed_scaling_factor=1.25
            )
            for coo_mode in (1, 2):
                actual = bispec_full_moe_forward(
                    x,
                    w13_coo,
                    w2_coo,
                    topk_weights,
                    topk_ids,
                    coo_mode=coo_mode,
                    routed_scaling_factor=1.25,
                )
                torch.testing.assert_close(actual, ref, atol=1e-2, rtol=1e-2)

        # 64-bit K-tile bitmask bit >= 32: deterministic [1, 128, 1536] with half_block=32
        # -> 48 K-tiles; gate row 0 & up row 64 have 1.0 at k=0 and 2^-32 at k=1400 (pk=43),
        # forcing bit 43 of tile_kmask and a true COO exception that yields silu(1.0) at x[1400]=2^32.
        w13_hi = torch.zeros((1, 128, 1536), device="cuda", dtype=torch.bfloat16)
        for r_hi in (0, 64):
            w13_hi[0, r_hi, 0] = 1.0
            w13_hi[0, r_hi, 1400] = torch.tensor(
                2.0**-32, dtype=torch.bfloat16, device="cuda"
            )
        w2_hi = torch.zeros((1, 1536, 64), device="cuda", dtype=torch.bfloat16)
        w2_hi[0, :64, :] = torch.eye(64, device="cuda", dtype=torch.bfloat16)
        w13_hi_coo = pack_bf16_to_8p4_coo(w13_hi, half_block=32)
        w2_hi_coo = pack_bf16_to_8p4_coo(w2_hi, half_block=32)
        self.assertEqual(w13_hi_coo.subfloor_u15, 0)
        self.assertEqual(w13_hi_coo.stats["exception_count"], 2)
        self.assertIsNotNone(w13_hi_coo.tile_kmask)
        assert w13_hi_coo.tile_kmask is not None
        self.assertEqual((int(w13_hi_coo.tile_kmask[0, 0].item()) >> 43) & 1, 1)
        x_hi = torch.zeros((1, 1536), device="cuda", dtype=torch.bfloat16)
        x_hi[0, 1400] = torch.tensor(2.0**32, dtype=torch.bfloat16, device="cuda")
        tw_hi = torch.ones((1, 1), device="cuda", dtype=torch.float32)
        id_hi = torch.zeros((1, 1), device="cuda", dtype=torch.int32)
        saved_tma_hi = (w13_hi_coo.tma_pa, w13_hi_coo.tma_pb)
        for force_ptr_hi in (False, True):
            if force_ptr_hi:
                w13_hi_coo.tma_pa = None
                w13_hi_coo.tma_pb = None
            else:
                w13_hi_coo.tma_pa, w13_hi_coo.tma_pb = saved_tma_hi
            out_hi = bispec_full_moe_forward(
                x_hi, w13_hi_coo, w2_hi_coo, tw_hi, id_hi, coo_mode=2
            )
            self.assertAlmostEqual(
                float(out_hi[0, 0].item()),
                float(F.silu(torch.tensor(1.0)).item()),
                places=2,
            )
        w13_hi_coo.tma_pa, w13_hi_coo.tma_pb = saved_tma_hi

        # Large-K (> 64 K-tiles: K=2112 with half_block=32 -> 66 K-tiles) unmasked pre-dot path.
        w13_lk = (
            torch.randn((2, 128, 2112), device="cuda", dtype=torch.float32) * 0.03
        ).to(torch.bfloat16)
        w2_lk = (
            torch.randn((2, 2112, 64), device="cuda", dtype=torch.float32) * 0.03
        ).to(torch.bfloat16)
        w13_lk[0, 3, 2099] = torch.tensor(9.5, dtype=torch.bfloat16, device="cuda")
        w13_lk_coo = pack_bf16_to_8p4_coo(w13_lk, half_block=32)
        w2_lk_coo = pack_bf16_to_8p4_coo(w2_lk, half_block=32)
        self.assertIsNone(w13_lk_coo.tile_kmask)
        x_lk = torch.randn((3, 2112), device="cuda", dtype=torch.bfloat16)
        tw_lk = torch.tensor([[0.7, 0.3], [0.5, 0.5], [1.0, 0.0]], device="cuda")
        id_lk = torch.tensor(
            [[0, 1], [1, 0], [0, -1]], device="cuda", dtype=torch.int32
        )
        out_lk = bispec_full_moe_forward(
            x_lk, w13_lk_coo, w2_lk_coo, tw_lk, id_lk, coo_mode=2
        )
        ref_lk = _reference_swiglu_moe(x_lk, w13_lk, w2_lk, tw_lk, id_lk)
        torch.testing.assert_close(out_lk, ref_lk, atol=2e-2, rtol=2e-2)

        # Full-view CUDA graph capture & replay checking ALL rows (active, partial -1, all -1)
        # and dynamically mutating which expert slots are -1 across replays.
        x_g = torch.randn((4, hidden_dim), device="cuda", dtype=torch.bfloat16)
        tw_g = torch.tensor(
            [[0.6, 0.4], [0.5, 0.5], [1.0, 0.0], [0.0, 0.0]],
            device="cuda",
            dtype=torch.float32,
        )
        ids_g = torch.tensor(
            [[0, 1], [2, 3], [4, -1], [-1, -1]],
            device="cuda",
            dtype=torch.int32,
        )
        for _ in range(2):
            bispec_full_moe_forward(x_g, w13_coo, w2_coo, tw_g, ids_g, coo_mode=2)
        torch.cuda.synchronize()
        full_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(full_graph):
            full_graph_out = bispec_full_moe_forward(
                x_g, w13_coo, w2_coo, tw_g, ids_g, coo_mode=2
            )
        x_g.copy_(torch.randn_like(x_g))
        full_graph.replay()
        ref_g = _reference_swiglu_moe(x_g, w13, w2, tw_g, ids_g)
        torch.testing.assert_close(full_graph_out, ref_g, atol=1e-2, rtol=1e-2)
        torch.testing.assert_close(
            full_graph_out[3],
            torch.zeros((hidden_dim,), device="cuda", dtype=torch.bfloat16),
            atol=0.0,
            rtol=0.0,
        )
        # Second replay with shifted remote (-1) expert slots across rows/columns.
        tw_g.copy_(
            torch.tensor(
                [[1.0, 0.0], [0.0, 1.0], [0.0, 0.0], [0.3, 0.7]],
                device="cuda",
                dtype=torch.float32,
            )
        )
        ids_g.copy_(
            torch.tensor(
                [[5, -1], [-1, 2], [-1, -1], [1, 0]],
                device="cuda",
                dtype=torch.int32,
            )
        )
        full_graph.replay()
        ref_g2 = _reference_swiglu_moe(x_g, w13, w2, tw_g, ids_g)
        torch.testing.assert_close(full_graph_out, ref_g2, atol=1e-2, rtol=1e-2)
        torch.testing.assert_close(
            full_graph_out[2],
            torch.zeros((hidden_dim,), device="cuda", dtype=torch.bfloat16),
            atol=0.0,
            rtol=0.0,
        )

    def test_subfloor_cancellation_and_extreme_exponent_counterexamples(self):
        # Counterexample 1: Pure subfloor column W13[0, :, 0] = +-2^-32, x[0] = 2^32, W2 = I.
        w13_a = torch.zeros((1, 128, 64), device="cuda", dtype=torch.bfloat16)
        w13_a[0, :, 0] = torch.tensor(2.0**-32, dtype=torch.bfloat16, device="cuda")
        w13_a[0, 1::2, 0] = torch.tensor(
            -(2.0**-32), dtype=torch.bfloat16, device="cuda"
        )
        w2_id = torch.eye(64, device="cuda", dtype=torch.bfloat16).unsqueeze(0)
        x_a = torch.zeros((1, 64), device="cuda", dtype=torch.bfloat16)
        x_a[0, 0] = torch.tensor(2.0**32, dtype=torch.bfloat16, device="cuda")
        tw = torch.ones((1, 1), device="cuda", dtype=torch.float32)
        ids = torch.zeros((1, 1), device="cuda", dtype=torch.int32)

        w13_a_coo = pack_bf16_to_8p4_coo(w13_a)
        w2_id_coo = pack_bf16_to_8p4_coo(w2_id)
        self.assertGreater(w13_a_coo.subfloor_u15, 0)
        out_a = bispec_full_moe_forward(x_a, w13_a_coo, w2_id_coo, tw, ids)
        ref_a = _reference_swiglu_moe(x_a, w13_a, w2_id, tw, ids)
        torch.testing.assert_close(out_a, ref_a, atol=1e-3, rtol=1e-3)
        self.assertAlmostEqual(
            float(out_a[0, 0].item()), float(F.silu(torch.tensor(1.0)).item()), places=2
        )

        # Counterexample 2: Mixed subfloor column with 2^-60 entries at gate/up rows 0 & 64, x[0] = 2^60.
        w13_b = torch.zeros((1, 128, 64), device="cuda", dtype=torch.bfloat16)
        w13_b[0, :, 0] = torch.tensor(2.0**-32, dtype=torch.bfloat16, device="cuda")
        w13_b[0, 0, 0] = torch.tensor(2.0**-60, dtype=torch.bfloat16, device="cuda")
        w13_b[0, 64, 0] = torch.tensor(2.0**-60, dtype=torch.bfloat16, device="cuda")
        x_b = torch.zeros((1, 64), device="cuda", dtype=torch.bfloat16)
        x_b[0, 0] = torch.tensor(2.0**60, dtype=torch.bfloat16, device="cuda")
        w13_b_coo = pack_bf16_to_8p4_coo(w13_b)
        self.assertGreater(w13_b_coo.subfloor_u15, 0)
        out_b = bispec_full_moe_forward(x_b, w13_b_coo, w2_id_coo, tw, ids)
        ref_b = _reference_swiglu_moe(x_b, w13_b, w2_id, tw, ids)
        torch.testing.assert_close(out_b[:, :1], ref_b[:, :1], atol=1e-3, rtol=1e-3)
        self.assertGreater(float(out_b[0, 0].item()), 0.70)

        # Counterexample 3: Subfloor column with 1.0 outlier + zero exceptions + col 1 = 1.0, x=[2^60, 1].
        w13_c = torch.zeros((1, 128, 64), device="cuda", dtype=torch.bfloat16)
        w13_c[0, :, 0] = torch.tensor(2.0**-32, dtype=torch.bfloat16, device="cuda")
        w13_c[0, 2, 0] = torch.tensor(1.0, dtype=torch.bfloat16, device="cuda")
        w13_c[0, 0, 0] = 0.0
        w13_c[0, 64, 0] = 0.0
        w13_c[0, 0, 1] = 1.0
        w13_c[0, 64, 1] = 1.0
        x_c = torch.zeros((1, 64), device="cuda", dtype=torch.bfloat16)
        x_c[0, 0] = torch.tensor(2.0**60, dtype=torch.bfloat16, device="cuda")
        x_c[0, 1] = 1.0
        w13_c_coo = pack_bf16_to_8p4_coo(w13_c)
        self.assertGreater(w13_c_coo.subfloor_u15, 0)
        out_c = bispec_full_moe_forward(x_c, w13_c_coo, w2_id_coo, tw, ids)
        ref_c = _reference_swiglu_moe(x_c, w13_c, w2_id, tw, ids)
        torch.testing.assert_close(out_c[:, :1], ref_c[:, :1], atol=1e-3, rtol=1e-3)
        self.assertGreater(float(out_c[0, 0].item()), 0.70)

        # Counterexample 4: Pre-dot exponent scaling avoids dot(A, W/s)*s FP32 overflow
        # on the tested gate row (x=2^126, w_gate=2^-115 -> s=2^-118, W/s=8.0, 2^126*8=+Inf
        # if scaled post-dot; compensating w_up=2^-126, w2[0,0]=2^-11 -> finite output 1.0),
        # while row 1 has 2^120 to verify plane_a never emits FP8 NaN (0x7F).
        w13_d = torch.zeros((1, 128, 64), device="cuda", dtype=torch.bfloat16)
        w13_d[0, 0, 0] = torch.tensor(2.0**-115, dtype=torch.bfloat16, device="cuda")
        w13_d[0, 64, 0] = torch.tensor(2.0**-126, dtype=torch.bfloat16, device="cuda")
        w13_d[0, 1, 1] = torch.tensor(2.0**120, dtype=torch.bfloat16, device="cuda")
        w2_d = torch.zeros((1, 64, 64), device="cuda", dtype=torch.bfloat16)
        w2_d[0, 0, 0] = torch.tensor(2.0**-11, dtype=torch.bfloat16, device="cuda")
        x_d = torch.zeros((1, 64), device="cuda", dtype=torch.bfloat16)
        x_d[0, 0] = torch.tensor(2.0**126, dtype=torch.bfloat16, device="cuda")
        x_d[0, 1] = 1.0
        w13_d_coo = pack_bf16_to_8p4_coo(w13_d)
        w2_d_coo = pack_bf16_to_8p4_coo(w2_d)
        self.assertFalse(
            bool(((w13_d_coo.plane_a.view(torch.uint8) & 0x7F) == 0x7F).any().item())
        )
        out_d = bispec_full_moe_forward(x_d, w13_d_coo, w2_d_coo, tw, ids)
        self.assertTrue(bool(torch.isfinite(out_d[0, 0]).item()))
        self.assertAlmostEqual(float(out_d[0, 0].item()), 1.0, places=2)

        # Counterexample 5: Pre-dot K-tile restoration preserves (+2^28 - 2^28) + 1 = 1
        # across all 3 sparse COO exception placements (before, between, and after cancelling
        # dense terms) on both Hopper 3D TMA and pointer fast-band kernels in coo_mode 1 and 2.
        w2_e = torch.zeros((1, 512, 64), device="cuda", dtype=torch.bfloat16)
        w2_e[0, :64, :] = torch.eye(64, device="cuda", dtype=torch.bfloat16)
        w2_e_coo = pack_bf16_to_8p4_coo(w2_e)
        expected_silu1 = float(F.silu(torch.tensor(1.0)).item())
        sm_major = torch.cuda.get_device_capability()[0]
        for exc_role, k0_wx, k128_wx, k256_wx in (
            # Exception BEFORE (k=0 supplies +2^28 via sparse COO 2^-32 * 2^60):
            # fails any post-loop COO addition ((-2^28 + 1) + 2^28 -> 0).
            ("before", (2.0**-32, 2.0**60), (-1.0, 2.0**28), (1.0, 1.0)),
            # Exception BETWEEN (k=128 supplies -2^28 via sparse COO -2^-32 * 2^60):
            # fails any post-loop COO addition ((+2^28 + 1) - 2^28 -> 0).
            ("between", (1.0, 2.0**28), (-(2.0**-32), 2.0**60), (1.0, 1.0)),
            # Exception AFTER (k=256 supplies +1 via sparse COO 2^-32 * 2^32):
            # fails any pre-loop row-COO accumulator init ((1 + 2^28) - 2^28 -> 0).
            ("after", (1.0, 2.0**28), (-1.0, 2.0**28), (2.0**-32, 2.0**32)),
        ):
            w13_e = torch.zeros((1, 128, 512), device="cuda", dtype=torch.bfloat16)
            x_e = torch.zeros((1, 512), device="cuda", dtype=torch.bfloat16)
            for k_idx, (w_val, x_val) in (
                (0, k0_wx),
                (128, k128_wx),
                (256, k256_wx),
            ):
                for row_idx in (0, 64):
                    w13_e[0, row_idx, k_idx] = torch.tensor(
                        w_val, dtype=torch.bfloat16, device="cuda"
                    )
                x_e[0, k_idx] = torch.tensor(x_val, dtype=torch.bfloat16, device="cuda")
            w13_e_coo = pack_bf16_to_8p4_coo(w13_e)
            self.assertEqual(w13_e_coo.subfloor_u15, 0, msg=exc_role)
            self.assertEqual(w13_e_coo.stats["exception_count"], 2, msg=exc_role)
            if torch.version.hip is None and sm_major in (9, 10):
                self.assertIsNotNone(w13_e_coo.tma_pa)
            saved_tma = (w13_e_coo.tma_pa, w13_e_coo.tma_pb)
            for force_ptr in (False, True):
                if force_ptr:
                    w13_e_coo.tma_pa = None
                    w13_e_coo.tma_pb = None
                else:
                    w13_e_coo.tma_pa, w13_e_coo.tma_pb = saved_tma
                for coo_mode in (1, 2):
                    out_e = bispec_full_moe_forward(
                        x_e, w13_e_coo, w2_e_coo, tw, ids, coo_mode=coo_mode
                    )
                    self.assertAlmostEqual(
                        float(out_e[0, 0].item()), expected_silu1, places=2
                    )
            w13_e_coo.tma_pa, w13_e_coo.tma_pb = saved_tma

        # Counterexample 6: Unit weights (row scale 2^-8) with extreme activations
        # [2^121, 2^-121] must restore BF16 exponents before tl.dot on TMA & pointer fast paths
        # instead of overflowing 2^121 * 256 = 2^129 in FP32.
        w13_f = torch.zeros((1, 128, 128), device="cuda", dtype=torch.bfloat16)
        w13_f[0, 0, 0] = 1.0
        w13_f[0, 64, 1] = 1.0
        w2_f = torch.zeros((1, 128, 64), device="cuda", dtype=torch.bfloat16)
        w2_f[0, :64, :] = torch.eye(64, device="cuda", dtype=torch.bfloat16)
        x_f = torch.zeros((1, 128), device="cuda", dtype=torch.bfloat16)
        x_f[0, 0] = torch.tensor(2.0**121, dtype=torch.bfloat16, device="cuda")
        x_f[0, 1] = torch.tensor(2.0**-121, dtype=torch.bfloat16, device="cuda")
        w13_f_coo = pack_bf16_to_8p4_coo(w13_f)
        w2_f_coo = pack_bf16_to_8p4_coo(w2_f)
        saved_tma_f = (w13_f_coo.tma_pa, w13_f_coo.tma_pb)
        for force_ptr in (False, True):
            if force_ptr:
                w13_f_coo.tma_pa = None
                w13_f_coo.tma_pb = None
            else:
                w13_f_coo.tma_pa, w13_f_coo.tma_pb = saved_tma_f
            out_f = bispec_full_moe_forward(x_f, w13_f_coo, w2_f_coo, tw, ids)
            self.assertTrue(bool(torch.isfinite(out_f[0, 0]).item()))
            self.assertAlmostEqual(float(out_f[0, 0].item()), 1.0, places=2)
        w13_f_coo.tma_pa, w13_f_coo.tma_pb = saved_tma_f

        # Counterexample 7: Large-K (K=8192, HB=64, SUB_K=32, zero COO exceptions)
        # must traverse logical K tiles monotonically (0, 32, 64) rather than (0, 64, 32).
        w13_g = torch.zeros((1, 128, 8192), device="cuda", dtype=torch.bfloat16)
        for row_idx in (0, 64):
            w13_g[0, row_idx, 0] = 1.0
            w13_g[0, row_idx, 32] = -1.0
            w13_g[0, row_idx, 64] = 1.0
        w2_g = torch.zeros((1, 8192, 64), device="cuda", dtype=torch.bfloat16)
        w2_g[0, :64, :] = torch.eye(64, device="cuda", dtype=torch.bfloat16)
        x_g_ord = torch.zeros((1, 8192), device="cuda", dtype=torch.bfloat16)
        x_g_ord[0, 0] = torch.tensor(2.0**28, dtype=torch.bfloat16, device="cuda")
        x_g_ord[0, 32] = torch.tensor(2.0**28, dtype=torch.bfloat16, device="cuda")
        x_g_ord[0, 64] = 1.0
        w13_g_coo = pack_bf16_to_8p4_coo(w13_g)
        w2_g_coo = pack_bf16_to_8p4_coo(w2_g)
        self.assertEqual(w13_g_coo.half_block, 64)
        self.assertEqual(w13_g_coo.sub_k, 32)
        self.assertEqual(w13_g_coo.stats["exception_count"], 0)
        out_g_ord = bispec_full_moe_forward(x_g_ord, w13_g_coo, w2_g_coo, tw, ids)
        self.assertAlmostEqual(float(out_g_ord[0, 0].item()), expected_silu1, places=2)

        # Counterexample 8: Multiple sparse COO exceptions (3 in the same row & SUB_K=64
        # tile at k=0, 1, 2) on both TMA and pointer fast-band paths.
        w13_m = torch.zeros((1, 128, 128), device="cuda", dtype=torch.bfloat16)
        for row_idx in (0, 64):
            w13_m[0, row_idx, 64] = 1.0
            for k_sub in (0, 1, 2):
                w13_m[0, row_idx, k_sub] = torch.tensor(
                    2.0**-32, dtype=torch.bfloat16, device="cuda"
                )
        x_m = torch.zeros((1, 128), device="cuda", dtype=torch.bfloat16)
        x_m[0, 0] = torch.tensor(2.0**31, dtype=torch.bfloat16, device="cuda")
        x_m[0, 1] = torch.tensor(2.0**30, dtype=torch.bfloat16, device="cuda")
        x_m[0, 2] = torch.tensor(2.0**30, dtype=torch.bfloat16, device="cuda")
        w13_m_coo = pack_bf16_to_8p4_coo(w13_m)
        self.assertEqual(w13_m_coo.max_row_tile_exc, 3)
        self.assertIsNotNone(w13_m_coo.tile_kmask)
        assert w13_m_coo.tile_kmask is not None
        self.assertEqual(int(w13_m_coo.tile_kmask[0, 0].item()) & 1, 1)
        saved_tma_m = (w13_m_coo.tma_pa, w13_m_coo.tma_pb)
        for force_ptr_m in (False, True):
            if force_ptr_m:
                w13_m_coo.tma_pa = None
                w13_m_coo.tma_pb = None
            else:
                w13_m_coo.tma_pa, w13_m_coo.tma_pb = saved_tma_m
            out_m = bispec_full_moe_forward(
                x_m, w13_m_coo, w2_f_coo, tw, ids, coo_mode=2
            )
            self.assertAlmostEqual(float(out_m[0, 0].item()), expected_silu1, places=2)
        w13_m_coo.tma_pa, w13_m_coo.tma_pb = saved_tma_m

        # Counterexample 9: Finite-input pre-dot BF16 restoration prevents dense-approx
        # overflow (1.25 * 1.5 * 2^127 = 1.875 * 2^127 finite, whereas dense approx 1.9375
        # would overflow FP32) on both Hopper 3D TMA and pointer fast-band kernels.
        w13_c9 = torch.zeros((1, 128, 128), device="cuda", dtype=torch.bfloat16)
        w13_c9[0, 0, 0] = 1.25
        w13_c9[0, 0, 1] = torch.tensor(2.0**18, dtype=torch.bfloat16, device="cuda")
        w13_c9[0, 64, 2] = 1.0
        x_c9 = torch.zeros((1, 128), device="cuda", dtype=torch.bfloat16)
        x_c9[0, 0] = torch.tensor(1.5 * (2.0**127), dtype=torch.bfloat16, device="cuda")
        x_c9[0, 2] = torch.tensor(2.0**-120, dtype=torch.bfloat16, device="cuda")
        w13_c9_coo = pack_bf16_to_8p4_coo(w13_c9)
        self.assertGreater(w13_c9_coo.stats["exception_count"], 0)
        saved_tma_c9 = (w13_c9_coo.tma_pa, w13_c9_coo.tma_pb)
        for force_ptr_c9 in (False, True):
            if force_ptr_c9:
                w13_c9_coo.tma_pa = None
                w13_c9_coo.tma_pb = None
            else:
                w13_c9_coo.tma_pa, w13_c9_coo.tma_pb = saved_tma_c9
            for mode_c9 in (1, 2):
                out_c9 = bispec_full_moe_forward(
                    x_c9, w13_c9_coo, w2_f_coo, tw, ids, coo_mode=mode_c9
                )
                self.assertTrue(bool(torch.isfinite(out_c9[0, 0]).item()))
                self.assertAlmostEqual(float(out_c9[0, 0].item()), 240.0, places=1)
        w13_c9_coo.tma_pa, w13_c9_coo.tma_pb = saved_tma_c9

        # Counterexample 10: Intra-tile two-part SUB_K=64 reduction vs pre-dot restoration
        # inside one SUB_K=64 tile (k = [0, 16, 48]).
        # (a) Exact cancellation [1.0*2^28, -2^-32*2^60, 1.0*1.0]: coo_mode=1 restores -2^-32
        #     before tl.dot (-> expected_silu1), while coo_mode=2 matches the documented
        #     two-part dense-first + row-COO SUB_K=64 reduction ((2^28 + 1.0) - 2^28 = 0.0).
        # (b) Non-zero COO-sensitive vector [1.0*8.0, -2^-32*2^34, 1.0*1.0]: dense sum is 9.0
        #     (omitting COO would yield silu(9)*9 = 80.99), whereas exact row-COO contributes
        #     -4.0 -> gate = up = 5.0 -> silu(5)*5 = 24.8326 on both TMA and pointer fast-band.
        def _two_part_subk64_swiglu_ref(
            x_vec: torch.Tensor,
            w13_orig: torch.Tensor,
            w13_packed: object,
        ) -> float:
            offs = w13_packed.tile_offsets.cpu().tolist()
            dndk = w13_packed.exc_dndk.cpu().tolist()
            orig_bf16 = w13_packed.exc_orig_i16.view(torch.bfloat16).float().cpu()
            bn_t = int(w13_packed.bn_tile)
            sub_k_t = int(w13_packed.sub_k)
            num_pk_t = x_vec.shape[1] // sub_k_t
            xf = x_vec[0].float().cpu()
            wf = w13_orig[0].float().cpu()
            row_vals: dict[int, float] = {}
            for r_idx in (0, 64):
                pn_r = r_idx // bn_t
                dn_r = r_idx % bn_t
                exc_map: dict[int, float] = {}
                for pk_i in range(num_pk_t):
                    t_idx = pn_r * num_pk_t + pk_i
                    for p in range(int(offs[t_idx]), int(offs[t_idx + 1])):
                        dd = int(dndk[p])
                        if (dd >> 16) == dn_r:
                            exc_map[pk_i * sub_k_t + (dd & 0xFFFF)] = float(
                                orig_bf16[p].item()
                            )
                acc_r = 0.0
                for k0 in range(0, xf.numel(), 64):
                    dense_s = 0.0
                    coo_s = 0.0
                    for kk in range(k0, min(k0 + 64, xf.numel())):
                        if kk in exc_map:
                            coo_s = float(
                                torch.tensor(coo_s, dtype=torch.float32)
                                + torch.tensor(exc_map[kk], dtype=torch.float32)
                                * xf[kk]
                            )
                        else:
                            dense_s = float(
                                torch.tensor(dense_s, dtype=torch.float32)
                                + wf[r_idx, kk] * xf[kk]
                            )
                    acc_r = float(
                        torch.tensor(acc_r, dtype=torch.float32)
                        + torch.tensor(dense_s, dtype=torch.float32)
                        + torch.tensor(coo_s, dtype=torch.float32)
                    )
                row_vals[r_idx] = acc_r
            g_t = (
                torch.tensor(row_vals[0], dtype=torch.float32)
                .to(torch.bfloat16)
                .float()
            )
            u_t = (
                torch.tensor(row_vals[64], dtype=torch.float32)
                .to(torch.bfloat16)
                .float()
            )
            inter = (torch.nn.functional.silu(g_t) * u_t).to(torch.bfloat16)
            return float(inter.item())

        w13_c10 = torch.zeros((1, 128, 128), device="cuda", dtype=torch.bfloat16)
        for row_idx in (0, 64):
            w13_c10[0, row_idx, 0] = 1.0
            w13_c10[0, row_idx, 16] = torch.tensor(
                -(2.0**-32), dtype=torch.bfloat16, device="cuda"
            )
            w13_c10[0, row_idx, 48] = 1.0
        w13_c10_coo = pack_bf16_to_8p4_coo(w13_c10)
        self.assertEqual(w13_c10_coo.subfloor_u15, 0)
        self.assertEqual(w13_c10_coo.half_block, w13_c10_coo.sub_k)
        self.assertIsNotNone(w13_c10_coo.band_offsets)
        if torch.version.hip is None and sm_major in (9, 10):
            self.assertIsNotNone(w13_c10_coo.tma_pa)

        x_c10_a = torch.zeros((1, 128), device="cuda", dtype=torch.bfloat16)
        x_c10_a[0, 0] = torch.tensor(2.0**28, dtype=torch.bfloat16, device="cuda")
        x_c10_a[0, 16] = torch.tensor(2.0**60, dtype=torch.bfloat16, device="cuda")
        x_c10_a[0, 48] = 1.0
        out_c10_m1_a = bispec_full_moe_forward(
            x_c10_a, w13_c10_coo, w2_f_coo, tw, ids, coo_mode=1
        )
        self.assertAlmostEqual(
            float(out_c10_m1_a[0, 0].item()), expected_silu1, places=2
        )

        x_c10_b = torch.zeros((1, 128), device="cuda", dtype=torch.bfloat16)
        x_c10_b[0, 0] = 8.0
        x_c10_b[0, 16] = torch.tensor(2.0**34, dtype=torch.bfloat16, device="cuda")
        x_c10_b[0, 48] = 1.0
        out_c10_m1_b = bispec_full_moe_forward(
            x_c10_b, w13_c10_coo, w2_f_coo, tw, ids, coo_mode=1
        )
        ref_c10_a = _two_part_subk64_swiglu_ref(x_c10_a, w13_c10, w13_c10_coo)
        ref_c10_b = _two_part_subk64_swiglu_ref(x_c10_b, w13_c10, w13_c10_coo)
        self.assertAlmostEqual(ref_c10_a, 0.0, places=5)
        self.assertAlmostEqual(ref_c10_b, 24.83, places=1)
        self.assertAlmostEqual(float(out_c10_m1_b[0, 0].item()), ref_c10_b, places=1)

        has_fast_band = supports_native_fp8_dot(x_c10_a.device)
        saved_tma_c10 = (w13_c10_coo.tma_pa, w13_c10_coo.tma_pb)
        for force_ptr_c10 in (False, True):
            if force_ptr_c10:
                w13_c10_coo.tma_pa = None
                w13_c10_coo.tma_pb = None
            else:
                w13_c10_coo.tma_pa, w13_c10_coo.tma_pb = saved_tma_c10
            out_c10_m2_a = bispec_full_moe_forward(
                x_c10_a, w13_c10_coo, w2_f_coo, tw, ids, coo_mode=2
            )
            out_c10_m2_b = bispec_full_moe_forward(
                x_c10_b, w13_c10_coo, w2_f_coo, tw, ids, coo_mode=2
            )
            if has_fast_band:
                self.assertAlmostEqual(
                    float(out_c10_m2_a[0, 0].item()), ref_c10_a, places=3
                )
                self.assertAlmostEqual(
                    float(out_c10_m2_b[0, 0].item()), ref_c10_b, places=1
                )
            else:
                # SM80/SM86 (no native FP8) falls back to _full_8p4_predot_kernel (mode 1).
                self.assertTrue(torch.equal(out_c10_m2_a, out_c10_m1_a))
                self.assertTrue(torch.equal(out_c10_m2_b, out_c10_m1_b))
        w13_c10_coo.tma_pa, w13_c10_coo.tma_pb = saved_tma_c10
        # Also explicitly exercise the SM80/SM86 pre-dot fallback path on SM89+ hardware.
        from unittest.mock import patch as _patch_fp8

        with _patch_fp8(
            "sglang.kernels.ops.moe.bispec_dual_fidelity.supports_native_fp8_dot",
            return_value=False,
        ):
            out_fb_a = bispec_full_moe_forward(
                x_c10_a, w13_c10_coo, w2_f_coo, tw, ids, coo_mode=2
            )
            out_fb_b = bispec_full_moe_forward(
                x_c10_b, w13_c10_coo, w2_f_coo, tw, ids, coo_mode=2
            )
            self.assertTrue(torch.equal(out_fb_a, out_c10_m1_a))
            self.assertTrue(torch.equal(out_fb_b, out_c10_m1_b))

        # Counterexample 11: Near-FP32_MAX dense partial-sum case ([+2^127, -1.25*2^127, +2^127]
        # inside one SUB_K=64 tile) — coo_mode=1 pre-dot restoration avoids dense-before-COO
        # partial-sum overflow (-> 96.0), illustrating the documented distinction between
        # coo_mode=1 (pre-dot tile restoration) and coo_mode=2 (dense-first SUB_K reduction).
        w13_c11 = torch.zeros((1, 128, 128), device="cuda", dtype=torch.bfloat16)
        w13_c11[0, 0, 0] = torch.tensor(2.0**18, dtype=torch.bfloat16, device="cuda")
        w13_c11[0, 0, 16] = -1.25
        w13_c11[0, 0, 48] = torch.tensor(2.0**18, dtype=torch.bfloat16, device="cuda")
        w13_c11[0, 64, 2] = 1.0
        x_c11 = torch.zeros((1, 128), device="cuda", dtype=torch.bfloat16)
        x_c11[0, 0] = torch.tensor(2.0**109, dtype=torch.bfloat16, device="cuda")
        x_c11[0, 16] = torch.tensor(2.0**127, dtype=torch.bfloat16, device="cuda")
        x_c11[0, 48] = torch.tensor(2.0**109, dtype=torch.bfloat16, device="cuda")
        x_c11[0, 2] = torch.tensor(2.0**-120, dtype=torch.bfloat16, device="cuda")
        w13_c11_coo = pack_bf16_to_8p4_coo(w13_c11)
        out_c11_m1 = bispec_full_moe_forward(
            x_c11, w13_c11_coo, w2_f_coo, tw, ids, coo_mode=1
        )
        self.assertTrue(bool(torch.isfinite(out_c11_m1[0, 0]).item()))
        self.assertAlmostEqual(float(out_c11_m1[0, 0].item()), 96.0, places=1)

        # Counterexample 12: High-scale row (sa_n = 2^112 > 1.0) with true subnormal
        # unscaled dot product ((w/s)*x = 2^-6 * 2^-122 = 2^-128 << 1e-34), which
        # Hopper WGMMA flushes to zero unless the <1e-34 repair guard routes to
        # pre-dot exponent restoration (true gate = 2^-16, up = 2^17 -> silu(2^-16)*2^17 = 1.0).
        w13_c12 = torch.zeros((1, 128, 128), device="cuda", dtype=torch.bfloat16)
        w13_c12[0, 0, 0] = torch.tensor(2.0**120, dtype=torch.bfloat16, device="cuda")
        w13_c12[0, 0, 1] = torch.tensor(2.0**106, dtype=torch.bfloat16, device="cuda")
        w13_c12[0, 64, 2] = torch.tensor(2.0**17, dtype=torch.bfloat16, device="cuda")
        x_c12 = torch.zeros((1, 128), device="cuda", dtype=torch.bfloat16)
        x_c12[0, 1] = torch.tensor(2.0**-122, dtype=torch.bfloat16, device="cuda")
        x_c12[0, 2] = 1.0
        w13_c12_coo = pack_bf16_to_8p4_coo(w13_c12)
        saved_tma_c12 = (w13_c12_coo.tma_pa, w13_c12_coo.tma_pb)
        for force_ptr_c12 in (False, True):
            if force_ptr_c12:
                w13_c12_coo.tma_pa = None
                w13_c12_coo.tma_pb = None
            else:
                w13_c12_coo.tma_pa, w13_c12_coo.tma_pb = saved_tma_c12
            for mode_c12 in (1, 2):
                out_c12 = bispec_full_moe_forward(
                    x_c12, w13_c12_coo, w2_f_coo, tw, ids, coo_mode=mode_c12
                )
                self.assertAlmostEqual(float(out_c12[0, 0].item()), 1.0, places=2)
        w13_c12_coo.tma_pa, w13_c12_coo.tma_pb = saved_tma_c12

        # Counterexample 13 (mode-1 vs mode-2 cross-K COO ordering):
        # k=0: 1*2^28, k=64: 2^-32*2^32 (COO +1), k=128: -1*2^28.
        # Unconditional pre-dot coo_mode=1 evaluates (2^28 + 1) - 2^28 = 0.0,
        # whereas fast-band coo_mode=2 sums dense across K (0.0) then adds Band-COO (+1.0)
        # -> silu(1.0) (falling back to 0.0 on <SM89 where fast-band is unavailable).
        w13_c13 = torch.zeros((1, 128, 512), device="cuda", dtype=torch.bfloat16)
        x_c13 = torch.zeros((1, 512), device="cuda", dtype=torch.bfloat16)
        for row_idx in (0, 64):
            w13_c13[0, row_idx, 0] = 1.0
            w13_c13[0, row_idx, 64] = torch.tensor(
                2.0**-32, dtype=torch.bfloat16, device="cuda"
            )
            w13_c13[0, row_idx, 128] = -1.0
        x_c13[0, 0] = torch.tensor(2.0**28, dtype=torch.bfloat16, device="cuda")
        x_c13[0, 64] = torch.tensor(2.0**32, dtype=torch.bfloat16, device="cuda")
        x_c13[0, 128] = torch.tensor(2.0**28, dtype=torch.bfloat16, device="cuda")
        w13_c13_coo = pack_bf16_to_8p4_coo(w13_c13)
        out_c13_m1 = bispec_full_moe_forward(
            x_c13, w13_c13_coo, w2_e_coo, tw, ids, coo_mode=1
        )
        self.assertAlmostEqual(float(out_c13_m1[0, 0].item()), 0.0, places=3)
        out_c13_m2 = bispec_full_moe_forward(
            x_c13, w13_c13_coo, w2_e_coo, tw, ids, coo_mode=2
        )
        if has_fast_band:
            self.assertAlmostEqual(
                float(out_c13_m2[0, 0].item()), expected_silu1, places=2
            )
        else:
            self.assertAlmostEqual(float(out_c13_m2[0, 0].item()), 0.0, places=3)

        # Dynamic CUDA-graph replay alternating between benign inputs (bad_cnt == 0) and
        # cancelling CE5 inputs (bad_cnt > 0) verifies stream-ordered repair state reset.
        w13_cg_rep = torch.zeros((1, 128, 512), device="cuda", dtype=torch.bfloat16)
        for row_idx in (0, 64):
            w13_cg_rep[0, row_idx, 0] = torch.tensor(
                2.0**-32, dtype=torch.bfloat16, device="cuda"
            )
            w13_cg_rep[0, row_idx, 128] = -1.0
            w13_cg_rep[0, row_idx, 256] = 1.0
        w13_cg_rep_coo = pack_bf16_to_8p4_coo(w13_cg_rep)
        x_cg_rep = torch.zeros((1, 512), device="cuda", dtype=torch.bfloat16)
        x_cg_rep[0, 256] = 1.0
        for _ in range(2):
            bispec_full_moe_forward(
                x_cg_rep, w13_cg_rep_coo, w2_e_coo, tw, ids, coo_mode=2
            )
        torch.cuda.synchronize()
        rep_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(rep_graph):
            rep_graph_out = bispec_full_moe_forward(
                x_cg_rep, w13_cg_rep_coo, w2_e_coo, tw, ids, coo_mode=2
            )
        rep_graph.replay()
        self.assertAlmostEqual(
            float(rep_graph_out[0, 0].item()), expected_silu1, places=2
        )
        # Switch to cancelling CE5 ("before") input inside the same captured graph.
        x_cg_rep.zero_()
        x_cg_rep[0, 0] = torch.tensor(2.0**60, dtype=torch.bfloat16, device="cuda")
        x_cg_rep[0, 128] = torch.tensor(2.0**28, dtype=torch.bfloat16, device="cuda")
        x_cg_rep[0, 256] = 1.0
        rep_graph.replay()
        self.assertAlmostEqual(
            float(rep_graph_out[0, 0].item()), expected_silu1, places=2
        )
        # Switch back to benign zero input; stale repair state must not leak.
        x_cg_rep.zero_()
        rep_graph.replay()
        self.assertEqual(float(rep_graph_out[0, 0].item()), 0.0)

    def test_full_moe_splitk_small_m_exactness_and_counterexamples(self):
        """Verify small-M (M <= 8) Hopper Split-K path ((4,2) M<=6, (2,1) M=7..8) on K1=512, K2=256.

        Turns red if Split-K partial reduction drops precision, leaks uninitialized
        slots for -1 experts, overwrites hidden_states before end-of-layer repair
        under inplace=True, breaks CE5/CE10/CE11/CE12/W2-cancellation repair, or
        fails to self-zero cached repair counters across CUDA-graph replays.
        """
        torch.manual_seed(515)
        num_experts, hidden_dim, inter_dim = 8, 512, 256
        w13 = (
            torch.randn(
                (num_experts, 2 * inter_dim, hidden_dim),
                device="cuda",
                dtype=torch.float32,
            )
            * 0.04
        ).to(torch.bfloat16)
        w2 = (
            torch.randn(
                (num_experts, hidden_dim, inter_dim),
                device="cuda",
                dtype=torch.float32,
            )
            * 0.04
        ).to(torch.bfloat16)
        w13[0, 7, 131] = torch.tensor(6.5, dtype=torch.bfloat16, device="cuda")
        w2[1, 19, 203] = torch.tensor(-5.25, dtype=torch.bfloat16, device="cuda")
        w13_coo = pack_bf16_to_8p4_coo(w13)
        w2_coo = pack_bf16_to_8p4_coo(w2)
        sm_major = torch.cuda.get_device_capability()[0]
        if torch.version.hip is None and sm_major in (9, 10):
            self.assertIsNotNone(w13_coo.tma_pa)
            self.assertIsNotNone(w2_coo.tma_pa)

        x = torch.randn((4, hidden_dim), device="cuda", dtype=torch.bfloat16)
        tw = torch.tensor(
            [[0.6, 0.4], [0.5, 0.5], [1.0, 0.0], [0.0, 0.0]],
            device="cuda",
            dtype=torch.float32,
        )
        ids = torch.tensor(
            [[0, 1], [2, 3], [4, -1], [-1, -1]],
            device="cuda",
            dtype=torch.int32,
        )
        ref = _reference_swiglu_moe(x, w13, w2, tw, ids, routed_scaling_factor=1.25)
        for coo_mode in (1, 2):
            out = bispec_full_moe_forward(
                x,
                w13_coo,
                w2_coo,
                tw,
                ids,
                coo_mode=coo_mode,
                routed_scaling_factor=1.25,
                has_dropped_slots=False,
            )
            torch.testing.assert_close(out, ref, atol=2e-2, rtol=2e-2)
            self.assertEqual(float(out[3].abs().max().item()), 0.0)

            x_ip = x.clone()
            out_ip = bispec_full_moe_forward(
                x_ip,
                w13_coo,
                w2_coo,
                tw,
                ids,
                inplace=True,
                coo_mode=coo_mode,
                routed_scaling_factor=1.25,
            )
            self.assertIs(out_ip, x_ip)
            torch.testing.assert_close(out_ip, ref, atol=2e-2, rtol=2e-2)

        # Non-unit inner stride inplace=True view must respect out.stride(1) without
        # clobbering adjacent columns in the backing allocation (both Split-K M=4 and
        # non-Split-K M=16 via _reduce_expert_partials bypassing AOT moe_sum_reduce).
        backing = torch.full(
            (4, 2 * hidden_dim), 7.0, device="cuda", dtype=torch.bfloat16
        )
        backing[:, ::2].copy_(x)
        x_strided = backing[:, ::2]
        out_strided = bispec_full_moe_forward(
            x_strided,
            w13_coo,
            w2_coo,
            tw,
            ids,
            inplace=True,
            coo_mode=2,
            routed_scaling_factor=1.25,
        )
        self.assertIs(out_strided, x_strided)
        torch.testing.assert_close(out_strided, ref, atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(
            backing[:, 1::2],
            torch.full((4, hidden_dim), 7.0, device="cuda", dtype=torch.bfloat16),
            atol=0.0,
            rtol=0.0,
        )
        x16 = x.repeat(4, 1).contiguous()
        tw16 = tw.repeat(4, 1).contiguous()
        ids16 = ids.repeat(4, 1).contiguous()
        ref16 = ref.repeat(4, 1).contiguous()
        backing16 = torch.full(
            (16, 2 * hidden_dim), 9.0, device="cuda", dtype=torch.bfloat16
        )
        backing16[:, ::2].copy_(x16)
        x16_strided = backing16[:, ::2]
        out16_strided = bispec_full_moe_forward(
            x16_strided,
            w13_coo,
            w2_coo,
            tw16,
            ids16,
            inplace=True,
            coo_mode=2,
            routed_scaling_factor=1.25,
        )
        self.assertIs(out16_strided, x16_strided)
        torch.testing.assert_close(out16_strided, ref16, atol=2e-2, rtol=2e-2)
        torch.testing.assert_close(
            backing16[:, 1::2],
            torch.full((16, hidden_dim), 9.0, device="cuda", dtype=torch.bfloat16),
            atol=0.0,
            rtol=0.0,
        )

        # Misaligned contiguous BF16 inplace=True view (2-byte offset, violates 16-byte
        # AOT uint4 alignment) must fall back to Triton reducer cleanly (Codex R3 P1-F).
        misalign_store = torch.empty(
            (16 * hidden_dim + 1,), device="cuda", dtype=torch.bfloat16
        )
        x16_mis = misalign_store[1:].view(16, hidden_dim)
        self.assertTrue(x16_mis.is_contiguous())
        self.assertNotEqual(x16_mis.data_ptr() % 16, 0)
        x16_mis.copy_(x16)
        out16_mis = bispec_full_moe_forward(
            x16_mis,
            w13_coo,
            w2_coo,
            tw16,
            ids16,
            inplace=True,
            coo_mode=2,
            routed_scaling_factor=1.25,
        )
        self.assertIs(out16_mis, x16_mis)
        torch.testing.assert_close(out16_mis, ref16, atol=2e-2, rtol=2e-2)

        # Triton reducer must scale in FP32 before BF16 cast matching AOT/Split-K (P2-Q).
        # Use 2 hidden columns from (1, 4)[:, ::2] so output is genuinely non-contiguous
        # and guaranteed to dispatch to _moe_sum_reduce_kernel instead of AOT (Codex R4 P2-C).
        p_scale = torch.tensor(
            [[[1.0, 1.0], [2.0**-8, 2.0**-8]]], device="cuda", dtype=torch.bfloat16
        )
        scale_backing = torch.full((1, 4), 5.0, device="cuda", dtype=torch.bfloat16)
        out_strided_scale = scale_backing[:, ::2]
        self.assertFalse(out_strided_scale.is_contiguous())
        _reduce_expert_partials(p_scale, out_strided_scale, routed_scaling_factor=1.5)
        self.assertEqual(out_strided_scale[0].tolist(), [1.5078125, 1.5078125])
        self.assertEqual(scale_backing[:, 1::2][0].tolist(), [5.0, 5.0])

        # Hybrid Split-K (2, 1) path at M=7 and M=8 (mode 1/2 parity + inplace=True +
        # forced hybrid W13 repair with clean scratch counter reset).
        x7 = x.repeat(2, 1)[:7].contiguous()
        tw7 = tw.repeat(2, 1)[:7].contiguous()
        ids7 = ids.repeat(2, 1)[:7].contiguous()
        ref7 = ref.repeat(2, 1)[:7].contiguous()
        for cm in (1, 2):
            out7 = bispec_full_moe_forward(
                x7, w13_coo, w2_coo, tw7, ids7, coo_mode=cm, routed_scaling_factor=1.25
            )
            torch.testing.assert_close(out7, ref7, atol=2e-2, rtol=2e-2)
        x8 = x.repeat(2, 1).contiguous()
        tw8 = tw.repeat(2, 1).contiguous()
        ids8 = ids.repeat(2, 1).contiguous()
        ref8 = ref.repeat(2, 1).contiguous()
        out8 = bispec_full_moe_forward(
            x8, w13_coo, w2_coo, tw8, ids8, coo_mode=2, routed_scaling_factor=1.25
        )
        torch.testing.assert_close(out8, ref8, atol=2e-2, rtol=2e-2)
        x8_ip = x8.clone()
        out8_ip = bispec_full_moe_forward(
            x8_ip,
            w13_coo,
            w2_coo,
            tw8,
            ids8,
            inplace=True,
            coo_mode=2,
            routed_scaling_factor=1.25,
        )
        self.assertIs(out8_ip, x8_ip)
        torch.testing.assert_close(out8_ip, ref8, atol=2e-2, rtol=2e-2)

        # Validation guards: malformed packed dual-plane auxiliary tensors (Codex R4 P1-A,
        # Codex R5 P1-A/P1-B/P2-B), mismatched projection dims/expert counts, routing rows,
        # overlapping inplace layout, and non-contiguous routing views (P1-D, P1-K).
        import msgspec as _msgspec

        self.assertGreater(w13_coo.num_exceptions, 0)
        trunc_len = w13_coo.num_exceptions - 1
        for bad_w13 in (
            _msgspec.structs.replace(
                w13_coo,
                scale_row=torch.ones(
                    (num_experts, 2 * inter_dim - 1),
                    device="cuda",
                    dtype=torch.float32,
                ),
            ),
            _msgspec.structs.replace(
                w13_coo,
                plane_b=torch.zeros(
                    (num_experts, 2 * inter_dim, hidden_dim // 4),
                    device="cuda",
                    dtype=torch.uint8,
                ),
            ),
            _msgspec.structs.replace(
                w13_coo,
                kshift_row=torch.zeros(
                    (num_experts, 2 * inter_dim - 1),
                    device="cuda",
                    dtype=torch.int16,
                ),
            ),
            _msgspec.structs.replace(
                w13_coo,
                tile_offsets=w13_coo.tile_offsets[:-1].contiguous(),
            ),
            _msgspec.structs.replace(
                w13_coo,
                band_offsets=w13_coo.band_offsets[:-1].contiguous(),
            ),
            _msgspec.structs.replace(
                w13_coo,
                exc_orig_i16=torch.zeros(
                    (w13_coo.exc_dndk.numel() + 1,),
                    device="cuda",
                    dtype=torch.int16,
                ),
            ),
            # Codex R5 P1-A: half_block < sub_k (32 % 64 != 0) would read past plane_b.
            _msgspec.structs.replace(w13_coo, half_block=32),
            # Codex R5 P1-B: jointly truncated exception arrays disagree with num_exceptions.
            _msgspec.structs.replace(
                w13_coo,
                exc_dndk=w13_coo.exc_dndk[:trunc_len].clone(),
                exc_orig_i16=w13_coo.exc_orig_i16[:trunc_len].clone(),
                band_dngk=w13_coo.band_dngk[:trunc_len].clone(),
            ),
        ):
            with self.assertRaises(ValueError):
                bispec_full_moe_forward(x, bad_w13, w2_coo, tw, ids, coo_mode=2)
        # Codex R6 P2-D: replacing plane_a/plane_b or mismatched/one-sided TMA descriptors fail.
        if w13_coo.tma_pa is not None:
            for bad_tma_w13 in (
                _msgspec.structs.replace(w13_coo, plane_a=w13_coo.plane_a.clone()),
                _msgspec.structs.replace(w13_coo, plane_b=w13_coo.plane_b.clone()),
                _msgspec.structs.replace(w13_coo, tma_pb=None),
            ):
                with self.assertRaises(ValueError):
                    bispec_full_moe_forward(x, bad_tma_w13, w2_coo, tw, ids, coo_mode=2)
        # Codex R7 P2-D & R8 P2-F: inplace=True must reject hidden_states aliasing
        # topk_weights, topk_ids, or packed weight tensors (e.g. w2_coo.scale_row).
        x_alias = x.clone()
        tw_alias = x_alias[:, 0:4].view(torch.float32)
        with self.assertRaises(ValueError):
            bispec_full_moe_forward(
                x_alias, w13_coo, w2_coo, tw_alias, ids, inplace=True, coo_mode=2
            )
        ids_alias = x_alias[:, 0:4].view(torch.int32)
        with self.assertRaises(ValueError):
            bispec_full_moe_forward(
                x_alias, w13_coo, w2_coo, tw, ids_alias, inplace=True, coo_mode=2
            )
        x_scale_alias = (
            w2_coo.scale_row.view(torch.bfloat16)
            .reshape(-1)[: 4 * hidden_dim]
            .view(4, hidden_dim)
        )
        with self.assertRaises(ValueError):
            bispec_full_moe_forward(
                x_scale_alias, w13_coo, w2_coo, tw, ids, inplace=True, coo_mode=2
            )

        # Codex R8 P2-E: Full-view W2 cross-expert accumulation preserves FP32 cancellation
        # residuals (+1024 * 0.50048828125 - 1024 * 0.49951171875 = 1.0, not 0.0) across
        # Split-K (M=1), hybrid (M=8), fast-band (M=16), and pre-dot (coo_mode=1).
        w13_fres = torch.zeros((2, 512, 512), device="cuda", dtype=torch.bfloat16)
        for e_i in (0, 1):
            w13_fres[e_i, 0, 0] = 32.0
            w13_fres[e_i, 256, 0] = 32.0
        w2_fres = torch.zeros((2, 512, 256), device="cuda", dtype=torch.bfloat16)
        w2_fres[0, 0, 0] = 1.0
        w2_fres[1, 0, 0] = -1.0
        c1_fres = pack_bf16_to_8p4_coo(w13_fres)
        c2_fres = pack_bf16_to_8p4_coo(w2_fres)
        x_fres1 = torch.zeros((1, 512), device="cuda", dtype=torch.bfloat16)
        x_fres1[0, 0] = 1.0
        tw_fres1 = torch.tensor(
            [[0.50048828125, 0.49951171875]], device="cuda", dtype=torch.float32
        )
        id_fres1 = torch.tensor([[0, 1]], device="cuda", dtype=torch.int32)
        for m_test, cm in ((1, 1), (1, 2), (8, 2), (16, 2)):
            out_fres = bispec_full_moe_forward(
                x_fres1.repeat(m_test, 1).contiguous(),
                c1_fres,
                c2_fres,
                tw_fres1.repeat(m_test, 1).contiguous(),
                id_fres1.repeat(m_test, 1).contiguous(),
                coo_mode=cm,
            )
            self.assertAlmostEqual(
                float(out_fres[0, 0].item()), 1.0, places=2, msg=f"M={m_test} cm={cm}"
            )

        # Codex R9 P2-G: Full-view W2 combines tw * routed_scaling_factor in FP64
        # before multiplying by the W2 projection so 2^126 * (4.0 * 0.25) = 2^126
        # never overflows an intermediate 2^126 * 4.0 = 2^128 across any dispatch path.
        w13_rscale = torch.zeros((2, 512, 512), device="cuda", dtype=torch.bfloat16)
        w13_rscale[0, 0, 0] = 32.0
        w13_rscale[0, 256, 0] = 32.0
        # Expert 1 has overflowing W13 activation to also verify zero-weight placeholder safety.
        w13_rscale[1, 0, 0] = torch.tensor(2.0**70, device="cuda", dtype=torch.bfloat16)
        w13_rscale[1, 256, 0] = torch.tensor(
            2.0**70, device="cuda", dtype=torch.bfloat16
        )
        w2_rscale = torch.zeros((2, 512, 256), device="cuda", dtype=torch.bfloat16)
        w2_rscale[0, 0, 0] = torch.tensor(2.0**116, device="cuda", dtype=torch.bfloat16)
        w2_rscale[1, 0, 0] = 1.0
        c1_rscale = pack_bf16_to_8p4_coo(w13_rscale)
        c2_rscale = pack_bf16_to_8p4_coo(w2_rscale)
        tw_rscale = torch.tensor([[4.0, 0.0]], device="cuda", dtype=torch.float32)
        id_rscale = torch.tensor([[0, 1]], device="cuda", dtype=torch.int32)
        for m_test, cm in ((1, 1), (1, 2), (8, 2), (16, 2)):
            out_rscale = bispec_full_moe_forward(
                x_fres1.repeat(m_test, 1).contiguous(),
                c1_rscale,
                c2_rscale,
                tw_rscale.repeat(m_test, 1).contiguous(),
                id_rscale.repeat(m_test, 1).contiguous(),
                coo_mode=cm,
                routed_scaling_factor=0.25,
            )
            self.assertTrue(
                bool(torch.isfinite(out_rscale[0, 0]).item()),
                msg=f"M={m_test} cm={cm}",
            )
            self.assertEqual(
                float(out_rscale[0, 0].item()),
                float(2.0**126),
                msg=f"M={m_test} cm={cm}",
            )

        # Codex R10 P2-G: accepted float64 topk_weights widen directly to FP64
        # (never narrowed through FP32) so 2^120 * float64(2^-160) * 2^60 = 2^20.
        w2_f64w = torch.zeros((2, 512, 256), device="cuda", dtype=torch.bfloat16)
        w2_f64w[0, 0, 0] = torch.tensor(2.0**110, device="cuda", dtype=torch.bfloat16)
        c2_f64w = pack_bf16_to_8p4_coo(w2_f64w)
        tw_f64w = torch.tensor([[2.0**-160, 0.0]], device="cuda", dtype=torch.float64)
        for m_test, cm in ((1, 1), (1, 2), (8, 2), (16, 2)):
            out_f64w = bispec_full_moe_forward(
                x_fres1.repeat(m_test, 1).contiguous(),
                c1_rscale,
                c2_f64w,
                tw_f64w.repeat(m_test, 1).contiguous(),
                id_rscale.repeat(m_test, 1).contiguous(),
                coo_mode=cm,
                routed_scaling_factor=float(2.0**60),
            )
            self.assertAlmostEqual(
                float(out_f64w[0, 0].item()),
                float(2.0**20),
                delta=float(2.0**15),
                msg=f"M={m_test} cm={cm}",
            )
        # Codex R5 P2-B: non-None 64-bit tile_kmask must be rejected when num_pk > 64.
        w13_k2112 = pack_bf16_to_8p4_coo(
            torch.zeros((1, 128, 2112), device="cuda", dtype=torch.bfloat16)
        )
        w2_k2112 = pack_bf16_to_8p4_coo(
            torch.zeros((1, 2112, 64), device="cuda", dtype=torch.bfloat16)
        )
        self.assertIsNone(w13_k2112.tile_kmask)
        bad_kmask_w13 = _msgspec.structs.replace(
            w13_k2112,
            tile_kmask=torch.zeros(
                (1, 128 // w13_k2112.bn_tile), device="cuda", dtype=torch.int64
            ),
        )
        with self.assertRaises(ValueError):
            bispec_full_moe_forward(
                torch.zeros((1, 2112), device="cuda", dtype=torch.bfloat16),
                bad_kmask_w13,
                w2_k2112,
                torch.ones((1, 1), device="cuda", dtype=torch.float32),
                torch.zeros((1, 1), device="cuda", dtype=torch.int32),
                coo_mode=2,
            )
        bad_w2_scale = _msgspec.structs.replace(
            w2_coo,
            scale_row=torch.ones(
                (num_experts, hidden_dim - 1), device="cuda", dtype=torch.float32
            ),
        )
        with self.assertRaises(ValueError):
            bispec_full_moe_forward(x, w13_coo, bad_w2_scale, tw, ids, coo_mode=2)
        w_bad_proj = pack_bf16_to_8p4_coo(
            torch.zeros((num_experts, 128, 128), device="cuda", dtype=torch.bfloat16)
        )
        with self.assertRaises(ValueError):
            bispec_full_moe_forward(x, w13_coo, w_bad_proj, tw, ids, coo_mode=2)
        w_bad_e = pack_bf16_to_8p4_coo(
            torch.zeros(
                (num_experts - 1, hidden_dim, inter_dim),
                device="cuda",
                dtype=torch.bfloat16,
            )
        )
        with self.assertRaises(ValueError):
            bispec_full_moe_forward(x, w13_coo, w_bad_e, tw, ids, coo_mode=2)
        with self.assertRaises(ValueError):
            bispec_full_moe_forward(x, w13_coo, w2_coo, tw16, ids16, coo_mode=2)
        with self.assertRaises(ValueError):
            bispec_full_moe_forward(
                x[:1].expand(4, hidden_dim),
                w13_coo,
                w2_coo,
                tw,
                ids,
                inplace=True,
                coo_mode=2,
            )
        tw_padded = torch.zeros((4, 4), device="cuda", dtype=torch.float32)
        ids_padded = torch.full((4, 4), -1, device="cuda", dtype=torch.int32)
        tw_padded[:, :2].copy_(tw)
        ids_padded[:, :2].copy_(ids)
        out_view_rt = bispec_full_moe_forward(
            x,
            w13_coo,
            w2_coo,
            tw_padded[:, :2],
            ids_padded[:, :2],
            coo_mode=2,
            routed_scaling_factor=1.25,
        )
        torch.testing.assert_close(out_view_rt, ref, atol=2e-2, rtol=2e-2)

        # Split-K CE5 (before/between/after) + inplace=True preservation + CE10/11/12.
        expected_silu1 = float(F.silu(torch.tensor(1.0)).item())
        tw1 = torch.ones((1, 1), device="cuda", dtype=torch.float32)
        id1 = torch.zeros((1, 1), device="cuda", dtype=torch.int32)
        w2_id = torch.zeros((1, 512, 256), device="cuda", dtype=torch.bfloat16)
        w2_id[0, :256, :] = torch.eye(256, device="cuda", dtype=torch.bfloat16)
        w2_id_coo = pack_bf16_to_8p4_coo(w2_id)

        for exc_role, k0_wx, k128_wx, k256_wx in (
            ("before", (2.0**-32, 2.0**60), (-1.0, 2.0**28), (1.0, 1.0)),
            ("between", (1.0, 2.0**28), (-(2.0**-32), 2.0**60), (1.0, 1.0)),
            ("after", (1.0, 2.0**28), (-1.0, 2.0**28), (2.0**-32, 2.0**32)),
        ):
            w13_e = torch.zeros((1, 512, 512), device="cuda", dtype=torch.bfloat16)
            x_e = torch.zeros((1, 512), device="cuda", dtype=torch.bfloat16)
            for k_idx, (w_val, x_val) in (
                (0, k0_wx),
                (128, k128_wx),
                (256, k256_wx),
            ):
                for row_idx in (0, 256):
                    w13_e[0, row_idx, k_idx] = torch.tensor(
                        w_val, dtype=torch.bfloat16, device="cuda"
                    )
                x_e[0, k_idx] = torch.tensor(x_val, dtype=torch.bfloat16, device="cuda")
            w13_e_coo = pack_bf16_to_8p4_coo(w13_e)
            for coo_mode in (1, 2):
                out_e = bispec_full_moe_forward(
                    x_e, w13_e_coo, w2_id_coo, tw1, id1, coo_mode=coo_mode
                )
                self.assertAlmostEqual(
                    float(out_e[0, 0].item()), expected_silu1, places=2, msg=exc_role
                )
                x_ip = x_e.clone()
                out_ip = bispec_full_moe_forward(
                    x_ip,
                    w13_e_coo,
                    w2_id_coo,
                    tw1,
                    id1,
                    inplace=True,
                    coo_mode=coo_mode,
                )
                self.assertIs(out_ip, x_ip)
                self.assertAlmostEqual(
                    float(out_ip[0, 0].item()), expected_silu1, places=2, msg=exc_role
                )

        # Split-K CE10(a) (mode 1 vs mode 2), CE11 (mode 1), and CE12 (sa_n > 1.0 underflow).
        w13_c10 = torch.zeros((1, 512, 512), device="cuda", dtype=torch.bfloat16)
        for row_idx in (0, 256):
            w13_c10[0, row_idx, 0] = 1.0
            w13_c10[0, row_idx, 16] = torch.tensor(
                -(2.0**-32), dtype=torch.bfloat16, device="cuda"
            )
            w13_c10[0, row_idx, 48] = 1.0
        w13_c10_coo = pack_bf16_to_8p4_coo(w13_c10)
        x_c10 = torch.zeros((1, 512), device="cuda", dtype=torch.bfloat16)
        x_c10[0, 0] = torch.tensor(2.0**28, dtype=torch.bfloat16, device="cuda")
        x_c10[0, 16] = torch.tensor(2.0**60, dtype=torch.bfloat16, device="cuda")
        x_c10[0, 48] = 1.0
        out_sk_c10_m1 = bispec_full_moe_forward(
            x_c10, w13_c10_coo, w2_id_coo, tw1, id1, coo_mode=1
        )
        out_sk_c10_m2 = bispec_full_moe_forward(
            x_c10, w13_c10_coo, w2_id_coo, tw1, id1, coo_mode=2
        )
        self.assertAlmostEqual(
            float(out_sk_c10_m1[0, 0].item()), expected_silu1, places=2
        )
        if supports_native_fp8_dot(x_c10.device):
            self.assertAlmostEqual(float(out_sk_c10_m2[0, 0].item()), 0.0, places=3)

        w13_c11 = torch.zeros((1, 512, 512), device="cuda", dtype=torch.bfloat16)
        w13_c11[0, 0, 0] = torch.tensor(2.0**18, dtype=torch.bfloat16, device="cuda")
        w13_c11[0, 0, 16] = -1.25
        w13_c11[0, 0, 48] = torch.tensor(2.0**18, dtype=torch.bfloat16, device="cuda")
        w13_c11[0, 256, 2] = 1.0
        x_c11 = torch.zeros((1, 512), device="cuda", dtype=torch.bfloat16)
        x_c11[0, 0] = torch.tensor(2.0**109, dtype=torch.bfloat16, device="cuda")
        x_c11[0, 16] = torch.tensor(2.0**127, dtype=torch.bfloat16, device="cuda")
        x_c11[0, 48] = torch.tensor(2.0**109, dtype=torch.bfloat16, device="cuda")
        x_c11[0, 2] = torch.tensor(2.0**-120, dtype=torch.bfloat16, device="cuda")
        w13_c11_coo = pack_bf16_to_8p4_coo(w13_c11)
        out_sk_c11 = bispec_full_moe_forward(
            x_c11, w13_c11_coo, w2_id_coo, tw1, id1, coo_mode=1
        )
        self.assertTrue(bool(torch.isfinite(out_sk_c11[0, 0]).item()))
        self.assertAlmostEqual(float(out_sk_c11[0, 0].item()), 96.0, places=1)

        w13_c12 = torch.zeros((1, 512, 512), device="cuda", dtype=torch.bfloat16)
        w13_c12[0, 0, 0] = torch.tensor(2.0**120, dtype=torch.bfloat16, device="cuda")
        w13_c12[0, 0, 1] = torch.tensor(2.0**106, dtype=torch.bfloat16, device="cuda")
        w13_c12[0, 256, 2] = torch.tensor(2.0**17, dtype=torch.bfloat16, device="cuda")
        x_c12 = torch.zeros((1, 512), device="cuda", dtype=torch.bfloat16)
        x_c12[0, 1] = torch.tensor(2.0**-122, dtype=torch.bfloat16, device="cuda")
        x_c12[0, 2] = 1.0
        w13_c12_coo = pack_bf16_to_8p4_coo(w13_c12)
        for coo_mode in (1, 2):
            out_sk_c12 = bispec_full_moe_forward(
                x_c12, w13_c12_coo, w2_id_coo, tw1, id1, coo_mode=coo_mode
            )
            self.assertAlmostEqual(float(out_sk_c12[0, 0].item()), 1.0, places=2)

        # Pure-dense Split-K cancellation (dc == 0): [-2^28, +2^28, +1] at k=[0, 128, 192]
        # must detect ill-conditioned dense split sums independently of dc on both W13 and W2.
        w13_dense_sk = torch.zeros((1, 512, 512), device="cuda", dtype=torch.bfloat16)
        for row_idx in (0, 256):
            w13_dense_sk[0, row_idx, 0] = -1.0
            w13_dense_sk[0, row_idx, 128] = 1.0
            w13_dense_sk[0, row_idx, 192] = 1.0
        w13_dense_sk_coo = pack_bf16_to_8p4_coo(w13_dense_sk)
        self.assertEqual(w13_dense_sk_coo.stats["exception_count"], 0)
        x_dense_sk = torch.zeros((1, 512), device="cuda", dtype=torch.bfloat16)
        x_dense_sk[0, 0] = torch.tensor(2.0**28, dtype=torch.bfloat16, device="cuda")
        x_dense_sk[0, 128] = torch.tensor(2.0**28, dtype=torch.bfloat16, device="cuda")
        x_dense_sk[0, 192] = 1.0
        for coo_mode in (1, 2):
            out_dsk = bispec_full_moe_forward(
                x_dense_sk, w13_dense_sk_coo, w2_id_coo, tw1, id1, coo_mode=coo_mode
            )
            self.assertAlmostEqual(
                float(out_dsk[0, 0].item()), expected_silu1, places=2
            )

        # Pure-dense W2 Split-K cancellation (dc == 0): [-2^28, +2^28, +silu(1)] at k=[0, 128, 192].
        w13_w2d = torch.zeros((1, 512, 512), device="cuda", dtype=torch.bfloat16)
        for row_idx in (0, 256, 64, 320, 128, 384, 192, 448):
            w13_w2d[0, row_idx, row_idx % 256] = 1.0
        w13_w2d_coo = pack_bf16_to_8p4_coo(w13_w2d)
        w2_dense_sk = torch.zeros((1, 512, 256), device="cuda", dtype=torch.bfloat16)
        w2_dense_sk[0, 0, 0] = -1.0
        w2_dense_sk[0, 0, 128] = 1.0
        w2_dense_sk[0, 0, 192] = 1.0
        w2_dense_sk_coo = pack_bf16_to_8p4_coo(w2_dense_sk)
        self.assertEqual(w2_dense_sk_coo.stats["exception_count"], 0)
        x_w2d = torch.zeros((1, 512), device="cuda", dtype=torch.bfloat16)
        x_w2d[0, 0] = torch.tensor(2.0**14, dtype=torch.bfloat16, device="cuda")
        x_w2d[0, 128] = torch.tensor(2.0**14, dtype=torch.bfloat16, device="cuda")
        x_w2d[0, 192] = 1.0
        for coo_mode in (1, 2):
            out_w2d = bispec_full_moe_forward(
                x_w2d, w13_w2d_coo, w2_dense_sk_coo, tw1, id1, coo_mode=coo_mode
            )
            self.assertAlmostEqual(
                float(out_w2d[0, 0].item()), expected_silu1, places=2
            )

        # Sub-2^24 ratio dense Split-K cancellation (Codex R2 P1-A):
        # [-2^28, +64, +2^28, +8] at k=[0, 64, 128, 192] has ratio ~2^23 < 2^24.
        # FP64 Split-K tile & partial accumulation preserves +8 exactly (W13=5184, W2=72).
        w13_r2_p1a = torch.zeros((1, 512, 512), device="cuda", dtype=torch.bfloat16)
        for row_idx in (0, 256):
            w13_r2_p1a[0, row_idx, 0] = -1.0
            w13_r2_p1a[0, row_idx, 64] = 1.0
            w13_r2_p1a[0, row_idx, 128] = 1.0
            w13_r2_p1a[0, row_idx, 192] = 1.0
        w13_r2_p1a_coo = pack_bf16_to_8p4_coo(w13_r2_p1a)
        self.assertEqual(w13_r2_p1a_coo.stats["exception_count"], 0)
        x_r2_p1a = torch.zeros((1, 512), device="cuda", dtype=torch.bfloat16)
        x_r2_p1a[0, 0] = torch.tensor(2.0**28, dtype=torch.bfloat16, device="cuda")
        x_r2_p1a[0, 64] = 64.0
        x_r2_p1a[0, 128] = torch.tensor(2.0**28, dtype=torch.bfloat16, device="cuda")
        x_r2_p1a[0, 192] = 8.0
        for coo_mode in (1, 2):
            out_r2_w13 = bispec_full_moe_forward(
                x_r2_p1a, w13_r2_p1a_coo, w2_id_coo, tw1, id1, coo_mode=coo_mode
            )
            self.assertAlmostEqual(float(out_r2_w13[0, 0].item()), 5184.0, delta=32.0)

        w2_r2_p1a = torch.zeros((1, 512, 256), device="cuda", dtype=torch.bfloat16)
        w2_r2_p1a[0, 0, 0] = -1.0
        w2_r2_p1a[0, 0, 64] = 1.0
        w2_r2_p1a[0, 0, 128] = 1.0
        w2_r2_p1a[0, 0, 192] = 1.0
        w2_r2_p1a_coo = pack_bf16_to_8p4_coo(w2_r2_p1a)
        self.assertEqual(w2_r2_p1a_coo.stats["exception_count"], 0)
        x_r2_w2 = torch.zeros((1, 512), device="cuda", dtype=torch.bfloat16)
        x_r2_w2[0, 0] = torch.tensor(2.0**14, dtype=torch.bfloat16, device="cuda")
        x_r2_w2[0, 64] = 8.0
        x_r2_w2[0, 128] = torch.tensor(2.0**14, dtype=torch.bfloat16, device="cuda")
        x_r2_w2[0, 192] = torch.tensor(2.828125, dtype=torch.bfloat16, device="cuda")
        expected_w2_p1a = float(
            (F.silu(torch.tensor(8.0)) * 8.0)
            + (F.silu(torch.tensor(2.828125)) * 2.828125)
        )
        for coo_mode in (1, 2):
            out_r2_w2 = bispec_full_moe_forward(
                x_r2_w2, w13_w2d_coo, w2_r2_p1a_coo, tw1, id1, coo_mode=coo_mode
            )
            self.assertAlmostEqual(
                float(out_r2_w2[0, 0].item()), expected_w2_p1a, delta=1.0
            )

        # 7-term intra-split dense cancellation (Codex R3 P1-A): all 7 terms fall in W13
        # split 0 of K1=2048 so completed partial is [1, 0, 0, 0], yet pre-cancellation
        # tile |dot| sum detects 2^61 >> 2^24 and repairs to exact silu(2)*2 = 3.515625.
        w13_r3_p1a = torch.zeros((1, 512, 2048), device="cuda", dtype=torch.bfloat16)
        x_r3_p1a = torch.zeros((1, 2048), device="cuda", dtype=torch.bfloat16)
        for k_idx, w_val, x_val in (
            (0, 1.0, 2.0**60),
            (64, 1.0, 1.0),
            (128, -1.0, 2.0**60),
            (192, -1.0, 2.0**30),
            (256, -1.0, 1.0),
            (320, 1.0, 2.0**30),
            (384, 1.0, 2.0),
        ):
            for row_idx in (0, 256):
                w13_r3_p1a[0, row_idx, k_idx] = torch.tensor(
                    w_val, dtype=torch.bfloat16, device="cuda"
                )
            x_r3_p1a[0, k_idx] = torch.tensor(
                x_val, dtype=torch.bfloat16, device="cuda"
            )
        w13_r3_p1a_coo = pack_bf16_to_8p4_coo(w13_r3_p1a)
        self.assertEqual(w13_r3_p1a_coo.stats["exception_count"], 0)
        w2_id_2048 = torch.zeros((1, 2048, 256), device="cuda", dtype=torch.bfloat16)
        w2_id_2048[0, :256, :] = torch.eye(256, device="cuda", dtype=torch.bfloat16)
        w2_id_2048_coo = pack_bf16_to_8p4_coo(w2_id_2048)
        expected_silu2_bf16 = float(
            (F.silu(torch.tensor(2.0)) * 2.0).to(torch.bfloat16).item()
        )
        for coo_mode in (1, 2):
            out_r3_p1a = bispec_full_moe_forward(
                x_r3_p1a, w13_r3_p1a_coo, w2_id_2048_coo, tw1, id1, coo_mode=coo_mode
            )
            self.assertAlmostEqual(
                float(out_r3_p1a[0, 0].item()), expected_silu2_bf16, places=2
            )

        # Exact threshold boundary (Codex R4 P2-A): [+2^24, +1, -2^24, +1] has exact
        # ratio (2^25 + 2) / 2 = 2^24 + 1 > 2^24, while FP32 abs accumulation rounds
        # 2^25 + 2 -> 2^25. The conservative guard 2^24 * (1 - 2^-16) still triggers
        # ordered FP32 repair, matching coo_mode=1 (silu(1.0) = 0.7305, not 3.5156).
        w13_r4_p2a = torch.zeros((1, 512, 2048), device="cuda", dtype=torch.bfloat16)
        x_r4_p2a = torch.zeros((1, 2048), device="cuda", dtype=torch.bfloat16)
        for k_idx, w_val, x_val in (
            (0, 1.0, 2.0**24),
            (64, 1.0, 1.0),
            (128, -1.0, 2.0**24),
            (192, 1.0, 1.0),
        ):
            for row_idx in (0, 256):
                w13_r4_p2a[0, row_idx, k_idx] = torch.tensor(
                    w_val, dtype=torch.bfloat16, device="cuda"
                )
            x_r4_p2a[0, k_idx] = torch.tensor(
                x_val, dtype=torch.bfloat16, device="cuda"
            )
        w13_r4_p2a_coo = pack_bf16_to_8p4_coo(w13_r4_p2a)
        self.assertEqual(w13_r4_p2a_coo.stats["exception_count"], 0)
        for coo_mode in (1, 2):
            out_r4_p2a = bispec_full_moe_forward(
                x_r4_p2a, w13_r4_p2a_coo, w2_id_2048_coo, tw1, id1, coo_mode=coo_mode
            )
            self.assertAlmostEqual(
                float(out_r4_p2a[0, 0].item()), expected_silu1, places=2
            )

        # FP32 magnitude rescaling underflow (Codex R5 P2-A): w=2^-110 (scale=2^-118),
        # x=[2^-48, 2^-108, 2^-48] -> abs_acc=2^-39 > 0 while abs_acc*scale=2^-157 -> 0.
        # Producer flags abs_underflow -> NaN so repair is guaranteed to trigger.
        w13_r5_p2a = torch.zeros((1, 512, 2048), device="cuda", dtype=torch.bfloat16)
        x_r5_p2a = torch.zeros((1, 2048), device="cuda", dtype=torch.bfloat16)
        for k_idx, w_val, x_val in (
            (0, 2.0**-110, 2.0**-48),
            (64, 2.0**-110, 2.0**-108),
            (128, -(2.0**-110), 2.0**-48),
        ):
            for row_idx in (0, 256):
                w13_r5_p2a[0, row_idx, k_idx] = torch.tensor(
                    w_val, dtype=torch.bfloat16, device="cuda"
                )
            x_r5_p2a[0, k_idx] = torch.tensor(
                x_val, dtype=torch.bfloat16, device="cuda"
            )
        w13_r5_p2a_coo = pack_bf16_to_8p4_coo(w13_r5_p2a)
        if w13_r5_p2a_coo.tma_pa is not None:
            from sglang.kernels.ops.moe.bispec_dual_fidelity import (
                _align_moe_blocks,
                _splitk_8p4_tma_kernel,
            )

            st_u, ei_u, ntp_u = _align_moe_blocks(id1, 16, 1)
            p1_u = torch.empty((5, 1, 512), dtype=torch.float64, device="cuda")
            abs_u = torch.empty((4, 1, 512), dtype=torch.float32, device="cuda")
            _splitk_8p4_tma_kernel[(((st_u.shape[0] + 15) // 16) * (512 // 64) * 4,)](
                x_r5_p2a,
                w13_r5_p2a_coo.tma_pa,
                w13_r5_p2a_coo.tma_pb,
                w13_r5_p2a_coo.scale_row,
                w13_r5_p2a_coo.band_offsets,
                w13_r5_p2a_coo.band_dngk,
                w13_r5_p2a_coo.exc_orig_i16,
                p1_u,
                abs_u,
                st_u,
                ei_u,
                ntp_u,
                512,
                2048,
                st_u.shape[0],
                1,
                x_r5_p2a.stride(0),
                x_r5_p2a.stride(1),
                w13_r5_p2a_coo.scale_row.stride(0),
                w13_r5_p2a_coo.scale_row.stride(1),
                p1_u.stride(0),
                p1_u.stride(1),
                p1_u.stride(2),
                abs_u.stride(0),
                abs_u.stride(1),
                abs_u.stride(2),
                NUM_PN=512 // 64,
                BM=16,
                BN=64,
                SUB_K=64,
                SPLIT_K=4,
                TOP_K=1,
                BLK_E=32,
                num_warps=4,
                num_stages=3,
            )
            self.assertTrue(bool(torch.isnan(p1_u[0, 0, 0]).item()))
        for coo_mode in (1, 2):
            out_r5_p2a = bispec_full_moe_forward(
                x_r5_p2a, w13_r5_p2a_coo, w2_id_2048_coo, tw1, id1, coo_mode=coo_mode
            )
            self.assertEqual(float(out_r5_p2a[0, 0].item()), 0.0)

        # Forced hybrid M=8 W13 repair verifies clean counter reset on (2, 1) path.
        from sglang.kernels.ops.moe.bispec_dual_fidelity import _get_repair_scratch

        x_hyb_rep = x_r3_p1a.repeat(8, 1).contiguous()
        tw8_rep = torch.ones((8, 1), device="cuda", dtype=torch.float32)
        id8_rep = torch.zeros((8, 1), device="cuda", dtype=torch.int32)
        out_hyb_rep = bispec_full_moe_forward(
            x_hyb_rep, w13_r3_p1a_coo, w2_id_2048_coo, tw8_rep, id8_rep, coo_mode=2
        )
        for r_i in range(8):
            self.assertAlmostEqual(
                float(out_hyb_rep[r_i, 0].item()), expected_silu2_bf16, places=2
            )
        self.assertEqual(
            _get_repair_scratch(x_hyb_rep.device)[0].tolist(), [0, 0, 0, 0]
        )

        # W2-side cross-split cancellation ("after" and "before" triggering W2 parallel repair).
        w13_w2c = torch.zeros((1, 512, 512), device="cuda", dtype=torch.bfloat16)
        for row_idx in (0, 256, 128, 384, 192, 448):
            w13_w2c[0, row_idx, row_idx % 256] = 1.0
        w13_w2c_coo = pack_bf16_to_8p4_coo(w13_w2c)
        for w2_role, k0_wx, k128_wx, k192_wx in (
            ("after", (1.0, 2.0**14), (-1.0, 2.0**14), (2.0**-32, 2.0**16)),
            ("before", (2.0**-32, 2.0**30), (-1.0, 2.0**14), (1.0, 1.0)),
        ):
            w2_w2c = torch.zeros((1, 512, 256), device="cuda", dtype=torch.bfloat16)
            x_w2c = torch.zeros((1, 512), device="cuda", dtype=torch.bfloat16)
            for k_idx, (w_val, x_val) in (
                (0, k0_wx),
                (128, k128_wx),
                (192, k192_wx),
            ):
                w2_w2c[0, 0, k_idx] = torch.tensor(
                    w_val, dtype=torch.bfloat16, device="cuda"
                )
                x_w2c[0, k_idx] = torch.tensor(
                    x_val, dtype=torch.bfloat16, device="cuda"
                )
            w2_w2c_coo = pack_bf16_to_8p4_coo(w2_w2c)
            expected_w2 = 1.0 if w2_role == "after" else expected_silu1
            for coo_mode in (1, 2):
                out_w2c = bispec_full_moe_forward(
                    x_w2c, w13_w2c_coo, w2_w2c_coo, tw1, id1, coo_mode=coo_mode
                )
                self.assertAlmostEqual(
                    float(out_w2c[0, 0].item()), expected_w2, places=2, msg=w2_role
                )

        # Dynamic Split-K CUDA-graph replay toggling benign <-> CE5 <-> zero.
        w13_sk_cg = torch.zeros((1, 512, 512), device="cuda", dtype=torch.bfloat16)
        for row_idx in (0, 256):
            w13_sk_cg[0, row_idx, 0] = torch.tensor(
                2.0**-32, dtype=torch.bfloat16, device="cuda"
            )
            w13_sk_cg[0, row_idx, 128] = -1.0
            w13_sk_cg[0, row_idx, 256] = 1.0
        w13_sk_cg_coo = pack_bf16_to_8p4_coo(w13_sk_cg)
        x_sk_cg = torch.zeros((1, 512), device="cuda", dtype=torch.bfloat16)
        x_sk_cg[0, 256] = 1.0
        for _ in range(2):
            bispec_full_moe_forward(
                x_sk_cg, w13_sk_cg_coo, w2_id_coo, tw1, id1, coo_mode=2
            )
        torch.cuda.synchronize()
        sk_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(sk_graph):
            sk_graph_out = bispec_full_moe_forward(
                x_sk_cg, w13_sk_cg_coo, w2_id_coo, tw1, id1, coo_mode=2
            )
        sk_graph.replay()
        self.assertAlmostEqual(
            float(sk_graph_out[0, 0].item()), expected_silu1, places=2
        )
        x_sk_cg.zero_()
        x_sk_cg[0, 0] = torch.tensor(2.0**60, dtype=torch.bfloat16, device="cuda")
        x_sk_cg[0, 128] = torch.tensor(2.0**28, dtype=torch.bfloat16, device="cuda")
        x_sk_cg[0, 256] = 1.0
        sk_graph.replay()
        self.assertAlmostEqual(
            float(sk_graph_out[0, 0].item()), expected_silu1, places=2
        )
        x_sk_cg.zero_()
        sk_graph.replay()
        self.assertEqual(float(sk_graph_out[0, 0].item()), 0.0)

        # Simultaneous independent CUDA-graph replays on separate streams with different
        # batch sizes and DISTINCT active-repair expected values must not race on scratch.
        # Pair 2^-32 exceptional weight with 2^90 and 2^58 activations so provisional FP64
        # (-2^58 + r) loses both r=1 and r=2 (yielding 0.0 if repair were skipped).
        x_g1 = torch.zeros((1, 512), device="cuda", dtype=torch.bfloat16)
        x_g1[0, 0] = torch.tensor(2.0**90, dtype=torch.bfloat16, device="cuda")
        x_g1[0, 128] = torch.tensor(2.0**58, dtype=torch.bfloat16, device="cuda")
        x_g1[0, 256] = 1.0
        x_g4 = torch.zeros((4, 512), device="cuda", dtype=torch.bfloat16)
        x_g4[:, 0] = torch.tensor(2.0**90, dtype=torch.bfloat16, device="cuda")
        x_g4[:, 128] = torch.tensor(2.0**58, dtype=torch.bfloat16, device="cuda")
        x_g4[:, 256] = 2.0
        expected_silu2 = float(
            (F.silu(torch.tensor(2.0)) * 2.0).to(torch.bfloat16).item()
        )
        tw4 = torch.ones((4, 1), device="cuda", dtype=torch.float32)
        id4 = torch.zeros((4, 1), device="cuda", dtype=torch.int32)
        for _ in range(2):
            bispec_full_moe_forward(
                x_g1, w13_sk_cg_coo, w2_id_coo, tw1, id1, coo_mode=2
            )
            bispec_full_moe_forward(
                x_g4, w13_sk_cg_coo, w2_id_coo, tw4, id4, coo_mode=2
            )
        torch.cuda.synchronize()
        s1, s2 = torch.cuda.Stream(), torch.cuda.Stream()
        g_m1, g_m4 = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_m1, stream=s1):
            out_g1 = bispec_full_moe_forward(
                x_g1, w13_sk_cg_coo, w2_id_coo, tw1, id1, coo_mode=2
            )
        with torch.cuda.graph(g_m4, stream=s2):
            out_g4 = bispec_full_moe_forward(
                x_g4, w13_sk_cg_coo, w2_id_coo, tw4, id4, coo_mode=2
            )
        torch.cuda.synchronize()
        for pair_i in range(16):
            with torch.cuda.stream(s1):
                g_m1.replay()
            with torch.cuda.stream(s2):
                g_m4.replay()
            torch.cuda.synchronize()
            self.assertAlmostEqual(
                float(out_g1[0, 0].item()),
                expected_silu1,
                places=2,
                msg=f"pair={pair_i}",
            )
            for r_i in range(4):
                self.assertAlmostEqual(
                    float(out_g4[r_i, 0].item()),
                    expected_silu2,
                    places=2,
                    msg=f"pair={pair_i} row={r_i}",
                )

    def test_narrow_moe_output_ownership_and_cuda_graph_replay(self):
        torch.manual_seed(202)
        num_experts, hidden_dim, inter_dim, top_k = 8, 128, 64, 2
        w13 = (
            torch.randn(
                (num_experts, 2 * inter_dim, hidden_dim),
                device="cuda",
                dtype=torch.bfloat16,
            )
            * 0.05
        )
        w2 = (
            torch.randn(
                (num_experts, hidden_dim, inter_dim),
                device="cuda",
                dtype=torch.bfloat16,
            )
            * 0.05
        )
        w13_coo = pack_bf16_to_8p4_coo(w13)
        w2_coo = pack_bf16_to_8p4_coo(w2)
        sm_major = torch.cuda.get_device_capability()[0]
        if torch.version.hip is None and sm_major in (9, 10):
            nar_tma_w1, nar_tma_w2 = _build_narrow_tma_descriptors(
                w13_coo.plane_a, w2_coo.plane_a, num_tokens=8, top_k=top_k
            )
            self.assertIsNotNone(nar_tma_w1)
            self.assertIsNotNone(nar_tma_w2)

        w13_plane_a_bf16 = (
            safe_fp8_e4m3_to_bf16(w13_coo.plane_a).float()
            * w13_coo.scale_row.unsqueeze(-1)
        ).to(torch.bfloat16)
        w2_plane_a_bf16 = (
            safe_fp8_e4m3_to_bf16(w2_coo.plane_a).float()
            * w2_coo.scale_row.unsqueeze(-1)
        ).to(torch.bfloat16)

        x1 = torch.randn((8, hidden_dim), device="cuda", dtype=torch.bfloat16)
        x2 = torch.randn((8, hidden_dim), device="cuda", dtype=torch.bfloat16)
        topk_ids = torch.tensor(
            [[0, 1], [1, 2], [2, 3], [0, 3], [4, 5], [5, 6], [6, 7], [0, 7]],
            device="cuda",
            dtype=torch.int32,
        )
        topk_weights = torch.full((8, top_k), 0.5, device="cuda", dtype=torch.float32)

        # Two consecutive same-shape calls must return distinct tensors without overwriting out1.
        out1 = bispec_narrow_moe_forward(
            x1,
            w13_coo.plane_a,
            w13_coo.scale_row,
            w2_coo.plane_a,
            w2_coo.scale_row,
            topk_weights,
            topk_ids,
            expected_unique_experts=4,
        )
        out1_snapshot = out1.clone()
        out2 = bispec_narrow_moe_forward(
            x2,
            w13_coo.plane_a,
            w13_coo.scale_row,
            w2_coo.plane_a,
            w2_coo.scale_row,
            topk_weights,
            topk_ids,
            expected_unique_experts=4,
        )
        self.assertNotEqual(out1.data_ptr(), out2.data_ptr())
        self.assertTrue(torch.equal(out1, out1_snapshot))

        x = x1.clone()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured_out = bispec_narrow_moe_forward(
                x,
                w13_coo.plane_a,
                w13_coo.scale_row,
                w2_coo.plane_a,
                w2_coo.scale_row,
                topk_weights,
                topk_ids,
                expected_unique_experts=4,
            )

        x.copy_(torch.randn_like(x))
        topk_ids.copy_(
            torch.tensor(
                [[7, 6], [6, 5], [5, 4], [4, 3], [3, 2], [2, 1], [1, 0], [7, 0]],
                device="cuda",
                dtype=torch.int32,
            )
        )
        graph.replay()
        ref = _reference_swiglu_moe(
            x, w13_plane_a_bf16, w2_plane_a_bf16, topk_weights, topk_ids
        )
        torch.testing.assert_close(captured_out, ref, atol=8e-2, rtol=8e-2)

        w8a16_out = bispec_narrow_moe_forward(
            x,
            w13_coo.plane_a,
            w13_coo.scale_row,
            w2_coo.plane_a,
            w2_coo.scale_row,
            topk_weights,
            topk_ids,
            expected_unique_experts=4,
            use_fp8_input_quant=False,
        )
        torch.testing.assert_close(w8a16_out, ref, atol=2e-2, rtol=2e-2)

        # Mismatched projection dims, expert counts, scale dtypes/contiguity, and routing rows
        # must raise ValueError; non-contiguous routing views must work safely (P1-A, P1-K, P1-D).
        with self.assertRaises(ValueError):
            bispec_narrow_moe_forward(
                x,
                w13_coo.plane_a,
                w13_coo.scale_row.to(torch.bfloat16),
                w2_coo.plane_a,
                w2_coo.scale_row,
                topk_weights,
                topk_ids,
            )
        with self.assertRaises(ValueError):
            bispec_narrow_moe_forward(
                x,
                w13_coo.plane_a,
                w13_coo.scale_row.repeat(1, 2)[:, ::2],
                w2_coo.plane_a,
                w2_coo.scale_row,
                topk_weights,
                topk_ids,
            )
        with self.assertRaises(ValueError):
            bispec_narrow_moe_forward(
                x,
                w13_coo.plane_a,
                w13_coo.scale_row.cpu(),
                w2_coo.plane_a,
                w2_coo.scale_row,
                topk_weights,
                topk_ids,
            )
        with self.assertRaises(ValueError):
            bispec_narrow_moe_forward(
                x,
                w13_coo.plane_a,
                w13_coo.scale_row,
                w13_coo.plane_a,
                w13_coo.scale_row,
                topk_weights,
                topk_ids,
            )
        with self.assertRaises(ValueError):
            bispec_narrow_moe_forward(
                x,
                w13_coo.plane_a,
                w13_coo.scale_row,
                w2_coo.plane_a[: num_experts - 1],
                w2_coo.scale_row[: num_experts - 1],
                topk_weights,
                topk_ids,
            )
        with self.assertRaises(ValueError):
            bispec_narrow_moe_forward(
                x[:4],
                w13_coo.plane_a,
                w13_coo.scale_row,
                w2_coo.plane_a,
                w2_coo.scale_row,
                topk_weights,
                topk_ids,
            )
        tw_pad = torch.zeros((8, 4), device="cuda", dtype=torch.float32)
        ids_pad = torch.full((8, 4), -1, device="cuda", dtype=torch.int32)
        tw_pad[:, :2].copy_(topk_weights)
        ids_pad[:, :2].copy_(topk_ids)
        out_nar_view = bispec_narrow_moe_forward(
            x,
            w13_coo.plane_a,
            w13_coo.scale_row,
            w2_coo.plane_a,
            w2_coo.scale_row,
            tw_pad[:, :2],
            ids_pad[:, :2],
            expected_unique_experts=4,
            use_fp8_input_quant=False,
        )
        torch.testing.assert_close(out_nar_view, ref, atol=2e-2, rtol=2e-2)

        # Codex R7 P2-C & P2-E: W8A16 narrow must not overflow post-dot scaling on
        # extreme activations (w_pa=256, scale=2^-8, x=2^121) on both TMA and portable
        # paths, and portable narrow reduction must preserve FP32 cancellation residuals
        # (+1024 * 0.50048828125 - 1024 * 0.49951171875 = 1.0, not 0.0).
        from unittest.mock import patch as _patch_sm80

        w13_w8a16 = torch.zeros((1, 128, 128), device="cuda", dtype=torch.bfloat16)
        w13_w8a16[0, 0, 0] = 1.0
        w13_w8a16[0, 64, 1] = 1.0
        w2_w8a16 = torch.zeros((1, 128, 64), device="cuda", dtype=torch.bfloat16)
        w2_w8a16[0, 0, 0] = 1.0
        c1_ovf = pack_bf16_to_8p4_coo(w13_w8a16)
        c2_ovf = pack_bf16_to_8p4_coo(w2_w8a16)
        x_ovf = torch.zeros((1, 128), device="cuda", dtype=torch.bfloat16)
        x_ovf[0, 0] = torch.tensor(2.0**121, dtype=torch.bfloat16, device="cuda")
        x_ovf[0, 1] = torch.tensor(2.0**-121, dtype=torch.bfloat16, device="cuda")
        tw_ovf = torch.ones((1, 1), device="cuda", dtype=torch.float32)
        id_ovf = torch.zeros((1, 1), device="cuda", dtype=torch.int32)
        out_tma_ovf = bispec_narrow_moe_forward(
            x_ovf,
            c1_ovf.plane_a,
            c1_ovf.scale_row,
            c2_ovf.plane_a,
            c2_ovf.scale_row,
            tw_ovf,
            id_ovf,
            use_fp8_input_quant=False,
        )
        self.assertTrue(bool(torch.isfinite(out_tma_ovf[0, 0]).item()))
        self.assertAlmostEqual(float(out_tma_ovf[0, 0].item()), 1.0, places=2)
        with _patch_sm80(
            "sglang.kernels.ops.moe.bispec_dual_fidelity.is_sm80_or_below",
            return_value=True,
        ):
            out_port_ovf = bispec_narrow_moe_forward(
                x_ovf,
                c1_ovf.plane_a,
                c1_ovf.scale_row,
                c2_ovf.plane_a,
                c2_ovf.scale_row,
                tw_ovf,
                id_ovf,
                use_fp8_input_quant=False,
            )
        self.assertTrue(bool(torch.isfinite(out_port_ovf[0, 0]).item()))
        self.assertAlmostEqual(float(out_port_ovf[0, 0].item()), 1.0, places=2)

        # Codex R8 P2-C: max-scale BF16 weights (256 * 2^120 = 2^128) in BOTH W13
        # and W2 under W8A16 narrow must not overflow pre-dot BF16 restoration:
        # x = 2^-120 -> W13 gate = 256, up = 2^-120 -> ic2 = 2^-112 -> W2 = 65536.
        w13_maxw = torch.zeros((1, 128, 128), device="cuda", dtype=torch.bfloat16)
        w13_maxw[0, 0, 0] = torch.tensor(2.0**127, dtype=torch.bfloat16, device="cuda")
        w13_maxw[0, 64, 0] = 1.0
        w2_maxw = torch.zeros((1, 128, 64), device="cuda", dtype=torch.bfloat16)
        w2_maxw[0, 0, 0] = torch.tensor(2.0**127, dtype=torch.bfloat16, device="cuda")
        c1_maxw = pack_bf16_to_8p4_coo(w13_maxw)
        c2_maxw = pack_bf16_to_8p4_coo(w2_maxw)
        c1_maxw_pa = c1_maxw.plane_a.clone()
        c1_maxw_sc = c1_maxw.scale_row.clone()
        c1_maxw_pa[0, 0, 0] = torch.tensor(
            256.0, device="cuda", dtype=torch.float8_e4m3fn
        )
        c1_maxw_sc[0, 0] = 2.0**120
        c2_maxw_pa = c2_maxw.plane_a.clone()
        c2_maxw_sc = c2_maxw.scale_row.clone()
        c2_maxw_pa[0, 0, 0] = torch.tensor(
            256.0, device="cuda", dtype=torch.float8_e4m3fn
        )
        c2_maxw_sc[0, 0] = 2.0**120
        x_maxw = torch.zeros((1, 128), device="cuda", dtype=torch.bfloat16)
        x_maxw[0, 0] = torch.tensor(2.0**-120, dtype=torch.bfloat16, device="cuda")
        out_maxw_tma = bispec_narrow_moe_forward(
            x_maxw,
            c1_maxw_pa,
            c1_maxw_sc,
            c2_maxw_pa,
            c2_maxw_sc,
            tw_ovf,
            id_ovf,
            use_fp8_input_quant=False,
        )
        self.assertTrue(bool(torch.isfinite(out_maxw_tma[0, 0]).item()))
        self.assertEqual(float(out_maxw_tma[0, 0].item()), 65536.0)
        with _patch_sm80(
            "sglang.kernels.ops.moe.bispec_dual_fidelity.is_sm80_or_below",
            return_value=True,
        ):
            out_maxw_port = bispec_narrow_moe_forward(
                x_maxw,
                c1_maxw_pa,
                c1_maxw_sc,
                c2_maxw_pa,
                c2_maxw_sc,
                tw_ovf,
                id_ovf,
                use_fp8_input_quant=False,
            )
        self.assertTrue(bool(torch.isfinite(out_maxw_port[0, 0]).item()))
        self.assertEqual(float(out_maxw_port[0, 0].item()), 65536.0)

        # Codex R9 P2-C: max-scale W13 gate (256 * 2^120 = 2^128) paired with
        # compensating up (2^-120) must keep FP64 range through SwiGLU -> exact 256.
        c1_p2c_pa = torch.zeros((1, 128, 128), device="cuda", dtype=torch.float8_e4m3fn)
        c1_p2c_sc = torch.ones((1, 128), device="cuda", dtype=torch.float32)
        c1_p2c_pa[0, 0, 0] = torch.tensor(
            256.0, device="cuda", dtype=torch.float8_e4m3fn
        )
        c1_p2c_sc[0, 0] = 2.0**120
        c1_p2c_pa[0, 64, 0] = torch.tensor(
            1.0, device="cuda", dtype=torch.float8_e4m3fn
        )
        c1_p2c_sc[0, 64] = 2.0**-120
        c2_p2c_pa = torch.zeros((1, 128, 64), device="cuda", dtype=torch.float8_e4m3fn)
        c2_p2c_sc = torch.ones((1, 128), device="cuda", dtype=torch.float32)
        c2_p2c_pa[0, 0, 0] = torch.tensor(1.0, device="cuda", dtype=torch.float8_e4m3fn)
        x_one = torch.zeros((1, 128), device="cuda", dtype=torch.bfloat16)
        x_one[0, 0] = 1.0
        for force_port in (False, True):
            ctx = (
                _patch_sm80(
                    "sglang.kernels.ops.moe.bispec_dual_fidelity.is_sm80_or_below",
                    return_value=True,
                )
                if force_port
                else _patch_sm80(
                    "sglang.kernels.ops.moe.bispec_dual_fidelity.is_sm80_or_below",
                    return_value=False,
                )
            )
            with ctx:
                out_p2c = bispec_narrow_moe_forward(
                    x_one,
                    c1_p2c_pa,
                    c1_p2c_sc,
                    c2_p2c_pa,
                    c2_p2c_sc,
                    tw_ovf,
                    id_ovf,
                    use_fp8_input_quant=False,
                )
            self.assertEqual(
                float(out_p2c[0, 0].item()), 256.0, msg=f"port={force_port}"
            )

        # Codex R9 P2-D: W8A16 W2 weight 2^118 with ic2=1024 and tw=0.25 must yield
        # exact 2^126 without overflowing the intermediate 2^128 dot accumulator.
        w13_p2d = torch.zeros((1, 128, 128), device="cuda", dtype=torch.bfloat16)
        w13_p2d[0, 0, 0] = 32.0
        w13_p2d[0, 64, 0] = 32.0
        w2_p2d = torch.zeros((1, 128, 64), device="cuda", dtype=torch.bfloat16)
        w2_p2d[0, 0, 0] = torch.tensor(2.0**118, device="cuda", dtype=torch.bfloat16)
        c1_p2d = pack_bf16_to_8p4_coo(w13_p2d)
        c2_p2d = pack_bf16_to_8p4_coo(w2_p2d)
        tw_qtr = torch.tensor([[0.25]], device="cuda", dtype=torch.float32)
        for force_port in (False, True):
            ctx = (
                _patch_sm80(
                    "sglang.kernels.ops.moe.bispec_dual_fidelity.is_sm80_or_below",
                    return_value=True,
                )
                if force_port
                else _patch_sm80(
                    "sglang.kernels.ops.moe.bispec_dual_fidelity.is_sm80_or_below",
                    return_value=False,
                )
            )
            with ctx:
                out_p2d = bispec_narrow_moe_forward(
                    x_one,
                    c1_p2d.plane_a,
                    c1_p2d.scale_row,
                    c2_p2d.plane_a,
                    c2_p2d.scale_row,
                    tw_qtr,
                    id_ovf,
                    use_fp8_input_quant=False,
                )
            self.assertEqual(
                float(out_p2d[0, 0].item()), float(2.0**126), msg=f"port={force_port}"
            )

        # Codex R9 P2-E: zero-weight placeholder expert with overflowing W13 activation
        # (2^70 * 2^70 -> +Inf) must contribute exact 0.0 (never Inf * 0 = NaN), and
        # portable narrow W2 must zero -1 sentinel rows even if has_dropped_slots=False.
        w13_p2e = torch.zeros((2, 128, 128), device="cuda", dtype=torch.bfloat16)
        w13_p2e[0, 0, 0] = torch.tensor(2.0**70, device="cuda", dtype=torch.bfloat16)
        w13_p2e[0, 64, 0] = torch.tensor(2.0**70, device="cuda", dtype=torch.bfloat16)
        w13_p2e[1, 0, 0] = 2.0
        w13_p2e[1, 64, 0] = 2.0
        w2_p2e = torch.zeros((2, 128, 64), device="cuda", dtype=torch.bfloat16)
        w2_p2e[0, 0, 0] = 1.0
        w2_p2e[1, 0, 0] = 1.0
        c1_p2e = pack_bf16_to_8p4_coo(w13_p2e)
        c2_p2e = pack_bf16_to_8p4_coo(w2_p2e)
        tw_p2e = torch.tensor([[1.0, 0.0]], device="cuda", dtype=torch.float32)
        id_p2e = torch.tensor([[1, 0]], device="cuda", dtype=torch.int32)
        exp_p2e = float((2.0 * torch.sigmoid(torch.tensor(2.0)) * 2.0).item())
        for use_q in (False, True):
            for no_tma in (False, True):
                ctx = (
                    _patch_sm80(
                        "sglang.kernels.ops.moe.bispec_dual_fidelity._build_narrow_tma_descriptors",
                        return_value=(None, None),
                    )
                    if no_tma
                    else _patch_sm80(
                        "sglang.kernels.ops.moe.bispec_dual_fidelity.is_sm80_or_below",
                        return_value=False,
                    )
                )
                with ctx:
                    out_p2e = bispec_narrow_moe_forward(
                        x_one,
                        c1_p2e.plane_a,
                        c1_p2e.scale_row,
                        c2_p2e.plane_a,
                        c2_p2e.scale_row,
                        tw_p2e,
                        id_p2e,
                        use_fp8_input_quant=use_q,
                    )
                self.assertTrue(
                    bool(torch.isfinite(out_p2e).all().item()),
                    msg=f"use_q={use_q} no_tma={no_tma}",
                )
                self.assertAlmostEqual(
                    float(out_p2e[0, 0].item()),
                    exp_p2e,
                    delta=0.1,
                    msg=f"use_q={use_q} no_tma={no_tma}",
                )
        with _patch_sm80(
            "sglang.kernels.ops.moe.bispec_dual_fidelity.is_sm80_or_below",
            return_value=True,
        ):
            out_drop_hint = bispec_narrow_moe_forward(
                x_one,
                c1_p2e.plane_a,
                c1_p2e.scale_row,
                c2_p2e.plane_a,
                c2_p2e.scale_row,
                torch.tensor([[0.0, 0.0]], device="cuda", dtype=torch.float32),
                torch.tensor([[-1, -1]], device="cuda", dtype=torch.int32),
                use_fp8_input_quant=False,
                has_dropped_slots=False,
            )
        self.assertEqual(float(out_drop_hint.abs().max().item()), 0.0)

        # Codex R9 P2-F: narrow W2 combines tw * routed_scaling_factor in FP64 so
        # proj=2^120, tw=2^-100, routed_scale=2^-60 yields 2^-40 (not 0.0).
        w2_p2f = torch.zeros((1, 128, 64), device="cuda", dtype=torch.bfloat16)
        w2_p2f[0, 0, 0] = torch.tensor(2.0**110, device="cuda", dtype=torch.bfloat16)
        c2_p2f = pack_bf16_to_8p4_coo(w2_p2f)
        tw_p2f = torch.tensor([[2.0**-100]], device="cuda", dtype=torch.float32)
        for use_q in (False, True):
            for no_tma in (False, True):
                ctx = (
                    _patch_sm80(
                        "sglang.kernels.ops.moe.bispec_dual_fidelity._build_narrow_tma_descriptors",
                        return_value=(None, None),
                    )
                    if no_tma
                    else _patch_sm80(
                        "sglang.kernels.ops.moe.bispec_dual_fidelity.is_sm80_or_below",
                        return_value=False,
                    )
                )
                with ctx:
                    out_p2f = bispec_narrow_moe_forward(
                        x_one,
                        c1_p2d.plane_a,
                        c1_p2d.scale_row,
                        c2_p2f.plane_a,
                        c2_p2f.scale_row,
                        tw_p2f,
                        id_ovf,
                        use_fp8_input_quant=use_q,
                        routed_scaling_factor=float(2.0**-60),
                    )
                self.assertAlmostEqual(
                    float(out_p2f[0, 0].item()),
                    float(2.0**-40),
                    delta=float(2.0**-45),
                    msg=f"use_q={use_q} no_tma={no_tma}",
                )

        # Codex R10 P2-G (narrow): accepted float64 topk_weights widen directly to
        # FP64 so proj=2^120, tw=float64(2^-160), routed_scale=2^60 -> 2^20.
        tw_f64_narrow = torch.tensor([[2.0**-160]], device="cuda", dtype=torch.float64)
        for use_q in (False, True):
            for no_tma in (False, True):
                ctx = (
                    _patch_sm80(
                        "sglang.kernels.ops.moe.bispec_dual_fidelity._build_narrow_tma_descriptors",
                        return_value=(None, None),
                    )
                    if no_tma
                    else _patch_sm80(
                        "sglang.kernels.ops.moe.bispec_dual_fidelity.is_sm80_or_below",
                        return_value=False,
                    )
                )
                with ctx:
                    out_f64_n = bispec_narrow_moe_forward(
                        x_one,
                        c1_p2d.plane_a,
                        c1_p2d.scale_row,
                        c2_p2f.plane_a,
                        c2_p2f.scale_row,
                        tw_f64_narrow,
                        id_ovf,
                        use_fp8_input_quant=use_q,
                        routed_scaling_factor=float(2.0**60),
                    )
                self.assertAlmostEqual(
                    float(out_f64_n[0, 0].item()),
                    float(2.0**20),
                    delta=float(2.0**15),
                    msg=f"use_q={use_q} no_tma={no_tma}",
                )

        # Codex R9 P2-H: Triton FP8 quant fallback (triggered by 2-byte storage offset)
        # must quantize tiny finite rows (2^-60) without a 1e-12 floor erasing them.
        w13_p2h = torch.zeros((1, 128, 128), device="cuda", dtype=torch.bfloat16)
        w13_p2h[0, 0, 0] = torch.tensor(2.0**65, device="cuda", dtype=torch.bfloat16)
        w13_p2h[0, 64, 0] = torch.tensor(2.0**65, device="cuda", dtype=torch.bfloat16)
        w2_p2h = torch.zeros((1, 128, 64), device="cuda", dtype=torch.bfloat16)
        w2_p2h[0, 0, 0] = 1.0
        c1_p2h = pack_bf16_to_8p4_coo(w13_p2h)
        c2_p2h = pack_bf16_to_8p4_coo(w2_p2h)
        x_pad_p2h = torch.zeros((1, 130), device="cuda", dtype=torch.bfloat16)
        x_unaligned_p2h = x_pad_p2h[:, 1:129]
        self.assertTrue(x_unaligned_p2h.is_contiguous())
        self.assertNotEqual(x_unaligned_p2h.data_ptr() % 8, 0)
        x_unaligned_p2h[0, 0] = torch.tensor(
            2.0**-60, device="cuda", dtype=torch.bfloat16
        )
        out_p2h = bispec_narrow_moe_forward(
            x_unaligned_p2h,
            c1_p2h.plane_a,
            c1_p2h.scale_row,
            c2_p2h.plane_a,
            c2_p2h.scale_row,
            tw_ovf,
            id_ovf,
            use_fp8_input_quant=True,
        )
        self.assertAlmostEqual(float(out_p2h[0, 0].item()), 1024.0, delta=16.0)

        # Codex R8 P2-D: native FP8 zero dots with huge activation & weight scales
        # (2^100 * 2^92 > FP32 max) in BOTH W13 (row 1) AND W2 (row 0, with ic2[0]=2^100)
        # must return exact 0.0 (never 0 * Inf = NaN) on both TMA and portable paths.
        w13_zdot = torch.zeros((1, 128, 128), device="cuda", dtype=torch.bfloat16)
        w13_zdot[0, 0, 0] = 1.0
        w13_zdot[0, 64, 0] = torch.tensor(
            2.0**-100, dtype=torch.bfloat16, device="cuda"
        )
        w13_zdot[0, 1, 1] = torch.tensor(2.0**100, dtype=torch.bfloat16, device="cuda")
        w13_zdot[0, 65, 1] = torch.tensor(2.0**100, dtype=torch.bfloat16, device="cuda")
        w2_zdot = torch.zeros((1, 128, 64), device="cuda", dtype=torch.bfloat16)
        w2_zdot[0, 0, 1] = torch.tensor(2.0**100, dtype=torch.bfloat16, device="cuda")
        w2_zdot[0, 1, 0] = torch.tensor(2.0**-100, dtype=torch.bfloat16, device="cuda")
        c1_zdot = pack_bf16_to_8p4_coo(w13_zdot)
        c2_zdot = pack_bf16_to_8p4_coo(w2_zdot)
        x_zdot = torch.zeros((1, 128), device="cuda", dtype=torch.bfloat16)
        x_zdot[0, 0] = torch.tensor(2.0**100, dtype=torch.bfloat16, device="cuda")
        out_zdot_tma = bispec_narrow_moe_forward(
            x_zdot,
            c1_zdot.plane_a,
            c1_zdot.scale_row,
            c2_zdot.plane_a,
            c2_zdot.scale_row,
            tw_ovf,
            id_ovf,
            use_fp8_input_quant=True,
        )
        self.assertTrue(bool(torch.isfinite(out_zdot_tma).all().item()))
        self.assertEqual(float(out_zdot_tma[0, 0].item()), 0.0)
        self.assertAlmostEqual(float(out_zdot_tma[0, 1].item()), 1.0, places=2)
        with _patch_sm80(
            "sglang.kernels.ops.moe.bispec_dual_fidelity._build_narrow_tma_descriptors",
            return_value=(None, None),
        ):
            out_zdot_port = bispec_narrow_moe_forward(
                x_zdot,
                c1_zdot.plane_a,
                c1_zdot.scale_row,
                c2_zdot.plane_a,
                c2_zdot.scale_row,
                tw_ovf,
                id_ovf,
                use_fp8_input_quant=True,
            )
        self.assertTrue(bool(torch.isfinite(out_zdot_port).all().item()))
        self.assertEqual(float(out_zdot_port[0, 0].item()), 0.0)
        self.assertAlmostEqual(float(out_zdot_port[0, 1].item()), 1.0, places=2)

        w13_res = torch.zeros((2, 128, 128), device="cuda", dtype=torch.bfloat16)
        w13_res[0, 0, 0] = 32.0
        w13_res[0, 64, 0] = 32.0
        w13_res[1, 0, 0] = 32.0
        w13_res[1, 64, 0] = 32.0
        w2_res = torch.zeros((2, 128, 64), device="cuda", dtype=torch.bfloat16)
        w2_res[0, 0, 0] = 1.0
        w2_res[1, 0, 0] = -1.0
        c1_res = pack_bf16_to_8p4_coo(w13_res)
        c2_res = pack_bf16_to_8p4_coo(w2_res)
        x_res = torch.zeros((1, 128), device="cuda", dtype=torch.bfloat16)
        x_res[0, 0] = 1.0
        tw_res = torch.tensor(
            [[0.50048828125, 0.49951171875]], device="cuda", dtype=torch.float32
        )
        id_res = torch.tensor([[0, 1]], device="cuda", dtype=torch.int32)
        with _patch_sm80(
            "sglang.kernels.ops.moe.bispec_dual_fidelity.is_sm80_or_below",
            return_value=True,
        ):
            out_port_res = bispec_narrow_moe_forward(
                x_res,
                c1_res.plane_a,
                c1_res.scale_row,
                c2_res.plane_a,
                c2_res.scale_row,
                tw_res,
                id_res,
                use_fp8_input_quant=False,
            )
        self.assertAlmostEqual(float(out_port_res[0, 0].item()), 1.0, places=2)

        # Active-slot slicing (k_active < top_k), dropped (-1) slots, and portable <SM90 fallback.
        ids_drop = torch.tensor(
            [[0, 1, 2, 3], [4, -1, 5, 6], [-1, -1, 0, 1], [2, 3, -1, -1]],
            device="cuda",
            dtype=torch.int32,
        )
        tw_drop = torch.tensor(
            [
                [0.6, 0.4, 0.0, 0.0],
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 0.0, 0.5, 0.5],
                [0.3, 0.7, 0.0, 0.0],
            ],
            device="cuda",
            dtype=torch.float32,
        )
        x_drop = x[:4].contiguous()
        ref_ka2 = _reference_swiglu_moe(
            x_drop,
            w13_plane_a_bf16,
            w2_plane_a_bf16,
            tw_drop[:, :2],
            ids_drop[:, :2],
        )
        out_ka2_tma = bispec_narrow_moe_forward(
            x_drop,
            w13_coo.plane_a,
            w13_coo.scale_row,
            w2_coo.plane_a,
            w2_coo.scale_row,
            tw_drop,
            ids_drop,
            expected_unique_experts=4,
            use_fp8_input_quant=False,
            has_dropped_slots=True,
            k_active=2,
        )
        torch.testing.assert_close(out_ka2_tma, ref_ka2, atol=2e-2, rtol=2e-2)
        self.assertEqual(float(out_ka2_tma[2].abs().max().item()), 0.0)

        with _patch_sm80(
            "sglang.kernels.ops.moe.bispec_dual_fidelity.is_sm80_or_below",
            return_value=True,
        ):
            out_ka2_port = bispec_narrow_moe_forward(
                x_drop,
                w13_coo.plane_a,
                w13_coo.scale_row,
                w2_coo.plane_a,
                w2_coo.scale_row,
                tw_drop,
                ids_drop,
                expected_unique_experts=4,
                use_fp8_input_quant=False,
                has_dropped_slots=True,
                k_active=2,
            )
        torch.testing.assert_close(out_ka2_port, ref_ka2, atol=2e-2, rtol=2e-2)
        self.assertEqual(float(out_ka2_port[2].abs().max().item()), 0.0)

        warmup_bispec_moe_kernels(
            w13_coo,
            w2_coo,
            top_k=2,
            full_m_buckets=(4,),
            narrow_m_buckets=(4,),
            include_narrow=True,
        )

        # Narrow TMA descriptors must not retain global strong references to plane_a.
        tmp_w1 = torch.randn((2, 128, 128), device="cuda", dtype=torch.bfloat16) * 0.05
        tmp_w2 = torch.randn((2, 128, 64), device="cuda", dtype=torch.bfloat16) * 0.05
        tmp_c1 = pack_bf16_to_8p4_coo(tmp_w1)
        tmp_c2 = pack_bf16_to_8p4_coo(tmp_w2)
        pa_ref = weakref.ref(tmp_c1.plane_a)
        _ = bispec_narrow_moe_forward(
            x_drop,
            tmp_c1.plane_a,
            tmp_c1.scale_row,
            tmp_c2.plane_a,
            tmp_c2.scale_row,
            tw_drop[:, :2].contiguous(),
            torch.zeros((4, 2), device="cuda", dtype=torch.int32),
            expected_unique_experts=2,
        )
        del tmp_w1, tmp_w2, tmp_c1, tmp_c2
        gc.collect()
        self.assertIsNone(pa_ref())

    def test_survival_route_sparse_demand_budget_and_determinism(self):
        # Sparse demand case: E=8, anchors={0, 1}, positive candidates={2, 3}, budget=6.
        sparse_logits = torch.tensor(
            [
                [10.0, 9.0, -50.0, -50.0, -50.0, -50.0, -50.0, -50.0],
                [-50.0, -50.0, 8.0, 7.0, -50.0, -50.0, -50.0, -50.0],
            ],
            device="cuda",
            dtype=torch.bfloat16,
        )
        pool_sparse = torch.zeros((8,), device="cuda", dtype=torch.int32)
        bispec_survival_route(
            sparse_logits,
            node_weights=torch.tensor([1.0, 0.8], device="cuda", dtype=torch.float32),
            exact_mask=torch.tensor([1, 0], device="cuda", dtype=torch.int32),
            pool_mask_buf=pool_sparse,
            demand_buf=torch.zeros((8,), device="cuda", dtype=torch.int64),
            c_orig_buf=torch.zeros((2,), device="cuda", dtype=torch.float32),
            target_budget=6,
            top_k=2,
            renormalize=True,
            scoring_func="softmax",
        )
        # Both anchors {0, 1} and both positive-demand candidates {2, 3} must be admitted.
        self.assertEqual(pool_sparse[:4].tolist(), [1, 1, 1, 1])
        self.assertEqual(pool_sparse[4:].tolist(), [0, 0, 0, 0])

        # Underflow regression: row 1's global dominant experts {4, 5} (logit=100.0) are
        # excluded by target_budget=2 (anchored at {0, 1}), yet in-pool routing on {0, 1}
        # with logits [1.0, 0.0] must preserve exact in-pool ranking and sum to 1.0.
        underflow_logits = torch.tensor(
            [
                [10.0, 9.0, -50.0, -50.0, -50.0, -50.0, -50.0, -50.0],
                [1.0, 0.0, -50.0, -50.0, 100.0, 99.0, -50.0, -50.0],
            ],
            device="cuda",
            dtype=torch.bfloat16,
        )
        uf_w, uf_ids = bispec_survival_route(
            underflow_logits,
            node_weights=torch.tensor([1.0, 1.0], device="cuda", dtype=torch.float32),
            exact_mask=torch.tensor([1, 0], device="cuda", dtype=torch.int32),
            pool_mask_buf=torch.zeros((8,), device="cuda", dtype=torch.int32),
            demand_buf=torch.zeros((8,), device="cuda", dtype=torch.int64),
            c_orig_buf=torch.zeros((2,), device="cuda", dtype=torch.float32),
            target_budget=2,
            top_k=2,
            renormalize=True,
            scoring_func="softmax",
        )
        self.assertEqual(uf_ids[1].tolist(), [0, 1])
        self.assertAlmostEqual(float(uf_w[1].sum().item()), 1.0, places=4)
        self.assertGreater(float(uf_w[1, 0].item()), 0.72)

        # Tiny positive sigmoid normalization regression: E=2, top_k=1, budget=1, anchor keeps
        # expert 0 while row 1 has logits [-60.0, 1.0] (sigmoid(-60) ~= 8.76e-27 > 0).
        sig_logits = torch.tensor(
            [[5.0, -5.0], [-60.0, 1.0]], device="cuda", dtype=torch.bfloat16
        )
        sig_w, sig_ids = bispec_survival_route(
            sig_logits,
            node_weights=torch.tensor([1.0, 1.0], device="cuda", dtype=torch.float32),
            exact_mask=torch.tensor([1, 0], device="cuda", dtype=torch.int32),
            pool_mask_buf=torch.zeros((2,), device="cuda", dtype=torch.int32),
            demand_buf=torch.zeros((2,), device="cuda", dtype=torch.int64),
            c_orig_buf=torch.zeros((2,), device="cuda", dtype=torch.float32),
            target_budget=1,
            top_k=1,
            renormalize=True,
            scoring_func="sigmoid",
        )
        self.assertEqual(sig_ids[1].tolist(), [0])
        self.assertAlmostEqual(float(sig_w[1, 0].item()), 1.0, places=5)

        # Tiny sigmoid demand voting regression: E=3, top_k=1, budget=2, anchor selects
        # expert 0 while non-anchor row 1 has [-70.0, -60.0, -70.0] -> expert 1 must get
        # a positive Q18 vote and enter pool_mask=[1, 1, 0].
        vote_pool = torch.zeros((3,), device="cuda", dtype=torch.int32)
        bispec_survival_route(
            torch.tensor(
                [[5.0, -5.0, -5.0], [-70.0, -60.0, -70.0]],
                device="cuda",
                dtype=torch.bfloat16,
            ),
            node_weights=torch.tensor([1.0, 1.0], device="cuda", dtype=torch.float32),
            exact_mask=torch.tensor([1, 0], device="cuda", dtype=torch.int32),
            pool_mask_buf=vote_pool,
            demand_buf=torch.zeros((3,), device="cuda", dtype=torch.int64),
            c_orig_buf=torch.zeros((2,), device="cuda", dtype=torch.float32),
            target_budget=2,
            top_k=1,
            renormalize=True,
            scoring_func="sigmoid",
        )
        self.assertEqual(vote_pool.tolist(), [1, 1, 0])

        torch.manual_seed(303)
        num_tokens, num_experts, top_k, target_budget = 16, 64, 4, 12
        router_logits = torch.randn(
            (num_tokens, num_experts), device="cuda", dtype=torch.bfloat16
        )
        node_weights = torch.linspace(
            1.0, 0.25, steps=num_tokens, device="cuda", dtype=torch.float32
        )
        exact_mask = torch.zeros((num_tokens,), device="cuda", dtype=torch.int32)
        exact_mask[0] = 1
        exact_mask[8] = 1

        pool_mask = torch.zeros((num_experts,), device="cuda", dtype=torch.int32)
        demand_i64 = torch.zeros((num_experts,), device="cuda", dtype=torch.int64)
        c_orig = torch.zeros((num_tokens,), device="cuda", dtype=torch.float32)

        weights_a, ids_a = bispec_survival_route(
            router_logits,
            node_weights=node_weights,
            exact_mask=exact_mask,
            pool_mask_buf=pool_mask,
            demand_buf=demand_i64,
            c_orig_buf=c_orig,
            target_budget=target_budget,
            top_k=top_k,
            renormalize=True,
            scoring_func="softmax",
        )
        unique_experts = set(ids_a.flatten().tolist())
        self.assertLessEqual(len(unique_experts), target_budget)
        torch.testing.assert_close(
            weights_a.sum(dim=-1),
            torch.ones((num_tokens,), device="cuda", dtype=torch.float32),
            atol=1e-4,
            rtol=1e-4,
        )

        perm = torch.randperm(num_tokens, device="cuda")
        pool_mask_perm = torch.zeros_like(pool_mask)
        bispec_survival_route(
            router_logits[perm],
            node_weights=node_weights[perm],
            exact_mask=exact_mask[perm],
            pool_mask_buf=pool_mask_perm,
            demand_buf=torch.zeros_like(demand_i64),
            c_orig_buf=torch.zeros_like(c_orig),
            target_budget=target_budget,
            top_k=top_k,
            renormalize=True,
            scoring_func="softmax",
        )
        self.assertTrue(torch.equal(pool_mask, pool_mask_perm))

        # Preallocated output buffers + exact lowest-index tie-breaking under bitonic sort.
        tie_logits = torch.zeros((2, 16), device="cuda", dtype=torch.bfloat16)
        pre_w = torch.empty((2, 4), device="cuda", dtype=torch.float32)
        pre_ids = torch.empty((2, 4), device="cuda", dtype=torch.int32)
        ret_w, ret_ids = bispec_survival_route(
            tie_logits,
            node_weights=torch.ones((2,), device="cuda", dtype=torch.float32),
            exact_mask=torch.tensor([1, 0], device="cuda", dtype=torch.int32),
            pool_mask_buf=torch.zeros((16,), device="cuda", dtype=torch.int32),
            demand_buf=torch.zeros((16,), device="cuda", dtype=torch.int64),
            c_orig_buf=torch.zeros((2,), device="cuda", dtype=torch.float32),
            target_budget=4,
            top_k=4,
            renormalize=True,
            scoring_func="softmax",
            out_weights=pre_w,
            out_ids=pre_ids,
        )
        self.assertIs(ret_w, pre_w)
        self.assertIs(ret_ids, pre_ids)
        self.assertEqual(ret_ids[0].tolist(), [0, 1, 2, 3])
        self.assertEqual(ret_ids[1].tolist(), [0, 1, 2, 3])
        torch.testing.assert_close(
            ret_w, torch.full((2, 4), 0.25, device="cuda", dtype=torch.float32)
        )

        # Pass 3 raw-logit ordering: [0.0, 2^-30, -10.0] rounds to identical FP32 softmax
        # probs for experts 0 and 1, yet must still pick expert 1 over expert 0.
        tiny_gap_logits = torch.tensor(
            [[10.0, 9.0, -10.0, -10.0], [0.0, 2.0**-30, -10.0, -10.0]],
            device="cuda",
            dtype=torch.float32,
        )
        _, tiny_ids = bispec_survival_route(
            tiny_gap_logits,
            node_weights=torch.ones((2,), device="cuda", dtype=torch.float32),
            exact_mask=torch.tensor([1, 0], device="cuda", dtype=torch.int32),
            pool_mask_buf=torch.zeros((4,), device="cuda", dtype=torch.int32),
            demand_buf=torch.zeros((4,), device="cuda", dtype=torch.int64),
            c_orig_buf=torch.zeros((2,), device="cuda", dtype=torch.float32),
            target_budget=2,
            top_k=2,
            k_active=1,
            renormalize=True,
            scoring_func="softmax",
        )
        self.assertEqual(int(tiny_ids[1, 0].item()), 1)

        # Oversized contiguous [M+1, top_k] buffers must return only the active [:M]
        # slice (leaving trailing rows untouched) so MoE consumers never see extra rows.
        over_w = torch.full((3, 4), -7.0, device="cuda", dtype=torch.float32)
        over_ids = torch.full((3, 4), 99, device="cuda", dtype=torch.int32)
        act_w, act_ids = bispec_survival_route(
            tie_logits,
            node_weights=torch.ones((2,), device="cuda", dtype=torch.float32),
            exact_mask=torch.tensor([1, 0], device="cuda", dtype=torch.int32),
            pool_mask_buf=torch.zeros((16,), device="cuda", dtype=torch.int32),
            demand_buf=torch.zeros((16,), device="cuda", dtype=torch.int64),
            c_orig_buf=torch.zeros((2,), device="cuda", dtype=torch.float32),
            target_budget=4,
            top_k=4,
            renormalize=True,
            scoring_func="softmax",
            out_weights=over_w,
            out_ids=over_ids,
        )
        self.assertEqual(tuple(act_w.shape), (2, 4))
        self.assertEqual(tuple(act_ids.shape), (2, 4))
        self.assertTrue(act_w.is_contiguous())
        self.assertTrue(act_ids.is_contiguous())
        self.assertEqual(over_ids[2].tolist(), [99, 99, 99, 99])
        self.assertEqual(over_w[2].tolist(), [-7.0, -7.0, -7.0, -7.0])

        # Biased routing with large negative finite correction_bias (-2e9) on E=3 (not power
        # of two) must never select nonexistent padded expert id >= E (Codex R3 P1-I).
        neg_bias_logits = torch.zeros((2, 3), device="cuda", dtype=torch.float32)
        for bias_vals, expected_exp in (
            ([-2e9, -2e9, -2e9], 0),
            ([-2e9, -2e9 + 1024.0, -2e9], 1),
        ):
            neg_bias = torch.tensor(bias_vals, device="cuda", dtype=torch.float32)
            neg_w, neg_ids = bispec_survival_route(
                neg_bias_logits,
                node_weights=torch.ones((2,), device="cuda", dtype=torch.float32),
                exact_mask=torch.tensor([1, 0], device="cuda", dtype=torch.int32),
                pool_mask_buf=torch.zeros((3,), device="cuda", dtype=torch.int32),
                demand_buf=torch.zeros((3,), device="cuda", dtype=torch.int64),
                c_orig_buf=torch.zeros((2,), device="cuda", dtype=torch.float32),
                target_budget=2,
                top_k=1,
                renormalize=True,
                scoring_func="sigmoid",
                correction_bias=neg_bias,
            )
            self.assertEqual(neg_ids.tolist(), [[expected_exp], [expected_exp]])
            torch.testing.assert_close(
                neg_w, torch.ones((2, 1), device="cuda", dtype=torch.float32)
            )

        # Exact sigmoid renormalize=True must normalize tiny positive mass (logit -60)
        # to 1.0 instead of dividing by a 1e-20 floor (Codex R3 P2-U).
        tiny_sig_logits = torch.tensor(
            [[-60.0, -80.0, -80.0]], device="cuda", dtype=torch.float32
        )
        sig_w, sig_ids = bispec_survival_route(
            tiny_sig_logits,
            node_weights=torch.ones((1,), device="cuda", dtype=torch.float32),
            exact_mask=torch.tensor([1], device="cuda", dtype=torch.int32),
            pool_mask_buf=torch.zeros((3,), device="cuda", dtype=torch.int32),
            demand_buf=torch.zeros((3,), device="cuda", dtype=torch.int64),
            c_orig_buf=torch.zeros((1,), device="cuda", dtype=torch.float32),
            target_budget=1,
            top_k=1,
            renormalize=True,
            scoring_func="sigmoid",
        )
        self.assertEqual(sig_ids.tolist(), [[0]])
        torch.testing.assert_close(
            sig_w, torch.ones((1, 1), device="cuda", dtype=torch.float32)
        )

        # Complete FP32 sigmoid underflow (logits <= -200, c_orig == 0) must still
        # normalize to unit mass on exact rows and cast active demand votes on
        # non-anchor rows (Codex R6 P2-C).
        underflow_logits = torch.tensor(
            [[-200.0, -201.0, -300.0], [-201.0, -200.0, -300.0]],
            device="cuda",
            dtype=torch.float32,
        )
        uf_w, uf_ids = bispec_survival_route(
            underflow_logits,
            node_weights=torch.ones((2,), device="cuda", dtype=torch.float32),
            exact_mask=torch.tensor([1, 0], device="cuda", dtype=torch.int32),
            pool_mask_buf=torch.zeros((3,), device="cuda", dtype=torch.int32),
            demand_buf=torch.zeros((3,), device="cuda", dtype=torch.int64),
            c_orig_buf=torch.zeros((2,), device="cuda", dtype=torch.float32),
            target_budget=2,
            top_k=1,
            renormalize=True,
            scoring_func="sigmoid",
        )
        self.assertEqual(uf_ids.tolist(), [[0], [1]])
        torch.testing.assert_close(
            uf_w, torch.ones((2, 1), device="cuda", dtype=torch.float32)
        )
        uf_w2, uf_ids2 = bispec_survival_route(
            underflow_logits,
            node_weights=torch.ones((2,), device="cuda", dtype=torch.float32),
            exact_mask=torch.tensor([1, 0], device="cuda", dtype=torch.int32),
            pool_mask_buf=torch.zeros((3,), device="cuda", dtype=torch.int32),
            demand_buf=torch.zeros((3,), device="cuda", dtype=torch.int64),
            c_orig_buf=torch.zeros((2,), device="cuda", dtype=torch.float32),
            target_budget=2,
            top_k=2,
            renormalize=True,
            scoring_func="sigmoid",
        )
        self.assertEqual(uf_ids2.tolist(), [[0, 1], [1, 0]])
        exp_uf_hi = float(torch.sigmoid(torch.tensor(1.0)).item())
        exp_uf_lo = 1.0 - exp_uf_hi
        torch.testing.assert_close(
            uf_w2,
            torch.tensor(
                [[exp_uf_hi, exp_uf_lo], [exp_uf_hi, exp_uf_lo]],
                device="cuda",
                dtype=torch.float32,
            ),
            atol=1e-5,
            rtol=1e-5,
        )

        # Partial FP32 sigmoid underflow ([-87, -89], Codex R7 P2-A) must normalize via
        # log-sigmoid to [0.8808, 0.1192] (not [1.0, 0.0]) and preserve Q18 demand voting
        # even when no exact row pre-populates the pool.
        part_uf_logits = torch.tensor(
            [[-87.0, -89.0, -300.0], [-87.0, -89.0, -300.0]],
            device="cuda",
            dtype=torch.float32,
        )
        puf_pool = torch.zeros((3,), device="cuda", dtype=torch.int32)
        puf_w, puf_ids = bispec_survival_route(
            part_uf_logits,
            node_weights=torch.ones((2,), device="cuda", dtype=torch.float32),
            exact_mask=torch.tensor([0, 0], device="cuda", dtype=torch.int32),
            pool_mask_buf=puf_pool,
            demand_buf=torch.zeros((3,), device="cuda", dtype=torch.int64),
            c_orig_buf=torch.zeros((2,), device="cuda", dtype=torch.float32),
            target_budget=2,
            top_k=2,
            renormalize=True,
            scoring_func="sigmoid",
        )
        self.assertEqual(puf_pool.tolist(), [1, 1, 0])
        self.assertEqual(puf_ids.tolist(), [[0, 1], [0, 1]])
        exp_puf_hi = float(torch.sigmoid(torch.tensor(2.0)).item())
        exp_puf_lo = 1.0 - exp_puf_hi
        torch.testing.assert_close(
            puf_w,
            torch.tensor(
                [[exp_puf_hi, exp_puf_lo], [exp_puf_hi, exp_puf_lo]],
                device="cuda",
                dtype=torch.float32,
            ),
            atol=1e-5,
            rtol=1e-5,
        )
        puf_exact_w, puf_exact_ids = bispec_survival_route(
            part_uf_logits[:1],
            node_weights=torch.ones((1,), device="cuda", dtype=torch.float32),
            exact_mask=torch.tensor([1], device="cuda", dtype=torch.int32),
            pool_mask_buf=torch.zeros((3,), device="cuda", dtype=torch.int32),
            demand_buf=torch.zeros((3,), device="cuda", dtype=torch.int64),
            c_orig_buf=torch.zeros((1,), device="cuda", dtype=torch.float32),
            target_budget=2,
            top_k=2,
            renormalize=True,
            scoring_func="sigmoid",
        )
        self.assertEqual(puf_exact_ids.tolist(), [[0, 1]])
        torch.testing.assert_close(
            puf_exact_w,
            torch.tensor(
                [[exp_puf_hi, exp_puf_lo]], device="cuda", dtype=torch.float32
            ),
            atol=1e-5,
            rtol=1e-5,
        )

        # Codex R8 P1-A: when fewer than top_k experts enter the pool under
        # DROP_INACTIVE=False, placeholder ID 0 must receive weight 0.0 (never 2/3).
        excl_logits = torch.tensor(
            [[10.0, 0.0, -20.0]], device="cuda", dtype=torch.float32
        )
        excl_pool = torch.zeros((3,), device="cuda", dtype=torch.int32)
        excl_w, excl_ids = bispec_survival_route(
            excl_logits,
            node_weights=torch.ones((1,), device="cuda", dtype=torch.float32),
            exact_mask=torch.tensor([0], device="cuda", dtype=torch.int32),
            pool_mask_buf=excl_pool,
            demand_buf=torch.zeros((3,), device="cuda", dtype=torch.int64),
            c_orig_buf=torch.zeros((1,), device="cuda", dtype=torch.float32),
            target_budget=2,
            top_k=2,
            renormalize=True,
            scoring_func="sigmoid",
            correction_bias=torch.tensor(
                [-2.0, 0.0, 0.0], device="cuda", dtype=torch.float32
            ),
        )
        self.assertEqual(excl_pool.tolist(), [0, 1, 0])
        self.assertEqual(excl_ids.tolist(), [[1, 0]])
        torch.testing.assert_close(
            excl_w,
            torch.tensor([[1.0, 0.0]], device="cuda", dtype=torch.float32),
            atol=1e-6,
            rtol=1e-6,
        )

        # Codex R8 P2-A: 8 x logit=-89 with renormalize=False must preserve aggregate
        # sigmoid mass (~1.782e-38) via log-domain c_orig rather than flushing to 0.
        agg_logits = torch.full((1, 8), -89.0, device="cuda", dtype=torch.float32)
        agg_w, _ = bispec_survival_route(
            agg_logits,
            node_weights=torch.ones((1,), device="cuda", dtype=torch.float32),
            exact_mask=torch.tensor([0], device="cuda", dtype=torch.int32),
            pool_mask_buf=torch.zeros((8,), device="cuda", dtype=torch.int32),
            demand_buf=torch.zeros((8,), device="cuda", dtype=torch.int64),
            c_orig_buf=torch.zeros((1,), device="cuda", dtype=torch.float32),
            target_budget=8,
            top_k=8,
            k_active=1,
            renormalize=False,
            scoring_func="sigmoid",
        )
        self.assertAlmostEqual(
            float(agg_w[0, 0].item()), float(8.0 * math.exp(-89.0)), delta=1e-40
        )

        # Codex R8 P2-B: biased softmax with partial underflow ([0, -103, -104],
        # bias=[-2, 0, 0]) must yield [0.7311, 0.2689] on exact rows, Q18 demand
        # voting (non-anchor-only pool == [0, 1, 1]), and Pass 3 weights.
        bsm_logits = torch.tensor(
            [[0.0, -103.0, -104.0], [0.0, -103.0, -104.0]],
            device="cuda",
            dtype=torch.float32,
        )
        bsm_bias = torch.tensor([-2.0, 0.0, 0.0], device="cuda", dtype=torch.float32)
        bsm_pool = torch.zeros((3,), device="cuda", dtype=torch.int32)
        bsm_w, bsm_ids = bispec_survival_route(
            bsm_logits,
            node_weights=torch.ones((2,), device="cuda", dtype=torch.float32),
            exact_mask=torch.tensor([0, 0], device="cuda", dtype=torch.int32),
            pool_mask_buf=bsm_pool,
            demand_buf=torch.zeros((3,), device="cuda", dtype=torch.int64),
            c_orig_buf=torch.zeros((2,), device="cuda", dtype=torch.float32),
            target_budget=2,
            top_k=2,
            renormalize=True,
            scoring_func="softmax",
            correction_bias=bsm_bias,
        )
        self.assertEqual(bsm_pool.tolist(), [0, 1, 1])
        self.assertEqual(bsm_ids.tolist(), [[1, 2], [1, 2]])
        torch.testing.assert_close(
            bsm_w,
            torch.tensor(
                [[exp_uf_hi, exp_uf_lo], [exp_uf_hi, exp_uf_lo]],
                device="cuda",
                dtype=torch.float32,
            ),
            atol=1e-5,
            rtol=1e-5,
        )
        bsm_ex_w, bsm_ex_ids = bispec_survival_route(
            bsm_logits[:1],
            node_weights=torch.ones((1,), device="cuda", dtype=torch.float32),
            exact_mask=torch.tensor([1], device="cuda", dtype=torch.int32),
            pool_mask_buf=torch.zeros((3,), device="cuda", dtype=torch.int32),
            demand_buf=torch.zeros((3,), device="cuda", dtype=torch.int64),
            c_orig_buf=torch.zeros((1,), device="cuda", dtype=torch.float32),
            target_budget=2,
            top_k=2,
            renormalize=True,
            scoring_func="softmax",
            correction_bias=bsm_bias,
        )
        self.assertEqual(bsm_ex_ids.tolist(), [[1, 2]])
        torch.testing.assert_close(
            bsm_ex_w,
            torch.tensor([[exp_uf_hi, exp_uf_lo]], device="cuda", dtype=torch.float32),
            atol=1e-5,
            rtol=1e-5,
        )

        # Codex R9 P2-A: biased selection must break equal (prob + bias) ties by raw
        # logit before expert id in both Pass 1 (Q18 demand) and Pass 3 (in-pool pick).
        btie_logits = torch.tensor(
            [[0.0, -201.0, -200.0]], device="cuda", dtype=torch.float32
        )
        btie_pool = torch.zeros((3,), device="cuda", dtype=torch.int32)
        btie_w, btie_ids = bispec_survival_route(
            btie_logits,
            node_weights=torch.ones((1,), device="cuda", dtype=torch.float32),
            exact_mask=torch.tensor([0], device="cuda", dtype=torch.int32),
            pool_mask_buf=btie_pool,
            demand_buf=torch.zeros((3,), device="cuda", dtype=torch.int64),
            c_orig_buf=torch.zeros((1,), device="cuda", dtype=torch.float32),
            target_budget=1,
            top_k=1,
            renormalize=True,
            scoring_func="softmax",
            correction_bias=bsm_bias,
        )
        self.assertEqual(btie_pool.tolist(), [0, 0, 1])
        self.assertEqual(btie_ids.tolist(), [[2]])
        self.assertAlmostEqual(float(btie_w[0, 0].item()), 1.0, places=5)
        btie_p3_logits = torch.tensor(
            [[0.0, -200.0, -201.0], [0.0, -201.0, -200.0]],
            device="cuda",
            dtype=torch.float32,
        )
        btie_p3_pool = torch.zeros((3,), device="cuda", dtype=torch.int32)
        _, btie_p3_ids = bispec_survival_route(
            btie_p3_logits,
            node_weights=torch.ones((2,), device="cuda", dtype=torch.float32),
            exact_mask=torch.tensor([1, 0], device="cuda", dtype=torch.int32),
            pool_mask_buf=btie_p3_pool,
            demand_buf=torch.zeros((3,), device="cuda", dtype=torch.int64),
            c_orig_buf=torch.zeros((2,), device="cuda", dtype=torch.float32),
            target_budget=2,
            top_k=2,
            k_active=1,
            renormalize=True,
            scoring_func="softmax",
            correction_bias=bsm_bias,
        )
        self.assertEqual(btie_p3_pool.tolist(), [0, 1, 1])
        self.assertEqual(btie_p3_ids[1, 0].item(), 2)

        # Codex R9 P2-B: routed_scaling_factor applied in FP64 log-domain before exp
        # preserves 2^120 * sigmoid(-110) ~= 2.245e-12 on both exact & non-anchor rows,
        # and avoids intermediate c_orig * scale overflow on 8 x sigmoid(10) * 2^126.
        sc_uf_logits = torch.tensor(
            [[-110.0], [-110.0]], device="cuda", dtype=torch.float32
        )
        sc_uf_w, _ = bispec_survival_route(
            sc_uf_logits,
            node_weights=torch.ones((2,), device="cuda", dtype=torch.float32),
            exact_mask=torch.tensor([1, 0], device="cuda", dtype=torch.int32),
            pool_mask_buf=torch.zeros((1,), device="cuda", dtype=torch.int32),
            demand_buf=torch.zeros((1,), device="cuda", dtype=torch.int64),
            c_orig_buf=torch.zeros((2,), device="cuda", dtype=torch.float32),
            target_budget=1,
            top_k=1,
            renormalize=False,
            scoring_func="sigmoid",
            routed_scaling_factor=float(2.0**120),
            apply_routed_scaling_factor_on_output=True,
        )
        exp_sc_uf = math.exp(-110.0 + 120.0 * math.log(2.0))
        torch.testing.assert_close(
            sc_uf_w,
            torch.full((2, 1), exp_sc_uf, device="cuda", dtype=torch.float32),
            atol=0.0,
            rtol=1e-4,
        )
        sc_ovf_logits = torch.full((2, 8), 10.0, device="cuda", dtype=torch.float32)
        sc_ovf_w, _ = bispec_survival_route(
            sc_ovf_logits,
            node_weights=torch.ones((2,), device="cuda", dtype=torch.float32),
            exact_mask=torch.tensor([1, 0], device="cuda", dtype=torch.int32),
            pool_mask_buf=torch.zeros((8,), device="cuda", dtype=torch.int32),
            demand_buf=torch.zeros((8,), device="cuda", dtype=torch.int64),
            c_orig_buf=torch.zeros((2,), device="cuda", dtype=torch.float32),
            target_budget=8,
            top_k=8,
            renormalize=False,
            scoring_func="sigmoid",
            routed_scaling_factor=float(2.0**126),
            apply_routed_scaling_factor_on_output=True,
        )
        self.assertTrue(bool(torch.isfinite(sc_ovf_w).all().item()))
        torch.testing.assert_close(
            sc_ovf_w,
            torch.full(
                (2, 8),
                float(torch.sigmoid(torch.tensor(10.0)).item()) * float(2.0**126),
                device="cuda",
                dtype=torch.float32,
            ),
            atol=0.0,
            rtol=1e-3,
        )

        # Codex R10 P2-B: Pass 1 FP64 softmax denominator & log_c_orig <= 0.0 clamp
        # prevent 1 + exp(-17) rounding to 1 and inflating c_orig > 1.0 at FP32_MAX.
        f32_max = float(torch.finfo(torch.float32).max)
        sm17_logits = torch.tensor(
            [[0.0, -17.0], [0.0, -17.0]], device="cuda", dtype=torch.float32
        )
        sm17_w, _ = bispec_survival_route(
            sm17_logits,
            node_weights=torch.ones((2,), device="cuda", dtype=torch.float32),
            exact_mask=torch.tensor([1, 0], device="cuda", dtype=torch.int32),
            pool_mask_buf=torch.zeros((2,), device="cuda", dtype=torch.int32),
            demand_buf=torch.zeros((2,), device="cuda", dtype=torch.int64),
            c_orig_buf=torch.zeros((2,), device="cuda", dtype=torch.float32),
            target_budget=2,
            top_k=2,
            k_active=1,
            renormalize=False,
            scoring_func="softmax",
            routed_scaling_factor=f32_max,
            apply_routed_scaling_factor_on_output=True,
        )
        self.assertTrue(bool(torch.isfinite(sm17_w).all().item()))
        self.assertAlmostEqual(
            float(sm17_w[1, 0].item()), f32_max, delta=f32_max * 1e-5
        )

        # Codex R11 P2-A: Pass 3 biased softmax must match Pass 1's FP64 denominator
        # so row 0 picks expert 1 identically in Pass 1 and Pass 3 when both enter pool.
        p13_logits = torch.tensor(
            [[0.0, -17.0], [0.0, -20.0]], device="cuda", dtype=torch.float32
        )
        p13_bias = torch.tensor([-1.0, -(2.0**-24)], device="cuda", dtype=torch.float32)
        p13_pool = torch.zeros((2,), device="cuda", dtype=torch.int32)
        p13_w, p13_ids = bispec_survival_route(
            p13_logits,
            node_weights=torch.ones((2,), device="cuda", dtype=torch.float32),
            exact_mask=torch.tensor([0, 1], device="cuda", dtype=torch.int32),
            pool_mask_buf=p13_pool,
            demand_buf=torch.zeros((2,), device="cuda", dtype=torch.int64),
            c_orig_buf=torch.zeros((2,), device="cuda", dtype=torch.float32),
            target_budget=2,
            top_k=1,
            renormalize=False,
            scoring_func="softmax",
            correction_bias=p13_bias,
        )
        self.assertEqual(p13_pool.tolist(), [1, 1])
        self.assertEqual(p13_ids.tolist(), [[1], [0]])
        exp_p13_row0 = math.exp(-17.0) / (1.0 + math.exp(-17.0))
        self.assertAlmostEqual(
            float(p13_w[0, 0].item()), exp_p13_row0, delta=exp_p13_row0 * 1e-4
        )

        # Codex R11 P2-B: when all Q18 demand votes round to 0 with no exact anchors,
        # Pass 2 must emit a deterministic, nonempty, budget-respecting pool ([1, 0])
        # so Pass 3 strictly obeys target_budget=1 with zero leakage outside pool_mask_buf.
        zdem_logits = torch.tensor(
            [[1.0, 0.0], [0.0, 1.0]], device="cuda", dtype=torch.float32
        )
        zdem_pool = torch.zeros((2,), device="cuda", dtype=torch.int32)
        zdem_w, zdem_ids = bispec_survival_route(
            zdem_logits,
            node_weights=torch.full(
                (2,), float(2.0**-20), device="cuda", dtype=torch.float32
            ),
            exact_mask=torch.tensor([0, 0], device="cuda", dtype=torch.int32),
            pool_mask_buf=zdem_pool,
            demand_buf=torch.zeros((2,), device="cuda", dtype=torch.int64),
            c_orig_buf=torch.zeros((2,), device="cuda", dtype=torch.float32),
            target_budget=1,
            top_k=1,
            renormalize=True,
            scoring_func="softmax",
        )
        self.assertEqual(zdem_pool.tolist(), [1, 0])
        self.assertEqual(zdem_ids.tolist(), [[0], [0]])
        torch.testing.assert_close(
            zdem_w, torch.ones((2, 1), device="cuda", dtype=torch.float32)
        )

        # Non-renormalized sigmoid routing with large c_orig and tiny in-pool probability
        # (Codex R7 P2-B) must normalize before multiplying by c_orig (no Inf/NaN).
        nr_logits = torch.tensor(
            [[10.0] * 8 + [-10.0] * 8, [-87.0] * 8 + [10.0] * 8],
            device="cuda",
            dtype=torch.float32,
        )
        nr_w, nr_ids = bispec_survival_route(
            nr_logits,
            node_weights=torch.ones((2,), device="cuda", dtype=torch.float32),
            exact_mask=torch.tensor([1, 0], device="cuda", dtype=torch.int32),
            pool_mask_buf=torch.zeros((16,), device="cuda", dtype=torch.int32),
            demand_buf=torch.zeros((16,), device="cuda", dtype=torch.int64),
            c_orig_buf=torch.zeros((2,), device="cuda", dtype=torch.float32),
            target_budget=8,
            top_k=8,
            k_active=1,
            renormalize=False,
            scoring_func="sigmoid",
        )
        self.assertTrue(bool(torch.isfinite(nr_w).all().item()))
        self.assertAlmostEqual(
            float(nr_w[1, 0].item()),
            float(8.0 * torch.sigmoid(torch.tensor(10.0)).item()),
            places=3,
        )
        self.assertEqual(nr_w[1, 1:].tolist(), [0.0] * 7)

        # Biased Pass 3 underflow where all 3 experts genuinely enter the pool
        # (including unpicked expert 0 with logit 0 > -200) exercises selected-max
        # log-sigmoid normalization when pool_max = 0.
        biased_uf_logits = torch.tensor(
            [[10.0, 10.0, -201.0], [0.0, -200.0, -201.0]],
            device="cuda",
            dtype=torch.float32,
        )
        buf_pool = torch.zeros((3,), device="cuda", dtype=torch.int32)
        buf_w, buf_ids = bispec_survival_route(
            biased_uf_logits,
            node_weights=torch.ones((2,), device="cuda", dtype=torch.float32),
            exact_mask=torch.tensor([1, 0], device="cuda", dtype=torch.int32),
            pool_mask_buf=buf_pool,
            demand_buf=torch.zeros((3,), device="cuda", dtype=torch.int64),
            c_orig_buf=torch.zeros((2,), device="cuda", dtype=torch.float32),
            target_budget=3,
            top_k=2,
            renormalize=True,
            scoring_func="sigmoid",
            correction_bias=torch.tensor(
                [-0.75, 0.0, 0.0], device="cuda", dtype=torch.float32
            ),
        )
        self.assertEqual(buf_pool.tolist(), [1, 1, 1])
        self.assertEqual(buf_ids[1].tolist(), [1, 2])
        torch.testing.assert_close(
            buf_w[1],
            torch.tensor([exp_uf_hi, exp_uf_lo], device="cuda", dtype=torch.float32),
            atol=1e-5,
            rtol=1e-5,
        )

        # Preallocated output/scratch buffer aliasing live inputs or distinct mutable
        # buffers must raise ValueError, while identical core_mask_buf == pool_mask_buf
        # folding remains permitted (Codex R7 P2-F).
        alias_logits = torch.tensor(
            [[0.0, -1.0], [-1.0, 1.0]], device="cuda", dtype=torch.float32
        )
        alias_out_w = alias_logits.reshape(-1)[:2].reshape(2, 1)
        with self.assertRaises(ValueError):
            bispec_survival_route(
                alias_logits,
                node_weights=torch.ones((2,), device="cuda", dtype=torch.float32),
                exact_mask=torch.tensor([0, 1], device="cuda", dtype=torch.int32),
                pool_mask_buf=torch.zeros((2,), device="cuda", dtype=torch.int32),
                demand_buf=torch.zeros((2,), device="cuda", dtype=torch.int64),
                c_orig_buf=torch.zeros((2,), device="cuda", dtype=torch.float32),
                target_budget=2,
                top_k=1,
                renormalize=True,
                scoring_func="softmax",
                out_weights=alias_out_w,
            )
        shared_mut = torch.zeros((2,), device="cuda", dtype=torch.int32)
        with self.assertRaises(ValueError):
            bispec_survival_route(
                alias_logits,
                node_weights=torch.ones((2,), device="cuda", dtype=torch.float32),
                exact_mask=torch.tensor([0, 1], device="cuda", dtype=torch.int32),
                pool_mask_buf=shared_mut,
                demand_buf=torch.zeros((2,), device="cuda", dtype=torch.int64),
                c_orig_buf=torch.zeros((2,), device="cuda", dtype=torch.float32),
                target_budget=2,
                top_k=1,
                renormalize=True,
                scoring_func="softmax",
                out_ids=shared_mut.view(2, 1),
            )
        fold_pool = torch.zeros((2,), device="cuda", dtype=torch.int32)
        fold_w, fold_ids = bispec_survival_route(
            alias_logits,
            node_weights=torch.ones((2,), device="cuda", dtype=torch.float32),
            exact_mask=torch.tensor([0, 1], device="cuda", dtype=torch.int32),
            pool_mask_buf=fold_pool,
            core_mask_buf=fold_pool,
            demand_buf=torch.zeros((2,), device="cuda", dtype=torch.int64),
            c_orig_buf=torch.zeros((2,), device="cuda", dtype=torch.float32),
            target_budget=2,
            top_k=1,
            renormalize=True,
            scoring_func="softmax",
        )
        self.assertEqual(fold_ids.tolist(), [[0], [1]])
        torch.testing.assert_close(
            fold_w, torch.ones((2, 1), device="cuda", dtype=torch.float32)
        )

        # Large outer stride exceeding int32 element offset (> 2^31) must not overflow
        # row offset arithmetic in Pass 1 or Pass 3 (both unbiased & biased, Codex R6 P1-C).
        big_stride = 1 << 30
        big_store = torch.empty(
            (2 * big_stride + 16,), device="cuda", dtype=torch.bfloat16
        )
        big_logits = big_store.as_strided((3, 16), (big_stride, 1))
        big_logits.fill_(-5.0)
        big_logits[0, 3] = 4.0
        big_logits[1, 5] = 4.0
        big_logits[2, 7] = 4.0
        for bias_arg in (None, torch.zeros((16,), device="cuda", dtype=torch.float32)):
            big_w, big_ids = bispec_survival_route(
                big_logits,
                node_weights=torch.ones((3,), device="cuda", dtype=torch.float32),
                exact_mask=torch.tensor([1, 0, 0], device="cuda", dtype=torch.int32),
                pool_mask_buf=torch.zeros((16,), device="cuda", dtype=torch.int32),
                demand_buf=torch.zeros((16,), device="cuda", dtype=torch.int64),
                c_orig_buf=torch.zeros((3,), device="cuda", dtype=torch.float32),
                target_budget=3,
                top_k=1,
                renormalize=True,
                scoring_func="softmax",
                correction_bias=bias_arg,
            )
            self.assertEqual(big_ids.tolist(), [[3], [5], [7]])
            torch.testing.assert_close(
                big_w, torch.ones((3, 1), device="cuda", dtype=torch.float32)
            )
        del big_logits, big_store

        # Read-only auxiliary views (expanded/strided) must normalize cleanly, while
        # non-contiguous mutable scratch buffers must raise ValueError (Codex R3 P1-J).
        exp_w, exp_ids = bispec_survival_route(
            tie_logits,
            node_weights=torch.ones((1,), device="cuda", dtype=torch.float32).expand(2),
            exact_mask=torch.tensor([1], device="cuda", dtype=torch.int32).expand(2),
            pool_mask_buf=torch.zeros((16,), device="cuda", dtype=torch.int32),
            demand_buf=torch.zeros((16,), device="cuda", dtype=torch.int64),
            c_orig_buf=torch.zeros((2,), device="cuda", dtype=torch.float32),
            target_budget=4,
            top_k=4,
            renormalize=True,
            scoring_func="softmax",
            correction_bias=torch.zeros((32,), device="cuda", dtype=torch.float32)[::2],
        )
        self.assertEqual(exp_ids.tolist(), [[0, 1, 2, 3], [0, 1, 2, 3]])
        torch.testing.assert_close(
            exp_w, torch.full((2, 4), 0.25, device="cuda", dtype=torch.float32)
        )
        for bad_scratch in (
            {"demand_buf": torch.zeros((32,), device="cuda", dtype=torch.int64)[::2]},
            {
                "pool_mask_buf": torch.zeros((32,), device="cuda", dtype=torch.int32)[
                    ::2
                ]
            },
            {
                "core_mask_buf": torch.zeros(
                    (1,), device="cuda", dtype=torch.int32
                ).expand(16)
            },
            {"c_orig_buf": torch.zeros((4,), device="cuda", dtype=torch.float32)[::2]},
        ):
            kw = {
                "node_weights": torch.ones((2,), device="cuda", dtype=torch.float32),
                "exact_mask": torch.tensor([1, 0], device="cuda", dtype=torch.int32),
                "pool_mask_buf": torch.zeros((16,), device="cuda", dtype=torch.int32),
                "demand_buf": torch.zeros((16,), device="cuda", dtype=torch.int64),
                "c_orig_buf": torch.zeros((2,), device="cuda", dtype=torch.float32),
            }
            kw.update(bad_scratch)
            with self.assertRaises(ValueError):
                bispec_survival_route(
                    tie_logits,
                    target_budget=4,
                    top_k=4,
                    renormalize=True,
                    scoring_func="softmax",
                    **kw,
                )

        # Expert count beyond 16-bit packed sort-key range (> 65535) must fail loudly (P2-D).
        with self.assertRaises(ValueError):
            bispec_survival_route(
                torch.zeros((1, 1), device="cuda", dtype=torch.float32).expand(
                    1, 65536
                ),
                node_weights=torch.ones((1,), device="cuda", dtype=torch.float32),
                exact_mask=torch.zeros((1,), device="cuda", dtype=torch.int32),
                pool_mask_buf=torch.zeros((65536,), device="cuda", dtype=torch.int32),
                demand_buf=torch.zeros((65536,), device="cuda", dtype=torch.int64),
                c_orig_buf=torch.zeros((1,), device="cuda", dtype=torch.float32),
                target_budget=1,
                top_k=1,
                renormalize=True,
                scoring_func="softmax",
            )

        # Invalid preallocated output buffers (undersized, wrong width/dtype, overlapping
        # expanded rows, non-contiguous row stride, non-unit inner stride) fail loudly.
        for bad_kw in (
            {"out_weights": torch.empty((2, 3), device="cuda", dtype=torch.float32)},
            {"out_ids": torch.empty((2, 3), device="cuda", dtype=torch.int32)},
            {"out_weights": torch.empty((2, 5), device="cuda", dtype=torch.float32)},
            {"out_ids": torch.empty((2, 5), device="cuda", dtype=torch.int32)},
            {"out_weights": torch.empty((2, 4), device="cuda", dtype=torch.bfloat16)},
            {"out_ids": torch.empty((2, 8), device="cuda", dtype=torch.int32)[:, ::2]},
            {
                "out_weights": torch.empty(
                    (1, 4), device="cuda", dtype=torch.float32
                ).expand(2, 4)
            },
            {
                "out_ids": torch.empty((1, 4), device="cuda", dtype=torch.int32).expand(
                    2, 4
                )
            },
            {
                "out_weights": torch.empty((2, 6), device="cuda", dtype=torch.float32)[
                    :, :4
                ]
            },
            {"out_ids": torch.empty((2, 6), device="cuda", dtype=torch.int32)[:, :4]},
        ):
            with self.assertRaises(ValueError):
                bispec_survival_route(
                    tie_logits,
                    node_weights=torch.ones((2,), device="cuda", dtype=torch.float32),
                    exact_mask=torch.tensor([1, 0], device="cuda", dtype=torch.int32),
                    pool_mask_buf=torch.zeros((16,), device="cuda", dtype=torch.int32),
                    demand_buf=torch.zeros((16,), device="cuda", dtype=torch.int64),
                    c_orig_buf=torch.zeros((2,), device="cuda", dtype=torch.float32),
                    target_budget=4,
                    top_k=4,
                    renormalize=True,
                    scoring_func="softmax",
                    **bad_kw,
                )

    def test_top2_logits_summary_and_filter_tree_walk_bounds(self):
        logits = torch.full((4, 256), -5.0, device="cuda", dtype=torch.bfloat16)
        logits[0, 7] = 4.0
        logits[0, 19] = 4.0
        logits[1, 30] = 5.0
        logits[1, 31] = 2.0
        logits[2, 40] = 2.5
        logits[2, 41] = 2.0
        # Row 3 predicts the 10th EOS token (209), testing num_eos > 8 dynamic sizing.
        logits[3, 209] = 6.0
        logits[3, 12] = 1.0

        summary = bispec_top2_logits_summary(logits)
        self.assertEqual(summary[:, 0].to(torch.int64).tolist(), [7, 30, 40, 209])
        self.assertEqual(summary[:, 1].to(torch.int64).tolist(), [19, 31, 41, 12])

        draft_tokens = torch.tensor([5, 99, 7, 40], device="cuda", dtype=torch.int64)
        rnt = torch.tensor([[1, -1, 3, -1]], device="cuda", dtype=torch.int64)
        # Include an out-of-bounds sibling sentinel (99) after valid sibling 2 to test bounds safety.
        rns = torch.tensor([[-1, 2, 99, -1]], device="cuda", dtype=torch.int64)
        walk_caps = torch.tensor([4], device="cuda", dtype=torch.int32)
        eos_tokens = torch.tensor(
            [200, 201, 202, 203, 204, 205, 206, 207, 208, 209],
            device="cuda",
            dtype=torch.int32,
        )

        (
            walk_nodes,
            walk_tokens,
            walk_preds,
            walk_lens,
            min_margins,
            weakest_idx,
            hedge_tokens,
            hit_eos,
        ) = bispec_filter_tree_walk(
            summary,
            draft_tokens,
            rnt,
            rns,
            walk_caps,
            eos_tokens,
            num_eos=10,
            tree_width=4,
            max_walk=4,
        )

        self.assertEqual(int(walk_lens[0].item()), 3)
        self.assertEqual(walk_nodes[0, :3].tolist(), [0, 2, 3])
        self.assertEqual(walk_tokens[0, :3].tolist(), [5, 7, 40])
        self.assertEqual(walk_preds[0, :3].tolist(), [7, 40, 209])
        self.assertEqual(int(weakest_idx[0].item()), 0)
        self.assertEqual(int(hedge_tokens[0].item()), 19)
        self.assertAlmostEqual(float(min_margins[0].item()), 0.0, places=3)
        self.assertEqual(int(hit_eos[0].item()), 1)

        # Wide sibling chain (> 32 siblings, tree_width=40) + malformed cyclic link safety.
        wide_logits = torch.full((40, 64), -5.0, device="cuda", dtype=torch.bfloat16)
        wide_logits[0, 38] = 5.0
        wide_logits[38, 12] = 5.0
        wide_summary = bispec_top2_logits_summary(wide_logits)
        wide_draft = torch.arange(40, device="cuda", dtype=torch.int64)
        wide_rnt = torch.full((1, 40), -1, device="cuda", dtype=torch.int64)
        wide_rnt[0, 0] = 1
        wide_rns = torch.full((1, 40), -1, device="cuda", dtype=torch.int64)
        for s_idx in range(1, 39):
            wide_rns[0, s_idx] = s_idx + 1
        w_nodes, _, _, w_lens, _, _, _, _ = bispec_filter_tree_walk(
            wide_summary,
            wide_draft,
            wide_rnt,
            wide_rns,
            torch.tensor([4], device="cuda", dtype=torch.int32),
            eos_tokens,
            num_eos=0,
            tree_width=40,
            max_walk=4,
        )
        self.assertEqual(int(w_lens[0].item()), 2)
        self.assertEqual(w_nodes[0, :2].tolist(), [0, 38])

        # Cyclic sibling link (1 <-> 2) must terminate cleanly without hanging.
        cyc_rns = torch.tensor([[-1, 2, 1, -1]], device="cuda", dtype=torch.int64)
        _, _, _, cyc_lens, _, _, _, _ = bispec_filter_tree_walk(
            summary,
            torch.tensor([5, 98, 99, 40], device="cuda", dtype=torch.int64),
            rnt,
            cyc_rns,
            walk_caps,
            eos_tokens,
            num_eos=0,
            tree_width=4,
            max_walk=4,
        )
        self.assertEqual(int(cyc_lens[0].item()), 1)

    def test_moe_align_last_expert_and_negative_sentinel_across_tiers(self):
        # Regression test for +1-offset bucket alignment across small_numel (<=64),
        # single_cta (128..1024), and multi-CTA (>1024) when topk_ids includes both
        # the highest expert (num_experts - 1 = 127) and pruned (-1) sentinels.
        torch.manual_seed(404)
        num_experts, hidden_dim, inter_dim, top_k = 128, 128, 64, 8
        w13 = (
            torch.randn(
                (num_experts, 2 * inter_dim, hidden_dim),
                device="cuda",
                dtype=torch.float32,
            )
            * 0.04
        ).to(torch.bfloat16)
        w2 = (
            torch.randn(
                (num_experts, hidden_dim, inter_dim),
                device="cuda",
                dtype=torch.float32,
            )
            * 0.04
        ).to(torch.bfloat16)
        w13_coo = pack_bf16_to_8p4_coo(w13)
        w2_coo = pack_bf16_to_8p4_coo(w2)
        sm_major = torch.cuda.get_device_capability()[0]
        if torch.version.hip is None and sm_major in (9, 10):
            self.assertIsNotNone(w13_coo.tma_pa)
            self.assertIsNotNone(w2_coo.tma_pa)
        w13_pa_bf16 = safe_fp8_e4m3_to_bf16(
            w13_coo.plane_a
        ) * w13_coo.scale_row.unsqueeze(-1).to(torch.bfloat16)
        w2_pa_bf16 = safe_fp8_e4m3_to_bf16(w2_coo.plane_a) * w2_coo.scale_row.unsqueeze(
            -1
        ).to(torch.bfloat16)

        for num_tokens in (1, 4, 16, 160):
            x = torch.randn(
                (num_tokens, hidden_dim), device="cuda", dtype=torch.bfloat16
            )
            topk_ids = torch.randint(
                0, num_experts, (num_tokens, top_k), device="cuda", dtype=torch.int32
            )
            # Explicitly exercise boundary expert (E - 1 = 127), expert 0, and pruned (-1).
            topk_ids[:, 0] = num_experts - 1
            topk_ids[:, 1] = 0
            topk_ids[:, -1] = -1
            topk_weights = torch.full(
                (num_tokens, top_k),
                1.0 / (top_k - 1),
                device="cuda",
                dtype=torch.float32,
            )
            topk_weights[:, -1] = 0.0

            full_out = bispec_full_moe_forward(
                x, w13_coo, w2_coo, topk_weights, topk_ids, coo_mode=2
            )
            full_ref = _reference_swiglu_moe(x, w13, w2, topk_weights, topk_ids)
            torch.testing.assert_close(full_out, full_ref, atol=2e-2, rtol=2e-2)

            narrow_out = bispec_narrow_moe_forward(
                x,
                w13_coo.plane_a,
                w13_coo.scale_row,
                w2_coo.plane_a,
                w2_coo.scale_row,
                topk_weights,
                topk_ids,
                use_fp8_input_quant=False,
            )
            narrow_ref = _reference_swiglu_moe(
                x, w13_pa_bf16, w2_pa_bf16, topk_weights, topk_ids
            )
            torch.testing.assert_close(narrow_out, narrow_ref, atol=2e-2, rtol=2e-2)

    def test_packed_moe_lifecycle_ownership_export_checker_and_loader_guards(self):
        self.addCleanup(reset_context)
        reset_context()

        class _GatedFusedMoE(FusedMoE):
            def __init__(self, *, is_draft: bool):
                torch.nn.Module.__init__(self)
                self.is_draft = is_draft
                self.layer_id = 0
                self.num_fused_shared_experts = 0
                self.w13_weight = torch.nn.Parameter(
                    torch.randn((2, 128, 64), device="cuda", dtype=torch.bfloat16),
                    requires_grad=False,
                )
                self.w2_weight = torch.nn.Parameter(
                    torch.randn((2, 64, 64), device="cuda", dtype=torch.bfloat16),
                    requires_grad=False,
                )

        method_stub = SimpleNamespace(
            with_bias=False,
            use_deep_gemm=False,
            use_flashinfer_cutlass=False,
            use_flashinfer_trtllm_moe=False,
            use_flashinfer_batch_invariant=False,
            _aiter_runner=None,
            moe_runner_config=SimpleNamespace(
                activation="silu",
                is_gated=True,
                apply_router_weight_on_input=False,
                no_combine=False,
                gemm1_alpha=None,
                gemm1_clamp_limit=None,
                swiglu_limit=None,
                routed_scaling_factor=None,
            ),
        )

        with tempfile.TemporaryDirectory() as tmp_model_dir:
            with open(os.path.join(tmp_model_dir, "config.json"), "w") as f:
                json.dump(
                    {
                        "architectures": ["Qwen3MoeForCausalLM"],
                        "model_type": "qwen3_moe",
                        "hidden_size": 64,
                        "intermediate_size": 128,
                        "moe_intermediate_size": 64,
                        "num_experts": 2,
                        "num_experts_per_tok": 1,
                        "num_attention_heads": 4,
                        "num_key_value_heads": 2,
                        "num_hidden_layers": 2,
                        "vocab_size": 256,
                    },
                    f,
                )

            pack_args = ServerArgs(
                model_path=tmp_model_dir,
                speculative_algorithm="EAGLE3",
                enable_bispec=True,
                speculative_bispec_enable_dual_plane_experts=True,
                device="cuda",
            )
            pack_args._resolution_finished = True
            publish(
                pack_args,
                role="test",
                ranks=SpawnRanks(world_rank=0, dp_rank=0),
            )

            draft_moe = _GatedFusedMoE(is_draft=True)
            self.assertFalse(maybe_pack_bispec_moe_layer(method_stub, draft_moe))
            self.assertEqual(tuple(draft_moe.w13_weight.shape), (2, 128, 64))

            target_moe = _GatedFusedMoE(is_draft=False)
            self.assertTrue(maybe_pack_bispec_moe_layer(method_stub, target_moe))
            self.assertEqual(target_moe.w13_weight.numel(), 0)
            self.assertEqual(target_moe.w2_weight.numel(), 0)
            self.assertEqual(
                target_moe._derived_weight_cache_error,
                _DERIVED_WEIGHT_CACHE_ERROR_MSG,
            )
            self.assertEqual(target_moe._weight_export_error, _WEIGHT_EXPORT_ERROR_MSG)
            self.assertEqual(
                target_moe._weight_checker_error, _WEIGHT_CHECKER_ERROR_MSG
            )

            exporter = WeightExporter(
                tp_rank=0,
                tp_size=1,
                gpu_id=0,
                get_model_path=lambda: "",
                get_model=lambda: target_moe,
            )
            with self.assertRaises(RuntimeError):
                exporter._check_weight_export_supported()
            checker = WeightChecker(get_model=lambda: target_moe)
            with self.assertRaises(RuntimeError):
                checker.handle("checksum", role="target")

            # Finalized unsupported load_format or group offload in published bags blocks packing.
            for bad_bag_kwargs, expected_reason in (
                ({"load_format": "remote"}, "unsupported_load_format(remote)"),
                ({"offload_group_size": 2}, "cpu_or_group_offload_enabled"),
            ):
                reset_context()
                bag_args = ServerArgs(
                    model_path=tmp_model_dir,
                    speculative_algorithm="EAGLE3",
                    enable_bispec=True,
                    speculative_bispec_enable_dual_plane_experts=True,
                    device="cuda",
                    **bad_bag_kwargs,
                )
                bag_args._resolution_finished = True
                publish(bag_args, role="test")
                cand_moe = _GatedFusedMoE(is_draft=False)
                self.assertFalse(maybe_pack_bispec_moe_layer(method_stub, cand_moe))
                self.assertEqual(cand_moe._bispec_pack_skip_reason, expected_reason)
            reset_context()

    def test_tree_verify_graph_branching_w4_deep_suffix_merge_and_full_mask_gpu(self):
        from sglang.kernels.ops.attention.extend_attention import extend_attention_fwd
        from sglang.kernels.ops.attention.metadata import prepare_tree_spec_metadata
        from sglang.kernels.ops.attention.suffix_attention_merge import (
            merge_suffix_attention_in_place,
        )
        from sglang.kernels.ops.speculative.spec_tree import TreeMaskMode
        from sglang.srt.layers.attention.verify_mask import maybe_create_verify_mask
        from sglang.srt.speculative.bispec_worker import (
            resolve_audit_mask_mode_and_buffer,
        )

        torch.manual_seed(707)
        # 1. Mixed [chain, branching-siblings] W=4 custom-mask CUDA graph vs exact tree
        #    reference: request 1 has siblings 1 & 2 under root 0 and node 3 under 1.
        bs, w, h_q, h_kv, dim = 2, 4, 4, 2, 64
        prefix_lens = [5, 7]
        total_prefix = sum(prefix_lens)
        k_buf = torch.randn(
            (total_prefix, h_kv, dim), device="cuda", dtype=torch.bfloat16
        )
        v_buf = torch.randn_like(k_buf)
        q_ext = torch.randn((bs * w, h_q, dim), device="cuda", dtype=torch.bfloat16)
        k_ext = torch.randn((bs * w, h_kv, dim), device="cuda", dtype=torch.bfloat16)
        v_ext = torch.randn_like(k_ext)
        out_graph = torch.empty_like(q_ext)
        qo_indptr = torch.arange(0, (bs + 1) * w, w, device="cuda", dtype=torch.int32)
        kv_indptr = torch.tensor(
            [0, prefix_lens[0], total_prefix], device="cuda", dtype=torch.int32
        )
        kv_indices = torch.arange(total_prefix, device="cuda", dtype=torch.int64)
        mask_chain = torch.tril(torch.ones((w, w), device="cuda", dtype=torch.bool))
        mask_branch = torch.tensor(
            [
                [True, False, False, False],
                [True, True, False, False],
                [True, False, True, False],
                [True, True, False, True],
            ],
            device="cuda",
            dtype=torch.bool,
        )
        full_m0 = torch.ones((w, prefix_lens[0] + w), device="cuda", dtype=torch.bool)
        full_m0[:, prefix_lens[0] :] = mask_chain
        full_m1 = torch.ones((w, prefix_lens[1] + w), device="cuda", dtype=torch.bool)
        full_m1[:, prefix_lens[1] :] = mask_branch
        custom_mask = torch.cat([full_m0.reshape(-1), full_m1.reshape(-1)], dim=0)
        mask_indptr = torch.tensor(
            [0, full_m0.numel(), full_m0.numel() + full_m1.numel()],
            device="cuda",
            dtype=torch.int32,
        )
        scale = dim**-0.5

        for _ in range(2):
            extend_attention_fwd(
                q_ext,
                k_ext,
                v_ext,
                out_graph,
                k_buf,
                v_buf,
                qo_indptr,
                kv_indptr,
                kv_indices,
                custom_mask,
                True,
                mask_indptr,
                w,
                1.0,
                1.0,
                sm_scale=scale,
            )
        torch.cuda.synchronize()
        g_w4 = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_w4):
            extend_attention_fwd(
                q_ext,
                k_ext,
                v_ext,
                out_graph,
                k_buf,
                v_buf,
                qo_indptr,
                kv_indptr,
                kv_indices,
                custom_mask,
                True,
                mask_indptr,
                w,
                1.0,
                1.0,
                sm_scale=scale,
            )
        # Perturb sibling 1 heavily so any causal leakage into sibling 2 diverges loudly.
        k_ext[w + 1].fill_(6.0)
        v_ext[w + 1].fill_(12.0)
        g_w4.replay()

        head_map = torch.arange(h_q, device="cuda") // (h_q // h_kv)
        p0, p1 = prefix_lens
        anc_per_req = (
            ([0], [0, 1], [0, 1, 2], [0, 1, 2, 3]),
            ([0], [0, 1], [0, 2], [0, 1, 3]),
        )
        for b_idx, (plen, p_off) in enumerate(((p0, 0), (p1, p0))):
            for t_idx, anc in enumerate(anc_per_req[b_idx]):
                q_row = q_ext[b_idx * w + t_idx].float()
                k_vis = torch.cat(
                    [
                        k_buf[p_off : p_off + plen],
                        k_ext[b_idx * w : (b_idx + 1) * w][anc],
                    ],
                    dim=0,
                )[:, head_map].float()
                v_vis = torch.cat(
                    [
                        v_buf[p_off : p_off + plen],
                        v_ext[b_idx * w : (b_idx + 1) * w][anc],
                    ],
                    dim=0,
                )[:, head_map].float()
                sc = torch.einsum("hd,lhd->hl", q_row, k_vis) * scale
                ref_row = torch.einsum("hl,lhd->hd", sc.softmax(-1), v_vis)
                torch.testing.assert_close(
                    out_graph[b_idx * w + t_idx].float(),
                    ref_row,
                    atol=2e-2,
                    rtol=2e-2,
                )

        # 2. FA3 fused suffix merge CUDA graph replay at depths 8, 9, 12, 24 with
        #    bucket-sized suffix_page_table[:, :bucket_w] + FULL_MASK prepare_tree_spec_metadata
        #    on an uncaptured topk=1 backend.
        unread_mask = maybe_create_verify_mask(
            is_draft_runner=False,
            skip_prefill=False,
            max_bs=2,
            max_kv_len=128,
            num_draft_tokens=24,
            device="cuda",
            is_read=False,
        )
        from unittest.mock import patch

        with patch(
            "sglang.srt.speculative.bispec_worker.default_tree_mask_mode",
            return_value=TreeMaskMode.FULL_MASK,
        ):
            mode_full, reuse_none = resolve_audit_mask_mode_and_buffer(
                SimpleNamespace(verify_mask=unread_mask),
                bs=1,
                width=24,
                base_draft_width=24,
                is_irregular_tree=True,
                can_use_bucket_graph=False,
                fallback_tree_mask_mode=TreeMaskMode.FULL_MASK,
            )
        self.assertEqual(mode_full, TreeMaskMode.FULL_MASK)
        self.assertIsNone(reuse_none)

        bucket_w = 24
        pref_len = 6
        total_slots = pref_len + bucket_w
        req_to_token = torch.arange(total_slots, device="cuda", dtype=torch.int32).view(
            1, total_slots
        )
        req_pool_idx = torch.zeros((1,), device="cuda", dtype=torch.int64)
        seq_lens_gpu = torch.tensor([pref_len], device="cuda", dtype=torch.int64)
        cu_seqlens_k = torch.tensor([0, pref_len], device="cuda", dtype=torch.int32)
        k_cache = torch.randn(
            (total_slots, h_kv, dim), device="cuda", dtype=torch.bfloat16
        )
        v_cache = torch.randn_like(k_cache)
        q_suf = torch.randn((bucket_w, h_q, dim), device="cuda", dtype=torch.bfloat16)

        # Compute fixed prefix attention + LSE once for the 6 prefix tokens.
        k_pref = k_cache[:pref_len][:, head_map].float()
        v_pref = v_cache[:pref_len][:, head_map].float()
        pref_scores = torch.einsum("qhd,lhd->qhl", q_suf.float(), k_pref) * scale
        pref_lse_base = pref_scores.logsumexp(dim=-1).transpose(0, 1).contiguous()
        pref_out_base = torch.einsum(
            "qhl,lhd->qhd", pref_scores.softmax(dim=-1), v_pref
        ).to(torch.bfloat16)

        suf_page_table = torch.full(
            (bucket_w, bucket_w), -1, device="cuda", dtype=torch.int32
        )
        suf_seqlens = torch.zeros((bucket_w,), device="cuda", dtype=torch.int32)
        work_out = pref_out_base.clone()
        work_lse = pref_lse_base.clone()

        def _populate_chain_depth(chain_d: int) -> None:
            full_mask_2d = torch.ones(
                (bucket_w, pref_len + bucket_w), device="cuda", dtype=torch.bool
            )
            full_mask_2d[:, pref_len:] = False
            for r in range(chain_d):
                full_mask_2d[r, pref_len : pref_len + r + 1] = True
            for r in range(chain_d, bucket_w):
                full_mask_2d[r, pref_len + r] = True
            suf_page_table.fill_(-1)
            prepare_tree_spec_metadata(
                req_to_token,
                req_pool_idx,
                seq_lens_gpu,
                cu_seqlens_k,
                full_mask_2d.reshape(-1),
                suf_page_table,
                suf_seqlens,
                bucket_w,
            )

        _populate_chain_depth(24)
        for _ in range(2):
            work_out.copy_(pref_out_base)
            work_lse.copy_(pref_lse_base)
            merge_suffix_attention_in_place(
                q=q_suf,
                k_cache=k_cache,
                v_cache=v_cache,
                suffix_page_table=suf_page_table[:, :bucket_w],
                suffix_cache_seqlens=suf_seqlens,
                prefix=work_out,
                prefix_lse=work_lse,
                softmax_scale=scale,
            )
        torch.cuda.synchronize()
        g_suf = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_suf):
            merged_out = merge_suffix_attention_in_place(
                q=q_suf,
                k_cache=k_cache,
                v_cache=v_cache,
                suffix_page_table=suf_page_table[:, :bucket_w],
                suffix_cache_seqlens=suf_seqlens,
                prefix=work_out,
                prefix_lse=work_lse,
                softmax_scale=scale,
            )

        for chain_depth in (8, 9, 12, 24):
            _populate_chain_depth(chain_depth)
            work_out.copy_(pref_out_base)
            work_lse.copy_(pref_lse_base)
            g_suf.replay()
            tip = chain_depth - 1
            k_all = k_cache[: pref_len + chain_depth][:, head_map].float()
            v_all = v_cache[: pref_len + chain_depth][:, head_map].float()
            sc_tip = torch.einsum("hd,lhd->hl", q_suf[tip].float(), k_all) * scale
            ref_tip = torch.einsum("hl,lhd->hd", sc_tip.softmax(-1), v_all)
            torch.testing.assert_close(
                merged_out[tip].float(), ref_tip, atol=2e-2, rtol=2e-2
            )

        # 3. FA3 topk=1 W=4 raw-chain (layout=None, prefix=256, seq_lens_cpu=None,
        #    default GPU tree_mask_mode=FULL_MASK) producer->dispatch->replay handoff,
        #    plus runtime-bridge dropped-slot (-1 sentinel) zero-init safety.
        from sglang.srt.model_executor.forward_mode import ForwardMode
        from sglang.srt.runtime_context import get_forward
        from sglang.srt.speculative.bispec_moe_runtime import (
            maybe_forward_bispec_moe_layer,
        )
        from sglang.srt.speculative.bispec_worker import (
            _make_audit_graph_entry,
            _materialized_eagle_verify_mask_mode,
            can_replay_audit_graph_entry,
            select_audit_verify_dispatch,
        )
        from sglang.srt.speculative.eagle_info import EagleDraftInput
        from sglang.srt.speculative.eagle_worker_common import build_eagle_verify_input

        fa3_base_mask = maybe_create_verify_mask(
            is_draft_runner=False,
            skip_prefill=False,
            max_bs=1,
            max_kv_len=512,
            num_draft_tokens=4,
            device="cuda",
            is_read=False,
        )
        assert fa3_base_mask is not None
        self.assertEqual(fa3_base_mask.mode, TreeMaskMode.QLEN_ONLY)
        fa3_base_attn = SimpleNamespace(verify_mask=fa3_base_mask)
        fa3_custom_mask = SimpleNamespace(
            mode=TreeMaskMode.FULL_MASK,
            is_read=True,
            buffer=torch.ones((1 * 4 * 516,), device="cuda", dtype=torch.bool),
            fits=lambda b: b <= 1,
        )
        base_entry_fa3 = _make_audit_graph_entry(
            fa3_base_attn,
            "cg_base_fa3_w4",
            allows_branching=False,
            max_tree_depth_cap=4,
        )
        bucket_entry_fa3 = _make_audit_graph_entry(
            SimpleNamespace(verify_mask=fa3_custom_mask),
            "cg_custom_fa3_w4",
            allows_branching=True,
            max_tree_depth_cap=4,
        )
        # Produce raw EagleVerifyInput through the real build_eagle_verify_input path
        # with tree_mask_mode=FULL_MASK (GPU default) and seq_lens_cpu=None (FA3 default).
        stub_batch_fa3 = SimpleNamespace(
            forward_mode=ForwardMode.DECODE,
            seq_lens=torch.tensor([256], device="cuda", dtype=torch.int64),
            seq_lens_cpu=None,
            seq_lens_sum=None,
            req_pool_indices=torch.zeros((1,), device="cuda", dtype=torch.int64),
            req_to_token_pool=SimpleNamespace(
                req_to_token=torch.arange(512, device="cuda", dtype=torch.int32).view(
                    1, 512
                ),
                row_width=512,
            ),
            multimodal_inputs=[None],
        )
        stub_target_fa3 = SimpleNamespace(
            model_runner=SimpleNamespace(
                attn_backend=fa3_base_attn,
                req_to_token_pool=stub_batch_fa3.req_to_token_pool,
                model_config=SimpleNamespace(model_is_mrope=False),
            )
        )
        vi_stoch_last = build_eagle_verify_input(
            stub_batch_fa3,
            EagleDraftInput(
                bonus_tokens=torch.tensor([11], device="cuda", dtype=torch.int64)
            ),
            parent_list=torch.tensor([[0, 1]], device="cuda", dtype=torch.long),
            top_scores_index=torch.tensor([[0, 1, 2]], device="cuda", dtype=torch.long),
            draft_tokens=torch.tensor([[12, 13, 14]], device="cuda", dtype=torch.int64),
            draft_probs=None,
            target_worker=stub_target_fa3,
            topk=1,
            num_steps=3,
            num_draft_tokens=4,
            tree_mask_mode=TreeMaskMode.FULL_MASK,
            device="cuda",
        )
        vi_stoch_last.bispec_mask_mode = _materialized_eagle_verify_mask_mode(
            fa3_base_attn, TreeMaskMode.FULL_MASK
        )
        self.assertIsNone(vi_stoch_last.seq_lens_cpu)
        self.assertEqual(int(vi_stoch_last.custom_mask.numel()), 16)
        self.assertFalse(
            can_replay_audit_graph_entry(
                bucket_entry_fa3,
                vi_stoch_last,
                producer_mask_mode=TreeMaskMode.FULL_MASK,
            )
        )
        chosen_entry, chosen_attn = select_audit_verify_dispatch(
            vi_stoch_last,
            width=4,
            base_draft_width=4,
            layout_is_none=True,
            is_pure_chain_audit=True,
            producer_mask_mode=TreeMaskMode.FULL_MASK,
            bucket_entry=bucket_entry_fa3,
            base_entry=base_entry_fa3,
            base_attn_backend=fa3_base_attn,
        )
        self.assertIs(chosen_entry, base_entry_fa3)
        self.assertIs(chosen_attn, fa3_base_attn)
        # Causal W=4 CUDA-graph vs eager verification parity on a nontrivial S=256 KV
        # prefix (using custom_mask=None, is_causal=True per extend_attention_fwd's
        # causal contract) validated against an independent PyTorch causal reference.
        s_pref = 256
        k_p256 = torch.randn((s_pref, h_kv, dim), device="cuda", dtype=torch.bfloat16)
        v_p256 = torch.randn_like(k_p256)
        q_c4 = torch.randn((4, h_q, dim), device="cuda", dtype=torch.bfloat16)
        k_c4 = torch.randn((4, h_kv, dim), device="cuda", dtype=torch.bfloat16)
        v_c4 = torch.randn_like(k_c4)
        out_c4_eager = torch.empty_like(q_c4)
        out_c4_graph = torch.empty_like(q_c4)
        qo_c4 = torch.tensor([0, 4], device="cuda", dtype=torch.int32)
        kv_ind_c4 = torch.tensor([0, s_pref], device="cuda", dtype=torch.int32)
        kv_idx_c4 = torch.arange(s_pref, device="cuda", dtype=torch.int64)
        extend_attention_fwd(
            q_c4,
            k_c4,
            v_c4,
            out_c4_eager,
            k_p256,
            v_p256,
            qo_c4,
            kv_ind_c4,
            kv_idx_c4,
            None,
            True,
            None,
            4,
            1.0,
            1.0,
            sm_scale=scale,
        )
        for _ in range(2):
            extend_attention_fwd(
                q_c4,
                k_c4,
                v_c4,
                out_c4_graph,
                k_p256,
                v_p256,
                qo_c4,
                kv_ind_c4,
                kv_idx_c4,
                None,
                True,
                None,
                4,
                1.0,
                1.0,
                sm_scale=scale,
            )
        torch.cuda.synchronize()
        g_c4 = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g_c4):
            extend_attention_fwd(
                q_c4,
                k_c4,
                v_c4,
                out_c4_graph,
                k_p256,
                v_p256,
                qo_c4,
                kv_ind_c4,
                kv_idx_c4,
                None,
                True,
                None,
                4,
                1.0,
                1.0,
                sm_scale=scale,
            )
        out_c4_graph.zero_()
        g_c4.replay()
        self.assertTrue(torch.equal(out_c4_graph, out_c4_eager))
        for t_idx in range(4):
            q_row = q_c4[t_idx].float()
            k_vis = torch.cat([k_p256, k_c4[: t_idx + 1]], dim=0)[:, head_map].float()
            v_vis = torch.cat([v_p256, v_c4[: t_idx + 1]], dim=0)[:, head_map].float()
            sc_c4 = torch.einsum("hd,lhd->hl", q_row, k_vis) * scale
            ref_c4 = torch.einsum("hl,lhd->hd", sc_c4.softmax(-1), v_vis)
            torch.testing.assert_close(
                out_c4_graph[t_idx].float(), ref_c4, atol=2e-2, rtol=2e-2
            )

        # Runtime bridge must zero-initialize dropped (-1) expert slots on both full & narrow passes.
        w13_rt = torch.randn((2, 128, 64), device="cuda", dtype=torch.bfloat16) * 0.1
        w2_rt = torch.randn((2, 64, 64), device="cuda", dtype=torch.bfloat16) * 0.1
        layer_rt = SimpleNamespace(
            _bispec_dual_plane_weights=(
                pack_bf16_to_8p4_coo(w13_rt),
                pack_bf16_to_8p4_coo(w2_rt),
            ),
            _bispec_moe_layer_idx=0,
            _bispec_num_packed_moe_layers=1,
        )
        method_rt = SimpleNamespace(
            moe_runner_config=SimpleNamespace(routed_scaling_factor=None)
        )
        x_rt = torch.randn((3, 64), device="cuda", dtype=torch.bfloat16)
        disp_all_drop = SimpleNamespace(
            hidden_states=x_rt,
            topk_output=SimpleNamespace(
                topk_weights=torch.full(
                    (3, 2), 0.5, device="cuda", dtype=torch.float32
                ),
                topk_ids=torch.full((3, 2), -1, device="cuda", dtype=torch.int32),
            ),
        )
        out_full_drop = maybe_forward_bispec_moe_layer(
            method_rt, layer_rt, disp_all_drop
        )
        assert out_full_drop is not None
        self.assertEqual(float(out_full_drop.hidden_states.abs().max().item()), 0.0)
        with get_forward().scoped(bispec_filter_pass=True, bispec_filter_context=None):
            out_nar_drop = maybe_forward_bispec_moe_layer(
                method_rt, layer_rt, disp_all_drop
            )
        assert out_nar_drop is not None
        self.assertEqual(float(out_nar_drop.hidden_states.abs().max().item()), 0.0)


if __name__ == "__main__":
    unittest.main()
