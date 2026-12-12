"""Rung 1 verification for ROCm gfx950 K3.1 in-tree FlyDSL drop-in bridge."""

import unittest

import torch
import torch.nn.functional as F

from sglang.kernels.ops.rocm_k31_flydsl import (
    k31_flydsl_available,
    k31_flydsl_router_top16,
    k31_flydsl_sparse_mla_decode,
)
from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=60, stage="base-b", runner_config="1-gpu-small-amd-mi35x")

DEVICE = torch.device("cuda")


@unittest.skipUnless(
    k31_flydsl_available(), "Requires gfx950 with kimi_k3_flydsl installed"
)
class TestRocmK31FlydslBridge(unittest.TestCase):
    def test_1_router_top16_bitwise_and_graph(self):
        from sglang.kernels.ops.moe import moe_route_radix4

        g = torch.Generator(device=DEVICE).manual_seed(11)
        for m in (5, 48, 240):
            logits = torch.randn(
                m, 896, dtype=torch.float32, device=DEVICE, generator=g
            )
            bias = (
                torch.randn(896, dtype=torch.float32, device=DEVICE, generator=g) * 0.1
            )
            ref_w, ref_i = moe_route_radix4.route_radix4(logits, bias, 16, True, 2.5)
            got_w, got_i = k31_flydsl_router_top16(logits, bias, True, 2.5)
            self.assertTrue(torch.equal(got_i, ref_i), f"IDs mismatch at M={m}")
            self.assertLess((got_w - ref_w).abs().max().item(), 1e-6)

            # HIP-graph capture + NaN/sentinel-poisoned replay
            gw = torch.empty_like(got_w)
            gi = torch.empty_like(got_i)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                w2, i2 = k31_flydsl_router_top16(logits, bias, True, 2.5)
                gw.copy_(w2)
                gi.copy_(i2)
            gw.fill_(float("nan"))
            gi.fill_(-999)
            graph.replay()
            torch.cuda.synchronize()
            self.assertEqual(torch.isnan(gw).sum().item(), 0)
            self.assertTrue(torch.equal(gi, got_i))
            self.assertTrue(torch.equal(gw, got_w))

    def test_2_sparse_mla_decode_variable_lengths_and_graph(self):
        from sglang.kernels.ops.kimi_k3_flydsl.attention.fp8_sparse_mla_decode_dcp8_h96_kv512_top2048.reference import (
            reference as mla_ref,
        )

        g = torch.Generator(device=DEVICE).manual_seed(22)
        n_slots = 4096
        kv = torch.empty(n_slots, 656, dtype=torch.uint8, device=DEVICE)
        lat = (
            (torch.randn(n_slots, 512, device=DEVICE, generator=g) * 1.2)
            .clamp(-200, 200)
            .to(torch.float8_e4m3fn)
        )
        kv[:, :512].copy_(lat.view(torch.uint8))
        sc = torch.pow(
            2.0, torch.randint(-4, 2, (n_slots, 4), device=DEVICE, generator=g).float()
        )
        kv[:, 512:528].copy_(sc.view(torch.uint8))
        rope = (
            torch.randn(n_slots, 64, dtype=torch.bfloat16, device=DEVICE, generator=g)
            * 0.5
        )
        kv[:, 528:].copy_(rope.view(torch.uint8))
        kv_3d = kv.view(n_slots, 1, 656)

        for rows in (10, 64, 160):
            # Test contiguous zero-copy q_nope/q_rope slice + variable lengths including 0
            q_full = (
                torch.randn(
                    rows, 96, 576, dtype=torch.bfloat16, device=DEVICE, generator=g
                )
                * 0.4
            )
            q_nope = q_full[..., :512]
            q_rope = q_full[..., 512:]
            width = 300
            table = torch.randint(
                0, n_slots, (rows, width), dtype=torch.int32, device=DEVICE, generator=g
            )
            lens = torch.randint(
                1, 280, (rows,), dtype=torch.int32, device=DEVICE, generator=g
            )
            lens[-1] = 0  # padded zero-length row!

            sm_scale = 192**-0.5
            got_o, got_lse = k31_flydsl_sparse_mla_decode(
                q_nope, q_rope, kv_3d, table, lens, sm_scale, 512
            )
            # Build exact reference CSR
            indptr = torch.zeros(rows + 1, dtype=torch.int32, device=DEVICE)
            indptr[1:] = torch.cumsum(lens, 0)
            slots = torch.cat([table[r, : int(lens[r])] for r in range(rows)])
            ref_o, ref_lse = mla_ref(q_full, kv, indptr, slots, sm_scale)

            # Non-empty rows
            valid = lens > 0
            cos = (
                F.cosine_similarity(got_o[valid].float(), ref_o[valid].float(), dim=-1)
                .min()
                .item()
            )
            self.assertGreater(cos, 0.9999)
            self.assertLess((got_lse[valid] - ref_lse[valid]).abs().max().item(), 1e-3)
            # Zero-length row produces 0 output and -inf LSE
            self.assertEqual(got_o[-1].float().abs().sum().item(), 0.0)

            # HIP graph capture + NaN-poisoned replay
            go = torch.empty_like(got_o)
            gl = torch.empty_like(got_lse)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                o2, l2 = k31_flydsl_sparse_mla_decode(
                    q_nope, q_rope, kv_3d, table, lens, sm_scale, 512
                )
                go.copy_(o2)
                gl.copy_(l2)
            go.fill_(float("nan"))
            gl.fill_(float("nan"))
            graph.replay()
            torch.cuda.synchronize()
            self.assertEqual(torch.isnan(go).sum().item(), 0)
            self.assertTrue(
                torch.equal(go.view(torch.uint16), got_o.view(torch.uint16))
            )
            self.assertTrue(
                torch.equal(gl.view(torch.uint32), got_lse.view(torch.uint32))
            )


if __name__ == "__main__":
    unittest.main()
