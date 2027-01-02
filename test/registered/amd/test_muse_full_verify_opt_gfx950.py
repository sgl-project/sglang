"""gfx950 full-layer verify optimizations: coalesced HIP segmented reduce, binary-search
balanced plan, page_size=128 hoist4, and <4 GiB unsigned 32-bit buffer offsets.
"""

import os
import unittest

import torch
import torch.nn.functional as F

from sglang.srt.utils import is_gfx95_supported, is_hip
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=120, suite="base-b-test-1-gpu-small-amd-mi35x")


def _bf16_ulp(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    ua = a.view(torch.uint16).int()
    ub = b.view(torch.uint16).int()
    oa = torch.where((ua & 0x8000) != 0, 0x8000 - (ua & 0x7FFF), 0x8000 + ua)
    ob = torch.where((ub & 0x8000) != 0, 0x8000 - (ub & 0x7FFF), 0x8000 + ub)
    return (oa - ob).abs()


@unittest.skipUnless(is_hip() and is_gfx95_supported(), "gfx950 (MI35x) only")
class TestMuseFullVerifyOptGfx950(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        cls.device = torch.device("cuda:0")

    def test_hip_seg_reduce_parity_and_edge_cases(self):
        from sglang.kernels.ops.attention.muse_verify_balanced import (
            _launch_reduce,
            verify_plan,
        )

        dev = self.device
        torch.manual_seed(42)
        prev_env = os.environ.get("SGLANG_ROCM_MUSE_HIP_SEG_REDUCE")
        try:
            for h, segs in ((32, 256), (16, 512)):
                for case_name, cnts in (
                    ("edge_0_1_2_33_64", [0, 1, 2, 33, 64, 15, 7, 3]),
                    ("edge_single_256", [256]),
                    ("realistic_bs8", None),
                ):
                    if cnts is None:
                        bs = 8
                        seqlens = torch.linspace(
                            40960, 84000, bs, dtype=torch.int32, device=dev
                        )
                        _, seg_start, seg_count = verify_plan(seqlens, segs, 0)
                        self.assertLessEqual(int(seg_count.sum().item()), segs)
                    else:
                        bs = len(cnts)
                        seg_count = torch.tensor(cnts, dtype=torch.int32, device=dev)
                        seg_start = (
                            torch.cumsum(seg_count, 0, dtype=torch.int32) - seg_count
                        )
                    part = torch.randn(
                        (segs + 1, 8, h, 64), dtype=torch.float32, device=dev
                    )
                    maxi = (
                        torch.randn((segs + 1, 8, h), dtype=torch.float32, device=dev)
                        * 5.0
                    )
                    den = (
                        torch.rand((segs + 1, 8, h), dtype=torch.float32, device=dev)
                        + 0.05
                    )
                    den[0, 0, 0] = 0.0
                    v_scale = torch.tensor([0.42], dtype=torch.float32, device=dev)

                    for gmode in (
                        "flat2d",
                        "grouped3d",
                        "nogate",
                        "nonorm",
                        "novscale",
                    ):
                        with self.subTest(h=h, case=case_name, gmode=gmode):
                            if gmode == "flat2d":
                                gate = (
                                    torch.randn(
                                        (bs * 8, h * 64),
                                        dtype=torch.bfloat16,
                                        device=dev,
                                    )
                                    * 3.0
                                )
                                gate[0, 0] = -100.0
                                norm, vs = True, v_scale
                            elif gmode == "grouped3d":
                                gbuf = (
                                    torch.randn(
                                        (bs * 8, 4, (h // 4) * 64 + 64),
                                        dtype=torch.bfloat16,
                                        device=dev,
                                    )
                                    * 3.0
                                )
                                gate = gbuf[:, :, : (h // 4) * 64]
                                norm, vs = True, v_scale
                            elif gmode == "nogate":
                                gate, norm, vs = None, True, v_scale
                            elif gmode == "nonorm":
                                gate, norm, vs = None, False, v_scale
                            else:
                                gate = torch.randn(
                                    (bs * 8, h * 64), dtype=torch.bfloat16, device=dev
                                )
                                norm, vs = True, None

                            y_tri = torch.empty(
                                (bs * 8, h * 64), dtype=torch.bfloat16, device=dev
                            )
                            y_hip = torch.empty_like(y_tri)
                            state = (part, maxi, den, (seg_start, seg_count), vs)

                            os.environ["SGLANG_ROCM_MUSE_HIP_SEG_REDUCE"] = "0"
                            _launch_reduce(
                                state, y_tri, h * 64, 64, norm, gate, 1e-5, None
                            )
                            os.environ["SGLANG_ROCM_MUSE_HIP_SEG_REDUCE"] = "1"
                            _launch_reduce(
                                state, y_hip, h * 64, 64, norm, gate, 1e-5, None
                            )
                            torch.cuda.synchronize()

                            self.assertFalse(torch.isnan(y_hip).any())
                            if cnts and cnts[0] == 0:
                                self.assertTrue((y_hip[:8] == 0).all())
                            ulp = _bf16_ulp(y_hip, y_tri)
                            le1 = (ulp <= 1).float().mean().item() * 100.0
                            cos = F.cosine_similarity(
                                y_hip.float().flatten(),
                                y_tri.float().flatten(),
                                dim=0,
                            ).item()
                            self.assertGreaterEqual(le1, 99.98)
                            self.assertLessEqual(int(ulp.max().item()), 2)
                            self.assertGreater(cos, 0.999999)
        finally:
            if prev_env is None:
                os.environ.pop("SGLANG_ROCM_MUSE_HIP_SEG_REDUCE", None)
            else:
                os.environ["SGLANG_ROCM_MUSE_HIP_SEG_REDUCE"] = prev_env

    def test_page128_hoist4_bit_identical(self):
        import flydsl.expr as fx
        from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled

        from sglang.kernels.ops.attention.muse_verify_balanced import (
            NS,
            gqa_verify_flydsl_balanced,
            segments_for,
            verify_plan,
        )
        from sglang.kernels.ops.attention.muse_verify_flydsl import (
            QL,
            _launcher,
            gqa_verify_flydsl,
        )

        dev = self.device
        torch.manual_seed(7)
        edge_lens = [
            8,
            9,
            17,
            33,
            63,
            64,
            65,
            127,
            128,
            129,
            255,
            256,
            257,
            513,
            1025,
            4097,
        ]
        bs_e = len(edge_lens)
        sl_e = torch.tensor(edge_lens, dtype=torch.int32, device=dev)
        mp_e = (max(edge_lens) + 127) // 128
        k_e = (torch.randn((bs_e * mp_e + 8, 128, 4, 64), device=dev) * 0.5).to(
            torch.float8_e4m3fn
        )
        v_e = (torch.randn((bs_e * mp_e + 8, 128, 4, 64), device=dev) * 0.5).to(
            torch.float8_e4m3fn
        )
        bt_e = torch.arange(bs_e * mp_e, dtype=torch.int32, device=dev).reshape(
            bs_e, mp_e
        )
        q_e = torch.randn((bs_e * QL, 32, 64), dtype=torch.bfloat16, device=dev) * 0.5
        kd = torch.tensor([0.85], dtype=torch.float32, device=dev)
        vd = torch.tensor([0.65], dtype=torch.float32, device=dev)
        scale = 1.0 / 8.0

        p_opt, m_opt, d_opt, _ = gqa_verify_flydsl_balanced(
            q_e, k_e, v_e, None, sl_e, bt_e, scale, kd, vd, defer_reduce=True
        )
        segs_e = segments_for(bs_e, 4, 4)
        plan_e, _, sc_e = verify_plan(sl_e, segs_e, 0, step=4)
        self.assertLessEqual(int(sc_e.sum().item()), segs_e)
        st_e = (segs_e + 1, QL, 32)
        p_old = torch.empty((*st_e, 64), dtype=torch.float32, device=dev)
        m_old = torch.empty(st_e, dtype=torch.float32, device=dev)
        d_old = torch.empty(st_e, dtype=torch.float32, device=dev)
        _run_compiled(
            _launcher(
                32, 4, 4, k_e.stride(0), k_e.stride(1), float(scale), 1, True, NS,
                False, False, False, True, 1, False, True, 1, 0, 128, False,
            ),
            q_e, k_e.view(torch.uint8), v_e.view(torch.uint8), bt_e, sl_e, kd,
            p_old, m_old, d_old, plan_e, segs_e, segs_e, int(bt_e.stride(0)),
            int(q_e.stride(0)), int(segs_e),
            fx.Stream(torch.cuda.current_stream(dev).cuda_stream),
        )  # fmt: skip
        torch.cuda.synchronize()
        used_e = int(sc_e.sum().item())
        self.assertTrue(torch.equal(p_opt[:used_e], p_old[:used_e]))
        self.assertTrue(torch.equal(m_opt[:used_e], m_old[:used_e]))
        self.assertTrue(torch.equal(d_opt[:used_e], d_old[:used_e]))

        out_nb = torch.empty((2 * QL, 32, 64), dtype=torch.bfloat16, device=dev)
        gqa_verify_flydsl(
            q_e[: 2 * QL], k_e, v_e, out_nb, sl_e[:2], bt_e[:2], scale, kd, vd
        )
        torch.cuda.synchronize()
        self.assertFalse(torch.isnan(out_nb).any())

    def test_addr64_cutoff_3gib_pool_bit_identical(self):
        import flydsl.expr as fx
        from aiter.ops.flydsl.kernels.tensor_shim import _run_compiled

        from sglang.kernels.ops.attention.muse_verify_balanced import (
            NS,
            gqa_verify_flydsl_balanced,
            segments_for,
            verify_plan,
        )
        from sglang.kernels.ops.attention.muse_verify_flydsl import QL, _launcher

        dev = self.device
        torch.manual_seed(99)
        num_pages_3g = 1_572_864  # 3.00 GiB per K/V tensor (> 2 GiB, < 4 GiB - 4 KiB)
        k3g = torch.empty(
            (num_pages_3g, 16, 2, 64), dtype=torch.float8_e4m3fn, device=dev
        )
        v3g = torch.empty(
            (num_pages_3g, 16, 2, 64), dtype=torch.float8_e4m3fn, device=dev
        )
        k3g[:2048].fill_(0.0)
        v3g[:2048].fill_(0.0)
        bands = (1_150_000, 1_300_000, 1_450_000, num_pages_3g - 512)
        bs_t, ppr = len(bands), 256
        bt3g = torch.empty((bs_t, ppr), dtype=torch.int32, device=dev)
        for i, sp in enumerate(bands):
            bt3g[i] = torch.arange(sp, sp + ppr, dtype=torch.int32, device=dev)
            rk = (torch.randn((ppr, 16, 2, 64), device=dev) * 0.5).to(
                torch.float8_e4m3fn
            )
            rv = (torch.randn((ppr, 16, 2, 64), device=dev) * 0.5).to(
                torch.float8_e4m3fn
            )
            k3g[sp : sp + ppr] = rk
            v3g[sp : sp + ppr] = rv
            wp = sp - 1_048_576
            if 0 <= wp and wp + ppr < bands[0]:
                k3g[wp : wp + ppr] = (-rk.float()).to(torch.float8_e4m3fn)
                v3g[wp : wp + ppr] = (-rv.float()).to(torch.float8_e4m3fn)

        q3g = torch.randn((bs_t * QL, 16, 64), dtype=torch.bfloat16, device=dev) * 0.5
        sl3g = torch.tensor([4096, 4089, 4073, 4096], dtype=torch.int32, device=dev)
        kd = torch.tensor([0.85], dtype=torch.float32, device=dev)
        vd = torch.tensor([0.65], dtype=torch.float32, device=dev)
        scale = 1.0 / 8.0

        part_opt, maxi_opt, den_opt, _ = gqa_verify_flydsl_balanced(
            q3g, k3g, v3g, None, sl3g, bt3g, scale, kd, vd, defer_reduce=True
        )
        segs_tp8 = segments_for(bs_t, 2, 2) * 2
        plan_tp8, _, sc_tp8 = verify_plan(sl3g, segs_tp8, 0, step=NS)
        st_tp8 = (segs_tp8 + 1, QL, 16)
        p64 = torch.empty((*st_tp8, 64), dtype=torch.float32, device=dev)
        m64 = torch.empty(st_tp8, dtype=torch.float32, device=dev)
        d64 = torch.empty(st_tp8, dtype=torch.float32, device=dev)
        _run_compiled(
            _launcher(
                16, 2, 2, k3g.stride(0), k3g.stride(1), float(scale), 1, True, NS,
                False, False, False, True, 1, True, True, 2, 0, 16, False,
            ),
            q3g, k3g.view(torch.uint8), v3g.view(torch.uint8), bt3g, sl3g, kd,
            p64, m64, d64, plan_tp8, segs_tp8, segs_tp8, int(bt3g.stride(0)),
            int(q3g.stride(0)), int(segs_tp8 // 2),
            fx.Stream(torch.cuda.current_stream(dev).cuda_stream),
        )  # fmt: skip
        torch.cuda.synchronize()
        used_tp8 = int(sc_tp8.sum().item())
        self.assertTrue(torch.equal(part_opt[:used_tp8], p64[:used_tp8]))
        self.assertTrue(torch.equal(maxi_opt[:used_tp8], m64[:used_tp8]))
        self.assertTrue(torch.equal(den_opt[:used_tp8], d64[:used_tp8]))

        out_3g = torch.empty((bs_t * QL, 16, 64), dtype=torch.bfloat16, device=dev)
        gqa_verify_flydsl_balanced(
            q3g, k3g, v3g, out_3g, sl3g, bt3g, scale, kd, vd, defer_reduce=False
        )
        torch.cuda.synchronize()
        req = 3
        seq_len = int(sl3g[req].item())
        k_seq = k3g[bt3g[req]].reshape(-1, 2, 64)[:seq_len].float() * float(kd.item())
        v_seq = v3g[bt3g[req]].reshape(-1, 2, 64)[:seq_len].float() * float(vd.item())
        q_seq = q3g[req * QL : (req + 1) * QL].float()
        scores = (
            torch.einsum("qhd,khd->hqk", q_seq, k_seq.repeat_interleave(8, dim=1))
            * scale
        )
        qpos = (seq_len - QL) + torch.arange(QL, device=dev)[:, None]
        kpos = torch.arange(seq_len, device=dev)[None, :]
        scores = scores.masked_fill(kpos > qpos, float("-inf"))
        ref_3g = torch.einsum(
            "hqk,khd->qhd",
            torch.softmax(scores, dim=-1),
            v_seq.repeat_interleave(8, dim=1),
        )
        got_3g = out_3g[req * QL : (req + 1) * QL].float()
        self.assertLess((got_3g - ref_3g).abs().max().item(), 1e-3)
        self.assertGreater(
            F.cosine_similarity(got_3g.flatten(), ref_3g.flatten(), dim=0).item(),
            0.99999,
        )


if __name__ == "__main__":
    unittest.main()
