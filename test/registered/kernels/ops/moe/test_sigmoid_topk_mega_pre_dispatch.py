"""Fused sigmoid top-k + MegaMoE pre-dispatch: every MegaMoE buffer byte matches the
unfused chain (AOT-numerics Triton router -> mask_topk_ids -> mega_moe_pre_dispatch)."""

import sys

import pytest
import torch

from sglang.kernels.ops.moe.dsv4 import mask_topk_ids, mega_moe_pre_dispatch
from sglang.kernels.ops.moe.moe_fused_gate import moe_fused_gate
from sglang.kernels.ops.moe.sigmoid_topk_mega_pre_dispatch import (
    covered,
    sigmoid_topk_mega_pre_dispatch,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="1-gpu-small")

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")

N, K, RSF = 256, 8, 2.5
ROWS = (1, 4, 8, 16, 32, 64, 128)


def _bits(t):
    return t.contiguous().view(torch.uint8)


def _buffers(P, H, sf_stride, g):
    x = torch.randint(-128, 128, (P, H), dtype=torch.int8, device="cuda", generator=g)
    sf_store = torch.randint(
        -(2**31),
        2**31 - 1,
        (P, sf_stride),
        dtype=torch.int32,
        device="cuda",
        generator=g,
    )
    idx = torch.randint(-5, 300, (P, K), dtype=torch.int64, device="cuda", generator=g)
    w = torch.randn(P, K, device="cuda", generator=g)
    return x.view(torch.float8_e4m3fn), sf_store, idx, w


def _clone(bufs):
    return tuple(b.clone() for b in bufs)


class TestSigmoidTopkMegaPreDispatch(CustomTestCase):
    def _run(self, scores, bias, x, bufs, sf_cols, ntn, renorm, apply_scale, tw_scale):
        bx, bsf, bidx, bw = bufs
        sf = bsf[:, :sf_cols]
        sigmoid_topk_mega_pre_dispatch(
            scores,
            bias,
            x,
            bx,
            sf,
            bidx,
            bw,
            renormalize=renorm,
            routed_scaling_factor=RSF,
            apply_scale=apply_scale,
            topk_weight_scale=tw_scale,
            num_token_non_padded=ntn,
        )

    def _ref(self, scores, bias, x, bufs, sf_cols, ntn, renorm, apply_scale, tw_scale):
        bx, bsf, bidx, bw = bufs
        w, ids = moe_fused_gate(
            scores,
            bias,
            K,
            scoring_func="sigmoid",
            renormalize=renorm,
            routed_scaling_factor=RSF,
            apply_routed_scaling_factor_on_output=apply_scale,
            aot_gate_numerics=True,
        )
        if ntn is not None:
            mask_topk_ids(ids, ntn)
        mega_moe_pre_dispatch(
            x,
            ids,
            w,
            bx,
            bsf[:, :sf_cols],
            bidx,
            bw,
            quant_group_size=32,
            topk_weight_scale=tw_scale,
        )

    def _case(self, g, m, H, P, sf_stride, sdt, ties, ntn_val, mode):
        renorm, apply_scale, tw_scale = mode
        scores = torch.randn(m, N, device="cuda", generator=g) * 3
        bias = torch.randn(N, device="cuda", generator=g) * 0.05
        x = torch.randn(m, H, device="cuda", generator=g)
        if ties:
            scores = scores.mul(2).round().div(2)
            bias = bias.mul(20).round().div(20)
            x = x.mul(1000)
        x[0, : H // 2] = 0
        x = x.to(torch.bfloat16)
        scores = scores.to(sdt)
        ntn = (
            None
            if ntn_val is None
            else torch.tensor([ntn_val], dtype=torch.int32, device="cuda")
        )
        self.assertTrue(covered(scores, bias, K, x, ntn))
        sf_cols = H // 128
        ref = _buffers(P, H, sf_stride, g)
        out = _clone(ref)
        self._ref(scores, bias, x, ref, sf_cols, ntn, renorm, apply_scale, tw_scale)
        self._run(scores, bias, x, out, sf_cols, ntn, renorm, apply_scale, tw_scale)
        torch.cuda.synchronize()
        for name, a, b in zip(("x", "x_sf", "topk_idx", "topk_weights"), ref, out):
            self.assertTrue(torch.equal(_bits(a), _bits(b)), name)

    def test_parity(self):
        g = torch.Generator(device="cuda").manual_seed(0)
        modes = ((True, False, RSF), (True, True, 1.0), (False, False, RSF))
        n = 0
        for H, P, sf_stride in ((6144, 512, 48), (2304, 160, 20)):
            for sdt in (torch.float32, torch.bfloat16):
                for m in ROWS:
                    for ties in (False, True):
                        for ntn_val in (None, m, max(m - 1 - m // 3, 0), 0):
                            for mode in modes:
                                with self.subTest(
                                    H=H,
                                    dtype=sdt,
                                    m=m,
                                    ties=ties,
                                    ntn=ntn_val,
                                    mode=mode,
                                ):
                                    self._case(
                                        g, m, H, P, sf_stride, sdt, ties, ntn_val, mode
                                    )
                                    n += 1
        print(f"checked {n} cases bitwise")

    def test_full_buffer(self):
        g = torch.Generator(device="cuda").manual_seed(1)
        for m in (1, 128):
            self._case(
                g, m, 6144, m, 48, torch.float32, False, m // 2, (True, False, RSF)
            )

    def test_narrow_rows_not_covered(self):
        # A routing CTA needs a warp per token: hidden / 8 threads >= 4 warps.
        scores = torch.zeros(4, 256, device="cuda")
        bias = torch.zeros(256, device="cuda")
        for H, ok in ((256, False), (768, False), (1024, True)):
            x = torch.zeros(4, H, dtype=torch.bfloat16, device="cuda")
            self.assertEqual(covered(scores, bias, K, x, None), ok, H)

    def test_shared_sf_parity(self):
        g = torch.Generator(device="cuda").manual_seed(2)
        H, P, sf_cols = 6144, 512, 48
        for m, block_m in ((1, 64), (128, 64), (128, 128), (256, 240)):
            scores = torch.randn(m, N, device="cuda", generator=g) * 3
            bias = torch.randn(N, device="cuda", generator=g) * 0.05
            x = torch.randn(m, H, device="cuda", generator=g).to(torch.bfloat16)
            sf_rows = (m + block_m - 1) // block_m * ((block_m + 127) // 128 * 128)
            shared_ref = torch.randint(
                -(2**31),
                2**31 - 1,
                (sf_cols, sf_rows),
                dtype=torch.int32,
                device="cuda",
                generator=g,
            ).t()
            shared_out = shared_ref.clone()
            ref = _buffers(P, H, sf_cols, g)
            out = _clone(ref)
            w, ids = moe_fused_gate(
                scores,
                bias,
                K,
                scoring_func="sigmoid",
                renormalize=True,
                routed_scaling_factor=RSF,
                apply_routed_scaling_factor_on_output=False,
                aot_gate_numerics=True,
            )
            mega_moe_pre_dispatch(
                x,
                ids,
                w,
                ref[0],
                ref[1],
                ref[2],
                ref[3],
                quant_group_size=32,
                shared_x_sf=shared_ref,
                shared_block_m=block_m,
                topk_weight_scale=RSF,
            )
            sigmoid_topk_mega_pre_dispatch(
                scores,
                bias,
                x,
                out[0],
                out[1],
                out[2],
                out[3],
                renormalize=True,
                routed_scaling_factor=RSF,
                apply_scale=False,
                topk_weight_scale=RSF,
                shared_x_sf=shared_out,
                shared_block_m=block_m,
            )
            torch.cuda.synchronize()
            for name, a, b in zip(("x", "x_sf", "topk_idx", "topk_weights"), ref, out):
                self.assertTrue(torch.equal(_bits(a), _bits(b)), name)
            self.assertTrue(torch.equal(_bits(shared_ref), _bits(shared_out)))

    def test_vector_width_paths(self):
        g = torch.Generator(device="cuda").manual_seed(3)
        for H, m, P, sf_stride in (
            (6144, 256, 320, 48),  # use_vec32
            (1536, 256, 320, 12),  # use_vec16
            (1280, 256, 320, 12),  # use_vec8 (M>=256)
            (6144, 16, 64, 48),  # use_vec8 (M<256)
        ):
            with self.subTest(H=H, m=m):
                self._case(
                    g,
                    m,
                    H,
                    P,
                    sf_stride,
                    torch.bfloat16,
                    False,
                    m - 1,
                    (True, False, RSF),
                )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
