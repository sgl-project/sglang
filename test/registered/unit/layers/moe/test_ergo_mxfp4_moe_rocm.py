"""Ergo's routed experts and router on ROCm against the naive reference.

* the MXFP4 x BF16 experts kernels against a dequantize-then-matmul
  reference, with routes to other ranks' experts; the large-M module's rows of
  this rank's routes and route index, and their route norm and sum bitwise the
  two-kernel norm and weighted sum of the same routes as [T, top_k, H] rows;
  batches of 24 tokens and more (a workgroup's waves sharing activation chunks)
  at Ergo's sizes and at five chunks a wave;
* the large-M module's MXFP8-activation FlyDSL kernels (shapes of 256-column
  multiples and 512-deep multiples) within a few percent of its BF16-activation
  Triton kernel and of fp64, the same bits run to run and in any route window,
  built at load and never after;
* the FlyDSL expert kernels against the large-batch grouped Triton kernels, on
  random weights at real sizes (multi-chunk K, more than 64 sorted blocks, an
  all-remote batch) and on real checkpoint layers as EP4 ranks; a token's route
  rows bitwise the same whatever the rest of its batch;
* `ErgoMoEFeedForward` (router, Triton runner, per-route norm, shared expert)
  against `ergo_naive_reference._moe_ffn`, on random MXFP4 weights and on a
  real checkpoint layer (SGLANG_ERGO_PARTIAL_CKPT);
* all-reduce EP4 emulated on one GPU: the four ranks' routed outputs sum to the
  EP1 output;
* the router logits and top-k against the naive routing;
* the one-launch routing front (router, top-k, local ids, sort) as every rank
  of EP8, EP4 and EP2 against the Triton router on logits computed from the
  inputs and moe_align_block_size on its own ids, its row limit at 128 local
  experts, and the routed experts it feeds against the stock routing on real
  checkpoint layers as EP4 ranks, padding rows included;
* the front path's one-launch route norm and sum (each route's RMS from the
  down kernel's per-16-column sums of squares) against the two-kernel norm and
  weighted sum, into bf16 and into an fp32 buffer's rows; a token's routed sum
  bitwise the same whatever the rest of its batch;
  the shared quarter and routed sum written into the all-reduce buffer's
  halves bitwise equal to the separately computed and packed ones;
* the shared expert slice's up projection in the front's launch: routes
  unchanged, the projection against its own GEMM, its rows independent of
  the batch within a row bucket; the decode parts on the front path against
  the unfused shared quarter and routed sum (routed half bitwise), and their
  graph replays;
* a fresh layer builds its FlyDSL kernels and the route norm and sum at load
  and none when it routes a batch of any size up to M_SPLIT;
* the large-M path of a checkpoint layer's EP4 rank (local expert ids from the
  router's launch, the large-M experts' rows of this rank's routes, the indexed
  route norm and sum) bitwise the TopK module, dispatcher and MoE runner path,
  padding rows routed nowhere, the same bits on a second run, and no kernel
  built after load; its router's expert ids, slot order and weights those of
  the TopK module and dispatcher on logits built with ties; a random layer's
  large-M path builds no kernel after load at 513-8192 rows, with and without
  a padding count.
"""

import unittest

import torch

from sglang.kernels.ops.activation.activation import relu2

from sglang.srt.utils import is_hip
from sglang.test import ergo_layer_harness as harness
from sglang.test import ergo_naive_reference as naive
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.layer_ut_utils import init_single_process_dist
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=300, suite="base-b-test-1-gpu-small-amd-mi35x")

_TOKENS = (1, 5, 77, 600)

# Ergo's hidden and routed-expert intermediate sizes (the checkpoint's config: 256
# experts, top-8, 64 a rank at EP4). Up: N 4096, K 8192; down: N 8192, K 4096. Both
# projections' column tiles come in fours and K is a multiple of 512, so from 24
# tokens on a workgroup's waves share activation chunks in both.
_ERGO_SIZES = (8192, 4096)


def _report(tag, err):
    print(
        f"[ergo-moe] {tag}: max_abs={err.max_abs:.3e} max_rel={err.max_rel:.3e} "
        f"cos={err.cos:.6f}",
        flush=True,
    )


def _dequant_experts(packed, scale):
    from sglang.srt.layers.quantization.mxfp4 import _dequant_mxfp4_to_bf16_torch

    return _dequant_mxfp4_to_bf16_torch(packed, scale)


def _random_mxfp4(gen, num_experts, n, k):
    """Random packed E2M1 ``[E, n, k / 2]`` and UE8M0 scales 2^-8 .. 2^-6
    ``[E, n, k / 32]`` on the GPU: route rows of RMS ~1 to ~3."""
    packed = torch.randint(
        0, 256, (num_experts, n, k // 2), generator=gen, device="cuda", dtype=torch.int16
    ).to(torch.uint8)
    scale = torch.randint(
        119, 122, (num_experts, n, k // 32), generator=gen, device="cuda", dtype=torch.int16
    ).to(torch.uint8)
    return packed, scale


def _reference_routes(x, w1, w1_scale, w2, w2_scale, topk_ids):
    """[T, top_k, H] unweighted route rows; zero for ids outside [0, E)."""
    w1 = _dequant_experts(w1, w1_scale)
    w2 = _dequant_experts(w2, w2_scale)
    num_tokens, top_k = topk_ids.shape
    out = torch.zeros(
        (num_tokens, top_k, w2.shape[1]), dtype=torch.bfloat16, device=x.device
    )
    for t in range(num_tokens):
        for k in range(top_k):
            e = int(topk_ids[t, k])
            if 0 <= e < w1.shape[0]:
                up = x[t : t + 1] @ w1[e].t()
                h = torch.square(torch.relu(up.float())).to(torch.bfloat16)
                out[t, k] = (h @ w2[e].t())[0]
    return out


def _mxfp8_reference(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """E4M3 values (as uint8) and UE8M0 bytes a 32-value block of rows: scale
    2 ^ ceil(log2(max(amax, 1e-10) * fp32(1 / 448))), clamped to +-448, RNE."""
    m, k = x.shape
    g = x.float().view(m, k // 32, 32)
    amax = g.abs().amax(-1).clamp_min(1e-10)
    bits = (amax * torch.tensor(1.0 / 448.0, dtype=torch.float32)).view(torch.int32)
    sbyte = ((bits >> 23) & 0xFF) + ((bits & 0x7FFFFF) != 0).int()
    inv = ((254 - sbyte) << 23).view(torch.float32)
    q = (g * inv[..., None]).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
    return q.view(m, k).view(torch.uint8), sbyte.to(torch.uint8)


@unittest.skipUnless(is_hip(), "requires ROCm")
class TestMxfp4W4A16Kernel(CustomTestCase):
    def test_routes_match_dequantized_matmul(self):
        from sglang.kernels.ops.moe.mxfp4_w4a16_moe_rocm import (
            fused_experts_mxfp4_w4a16,
        )
        from sglang.srt.layers.quantization.mxfp4 import quantize_to_mxfp4

        gen = torch.Generator(device="cpu").manual_seed(0)
        num_experts, hidden, inter, top_k = 8, 512, 256, 8
        w1, w1_scale = quantize_to_mxfp4(
            torch.randn(num_experts, inter, hidden, generator=gen) * hidden**-0.5
        )
        w2, w2_scale = quantize_to_mxfp4(
            torch.randn(num_experts, hidden, inter, generator=gen) * inter**-0.5
        )
        w1, w1_scale, w2, w2_scale = (t.cuda() for t in (w1, w1_scale, w2, w2_scale))
        # 1-500 (at most M_SPLIT) run the FlyDSL expert kernels, 600 the large-M module.
        for num_tokens in (1, 3, 16, 70, 400, 500, 600):
            x = torch.randn(num_tokens, hidden, generator=gen).bfloat16().cuda()
            # Ids past the local experts stand for another rank's experts.
            ids = torch.randint(
                -1, num_experts + 3, (num_tokens, top_k), generator=gen
            ).cuda()
            weights = torch.rand(num_tokens, top_k, generator=gen).cuda()
            expected = _reference_routes(x, w1, w1_scale, w2, w2_scale, ids)
            routes = fused_experts_mxfp4_w4a16(
                x, w1, w2, w1_scale, w2_scale, weights, ids,
                activation="relu2", is_gated=False, no_combine=True,
            )
            err = harness.errors(routes, expected)
            _report(f"kernel routes T={num_tokens}", err)
            self.assertGreater(err.cos, 0.9999)
            self.assertLess(err.max_rel, 2e-2)
            nonlocal_rows = (ids < 0) | (ids >= num_experts)
            self.assertEqual(routes[nonlocal_rows].abs().max().item() if nonlocal_rows.any() else 0.0, 0.0)

            rows, route_index = fused_experts_mxfp4_w4a16(
                x, w1, w2, w1_scale, w2_scale, weights, ids,
                activation="relu2", is_gated=False, no_combine=True, no_combine_rows=True,
            )
            if route_index is None:
                self.assertTrue(torch.equal(rows, routes))
            else:
                self.assertTrue(torch.equal(route_index < 0, nonlocal_rows))
                self.assertTrue(torch.equal(_expand_routes(rows, route_index), routes))

            combined = fused_experts_mxfp4_w4a16(
                x, w1, w2, w1_scale, w2_scale, weights, ids,
                activation="relu2", is_gated=False, no_combine=False,
            )
            expected_sum = (expected.float() * weights.unsqueeze(-1)).sum(1)
            err = harness.errors(combined, expected_sum)
            _report(f"kernel combined T={num_tokens}", err)
            self.assertGreater(err.cos, 0.9999)

    def test_route_windows_leave_routes_unchanged(self):
        from sglang.kernels.ops.moe.mxfp4_w4a16_moe_large_m_rocm import (
            fused_experts_mxfp4_w4a16_large_m,
            tile_configs,
        )
        from sglang.srt.layers.quantization.mxfp4 import quantize_to_mxfp4

        gen = torch.Generator(device="cpu").manual_seed(1)
        num_experts, hidden, inter, top_k = 16, 1024, 512, 8
        w1, w1_scale = quantize_to_mxfp4(
            torch.randn(num_experts, inter, hidden, generator=gen) * hidden**-0.5
        )
        w2, w2_scale = quantize_to_mxfp4(
            torch.randn(num_experts, hidden, inter, generator=gen) * inter**-0.5
        )
        w1, w1_scale, w2, w2_scale = (t.cuda() for t in (w1, w1_scale, w2, w2_scale))
        # Both tile sets; a quarter of the routes are local, as at EP4.
        for num_tokens in (1500, 5000):
            x = torch.randn(num_tokens, hidden, generator=gen).bfloat16().cuda()
            ids = _other_rank_ids(
                torch.randint(-1, 4 * num_experts, (num_tokens, top_k), generator=gen),
                num_experts,
            ).cuda()
            block_m = tile_configs(num_tokens)[0].block_m
            whole = _expand_routes(
                *fused_experts_mxfp4_w4a16_large_m(
                    x, w1, w2, w1_scale, w2_scale, ids, window_rows=1 << 30
                )
            )
            for blocks in (1, 3, 40):
                windowed = _expand_routes(
                    *fused_experts_mxfp4_w4a16_large_m(
                        x, w1, w2, w1_scale, w2_scale, ids, window_rows=blocks * block_m
                    )
                )
                self.assertTrue(torch.equal(windowed, whole), f"{num_tokens=} {blocks=}")

    def test_indexed_route_sum_matches_two_kernel_path(self):
        """The route norm and sum of the large-M module's rows of this rank's routes
        (expert_rmsnorm_weighted_sum_indexed) bitwise equal to the in-place norm
        and weighted sum (expert_rmsnorm_weighted_sum) of the same routes as
        [T, top_k, H] rows with zero rows for other ranks' routes, at Ergo's hidden
        width (8192), both tile sets, in one and several route windows, with tokens
        whose routes are all another rank's. (The two paths' fp32 sums of squares
        are compiled alike at this width; at 1024-4096 they differ in a few
        elements by one bf16 ulp.)"""
        from sglang.kernels.ops.moe.ep_moe_kernels import (
            expert_rmsnorm_weighted_sum,
            expert_rmsnorm_weighted_sum_indexed,
        )
        from sglang.kernels.ops.moe.mxfp4_w4a16_moe_large_m_rocm import (
            fused_experts_mxfp4_w4a16_large_m,
        )

        num_experts, hidden, inter, top_k = 16, 8192, 512, 8
        gen = torch.Generator(device="cuda").manual_seed(4)
        cpu = torch.Generator(device="cpu").manual_seed(5)

        def random_mxfp4(n, k):
            packed = torch.randint(
                0, 256, (num_experts, n, k // 2), generator=gen, device="cuda", dtype=torch.int16
            ).to(torch.uint8)
            # UE8M0 scales 2^-8 .. 2^-6: route rows of RMS ~1 to ~3.
            scale = torch.randint(
                119, 122, (num_experts, n, k // 32), generator=gen, device="cuda", dtype=torch.int16
            ).to(torch.uint8)
            return packed, scale

        w1, w1_scale = random_mxfp4(inter, hidden)
        w2, w2_scale = random_mxfp4(hidden, inter)
        scales = 1.0 + 0.1 * torch.randn(num_experts, hidden, generator=gen, device="cuda")
        for num_tokens, window_rows in ((600, None), (2500, None), (5000, None), (5000, 1024)):
            x = torch.randn(num_tokens, hidden, generator=gen, device="cuda").bfloat16()
            ids = torch.randint(-1, 4 * num_experts, (num_tokens, top_k), generator=cpu)
            ids[:7] = num_experts + 1  # tokens with no route on this rank
            ids = _other_rank_ids(ids, num_experts).cuda()
            weights = torch.rand(num_tokens, top_k, generator=gen, device="cuda")
            rows, route_index = fused_experts_mxfp4_w4a16_large_m(
                x, w1, w2, w1_scale, w2_scale, ids, window_rows=window_rows
            )
            local_ids = ids.masked_fill(ids == num_experts, -1)
            ref = expert_rmsnorm_weighted_sum(
                _expand_routes(rows, route_index), local_ids, weights, scales, 1e-6
            )
            got = expert_rmsnorm_weighted_sum_indexed(
                rows, route_index, ids, weights, scales, 1e-6
            )
            tag = f"indexed route sum T={num_tokens} window_rows={window_rows}"
            self.assertTrue(torch.equal(got, ref), tag)
            self.assertEqual(got[:7].abs().max().item(), 0.0, tag)
            print(f"[ergo-moe] {tag}: bitwise the two-kernel path", flush=True)

    def test_build_compiles_every_pass_size(self):
        from sglang.kernels.ops.moe import mxfp4_w4a16_moe_large_m_rocm as large_m
        from sglang.srt.layers.quantization.mxfp4 import quantize_to_mxfp4

        def num_compiled():
            caches = large_m._mxfp4_w4a16_large_m_kernel.device_caches
            return sum(len(cache[0]) for cache in caches.values())

        gen = torch.Generator(device="cpu").manual_seed(2)
        num_experts, hidden, inter, top_k = 16, 1536, 768, 8
        w1, w1_scale = quantize_to_mxfp4(
            torch.randn(num_experts, inter, hidden, generator=gen) * hidden**-0.5
        )
        w2, w2_scale = quantize_to_mxfp4(
            torch.randn(num_experts, hidden, inter, generator=gen) * inter**-0.5
        )
        w1, w1_scale, w2, w2_scale = (t.cuda() for t in (w1, w1_scale, w2, w2_scale))
        large_m.build(w1, w2, w1_scale, w2_scale, top_k=top_k)
        built = num_compiled()
        # Odd and even token counts, both tile sets, one and several windows.
        for num_tokens in (513, 600, 777, 2047, 2048, 2049, 3001, 4096, 4097, 5000):
            x = torch.randn(num_tokens, hidden, generator=gen).bfloat16().cuda()
            ids = _other_rank_ids(
                torch.randint(-1, 4 * num_experts, (num_tokens, top_k), generator=gen),
                num_experts,
            ).cuda()
            for window_rows in (None, large_m.WINDOW_ROWS, 1024):
                large_m.fused_experts_mxfp4_w4a16_large_m(
                    x, w1, w2, w1_scale, w2_scale, ids, window_rows=window_rows
                )
                self.assertEqual(num_compiled(), built, f"{num_tokens=} {window_rows=}")

    def test_w4a8_rows_near_bf16_activations(self):
        """Shapes of a multiple of 256 columns and 512 depth run the MXFP8-activation
        FlyDSL kernels (64-row blocks): their rows of this rank's routes within a few
        percent of the BF16-activation Triton kernel's (explicit tiles) and of an
        fp64 reference on the dequantized weights, with the same route locality, at
        pass sizes around the tile and window bounds; the same bits in one and
        several route windows and run to run; the token rows' quantization exact on
        values already on the E4M3 grid and bit for bit the MXFP8 rule."""
        from sglang.kernels.ops.moe import mxfp4_w4a8_moe_large_m_gfx950 as w4a8
        from sglang.kernels.ops.moe.mxfp4_w4a16_moe_large_m_rocm import (
            fused_experts_mxfp4_w4a16_large_m,
            tile_configs,
        )

        num_experts, hidden, inter, top_k = 16, 1024, 512, 8
        self.assertTrue(w4a8.fits(inter, hidden) and w4a8.fits(hidden, inter))
        gen = torch.Generator(device="cuda").manual_seed(6)
        cpu = torch.Generator(device="cpu").manual_seed(7)
        w1, w1_scale = _random_mxfp4(gen, num_experts, inter, hidden)
        w2, w2_scale = _random_mxfp4(gen, num_experts, hidden, inter)
        w1d = _dequant_experts(w1, w1_scale).double()
        w2d = _dequant_experts(w2, w2_scale).double()

        # E4M3 grid values with a power-of-two scale a group quantize exactly
        grid = torch.tensor([0.0, 0.25, -1.5, 448.0, -3.0, 0.015625], device="cuda")
        xq = grid.repeat(2 * 1024 // grid.numel() + 1)[: 2 * 1024].view(2, 1024).bfloat16()
        q, qs = w4a8.quantize_rows(xq)
        back = q.view(torch.float8_e4m3fn).float().view(2, 32, 32) * torch.exp2(
            qs.float() - 127
        ).view(2, 32, 1)
        self.assertTrue(torch.equal(back.view(2, 1024), xq.float()))

        # The MXFP8 rule, bit for bit: blocks of a wide magnitude range, amax at
        # and next to 448 x 2^e, all-zero and tiny blocks.
        xr = torch.randn(64, 1024, generator=gen, device="cuda") * torch.exp2(
            torch.randint(-30, 30, (64, 32), generator=gen, device="cuda").float()
        ).repeat_interleave(32, dim=1)
        xr[0, :32] = 0.0
        xr[1, :32] *= 1e-12
        xr[2:5, :32] = 0.01
        xr[2, 5], xr[3, 5], xr[4, 5] = 448.0 * 2.0**-7, 450.0 * 2.0**3, -446.0
        xr = xr.bfloat16()
        q, qs = w4a8.quantize_rows(xr)
        ref_q, ref_s = _mxfp8_reference(xr)
        self.assertTrue(torch.equal(q, ref_q))
        self.assertTrue(torch.equal(qs, ref_s))

        for num_tokens in (513, 2048, 4097, 5000):
            x = torch.randn(num_tokens, hidden, generator=gen, device="cuda").bfloat16()
            ids = torch.randint(-1, 4 * num_experts, (num_tokens, top_k), generator=cpu)
            ids[:5] = num_experts + 1  # tokens with no route on this rank
            ids = _other_rank_ids(ids, num_experts).cuda()
            got = fused_experts_mxfp4_w4a16_large_m(x, w1, w2, w1_scale, w2_scale, ids)
            again = fused_experts_mxfp4_w4a16_large_m(x, w1, w2, w1_scale, w2_scale, ids)
            windowed = fused_experts_mxfp4_w4a16_large_m(
                x, w1, w2, w1_scale, w2_scale, ids, window_rows=1024
            )
            up_cfg, down_cfg = tile_configs(num_tokens)
            ref = fused_experts_mxfp4_w4a16_large_m(
                x, w1, w2, w1_scale, w2_scale, ids, up_cfg=up_cfg, down_cfg=down_cfg
            )
            tag = f"W4A8 large-M T={num_tokens}"
            self.assertTrue(torch.equal(got[1] < 0, ref[1] < 0), tag)
            rows = _expand_routes(*got)
            self.assertTrue(torch.equal(rows, _expand_routes(*again)), tag)
            self.assertTrue(torch.equal(rows, _expand_routes(*windowed)), tag)
            bf16 = _expand_routes(*ref).double()
            # fp64 reference of a sample of local routes
            loc = (ids < num_experts).nonzero()[:256].tolist()
            exact = torch.stack([
                (torch.square(torch.relu(x[t].double() @ w1d[int(ids[t, k])].t()))) @ w2d[int(ids[t, k])].t()
                for t, k in loc
            ])
            pick = torch.stack([rows[t, k] for t, k in loc]).double()
            pick_bf16 = torch.stack([bf16[t, k] for t, k in loc])
            rel_bf16 = ((rows.double() - bf16).norm() / bf16.norm()).item()
            rel_exact = ((pick - exact).norm() / exact.norm()).item()
            rel_exact_bf16 = ((pick_bf16 - exact).norm() / exact.norm()).item()
            print(f"[ergo-moe] {tag}: rel-L2 vs BF16 activations {rel_bf16:.4f}, vs fp64 {rel_exact:.4f} "
                  f"(BF16 activations vs fp64 {rel_exact_bf16:.4f})", flush=True)
            self.assertLess(rel_bf16, 0.05, tag)
            self.assertLess(rel_exact, 0.05, tag)

    def test_w4a8_up_rows_bit_exact(self):
        """The up projection's MXFP8 rows and scales bit for bit against the
        reference quantizer on bf16(relu(bf16(acc))^2), where the accumulator is
        exact: integer E4M3 activations whose blocks each hold 448 (scale 1, so
        their quantization is exact), E2M1 weights at scale 1 (multiples of 0.5),
        and |acc| < 2^22, so every fp32 sum order gives the same value."""
        from sglang.kernels.ops.moe import mxfp4_w4a8_moe_large_m_gfx950 as w4a8
        from sglang.kernels.ops.moe.mxfp4_w4a16_moe_large_m_rocm import (
            moe_align_block_size,
        )

        num_experts, hidden, inter, top_k, num_tokens = 4, 1024, 512, 2, 300
        gen = torch.Generator(device="cuda").manual_seed(11)
        w1, _ = _random_mxfp4(gen, num_experts, inter, hidden)
        w1_scale = torch.full((num_experts, inter, hidden // 32), 127, dtype=torch.uint8, device="cuda")
        grid = torch.arange(256, dtype=torch.int16).to(torch.uint8).view(torch.float8_e4m3fn).float()
        grid = grid[torch.isfinite(grid) & (grid == grid.round()) & (grid.abs() <= 448)].unique().cuda()
        pick = torch.randint(0, grid.numel(), (num_tokens, hidden), generator=gen, device="cuda")
        x = grid[pick].view(num_tokens, hidden // 32, 32)
        x[:, :, 0] = 448.0
        x = x.view(num_tokens, hidden).bfloat16()
        ids = torch.randint(0, num_experts, (num_tokens, top_k), generator=gen, device="cuda", dtype=torch.int32)

        xq, xs = w4a8.quantize_rows(x)
        self.assertTrue(bool((xs == 127).all()))
        sorted_ids, expert_ids, num_post = moe_align_block_size(ids, w4a8.BLOCK_M, num_experts + 1)
        blocks = -(-sorted_ids.numel() // w4a8.BLOCK_M)
        up = torch.empty((blocks * w4a8.BLOCK_M, inter), dtype=torch.uint8, device="cuda")
        up_scale = torch.empty((blocks * w4a8.BLOCK_M, inter // 32), dtype=torch.uint8, device="cuda")
        w4a8.grouped_gemm(
            xq, xs, w1, w1_scale, sorted_ids, expert_ids, num_post, num_routes=num_tokens * top_k,
            a_div=top_k, out=up, out_scale=up_scale, first_m_block=0, num_m_blocks=blocks,
        )
        w1d = _dequant_experts(w1, w1_scale).double()
        pos = (sorted_ids < num_tokens * top_k).nonzero().flatten()
        routes = sorted_ids[pos].long()
        tok, expert = routes // top_k, ids.flatten()[routes].long()
        acc = torch.empty((routes.numel(), inter), dtype=torch.float64, device="cuda")
        for e in range(num_experts):
            sel = expert == e
            acc[sel] = x[tok[sel]].double() @ w1d[e].t()
        self.assertTrue(bool((acc.abs() < 2**22).all()))
        relu2 = torch.square(torch.relu(acc.float().bfloat16().float())).bfloat16()
        ref_q, ref_s = _mxfp8_reference(relu2)
        self.assertTrue(torch.equal(up[pos], ref_q))
        self.assertTrue(torch.equal(up_scale[pos], ref_s))

    def test_w4a8_built_at_load(self):
        """build() compiles the FlyDSL pair and the row quantizer of a fitting shape,
        and no pass size, window or batch of all-remote routes compiles another."""
        from aiter.ops.flydsl.kernels import tensor_shim

        from sglang.kernels.ops.moe import mxfp4_w4a8_moe_large_m_gfx950 as w4a8
        from sglang.kernels.ops.moe import mxfp4_w4a16_moe_large_m_rocm as large_m

        num_experts, hidden, inter, top_k = 16, 1024, 512, 8
        gen = torch.Generator(device="cuda").manual_seed(8)
        cpu = torch.Generator(device="cpu").manual_seed(9)
        w1, w1_scale = _random_mxfp4(gen, num_experts, inter, hidden)
        w2, w2_scale = _random_mxfp4(gen, num_experts, hidden, inter)
        built = []
        first_launch = tensor_shim._compile_and_run

        def counted(exe, *args):
            built.append(exe)
            return first_launch(exe, *args)

        w4a8._build.cache_clear()
        w4a8._quantize_rows_kernel.device_caches.clear()
        tensor_shim._compile_and_run = counted
        try:
            large_m.build(w1, w2, w1_scale, w2_scale, top_k=top_k)
            self.assertEqual(len(built), 2)
            self.assertEqual(w4a8._build.cache_info().currsize, 2)
            quant_at_load = _triton_variants(w4a8._quantize_rows_kernel)
            self.assertEqual(quant_at_load, 1)
            triton_at_load = _triton_variants(large_m._mxfp4_w4a16_large_m_kernel)
            for num_tokens in (513, 777, 2048, 2049, 4096, 4097, 8192):
                x = torch.randn(num_tokens, hidden, generator=gen, device="cuda").bfloat16()
                ids = _other_rank_ids(
                    torch.randint(-1, 4 * num_experts, (num_tokens, top_k), generator=cpu),
                    num_experts,
                ).cuda()
                for window_rows in (None, large_m.WINDOW_ROWS, 1024):
                    large_m.fused_experts_mxfp4_w4a16_large_m(
                        x, w1, w2, w1_scale, w2_scale, ids, window_rows=window_rows
                    )
            large_m.fused_experts_mxfp4_w4a16_large_m(
                x, w1, w2, w1_scale, w2_scale, torch.full_like(ids, num_experts)
            )
        finally:
            tensor_shim._compile_and_run = first_launch
        self.assertEqual(len(built), 2)
        self.assertEqual(w4a8._build.cache_info().currsize, 2)
        self.assertEqual(_triton_variants(w4a8._quantize_rows_kernel), quant_at_load)
        self.assertEqual(_triton_variants(large_m._mxfp4_w4a16_large_m_kernel), triton_at_load)

    def test_wave_items_match_dequantized_matmul(self):
        """Batches of 24 tokens and more (a wave an item) against the
        dequantize-then-matmul reference, on shapes whose column tiles come in
        fours and whose K is a multiple of 512, so a workgroup's four waves share
        each activation chunk and load scales four chunks at a time:

        * hidden 2560, intermediate 2048: up K 2560 is 5 chunks of 512 a wave
          (the second four-chunk scale load has one live chunk, and the staged
          scales are replaced after chunk 3); down K 2048 is 4 chunks;
        * Ergo's sizes: up K 8192 is 16 chunks a wave, down K 4096 is 8.

        At 200 tokens a wave takes more than one item."""
        num_experts, top_k = 16, 8
        gen = torch.Generator(device="cuda").manual_seed(4)
        cpu = torch.Generator(device="cpu").manual_seed(5)
        for hidden, inter in ((2560, 2048), _ERGO_SIZES):
            w1, w1_scale = _random_mxfp4(gen, num_experts, inter, hidden)
            w2, w2_scale = _random_mxfp4(gen, num_experts, hidden, inter)
            for num_tokens in (24, 40, 200):
                # each token's 8 distinct experts of twice the local ones (the rest stand for another rank's)
                ids = torch.stack(
                    [torch.randperm(2 * num_experts, generator=cpu)[:top_k] for _ in range(num_tokens)]
                ).cuda()
                x = torch.randn(num_tokens, hidden, generator=gen, device="cuda").bfloat16()
                with torch.no_grad():
                    routes = _flydsl_routes(x, w1, w2, w1_scale, w2_scale, ids)
                expected = _reference_routes(x, w1, w1_scale, w2, w2_scale, ids)
                err = harness.errors(routes, expected)
                _report(f"FlyDSL wave items H={hidden} I={inter} T={num_tokens}", err)
                self.assertGreater(err.cos, 0.9999)
                self.assertLess(err.max_rel, 2e-2)
                self.assertEqual(torch.count_nonzero(routes[ids >= num_experts]).item(), 0)

    def test_small_batch_real_sizes(self):
        """The FlyDSL kernels against the large-batch grouped Triton GEMMs
        (summation order differs), on random MXFP4 weights at real sizes."""

        # Up K = 2560 = 20 * 128: span 4, 5 chunks of 512 over the 4 waves.
        # Down K = 1408 = 11 * 128: span 1, 11 chunks of 128 over the 4 waves.
        num_experts, hidden, inter, top_k = 128, 2560, 1408, 8
        gen = torch.Generator(device="cuda").manual_seed(0)
        cpu = torch.Generator(device="cpu").manual_seed(1)
        w1, w1_scale = _random_mxfp4(gen, num_experts, inter, hidden)
        w2, w2_scale = _random_mxfp4(gen, num_experts, hidden, inter)
        # Ids past the local experts stand for another rank's experts.
        all_remote = torch.randint(
            num_experts, 2 * num_experts, (16, top_k), generator=cpu
        )
        all_remote[::2] = -1
        cases = {
            "T=1": torch.randperm(num_experts + 4, generator=cpu)[:top_k].view(1, -1),
            # One route an expert: more than 64 sorted blocks.
            "T=16 spread": torch.randperm(num_experts + 8, generator=cpu)[
                : 16 * top_k
            ].view(16, -1),
            # Nine local experts: blocks of many routes.
            "T=16 dense": torch.stack(
                [torch.randperm(10, generator=cpu)[:top_k] - 1 for _ in range(16)]
            ),
            "T=16 all remote": all_remote,
        }
        # Verify-sized and larger batches (18 tokens: a workgroup an item; 36 and up: a wave
        # an item): each token's 8 distinct experts of 4x the local ones (the rest stand for
        # the other ranks'), up to 4096 routes in 317 sorted blocks.
        for num_tokens in (18, 36, 72, 512):
            cases[f"T={num_tokens}"] = torch.stack(
                [torch.randperm(4 * num_experts, generator=cpu)[:top_k] for _ in range(num_tokens)]
            )
        # Every route local, eight experts: blocks of 16 routes a few times over a lane's 64.
        cases["T=512 dense"] = torch.stack(
            [torch.randperm(8, generator=cpu) for _ in range(512)]
        )
        spread = cases["T=16 spread"]
        local_spread = spread[(spread >= 0) & (spread < num_experts)]
        self.assertGreater(torch.unique(local_spread).numel(), 64)

        for tag, ids in cases.items():
            ids = ids.cuda()
            x = torch.randn(ids.shape[0], hidden, generator=gen, device="cuda").bfloat16()
            with torch.no_grad():
                routes = _flydsl_routes(x, w1, w2, w1_scale, w2_scale, ids)
                expected = _grouped_routes(x, w1, w2, w1_scale, w2_scale, ids)
            remote = (ids < 0) | (ids >= num_experts)
            self.assertEqual(torch.count_nonzero(routes[remote]).item(), 0)
            if remote.all():
                print(f"[ergo-moe] FlyDSL real sizes {tag}: all rows zero", flush=True)
                continue
            err = harness.errors(routes[~remote], expected[~remote])
            _report(f"FlyDSL vs grouped real sizes {tag}", err)
            self.assertGreaterEqual(err.cos, 0.99999)
            self.assertLess(err.max_rel, 2e-2)

    def test_route_rows_independent_of_batch(self):
        """A token's route rows are bitwise the same in two batches of one kernel
        configuration whose other tokens differ (other experts, other positions),
        and in a second run of the same batch."""
        num_experts, top_k = 128, 8
        gen = torch.Generator(device="cuda").manual_seed(2)
        cpu = torch.Generator(device="cpu").manual_seed(3)

        def routes(num, low, high):
            # each token's 8 distinct experts of [low, high); ids past the local ones are another rank's
            return torch.stack([low + torch.randperm(high - low, generator=cpu)[:top_k] for _ in range(num)])

        # 2560 / 1408: wave items load their own activations and scales (22 up column tiles, down K 1408 = 11 * 128);
        # 4096 / 2048: column tiles in fours and K a multiple of 512 in both projections, so wave items share
        # activation chunks
        for hidden, inter in ((2560, 1408), (4096, 2048)):
            w1, w1_scale = _random_mxfp4(gen, num_experts, inter, hidden)
            w2, w2_scale = _random_mxfp4(gen, num_experts, hidden, inter)
            # (shared tokens, smaller batch, larger batch): a workgroup an item (2-23 tokens), a wave an item (24-512)
            for shared, small, large in ((2, 3, 23), (8, 24, 512)):
                x_s = torch.randn(shared, hidden, generator=gen, device="cuda").bfloat16()
                ids_s = routes(shared, 0, num_experts // 2)
                # the other tokens: different experts in the two batches; the shared rows first, then last
                x_a = torch.cat([x_s, torch.randn(small - shared, hidden, generator=gen, device="cuda").bfloat16()])
                ids_a = torch.cat([ids_s, routes(small - shared, 0, 2 * num_experts)])
                x_b = torch.cat([torch.randn(large - shared, hidden, generator=gen, device="cuda").bfloat16(), x_s])
                ids_b = torch.cat([routes(large - shared, num_experts // 2, 2 * num_experts), ids_s])
                with torch.no_grad():
                    out_a = _flydsl_routes(x_a, w1, w2, w1_scale, w2_scale, ids_a.cuda())
                    again = _flydsl_routes(x_a, w1, w2, w1_scale, w2_scale, ids_a.cuda())
                    out_b = _flydsl_routes(x_b, w1, w2, w1_scale, w2_scale, ids_b.cuda())
                tag = f"FlyDSL route rows (H={hidden}, I={inter}) of {shared} tokens in batches of {small} and {large}"
                self.assertTrue(torch.equal(out_a, again), f"{tag}: second run")
                self.assertTrue(torch.equal(out_a[:shared], out_b[large - shared :]), tag)
                self.assertGreater(out_a[:shared].abs().max().item(), 0.0)
                print(f"[ergo-moe] {tag}: bitwise equal, second run equal", flush=True)


def _local_ids(topk_ids, num_experts):
    ids = topk_ids.to(torch.int32, copy=True)
    ids.masked_fill_((ids < 0) | (ids >= num_experts), -1)
    return ids


def _flydsl_routes(x, w1, w2, w1_scale, w2_scale, topk_ids):
    """[T, top_k, H] route rows of the FlyDSL expert kernels on moe_align's sort."""
    from sglang.kernels.ops.moe.ergo_decode_experts_gfx950 import ergo_decode_experts
    from sglang.srt.layers.moe.moe_runner.triton_utils.moe_align_block_size import (
        moe_align_block_size,
    )

    ids = _local_ids(topk_ids, w1.shape[0])
    sort = moe_align_block_size(ids, 16, w1.shape[0])
    down, _ = ergo_decode_experts(x.contiguous(), w1, w2, w1_scale, w2_scale, ids, *sort)
    return down.view(*topk_ids.shape, -1)


def _other_rank_ids(topk_ids, num_experts):
    """Local expert ids as the large-M module takes them: int32, num_experts for
    another rank's expert."""
    ids = topk_ids.to(torch.int32, copy=True)
    return ids.masked_fill_((ids < 0) | (ids >= num_experts), num_experts)


def _expand_routes(rows, route_index):
    """[T, top_k, H] route rows from the large-M module's rows of this rank's
    routes and route index, zero rows for other ranks' routes."""
    routes = rows[route_index.clamp_min(0)]
    return routes.masked_fill_((route_index < 0).unsqueeze(-1), 0)


def _grouped_routes(x, w1, w2, w1_scale, w2_scale, topk_ids):
    """[T, top_k, H] route rows of the grouped Triton GEMMs (the large-batch path's
    BF16-activation kernel, its tiles given explicitly)."""
    from sglang.kernels.ops.moe.mxfp4_w4a16_moe_large_m_rocm import (
        fused_experts_mxfp4_w4a16_large_m,
        tile_configs,
    )

    ids = _other_rank_ids(topk_ids, w1.shape[0])
    up_cfg, down_cfg = tile_configs(x.shape[0])
    return _expand_routes(
        *fused_experts_mxfp4_w4a16_large_m(
            x, w1, w2, w1_scale, w2_scale, ids, up_cfg=up_cfg, down_cfg=down_cfg
        )
    )


@unittest.skipUnless(is_hip(), "requires ROCm")
@unittest.skipUnless(
    harness.partial_checkpoint() is not None,
    f"set {harness.PARTIAL_CHECKPOINT_ENV} to a checkpoint dir with layers 0-3",
)
class TestSmallBatchExpertsCheckpoint(CustomTestCase):
    """The FlyDSL expert kernels against the grouped Triton GEMMs on the inputs a
    checkpoint layer's EP4 rank hands the experts (summation order differs)."""

    @classmethod
    def setUpClass(cls):
        init_single_process_dist(master_port=29652)

    def test_matches_grouped_gemm(self):
        from sglang.kernels.ops.moe import mxfp4_w4a16_moe_rocm as rocm_moe
        from sglang.srt.models.ergo import ErgoMoEFeedForward

        ckpt = harness.partial_checkpoint()
        # the sizes the random-weight wave-item test checks against the dequantized reference
        self.assertEqual((ckpt.config["hidden_size"], ckpt.config["moe_intermediate_size"]), _ERGO_SIZES)
        config = harness.ergo_config({**ckpt.config, "max_position_embeddings": 4096})
        original = rocm_moe.fused_experts_mxfp4_w4a16
        for layer_id in (1, 2, 3):
            weights = ckpt.layer_weights(layer_id)
            weights = {k: v for k, v in weights.items() if k.startswith("feed_forward.")}
            for rank in (0, 3):
                with harness.ergo_context(ep_size=4, ep_rank=rank):
                    moe = ErgoMoEFeedForward(
                        config, layer_id=layer_id, quant_config=harness.mxfp4_config(),
                        prefix=f"model.layers.{layer_id}.feed_forward",
                    )
                    harness.load_into(moe, weights, prefix="feed_forward.")
                # the stock routing's inputs to the expert kernels
                moe.front_rows = 0
                for num_tokens in (1, 2, 4, 8, 16, 18, 36, 72, 112, 512):
                    gen = torch.Generator(device="cpu").manual_seed(300 + num_tokens)
                    x = torch.randn(num_tokens, config.hidden_size, generator=gen).bfloat16().cuda()
                    seen = []

                    def capture(*args, **kwargs):
                        seen.append(args)
                        return original(*args, **kwargs)

                    rocm_moe.fused_experts_mxfp4_w4a16 = capture
                    try:
                        with torch.no_grad(), harness.ergo_context(ep_size=4, ep_rank=rank):
                            moe._routed_experts(x)
                    finally:
                        rocm_moe.fused_experts_mxfp4_w4a16 = original
                    hidden, w1, w2, w1_scale, w2_scale, _, ids = seen[0]
                    with torch.no_grad():
                        actual = _flydsl_routes(hidden, w1, w2, w1_scale, w2_scale, ids)
                        expected = _grouped_routes(hidden, w1, w2, w1_scale, w2_scale, ids)
                    remote = (ids < 0) | (ids >= w1.shape[0])
                    zero = actual[remote].abs().max().item() if remote.any() else 0.0
                    local = ~remote
                    self.assertEqual(zero, 0.0)
                    tag = (f"FlyDSL vs grouped layer {layer_id} rank {rank} T={num_tokens} "
                           f"local routes {int(local.sum())} remote max {zero:.1e}")
                    if not local.any():
                        print(f"[ergo-moe] {tag}", flush=True)
                        continue
                    err = harness.errors(actual[local], expected[local])
                    _report(tag, err)
                    self.assertGreaterEqual(err.cos, 0.99999)
                    self.assertLess(err.max_rel, 2e-2)
                del moe
            del weights
            torch.cuda.empty_cache()


@unittest.skipUnless(is_hip(), "requires ROCm")
class TestExpertRmsnormRouteSum(CustomTestCase):
    def test_matches_two_kernel_path(self):
        """expert_rmsnorm_route_sum (each route's RMS from per-16-column sums of squares) against
        expert_rmsnorm_weighted_sum (in-place norm, then the weighted sum) at the front's row counts, with routes to
        other ranks' experts whose rows hold NaN: equal but for the RMS's fp32 summation order (a token's sum within
        a bf16 rounding step of the reference); into a new bf16 tensor and into the second half of an fp32 [2T, H]
        buffer (the packed all-reduce layout), the latter the former stored exactly."""
        from sglang.kernels.ops.moe.ep_moe_kernels import expert_rmsnorm_weighted_sum
        from sglang.kernels.ops.moe.ergo import expert_rmsnorm_route_sum

        gen = torch.Generator(device="cpu").manual_seed(11)
        hidden, top_k, num_local = 8192, 8, 64
        scales = (1 + 0.5 * torch.randn(num_local, hidden, generator=gen)).float().cuda()
        for num_tokens in (1, 7, 14, 21, 56, 112, 512):
            routes = (3 * torch.randn(num_tokens, top_k, hidden, generator=gen)).bfloat16().cuda()
            ids = torch.randint(-1, num_local, (num_tokens, top_k), generator=gen).int().cuda()
            sumsq = routes.float().square().view(num_tokens, top_k, hidden // 16, 16).sum(-1)
            routes[ids < 0] = float("nan")
            sumsq[ids < 0] = float("nan")
            weights = torch.rand(num_tokens, top_k, generator=gen).float().cuda()
            ref = expert_rmsnorm_weighted_sum(routes.clone(), ids, weights, scales, 1e-12)
            got = expert_rmsnorm_route_sum(routes, sumsq, ids, weights, scales, 1e-12)
            tag = f"route norm + sum T={num_tokens}"
            self.assertEqual(got.dtype, torch.bfloat16, tag)
            self.assertTrue(torch.isfinite(got).all(), tag)
            diff = (got.float() - ref.float()).abs()
            # a route's rstd may differ by an ulp, so its normalized bf16 value by one rounding step
            bound = weights.sum(-1, keepdim=True) * ref.float().abs().amax(-1, keepdim=True) * 2.0**-7 + 1e-6
            self.assertTrue((diff <= bound).all(), f"{tag}: max diff {diff.max().item():.3e}")
            combined = torch.empty(2 * num_tokens, hidden, dtype=torch.float32, device="cuda")
            expert_rmsnorm_route_sum(routes, sumsq, ids, weights, scales, 1e-12, out=combined[num_tokens:])
            self.assertTrue(torch.equal(combined[num_tokens:], got.float()), tag)
            # past ROUTE_RSTD_TOKENS the RMS comes from a launch of its own: the same bits as a narrow batch
            head = min(num_tokens, 21)
            narrow = expert_rmsnorm_route_sum(
                routes[:head].contiguous(), sumsq[:head].contiguous(), ids[:head], weights[:head], scales, 1e-12
            )
            self.assertTrue(torch.equal(narrow, got[:head]), tag)
            print(
                f"[ergo-moe] {tag}: {int((diff > 0).sum())} of {diff.numel()} values differ from the two-kernel "
                f"path (max {diff.max().item():.3e}); fp32 out = bf16 out",
                flush=True,
            )


def _group_sets(sorted_ids, expert_ids, num_post):
    """{expert id: sorted route ids} of a block-16 sort (the order inside a group is free)."""
    blocks = int(num_post.item()) // 16
    eids = expert_ids[:blocks].tolist()
    return {
        e: torch.cat([sorted_ids[b * 16 : (b + 1) * 16] for b, x in enumerate(eids) if x == e]).sort().values
        for e in set(eids)
    }


def _front(x, gate, bias, counter, rank, num_local=64, num_valid=None, scale=2.83):
    from sglang.kernels.ops.moe.ergo_decode_front_gfx950 import ergo_decode_front

    return ergo_decode_front(
        x, gate, bias, counter, top_k=8, first_local=num_local * rank, num_local=num_local,
        routed_scaling_factor=scale, num_valid=num_valid,
    )


def _front_ranks(x, gate, bias, counter, num_local, **kwargs):
    """Every EP rank's front outputs, each route's expert id over all ranks (-1 where no rank holds the route)
    and how many ranks hold each route."""
    fronts = [_front(x, gate, bias, counter, r, num_local, **kwargs) for r in range(gate.shape[0] // num_local)]
    ids = torch.stack([f[0] for f in fronts])
    first = (torch.arange(ids.shape[0], device=ids.device) * num_local).view(-1, 1, 1)
    holders = (ids >= 0).sum(0)
    picks = torch.where(ids >= 0, ids + first, 0).sum(0)
    return fronts, torch.where(holders > 0, picks, -1).int(), holders


def _router_differences(ids, w, ref_ids, ref_w, ref_logits, bias, tol=1e-5):
    """Rows whose picks differ from the reference router's on fp32 logits of another summation order, checked
    to sit at near-ties of the reference's biased scores (a different set only at the 8th and 9th, a different
    slot order only at two selected ones), and the weights' largest relative difference on the other rows.
    Returns (rows with the reference's picks, problems, message)."""
    same_set = (ids.sort(-1).values == ref_ids.sort(-1).values).all(-1)
    same = same_set & (ids == ref_ids).all(-1)
    top = (torch.sigmoid(ref_logits) + bias).topk(9, dim=-1).values
    problems = []
    msg = f"route-set flips {int((~same_set).sum())}, slot-order swaps {int((same_set & ~same).sum())}"
    if (~same_set).any():
        gaps = (top[:, 7] - top[:, 8])[~same_set]
        msg += f" (8th-9th biased-score gaps {gaps.tolist()})"
        if gaps.max().item() >= tol:
            problems.append("route set differs away from a near-tie")
    if (same_set & ~same).any():
        gaps = (top[:, :7] - top[:, 1:8]).min(-1).values[same_set & ~same]
        msg += f" (closest selected biased scores {gaps.tolist()})"
        if gaps.max().item() >= tol:
            problems.append("slot order differs away from a near-tie")
    if same.any():
        werr = ((w[same] - ref_w[same]).abs() / ref_w[same].abs()).max().item()
        msg += f", weights max_rel {werr:.2e}"
        if werr >= tol:
            problems.append(f"weights max_rel {werr:.2e}")
    return same, problems, msg


@unittest.skipUnless(is_hip(), "requires ROCm")
class TestDecodeFront(CustomTestCase):
    """The front as every rank of EP8, EP4 and EP2 (32, 64 and 128 local experts), with and without padding rows,
    against the Triton router on fp32 logits computed from the inputs (the picks equal up to near-ties of the
    biased scores, the weights to fp32 rounding) and against moe_align_block_size on the front's own ids (the sort
    equal); every route held by exactly one rank, the weights the same on every rank, padding rows routed nowhere;
    the row limit at 128 local experts; graph replays repeat and leave the arrival counters at 0."""

    # rows a case: one row tile (8 K splits), several (8, then 4 from 33 rows), the limits
    ROWS = {
        64: (1, 2, 5, 6, 7, 8, 9, 14, 16, 17, 21, 28, 35, 42, 49, 56, 112, 512),
        32: (1, 9, 17, 49, 112, 421, 512),
        128: (1, 9, 17, 49, 112, 420, 448, 512),
    }

    def test_row_limits(self):
        from sglang.kernels.ops.moe import ergo_decode_front_gfx950 as front

        # past 64 rows the sort's LDS is a row tile's, so every expert count reaches MAX_ROWS
        self.assertEqual({n: front.max_rows(n) for n in self.ROWS}, {32: 512, 64: 512, 128: 512})
        for n in self.ROWS:
            self.assertLessEqual(front._lds_bytes(front.max_rows(n), n), front.LDS_BYTES)
        gen = torch.Generator(device="cuda").manual_seed(1)
        gate = (torch.randn(256, 8192, generator=gen, device="cuda") * 0.02).bfloat16()
        bias = torch.zeros(256, device="cuda")
        counter = torch.zeros(front.COUNTER_WORDS, dtype=torch.int32, device="cuda")
        x = torch.randn(front.MAX_ROWS + 1, 8192, generator=gen, device="cuda").bfloat16()
        for n in self.ROWS:
            with self.assertRaises(ValueError):
                _front(x, gate, bias, counter, 0, num_local=n)

    def test_matches_router_and_sort(self):
        from sglang.kernels.ops.moe.ergo_decode_front_gfx950 import COUNTER_WORDS
        from sglang.kernels.ops.moe.moe_fused_gate import moe_fused_gate
        from sglang.srt.layers.moe.moe_runner.triton_utils.moe_align_block_size import (
            moe_align_block_size,
        )

        gen = torch.Generator(device="cuda").manual_seed(0)
        gate = (torch.randn(256, 8192, generator=gen, device="cuda") * 0.02).bfloat16()
        bias = torch.randn(256, generator=gen, device="cuda") * 0.05
        counter = torch.zeros(COUNTER_WORDS, dtype=torch.int32, device="cuda")
        for num_local, row_counts in self.ROWS.items():
            for rows in row_counts:
                x = torch.randn(rows, 8192, generator=gen, device="cuda").bfloat16()
                ref_logits = x.float() @ gate.float().t()
                with torch.no_grad():
                    ref_w, ref_ids = moe_fused_gate(
                        ref_logits, bias, topk=8, scoring_func="sigmoid", renormalize=True,
                        routed_scaling_factor=2.83, apply_routed_scaling_factor_on_output=True,
                    )
                ref_ids = ref_ids.int()
                for valid in (None, rows - 1):
                    num_valid = None if valid is None else torch.tensor([valid], dtype=torch.int32, device="cuda")
                    n = rows if valid is None else valid
                    with torch.no_grad():
                        fronts, picks, holders = _front_ranks(x, gate, bias, counter, num_local, num_valid=num_valid)
                    tag = f"front local={num_local} rows={rows} valid={valid}"
                    w = fronts[0][1]
                    for f in fronts[1:]:
                        self.assertTrue(torch.equal(f[1], w), tag)
                    self.assertTrue(bool((holders[:n] == 1).all()), tag)
                    self.assertTrue(bool((holders[n:] == 0).all()), tag)
                    self.assertEqual(int(w[n:].abs().sum().item()), 0, tag)
                    same, problems, msg = _router_differences(
                        picks[:n], w[:n], ref_ids[:n], ref_w[:n], ref_logits[:n], bias
                    )
                    print(f"[ergo-moe] {tag}: {msg}", flush=True)
                    self.assertEqual(problems, [], tag)
                    for rank, (ids, _, sids, eids, num_post) in enumerate(fronts):
                        rtag = f"{tag} rank={rank}"
                        exp_sort = moe_align_block_size(ids, 16, num_local)
                        self.assertEqual(sids.numel(), exp_sort[0].numel())
                        self.assertEqual(eids.numel(), exp_sort[1].numel())
                        self.assertEqual(int(num_post.item()), int(exp_sort[2].item()), rtag)
                        got, exp = _group_sets(sids, eids, num_post), _group_sets(*exp_sort)
                        self.assertEqual(got.keys(), exp.keys(), rtag)
                        for e in exp:
                            self.assertTrue(torch.equal(got[e], exp[e]), f"{rtag} expert {e}")
                        blocks = int(num_post.item()) // 16
                        self.assertTrue(torch.equal(sids[blocks * 16 :], exp_sort[0][blocks * 16 :]), rtag)
                    self.assertEqual(int(counter.abs().sum().item()), 0)

        for rows in self.ROWS[64]:
            x = torch.randn(rows, 8192, generator=gen, device="cuda").bfloat16()
            num_valid = torch.tensor([rows], dtype=torch.int32, device="cuda")
            stream = torch.cuda.Stream()
            with torch.cuda.stream(stream), torch.no_grad():
                _front(x, gate, bias, counter, 0, num_valid=num_valid)
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph), torch.no_grad():
                outs = _front(x, gate, bias, counter, 0, num_valid=num_valid)
            graph.replay()
            torch.cuda.synchronize()
            first = [o.clone() for o in outs]
            blocks = int(first[4].item()) // 16
            for _ in range(20):
                graph.replay()
            torch.cuda.synchronize()
            for i, (out, ref) in enumerate(zip(outs, first)):
                n = blocks if i == 3 else None  # expert ids past the sort's blocks are not written
                self.assertTrue(torch.equal(out[:n], ref[:n]))
            self.assertEqual(int(counter.abs().sum().item()), 0)
            print(f"[ergo-moe] front rows={rows}: 21 graph replays equal, counters 0", flush=True)


def _triton_variants(kernel) -> int:
    """The compiled variants of a Triton kernel on every device."""
    return sum(len(cache[0]) for cache in kernel.device_caches.values())


def _ep4_layer(config, weights, layer_id, rank):
    """A checkpoint layer's `ErgoMoEFeedForward` as EP4 rank `rank`, loaded (kernels built)."""
    from sglang.srt.models.ergo import ErgoMoEFeedForward

    with harness.ergo_context(ep_size=4, ep_rank=rank):
        moe = ErgoMoEFeedForward(
            config, layer_id=layer_id, quant_config=harness.mxfp4_config(),
            prefix=f"model.layers.{layer_id}.feed_forward",
        )
        harness.load_into(moe, weights, prefix="feed_forward.")
    return moe


@unittest.skipUnless(is_hip(), "requires ROCm")
@unittest.skipUnless(
    harness.partial_checkpoint() is not None,
    f"set {harness.PARTIAL_CHECKPOINT_ENV} to a checkpoint dir with layers 0-3",
)
class TestDecodeFrontCheckpoint(CustomTestCase):
    """The front path of a checkpoint layer's EP4 rank against the stock routing
    (fp32 router GEMM, Triton top-k, dispatcher, moe_align_block_size, the same
    expert kernels and finalize): the routes differ only at near-ties of the
    biased scores, weights to fp32 rounding, the routed output to the logits'
    summation order. Padding rows (num_token_non_padded, passed or read from
    the forward context) route nowhere on the front path."""

    @classmethod
    def setUpClass(cls):
        init_single_process_dist(master_port=29653)

    def _layer(self, config, weights, layer_id, rank):
        return _ep4_layer(config, weights, layer_id, rank)

    def test_matches_stock_routing(self):
        from sglang.kernels.ops.moe.ergo_decode_front_gfx950 import MAX_ROWS, max_rows

        ckpt = harness.partial_checkpoint()
        config = harness.ergo_config({**ckpt.config, "max_position_embeddings": 4096})
        gen = torch.Generator(device="cpu").manual_seed(7)
        tokens = torch.randint(0, config.vocab_size, (MAX_ROWS,), generator=gen)
        emb = ckpt.embedding_rows(tokens).cuda()
        real_ish = (emb * torch.rsqrt(emb.square().mean(-1, keepdim=True) + 1e-6)).bfloat16()
        flips = 0
        for layer_id in (1, 2, 3):
            weights = ckpt.layer_weights(layer_id)
            weights = {k: v for k, v in weights.items() if k.startswith("feed_forward.")}
            for rank in (0, 3):
                moe = self._layer(config, weights, layer_id, rank)
                front_rows = max_rows(config.num_experts // 4)
                self.assertEqual(moe.front_rows, front_rows)
                for num_tokens in (1, 2, 4, 7, 8, 9, 14, 16, 21, 28, 35, 42, 49, 56, 112, 448, front_rows):
                    rand = torch.randn(num_tokens, config.hidden_size, generator=gen).bfloat16().cuda()
                    for kind, x in (("real-ish", real_ish[:num_tokens]), ("random", rand)):
                        with torch.no_grad(), harness.ergo_context(ep_size=4, ep_rank=rank):
                            # the front's routes over all ranks
                            fronts, front_global, _ = _front_ranks(
                                x, moe.gate_kernel, moe.router_bias, moe.front_counter,
                                config.num_experts // 4, scale=moe.routed_scaling_factor,
                            )
                            w = fronts[rank][1]
                            front = moe._routed_experts(x)
                            moe.front_rows = 0
                            try:
                                logits = moe.compute_router_logits(x)
                                topk = moe.topk_router(x, logits)
                                stock = moe._routed_experts(x)
                            finally:
                                moe.front_rows = front_rows
                        # Route sets (other ranks' experts included) and their slot order: a set
                        # differs only at a near-tie of the 8th and 9th biased scores, an order only
                        # at a near-tie of two selected ones.
                        front_set, front_at = front_global.sort(-1)
                        stock_set, stock_at = topk.topk_ids.sort(-1)
                        same = (front_set == stock_set).all(-1)
                        reordered = same & ~(front_global == topk.topk_ids).all(-1)
                        scores = torch.sigmoid(logits) + moe.router_bias
                        top = scores.topk(9, dim=-1).values
                        flips += int((~same).sum())
                        tag = f"front vs stock layer {layer_id} rank {rank} T={num_tokens} {kind}"
                        msg = f"route-set flips {int((~same).sum())}, slot-order swaps {int(reordered.sum())}"
                        if (~same).any():
                            gaps = (top[:, 7] - top[:, 8])[~same]
                            msg += f" (8th-9th biased-score gaps {gaps.tolist()})"
                            self.assertLess(gaps.max().item(), 1e-5, tag)
                        if reordered.any():
                            gaps = (top[:, :7] - top[:, 1:8]).min(-1).values[reordered]
                            msg += f" (closest selected biased scores {gaps.tolist()})"
                            self.assertLess(gaps.max().item(), 1e-5, tag)
                        if same.any():
                            w_front = w.gather(-1, front_at)[same]
                            w_stock = topk.topk_weights.gather(-1, stock_at)[same]
                            werr = ((w_front - w_stock).abs() / w_stock.abs()).max()
                            msg += f", weights max_rel {werr.item():.2e}"
                            self.assertLess(werr.item(), 1e-5, tag)
                            if stock[same].abs().max().item() == 0:
                                msg += ", no local route: routed rows zero"
                                self.assertEqual(front[same].abs().max().item(), 0.0, tag)
                            else:
                                err = harness.errors(front[same], stock[same])
                                msg += (f", routed max_abs {err.max_abs:.2e} max_rel {err.max_rel:.2e} "
                                        f"cos {err.cos:.7f}")
                                self.assertGreaterEqual(err.cos, 0.99999, tag)
                                self.assertLess(err.max_rel, 1e-2, tag)
                        print(f"[ergo-moe] {tag}: {msg}", flush=True)
                del moe
            del weights
            torch.cuda.empty_cache()
        print(f"[ergo-moe] front vs stock: {flips} rows with a different route set in all", flush=True)

    def test_padded_rows(self):
        """`_routed_experts` on the front path with num_token_non_padded passed, and read from the forward
        context: the rows past it zero, the others bitwise those of the batch without padding."""
        from sglang.srt.model_executor.forward_context import ForwardContext, forward_context

        ckpt = harness.partial_checkpoint()
        config = harness.ergo_config({**ckpt.config, "max_position_embeddings": 4096})
        weights = ckpt.layer_weights(1)
        weights = {k: v for k, v in weights.items() if k.startswith("feed_forward.")}
        rank = 1
        moe = self._layer(config, weights, 1, rank)
        self.assertGreater(moe.front_rows, 0)
        gen = torch.Generator(device="cpu").manual_seed(8)
        for num_tokens, valid in ((1, 0), (8, 5), (36, 33), (moe.front_rows, 300)):
            x = torch.randn(num_tokens, config.hidden_size, generator=gen).bfloat16().cuda()
            num_valid = torch.tensor([valid], dtype=torch.int32, device="cuda")
            context = ForwardContext(attn_backend=None, moe_num_token_non_padded=lambda: num_valid)
            with torch.no_grad(), harness.ergo_context(ep_size=4, ep_rank=rank):
                whole = moe._routed_experts(x)
                padded = moe._routed_experts(x, num_token_non_padded=num_valid)
                with forward_context(context):
                    from_context = moe._routed_experts(x)
            tag = f"front padded rows layer 1 rank {rank} T={num_tokens} valid={valid}"
            self.assertEqual(padded[valid:].abs().max().item() if valid < num_tokens else 0.0, 0.0, tag)
            self.assertTrue(torch.equal(padded[:valid], whole[:valid]), tag)
            self.assertTrue(torch.equal(from_context, padded), tag)
            print(f"[ergo-moe] {tag}: padding rows zero, the others bitwise unpadded", flush=True)

    def test_routed_sum_independent_of_batch(self):
        """The down kernel's sums of squares equal those of its bf16 route rows (fp32, to summation order), and a
        token's routed sum on the front path is bitwise the same whatever the rest of its batch: 2 tokens in 3- and
        23-token batches, 8 in 40- and 64-token batches (each pair in one front row bucket and expert config)."""
        from sglang.kernels.ops.moe import ergo_decode_experts_gfx950 as experts
        from sglang.kernels.ops.moe.ergo_decode_front_gfx950 import ergo_decode_front

        ckpt = harness.partial_checkpoint()
        config = harness.ergo_config({**ckpt.config, "max_position_embeddings": 4096})
        weights = ckpt.layer_weights(3)
        weights = {k: v for k, v in weights.items() if k.startswith("feed_forward.")}
        rank = 0
        moe = self._layer(config, weights, 3, rank)
        gen = torch.Generator(device="cpu").manual_seed(13)
        # batch sizes in one front row bucket (its K splits set the logits' summation order)
        for shared, sizes in ((2, (3, 23)), (8, (40, 64))):
            head = torch.randn(shared, config.hidden_size, generator=gen).bfloat16().cuda()
            sums = []
            for size in sizes:
                rest = torch.randn(size - shared, config.hidden_size, generator=gen).bfloat16().cuda()
                x = torch.cat([head, rest])
                with torch.no_grad(), harness.ergo_context(ep_size=4, ep_rank=rank):
                    sums.append(moe._front_routed_experts(x, None)[:shared])
                    ids, _, sorted_ids, expert_ids, num_post = ergo_decode_front(
                        x, moe.gate_kernel, moe.router_bias, moe.front_counter, top_k=8,
                        first_local=moe.first_local_expert_id, num_local=64,
                        routed_scaling_factor=moe.routed_scaling_factor,
                    )
                    rows, sumsq = experts.ergo_decode_experts(
                        x, moe.experts.w13_weight, moe.experts.w2_weight, moe.experts.w13_weight_scale,
                        moe.experts.w2_weight_scale, ids, sorted_ids, expert_ids, num_post,
                    )
                local = ids.view(-1) >= 0
                ref = rows.float().square().view(rows.shape[0], -1, 16).sum(-1)
                err = ((sumsq[local] - ref[local]).abs() / ref[local].clamp_min(1e-30)).max().item()
                self.assertLess(err, 1e-5, f"sums of squares T={size}")
            tag = f"routed sum of {shared} tokens in batches of {sizes}"
            self.assertTrue(torch.equal(sums[0], sums[1]), tag)
            print(f"[ergo-moe] {tag}: bitwise equal; sums of squares within fp32 order", flush=True)

    def test_front_shared_up(self):
        """The front's launch with the shared slice's up projection on a checkpoint layer as EP4 ranks: the routes
        (ids, weights, sort) bitwise those of the front without it; the up projection against `relu2(F.linear(x, up))`
        (equal to the GEMMs' summation order); a token's row bitwise the same whatever the rest of its batch within one
        row bucket (the bucket's K splits fix the summation order)."""
        from sglang.kernels.ops.activation.activation import relu2 as relu2_op
        from sglang.kernels.ops.moe.ergo_decode_front_gfx950 import TILE, ergo_decode_front

        ckpt = harness.partial_checkpoint()
        config = harness.ergo_config({**ckpt.config, "max_position_embeddings": 4096})
        weights = ckpt.layer_weights(2)
        weights = {k: v for k, v in weights.items() if k.startswith("feed_forward.")}
        gen = torch.Generator(device="cpu").manual_seed(14)
        hidden = config.hidden_size
        for rank in (0, 3):
            moe = self._layer(config, weights, 2, rank)
            width = moe.front_shared_width
            self.assertEqual(width, config.shared_intermediate_size // 4)
            up_q, _ = moe._shared_quarter_weights()

            def front(x, mid=None, valid=None):
                return ergo_decode_front(
                    x, moe.gate_kernel, moe.router_bias, moe.front_counter, top_k=8,
                    first_local=moe.first_local_expert_id, num_local=64,
                    routed_scaling_factor=moe.routed_scaling_factor, num_valid=valid, shared_width=width,
                    shared=None if mid is None else (up_q, moe.front_shared_counter, mid),
                )

            for num_tokens in (1, 2, 7, 13, 14, TILE, 21, 28, 56, 112, moe.front_rows):
                x = torch.randn(num_tokens, hidden, generator=gen).bfloat16().cuda()
                with torch.no_grad(), harness.ergo_context(ep_size=4, ep_rank=rank):
                    mid = torch.empty(num_tokens, width, dtype=torch.bfloat16, device="cuda")
                    with_shared = front(x, mid)
                    alone = front(x)
                    ref = relu2_op(torch.nn.functional.linear(x, up_q), fast_math=False)
                tag = f"front shared up layer 2 rank {rank} T={num_tokens}"
                # ids, weights, sorted ids, the live blocks' expert ids, the padded total
                live = int(alone[4]) // 16
                for a, b in zip((*with_shared[:3], with_shared[3][:live], with_shared[4]),
                                (*alone[:3], alone[3][:live], alone[4])):
                    self.assertTrue(torch.equal(a, b), tag)
                err = harness.errors(mid, ref)
                self.assertGreaterEqual(err.cos, 0.99999, tag)
                self.assertTrue(int(moe.front_shared_counter.abs().sum()) == 0, tag)
                print(f"[ergo-moe] {tag}: routes bitwise; up vs F.linear + relu2 max_abs {err.max_abs:.2e} "
                      f"max_rel {err.max_rel:.2e} cos {err.cos:.7f}; counters 0", flush=True)
            head = torch.randn(2, hidden, generator=gen).bfloat16().cuda()
            mids = []
            for size in (3, 13):
                x = torch.cat([head, torch.randn(size - 2, hidden, generator=gen).bfloat16().cuda()])
                mid = torch.empty(size, width, dtype=torch.bfloat16, device="cuda")
                with torch.no_grad(), harness.ergo_context(ep_size=4, ep_rank=rank):
                    front(x, mid)
                mids.append(mid[:2].clone())
            self.assertTrue(torch.equal(mids[0], mids[1]), f"front shared up rows rank {rank}")
            del moe
            torch.cuda.empty_cache()

    def test_packed_decode_parts(self):
        """`forward_parts` of a decode batch on the front path (`_packed_decode_parts`, with the shared slice's up projection
        in the front's launch) with the all-reduce as identity, against the unfused decode parts
        (`_shared_expert_quarter`, `_routed_experts`, packed into the all-reduce buffer): the routed half bitwise, the
        shared half to the GEMMs' summation order; under graph replays with the shared slice on, the outputs repeat and
        the shared counters are back to 0."""
        from unittest import mock

        from sglang.srt.models.ergo import FRONT_SHARED_ROWS
        from sglang.srt.runtime_context import get_parallel

        ckpt = harness.partial_checkpoint()
        config = harness.ergo_config({**ckpt.config, "max_position_embeddings": 4096})
        weights = ckpt.layer_weights(2)
        weights = {k: v for k, v in weights.items() if k.startswith("feed_forward.")}
        gen = torch.Generator(device="cpu").manual_seed(15)
        hidden = config.hidden_size
        for rank in (0, 3):
            moe = self._layer(config, weights, 2, rank)
            self.assertTrue(moe.decode_shard_shared)
            self.assertGreater(moe.front_shared_width, 0)
            with torch.no_grad(), harness.ergo_context(ep_size=4, ep_rank=rank), mock.patch.object(
                get_parallel().attn_tp_group, "all_reduce", lambda t: t, create=True
            ), mock.patch.object(moe, "_packed_decode_parts", wraps=moe._packed_decode_parts) as fused:
                for num_tokens in (1, 7, 14, 28, 56, 64, 65, 112, 175, 448):
                    x = torch.randn(num_tokens, hidden, generator=gen, device="cpu").bfloat16().cuda()
                    calls = fused.call_count
                    shared, routed = moe.forward_parts(x, _DecodeBatch())
                    self.assertEqual(fused.call_count, calls + 1)
                    ref_shared, ref_routed = moe._reduce_allreduce_ep(
                        moe._shared_expert_quarter(x), moe._routed_experts(x), combine_shared=True
                    )
                    tag = f"front decode parts layer 2 rank {rank} T={num_tokens}"
                    self.assertTrue(torch.equal(routed, ref_routed), tag)
                    err = harness.errors(shared, ref_shared)
                    self.assertGreaterEqual(err.cos, 0.99999, tag)
                    if num_tokens > FRONT_SHARED_ROWS:  # the slice's GEMMs themselves
                        self.assertTrue(torch.equal(shared, ref_shared), tag)
                    self.assertEqual(int(moe.front_shared_counter.abs().sum()), 0, tag)
                    print(f"[ergo-moe] {tag}: routed half bitwise; shared half vs unfused max_abs {err.max_abs:.2e} "
                          f"max_rel {err.max_rel:.2e} cos {err.cos:.7f}", flush=True)
                for num_tokens in (7, 56, 175):
                    x = torch.randn(num_tokens, hidden, generator=gen, device="cpu").bfloat16().cuda()
                    stream = torch.cuda.Stream()
                    with torch.cuda.stream(stream):
                        moe.forward_parts(x, _DecodeBatch())
                    torch.cuda.synchronize()
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        outs = moe.forward_parts(x, _DecodeBatch())
                    graph.replay()
                    torch.cuda.synchronize()
                    first = [o.clone() for o in outs]
                    for _ in range(20):
                        graph.replay()
                    torch.cuda.synchronize()
                    tag = f"front decode parts graph layer 2 rank {rank} T={num_tokens}"
                    for out, ref in zip(outs, first):
                        self.assertTrue(torch.equal(out, ref), tag)
                    self.assertEqual(int(moe.front_shared_counter.abs().sum()), 0, tag)
                    self.assertEqual(int(moe.front_counter.abs().sum()), 0, tag)
                    print(f"[ergo-moe] {tag}: 21 graph replays equal, counters 0", flush=True)
                    del graph
            del moe
            torch.cuda.empty_cache()

    def test_kernels_built_at_load(self):
        """A fresh layer builds its FlyDSL kernels at load (the front's row buckets with and without padding rows,
        and the expert kernels of every batch size) and none when it routes any batch of 1 to M_SPLIT rows, on the
        front path (padded and not) and on the stock routing path."""
        from aiter.ops.flydsl.kernels import tensor_shim

        from sglang.kernels.ops.moe import ergo
        from sglang.kernels.ops.moe import ergo_decode_experts_gfx950 as experts
        from sglang.kernels.ops.moe import ergo_decode_front_gfx950 as front
        from sglang.kernels.ops.moe.mxfp4_w4a16_moe_rocm import M_SPLIT

        ckpt = harness.partial_checkpoint()
        config = harness.ergo_config({**ckpt.config, "max_position_embeddings": 4096})
        weights = ckpt.layer_weights(1)
        weights = {k: v for k, v in weights.items() if k.startswith("feed_forward.")}
        rank = 2
        built = []
        first_launch = tensor_shim._compile_and_run

        def counted(exe, *args):
            built.append(exe)
            return first_launch(exe, *args)

        front._build.cache_clear()
        experts._build.cache_clear()
        combine = ergo._expert_rmsnorm_route_sum_kernel
        combine.device_caches.clear()
        rstd = ergo._route_rstd_kernel
        rstd.device_caches.clear()
        tensor_shim._compile_and_run = counted
        try:
            moe = self._layer(config, weights, 1, rank)
            combine_at_load = _triton_variants(combine)
            self.assertEqual(combine_at_load, 4)  # bf16 / fp32 out, RMS in-program / from its own launch
            self.assertEqual(_triton_variants(rstd), 1)
            num_local = moe.end_local_expert_id - moe.first_local_expert_id
            self.assertEqual(moe.front_rows, front.max_rows(num_local))
            self.assertEqual(front._build.cache_info().currsize, 2 * len(front.row_buckets(num_local)))
            at_load = len(built)
            self.assertEqual(at_load, front._build.cache_info().currsize + experts._build.cache_info().currsize)
            gen = torch.Generator(device="cpu").manual_seed(9)
            with torch.no_grad(), harness.ergo_context(ep_size=4, ep_rank=rank):
                for num_tokens in range(1, M_SPLIT + 1):
                    x = torch.randn(num_tokens, config.hidden_size, generator=gen, device="cpu").bfloat16().cuda()
                    valid = torch.tensor([num_tokens - 1], dtype=torch.int32, device="cuda")
                    moe._routed_experts(x)
                    moe._routed_experts(x, num_token_non_padded=valid)
                    front_rows, moe.front_rows = moe.front_rows, 0
                    moe._routed_experts(x)
                    moe.front_rows = front_rows
                    if num_tokens <= moe.front_rows:
                        combined = torch.empty(
                            2 * num_tokens, config.hidden_size, dtype=torch.float32, device="cuda"
                        )
                        moe._front_routed_experts(x, None, out=combined[num_tokens:])
                    if num_tokens <= moe.front_rows:
                        mid = torch.empty(num_tokens, moe.front_shared_width, dtype=torch.bfloat16, device="cuda")
                        moe._front_routed_experts(x, None, shared_mid=mid)
        finally:
            tensor_shim._compile_and_run = first_launch
        self.assertEqual(len(built), at_load)
        self.assertEqual(_triton_variants(combine), combine_at_load)
        self.assertEqual(_triton_variants(rstd), 1)
        print(
            f"[ergo-moe] built at load: {front._build.cache_info().currsize} front, "
            f"{experts._build.cache_info().currsize} expert kernels; none at 1-{M_SPLIT} rows",
            flush=True,
        )


@unittest.skipUnless(is_hip(), "requires ROCm")
@unittest.skipUnless(
    harness.partial_checkpoint() is not None,
    f"set {harness.PARTIAL_CHECKPOINT_ENV} to a checkpoint dir with layers 0-3",
)
class TestLargeMRoutesCheckpoint(CustomTestCase):
    """The large-M path of a checkpoint layer's EP4 rank against the TopK module, dispatcher and MoE runner path."""

    @classmethod
    def setUpClass(cls):
        init_single_process_dist(master_port=29655)

    def test_matches_runner_path(self):
        """`_routed_experts` of batches of more than M_SPLIT rows on the large-M path bitwise equal to the same layer
        with that path off (the TopK module, the dispatcher's local ids, the Triton runner and `_finalize_routes`),
        with and without padding rows (num_token_non_padded; padding rows zero), and on a second run; no Triton
        kernel of the path builds after load."""
        from sglang.kernels.ops.moe import moe_fused_gate
        from sglang.kernels.ops.moe import mxfp4_w4a16_moe_large_m_rocm as large_m
        from sglang.kernels.ops.moe.ep_moe_kernels import _expert_rmsnorm_weighted_sum_indexed_kernel
        from sglang.kernels.ops.moe.mxfp4_w4a16_moe_rocm import M_SPLIT

        kernels = (
            moe_fused_gate._router_triton_kernel,
            large_m._mxfp4_w4a16_large_m_kernel,
            _expert_rmsnorm_weighted_sum_indexed_kernel,
        )
        ckpt = harness.partial_checkpoint()
        config = harness.ergo_config({**ckpt.config, "max_position_embeddings": 4096})
        gen = torch.Generator(device="cpu").manual_seed(17)
        for layer_id, rank in ((1, 0), (3, 3)):
            weights = ckpt.layer_weights(layer_id)
            weights = {k: v for k, v in weights.items() if k.startswith("feed_forward.")}
            moe = _ep4_layer(config, weights, layer_id, rank)
            self.assertEqual(moe.large_m_rows, M_SPLIT)
            built = [_triton_variants(k) for k in kernels]
            for num_tokens, valid in ((M_SPLIT + 1, M_SPLIT + 1), (2048, 2048), (4097, 4000), (8192, 8192)):
                x = torch.randn(num_tokens, config.hidden_size, generator=gen).bfloat16().cuda()
                num_valid = torch.tensor(valid, dtype=torch.int32, device="cuda")
                with torch.no_grad(), harness.ergo_context(ep_size=4, ep_rank=rank):
                    got = moe._routed_experts(x, num_token_non_padded=num_valid)
                    again = moe._routed_experts(x, num_token_non_padded=num_valid)
                    self.assertEqual([_triton_variants(k) for k in kernels], built)
                    moe.large_m_rows = None
                    try:
                        ref = moe._routed_experts(x, num_token_non_padded=num_valid)
                    finally:
                        moe.large_m_rows = M_SPLIT
                    # the runner path's own router variants
                    built = [_triton_variants(k) for k in kernels]
                tag = f"large-M path layer {layer_id} rank {rank} T={num_tokens} valid={valid}"
                self.assertTrue(torch.equal(got[:valid], ref[:valid]), tag)
                self.assertEqual(got[valid:].abs().max().item() if valid < num_tokens else 0.0, 0.0, tag)
                self.assertTrue(torch.equal(again, got), tag)
                self.assertGreater(got.abs().max().item(), 0.0, tag)
                print(f"[ergo-moe] {tag}: bitwise the runner path, padding rows zero, second run equal, "
                      "no kernel built", flush=True)
            del moe
            torch.cuda.empty_cache()

    def test_router_ties_match_runner_path(self):
        """`_large_m_router` against the TopK module and the dispatcher's local ids (both run the Triton router on
        ROCm: Ergo's 256 experts and top-8 are outside the radix and one-warp routers) on logits and biases built
        with ties: all of a row's logits equal; a several-way tie of biased scores across the top-8 boundary; logits
        and biases from a few values (many-way ties everywhere). The expert ids in slot order and the weights are
        bitwise the same on every real row, at 513-8192 rows, with and without padding rows."""
        from sglang.kernels.ops.moe.mxfp4_w4a16_moe_rocm import M_SPLIT

        ckpt = harness.partial_checkpoint()
        config = harness.ergo_config({**ckpt.config, "max_position_embeddings": 4096})
        weights = ckpt.layer_weights(1)
        weights = {k: v for k, v in weights.items() if k.startswith("feed_forward.")}
        num_experts, top_k = config.num_experts, config.num_experts_per_tok
        gen = torch.Generator(device="cpu").manual_seed(23)

        def boundary_tie(rows):
            # 7 clear winners, then a 2-6-way tie for the 8th slot, the rest far below
            logits = torch.randn(rows, num_experts, generator=gen) * 0.1 - 5.0
            for r in range(rows):
                order = torch.randperm(num_experts, generator=gen)
                tie = 2 + r % 5
                logits[r, order[:7]] = 3.0
                logits[r, order[7 : 7 + tie]] = 1.0
            return logits, torch.zeros(num_experts)

        cases = {
            "row equal": lambda rows: (
                torch.randn(rows, 1, generator=gen).expand(rows, num_experts).contiguous(),
                torch.zeros(num_experts),
            ),
            "boundary": boundary_tie,
            "few values": lambda rows: (
                torch.randint(-1, 2, (rows, num_experts), generator=gen).float(),
                torch.randint(0, 2, (num_experts,), generator=gen).float() * 0.5,
            ),
        }
        for rank in (0, 3):
            moe = _ep4_layer(config, weights, 1, rank)
            first = moe.first_local_expert_id
            num_local = moe.end_local_expert_id - first
            for num_tokens in (M_SPLIT + 1, 2048, 4096, 8192):
                for kind, make in cases.items():
                    logits, bias = make(num_tokens)
                    logits, bias = logits.cuda(), bias.cuda()
                    moe.router_bias.data.copy_(bias)
                    x = torch.zeros(num_tokens, config.hidden_size, dtype=torch.bfloat16, device="cuda")
                    for valid in (num_tokens, num_tokens - 3):
                        num_valid = torch.tensor(valid, dtype=torch.int32, device="cuda")
                        with torch.no_grad(), harness.ergo_context(ep_size=4, ep_rank=rank):
                            topk = moe.topk_router(x, logits, num_token_non_padded=num_valid)
                            dispatched = moe.experts.dispatcher.dispatch(hidden_states=x, topk_output=topk)
                            weights_new, ids_new = moe._large_m_router(logits, num_valid)
                        stock_local = dispatched.topk_output.topk_ids[:valid]
                        expected = torch.where(stock_local >= 0, stock_local, num_local).to(torch.int32)
                        tag = f"router ties {kind} rank {rank} T={num_tokens} valid={valid}"
                        self.assertTrue(torch.equal(ids_new[:valid], expected), tag)
                        global_new = torch.where(ids_new[:valid] < num_local, ids_new[:valid] + first, -1)
                        on_rank = expected < num_local
                        self.assertTrue(torch.equal(global_new[on_rank], topk.topk_ids[:valid][on_rank]), tag)
                        self.assertTrue(torch.equal(weights_new[:valid], topk.topk_weights[:valid]), tag)
                        self.assertTrue(bool((ids_new[valid:] == num_local).all()), tag)
                    scores = torch.sigmoid(logits) + bias
                    top = scores.topk(top_k + 1, dim=-1).values
                    tied = int((top[:, top_k - 1] == top[:, top_k]).sum())
                    self.assertGreater(tied, 0, f"{kind}: no tie at the top-8 boundary")
                    print(f"[ergo-moe] router ties {kind} rank {rank} T={num_tokens}: ids in slot order and weights "
                          f"bitwise the TopK module's; {tied} rows tied across the top-8 boundary", flush=True)
            del moe
            torch.cuda.empty_cache()


class _ErgoMoECase(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        init_single_process_dist(master_port=29651)

    def _build(self, config: dict, weights: dict, layer_id: int, *, ep_size=1, ep_rank=0):
        from sglang.srt.models.ergo import ErgoMoEFeedForward

        with harness.ergo_context(ep_size=ep_size, ep_rank=ep_rank):
            moe = ErgoMoEFeedForward(
                harness.ergo_config(config),
                layer_id=layer_id,
                quant_config=harness.mxfp4_config(),
                prefix=f"model.layers.{layer_id}.feed_forward",
            )
            harness.load_into(moe, weights, prefix="feed_forward.")
        # The experts stay MXFP4 for the Triton runner (no BF16 dequant).
        self.assertEqual(moe.experts.w13_weight.dtype, torch.uint8)
        return moe

    def _inputs(self, config, num_tokens, seed):
        gen = torch.Generator(device="cpu").manual_seed(seed)
        # Like ffn_norm's output: rows of RMS ~1.
        return torch.randn(num_tokens, config["hidden_size"], generator=gen).bfloat16().cuda()

    def _check_layer(self, config, weights, layer_id, tag, *, cos_min, rel_max):
        nconfig = harness.naive_config(config)
        state = harness.naive_layer_state(layer_id, weights)
        p = harness.naive_param(state, layer_id)
        ep1 = self._build(config, weights, layer_id)
        ranks = [
            self._build(config, weights, layer_id, ep_size=4, ep_rank=r) for r in range(4)
        ]
        for i, num_tokens in enumerate(_TOKENS):
            x = self._inputs(config, num_tokens, seed=100 + i)
            with torch.no_grad():
                expected = naive._moe_ffn(x, config=nconfig, p=p)
                with harness.ergo_context():
                    actual = ep1(x, forward_batch=_FakeBatch())
                err = harness.errors(actual, expected)
                _report(f"{tag} layer {layer_id} EP1 T={num_tokens}", err)
                self.assertGreater(err.cos, cos_min)
                self.assertLess(err.max_rel, rel_max)

                with harness.ergo_context():
                    routed_ep1 = ep1._routed_experts(x)
                partial = []
                for r, moe in enumerate(ranks):
                    with harness.ergo_context(ep_size=4, ep_rank=r):
                        partial.append(moe._routed_experts(x).float())
                err = harness.errors(sum(partial), routed_ep1)
                _report(f"{tag} layer {layer_id} EP4-sum vs EP1 routed T={num_tokens}", err)
                self.assertGreater(err.cos, 0.99999)

                # Decode runs a quarter of the replicated shared expert a rank.
                with harness.ergo_context():
                    up, _ = ep1.shared_up_proj(x)
                    shared_ep1, _ = ep1.shared_down_proj(relu2(up, fast_math=False))
                quarters = []
                for r, moe in enumerate(ranks):
                    self.assertTrue(moe.decode_shard_shared)
                    with harness.ergo_context(ep_size=4, ep_rank=r):
                        quarters.append(moe._shared_expert_quarter(x).float())
                err = harness.errors(sum(quarters), shared_ep1)
                _report(f"{tag} layer {layer_id} EP4 shared quarters vs whole T={num_tokens}", err)
                self.assertGreater(err.cos, 0.99999)


class _FakeBatch:
    """The forward mode the MoE forward reads (decode-or-idle / target verify)."""

    class forward_mode:  # noqa: N801
        @staticmethod
        def is_decode_or_idle():
            return False

        @staticmethod
        def is_target_verify():
            return False

        @staticmethod
        def is_decode():
            return False


class _DecodeBatch:
    """A decode batch's forward mode, as the MoE forward reads it."""

    class forward_mode:  # noqa: N801
        @staticmethod
        def is_decode_or_idle():
            return True

        @staticmethod
        def is_target_verify():
            return False

        @staticmethod
        def is_decode():
            return True


@unittest.skipUnless(is_hip(), "requires ROCm")
class TestErgoMoERandom(_ErgoMoECase):
    def test_moe_layer_matches_naive(self):
        config = harness.SMALL_CONFIG
        weights = harness.random_layer_weights(config, layer_id=1, seed=1)
        self._check_layer(config, weights, 1, "random", cos_min=0.9995, rel_max=3e-2)

    def test_router_matches_naive(self):
        config = harness.SMALL_CONFIG
        weights = harness.random_layer_weights(config, layer_id=1, seed=2)
        moe = self._build(config, weights, 1)
        self._check_router(config, moe, weights)

    def _check_router(self, config, moe, weights, tag="random"):
        gate = weights["feed_forward.gate_kernel"].float().cuda()
        bias = weights["feed_forward.router_bias"].float().cuda()
        for i, num_tokens in enumerate(_TOKENS):
            x = self._inputs(config, num_tokens, seed=200 + i)
            with torch.no_grad(), harness.ergo_context():
                logits = moe.compute_router_logits(x)
                topk = moe.topk_router(x, logits)
            expected_logits = x.float() @ gate
            err = harness.errors(logits, expected_logits)
            _report(f"{tag} router logits T={num_tokens}", err)
            self.assertLess(err.max_abs, 1e-4)
            # Naive routing: top-k of sigmoid + bias, weights from the unbiased
            # scores, renormalized and scaled.
            scores = torch.sigmoid(expected_logits)
            ids = torch.topk(scores + bias, k=config["num_experts_per_tok"], dim=-1).indices
            w = scores.gather(1, ids)
            w = w / w.sum(-1, keepdim=True) * config["moe_routed_scaling_factor"]
            got_ids, order = topk.topk_ids.long().sort(dim=-1)
            exp_ids, exp_order = ids.sort(dim=-1)
            same = (got_ids == exp_ids).all(dim=-1)
            print(f"[ergo-moe] {tag} router top-k T={num_tokens}: "
                  f"{same.float().mean().item():.4f} of tokens pick the same experts",
                  flush=True)
            self.assertTrue(same.all())
            got_w = topk.topk_weights.float().gather(1, order)
            exp_w = w.gather(1, exp_order)
            err = harness.errors(got_w, exp_w)
            _report(f"{tag} router weights T={num_tokens}", err)
            self.assertLess(err.max_abs, 1e-4)


@unittest.skipUnless(is_hip(), "requires ROCm")
class TestLargeMRoutesRandom(_ErgoMoECase):
    def test_load_builds_every_pass_size(self):
        """A random layer's large-M path as an EP4 rank (router, large-M experts, indexed route norm and sum) builds
        no Triton kernel after load at 513-8192 rows (row counts a multiple of 16 or not), with the padding counts a
        server passes (a whole pass's own count; a split pass's micro-batch counts, elements of one two-count tensor,
        so the second's is not 16-byte aligned), with padding rows and without a count; variants counted as in
        test_build_compiles_every_pass_size."""
        from sglang.kernels.ops.moe import moe_fused_gate
        from sglang.kernels.ops.moe import mxfp4_w4a16_moe_large_m_rocm as large_m
        from sglang.kernels.ops.moe.ep_moe_kernels import _expert_rmsnorm_weighted_sum_indexed_kernel
        from sglang.kernels.ops.moe.mxfp4_w4a16_moe_rocm import M_SPLIT
        from sglang.srt.batch_overlap.prefill_micro_batches import micro_batch_split_point
        from sglang.srt.batch_overlap.two_batch_overlap import TboForwardBatchPreparer

        kernels = (
            moe_fused_gate._router_triton_kernel,
            large_m._mxfp4_w4a16_large_m_kernel,
            _expert_rmsnorm_weighted_sum_indexed_kernel,
        )
        config = harness.SMALL_CONFIG
        weights = harness.random_layer_weights(config, layer_id=1, seed=3)
        moe = self._build(config, weights, 1, ep_size=4, ep_rank=1)
        self.assertEqual(moe.large_m_rows, M_SPLIT)
        built = [_triton_variants(k) for k in kernels]

        def count(value):
            return torch.tensor(value, dtype=torch.int32).to("cuda")

        # (rows, padding count) as the server passes them
        calls = []
        for num_tokens in (M_SPLIT + 1, 777, 1000, 2048, 3001, 4096, 8192):
            calls += [(num_tokens, count(num_tokens)), (num_tokens, count(num_tokens - 5)), (num_tokens, None)]
        for num_tokens in (5003, 8192):
            cut, _, _ = micro_batch_split_point([num_tokens])
            # as compute_tbo_children_num_token_non_padded_raw puts them on the server's device
            halves = count(
                TboForwardBatchPreparer._split_num_token_non_padded(
                    tbo_split_token_index=cut, num_token_non_padded=num_tokens
                )
            )
            self.assertNotEqual(halves[1].data_ptr() % 16, 0)
            calls += [(cut, halves[0]), (num_tokens - cut, halves[1])]
        for num_tokens, num_valid in calls:
            x = self._inputs(config, num_tokens, seed=300 + num_tokens)
            with torch.no_grad(), harness.ergo_context(ep_size=4, ep_rank=1):
                out = moe._routed_experts(x, num_token_non_padded=num_valid)
            self.assertGreater(out.abs().max().item(), 0.0)
            tag = f"T={num_tokens} count={None if num_valid is None else int(num_valid)}"
            self.assertEqual([_triton_variants(k) for k in kernels], built, tag)
        print(f"[ergo-moe] large-M path builds at load {built} (router, experts, route sum); none at 513-8192 rows "
              "or split-pass micro-batches", flush=True)


@unittest.skipUnless(is_hip(), "requires ROCm")
@unittest.skipUnless(
    harness.partial_checkpoint() is not None,
    f"set {harness.PARTIAL_CHECKPOINT_ENV} to a checkpoint dir with layers 0-3",
)
class TestErgoMoECheckpoint(TestErgoMoERandom):
    def test_moe_layer_matches_naive(self):
        ckpt = harness.partial_checkpoint()
        for layer_id in (1, 3):
            weights = ckpt.layer_weights(layer_id)
            weights = {k: v for k, v in weights.items() if k.startswith("feed_forward.")}
            self._check_layer(
                {**ckpt.config, "max_position_embeddings": 4096},
                weights, layer_id, "checkpoint", cos_min=0.999, rel_max=5e-2,
            )

    def test_router_matches_naive(self):
        ckpt = harness.partial_checkpoint()
        weights = ckpt.layer_weights(1)
        weights = {k: v for k, v in weights.items() if k.startswith("feed_forward.")}
        moe = self._build(ckpt.config, weights, 1)
        self._check_router(ckpt.config, moe, weights, tag="checkpoint")


if __name__ == "__main__":
    unittest.main()
