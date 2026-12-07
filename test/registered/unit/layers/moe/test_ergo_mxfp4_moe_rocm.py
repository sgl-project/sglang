"""Ergo's MXFP4 ReLU2 expert kernels on ROCm gfx950 against references.

* the MXFP4 x BF16 expert kernels against a dequantize-then-matmul reference,
  with routes to other ranks' experts; the large-M module's rows of this rank's
  routes in one and several route windows, built at load and never after;
  batches of 24 tokens and more (a workgroup's waves sharing activation chunks)
  at Ergo's sizes and at five chunks a wave;
* the large-M module's BF16-activation Triton kernel by default at every shape;
  with SGLANG_ERGO_MOE_W4A8, its MXFP8-activation FlyDSL kernels (shapes of
  256-column multiples and 512-deep multiples) within a few percent of the
  BF16-activation kernel and of fp64, the same bits run to run and in any route
  window, built at load and never after;
* the FlyDSL expert kernels against the large-batch grouped Triton kernels, on
  random weights at real sizes (multi-chunk K, more than 64 sorted blocks, an
  all-remote batch); a token's route rows bitwise the same whatever the rest of
  its batch;
* the one-launch routing front (router, top-k, local ids, sort) as every rank
  of EP8, EP4 and EP2 against the Triton router on logits computed from the
  inputs and moe_align_block_size on its own ids, and its row limit at 128
  local experts.
"""

import functools
import math
import unittest
from types import SimpleNamespace

import torch

from sglang.srt.utils import is_hip
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=300, suite="base-b-test-1-gpu-small-amd-mi35x")

# Ergo's hidden and routed-expert intermediate sizes (the checkpoint's config: 256
# experts, top-8, 64 a rank at EP4). Up: N 4096, K 8192; down: N 8192, K 4096. Both
# projections' column tiles come in fours and K is a multiple of 512, so from 24
# tokens on a workgroup's waves share activation chunks in both.
_ERGO_SIZES = (8192, 4096)


def _errors(actual: torch.Tensor, expected: torch.Tensor) -> SimpleNamespace:
    """max abs error, max abs error / max |expected|, and cosine similarity."""
    a = actual.float().flatten()
    e = expected.float().flatten()
    max_abs = (a - e).abs().max().item()
    scale = e.abs().max().item()
    cos = torch.nn.functional.cosine_similarity(a, e, dim=0).item()
    return SimpleNamespace(
        max_abs=max_abs, max_rel=max_abs / scale if scale else math.inf, cos=cos
    )


def _quantize_to_mxfp4(weight: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """[..., K] floats as MXFP4 along K: packed E2M1 [..., K / 2] uint8 (element 2j
    in the low nibble of byte j) and UE8M0 scales [..., K / 32] uint8; each
    32-element block takes the smallest power-of-two scale that keeps its largest
    magnitude within E2M1's range."""
    *lead, k = weight.shape
    blocks = weight.float().reshape(-1, k // 32, 32)
    mantissa, exponent = torch.frexp(blocks.abs().amax(dim=-1).clamp(min=1e-30) / 6.0)
    exponent = torch.where(mantissa == 0.5, exponent - 1, exponent)
    magnitude = torch.ldexp(blocks.abs(), -exponent.unsqueeze(-1))
    # indices into E2M1's magnitudes {0, 0.5, 1, 1.5, 2, 3, 4, 6}; ties to even
    code = (
        (magnitude > 0.25).to(torch.uint8)
        + (magnitude >= 0.75)
        + (magnitude > 1.25)
        + (magnitude >= 1.75)
        + (magnitude > 2.5)
        + (magnitude >= 3.5)
        + (magnitude > 5.0)
    )
    code = code | (((blocks < 0) & (code != 0)).to(torch.uint8) << 3)
    nibbles = code.reshape(-1, k // 2, 2)
    packed = nibbles[..., 0] | (nibbles[..., 1] << 4)
    scale = (exponent + 127).to(torch.uint8)
    return packed.reshape(*lead, k // 2), scale.reshape(*lead, k // 32)


def _w4a8(on):
    """Runs the test with SGLANG_ERGO_MOE_W4A8 set to `on`."""

    def wrap(test):
        @functools.wraps(test)
        def run(self):
            from sglang.srt.environ import envs

            with envs.SGLANG_ERGO_MOE_W4A8.override(on):
                return test(self)

        return run

    return wrap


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
        0,
        256,
        (num_experts, n, k // 2),
        generator=gen,
        device="cuda",
        dtype=torch.int16,
    ).to(torch.uint8)
    scale = torch.randint(
        119,
        122,
        (num_experts, n, k // 32),
        generator=gen,
        device="cuda",
        dtype=torch.int16,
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

        gen = torch.Generator(device="cpu").manual_seed(0)
        num_experts, hidden, inter, top_k = 8, 512, 256, 8
        w1, w1_scale = _quantize_to_mxfp4(
            torch.randn(num_experts, inter, hidden, generator=gen) * hidden**-0.5
        )
        w2, w2_scale = _quantize_to_mxfp4(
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
                x,
                w1,
                w2,
                w1_scale,
                w2_scale,
                weights,
                ids,
                activation="relu2",
                is_gated=False,
                no_combine=True,
            )
            err = _errors(routes, expected)
            _report(f"kernel routes T={num_tokens}", err)
            self.assertGreater(err.cos, 0.9999)
            self.assertLess(err.max_rel, 2e-2)
            nonlocal_rows = (ids < 0) | (ids >= num_experts)
            self.assertEqual(
                routes[nonlocal_rows].abs().max().item()
                if nonlocal_rows.any()
                else 0.0,
                0.0,
            )

            rows, route_index = fused_experts_mxfp4_w4a16(
                x,
                w1,
                w2,
                w1_scale,
                w2_scale,
                weights,
                ids,
                activation="relu2",
                is_gated=False,
                no_combine=True,
                no_combine_rows=True,
            )
            if route_index is None:
                self.assertTrue(torch.equal(rows, routes))
            else:
                self.assertTrue(torch.equal(route_index < 0, nonlocal_rows))
                self.assertTrue(torch.equal(_expand_routes(rows, route_index), routes))

            combined = fused_experts_mxfp4_w4a16(
                x,
                w1,
                w2,
                w1_scale,
                w2_scale,
                weights,
                ids,
                activation="relu2",
                is_gated=False,
                no_combine=False,
            )
            expected_sum = (expected.float() * weights.unsqueeze(-1)).sum(1)
            err = _errors(combined, expected_sum)
            _report(f"kernel combined T={num_tokens}", err)
            self.assertGreater(err.cos, 0.9999)

    def test_route_windows_leave_routes_unchanged(self):
        from sglang.kernels.ops.moe.mxfp4_w4a16_moe_large_m_rocm import (
            fused_experts_mxfp4_w4a16_large_m,
            tile_configs,
        )

        gen = torch.Generator(device="cpu").manual_seed(1)
        num_experts, hidden, inter, top_k = 16, 1024, 512, 8
        w1, w1_scale = _quantize_to_mxfp4(
            torch.randn(num_experts, inter, hidden, generator=gen) * hidden**-0.5
        )
        w2, w2_scale = _quantize_to_mxfp4(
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
                self.assertTrue(
                    torch.equal(windowed, whole), f"{num_tokens=} {blocks=}"
                )

    def test_build_compiles_every_pass_size(self):
        from sglang.kernels.ops.moe import mxfp4_w4a16_moe_large_m_rocm as large_m

        def num_compiled():
            caches = large_m._mxfp4_w4a16_large_m_kernel.device_caches
            return sum(len(cache[0]) for cache in caches.values())

        gen = torch.Generator(device="cpu").manual_seed(2)
        num_experts, hidden, inter, top_k = 16, 1536, 768, 8
        w1, w1_scale = _quantize_to_mxfp4(
            torch.randn(num_experts, inter, hidden, generator=gen) * hidden**-0.5
        )
        w2, w2_scale = _quantize_to_mxfp4(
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

    @_w4a8(True)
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
        xq = (
            grid.repeat(2 * 1024 // grid.numel() + 1)[: 2 * 1024]
            .view(2, 1024)
            .bfloat16()
        )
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
            again = fused_experts_mxfp4_w4a16_large_m(
                x, w1, w2, w1_scale, w2_scale, ids
            )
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
            exact = torch.stack(
                [
                    (torch.square(torch.relu(x[t].double() @ w1d[int(ids[t, k])].t())))
                    @ w2d[int(ids[t, k])].t()
                    for t, k in loc
                ]
            )
            pick = torch.stack([rows[t, k] for t, k in loc]).double()
            pick_bf16 = torch.stack([bf16[t, k] for t, k in loc])
            rel_bf16 = ((rows.double() - bf16).norm() / bf16.norm()).item()
            rel_exact = ((pick - exact).norm() / exact.norm()).item()
            rel_exact_bf16 = ((pick_bf16 - exact).norm() / exact.norm()).item()
            print(
                f"[ergo-moe] {tag}: rel-L2 vs BF16 activations {rel_bf16:.4f}, vs fp64 {rel_exact:.4f} "
                f"(BF16 activations vs fp64 {rel_exact_bf16:.4f})",
                flush=True,
            )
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
        w1_scale = torch.full(
            (num_experts, inter, hidden // 32), 127, dtype=torch.uint8, device="cuda"
        )
        grid = (
            torch.arange(256, dtype=torch.int16)
            .to(torch.uint8)
            .view(torch.float8_e4m3fn)
            .float()
        )
        grid = (
            grid[torch.isfinite(grid) & (grid == grid.round()) & (grid.abs() <= 448)]
            .unique()
            .cuda()
        )
        pick = torch.randint(
            0, grid.numel(), (num_tokens, hidden), generator=gen, device="cuda"
        )
        x = grid[pick].view(num_tokens, hidden // 32, 32)
        x[:, :, 0] = 448.0
        x = x.view(num_tokens, hidden).bfloat16()
        ids = torch.randint(
            0,
            num_experts,
            (num_tokens, top_k),
            generator=gen,
            device="cuda",
            dtype=torch.int32,
        )

        xq, xs = w4a8.quantize_rows(x)
        self.assertTrue(bool((xs == 127).all()))
        sorted_ids, expert_ids, num_post = moe_align_block_size(
            ids, w4a8.BLOCK_M, num_experts + 1
        )
        blocks = -(-sorted_ids.numel() // w4a8.BLOCK_M)
        up = torch.empty(
            (blocks * w4a8.BLOCK_M, inter), dtype=torch.uint8, device="cuda"
        )
        up_scale = torch.empty(
            (blocks * w4a8.BLOCK_M, inter // 32), dtype=torch.uint8, device="cuda"
        )
        w4a8.grouped_gemm(
            xq,
            xs,
            w1,
            w1_scale,
            sorted_ids,
            expert_ids,
            num_post,
            num_routes=num_tokens * top_k,
            a_div=top_k,
            out=up,
            out_scale=up_scale,
            first_m_block=0,
            num_m_blocks=blocks,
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

    @_w4a8(False)
    def test_large_m_w4a16_by_default(self):
        """Without SGLANG_ERGO_MOE_W4A8, shapes the W4A8 kernels fit run the
        BF16-activation Triton kernel: the default pass equals the explicit-tile one
        bit for bit and builds no FlyDSL kernel."""
        from sglang.kernels.ops.moe import mxfp4_w4a8_moe_large_m_gfx950 as w4a8
        from sglang.kernels.ops.moe import mxfp4_w4a16_moe_large_m_rocm as large_m

        num_experts, hidden, inter, top_k = 16, 1024, 512, 8
        self.assertTrue(w4a8.fits(inter, hidden) and w4a8.fits(hidden, inter))
        gen = torch.Generator(device="cuda").manual_seed(10)
        cpu = torch.Generator(device="cpu").manual_seed(11)
        w1, w1_scale = _random_mxfp4(gen, num_experts, inter, hidden)
        w2, w2_scale = _random_mxfp4(gen, num_experts, hidden, inter)
        w4a8._build.cache_clear()
        large_m.build(w1, w2, w1_scale, w2_scale, top_k=top_k)
        for num_tokens in (600, 2049, 5000):
            x = torch.randn(num_tokens, hidden, generator=gen, device="cuda").bfloat16()
            ids = _other_rank_ids(
                torch.randint(-1, 4 * num_experts, (num_tokens, top_k), generator=cpu),
                num_experts,
            ).cuda()
            up, down = large_m.tile_configs(num_tokens)
            default = _expand_routes(
                *large_m.fused_experts_mxfp4_w4a16_large_m(
                    x, w1, w2, w1_scale, w2_scale, ids
                )
            )
            explicit = _expand_routes(
                *large_m.fused_experts_mxfp4_w4a16_large_m(
                    x, w1, w2, w1_scale, w2_scale, ids, up_cfg=up, down_cfg=down
                )
            )
            self.assertTrue(torch.equal(default, explicit), f"{num_tokens=}")
        self.assertEqual(w4a8._build.cache_info().currsize, 0)

    @_w4a8(True)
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
                x = torch.randn(
                    num_tokens, hidden, generator=gen, device="cuda"
                ).bfloat16()
                ids = _other_rank_ids(
                    torch.randint(
                        -1, 4 * num_experts, (num_tokens, top_k), generator=cpu
                    ),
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
        self.assertEqual(
            _triton_variants(large_m._mxfp4_w4a16_large_m_kernel), triton_at_load
        )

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
                    [
                        torch.randperm(2 * num_experts, generator=cpu)[:top_k]
                        for _ in range(num_tokens)
                    ]
                ).cuda()
                x = torch.randn(
                    num_tokens, hidden, generator=gen, device="cuda"
                ).bfloat16()
                with torch.no_grad():
                    routes = _flydsl_routes(x, w1, w2, w1_scale, w2_scale, ids)
                expected = _reference_routes(x, w1, w1_scale, w2, w2_scale, ids)
                err = _errors(routes, expected)
                _report(f"FlyDSL wave items H={hidden} I={inter} T={num_tokens}", err)
                self.assertGreater(err.cos, 0.9999)
                self.assertLess(err.max_rel, 2e-2)
                self.assertEqual(
                    torch.count_nonzero(routes[ids >= num_experts]).item(), 0
                )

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
                [
                    torch.randperm(4 * num_experts, generator=cpu)[:top_k]
                    for _ in range(num_tokens)
                ]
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
            x = torch.randn(
                ids.shape[0], hidden, generator=gen, device="cuda"
            ).bfloat16()
            with torch.no_grad():
                routes = _flydsl_routes(x, w1, w2, w1_scale, w2_scale, ids)
                expected = _grouped_routes(x, w1, w2, w1_scale, w2_scale, ids)
            remote = (ids < 0) | (ids >= num_experts)
            self.assertEqual(torch.count_nonzero(routes[remote]).item(), 0)
            if remote.all():
                print(f"[ergo-moe] FlyDSL real sizes {tag}: all rows zero", flush=True)
                continue
            err = _errors(routes[~remote], expected[~remote])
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
            return torch.stack(
                [
                    low + torch.randperm(high - low, generator=cpu)[:top_k]
                    for _ in range(num)
                ]
            )

        # 2560 / 1408: wave items load their own activations and scales (22 up column tiles, down K 1408 = 11 * 128);
        # 4096 / 2048: column tiles in fours and K a multiple of 512 in both projections, so wave items share
        # activation chunks
        for hidden, inter in ((2560, 1408), (4096, 2048)):
            w1, w1_scale = _random_mxfp4(gen, num_experts, inter, hidden)
            w2, w2_scale = _random_mxfp4(gen, num_experts, hidden, inter)
            # (shared tokens, smaller batch, larger batch): a workgroup an item (2-23 tokens), a wave an item (24-512)
            for shared, small, large in ((2, 3, 23), (8, 24, 512)):
                x_s = torch.randn(
                    shared, hidden, generator=gen, device="cuda"
                ).bfloat16()
                ids_s = routes(shared, 0, num_experts // 2)
                # the other tokens: different experts in the two batches; the shared rows first, then last
                x_a = torch.cat(
                    [
                        x_s,
                        torch.randn(
                            small - shared, hidden, generator=gen, device="cuda"
                        ).bfloat16(),
                    ]
                )
                ids_a = torch.cat([ids_s, routes(small - shared, 0, 2 * num_experts)])
                x_b = torch.cat(
                    [
                        torch.randn(
                            large - shared, hidden, generator=gen, device="cuda"
                        ).bfloat16(),
                        x_s,
                    ]
                )
                ids_b = torch.cat(
                    [routes(large - shared, num_experts // 2, 2 * num_experts), ids_s]
                )
                with torch.no_grad():
                    out_a = _flydsl_routes(
                        x_a, w1, w2, w1_scale, w2_scale, ids_a.cuda()
                    )
                    again = _flydsl_routes(
                        x_a, w1, w2, w1_scale, w2_scale, ids_a.cuda()
                    )
                    out_b = _flydsl_routes(
                        x_b, w1, w2, w1_scale, w2_scale, ids_b.cuda()
                    )
                tag = f"FlyDSL route rows (H={hidden}, I={inter}) of {shared} tokens in batches of {small} and {large}"
                self.assertTrue(torch.equal(out_a, again), f"{tag}: second run")
                self.assertTrue(
                    torch.equal(out_a[:shared], out_b[large - shared :]), tag
                )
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
    down, _ = ergo_decode_experts(
        x.contiguous(), w1, w2, w1_scale, w2_scale, ids, *sort
    )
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


def _group_sets(sorted_ids, expert_ids, num_post):
    """{expert id: sorted route ids} of a block-16 sort (the order inside a group is free)."""
    blocks = int(num_post.item()) // 16
    eids = expert_ids[:blocks].tolist()
    return {
        e: torch.cat(
            [sorted_ids[b * 16 : (b + 1) * 16] for b, x in enumerate(eids) if x == e]
        )
        .sort()
        .values
        for e in set(eids)
    }


def _front(x, gate, bias, counter, rank, num_local=64, num_valid=None, scale=2.83):
    from sglang.kernels.ops.moe.ergo_decode_front_gfx950 import ergo_decode_front

    return ergo_decode_front(
        x,
        gate,
        bias,
        counter,
        top_k=8,
        first_local=num_local * rank,
        num_local=num_local,
        routed_scaling_factor=scale,
        num_valid=num_valid,
    )


def _front_ranks(x, gate, bias, counter, num_local, **kwargs):
    """Every EP rank's front outputs, each route's expert id over all ranks (-1 where no rank holds the route)
    and how many ranks hold each route."""
    fronts = [
        _front(x, gate, bias, counter, r, num_local, **kwargs)
        for r in range(gate.shape[0] // num_local)
    ]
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
        self.assertEqual(
            {n: front.max_rows(n) for n in self.ROWS}, {32: 512, 64: 512, 128: 512}
        )
        for n in self.ROWS:
            self.assertLessEqual(
                front._lds_bytes(front.max_rows(n), n), front.LDS_BYTES
            )
        gen = torch.Generator(device="cuda").manual_seed(1)
        gate = (torch.randn(256, 8192, generator=gen, device="cuda") * 0.02).bfloat16()
        bias = torch.zeros(256, device="cuda")
        counter = torch.zeros(front.COUNTER_WORDS, dtype=torch.int32, device="cuda")
        x = torch.randn(
            front.MAX_ROWS + 1, 8192, generator=gen, device="cuda"
        ).bfloat16()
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
                        ref_logits,
                        bias,
                        topk=8,
                        scoring_func="sigmoid",
                        renormalize=True,
                        routed_scaling_factor=2.83,
                        apply_routed_scaling_factor_on_output=True,
                    )
                ref_ids = ref_ids.int()
                for valid in (None, rows - 1):
                    num_valid = (
                        None
                        if valid is None
                        else torch.tensor([valid], dtype=torch.int32, device="cuda")
                    )
                    n = rows if valid is None else valid
                    with torch.no_grad():
                        fronts, picks, holders = _front_ranks(
                            x, gate, bias, counter, num_local, num_valid=num_valid
                        )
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
                        self.assertEqual(
                            int(num_post.item()), int(exp_sort[2].item()), rtag
                        )
                        got, exp = (
                            _group_sets(sids, eids, num_post),
                            _group_sets(*exp_sort),
                        )
                        self.assertEqual(got.keys(), exp.keys(), rtag)
                        for e in exp:
                            self.assertTrue(
                                torch.equal(got[e], exp[e]), f"{rtag} expert {e}"
                            )
                        blocks = int(num_post.item()) // 16
                        self.assertTrue(
                            torch.equal(
                                sids[blocks * 16 :], exp_sort[0][blocks * 16 :]
                            ),
                            rtag,
                        )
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
                n = (
                    blocks if i == 3 else None
                )  # expert ids past the sort's blocks are not written
                self.assertTrue(torch.equal(out[:n], ref[:n]))
            self.assertEqual(int(counter.abs().sum().item()), 0)
            print(
                f"[ergo-moe] front rows={rows}: 21 graph replays equal, counters 0",
                flush=True,
            )


def _triton_variants(kernel) -> int:
    """The compiled variants of a Triton kernel on every device."""
    return sum(len(cache[0]) for cache in kernel.device_caches.values())
