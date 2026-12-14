from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci

register_cuda_ci(est_time=20, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_amd_ci(est_time=15, stage="base-a-jit-kernel-unit", runner_config="amd")

import unittest
from types import SimpleNamespace

import torch

from sglang.kernels.ops.quantization.fp8_kernel import (
    fp8_dtype,
    saturate_to_fp8_range,
)
from sglang.kernels.ops.speculative.dspark.fused_kv_write import (
    fused_kv_norm_rope_write,
)
from sglang.srt.layers.layernorm import GemmaRMSNorm
from sglang.srt.layers.rotary_embedding import get_rope
from sglang.srt.mem_cache.memory_pool import _set_kv_buffer_prefix_valid_impl_fp8
from sglang.test.test_utils import CustomTestCase

DEVICE = torch.device("cuda")
LAYERS, HEADS, HEAD_DIM, POOL, MAX_POS = 3, 2, 128, 64, 4096
KV = HEADS * HEAD_DIM
EPS = 1e-6
# Fused FP8 K against the per-layer FP8 K. Measured on GB300: 1.04% of elements
# differ, the worst by 1.6 FP8 steps; the bounds sit just above that.
K_DIFFER_FRACTION_BOUND = 0.02
K_WORST_STEPS_BOUND = 2.0


class TestFusedKvNormRopeWrite(CustomTestCase):
    def _run(self, *, rotary_dim, is_neox_style):
        g = torch.Generator(device=DEVICE).manual_seed(rotary_dim)
        bs, width = 3, 7
        rows = bs * width
        rope = get_rope(
            HEAD_DIM,
            rotary_dim=rotary_dim,
            max_position=MAX_POS,
            base=10_000_000,
            is_neox_style=is_neox_style,
        ).to(DEVICE)
        norms = [GemmaRMSNorm(HEAD_DIM, eps=EPS).to(DEVICE) for _ in range(LAYERS)]
        for norm in norms:
            norm.weight.data.normal_(0, 0.1, generator=g)
        kv = torch.randn(
            rows, LAYERS * 2 * KV, device=DEVICE, dtype=torch.bfloat16, generator=g
        )
        positions = torch.randint(0, MAX_POS, (rows,), device=DEVICE, generator=g)
        locs = torch.randperm(POOL, device=DEVICE, generator=g)[:rows]
        commit_lens = torch.tensor([width, 3, 0], device=DEVICE, dtype=torch.int32)
        k_bufs = [
            torch.zeros(POOL, HEADS, HEAD_DIM, device=DEVICE, dtype=torch.bfloat16)
            for _ in range(LAYERS)
        ]
        v_bufs = [torch.zeros_like(k) for k in k_bufs]
        meta = torch.tensor(
            [
                [k.data_ptr(), v.data_ptr(), k.stride(0), v.stride(0)]
                for k, v in zip(k_bufs, v_bufs)
            ],
            device=DEVICE,
            dtype=torch.int64,
        )
        fused_kv_norm_rope_write(
            kv,
            meta,
            torch.stack([1.0 + n.weight.float() for n in norms]),
            rope.cos_sin_cache,
            positions,
            locs,
            LAYERS,
            KV,
            HEAD_DIM,
            EPS,
            commit_lens=commit_lens,
            locs_row_width=width,
            is_neox_style=is_neox_style,
            rotary_dim=rotary_dim,
        )

        committed = (
            torch.arange(width, device=DEVICE)[None] < commit_lens[:, None]
        ).reshape(-1)
        view = kv.view(rows, LAYERS, 2, HEADS, HEAD_DIM)
        for layer in range(LAYERS):
            k = norms[layer].forward_native(view[:, layer, 0].reshape(-1, HEAD_DIM))
            dummy_q = torch.zeros_like(k.view(rows, KV))
            _, k = rope.forward_native(positions, dummy_q, k.view(rows, KV))
            k = k.view(rows, HEADS, HEAD_DIM)
            got_k, got_v = k_bufs[layer][locs], v_bufs[layer][locs]
            torch.testing.assert_close(
                got_k[committed], k[committed], atol=1.6e-2, rtol=1.6e-2
            )
            self.assertTrue(torch.equal(got_v[committed], view[committed, layer, 1]))
            # rows past a request's commit length leave the pool untouched
            self.assertEqual(got_k[~committed].abs().sum().item(), 0)
            self.assertEqual(got_v[~committed].abs().sum().item(), 0)

    def test_partial_rope_gemma_norm(self):
        self._run(rotary_dim=64, is_neox_style=True)

    def test_full_rope_interleaved(self):
        self._run(rotary_dim=HEAD_DIM, is_neox_style=False)


class TestFusedKvNormRopeWriteFp8(CustomTestCase):
    """FP8 pools: the fused write against the per-layer FP8 write
    (set_kv_buffer_prefix_valid_tiled_fp8) it stands in for."""

    BS, WIDTH = 3, 7

    def _inputs(self, seed, *, kv_gain=1.0):
        g = torch.Generator(device=DEVICE).manual_seed(seed)
        rows = self.BS * self.WIDTH
        rope = get_rope(
            HEAD_DIM,
            rotary_dim=64,
            max_position=MAX_POS,
            base=10_000_000,
            is_neox_style=True,
        ).to(DEVICE)
        norms = [GemmaRMSNorm(HEAD_DIM, eps=EPS).to(DEVICE) for _ in range(LAYERS)]
        for norm in norms:
            norm.weight.data.normal_(0, 0.1, generator=g)
        kv = (
            torch.randn(rows, LAYERS * 2 * KV, device=DEVICE, generator=g) * kv_gain
        ).to(torch.bfloat16)
        positions = torch.randint(0, MAX_POS, (rows,), device=DEVICE, generator=g)
        locs = torch.randperm(POOL, device=DEVICE, generator=g)[:rows]
        commit_lens = torch.tensor([self.WIDTH, 3, 0], device=DEVICE, dtype=torch.int32)
        return SimpleNamespace(
            rows=rows,
            rope=rope,
            norms=norms,
            kv=kv,
            positions=positions,
            locs=locs,
            commit_lens=commit_lens,
            committed=(
                torch.arange(self.WIDTH, device=DEVICE)[None] < commit_lens[:, None]
            ).reshape(-1),
        )

    def _fused(self, x, dtype, *, scales=None, tensor_scales=False, commit=True):
        k_bufs = [
            torch.zeros(POOL, HEADS, HEAD_DIM, device=DEVICE, dtype=dtype)
            for _ in range(LAYERS)
        ]
        v_bufs = [torch.zeros_like(k) for k in k_bufs]
        meta = torch.tensor(
            [
                [k.data_ptr(), v.data_ptr(), k.stride(0), v.stride(0)]
                for k, v in zip(k_bufs, v_bufs)
            ],
            device=DEVICE,
            dtype=torch.int64,
        )
        fp8 = {}
        if scales is not None:
            fp8 = dict(
                fp8_scales=torch.tensor(scales, device=DEVICE, dtype=torch.float32),
                fp8_pool=k_bufs[0],
                k_scale_is_tensor=tensor_scales,
                v_scale_is_tensor=tensor_scales,
            )
        fused_kv_norm_rope_write(
            x.kv,
            meta,
            torch.stack([1.0 + n.weight.float() for n in x.norms]),
            x.rope.cos_sin_cache,
            x.positions,
            x.locs,
            LAYERS,
            KV,
            HEAD_DIM,
            EPS,
            commit_lens=x.commit_lens if commit else None,
            locs_row_width=self.WIDTH if commit else None,
            is_neox_style=True,
            rotary_dim=64,
            **fp8,
        )
        return k_bufs, v_bufs

    def _per_layer_fp8(self, x, k_rows, v_rows, k_scale, v_scale, tensor_scales):
        """What the per-layer FP8 write stores for these BF16 K/V rows."""
        k_cache = torch.zeros(POOL, KV, device=DEVICE, dtype=fp8_dtype)
        v_cache = torch.zeros_like(k_cache)
        _set_kv_buffer_prefix_valid_impl_fp8(
            k_rows.reshape(x.rows, KV).contiguous(),
            v_rows.reshape(x.rows, KV).contiguous(),
            k_cache,
            v_cache,
            k_scale,
            v_scale,
            x.locs.view(self.BS, self.WIDTH),
            x.commit_lens,
            row_dim=KV,
            k_scale_is_tensor=tensor_scales,
            v_scale_is_tensor=tensor_scales,
        )
        return k_cache.view(POOL, HEADS, HEAD_DIM), v_cache.view(POOL, HEADS, HEAD_DIM)

    def _eager_k(self, x, layer):
        view = x.kv.view(x.rows, LAYERS, 2, HEADS, HEAD_DIM)
        k = x.norms[layer].forward_native(view[:, layer, 0].reshape(-1, HEAD_DIM))
        _, k = x.rope.forward_native(
            x.positions, torch.zeros_like(k.view(x.rows, KV)), k.view(x.rows, KV)
        )
        return k.view(x.rows, HEADS, HEAD_DIM)

    def _check_against_per_layer(self, scales, tensor_scales, *, kv_gain=1.0):
        x = self._inputs(7, kv_gain=kv_gain)
        bf16_k, _ = self._fused(x, torch.bfloat16)
        fp8_k, fp8_v = self._fused(
            x, fp8_dtype, scales=scales, tensor_scales=tensor_scales
        )
        view = x.kv.view(x.rows, LAYERS, 2, HEADS, HEAD_DIM)
        saturated = 0
        for layer, (k_scale, v_scale) in enumerate(scales):
            # The same quantization, applied to the K the fused kernel forms and to
            # the raw V: every byte must agree, unwritten rows included.
            want_k, want_v = self._per_layer_fp8(
                x,
                bf16_k[layer][x.locs],
                view[:, layer, 1],
                k_scale,
                v_scale,
                tensor_scales,
            )
            self.assertTrue(
                torch.equal(fp8_k[layer].view(torch.uint8), want_k.view(torch.uint8))
            )
            self.assertTrue(
                torch.equal(fp8_v[layer].view(torch.uint8), want_v.view(torch.uint8))
            )
            limit = torch.finfo(fp8_dtype).max
            saturated += int((fp8_k[layer].float().abs() == limit).sum())
            saturated += int((fp8_v[layer].float().abs() == limit).sum())
        return saturated

    def test_host_scales(self):
        self._check_against_per_layer([[0.37, 1.9], [1.0, 1.0], [2.5, 0.05]], False)

    def test_tensor_scales(self):
        self._check_against_per_layer([[0.37, 1.9], [1.0, 1.0], [2.5, 0.05]], True)

    def test_saturation(self):
        # Scales small enough that x / scale passes the FP8 maximum.
        for tensor_scales in (False, True):
            saturated = self._check_against_per_layer(
                [[1e-3, 2e-3], [5e-4, 1e-3], [1e-3, 1e-3]], tensor_scales, kv_gain=4.0
            )
            self.assertGreater(saturated, 0)

    def test_plain_store_path_saturates(self):
        """No commit_lens: the prefill commit, whose per-layer route is the plain
        store (set_kv_buffer: divide, then cast). The fused write must equal a
        saturating reference of that arithmetic everywhere, and the plain store
        wherever the plain store stays finite. Scales are exact in BF16, so the
        tensor-scale route's BF16 rounding of the scale changes nothing."""
        scales = [[2.0**-10, 1.5 * 2.0**-10], [0.375, 1.875], [2.0**-9, 0.046875]]
        limit = torch.finfo(fp8_dtype).max
        for tensor_scales in (False, True):
            x = self._inputs(13, kv_gain=4.0)
            bf16_k, _ = self._fused(x, torch.bfloat16, commit=False)
            fp8_k, fp8_v = self._fused(
                x, fp8_dtype, scales=scales, tensor_scales=tensor_scales, commit=False
            )
            view = x.kv.view(x.rows, LAYERS, 2, HEADS, HEAD_DIM)
            saturated = 0
            for layer, (k_scale, v_scale) in enumerate(scales):
                for got, source, scale in (
                    (fp8_k[layer][x.locs], bf16_k[layer][x.locs], k_scale),
                    (fp8_v[layer][x.locs], view[:, layer, 1], v_scale),
                ):
                    divisor = (
                        torch.tensor(scale, device=DEVICE, dtype=torch.float32)
                        if tensor_scales
                        else scale
                    )
                    divided = source.clone().div_(divisor)
                    want = saturate_to_fp8_range(divided, fp8_dtype).to(fp8_dtype)
                    self.assertTrue(
                        torch.equal(got.view(torch.uint8), want.view(torch.uint8))
                    )
                    plain = divided.to(fp8_dtype)
                    finite = plain.float().isfinite()
                    self.assertTrue(
                        torch.equal(
                            got.view(torch.uint8)[finite],
                            plain.view(torch.uint8)[finite],
                        )
                    )
                    saturated += int((got.float().abs() == limit).sum())
            self.assertGreater(saturated, 0)

    def test_no_scale_matches_eager_cast(self):
        # A layer without a scale takes the per-layer write's eager branch: a
        # saturating cast of x itself. The fused write runs it as scale 1.
        x = self._inputs(11, kv_gain=300.0)
        bf16_k, _ = self._fused(x, torch.bfloat16)
        fp8_k, fp8_v = self._fused(x, fp8_dtype, scales=[[1.0, 1.0]] * LAYERS)
        view = x.kv.view(x.rows, LAYERS, 2, HEADS, HEAD_DIM)
        rows = x.locs[x.committed]
        for layer in range(LAYERS):
            for got, source in (
                (fp8_k[layer][rows], bf16_k[layer][rows]),
                (fp8_v[layer][rows], view[x.committed, layer, 1]),
            ):
                want = saturate_to_fp8_range(source, fp8_dtype).to(fp8_dtype)
                self.assertTrue(
                    torch.equal(got.view(torch.uint8), want.view(torch.uint8))
                )

    def test_k_against_eager_norm_rope(self):
        """K differs from the per-layer path only as the BF16 fused write does: the
        kernel's norm + RoPE round differently from the eager modules. V is exact
        (test_host_scales). The measured distance is asserted here."""
        x = self._inputs(7)
        scales = [[0.37, 1.9], [1.0, 1.0], [2.5, 0.05]]
        fp8_k, _ = self._fused(x, fp8_dtype, scales=scales)
        view = x.kv.view(x.rows, LAYERS, 2, HEADS, HEAD_DIM)
        rows = x.locs[x.committed]
        differing = total = 0
        worst = 0.0
        for layer, (k_scale, v_scale) in enumerate(scales):
            want_k, _ = self._per_layer_fp8(
                x, self._eager_k(x, layer), view[:, layer, 1], k_scale, v_scale, False
            )
            got, want = fp8_k[layer][rows].float(), want_k[rows].float()
            differing += int((got != want).sum())
            total += got.numel()
            # In units of the larger value's FP8 spacing (3 mantissa bits).
            spacing = torch.maximum(got.abs(), want.abs()).clamp_min(2.0**-6) / 8
            worst = max(worst, float(((got - want).abs() / spacing).max()))
            torch.testing.assert_close(
                got * k_scale, want * k_scale, atol=1.6e-2, rtol=0.13
            )
        fraction = differing / total
        print(
            f"fused FP8 K vs per-layer FP8 K: {fraction:.4%} differ, worst {worst:.2f} steps"
        )
        self.assertLess(fraction, K_DIFFER_FRACTION_BOUND)
        self.assertLessEqual(worst, K_WORST_STEPS_BOUND)


if __name__ == "__main__":
    unittest.main()
