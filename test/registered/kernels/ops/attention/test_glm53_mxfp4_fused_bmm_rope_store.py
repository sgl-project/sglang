"""ROCm tests for fused DSA query absorb, GPT-J RoPE, and MXFP4 cache store."""

import unittest

import torch

from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=60, stage="base-b", runner_config="1-gpu-small-amd-mi35x")

_FILL = 0xA5


def _cos_sin(max_pos, device, dtype):
    inv_freq = 1.0 / (
        10000 ** (torch.arange(0, 64, 2, device=device, dtype=torch.float32) / 64)
    )
    angles = (
        torch.arange(max_pos, device=device, dtype=torch.float32)[:, None]
        * inv_freq[None, :]
    )
    return angles.cos().to(dtype), angles.sin().to(dtype)


def _rope_ref(x, positions, cos, sin):
    c = cos[positions].float()[:, None, :]
    s = sin[positions].float()[:, None, :]
    x_float = x.float()
    even, odd = x_float[..., 0::2], x_float[..., 1::2]
    return torch.stack([even * c - odd * s, odd * c + even * s], -1).flatten(-2)


def _absorb_ref(q_nope, w_kc, w_scale):
    batch, heads, projection = q_nope.shape
    groups = (projection + 127) // 128
    padded = torch.zeros(
        (batch, heads, groups * 128), dtype=torch.float32, device=q_nope.device
    )
    padded[:, :, :projection] = q_nope.float()
    grouped = padded.view(batch, heads, groups, 128)
    amax = grouped.abs().amax(-1).clamp_min(1e-10)
    dtype_max = torch.finfo(w_kc.dtype).max
    scale = amax / dtype_max
    quantized = (
        (grouped / scale[..., None]).clamp(-dtype_max, dtype_max).to(w_kc.dtype).float()
    )
    out = torch.zeros((batch, heads, 512), dtype=torch.float32, device=q_nope.device)
    for group in range(groups):
        start = group * 128
        end = min(start + 128, projection)
        weight = w_kc[:, start:end, :].float()
        out += (
            torch.einsum("bhp,hpn->bhn", quantized[:, :, group, : end - start], weight)
            * scale[:, :, group, None]
        )
    return out * w_scale


def _cache(slots, device="cuda"):
    return torch.full((slots, 1, 400), _FILL, dtype=torch.uint8, device=device)


@unittest.skipUnless(
    torch.version.hip is not None and torch.cuda.is_available(), "needs ROCm GPU"
)
class TestGLM53MXFP4FusedBmmRopeStore(CustomTestCase):
    def _inputs(
        self,
        batch,
        rows,
        *,
        heads=16,
        slots=8192,
        cos_dtype=torch.float32,
        squeeze_k=False,
        seed=0,
    ):
        device = "cuda"
        generator = torch.Generator(device=device).manual_seed(seed)
        q_nope = torch.randn(
            (batch, heads, 192), generator=generator, device=device
        ).bfloat16()
        weight = (
            torch.randn((heads, 512, 192), generator=generator, device=device) * 0.05
        ).to(torch.float8_e4m3fn)
        w_kc = weight.transpose(1, 2)
        w_scale = torch.tensor([0.37], device=device)
        q_pe = torch.randn(
            (batch, heads, 64), generator=generator, device=device
        ).bfloat16()
        latent = torch.randn((rows, 576), generator=generator, device=device).bfloat16()
        if squeeze_k:
            k_nope, k_pe = latent[:, :512], latent[:, 512:]
        else:
            k_nope = latent[:, :512].unsqueeze(1)
            k_pe = latent[:, 512:].unsqueeze(1)
        positions = torch.randint(
            0, 300_000, (rows,), generator=generator, device=device
        )
        locations = (
            torch.randperm(slots - 64, generator=generator, device=device)[:rows]
            .add_(64)
            .to(torch.int64)
        )
        cos, sin = _cos_sin(300_001, device, cos_dtype)
        return (
            q_nope,
            w_kc,
            w_scale,
            q_pe,
            k_nope,
            k_pe,
            positions,
            locations,
            cos,
            sin,
            slots,
        )

    def _run_fused(self, inputs, cache):
        from sglang.kernels.ops.attention.dsa.glm53_mxfp4_fused_bmm_rope_store import (
            glm53_mxfp4_fused_bmm_rope_store,
        )

        (
            q_nope,
            w_kc,
            w_scale,
            q_pe,
            k_nope,
            k_pe,
            positions,
            locations,
            cos,
            sin,
            _,
        ) = inputs
        result = glm53_mxfp4_fused_bmm_rope_store(
            q_nope=q_nope,
            w_kc=w_kc,
            w_scale=w_scale,
            q_pe=q_pe,
            k_nope=k_nope,
            k_pe=k_pe,
            positions=positions,
            cos=cos,
            sin=sin,
            kv_cache=cache,
            locations=locations,
        )
        torch.cuda.synchronize()
        return result

    def _assert_cache_matches_writer(self, inputs, cache, k_pe_out):
        from sglang.kernels.ops.kvcache.dsa_quant_mxfp4 import set_mla_kv_buffer_mxfp4

        k_nope, locations, slots = inputs[4], inputs[7], inputs[10]
        reference = _cache(slots)
        set_mla_kv_buffer_mxfp4(
            reference,
            locations,
            k_nope.reshape(-1, 1, 512),
            k_pe_out.reshape(-1, 1, 64),
        )
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(cache, reference))

    def _check(self, batch, rows, **kwargs):
        inputs = self._inputs(batch, rows, **kwargs)
        (
            q_nope,
            w_kc,
            w_scale,
            q_pe,
            k_nope,
            k_pe,
            positions,
            locations,
            cos,
            sin,
            slots,
        ) = inputs
        cache = _cache(slots)
        q_out, k_pe_out = self._run_fused(inputs, cache)
        self.assertEqual(q_out.shape, (batch, q_nope.shape[1], 576))
        self.assertEqual(q_out.dtype, torch.bfloat16)
        self.assertEqual(k_pe_out.shape, (rows, 64))
        if batch:
            absorb = _absorb_ref(q_nope, w_kc, w_scale)
            relative_error = (q_out[:, :, :512].float() - absorb).norm() / absorb.norm()
            self.assertLess(float(relative_error), 2e-3)
            q_pe_ref = _rope_ref(q_pe, positions[:batch], cos, sin)
            torch.testing.assert_close(
                q_out[:, :, 512:].float(),
                q_pe_ref,
                atol=1.6e-2,
                rtol=1.6e-2,
            )
        k_pe_ref = _rope_ref(k_pe.reshape(rows, 1, 64), positions, cos, sin).view(
            rows, 64
        )
        torch.testing.assert_close(k_pe_out.float(), k_pe_ref, atol=1.6e-2, rtol=1.6e-2)
        self._assert_cache_matches_writer(inputs, cache, k_pe_out)

    def test_decode_shapes(self):
        for batch in (1, 8, 64, 256):
            with self.subTest(batch=batch):
                self._check(batch, batch)

    def test_more_k_rows_than_queries(self):
        self._check(4, 12, squeeze_k=True, cos_dtype=torch.bfloat16)

    def test_4d_cos_sin_layout(self):
        inputs = list(self._inputs(4, 4))
        cos_2d, sin_2d = inputs[8], inputs[9]
        inputs[8] = inputs[8][:, None, None, :]
        inputs[9] = inputs[9][:, None, None, :]
        cache = _cache(inputs[-1])
        q_out, k_pe_out = self._run_fused(tuple(inputs), cache)
        k_pe_ref = _rope_ref(
            inputs[5].reshape(4, 1, 64), inputs[6], cos_2d, sin_2d
        ).view(4, 64)
        torch.testing.assert_close(k_pe_out.float(), k_pe_ref, atol=1.6e-2, rtol=1.6e-2)
        q_pe_ref = _rope_ref(inputs[3], inputs[6], cos_2d, sin_2d)
        torch.testing.assert_close(
            q_out[:, :, 512:].float(), q_pe_ref, atol=1.6e-2, rtol=1.6e-2
        )
        self._assert_cache_matches_writer(tuple(inputs), cache, k_pe_out)

    def test_slot_zero_flushed_and_zero_rows_match_the_writer(self):
        inputs = self._inputs(8, 8)
        k_nope, locations = inputs[4], inputs[7]
        locations[0] = 0
        k_nope[0] = float("nan")
        k_nope[1] = 1e-12
        k_nope[2] = 0.0
        k_nope[3, 0, 32:64] = 1e-12
        cache = _cache(inputs[-1])
        _, k_pe_out = self._run_fused(inputs, cache)
        self.assertTrue(torch.all(cache[0] == _FILL))
        for row in (1, 2):
            stored = cache[int(locations[row]), 0]
            self.assertTrue(torch.all(stored[:256] == 0), row)
            self.assertTrue(torch.all(stored[256:272] == 127), row)
        self.assertEqual(int(cache[int(locations[3]), 0, 257]), 127)
        self.assertTrue(torch.all(cache[int(locations[3]), 0, 16:32] == 0))
        self._assert_cache_matches_writer(inputs, cache, k_pe_out)

    def test_non_finite_and_overflow_rows_are_zeroed_like_the_writer(self):
        import triton

        inputs = self._inputs(8, 8)
        k_nope, k_pe, locations = inputs[4], inputs[5], inputs[7]
        k_nope[1, 0, 100] = float("nan")
        k_nope[2, 0, :32] = 1e30
        k_pe[3, 0, 0] = float("inf")
        cache = _cache(inputs[-1])
        _, k_pe_out = self._run_fused(inputs, cache)
        for row in (1, 2, 3):
            stored = cache[int(locations[row]), 0]
            self.assertTrue(torch.all(stored[:256] == 0), row)
            self.assertTrue(torch.all(stored[256:272] == 127), row)
            self.assertTrue(torch.all(stored[272:] == 0), row)
        if not triton.knobs.runtime.debug:
            self._assert_cache_matches_writer(inputs, cache, k_pe_out)

    def test_invalid_locations_are_skipped(self):
        inputs = self._inputs(8, 8)
        locations = inputs[7]
        locations[3] = -1
        locations[5] = inputs[-1]
        cache = _cache(inputs[-1])
        self._run_fused(inputs, cache)
        written = torch.zeros(cache.shape[0], dtype=torch.bool, device="cuda")
        written[locations[(locations > 0) & (locations < inputs[-1])]] = True
        self.assertTrue(torch.all(cache[~written] == _FILL))
        self.assertEqual(int(written.sum()), 6)

    def test_rejects_invalid_contracts(self):
        inputs = self._inputs(4, 8)
        noncontiguous = torch.cat([inputs[6], inputs[6]])[::2]
        with self.assertRaisesRegex(ValueError, "positions must be contiguous"):
            self._run_fused(
                (*inputs[:6], noncontiguous, *inputs[7:]), _cache(inputs[-1])
            )
        bad_heads = self._inputs(4, 4, heads=12)
        with self.assertRaisesRegex(ValueError, "power of two"):
            self._run_fused(bad_heads, _cache(bad_heads[-1]))


if __name__ == "__main__":
    unittest.main()
