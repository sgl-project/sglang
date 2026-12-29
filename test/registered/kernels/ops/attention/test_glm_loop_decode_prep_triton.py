"""`glm_loop_decode_prep_triton` (ROCm GLM LoopLM decode prep) must match the launches it replaces.

The fused MRoPE + KV row store gives byte-identical KV rows and a query within one bf16 ulp
(fp32 fma vs mul+sub per kernel); with ``q_absorb`` the absorbed query is bit-identical to
aiter's batched GEMM as ``rocm_absorb_q_bmm`` calls it.
"""

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.utils import is_hip
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=30, suite="base-b-test-1-gpu-small-amd-mi35x")

_IS_ROCM = is_hip() and torch.cuda.is_available()
_IS_GFX950 = _IS_ROCM and "gfx950" in torch.cuda.get_device_properties(0).gcnArchName


def _rope():
    from sglang.srt.layers.rotary_embedding.mrope import MRotaryEmbedding

    return MRotaryEmbedding(
        64,
        64,
        262144,
        1000000,
        False,
        torch.bfloat16,
        mrope_section=[8, 12, 12],
        mrope_interleaved=True,
        mrope_interleaved_glm=True,
    ).cuda()


def _prep_inputs(rows, heads, slots=4096):
    q_full = torch.randn(rows, heads, 576, device="cuda", dtype=torch.bfloat16)
    latent = torch.randn(rows, 576, device="cuda", dtype=torch.bfloat16)
    k_nope = torch.randn(rows, 512, device="cuda", dtype=torch.bfloat16)
    positions = torch.randint(0, 200000, (3, rows), device="cuda")
    loc = torch.randperm(slots - 1, device="cuda")[:rows] + 1
    loc[0] = 0  # the reserved padding slot: skipped
    return q_full[..., 512:], latent[:, None, 512:], k_nope, positions, loc


def _absorb_inputs(rows, heads, nope, seed, slots=4096):
    """GLM-5 q_b output [rows, heads, nope + 64] split as forward_mla_rocm does."""
    g = torch.Generator(device="cuda").manual_seed(seed)
    q = torch.randn(rows, heads, nope + 64, generator=g, device="cuda").bfloat16()
    q[..., :5] *= 40
    latent = torch.randn(rows, 576, generator=g, device="cuda").bfloat16()
    k_nope = torch.randn(rows, 512, generator=g, device="cuda").bfloat16()
    positions = torch.randint(0, 200000, (3, rows), generator=g, device="cuda")
    loc = torch.randperm(slots - 1, generator=g, device="cuda")[:rows] + 1
    loc[0] = 0  # the reserved padding slot: skipped
    w_kc = (torch.randn(heads, nope, 512, generator=g, device="cuda") * 0.05).to(
        torch.float8_e4m3fn
    )
    w_scale = torch.tensor([0.0173], device="cuda")
    return (
        q[..., :nope],
        q[..., nope:],
        latent[:, None, 512:],
        k_nope,
        positions,
        loc,
        w_kc,
        w_scale,
    )


def _unfused(rope, buf, loc, k_nope, k_pe, q_pe, positions):
    from sglang.kernels.ops.kvcache.mla_buffer import (
        set_mla_kv_buffer_triton,
        set_mla_kv_buffer_triton_fp8_quant,
    )

    rows = k_nope.shape[0]
    q, k = rope.forward_triton(positions, q_pe, k_pe)
    if buf.dtype == torch.bfloat16:
        set_mla_kv_buffer_triton(buf, loc, k_nope, k.view(rows, 64))
    else:
        set_mla_kv_buffer_triton_fp8_quant(
            buf, loc, k_nope, k.view(rows, 64), buf.dtype
        )
    return q


def _run_split_prep(rope, pool, loc, q_pe, k_nope, k_pe, positions, **kwargs):
    """`dsa_loop_hip.run_split_prep` on a raw e4m3 pool, the store resolved to `pool`."""
    from sglang.kernels.ops.kvcache.mla_buffer import (
        set_mla_kv_buffer_triton_fp8_quant,
    )
    from sglang.srt.layers.attention.dsa import dsa_loop, dsa_loop_hip

    def store_mla(layer, write_loc, nope, rope_part):
        set_mla_kv_buffer_triton_fp8_quant(
            pool.view(torch.uint8), write_loc, nope, rope_part, pool.dtype
        )

    backend = SimpleNamespace(
        kv_layers=SimpleNamespace(layer=lambda _: SimpleNamespace(store_mla=store_mla))
    )
    with (
        mock.patch.object(dsa_loop, "kv_write_loc", lambda *a, **k: loc),
        mock.patch.object(dsa_loop.KVWriteLoc, "for_layer", lambda *a: None),
    ):
        return dsa_loop_hip.run_split_prep(
            backend,
            layer=SimpleNamespace(layer_id=0),
            forward_batch=None,
            q_pe=q_pe,
            k_nope=k_nope,
            k_pe=k_pe,
            rotary_emb=rope,
            positions=positions,
            **kwargs,
        )


@unittest.skipUnless(_IS_ROCM, "needs a ROCm GPU")
class TestGlmLoopDecodePrepTriton(CustomTestCase):
    def test_matches_unfused(self):
        from sglang.kernels.ops.attention.glm_loop_decode_prep_triton import (
            glm_loop_decode_prep_triton,
        )

        torch.manual_seed(0)
        rope = _rope()
        for heads, rows, dtype in (
            (64, 16, torch.float8_e4m3fn),
            (64, 3, torch.float8_e4m3fn),
            (8, 4, torch.bfloat16),
            (8, 33, torch.bfloat16),
            (16, 8, torch.float8_e4m3fn),
        ):
            with self.subTest(heads=heads, rows=rows, dtype=dtype):
                q_pe, k_pe, k_nope, positions, loc = _prep_inputs(rows, heads)
                ref_buf = torch.zeros(4096, 1, 576, device="cuda").to(dtype)
                buf = ref_buf.clone()
                q_ref = _unfused(rope, ref_buf, loc, k_nope, k_pe, q_pe, positions)
                q_out = torch.empty_like(q_ref)
                glm_loop_decode_prep_triton(
                    buf, loc, k_nope, k_pe, q_pe, q_out, rope, positions, skip_loc=0
                )
                self.assertTrue(
                    torch.equal(ref_buf.view(torch.uint8), buf.view(torch.uint8))
                )
                self.assertFalse(buf[0].float().abs().sum().item())
                diff = (q_out.float() - q_ref.float()).abs()
                ulp = q_ref.float().abs().clamp(min=1e-30) * 2.0**-7
                self.assertTrue(bool((diff <= ulp).all()))
                self.assertLess((diff > 0).float().mean().item(), 0.01)

    def test_split_prep_resolves_store(self):
        """`run_split_prep` resolves the store through `capture_mla_row_writes`."""
        torch.manual_seed(1)
        rope = _rope()
        rows, heads = 8, 64
        q_pe, k_pe, k_nope, positions, loc = _prep_inputs(rows, heads)
        pool = torch.zeros(4096, 1, 576, device="cuda", dtype=torch.float8_e4m3fn)
        ref_pool = pool.clone()
        q_ref = _unfused(rope, ref_pool, loc, k_nope, k_pe, q_pe, positions)
        q_out = _run_split_prep(rope, pool, loc, q_pe, k_nope, k_pe, positions)
        self.assertIsNotNone(q_out)
        self.assertTrue(torch.equal(ref_pool.view(torch.uint8), pool.view(torch.uint8)))
        self.assertLess((q_out != q_ref).float().mean().item(), 0.01)


@unittest.skipUnless(_IS_GFX950, "needs a gfx950 GPU")
class TestGlmLoopDecodePrepQAbsorb(CustomTestCase):
    def test_bitwise_vs_two_launches(self):
        from aiter.ops.triton.batched_gemm_a8w8_a_per_token_group_prequant_w_per_batched_tensor_quant import (
            batched_gemm_a8w8_a_per_token_group_prequant_w_per_batched_tensor_quant as bmm,
        )

        from sglang.kernels.ops.attention.glm_loop_decode_prep_triton import (
            glm_loop_decode_prep_triton,
        )
        from sglang.srt.models.deepseek_common.attention_forward_methods.forward_mla_rocm import (
            _absorb_bmm_config,
        )

        rope = _rope()
        for heads, rows, nope, dtype in (
            (8, 1, 192, torch.float8_e4m3fn),  # GLM-5 TP8 decode / draft
            (8, 4, 192, torch.float8_e4m3fn),  # MTP verify
            (8, 3, 192, torch.bfloat16),
            (8, 16, 192, torch.float8_e4m3fn),
            (8, 33, 192, torch.float8_e4m3fn),
            (16, 8, 192, torch.float8_e4m3fn),
            (64, 4, 192, torch.float8_e4m3fn),
            (8, 4, 128, torch.float8_e4m3fn),  # even K
        ):
            with self.subTest(heads=heads, rows=rows, nope=nope, dtype=dtype):
                q_nope, q_pe, k_pe, k_nope, positions, loc, w_kc, w_scale = (
                    _absorb_inputs(rows, heads, nope, seed=rows * 7 + heads)
                )
                cfg = _absorb_bmm_config(heads, rows, 512)
                ref_buf = torch.zeros(4096, 1, 576, device="cuda").to(dtype)
                buf = ref_buf.clone()
                ref_c = bmm(
                    X=q_nope,
                    WQ=w_kc.transpose(-1, -2),
                    w_scale=w_scale,
                    group_size=128,
                    YQ=None,
                    transpose_bm=False,
                    transpose_bm_in=True,
                    dtype=torch.bfloat16,
                    config=dict(cfg),
                )
                ref_q = torch.empty_like(q_pe)
                glm_loop_decode_prep_triton(
                    ref_buf, loc, k_nope, k_pe, q_pe, ref_q, rope, positions, skip_loc=0
                )
                q_out = torch.empty_like(q_pe)
                c = glm_loop_decode_prep_triton(
                    buf,
                    loc,
                    k_nope,
                    k_pe,
                    q_pe,
                    q_out,
                    rope,
                    positions,
                    skip_loc=0,
                    q_absorb=(q_nope, w_kc.transpose(-1, -2), w_scale, cfg),
                )
                self.assertEqual(c.shape, ref_c.shape)
                self.assertEqual(c.stride(), ref_c.stride())
                self.assertTrue(
                    torch.equal(c.view(torch.int16), ref_c.view(torch.int16))
                )
                self.assertTrue(
                    torch.equal(q_out.view(torch.int16), ref_q.view(torch.int16))
                )
                self.assertTrue(
                    torch.equal(ref_buf.view(torch.uint8), buf.view(torch.uint8))
                )

    def test_split_prep_with_q_absorb(self):
        """The job forward_mla_rocm builds returns `rocm_absorb_q_bmm`'s output next to the
        rotated query and stores the same KV rows."""
        from sglang.srt.models.deepseek_common.attention_forward_methods import (
            forward_mla_rocm as fmr,
        )

        if not fmr._use_aiter_gfx95:
            self.skipTest("needs the aiter gfx95 path")
        rope = _rope()
        rows, heads = 4, 8
        q_nope, q_pe, k_pe, k_nope, positions, loc, w_kc, w_scale = _absorb_inputs(
            rows, heads, 192, seed=11
        )
        attn = SimpleNamespace(w_kc=w_kc, w_scale=w_scale)
        job = fmr._rocm_q_absorb_with_prep_job(attn, q_nope)
        self.assertIsNotNone(job)

        ref_pool = torch.zeros(4096, 1, 576, device="cuda", dtype=torch.float8_e4m3fn)
        pool = ref_pool.clone()
        split_prep_args = (loc, q_pe, k_nope, k_pe, positions)
        ref_q = _run_split_prep(rope, ref_pool, *split_prep_args, q_absorb=None)
        ref_c = fmr.rocm_absorb_q_bmm(attn, q_nope, is_capture_mode=True)
        q_rot, c = _run_split_prep(rope, pool, *split_prep_args, q_absorb=job)
        self.assertTrue(torch.equal(q_rot.view(torch.int16), ref_q.view(torch.int16)))
        self.assertTrue(torch.equal(c.view(torch.int16), ref_c.view(torch.int16)))
        self.assertEqual(c.stride(), ref_c.stride())
        self.assertTrue(torch.equal(pool.view(torch.uint8), ref_pool.view(torch.uint8)))


if __name__ == "__main__":
    unittest.main()
