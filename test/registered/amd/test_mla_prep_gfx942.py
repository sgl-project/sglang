import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=30, suite="base-b-test-1-gpu-small-amd")

YARN = {
    "rope_type": "deepseek_yarn",
    "factor": 40,
    "original_max_position_embeddings": 4096,
    "beta_fast": 32,
    "beta_slow": 1,
    "mscale": 1.0,
    "mscale_all_dim": 1.0,
}
SLOTS = 8192
FP8 = torch.float8_e4m3fnuz


def _gfx942():
    return (
        torch.version.hip is not None
        and torch.cuda.is_available()
        and torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx942")
    )


@unittest.skipUnless(_gfx942(), "gfx942 (MI300X / MI325X) only")
class TestMlaPrepGfx942(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        from sglang.kernels.ops.attention import mla_prep_gfx942
        from sglang.srt.layers.rotary_embedding import get_rope_wrapper

        cls.M = mla_prep_gfx942
        cls.rope = get_rope_wrapper(
            64, 64, 163840, 10000, False, YARN, torch.bfloat16, device="cuda"
        ).cuda()
        cls.g = torch.Generator(device="cuda").manual_seed(0)

    def _inputs(self, b, scale):
        g = self.g
        bmm = torch.randn(16, b, 512, device="cuda", generator=g) * scale
        qkv = torch.randn(b, 16, 192, device="cuda", generator=g) * scale
        lat = torch.randn(b, 1, 576, device="cuda", generator=g) * scale
        pos = torch.randint(0, 163840, (b,), device="cuda", generator=g)
        loc = torch.randperm(SLOTS, device="cuda", generator=g)[:b]
        kv = torch.randint(
            0, 256, (SLOTS, 1, 576), dtype=torch.uint8, device="cuda", generator=g
        )
        return (
            bmm.bfloat16().transpose(0, 1),
            qkv.bfloat16()[..., 128:],
            lat.bfloat16()[..., :512],
            lat.bfloat16()[..., 512:],
            kv,
            pos,
            loc,
        )

    def _reference(self, q_nope_out, q_pe, k_nope, k_pe, kv, pos, loc):
        q_pe, k_pe = self.rope(pos, q_pe.clone(), k_pe.clone())
        q = torch.cat([q_nope_out, q_pe], dim=-1)
        kv = kv.clone()
        kv[loc] = torch.cat([k_nope, k_pe], dim=-1).to(FP8).view(torch.uint8)
        return q, kv

    def _fused(self, q_nope_out, q_pe, k_nope, k_pe, kv, pos, loc, cos=None):
        kv = kv.clone()
        q = self.M.try_mla_prep(
            q_nope_out,
            q_pe,
            k_nope,
            k_pe,
            kv,
            self.rope.cos_cache if cos is None else cos,
            self.rope.sin_cache,
            pos,
            loc,
        )
        return q, kv

    def test_bit_identical(self):
        for b in (1, 2, 3, 4, 7, 8, 16, 32, 64, 128, 256):
            for scale in (1.0, 0.01, 60.0):
                args = self._inputs(b, scale)
                q_ref, kv_ref = self._reference(*args)
                q, kv = self._fused(*args)
                self.assertIsNotNone(q, (b, scale))
                self.assertTrue(
                    torch.equal(q.view(torch.int16), q_ref.view(torch.int16))
                )
                self.assertTrue(torch.equal(kv, kv_ref), (b, scale))

    def test_consecutive_steps(self):
        args = list(self._inputs(64, 1.0))
        kv_ref, kv = args[4].clone(), args[4].clone()
        for step, b in enumerate((8, 1, 64)):
            step_args = [a[:b] for a in args[:4]] + [
                None,
                (args[5][:b] + step) % 163840,
            ]
            step_args.append(args[6][64 - b :] if step % 2 else args[6][:b])
            step_args[4] = kv_ref
            q_ref, kv_ref = self._reference(*step_args)
            q = self.M.try_mla_prep(
                *step_args[:4],
                kv,
                self.rope.cos_cache,
                self.rope.sin_cache,
                *step_args[5:],
            )
            self.assertTrue(torch.equal(q.view(torch.int16), q_ref.view(torch.int16)))
            self.assertTrue(torch.equal(kv, kv_ref), step)

    def test_fallback(self):
        args = list(self._inputs(4, 1.0))
        cos, sin = self.rope.cos_cache, self.rope.sin_cache
        self.assertIsNone(self._fused(*args, cos=cos.half())[0])
        self.assertIsNone(self._fused(*args, cos=cos[..., :16])[0])
        bad = dict(
            q_pe=args[1].float(),
            k_nope=args[2].new_zeros(4, 1, 520)[..., 4:516],
            pos=args[5].int(),
            loc=args[6].int(),
        )
        names = ("q_nope_out", "q_pe", "k_nope", "k_pe", "kv", "pos", "loc")
        for name, value in bad.items():
            call = dict(zip(names, args))
            call[name] = value
            self.assertIsNone(self._fused(*call.values())[0], name)
        for name in names:
            call = dict(zip(names, args))
            call[name] = call[name].cpu()
            q, kv = self._fused(*call.values())
            self.assertIsNone(q, name)
            self.assertTrue(torch.equal(kv.cpu(), args[4].cpu()), name)
        self.assertIsNone(self._fused(*args, cos=cos.cpu())[0])
        empty = (a[:0] for a in args[:4])
        q = self.M.try_mla_prep(*empty, args[4], cos, sin, args[5][:0], args[6][:0])
        self.assertEqual(q.shape, (0, 16, 576))

    def test_layer_supported(self):
        attn = SimpleNamespace(
            rotary_emb=self.rope,
            kv_cache_dtype="fp8_e4m3",
            num_local_heads=16,
            kv_lora_rank=512,
            qk_rope_head_dim=64,
            dcp_size=1,
        )
        self.assertTrue(self.M.layer_supported(attn))
        for key, value in (
            ("kv_cache_dtype", "auto"),
            ("num_local_heads", 32),
            ("dcp_size", 2),
        ):
            self.assertFalse(
                self.M.layer_supported(SimpleNamespace(**{**vars(attn), key: value}))
            )
        with mock.patch.dict("os.environ", {"SGLANG_ROCM_MLA_PREP_GFX942": "0"}):
            self.assertFalse(self.M.layer_supported(attn))


if __name__ == "__main__":
    unittest.main()
