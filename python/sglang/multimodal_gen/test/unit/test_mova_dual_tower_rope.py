import unittest
from unittest import mock

import torch

from sglang.multimodal_gen.runtime.models.bridges import mova_dual_tower as bridge


def _inputs(batch, seq, heads, head_dim, device="cuda", dtype=torch.bfloat16):
    torch.manual_seed(0)
    x = torch.randn(batch, seq, heads * head_dim, device=device, dtype=dtype)
    ang = torch.randn(seq, head_dim // 2, device=device, dtype=torch.float32)
    cache = torch.cat([ang.cos(), ang.sin()], dim=-1).contiguous()
    view = x.view(batch, seq, heads, head_dim)
    return view, cache


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
class TestMovaDualTowerRope(unittest.TestCase):
    def setUp(self):
        bridge._ROPE_SINGLE_FUSION.disabled = False
        bridge._ROPE_SINGLE_FUSION.verified = False
        bridge._ROPE_SINGLE_FUSION.verified_sigs = set()

    def _reference(self, view, cache):
        out, _ = bridge.apply_flashinfer_rope_qk_inplace(
            view.clone(), view.clone(), cache, is_neox=True
        )
        return out

    def test_single_rope_bit_exact(self):
        for batch, seq, heads, head_dim in ((1, 256, 12, 128), (2, 96, 40, 128)):
            view, cache = _inputs(batch, seq, heads, head_dim)
            ref = self._reference(view, cache)
            out = bridge._rope_inplace(view.clone(), cache)
            self.assertEqual(out.shape, view.shape)
            self.assertTrue(
                torch.equal(out.view(torch.int16), ref.view(torch.int16)),
                f"mismatch at {view.shape}",
            )
        self.assertFalse(bridge._ROPE_SINGLE_FUSION.disabled)
        self.assertEqual(len(bridge._ROPE_SINGLE_FUSION.verified_sigs), 2)
        self.assertTrue(bridge._ROPE_SINGLE_FUSION.verified)

    def test_verified_signature_skips_reference(self):
        view, cache = _inputs(1, 128, 40, 128)
        bridge._rope_inplace(view.clone(), cache)  # first sight verifies
        self.assertTrue(
            bridge._ROPE_SINGLE_FUSION.is_verified(
                (tuple(view.shape), view.dtype, cache.dtype)
            )
        )
        src = view.clone()
        ref = self._reference(src, cache)
        with mock.patch.object(
            bridge, "_rope_pair_inplace", side_effect=AssertionError("reference ran")
        ):
            out = bridge._rope_inplace(src, cache)  # verified: single rope in place
        self.assertTrue(torch.equal(out.view(torch.int16), ref.view(torch.int16)))

    def test_cpu_falls_back_to_pair_path(self):
        view, cache = _inputs(1, 16, 4, 128, device="cpu", dtype=torch.float32)
        ref = self._reference(view, cache)
        out = bridge._rope_inplace(view.clone(), cache)
        self.assertTrue(torch.equal(out, ref))
        self.assertEqual(len(bridge._ROPE_SINGLE_FUSION.verified_sigs), 0)

    def test_non_contiguous_falls_back_to_pair_path(self):
        view, cache = _inputs(2, 64, 8, 128)
        x = view.transpose(0, 1).contiguous().transpose(0, 1)  # non-contiguous
        self.assertFalse(x.is_contiguous())
        ref = self._reference(x, cache)
        out = bridge._rope_inplace(x, cache)
        self.assertTrue(torch.equal(out.view(torch.int16), ref.view(torch.int16)))
        self.assertEqual(len(bridge._ROPE_SINGLE_FUSION.verified_sigs), 0)

    def test_mismatch_disables_gate_and_returns_reference(self):
        view, cache = _inputs(1, 64, 8, 128)
        ref = self._reference(view, cache)
        with mock.patch.object(bridge, "_rope_single_inplace", lambda v, c: v * 2):
            out = bridge._rope_inplace(view.clone(), cache)
        self.assertTrue(bridge._ROPE_SINGLE_FUSION.disabled)
        self.assertTrue(torch.equal(out.view(torch.int16), ref.view(torch.int16)))
        # disabled gate: later calls take the reference path untouched
        view2, cache2 = _inputs(1, 64, 8, 128)
        out2 = bridge._rope_inplace(view2.clone(), cache2)
        self.assertTrue(
            torch.equal(
                out2.view(torch.int16), self._reference(view2, cache2).view(torch.int16)
            )
        )


if __name__ == "__main__":
    unittest.main()
