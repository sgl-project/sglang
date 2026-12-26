"""gdn_decode_gfx942 against fla: same bits, or fall back."""

import itertools
import unittest

import torch

from sglang.srt.utils import is_gfx942_supported
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=60, suite="base-b-test-1-gpu-small-amd")

H, HV, D = 2, 8, 128
STATE_DTYPES = (torch.float32, torch.bfloat16)


@unittest.skipUnless(is_gfx942_supported(), "gfx942 (MI300X / MI325X) only")
class TestGdnDecodeGfx942(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        from sglang.kernels.ops.attention import gdn_decode_gfx942 as g
        from sglang.kernels.ops.attention.fla.fused_recurrent import (
            fused_recurrent_gated_delta_rule_packed_decode,
        )

        cls.g = g
        cls.ref = staticmethod(fused_recurrent_gated_delta_rule_packed_decode)

    def inputs(
        self,
        B,
        seed,
        slots=None,
        a_stride=HV,
        dt_dtype=torch.bfloat16,
        state_dtype=torch.float32,
        top_slots=False,
    ):
        gen = torch.Generator(device="cuda").manual_seed(seed)
        r = lambda *s: torch.randn(*s, device="cuda", generator=gen)
        slots = slots or 2 * B + 3
        mixed = r(B, (2 * H + HV) * D).to(torch.bfloat16)
        a = r(B, a_stride).to(torch.bfloat16)[:, :HV]
        b = r(B, HV).to(torch.bfloat16)
        A_log = r(HV)
        dt_bias = r(HV).to(dt_dtype)
        state = (r(slots, HV, D, D) * 0.1).to(state_dtype)
        if top_slots:
            idx = torch.arange(slots - 1, slots - 1 - B, -1, device="cuda").int()
        else:
            idx = torch.randperm(slots, device="cuda", generator=gen)[:B].int()
        idx[1::5] = -1
        return mixed, a, b, A_log, dt_bias, state, idx

    def tables(self, state_dtype):
        if state_dtype == torch.bfloat16:
            return self.g.HIP_KERNELS_BF16, self.g.KERNELS_BF16
        return self.g.HIP_KERNELS, self.g.KERNELS

    def run_both(self, B, seed, **kw):
        mixed, a, b, A_log, dt_bias, state, idx = self.inputs(B, seed, **kw)
        scale = D**-0.5
        s_ref, s_new = state.clone(), state.clone()
        o_ref = torch.full((B, 1, HV, D), 7.0, dtype=torch.bfloat16, device="cuda")
        o_new = o_ref.clone()
        self.ref(
            mixed_qkv=mixed,
            a=a,
            b=b,
            A_log=A_log,
            dt_bias=dt_bias,
            scale=scale,
            initial_state=s_ref,
            out=o_ref,
            ssm_state_indices=idx,
            use_qk_l2norm_in_kernel=True,
        )
        handled = self.g.try_packed_decode(
            mixed, a, b, A_log, dt_bias, scale, s_new, o_new, idx
        )
        return handled, (o_ref, s_ref), (o_new, s_new), state

    def test_bits(self):
        for dtype in STATE_DTYPES:
            hips, tritons = self.tables(dtype)
            for lo, hi, *_ in hips + tritons:
                for B in sorted({lo, (lo + hi) // 2, hi}):
                    with self.subTest(B=B, state=dtype):
                        handled, ref, new, before = self.run_both(
                            B, B, state_dtype=dtype
                        )
                        self.assertTrue(handled)
                        for r, n in zip(ref, new):
                            torch.testing.assert_close(n, r, rtol=0, atol=0)
                        self.assertFalse(torch.equal(new[1], before))

    def test_slot_pitch(self):
        # slot pitch larger than one state: HIP and t2 kernels take it, bv8 falls back
        for B, dtype in itertools.product((8, 32, 64, 128), STATE_DTYPES):
            mixed, a, b, A_log, dt_bias, state, idx = self.inputs(
                B, 100 + B, state_dtype=dtype
            )
            pool = state.new_zeros(state.shape[0], HV * D * D + 16 * D)
            view = pool[:, : HV * D * D].view(-1, HV, D, D)
            view.copy_(state)
            s_ref = state.clone()
            o_ref = torch.empty((B, 1, HV, D), dtype=torch.bfloat16, device="cuda")
            o_new = torch.empty_like(o_ref)
            self.ref(
                mixed_qkv=mixed,
                a=a,
                b=b,
                A_log=A_log,
                dt_bias=dt_bias,
                scale=D**-0.5,
                initial_state=s_ref,
                out=o_ref,
                ssm_state_indices=idx,
                use_qk_l2norm_in_kernel=True,
            )
            handled = self.g.try_packed_decode(
                mixed, a, b, A_log, dt_bias, D**-0.5, view, o_new, idx
            )
            hip = any(e[0] <= B <= e[1] for e in self.tables(dtype)[0])
            self.assertEqual(handled, hip or B > 16, f"B={B} {dtype}")
            if handled:
                torch.testing.assert_close(o_new, o_ref, rtol=0, atol=0)
                torch.testing.assert_close(view, s_ref, rtol=0, atol=0)

    def test_top_slots_of_large_pool(self):
        for dtype in STATE_DTYPES:
            hips, tritons = self.tables(dtype)
            limit = 2**31 // (HV * D * D * dtype.itemsize)
            for B, slots, expected in (
                (tritons[-1][0], limit - 1, True),
                (tritons[-1][0], limit, False),
                (hips[-1][1], 2 * limit + 1, True),
            ):
                with self.subTest(B=B, slots=slots, state=dtype):
                    handled, ref, new, before = self.run_both(
                        B, B, slots=slots, state_dtype=dtype, top_slots=True
                    )
                    self.assertEqual(handled, expected)
                    if handled:
                        self.assertTrue(torch.equal(new[0], ref[0]))
                        self.assertTrue(torch.equal(new[1], ref[1]))
                        self.assertFalse(torch.equal(new[1][-1], before[-1]))

    def test_fallback(self):
        for dtype in STATE_DTYPES:
            self.assertFalse(
                self.run_both(257, 257, state_dtype=dtype)[0], f"B=257 {dtype}"
            )
        self.assertFalse(
            self.run_both(8, 8, state_dtype=torch.float16)[0], "fp16 state"
        )
        # a with a token stride the Triton code objects were not built for
        self.assertFalse(self.run_both(64, 64, a_stride=2 * HV)[0], "a stride 16")
        for B in (8, 64):
            self.assertFalse(
                self.run_both(B, B, dt_dtype=torch.float32)[0], f"B={B} fp32 dt_bias"
            )


if __name__ == "__main__":
    unittest.main()
