"""gfx950 FP8 block-scale MoE prefill GEMMs (sglang.kernels.ops.moe.down_prefill_gfx950) vs aiter's fused_moe.

Runs only on ROCm gfx950 with hipcc; everywhere else the test is skipped.
"""

import unittest
from contextlib import nullcontext
from unittest.mock import patch

import torch

from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=40, stage="base-b", runner_config="1-gpu-small-amd-mi35x")


def _gfx950():
    return (
        bool(torch.version.hip)
        and torch.cuda.is_available()
        and torch.cuda.get_device_properties(0).gcnArchName.startswith("gfx950")
    )


@unittest.skipUnless(_gfx950(), "gfx950 (MI35x) only")
class TestMoeDownPrefillGfx950(CustomTestCase):
    """GLM-5.3-Flash FP8 at TP4: hidden 4096, per-rank intermediate 512, top-8 of 288 plus the fused shared expert."""

    E, DIM, INTER, TOPK, LIMIT, MIN_TOK = 289, 4096, 512, 8, 10.0, 512
    # the smallest and the largest batch of the down stage under test, here down_tile_gfx950, and one with padding rows
    TOKENS, PADDED = (2241, 16384), 4160
    # what has to compute them: others take over for a kernel that is not built, and their results pass as well
    STAGES = ["up_prefill", "down_tile"]
    # per token: up_prefill_gfx950 quantizes the intermediate from fp32, aiter from bf16, so 2% of the codes differ
    MAX_REL_L2 = 5e-2

    @classmethod
    def setUpClass(cls):
        import aiter
        from aiter.ops.flydsl.moe_common import GateMode
        from aiter.ops.shuffle import shuffle_weight

        from sglang.kernels.jit.utils.hipcc import hip_version
        from sglang.kernels.ops.moe import down_prefill_gfx950 as M

        if not M.down_prefill_enabled():
            raise unittest.SkipTest(
                "needs ROCm >= 7.2, hipcc and an aiter with fused_moe_prepare_stage2"
            )
        if hip_version() < (7, 3):
            # its compiler cannot build down_tile_gfx950, for which the two launches of down_prefill_gfx950 stand in
            cls.STAGES = [{"down_tile": "_get_kernels"}.get(s, s) for s in cls.STAGES]
        cls.M, cls.aiter, cls.dev = M, aiter, torch.device("cuda", 0)
        cls.extra = {"swiglu_limit": cls.LIMIT, "gate_mode": GateMode.SEPARATED.value}
        torch.manual_seed(0)
        cls.w = []
        for n, k in ((2 * cls.INTER, cls.DIM), (cls.DIM, cls.INTER)):
            t = torch.randn(cls.E, n // 128, 128, k // 128, 128, device=cls.dev) * 0.05
            s = t.abs().amax(dim=(2, 4), keepdim=True) / 448.0
            wq = (t / s).to(torch.float8_e4m3fn)
            ws = shuffle_weight(wq.view(cls.E, n, k), layout=(16, 16)).contiguous()
            ws.is_shuffled = True
            cls.w.append((ws, s.view(cls.E, n // 128, k // 128).contiguous()))

    def _case(self, tok):
        # distinct routed experts per token plus the fused shared expert (E-1) in the last slot of every token
        ids = torch.stack([torch.randperm(self.E - 1)[: self.TOPK] for _ in range(tok)])
        ids = torch.cat([ids, torch.full((tok, 1), self.E - 1)], 1)
        ids = ids.to(self.dev, torch.int32).contiguous()
        wts = torch.softmax(torch.randn(tok, self.TOPK + 1, device=self.dev), -1)
        x = torch.randn(tok, self.DIM, device=self.dev, dtype=torch.bfloat16)
        return x, ids, wts.float().contiguous()

    def _supported(self, x, ids, w13, w2, s2, extra=None):
        return self.M.down_prefill_supported(
            x,
            w13,
            w2,
            ids,
            s2,
            None,
            False,
            False,
            False,
            self.extra if extra is None else extra,
        )

    def _fused_moe(self, *args):
        took = []

        def spy(name):
            stage = getattr(self.M, name)

            def call(*operands):
                out = stage(*operands)
                if out:
                    took.append(name)
                return out

            return patch.object(self.M, name, call)

        # as when the weights are loaded: no batch may have to wait for a build after that
        self.M.build_kernels(args[1], args[2], args[8], self.TOPK + 1, self.LIMIT)
        compiler = "sglang.kernels.jit.utils.hipcc._compile"
        no_build = patch(compiler, side_effect=AssertionError("built by a batch"))
        with (
            spy("up_prefill"),
            spy("down_few"),
            spy("down_tile"),
            spy("_get_kernels"),
            no_build,
        ):
            out = self.M.fused_moe_down_prefill(*args)
        self.assertEqual(took, self.STAGES)
        return out

    def _assert_close(self, out, ref, msg):
        rel = ((out.float() - ref).norm(dim=1) / ref.norm(dim=1)).max().item()
        self.assertLess(rel, self.MAX_REL_L2, f"{msg}: rel_l2={rel:.3e}")

    def test_matches_aiter_and_guards(self):
        from aiter.fused_moe import fused_moe

        (w13, s13), (w2, s2) = self.w
        quant, act = (
            self.aiter.QuantType.per_1x128,
            self.aiter.ActivationType.Silu,
        )
        for tok in self.TOKENS:
            x, ids, wts = self._case(tok)
            self.assertTrue(self._supported(x, ids, w13, w2, s2))
            ref = fused_moe(
                x,
                w13,
                w2,
                wts,
                ids,
                quant_type=quant,
                activation=act,
                w1_scale=s13,
                w2_scale=s2,
                **self.extra,
            ).float()
            for dst in (
                None,
                torch.empty(tok, self.DIM, dtype=x.dtype, device=x.device),
            ):
                extra = (
                    dict(self.extra) if dst is None else {**self.extra, "output": dst}
                )
                # at TP4 prefill graphs hold these calls
                captured = dst is not None and self.INTER == 512
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph) if captured else nullcontext():
                    out = self._fused_moe(
                        x, w13, w2, wts, ids, quant, act, s13, s2, None, None, extra
                    )
                if captured:
                    graph.replay()
                if dst is not None:
                    self.assertEqual(out.data_ptr(), dst.data_ptr())
                self.assertTrue(torch.isfinite(out.float()).all())
                self._assert_close(out, ref, f"tok={tok}, captured={captured}")
        # above the measured range: stay on aiter (this also bounds the scratch buffer)
        big = torch.empty(self.M.MAX_TOK + 1, self.DIM, device=self.dev, dtype=x.dtype)
        big_ids = torch.zeros(self.M.MAX_TOK + 1, self.TOPK + 1, dtype=torch.int32)
        self.assertFalse(self._supported(big, big_ids.to(self.dev), w13, w2, s2))
        del big, big_ids
        # below the crossover, with another top-k width, per-channel scales, unshuffled weights, without the clamp or
        # with a fused_moe argument the split entry point does not take: stay on aiter
        x, ids, _ = self._case(self.MIN_TOK)
        self.assertFalse(self._supported(x[:-1], ids[:-1], w13, w2, s2))
        self.assertFalse(self._supported(x, ids[:, :-1].contiguous(), w13, w2, s2))
        per_channel = torch.ones(self.E, self.DIM, 1, device=self.dev)
        self.assertFalse(self._supported(x, ids, w13, w2, per_channel))
        self.assertFalse(self._supported(x, ids, w13, w2.clone(), s2))
        no_clamp = {"gate_mode": self.extra["gate_mode"]}
        self.assertFalse(self._supported(x, ids, w13, w2, s2, no_clamp))
        self.assertFalse(
            self._supported(x, ids, w13, w2, s2, {**self.extra, "no_combine": True})
        )

    def test_rows_routed_to_no_expert(self):
        """A DP-gathered MoE input routes its padding rows to expert id -1. aiter's sort skips them, so they
        have no scratch row: their output is zero and the stale scratch map is never read."""
        from aiter.fused_moe import fused_moe

        from sglang.kernels.ops.moe import down_tile_gfx950 as tile

        (w13, s13), (w2, s2) = self.w
        quant, act = (
            self.aiter.QuantType.per_1x128,
            self.aiter.ActivationType.Silu,
        )
        tok = self.PADDED
        x, ids, wts = self._case(tok)
        pad = torch.zeros(tok, dtype=torch.bool, device=self.dev)
        pad[tok // 2 - 300 : tok // 2] = True  # the tail of the first DP rank's slot
        pad[-500:] = True  # the tail of the second
        ids[pad] = -1
        self.assertTrue(self._supported(x, ids, w13, w2, s2))
        ref = fused_moe(
            x,
            w13,
            w2,
            wts,
            ids,
            quant_type=quant,
            activation=act,
            w1_scale=s13,
            w2_scale=s2,
            **self.extra,
        ).float()
        self.assertEqual(ref[pad].abs().max().item(), 0.0)
        for poison in (False, True):
            if (
                poison
            ):  # what torch.empty may hold on the first call or after the buffers grow
                dev = x.device
                # not the first buffer of down_tile_gfx950: a state that it leaves as zeros
                for buf in (*self.M._ws.get(dev, ()), *tile._ws.get(dev, ())[1:]):
                    buf.view(-1).view(torch.int16)[:] = 0x7FFF
            out = self._fused_moe(
                x, w13, w2, wts, ids, quant, act, s13, s2, None, None, dict(self.extra)
            ).float()
            self.assertEqual(out[pad].abs().max().item(), 0.0)
            self._assert_close(out[~pad], ref[~pad], f"poison={poison}")


@unittest.skipUnless(_gfx950(), "gfx950 (MI35x) only")
class TestMoeDownPrefillGfx950FewTokens(TestMoeDownPrefillGfx950):
    """The batches of down_few_gfx950."""

    TOKENS, PADDED, STAGES = (512, 2240), 1088, ["up_prefill", "down_few"]


@unittest.skipUnless(_gfx950(), "gfx950 (MI35x) only")
@patch.multiple(
    "sglang.kernels.ops.moe.down_prefill_gfx950",
    up_prefill=lambda *operands: None,
    down_tile=lambda *operands: False,
    load_down_tile=lambda: None,
)
class TestMoeDownPrefillGfx950Fallback(TestMoeDownPrefillGfx950):
    """A toolchain that builds none of the kernels for intermediate 512: aiter's gate/up and the two launches."""

    # both are a8w8; they differ only in where the nine partial sums are rounded to bf16
    TOKENS, MAX_REL_L2, STAGES = (4096, 4429), 1e-2, ["_get_kernels"]


@unittest.skipUnless(_gfx950(), "gfx950 (MI35x) only")
class TestMoeDownPrefillGfx950Tp8(TestMoeDownPrefillGfx950):
    """GLM-5.3-Flash FP8 at TP8: per-rank intermediate 256."""

    INTER, MIN_TOK = 256, 4096
    TOKENS, MAX_REL_L2, STAGES = (4096, 4429), 1e-2, ["_get_kernels"]


if __name__ == "__main__":
    unittest.main()
