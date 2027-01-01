import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=60, suite="base-b-test-1-gpu-small-amd-mi35x")
register_amd_ci(est_time=60, suite="base-b-test-1-gpu-small-amd")


@unittest.skipUnless(
    torch.version.hip
    and torch.cuda.is_available()
    and torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
    in ("gfx950", "gfx942"),
    "gfx950 (MI35x) or gfx942 (MI300X/MI325X) only",
)
class TestSmallMRouterGfx950(CustomTestCase):
    def _ints(self, *shape, bound):
        return torch.randint(-bound, bound + 1, shape, device="cuda").bfloat16()

    def test_router(self):
        self._check_router(4096)

    def test_router_hidden_2560(self):
        from sglang.kernels.ops.moe import smallm_router_gfx950 as R

        arch = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
        if arch != "gfx950":
            x = self._ints(4, 2560, bound=2)
            self.assertFalse(R.smallm_router_supported(x, hidden=2560))
            self.skipTest(f"hidden 2560 takes the unfused path on {arch}")
        self._check_router(2560)

    def _check_router(self, hidden):
        from sglang.kernels.ops.moe import smallm_router_gfx950 as R
        from sglang.kernels.ops.moe.fused_moe_triton_kernels import (
            fused_append_shared_experts_with_weights,
        )
        from sglang.kernels.ops.moe.moe_fused_gate import moe_fused_gate

        torch.manual_seed(0)
        # multiples of 2^-6 times small ints: every dot product is exact in fp32, so the gate GEMM rounding
        # is order-independent and the bf16 logits carry many exact ties (lowest expert id must win)
        wg, ws = (
            self._ints(512, hidden, bound=1) / 64,
            self._ints(1, hidden, bound=1) / 64,
        )
        for tok in (1, 2, 3, 4, 8):
            x = self._ints(tok, hidden, bound=2)
            self.assertTrue(R.smallm_router_supported(x, hidden=hidden))
            w, ids = R.smallm_router(x, wg, ws, 0.5)
            logits = (x.double() @ wg.double().T).bfloat16()
            ref_w, ref_ids = moe_fused_gate(logits, None, 10, scoring_func="softmax")
            ref_ids, ref_w = fused_append_shared_experts_with_weights(
                ref_ids,
                ref_w,
                None,
                1,
                N=512,
                fuse_gate=True,
                hidden_states=x,
                gate_weight=ws,
                scale=0.5,
            )
            self.assertTrue(torch.equal(ids, ref_ids), f"tok={tok}")
            torch.testing.assert_close(w, ref_w, atol=1e-5, rtol=1e-5)
            # a separate shared expert: the same routed slots, as [M, 10]
            routed_w, routed_ids = R.smallm_router(x, wg)
            self.assertTrue(torch.equal(routed_ids, ids[:, :10]), f"tok={tok}")
            self.assertTrue(torch.equal(routed_w, w[:, :10]), f"tok={tok}")

        for bad in (
            self._ints(R.MAX_TOK + 1, hidden, bound=2),
            self._ints(41, hidden, bound=2),
            x.half(),
            x[:, :2048],
        ):
            self.assertFalse(R.smallm_router_supported(bad, hidden=hidden))
        gfx90a = SimpleNamespace(hip=SimpleNamespace(gcn_arch="gfx90a"))
        with mock.patch.object(R, "current_arch", return_value=gfx90a):
            self.assertFalse(R.smallm_router_supported(x, hidden=hidden))

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            gw, gids = R.smallm_router(x, wg, ws, 0.5)
        g.replay()
        g.replay()
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(gids, ids) and torch.equal(gw, w))

    def test_non_finite_logits_match_unfused_path(self):
        from sglang.kernels.ops.moe import smallm_router_gfx950 as R
        from sglang.srt.layers.moe import topk as topk_mod

        arch = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
        if not topk_mod._use_aiter or arch != "gfx950":
            self.skipTest("needs SGLANG_USE_AITER=1 (set by AMD CI) and gfx950")
        inf, nan = float("inf"), float("nan")
        torch.manual_seed(0)
        logits = self._ints(17, 512, bound=64).float() / 16
        logits[1, 7] = inf
        logits[2, [3, 400]] = inf
        logits[3, 9] = nan
        logits[4, [0, 100]] = torch.tensor([nan, inf], device="cuda")
        logits[5, 11] = -inf
        logits[6, 3:] = -inf
        logits[7, 5:] = nan
        logits[8] = nan
        logits[9] = -inf
        # rows 0 and 16 stay finite; all 17 rows are past the router's cap, so the reference is the unfused path
        logits[10:16] = logits[1:7].flip(1)
        # finite bf16 operands: x[m] reads gate columns m and m + 1280 with weight 2, so 2 * 2^127 overflows to
        # +Inf and +Inf - Inf gives NaN
        big = 2.0**127
        wg = torch.zeros(512, 2560, device="cuda", dtype=torch.bfloat16)
        wg[:, :17] = torch.nan_to_num(
            logits / 2, nan=big, posinf=big, neginf=-big
        ).T.bfloat16()
        wg[:, 1280:1297] = torch.where(logits.isnan(), -big, 0.0).T.bfloat16()
        rows = torch.arange(17, device="cuda")
        x = torch.zeros(17, 2560, device="cuda", dtype=torch.bfloat16)
        x[rows, rows] = x[rows, rows + 1280] = 2
        self.assertTrue(bool(wg.isfinite().all()))
        gate = torch.nn.functional.linear(x, wg)
        torch.testing.assert_close(gate, logits.bfloat16(), equal_nan=True)

        cfg = topk_mod.TopKConfig(top_k=10, renormalize=True)
        ref = topk_mod.select_experts(x, gate, cfg)

        def dense(ids, weights):
            out = torch.zeros(ids.shape[0], 512, device="cuda")
            return out.scatter_add_(1, ids.long(), weights.float())

        self.assertFalse(R.smallm_router_supported(x, hidden=2560))
        for tok in (1, 2, R.MAX_TOK):
            for first in range(0, 17 - tok, tok):
                part = slice(first, first + tok)
                w, ids = R.smallm_router(x[part].contiguous(), wg)
                msg = f"tok={tok} first={first}"
                self.assertTrue(bool(((ids >= 0) & (ids < 512)).all()), msg)
                # experts of weight 0 may differ
                torch.testing.assert_close(
                    dense(ids, w),
                    dense(ref.topk_ids[part], ref.topk_weights[part]),
                    atol=1e-5,
                    rtol=1e-5,
                    msg=msg,
                )

    def test_qwen_routing_inputs(self):
        """Expert dispatch (--ep-dispatch-algorithm fake too) and padded rows need the unfused path."""
        from sglang.kernels.ops.moe import smallm_router_gfx950 as R
        from sglang.srt.layers.moe import topk as topk_mod
        from sglang.srt.models.qwen2_moe import _smallm_router_topk_output

        arch = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
        if arch != "gfx950":
            self.skipTest(f"hidden 2560 takes the unfused path on {arch}")
        wg, ws = self._ints(512, 2560, bound=1) / 64, self._ints(1, 2560, bound=1) / 64
        pad = []
        block = SimpleNamespace(
            _smallm_router_ok=True,
            num_fused_shared_experts=0,
            gate=SimpleNamespace(weight=wg),
            shared_expert_gate=SimpleNamespace(weight=ws),
            layer_id=0,
            _shared_expert_scale=lambda: 0.5,
            topk=SimpleNamespace(
                topk_config=topk_mod.TopKConfig(top_k=10),
                routing_inputs=lambda: topk_mod.resolve_routing_inputs(
                    layer_id=0, is_draft=False, num_token_non_padded=pad[0]
                ),
            ),
        )
        fake = SimpleNamespace(ep_dispatch_algorithm="fake")
        n = torch.tensor(1, dtype=torch.int32, device="cuda")
        for tok, num_fused in (
            (1, 0),
            (1, 1),
            (8, 0),
            (8, 1),
            (9, 0),
            (16, 0),
            (17, 0),
        ):
            x = self._ints(tok, 2560, bound=2)
            block.num_fused_shared_experts = num_fused
            for info, bound in ((None, None), (fake, None), (None, n)):
                pad[:] = [bound]
                with mock.patch.object(
                    topk_mod.ExpertLocationDispatchInfo, "init_new", return_value=info
                ):
                    out = _smallm_router_topk_output(block, x)
                fused = info is None and bound is None and tok <= R.MAX_TOK
                self.assertEqual(out is not None, fused, f"tok={tok} info={info}")
                if fused:
                    self.assertEqual(out.topk_ids.shape, (tok, 10 + num_fused))

    def test_glm_router(self):
        from sglang.kernels.ops.moe import smallm_router_gfx950 as R

        torch.manual_seed(0)
        # the gate GEMM is exact in fp32, so only the bf16 round of the logits and the sigmoid are shared with the
        # reference; distinct fp32 biases in GLM-5.3-Flash's range keep the top-8 free of ties
        wg = self._ints(R.GLM_E, 4096, bound=1) / 64
        bias = 7.4 + 0.4 * torch.rand(R.GLM_E, device="cuda")
        rsf, shared_w = 2.5, 0.75
        for tok in (1, 2, 4, 6, 8, 12, 16):
            x = self._ints(tok, 4096, bound=2)
            self.assertTrue(R.smallm_router_supported(x, R.GLM_MAX_TOK))
            w, ids = R.smallm_router_glm(x, wg, bias, rsf, shared_w)
            scores = torch.sigmoid((x.double() @ wg.double().T).bfloat16().float())
            ref_ids = (scores + bias).topk(R.GLM_TOPK, dim=1).indices.sort(1).values
            ref_w = scores.gather(1, ref_ids)
            ref_w = ref_w / ref_w.sum(1, keepdim=True) * rsf

            routed = ids[:, : R.GLM_TOPK].long().sort(1)
            self.assertTrue(torch.equal(routed.values, ref_ids), f"tok={tok}")
            routed_w = w[:, : R.GLM_TOPK].gather(1, routed.indices)
            torch.testing.assert_close(routed_w, ref_w, atol=1e-5, rtol=1e-5)
            self.assertTrue(bool((ids[:, R.GLM_TOPK] == R.GLM_E).all()), f"tok={tok}")
            self.assertTrue(bool((w[:, R.GLM_TOPK] == shared_w).all()), f"tok={tok}")

        self.assertFalse(
            R.smallm_router_supported(self._ints(17, 4096, bound=2), R.GLM_MAX_TOK)
        )

        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            gw, gids = R.smallm_router_glm(x, wg, bias, rsf, shared_w)
        g.replay()
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(gids, ids) and torch.equal(gw, w))

    def _glm_inputs(self, R, tok):
        torch.manual_seed(0)
        wg = self._ints(R.GLM_E, 4096, bound=1) / 64
        bias = 7.4 + 0.4 * torch.rand(R.GLM_E, device="cuda")
        return self._ints(tok, 4096, bound=2), wg, bias

    def _assert_padded_rows(self, R, w, ids, n_valid, shared_w):
        self.assertTrue(bool((ids[n_valid:, : R.GLM_TOPK] == 0).all()))
        self.assertTrue(bool((ids[n_valid:, R.GLM_TOPK] == R.GLM_E).all()))
        self.assertTrue(bool((w[n_valid:] == 0).all()))
        self.assertTrue(bool((w[:n_valid, R.GLM_TOPK] == shared_w).all()))

    def test_glm_router_padded_rows(self):
        from sglang.kernels.ops.moe import smallm_router_gfx950 as R

        rsf, shared_w = 2.5, 0.75
        for tok in (4, 8, 16):
            x, wg, bias = self._glm_inputs(R, tok)
            w, ids = R.smallm_router_glm(x, wg, bias, rsf, shared_w)
            for n_valid in (0, 1, tok - 1, tok):
                n = torch.tensor(n_valid, dtype=torch.int32, device="cuda")
                pw, pids = R.smallm_router_glm(
                    x, wg, bias, rsf, shared_w, num_token_non_padded=n
                )
                msg = f"tok={tok} n_valid={n_valid}"
                self.assertTrue(torch.equal(pids[:n_valid], ids[:n_valid]), msg)
                self.assertTrue(torch.equal(pw[:n_valid], w[:n_valid]), msg)
                self._assert_padded_rows(R, pw, pids, n_valid, shared_w)

        # the bound is read at replay, as cuda_graph_runner refills it in place for each batch
        n = torch.tensor(tok, dtype=torch.int32, device="cuda")
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            gw, gids = R.smallm_router_glm(
                x, wg, bias, rsf, shared_w, num_token_non_padded=n
            )
        for n_valid in (tok, 5, 1):
            n.fill_(n_valid)
            g.replay()
            torch.cuda.synchronize()
            self.assertTrue(torch.equal(gids[:n_valid], ids[:n_valid]), n_valid)
            self.assertTrue(torch.equal(gw[:n_valid], w[:n_valid]), n_valid)
            self._assert_padded_rows(R, gw, gids, n_valid, shared_w)

    def test_glm_moe_topk_output_routing_inputs(self):
        from types import SimpleNamespace

        from sglang.kernels.ops.moe import smallm_router_gfx950 as R
        from sglang.srt.configs.shared_experts import SharedExpertsConfig
        from sglang.srt.layers.moe.topk import TopKConfig

        arch = torch.cuda.get_device_properties(0).gcnArchName.split(":")[0]
        if arch not in R._GLM_ARCHS:
            self.skipTest(f"glm_moe_topk_output takes the unfused path on {arch}")
        x, wg, bias = self._glm_inputs(R, 8)
        cfg = TopKConfig(
            top_k=R.GLM_TOPK + 1,
            shared_experts=SharedExpertsConfig(num_fused_shared_experts=1),
            correction_bias=bias,
            scoring_func="sigmoid",
            routed_scaling_factor=2.5,
            fused_shared_experts_scaling_factor=0.75,
        )
        n = torch.tensor(5, dtype=torch.int32, device="cuda")
        routing = [(n, None)]
        moe = SimpleNamespace(
            _smallm_router_glm_ok=True,
            gate=SimpleNamespace(weight=wg),
            layer_id=0,
            topk=SimpleNamespace(topk_config=cfg, routing_inputs=lambda: routing[0]),
        )
        out = R.glm_moe_topk_output(moe, x)
        self.assertIsNotNone(out)
        self._assert_padded_rows(R, out.topk_weights, out.topk_ids, 5, 0.75)
        # expert-location dispatch (EPLB, non-trivial placement) needs the unfused remap
        routing[0] = (n, object())
        self.assertIsNone(R.glm_moe_topk_output(moe, x))
        # a topk that is a plain callable, as in DeepSeek-V4's MoE stub, has no config to route with
        moe.topk = lambda *a, **kw: None
        self.assertIsNone(R.glm_moe_topk_output(moe, x))

    def test_glm_router_matches_unfused_path(self):
        from sglang.kernels.ops.moe import smallm_router_gfx950 as R
        from sglang.srt.configs.shared_experts import SharedExpertsConfig
        from sglang.srt.layers.moe import topk as topk_mod

        if not topk_mod._use_aiter:
            self.skipTest("needs SGLANG_USE_AITER=1 (set by AMD CI)")
        # the token count crosses GLM_MAX_TOK here, so rows 0..15 must route the same on both sides of it: the
        # fused kernel at M = 16 and the aiter path that M = 17 falls back to, fp32 bias and padding included
        rsf, shared_w = 2.5, 0.75
        x, wg, bias = self._glm_inputs(R, R.GLM_MAX_TOK + 1)
        cfg = topk_mod.TopKConfig(
            top_k=R.GLM_TOPK + 1,
            use_grouped_topk=True,
            num_expert_group=1,
            topk_group=1,
            renormalize=True,
            shared_experts=SharedExpertsConfig(num_fused_shared_experts=1),
            correction_bias=bias,
            scoring_func="sigmoid",
            routed_scaling_factor=rsf,
            fused_shared_experts_scaling_factor=shared_w,
        )
        self.assertFalse(R.smallm_router_supported(x, R.GLM_MAX_TOK))
        logits = (x.double() @ wg.double().T).bfloat16()
        for n_valid in (None, R.GLM_MAX_TOK - 3):
            n = None
            if n_valid is not None:
                n = torch.tensor(n_valid, dtype=torch.int32, device="cuda")
            ref = topk_mod.select_experts(x, logits, cfg, num_token_non_padded=n)
            x16 = x[: R.GLM_MAX_TOK]
            self.assertTrue(R.smallm_router_supported(x16, R.GLM_MAX_TOK))
            w, ids = R.smallm_router_glm(
                x16, wg, bias, rsf, shared_w, num_token_non_padded=n
            )
            ref_ids = ref.topk_ids[: R.GLM_MAX_TOK].int()
            ref_w = ref.topk_weights[: R.GLM_MAX_TOK].float()
            # the routed slots are a set: order them by id on both sides
            got = ids[:, : R.GLM_TOPK].sort(1)
            exp = ref_ids[:, : R.GLM_TOPK].sort(1)
            msg = f"n_valid={n_valid}"
            self.assertTrue(torch.equal(got.values, exp.values), msg)
            self.assertTrue(
                torch.equal(ids[:, R.GLM_TOPK], ref_ids[:, R.GLM_TOPK]), msg
            )
            torch.testing.assert_close(
                w[:, : R.GLM_TOPK].gather(1, got.indices),
                ref_w[:, : R.GLM_TOPK].gather(1, exp.indices),
                atol=1e-5,
                rtol=1e-5,
                msg=msg,
            )
            torch.testing.assert_close(w[:, R.GLM_TOPK], ref_w[:, R.GLM_TOPK], msg=msg)

    def test_glm_router_ties(self):
        from sglang.kernels.ops.moe import smallm_router_gfx950 as R

        torch.manual_seed(0)
        # experts 3i..3i+2 share a gate row and a bias, so their s + bias tie exactly; groups of 3 put a tie
        # across the top-8 boundary, where the lowest expert id must win
        wg = (self._ints(R.GLM_E // 3, 4096, bound=1) / 64).repeat_interleave(3, dim=0)
        bias = 7.4 + 0.4 * torch.rand(R.GLM_E // 3, device="cuda")
        bias = bias.repeat_interleave(3)
        for tok in (1, 6, 16):
            x = self._ints(tok, 4096, bound=2)
            w, ids = R.smallm_router_glm(x, wg, bias, 2.5)
            scores = torch.sigmoid((x.double() @ wg.double().T).bfloat16().float())
            ref_ids = (scores + bias).sort(dim=1, descending=True, stable=True).indices
            self.assertTrue(
                torch.equal(ids[:, : R.GLM_TOPK].long(), ref_ids[:, : R.GLM_TOPK]),
                f"tok={tok}",
            )


if __name__ == "__main__":
    unittest.main()
