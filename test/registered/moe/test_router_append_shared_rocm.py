"""Routing into a persistent buffer with pre-filled shared
columns must equal router + `fused_append_shared_experts` bit for bit, across reuse and graph
replay; padded batches keep the old path."""

import unittest
from contextlib import nullcontext
from unittest.mock import patch

import torch

from sglang.srt.utils import is_hip
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=20, suite="base-b-test-1-gpu-small-amd")


@unittest.skipUnless(is_hip(), "aiter router path is ROCm-only")
class TestRouterAppendShared(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        from sglang.srt.configs.shared_experts import SharedExpertsConfig
        from sglang.srt.layers.moe import topk as topk_mod

        if not (topk_mod._use_aiter and topk_mod._is_gfx95):
            raise unittest.SkipTest("needs SGLANG_USE_AITER=1")
        cls.topk_mod = topk_mod
        torch.manual_seed(0)
        cls.E = 256
        cls.bias = (torch.randn(cls.E, device="cuda") * 0.1).to(torch.bfloat16)
        cls.config = topk_mod.TopKConfig(
            top_k=9,
            use_grouped_topk=True,
            topk_group=1,
            num_expert_group=1,
            renormalize=True,
            shared_experts=SharedExpertsConfig(num_fused_shared_experts=1),
            correction_bias=cls.bias,
            routed_scaling_factor=2.5,
            scoring_func="sigmoid",
        )

    def _route(self, logits, enabled, num_token_non_padded=None):
        with (
            nullcontext()
            if enabled
            else patch.object(
                self.topk_mod.topk_hip, "shared_append_options", return_value={}
            )
        ):
            out = self.topk_mod.select_experts(
                hidden_states=torch.empty(
                    logits.shape[0], 8, dtype=torch.bfloat16, device="cuda"
                ),
                router_logits=logits,
                topk_config=self.config,
                num_token_non_padded=num_token_non_padded,
            )
        return out.topk_ids.clone(), out.topk_weights.clone()

    def test_matches_append_path(self):
        for _ in range(2):
            for m in (1, 2, 4, 7, 16, 64, 300):
                logits = torch.randn(m, self.E, device="cuda", dtype=torch.bfloat16)
                ref_ids, ref_w = self._route(logits, False)
                ids, w = self._route(logits, True)
                self.assertEqual(ids.shape, (m, 9))
                torch.testing.assert_close(ids, ref_ids, rtol=0, atol=0)
                torch.testing.assert_close(w, ref_w, rtol=0, atol=0)
                self.assertTrue((ids[:, 8] == self.E).all())
        # the enabled calls took the persistent-buffer route
        from sglang.srt.layers.moe import topk_hip

        self.assertTrue(topk_hip._AITER_SHARED_APPEND_BUFFERS)

    def test_padded_rows_keep_old_path(self):
        logits = torch.randn(8, self.E, device="cuda", dtype=torch.bfloat16)
        ntnp = torch.tensor([5], dtype=torch.int32, device="cuda")
        ref_ids, ref_w = self._route(logits, False, ntnp)
        ids, w = self._route(logits, True, ntnp)
        torch.testing.assert_close(ids, ref_ids, rtol=0, atol=0)
        torch.testing.assert_close(w, ref_w, rtol=0, atol=0)
        self.assertTrue((w[5:] == 0).all())

    def test_graph_replay(self):
        m = 4
        logits = torch.randn(m, self.E, device="cuda", dtype=torch.bfloat16)
        hs = torch.empty(m, 8, dtype=torch.bfloat16, device="cuda")
        self.topk_mod.select_experts(hs, logits, self.config)  # warm buffers
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            out = self.topk_mod.select_experts(hs, logits, self.config)
        for _ in range(3):
            logits.copy_(torch.randn_like(logits))
            g.replay()
            ref_ids, ref_w = self._route(logits, False)
            torch.testing.assert_close(out.topk_ids, ref_ids, rtol=0, atol=0)
            torch.testing.assert_close(out.topk_weights, ref_w, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
