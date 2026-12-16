# SPDX-License-Identifier: Apache-2.0
"""Large-vocabulary target sampling on ROCm."""

import unittest
from types import SimpleNamespace

import torch

from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_context
from sglang.srt.sampling.sampling_batch_info import SamplingFacts
from sglang.srt.speculative.dflash_utils import build_speculative_verify_target_probs
from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=20, suite="base-b-test-1-gpu-small-amd-mi35x")


@unittest.skipUnless(torch.version.hip and torch.cuda.is_available(), "ROCm")
class TestVerifySplitSoftmax(unittest.TestCase):
    def setUp(self):
        config = get_context().override_server_args(
            tp_size=1, enable_deterministic_inference=True
        )
        config.install()
        self.addCleanup(config.restore)
        self.enterContext(envs.SGLANG_ROCM_VERIFY_SPLIT_SOFTMAX.override(True))

    @staticmethod
    def verify(x, t, p):
        sampling = SimpleNamespace(
            temperatures=t.reshape(-1, 1),
            top_ps=p,
            facts=SamplingFacts(need_top_k=False, need_top_p=p is not None),
            sampling_seeds=None,
        )
        return build_speculative_verify_target_probs(
            next_token_logits=x,
            sampling_info=sampling,
            draft_token_num=len(x) // len(t),
            bs=len(t),
        )

    def test_verify_row_invariance(self):
        g = torch.Generator(device="cuda").manual_seed(3913)
        for vocab in (65537, 200064):
            with self.subTest(vocab=vocab):
                t = torch.tensor([0.2, 0.7, 1.0, 1.5], device="cuda")
                p = torch.tensor([0.90, 0.95, 0.80, 1.0], device="cuda")
                logits = torch.randn(32, vocab + 8, device="cuda", generator=g)[
                    :, :vocab
                ]
                logits[:, 4096:12288] = -torch.inf
                logits[0, :-1] = -torch.inf
                logits[8, 0:128] = 5.0
                out = self.verify(logits, t, None)
                ref = torch.softmax(logits / t.repeat_interleave(8)[:, None], dim=-1)
                torch.testing.assert_close(out.flatten(0, 1), ref, rtol=1e-5, atol=1e-6)
                self.assertTrue(torch.isfinite(out).all())
                self.assertEqual(out[0, 0, -1].item(), 1.0)
                for top_p in (p, None):
                    whole = self.verify(logits, t, top_p)
                    for i in range(4):
                        part = self.verify(
                            logits[i * 8 : (i + 1) * 8],
                            t[i : i + 1],
                            None if top_p is None else p[i : i + 1],
                        )
                        self.assertTrue(torch.equal(part[0], whole[i]))
                    torch.testing.assert_close(
                        whole.sum(-1), torch.ones_like(whole[..., 0]), atol=1e-5, rtol=0
                    )


if __name__ == "__main__":
    unittest.main()
