"""Verify the CPU dispatch decisions for deferred Kimi logits."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.kernels.ops.sampling import top_p_renorm_hip
from sglang.srt.layers import logits_processor as lp
from sglang.srt.speculative import dflash_worker_v2 as dw
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestDFlashBf16Fallback(unittest.TestCase):
    def test_only_uniform_top_p_keeps_bf16(self):
        facts = SimpleNamespace(
            need_top_p=True, edits_logits=False, need_top_k=False, need_min_p=False
        )
        sampling = SimpleNamespace(facts=facts, sampling_mask_batch_indices=None)
        batch = SimpleNamespace(return_logprob=False, sampling_info=sampling)

        def eligible(layout=None, selector=None, dtype=torch.bfloat16):
            return dw._can_gather_bf16_for_top_p(dtype, batch, layout, selector)

        with (
            patch.object(dw, "is_gfx95_supported", return_value=True),
            patch.object(
                dw.envs.SGLANG_ENABLE_AMD_MONO_RUNTIME_K31_OPTIMIZATION,
                "get",
                return_value=True,
            ),
            patch.object(
                top_p_renorm_hip, "has_fused_softmax_top_p_hip", return_value=True
            ) as fused,
        ):
            self.assertFalse(eligible(layout=object()))
            self.assertFalse(eligible(selector=(object(), object())))
            self.assertFalse(eligible(dtype=torch.float16))
            for key in vars(facts):
                with patch.object(facts, key, not getattr(facts, key)):
                    self.assertFalse(eligible())
            with patch.object(batch, "return_logprob", True):
                self.assertFalse(eligible())
            with patch.object(sampling, "sampling_mask_batch_indices", [0]):
                self.assertFalse(eligible())
            fused.assert_not_called()
            self.assertTrue(eligible())
            fused.return_value = False
            self.assertFalse(eligible())

    def test_lm_head_writes_supplied_output(self):
        processor = SimpleNamespace(
            use_fp32_lm_head=False,
            use_fp32_lm_head_output=False,
            rl_on_policy_target=None,
        )
        x = torch.ones(2, 4, dtype=torch.bfloat16)
        head = SimpleNamespace(weight=torch.arange(12).reshape(3, 4).bfloat16())
        out = x.new_empty(2, 3)
        with (
            patch.object(lp, "_use_aiter_lm_head", True),
            patch.object(lp, "use_intel_amx_backend", return_value=False),
            patch.object(lp, "_lm_head_uses_mm_out_dtype", return_value=False),
            patch.object(lp, "tgemm", create=True) as tuned,
        ):
            result = lp.LogitsProcessor._compute_lm_head(processor, x, head, out=out)
            self.assertIs(result, out)
            torch.testing.assert_close(out, x @ head.weight.T)
            tuned.mm.assert_not_called()
            lp.LogitsProcessor._compute_lm_head(processor, x, head)
            tuned.mm.assert_called_once_with(x, head.weight)


if __name__ == "__main__":
    unittest.main()
