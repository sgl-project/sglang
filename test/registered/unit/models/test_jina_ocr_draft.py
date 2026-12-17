"""Jina-OCR's draft shares the target's embedding and head through the platform's
memory calls, so it also starts on builds without CUDA (e.g. XPU)."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.models.jina_ocr import JinaOCRForCausalLMNextN
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestJinaOCRDraftSharesTargetWeights(CustomTestCase):
    def test_sharing_weights_does_not_touch_cuda(self):
        draft = SimpleNamespace(
            model=SimpleNamespace(embed_tokens=SimpleNamespace(weight=torch.zeros(1))),
            lm_head=SimpleNamespace(weight=torch.zeros(1)),
        )
        embed, head = torch.ones(2), torch.ones(3)

        with (
            patch("torch.cuda.empty_cache", side_effect=AssertionError("cuda")),
            patch("torch.cuda.synchronize", side_effect=AssertionError("cuda")),
            patch("sglang.srt.models.jina_ocr.current_platform") as platform,
        ):
            JinaOCRForCausalLMNextN.set_embed_and_head(draft, embed, head)

        self.assertIs(draft.model.embed_tokens.weight, embed)
        self.assertIs(draft.lm_head.weight, head)
        platform.empty_cache.assert_called_once()
        platform.synchronize.assert_called_once()


if __name__ == "__main__":
    unittest.main()
