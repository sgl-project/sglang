"""EAGLE on LFM2 needs an explicit draft model path, and LFM2 targets expose the
embed/head interface the EAGLE worker shares with its draft. CPU only."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.arg_groups import speculative_hook
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _check(arch: str, algorithm: str, draft_path):
    cfg = SimpleNamespace(
        speculative_algorithm=algorithm, speculative_draft_model_path=draft_path
    )
    with patch.object(speculative_hook, "resolving_view", return_value=cfg):
        speculative_hook._reject_lfm2_eagle_without_draft(
            object(), arch, SpeculativeAlgorithm.from_string(algorithm)
        )


class TestLfm2EagleDraftPath(CustomTestCase):
    def test_rejects_eagle_without_draft(self):
        for arch in ("Lfm2ForCausalLM", "Lfm2MoeForCausalLM"):
            for algorithm in ("EAGLE", "EAGLE3"):
                with self.subTest(arch=arch, algorithm=algorithm):
                    with self.assertRaisesRegex(
                        ValueError, "--speculative-draft-model-path"
                    ):
                        _check(arch, algorithm, None)

    def test_allows_eagle_with_draft(self):
        _check("Lfm2MoeForCausalLM", "EAGLE", "some-org/lfm2-eagle-draft")

    def test_leaves_other_models_alone(self):
        # Models whose checkpoints bundle a draft rely on the target fallback.
        _check("Glm5NextForConditionalGeneration", "EAGLE", None)
        _check("LlamaForCausalLM", "EAGLE", None)


class TestLfm2EmbedAndHead(CustomTestCase):
    def test_returns_embedding_and_lm_head_weights(self):
        from sglang.srt.models.lfm2 import Lfm2ForCausalLM
        from sglang.srt.models.lfm2_moe import Lfm2MoeForCausalLM

        embed, head = object(), object()
        fake = SimpleNamespace(
            model=SimpleNamespace(embed_tokens=SimpleNamespace(weight=embed)),
            lm_head=SimpleNamespace(weight=head),
        )
        for cls in (Lfm2ForCausalLM, Lfm2MoeForCausalLM):
            with self.subTest(cls=cls.__name__):
                result = cls.get_embed_and_head(fake)
                self.assertIs(result[0], embed)
                self.assertIs(result[1], head)


if __name__ == "__main__":
    unittest.main()
