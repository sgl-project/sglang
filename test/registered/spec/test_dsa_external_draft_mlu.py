"""Verify native MLU DSA targets with dense external drafts."""

import tempfile
import unittest

from sglang.srt.environ import envs
from sglang.test.ci.ci_register import register_mlu_ci
from sglang.test.mlu import dsa_mtp as dsa
from sglang.test.test_utils import CustomTestCase

register_mlu_ci(est_time=180, suite="extra-test-1-mlu")


class TestMLUDSAExternalDraft(CustomTestCase):
    def test_external_drafts(self):
        # Span partial pages and cross the DSA indexer's sparse threshold.
        prompts = [[(i + 3 * n) % 128 for i in range(n)] for n in (63, 65, 2051)]
        params = dict(temperature=0, max_new_tokens=12, ignore_eos=True)
        config = dsa.create_dsa_mtp_config()
        config.num_nextn_predict_layers = 0
        with dsa.engine_args(config, max_total_tokens=12288) as common:
            baseline = dsa.generate_baseline(prompts, params, **common)
            for algorithm, architecture, backend in (
                ("STANDALONE", "LlamaForCausalLM", None),
                ("EAGLE", "LlamaForCausalLMEagle", None),
                ("EAGLE3", "LlamaForCausalLMEagle3", None),
                ("EAGLE3", "LlamaForCausalLMEagle3", "triton"),
            ):
                with (
                    self.subTest(algorithm=algorithm, backend=backend),
                    envs.SGLANG_USE_HND_KVCACHE.override(backend != "triton"),
                    tempfile.TemporaryDirectory() as draft,
                ):
                    draft_config = dsa.create_dense_draft_config(architecture)
                    if backend == "triton":
                        draft_config.index_share_for_mtp_iteration = True
                        draft_config.index_topk = config.index_topk
                    draft_config.save_pretrained(draft)
                    spec = dsa.speculative_args(algorithm=algorithm, draft=draft)
                    spec["speculative_draft_attention_backend"] = backend
                    dsa.check_greedy_batch(
                        self,
                        prompts,
                        params,
                        baseline,
                        common | spec,
                        draft_prefill=backend != "triton",
                    )


if __name__ == "__main__":
    unittest.main()
