"""Output metadata and reasoning state across embedding-only restarts."""

import unittest
from array import array
from unittest.mock import Mock

import numpy as np

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import (
    CustomTestCase,
    maybe_stub_sgl_kernel,
    published_topology,
)

maybe_stub_sgl_kernel()

from sglang.srt.constrained.reasoner_grammar_backend import ReasonerGrammarObject
from sglang.srt.managers.req import Req
from sglang.srt.managers.schedule_batch import retract_all
from sglang.srt.managers.scheduler_components.logprob_result_processor import (
    SchedulerLogprobResultProcessor,
)
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.utils.weight_versions import record_weight_version_events
from sglang.test.scheduler_test_utils import release_only_retirer

register_cpu_ci(est_time=8, suite="extra-test-cpu-intel")


class TestEmbeddingRestart(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.enterContext(published_topology())
        tree = Mock()
        tree.supports_prefix_sharing.return_value = False
        self.retirer = release_only_retirer(tree_cache=tree)

    def test_output_metadata_matches_only_the_new_generation(self):
        req = Req(
            "restart",
            "",
            array("q", [1, 2, 3]),
            SamplingParams(),
            input_embeds=[[0.0]] * 3,
            return_logprob=True,
            return_sampling_logprobs=True,
            return_sampling_mask=True,
            top_logprobs_num=1,
            token_ids_logprob=[5],
        )
        req.init_next_round_input()
        req.logprob.input_token_logprobs_idx = [1, 2, 3]

        def append_token(token):
            req.output_ids.append(token)
            SchedulerLogprobResultProcessor.append_output_token_logprobs(
                req=req,
                token_id=token,
                logprob=-token / 100,
                top_logprobs_idx=[[token]],
                top_logprobs_val=[[-token / 100]],
                token_ids_logprobs_idx=[[5]],
                token_ids_logprobs_val=[[-token / 10]],
            )
            req.sampling_mask_rows.append(
                -token / 100,
                np.array([token], dtype=np.int32),
                np.array([-token / 100], dtype=np.float32),
            )

        append_token(11)
        req.ignored_stop_token_len = 1
        record_weight_version_events([req], "v1")
        self.assertEqual(retract_all(reqs=[req], request_retirer=self.retirer), [])

        req.init_next_round_input()
        append_token(21)
        append_token(22)
        self.assertEqual(list(req.output_ids), [21, 22])
        self.assertEqual(req.sampling_mask_rows.view().token_ids.tolist(), [21, 22])
        self.assertEqual(req.weight_version_events, [])
        self.assertIsNone(req.ignored_stop_token_len)
        self.assertEqual(req.logprob.output_token_logprobs_idx, [21, 22])
        self.assertEqual(req.logprob.output_token_logprobs_val, [-0.21, -0.22])
        self.assertEqual(req.logprob.output_top_logprobs_idx, [[21], [22]])
        self.assertEqual(req.logprob.output_top_logprobs_val, [[-0.21], [-0.22]])
        self.assertEqual(req.logprob.output_token_ids_logprobs_idx, [[5], [5]])
        self.assertEqual(req.logprob.output_token_ids_logprobs_val, [[-2.1], [-2.2]])
        self.assertEqual(req.logprob.input_token_logprobs_idx, [1, 2, 3])

    def test_partial_reasoning_end_does_not_cross_restarts(self):
        req = Req("reason", "", array("q", [1]), SamplingParams(), input_embeds=[[0.0]])
        req.grammar = ReasonerGrammarObject(grammar=None, think_end_ids=[8, 9])
        req.grammar.maybe_init_reasoning(True)
        for _ in range(2):
            req.init_next_round_input()
            tokens = [7] * 201 + [8]
            req.output_ids.extend(tokens)
            for token in tokens:
                req.grammar.accept_token(token)
            req.update_reasoning_tokens(token_id=tokens, think_end_ids=[8, 9])
            self.assertEqual(retract_all(reqs=[req], request_retirer=self.retirer), [])
            self.assertIsNone(req.grammar.current_token)
            self.assertEqual(req.grammar.tokens_in_think, 0)
            self.assertEqual(req.reasoning_tokens, 0)
        req.update_reasoning_tokens(token_id=[9, 7], think_end_ids=[8, 9])
        self.assertEqual(req.reasoning_tokens, 2)


if __name__ == "__main__":
    unittest.main()
