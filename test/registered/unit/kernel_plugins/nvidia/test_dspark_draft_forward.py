"""The plugin sees the proposer's final graph decision before draft KV work."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import torch

from sglang.srt.environ import envs
from sglang.srt.speculative.dspark_components.dspark_draft import DraftBlockProposer
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, stage="base-a", runner_config="cpu")


class TestDSparkDraftForward(CustomTestCase):
    def test_callback_replaces_legacy_work_and_observes_the_actual_padded_graph(self):
        for runs_graph in (False, True):
            for plugin in (False, True):
                with self.subTest(runs_graph=runs_graph, plugin=plugin):
                    bs, gamma = 3, 2
                    events = []
                    proposer = object.__new__(DraftBlockProposer)
                    proposer.gamma = proposer.query_token_num = gamma
                    proposer.sample_from_anchor = True
                    proposer._mask_token_id = 0
                    proposer._draft_block_ids_buf = None
                    proposer._draft_block_spec_info = None
                    proposer._num_token_non_padded = None
                    proposer._dp_moe_sync = False
                    legacy = Mock(side_effect=lambda **kw: events.append("legacy"))
                    callback = Mock(side_effect=lambda **kw: events.append("plugin"))
                    proposer.deferred_draft_kv = SimpleNamespace(
                        before_draft_forward=legacy
                    )
                    proposer.draft_model = SimpleNamespace()
                    graph = SimpleNamespace(
                        capture_bs=[2, 4], can_run_graph=lambda batch: runs_graph
                    )

                    def forward(batch):
                        events.append("forward")
                        return SimpleNamespace(
                            can_run_graph=runs_graph,
                            logits_output=SimpleNamespace(
                                hidden_states=torch.zeros(bs * gamma, 3)
                            ),
                        )

                    proposer.draft_model_runner = SimpleNamespace(
                        attn_backend=SimpleNamespace(needs_cpu_seq_lens=False),
                        decode_cuda_graph_runner=graph,
                        runner_ids=object(),
                        forward=forward,
                        device="cpu",
                    )
                    batch = SimpleNamespace(
                        seq_lens=torch.ones(bs, dtype=torch.int64),
                        req_pool_indices=torch.arange(bs),
                        reqs=[object() for _ in range(bs)],
                        can_run_decode_cuda_graph=runs_graph,
                        is_extend_in_batch=False,
                        dp_spec_prefill_coordination_applied=False,
                    )
                    window = SimpleNamespace(
                        positions_2d=torch.zeros(bs, gamma, dtype=torch.int64),
                        verify_cache_loc_2d=torch.arange(bs * gamma).reshape(bs, gamma),
                        iteration_ids=SimpleNamespace(bind=Mock()),
                    )
                    with envs.SGLANG_DSPARK_EMBED_IN_GRAPH.override(False):
                        result = proposer._run_forward(
                            batch=batch,
                            draft_input=SimpleNamespace(
                                bonus_tokens=torch.zeros(bs, dtype=torch.int64)
                            ),
                            verify_window=window,
                            bs=bs,
                            embed_module=torch.nn.Embedding(1, 3),
                            sampling_info=None,
                            before_forward=callback if plugin else None,
                        )
                    chosen, other = (callback, legacy) if plugin else (legacy, callback)
                    chosen.assert_called_once_with(
                        graph_bs=4 if runs_graph else None, reqs=batch.reqs
                    )
                    other.assert_not_called()
                    self.assertEqual(
                        events, ["plugin" if plugin else "legacy", "forward"]
                    )
                    self.assertEqual(result.can_run_graph, runs_graph)


if __name__ == "__main__":
    unittest.main()
