"""A PD decode's first EAGLE draft input carries a rejection-sampling proposal.

PD prefill sends the first draft token, its probability and hidden state, but
not the distribution the token was drawn from. With rejection sampling on
(the ROCm default for EAGLE top-k 1), the decode's first draft step stacks
that missing proposal with the steps it drafts itself.
"""

import contextlib
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.environ import envs
from sglang.srt.managers.overlap_utils import FutureMap
from sglang.srt.runtime_context import get_context
from sglang.srt.speculative import eagle_disaggregation
from sglang.srt.speculative.eagle_disaggregation import (
    build_eagle_disagg_draft_input,
    pd_first_draft_proposal,
)
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")
register_cpu_ci(est_time=9, stage="nightly", runner_config="cpu-intel-ut")

VOCAB = 11


def _spec(rejection_sampling=True, multi_layer=False):
    return SimpleNamespace(
        speculative_eagle_topk=1,
        speculative_num_steps=3,
        enable_multi_layer_eagle=multi_layer,
        speculative_use_rejection_sampling=rejection_sampling,
    )


def _batch(tokens, *, seeds=None, hf_config=None):
    # One entry per request: a token, or the token chain of multi-layer EAGLE.
    chains = [list(t) if isinstance(t, tuple) else [t] for t in tokens]
    seed_list = [None] * len(chains) if seeds is None else seeds
    reqs = [
        SimpleNamespace(
            output_topk_p=[0.25] * len(chain),
            output_topk_index=chain,
            hidden_states_tensor=torch.full((4,), float(i)),
            output_dsa_topk_indices=seed,
        )
        for i, (chain, seed) in enumerate(zip(chains, seed_list, strict=True))
    ]
    num_reqs = len(chains)
    req_pool_indices = torch.arange(num_reqs, dtype=torch.int64)
    req_to_token = torch.arange(1, num_reqs * 4 + 1, dtype=torch.int32).reshape(
        num_reqs, 4
    )
    seq_lens = torch.full((num_reqs,), 3, dtype=torch.int32)
    return SimpleNamespace(
        reqs=reqs,
        device="cpu",
        req_to_token_pool=SimpleNamespace(req_to_token=req_to_token, row_width=4),
        req_pool_indices=req_pool_indices,
        req_pool_indices_cpu=req_pool_indices,
        seq_lens=seq_lens,
        seq_lens_cpu=seq_lens.clone(),
        # Default to a model without DSA seed metadata: no MTP index sharing.
        model_config=SimpleNamespace(
            vocab_size=VOCAB,
            hf_config=SimpleNamespace() if hf_config is None else hf_config,
        ),
    )


class TestPdEagleDraftProposal(CustomTestCase):
    @staticmethod
    def _make_future_map() -> FutureMap:
        return FutureMap(
            device="cpu",
            spec_algo=SpeculativeAlgorithm.EAGLE,
            req_to_token_pool=SimpleNamespace(
                req_to_token=torch.zeros((8, 4), dtype=torch.int32)
            ),
        )

    def build(self, spec, tokens=(3, 7)):
        future_map = self._make_future_map()
        with (
            patch.object(eagle_disaggregation, "get_spec", return_value=spec),
            get_context().override_server_args(disable_overlap_schedule=True),
        ):
            return build_eagle_disagg_draft_input(
                _batch(tokens), torch.tensor([1, 2]), future_map=future_map
            )

    def test_rejection_sampling_gets_one_hot_proposal_at_drafted_token(self):
        spec_info = self.build(_spec())
        expected = torch.zeros((2, VOCAB))
        expected[0, 3] = expected[1, 7] = 1.0
        self.assertEqual(spec_info.draft_probs.dtype, torch.float32)
        torch.testing.assert_close(spec_info.draft_probs, expected)
        torch.testing.assert_close(spec_info.topk_index, torch.tensor([[3], [7]]))

    def test_multi_layer_gets_one_hot_proposal_per_chain_step(self):
        # Multi-layer EAGLE verifies the received chain with no draft forward,
        # so it needs a (b, num_steps, vocab) proposal; None fails the verify.
        chains = ((3, 5, 9), (7, 0, 10))
        spec_info = self.build(_spec(multi_layer=True), tokens=chains)
        expected = torch.zeros((2, 3, VOCAB))
        for row, chain in enumerate(chains):
            for step, token in enumerate(chain):
                expected[row, step, token] = 1.0
        self.assertEqual(spec_info.draft_probs.dtype, torch.float32)
        torch.testing.assert_close(spec_info.draft_probs, expected)
        torch.testing.assert_close(spec_info.topk_index, torch.tensor(chains))

    def test_one_hot_proposal_keeps_verify_exact(self):
        # Chain verify of one token: accept X if coin * q(X) < p(X), otherwise
        # resample from (p - q)+. Enumerating X ~ q_draft and both outcomes, the
        # committed token's distribution must equal p for any drafting q.
        p = torch.tensor([0.5, 0.3, 0.2])
        q_draft = torch.tensor([0.1, 0.6, 0.3])
        committed = torch.zeros(3)
        for x in range(3):
            q = pd_first_draft_proposal(torch.tensor([[x]]), 3)[0, 0]
            accept = torch.clamp(p[x] / q[x], max=1.0)
            residual = torch.clamp(p - q, min=0.0)
            residual = residual / residual.sum()
            committed[x] += q_draft[x] * accept
            committed += q_draft[x] * (1 - accept) * residual
        torch.testing.assert_close(committed, p)

    def test_dsa_seedless_batch_cuda_graph_compatibility(self):
        dsa_hf_config = SimpleNamespace(
            architectures=["GlmMoeDsaForCausalLM"],
            index_share_for_mtp_iteration=True,
            index_topk=3,
        )
        neg_seeds = [
            torch.tensor([0, 1, -1], dtype=torch.int32),
            torch.tensor([-1, -1, -1], dtype=torch.int32),
        ]
        spec = _spec(rejection_sampling=False)
        cases = (
            (
                "decode_default_on",
                [None, None],
                "decode",
                False,
                True,
                False,
                None,
                True,
            ),
            (
                "dropped_neg_seed_default_on",
                neg_seeds,
                "decode",
                False,
                True,
                False,
                None,
                True,
            ),
            (
                "decode_opt_out",
                [None, None],
                "decode",
                False,
                True,
                False,
                False,
                False,
            ),
            (
                "role_switch_prefill",
                [None, None],
                "prefill",
                True,
                True,
                False,
                None,
                True,
            ),
            (
                "aggregated_scoped_off",
                [None, None],
                "null",
                False,
                True,
                False,
                None,
                False,
            ),
            (
                "non_cuda_scoped_off",
                [None, None],
                "decode",
                False,
                False,
                False,
                None,
                False,
            ),
            (
                "sail_scoped_off",
                [None, None],
                "decode",
                False,
                True,
                True,
                None,
                False,
            ),
        )
        with patch.object(eagle_disaggregation, "get_spec", return_value=spec):
            for (
                name,
                seeds,
                disagg_mode,
                role_switch,
                cuda,
                sail,
                flag,
                expect_compat,
            ) in cases:
                with (
                    self.subTest(case=name),
                    get_context().override_server_args(
                        disable_overlap_schedule=True,
                        disaggregation_mode=disagg_mode,
                        enable_pd_role_switch=role_switch,
                    ),
                    patch(
                        "sglang.srt.layers.attention.dsa.utils.is_cuda",
                        return_value=cuda,
                    ),
                    patch(
                        "sglang.srt.layers.attention.dsa.utils.is_sail",
                        return_value=sail,
                    ),
                    (
                        envs.SGLANG_ENABLE_EAGLE_DRAFT_NOSEED_CUDA_GRAPH.override(flag)
                        if flag is not None
                        else contextlib.nullcontext()
                    ),
                ):
                    batch = _batch((3, 7), seeds=seeds, hf_config=dsa_hf_config)
                    out = build_eagle_disagg_draft_input(
                        batch,
                        torch.tensor([1, 2]),
                        future_map=self._make_future_map(),
                    )
                    self.assertIsNone(out.dsa_topk_indices)
                    self.assertEqual(out.cuda_graph_compatible, expect_compat)


if __name__ == "__main__":
    unittest.main()
