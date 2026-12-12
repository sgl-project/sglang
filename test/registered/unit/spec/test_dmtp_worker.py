"""DMTP dual-anchor contracts, prediction slots and stable sampled proposals."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_context
from sglang.srt.speculative.dmtp_post_verify_graph import DMTPPostVerifyGraphs
from sglang.srt.speculative.dmtp_worker import (
    DMTPWorkerV2,
    _DMTPSelectorDraftSampler,
    _T1Proposer,
    _tail_lattice,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class _Selector:
    top_k = 2

    def build_lattice(self, **kwargs):
        return kwargs["unary_logits"]

    def sample_path(self, *, candidate_ids, scores, uniforms, **kwargs):
        assert uniforms.shape == candidate_ids.shape[:2]
        return candidate_ids[..., 0], scores.softmax(-1)


def _worker(draft_slots, verify_slots=9):
    worker = object.__new__(DMTPWorkerV2)
    config = dict(
        block_size=draft_slots,
        mtp_t1_input_slot=1,
        known_prefix_tokens=2,
        mtp_proposal_token_count=1,
        dflash_proposal_token_count=verify_slots - 2,
        total_proposal_token_count=verify_slots,
        scored_query_slots=list(range(1, verify_slots - 1)),
    )
    worker.block_size = verify_slots
    worker.draft_block_size = draft_slots
    worker.device = "cpu"
    worker.selector = _Selector()
    worker.draft_model = SimpleNamespace(
        block_size=draft_slots,
        config=SimpleNamespace(block_size=draft_slots, dflash_config=config),
        candidate_selector=worker.selector,
        lm_head=object(),
        compute_candidates=lambda hidden: (
            hidden[:, :2].long(),
            hidden[:, :2],
        ),
    )
    return worker


class TestDMTPWorker(CustomTestCase):
    def test_t1_temperatures_ties_and_reordered_rows(self):
        """A tied argmax must pick the first slot; RS must keep its full q."""
        logits = torch.tensor([[3.0, 3.0, 0.0], [1.0, -2.0, 2.0], [0.0, 0.0, 0.0]])
        ids = torch.tensor([[21, 22, 23], [31, 32, 33], [41, 42, 43]])
        rows = torch.tensor([4, 1, 3])
        hidden = torch.arange(12).view(3, 4).float()
        for temperature in (0.6, 0.8, 1.0e-5, 1.0e5):
            for flags in (
                (True, True, True),
                (False, False, False),
                (True, False, True),
            ):
                greedy = torch.tensor(flags)
                temperatures = torch.full((3,), temperature)
                uniforms = torch.tensor([0.0, 0.8, 1.0])
                state = SimpleNamespace(
                    tokens=torch.full((6,), -1, dtype=torch.int64),
                    candidate_ids=torch.full((6, 3), -1, dtype=torch.int64),
                    q=torch.full((6, 3), -1.0),
                    residual=torch.full((6, 4), -1.0),
                )
                proposer = _T1Proposer(
                    mixer=SimpleNamespace(mix=lambda x: (x, None)),
                    lm_head=None,
                    conditioner=lambda x: x * 2,
                    top_k=3,
                    state=state,
                    max_bs=3,
                    device="cpu",
                )
                with patch(
                    "sglang.srt.speculative.dmtp_worker.candidate_topk",
                    return_value=(ids, logits, None),
                ):
                    proposer.propose(hidden, rows, temperatures, greedy, uniforms)
                q = (logits / temperatures[:, None]).softmax(-1)
                q[greedy] = torch.nn.functional.one_hot(
                    logits[greedy].argmax(-1), 3
                ).float()
                choice = (q.cumsum(-1) < uniforms[:, None]).sum(-1).clamp_max(2)
                choice[greedy] = logits[greedy].argmax(-1)
                self.assertTrue(
                    torch.equal(
                        state.tokens[rows], ids.gather(1, choice[:, None])[:, 0]
                    )
                )
                self.assertTrue(torch.equal(state.q[rows], q))
                self.assertTrue(torch.equal(state.candidate_ids[rows], ids))
                self.assertTrue(torch.equal(state.residual[rows], hidden * 2))
                self.assertTrue(torch.all(state.tokens[[0, 2, 5]] == -1))

    def test_t1_greedy_and_sampled_q_and_conditioner(self):
        state = SimpleNamespace(
            tokens=torch.zeros(3, dtype=torch.int64),
            candidate_ids=torch.zeros(3, 2, dtype=torch.int64),
            q=torch.zeros(3, 2),
            residual=torch.zeros(3, 2),
        )
        proposer = _T1Proposer(
            mixer=SimpleNamespace(mix=lambda x: (x + 7, None)),
            lm_head=None,
            conditioner=lambda x: x * 2,
            top_k=2,
            state=state,
            max_bs=2,
            device="cpu",
        )
        logits = torch.tensor([[1.0, 3.0], [1.0, 3.0]])
        with patch(
            "sglang.srt.speculative.dmtp_worker.candidate_topk",
            return_value=(torch.tensor([[10, 20], [30, 40]]), logits, None),
        ):
            proposer.propose(
                torch.tensor([[1.0, 2.0], [3.0, 4.0]]),
                torch.tensor([2, 0]),
                torch.ones(2),
                torch.tensor([True, False]),
                torch.tensor([0.0, 0.1]),
            )
        self.assertEqual(state.tokens.tolist(), [30, 0, 20])
        torch.testing.assert_close(state.q[2], torch.tensor([0.0, 1.0]))
        torch.testing.assert_close(state.q[0], logits[1].softmax(-1))
        torch.testing.assert_close(
            state.residual, torch.tensor([[20.0, 22.0], [0.0, 0.0], [16.0, 18.0]])
        )

    def test_legacy_and_split_contract(self):
        for draft_slots in (8, 9):
            with (
                self.subTest(draft_slots=draft_slots),
                get_context().override_server_args(
                    speculative_dflash_block_size=draft_slots
                ),
            ):
                worker = _worker(draft_slots)
                self.assertEqual(worker._resolve_draft_block_size(), draft_slots)
                for key, bad in (
                    ("scored_query_slots", list(range(1, 7))),
                    ("total_proposal_token_count", 8),
                    ("mtp_t1_input_slot", 0),
                    ("mtp_drop_anchor", True),
                ):
                    original = dict(worker.draft_model.config.dflash_config)
                    worker.draft_model.config.dflash_config[key] = bad
                    with self.assertRaises(ValueError):
                        worker._resolve_draft_block_size()
                    worker.draft_model.config.dflash_config = original

        with get_context().override_server_args(speculative_dflash_block_size=9):
            with self.assertRaises(ValueError):
                _worker(8)._resolve_draft_block_size()
        with get_context().override_server_args():
            with self.assertRaises(ValueError):
                _worker(7)._resolve_draft_block_size()

    def test_seven_scored_queries_in_both_layouts(self):
        for draft_slots in (8, 9):
            worker = _worker(draft_slots)
            hidden = torch.arange(draft_slots * 2).float().view(1, draft_slots, 2)
            ids, _ = _tail_lattice(worker.draft_model, hidden, torch.tensor([91]), 7)
            torch.testing.assert_close(ids[0], hidden[0, 1:8].long())
            self.assertEqual(ids.shape, (1, 7, 2))

    def test_in_graph_sampler_uses_draft_width_and_emits_verify_width(self):
        for draft_slots in (8, 9):
            worker = _worker(draft_slots)
            sampler = _DMTPSelectorDraftSampler(
                draft_model=worker.draft_model,
                block_size=9,
                max_bs=4,
                device="cpu",
                sampling_enabled=True,
            )
            hidden = torch.arange(2 * draft_slots * 2).float().view(-1, 2)
            inputs = torch.zeros((2, draft_slots), dtype=torch.int64)
            inputs[:, 1] = torch.tensor([91, 92])
            sampler(hidden, inputs.flatten())
            out = sampler.out[:16].view(2, 8)
            torch.testing.assert_close(out[:, 0], inputs[:, 1])
            torch.testing.assert_close(
                out[:, 1:], hidden.view(2, draft_slots, 2)[:, 1:8, 0].long()
            )

    def test_consecutive_mask_and_conditioner_only_at_t1(self):
        worker = _worker(8)
        worker._mask_offsets = torch.arange(1, 7)
        worker._t1_state = SimpleNamespace(
            tokens=torch.tensor([90, 91, 92]),
            candidate_ids=torch.arange(6).view(3, 2),
            q=torch.ones((3, 2)) / 2,
            residual=torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]),
        )
        block = torch.full((2, 9), 248280, dtype=torch.int64)
        block[:, 0] = torch.tensor([50, 51])
        worker._fill_draft_block(
            SimpleNamespace(req_pool_indices=torch.tensor([2, 0])), block
        )
        self.assertEqual(
            block[:, :8].tolist(),
            [
                [50, 92, 248281, 248282, 248283, 248284, 248285, 248286],
                [51, 90, 248281, 248282, 248283, 248284, 248285, 248286],
            ],
        )
        embeds = torch.zeros((16, 2))
        actual = worker._condition_draft_embeds(embeds).view(2, 8, 2)
        expected = torch.zeros_like(actual)
        expected[:, 1] = worker._t1_state.residual[[2, 0]]
        torch.testing.assert_close(actual, expected)

    def test_eager_rs_candidate_buffers_keep_addresses(self):
        worker = _worker(8)
        worker._selector_sampling_enabled = True
        worker._selector_candidate_buf = torch.empty((4, 8, 2), dtype=torch.int64)
        worker._selector_q_buf = torch.empty((4, 8, 2))
        worker._t1 = torch.tensor([91, 92])
        worker._t1_candidate_ids = torch.tensor([[91, 100], [92, 101]])
        worker._t1_q = torch.tensor([[0.25, 0.75], [0.4, 0.6]])
        info = SimpleNamespace(
            is_all_greedy=False,
            temperatures=torch.full((2, 1), 0.6),
            top_ks=torch.full((2,), 16),
        )
        pointers = []
        for step in range(3):
            hidden = torch.arange(32).float().view(16, 2) + step
            tokens = worker._propose_selector_block(
                draft_logits_output=SimpleNamespace(hidden_states=hidden),
                bs=2,
                lm_head=None,
                anchor_token_ids=None,
                sampling_info=info,
            )
            ids, q = worker._selector_sample
            pointers.append((ids.data_ptr(), q.data_ptr()))
            self.assertEqual(tokens.shape, (2, 8))
            torch.testing.assert_close(ids[:, 0], worker._t1_candidate_ids)
            torch.testing.assert_close(ids[:, 1:], hidden.view(2, 8, 2)[:, 1:].long())
            torch.testing.assert_close(q[:, 0], worker._t1_q)
        self.assertEqual(len(set(pointers)), 1)

    def test_post_verify_uses_nine_slots_and_stable_rs_key_in_all_modes(self):
        for overlap in (0, 1, 2):
            with (
                self.subTest(overlap=overlap),
                get_context().override_server_args(),
                patch.dict(
                    "os.environ", {"SGLANG_OPT_DMTP_POST_VERIFY_OVERLAP": str(overlap)}
                ),
            ):
                worker = _worker(8)
                worker._mtp = SimpleNamespace(
                    cuda_graph_runner_for_draft_extend=SimpleNamespace(max_bs=4)
                )
                worker._t1_proposer = SimpleNamespace(max_bs=4)
                worker._selector_sample = (
                    torch.zeros(2, 8, 2, dtype=torch.int64),
                    torch.ones(2, 8, 2) / 2,
                )
                info = SimpleNamespace(
                    is_all_greedy=False,
                    need_top_k_sampling=True,
                    need_top_p_sampling=False,
                    need_min_p_sampling=False,
                    sampling_seed=None,
                    step_penalties=None,
                    has_custom_logit_processor=False,
                    logit_bias=None,
                    watermark=None,
                    temperatures=torch.full((2, 1), 0.6),
                    top_ks=torch.full((2,), 16),
                    top_ps=torch.ones(2),
                )
                batch = SimpleNamespace(
                    seq_lens=torch.tensor([2051, 2051]),
                    sampling_info=info,
                    forward_mode=ForwardMode.TARGET_VERIFY,
                    has_grammar=False,
                    multimodal_inputs=None,
                    mamba_track_indices=None,
                )
                logits = SimpleNamespace(
                    next_token_logits=torch.zeros(18, 32),
                    hidden_states=torch.zeros(18, 8),
                )
                draft_input = SimpleNamespace(max_top_k=16, uniform_top_k_value=16)
                tokens = torch.zeros((2, 9), dtype=torch.int64)
                graphs = DMTPPostVerifyGraphs(worker=worker)
                key = graphs._key(batch, logits, tokens, draft_input)
                worker._selector_sample[0].add_(1)
                self.assertEqual(key, graphs._key(batch, logits, tokens, draft_input))
                slot = graphs._make_slot(
                    batch,
                    logits,
                    tokens,
                    draft_input,
                    {
                        "seq_lens": batch.seq_lens,
                        "temperatures": info.temperatures,
                        "top_ks": info.top_ks,
                        "top_ps": info.top_ps,
                    },
                    None,
                )
                self.assertEqual(slot.accept_buffers[3].shape, (2, 9))


if __name__ == "__main__":
    unittest.main()
