# SPDX-License-Identifier: Apache-2.0
"""Clover penalty history, row alignment and request validation contracts."""

import gc
import itertools
import unittest
import weakref
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch

from sglang.srt.managers.req import Req
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.sampling.penalties import PenaltyRows, PenaltyStatePool
from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.speculative.clover_config import validate_clover_request
from sglang.srt.speculative.clover_info import CloverDraftInput
from sglang.srt.speculative.clover_penalty import (
    CloverPenaltyState,
)
from sglang.srt.speculative.clover_penalty import (
    apply_clover_penalties as _apply_clover_penalties,
)
from sglang.srt.speculative.clover_worker import CloverWorker
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def make_worker():
    target = Mock(device="cpu")
    target.model_runner.model_config.hf_config.mask_token_id = 0
    spec = SimpleNamespace(
        speculative_num_draft_tokens=2,
        speculative_clover_accept_rule="exact",
        speculative_clover_accept_ratio=1.0,
        speculative_clover_accept_delta=0.6,
    )
    with patch("sglang.srt.speculative.clover_worker.get_spec", return_value=spec):
        return CloverWorker(None, 0, None, target)


def make_step_penalties(reqs, device="cpu", vocab_size=8, pool=None, *, reset=True):
    pool = pool or PenaltyStatePool(vocab_size=vocab_size, device=device)
    pool.alloc(reqs)
    if reset:
        pool.reset_history(reqs)
    indices_host = np.array(
        [-1 if r.penalty_index is None else r.penalty_index for r in reqs],
        dtype=np.int64,
    )
    indices = torch.from_numpy(indices_host).to(device)
    return pool, PenaltyRows.build(pool, indices, indices_host)


def apply_clover_penalties(logits, reqs, visible_tokens, *, state=None, **kwargs):
    state = state or CloverPenaltyState()
    _, step_penalties = make_step_penalties(reqs, logits.device, logits.shape[-1])
    penalties = step_penalties.logit_penalties() if step_penalties is not None else None
    _apply_clover_penalties(
        logits, reqs, visible_tokens, state=state, penalties=penalties, **kwargs
    )


_REQ_IDS = itertools.count(1)


def request(history=(), *, rid=None, **params):
    return SimpleNamespace(
        rid=rid or f"req-{next(_REQ_IDS)}",
        sampling_params=SamplingParams(**params),
        output_ids=list(history),
        origin_input_ids=[5, 5, 5],
        eos_token_ids={7},
        tokenizer=None,
        vocab_size=None,
        penalty_index=None,
        return_logprob=False,
        return_sampling_mask=False,
        custom_logit_processor=None,
        input_embeds=None,
        positional_embed_overrides=None,
        return_hidden_states=False,
    )


class TestCloverPenalties(CustomTestCase):
    def test_default_bias_resolution_partial_override_and_explicit_disable(self):
        class Tokenizer:
            unk_token_id = None
            eos_token_id = None
            additional_stop_token_ids = None

            def encode(self, text, add_special_tokens=False):
                return [6]

            def __len__(self):
                return 8

        req = request([1] * 4096, custom_params={"unrelated": True})
        req.tokenizer = Tokenizer()
        self.assertIsNone(validate_clover_request(req))
        custom = req.sampling_params.custom_params
        self.assertEqual(custom["dllm_length_penalty"], 10)
        self.assertEqual(custom["dllm_think_end_bias"], 10)
        self.assertEqual(custom["dllm_think_end_start"], 4096)
        self.assertEqual(custom["dllm_think_end_token_id"], 6)
        self.assertTrue(custom["unrelated"])
        logits = torch.zeros(1, 4, 8)
        apply_clover_penalties(logits, [req], torch.tensor([[1, 2, 3, 4]]))
        self.assertEqual(logits[0, 0, 6].item(), 10 / 4096)
        self.assertEqual(logits[0, :, 7].count_nonzero().item(), 0)
        disabled = request(
            [1], custom_params={"dllm_length_penalty": 0, "dllm_think_end_bias": 0}
        )
        self.assertIsNone(validate_clover_request(disabled))
        scores = torch.randn(1, 4, 8)
        before = scores.clone()
        apply_clover_penalties(scores, [disabled], torch.ones(1, 4))
        torch.testing.assert_close(scores, before)

    def test_tokenizerless_think_end_resolution_and_vocab_bound(self):
        """Without a tokenizer, the checkpoint id resolves and out-of-vocab ids are rejected."""
        generation_config = SimpleNamespace(
            to_dict=lambda: {"dllm_think_end_token_id": 6}
        )
        req = request([1])
        req.vocab_size = 8
        self.assertIsNone(
            validate_clover_request(req, generation_config=generation_config)
        )
        self.assertEqual(
            req.sampling_params.custom_params["dllm_think_end_token_id"], 6
        )
        out_of_vocab = request([1], custom_params={"dllm_think_end_token_id": 8})
        out_of_vocab.vocab_size = 8
        self.assertIn("valid vocabulary ID", validate_clover_request(out_of_vocab))

    def test_step_penalties_commit_mask_reset_and_release(self):
        a = request([1], presence_penalty=0.5, repetition_penalty=1.25)
        b = request([2, 2], frequency_penalty=0.25)
        pool, step = make_step_penalties([a, b])
        accepted = torch.tensor([[3, 4, 5], [2, 6, 7]], dtype=torch.int64)
        mask = torch.tensor([[True, False, False], [True, True, False]])
        step.commit(accepted, accept_mask=mask)
        _, next_step = make_step_penalties([a, b], pool=pool, reset=False)
        additive, scaling = next_step.logit_penalties()
        expected_a_add = torch.tensor([0.0, -0.5, 0.0, -0.5, 0.0, 0.0, 0.0, 0.0])
        expected_b_add = torch.tensor([0.0, 0.0, -0.75, 0.0, 0.0, 0.0, -0.25, 0.0])
        expected_a_scale = torch.tensor([1.0, 1.25, 1.0, 1.25, 1.0, 1.0, 1.0, 1.0])
        torch.testing.assert_close(additive[0], expected_a_add, atol=0, rtol=0)
        torch.testing.assert_close(additive[1], expected_b_add, atol=0, rtol=0)
        torch.testing.assert_close(scaling[0], expected_a_scale, atol=0, rtol=0)
        torch.testing.assert_close(scaling[1], torch.ones(8), atol=0, rtol=0)
        b.output_ids = [5, 5]
        _, reset_step = make_step_penalties([b], pool=pool)
        reset_add, reset_scale = reset_step.logit_penalties()
        self.assertIsNone(reset_scale)
        self.assertEqual(reset_add[0, 5].item(), -0.5)
        self.assertEqual(reset_add[0, 2].item(), 0.0)
        pool.free(a)
        pool.free(b)
        self.assertIsNone(pool.live_tables())

    def test_explicit_history_tracks_committed_close_across_rounds(self):
        for presence in (0.0, 0.9):
            with self.subTest(presence=presence):
                req = request(
                    [1],
                    presence_penalty=presence,
                    custom_params={
                        "dllm_think_end_bias": 4.0,
                        "dllm_think_end_start": 0,
                        "dllm_think_end_window": 1,
                        "dllm_think_end_token_id": 6,
                    },
                )
                pool = PenaltyStatePool(vocab_size=8, device="cpu")
                visible = torch.tensor([[1, 2]])
                state = CloverPenaltyState()

                def apply(buffers):
                    logits = torch.zeros(1, 2, 8)
                    _apply_clover_penalties(
                        logits, [req], visible, state=state, penalties=buffers
                    )
                    return logits

                def prepare():
                    _, step = make_step_penalties([req], pool=pool)
                    return step.logit_penalties() if step is not None else None

                first = prepare()
                initial = apply(first)
                self.assertEqual(initial[0, 0, 6].item(), 4.0)
                torch.testing.assert_close(apply(first), initial, atol=0, rtol=0)
                req.output_ids.extend([2, 6])
                closed = apply(prepare())
                self.assertAlmostEqual(closed[0, 0, 6].item(), -presence)
                req.output_ids = [1]
                reset = apply(prepare())
                torch.testing.assert_close(reset, initial, atol=0, rtol=0)

    def test_min_new_tokens_rejected(self):
        error = validate_clover_request(request(min_new_tokens=1))
        self.assertIn("min_new_tokens", error)
        self.assertIsNone(
            validate_clover_request(
                request(min_new_tokens=0, custom_params={"dllm_think_end_bias": 0})
            )
        )

    def test_committed_counts_only_and_additive_before_scaling(self):
        req = request(
            [1, 1, 2], frequency_penalty=0.5, presence_penalty=1, repetition_penalty=2
        )
        logits = torch.tensor([[[4.0, 4.0, -2.0, 4.0, 4.0, 4.0, 4.0, 4.0]]]).repeat(
            1, 4, 1
        )
        apply_clover_penalties(logits, [req], torch.tensor([[2, 3, 3, 0]]))
        expected = torch.tensor([4.0, 1.0, -7.0, 4.0, 4.0, 4.0, 4.0, 4.0])
        torch.testing.assert_close(logits[0], expected.expand(4, -1))
        self.assertEqual(req.output_ids, [1, 1, 2])

    def test_length_ramp_alignment_stop_union(self):
        req = request(
            [1, 2, 3],
            stop_token_ids=[6],
            custom_params={
                "dllm_length_penalty": 8.0,
                "dllm_length_penalty_start": 3,
                "dllm_length_penalty_window": 4,
            },
        )
        preview = torch.zeros(1, 4, 8)
        verify = torch.zeros_like(preview)
        visible = torch.tensor([[3, 0, 0, 0]])
        apply_clover_penalties(preview, [req], visible, preview=True)
        apply_clover_penalties(verify, [req], visible)
        torch.testing.assert_close(preview[:, 1:], verify[:, :-1])
        torch.testing.assert_close(verify[0, :, 7], torch.tensor([2.0, 4.0, 6.0, 8.0]))
        torch.testing.assert_close(verify[0, :, 6], verify[0, :, 7])
        self.assertFalse(torch.isnan(verify).any())
        free = request(
            [1, 2, 3],
            ignore_eos=True,
            stop_token_ids=[6],
            custom_params=req.sampling_params.custom_params,
        )
        unbiased = torch.zeros_like(verify)
        apply_clover_penalties(unbiased, [free], visible)
        self.assertFalse(unbiased[0, :, 6:].any())

    def test_think_bias_first_position_and_committed_close(self):
        req = request(
            [1, 2],
            custom_params={
                "dllm_think_end_bias": 4.0,
                "dllm_think_end_start": 2,
                "dllm_think_end_window": 4,
                "dllm_think_end_token_id": 6,
            },
        )
        for preview, visible, expected in (
            (True, [2, 0, 0, 0], [0.0, 1.0, 0.0, 0.0]),
            (True, [2, 6, 0, 0], [0.0, 0.0, 0.0, 0.0]),
            (False, [2, 6, 3, 4], [1.0, 0.0, 0.0, 0.0]),
        ):
            logits = torch.zeros(1, 4, 8)
            apply_clover_penalties(
                logits, [req], torch.tensor([visible]), preview=preview
            )
            torch.testing.assert_close(logits[0, :, 6], torch.tensor(expected))
        req.output_ids.append(6)
        logits = torch.zeros(1, 4, 8)
        apply_clover_penalties(logits, [req], torch.tensor([[6, 1, 2, 3]]))
        self.assertEqual(logits.count_nonzero().item(), 0)

    def test_invalid_custom_controls_rejected(self):
        for key in ("dllm_length_penalty", "dllm_think_end_bias"):
            for value in (float("nan"), float("inf"), -1, 10001, 1e39, 10**309):
                with self.subTest(key=key, value=value):
                    error = validate_clover_request(
                        request(
                            custom_params={
                                "dllm_length_penalty": 0,
                                "dllm_think_end_bias": 0,
                                "dllm_think_end_token_id": 7,
                                key: value,
                            }
                        )
                    )
                    self.assertIsNotNone(error)
                    self.assertIn(key, error)
                    self.assertIn("[0, 10000]", error)
        for key, value in (
            ("dllm_length_penalty_start", 1.5),
            ("dllm_length_penalty_window", 0),
            ("dllm_think_end_token_id", -1),
            ("dllm_think_end_bias", 1),  # No tokenizer or explicit token.
        ):
            with self.subTest(key=key, value=value):
                self.assertIsNotNone(
                    validate_clover_request(
                        request(custom_params={"dllm_think_end_bias": 0, key: value})
                    )
                )
        shared_stop = request(
            [1],
            custom_params={
                "dllm_length_penalty": 10000,
                "dllm_think_end_bias": 10000,
                "dllm_length_penalty_start": 0,
                "dllm_length_penalty_window": 1,
                "dllm_think_end_start": 0,
                "dllm_think_end_window": 1,
                "dllm_think_end_token_id": 7,
            },
        )
        self.assertIsNone(validate_clover_request(shared_stop))
        logits = torch.zeros(1, 2, 8, dtype=torch.float32)
        apply_clover_penalties(logits, [shared_stop], torch.tensor([[1, 2]]))
        self.assertEqual(logits[0, 0, 7].item(), 20000.0)
        probs = torch.softmax(logits[0, 0], dim=-1)
        self.assertTrue(torch.isfinite(probs).all())
        self.assertEqual(int(probs.argmax().item()), 7)

    def test_worker_decode_reads_sampling_batch_info_penalties(self):
        req = request(
            [1],
            presence_penalty=0.5,
            custom_params={"dllm_length_penalty": 0, "dllm_think_end_bias": 0},
        )
        pool, rows = make_step_penalties([req], device="cpu", vocab_size=8)
        sampling_info = SamplingBatchInfo(vocab_size=8, device="cpu", penalties=rows)
        worker = make_worker()
        worker.target_worker.get_memory_pool.return_value = (
            SimpleNamespace(req_to_token=torch.zeros(2, 8)),
            None,
            pool,
        )
        worker.alloc_memory_pool()
        worker.model_runner.sampler.return_value = torch.tensor([5], dtype=torch.int64)
        verify_logits = torch.zeros(2, 8)
        verify_logits[0, 3] = 5.0
        verify_logits[1, 5] = 5.0
        worker.target_worker.forward_batch_generation.return_value = SimpleNamespace(
            can_run_cuda_graph=False,
            logits_output=SimpleNamespace(next_token_logits=verify_logits),
        )
        seen_penalties = []

        def fake_draft(fb, reqs, *, penalty_state, penalties):
            seen_penalties.append(penalties)
            return torch.tensor([[2, 3]], dtype=torch.int64)

        worker._draft = fake_draft
        batch = SimpleNamespace(
            forward_mode=ForwardMode.DECODE,
            is_extend_in_batch=False,
            batch_size=lambda: 1,
            spec_info=CloverDraftInput.from_tokens(
                torch.tensor([2], dtype=torch.int64),
                torch.tensor([1], dtype=torch.int64),
            ),
            sampling_info=sampling_info,
            seq_lens=torch.tensor([1], dtype=torch.int64),
            seq_lens_cpu=torch.tensor([1], dtype=torch.int64),
            seq_lens_sum=1,
            req_pool_indices=torch.tensor([0], dtype=torch.int64),
            spec_algorithm=None,
            reqs=[req],
        )
        with (
            patch(
                "sglang.srt.speculative.clover_worker.get_parallel",
                return_value=SimpleNamespace(tp_size=1),
            ),
            patch(
                "sglang.srt.speculative.clover_worker.assign_extend_cache_locs_func",
                return_value=torch.tensor([1, 2], dtype=torch.int64),
            ),
            patch(
                "sglang.srt.speculative.clover_worker.CloverVerifyInput.prepare_for_verify",
                return_value=(
                    SimpleNamespace(rids_int=None, bootstrap_room_ids_int=None),
                    False,
                ),
            ),
            patch(
                "sglang.srt.speculative.clover_worker.commit_mamba_states_after_verify"
            ),
        ):
            result = worker.forward_batch_generation(batch)
        self.assertIsNotNone(seen_penalties[0][0])
        self.assertEqual(result.accept_lens.tolist(), [2])
        _, next_rows = make_step_penalties([req], pool=pool, reset=False)
        additive, _ = next_rows.logit_penalties()
        self.assertEqual(additive[0, 3].item(), -0.5)
        self.assertEqual(additive[0, 5].item(), -0.5)

    def test_worker_finish_and_flush_release_penalty_history(self):
        custom = {
            "dllm_think_end_bias": 4.0,
            "dllm_think_end_start": 0,
            "dllm_think_end_window": 1,
            "dllm_think_end_token_id": 6,
        }
        finished_req = Req(
            rid="clover-finished",
            origin_input_text="hi",
            origin_input_ids=[1, 2],
            sampling_params=SamplingParams(custom_params=dict(custom)),
            eos_token_ids={7},
            vocab_size=8,
        )
        finished_req.output_ids = [1]
        active_req = Req(
            rid="clover-active",
            origin_input_text="hi",
            origin_input_ids=[1, 2],
            sampling_params=SamplingParams(custom_params=dict(custom)),
            eos_token_ids={7},
            vocab_size=8,
        )
        active_req.output_ids = [1, 6]
        finished_ref = weakref.ref(finished_req)
        active_ref = weakref.ref(active_req)
        worker = make_worker()
        logits = torch.zeros(2, 2, 8)
        visible = torch.tensor([[1, 2], [1, 2]])
        _apply_clover_penalties(
            logits,
            [finished_req, active_req],
            visible,
            state=worker._penalty_state,
        )
        self.assertEqual(logits[0, 0, 6].item(), 4.0)
        self.assertEqual(logits[1, 0, 6].item(), 0.0)
        self.assertIn("clover-finished", worker._penalty_state._histories)
        self.assertIn("clover-active", worker._penalty_state._histories)

        worker.note_request_finished(rid=finished_req.rid, natural_stop=True)
        del finished_req
        gc.collect()
        self.assertIsNone(finished_ref())
        self.assertNotIn("clover-finished", worker._penalty_state._histories)
        self.assertIn("clover-active", worker._penalty_state._histories)

        active_logits = torch.zeros(1, 2, 8)
        _apply_clover_penalties(
            active_logits,
            [active_req],
            torch.tensor([[1, 2]]),
            state=worker._penalty_state,
        )
        self.assertEqual(active_logits[0, 0, 6].item(), 0.0)

        worker.clear_cache_pool()
        del active_req
        gc.collect()
        self.assertIsNone(active_ref())
        self.assertEqual(worker._penalty_state._histories, {})


if __name__ == "__main__":
    unittest.main()
