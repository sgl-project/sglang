"""Multi-layer EAGLE's prefill draft extend at a chunked-prefill boundary.

Each draft step rotates the chunk's input ids once more, so step k's row p is
written from the token at p + k + 1. A chunk's last rows reach past its end. For
a non-final chunk those tokens are prompt tokens, and no later chunk writes the
rows again; they must be the prompt's, not the target's sample (step 0) or the
draft's own guesses (steps k > 0). EAGLE has done this for step 0 since PR
#26329."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.speculative import multi_layer_eagle_worker_v2 as worker_module
from sglang.srt.speculative.multi_layer_eagle_worker_v2 import (
    MultiLayerEagleDraftWorker,
)
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.test_utils import CustomTestCase

_VOCAB = 1000
_STEPS = 3
_SAMPLE = 777  # the target's sample after each request's extend
_GUESS = 900  # step k's guess is _GUESS + k


def _rotate(input_ids, extend_start_loc, extend_seq_lens, tail, select_index=None):
    """rotate_input_ids on the CPU: each request's ids move left by one, and
    its last one becomes its tail."""
    assert select_index is None
    tail = tail.reshape(-1)
    for i, (start, length) in enumerate(
        zip(extend_start_loc.tolist(), extend_seq_lens.tolist())
    ):
        input_ids[start : start + length - 1] = input_ids[
            start + 1 : start + length
        ].clone()
        input_ids[start + length - 1] = tail[i]
    return input_ids


class _StepRunner:
    """A draft step that records the ids each row is written from and guesses
    ``_GUESS + step`` for every request."""

    def __init__(self, step, seen):
        self.step, self.seen = step, seen
        self.req_to_token_pool = self.token_to_kv_pool = None
        self.canary_manager = None

    def forward(self, forward_batch):
        self.seen.append(forward_batch.input_ids.tolist())
        logits = torch.zeros(len(forward_batch.extend_seq_lens), _VOCAB)
        logits[:, _GUESS + self.step] = 1.0
        return SimpleNamespace(
            logits_output=SimpleNamespace(next_token_logits=logits, hidden_states=None)
        )


class TestMultiLayerEagleChunkBoundary(CustomTestCase):
    def _run(self, *, fixed):
        """Two requests: a whole 4-token prompt, and the first 6-token chunk of a
        prompt that goes on. Returns each step's input ids per request."""
        whole = SimpleNamespace(origin_input_ids=list(range(50, 54)))
        chunked = SimpleNamespace(origin_input_ids=list(range(10, 30)))
        batch = SimpleNamespace(
            reqs=[whole, chunked],
            chunked_req=chunked,
            chunked_req_next_prompt_token=16,
            prefix_lens=[0, 0],
            extend_lens=[4, 6],
            model_config=SimpleNamespace(token_id_vocab_size=_VOCAB),
            forward_mode=SimpleNamespace(is_idle=lambda: False),
            input_ids=torch.tensor([50, 51, 52, 53, 10, 11, 12, 13, 14, 15]),
            spec_info=None,
        )
        forward_batch = SimpleNamespace(
            input_ids=batch.input_ids.clone(),
            extend_start_loc=torch.tensor([0, 4]),
            extend_seq_lens=torch.tensor([4, 6]),
            forward_mode=batch.forward_mode,
        )
        seen = []
        worker = object.__new__(MultiLayerEagleDraftWorker)
        worker.model_config = SimpleNamespace(vocab_size=_VOCAB)
        worker.speculative_algorithm = SpeculativeAlgorithm.EAGLE
        worker.chain_mtp_hidden_states = False
        worker.speculative_num_steps = _STEPS
        worker.topk = 1
        worker.use_rejection_sampling = False
        worker.draft_extend_num_front_tokens = 0
        worker.draft_runner_list = [_StepRunner(k, seen) for k in range(_STEPS)]
        tail = (
            worker_module.chunked_prefill_tail_tokens
            if fixed
            else lambda _batch, tokens, ahead: tokens
        )
        with (
            patch.object(
                worker_module.ForwardBatch, "init_new", return_value=forward_batch
            ),
            patch.object(worker_module, "rotate_input_ids", _rotate),
            patch.object(worker_module, "replace", lambda forward_batch: forward_batch),
            patch.object(worker_module, "chunked_prefill_tail_tokens", tail),
            patch.object(
                MultiLayerEagleDraftWorker, "_apply_deferred_mamba_init_to_draft_pools"
            ),
        ):
            worker._draft_extend_for_prefill(
                batch,
                target_hidden_states=torch.zeros(10, 4),
                next_token_ids=torch.tensor([_SAMPLE, _SAMPLE]),
            )
        return [(ids[:4], ids[4:]) for ids in seen]

    def test_a_non_final_chunk_s_rows_read_the_prompt_past_its_end(self):
        steps = self._run(fixed=True)
        for k, (whole, chunked) in enumerate(steps):
            # Row p of step k is written from token p + k + 1 of the prompt.
            self.assertEqual(chunked, list(range(11 + k, 17 + k)), k)
            # A whole prompt's rows past its end read the sample, then guesses.
            self.assertEqual(whole[: 3 - k], list(range(51 + k, 54)), k)
            self.assertEqual(
                whole[3 - k :], [_SAMPLE] + [_GUESS + j for j in range(k)], k
            )

    def test_before_the_chunk_s_last_rows_read_the_sample_and_guesses(self):
        steps = self._run(fixed=False)
        for k, (_, chunked) in enumerate(steps):
            self.assertEqual(
                chunked[5 - k :], [_SAMPLE] + [_GUESS + j for j in range(k)], k
            )


if __name__ == "__main__":
    unittest.main()
