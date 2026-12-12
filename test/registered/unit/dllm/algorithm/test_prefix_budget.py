import math
import unittest
from types import SimpleNamespace

import torch

from sglang.srt.dllm.algorithm import get_algorithm
from sglang.srt.dllm.config import DllmConfig
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

MASK = 3


def decoder(block_size, *, mask_id=MASK, fdfo=False, **settings):
    return get_algorithm(
        DllmConfig(
            "PrefixBudget",
            settings,
            block_size,
            mask_id,
            max_running_requests=3,
            first_done_first_out_mode=fdfo,
        )
    )


class TestPrefixBudget(CustomTestCase):
    def step(self, algorithm, ids, logits, prompt_mask=None):
        batch = SimpleNamespace(
            input_ids=ids.view(-1),
            batch_size=ids.shape[0],
            dllm_prompt_mask=prompt_mask,
        )
        original = logits.clone()
        done = algorithm.step(
            batch, logits.view(-1, logits.shape[-1]), algorithm.init_step_state(batch)
        )
        self.assertTrue(torch.equal(logits, original))
        self.assertEqual(batch.input_ids.data_ptr(), ids.data_ptr())
        return done

    def test_prefix_stops_at_a_branch_even_with_certain_eos_to_its_right(self):
        confident = [0.97, 0.03, 0, 0]
        branch = [0.4, 0.35, 0.25, 0]
        eos = [0, 1, 0, 0]
        logits = torch.tensor(
            [[confident, confident, branch, eos], [branch, eos, eos, eos], [eos] * 4]
        ).log()
        ids = torch.full((3, 4), MASK)
        algorithm = decoder(4, budget=0.7)  # Default cost is negative log probability.
        self.assertEqual(self.step(algorithm, ids, logits), [False, False, False])
        self.assertEqual(
            ids.tolist(), [[0, 0, MASK, MASK], [0, MASK, MASK, MASK], [1] * 4]
        )
        self.assertEqual(self.step(algorithm, ids, logits), [False, False, True])

    def test_inclusive_budget_ignores_known_and_prompt_positions(self):
        half = [0.5, 0.5, 0, 0]
        certain = [0, 0, 1, 0]
        logits = torch.tensor(
            [[half, certain, half, half, half]], dtype=torch.float64
        ).log()
        prompt = torch.tensor([[True, False, False, False, False]])
        for mode in ("joint", "entropy"):
            with self.subTest(mode=mode):
                ids = torch.tensor([[MASK, MASK, 1, MASK, MASK]])
                algorithm = decoder(5, cost_mode=mode, budget=math.log(2))
                self.assertEqual(self.step(algorithm, ids, logits, prompt), [False])
                self.assertEqual(ids.tolist(), [[MASK, 2, 1, 0, MASK]])
                self.assertEqual(self.step(algorithm, ids, logits, prompt), [False])
                self.assertEqual(self.step(algorithm, ids, logits, prompt), [True])

    def test_entropy_uses_full_distribution(self):
        certain = [1, 0, 0, 0]
        logits = torch.tensor(
            [[certain, [0.8, 0.2, 0, 0]], [certain, [0.8, 0.1, 0, 0.1]]]
        ).log()
        ids = torch.full((2, 2), MASK)
        self.step(decoder(2, cost_mode="entropy", budget=0.57), ids, logits)
        self.assertEqual(ids.tolist(), [[0, 0], [0, MASK]])

    def test_mask_prediction_falls_back_and_preserves_probability_mass(self):
        # In row 1 the mask wins; token 2 has probability 0.20 (0.80 if renormalized).
        # In row 2 token 0 wins the second position with probability 0.65.
        logits = torch.tensor(
            [
                [[0.01, 0.04, 0.20, 0.75], [1, 0, 0, 0]],
                [[0, 1, 0, 0], [0.65, 0.05, 0, 0.30]],
            ]
        ).log()
        for mode in ("joint", "entropy"):
            with self.subTest(mode=mode):
                ids = torch.full((2, 2), MASK)
                self.step(decoder(2, cost_mode=mode, budget=0.30), ids, logits)
                self.assertEqual(ids.tolist(), [[2, MASK], [1, MASK]])

    def test_mask_id_and_lowest_index_tie_break(self):
        cases = (
            (2, [0, 4, 9, 1, 4], 1),  # Tied candidates on opposite sides of the mask.
            (2, [0, 4, 9, 1, 5], 4),
            (0, [9, 0, 4, 4, 1], 2),
            (4, [0, 4, 4, 1, 9], 1),
            (5, [0, 1, 2, 4, 4], 3),  # Sentinel is outside the output vocabulary.
            (-1, [0, 1, 2, 4, 4], 3),
        )
        for mask_id, scores, expected in cases:
            with self.subTest(mask_id=mask_id, scores=scores):
                ids = torch.tensor([[mask_id]])
                logits = torch.tensor([[scores]], dtype=torch.float32)
                self.step(decoder(1, mask_id=mask_id, budget=0), ids, logits)
                self.assertEqual(ids.item(), expected)

    def test_zero_budget_flushes_final_tokens_in_sync_and_fdfo(self):
        # The leading mask is a literal prompt token. Only the two generated slots advance.
        logits = torch.tensor(
            [[0, 0, 3, 0], [3, 1, 0, 0], [1, 3, 0, 0]], dtype=torch.float32
        )
        forward_inputs = []

        def forward(batch, pp_proxy_tensors):
            forward_inputs.append(batch.input_ids.tolist())
            return SimpleNamespace(
                logits_output=SimpleNamespace(full_logits=logits), can_run_graph=False
            )

        runner = SimpleNamespace(forward=forward)
        for fdfo in (False, True):
            with self.subTest(fdfo=fdfo):
                forward_inputs.clear()
                batch = SimpleNamespace(
                    input_ids=torch.full((3,), MASK),
                    batch_size=1,
                    dllm_prompt_mask=torch.tensor([[True, False, False]]),
                )
                algorithm = decoder(3, fdfo=fdfo, budget=0)
                if fdfo:
                    states = None
                    for expected_length in (0, 0, 3):
                        _, tokens, lengths, states, _ = algorithm.run(
                            runner, batch, states
                        )
                        self.assertEqual(lengths, [expected_length])
                    self.assertEqual(tokens, [[MASK, 0, 1]])
                else:
                    _, tokens, _, _, _ = algorithm.run(runner, batch)
                    self.assertEqual(tokens[0].tolist(), [0, 1])
                self.assertEqual(
                    forward_inputs, [[MASK, MASK, MASK], [MASK, 0, MASK], [MASK, 0, 1]]
                )

    def test_invalid_settings(self):
        cases = (
            {},
            {"budget": -1},
            {"budget": math.nan},
            {"budget": math.inf},
            {"budget": True},
            {"budget": 1, "cost_mode": "other"},
        )
        for settings in cases:
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                decoder(2, **settings)


if __name__ == "__main__":
    unittest.main()
