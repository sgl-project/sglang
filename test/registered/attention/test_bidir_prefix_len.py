import json
import unittest

import requests

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.server_fixtures.default_fixture import DefaultServerBase
from sglang.test.test_utils import DEFAULT_SMALL_MODEL_NAME_FOR_TEST

register_cuda_ci(est_time=80, stage="base-b", runner_config="1-gpu-small")

STATE_TEXT = (
    "<|start_header_id|>system<|end_header_id|>\n\n"
    "Apply the question to the state. Respond with only the uppercase letter "
    "of one option.<|eot_id|>"
    "<|start_header_id|>user<|end_header_id|>\n\n"
    "<state>\n"
    + json.dumps(
        {
            "ticket": "I was charged twice for a single order. "
            "Please refund the duplicate charge."
        },
        indent=2,
    )
    + "\n</state>\n\n"
)
QUESTION_TEXT = (
    "Question: Which support team should handle this ticket?\n\n"
    "Options:\n"
    "A. billing: payment issues and refunds\n"
    "B. technical: software faults\n\n"
    "Answer with one letter: A, B.<|eot_id|>"
    "<|start_header_id|>assistant<|end_header_id|>\n\n"
)


def _max_abs_diff(a: list[float], b: list[float]) -> float:
    assert len(a) == len(b)
    return max(abs(x - y) for x, y in zip(a, b))


class TestBidirPrefixLen(DefaultServerBase):
    model = DEFAULT_SMALL_MODEL_NAME_FOR_TEST
    other_args = ["--attention-backend", "triton"]

    def _tokenize(self, text: str, *, add_special_tokens: bool) -> list[int]:
        response = requests.post(
            self.base_url + "/tokenize",
            json={"prompt": text, "add_special_tokens": add_special_tokens},
        )
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()["tokens"]

    def _question_logprobs(
        self, *, state_ids: list[int], question_ids: list[int], bidir_prefix_len: int
    ) -> tuple[int, list[float]]:
        response = requests.post(
            self.base_url + "/generate",
            json={
                "input_ids": state_ids + question_ids,
                "bidir_prefix_len": bidir_prefix_len,
                "sampling_params": {"max_new_tokens": 0},
                "return_logprob": True,
                # Logprobs from the state end on leave the state block cacheable.
                "logprob_start_len": len(state_ids),
            },
            timeout=120,
        )
        self.assertEqual(response.status_code, 200, response.text)
        meta_info = response.json()["meta_info"]
        logprobs = [
            logprob
            for logprob, _, _ in meta_info["input_token_logprobs"]
            if logprob is not None
        ]
        return meta_info["cached_tokens"], logprobs

    def test_cached_state_block_matches_cold_and_differs_from_causal(self):
        state_ids = self._tokenize(STATE_TEXT, add_special_tokens=True)
        question_ids = self._tokenize(QUESTION_TEXT, add_special_tokens=False)
        # Drop the warm-up request's prefix, so every hit below comes from this test.
        response = requests.post(self.base_url + "/flush_cache")
        self.assertEqual(response.status_code, 200, response.text)

        cold_cached, cold = self._question_logprobs(
            state_ids=state_ids,
            question_ids=question_ids,
            bidir_prefix_len=len(state_ids),
        )
        warm_cached, warm = self._question_logprobs(
            state_ids=state_ids,
            question_ids=question_ids,
            bidir_prefix_len=len(state_ids),
        )
        causal_cached, causal = self._question_logprobs(
            state_ids=state_ids, question_ids=question_ids, bidir_prefix_len=-1
        )

        self.assertEqual(cold_cached, 0)
        self.assertEqual(warm_cached, len(state_ids))
        # The same token ids under another boundary must not reuse the state block.
        self.assertEqual(causal_cached, 0)
        # Measured on GB300: 0.125 between cold and cached, 9.7 between
        # block-bidirectional and causal.
        self.assertLess(_max_abs_diff(cold, warm), 0.5)
        self.assertGreater(_max_abs_diff(cold, causal), 2.0)
        self.assertGreater(_max_abs_diff(warm, causal), 2.0)

    def _state_prefill(self, state_ids: list[int]) -> dict:
        response = requests.post(
            self.base_url + "/generate",
            json={
                "input_ids": state_ids,
                "bidir_prefix_len": len(state_ids),
                "sampling_params": {"max_new_tokens": 0},
            },
            timeout=120,
        )
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()["meta_info"]

    def test_repeated_state_prefill_is_served_from_the_cache(self):
        state_ids = self._tokenize(STATE_TEXT, add_special_tokens=True)
        question_ids = self._tokenize(QUESTION_TEXT, add_special_tokens=False)
        response = requests.post(self.base_url + "/flush_cache")
        self.assertEqual(response.status_code, 200, response.text)
        _, reference = self._question_logprobs(
            state_ids=state_ids,
            question_ids=question_ids,
            bidir_prefix_len=len(state_ids),
        )
        response = requests.post(self.base_url + "/flush_cache")
        self.assertEqual(response.status_code, 200, response.text)

        cold = self._state_prefill(state_ids)
        repeat = self._state_prefill(state_ids)
        question_cached, question = self._question_logprobs(
            state_ids=state_ids,
            question_ids=question_ids,
            bidir_prefix_len=len(state_ids),
        )

        self.assertEqual(cold["cached_tokens"], 0)
        # The repeat matches the whole state block and computes nothing.
        self.assertEqual(repeat["cached_tokens"], len(state_ids))
        self.assertEqual(repeat["prompt_tokens"], len(state_ids))
        self.assertEqual(repeat["completion_tokens"], 0)
        self.assertEqual(repeat["finish_reason"]["type"], "length")
        # The state the prefill cached serves the question as a question-built one does.
        self.assertEqual(question_cached, len(state_ids))
        self.assertLess(_max_abs_diff(reference, question), 0.5)


if __name__ == "__main__":
    unittest.main(verbosity=3)
