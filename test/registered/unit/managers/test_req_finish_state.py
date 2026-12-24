"""Req owns its finish state: code outside the commit's finish checks changes
it only through the Req finish methods."""

import unittest
from array import array
from pathlib import Path
from unittest.mock import patch

from sglang.srt.managers import schedule_batch
from sglang.srt.managers.req import Req
from sglang.srt.managers.req_types import (
    FINISH_ABORT,
    FINISH_LENGTH,
    FINISH_MATCHED_STR,
    FINISH_MATCHED_TOKEN,
    FINISHED_MATCHED_REGEX,
)
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.test import field_writes
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=18, suite="base-a-test-cpu")

_SRT_DIR = Path(schedule_batch.__file__).resolve().parents[1]

_FINISH_FIELDS = {"to_finish", "finished_reason", "discard_output_reason"}
_OWNER_SCOPES = {
    "Req.__init__",
    "Req.request_finish",
    "Req.request_discard",
    "Req.clear_requested_finish",
    "Req.finish_outside_step",
    # The step commit's finish checks.
    "Req.update_finish_state",
    "Req._check_token_based_finish",
    "Req._check_str_based_finish",
    "Req._check_vocab_boundary_finish",
    "Req._cap_finished_len_at_max_new_tokens",
}


class TestReqFinishStateWriters(CustomTestCase):
    def test_only_finish_methods_write_finish_state(self):
        found = field_writes.scan_tree(
            _SRT_DIR, _FINISH_FIELDS, owner_scopes=_OWNER_SCOPES
        )
        self.assertFalse(
            found,
            "Write the finish state through a Req finish method:\n  "
            + "\n  ".join(found),
        )


def _finish_state(req):
    return {name: getattr(req, name) for name in sorted(_FINISH_FIELDS)}


class TestReqFinishMethods(CustomTestCase):
    def test_each_method_changes_only_its_field(self):
        pending = FINISH_ABORT("pending")
        reason = FINISH_LENGTH(length=3)
        cases = [
            ("request_finish", (reason,), dict(to_finish=reason)),
            ("request_discard", (reason,), dict(discard_output_reason=reason)),
            ("clear_requested_finish", (), dict(to_finish=None)),
            ("finish_outside_step", (reason,), dict(finished_reason=reason)),
        ]
        for method, args, changed in cases:
            with self.subTest(method=method):
                req = Req("r", "", [1, 2], SamplingParams())
                req.to_finish = pending
                expected = {**_finish_state(req), **changed}
                getattr(req, method)(*args)
                self.assertEqual(_finish_state(req), expected)

    def test_requested_finish_applies_at_the_commit(self):
        req = Req("r", "", [1, 2], SamplingParams())
        reason = FINISH_ABORT("aborted")
        req.request_finish(reason)
        self.assertFalse(req.finished())
        req.update_finish_state(0)
        self.assertIs(req.finished_reason, reason)
        self.assertIsNone(req.to_finish)

    def test_abort_resets_start_lens_for_the_one_token_prompt(self):
        req = Req(
            rid="r",
            origin_input_text="",
            origin_input_ids=[1, 2, 3],
            sampling_params=SamplingParams(),
            return_logprob=True,
            return_routed_experts=True,
            routed_experts_start_len=-1,
        )
        req.logprob_start_len = 2
        with patch("sglang.srt.managers.req.get_parallel") as parallel:
            parallel().tp_rank = 0
            req.set_finish_with_abort("rejected at intake")
        self.assertEqual(list(req.origin_input_ids), [0])
        self.assertEqual(req.logprob_start_len, -1)
        self.assertEqual(req.routed_experts_start_len, 0)

    def test_abort_drops_the_positions_and_layout_of_the_prompt_it_replaced(self):
        # The one-token forward would index its hidden states with the positions,
        # and a packed decision read's layout no longer sums to the prompt.
        req = Req(
            rid="r",
            origin_input_text="",
            origin_input_ids=[1, 2, 3],
            sampling_params=SamplingParams(),
            return_logprob=True,
            token_indices_to_pool=[1, 2],
            multi_item_delimiter_indices=[2],
            decision_layout=[1, 1, 1],
        )
        with patch("sglang.srt.managers.req.get_parallel") as parallel:
            parallel().tp_rank = 0
            req.set_finish_with_abort("rejected at intake")
        self.assertEqual(list(req.origin_input_ids), [0])
        self.assertIsNone(req.token_indices_to_pool)
        self.assertIsNone(req.multi_item_delimiter_indices)
        self.assertIsNone(req.decision_layout)


class _DummyTokenizer:
    def __init__(self, eos_token_id=2):
        self.eos_token_id = eos_token_id
        self.additional_stop_token_ids = None
        self._mapping = {1: "STOP", 2: "EOS", 10: "a", 11: "b", 12: "99"}

    def encode(self, s, add_special_tokens=False):
        return list(range(len(s)))

    def decode(self, ids):
        return "".join(self._mapping.get(int(i), "x") for i in ids)


def _make_finish_req(
    output_ids,
    *,
    max_new_tokens=8,
    stop=None,
    stop_regex=None,
    stop_token_ids=None,
    ignore_eos=False,
    grammar=None,
    as_list=False,
):
    tok = _DummyTokenizer()
    sp = SamplingParams(
        max_new_tokens=max_new_tokens,
        stop=stop,
        stop_regex=stop_regex,
        stop_token_ids=stop_token_ids,
        ignore_eos=ignore_eos,
    )
    sp.normalize(tokenizer=tok)
    req = Req(
        rid="r",
        origin_input_text="",
        origin_input_ids=array("q", [0]),
        sampling_params=sp,
        eos_token_ids={2},
        vocab_size=100,
    )
    req.tokenizer = tok
    req.grammar = grammar
    req.output_ids = list(output_ids) if as_list else array("q", output_ids)
    return req


class TestSingleTokenFinishFastpath(CustomTestCase):
    def test_ordinary_eos_stop_token_ids_and_cache_invalidation(self):
        req = _make_finish_req([10], max_new_tokens=4)
        req.update_finish_state(1)
        self.assertFalse(req.finished())
        cached = req._cached_stop_token_ids
        self.assertIsNotNone(cached)

        req.output_ids.append(2)
        req.update_finish_state(1)
        self.assertIs(req._cached_stop_token_ids, cached)
        self.assertIsInstance(req.finished_reason, FINISH_MATCHED_TOKEN)
        self.assertEqual((req.finished_reason.matched, req.finished_len), (2, 2))

        req_custom = _make_finish_req([10, 7], max_new_tokens=4, stop_token_ids=[7])
        req_custom.update_finish_state(1)
        self.assertIsInstance(req_custom.finished_reason, FINISH_MATCHED_TOKEN)
        self.assertEqual(
            (req_custom.finished_reason.matched, req_custom.finished_len), (7, 2)
        )

        # Cache invalidates when tokenizer changes.
        req_inv = _make_finish_req([10], max_new_tokens=4)
        req_inv.update_finish_state(1)
        req_inv.tokenizer = _DummyTokenizer(eos_token_id=9)
        req_inv.output_ids.append(9)
        req_inv.update_finish_state(1)
        self.assertIsInstance(req_inv.finished_reason, FINISH_MATCHED_TOKEN)
        self.assertEqual(req_inv.finished_reason.matched, 9)

    def test_ignore_eos_records_first_stop_only(self):
        req = _make_finish_req([], max_new_tokens=4, ignore_eos=True)
        for tok in (10, 2, 11, 2):
            req.output_ids.append(tok)
            req.update_finish_state(1)
        self.assertIsInstance(req.finished_reason, FINISH_LENGTH)
        self.assertEqual(
            (
                req.finished_len,
                req.ignored_stop_token_len,
                req.finished_reason.ignored_stop_position,
            ),
            (4, 2, 2),
        )

        req_past = _make_finish_req([10, 11, 2], max_new_tokens=2, ignore_eos=True)
        req_past.update_finish_state(1)
        self.assertIsInstance(req_past.finished_reason, FINISH_LENGTH)
        self.assertIsNone(req_past.ignored_stop_token_len)

    def test_stop_strs_stop_regex_and_precedence_over_eos(self):
        req_str = _make_finish_req([10, 2], max_new_tokens=5, stop=["EOS"])
        req_str.update_finish_state(1)
        self.assertIsInstance(req_str.finished_reason, FINISH_MATCHED_STR)
        self.assertEqual(
            (req_str.finished_reason.matched, req_str.finished_len), ("EOS", 2)
        )

        req_re = _make_finish_req([10, 12], max_new_tokens=5, stop_regex=[r"\d+"])
        req_re.update_finish_state(1)
        self.assertIsInstance(req_re.finished_reason, FINISHED_MATCHED_REGEX)
        self.assertEqual(req_re.finished_len, 2)

    def test_vocab_boundary_nan_and_cap_demotion(self):
        for bad_tok in (-1, 100):
            with self.subTest(bad_tok=bad_tok):
                req = _make_finish_req([10, bad_tok], max_new_tokens=5)
                req.update_finish_state(1)
                self.assertIsInstance(req.finished_reason, FINISH_MATCHED_STR)
                self.assertEqual(
                    (req.finished_reason.matched, req.finished_len, req.output_ids[1]),
                    ("NaN happened", 2, 2),
                )

        req_nan = _make_finish_req([10, float("nan")], max_new_tokens=5, as_list=True)
        req_nan.update_finish_state(1)
        self.assertFalse(req_nan.finished())

        req_cap = _make_finish_req([10, 11, 2], max_new_tokens=2)
        req_cap.update_finish_state(1)
        self.assertIsInstance(req_cap.finished_reason, FINISH_LENGTH)
        self.assertEqual(req_cap.finished_len, 2)

    def test_speculative_multitoken_and_grammar_priority(self):
        req_spec = _make_finish_req([10, 2, 11, 12], max_new_tokens=3)
        req_spec.update_finish_state(4)
        self.assertIsInstance(req_spec.finished_reason, FINISH_MATCHED_TOKEN)
        self.assertEqual(
            (req_spec.finished_reason.matched, req_spec.finished_len), (2, 2)
        )

        class _Grammar:
            def is_terminated(self) -> bool:
                return True

        req_g = _make_finish_req([10, 11], max_new_tokens=4, grammar=_Grammar())
        req_g.update_finish_state(1)
        self.assertIsInstance(req_g.finished_reason, FINISH_MATCHED_TOKEN)
        self.assertEqual(
            (req_g.finished_reason.matched, req_g.finished_len), (11, None)
        )

        req_g_len = _make_finish_req([10, 11], max_new_tokens=2, grammar=_Grammar())
        req_g_len.update_finish_state(1)
        self.assertIsInstance(req_g_len.finished_reason, FINISH_LENGTH)
        self.assertEqual(req_g_len.finished_len, 2)


if __name__ == "__main__":
    unittest.main()
