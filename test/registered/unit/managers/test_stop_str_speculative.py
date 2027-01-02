"""Regression for stop-string / stop-regex finishing under speculative decoding
(multi-token commits): a stop committed mid-chunk must (1) trigger the finish
check and (2) set finished_len so the emitted output is trimmed at the stop, not
leaking tokens accepted after it. Drives the real `Req.update_finish_state` with
a fake tokenizer; pure CPU. Each test guards a distinct branch of
`_check_str_based_finish`."""

import unittest
from array import array
from types import SimpleNamespace

from sglang.srt.managers.req import Req
from sglang.srt.managers.req_types import InitialReasoningState
from sglang.srt.managers.scheduler_components.batch_result_processor import (
    update_req_reasoning_tokens,
)
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=1, suite="base-a-test-cpu")

# Token id -> decoded text; decode() concatenates. Distinct symbols so no
# accidental cross-matches (10-39 are lowercase letters).
STOP_ID = 1
EOS_ID = 2
THINK_START_ID = 3
THINK_END_ID = 4
TOOL_CALL_ID = 5
REGEX_PAT_ID = 6
REGEX_HIT_ID = 7
ID_TO_TEXT = {
    STOP_ID: "STOP",
    EOS_ID: "",
    THINK_START_ID: "<mm:think>",
    THINK_END_ID: "</think>",
    TOOL_CALL_ID: "<tool_call>",
    REGEX_PAT_ID: "^E[0-9]",
    REGEX_HIT_ID: "E7",
    **{i: chr(ord("a") + i % 26) for i in range(10, 40)},
    60: "a",
    61: ".",
    62: "b",
    63: ".",
    70: "X",
    71: "Y",
    72: "YX",
}

# "STOP" (index 3) sits 6 tokens back: outside the old (stop_str_max_len + 1)
# window, inside the one widened by new_accepted_len.
MIDCHUNK = [10, 11, 12, STOP_ID, 20, 21, 22, 23, 24]


class _FakeTokenizer:
    eos_token_id = -1
    additional_stop_token_ids = None

    def decode(self, ids):
        return "".join(ID_TO_TEXT[int(i)] for i in ids)


class _ByteTokenizer(_FakeTokenizer):
    def decode(self, ids):
        token_bytes = {
            80: b"\xe4\xb8",
            81: b"\xad",
            82: b"!",
            83: b"\xef\xbf\xbd",
        }
        return b"".join(token_bytes[int(i)] for i in ids).decode("utf-8", "replace")


class _MockTokenizerForNormalize:
    """Mock tokenizer for normalize() - returns char-count as token list."""

    def encode(self, s, add_special_tokens=False):
        return list(range(len(s)))  # One "token" per character


def _make_req(
    output_ids,
    stop=None,
    stop_regex=None,
    eos_token_ids=frozenset(),
    *,
    ignore_stop_in_reasoning=False,
    require_reasoning=False,
    initial_reasoning_state=None,
):
    sp = SamplingParams(
        max_new_tokens=1000,
        stop=stop,
        stop_regex=stop_regex,
        ignore_stop_in_reasoning=ignore_stop_in_reasoning,
    )
    sp.normalize(tokenizer=_MockTokenizerForNormalize())  # char-based stop_str_max_len
    req = Req(
        rid="t",
        origin_input_text="",
        origin_input_ids=array("q", [0]),
        sampling_params=sp,
        eos_token_ids=eos_token_ids,
        require_reasoning=require_reasoning,
        initial_reasoning_state=initial_reasoning_state,
        vocab_size=10_000,
    )
    req.tokenizer = _FakeTokenizer()
    req.output_ids = array("q", output_ids)
    return req


def _make_model_config(
    *,
    think_end_ids=None,
    self_opened_think_start_ids=None,
    think_start_ids=None,
    think_implicit_end_ids=None,
):
    return SimpleNamespace(
        think_end_ids=think_end_ids,
        think_end_lookahead_id=None,
        self_opened_think_start_ids=self_opened_think_start_ids,
        think_start_ids=think_start_ids,
        think_implicit_end_ids=think_implicit_end_ids,
        request_selectable_think_end_id_sequences=None,
    )


class TestStopStrSpeculative(CustomTestCase):
    def test_incomplete_utf8_does_not_match_replacement_character(self):
        """A temporary replacement character must not hide a later stop."""
        for ids in ([80, 81, 82], [80, 81, 82, 83]):
            with self.subTest(ids=ids):
                req = _make_req(ids, stop=["\ufffd", "!"])
                req.tokenizer = _ByteTokenizer()
                req.update_finish_state(new_accepted_len=len(ids))
                self.assertEqual(req.finished_reason.matched, "!")
                self.assertEqual(req.finished_len, 3)

    def test_real_replacement_character_still_matches(self):
        req = _make_req([83, 82], stop=["\ufffd", "!"])
        req.tokenizer = _ByteTokenizer()
        req.update_finish_state(new_accepted_len=2)
        self.assertEqual(req.finished_reason.matched, "\ufffd")
        self.assertEqual(req.finished_len, 1)

    def test_stop_miss_does_not_decode_prefixes(self):
        class CountingTokenizer(_FakeTokenizer):
            def __init__(self):
                self.decode_count = 0

            def decode(self, ids):
                self.decode_count += 1
                return super().decode(ids)

        req = _make_req([10, 11, 12, 20, 21, 22], stop=["STOP"])
        req.tokenizer = CountingTokenizer()
        req.update_finish_state(new_accepted_len=6)
        self.assertFalse(req.finished())
        self.assertEqual(req.tokenizer.decode_count, 1)

    def test_multiple_stop_strings_use_first_accepted_match(self):
        """A later configured stop must not hide an earlier stop in a spec chunk."""
        for stops in (["X", "Y"], ["Y", "X"]):
            with self.subTest(stops=stops):
                req = _make_req([71, 10, 70, 11], stop=stops)
                req.update_finish_state(new_accepted_len=4)
                self.assertEqual(req.finished_reason.matched, "Y")
                self.assertEqual(req.finished_len, 1)
                self.assertEqual(list(req.output_ids_through_stop), [71])

    def test_multiple_stop_strings_in_one_token(self):
        """Within one token the leftmost stop wins, regardless of list order."""
        req = _make_req([72], stop=["X", "Y"])
        req.update_finish_state()
        self.assertEqual(req.finished_reason.matched, "Y")
        self.assertEqual(req.finished_len, 1)
        self.assertEqual(req.finished_reason.trim_suffix_len, 1)

    def test_stop_first_completed_across_tokens(self):
        """A later-starting stop may complete before an overlapping longer stop."""
        req = _make_req([70, 71, 10, 11], stop=["XYk", "Y"])
        req.update_finish_state(new_accepted_len=4)
        self.assertEqual(req.finished_reason.matched, "Y")
        self.assertEqual(req.finished_len, 2)

    def test_multiple_stops_with_match_spanning_steps(self):
        """A stop spanning the previous and current steps beats a later stop."""
        req = _make_req([70, 71, 10, 11], stop=["k", "XY"])
        req.update_finish_state(new_accepted_len=3)
        self.assertEqual(req.finished_reason.matched, "XY")
        self.assertEqual(req.finished_len, 2)

    def test_stop_str_midchunk(self):
        req = _make_req(MIDCHUNK, stop=["STOP"])
        req.update_finish_state(new_accepted_len=6)
        self.assertTrue(req.finished())
        self.assertEqual(req.finished_reason.matched, "STOP")
        self.assertEqual(req.finished_len, 4)

    def test_stop_str_wins_over_eos_in_same_step(self):
        # A step accepting both the stop string and EOS must finish as
        # FINISH_MATCHED_STR with finished_len past the stop string, not as
        # FINISH_MATCHED_TOKEN trimming only the EOS token (which leaks "STOP").
        req = _make_req(
            [10, 11, STOP_ID, EOS_ID], stop=["STOP"], eos_token_ids={EOS_ID}
        )
        req.update_finish_state(new_accepted_len=4)
        self.assertTrue(req.finished())
        self.assertEqual(req.finished_reason.matched, "STOP")
        self.assertEqual(req.finished_len, 3)

    def test_stop_str_at_chunk_end_uses_full_len(self):
        req = _make_req([10, 11, 12, 20, 21, STOP_ID], stop=["STOP"])
        req.update_finish_state(new_accepted_len=6)
        self.assertTrue(req.finished())
        self.assertEqual(req.finished_len, 6)

    def test_stop_str_non_spec_single_token(self):
        req = _make_req([10, 11, STOP_ID], stop=["STOP"])
        req.update_finish_state(new_accepted_len=1)
        self.assertTrue(req.finished())
        self.assertEqual(req.finished_len, 3)

    def test_stop_str_spanning_two_tokens(self):
        # "XY" completes only once both tokens (70, 71) are decoded -> finished_len
        # covers both; trailing tokens dropped.
        req = _make_req([10, 11, 70, 71, 20, 21], stop=["XY"])
        req.update_finish_state(new_accepted_len=6)
        self.assertTrue(req.finished())
        self.assertEqual(req.finished_len, 4)

    # --- regex matched() branch ---
    def test_stop_regex_midchunk(self):
        req = _make_req([10, 11, 70, 71, 20, 21], stop_regex=[r"XY"])
        req.update_finish_state(new_accepted_len=6)
        self.assertTrue(req.finished())
        self.assertEqual(req.finished_reason.matched, r"XY")
        self.assertEqual(req.finished_len, 4)

    def test_stop_regex_end_anchored_trims_at_first_match(self):
        # Documents current behavior: text "a.b." matches `\.$` at the chunk end,
        # but locate scans growing prefixes and stops at the FIRST period ("a."),
        # so finished_len == 2 and "b." is dropped.
        req = _make_req([60, 61, 62, 63], stop_regex=[r"\.$"])
        req.update_finish_state(new_accepted_len=4)
        self.assertTrue(req.finished())
        self.assertEqual(req.finished_reason.matched, r"\.$")
        self.assertEqual(req.finished_len, 2)

    def test_stop_regex_end_anchored_midchunk(self):
        """An end-anchored stop_regex that matches only after a token accepted
        mid-step ("a." in "a.b") must still finish the request."""
        req = _make_req([60, 61, 62], stop=["X"], stop_regex=[r"[.!?]\s*$"])
        req.update_finish_state(new_accepted_len=3)
        self.assertTrue(req.finished())
        self.assertEqual(req.finished_reason.matched, r"[.!?]\s*$")
        self.assertEqual(req.finished_len, 2)

    # --- ignore_stop_in_reasoning ---
    def test_ignore_stop_in_reasoning_default_off_vs_opt_in_spec_crossing(self):
        # Default (False) keeps full-stream matching (stop=["</think>"] still stops).
        cfg = _make_model_config(think_end_ids=[THINK_END_ID])
        req_default = _make_req(
            [10, THINK_END_ID],
            stop=["</think>"],
            require_reasoning=True,
            initial_reasoning_state=InitialReasoningState.OPEN,
        )
        update_req_reasoning_tokens(req_default, [10, THINK_END_ID], cfg)
        req_default.update_finish_state(new_accepted_len=2)
        self.assertTrue(req_default.finished())
        self.assertEqual(req_default.finished_reason.matched, "</think>")

        # Opt-in (True): skips quoted STOP inside reasoning (no streaming hold-back),
        # then fires on the answer STOP when a spec step crosses </think>.
        req = _make_req(
            [],
            stop=["STOP"],
            ignore_stop_in_reasoning=True,
            require_reasoning=True,
            initial_reasoning_state=InitialReasoningState.OPEN,
        )
        for t in [10, STOP_ID]:
            req.output_ids.append(t)
            update_req_reasoning_tokens(req, t, cfg)
            req.update_finish_state(1)
            self.assertFalse(req.finished())
            self.assertFalse(req.check_match_stop_str_prefix())
        spec = [THINK_END_ID, 11, STOP_ID, 12]
        req.output_ids.extend(spec)
        update_req_reasoning_tokens(req, spec, cfg)
        req.update_finish_state(new_accepted_len=len(spec))
        self.assertTrue(req.finished())
        self.assertEqual(req.finished_len, 5)
        self.assertEqual(req.reasoning_tokens, 3)

    def test_prefilled_open_state_not_misclassified_as_skipped_on_self_opened_model(
        self,
    ):
        # Guards MiniMax M3 thinking_mode=enabled (template prefills opener):
        # OPEN state must NOT check think_start_ids at token 0.
        cfg = _make_model_config(
            think_end_ids=[THINK_END_ID],
            self_opened_think_start_ids=[THINK_START_ID],
            think_start_ids=[THINK_START_ID],
        )
        req = _make_req(
            [],
            stop=["STOP"],
            ignore_stop_in_reasoning=True,
            require_reasoning=True,
            initial_reasoning_state=InitialReasoningState.OPEN,
        )
        for t in [10, STOP_ID]:
            req.output_ids.append(t)
            update_req_reasoning_tokens(req, t, cfg)
            req.update_finish_state(1)
            self.assertFalse(req.finished())
        self.assertEqual(req.reasoning_tokens, 2)

    def test_implicit_tool_call_exit_and_missing_think_end_ids_fail_open(self):
        # Implicit exit (<tool_call> without </think>) re-enables user stops.
        cfg = _make_model_config(
            think_end_ids=[THINK_END_ID], think_implicit_end_ids=[TOOL_CALL_ID]
        )
        req = _make_req(
            [],
            stop=["STOP"],
            ignore_stop_in_reasoning=True,
            require_reasoning=True,
            initial_reasoning_state=InitialReasoningState.OPEN,
        )
        for t in [10, STOP_ID]:
            req.output_ids.append(t)
            update_req_reasoning_tokens(req, t, cfg)
            req.update_finish_state(1)
            self.assertFalse(req.finished())
        for t in [TOOL_CALL_ID, 11, STOP_ID]:
            req.output_ids.append(t)
            update_req_reasoning_tokens(req, t, cfg)
            req.update_finish_state(1)
        self.assertTrue(req.finished())
        self.assertEqual(req.reasoning_tokens, 2)

        # Missing think_end_ids fails OPEN instead of disabling stops permanently.
        cfg_none = _make_model_config(think_end_ids=None)
        req_open = _make_req(
            [STOP_ID],
            stop=["STOP"],
            ignore_stop_in_reasoning=True,
            require_reasoning=True,
            initial_reasoning_state=InitialReasoningState.OPEN,
        )
        update_req_reasoning_tokens(req_open, STOP_ID, cfg_none)
        req_open.update_finish_state(1)
        self.assertTrue(req_open.finished())

    def test_stop_regex_records_actual_matched_text_while_keeping_pattern(self):
        cfg = _make_model_config(think_end_ids=[THINK_END_ID])
        req = _make_req(
            [],
            stop_regex=[r"^E[0-9]"],
            ignore_stop_in_reasoning=True,
            require_reasoning=True,
            initial_reasoning_state=InitialReasoningState.OPEN,
        )
        for t in [REGEX_PAT_ID, REGEX_HIT_ID, THINK_END_ID, REGEX_HIT_ID]:
            req.output_ids.append(t)
            update_req_reasoning_tokens(req, t, cfg)
            req.update_finish_state(1)
        self.assertTrue(req.finished())
        self.assertEqual(req.finished_reason.matched, r"^E[0-9]")
        self.assertEqual(req.finished_reason.matched_text, "E7")
        self.assertEqual(req.finished_reason.trim_suffix_len, 0)

    def test_multi_implicit_end_and_default_path_skips_implicit_matcher(self):
        # Multi-sequence implicit exits (e.g. Kimi K3 tools + hidden response opener).
        # Hidden response opener (skip_in_stop=True) must NOT trip a stop matching
        # inside the opener itself AND must NOT count as reasoning tokens.
        response_open_ids = [10, STOP_ID, 11]
        cfg = _make_model_config(
            think_end_ids=[THINK_END_ID],
            think_implicit_end_ids=[
                ([TOOL_CALL_ID], False),
                (response_open_ids, True),
            ],
        )
        req = _make_req(
            [],
            stop=["STOP"],
            ignore_stop_in_reasoning=True,
            require_reasoning=True,
            initial_reasoning_state=InitialReasoningState.OPEN,
        )
        # 1 reasoning token (STOP_ID inside thinking), then 3-token hidden response
        # opener containing STOP_ID, then visible token 12: must NOT stop yet.
        for t in [STOP_ID, 10, STOP_ID, 11, 12]:
            req.output_ids.append(t)
            update_req_reasoning_tokens(req, t, cfg)
            req.update_finish_state(1)
            self.assertFalse(req.finished())
        self.assertEqual(req.reasoning_tokens, 1)
        self.assertEqual(req._reasoning_end_idx, 4)

        # Next visible STOP_ID after the hidden opener DOES fire.
        req.output_ids.append(STOP_ID)
        update_req_reasoning_tokens(req, STOP_ID, cfg)
        req.update_finish_state(1)
        self.assertTrue(req.finished())
        self.assertEqual(req.reasoning_tokens, 1)

        # Default path (ignore_stop_in_reasoning=False) must not allocate implicit matchers.
        req_default = _make_req(
            [],
            stop=["STOP"],
            ignore_stop_in_reasoning=False,
            require_reasoning=True,
            initial_reasoning_state=InitialReasoningState.OPEN,
        )
        update_req_reasoning_tokens(req_default, [10, 11], cfg)
        self.assertIsNone(req_default._think_implicit_end_matchers)

    def test_beam_response_template_exposes_think_start_ids(self):
        from sglang.srt.parser.beam import BeamReasoningDetector

        class _BeamTok:
            def encode(self, text, add_special_tokens=False):
                return [50, 51] if text == "<|channel|>analysis<|message|>" else []

        self.assertEqual(
            BeamReasoningDetector().get_think_start_token_ids(_BeamTok()), [50, 51]
        )

    def test_zero_width_stop_regex_records_suffix_len_and_trims_cleanly(self):
        from sglang.srt.managers.detokenizer_manager import DetokenizerManager

        # Token 62 decodes to "b"; stop_regex="a?" matches zero-width at index 0.
        req = _make_req([62], stop_regex=["a?"])
        req.update_finish_state(1)
        self.assertTrue(req.finished())
        self.assertEqual(req.finished_reason.matched, "a?")
        self.assertEqual(req.finished_reason.matched_text, "")
        self.assertEqual(req.finished_reason.trim_suffix_len, 1)
        stub = SimpleNamespace(
            is_tool_call_parser_gpt_oss=False, tool_close_token_ids=frozenset()
        )
        self.assertEqual(
            DetokenizerManager.trim_matched_stop(
                stub, "b", req.finished_reason.to_json(), False
            ),
            "",
        )


if __name__ == "__main__":
    unittest.main()
