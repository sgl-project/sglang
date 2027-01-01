"""Regression for stop-string / stop-regex finishing under speculative decoding
(multi-token commits): a stop committed mid-chunk must (1) trigger the finish
check and (2) set finished_len so the emitted output is trimmed at the stop, not
leaking tokens accepted after it. Drives the real `Req.update_finish_state` with
a fake tokenizer; pure CPU. Each test guards a distinct branch of
`_locate_str_stop_finished_len` / `_check_str_based_finish`."""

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
}

# "STOP" (index 3) sits 6 tokens back: outside the old (stop_str_max_len + 1)
# window, inside the one widened by new_accepted_len.
MIDCHUNK = [10, 11, 12, STOP_ID, 20, 21, 22, 23, 24]


class _FakeTokenizer:
    eos_token_id = -1
    additional_stop_token_ids = None

    def decode(self, ids):
        return "".join(ID_TO_TEXT[int(i)] for i in ids)


class _SpecialTokenizer(_FakeTokenizer):
    """Hides EOS and the tool-call marker the way a fast HF tokenizer does. Like
    transformers 5, `all_special_ids` leaves out the marker."""

    is_fast = True
    eos_token_id = EOS_ID
    all_special_ids = [EOS_ID]
    special = {EOS_ID: "<|im_end|>", TOOL_CALL_ID: "<|tool|>"}

    def decode(
        self, ids, skip_special_tokens=False, spaces_between_special_tokens=True
    ):
        return "".join(
            ("" if skip_special_tokens else self.special[int(i)])
            if int(i) in self.special
            else ID_TO_TEXT[int(i)]
            for i in ids
        )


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
    skip_special_tokens=True,
):
    sp = SamplingParams(
        max_new_tokens=1000,
        skip_special_tokens=skip_special_tokens,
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


class TestStopStrSpeculative(unittest.TestCase):
    # --- _locate_str_stop_finished_len: loop match / fallback / empty loop / span ---
    def test_stop_str_midchunk(self):
        # Loop match: "STOP" (index 3) finishes; finished_len lands just past it,
        # so the 5 trailing tokens are dropped.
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
        # Stop is the last token -> loop never matches before the full window ->
        # fallback returns len(output_ids).
        req = _make_req([10, 11, 12, 20, 21, STOP_ID], stop=["STOP"])
        req.update_finish_state(new_accepted_len=6)
        self.assertTrue(req.finished())
        self.assertEqual(req.finished_len, 6)

    def test_stop_str_non_spec_single_token(self):
        # new_accepted_len == 1: locate's range is empty -> fallback (non-spec
        # path preserved, no extra decode).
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
        req = _make_req([60, 61, 62], stop_regex=[r"[.!?]\s*$"])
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

    # --- special tokens hidden from the client ---
    def _respond(self, ids, *, step, no_stop_trim=False, **kwargs):
        """Commit `ids` `step` at a time; return the request and the text the
        client receives."""
        from sglang.srt.managers.detokenizer_manager import DetokenizerManager

        req = _make_req([], **kwargs)
        req.tokenizer = _SpecialTokenizer()
        for i in range(0, len(ids), step):
            accepted = ids[i : i + step]
            req.output_ids.extend(accepted)
            req.update_finish_state(len(accepted))
            if req.finished():
                break
        reason = req.finished_reason.to_json() if req.finished() else None
        stub = SimpleNamespace(
            is_tool_call_parser_gpt_oss=False, tool_close_token_ids=frozenset()
        )
        out = DetokenizerManager.trim_matched_stop(
            stub, list(req.output_ids_through_stop), reason, no_stop_trim
        )
        text = req.tokenizer.decode(
            out, skip_special_tokens=req.sampling_params.skip_special_tokens
        )
        return req, DetokenizerManager.trim_matched_stop(
            stub, text, reason, no_stop_trim
        )

    def test_stop_inside_hidden_special_token_is_ignored(self):
        """A stop that matches only part of a hidden token must neither end the
        generation nor remove text the client can see."""
        dots = [61] * 8
        for stop in (
            {"stop_regex": [r"\b"]},
            {"stop_regex": ["[a-z]+"]},
            {"stop": ["im"]},
        ):
            for step in (1, 4, 9):
                for no_stop_trim in (False, True):
                    with self.subTest(stop=stop, step=step, no_stop_trim=no_stop_trim):
                        req, text = self._respond(
                            dots + [EOS_ID],
                            step=step,
                            no_stop_trim=no_stop_trim,
                            **stop,
                        )
                        self.assertEqual(text, "." * 8)
                        self.assertEqual(req.finished_reason.matched, EOS_ID)

        # The first visible letter stops the output, not the marker before it.
        for step in (1, 5):
            req, text = self._respond(
                [61, TOOL_CALL_ID, 61, 62, 61], step=step, stop_regex=["[a-z]+"]
            )
            self.assertEqual((text, req.finished_len), ("..", 4))

    def test_stop_naming_hidden_special_token_still_stops(self):
        """`stop=["<|tool|>"]` must keep working while the token is hidden, and
        trimming removes only the visible part of the match."""
        ids = [70, 71, TOOL_CALL_ID, 61, 62]
        for stop, trimmed, kept in (
            ({"stop": ["<|tool|>"]}, "XY", "XY"),
            ({"stop": ["Y<|tool|>"]}, "X", "XY"),
            ({"stop_regex": [r"Y?<\|tool\|>"]}, "X", "XY"),
            ({"stop_regex": [r"<\|tool\|>\."]}, "XY", "XY."),
        ):
            for step in (1, 5):
                with self.subTest(stop=stop, step=step):
                    req, text = self._respond(ids, step=step, **stop)
                    self.assertEqual(text, trimmed)
                    self.assertEqual(req.finished_len, 4 if "." in kept else 3)
                    _, text = self._respond(ids, step=step, no_stop_trim=True, **stop)
                    self.assertEqual(text, kept)

    def test_stop_spanning_hidden_special_token(self):
        # The client reads "XY"; the hidden marker between them is not text.
        for stop in ({"stop": ["XY"]}, {"stop_regex": ["XY"]}):
            for step in (1, 5):
                with self.subTest(stop=stop, step=step):
                    req, text = self._respond(
                        [61, 70, TOOL_CALL_ID, 71, 62], step=step, **stop
                    )
                    self.assertEqual((text, req.finished_len), (".", 4))

        req = _make_req([61, 70, TOOL_CALL_ID], stop=["XY"])
        req.tokenizer = _SpecialTokenizer()
        self.assertTrue(req.check_match_stop_str_prefix())

    def test_visible_special_tokens_match_as_text(self):
        # skip_special_tokens=False sends the marker, so its text can match.
        req, text = self._respond(
            [61, TOOL_CALL_ID, 61],
            step=1,
            stop_regex=["[a-z]+"],
            skip_special_tokens=False,
        )
        self.assertEqual((text, req.finished_len), (".<|", 2))

    def test_accepted_len_preview_agrees_with_finish(self):
        accepted = [61, TOOL_CALL_ID, 61, 62, 61]
        for stop, expected in (
            ({"stop_regex": ["[a-z]+"]}, 4),
            ({"stop": ["<|tool|>"]}, 2),
            ({"stop": ["tool"]}, None),
        ):
            with self.subTest(stop=stop):
                req = _make_req([], **stop)
                req.tokenizer = _SpecialTokenizer()
                self.assertEqual(req.find_str_stop_accepted_len(accepted), expected)
                req.output_ids.extend(accepted)
                req.update_finish_state(len(accepted))
                self.assertEqual(req.finished_len, expected)


if __name__ == "__main__":
    unittest.main()
