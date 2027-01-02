"""Regression for stop-string / stop-regex finishing under speculative decoding
(multi-token commits): a stop committed mid-chunk must (1) trigger the finish
check and (2) set finished_len so the emitted output is trimmed at the stop, not
leaking tokens accepted after it. Exercises `Req.update_finish_state` on CPU
with a fake tokenizer and local byte-level vocabularies."""

import json
import tempfile
import unittest
from array import array
from types import SimpleNamespace
from unittest.mock import patch

import tiktoken
from tokenizers import Tokenizer, decoders
from transformers import Qwen2TokenizerFast

from sglang.srt.managers.req import Req
from sglang.srt.managers.req_types import (
    FINISH_MATCHED_STR,
    FINISHED_MATCHED_REGEX,
    InitialReasoningState,
)
from sglang.srt.managers.scheduler_components.batch_result_processor import (
    update_req_reasoning_tokens,
)
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.tokenizer.tiktoken_tokenizer import EOS, TiktokenTokenizer
from sglang.srt.utils import log_utils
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
}

# "STOP" (index 3) sits 6 tokens back: outside the old (stop_str_max_len + 1)
# window, inside the one widened by new_accepted_len.
MIDCHUNK = [10, 11, 12, STOP_ID, 20, 21, 22, 23, 24]


class _FakeTokenizer:
    eos_token_id = -1
    additional_stop_token_ids = None

    def decode(self, ids):
        return "".join(ID_TO_TEXT[int(i)] for i in ids)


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


class _CountingEncoding(tiktoken.Encoding):
    decoded_tokens = 0

    def decode(self, tokens):
        self.decoded_tokens += len(tokens)
        return super().decode(tokens)

    def decode_bytes(self, tokens):
        self.decoded_tokens += len(tokens)
        return super().decode_bytes(tokens)

    def decode_single_token_bytes(self, token):
        self.decoded_tokens += 1
        return super().decode_single_token_bytes(token)


def _byte_req(pattern, **kwargs):
    req = _make_req([], stop_regex=pattern, **kwargs)
    tokens = [{"bytes": [i], "token": i} for i in range(256)]
    tokens.append({"bytes": [ord("."), 0xE2], "token": 256})
    with tempfile.NamedTemporaryFile("w") as f:
        json.dump(
            {
                "regular_tokens": tokens,
                "special_tokens": [{"bytes": list(EOS.encode()), "token": 257}],
                "word_split": "V1",
            },
            f,
        )
        f.flush()
        req.tokenizer = TiktokenTokenizer(f.name)
    return req


def _hf_req(pattern, tokenizer_cls=Qwen2TokenizerFast):
    req = _make_req([], stop_regex=pattern)
    pieces = ["X", "Ù", "£", ".â", "Ģ", "ĥ", "Ġ雪", "z", "1", "!"]
    req.tokenizer = tokenizer_cls(
        vocab={piece: i for i, piece in enumerate(pieces)},
        merges=[],
        clean_up_tokenization_spaces=False,
    )
    req.tokenizer.additional_stop_token_ids = None
    return req


class TestIncrementalStopRegex(CustomTestCase):
    @patch.object(tiktoken, "Encoding", _CountingEncoding)
    def test_no_match_decode_work(self):
        """Re-decoding the growing output for each unsuccessful search costs
        quadratic work even when the pattern only needs one character."""
        prefix = b"X " * 128
        for pattern, hit in [(r"\d+", b"3"), ("[a-z]+", b"z"), (r"[.!?]\s*$", b"!")]:
            with self.subTest(pattern=pattern):
                req = _byte_req(pattern)
                for token in prefix:
                    req.output_ids.append(token)
                    req.update_finish_state()
                self.assertFalse(req.finished())
                self.assertLessEqual(
                    req.tokenizer.tokenizer.decoded_tokens, 2 * len(prefix)
                )
                req.output_ids.extend(hit)
                req.update_finish_state()
                self.assertEqual(req.finished_reason.matched, pattern)
                self.assertEqual(req.finished_len, len(prefix) + 1)

    @patch.object(tiktoken, "Encoding", _CountingEncoding)
    def test_ignore_stop_in_reasoning_whole_output(self):
        """With no hidden prefix, misses must not re-decode the growing output."""
        prefix = b"X " * 128
        for state, cfg in [
            (InitialReasoningState.CLOSED, None),
            (None, None),
            (None, _make_model_config()),
        ]:
            with self.subTest(state=state, cfg=cfg):
                req = _byte_req(
                    r"\d+", ignore_stop_in_reasoning=True, initial_reasoning_state=state
                )
                for token in prefix:
                    req.output_ids.append(token)
                    if cfg is not None:
                        update_req_reasoning_tokens(req, token, cfg)
                    req.update_finish_state()
                self.assertFalse(req.finished())
                self.assertLessEqual(
                    req.tokenizer.tokenizer.decoded_tokens, 2 * len(prefix)
                )
                req.output_ids.extend(b"7X8")
                req.update_finish_state(new_accepted_len=3)
                self.assertEqual(req.finished_len, len(prefix) + 1)
                self.assertEqual(req.finished_reason.matched_text, "7")

    @patch.object(tiktoken, "Encoding", _CountingEncoding)
    def test_reasoning_boundary_fallback_logs_once(self):
        """A pending opener or an empty answer must not consume the fallback log."""
        log_utils.print_info_once.cache_clear()
        self.addCleanup(log_utils.print_info_once.cache_clear)
        cfg = _make_model_config(
            think_start_ids=list(b"XY"), think_end_ids=[THINK_END_ID]
        )

        def make_req(pattern=r"\d+"):
            return _byte_req(
                pattern,
                ignore_stop_in_reasoning=True,
                initial_reasoning_state=InitialReasoningState.SELF_OPENED,
            )

        def feed(req, tokens):
            for token in tokens:
                req.output_ids.append(token)
                update_req_reasoning_tokens(req, token, cfg)
                req.update_finish_state()

        with self.assertNoLogs(log_utils.logger, level="INFO"):
            plain = make_req()
            feed(plain, b"X")
            self.assertEqual(plain.tokenizer.tokenizer.decoded_tokens, 0)
            feed(plain, b"X7")
            self.assertEqual(plain.finished_reason.matched_text, "7")

            hidden = [*b"XY1", THINK_END_ID]
            feed(make_req("BEGIN.*END"), [*hidden, ord("X")])
            first, second = make_req(), make_req()
            for req in (first, second):
                feed(req, hidden)
                self.assertEqual(req.tokenizer.tokenizer.decoded_tokens, 0)

        with self.assertLogs(log_utils.logger, level="INFO") as logs:
            feed(first, b"X")
        self.assertEqual(len(logs.records), 1)
        self.assertIn("reasoning", logs.output[0])
        self.assertNotIn(r"\d+", logs.output[0])
        with self.assertNoLogs(log_utils.logger, level="INFO"):
            for req in (first, second):
                feed(req, b"X7")
                self.assertEqual(req.finished_reason.matched_text, "7")

    def test_restart_rechecks_reasoning_boundary(self):
        """A restarted generation can hide a prefix even after a whole-output check."""
        req = _byte_req(r"\ufffd+", ignore_stop_in_reasoning=True)
        req.output_ids.append(ord("X"))
        req.update_finish_state()
        req.discard_unsent_output()
        cfg = _make_model_config(
            self_opened_think_start_ids=[THINK_START_ID], think_end_ids=[0xD9]
        )
        for token in (THINK_START_ID, 0xD9, 0xA3):
            req.output_ids.append(token)
            update_req_reasoning_tokens(req, token, cfg)
            req.update_finish_state()
        self.assertEqual(req.finished_reason.matched_text, "\ufffd")

    @patch.object(tiktoken, "Encoding", _CountingEncoding)
    def test_ignore_stop_in_reasoning_skips_regex_decode(self):
        """Check the boundary once per step, without decoding hidden digits."""
        req = _byte_req(
            r"\d+",
            ignore_stop_in_reasoning=True,
            initial_reasoning_state=InitialReasoningState.OPEN,
        )
        cfg = _make_model_config(think_end_ids=[THINK_END_ID])
        hidden = b"1XXX" * 64
        with patch.object(
            req, "_stop_search_start_idx", wraps=req._stop_search_start_idx
        ) as boundary:
            for token in hidden:
                req.output_ids.append(token)
                update_req_reasoning_tokens(req, token, cfg)
                req.update_finish_state()
            self.assertFalse(req.finished())
            self.assertEqual(req.tokenizer.tokenizer.decoded_tokens, 0)
            self.assertEqual(boundary.call_count, len(hidden))

            chunk = [THINK_END_ID, ord("7"), ord("X")]
            req.output_ids.extend(chunk)
            update_req_reasoning_tokens(req, chunk, cfg)
            req.update_finish_state(new_accepted_len=len(chunk))
            self.assertEqual(boundary.call_count, len(hidden) + 1)
        self.assertEqual(req.finished_len, len(hidden) + 2)
        self.assertEqual(req.finished_reason.matched_text, "7")

    def test_ignore_stop_in_reasoning_decodes_answer_independently(self):
        """A hidden lead byte must not complete a character in the answer."""
        req = _byte_req(
            r"\ufffd+",
            ignore_stop_in_reasoning=True,
            initial_reasoning_state=InitialReasoningState.OPEN,
        )
        # Split the UTF-8 bytes of U+0663 at a synthetic reasoning boundary.
        cfg = _make_model_config(think_end_ids=[0xD9])
        for token in (0xD9, 0xA3):
            req.output_ids.append(token)
            update_req_reasoning_tokens(req, token, cfg)
            req.update_finish_state()
        self.assertEqual(req.finished_len, 2)
        self.assertEqual(req.finished_reason.matched_text, "\ufffd")

    def test_hf_no_match_decode_work(self):
        """ByteLevel requests must not decode every growing prefix on misses."""
        decode, id_to_token = Tokenizer.decode, Tokenizer.id_to_token

        def count_decode(backend, ids, **kwargs):
            nonlocal work
            work += len(ids)
            return decode(backend, ids, **kwargs)

        def count_piece(backend, token_id):
            nonlocal work
            work += 1
            return id_to_token(backend, token_id)

        for pattern, hit in [(r"\d+", 8), ("[a-z]+", 7), (r"[.!?]\s*$", 9)]:
            with self.subTest(pattern=pattern):
                req = _hf_req(pattern)
                work = 0
                with (
                    patch.object(Tokenizer, "decode", count_decode),
                    patch.object(Tokenizer, "id_to_token", count_piece),
                ):
                    for _ in range(64):
                        req.output_ids.extend([0] * 4)
                        req.update_finish_state(new_accepted_len=4)
                self.assertFalse(req.finished())
                self.assertLessEqual(work, 2 * len(req.output_ids))
                req.output_ids.append(hit)
                req.update_finish_state()
                self.assertEqual(req.finished_reason.matched, pattern)
                self.assertEqual(req.finished_len, 257)

    def test_hf_byte_level_boundaries(self):
        for pattern, first, chunk, end in [
            (r"\d+", 1, [999, 2, 0], 3),  # unknown id between digit bytes
            (r"[.!?]\s*$", 3, [4, 5, 0], 3),  # period + EM SPACE
            (r"\ufffd+", 0, [1, 2], 2),  # incomplete UTF-8 at the first boundary
            (r"\u0120+", 0, [6, 0], 2),  # unmapped character makes the whole piece raw
        ]:
            with self.subTest(pattern=pattern):
                req = _hf_req(pattern)
                req.output_ids.append(first)
                req.update_finish_state()
                self.assertFalse(req.finished())
                req.output_ids.extend(chunk)
                req.update_finish_state(new_accepted_len=len(chunk))
                self.assertEqual(req.finished_reason.matched, pattern)
                self.assertEqual(req.finished_len, end)

    def test_hf_custom_decode_fallback(self):
        class CustomTokenizer(Qwen2TokenizerFast):
            def _decode(self, *args, **kwargs):
                return "3"

        for mode in ("subclass", "instance", "cleanup", "decoder"):
            with self.subTest(mode=mode):
                req = _hf_req(
                    r"\d+",
                    CustomTokenizer if mode == "subclass" else Qwen2TokenizerFast,
                )
                tokenizer = req.tokenizer
                if mode == "instance":
                    tokenizer.decode = lambda ids: "3"
                elif mode == "cleanup":
                    tokenizer.clean_up_tokenization_spaces = True
                    tokenizer.clean_up_tokenization_spaces_for_bpe_even_though_it_will_corrupt_output = True
                    tokenizer.clean_up_tokenization = lambda text: "3"
                elif mode == "decoder":
                    tokenizer.backend_tokenizer.decoder = decoders.Replace("X", "3")
                req.output_ids.append(0)
                req.update_finish_state()
                self.assertEqual(req.finished_len, 1)

    def test_split_utf8_at_speculative_boundaries(self):
        for pattern, first, chunk, end in [
            (r"\d+", 0xD9, [0xA3, 88], 2),  # Arabic-Indic digit three
            (r"\ufffd+", 89, [0xD9, 0xA3], 2),  # transient replacement
            (r"[.!?]\s*$", 256, [0x80, 0x83, 88], 3),  # period + EM SPACE
        ]:
            with self.subTest(pattern=pattern):
                req = _byte_req(pattern, eos_token_ids={88})
                req.output_ids.append(first)
                req.update_finish_state()
                self.assertFalse(req.finished())
                req.output_ids.extend(chunk)
                req.update_finish_state(new_accepted_len=len(chunk))
                self.assertIsInstance(req.finished_reason, FINISHED_MATCHED_REGEX)
                self.assertEqual(req.finished_reason.matched, pattern)
                self.assertEqual(req.finished_len, end)

    def test_retract_replaces_pending_utf8(self):
        req = _byte_req(r"\d+")
        req.output_ids.append(0xC3)
        req.update_finish_state()
        req.input_embeds = [[0.0]]
        req.discard_unsent_output()
        req.reset_for_retract()
        # Same prefix length, different lead byte. Only the new pair is a digit.
        req.output_ids.extend([0xD9, 0xA3])
        req.update_finish_state()
        self.assertEqual(req.finished_len, 2)

    def test_full_context_and_pattern_priority(self):
        req = _byte_req("BEGIN.*END")
        for chunk in (b"BEGIN", b"X" * 64, b"END!"):
            req.output_ids.extend(chunk)
            req.update_finish_state(new_accepted_len=len(chunk))
        self.assertEqual(req.finished_len, 72)

        req = _byte_req(r"\d+", stop="STOP")
        req.output_ids.extend(b"1STOP")
        req.update_finish_state(new_accepted_len=5)
        self.assertIsInstance(req.finished_reason, FINISH_MATCHED_STR)
        self.assertEqual(req.finished_len, 5)

        req = _byte_req(["[a-z]+", r"\d+"])
        req.output_ids.extend(b"1a")
        req.update_finish_state(new_accepted_len=2)
        self.assertEqual(req.finished_reason.matched, "[a-z]+")
        self.assertEqual(req.finished_len, 2)


if __name__ == "__main__":
    unittest.main()
