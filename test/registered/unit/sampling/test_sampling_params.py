"""Unit tests for srt/sampling/sampling_params.py — no server, no model loading."""

from sglang.test.ci.ci_register import register_cpu_ci, register_xpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")
register_cpu_ci(est_time=8, suite="extra-test-cpu-intel")
register_xpu_ci(est_time=10, suite="extra-test-1-gpu-xpu")

import copy
import re
import sys
import unittest
from pathlib import Path
from unittest.mock import MagicMock

import msgspec

from sglang.srt.entrypoints.openai.protocol import OPENAI_MAX_N
from sglang.srt.environ import envs
from sglang.srt.sampling.sampling_params import (
    LOGIT_BIAS_ABS_MAX,
    MAX_LEN,
    MAX_REQUEST_REASONING_END_TOKEN_IDS,
    MAX_STOP_COUNT,
    MAX_STOP_REGEX_COUNT,
    MAX_STOP_REGEX_LEN,
    REQUEST_REASONING_END_TOKEN_IDS_KEY,
    TOP_K_ALL,
    UNCOMMITTED_OUTPUT_IDS_KEY,
    SamplingParams,
    get_max_seq_length,
)
from sglang.test.test_utils import CustomTestCase


class TestSamplingParamsInit(CustomTestCase):
    def test_zero_temperature_becomes_greedy(self):
        """Test greedy conversion when temperature is 0."""
        sp = SamplingParams(temperature=0.0)
        self.assertEqual(sp.top_k, 1)
        self.assertEqual(sp.temperature, 1.0)

    def test_near_zero_temperature_becomes_greedy(self):
        """Test greedy conversion when temperature is near zero (1e-7)."""
        sp = SamplingParams(temperature=1e-7)
        self.assertEqual(sp.top_k, 1)
        self.assertEqual(sp.temperature, 1.0)

    def test_temperature_at_eps_boundary_not_greedy(self):
        """Test that temperature exactly at 1e-6 does not trigger greedy (strict <)."""
        sp = SamplingParams(temperature=1e-6)
        self.assertEqual(sp.temperature, 1e-6)
        # top_k should remain at TOP_K_ALL (from -1 default)
        self.assertEqual(sp.top_k, TOP_K_ALL)

    def test_negative_temperature_not_modified(self):
        """Test that __init__ preserves negative temperature (rejected by verify instead)."""
        sp = SamplingParams(temperature=-1.0)
        self.assertEqual(sp.temperature, -1.0)

    def test_top_k_minus_one_becomes_top_k_all(self):
        """Test that top_k=-1 is converted to TOP_K_ALL (whole vocabulary)."""
        sp = SamplingParams(top_k=-1)
        self.assertEqual(sp.top_k, TOP_K_ALL)

    def test_top_k_above_top_k_all_is_capped(self):
        """top_k past int32 (e.g. 2**31, #17646) means the whole vocabulary and
        must not reach the int32 sampling table."""
        for top_k in (TOP_K_ALL + 1, 2**31, 2**63):
            sp = SamplingParams(top_k=top_k)
            self.assertEqual(sp.top_k, TOP_K_ALL)
            sp.verify(32000)

    def test_positive_top_k_preserved(self):
        """Test that explicit positive top_k is kept as-is."""
        sp = SamplingParams(top_k=50)
        self.assertEqual(sp.top_k, 50)

    def test_stop_token_ids_stored_as_set(self):
        """Test that stop_token_ids list is converted to set."""
        sp = SamplingParams(stop_token_ids=[1, 2, 3])
        self.assertIsInstance(sp.stop_token_ids, set)
        self.assertEqual(sp.stop_token_ids, {1, 2, 3})

    def test_stop_token_ids_none_stays_none(self):
        """Test that None stop_token_ids stays None."""
        sp = SamplingParams(stop_token_ids=None)
        self.assertIsNone(sp.stop_token_ids)

    def test_empty_stop_token_ids_becomes_none(self):
        """Test that empty list is treated as None (falsy in Python)."""
        sp = SamplingParams(stop_token_ids=[])
        self.assertIsNone(sp.stop_token_ids)

    def test_empty_grammar_constraint_becomes_none(self):
        """An empty grammar string means "unset", not "constrain to nothing".
        Left as "" it reads as set to the is-not-None checks downstream while
        the constraint selection skips it.
        """
        for field in ("json_schema", "regex", "ebnf", "structural_tag"):
            with self.subTest(field=field):
                sp = SamplingParams(**{field: ""})
                self.assertIsNone(getattr(sp, field))


class TestSamplingParamsVerify(CustomTestCase):
    VOCAB_SIZE = 32000
    GRAMMAR_VALUES = {
        "json_schema": '{"type":"object"}',
        "regex": "abc",
        "ebnf": 'root ::= "abc"',
        "structural_tag": '{"structures":[],"triggers":[]}',
    }

    def _make(self, **kwargs):
        """Helper: create SamplingParams with safe defaults, override with kwargs."""
        defaults = dict(temperature=1.0, top_p=1.0, top_k=10, min_p=0.0)
        defaults.update(kwargs)
        return SamplingParams(**defaults)

    def test_valid_params_pass(self):
        """Default valid params should pass verify() without raising."""
        sp = self._make()
        sp.verify(self.VOCAB_SIZE)

    def test_n_bounds(self):
        """Native n is bounded by SGLANG_MAX_BATCH_REQS_PER_HTTP_REQ, not OpenAI's."""
        with envs.SGLANG_MAX_BATCH_REQS_PER_HTTP_REQ.override(4096):
            for value in (-1, 0, 4097, "2"):
                with self.subTest(value=value):
                    with self.assertRaisesRegex(ValueError, "n must be"):
                        self._make(n=value).verify(self.VOCAB_SIZE)

            for value in (1, OPENAI_MAX_N + 1, 4096):
                self._make(n=value).verify(self.VOCAB_SIZE)

        with envs.SGLANG_MAX_BATCH_REQS_PER_HTTP_REQ.override(8192):
            self._make(n=8192).verify(self.VOCAB_SIZE)

        # A negative limit disables the cap, matching the Rust server.
        with envs.SGLANG_MAX_BATCH_REQS_PER_HTTP_REQ.override(-1):
            for value in (1, 10**6):
                self._make(n=value).verify(self.VOCAB_SIZE)
            with self.assertRaisesRegex(ValueError, "n must be an integer >= 1"):
                self._make(n=0).verify(self.VOCAB_SIZE)

    def test_request_reasoning_end_token_ids_are_vocab_bounded_integers(self):
        self._make(
            custom_params={REQUEST_REASONING_END_TOKEN_IDS_KEY: [17, 18]}
        ).verify(self.VOCAB_SIZE)

        invalid_values = [
            [],
            [-1],
            [True],
            [self.VOCAB_SIZE],
            "17",
            list(range(MAX_REQUEST_REASONING_END_TOKEN_IDS + 1)),
        ]
        for value in invalid_values:
            with (
                self.subTest(value=value),
                self.assertRaisesRegex(ValueError, "request reasoning end token IDs"),
            ):
                self._make(
                    custom_params={REQUEST_REASONING_END_TOKEN_IDS_KEY: value}
                ).verify(self.VOCAB_SIZE)

    def test_custom_params_must_match_the_declared_type(self):
        """A custom_params the scheduler cannot decode or read as a dict is a 400,
        not a scheduler crash that takes the server down."""
        valid_values = [
            {},
            {"thinking_budget": 512},
            {"ids": [-(2**63), 2**64 - 1]},
            {"token_ids": [1, 2]},
            {REQUEST_REASONING_END_TOKEN_IDS_KEY: [17, 18]},
            {"simulation": {"created_time_ms": 1.0, "total_request": 3}},
            {"uocr_doc_after": "rid", "uocr_doc_budget": None, "page_stop_only": True},
        ]
        for value in valid_values:
            with self.subTest(value=value):
                sp = self._make(custom_params=value)
                sp.verify(self.VOCAB_SIZE)
                decoded = msgspec.msgpack.decode(
                    msgspec.msgpack.encode(sp), type=SamplingParams
                )
                self.assertEqual(decoded.custom_params, value)

        invalid_values = [
            [1],
            "x",
            7,
            True,
            {"a": {"b": {"c": 1}}},
            {"a": [[1]]},
            {"a": [{"b": 1}]},
        ]
        for value in invalid_values:
            with (
                self.subTest(value=value),
                self.assertRaisesRegex(ValueError, "custom_params must be an object"),
            ):
                self._make(custom_params=value).verify(self.VOCAB_SIZE)

        for value in (2**64, [-(2**63) - 1], {"id": 2**64}):
            with (
                self.subTest(value=value),
                self.assertRaisesRegex(ValueError, "MessagePack"),
            ):
                self._make(custom_params={"doc": value}).verify(self.VOCAB_SIZE)

    def test_negative_temperature_raises(self):
        """Test that verify() rejects negative temperature (must be >= 0)."""
        sp = self._make(temperature=-0.5)
        with self.assertRaises(ValueError):
            sp.verify(self.VOCAB_SIZE)

    def test_nan_temperature_raises(self):
        """verify() must reject NaN temperature; the bare < 0.0 check alone lets it through."""
        sp = self._make(temperature=float("nan"))
        with self.assertRaises(ValueError):
            sp.verify(self.VOCAB_SIZE)

    def test_inf_temperature_raises(self):
        """verify() must reject non-finite (inf) temperature."""
        sp = self._make(temperature=float("inf"))
        with self.assertRaises(ValueError):
            sp.verify(self.VOCAB_SIZE)

    # --- top_p ---
    def test_top_p_negative_raises(self):
        """Test that verify() rejects negative top_p (valid range is (0, 1])."""
        sp = self._make(top_p=-0.5)
        with self.assertRaises(ValueError):
            sp.verify(self.VOCAB_SIZE)

    def test_top_p_zero_raises(self):
        """Test that verify() rejects top_p=0 (not in (0, 1])."""
        sp = self._make(top_p=0.0)
        with self.assertRaises(ValueError):
            sp.verify(self.VOCAB_SIZE)

    def test_top_p_above_one_raises(self):
        """Test that verify() rejects top_p > 1.0."""
        sp = self._make(top_p=1.1)
        with self.assertRaises(ValueError):
            sp.verify(self.VOCAB_SIZE)

    def test_top_p_exactly_one_is_valid(self):
        """Test that top_p=1.0 is accepted (inclusive upper bound)."""
        sp = self._make(top_p=1.0)
        sp.verify(self.VOCAB_SIZE)

    def test_top_p_small_positive_is_valid(self):
        """Test that a small positive top_p (0.01) is accepted."""
        sp = self._make(top_p=0.01)
        sp.verify(self.VOCAB_SIZE)

    # --- min_p ---
    def test_min_p_negative_raises(self):
        """Test that verify() rejects negative min_p (valid range is [0, 1])."""
        sp = self._make(min_p=-0.1)
        with self.assertRaises(ValueError):
            sp.verify(self.VOCAB_SIZE)

    def test_min_p_above_one_raises(self):
        """Test that verify() rejects min_p > 1.0."""
        sp = self._make(min_p=1.01)
        with self.assertRaises(ValueError):
            sp.verify(self.VOCAB_SIZE)

    def test_min_p_boundaries_valid(self):
        """Test that both 0.0 and 1.0 are accepted."""
        self._make(min_p=0.0).verify(self.VOCAB_SIZE)
        self._make(min_p=1.0).verify(self.VOCAB_SIZE)

    def test_top_k_zero_raises(self):
        """Test that verify() rejects top_k=0 (must be >=1 or -1 for all)."""
        sp = self._make()
        sp.top_k = 0  # bypass __init__ conversion
        with self.assertRaises(ValueError):
            sp.verify(self.VOCAB_SIZE)

    def test_reserved_uncommitted_output_ids_param_raises(self):
        """__uncommitted_output_ids__ is set by the engine on speculative verify
        and overlap decode rows; a client value (e.g. an int) crashed the
        scheduler."""
        for value in (1, [1, 2], None):
            sp = self._make(custom_params={UNCOMMITTED_OUTPUT_IDS_KEY: value})
            with self.assertRaisesRegex(ValueError, "reserved"):
                sp.verify(self.VOCAB_SIZE)
        self._make(custom_params={"page_token_id": 1}).verify(self.VOCAB_SIZE)

    def test_top_k_negative_raises(self):
        """Test that top_k=-2 is rejected (__init__ only converts -1)."""
        sp = self._make()
        sp.top_k = -2  # bypass __init__ conversion
        with self.assertRaises(ValueError):
            sp.verify(self.VOCAB_SIZE)

    # --- frequency_penalty ---
    def test_frequency_penalty_below_minus_two_raises(self):
        """Test that verify() rejects frequency_penalty < -2.0."""
        sp = self._make(frequency_penalty=-2.1)
        with self.assertRaises(ValueError):
            sp.verify(self.VOCAB_SIZE)

    def test_frequency_penalty_above_two_raises(self):
        """Test that verify() rejects frequency_penalty > 2.0."""
        sp = self._make(frequency_penalty=2.1)
        with self.assertRaises(ValueError):
            sp.verify(self.VOCAB_SIZE)

    def test_frequency_penalty_boundaries_valid(self):
        """Test that both -2.0 and 2.0 are accepted."""
        self._make(frequency_penalty=-2.0).verify(self.VOCAB_SIZE)
        self._make(frequency_penalty=2.0).verify(self.VOCAB_SIZE)

    # --- presence_penalty ---
    def test_presence_penalty_out_of_range_raises(self):
        """Test that verify() rejects presence_penalty outside [-2, 2]."""
        sp = self._make(presence_penalty=2.5)
        with self.assertRaises(ValueError):
            sp.verify(self.VOCAB_SIZE)

    # --- repetition_penalty ---
    def test_repetition_penalty_negative_raises(self):
        """Test that verify() rejects negative repetition_penalty (valid range is (0, 2])."""
        sp = self._make(repetition_penalty=-0.1)
        with self.assertRaises(ValueError):
            sp.verify(self.VOCAB_SIZE)

    def test_repetition_penalty_zero_raises(self):
        """Test that verify() rejects repetition_penalty=0.

        A value of 0 makes the sampling kernel divide logits by 0, producing
        inf/NaN in the probability tensor and crashing every TP rank with a
        device-side assert.
        """
        sp = self._make(repetition_penalty=0.0)
        with self.assertRaises(ValueError):
            sp.verify(self.VOCAB_SIZE)

    def test_repetition_penalty_above_two_raises(self):
        """Test that verify() rejects repetition_penalty > 2.0."""
        sp = self._make(repetition_penalty=2.1)
        with self.assertRaises(ValueError):
            sp.verify(self.VOCAB_SIZE)

    def test_repetition_penalty_boundary_two_valid(self):
        """Test that the upper boundary value 2.0 is accepted."""
        self._make(repetition_penalty=2.0).verify(self.VOCAB_SIZE)

    def test_repetition_penalty_small_positive_valid(self):
        """Test that a small positive repetition_penalty (e.g. 1e-3) is accepted."""
        self._make(repetition_penalty=1e-3).verify(self.VOCAB_SIZE)

    # --- min_new_tokens / max_new_tokens ---
    def test_negative_min_new_tokens_raises(self):
        """Test that verify() rejects negative min_new_tokens."""
        sp = self._make(min_new_tokens=-1)
        with self.assertRaises(ValueError):
            sp.verify(self.VOCAB_SIZE)

    def test_negative_max_new_tokens_raises(self):
        """Test that verify() rejects negative max_new_tokens."""
        sp = self._make(max_new_tokens=-1)
        with self.assertRaises(ValueError):
            sp.verify(self.VOCAB_SIZE)

    def test_min_exceeds_max_new_tokens_raises(self):
        """Test that verify() rejects min_new_tokens > max_new_tokens."""
        sp = self._make(min_new_tokens=100, max_new_tokens=50)
        with self.assertRaises(ValueError):
            sp.verify(self.VOCAB_SIZE)

    def test_min_equals_max_new_tokens_valid(self):
        """Test that min_new_tokens == max_new_tokens is accepted."""
        sp = self._make(min_new_tokens=10, max_new_tokens=10)
        sp.verify(self.VOCAB_SIZE)

    def test_max_new_tokens_none_skips_validation(self):
        """Test that max_new_tokens=None skips the min<=max check."""
        sp = self._make(min_new_tokens=9999, max_new_tokens=None)
        sp.verify(self.VOCAB_SIZE)  # should not raise

    # --- logit_bias ---
    def test_logit_bias_token_exceeds_vocab_raises(self):
        """Test that verify() rejects logit_bias with token_id >= vocab_size."""
        sp = self._make(logit_bias={"99999": 1.0})
        with self.assertRaises(ValueError):
            sp.verify(self.VOCAB_SIZE)

    def test_logit_bias_negative_token_raises(self):
        """Test that verify() rejects logit_bias with negative token_id."""
        sp = self._make(logit_bias={"-1": 1.0})
        with self.assertRaises(ValueError):
            sp.verify(self.VOCAB_SIZE)

    def test_logit_bias_token_id_at_vocab_size_raises(self):
        """The first id past the vocabulary must be rejected, not the last one."""
        with self.assertRaises(ValueError):
            self._make(logit_bias={str(self.VOCAB_SIZE): 1.0}).verify(self.VOCAB_SIZE)

    def test_logit_bias_valid_tokens(self):
        """Test that logit_bias with token_ids within [0, vocab_size) is accepted."""
        sp = self._make(logit_bias={"0": 1.0, "31999": -0.5})
        sp.verify(self.VOCAB_SIZE)

    def test_logit_bias_value_types(self):
        """Non-finite, non-numeric and bool bias values must fail admission."""
        for value in (
            float("nan"),
            float("inf"),
            float("-inf"),
            "abc",
            None,
            True,
            1 << 2000,
            -(1 << 2000),
        ):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "logit_bias"):
                    self._make(logit_bias={"0": value}).verify(self.VOCAB_SIZE)

    def test_logit_bias_outside_openai_range_is_accepted(self):
        """Integer biases and values outside OpenAI's range must remain accepted."""
        self._make(logit_bias={"0": -1e4, "1": 5, "31999": 1e4}).verify(self.VOCAB_SIZE)

    def test_logit_bias_beyond_overflow_bound_is_rejected(self):
        """A bias that overflows after the temperature division must fail admission."""
        for value in (1e39, -1e39, 3e38, 1.1 * LOGIT_BIAS_ABS_MAX):
            with self.subTest(value=value):
                with self.assertRaisesRegex(ValueError, "logit_bias"):
                    self._make(logit_bias={"0": value}).verify(self.VOCAB_SIZE)
        self._make(
            logit_bias={"0": LOGIT_BIAS_ABS_MAX, "1": -LOGIT_BIAS_ABS_MAX}
        ).verify(self.VOCAB_SIZE)

    def test_stop_token_ids_outside_vocab_are_accepted(self):
        """Stop IDs outside the vocab are accepted (they never match), not rejected."""
        for token_id in (-1, self.VOCAB_SIZE, self.VOCAB_SIZE + 1):
            with self.subTest(token_id=token_id):
                self._make(stop_token_ids=[token_id], min_new_tokens=1).verify(
                    self.VOCAB_SIZE
                )

    # --- sampling_seed ---
    def test_sampling_seed_valid(self):
        """Test that None (the default) and the int64 min/max boundaries are accepted."""
        self._make(sampling_seed=None).verify(self.VOCAB_SIZE)
        self._make(sampling_seed=2**63 - 1).verify(self.VOCAB_SIZE)
        self._make(sampling_seed=-(2**63)).verify(self.VOCAB_SIZE)

    def test_sampling_seed_out_of_range_raises(self):
        """Test that verify() rejects a seed outside the int64 range.

        With deterministic inference enabled the seed feeds a torch.int64
        tensor; an out-of-range value raises "Overflow when unpacking long
        long" inside the scheduler and crashes every rank, so it must be
        rejected at admission instead.
        """
        with self.assertRaises(ValueError):
            self._make(sampling_seed=2**63).verify(self.VOCAB_SIZE)
        with self.assertRaises(ValueError):
            self._make(sampling_seed=-(2**63) - 1).verify(self.VOCAB_SIZE)

    def test_sampling_seed_non_int_raises(self):
        """Test that verify() rejects a non-integer seed (e.g. a string)."""
        with self.assertRaises(ValueError):
            self._make(sampling_seed="100").verify(self.VOCAB_SIZE)

    def test_multiple_grammars_raises(self):
        """Reject structural_tag combined with any other grammar constraint.

        Constraint selection is a fixed if/elif chain, so a constraint left out of
        this check is silently dropped with no error to the caller.
        """
        for other in ("json_schema", "regex", "ebnf"):
            with self.subTest(other=other):
                sp = self._make(
                    structural_tag=self.GRAMMAR_VALUES["structural_tag"],
                    **{other: self.GRAMMAR_VALUES[other]},
                )
                with self.assertRaisesRegex(ValueError, "Only one of"):
                    sp.verify(self.VOCAB_SIZE)

    def test_single_grammar_valid(self):
        """Test that each grammar constraint is valid on its own."""
        for grammar, value in self.GRAMMAR_VALUES.items():
            with self.subTest(grammar=grammar):
                self._make(**{grammar: value}).verify(self.VOCAB_SIZE)

    def test_oversized_grammar_raises(self):
        """Default grammar input cap (1 MiB) rejects oversized inputs without
        leaking internal env var names; setting <=0 disables the cap while
        non-string inputs are always rejected."""
        limit = envs.SGLANG_GRAMMAR_MAX_INPUT_BYTES.default
        self.assertEqual(limit, 1 << 20)
        at_limit = "a" * limit
        over_limit = "a" * (limit + 1)
        utf8_over_limit = "é" * (limit // 2 + 1)

        # Default (1 MiB): enforce exact UTF-8 byte cap across all grammar types.
        with envs.SGLANG_GRAMMAR_MAX_INPUT_BYTES.override(limit):
            for grammar in self.GRAMMAR_VALUES:
                with self.subTest(grammar=grammar):
                    self._make(**{grammar: at_limit}).verify(self.VOCAB_SIZE)
                    with self.assertRaisesRegex(
                        ValueError, "exceeds maximum allowed size"
                    ) as ctx:
                        self._make(**{grammar: over_limit}).verify(self.VOCAB_SIZE)
                    self.assertNotIn(
                        "SGLANG_GRAMMAR_MAX_INPUT_BYTES", str(ctx.exception)
                    )
            with self.assertRaisesRegex(
                ValueError, "exceeds maximum allowed size"
            ) as ctx:
                self._make(json_schema=utf8_over_limit).verify(self.VOCAB_SIZE)
            self.assertNotIn("SGLANG_GRAMMAR_MAX_INPUT_BYTES", str(ctx.exception))

        # Disabled (0): large strings are allowed, non-strings are still rejected.
        with envs.SGLANG_GRAMMAR_MAX_INPUT_BYTES.override(0):
            self._make(json_schema=over_limit).verify(self.VOCAB_SIZE)
            for grammar, bad in (
                ("json_schema", True),
                ("regex", 123),
                ("ebnf", ["a"]),
                ("structural_tag", {"a": 1}),
            ):
                with self.subTest(grammar=grammar, bad=bad):
                    with self.assertRaisesRegex(ValueError, "must be a string"):
                        self._make(**{grammar: bad}).verify(self.VOCAB_SIZE)


class TestSamplingParamsNormalize(CustomTestCase):
    def _mock_tokenizer(self, encode_map=None):
        """Create a mock tokenizer that returns predetermined token lists."""
        tokenizer = MagicMock()
        if encode_map:
            tokenizer.encode.side_effect = lambda s, add_special_tokens=False: (
                encode_map.get(s, [1])
            )
        else:
            tokenizer.encode.return_value = [1]  # Default: 1 token
        return tokenizer

    def test_none_stop_strs_becomes_empty_list(self):
        """Test that normalize() converts None stop to empty list with max_len=0."""
        sp = SamplingParams(stop=None)
        sp.normalize(tokenizer=None)
        self.assertEqual(sp.stop_strs, [])
        self.assertEqual(sp.stop_str_max_len, 0)

    def test_string_stop_str_wrapped_in_list(self):
        """Test that normalize() wraps a single stop string into a list."""
        sp = SamplingParams(stop="<|end|>")
        tokenizer = self._mock_tokenizer()
        sp.normalize(tokenizer=tokenizer)
        self.assertEqual(sp.stop_strs, ["<|end|>"])

    def test_list_stop_strs_unchanged(self):
        """Test that normalize() preserves a list of stop strings as-is."""
        sp = SamplingParams(stop=["stop1", "stop2"])
        tokenizer = self._mock_tokenizer()
        sp.normalize(tokenizer=tokenizer)
        self.assertEqual(sp.stop_strs, ["stop1", "stop2"])

    def test_stop_count_limit(self):
        tokenizer = self._mock_tokenizer()
        SamplingParams(stop=["x"] * MAX_STOP_COUNT).normalize(tokenizer)

        with self.assertRaises(ValueError) as cm:
            SamplingParams(stop=["x"] * (MAX_STOP_COUNT + 1)).normalize(tokenizer)
        self.assertEqual(
            str(cm.exception),
            f"at most {MAX_STOP_COUNT} stop strings are allowed, got {MAX_STOP_COUNT + 1}",
        )

    def test_stop_str_max_len_uses_encoded_length(self):
        """Test that max_len is based on encoded token count, not character count."""
        # "ab" encodes to 1 token, "cdef" encodes to 2 tokens
        tokenizer = self._mock_tokenizer(encode_map={"ab": [1], "cdef": [2, 3]})
        sp = SamplingParams(stop=["ab", "cdef"])
        sp.normalize(tokenizer=tokenizer)
        self.assertEqual(sp.stop_str_max_len, 2)  # max token count

    def test_stop_str_max_len_with_tokenizer(self):
        """Test that with a tokenizer, max_len counts encoded token IDs."""
        tokenizer = MagicMock()
        # "hello" encodes to 2 tokens, "world!!" to 3 tokens
        tokenizer.encode.side_effect = lambda s, add_special_tokens=False: {
            "hello": [101, 102],
            "world!!": [201, 202, 203],
        }[s]
        sp = SamplingParams(stop=["hello", "world!!"])
        sp.normalize(tokenizer=tokenizer)
        self.assertEqual(sp.stop_str_max_len, 3)

    def test_none_stop_regex_becomes_empty_list(self):
        """Test that normalize() converts None stop_regex to empty list with max_len=0."""
        sp = SamplingParams(stop_regex=None)
        sp.normalize(tokenizer=None)
        self.assertEqual(sp.stop_regex_strs, [])
        self.assertEqual(sp.stop_regex_max_len, 0)

    def test_string_stop_regex_wrapped_in_list(self):
        """Test that normalize() wraps a single stop_regex string into a list."""
        sp = SamplingParams(stop_regex=r"\d+")
        tokenizer = self._mock_tokenizer()
        sp.normalize(tokenizer=tokenizer)
        self.assertEqual(sp.stop_regex_strs, [r"\d+"])

    def test_stop_regex_max_len_computed(self):
        """Test that bounded regex computes a finite max length."""
        sp = SamplingParams(stop_regex=r"[a-z]{3}")
        tokenizer = self._mock_tokenizer()
        sp.normalize(tokenizer=tokenizer)
        self.assertEqual(sp.stop_regex_max_len, 3)

    def test_stop_regex_count_limit(self):
        tokenizer = self._mock_tokenizer()
        SamplingParams(stop_regex=["x"] * MAX_STOP_REGEX_COUNT).normalize(tokenizer)

        with self.assertRaises(ValueError) as cm:
            SamplingParams(stop_regex=["x"] * (MAX_STOP_REGEX_COUNT + 1)).normalize(
                tokenizer
            )
        self.assertEqual(
            str(cm.exception),
            f"at most {MAX_STOP_REGEX_COUNT} stop_regex patterns are allowed, "
            f"got {MAX_STOP_REGEX_COUNT + 1}",
        )

    def test_stop_regex_byte_length_limit(self):
        tokenizer = self._mock_tokenizer()
        pattern = "é" * (MAX_STOP_REGEX_LEN // 2)
        SamplingParams(stop_regex=pattern).normalize(tokenizer)

        with self.assertRaises(ValueError) as cm:
            SamplingParams(stop_regex=pattern + "a").normalize(tokenizer)
        self.assertEqual(
            str(cm.exception),
            f"stop_regex is {MAX_STOP_REGEX_LEN + 1} bytes, over the "
            f"{MAX_STOP_REGEX_LEN}-byte limit",
        )

    def test_stop_regex_rejects_compounding_backtracking(self):
        """A short stop pattern must not monopolize the scheduler on a no-match tail."""
        patterns = [
            r"(a+)+b",
            r"(?:a+?)+b",
            r"(?:.|.)*Z",
            r"(a|aa)+b",
            r"(?:a*){10}b",
            r"(?:.?){30}Z",
            r"a*a*b",
            r"(a*)a*b",
            r"a+(?:bc|d+)",
            r"(?:a{1,3}){4}b",
        ]
        if sys.version_info >= (3, 11):
            patterns.extend((r"(?>(a+)+b)", r"(?:a+)+\w++"))
        for pattern in patterns:
            with self.subTest(pattern=pattern):
                sp = SamplingParams(stop_regex=pattern)
                with self.assertRaisesRegex(ValueError, "stop_regex"):
                    sp.normalize(self._mock_tokenizer())
                self.assertFalse(sp.is_normalized)

    def test_stop_regex_bounds_repeat_products(self):
        """Nested counts and empty-body repeats share the Rust admission budget."""
        for pattern in (r"a{511}", r"(?:a{7}){73}", r"a{0,511}"):
            with self.subTest(admitted=pattern):
                sp = SamplingParams(stop_regex=pattern)
                sp.normalize(self._mock_tokenizer())
                self.assertTrue(sp.is_normalized)

        for pattern in (
            r"a{512}",
            r"(?:a{16}){32}",
            r"(?:){1048575}x",
            r"a{4294967295}",
        ):
            with self.subTest(rejected=pattern):
                with self.assertRaisesRegex(ValueError, "stop_regex"):
                    SamplingParams(stop_regex=pattern).normalize(self._mock_tokenizer())

    def test_stop_regex_rejects_unanalyzed_constructs(self):
        """Look-around and backreferences must not bypass the repetition checks."""
        for pattern in (
            r"(?=(a+)+b)",
            r"(?!(a+)+b)",
            r"(?<=a)b",
            r"(a+)\1",
            r"(a)?(?(1)b|c)",
        ):
            with self.subTest(pattern=pattern):
                with self.assertRaisesRegex(ValueError, "stop_regex"):
                    SamplingParams(stop_regex=pattern).normalize(self._mock_tokenizer())

    def test_stop_regex_limits_nesting(self):
        """Nested groups are bounded before recursive decode-path compilation."""
        SamplingParams(stop_regex="(" * 64 + "a" + ")" * 64).normalize(
            self._mock_tokenizer()
        )
        with self.assertRaisesRegex(ValueError, "stop_regex"):
            SamplingParams(stop_regex="(" * 65 + "a" + ")" * 65).normalize(
                self._mock_tokenizer()
            )

    def test_stop_regex_admission_preserves_safe_patterns_and_windows(self):
        """Cost checks must keep ordinary stops and their existing scan bounds."""
        cases = [
            (r"[.!?]\s*$", MAX_LEN + 1),
            (r"and|or", 3),
            (r"\d+", MAX_LEN),
            (r"colou?r", 6),
            (r"(?i)[a-z]+", MAX_LEN),
            (r"(?:a|b)+", MAX_LEN),
            (r"[a-f0-9]{40}", 40),
            (r"\d{4}-\d{2}", 7),
            (r"(foo|bar)\d{2}", 5),
            (r"(?P<end>END)", 3),
            (r"\(a\+\)\+b", 6),
            ("(?x)END # (a+)+b", 3),
            ("停止", 2),
            ("", 0),
        ]
        if sys.version_info >= (3, 11):
            cases.extend(((r"(?>END)", MAX_LEN), (r"a++b", MAX_LEN + 1)))
        for pattern, bound in cases:
            with self.subTest(pattern=pattern):
                sp = SamplingParams(stop_regex=pattern)
                sp.normalize(self._mock_tokenizer())
                self.assertEqual(sp.stop_regex_strs, [pattern])
                self.assertEqual(sp.stop_regex_max_len, bound)

    def test_stop_regex_checks_every_pattern_in_a_list(self):
        with self.assertRaisesRegex(ValueError, "stop_regex"):
            SamplingParams(stop_regex=["END", r"(a+)+b"]).normalize(
                self._mock_tokenizer()
            )

    def test_stop_regex_guards_do_not_change_grammar_regex_or_literal_stops(self):
        """Structured-output regex and literal stop strings have different engines."""
        pattern = r"(a+)+b"
        sp = SamplingParams(regex=pattern, stop=pattern)
        sp.normalize(self._mock_tokenizer())
        self.assertEqual(sp.regex, pattern)
        self.assertEqual(sp.stop_strs, [pattern])


class TestSamplingParamsMsgspecStruct(CustomTestCase):
    def test_rust_sampling_schema_stays_in_lockstep(self):
        """Compare Rust fields with the imported Python wire schema."""
        rust_path = (
            Path(__file__).resolve().parents[4]
            / "rust/sglang-server/src/message/sampling.rs"
        )
        source = rust_path.read_text()
        start = source.index("pub struct SamplingParams {")
        # The struct's own closing brace: the first one back at column 0.
        end = source.index("\n}\n", start)
        rust_fields = tuple(
            re.findall(
                r"^\s*pub ([a-z][a-z0-9_]*):",
                source[start:end],
                re.MULTILINE,
            )
        )

        self.assertEqual(SamplingParams.__struct_fields__, rust_fields)

    def test_copy_remains_mutable_and_independent(self):
        sp = SamplingParams(max_new_tokens=8, custom_params={"a": 1})

        copied = copy.copy(sp)
        copied.max_new_tokens = 16
        copied.custom_params = {"b": 2}

        self.assertEqual(sp.max_new_tokens, 8)
        self.assertEqual(sp.custom_params, {"a": 1})
        self.assertEqual(copied.max_new_tokens, 16)
        self.assertEqual(copied.custom_params, {"b": 2})

    def test_none_values_still_use_constructor_defaults(self):
        sp = SamplingParams(
            temperature=None,
            top_p=None,
            top_k=None,
            min_p=None,
            frequency_penalty=None,
            presence_penalty=None,
            repetition_penalty=None,
            min_new_tokens=None,
            n=None,
            ignore_eos=None,
            skip_special_tokens=None,
            spaces_between_special_tokens=None,
            no_stop_trim=None,
        )

        self.assertEqual(sp.temperature, 1.0)
        self.assertEqual(sp.top_p, 1.0)
        self.assertEqual(sp.top_k, TOP_K_ALL)
        self.assertEqual(sp.min_p, 0.0)
        self.assertEqual(sp.frequency_penalty, 0.0)
        self.assertEqual(sp.presence_penalty, 0.0)
        self.assertEqual(sp.repetition_penalty, 1.0)
        self.assertEqual(sp.min_new_tokens, 0)
        self.assertEqual(sp.n, 1)
        self.assertFalse(sp.ignore_eos)
        self.assertTrue(sp.skip_special_tokens)
        self.assertTrue(sp.spaces_between_special_tokens)
        self.assertFalse(sp.no_stop_trim)

    def test_msgpack_round_trip_preserves_normalized_state(self):
        tokenizer = MagicMock()
        tokenizer.encode.side_effect = lambda s, add_special_tokens=False: {
            "hello": [101, 102],
            "world": [201],
        }[s]
        sp = SamplingParams(
            stop=["hello", "world"],
            stop_regex=r"[a-z]{3}",
            stop_token_ids=[1, 2],
            temperature=0.5,
        )
        sp.normalize(tokenizer)

        encoder = msgspec.msgpack.Encoder()
        decoder = msgspec.msgpack.Decoder(SamplingParams)
        rebuilt = decoder.decode(encoder.encode(sp))

        self.assertIsInstance(rebuilt, SamplingParams)
        self.assertTrue(rebuilt.is_normalized)
        self.assertEqual(rebuilt.stop_strs, ["hello", "world"])
        self.assertEqual(rebuilt.stop_str_max_len, 2)
        self.assertEqual(rebuilt.stop_regex_strs, [r"[a-z]{3}"])
        self.assertEqual(rebuilt.stop_regex_max_len, 3)
        self.assertEqual(rebuilt.stop_token_ids, {1, 2})
        self.assertEqual(rebuilt.temperature, 0.5)


class TestRegexMaxLength(CustomTestCase):
    def test_literal_string(self):
        """Test that plain string 'abc' gives max length 3."""
        self.assertEqual(get_max_seq_length("abc"), 3)

    def test_character_class(self):
        """Test that character class '[a-z]' gives max length 1."""
        self.assertEqual(get_max_seq_length("[a-z]"), 1)

    def test_dot_any(self):
        """Test that dot wildcard '.' gives max length 1."""
        self.assertEqual(get_max_seq_length("."), 1)

    def test_unbounded_star(self):
        """Test that 'a*' (zero or more, no upper bound) returns MAX_LEN."""
        result = get_max_seq_length("a*")
        self.assertEqual(result, MAX_LEN)

    def test_bounded_repeat(self):
        """Test that exact repeat 'a{5}' gives max length 5."""
        self.assertEqual(get_max_seq_length("a{5}"), 5)

    def test_bounded_range_repeat(self):
        """Test that range repeat 'a{2,4}' uses upper bound, giving max length 4."""
        self.assertEqual(get_max_seq_length("a{2,4}"), 4)

    def test_branch_takes_max(self):
        """Test that alternation 'abc|de' takes the longer branch: max(3, 2) = 3."""
        self.assertEqual(get_max_seq_length("abc|de"), 3)

    def test_subpattern_group(self):
        """Test that capturing group '(abc)' gives max length 3 from inner content."""
        self.assertEqual(get_max_seq_length("(abc)"), 3)

    def test_zero_width_assertions_ignored(self):
        """Test that anchors ^ and $ in '^abc$' add 0, giving max length 3."""
        self.assertEqual(get_max_seq_length("^abc$"), 3)

    def test_complex_pattern(self):
        """Test combined pattern '(foo|bar)\\d{2}': branch(3) + repeat(2) = 5."""
        self.assertEqual(get_max_seq_length(r"(foo|bar)\d{2}"), 5)

    def test_nested_groups(self):
        """Test that nested groups '((ab))' correctly recurse to give max length 2."""
        self.assertEqual(get_max_seq_length("((ab))"), 2)

    def test_question_mark_optional(self):
        """Test that optional 'a?' (equivalent to a{0,1}) gives max length 1."""
        self.assertEqual(get_max_seq_length("a?"), 1)

    def test_mixed_unbounded_and_bounded(self):
        """Test that 'ab+c{3}' gives >= MAX_LEN because b+ is unbounded."""
        result = get_max_seq_length("ab+c{3}")
        self.assertGreaterEqual(result, MAX_LEN)

    def test_empty_regex(self):
        """Test that empty regex gives max length 0 (no tokens to match)."""
        self.assertEqual(get_max_seq_length(""), 0)

    def test_lookahead_triggers_unhandled_token(self):
        """Test that lookahead (?=a) hits the unhandled-token fallback (MAX_LEN)."""
        result = get_max_seq_length("(?=a)b")
        self.assertGreaterEqual(result, MAX_LEN)


class TestForSample(CustomTestCase):
    def test_samples_get_distinct_seeds_that_match_rust(self):
        """Sample 0 keeps the seed; the others match Rust's for_sample
        (`seeds_for_samples_match_python`)."""
        sp = SamplingParams(sampling_seed=42)
        self.assertEqual(sp.for_sample(0).sampling_seed, 42)
        self.assertEqual(sp.for_sample(1).sampling_seed, -7046029254386353089)
        self.assertEqual(sp.for_sample(2).sampling_seed, 4354685564936845396)


if __name__ == "__main__":
    unittest.main()
