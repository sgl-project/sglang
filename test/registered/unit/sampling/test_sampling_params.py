"""SamplingParams normalization, admission bounds, ReDoS guards, and Python/Rust wire parity."""

from sglang.test.ci.ci_register import register_cpu_ci, register_xpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")
register_cpu_ci(est_time=8, suite="extra-test-cpu-intel")
register_xpu_ci(est_time=10, suite="extra-test-1-gpu-xpu")

import copy
import re
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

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


def _tokenizer(encode_map=None):
    return SimpleNamespace(
        encode=lambda s, add_special_tokens=False: (encode_map or {}).get(s, [1])
    )


class TestSamplingParamsInit(CustomTestCase):
    def test_temperature_greedy_threshold(self):
        for temp in (0.0, 1e-7):
            with self.subTest(temp=temp):
                sp = SamplingParams(temperature=temp)
                self.assertEqual((sp.temperature, sp.top_k), (1.0, 1))

        # Strict < 1e-6: 1e-6 stays non-greedy; negative is left for verify() to reject.
        at_eps = SamplingParams(temperature=1e-6)
        self.assertEqual((at_eps.temperature, at_eps.top_k), (1e-6, TOP_K_ALL))
        self.assertEqual(SamplingParams(temperature=-1.0).temperature, -1.0)

    def test_top_k_normalization_and_int32_cap(self):
        self.assertEqual(SamplingParams(top_k=-1).top_k, TOP_K_ALL)
        self.assertEqual(SamplingParams(top_k=50).top_k, 50)
        for top_k in (TOP_K_ALL + 1, 2**31, 2**63):
            with self.subTest(top_k=top_k):
                sp = SamplingParams(top_k=top_k)
                self.assertEqual(sp.top_k, TOP_K_ALL)
                sp.verify(32000)

    def test_stop_token_ids_normalization(self):
        sp = SamplingParams(stop_token_ids=[1, 2, 3])
        self.assertIsInstance(sp.stop_token_ids, set)
        self.assertEqual(sp.stop_token_ids, {1, 2, 3})
        self.assertIsNone(SamplingParams(stop_token_ids=None).stop_token_ids)
        self.assertIsNone(SamplingParams(stop_token_ids=[]).stop_token_ids)

    def test_empty_grammar_constraint_becomes_none(self):
        """An empty grammar string means unset; leaving it as "" confuses
        downstream is-not-None checks."""
        for field in ("json_schema", "regex", "ebnf", "structural_tag"):
            with self.subTest(field=field):
                self.assertIsNone(getattr(SamplingParams(**{field: ""}), field))


class TestSamplingParamsVerify(CustomTestCase):
    VOCAB_SIZE = 32000
    GRAMMAR_VALUES = {
        "json_schema": '{"type":"object"}',
        "regex": "abc",
        "ebnf": 'root ::= "abc"',
        "structural_tag": '{"structures":[],"triggers":[]}',
    }

    def _make(self, **kwargs):
        defaults = dict(temperature=1.0, top_p=1.0, top_k=10, min_p=0.0)
        defaults.update(kwargs)
        return SamplingParams(**defaults)

    def test_scalar_param_bounds(self):
        valid_cases = (
            {},
            {"top_p": 0.01},
            {"top_p": 1.0},
            {"min_p": 0.0},
            {"min_p": 1.0},
            {"frequency_penalty": -2.0},
            {"frequency_penalty": 2.0},
            {"repetition_penalty": 1e-3},
            {"repetition_penalty": 2.0},
            {"min_new_tokens": 10, "max_new_tokens": 10},
            {"min_new_tokens": 9999, "max_new_tokens": None},
        )
        for kwargs in valid_cases:
            with self.subTest(valid=kwargs):
                self._make(**kwargs).verify(self.VOCAB_SIZE)

        invalid_cases = (
            {"temperature": -0.5},
            {"temperature": float("nan")},
            {"temperature": float("inf")},
            {"top_p": -0.5},
            {"top_p": 0.0},
            {"top_p": 1.1},
            {"min_p": -0.1},
            {"min_p": 1.01},
            {"frequency_penalty": -2.1},
            {"frequency_penalty": 2.1},
            {"presence_penalty": 2.5},
            {"repetition_penalty": -0.1},
            {"repetition_penalty": 0.0},
            {"repetition_penalty": 2.1},
            {"min_new_tokens": -1},
            {"max_new_tokens": -1},
            {"min_new_tokens": 100, "max_new_tokens": 50},
        )
        for kwargs in invalid_cases:
            with self.subTest(invalid=kwargs), self.assertRaises(ValueError):
                self._make(**kwargs).verify(self.VOCAB_SIZE)

        for bad_top_k in (0, -2):
            with self.subTest(top_k=bad_top_k), self.assertRaises(ValueError):
                sp = self._make()
                sp.top_k = bad_top_k
                sp.verify(self.VOCAB_SIZE)

    def test_n_bounds(self):
        """Native n is bounded by SGLANG_MAX_BATCH_REQS_PER_HTTP_REQ, not OpenAI's."""
        with envs.SGLANG_MAX_BATCH_REQS_PER_HTTP_REQ.override(4096):
            for value in (-1, 0, 4097, "2"):
                with (
                    self.subTest(value=value),
                    self.assertRaisesRegex(ValueError, "n must be"),
                ):
                    self._make(n=value).verify(self.VOCAB_SIZE)

            for value in (1, OPENAI_MAX_N + 1, 4096):
                self._make(n=value).verify(self.VOCAB_SIZE)

        with envs.SGLANG_MAX_BATCH_REQS_PER_HTTP_REQ.override(8192):
            self._make(n=8192).verify(self.VOCAB_SIZE)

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

        for value in (
            [1],
            "x",
            7,
            True,
            {"a": {"b": {"c": 1}}},
            {"a": [[1]]},
            {"a": [{"b": 1}]},
        ):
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

    def test_reserved_uncommitted_output_ids_param_raises(self):
        """__uncommitted_output_ids__ is set by the engine on speculative verify
        and overlap decode rows; a client value must be rejected at admission."""
        for value in (1, [1, 2], None):
            sp = self._make(custom_params={UNCOMMITTED_OUTPUT_IDS_KEY: value})
            with self.assertRaisesRegex(ValueError, "reserved"):
                sp.verify(self.VOCAB_SIZE)
        self._make(custom_params={"page_token_id": 1}).verify(self.VOCAB_SIZE)

    def test_logit_bias_validation(self):
        self._make(logit_bias={"0": 1.0, "31999": -0.5}).verify(self.VOCAB_SIZE)
        self._make(logit_bias={"0": -1e4, "1": 5, "31999": 1e4}).verify(self.VOCAB_SIZE)
        self._make(
            logit_bias={"0": LOGIT_BIAS_ABS_MAX, "1": -LOGIT_BIAS_ABS_MAX}
        ).verify(self.VOCAB_SIZE)

        for bad_token in ("-1", str(self.VOCAB_SIZE), "99999"):
            with self.subTest(bad_token=bad_token), self.assertRaises(ValueError):
                self._make(logit_bias={bad_token: 1.0}).verify(self.VOCAB_SIZE)

        for bad_value in (
            float("nan"),
            float("inf"),
            float("-inf"),
            "abc",
            None,
            True,
            1 << 2000,
            -(1 << 2000),
            1e39,
            -1e39,
            3e38,
            1.1 * LOGIT_BIAS_ABS_MAX,
        ):
            with (
                self.subTest(bad_value=bad_value),
                self.assertRaisesRegex(ValueError, "logit_bias"),
            ):
                self._make(logit_bias={"0": bad_value}).verify(self.VOCAB_SIZE)

    def test_stop_token_ids_outside_vocab_are_accepted(self):
        """Stop IDs outside the vocab are accepted (they never match), not rejected."""
        for token_id in (-1, self.VOCAB_SIZE, self.VOCAB_SIZE + 1):
            with self.subTest(token_id=token_id):
                self._make(stop_token_ids=[token_id], min_new_tokens=1).verify(
                    self.VOCAB_SIZE
                )

    def test_sampling_seed_bounds(self):
        """Seeds must fit in int64; out-of-range values would overflow in the scheduler."""
        for valid in (None, -(2**63), 2**63 - 1):
            self._make(sampling_seed=valid).verify(self.VOCAB_SIZE)
        for invalid in (2**63, -(2**63) - 1, "100"):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                self._make(sampling_seed=invalid).verify(self.VOCAB_SIZE)

    def test_grammar_exclusivity(self):
        """Each grammar constraint is valid alone; combining structural_tag with
        another raises instead of silently dropping one."""
        for grammar, value in self.GRAMMAR_VALUES.items():
            with self.subTest(single=grammar):
                self._make(**{grammar: value}).verify(self.VOCAB_SIZE)
        for other in ("json_schema", "regex", "ebnf"):
            with (
                self.subTest(other=other),
                self.assertRaisesRegex(ValueError, "Only one of"),
            ):
                self._make(
                    structural_tag=self.GRAMMAR_VALUES["structural_tag"],
                    **{other: self.GRAMMAR_VALUES[other]},
                ).verify(self.VOCAB_SIZE)

    # --- Issue #41466: Type checking and overflow tests ---
    def test_max_new_tokens_rejects_non_integer(self):
        """max_new_tokens must be an integer, not float, bool or str (Issue #41466)."""
        invalid_values = [1.5, True, False, "100", [100]]
        for val in invalid_values:
            with self.subTest(val=val):
                sp = self._make(max_new_tokens=val)
                with self.assertRaises(ValueError):
                    sp.verify(self.VOCAB_SIZE)

    def test_beam_width_rejects_non_integer(self):
        """beam_width must be an integer >= 1, not float or bool (Issue #41466)."""
        invalid_values = [1.5, True, False, "2", 0, -1]
        for val in invalid_values:
            with self.subTest(val=val):
                sp = self._make(beam_width=val)
                with self.assertRaises(ValueError):
                    sp.verify(self.VOCAB_SIZE)

    def test_grammar_fields_reject_non_string(self):
        """Grammar fields (regex, json_schema, ebnf, structural_tag) must be strings (Issue #41466)."""
        for field in ("regex", "json_schema", "ebnf", "structural_tag"):
            for invalid_val in (["a"], {"type": "object"}, 123, True):
                with self.subTest(field=field, val=invalid_val):
                    sp = self._make(**{field: invalid_val})
                    with self.assertRaises(ValueError):
                        sp.verify(self.VOCAB_SIZE)

    def test_skip_special_tokens_rejects_non_boolean(self):
        """skip_special_tokens must be a bool, not str, int, or float (Issue #41466)."""
        invalid_values = ["false", "true", 0, 1, 1.5, []]
        for val in invalid_values:
            with self.subTest(val=val):
                sp = self._make(skip_special_tokens=val)
                with self.assertRaises(ValueError):
                    sp.verify(self.VOCAB_SIZE)

    def test_top_k_rejects_overflow_and_non_integer(self):
        """top_k must be an int within signed 32-bit range, rejecting 2**31, float, bool (Issue #41466)."""
        invalid_values = [2**31, 2**31 + 1, 1.5, True, False, "10"]
        for val in invalid_values:
            with self.subTest(val=val):
                sp = self._make(top_k=val)
                with self.assertRaises(ValueError):
                    sp.verify(self.VOCAB_SIZE)


class TestSamplingParamsNormalize(CustomTestCase):
    def test_stop_str_and_regex_normalization(self):
        sp = SamplingParams(stop=None, stop_regex=None)
        sp.normalize(tokenizer=None)
        self.assertEqual(
            (
                sp.stop_strs,
                sp.stop_str_max_len,
                sp.stop_regex_strs,
                sp.stop_regex_max_len,
            ),
            ([], 0, [], 0),
        )

        tokenizer = _tokenizer({"hello": [101, 102], "world!!": [201, 202, 203]})
        sp = SamplingParams(stop="<|end|>", stop_regex=r"[a-z]{3}")
        sp.normalize(tokenizer=tokenizer)
        self.assertEqual(
            (sp.stop_strs, sp.stop_regex_strs, sp.stop_regex_max_len),
            (["<|end|>"], [r"[a-z]{3}"], 3),
        )

        sp = SamplingParams(stop=["hello", "world!!"])
        sp.normalize(tokenizer=tokenizer)
        self.assertEqual((sp.stop_strs, sp.stop_str_max_len), (["hello", "world!!"], 3))

    def test_stop_count_byte_length_and_nesting_limits(self):
        tokenizer = _tokenizer()

        SamplingParams(stop=["x"] * MAX_STOP_COUNT).normalize(tokenizer)
        with self.assertRaises(ValueError) as cm:
            SamplingParams(stop=["x"] * (MAX_STOP_COUNT + 1)).normalize(tokenizer)
        self.assertEqual(
            str(cm.exception),
            f"at most {MAX_STOP_COUNT} stop strings are allowed, got {MAX_STOP_COUNT + 1}",
        )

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

        utf8_pattern = "\u00e9" * (MAX_STOP_REGEX_LEN // 2)
        SamplingParams(stop_regex=utf8_pattern).normalize(tokenizer)
        with self.assertRaises(ValueError) as cm:
            SamplingParams(stop_regex=utf8_pattern + "a").normalize(tokenizer)
        self.assertEqual(
            str(cm.exception),
            f"stop_regex is {MAX_STOP_REGEX_LEN + 1} bytes, over the "
            f"{MAX_STOP_REGEX_LEN}-byte limit",
        )

        SamplingParams(stop_regex="(" * 64 + "a" + ")" * 64).normalize(tokenizer)
        with self.assertRaisesRegex(ValueError, "stop_regex"):
            SamplingParams(stop_regex="(" * 65 + "a" + ")" * 65).normalize(tokenizer)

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
                    sp.normalize(_tokenizer())
                self.assertFalse(sp.is_normalized)

        with self.assertRaisesRegex(ValueError, "stop_regex"):
            SamplingParams(stop_regex=["END", r"(a+)+b"]).normalize(_tokenizer())

    def test_stop_regex_bounds_repeat_products(self):
        """Nested counts and empty-body repeats share the Rust admission budget."""
        for pattern in (r"a{511}", r"(?:a{7}){73}", r"a{0,511}"):
            with self.subTest(admitted=pattern):
                sp = SamplingParams(stop_regex=pattern)
                sp.normalize(_tokenizer())
                self.assertTrue(sp.is_normalized)

        for pattern in (
            r"a{512}",
            r"(?:a{16}){32}",
            r"(?:){1048575}x",
            r"a{4294967295}",
        ):
            with self.subTest(rejected=pattern):
                with self.assertRaisesRegex(ValueError, "stop_regex"):
                    SamplingParams(stop_regex=pattern).normalize(_tokenizer())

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
                    SamplingParams(stop_regex=pattern).normalize(_tokenizer())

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
            ("\u505c\u6b62", 2),
            ("", 0),
        ]
        if sys.version_info >= (3, 11):
            cases.extend(((r"(?>END)", MAX_LEN), (r"a++b", MAX_LEN + 1)))
        for pattern, bound in cases:
            with self.subTest(pattern=pattern):
                sp = SamplingParams(stop_regex=pattern)
                sp.normalize(_tokenizer())
                self.assertEqual(sp.stop_regex_strs, [pattern])
                self.assertEqual(sp.stop_regex_max_len, bound)

    def test_stop_regex_guards_do_not_change_grammar_regex_or_literal_stops(self):
        """Structured-output regex and literal stop strings have different engines."""
        pattern = r"(a+)+b"
        sp = SamplingParams(regex=pattern, stop=pattern)
        sp.normalize(_tokenizer())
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
        self.assertEqual((sp.max_new_tokens, sp.custom_params), (8, {"a": 1}))
        self.assertEqual((copied.max_new_tokens, copied.custom_params), (16, {"b": 2}))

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
        self.assertEqual(
            (
                sp.temperature,
                sp.top_p,
                sp.top_k,
                sp.min_p,
                sp.frequency_penalty,
                sp.presence_penalty,
                sp.repetition_penalty,
                sp.min_new_tokens,
                sp.n,
                sp.ignore_eos,
                sp.skip_special_tokens,
                sp.spaces_between_special_tokens,
                sp.no_stop_trim,
            ),
            (1.0, 1.0, TOP_K_ALL, 0.0, 0.0, 0.0, 1.0, 0, 1, False, True, True, False),
        )

    def test_msgpack_round_trip_preserves_normalized_state(self):
        tokenizer = _tokenizer({"hello": [101, 102], "world": [201]})
        sp = SamplingParams(
            stop=["hello", "world"],
            stop_regex=r"[a-z]{3}",
            stop_token_ids=[1, 2],
            temperature=0.5,
        )
        sp.normalize(tokenizer)

        rebuilt = msgspec.msgpack.decode(
            msgspec.msgpack.encode(sp), type=SamplingParams
        )
        self.assertIsInstance(rebuilt, SamplingParams)
        self.assertTrue(rebuilt.is_normalized)
        self.assertEqual(rebuilt.stop_strs, ["hello", "world"])
        self.assertEqual(rebuilt.stop_str_max_len, 2)
        self.assertEqual(rebuilt.stop_regex_strs, [r"[a-z]{3}"])
        self.assertEqual(rebuilt.stop_regex_max_len, 3)
        self.assertEqual(rebuilt.stop_token_ids, {1, 2})
        self.assertEqual(rebuilt.temperature, 0.5)


class TestRegexMaxLength(CustomTestCase):
    def test_get_max_seq_length(self):
        exact_cases = (
            ("", 0),
            ("abc", 3),
            ("[a-z]", 1),
            (".", 1),
            ("a?", 1),
            ("a{5}", 5),
            ("a{2,4}", 4),
            ("abc|de", 3),
            ("(abc)", 3),
            ("((ab))", 2),
            ("^abc$", 3),
            (r"(foo|bar)\d{2}", 5),
            ("a*", MAX_LEN),
        )
        for pattern, expected in exact_cases:
            with self.subTest(pattern=pattern):
                self.assertEqual(get_max_seq_length(pattern), expected)

        for unbounded in ("ab+c{3}", "(?=a)b"):
            with self.subTest(unbounded=unbounded):
                self.assertGreaterEqual(get_max_seq_length(unbounded), MAX_LEN)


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
