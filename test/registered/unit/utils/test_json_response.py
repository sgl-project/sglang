import collections
import dataclasses
import datetime
import json
import sys
import types
import unittest
import uuid
from enum import Enum, IntEnum
from unittest import mock

import meteorjson
import numpy as np
from fastapi import FastAPI
from fastapi.encoders import jsonable_encoder
from fastapi.responses import JSONResponse
from fastapi.testclient import TestClient

from sglang.srt.entrypoints.openai.protocol import (
    ChatCompletionResponse,
    ChatCompletionResponseChoice,
    ChatCompletionTokenLogprob,
    ChatMessage,
    ChoiceLogprobs,
    JsonSchemaResponseFormat,
    TopLogprob,
    UsageInfo,
)
from sglang.srt.utils import json_response
from sglang.srt.utils.json_response import (
    ORJSONResponse,
    SGLangORJSONResponse,
    dumps_json,
    loads_fast_json,
    loads_strict_json,
    model_json_response,
    orjson_import_is_safe,
    orjson_response,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="base-a-test-cpu")
register_cpu_ci(est_time=5, suite="extra-test-cpu-intel")


class TestJSONResponseUtils(unittest.TestCase):
    def test_dumps_json_maps_non_finite_values_to_null(self):
        payload = {
            "neg_inf": float("-inf"),
            "pos_inf": float("inf"),
            "nan": float("nan"),
        }
        parsed = meteorjson.loads(dumps_json(payload))

        self.assertIsNone(parsed["neg_inf"])
        self.assertIsNone(parsed["pos_inf"])
        self.assertIsNone(parsed["nan"])

    def test_dumps_json_supports_numpy_and_non_string_keys(self):
        payload = {
            1: np.array([1, 2, 3], dtype=np.int64),
            "scalar": np.float32(1.5),
        }
        parsed = meteorjson.loads(dumps_json(payload))

        self.assertEqual(parsed["1"], [1, 2, 3])
        self.assertAlmostEqual(parsed["scalar"], 1.5)

    def test_orjson_response_uses_expected_media_type(self):
        response = orjson_response({"value": float("-inf")}, status_code=201)
        parsed = meteorjson.loads(response.body)

        self.assertEqual(response.status_code, 201)
        self.assertEqual(response.media_type, "application/json")
        self.assertIsNone(parsed["value"])

    def test_sglang_orjson_response_serializes_with_shared_options(self):
        response = SGLangORJSONResponse(content={"value": float("-inf")})
        parsed = meteorjson.loads(response.body)

        self.assertIsNone(parsed["value"])

    def test_orjson_response_renders_through_meteorjson(self):
        """The stand-in for FastAPI's ORJSONResponse, which calls orjson."""
        with mock.patch.object(
            json_response, "dumps_json", wraps=json_response.dumps_json
        ) as dumps:
            response = ORJSONResponse(
                content={1: np.float32(1.5), "value": float("-inf")}, status_code=400
            )

        dumps.assert_called_once()
        self.assertIsInstance(response, JSONResponse)
        self.assertEqual(response.status_code, 400)
        self.assertEqual(response.media_type, "application/json")
        self.assertEqual(meteorjson.loads(response.body), {"1": 1.5, "value": None})

    def test_loads_strict_and_fast_json_preserve_integers_beyond_64_bits(self):
        big_ints = [
            (1 << 64) - 1,
            1 << 64,
            -(1 << 63),
            -(1 << 63) - 1,
            10**20,
            123456789012345678901234567890,
            10**309,
            -(10**309),
        ]
        for value in big_ints:
            raw_str = f'{{"nested": [{value}], "float": 1e20}}'
            for loader in (loads_strict_json, loads_fast_json):
                for raw in (raw_str, raw_str.encode("utf-8")):
                    with self.subTest(
                        loader=loader.__name__, raw_type=type(raw), value=value
                    ):
                        parsed = loader(raw)
                        self.assertIs(type(parsed["nested"][0]), int)
                        self.assertEqual(parsed["nested"][0], value)
                        self.assertIs(type(parsed["float"]), float)
                        self.assertEqual(parsed["float"], 1e20)

    def test_loads_strict_and_fast_json_reject_nonfinite_and_invalid_inputs(self):
        deep_unclosed = '{"a": ' + "[" * 200_000
        deep_closed = "[" * 200_000 + "]" * 200_000
        invalid_payloads = [
            b"NaN",
            b"Infinity",
            b"-Infinity",
            b'{"x": 1e400}',
            b'{"x": -1e400}',
            b'{"x": ' + b"9" * 4301 + b"}",
            b"\xff",
            b"{bad",
            r'{"city":"\ud800"}',
            rb'{"nested":[{"\udfff":1}]}',
            deep_unclosed,
            deep_unclosed.encode("utf-8"),
            deep_closed,
            deep_closed.encode("utf-8"),
        ]
        for loader in (loads_strict_json, loads_fast_json):
            for raw in invalid_payloads:
                with self.subTest(loader=loader.__name__, raw=raw[:32]):
                    with self.assertRaises(json.JSONDecodeError):
                        loader(raw)

    def test_loads_strict_json_accepts_surrogate_pair(self):
        self.assertEqual(loads_strict_json(r'"\ud83d\ude00"'), "\U0001f600")

    def test_loads_strict_json_converts_recursion_error_to_json_decode_error(self):
        with mock.patch.object(
            json_response.json,
            "loads",
            side_effect=RecursionError("maximum recursion depth exceeded"),
        ):
            with self.assertRaises(json.JSONDecodeError):
                loads_strict_json('{"a": [[[]]]}')

    def test_dumps_json_preserves_integers_beyond_64_bits(self):
        class _Mode(Enum):
            FAST = "fast"

        @dataclasses.dataclass
        class _Box:
            big: int

        big_pos = 18446744073709551616
        big_neg = -9223372036854775809
        payload = {
            1: np.array([1, 2], dtype=np.int64),
            "big_pos": big_pos,
            "big_neg": big_neg,
            "nan": float("nan"),
            "inf": float("inf"),
            "mode": _Mode.FAST,
            "box": _Box(big=10**30),
            "ts": datetime.date(2026, 1, 2),
        }
        rendered = dumps_json(payload)
        parsed = loads_strict_json(rendered)

        self.assertEqual(parsed["1"], [1, 2])
        self.assertIs(type(parsed["big_pos"]), int)
        self.assertEqual(parsed["big_pos"], big_pos)
        self.assertIs(type(parsed["big_neg"]), int)
        self.assertEqual(parsed["big_neg"], big_neg)
        self.assertIsNone(parsed["nan"])
        self.assertIsNone(parsed["inf"])
        self.assertEqual(parsed["mode"], "fast")
        self.assertEqual(parsed["box"], {"big": 10**30})
        self.assertEqual(parsed["ts"], "2026-01-02")

    def test_dumps_json_bigint_fallback_non_string_key_parity(self):
        class _Mode(Enum):
            FAST = "fast"

        class _BoolEnum(Enum):
            TRUE = True
            FALSE = False

        class _NoneEnum(Enum):
            EMPTY = None

        class _NumEnum(IntEnum):
            SEVEN = 7

        class _BigEnum(Enum):
            BIG = 1 << 64

        class _IntSub(int):
            pass

        big = 1 << 64
        # Every key type supported by meteorjson's OPT_NON_STR_KEYS must spell
        # identically whether a sibling value stays in 64-bit range or crosses it.
        parity_cases = [
            (
                "scalars_and_stdlib_types",
                {
                    True: "bool_true",
                    False: "bool_false",
                    None: "none_val",
                    2: "pos_int",
                    -7: "neg_int",
                    1.5: "float_val",
                    1e-5: "small_float",
                    _Mode.FAST: "enum_str",
                    datetime.date(2026, 1, 2): "date_val",
                    datetime.datetime(2026, 1, 2, 3, 4, 5): "datetime_val",
                    datetime.time(3, 4, 5): "time_val",
                    uuid.UUID("12345678-1234-5678-1234-567812345678"): "uuid_val",
                },
            ),
            ("nan_key", {float("nan"): "nan_key"}),
            ("inf_key", {float("inf"): "inf_key"}),
            ("bool_enum_keys", {_BoolEnum.TRUE: "t", _BoolEnum.FALSE: "f"}),
            ("none_enum_key", {_NoneEnum.EMPTY: "empty"}),
            ("int_enum_and_sub", {_NumEnum.SEVEN: "seven", _IntSub(9): "nine"}),
            (
                "dict_subclass",
                collections.OrderedDict([(True, "t"), (False, "f"), (None, "n")]),
            ),
        ]
        for name, base in parity_cases:
            with self.subTest(case=name):
                in_range = type(base)(base)
                in_range["n"] = 1
                out_of_range = type(base)(base)
                out_of_range["n"] = big

                expected = loads_strict_json(dumps_json(in_range))
                actual = loads_strict_json(dumps_json(out_of_range))
                expected["n"] = big
                self.assertEqual(actual, expected)
                self.assertEqual(list(actual.keys()), list(expected.keys()))

        # Big-int dict keys (plain int, int subclass, and Enum) also serialize cleanly.
        for key, expected_key in (
            (big, str(big)),
            (-(1 << 63) - 1, str(-(1 << 63) - 1)),
            (_IntSub(big), str(big)),
            (_BigEnum.BIG, str(big)),
        ):
            with self.subTest(bigint_key=repr(key)):
                parsed = loads_strict_json(dumps_json({key: "ok", True: "t"}))
                self.assertEqual(parsed, {expected_key: "ok", "true": "t"})

        # Unsupported non-string keys still raise JSONEncodeError on fallback.
        with self.assertRaises(meteorjson.JSONEncodeError):
            dumps_json({"big": big, (1, 2): "bad"})

    def test_orjson_route_preserves_bigints_and_400s_on_nonfinite_numbers(self):
        from sglang.srt.entrypoints import http_server

        app = FastAPI()
        app.router.route_class = http_server.ORJSONRoute
        app.exception_handlers.update(http_server.app.exception_handlers)

        @app.post("/echo")
        async def echo(body: dict):
            return ORJSONResponse(
                {"value": body["n"], "type": type(body["n"]).__name__}
            )

        with TestClient(app) as client:
            resp = client.post(
                "/echo",
                content=b'{"n": 18446744073709551616}',
                headers={"content-type": "application/json"},
            )
            self.assertEqual(resp.status_code, 200)
            self.assertEqual(
                loads_strict_json(resp.content),
                {"value": 18446744073709551616, "type": "int"},
            )

            huge = b'{"n": ' + b"9" * 400 + b"}"
            resp_huge = client.post(
                "/echo",
                content=huge,
                headers={"content-type": "application/json"},
            )
            self.assertEqual(resp_huge.status_code, 200)
            self.assertEqual(
                loads_strict_json(resp_huge.content)["value"], int("9" * 400)
            )

            for bad in (
                b'{"n": NaN}',
                b'{"n": Infinity}',
                b'{"n": 1e400}',
                b'{"n": ' + b"9" * 4301 + b"}",
            ):
                with self.subTest(bad=bad[:32]):
                    bad_resp = client.post(
                        "/echo",
                        content=bad,
                        headers={"content-type": "application/json"},
                    )
                    self.assertEqual(bad_resp.status_code, 400, bad_resp.text)


class TestOrjsonImportIsSafe(unittest.TestCase):
    """What another library's ``import orjson`` would get in this process."""

    def test_safe_when_orjson_is_not_installed(self):
        with mock.patch.dict(sys.modules, {"orjson": None}):
            self.assertTrue(orjson_import_is_safe())

    def test_safe_when_the_extra_redirects_it_to_meteorjson(self):
        with mock.patch.dict(sys.modules, {"orjson": meteorjson}):
            self.assertTrue(orjson_import_is_safe())

    def test_unsafe_when_it_loads_the_real_orjson(self):
        with mock.patch.dict(sys.modules, {"orjson": types.ModuleType("orjson")}):
            self.assertFalse(orjson_import_is_safe())

    def test_unsafe_when_the_install_fails_part_way(self):
        """A redirect whose meteorjson is missing, or a broken orjson build."""
        for error in (
            ModuleNotFoundError("No module named 'meteorjson'", name="meteorjson"),
            ImportError("orjson.so: undefined symbol"),
        ):
            with (
                self.subTest(error=error),
                mock.patch.object(
                    json_response.importlib, "import_module", side_effect=error
                ),
            ):
                self.assertFalse(orjson_import_is_safe())


def _chat_response_with_top_logprobs(logprob: float) -> ChatCompletionResponse:
    top = [
        TopLogprob(token="é", bytes=[195, 169], logprob=logprob),
        TopLogprob(token=" 中", bytes=[32, 228, 184, 173], logprob=-1e-5),
    ]
    return ChatCompletionResponse(
        id="req-0",
        created=0,
        model="m",
        choices=[
            ChatCompletionResponseChoice(
                index=0,
                message=ChatMessage(role="assistant", content="é 中"),
                logprobs=ChoiceLogprobs(
                    content=[
                        ChatCompletionTokenLogprob(
                            token="é",
                            bytes=[195, 169],
                            logprob=-0.25,
                            top_logprobs=top,
                        )
                    ]
                ),
                finish_reason="length",
                meta_info={
                    "output_token_logprobs": [(-0.25, 7, "é")],
                    "output_top_logprobs": [[(logprob, 7, "é"), (-1e16, 8, None)]],
                },
            )
        ],
        usage=UsageInfo(prompt_tokens=3, completion_tokens=1, total_tokens=4),
    )


class TestModelJSONResponse(unittest.TestCase):
    def test_matches_fastapi_encoding(self):
        response = _chat_response_with_top_logprobs(-3.5)
        expected = JSONResponse(jsonable_encoder(response)).body

        rendered = model_json_response(response)

        self.assertEqual(rendered.status_code, 200)
        self.assertEqual(rendered.media_type, "application/json")
        self.assertEqual(meteorjson.loads(rendered.body), meteorjson.loads(expected))

    def test_keeps_the_response_model_serializer(self):
        """The response's wrap serializer must still drop an unset `sglext`."""
        rendered = model_json_response(_chat_response_with_top_logprobs(-3.5))

        self.assertNotIn("sglext", meteorjson.loads(rendered.body))

    def test_applies_field_aliases_like_fastapi(self):
        schema = JsonSchemaResponseFormat(name="s", schema={"type": "object"})

        parsed = meteorjson.loads(model_json_response(schema).body)

        self.assertEqual(parsed, jsonable_encoder(schema))
        self.assertEqual(parsed["schema"], {"type": "object"})

    def test_maps_non_finite_logprobs_to_null(self):
        response = _chat_response_with_top_logprobs(float("-inf"))

        parsed = meteorjson.loads(model_json_response(response).body)

        choice = parsed["choices"][0]
        self.assertIsNone(
            choice["logprobs"]["content"][0]["top_logprobs"][0]["logprob"]
        )
        self.assertIsNone(choice["meta_info"]["output_top_logprobs"][0][0][0])

    def test_passes_non_models_through(self):
        error = orjson_response({"error": "bad"}, status_code=400)

        self.assertIs(model_json_response(error), error)


if __name__ == "__main__":
    unittest.main()
