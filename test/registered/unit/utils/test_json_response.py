import json
import sys
import types
import unittest
from dataclasses import dataclass
from enum import Enum
from unittest import mock

import meteorjson
import numpy as np
from fastapi.encoders import jsonable_encoder
from fastapi.responses import JSONResponse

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
    CumulativeRowsEncoder,
    ORJSONResponse,
    SGLangORJSONResponse,
    dumps_json,
    loads_json,
    model_json_response,
    orjson_import_is_safe,
    orjson_response,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="base-a-test-cpu")
register_cpu_ci(est_time=5, suite="extra-test-cpu-intel")


class TestCumulativeRowsEncoder(unittest.TestCase):
    def test_interleaved_streams_encode_each_row_once(self):
        encoder = CumulativeRowsEncoder("rows")
        rows = {"a": [], "b": []}
        with mock.patch.object(
            json_response, "dumps_json", wraps=dumps_json
        ) as encode_row:
            for rid, row in (
                ("a", [(-0.5, 7), (-1.25, 9)]),
                ("b", [(0.0, 3)]),
                ("a", []),
                ("a", [(-2.0, 1)]),
            ):
                rows[rid].append(row)
                out = {"text": "x", "meta_info": {"id": rid, "rows": rows[rid]}}
                plain = dumps_json(out)
                self.assertEqual(dumps_json(encoder.encode(out)), plain)
                self.assertEqual(dumps_json(out), plain)
        self.assertEqual(encode_row.call_count, 4)

    def test_output_without_the_field_is_unchanged(self):
        out = {"meta_info": {"id": "a"}}
        self.assertIs(CumulativeRowsEncoder("rows").encode(out), out)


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

    def test_json_roundtrip_preserves_number_types(self):
        integers = [-(2**63) - 1, -(2**63), 2**64 - 1, 2**64, 10**399, 10**4299]
        decoded = loads_json(dumps_json(integers))
        self.assertEqual(decoded, integers)
        self.assertTrue(all(type(value) is int for value in decoded))

        floats = loads_json("[1e20, 1.5]")
        self.assertEqual(floats, [1e20, 1.5])
        self.assertTrue(all(type(value) is float for value in floats))

    def test_loads_json_rejects_invalid_inputs(self):
        for raw in (
            "NaN",
            "Infinity",
            "-Infinity",
            "1e400",
            "9" * 4301,
            r'"\ud800"',
            '"\ud800"',
            b"\xff",
            "[" * 200_000,
        ):
            with self.subTest(raw=raw[:32]), self.assertRaises(json.JSONDecodeError):
                loads_json(raw)
        self.assertEqual(loads_json(r'"\ud83d\ude00"'), "\U0001f600")

    def test_dumps_json_preserves_response_options_with_bigints(self):
        class Mode(Enum):
            FAST = "fast"

        @dataclass
        class Box:
            value: int

        big = 2**64 + 1
        payload = {
            2: np.array([1, 2]),
            True: np.float32(1.5),
            None: Mode.FAST,
            big: Box(big),
            "nonfinite": [float("nan"), float("inf"), float("-inf")],
        }
        self.assertEqual(
            json.loads(dumps_json(payload)),
            {
                "2": [1, 2],
                "true": 1.5,
                "null": "fast",
                str(big): {"value": big},
                "nonfinite": [None, None, None],
            },
        )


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
