"""SGLANG_FAST_INPUT_IDS (`entrypoints/fast_input_ids.py`): the `/generate`
body's `input_ids` read straight into array('q') must give the same ids as
json.loads on every body it takes, take none that json.loads rejects, and
hand the rest of the pipeline something it already knows how to carry."""

import json
import time
import tracemalloc
import unittest
from array import array
from types import SimpleNamespace

from fastapi import FastAPI
from fastapi.testclient import TestClient

from sglang.srt.entrypoints import http_server
from sglang.srt.entrypoints.api_contract import generate_contract_error
from sglang.srt.entrypoints.fast_input_ids import (
    _PLACEHOLDER,
    contract_body,
    parse_generate_body,
    split_input_ids,
)
from sglang.srt.managers.io_struct import GenerateReqInput
from sglang.srt.observability.request_logger import (
    _dataclass_to_string_truncated,
    _transform_data_for_logging,
)
from sglang.srt.utils.field_validators import validate_optional_list_i64_1d_2d
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def _parse(body: bytes):
    """``parse_generate_body`` with stdlib json standing in for the stock
    request's decoder (``http_server.ORJSONRequest.decode``)."""
    return parse_generate_body(body, json.loads)


def _dumps(obj) -> bytes:
    return json.dumps(obj, separators=(",", ":")).encode()


def _ids(n, seed=0):
    # Deterministic pseudo-random token ids, 0 included; ~6 digits each.
    return [(i * 2654435761 + seed) % 200000 for i in range(n)]


def _plain(ids):
    """array('q') / list of array('q') back to the lists json.loads gives."""
    if isinstance(ids, array):
        return ids.tolist()
    return [row.tolist() for row in ids]


class TestParseParity(CustomTestCase):
    def _check(self, body: bytes):
        expected = json.loads(body)
        data = _parse(body)
        self.assertIsNotNone(data, body[:80])
        self.assertEqual(_plain(data["input_ids"]), expected["input_ids"])
        rest = {k: v for k, v in data.items() if k != "input_ids"}
        self.assertEqual(rest, {k: v for k, v in expected.items() if k != "input_ids"})
        return data

    def test_one_id(self):
        data = self._check(b'{"input_ids": [7], "sampling_params": {"n": 1}}')
        self.assertIsInstance(data["input_ids"], array)
        self.assertEqual(data["input_ids"].typecode, "q")

    def test_two_by_8192(self):
        body = _dumps(
            {
                "input_ids": [_ids(8192), _ids(8192, seed=3)],
                "sampling_params": {"max_new_tokens": 1, "temperature": 0.0},
                "stream": False,
            }
        )
        data = self._check(body)
        self.assertEqual(len(data["input_ids"]), 2)
        for row in data["input_ids"]:
            self.assertIsInstance(row, array)

    def test_131072_ids_and_print_time(self):
        ids = _ids(131072)
        body = _dumps({"input_ids": ids, "sampling_params": {"max_new_tokens": 1}})
        self._check(body)
        best_fast = best_json = float("inf")
        for _ in range(5):
            t = time.perf_counter()
            _parse(body)
            best_fast = min(best_fast, time.perf_counter() - t)
            t = time.perf_counter()
            json.loads(body)
            best_json = min(best_json, time.perf_counter() - t)
        print(
            f"\n131072 ids, {len(body)} bytes: parse_generate_body "
            f"{best_fast * 1e3:.2f} ms, json.loads {best_json * 1e3:.2f} ms"
        )

    def test_json_whitespace_and_key_order(self):
        for body in (
            b'{"stream": true, "input_ids" : [ 1 ,2,\n\t3 ] , "rid": "r"}',
            b'{"input_ids":[1,2,3]}',
            b'{\n  "input_ids": [\n    [1, 2],\n    [3]\n  ]\n}',
            b'{"input_ids": [0, 10, 100]}',
            b'{"input_ids": [[0], [1]]}',
            b'{"text": "a \\"quoted\\" prompt", "input_ids": [1]}',
            b'{"input_ids": [999999999999999999]}',
        ):
            self._check(body)

    def test_python_json_dumps_spacing(self):
        body = json.dumps({"input_ids": [[1, 2], [3, 4]], "stream": False}).encode()
        self._check(body)

    def test_text_and_ids_keep_both(self):
        # Both given: the stock path prefers text, with the same values.
        data = self._check(b'{"text": "hi", "input_ids": [1, 2]}')
        self.assertEqual(data["text"], "hi")

    def test_prefix_with_escapes_and_brackets_in_strings(self):
        prefix = b'{"text": "a \\"b\\" \\\\ [ { } ] \\\\\\" c", "rid": "[", '
        body = prefix + b'"input_ids": [1, 2], "stream": false}'
        self._check(body)
        # A 100 KB quoted prefix is still taken (below the 1 MiB key bound).
        body = b'{"text": "' + b"x" * 100_000 + b'", "input_ids": [3, 4]}'
        self._check(body)


class TestFallsBackToStock(CustomTestCase):
    def test_bodies_without_ids_are_left_alone(self):
        for body in (
            b'{"text": "hi"}',
            b'{"text": ["a", "b"], "sampling_params": {}}',
            b'{"input_embeds": [[0.1, 0.2]]}',
            b"{}",
            b"[1, 2, 3]",
            b'{"input_ids": null}',
            b"",
        ):
            self.assertIsNone(_parse(body), body)

    def test_ids_json_rejects_are_not_taken(self):
        """Anything json.loads rejects must reach the stock decoder so its
        error, not a lenient C parse, answers the request."""
        for ids in (
            b"[1,,2]",
            b"[1 2]",
            b"[12 3 4]",
            b"[0 7]",
            b"[1,]",
            b"[,1]",
            b"[ , ]",
            b"[007]",
            b"[+1]",
            b"[0x10]",
            b"[1, -]",
            b"[[1,2,],[3 4]]",
            b"[[1,2][3]]",
            b"[[1],,[2]]",
            b"[[1],]",
            b"[,[1]]",
            b"[[1,2]",
            b"[1, 2",
        ):
            body = b'{"input_ids": ' + ids + b"}"
            with self.assertRaises(ValueError, msg=ids):
                json.loads(body)
            self.assertIsNone(_parse(body), ids)

    def test_ids_the_reader_does_not_take_go_the_stock_way(self):
        """Valid JSON the reader declines; the stock path decides what it means."""
        for ids in (
            b"[]",
            b"[[]]",
            b"[[1], []]",
            b"[-1, 2]",
            b"[1, 2.0]",
            b"[1.5]",
            b"[1e3]",
            b'["1"]',
            b"[true]",
            b"[null]",
            b"[[1], 2]",
            b"[1, [2]]",
            b"[[[1]]]",
            b"[99999999999999999999]",
            b"[1000000000000000000]",
            b'{"a": 1}',
            b"7",
        ):
            body = b'{"input_ids": ' + ids + b"}"
            self.assertIsNone(_parse(body), ids)

    def test_key_must_be_on_the_top_level_object(self):
        for body in (
            b'{"text": "\\"input_ids\\": [1]"}',
            b'{"sampling_params": {"input_ids": [1]}, "text": "hi"}',
            b'{"text": "x", "sampling_params": {"input_ids": [1]}}',
            b'{"input_ids": [1], "input_ids": [2]}',
            b'{"text": "\\\\", "sampling_params": {"input_ids": [1]}}',
            b'{"text": "input_ids", "sampling_params": {"input_ids": [1]}}',
        ):
            self.assertIsNone(_parse(body), body)

    def test_rest_of_body_must_parse(self):
        self.assertIsNone(_parse(b'{"input_ids": [1], "stream": }'))
        self.assertIsNone(_parse(b'{"input_ids": [1]'))
        self.assertIsNone(_parse(b'{"input_ids": [[1]],[2]]}'))
        self.assertIsNone(_parse(b'["input_ids": [1]]'))

    def test_key_behind_a_large_field_declines_cheaply(self):
        """A key behind tens of MB of media is not worth the prefix scan; the
        reader must decline without allocating anything body-sized."""
        body = b'{"image_data": "' + b"A" * (4 << 20) + b'", "input_ids": [1, 2]}'
        tracemalloc.start()
        try:
            data = _parse(body)
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        self.assertIsNone(data)
        self.assertLess(peak, 64 << 10, f"peak {peak} bytes")

    def test_split_replaces_only_the_ids(self):
        rest, ids = split_input_ids(b'{"a": [1], "input_ids": [5, 6], "b": "]"}')
        self.assertEqual(
            rest, b'{"a": [1], "input_ids": ' + _PLACEHOLDER + b', "b": "]"}'
        )
        self.assertEqual(ids.tolist(), [5, 6])

    def test_another_spelling_of_the_key_decides_like_the_decoder(self):
        """``"input\\u005fids"`` is ``input_ids`` to the decoder, which keeps
        the later of the two: the reader takes the ids only when the plain key
        is the later one, and declines when the other spelling overrides it."""
        for body in (
            b'{"input_ids": [1, 2], "input\\u005fids": null}',
            b'{"input_ids": [1, 2], "input\\u005fids": [9]}',
            b'{"input_ids": [[1], [2]], "input\\u005fids": "x"}',
        ):
            self.assertIsNone(_parse(body), body)
            self.assertNotEqual(json.loads(body)["input_ids"], [1, 2], body)
        for body in (
            b'{"input\\u005fids": null, "input_ids": [1, 2]}',
            b'{"input\\u005fids": [9], "input_ids": [[1], [2]]}',
        ):
            data = _parse(body)
            self.assertIsNotNone(data, body)
            self.assertEqual(_plain(data["input_ids"]), json.loads(body)["input_ids"])
            self.assertEqual(list(data), ["input_ids"])

    def test_decoder_failures_fall_back(self):
        """Whatever the decoder raises on the rest, the stock path answers."""

        def boom(_):
            raise TypeError("not a JSON error")

        self.assertIsNone(parse_generate_body(b'{"input_ids": [1]}', boom))
        self.assertIsNone(parse_generate_body(b'{"input_ids": [1]}', lambda _: 7))


class TestDownstreamCarriers(CustomTestCase):
    def test_contract_sees_a_stand_in(self):
        data = _parse(b'{"input_ids": [1, 2, 3], "stream": true}')
        checked = contract_body(data)
        self.assertEqual(checked["input_ids"], [0])
        self.assertIsNone(generate_contract_error(checked))
        batch = _parse(b'{"input_ids": [[1], [2, 3]]}')
        self.assertEqual(contract_body(batch)["input_ids"], [[0], [0]])
        self.assertIsNone(generate_contract_error(contract_body(batch)))
        # The other fields are still judged.
        bad = _parse(b'{"input_ids": [1], "sampling_params": {"not_a_param": 1}}')
        self.assertIn("unknown field", generate_contract_error(contract_body(bad)))
        # Plain bodies pass through unchanged.
        plain = {"input_ids": [1, 2], "text": None}
        self.assertIs(contract_body(plain), plain)

    def test_validator_accepts_fast_ids(self):
        ids = array("q", [1, 2])
        self.assertIs(validate_optional_list_i64_1d_2d(ids), ids)
        rows = [array("q", [1]), array("q", [2, 3])]
        self.assertIs(validate_optional_list_i64_1d_2d(rows), rows)
        with self.assertRaises(ValueError):
            validate_optional_list_i64_1d_2d(array("i", [1]))
        with self.assertRaises(ValueError):
            validate_optional_list_i64_1d_2d([array("q", [1]), [2]])
        self.assertEqual(validate_optional_list_i64_1d_2d([1, 2]), [1, 2])

    def test_generate_req_input_normalizes_arrays(self):
        single = GenerateReqInput(input_ids=array("q", [1, 2, 3]))
        single.normalize_batch_and_arguments()
        self.assertTrue(single.is_single)
        self.assertEqual(single.batch_size, 1)

        batch = GenerateReqInput(input_ids=[array("q", [1, 2]), array("q", [3])])
        batch.normalize_batch_and_arguments()
        self.assertFalse(batch.is_single)
        self.assertEqual(batch.batch_size, 2)
        self.assertEqual(batch[1].input_ids.tolist(), [3])

        sampled = GenerateReqInput(
            input_ids=array("q", [1, 2]), sampling_params={"n": 2}
        )
        sampled.normalize_batch_and_arguments()
        self.assertEqual(len(sampled.input_ids), 2)
        self.assertEqual(sampled[1].input_ids.tolist(), [1, 2])

    def test_tokenized_copy_and_slicing(self):
        ids = array("q", range(100))
        self.assertEqual(array("q", ids), ids)  # the tokenizer manager's copy
        ids[:] = ids[:10]  # the truncation idiom
        self.assertEqual(len(ids), 10)

    def test_request_logger_renders_arrays_like_lists(self):
        ids = array("q", range(5000))
        rendered = _dataclass_to_string_truncated(ids, max_length=8)
        self.assertEqual(rendered, _dataclass_to_string_truncated(ids.tolist(), 8))
        self.assertIn(" ... ", rendered)
        self.assertEqual(
            _transform_data_for_logging(ids, max_length=8),
            _transform_data_for_logging(ids.tolist(), max_length=8),
        )
        # A batch (list of arrays) renders like the list of lists it stands for.
        batch = [array("q", [1, 2]), array("q", range(20))]
        plain = [row.tolist() for row in batch]
        self.assertEqual(
            _dataclass_to_string_truncated(batch, max_length=8),
            _dataclass_to_string_truncated(plain, max_length=8),
        )
        self.assertNotIn("array", _dataclass_to_string_truncated(batch, 8))
        self.assertEqual(
            _transform_data_for_logging(batch, max_length=8),
            _transform_data_for_logging(plain, max_length=8),
        )
        req = GenerateReqInput(input_ids=batch, rid=["a", "b"])
        rendered = _dataclass_to_string_truncated(req)
        self.assertIn("input_ids=[[1, 2], [0, 1, 2, 3", rendered)


class TestGenerateRoute(CustomTestCase):
    def _apps(self, served):
        class FakeTokenizerManager:
            async def generate_request(self, obj, request):
                served.append(obj)
                yield {"text": "ok"}

        fast = FastAPI()
        fast.router.add_api_route(
            "/generate",
            http_server.generate_request,
            methods=["POST"],
            route_class_override=http_server.FastInputIdsRoute,
        )
        stock = FastAPI()
        stock.router.route_class = http_server.ORJSONRoute
        stock.add_api_route("/generate", http_server.generate_request, methods=["POST"])
        prior = http_server.get_global_state()
        http_server.set_global_state(
            SimpleNamespace(tokenizer_manager=FakeTokenizerManager())
        )
        self.addCleanup(setattr, http_server, "_global_state", prior)
        headers = {"Content-Type": "application/json"}
        return TestClient(fast, headers=headers), TestClient(stock, headers=headers)

    def test_fast_route_hands_arrays_to_the_tokenizer_manager(self):
        served = []
        fast, _ = self._apps(served)
        response = fast.post("/generate", content=b'{"input_ids": [1, 2, 3]}')
        self.assertEqual(response.status_code, 200, response.text)
        self.assertIsInstance(served[-1].input_ids, array)
        self.assertEqual(served[-1].input_ids.tolist(), [1, 2, 3])

        response = fast.post("/generate", content=b'{"input_ids": [[1], [2, 3]]}')
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual([r.tolist() for r in served[-1].input_ids], [[1], [2, 3]])

        response = fast.post("/generate", content=b'{"text": "hi"}')
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(served[-1].text, "hi")
        self.assertIsNone(served[-1].input_ids)

        # The plain key is the later spelling: the decoder keeps it, so the fast reader takes the ids.
        body = b'{"input\\u005fids": null, "input_ids": [1, 2]}'
        response = fast.post("/generate", content=body)
        self.assertEqual(response.status_code, 200, response.text)
        self.assertIsInstance(served[-1].input_ids, array)
        self.assertEqual(served[-1].input_ids.tolist(), [1, 2])

    def test_fast_route_errors_match_the_stock_route(self):
        served = []
        fast, stock = self._apps(served)
        for body in (
            b'{"input_ids": [1, "a"]}',
            b'{"input_ids": [1.5]}',
            b'{"input_ids": [1,,2]}',
            b'{"input_ids": [1 2]}',
            b'{"input_ids": [12 3 4]}',
            b'{"input_ids": [0 7]}',
            b'{"input_ids": [,1]}',
            b'{"input_ids": [1,]}',
            b'{"input_ids": [007]}',
            b'{"input_ids": [1], "sampling_params": {"not_a_param": 1}}',
            b'{"input_ids": [[1], 2]}',
            b'{"input_ids": [true]}',
            b'{"input_ids": "1,2"}',
            b"not json",
        ):
            a = fast.post("/generate", content=body)
            b = stock.post("/generate", content=body)
            self.assertEqual(a.status_code, b.status_code, body)
            self.assertNotEqual(a.status_code, 200, body)
            self.assertEqual(a.json(), b.json(), body)
        self.assertEqual(served, [])

    def test_declined_but_valid_bodies_are_served_as_stock(self):
        """Valid JSON the reader declines (signs, bools, huge ints) is served
        by both routes with the same list ids."""
        served = []
        fast, stock = self._apps(served)
        for body in (
            b'{"input_ids": [-1, 2]}',
            b'{"input_ids": [1000000000000000000]}',
            b'{"input_ids": [[1], [-2]]}',
        ):
            a = fast.post("/generate", content=body)
            b = stock.post("/generate", content=body)
            self.assertEqual((a.status_code, b.status_code), (200, 200), body)
            self.assertEqual(a.json(), b.json(), body)
            via_fast, via_stock = served[-2].input_ids, served[-1].input_ids
            self.assertEqual(via_fast, via_stock, body)
            self.assertIs(type(via_fast), type(via_stock), body)
            self.assertIsInstance(via_fast, list)

    def test_overriding_spelling_is_served_as_stock(self):
        """A later ``"input\\u005fids"`` overrides the ids for the decoder; the
        fast route must hand the request on exactly as the stock route does
        (here: no ids at all)."""
        served = []
        fast, stock = self._apps(served)
        body = b'{"input_ids": [1, 2], "input\\u005fids": null}'
        a = fast.post("/generate", content=body)
        b = stock.post("/generate", content=body)
        self.assertEqual((a.status_code, b.status_code), (200, 200), body)
        self.assertEqual(a.json(), b.json(), body)
        self.assertEqual(len(served), 2)
        self.assertIsNone(served[0].input_ids)  # the fast route did not restore the ids
        self.assertIsNone(served[1].input_ids)


if __name__ == "__main__":
    unittest.main()
