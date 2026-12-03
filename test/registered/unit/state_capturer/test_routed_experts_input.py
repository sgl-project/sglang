"""routed_experts_input: the rows a client's segments hold."""

import unittest
from types import SimpleNamespace

import numpy as np

from sglang.srt.state_capturer.routed_experts_codec import RoutedExpertsEncoder
from sglang.srt.state_capturer.routed_experts_input import decode_routed_experts_input
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=4, suite="base-a-test-cpu")

NUM_LAYERS, TOPK = 4, 3


def _rows(first: int, n: int, dtype=np.int32) -> np.ndarray:
    """Rows whose every id is the row's index from `first`."""
    return np.broadcast_to(
        np.arange(first, first + n, dtype=dtype)[:, None, None], (n, NUM_LAYERS, TOPK)
    ).copy()


def _decode(segments, *, num_rows, output_store=None):
    return decode_routed_experts_input(
        segments,
        num_rows=num_rows,
        num_layers=NUM_LAYERS,
        top_k=TOPK,
        output_store=output_store,
    )


class _FakeStore:
    """Holds each key's routed experts as the two layer blocks a writer stored."""

    def __init__(self, stored):
        self._stored = stored
        self.reads = 0

    def ref(self, key):
        fields = [
            dict(name=name, dtype="int32", shape=[0], codec="raw", nbytes=1)
            for name in ("routed_experts.0-2", "routed_experts.2-4", "indexer_topk.0-4")
        ]
        return dict(backend="fake", key=key, fields=fields)

    def read_many(self, requests, *, stash_type):
        self.reads += 1
        stashes = []
        for ref, names in requests:
            assert names == ["routed_experts.0-2", "routed_experts.2-4"], names
            rows = self._stored[ref.key]
            stashes.append(
                SimpleNamespace(
                    routed_experts={(2, 4): rows[:, 2:], (0, 2): rows[:, :2]}
                )
            )
        return stashes


class TestDecodeRoutedExpertsInput(CustomTestCase):
    def test_inline_payloads_of_both_encodings_are_joined_in_order(self):
        segments = [
            {"rows": RoutedExpertsEncoder("base64_int32").encode(_rows(0, 3))},
            {"rows": RoutedExpertsEncoder("zstd").encode(_rows(3, 2, np.uint8))},
        ]
        rows = _decode(segments, num_rows=5)
        self.assertEqual(rows.shape, (5, NUM_LAYERS, TOPK))
        self.assertEqual(rows[:, 0, 0].tolist(), [0, 1, 2, 3, 4])

    def test_an_inline_segment_can_take_part_of_its_payload(self):
        payload = RoutedExpertsEncoder("base64_int32").encode(_rows(0, 6))
        rows = _decode([{"rows": payload, "start": 0, "end": 4}], num_rows=4)
        self.assertEqual(rows[:, 0, 0].tolist(), [0, 1, 2, 3])

    def test_stored_segments_take_their_row_ranges_from_one_read(self):
        store = _FakeStore({"a": _rows(0, 4), "b": _rows(10, 6)})
        segments = [
            {"output_store_ref": store.ref("a"), "start": 0, "end": 4},
            {"rows": RoutedExpertsEncoder("base64_int32").encode(_rows(4, 1))},
            {"output_store_ref": store.ref("b"), "start": 2, "end": 5},
        ]
        rows = _decode(segments, num_rows=8, output_store=store)
        self.assertEqual(rows[:, 0, 0].tolist(), [0, 1, 2, 3, 4, 12, 13, 14])
        self.assertEqual(rows[:, 3, 2].tolist(), [0, 1, 2, 3, 4, 12, 13, 14])
        self.assertEqual(store.reads, 1)

    def test_malformed_input_is_refused(self):
        store = _FakeStore({"a": _rows(0, 4)})
        payload = RoutedExpertsEncoder("base64_int32").encode(_rows(0, 3))
        cases = [
            ("holds 3 rows", [{"rows": payload}], dict(num_rows=4)),
            ("'rows' or 'output_store_ref'", [{"row": payload}], dict(num_rows=3)),
            (
                "without --output-store-backend",
                [{"output_store_ref": store.ref("a"), "start": 0, "end": 4}],
                dict(num_rows=4),
            ),
            (
                r"rows \[2, 5\) of the 4 it names",
                [{"output_store_ref": store.ref("a"), "start": 2, "end": 5}],
                dict(num_rows=3, output_store=store),
            ),
            (
                r"rows \[1, 4\) of the 3 it names",
                [{"rows": payload, "start": 1, "end": 4}],
                dict(num_rows=3),
            ),
        ]
        for message, segments, kwargs in cases:
            with self.subTest(message=message):
                with self.assertRaisesRegex(ValueError, message):
                    _decode(segments, **kwargs)

    def test_rows_of_another_layout_are_refused(self):
        other = np.zeros((2, NUM_LAYERS, TOPK + 1), dtype=np.uint8)
        payload = RoutedExpertsEncoder("zstd").encode(other)
        with self.assertRaisesRegex(ValueError, "rows of shape"):
            _decode([{"rows": payload}], num_rows=2)


if __name__ == "__main__":
    unittest.main()
