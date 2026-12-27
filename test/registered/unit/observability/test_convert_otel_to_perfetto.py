"""Regressions for scripts/convert_otel_2_perfetto.py.

The converter is a standalone offline tool that parses argv at import time,
so these tests drive it as a subprocess and assert on its JSON output.
"""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

_SCRIPT = Path(__file__).resolve().parents[4] / "scripts" / "convert_otel_2_perfetto.py"


def _span(span_id, parent_id, name, **attributes):
    return {
        "spanId": span_id,
        "parentSpanId": parent_id,
        "name": name,
        "startTimeUnixNano": "10000",
        "endTimeUnixNano": "20000",
        "attributes": [
            {"key": key, "value": {"stringValue": value}}
            for key, value in attributes.items()
        ],
    }


def _convert(spans):
    """Run the converter on one resource batch; return (perfetto_elems, stderr)."""
    batch = {
        "resource": {
            "attributes": [{"key": "service.name", "value": {"stringValue": "sglang"}}]
        },
        "scopeSpans": [{"spans": spans}],
    }
    with tempfile.TemporaryDirectory() as tmp:
        src, dst = Path(tmp, "input.json"), Path(tmp, "output.json")
        src.write_text(json.dumps([{"resourceSpans": [batch]}]), encoding="utf-8")
        result = subprocess.run(
            [sys.executable, str(_SCRIPT), "-i", str(src), "-o", str(dst)],
            check=True,
            capture_output=True,
            text=True,
        )
        return json.loads(dst.read_text(encoding="utf-8")), result.stderr


class TestConvertOtelToPerfetto(CustomTestCase):
    def test_sub_microsecond_spans_keep_duration_and_overlap(self):
        """Overlapping operations must occupy separate tracks even below 1 us."""
        first = _span("3", "2", "first")
        first["endTimeUnixNano"] = "10500"
        second = _span("4", "2", "second")
        second["startTimeUnixNano"] = "10400"
        trace, _ = _convert(
            [
                _span("1", "", "request", module="sglang::request", rid="r1"),
                _span(
                    "2", "1", "worker", pid="1", host_id="host", thread_label="worker"
                ),
                first,
                second,
            ]
        )
        slices = {e["name"]: e for e in trace if e["ph"] == "X"}
        self.assertEqual(slices["first"]["dur"], 0.5)
        self.assertNotEqual(slices["first"]["tid"], slices["second"]["tid"])

    def test_partial_request_does_not_hide_complete_requests(self):
        """A request root exported without operation spans (request still in
        flight when the trace was exported) raised IndexError while sorting
        roots by their first operation, so the converter wrote no output even
        though the export held complete requests. Partial roots must be
        skipped with a stderr warning and complete requests kept."""
        spans = [
            _span("1", "", "partial", module="sglang::request", rid="a"),
            _span("2", "", "complete", module="sglang::request", rid="b"),
            _span("3", "2", "worker", pid="1", host_id="host", thread_label="worker"),
            _span("4", "3", "prefill"),
        ]
        trace, stderr = _convert(spans)
        slices = [e for e in trace if e["ph"] == "X"]
        self.assertEqual(
            [(e["name"], e["args"]["rid"]) for e in slices], [("prefill", "b")]
        )
        self.assertIn("1 partial request", stderr)

    def test_keeps_events_with_omitted_empty_or_null_attributes(self):
        """OTLP ProtoJSON allows a repeated `attributes` field to be omitted
        or null. Span events in those forms raised KeyError/TypeError,
        aborting the conversion. They must convert to empty Perfetto args,
        and populated attributes (including boolean false) must survive."""
        operation = _span("3", "2", "prefill")
        operation["events"] = [
            {"name": "missing", "timeUnixNano": "11000"},
            {"name": "empty", "timeUnixNano": "12000", "attributes": []},
            {"name": "null", "timeUnixNano": "13000", "attributes": None},
            {
                "name": "annotated",
                "timeUnixNano": "14000",
                "attributes": [{"key": "cached", "value": {"boolValue": False}}],
            },
        ]
        spans = [
            _span("1", "", "request", module="sglang::request", rid="r1"),
            _span("2", "1", "worker", pid="1", host_id="host", thread_label="worker"),
            operation,
        ]
        trace, _ = _convert(spans)
        events = [(e["name"], e["ts"], e["args"]) for e in trace if e["ph"] == "i"]
        self.assertEqual(
            events,
            [
                ("missing", 11.0, {}),
                ("empty", 12.0, {}),
                ("null", 13.0, {}),
                ("annotated", 14.0, {"cached": False}),
            ],
        )


if __name__ == "__main__":
    unittest.main()
