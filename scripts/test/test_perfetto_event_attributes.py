import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class TestPerfettoEventAttributes(unittest.TestCase):
    def test_keeps_events_with_and_without_attributes(self):
        def span(span_id, parent_id, name, **attributes):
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

        operation = span("3", "2", "prefill")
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
            span("1", "", "request", module="sglang::request", rid="r1"),
            span("2", "1", "worker", pid="1", host_id="host", thread_label="worker"),
            operation,
        ]
        resource_spans = {
            "resource": {
                "attributes": [
                    {"key": "service.name", "value": {"stringValue": "sglang"}}
                ]
            },
            "scopeSpans": [{"spans": spans}],
        }
        script = Path(__file__).resolve().parents[1] / "convert_otel_2_perfetto.py"
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "trace.json"
            output = Path(tmp) / "perfetto.json"
            source.write_text(
                json.dumps([{"resourceSpans": [resource_spans]}]), encoding="utf-8"
            )
            subprocess.run(
                [sys.executable, str(script), "-i", str(source), "-o", str(output)],
                check=True,
            )
            trace = json.loads(output.read_text(encoding="utf-8"))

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
