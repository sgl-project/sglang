import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestPerfettoConversion(unittest.TestCase):
    def test_partial_request_does_not_hide_complete_requests(self):
        def span(span_id, parent, name, **attrs):
            return {
                "spanId": span_id,
                "parentSpanId": parent,
                "name": name,
                "startTimeUnixNano": "10000",
                "endTimeUnixNano": "20000",
                "attributes": [
                    {"key": k, "value": {"stringValue": v}} for k, v in attrs.items()
                ],
            }

        spans = [
            span("1", "", "partial", module="sglang::request", rid="a"),
            span("2", "", "complete", module="sglang::request", rid="b"),
            span("3", "2", "worker", pid="1", host_id="host", thread_label="worker"),
            span("4", "3", "prefill"),
        ]
        batch = {
            "resource": {
                "attributes": [
                    {"key": "service.name", "value": {"stringValue": "sglang"}}
                ]
            },
            "scopeSpans": [{"spans": spans}],
        }
        script = (
            Path(__file__).resolve().parents[4] / "scripts/convert_otel_2_perfetto.py"
        )
        with tempfile.TemporaryDirectory() as tmp:
            src, dst = Path(tmp, "input.json"), Path(tmp, "output.json")
            src.write_text(json.dumps([{"resourceSpans": [batch]}]), encoding="utf-8")
            subprocess.run(
                [sys.executable, str(script), "-i", str(src), "-o", str(dst)],
                check=True,
            )
            slices = [e for e in json.loads(dst.read_text()) if e["ph"] == "X"]
        self.assertEqual(
            [(e["name"], e["args"]["rid"]) for e in slices], [("prefill", "b")]
        )


if __name__ == "__main__":
    unittest.main()
