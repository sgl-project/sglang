import gzip
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestPerfettoTorchProfile(unittest.TestCase):
    def test_merges_plain_and_gzipped_profiles(self):
        def span(span_id, parent_id, name, **attributes):
            return {
                "spanId": span_id,
                "parentSpanId": parent_id,
                "name": name,
                "startTimeUnixNano": "12000",
                "endTimeUnixNano": "17000",
                "attributes": [
                    {"key": key, "value": {"stringValue": value}}
                    for key, value in attributes.items()
                ],
            }

        spans = [
            span("1", "", "request", module="sglang::request", rid="r1"),
            span("2", "1", "worker", pid="1", host_id="host", thread_label="worker"),
            span("3", "2", "prefill"),
        ]
        resource = {
            "resource": {
                "attributes": [
                    {"key": "service.name", "value": {"stringValue": "sglang"}}
                ]
            },
            "scopeSpans": [{"spans": spans}],
        }
        torch_event = {
            "name": "torch-op",
            "ph": "X",
            "ts": 1,
            "dur": 1,
            "pid": 2,
            "tid": 0,
        }
        torch_profile = {"baseTimeNanoseconds": 10000, "traceEvents": [torch_event]}
        script = (
            Path(__file__).resolve().parents[4] / "scripts/convert_otel_2_perfetto.py"
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "otel.json"
            src.write_text(
                json.dumps([{"resourceSpans": [resource]}]), encoding="utf-8"
            )
            for suffix in ("json", "json.gz"):
                with self.subTest(suffix=suffix):
                    profile = root / f"torch.trace.{suffix}"
                    opener = gzip.open if suffix.endswith(".gz") else open
                    with opener(profile, "wt", encoding="utf-8") as dst:
                        json.dump(torch_profile, dst)

                    output = root / f"merged.{suffix}.json"
                    subprocess.run(
                        [
                            sys.executable,
                            str(script),
                            "-i",
                            str(src),
                            "-f",
                            str(profile),
                            "-o",
                            str(output),
                        ],
                        check=True,
                    )
                    merged = json.loads(output.read_text(encoding="utf-8"))
                    events = [
                        event for event in merged["traceEvents"] if event["ph"] == "X"
                    ]
                    self.assertEqual(merged["baseTimeNanoseconds"], 10000)
                    self.assertEqual(events[0], torch_event)
                    self.assertEqual(
                        (events[1]["name"], events[1]["ts"]), ("prefill", 2.0)
                    )
                    self.assertEqual(len(events), 2)


if __name__ == "__main__":
    unittest.main()
