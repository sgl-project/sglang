"""Synthetic Chrome fixtures. These are parser regressions, not A3 measurements."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from profile_waits import TRANSFER, inspect, merge


def task(name, tid, ts, dur, **args):
    return {
        "ph": "X",
        "name": name,
        "pid": 6,
        "tid": tid,
        "ts": str(ts),
        "dur": dur,
        "args": args,
    }


def fixture():
    return [
        task("Memcpy Async", 4, 20, 10),
        task("EVENT_RECORD", 4, 31, 1, event_id="37"),
        task("EVENT_WAIT", 2, 24, 12, **{"Event Id": 37}),
    ]


def review():
    return {
        "trace_sha256": "abc",
        "edges": [
            {
                "copy": 0,
                "record": 1,
                "wait": 2,
                "paging_evidence": "reviewed wave DMA",
                "compute_evidence": "reviewed compute stream 2",
            }
        ],
    }


class AttributionTests(unittest.TestCase):
    def test_confirmed_overlap_and_union(self):
        evidence = review()
        evidence["edges"] *= 2
        result = inspect(fixture(), "abc", evidence, 4)
        self.assertEqual(result["reviewed_stream_us"], 6)
        self.assertEqual(result["reviewed_stream_us_per_token"], 1.5)
        self.assertEqual(result["streams"][0]["intervals_us"], [["24", "30"]])
        self.assertEqual(merge([(2, 5), (3, 6), (7, 8)]), [[2, 6], [7, 8]])

    def test_unattributed_or_ambiguous(self):
        for extra in [
            task("unrelated kernel", 2, 25, 1),
            task("other DMA", 4, 30, 1),
            task("EVENT_RECORD", 7, 1, 1, event_id=37),
        ]:
            result = inspect([*fixture(), extra], "abc", review())
            self.assertIsNone(result["reviewed_stream_us"])
            self.assertEqual(len(result["rejected"]), 1)
        missing_id = fixture()
        missing_id[1]["args"] = {"Task Id": 37}
        self.assertIsNone(inspect(missing_id, "abc", review())["reviewed_stream_us"])
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            inspect(fixture(), "changed", review())

    def test_cpu_event_record_and_wait_are_not_device_tasks(self):
        cpu = [
            {**task(name, 1, 0, 3), "cat": "cpu_op"}
            for name in ("Event::record", "Event::wait")
        ]
        self.assertEqual(inspect(cpu, "abc")["candidates"], [])

    def test_manual_review_cannot_spoof_writer_marker_identity(self):
        evidence = review()
        evidence["edges"][0]["origin"] = "matched_writer_markers"
        ev = fixture()
        ev[1]["args"] = {}
        ev[2]["args"] = {}
        self.assertIsNone(inspect(ev, "abc", evidence)["reviewed_stream_us"])

    def test_host_device_flow_and_host_wait_are_not_dependency_evidence(self):
        events = fixture() + [task("aclrtStreamWaitEvent", 6, 0, 200)]
        events += [
            {"cat": "HostToDevice", "ph": p, "id": 37, "pid": 6, "tid": t, "ts": ts}
            for p, t, ts in [("s", 6, 0), ("f", 2, 24)]
        ]
        data = inspect(events, "abc")
        self.assertEqual(data["status"], "unattributable")
        self.assertIsNone(data["reviewed_stream_us"])
        self.assertEqual(len(data["candidates"]), 3)
        self.assertEqual(len(data["flow_samples"]), 2)

    def test_stack_and_flow_match_only_exact_compute_wait_callsite(self):
        line = next(
            i
            for i, s in enumerate(TRANSFER.read_text().splitlines(), 1)
            if s.strip() == "compute.wait_event(self._writes[slot])"
        )
        events = fixture()
        for i, (h, d, frame) in enumerate(
            [(1, 0, "transfer.py(63): copy"), (4, 2, f"transfer.py({line}): wave")]
        ):
            host = task(
                "framework op",
                11,
                h,
                1,
                **{"Call stack": f"/sglang/paged_experts/{frame}"},
            )
            events.append(host)
            for ph, e in [("s", host), ("f", events[d])]:
                events.append(
                    {
                        "name": "torch_to_npu",
                        "cat": "async_npu",
                        "ph": ph,
                        "bp": "e",
                        "id": i,
                        **{k: e[k] for k in ["pid", "tid", "ts"]},
                    }
                )
        self.assertEqual(inspect(events, "abc")["reviewed_stream_us"], 6)
        events[6]["args"][
            "Call stack"
        ] = f"/sglang/paged_experts/transfer.py({line-1}): wave"
        self.assertIsNone(inspect(events, "abc")["reviewed_stream_us"])

    def test_paired_writer_markers_with_missing_device_event_id(self):
        events = fixture()
        for i, e in enumerate(events):
            e["args"] = {
                "Task Type": ("MEMCPY_ASYNC", "EVENT_RECORD_SQE", "EVENT_WAIT_SQE")[i],
                "Physic Stream Id": e["tid"],
            }
        key = "on-demand/14/3/demand_h2d/1"
        events += [
            task(f"paged_experts/write/{key}", 11, 1, 3),
            task(f"paged_experts/wait/{key}", 11, 5, 2),
        ]
        for i, ts in enumerate((2, 3, 6)):
            for ph, tid, t in [("s", 11, ts), ("f", events[i]["tid"], events[i]["ts"])]:
                events.append(
                    {
                        "ph": ph,
                        "pid": 6,
                        "tid": tid,
                        "ts": t,
                        "name": f"HostToDevice{10+i}",
                        "cat": "HostToDevice",
                        "id": str(10 + i),
                    }
                )
        out = inspect(events, "abc")
        self.assertEqual(out["reviewed_stream_us"], 6)
        self.assertEqual(out["accepted"][0]["writer_key"], key)
        self.assertEqual(out["accepted"][0]["record_flow"]["finish"], 8)
        self.assertEqual(len(out["paging_markers"]), 2)
        events[3]["tid"] = 12
        self.assertIsNone(inspect(events, "abc")["reviewed_stream_us"])
        events[3]["tid"] = 11
        events.append(dict(events[3]))
        self.assertIsNone(inspect(events, "abc")["reviewed_stream_us"])

    def test_chrome_cli_and_trace_hash(self):
        with tempfile.TemporaryDirectory(dir=Path(__file__).parent) as folder:
            trace = Path(folder) / "trace_view.json"
            trace.write_text(json.dumps({"traceEvents": fixture()}))
            proc = subprocess.run(
                [
                    sys.executable,
                    str(Path(__file__).with_name("profile_waits.py")),
                    str(trace),
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            out = json.loads(proc.stdout)
            self.assertEqual(out["trace"], str(trace))
            self.assertEqual(len(out["trace_sha256"]), 64)
            self.assertIsNone(out["reviewed_stream_us"])
