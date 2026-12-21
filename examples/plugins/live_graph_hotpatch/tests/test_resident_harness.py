#!/usr/bin/env python3.12
"""CPU unit tests for WS2+WS3 Persistent Resident Hotpatch Harness & SHA256 Ledger."""

from __future__ import annotations

import json
import sys
import tempfile
import threading
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from sglang_live_graph_hotpatch import resident_harness as rh  # noqa: E402

GOOD_CAND = """
import triton
import triton.language as tl

@triton.jit
def my_cand(a, b, c):
    pass
"""

BAD_AST_CAND = """
def my_cand(a, b):
    return a + b
"""


class _MockResidentEngine:
    """In-memory mock of live_hotpatch Scheduler RPCs for deterministic CPU verification."""

    def __init__(self) -> None:
        self.active = "baseline"
        self.rollbacks = 0
        self.applies = 0

    def rpc(self, op: str, args: dict) -> dict:
        if op == "plugin_hotpatch_discover":
            return {
                "ok": True,
                "targets": {
                    "sglang.srt.layers.attention.triton_ops.decode_attention:_fwd_grouped_kernel_stage1": {
                        "nodes": 112,
                        "params": ["a", "b", "c"],
                    }
                },
            }
        if op == "plugin_hotpatch_apply":
            self.applies += 1
            fn = args["fn_name"]
            if fn == "abi_bad":
                return {"ok": False, "error": "ABI mismatch: sharedMemBytes exceeded"}
            self.active = fn
            return {"ok": True, "apply_ms": 0.52, "nodes_patched": 112}
        if op == "plugin_hotpatch_rollback":
            self.rollbacks += 1
            self.active = "baseline"
            return {"ok": True, "rollback_ms": 0.41}
        if op == "plugin_hotpatch_bench":
            delta = -1.25 if self.active == "fast_winner" else 0.35
            return {
                "ok": True,
                "per_bucket": {
                    "1": {"base_us": 24.0, "cand_us": 24.0 + delta, "delta_us": delta},
                    "4": {"base_us": 26.0, "cand_us": 26.0 + delta, "delta_us": delta},
                },
            }
        return {"ok": False, "error": f"unsupported {op}"}

    def parity(self):
        if self.active == "corrupt_kernel":
            return True, "deadbeef_corrupt"
        return True, "83734a94793b3121"


class TestResidentHarness(unittest.TestCase):
    def test_end_to_end_client_daemon_5_verdicts_and_tamper_detection(self):
        target = "sglang.srt.layers.attention.triton_ops.decode_attention:_fwd_grouped_kernel_stage1"
        with tempfile.TemporaryDirectory() as td:
            sdir = Path(td) / "sess"
            eng = _MockResidentEngine()
            daemon = rh.ResidentHotpatchDaemon(
                sdir, rpc_fn=eng.rpc, eval_parity_fn=eng.parity, device_family="H100"
            )
            status = daemon.initialize()
            self.assertTrue(status["ready"])
            self.assertEqual(status["baseline_parity_sig"], "83734a94793b3121")

            # Write candidate files
            f_bad_ast = Path(td) / "bad_ast.py"
            f_bad_ast.write_text(BAD_AST_CAND, encoding="utf-8")

            f_abi = Path(td) / "abi_bad.py"
            f_abi.write_text(GOOD_CAND.replace("my_cand", "abi_bad"), encoding="utf-8")

            f_corrupt = Path(td) / "corrupt.py"
            f_corrupt.write_text(GOOD_CAND.replace("my_cand", "corrupt_kernel"), encoding="utf-8")

            f_slow = Path(td) / "slow.py"
            f_slow.write_text(GOOD_CAND.replace("my_cand", "slow_cand"), encoding="utf-8")

            f_fast = Path(td) / "fast.py"
            f_fast.write_text(GOOD_CAND.replace("my_cand", "fast_winner"), encoding="utf-8")

            # Run daemon in background thread handling 6 client requests (5 trials + shutdown)
            t = threading.Thread(target=daemon.serve_forever, kwargs={"poll_s": 0.005, "max_requests": 6}, daemon=True)
            t.start()

            client = rh.ResidentHotpatchClient(sdir, timeout_s=5.0)
            r1 = client.eval_candidate(target=target, candidate_path=str(f_bad_ast), fn_name="my_cand")
            r2 = client.eval_candidate(target=target, candidate_path=str(f_abi), fn_name="abi_bad")
            r3 = client.eval_candidate(target=target, candidate_path=str(f_corrupt), fn_name="corrupt_kernel")
            r4 = client.eval_candidate(target=target, candidate_path=str(f_slow), fn_name="slow_cand")
            r5 = client.eval_candidate(target=target, candidate_path=str(f_fast), fn_name="fast_winner")
            r6 = client.request("shutdown")
            t.join(timeout=5.0)

            self.assertEqual(r1["result"]["verdict"], "REJECT_AST")
            self.assertEqual(r2["result"]["verdict"], "REJECT_ABI_OR_APPLY")
            self.assertEqual(r3["result"]["verdict"], "ROLLBACK_PARITY_MISMATCH")
            self.assertTrue(r3["result"]["rollback_ok"])
            self.assertEqual(r4["result"]["verdict"], "ROLLBACK_NO_GAIN")
            self.assertEqual(r5["result"]["verdict"], "KEPT_WINNER")
            self.assertEqual(eng.active, "fast_winner")
            self.assertEqual(eng.rollbacks, 2)
            self.assertTrue(r6["result"]["shutdown"])

            # Verify SHA256 ledger integrity + GPU savings math
            ledger_path = sdir / "ledger.jsonl"
            summary = rh.verify_ledger(ledger_path, device_family="H100")
            self.assertTrue(summary["ok"])
            self.assertEqual(summary["total_trials"], 5)
            self.assertEqual(summary["best_kept_winner"]["fn_name"], "fast_winner")
            self.assertGreater(summary["gpu_seconds_saved_vs_restarts"], 100.0)
            self.assertGreater(summary["loop_speedup_vs_restarts"], 100.0)

            # Failing-first tamper detection test!
            lines = ledger_path.read_text(encoding="utf-8").splitlines()
            tampered = json.loads(lines[2])
            tampered["verdict"] = "KEPT_WINNER"
            lines[2] = json.dumps(tampered)
            ledger_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            bad_summary = rh.verify_ledger(ledger_path, device_family="H100")
            self.assertFalse(bad_summary["ok"])
            self.assertIn("tamper", bad_summary["error"])


if __name__ == "__main__":
    unittest.main()
