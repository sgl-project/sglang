#!/usr/bin/env python3.12
"""WS2 + WS3 Persistent Resident Hotpatch Harness, Agent Client, and SHA256 Ledger.

Provides a zero-boilerplate persistent evaluation loop for autonomous coding agents
iterating on Triton kernels inside ONE resident SGLang `Engine` (zero restarts, zero
CUDA graph recaptures):

  Agent -> ResidentHotpatchClient (or `rsi.py hotpatch-eval`)
        -> Atomic file-queue request in <session_dir>/queue/
        -> ResidentHotpatchDaemon (inside resident SGLang Engine process)
             1. CPU AST preflight (`validate_candidate_file_ast`, < 0.2 ms)
             2. Live `plugin_hotpatch_apply` (`cuGraphExecKernelNodeSetParams`, < 0.7 ms)
             3. Greedy generation parity check (auto-rollback on any mismatch)
             4. Paired ABBA live `plugin_hotpatch_bench` (`g.replay()` CUDA events)
             5. Auto-keep faster winner OR atomic `< 0.7 ms` rollback
             6. Append SHA256 hash-chained record to `<session_dir>/ledger.jsonl`

Zero external dependencies beyond Python stdlib + `live_hotpatch.py`.
"""

from __future__ import annotations

import hashlib
import json
import os
import secrets
import statistics
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import live_hotpatch as lh  # noqa: E402

GENESIS_SHA = "0" * 64
# Reference warm-restart baselines (seconds) on single-GPU H100/B200 containers.
DEFAULT_WARM_RESTART_MS = {
    "H100": 23321.78,
    "B200": 29496.60,
}


def _canonical_json(obj: Dict[str, Any]) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def _atomic_write_json(path: Path, payload: Dict[str, Any]) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


class HashChainedLedger:
    """Append-only SHA256 hash-chained JSONL trial ledger with tamper detection."""

    def __init__(self, path: Path) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def _last_hash(self) -> str:
        if not self.path.is_file():
            return GENESIS_SHA
        lines = [ln for ln in self.path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if not lines:
            return GENESIS_SHA
        return str(json.loads(lines[-1])["entry_sha256"])

    def append(self, record: Dict[str, Any]) -> Dict[str, Any]:
        entry = dict(record)
        entry.pop("entry_sha256", None)
        entry["prev_sha256"] = self._last_hash()
        entry["recorded_at_epoch_s"] = round(time.time(), 3)
        digest = hashlib.sha256(_canonical_json(entry).encode("utf-8")).hexdigest()
        entry["entry_sha256"] = digest
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(_canonical_json(entry) + "\n")
        return entry


def verify_ledger(
    path: Path,
    *,
    warm_restart_ms: Optional[float] = None,
    device_family: str = "H100",
) -> Dict[str, Any]:
    """Verify SHA256 hash chain and compute edit-to-validated-result & GPU-s savings."""
    p = Path(path)
    if not p.is_file():
        return {"ok": False, "error": f"ledger not found: {p}", "total_trials": 0}

    lines = [ln for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip()]
    expected_prev = GENESIS_SHA
    entries: List[Dict[str, Any]] = []
    for idx, ln in enumerate(lines):
        try:
            obj = json.loads(ln)
        except json.JSONDecodeError as exc:
            return {"ok": False, "error": f"line {idx + 1}: invalid JSON ({exc})", "total_trials": idx}
        if obj.get("prev_sha256") != expected_prev:
            return {
                "ok": False,
                "error": f"line {idx + 1}: prev_sha256 mismatch (chain broken)",
                "total_trials": idx,
            }
        got_sha = obj.get("entry_sha256")
        check_obj = {k: v for k, v in obj.items() if k != "entry_sha256"}
        calc_sha = hashlib.sha256(_canonical_json(check_obj).encode("utf-8")).hexdigest()
        if got_sha != calc_sha:
            return {
                "ok": False,
                "error": f"line {idx + 1}: entry_sha256 tamper detected",
                "total_trials": idx,
            }
        expected_prev = calc_sha
        entries.append(obj)

    by_verdict: Dict[str, int] = {}
    latencies_ms: List[float] = []
    best_winner: Optional[Dict[str, Any]] = None
    for e in entries:
        v = str(e.get("verdict", "UNKNOWN"))
        by_verdict[v] = by_verdict.get(v, 0) + 1
        if isinstance(e.get("elapsed_ms"), (int, float)):
            latencies_ms.append(float(e["elapsed_ms"]))
        if v == "KEPT_WINNER":
            d = e.get("mean_delta_us")
            if isinstance(d, (int, float)):
                if best_winner is None or d < float(best_winner["mean_delta_us"]):
                    best_winner = {
                        "trial_id": e.get("trial_id"),
                        "target": e.get("target"),
                        "fn_name": e.get("fn_name"),
                        "mean_delta_us": round(float(d), 4),
                    }

    restart_ms = (
        float(warm_restart_ms)
        if warm_restart_ms is not None
        else DEFAULT_WARM_RESTART_MS.get(device_family.upper(), DEFAULT_WARM_RESTART_MS["H100"])
    )
    total_trial_ms = sum(latencies_ms)
    matched_restarts_ms = len(entries) * restart_ms
    saved_gpu_s = max(0.0, (matched_restarts_ms - total_trial_ms) / 1000.0)
    speedup = (matched_restarts_ms / total_trial_ms) if total_trial_ms > 0 else 0.0

    return {
        "ok": True,
        "ledger_path": str(p),
        "total_trials": len(entries),
        "chain_head_sha256": expected_prev,
        "by_verdict": by_verdict,
        "median_edit_to_validated_ms": round(statistics.median(latencies_ms), 3) if latencies_ms else 0.0,
        "total_trial_ms": round(total_trial_ms, 3),
        "matched_warm_restarts_ms": round(matched_restarts_ms, 2),
        "warm_restart_unit_ms": restart_ms,
        "gpu_seconds_saved_vs_restarts": round(saved_gpu_s, 3),
        "loop_speedup_vs_restarts": round(speedup, 2),
        "restarts": 0,
        "recaptures": 0,
        "best_kept_winner": best_winner,
    }


class ResidentHotpatchDaemon:
    """In-process daemon serving discover/eval/rollback requests against ONE resident Engine."""

    def __init__(
        self,
        session_dir: Path,
        *,
        rpc_fn: Callable[[str, Dict[str, Any]], Dict[str, Any]],
        eval_parity_fn: Callable[[], Tuple[bool, str]],
        device_family: str = "H100",
    ) -> None:
        self.session_dir = Path(session_dir)
        self.queue_dir = self.session_dir / "queue"
        self.queue_dir.mkdir(parents=True, exist_ok=True)
        self.rpc_fn = rpc_fn
        self.eval_parity_fn = eval_parity_fn
        self.device_family = device_family
        self.ledger = HashChainedLedger(self.session_dir / "ledger.jsonl")
        self.baseline_sig: Optional[str] = None
        self.discovered: Dict[str, Any] = {}
        self.trial_counter = 0

    def initialize(self) -> Dict[str, Any]:
        """Auto-discover live graph targets and capture baseline greedy parity signature."""
        disc = self.rpc_fn("plugin_hotpatch_discover", {})
        self.discovered = disc
        ok, sig = self.eval_parity_fn()
        if not ok:
            raise RuntimeError(f"Resident baseline parity check failed at init: {sig}")
        self.baseline_sig = sig
        status = {
            "pid": os.getpid(),
            "ready": True,
            "device_family": self.device_family,
            "baseline_parity_sig": sig,
            "discovered_targets": disc.get("targets", {}),
            "started_at_epoch_s": round(time.time(), 3),
        }
        _atomic_write_json(self.session_dir / "status.json", status)
        return status

    def evaluate_candidate(
        self,
        *,
        target: str,
        candidate_path: str,
        fn_name: str,
        buckets: Optional[List[int]] = None,
        iters: int = 40,
        warmup: int = 8,
        auto_keep: bool = True,
        min_gain_us: float = 0.05,
        trial_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Run full fail-fast -> live swap -> parity -> ABBA bench -> keep/rollback -> ledger."""
        t0 = time.perf_counter()
        self.trial_counter += 1
        tid = trial_id or f"trial_{self.trial_counter:04d}"

        # Stage 1: CPU AST preflight (< 0.2 ms, zero GPU touch)
        baseline_params = None
        tinfo = (self.discovered.get("targets") or {}).get(target)
        if isinstance(tinfo, dict) and isinstance(tinfo.get("params"), list):
            baseline_params = tinfo["params"]

        ast_verdict = lh.validate_candidate_file_ast(
            candidate_path, fn_name, baseline_params=baseline_params
        )
        if not ast_verdict["ok"]:
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            rec = self.ledger.append(
                {
                    "trial_id": tid,
                    "target": target,
                    "candidate_path": str(candidate_path),
                    "fn_name": fn_name,
                    "verdict": "REJECT_AST",
                    "reasons": ast_verdict["reasons"],
                    "elapsed_ms": elapsed_ms,
                    "restarts": 0,
                    "recaptures": 0,
                }
            )
            return rec

        # Stage 2: Live in-place cuGraphExecKernelNodeSetParams apply (enforces ABI gate)
        apply_res = self.rpc_fn(
            "plugin_hotpatch_apply",
            {"target": target, "candidate_path": str(candidate_path), "fn_name": fn_name},
        )
        if not apply_res.get("ok"):
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            rec = self.ledger.append(
                {
                    "trial_id": tid,
                    "target": target,
                    "candidate_path": str(candidate_path),
                    "fn_name": fn_name,
                    "verdict": "REJECT_ABI_OR_APPLY",
                    "reasons": [apply_res.get("error", "apply failed")],
                    "elapsed_ms": elapsed_ms,
                    "restarts": 0,
                    "recaptures": 0,
                }
            )
            return rec

        # Stage 3: Live greedy generation parity check
        parity_ok, got_sig = self.eval_parity_fn()
        if not parity_ok or (self.baseline_sig is not None and got_sig != self.baseline_sig):
            rb = self.rpc_fn("plugin_hotpatch_rollback", {"target": target})
            rb_ok, rb_sig = self.eval_parity_fn()
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
            rec = self.ledger.append(
                {
                    "trial_id": tid,
                    "target": target,
                    "candidate_path": str(candidate_path),
                    "fn_name": fn_name,
                    "verdict": "ROLLBACK_PARITY_MISMATCH",
                    "baseline_sig": self.baseline_sig,
                    "candidate_sig": got_sig,
                    "rollback_ok": bool(rb.get("ok") and rb_ok and rb_sig == self.baseline_sig),
                    "rollback_ms": rb.get("rollback_ms"),
                    "apply_ms": apply_res.get("apply_ms"),
                    "nodes_patched": apply_res.get("nodes_patched"),
                    "elapsed_ms": elapsed_ms,
                    "restarts": 0,
                    "recaptures": 0,
                }
            )
            return rec

        # Stage 4: Paired ABBA live CUDA-graph replay benchmark
        bench_res = self.rpc_fn(
            "plugin_hotpatch_bench",
            {
                "target": target,
                "buckets": buckets or [1, 2, 4],
                "iters": iters,
                "warmup": warmup,
            },
        )
        per_bucket = bench_res.get("per_bucket") or {}
        deltas = [
            float(v["delta_us"])
            for v in per_bucket.values()
            if isinstance(v, dict) and isinstance(v.get("delta_us"), (int, float))
        ]
        mean_delta_us = statistics.mean(deltas) if deltas else 0.0

        # Stage 5: Auto-keep winning faster kernel OR atomically roll back
        kept = bool(auto_keep and mean_delta_us < -abs(min_gain_us))
        rollback_ms = None
        if not kept:
            rb = self.rpc_fn("plugin_hotpatch_rollback", {"target": target})
            rollback_ms = rb.get("rollback_ms")
            verdict = "ROLLBACK_NO_GAIN"
        else:
            verdict = "KEPT_WINNER"

        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)
        return self.ledger.append(
            {
                "trial_id": tid,
                "target": target,
                "candidate_path": str(candidate_path),
                "fn_name": fn_name,
                "verdict": verdict,
                "kept_live": kept,
                "apply_ms": apply_res.get("apply_ms"),
                "rollback_ms": rollback_ms,
                "nodes_patched": apply_res.get("nodes_patched"),
                "mean_delta_us": round(mean_delta_us, 4),
                "per_bucket": per_bucket,
                "parity_sig": got_sig,
                "elapsed_ms": elapsed_ms,
                "restarts": 0,
                "recaptures": 0,
            }
        )

    def handle_one_request_file(self, req_path: Path) -> Tuple[bool, Dict[str, Any]]:
        """Process one atomic request file in queue/ and write matching resp_*.json."""
        req = json.loads(req_path.read_text(encoding="utf-8"))
        req_id = req["req_id"]
        op = req["op"]
        args = req.get("args") or {}
        should_stop = False

        if op == "discover":
            resp = {"ok": True, "result": self.rpc_fn("plugin_hotpatch_discover", {})}
        elif op == "inspect":
            resp = {"ok": True, "result": self.rpc_fn("plugin_hotpatch_inspect", args)}
        elif op == "eval_candidate":
            resp = {"ok": True, "result": self.evaluate_candidate(**args)}
        elif op == "rollback":
            resp = {"ok": True, "result": self.rpc_fn("plugin_hotpatch_rollback", args)}
        elif op == "shutdown":
            resp = {"ok": True, "result": {"shutdown": True}}
            should_stop = True
        else:
            resp = {"ok": False, "error": f"unknown op: {op}"}

        resp_path = self.queue_dir / f"resp_{req_id}.json"
        _atomic_write_json(resp_path, resp)
        req_path.unlink(missing_ok=True)
        return should_stop, resp

    def serve_forever(self, *, poll_s: float = 0.02, max_requests: Optional[int] = None) -> int:
        served = 0
        while True:
            reqs = sorted(self.queue_dir.glob("req_*.json"))
            for rp in reqs:
                stop, _ = self.handle_one_request_file(rp)
                served += 1
                if stop or (max_requests is not None and served >= max_requests):
                    return served
            time.sleep(poll_s)


class ResidentHotpatchClient:
    """Zero-boilerplate client for agents (and `rsi.py hotpatch-eval`) to talk to a resident Engine."""

    def __init__(self, session_dir: Path, *, timeout_s: float = 60.0) -> None:
        self.session_dir = Path(session_dir)
        self.queue_dir = self.session_dir / "queue"
        self.timeout_s = timeout_s

    def request(self, op: str, args: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        self.queue_dir.mkdir(parents=True, exist_ok=True)
        req_id = f"{int(time.time() * 1e6)}_{secrets.token_hex(4)}"
        req_path = self.queue_dir / f"req_{req_id}.json"
        resp_path = self.queue_dir / f"resp_{req_id}.json"
        _atomic_write_json(req_path, {"req_id": req_id, "op": op, "args": args or {}})

        deadline = time.perf_counter() + self.timeout_s
        while time.perf_counter() < deadline:
            if resp_path.is_file():
                data = json.loads(resp_path.read_text(encoding="utf-8"))
                resp_path.unlink(missing_ok=True)
                return data
            time.sleep(0.01)
        raise TimeoutError(f"Resident hotpatch daemon did not answer op={op} within {self.timeout_s}s")

    def eval_candidate(
        self,
        *,
        target: str,
        candidate_path: str,
        fn_name: str,
        buckets: Optional[List[int]] = None,
        iters: int = 40,
        warmup: int = 8,
        auto_keep: bool = True,
        min_gain_us: float = 0.05,
        trial_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        return self.request(
            "eval_candidate",
            {
                "target": target,
                "candidate_path": str(candidate_path),
                "fn_name": fn_name,
                "buckets": buckets or [1, 2, 4],
                "iters": iters,
                "warmup": warmup,
                "auto_keep": auto_keep,
                "min_gain_us": min_gain_us,
                "trial_id": trial_id,
            },
        )
