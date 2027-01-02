"""CPU unit tests for ResidentHotpatchDaemon against real live_hotpatch RPC handlers."""

from __future__ import annotations

import ctypes
import json
import tempfile
import threading
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import triton

from sglang.srt.model_executor.runner_backend import FullCudaGraphBackend
from sglang_live_graph_hotpatch import live_hotpatch as lh
from sglang_live_graph_hotpatch import resident_harness as rh


@triton.jit
def _real_base_jit(a, b, c):
    pass


TARGET = "fake.mod:my_cand"

CAND_TEMPLATE = """
import triton

@triton.jit
def {fn_name}(a, b, c):
    pass
"""

BAD_AST_CAND = """
def my_cand(a, b):
    return a + b
"""


class _FakeCompiledKernel:
    def __init__(
        self,
        func_ptr: int,
        *,
        num_warps: int = 4,
        num_stages: int = 2,
        shared: int = 4096,
        signature=(("a", "*fp16"), ("b", "*fp16"), ("c", "i32")),
        constants=None,
    ):
        self.function = func_ptr
        self.metadata = SimpleNamespace(
            num_warps=num_warps,
            num_stages=num_stages,
            shared=shared,
            global_scratch_size=0,
            profile_scratch_size=0,
        )
        self.src = SimpleNamespace(
            signature=dict(signature),
            constants=dict(constants or {}),
        )

    def _init_handles(self) -> None:
        return None


class TestResidentHarness(unittest.TestCase):
    def test_end_to_end_daemon_real_rpcs_5_verdicts_and_tamper_detection(self) -> None:
        base_fp = 0x1000
        active_fp = {"current": base_fp}
        cand_specs = {
            "abi_bad": _FakeCompiledKernel(0x2001, shared=512000),
            "corrupt_kernel": _FakeCompiledKernel(0x2002),
            "slow_cand": _FakeCompiledKernel(0x2003),
            "fast_winner": _FakeCompiledKernel(0x2004),
            "autotuned_winner": _FakeCompiledKernel(0x2005),
        }

        class _FakeGraph:
            def __init__(self, gid: int):
                self._gid = gid

            def raw_cuda_graph(self) -> int:
                return self._gid

            def raw_cuda_graph_exec(self) -> int:
                return self._gid + 100

            def replay(self) -> None:
                pass

        orig_params = lh._CUDAKernelNodeParams()
        orig_params.func = ctypes.c_void_p(base_fp)
        orig_params.gridDimX, orig_params.gridDimY, orig_params.gridDimZ = 8, 1, 1
        orig_params.blockDimX, orig_params.blockDimY, orig_params.blockDimZ = 128, 1, 1
        orig_params.sharedMemBytes = 4096

        class _FakeLibCuda:
            def cuGraphExecKernelNodeSetParams(self, raw_exec, node_ptr, params_ptr):
                p = ctypes.cast(
                    params_ptr, ctypes.POINTER(lh._CUDAKernelNodeParams)
                ).contents
                active_fp["current"] = int(p.func or 0)
                return 0

        backend = object.__new__(FullCudaGraphBackend)
        backend._graphs = {1: _FakeGraph(1), 4: _FakeGraph(4)}
        scheduler = SimpleNamespace(
            tp_rank=0,
            tp_size=1,
            tp_worker=SimpleNamespace(
                model_runner=SimpleNamespace(
                    decode_cuda_graph_runner=SimpleNamespace(backend=backend)
                )
            ),
            draft_worker=None,
            is_fully_idle=lambda: True,
        )

        base_ck = _FakeCompiledKernel(base_fp)

        def _fake_load_symbol(cand_file: str, cand_fn: str):
            ck = cand_specs[cand_fn]
            if cand_fn == "autotuned_winner":
                from triton.runtime.autotuner import Autotuner

                auto = object.__new__(Autotuner)
                auto.fn = SimpleNamespace(warmup=lambda *args, grid, **kw: ck)
                return auto
            return SimpleNamespace(warmup=lambda *args, grid, **kw: ck)

        def _fake_event(enable_timing=True):
            # Return ms for `iters=40`: autotuned=0.70 ms, fast_winner=0.80 ms, slow=1.20 ms, base=1.00 ms
            cur = active_fp["current"]
            val = (
                0.70
                if cur == 0x2005
                else (0.80 if cur == 0x2004 else (1.20 if cur == 0x2003 else 1.00))
            )
            return SimpleNamespace(record=lambda: None, elapsed_time=lambda _o: val)

        def _rpc_dispatch(method: str, params: dict) -> dict:
            handler = lh.RPC_METHODS[method]
            return json.loads(handler(scheduler, **params))

        def _parity():
            if active_fp["current"] == 0x2002:
                return True, "deadbeef_corrupt"
            return True, "83734a94793b3121"

        fresh_state = lh._new_state()
        fresh_state["discovered_jits"][TARGET] = _real_base_jit
        fresh_state["recorded_calls"][TARGET] = [(base_ck, (8,), (), {})]

        dev_props = SimpleNamespace(shared_memory_per_block_optin=232448)

        with (
            tempfile.TemporaryDirectory() as td,
            patch.dict(lh._STATE, fresh_state, clear=True),
            patch.object(lh, "_get_libcuda", return_value=(_FakeLibCuda(), "fake")),
            patch.object(
                lh,
                "_extract_kernel_nodes",
                return_value=[(0x5001, orig_params)],
            ),
            patch.object(lh, "load_candidate_symbol", side_effect=_fake_load_symbol),
            patch("torch.cuda.synchronize"),
            patch("torch.cuda.current_device", return_value=0),
            patch("torch.cuda.get_device_properties", return_value=dev_props),
            patch("torch.cuda.Event", side_effect=_fake_event),
        ):
            sdir = Path(td) / "sess"
            daemon = rh.ResidentHotpatchDaemon(
                sdir,
                rpc_fn=_rpc_dispatch,
                eval_parity_fn=_parity,
                device_family="H100",
            )
            status = daemon.initialize()
            self.assertTrue(status["ready"])
            self.assertIn(TARGET, status["discovered_targets"])

            f_bad = Path(td) / "bad.py"
            f_bad.write_text(BAD_AST_CAND, encoding="utf-8")
            f_abi = Path(td) / "abi.py"
            f_abi.write_text(CAND_TEMPLATE.format(fn_name="abi_bad"), encoding="utf-8")
            f_corrupt = Path(td) / "corrupt.py"
            f_corrupt.write_text(
                CAND_TEMPLATE.format(fn_name="corrupt_kernel"), encoding="utf-8"
            )
            f_slow = Path(td) / "slow.py"
            f_slow.write_text(
                CAND_TEMPLATE.format(fn_name="slow_cand"), encoding="utf-8"
            )
            f_fast = Path(td) / "fast.py"
            f_fast.write_text(
                CAND_TEMPLATE.format(fn_name="fast_winner"), encoding="utf-8"
            )
            f_auto = Path(td) / "auto.py"
            f_auto.write_text(
                "import triton\n\n@triton.autotune(configs=[], key=[])\n@triton.jit\ndef autotuned_winner(a, b, c):\n    pass\n",
                encoding="utf-8",
            )

            t = threading.Thread(
                target=daemon.serve_forever,
                kwargs={"poll_s": 0.005, "max_requests": 11},
                daemon=True,
            )
            t.start()

            client = rh.ResidentHotpatchClient(sdir, timeout_s=5.0)
            r1 = client.eval_candidate(
                target=TARGET, candidate_file=str(f_bad), candidate_fn="my_cand"
            )
            r2 = client.eval_candidate(
                target=TARGET, candidate_file=str(f_abi), candidate_fn="abi_bad"
            )
            r3 = client.eval_candidate(
                target=TARGET,
                candidate_file=str(f_corrupt),
                candidate_fn="corrupt_kernel",
            )
            r4 = client.eval_candidate(
                target=TARGET, candidate_file=str(f_slow), candidate_fn="slow_cand"
            )
            r5 = client.eval_candidate(
                target=TARGET, candidate_file=str(f_fast), candidate_fn="fast_winner"
            )
            # Subsequent failed/slower/corrupt trials must roll back to the kept
            # winner (0x2004), NOT the original baseline (0x1000).
            r5_abi = client.eval_candidate(
                target=TARGET, candidate_file=str(f_abi), candidate_fn="abi_bad"
            )
            self.assertEqual(active_fp["current"], 0x2004)
            r5_slow = client.eval_candidate(
                target=TARGET, candidate_file=str(f_slow), candidate_fn="slow_cand"
            )
            self.assertEqual(active_fp["current"], 0x2004)
            r5_corrupt = client.eval_candidate(
                target=TARGET,
                candidate_file=str(f_corrupt),
                candidate_fn="corrupt_kernel",
            )
            self.assertEqual(active_fp["current"], 0x2004)
            r5b = client.eval_candidate(
                target=TARGET,
                candidate_file=str(f_auto),
                candidate_fn="autotuned_winner",
            )
            self.assertEqual(active_fp["current"], 0x2005)
            rb_base = client.request(
                "rollback", {"target": TARGET, "to_baseline": True}
            )
            self.assertEqual(active_fp["current"], base_fp)
            r6 = client.request("shutdown")
            t.join(timeout=5.0)

            self.assertEqual(r1["result"]["verdict"], "REJECT_AST")
            self.assertEqual(r2["result"]["verdict"], "REJECT_ABI_OR_APPLY")
            self.assertEqual(r3["result"]["verdict"], "ROLLBACK_PARITY_MISMATCH")
            self.assertTrue(r3["result"]["rollback_ok"])
            self.assertEqual(r4["result"]["verdict"], "ROLLBACK_NO_GAIN")
            self.assertEqual(r5["result"]["verdict"], "KEPT_WINNER")
            self.assertLess(r5["result"]["mean_delta_us"], 0.0)
            self.assertEqual(r5_abi["result"]["verdict"], "REJECT_ABI_OR_APPLY")
            self.assertEqual(r5_slow["result"]["verdict"], "ROLLBACK_NO_GAIN")
            self.assertEqual(
                r5_corrupt["result"]["verdict"], "ROLLBACK_PARITY_MISMATCH"
            )
            self.assertTrue(r5_corrupt["result"]["rollback_ok"])
            self.assertEqual(r5b["result"]["verdict"], "KEPT_WINNER")
            self.assertLess(r5b["result"]["mean_delta_us"], 0.0)
            self.assertTrue(rb_base["result"]["ok"])
            self.assertEqual(
                rb_base["result"]["per_target"][TARGET]["restored_to"], "original"
            )
            self.assertTrue(r6["result"]["shutdown"])

            ledger_path = sdir / "ledger.jsonl"
            summary = rh.verify_ledger(ledger_path, device_family="H100")
            self.assertTrue(summary["ok"])
            self.assertEqual(summary["total_trials"], 9)
            self.assertEqual(summary["best_kept_winner"]["candidate_fn"], "fast_winner")

            # Tamper detection check
            lines = ledger_path.read_text(encoding="utf-8").splitlines()
            tampered = json.loads(lines[2])
            tampered["verdict"] = "KEPT_WINNER"
            lines[2] = json.dumps(tampered)
            ledger_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
            bad_summary = rh.verify_ledger(ledger_path, device_family="H100")
            self.assertFalse(bad_summary["ok"])
            self.assertIn("tamper", bad_summary["error"])

    def test_daemon_survives_rpc_exceptions_and_autotuned_warmup(self) -> None:
        base_fp = 0x1000
        active_fp = {"current": base_fp}
        rolled_back = []

        with tempfile.TemporaryDirectory() as td:
            f_ok = Path(td) / "cand.py"
            f_ok.write_text(CAND_TEMPLATE.format(fn_name="my_cand"), encoding="utf-8")
            sdir = Path(td) / "sess"
            fail_mode = {"stage": "apply"}

            def _rpc(method: str, params: dict) -> dict:
                if method == "plugin_hotpatch_discover":
                    return {
                        "ok": True,
                        "discovered_targets": {TARGET: {"params": ["a", "b", "c"]}},
                    }
                if method == "plugin_hotpatch_inspect":
                    return {"ok": True, "targets": {}}
                if method == "plugin_hotpatch_apply":
                    if fail_mode["stage"] == "apply":
                        raise RuntimeError("triton compile failed")
                    active_fp["current"] = 0x2009
                    return {"ok": True, "swap_ms": 0.1, "patched_nodes": 2}
                if method == "plugin_hotpatch_bench":
                    if fail_mode["stage"] == "bench":
                        raise RuntimeError("scheduler busy")
                    return {"ok": True, "buckets": {}}
                if method == "plugin_hotpatch_rollback":
                    rolled_back.append(params.get("target"))
                    active_fp["current"] = base_fp
                    return {"ok": True, "total_rollback_ms": 0.1}
                raise RuntimeError(f"unexpected {method}")

            daemon = rh.ResidentHotpatchDaemon(
                sdir,
                rpc_fn=_rpc,
                eval_parity_fn=lambda: (True, "sig0"),
                device_family="H100",
            )
            daemon.initialize()

            # 1) Failing rpc_apply records REJECT_ABI_OR_APPLY without crashing daemon.
            r_apply = daemon.evaluate_candidate(
                target=TARGET, candidate_file=str(f_ok), candidate_fn="my_cand"
            )
            self.assertEqual(r_apply["verdict"], "REJECT_ABI_OR_APPLY")
            self.assertIn("triton compile failed", r_apply["reasons"][0])

            # 2) Failing rpc_bench rolls back candidate and records ROLLBACK_BENCH_ERROR.
            fail_mode["stage"] = "bench"
            r_bench = daemon.evaluate_candidate(
                target=TARGET, candidate_file=str(f_ok), candidate_fn="my_cand"
            )
            self.assertEqual(r_bench["verdict"], "ROLLBACK_BENCH_ERROR")
            self.assertTrue(r_bench["rollback_ok"])
            self.assertEqual(active_fp["current"], base_fp)

            # 3) Any unhandled error in handle_one_request_file writes resp and unlinks req.
            req_path = daemon.queue_dir / "req_bad1.json"
            req_path.write_text(
                json.dumps(
                    {"req_id": "bad1", "op": "eval_candidate", "args": {"bad": 1}}
                ),
                encoding="utf-8",
            )
            stop, resp = daemon.handle_one_request_file(req_path)
            self.assertFalse(stop)
            self.assertFalse(resp["ok"])
            self.assertFalse(req_path.exists())
            self.assertTrue((daemon.queue_dir / "resp_bad1.json").is_file())


if __name__ == "__main__":
    unittest.main()
