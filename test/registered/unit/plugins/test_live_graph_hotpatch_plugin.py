"""CPU tests for the live_graph_hotpatch example plugin against this SGLang tree."""

import contextlib
import ctypes
import os
import sys
import tomllib
import unittest
from importlib.metadata import EntryPoint
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import create_autospec, patch

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.managers.io_struct import RpcReqInput  # noqa: E402
from sglang.srt.managers.scheduler import Scheduler  # noqa: E402
from sglang.srt.model_executor.runner_backend import FullCudaGraphBackend  # noqa: E402
from sglang.srt.plugins import GENERAL_PLUGINS_GROUP, load_plugins  # noqa: E402
from sglang.srt.plugins.hook_registry import HookRegistry  # noqa: E402

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

PLUGIN_DIR = (
    Path(__file__).resolve().parents[4] / "examples" / "plugins" / "live_graph_hotpatch"
)
PLUGIN_PACKAGE = "sglang_live_graph_hotpatch"
TARGET = "fake.mod:my_cand"


@contextlib.contextmanager
def _plugin_loaded():
    """Load the live_graph_hotpatch plugin through its pyproject.toml entry point."""
    pyproject = tomllib.loads((PLUGIN_DIR / "pyproject.toml").read_text())
    declared = pyproject["project"]["entry-points"][GENERAL_PLUGINS_GROUP]
    entry_points = [
        EntryPoint(name=name, value=value, group=GENERAL_PLUGINS_GROUP)
        for name, value in declared.items()
    ]
    orig_cg_init = torch.cuda.CUDAGraph.__init__
    with (
        patch.object(sys, "path", [str(PLUGIN_DIR), *sys.path]),
        patch.dict(os.environ, {"SGLANG_LIVE_GRAPH_HOTPATCH": "1"}),
        patch("sglang.srt.plugins.entry_points", return_value=entry_points),
        patch("sglang.srt.plugins._plugins_loaded", False),
        patch.object(Scheduler, "handle_rpc_request", Scheduler.handle_rpc_request),
    ):
        try:
            load_plugins()
            yield
        finally:
            torch.cuda.CUDAGraph.__init__ = orig_cg_init
            HookRegistry.reset()
            for name in [m for m in sys.modules if m.split(".")[0] == PLUGIN_PACKAGE]:
                del sys.modules[name]


class _FakeCompiledKernel:
    def __init__(self, func_ptr: int, *, shared: int = 4096):
        self.function = func_ptr
        self.metadata = SimpleNamespace(
            num_warps=4,
            num_stages=2,
            shared=shared,
            global_scratch_size=0,
            profile_scratch_size=0,
        )
        self.src = SimpleNamespace(
            signature={"a": "*fp16", "b": "*fp16", "c": "i32"},
            constants={"BLOCK": 64},
        )

    def _init_handles(self) -> None:
        return None


class TestLiveGraphHotpatchPlugin(CustomTestCase):
    def test_entry_point_registers_with_single_env_var_and_runs_daemon_end_to_end(self):
        """Setting only SGLANG_LIVE_GRAPH_HOTPATCH=1 must install hooks, route RPCs
        through Scheduler.handle_rpc_request, reject busy bench, and drive
        ResidentHotpatchDaemon against the real rpc_* handlers."""
        with _plugin_loaded(), TemporaryDirectory() as td:
            from sglang_live_graph_hotpatch import live_hotpatch as lh
            from sglang_live_graph_hotpatch import resident_harness as rh

            self.assertTrue(lh._STATE["installed"])

            base_fp = 0x1000
            active_fp = {"current": base_fp}

            class _FakeGraph:
                def raw_cuda_graph(self) -> int:
                    return 1

                def raw_cuda_graph_exec(self) -> int:
                    return 101

                def replay(self) -> None:
                    pass

            orig_params = lh._CUDAKernelNodeParams()
            orig_params.func = ctypes.c_void_p(base_fp)
            orig_params.gridDimX, orig_params.gridDimY, orig_params.gridDimZ = 4, 1, 1
            orig_params.blockDimX, orig_params.blockDimY, orig_params.blockDimZ = (
                128,
                1,
                1,
            )
            orig_params.sharedMemBytes = 4096

            class _FakeLibCuda:
                def cuGraphExecKernelNodeSetParams(self, raw_exec, node_ptr, p_ptr):
                    p = ctypes.cast(
                        p_ptr, ctypes.POINTER(lh._CUDAKernelNodeParams)
                    ).contents
                    active_fp["current"] = int(p.func or 0)
                    return 0

            backend = object.__new__(FullCudaGraphBackend)
            backend._graphs = {1: _FakeGraph()}

            scheduler = create_autospec(Scheduler, instance=True)
            scheduler.tp_rank = 0
            scheduler.tp_size = 1
            scheduler.draft_worker = None
            scheduler.is_fully_idle.return_value = True
            scheduler.tp_worker = SimpleNamespace(
                model_runner=SimpleNamespace(
                    decode_cuda_graph_runner=SimpleNamespace(backend=backend)
                )
            )

            import triton

            from sglang.srt.managers import scheduler as scheduler_module

            @triton.jit
            def _real_base_jit(a, b, c):
                pass

            lh._STATE["discovered_jits"][TARGET] = _real_base_jit
            lh._STATE["recorded_calls"][TARGET] = [
                (_FakeCompiledKernel(base_fp), (4,), (), {})
            ]

            class _FakeEngine:
                def collective_rpc(self, method: str, **parameters):
                    req = RpcReqInput(method=method, parameters=parameters)
                    out = Scheduler.handle_rpc_request(scheduler, req)
                    if not out.success:
                        raise RuntimeError(out.message)
                    return out

            cand_path = Path(td) / "winner.py"
            cand_path.write_text(
                "import triton\n\n@triton.jit\ndef winner(a, b, c):\n    pass\n",
                encoding="utf-8",
            )
            winner_ck = _FakeCompiledKernel(0x2000)
            dev_props = SimpleNamespace(shared_memory_per_block_optin=232448)

            def _fake_event(enable_timing=True):
                val = 0.80 if active_fp["current"] == 0x2000 else 1.00
                return SimpleNamespace(record=lambda: None, elapsed_time=lambda _o: val)

            with (
                patch.object(
                    scheduler_module,
                    "control_request_all_gather_object",
                    side_effect=lambda err: [err],
                ),
                patch.object(lh, "_get_libcuda", return_value=(_FakeLibCuda(), "fake")),
                patch.object(
                    lh, "_extract_kernel_nodes", return_value=[(0x5001, orig_params)]
                ),
                patch.object(
                    lh,
                    "load_candidate_symbol",
                    return_value=SimpleNamespace(
                        warmup=lambda *args, grid, **kw: winner_ck
                    ),
                ),
                patch("torch.cuda.synchronize"),
                patch("torch.cuda.current_device", return_value=0),
                patch("torch.cuda.get_device_properties", return_value=dev_props),
                patch("torch.cuda.Event", side_effect=_fake_event),
            ):
                rpc_fn = rh.make_engine_rpc_fn(_FakeEngine(), Path(td) / "replies")
                daemon = rh.ResidentHotpatchDaemon(
                    Path(td) / "sess",
                    rpc_fn=rpc_fn,
                    eval_parity_fn=lambda: (True, "sig_ok"),
                )
                status = daemon.initialize()
                self.assertIn(TARGET, status["discovered_targets"])

                rec = daemon.evaluate_candidate(
                    target=TARGET,
                    candidate_file=str(cand_path),
                    candidate_fn="winner",
                )
                self.assertEqual(rec["verdict"], "KEPT_WINNER")
                self.assertEqual(active_fp["current"], 0x2000)

                # A subsequent candidate that fails the ABI gate raises through
                # collective_rpc and rolls back; the kept winner (0x2000) must
                # remain installed rather than reverting to baseline (0x1000).
                bad_ck = _FakeCompiledKernel(0x2001, shared=512000)
                with patch.object(
                    lh,
                    "load_candidate_symbol",
                    return_value=SimpleNamespace(
                        warmup=lambda *args, grid, **kw: bad_ck
                    ),
                ):
                    rec_bad = daemon.evaluate_candidate(
                        target=TARGET,
                        candidate_file=str(cand_path),
                        candidate_fn="winner",
                    )
                self.assertEqual(rec_bad["verdict"], "REJECT_ABI_OR_APPLY")
                self.assertEqual(active_fp["current"], 0x2000)

                # Busy scheduler must reject plugin_hotpatch_bench.
                scheduler.is_fully_idle.return_value = False
                req = RpcReqInput(
                    method="plugin_hotpatch_bench", parameters={"targets": [TARGET]}
                )
                out = Scheduler.handle_rpc_request(scheduler, req)
                self.assertFalse(out.success)
                self.assertIn("idle scheduler", out.message)


if __name__ == "__main__":
    unittest.main()
