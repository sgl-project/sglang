"""CPU unit tests for sglang_live_graph_hotpatch.live_hotpatch."""

from __future__ import annotations

import ctypes
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from sglang.srt.model_executor.runner_backend import FullCudaGraphBackend
from sglang.srt.speculative.dflash_worker_v2 import DFlashWorkerV2
from sglang.srt.speculative.eagle_worker_v2 import EAGLEWorkerV2
import sglang_live_graph_hotpatch as plugin
from sglang_live_graph_hotpatch import live_hotpatch as lh


class _FakeGraph:
    def __init__(self, tag: str):
        self.tag = tag

    def raw_cuda_graph(self) -> int:
        return 1

    def raw_cuda_graph_exec(self) -> int:
        return 2


def _make_full_runner(graphs: dict):
    backend = object.__new__(FullCudaGraphBackend)
    backend._graphs = graphs
    return SimpleNamespace(backend=backend)


class LiveHotpatchCpuTest(unittest.TestCase):
    def test_01_parse_target_specs_dedup_and_validation(self) -> None:
        parsed = lh.parse_target_specs(lh.DEFAULT_TARGETS)
        self.assertEqual(
            parsed,
            [
                ("sglang.kernels.ops.attention.decode_attention", "_fwd_kernel_stage1"),
                (
                    "sglang.kernels.ops.attention.decode_attention",
                    "_fwd_grouped_kernel_stage1",
                ),
                ("sglang.kernels.ops.attention.decode_attention", "_fwd_kernel_stage2"),
            ],
        )
        dup = lh.parse_target_specs("a.b:fn1, a.b:fn1 , c.d:fn2")
        self.assertEqual(dup, [("a.b", "fn1"), ("c.d", "fn2")])
        with self.assertRaises(ValueError):
            lh.parse_target_specs("missing_colon")
        with self.assertRaises(ValueError):
            lh.parse_target_specs("  ,  ")

    def test_02_abi_safety_gate_checks_signature_constexpr_and_resources(self) -> None:
        base = {
            "func_ptr": 0x1000,
            "block_dim_x": 128,
            "shared_bytes": 4096,
            "global_scratch_size": 0,
            "profile_scratch_size": 0,
            "signature": (("a", "*fp16"), ("b", "*fp16"), ("n", "i32")),
            "constexpr_keys": ("BLOCK",),
        }
        good = dict(base, func_ptr=0x2000, block_dim_x=64, shared_bytes=8192)
        v_ok = lh.validate_abi_compatibility(base, good)
        self.assertTrue(v_ok["ok"], v_ok)
        self.assertEqual(v_ok["block_dim_x_change"], (128, 64))

        # Identical CUfunction rejected
        v_same = lh.validate_abi_compatibility(base, dict(good, func_ptr=0x1000))
        self.assertFalse(v_same["ok"])
        self.assertTrue(any("identical" in r for r in v_same["reasons"]))

        # Compiled signature mismatch rejected (e.g. runtime param turned constexpr)
        v_sig = lh.validate_abi_compatibility(
            base,
            dict(good, signature=(("a", "*fp16"), ("b", "*fp16"))),
        )
        self.assertFalse(v_sig["ok"])
        self.assertTrue(any("signature" in r for r in v_sig["reasons"]))

        # Constexpr position mismatch rejected
        v_ce = lh.validate_abi_compatibility(
            base,
            dict(good, constexpr_keys=("BLOCK", "n")),
        )
        self.assertFalse(v_ce["ok"])
        self.assertTrue(any("constexpr" in r for r in v_ce["reasons"]))

        # Scratch mismatch rejected
        v_scratch = lh.validate_abi_compatibility(
            base, dict(good, global_scratch_size=1024)
        )
        self.assertFalse(v_scratch["ok"])
        self.assertTrue(any("global_scratch_size" in r for r in v_scratch["reasons"]))

        # Excessive shared memory rejected
        v_smem = lh.validate_abi_compatibility(
            base, dict(good, shared_bytes=300000), max_shared_bytes=232448
        )
        self.assertFalse(v_smem["ok"])
        self.assertTrue(any("sharedMemBytes" in r for r in v_smem["reasons"]))

        # Non-warp-multiple blockDimX rejected
        v_blk = lh.validate_abi_compatibility(base, dict(good, block_dim_x=48))
        self.assertFalse(v_blk["ok"])
        self.assertTrue(any("blockDimX" in r for r in v_blk["reasons"]))

    def test_03_clone_kernel_node_params_preserves_original_for_rollback(self) -> None:
        orig = lh._CUDAKernelNodeParams()
        orig.func = ctypes.c_void_p(0xAAAA)
        orig.gridDimX, orig.gridDimY, orig.gridDimZ = 32, 8, 1
        orig.blockDimX, orig.blockDimY, orig.blockDimZ = 128, 1, 1
        orig.sharedMemBytes = 2048

        patched = lh.clone_kernel_node_params(orig, 0xBBBB, 64, 4096)
        self.assertEqual(int(patched.func), 0xBBBB)
        self.assertEqual(patched.blockDimX, 64)
        self.assertEqual(patched.sharedMemBytes, 4096)
        self.assertEqual(
            (patched.gridDimX, patched.gridDimY, patched.gridDimZ), (32, 8, 1)
        )
        self.assertEqual(int(orig.func), 0xAAAA)
        self.assertEqual(orig.blockDimX, 128)
        self.assertEqual(orig.sharedMemBytes, 2048)

    def test_04_load_candidate_symbol_from_file(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "cand.py"
            p.write_text("def my_kernel(x):\n    return x * 2\n", encoding="utf-8")
            fn = lh.load_candidate_symbol(str(p), "my_kernel")
            self.assertEqual(fn(21), 42)
            with self.assertRaises(AttributeError):
                lh.load_candidate_symbol(str(p), "missing_fn")

    def test_05_validate_candidate_file_ast_checks_syntax_decorator_and_params(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as td:
            good_p = Path(td) / "good.py"
            good_p.write_text(
                "import triton\n\n@triton.jit\ndef my_kern(Q, K, V, stride_q):\n    pass\n",
                encoding="utf-8",
            )
            r_ok = lh.validate_candidate_file_ast(
                str(good_p), "my_kern", baseline_params=["Q", "K", "V", "stride_q"]
            )
            self.assertTrue(r_ok["ok"], r_ok)
            self.assertEqual(r_ok["num_params"], 4)

            r_par = lh.validate_candidate_file_ast(
                str(good_p), "my_kern", baseline_params=["Q", "K", "V"]
            )
            self.assertFalse(r_par["ok"])
            self.assertTrue(
                any("parameter list mismatch" in r for r in r_par["reasons"])
            )

            no_dec = Path(td) / "nodec.py"
            no_dec.write_text("def plain(x):\n    return x\n", encoding="utf-8")
            r_dec = lh.validate_candidate_file_ast(str(no_dec), "plain")
            self.assertFalse(r_dec["ok"])
            self.assertTrue(any("missing @triton.jit" in r for r in r_dec["reasons"]))

            bad_syn = Path(td) / "syn.py"
            bad_syn.write_text("def broken(:\n", encoding="utf-8")
            r_syn = lh.validate_candidate_file_ast(str(bad_syn), "broken")
            self.assertFalse(r_syn["ok"])
            self.assertTrue(any("SyntaxError" in r for r in r_syn["reasons"]))

    def test_06_plugin_registration_opt_in_guard(self) -> None:
        old = os.environ.pop(plugin.ENABLE_ENV, None)
        try:
            self.assertFalse(plugin.is_enabled())
            os.environ[plugin.ENABLE_ENV] = "1"
            self.assertTrue(plugin.is_enabled())
        finally:
            os.environ.pop(plugin.ENABLE_ENV, None)
            if old is not None:
                os.environ[plugin.ENABLE_ENV] = old

    def test_07_autodiscover_metadata_and_rpc_registration(self) -> None:
        self.assertIn("plugin_hotpatch_discover", lh.RPC_METHODS)
        self.assertIs(lh.RPC_METHODS["plugin_hotpatch_discover"], lh.rpc_discover)

        class _FakeJit:
            src = "def fake_triton_kern(X, Y, N, BLOCK_SIZE: tl.constexpr):\n    pass\n"

            def fn(self, X, Y, N, BLOCK_SIZE):
                pass

        meta = lh.extract_jit_metadata(_FakeJit(), "fake_triton_kern")
        self.assertEqual(meta["symbol"], "fake_triton_kern")
        self.assertEqual(meta["params"], ["X", "Y", "N", "BLOCK_SIZE"])
        self.assertEqual(meta["num_params"], 4)

    def test_07b_rpc_hook_gathers_multi_rank_errors_and_ok_false(self) -> None:
        import json
        from unittest.mock import patch

        from sglang.srt.managers import scheduler as scheduler_module

        sched = SimpleNamespace(tp_rank=0, tp_size=2)
        recv_req = SimpleNamespace(
            method="plugin_hotpatch_apply",
            parameters={},
        )

        # Rank 0 succeeds, rank 1 fails -> collective returns success=False.
        with (
            patch.dict(
                lh.RPC_METHODS,
                {"plugin_hotpatch_apply": lambda _s, **_kw: json.dumps({"ok": True})},
            ),
            patch.object(
                scheduler_module,
                "control_request_all_gather_object",
                return_value=[None, "rank=1: FileNotFoundError: missing.py"],
            ),
        ):
            out = lh._rpc_hook(lambda _s, _r: None, sched, recv_req)
            self.assertFalse(out.success)
            self.assertIn("rank=1", out.message)

        # Handler returning {"ok": false} is treated as a rank error too.
        seen_errors = []

        def _capture_gather(err):
            seen_errors.append(err)
            return [err, None]

        with (
            patch.dict(
                lh.RPC_METHODS,
                {
                    "plugin_hotpatch_apply": lambda _s, **_kw: json.dumps(
                        {"ok": False, "error": "abi mismatch"}
                    )
                },
            ),
            patch.object(
                scheduler_module,
                "control_request_all_gather_object",
                side_effect=_capture_gather,
            ),
        ):
            out = lh._rpc_hook(lambda _s, _r: None, sched, recv_req)
            self.assertFalse(out.success)
            self.assertEqual(seen_errors, ["rank=0: abi mismatch"])
            self.assertIn("abi mismatch", out.message)

    def test_08_collect_scheduler_graphs_for_dflash_and_eagle_v2(self) -> None:
        g_t1, g_t2 = _FakeGraph("t1"), _FakeGraph("t2")
        g_d1, g_d2, g_aux = _FakeGraph("d1"), _FakeGraph("d2"), _FakeGraph("aux")

        dflash_worker = object.__new__(DFlashWorkerV2)
        dflash_worker.draft_model_runner = SimpleNamespace(
            decode_cuda_graph_runner=_make_full_runner({1: g_d1, 2: g_d2})
        )
        dflash_worker._aux_graph_runner = SimpleNamespace(graphs={1: g_aux})

        sched_dflash = SimpleNamespace(
            tp_worker=SimpleNamespace(
                model_runner=SimpleNamespace(
                    decode_cuda_graph_runner=_make_full_runner({1: g_t1, 2: g_t2})
                )
            ),
            draft_worker=dflash_worker,
        )
        collected = lh._collect_scheduler_graphs(sched_dflash)
        self.assertEqual(
            set(collected), {"1", "2", "draft:1", "draft:2", "draft_aux:1"}
        )
        self.assertIs(collected["draft:2"], g_d2)
        self.assertIs(collected["draft_aux:1"], g_aux)

        g_ed, g_ee = _FakeGraph("ed"), _FakeGraph("ee")
        eagle_worker = object.__new__(EAGLEWorkerV2)
        eagle_worker._draft_worker = SimpleNamespace(
            cuda_graph_runner=_make_full_runner({1: g_ed}),
            cuda_graph_runner_for_draft_extend=_make_full_runner({1: g_ee}),
        )
        sched_eagle = SimpleNamespace(
            tp_worker=SimpleNamespace(
                model_runner=SimpleNamespace(
                    decode_cuda_graph_runner=_make_full_runner({1: g_t1})
                )
            ),
            draft_worker=eagle_worker,
        )
        collected_eagle = lh._collect_scheduler_graphs(sched_eagle)
        self.assertEqual(set(collected_eagle), {"1", "draft:1", "draft_extend:1"})
        self.assertIs(collected_eagle["draft:1"], g_ed)
        self.assertIs(collected_eagle["draft_extend:1"], g_ee)


if __name__ == "__main__":
    unittest.main(verbosity=2)
