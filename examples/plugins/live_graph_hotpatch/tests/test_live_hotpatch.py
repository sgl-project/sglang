#!/usr/bin/env python3.12
"""CPU-only verification tests for generalized multi-kernel live_hotpatch.py (WS2 + WS3)."""

from __future__ import annotations

import ctypes
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path.insert(0, str(ROOT))

from sglang_live_graph_hotpatch import live_hotpatch as lh


class LiveHotpatchCpuTest(unittest.TestCase):
    def test_01_parse_target_specs_dedup_and_validation(self) -> None:
        parsed = lh.parse_target_specs(lh.DEFAULT_TARGETS)
        self.assertEqual(
            parsed,
            [
                ("sglang.kernels.ops.attention.decode_attention", "_fwd_kernel_stage1"),
                ("sglang.kernels.ops.attention.decode_attention", "_fwd_grouped_kernel_stage1"),
                ("sglang.kernels.ops.attention.decode_attention", "_fwd_kernel_stage2"),
            ],
        )
        # Dedup
        dup = lh.parse_target_specs("a.b:fn1, a.b:fn1 , c.d:fn2")
        self.assertEqual(dup, [("a.b", "fn1"), ("c.d", "fn2")])
        # Reject invalid
        with self.assertRaises(ValueError):
            lh.parse_target_specs("missing_colon")
        with self.assertRaises(ValueError):
            lh.parse_target_specs("  ,  ")

    def test_02_abi_safety_gate_accepts_valid_and_rejects_all_hazards(self) -> None:
        base = {
            "func_ptr": 0x1000,
            "block_dim_x": 128,
            "shared_bytes": 4096,
            "global_scratch_size": 0,
            "profile_scratch_size": 0,
        }
        good = {
            "func_ptr": 0x2000,
            "block_dim_x": 64,
            "shared_bytes": 8192,
            "global_scratch_size": 0,
            "profile_scratch_size": 0,
        }
        v_ok = lh.validate_abi_compatibility(base, good)
        self.assertTrue(v_ok["ok"], v_ok)
        self.assertEqual(v_ok["block_dim_x_change"], (128, 64))

        # Identical CUfunction rejected when require_distinct_func=True
        v_same = lh.validate_abi_compatibility(base, dict(good, func_ptr=0x1000))
        self.assertFalse(v_same["ok"])
        self.assertTrue(any("identical" in r for r in v_same["reasons"]))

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
        self.assertEqual((patched.gridDimX, patched.gridDimY, patched.gridDimZ), (32, 8, 1))
        # Original unmutated
        self.assertEqual(int(orig.func), 0xAAAA)
        self.assertEqual(orig.blockDimX, 128)
        self.assertEqual(orig.sharedMemBytes, 2048)

    def test_04_load_candidate_symbol_from_agent_file(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "cand.py"
            p.write_text("def my_kernel(x):\n    return x * 2\n", encoding="utf-8")
            fn = lh.load_candidate_symbol(str(p), "my_kernel")
            self.assertEqual(fn(21), 42)
            with self.assertRaises(AttributeError):
                lh.load_candidate_symbol(str(p), "missing_fn")

    def test_05_validate_candidate_file_ast_catches_syntax_decorator_and_param_bugs(self) -> None:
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

            # Param mismatch rejected
            r_par = lh.validate_candidate_file_ast(
                str(good_p), "my_kern", baseline_params=["Q", "K", "V"]
            )
            self.assertFalse(r_par["ok"])
            self.assertTrue(any("parameter list mismatch" in r for r in r_par["reasons"]))

            # Missing @triton.jit rejected
            no_dec = Path(td) / "nodec.py"
            no_dec.write_text("def plain(x):\n    return x\n", encoding="utf-8")
            r_dec = lh.validate_candidate_file_ast(str(no_dec), "plain")
            self.assertFalse(r_dec["ok"])
            self.assertTrue(any("missing @triton.jit" in r for r in r_dec["reasons"]))

            # Syntax error rejected
            bad_syn = Path(td) / "syn.py"
            bad_syn.write_text("def broken(:\n", encoding="utf-8")
            r_syn = lh.validate_candidate_file_ast(str(bad_syn), "broken")
            self.assertFalse(r_syn["ok"])
            self.assertTrue(any("SyntaxError" in r for r in r_syn["reasons"]))

    def test_06_plugin_registration_opt_in_guard(self) -> None:
        import os
        import sglang_live_graph_hotpatch as plugin

        old_new = os.environ.pop(plugin.ENABLE_ENV, None)
        old_leg = os.environ.pop(plugin.LEGACY_ENABLE_ENV, None)
        try:
            self.assertFalse(plugin.is_enabled())
            os.environ[plugin.ENABLE_ENV] = "1"
            self.assertTrue(plugin.is_enabled())
        finally:
            os.environ.pop(plugin.ENABLE_ENV, None)
            os.environ.pop(plugin.LEGACY_ENABLE_ENV, None)
            if old_new is not None:
                os.environ[plugin.ENABLE_ENV] = old_new
            if old_leg is not None:
                os.environ[plugin.LEGACY_ENABLE_ENV] = old_leg

    def test_07_autodiscover_metadata_and_rpc_registration(self) -> None:
        self.assertIn("plugin_hotpatch_discover", lh.RPC_METHODS)
        self.assertEqual(lh.RPC_METHODS["plugin_hotpatch_discover"], "rpc_discover")

        class _FakeJit:
            src = "def fake_triton_kern(X, Y, N, BLOCK_SIZE: tl.constexpr):\n    pass\n"
            def fn(self, X, Y, N, BLOCK_SIZE):
                pass

        meta = lh.extract_jit_metadata(_FakeJit(), "fake_triton_kern")
        self.assertEqual(meta["symbol"], "fake_triton_kern")
        self.assertEqual(meta["params"], ["X", "Y", "N", "BLOCK_SIZE"])
        self.assertEqual(meta["num_params"], 4)

    def test_08_multirank_receipt_protocol(self) -> None:
        src_hp = Path(lh.__file__).read_text(encoding="utf-8")
        self.assertIn(".rank{tp_rank}", src_hp)
        self.assertIn("plugin_hotpatch_discover", src_hp)

    def test_09_speculative_dflash_graph_collection(self) -> None:
        from types import SimpleNamespace as NS

        class _FakeGraph:
            def __init__(self, tag):
                self.tag = tag
            def raw_cuda_graph(self):
                return 1
            def raw_cuda_graph_exec(self):
                return 2

        g_t1, g_t2, g_d1, g_d2 = _FakeGraph("t1"), _FakeGraph("t2"), _FakeGraph("d1"), _FakeGraph("d2")
        fake_sched = NS(
            tp_worker=NS(
                model_runner=NS(graph_runner=NS(graphs={1: g_t1, 2: g_t2})),
                target_worker=NS(model_runner=NS(graph_runner=NS(graphs={1: g_t1, 2: g_t2}))),
                draft_runner=NS(decode_cuda_graph_runner=NS(backend=NS(_graphs={1: g_d1, 2: g_d2}))),
            )
        )
        collected = lh._collect_scheduler_graphs(fake_sched)
        self.assertEqual(len(collected), 4)
        self.assertIn("1", collected)
        self.assertIn("draft:1", collected)
        self.assertIs(collected["draft:2"], g_d2)


if __name__ == "__main__":
    unittest.main(verbosity=2)
