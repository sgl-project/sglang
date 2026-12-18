import sys
import types
import unittest
from unittest.mock import patch

import torch

from sglang.srt.layers.attention.dsa import prims_ts
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


class _Wrapper:
    plans = []

    def plan(self, *args, **kwargs):
        self.plans.append((args, kwargs))


class TestDSAPrimsTSPrecompile(CustomTestCase):
    def setUp(self):
        _Wrapper.plans = []
        self.sparse_mla = prims_ts.PrimsTSSparseMLA(torch.device("cuda", 0))

    def prepare(self, module, max_rows):
        with patch.dict(sys.modules, {"flashinfer.attention.prims_ts": module}):
            self.sparse_mla.prepare(heads=12, max_rows=max_rows, width=2048)

    def test_precompiles_exact_rows_then_plans(self):
        calls = []
        module = types.SimpleNamespace(
            BatchSparseMLADecodePagedTSWrapper=_Wrapper,
            precompile_prims_ts_sparse_mla_decode=lambda *a, **k: (
                calls.append((a, k)) or 3
            ),
        )
        self.prepare(module, max_rows=4096)
        ((args, kwargs),) = calls
        self.assertEqual(args[1], 12)
        self.assertEqual(list(args[2]), list(range(1, 1025)))
        self.assertEqual(kwargs["max_q_len"], 1)
        self.assertFalse(kwargs["packed_query"])
        self.assertEqual(kwargs["max_topk"], 2048)
        # 1024 exact rows plus the 2048 and 4096 packed capacities
        self.assertEqual(len(_Wrapper.plans), 1026)

    def test_plans_serially_without_precompile(self):
        module = types.SimpleNamespace(BatchSparseMLADecodePagedTSWrapper=_Wrapper)
        self.prepare(module, max_rows=8)
        self.assertEqual(len(_Wrapper.plans), 8)

    def test_precompile_failure_falls_back(self):
        def fail(*args, **kwargs):
            raise RuntimeError("worker pool unavailable")

        module = types.SimpleNamespace(
            BatchSparseMLADecodePagedTSWrapper=_Wrapper,
            precompile_prims_ts_sparse_mla_decode=fail,
        )
        self.prepare(module, max_rows=8)
        self.assertEqual(len(_Wrapper.plans), 8)


if __name__ == "__main__":
    unittest.main()
