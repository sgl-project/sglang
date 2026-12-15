"""CPU checks for the optional Kimi K3 eager prefill reduce-scatter caps."""

import os
import unittest
from unittest.mock import patch

from sglang.srt.models.kimi_k3_amd.moe import KimiK3MoEHip
from sglang.srt.models.kimi_k3_amd.row_shard_o_proj import (
    _o_proj_rs_max_rows_per_rank,
    _row_chunk_bounds,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

CAP = "SGLANG_ROCM_K3_RS_64MB_CAP"
O_PROJ = "SGLANG_ROCM_K3_O_PROJ_RS_MAX_ROWS_PER_RANK"
SHARED = "SGLANG_ROCM_K3_SHARED_RS_MAX_ROWS_PER_RANK"


class TestKimiK3ReduceScatterChunks(unittest.TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ))
        for name in (CAP, O_PROJ, SHARED):
            os.environ.pop(name, None)

    def test_default_and_opt_in_at_tp8(self):
        for rows in (2048, 3072):
            with self.subTest(rows=rows):
                self.assertIsNone(_o_proj_rs_max_rows_per_rank(8, 7168, 2))
                self.assertEqual(len(_row_chunk_bounds(rows, 3)), 3)
                self.assertEqual(len(KimiK3MoEHip._shared_chunk_bounds(None, rows)), 3)
                with patch.dict(os.environ, {CAP: "1"}):
                    cap = _o_proj_rs_max_rows_per_rank(8, 7168, 2)
                    self.assertEqual(cap, 512)
                    expected = [(i, i + 512) for i in range(0, rows, 512)]
                    self.assertEqual(_row_chunk_bounds(rows, 3, cap), expected)
                    self.assertEqual(
                        KimiK3MoEHip._shared_chunk_bounds(None, rows), expected
                    )

    def test_per_site_overrides(self):
        os.environ.update({O_PROJ: "256", SHARED: "256"})
        self.assertEqual(_o_proj_rs_max_rows_per_rank(8, 7168, 2), 256)
        default = KimiK3MoEHip._shared_chunk_bounds(None, 2048)
        self.assertEqual(len(default), 3)
        os.environ[CAP] = "true"
        self.assertEqual(len(KimiK3MoEHip._shared_chunk_bounds(None, 2048)), 8)
        os.environ.update({O_PROJ: "0", SHARED: "0"})
        self.assertIsNone(_o_proj_rs_max_rows_per_rank(8, 7168, 2))
        self.assertEqual(KimiK3MoEHip._shared_chunk_bounds(None, 2048), default)


if __name__ == "__main__":
    unittest.main()
