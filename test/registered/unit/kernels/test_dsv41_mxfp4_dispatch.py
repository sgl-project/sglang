"""CPU contracts of the mxfp4_sparse_mla backend: dispatch table and split policy."""

import unittest

from sglang.kernels.ops.attention.dsv4.mxfp4_kv_cache import attention_hip, dispatch
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class TestDSV41MXFP4Dispatch(CustomTestCase):
    def test_report_names_every_kernel_family(self):
        info = dispatch.describe("gfx950")
        self.assertEqual(info["backend"], "mxfp4_sparse_mla")
        self.assertEqual(info["dispatch_version"], dispatch.DISPATCH_VERSION)
        self.assertEqual(set(info["families"]), set(dispatch.FAMILIES))
        self.assertTrue(all(info["families"][f] for f in dispatch.FAMILIES))

    def test_unknown_arch_is_rejected(self):
        with self.assertRaises(ValueError):
            dispatch.describe("gfx942")


class TestDSV41MXFP4SplitPolicy(CustomTestCase):
    def test_decode_splits_only_compressed_rows_up_to_the_program_target(self):
        # SWA-only rows with a 128-key (2-tile) window never split.
        for n in (1, 16, 17, 128):
            self.assertEqual(attention_hip.decode_splits(n, 32, 128, 0), 1)
        # A 192-key window splits to one tile per program while the grid is small.
        self.assertEqual(attention_hip.decode_splits(32, 32, 192, 0), 3)
        self.assertEqual(attention_hip.decode_splits(48, 32, 192, 0), 2)
        self.assertEqual(attention_hip.decode_splits(128, 32, 192, 0), 1)
        # 8 rows x 2 head tiles = 16 programs, split toward 384 programs.
        self.assertEqual(attention_hip.decode_splits(8, 32, 128, 2048), 24)
        # Splits never exceed the number of 64-key tiles.
        self.assertEqual(attention_hip.decode_splits(1, 16, 64, 64), 2)
        # A grid that already reaches the target keeps one program.
        self.assertEqual(attention_hip.decode_splits(256, 32, 128, 512), 1)

    def test_prefill_splits_only_short_chunks_with_a_compressed_stream(self):
        self.assertEqual(attention_hip.prefill_splits(4096, 32, 128, 2048), 1)
        self.assertEqual(attention_hip.prefill_splits(8, 32, 128, 0), 1)
        self.assertEqual(attention_hip.prefill_splits(128, 32, 128, 2048), 4)


if __name__ == "__main__":
    unittest.main()
