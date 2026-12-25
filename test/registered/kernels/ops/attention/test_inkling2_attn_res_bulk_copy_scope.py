"""The Inkling2 attn_res bulk GMEM->SMEM copy must be CTA-scoped.

The CuTe DSL's ``CopyBulkG2SOp`` lowers unconditionally to the
cluster-scoped ``cp.async.bulk.shared::cluster.global``. On sm_120 that
form is not hardware-optimised, so the driver falls back to a syscall
trampoline: it raises ``cuLimit(STACK_SIZE)`` from 1024 to 13552 and
reserves a device local-memory pool of
``stack_size * 1536 resident threads/SM * 170 SMs`` -- about 3.13 GiB on a
5090 -- for the lifetime of the process.

The destination is always the executing CTA's own shared memory and the
deployed ``cluster_size`` is 1, so the cluster scope carries no extra
meaning and the CTA-scoped form is semantically identical while costing
0.000 GiB.

These tests are source-level on purpose: they assert the *instruction
form* the kernel emits, which is the thing that determines the pool, and
they do so without requiring an sm_120 device.
"""

import inspect
import re
import unittest

from sglang.kernels.ops.attention import inkling2_attn_res as attn_res
from sglang.kernels.ops.attention.flash_attn.cute import copy_utils
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=20, stage="base-b-kernel-unit", runner_config="1-gpu-small")


class TestInkling2AttnResBulkCopyScope(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = inspect.getsource(attn_res)

    def test_kernel_does_not_use_cluster_scoped_bulk_copy(self):
        """The kernel must not build a cluster-scoped bulk copy atom."""
        # CopyBulkG2SOp appears in the docstring of bulk_g2s_cta as the
        # thing being replaced; it must not appear as an actual call.
        offending = re.findall(r"CopyBulkG2SOp\(\)", self.source)
        self.assertEqual(
            offending,
            [],
            "the Inkling2 attn_res kernel still constructs a "
            "CopyBulkG2SOp (cluster-scoped bulk TMA)",
        )

    def test_kernel_uses_the_cta_scoped_helper(self):
        """The two GMEM->SMEM loads must go through bulk_g2s_cta."""
        self.assertIn(
            "def bulk_g2s_cta(",
            self.source,
            "the Inkling2 attn_res kernel has no CTA-scoped bulk copy helper",
        )
        self.assertEqual(
            self.source.count("self.bulk_g2s_cta("),
            2,
            "expected both GMEM->SMEM loads (g2s_load_X_row, g2s_load_A) "
            "to use the CTA-scoped helper",
        )

    def test_cta_scoped_helper_emits_cta_scoped_ptx(self):
        """The helper must emit cp.async.bulk.shared::cta.global."""
        helper_source = inspect.getsource(copy_utils.cpasync_bulk_g2s)
        self.assertIn(
            "cp.async.bulk.shared::cta.global",
            helper_source,
            "cpasync_bulk_g2s no longer emits the CTA-scoped bulk copy",
        )
        self.assertNotIn(
            "cp.async.bulk.shared::cluster.global",
            helper_source,
            "cpasync_bulk_g2s emits a cluster-scoped bulk copy",
        )

    def test_bulk_copy_byte_count_is_unchanged(self):
        """The transaction size must still be X_load_bytes."""
        helper_source = inspect.getsource(attn_res.AttnResFwdKernel.bulk_g2s_cta)
        self.assertIn(
            "self.X_load_bytes",
            helper_source,
            "the CTA-scoped copy no longer transfers X_load_bytes, which "
            "would break the pipeline's tx_count accounting",
        )


if __name__ == "__main__":
    unittest.main()
