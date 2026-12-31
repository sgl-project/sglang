"""Per-PR XPU HiCache Mooncake storage (L3) and MLA kernel cases, one server each.

- Mooncake kernel/page_first: a prefix held only in the Mooncake store after
  flush_cache is restored intact.
- MLA kernel/page_first: a DeepSeek-shaped KV cache is evicted and reloaded with
  transfer_kv_per_layer_mla_pf_lf / transfer_kv_all_layer_mla_lf_pf.

The servers and scenarios are defined in test_hicache_xpu_mooncake.py and
test_hicache_xpu_mla_kernels.py, which run the remaining io-backend/layout cases
nightly. The NIXL per-PR cases are in test_hicache_xpu_storage_nixl.py; the two
files are split so each stays well inside the XPU suite's 600 s per-file timeout.
"""

import unittest

from test_hicache_xpu_mla_kernels import MlaKernelMixin
from test_hicache_xpu_mooncake import (
    MooncakeCorrectnessServerMixin,
    MooncakeStorageRestoreMixin,
    requires_xpu_mooncake,
)

from sglang.test.ci.ci_register import register_xpu_ci
from sglang.test.hicache_xpu_common import XPU_AVAILABLE
from sglang.test.test_utils import CustomTestCase

register_xpu_ci(est_time=250, suite="extra-scheduled-test-1-gpu-xpu")


@requires_xpu_mooncake
class TestMooncakeCorrectnessKernel(
    MooncakeStorageRestoreMixin, MooncakeCorrectnessServerMixin, CustomTestCase
):
    """Mooncake kernel/page_first: L3 restore after flush_cache."""

    io_backend = "kernel"
    mem_layout = "page_first"


@unittest.skipUnless(XPU_AVAILABLE, "Intel XPU not available")
class TestMlaKernelPageFirst(MlaKernelMixin, CustomTestCase):
    """MLA kernel/page_first: transfer_kv_per_layer_mla_pf_lf / *_all_layer_mla_lf_pf."""

    io_backend = "kernel"
    mem_layout = "page_first"


if __name__ == "__main__":
    unittest.main(verbosity=2)
