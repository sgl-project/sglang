"""Per-PR XPU HiCache NIXL storage (L3) cases, one server each.

- NIXL direct/page_first: a prefix held only in NIXL storage after flush_cache is
  restored intact; page_first moves through NIXL zero-copy.
- NIXL kernel/layer_first: a long prefix is evicted to host and storage, reloaded
  from the host tier with transfer_kv_per_layer (backed up with
  transfer_kv_all_layer), then restored from NIXL storage alone; layer_first
  moves through NIXL in copy mode.

The servers and scenarios are defined in test_hicache_xpu_nixl.py, which runs the
remaining io-backend/layout cases nightly. The Mooncake and MLA per-PR cases are
in test_hicache_xpu_storage_mooncake_mla.py; the two files are split so each
stays well inside the XPU suite's 600 s per-file timeout.
"""

import unittest

from test_hicache_xpu_nixl import (
    NixlRoundTripMixin,
    NixlServerMixin,
    NixlStorageRestoreMixin,
)

from sglang.test.ci.ci_register import register_xpu_ci
from sglang.test.hicache_xpu_common import XPU_AVAILABLE
from sglang.test.test_utils import CustomTestCase

register_xpu_ci(est_time=250, suite="extra-scheduled-test-1-gpu-xpu")


@unittest.skipUnless(XPU_AVAILABLE, "Intel XPU not available")
class TestNixlDirectPageFirstStorageRestore(
    NixlStorageRestoreMixin, NixlServerMixin, CustomTestCase
):
    """NIXL direct/page_first (zero-copy): L3 restore after flush_cache."""

    io_backend = "direct"
    mem_layout = "page_first"


@unittest.skipUnless(XPU_AVAILABLE, "Intel XPU not available")
class TestNixlKernelLayerFirst(NixlRoundTripMixin, NixlServerMixin, CustomTestCase):
    """NIXL kernel/layer_first (copy mode): host reload, then L3 restore."""

    io_backend = "kernel"
    mem_layout = "layer_first"


if __name__ == "__main__":
    unittest.main(verbosity=2)
