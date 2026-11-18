"""Per-PR XPU HiCache storage (L3) cases, one server each.

- NIXL direct/page_first: a prefix held only in NIXL storage after flush_cache is
  restored intact; page_first moves through NIXL zero-copy.
- NIXL kernel/layer_first: a long prefix is evicted to host and storage, reloaded
  from the host tier with transfer_kv_per_layer (backed up with
  transfer_kv_all_layer), then restored from NIXL storage alone; layer_first
  moves through NIXL in copy mode.
- Mooncake kernel/page_first: a prefix held only in the Mooncake store after
  flush_cache is restored intact.
- MLA kernel/page_first: a DeepSeek-shaped KV cache is evicted and reloaded with
  transfer_kv_per_layer_mla_pf_lf / transfer_kv_all_layer_mla_lf_pf.

The servers and scenarios are defined in test_hicache_xpu_nixl.py,
test_hicache_xpu_mooncake.py and test_hicache_xpu_mla_kernels.py, which run the
remaining io-backend/layout cases nightly.
"""

import unittest

from test_hicache_xpu_mla_kernels import MlaKernelMixin
from test_hicache_xpu_mooncake import (
    MooncakeCorrectnessServerMixin,
    MooncakeStorageRestoreMixin,
    requires_xpu_mooncake,
)
from test_hicache_xpu_nixl import (
    NixlRoundTripMixin,
    NixlServerMixin,
    NixlStorageRestoreMixin,
)

from sglang.test.ci.ci_register import register_xpu_ci
from sglang.test.hicache_xpu_common import XPU_AVAILABLE
from sglang.test.test_utils import CustomTestCase

register_xpu_ci(est_time=400, suite="extra-test-1-gpu-xpu")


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
