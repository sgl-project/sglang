"""Rerun the UnifiedRadixCache topic test modules with the Rust TreeCore, including the centralized Python fallbacks."""

import importlib.util
import unittest
from pathlib import Path

import test_unified_radix_cache_core
import test_unified_radix_cache_hicache
import test_unified_radix_cache_insert_walk
import test_unified_radix_cache_kv_events
import test_unified_radix_cache_load_back
import test_unified_radix_cache_storage
import torch

from sglang.srt.mem_cache.rust_tree_core import extension
from sglang.srt.rust_extensions import load_rust_extension
from sglang.srt.rust_extensions.torch_build import torch_build_configuration
from sglang.test.ci.ci_register import (
    register_amd_ci,
    register_cuda_ci,
    register_xpu_ci,
)
from sglang.test.kits.unified_radix_cache import fixtures

register_cuda_ci(est_time=80, stage="base-b", runner_config="1-gpu-small")
register_amd_ci(est_time=115, stage="base-b", runner_config="1-gpu-small-amd")
register_xpu_ci(est_time=210, suite="extra-test-1-gpu-xpu")

_SHARED_SUITES = (
    test_unified_radix_cache_core,
    test_unified_radix_cache_hicache,
    test_unified_radix_cache_insert_walk,
    test_unified_radix_cache_kv_events,
    test_unified_radix_cache_load_back,
    test_unified_radix_cache_storage,
)

_CHECKOUT_RUST_WORKSPACE = Path(__file__).resolve().parents[5] / "rust"


def _load_inspection_extension_from_checkout():
    """Build the test-only inspection extension for a non-editable sglang install.

    Wheels ship only the production extension and no Rust sources to build from.
    The loaded module stays in sys.modules, where the inspector's loader finds it.
    """
    if (
        extension._CRATE_DIR.is_dir()
        or importlib.util.find_spec(extension._INSPECTION_MODULE) is not None
    ):
        return
    build = torch_build_configuration(
        compat_header=_CHECKOUT_RUST_WORKSPACE / "sglang-radix-tree/torch_compat.h",
        python_module=extension._PYTHON_MODULE,
        torch_module=torch,
    )
    load_rust_extension(
        extension._PYTHON_MODULE,
        mode="auto",
        workspace=_CHECKOUT_RUST_WORKSPACE,
        additional_features=("inspection",),
        extension_module=extension._INSPECTION_MODULE,
        build_environment=build.environment,
        build_fingerprint=build.fingerprint,
    )


class RustBackendSuite(unittest.TestSuite):
    """Scope the test backend to this suite without polluting discovery."""

    def run(self, result, debug=False):
        _load_inspection_extension_from_checkout()
        previous = fixtures.TREE_CORE_TEST_BACKEND
        fixtures.TREE_CORE_TEST_BACKEND = "rust"
        try:
            return super().run(result, debug)
        finally:
            fixtures.TREE_CORE_TEST_BACKEND = previous


def load_tests(loader, standard_tests, pattern):
    """Load every topic module under the Rust backend override."""
    return RustBackendSuite(
        loader.loadTestsFromModule(module) for module in _SHARED_SUITES
    )


if __name__ == "__main__":
    unittest.main()
