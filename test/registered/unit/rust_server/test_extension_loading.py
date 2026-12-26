"""Native server providers must be selected unambiguously and fail closed."""

import os
import sys
import unittest
from importlib.metadata import EntryPoint, EntryPoints
from types import ModuleType
from unittest.mock import patch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.rust_server.server import RustServer  # noqa: E402

register_cpu_ci(est_time=21, suite="base-a-test-cpu")

GROUP = "sglang.srt.rust_server"
STOCK_MODULE = "sglang.srt.rust_extensions._server"
CUSTOM_MODULE = "_test_custom_rust_server"


class TestRustServerExtensionLoading(CustomTestCase):
    def setUp(self):
        self.stock = ModuleType(STOCK_MODULE)
        self.custom = ModuleType(CUSTOM_MODULE)
        self.providers = EntryPoints(())
        unrelated = EntryPoint(
            name="other_plugin",
            value="_missing_other_plugin",
            group="sglang.srt.plugins",
        )
        self.enterContext(
            patch(
                "importlib.metadata.entry_points",
                side_effect=lambda **kwargs: EntryPoints(
                    (*self.providers, unrelated)
                ).select(**kwargs),
            )
        )
        self.enterContext(
            patch.dict(
                sys.modules, {STOCK_MODULE: self.stock, CUSTOM_MODULE: self.custom}
            )
        )
        self.enterContext(patch.dict(os.environ, {"SGLANG_RUST_BUILD_MODE": "never"}))

    def test_bundled_module_without_provider(self):
        self.assertIs(RustServer._load_extension(), self.stock)

    def test_registered_module_without_replacing_bundled_module(self):
        self.providers = EntryPoints(
            (EntryPoint(name="custom", value=CUSTOM_MODULE, group=GROUP),)
        )
        self.assertIs(RustServer._load_extension(), self.custom)
        self.assertIs(sys.modules[STOCK_MODULE], self.stock)

    def test_multiple_providers_fail_before_import(self):
        self.providers = EntryPoints(
            EntryPoint(name=name, value="_missing_server_provider", group=GROUP)
            for name in ("first", "second")
        )
        with self.assertRaisesRegex(RuntimeError, "Multiple Rust server extensions"):
            RustServer._load_extension()

    def test_provider_import_error_does_not_fall_back(self):
        self.providers = EntryPoints(
            (EntryPoint(name="broken", value="_missing_server_provider", group=GROUP),)
        )
        with self.assertRaises(ModuleNotFoundError):
            RustServer._load_extension()


if __name__ == "__main__":
    unittest.main()
