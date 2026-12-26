"""The unified allocator's profiler ranges cost nothing unless a profiler records them."""

import ast
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from sglang.srt.mem_cache.kv import alloc as alloc_package
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang.test.unified_allocator_fixtures import (
    build_swa_pool,
    setup_allocator_context,
)

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

_ALLOC_DIR = Path(alloc_package.__file__).parent
_RANGE_PREFIXES = ("ChainAllocator.", "Band.", "FloatBand.", "UnitIds.")
# Ranges one decode-shaped alloc and free pass through.
_DECODE_RANGES = {"ChainAllocator.alloc", "ChainAllocator.free", "Band.free"}


class TestUnifiedAllocProfileRanges(CustomTestCase):
    def setUp(self):
        setup_allocator_context()
        self.allocator = build_swa_pool(page_size=1)

    def _alloc_and_free(self):
        slots = self.allocator.alloc(8)
        self.assertIsNotNone(slots)
        self.allocator.free(slots)

    def test_no_record_function_without_a_profiler(self):
        entered = []
        enter = torch.profiler.record_function.__enter__

        def spy(record):
            entered.append(record.name)
            return enter(record)

        with patch.object(torch.profiler.record_function, "__enter__", spy):
            self._alloc_and_free()
        allocator_ranges = [
            name for name in entered if name.startswith(_RANGE_PREFIXES)
        ]
        self.assertEqual(allocator_ranges, [])

    def test_ranges_recorded_under_a_profiler(self):
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU]
        ) as prof:
            self._alloc_and_free()
        names = {event.name for event in prof.events()}
        self.assertLessEqual(_DECODE_RANGES, names)

    def test_no_alloc_module_calls_record_function_directly(self):
        # Covers the ranges the alloc and free above never reach.
        direct = []
        for path in sorted(_ALLOC_DIR.glob("*.py")):
            for node in ast.walk(ast.parse(path.read_text())):
                name = (
                    node.id
                    if isinstance(node, ast.Name)
                    else node.attr
                    if isinstance(node, ast.Attribute)
                    else None
                )
                if name == "record_function":
                    direct.append(f"{path.name}:{node.lineno}")
        self.assertEqual(direct, [])


if __name__ == "__main__":
    unittest.main()
