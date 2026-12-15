# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SGLang project
from __future__ import annotations

import unittest

from sglang.srt.plugins.kpaffinity.core.errors import DeviceMappingError
from sglang.srt.plugins.kpaffinity.core.models import DeviceContext
from sglang.srt.plugins.kpaffinity.providers.base import (
    CachedDeviceMapper,
    MappingBatch,
)


class _MappingProvider(CachedDeviceMapper):
    name = "test-cache"
    supports_shared_bdf = False

    def __init__(self, mapping: dict[int, str]) -> None:
        super().__init__()
        self._mapping = dict(mapping)
        self.calls = 0

    def _map_all(self, contexts):
        self.calls += 1
        batch = MappingBatch()
        for context in contexts:
            raw_bdf = self._mapping.get(context.logical_device_id)
            if raw_bdf is None:
                raise DeviceMappingError(
                    f"missing mapping for {context.logical_device_id}",
                    code="DEVICE_MAPPING_MISSING",
                )
            batch.add(context, raw_bdf, source="test")
        return batch.finish()


def _context(device_id: int) -> DeviceContext:
    return DeviceContext(framework="sglang", logical_device_id=device_id)


class CachedDeviceMapperTest(unittest.TestCase):
    def test_successful_probe_is_reused_once(self) -> None:
        provider = _MappingProvider({0: "c1:00.0"})
        contexts = (_context(0),)

        self.assertTrue(provider.probe(contexts).supported)
        first = provider.map_all(contexts)
        self.assertEqual(provider.calls, 1)
        second = provider.map_all(contexts)

        self.assertEqual(first, second)
        self.assertEqual(provider.calls, 2)

    def test_different_contexts_invalidate_the_cached_sample(self) -> None:
        provider = _MappingProvider({0: "c1:00.0", 1: "c2:00.0"})

        provider.map_all((_context(0),))
        provider.map_all((_context(1),))

        self.assertEqual(provider.calls, 2)

    def test_failed_probe_clears_the_cached_sample(self) -> None:
        provider = _MappingProvider({0: "c1:00.0"})

        self.assertFalse(provider.probe((_context(9),)).supported)
        with self.assertRaises(DeviceMappingError):
            provider.map_all((_context(9),))


if __name__ == "__main__":
    unittest.main()
