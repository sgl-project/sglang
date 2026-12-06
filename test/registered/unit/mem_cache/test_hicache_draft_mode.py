"""CPU tests for HiCache MTP draft placement resolution."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="base-a-test-cpu")

import unittest

from sglang.srt.mem_cache.hicache_draft_mode import (
    normalize_hicache_draft_mode,
    resolve_hicache_draft_mode,
)


class TestNormalizeMode(unittest.TestCase):
    def test_defaults_and_normalization(self):
        self.assertEqual(normalize_hicache_draft_mode(""), "auto")
        self.assertEqual(normalize_hicache_draft_mode(" AUTO "), "auto")
        self.assertEqual(normalize_hicache_draft_mode("Sidecar"), "sidecar")

    def test_rejects_unknown(self):
        with self.assertRaises(ValueError):
            normalize_hicache_draft_mode("fused")
        with self.assertRaises(ValueError):
            normalize_hicache_draft_mode("packed-ish")


class TestResolveMode(unittest.TestCase):
    def test_auto_keeps_upstream_choice(self):
        self.assertEqual(
            resolve_hicache_draft_mode(
                mode="auto", packable=True, disable_packed_mtp=False
            ),
            "packed",
        )
        self.assertEqual(
            resolve_hicache_draft_mode(
                mode="auto", packable=False, disable_packed_mtp=False
            ),
            "sidecar",
        )

    def test_explicit_sidecar_wins(self):
        self.assertEqual(
            resolve_hicache_draft_mode(
                mode="sidecar", packable=True, disable_packed_mtp=False
            ),
            "sidecar",
        )
        self.assertEqual(
            resolve_hicache_draft_mode(
                mode="sidecar", packable=False, disable_packed_mtp=True
            ),
            "sidecar",
        )

    def test_explicit_packed_requires_packable(self):
        self.assertEqual(
            resolve_hicache_draft_mode(
                mode="packed", packable=True, disable_packed_mtp=True
            ),
            "packed",
        )
        with self.assertRaises(ValueError):
            resolve_hicache_draft_mode(
                mode="packed", packable=False, disable_packed_mtp=False
            )

    def test_legacy_alias_maps_to_sidecar(self):
        self.assertEqual(
            resolve_hicache_draft_mode(
                mode="auto", packable=True, disable_packed_mtp=True
            ),
            "sidecar",
        )

    def test_invalid_mode_raises(self):
        with self.assertRaises(ValueError):
            resolve_hicache_draft_mode(
                mode="fused", packable=True, disable_packed_mtp=False
            )


if __name__ == "__main__":
    unittest.main()
