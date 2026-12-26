"""Unit tests for runtime-resolved libcrypto and pure-C++ SHA-256 fallback."""

import hashlib
import struct
import sys
import unittest

from sglang.srt.mem_cache.cpp_utils import native_hash as native_hash_mod
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


@unittest.skipUnless(
    sys.platform.startswith("linux") and sys.byteorder == "little",
    "HiCache native hash is only supported on little-endian Linux",
)
class TestNativeHashRuntimeLibcrypto(unittest.TestCase):
    def test_fallback_sha256_matches_hashlib_across_padding_boundaries(self):
        mod = native_hash_mod._load_native_hash_module()
        lengths = [
            0,
            1,
            3,
            31,
            32,
            55,
            56,
            57,
            63,
            64,
            65,
            119,
            120,
            127,
            128,
            129,
            255,
            1024,
        ]
        for n in lengths:
            payload = bytes((i * 37 + 13) & 0xFF for i in range(n))
            expected = hashlib.sha256(payload).hexdigest()
            self.assertEqual(mod._fallback_sha256_hex([payload]), expected, f"len={n}")

        # Exercise multi-chunk streaming updates (prior digest + 0xff wide tag + data).
        chunk_sets = [
            [b"\x00" * 32, b"\xff", b"hello world"],
            [bytes(range(60)), bytes(range(60, 130)), b"\x00\x80\xff"],
            [b"a", b"b" * 63, b"c" * 64, b"d" * 55],
            [b"", b"non-empty", b""],
        ]
        for chunks in chunk_sets:
            h = hashlib.sha256()
            for chunk in chunks:
                h.update(chunk)
            self.assertEqual(mod._fallback_sha256_hex(chunks), h.hexdigest())

    def test_native_get_hash_matches_hashlib_reference(self):
        tokens = [10, 20, 30, 40, 50, 60, 70, 80]
        prior = hashlib.sha256(b"seed").digest()
        got = native_hash_mod.get_native_hash(tokens, prior, page_size=4)

        expected = []
        cur_prior = prior
        for start in (0, 4):
            h = hashlib.sha256()
            h.update(cur_prior)
            for tok in tokens[start : start + 4]:
                h.update(struct.pack("<I", tok))
            cur_prior = h.digest()
            expected.append(cur_prior.hex())
        self.assertEqual(got, expected)

        wide_tokens = [1, (1 << 40) + 7, 3, 4]
        got_wide = native_hash_mod.get_native_hash(wide_tokens, None, page_size=4)
        h = hashlib.sha256()
        h.update(b"\xff")
        for tok in wide_tokens:
            h.update(struct.pack("<Q", tok))
        self.assertEqual(got_wide, [h.hexdigest()])


if __name__ == "__main__":
    unittest.main()
