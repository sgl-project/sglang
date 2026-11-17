"""Unit tests for the Muse Spark Triton MoE tile selection (arch tables, JSON override)."""

import json
import os
import tempfile
import unittest

from sglang.srt.environ import envs
from sglang.srt.rocm_muse_spark import muse_moe_triton as mmt
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

TOPK = 8
NUM_LOCAL = 32

# (tokens M, mxfp4) -> config main selected before the arch key existed (rows = M * 8).
LEGACY = [
    (1, True, mmt._SMALL_M_FP4),
    (8, True, mmt._SMALL_M_FP4),
    (9, True, mmt._MID_M_FP4),
    (48, True, mmt._MID_M_FP4),
    (768, True, mmt._MID_M_FP4),
    (769, True, mmt._LARGE_M_FP4),
    (8192, True, mmt._LARGE_M_FP4),
    (1, False, mmt._SMALL_M),
    (9, False, mmt._MID_M),
    (256, False, mmt._MID_M),
    (257, False, mmt._LARGE_M),
    (8192, False, mmt._LARGE_M),
]


def _cfg(**kw):
    base = dict(
        BLOCK_M=16, BLOCK_N=64, BLOCK_K=128, GROUP_M=1, num_warps=4, num_stages=2
    )
    base.update(kw)
    return base


class _Base(CustomTestCase):
    def setUp(self):
        mmt.load_config_override.cache_clear()
        self._tmp = tempfile.TemporaryDirectory()

    def tearDown(self):
        mmt.load_config_override.cache_clear()
        self._tmp.cleanup()

    def write(self, data, name="cfg.json"):
        path = os.path.join(self._tmp.name, name)
        with open(path, "w") as f:
            f.write(data if isinstance(data, str) else json.dumps(data))
        return path

    def pick(self, M, mxfp4, gfx942, env=""):
        with envs.SGLANG_ROCM_MUSE_MOE_CONFIG.override(env):
            return mmt._pick_config(M, TOPK, NUM_LOCAL, mxfp4)


class TestArchSelection(_Base):
    def test_non_gfx942_unchanged(self):
        for M, mxfp4, want in LEGACY:
            with self.subTest(M=M, mxfp4=mxfp4):
                self.assertIs(self.pick(M, mxfp4, gfx942=False), want)

    def test_gfx942_bf16_unchanged(self):
        for M, mxfp4, want in LEGACY:
            if not mxfp4:
                self.assertIs(self.pick(M, mxfp4, gfx942=True), want)

    def test_empty_selector_retains_original_table_on_gfx942(self):
        for M, mxfp4, want in LEGACY:
            self.assertIs(self.pick(M, mxfp4, gfx942=True), want)

    def test_gfx942_mxfp4_uses_its_table(self):
        expected = {
            1: mmt._SMALL_M_FP4,
            8: mmt._SMALL_M_FP4,
            9: mmt._MID_M_FP4,
            768: mmt._MID_M_FP4,
            769: mmt._GFX942_LARGE_M_FP4,
            8192: mmt._GFX942_LARGE_M_FP4,
        }
        for M, want in expected.items():
            with self.subTest(M=M):
                self.assertIs(self.pick(M, True, gfx942=True, env="gfx942"), want)
        self.assertIsNot(mmt._GFX942_LARGE_M_FP4, mmt._LARGE_M_FP4)

    def test_builtin_names_force_a_table(self):
        self.assertIs(
            self.pick(8192, True, gfx942=True, env="gfx950"), mmt._LARGE_M_FP4
        )
        self.assertIs(
            self.pick(8192, True, gfx942=False, env="gfx942"), mmt._GFX942_LARGE_M_FP4
        )
        self.assertIs(self.pick(8192, False, gfx942=False, env="gfx942"), mmt._LARGE_M)

    def test_gfx942_table_is_valid(self):
        entries = [dict(max_rows=r, **c) for r, c in mmt.GFX942_BUCKETS_FP4]
        self.assertEqual(
            mmt._parse_buckets(entries, "gfx942"), tuple(mmt.GFX942_BUCKETS_FP4)
        )
        for _, c in mmt.GFX942_BUCKETS_FP4:
            # Muse Spark shapes: K = I = H = 4096
            self.assertEqual(4096 % c["BLOCK_K"], 0)
            self.assertEqual(4096 % c["BLOCK_N"], 0)


class TestJsonOverride(_Base):
    def test_buckets_and_split_k(self):
        path = self.write(
            {
                "_metadata": {"arch": "gfx942", "note": "sweep output"},
                "mxfp4": [
                    dict(max_rows=32, SPLIT_K=8, **_cfg()),
                    dict(max_rows=512, **_cfg(BLOCK_N=128, waves_per_eu=2)),
                    dict(max_rows=None, **_cfg(BLOCK_M=128, num_warps=8)),
                ],
            }
        )
        for gfx942 in (False, True):
            got = self.pick(4, True, gfx942, env=path)
            self.assertEqual(got, dict(SPLIT_K=8, **_cfg()))
            self.assertNotIn("max_rows", got)
            self.assertEqual(self.pick(5, True, gfx942, env=path)["BLOCK_N"], 128)
            self.assertEqual(self.pick(64, True, gfx942, env=path)["BLOCK_N"], 128)
            self.assertEqual(self.pick(65, True, gfx942, env=path)["BLOCK_M"], 128)
        # no "bf16" list: bf16 keeps the built-in table
        self.assertIs(self.pick(8192, False, gfx942=True, env=path), mmt._LARGE_M)

    def test_bf16_only(self):
        path = self.write({"bf16": [dict(max_rows=None, **_cfg(BLOCK_K=64))]})
        self.assertEqual(self.pick(1, False, False, env=path)["BLOCK_K"], 64)
        self.assertIs(self.pick(1, True, False, env=path), mmt._SMALL_M_FP4)

    def test_loaded_once_per_path(self):
        path = self.write({"mxfp4": [dict(max_rows=None, **_cfg())]})
        self.pick(1, True, False, env=path)
        self.write({"mxfp4": "garbage"})
        self.pick(1, True, False, env=path)
        self.assertEqual(mmt.load_config_override.cache_info().misses, 1)


class TestJsonValidation(_Base):
    BAD = {
        "not json": "{mxfp4: [",
        "not an object": [1, 2],
        "unknown top key": {"mxfp4": [dict(max_rows=None, **_cfg())], "fp8": []},
        "no tables": {"_metadata": {}},
        "empty list": {"mxfp4": []},
        "entry not object": {"mxfp4": [7]},
        "missing key": {"mxfp4": [{"max_rows": None, "BLOCK_M": 16}]},
        "missing max_rows": {"mxfp4": [_cfg()]},
        "unknown cfg key": {"mxfp4": [dict(max_rows=None, BLOCK_SIZE=4, **_cfg())]},
        "non int": {"mxfp4": [dict(max_rows=None, **_cfg(BLOCK_N="64"))]},
        "bool": {"mxfp4": [dict(max_rows=None, **_cfg(num_stages=True))]},
        "not pow2": {"mxfp4": [dict(max_rows=None, **_cfg(BLOCK_N=96))]},
        "bad split_k": {"mxfp4": [dict(max_rows=None, SPLIT_K=3, **_cfg())]},
        "block_k not multiple of 32": {
            "mxfp4": [dict(max_rows=None, **_cfg(BLOCK_K=16))]
        },
        "block_m too small": {"mxfp4": [dict(max_rows=None, **_cfg(BLOCK_M=8))]},
        "no catch-all": {"mxfp4": [dict(max_rows=64, **_cfg())]},
        "null not last": {
            "mxfp4": [dict(max_rows=None, **_cfg()), dict(max_rows=None, **_cfg())]
        },
        "not increasing": {
            "mxfp4": [
                dict(max_rows=64, **_cfg()),
                dict(max_rows=64, **_cfg()),
                dict(max_rows=None, **_cfg()),
            ]
        },
        "zero max_rows": {
            "mxfp4": [dict(max_rows=0, **_cfg()), dict(max_rows=None, **_cfg())]
        },
    }

    def test_malformed_raise(self):
        for i, (name, data) in enumerate(self.BAD.items()):
            with self.subTest(name):
                path = self.write(data, name=f"bad{i}.json")
                with self.assertRaisesRegex(ValueError, "SGLANG_ROCM_MUSE_MOE_CONFIG="):
                    self.pick(1, True, gfx942=True, env=path)

    def test_missing_file_raises(self):
        missing = os.path.join(self._tmp.name, "nope.json")
        with self.assertRaisesRegex(ValueError, "cannot read"):
            self.pick(1, True, gfx942=False, env=missing)


if __name__ == "__main__":
    unittest.main()
