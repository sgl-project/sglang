"""Engram lookup `all_gather`: the --engram-config value, which `auto` never picks.
CPU only."""

import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from sglang.srt.arg_groups.engram_config import EngramConfig
from sglang.srt.layers.engram import resolve_engram_config
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

COLUMNS = 24  # V4.1: (4 - 1) n-gram sizes x 8 heads


def _resolve(raw=None, *, hip=True, cuda=False, tp=4, dp=1, cp=1, columns=COLUMNS):
    config = None if raw is None else EngramConfig.from_dict(raw)
    parallel = SimpleNamespace(tp_size=tp, attn_dp_size=dp, attn_cp_size=cp)
    with (
        patch(
            "sglang.srt.layers.engram.get_exec",
            return_value=SimpleNamespace(offload=SimpleNamespace(engram_config=config)),
        ),
        patch("sglang.srt.layers.engram.get_parallel", return_value=parallel),
        patch("sglang.srt.layers.engram.get_context", return_value=MagicMock()),
        patch("sglang.srt.layers.engram.is_gfx95_supported", return_value=hip),
        patch("sglang.srt.layers.engram.is_cuda", return_value=cuda),
    ):
        return resolve_engram_config(columns).lookup


class TestEngramAllGatherConfig(CustomTestCase):
    def test_all_gather_is_a_lookup_value(self):
        config = EngramConfig.from_dict({"lookup": "all_gather"})
        self.assertEqual(config.lookup, "all_gather")

    def test_all_gather_needs_gpu_tables(self):
        with self.assertRaisesRegex(ValueError, "all_gather.*placement 'gpu'"):
            EngramConfig.from_dict({"lookup": "all_gather", "placement": "cpu"})


class TestEngramAutoLookup(CustomTestCase):
    def test_auto_keeps_the_all_reduce_on_gfx950(self):
        for tp in (1, 2, 4, 8):
            with self.subTest(tp=tp):
                self.assertEqual(_resolve(tp=tp), "all_reduce")

    def test_explicit_lookups_are_kept(self):
        for lookup in ("all_gather", "all_reduce"):
            with self.subTest(lookup=lookup):
                self.assertEqual(_resolve({"lookup": lookup}), lookup)


if __name__ == "__main__":
    unittest.main()
