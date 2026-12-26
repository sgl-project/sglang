"""Deterministic prefill alignment: a per-rank chunk shorter than the alignment must
fail at startup (it truncates every chunk to zero tokens and the prompt waits
forever), and DSA k-pool models put chunk ends on the chunked-prefill grid, a multiple
of the page and of every other alignment."""

import inspect
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.managers.scheduler import Scheduler, prefill_depends_on_chunk_ends
from sglang.srt.mem_cache.kv.alloc.demand import chunk_granule, chunk_grid
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, published_topology

register_cpu_ci(est_time=8, suite="base-a-test-cpu")

_MOD = "sglang.srt.managers.scheduler"


def _check(align, chunk, attn_dp_size=1):
    scheduler = Scheduler.__new__(Scheduler)
    scheduler.truncation_align_size = align
    scheduler.chunked_prefill_size = chunk
    parallel = SimpleNamespace(attn_dp_size=attn_dp_size)
    with published_topology(), patch(f"{_MOD}.get_parallel", return_value=parallel):
        scheduler.check_truncation_align_fits_chunk()


def _chunk_ends_matter(deterministic, kpool=4, dsa=True):
    exec_view = SimpleNamespace(
        deterministic=SimpleNamespace(enable_deterministic_inference=deterministic)
    )
    with (
        patch("sglang.srt.configs.model_config.is_deepseek_dsa", return_value=dsa),
        patch(
            "sglang.srt.configs.model_config.get_dsa_index_kpool", return_value=kpool
        ),
        patch(f"{_MOD}.get_exec", return_value=exec_view),
    ):
        return prefill_depends_on_chunk_ends(object())


class TestDeterministicChunkAlign(CustomTestCase):
    def test_chunk_shorter_than_alignment_fails_at_startup(self):
        with self.assertRaisesRegex(ValueError, "at least 8192"):
            _check(align=4096, chunk=2048, attn_dp_size=2)

    def test_only_deterministic_dsa_kpool_prefill_depends_on_chunk_ends(self):
        self.assertTrue(_chunk_ends_matter(True))
        # outside deterministic inference, with an unpooled indexer, or without DSA,
        # only the existing alignments apply
        self.assertFalse(_chunk_ends_matter(False))
        self.assertFalse(_chunk_ends_matter(True, kpool=1))
        self.assertFalse(_chunk_ends_matter(True, dsa=False))

    def test_chunk_grid_is_the_largest_step_multiple_in_the_chunk(self):
        # (chunk, page, alignment the earlier startup steps left) -> grid
        cases = [
            (16384, 1, 4, 16384),  # k-pool 4: chunk ends on multiples of the chunk
            (1000, 1, 64, 960),  # the grid stays a multiple of the alignment
            # ROCm DSA pages are 64 x k-pool (256 at k-pool 4); 5461 is a per-rank
            # 16384 at three DP ranks. Off the page the step outgrew the chunk.
            (10000, 256, 4, 9984),
            (5461, 256, 4, 5376),
            # GLM-5.3: k-pool 4 and the 64-token mamba grid give alignment 64; a grid
            # built before the mamba step ended at lcm(10000, 64) = 40000
            (10000, 1, 64, 9984),
        ]
        for chunk, page, align, grid in cases:
            with self.subTest(chunk=chunk, page=page, align=align):
                self.assertEqual(
                    chunk_grid(chunk_size=chunk, page_size=page, align=align), grid
                )
                self.assertEqual(chunk_granule(page, grid), grid)

    def test_no_grid_without_chunking_or_below_one_step(self):
        self.assertIsNone(chunk_grid(chunk_size=None, page_size=1, align=4))
        # no grid fits a 128-token chunk with 256-token pages
        self.assertIsNone(chunk_grid(chunk_size=128, page_size=256, align=64))

    def test_grid_step_runs_after_every_other_alignment(self):
        """The grid must include every alignment, so its startup step runs after
        the others and before the check that the chunk fits the alignment."""
        source = inspect.getsource(Scheduler.__init__)
        order = [
            source.index(f"self.{step}()")
            for step in (
                "init_dsa_kpool_truncation_align",
                "init_mamba_truncation_align",
                "init_dsa_deterministic_chunk_grid",
                "check_truncation_align_fits_chunk",
            )
        ]
        self.assertEqual(order, sorted(order))


if __name__ == "__main__":
    unittest.main()
