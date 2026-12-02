"""Deterministic prefill alignment: a per-rank chunk shorter than the alignment must
fail at startup (it truncates every chunk to zero tokens and the prompt waits
forever), and DSA k-pool models put chunk ends on the chunked-prefill grid, a multiple
of the page and of every other alignment."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.mem_cache.kv.alloc.demand import chunk_granule
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=11, suite="base-a-test-cpu")

_MOD = "sglang.srt.managers.scheduler"


def _check(align, chunk, attn_dp_size=1, mode=DisaggregationMode.NULL):
    scheduler = Scheduler.__new__(Scheduler)
    scheduler.disaggregation_mode = mode
    scheduler.truncation_align_size = align
    scheduler.chunked_prefill_size = chunk
    parallel = SimpleNamespace(attn_dp_size=attn_dp_size)
    with patch(f"{_MOD}.get_parallel", return_value=parallel):
        scheduler.check_truncation_align_fits_chunk()


def _kpool_align(deterministic, chunk, kpool=4, page=1, mamba_grid=1, align=None):
    """The alignment after every startup step, in the scheduler's order."""
    return _kpool_aligned(
        deterministic=deterministic,
        chunk=chunk,
        kpool=kpool,
        page=page,
        mamba_grid=mamba_grid,
        align=align,
    ).truncation_align_size


def _kpool_aligned(deterministic, chunk, kpool=4, page=1, mamba_grid=1, align=None):
    """The scheduler after every alignment startup step, in the scheduler's order."""
    scheduler = Scheduler.__new__(Scheduler)
    scheduler.model_config = SimpleNamespace(hf_config=object())
    scheduler.truncation_align_size = align
    scheduler.chunked_prefill_size = chunk
    scheduler.page_size = page
    exec_view = SimpleNamespace(
        deterministic=SimpleNamespace(enable_deterministic_inference=deterministic)
    )
    with (
        patch("sglang.srt.configs.model_config.is_deepseek_dsa", return_value=True),
        patch(
            "sglang.srt.configs.model_config.get_dsa_index_kpool", return_value=kpool
        ),
        patch(f"{_MOD}.get_exec", return_value=exec_view),
        patch(f"{_MOD}.mamba_prefill_chunk_grid", return_value=mamba_grid),
    ):
        scheduler.init_dsa_kpool_truncation_align()
        scheduler.init_mamba_truncation_align()
        scheduler.init_dsa_deterministic_chunk_grid()
    return scheduler


class TestDeterministicChunkAlign(CustomTestCase):
    def test_chunk_shorter_than_alignment_fails_at_startup(self):
        with self.assertRaisesRegex(ValueError, "at least 8192"):
            _check(align=4096, chunk=2048, attn_dp_size=2)

    def test_dsa_kpool_chunk_ends_on_the_chunked_prefill_grid(self):
        # Deterministic inference: chunk ends on multiples of the chunk size.
        self.assertEqual(_kpool_align(True, chunk=16384), 16384)
        # The grid stays a multiple of the k-pool size.
        self.assertEqual(_kpool_align(True, chunk=1000, kpool=64), 960)
        # Without chunked prefill, or outside deterministic inference, only
        # the k-pool alignment applies.
        self.assertEqual(_kpool_align(True, chunk=None), 4)
        self.assertEqual(_kpool_align(False, chunk=16384), 4)

    def test_dsa_chunk_grid_is_a_page_multiple(self):
        # A cut floors to lcm(page, alignment); off the page the step outgrew the
        # chunk and every longer prompt was cut to zero tokens. ROCm DSA pages are
        # 64 x k-pool (256 at k-pool 4); 5461 is a per-rank 16384 at three DP ranks.
        for chunk, grid in ((10000, 9984), (5461, 5376)):
            with self.subTest(chunk=chunk):
                scheduler = _kpool_aligned(deterministic=True, chunk=chunk, page=256)
                self.assertEqual(scheduler.truncation_align_size, grid)
                self.assertEqual(chunk_granule(256, grid), grid)
                # Continuing chunks are cut at the chunk size: it is the grid too.
                self.assertEqual(scheduler.chunked_prefill_size, grid)

    def test_dsa_chunk_grid_includes_the_mamba_grid(self):
        # GLM-5.3: DSA k-pool and KDA layers. A grid built before the 64-token
        # mamba grid ended at lcm(10000, 64) = 40000, above the chunk.
        self.assertEqual(_kpool_align(True, chunk=10000, mamba_grid=64), 9984)

    def test_chunk_below_one_page_keeps_the_alignment(self):
        # No grid fits a 128-token chunk with 256-token pages: the chunk and the
        # alignment stay as they were, and no continuation grid is set.
        scheduler = _kpool_aligned(
            deterministic=True, chunk=128, page=256, mamba_grid=64
        )
        self.assertEqual(scheduler.truncation_align_size, 64)
        self.assertEqual(scheduler.chunked_prefill_size, 128)
        self.assertIsNone(scheduler.deterministic_chunk_grid)


if __name__ == "__main__":
    unittest.main()
