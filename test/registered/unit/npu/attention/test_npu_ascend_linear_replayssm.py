"""Unit tests for NPU ReplaySSM cursor helpers."""

import unittest

import torch

from sglang.test.ascend.test_ascend_utils import maybe_stub_npu
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=9, suite="extra-a-test-npu")

maybe_stub_npu()

from sglang.srt.hardware_backend.npu.attention import (  # noqa: E402
    ascend_linear_replayssm as replayssm_mod,
)


class TestSnapshotAndAdvanceWritePos(CustomTestCase):
    def test_wrap_padding_force_flush_and_no_advance(self):
        write_pos_buf = torch.tensor([0, 2, 1, 0], dtype=torch.int32)
        mamba_indices = torch.tensor([0, 1, -1, 2], dtype=torch.int32)
        out_write_pos = torch.full((4,), -9, dtype=torch.int32)

        # Normal advance: slot 0 wraps 0->1, slot 1 wraps 2->0, slot -1 skipped, slot 2 advances 1->2.
        replayssm_mod.snapshot_and_advance_replayssm_write_pos(
            mamba_indices,
            write_pos_buf,
            out_write_pos,
            None,
            cache_len=3,
            has_force_flush=False,
            advance=True,
        )
        self.assertEqual(out_write_pos.tolist(), [0, 2, 0, 1])
        self.assertEqual(write_pos_buf.tolist(), [1, 0, 2, 0])

        # Force flush resets slot 0 mid-ring (1 -> 0); invalid slot -1 outputs 0.
        force_flush = torch.tensor([1, 0, 0, 0], dtype=torch.int32)
        replayssm_mod.snapshot_and_advance_replayssm_write_pos(
            mamba_indices,
            write_pos_buf,
            out_write_pos,
            force_flush,
            cache_len=3,
            has_force_flush=True,
            advance=True,
        )
        self.assertEqual(out_write_pos.tolist(), [1, 0, 0, 2])
        self.assertEqual(write_pos_buf.tolist(), [0, 1, 0, 0])

        # advance=False snapshots without mutating write_pos_buf; invalid slot -1 outputs 0.
        before = write_pos_buf.clone()
        replayssm_mod.snapshot_and_advance_replayssm_write_pos(
            mamba_indices,
            write_pos_buf,
            out_write_pos,
            None,
            cache_len=3,
            has_force_flush=False,
            advance=False,
        )
        self.assertEqual(out_write_pos.tolist(), [0, 1, 0, 0])
        self.assertTrue(torch.equal(write_pos_buf, before))

    def test_multiblock_cursor_cpu_and_npu_parity(self):
        n_rows = 300  # > BLOCK_SIZE (256) to exercise multi-block tiling loop
        cache_len = 4
        # Unique valid slots in [0, n_rows) with padded -1 rows in both blocks.
        mamba_indices = torch.arange(n_rows, dtype=torch.int32)
        mamba_indices[[5, 255, 256, 290]] = -1
        init_buf = torch.arange(n_rows, dtype=torch.int32) % cache_len
        init_buf[0] = 3  # non-zero slot 0 catches invalid-row fallback bugs
        force_flush = torch.zeros(n_rows, dtype=torch.int32)
        force_flush[[1, 200, 257, 299]] = 1

        def _run(device: str):
            wp_buf = init_buf.clone().to(device)
            indices = mamba_indices.to(device)
            ff = force_flush.to(device)
            out1 = torch.full((n_rows,), -9, dtype=torch.int32, device=device)
            replayssm_mod.snapshot_and_advance_replayssm_write_pos(
                indices,
                wp_buf,
                out1,
                None,
                cache_len=cache_len,
                has_force_flush=False,
                advance=True,
            )
            buf_after_1 = wp_buf.clone()

            out2 = torch.full((n_rows,), -9, dtype=torch.int32, device=device)
            replayssm_mod.snapshot_and_advance_replayssm_write_pos(
                indices,
                wp_buf,
                out2,
                ff,
                cache_len=cache_len,
                has_force_flush=True,
                advance=True,
            )
            buf_after_2 = wp_buf.clone()

            out3 = torch.full((n_rows,), -9, dtype=torch.int32, device=device)
            replayssm_mod.snapshot_and_advance_replayssm_write_pos(
                indices,
                wp_buf,
                out3,
                None,
                cache_len=cache_len,
                has_force_flush=False,
                advance=False,
            )
            return (
                out1.cpu(),
                buf_after_1.cpu(),
                out2.cpu(),
                buf_after_2.cpu(),
                out3.cpu(),
                wp_buf.cpu(),
            )

        cpu_res = _run("cpu")
        for pad_idx in (5, 255, 256, 290):
            self.assertEqual(int(cpu_res[0][pad_idx].item()), 0)
            self.assertEqual(int(cpu_res[2][pad_idx].item()), 0)
            self.assertEqual(int(cpu_res[4][pad_idx].item()), 0)
        # advance=False must not mutate write_pos_buf.
        self.assertTrue(torch.equal(cpu_res[3], cpu_res[5]))

        if hasattr(torch, "npu") and torch.npu.is_available():
            npu_res = _run("npu")
            for cpu_t, npu_t in zip(cpu_res, npu_res):
                self.assertTrue(torch.equal(cpu_t, npu_t))


if __name__ == "__main__":
    unittest.main()
