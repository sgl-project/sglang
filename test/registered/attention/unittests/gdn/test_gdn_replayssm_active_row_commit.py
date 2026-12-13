"""B200 parity check for the active-row GDN ReplaySSM circular commit."""

import unittest
from unittest.mock import patch

import torch
import triton

from sglang.kernels.ops.attention.linear import gdn_replayssm_spec_decode
from sglang.kernels.ops.attention.linear.gdn_replayssm_spec_decode import (
    _use_active_row_commit,
    commit_gdn_replayssm_circular,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="4-gpu-b200")

RING = 16


class TestGDNReplaySSMActiveRowCommit(CustomTestCase):
    def test_active_row_commit_matches_stock_circular_commit(self):
        """The SM100 active-row commit matches the stock circular commit bit for bit."""
        slots, layers, b = 12, 2, 8
        # The only layout the active-row commit runs on: Qwen4-35B-A3B at TP1, bf16.
        h, hv, k, v, dtype = 16, 32, 128, 128, torch.bfloat16
        for with_track in (False, True):
            with self.subTest(with_track=with_track):
                torch.manual_seed(3)
                ckpt = (torch.randn(layers, slots, hv, v, k, device="cuda") * 0.05).to(
                    dtype
                )
                d_cache = (
                    torch.randn(layers, slots, hv, RING, v, device="cuda") * 0.05
                ).to(dtype)
                k_cache = (
                    torch.randn(layers, slots, h, RING, k, device="cuda") * 0.05
                ).to(dtype)
                g_cache = -torch.rand(layers, slots, hv, RING, device="cuda") * 0.5
                d_res = (
                    torch.randn(layers, slots, hv, RING, v, device="cuda") * 1e-4
                ).to(dtype)
                k_res = (
                    torch.randn(layers, slots, h, RING, k, device="cuda") * 1e-4
                ).to(dtype)
                state_idx = torch.tensor(
                    [2, -1, 4, 6, 7, 9, -1, 1], dtype=torch.int64, device="cuda"
                )
                replay_idx = torch.tensor(
                    [0, 1, 2, 3, 4, 5, 6, 7], dtype=torch.int64, device="cuda"
                )
                write_pos = torch.tensor(
                    [5, 3, 7, 2, 6, 4, 1, 8] + [0] * (slots - b),
                    dtype=torch.int32,
                    device="cuda",
                )
                cache_base = torch.randint(
                    0, RING, (slots,), dtype=torch.int32, device="cuda"
                )
                is_flush = torch.tensor(
                    [1, 1, 0, 1, 0, 0, 1, 1] + [0] * (slots - b),
                    dtype=torch.int8,
                    device="cuda",
                )
                # Within the commit contract: 1 <= accept_len <= write_pos, tracked step < accept_len.
                accept_lens = torch.tensor([3, 2, 4, 1, 3, 4, 1, 5], device="cuda")
                track_kw = (
                    dict(
                        mamba_track_indices=torch.tensor(
                            [10, -1, 11, -1, 5, -1, -1, 3],
                            dtype=torch.int64,
                            device="cuda",
                        ),
                        mamba_steps_to_track=torch.tensor(
                            [1, -1, 0, -1, 2, -1, -1, -1],
                            dtype=torch.int32,
                            device="cuda",
                        ),
                    )
                    if with_track
                    else {}
                )

                def run_with(active_rows: bool):
                    c = ckpt.clone()
                    wp, cb, fl = write_pos.clone(), cache_base.clone(), is_flush.clone()
                    with (
                        patch.object(
                            gdn_replayssm_spec_decode,
                            "is_sm100_supported",
                            lambda: active_rows,
                        ),
                        patch.object(
                            gdn_replayssm_spec_decode,
                            "_use_tiled_commit",
                            return_value=False,
                        ),
                        triton.knobs.language.scope(),
                    ):
                        # Both commits compile with FP fusion, as served.
                        triton.knobs.language.default_fp_fusion = True
                        triton.knobs.language.force_disable_fp_fusion = False
                        self.assertEqual(
                            _use_active_row_commit(c, d_cache, k_cache, h, hv, v, k),
                            active_rows,
                        )
                        commit_gdn_replayssm_circular(
                            checkpoint_state=c,
                            d_cache=d_cache,
                            k_cache=k_cache,
                            g_cache=g_cache,
                            d_residual_cache=d_res,
                            k_residual_cache=k_res,
                            state_batch_indices=state_idx,
                            replay_indices=replay_idx,
                            write_pos=wp,
                            cache_base=cb,
                            is_flush=fl,
                            accept_lens=accept_lens,
                            **track_kw,
                        )
                    return c, wp, cb, fl

                ref_c, ref_wp, ref_cb, ref_fl = run_with(False)
                got_c, got_wp, got_cb, got_fl = run_with(True)
                self.assertTrue(
                    torch.equal(got_c.view(torch.int16), ref_c.view(torch.int16))
                )
                self.assertEqual(got_wp.tolist(), ref_wp.tolist())
                self.assertEqual(got_cb.tolist(), ref_cb.tolist())
                self.assertEqual(got_fl.tolist(), ref_fl.tolist())


if __name__ == "__main__":
    unittest.main()
