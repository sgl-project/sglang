"""ReplaySSM verify launch selection on faked architectures (no GPU).

``gdn_replayssm_spec_decode`` overrides the caller's V tile and pipeline depth
only on gfx950 at the Qwen3.5/3.8 MTP shape. These cases pin which launch each
architecture and batch size gets; bit-exactness of the kernel is covered by the
GPU ReplaySSM tests.
"""

import unittest
from unittest import mock

import torch

from sglang.kernels.ops.attention.linear import gdn_replayssm_spec_decode as module
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

RING, WINDOW, HEAD_DIM = 16, 4, 128


def _selected_launch(*, gfx95, batch_size, value_heads=48, width=HEAD_DIM, ring=RING):
    """The (block_v, num_stages) the verify launch receives from the caller's defaults."""
    tokens = batch_size * WINDOW
    q = torch.empty(tokens, 1, width)
    v = torch.empty(tokens, value_heads, width)
    with (
        mock.patch.object(module, "_IS_GFX95", gfx95),
        mock.patch.object(module, "_launch_gdn_spec") as launch,
    ):
        module.gdn_replayssm_spec_decode(
            q=q,
            k=q,
            v=v,
            a=None,
            b=None,
            A_log=None,
            dt_bias=None,
            out=None,
            checkpoint_state=torch.empty(1, value_heads, width, width),
            d_cache=None,
            k_cache=None,
            g_cache=None,
            rawv_cache=None,
            rawk_cache=None,
            beta_cache=None,
            query_start_loc=torch.arange(0, tokens + 1, WINDOW, dtype=torch.int32),
            ssm_state_indices=None,
            replay_indices=None,
            write_pos=None,
            cache_base=None,
            is_flush=torch.zeros(1, dtype=torch.int8),
            max_cache_len=ring,
            max_spec_len=WINDOW,
            launch_mode="verify",
        )
    # _launch_gdn_spec(..., block_v, num_warps, num_stages, nk, bs_min,
    # null_block_id, dot_precision)
    args = launch.call_args.args
    return args[-7], args[-5]


class TestReplayssmVerifyLaunch(CustomTestCase):
    def test_gfx950_uses_one_stage_at_every_batch_size(self):
        for batch_size in (1, 4, 8, 16, 32, 64):
            self.assertEqual(_selected_launch(gfx95=True, batch_size=batch_size)[1], 1)

    def test_gfx950_wide_tile_starts_at_768_programs(self):
        # 48 value heads: 15 requests = 720 programs, 16 requests = 768.
        self.assertEqual(_selected_launch(gfx95=True, batch_size=15)[0], 64)
        self.assertEqual(_selected_launch(gfx95=True, batch_size=16)[0], 128)
        # 24 value heads (TP2): the wide tile starts at batch 32, as before.
        self.assertEqual(
            _selected_launch(gfx95=True, batch_size=31, value_heads=24)[0], 64
        )
        self.assertEqual(
            _selected_launch(gfx95=True, batch_size=32, value_heads=24)[0], 128
        )

    def test_other_architectures_keep_the_caller_launch(self):
        for batch_size in (1, 16, 32, 64):
            self.assertEqual(
                _selected_launch(gfx95=False, batch_size=batch_size), (64, 2)
            )

    def test_other_shapes_keep_the_caller_launch_on_gfx950(self):
        self.assertEqual(
            _selected_launch(gfx95=True, batch_size=16, width=64, value_heads=48),
            (64, 2),
        )
        self.assertEqual(_selected_launch(gfx95=True, batch_size=16, ring=8), (64, 2))


if __name__ == "__main__":
    unittest.main()
