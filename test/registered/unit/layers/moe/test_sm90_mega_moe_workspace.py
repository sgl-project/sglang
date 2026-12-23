# SPDX-License-Identifier: Apache-2.0
"""Check SM90 MegaMoE workspace limits and per-peer tile order without a GPU."""

import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.layers.moe import mega_moe, mega_moe_sm90  # noqa: E402

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestSm90Workspace(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.config = SimpleNamespace(model_type="qwen3_5_moe_text")
        self.parallel = SimpleNamespace(
            tp_size=4,
            moe_ep_size=4,
            moe_dp_size=1,
            attn_dp_size=1,
            attn_cp_size=1,
            pp_size=1,
        )

    def test_selection(self):
        from sglang.srt.environ import envs

        def select(fused=0):
            return mega_moe_sm90.qwen35_workspace_rows(
                self.config, self.parallel, fused
            )

        with (
            patch.object(mega_moe_sm90, "_device_sm", 90),
            patch.object(
                envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK,
                "get",
                return_value=8192,
            ),
            patch.object(
                envs.SGLANG_QWEN35_SM90_MOE_WORKSPACE_ROWS, "get", return_value=2048
            ) as cfg,
        ):
            self.assertEqual(select(), 2048)
            self.assertEqual(select(1), 0)
            with patch.object(mega_moe_sm90, "_device_sm", 100):
                self.assertEqual(select(), 0)
            with patch.object(self.config, "model_type", "qwen2_moe"):
                self.assertEqual(select(), 0)
            for name in vars(self.parallel):
                with self.subTest(name=name), patch.object(self.parallel, name, 2):
                    self.assertEqual(select(), 0)
            cfg.return_value = 0
            self.assertEqual(select(), 0)
            for bad in (-1, 8193):
                cfg.return_value = bad
                with self.assertRaises(ValueError):
                    select()

    def test_tile_order_and_padding(self):
        for valid in (0, 1, 4, 5, 8, 9):
            with self.subTest(valid=valid):
                self.check_tiles(valid, 9, [4, 4, 1])
        self.check_tiles(4, 4, [4])
        self.check_tiles(0, 0, [0])
        self.check_tiles(3, None, [3])
        self.check_tiles(3, None, [3], mxfp4=True)

    def check_tiles(self, valid, extent, widths, *, mxfp4=False):
        buf = SimpleNamespace(
            num_max_tokens_per_rank=4,
            x=None,
            x_sf=None,
            topk_idx=None,
            topk_weights=None,
        )
        experts = SimpleNamespace(
            mega_l1_weights=None, mega_l2_weights=None, _mega_moe_sm90_mxfp4=mxfp4
        )
        x = torch.arange(1, 1 + valid * 8, dtype=torch.bfloat16).reshape(valid, 8)
        ids = torch.ones((valid, 2), dtype=torch.int32)
        weights = torch.full((valid, 2), 0.5)
        calls = []

        def dispatch(inp, idx, w, *args, num_tokens, group_size, routed_scaling_factor):
            self.assertEqual(num_tokens, len(inp))
            self.assertEqual(group_size, 128)
            self.assertEqual(routed_scaling_factor, 0.25)
            pad = inp[:, 0] == 0
            self.assertTrue((idx[pad] == -1).all())
            self.assertTrue((w[pad] == 0).all())
            self.assertTrue((idx[~pad] == 1).all())
            self.assertTrue((w[~pad] == 0.5).all())
            calls.append(num_tokens)
            buf.input = inp

        def execute(out, a, b, workspace, **kwargs):
            self.assertIs(workspace, buf)
            self.assertEqual(kwargs["recipe"], (1, 1, 32) if mxfp4 else (128, 128, 128))
            self.assertEqual(kwargs["activation_clamp"], 4.0)
            self.assertEqual(out.shape[0], max(1, len(buf.input)))
            out[: len(buf.input)].copy_(buf.input)

        dg = SimpleNamespace(mega_moe_pre_dispatch_sm90=dispatch)
        if mxfp4:
            dg.fp8_mxfp4_mega_moe = execute
        else:
            dg.fp8_mega_moe = execute
        with patch.dict(sys.modules, deep_gemm=dg):
            y = mega_moe_sm90.run_sm90_mega_routed(
                experts,
                x,
                ids,
                weights,
                buf,
                valid,
                hidden_size=8,
                common_rows=extent,
                activation_clamp=4.0,
                routed_scaling_factor=0.25,
            )
        self.assertEqual(calls, widths)
        torch.testing.assert_close(y, x, rtol=0, atol=0)

    def test_logical_budget_is_independent(self):
        from sglang.srt.environ import envs

        with (
            patch.dict(sys.modules, deep_gemm=SimpleNamespace()),
            patch.object(mega_moe, "_device_sm", 90),
            patch.object(
                envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK,
                "get",
                return_value=16,
            ),
            patch.object(mega_moe, "_mega_moe_mma_type", return_value="fp8xfp8"),
            patch.object(mega_moe, "mega_moe_symm_buffer") as allocate,
            patch.object(mega_moe, "run_sm90_mega_routed") as run,
        ):

            def submit(layout):
                mega_moe.run_mega_routed_experts(
                    SimpleNamespace(),
                    torch.ones(8, 8),
                    torch.ones(8, 2),
                    torch.ones(8, 2),
                    hidden_size=8,
                    intermediate_size=4,
                    top_k=2,
                    num_tokens=8,
                    sm90_workspace=layout,
                )

            submit(None)
            self.assertEqual(allocate.call_args.kwargs["num_max_tokens_per_rank"], 16)
            submit((4, 9))
            self.assertEqual(allocate.call_args.kwargs["num_max_tokens_per_rank"], 4)
            self.assertEqual(run.call_args.kwargs["common_rows"], 9)
            for bad in ((4, 7), (4, 17), (0, 8), (17, 8)):
                with self.assertRaises(ValueError):
                    submit(bad)
            self.assertEqual(allocate.call_count, 2)


if __name__ == "__main__":
    unittest.main()
