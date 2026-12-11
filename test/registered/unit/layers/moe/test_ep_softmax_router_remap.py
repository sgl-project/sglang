import unittest
from unittest.mock import patch

import torch

from sglang.kernels.ops.moe import moe_fused_gate as moe_fused_gate_mod
from sglang.srt.environ import envs
from sglang.srt.layers.moe.ep_remap import (
    prepare_softmax_topk_kwargs,
    resolve_ep_remap_policy,
)
from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
from sglang.srt.layers.moe.token_dispatcher.standard import StandardDispatcher
from sglang.srt.layers.moe.topk import (
    StandardTopKOutputLocalMapped,
    TopK,
    TopKConfig,
    select_experts,
)
from sglang.srt.layers.moe.utils import MoeRunnerBackend
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestEpSoftmaxRouterRemap(CustomTestCase):
    def setUp(self):
        self.enterContext(
            get_context().override_server_args(model_path="dummy", device="cpu")
        )

    def _parallel_ep(self, ep_size: int = 2, ep_rank: int = 1):
        return get_parallel().override(
            tp_size=ep_size,
            tp_rank=ep_rank,
            tp_group=None,
            attn_dp_size=1,
            attn_dp_rank=0,
            attn_cp_size=1,
            attn_cp_rank=0,
            attn_tp_size=ep_size,
            attn_tp_rank=ep_rank,
            attn_tp_group=None,
            moe_ep_size=ep_size,
            moe_ep_rank=ep_rank,
            moe_ep_group=None,
            moe_tp_size=1,
            moe_tp_rank=0,
            moe_tp_group=None,
        )

    def test_policy_and_softmax_kwargs(self):
        cfg = TopKConfig(top_k=10, renormalize=True, scoring_func="softmax")
        with self._parallel_ep(ep_size=2, ep_rank=1):
            with envs.SGLANG_DISABLE_FUSED_EP_REMAP.override(False):
                pol = resolve_ep_remap_policy(
                    topk_config=cfg,
                    is_cuda=True,
                    use_aiter=False,
                    is_xpu=False,
                    is_expert_remapping_enabled_fn=lambda: False,
                )
                self.assertTrue(pol.can_fuse_static)
                kwargs, masked, remapped = prepare_softmax_topk_kwargs(
                    policy=pol,
                    topk_config=cfg,
                    num_routed_experts=512,
                    scoring_func="softmax",
                    num_token_non_padded=None,
                    expert_location_dispatch_info=None,
                    routing_overridden=False,
                )
                self.assertFalse(masked)
                self.assertTrue(remapped)
                self.assertEqual(kwargs, {"ep_start": 256, "ep_end": 512})

            with envs.SGLANG_DISABLE_FUSED_EP_REMAP.override(True):
                pol_off = resolve_ep_remap_policy(
                    topk_config=cfg,
                    is_cuda=True,
                    use_aiter=False,
                    is_xpu=False,
                    is_expert_remapping_enabled_fn=lambda: False,
                )
                self.assertFalse(pol_off.can_fuse_static)
                self.assertFalse(pol_off.allow_padded_row_mask)

    def test_bind_runner_backend_refreshes_policy(self):
        with (
            self._parallel_ep(ep_size=2, ep_rank=1),
            patch("sglang.srt.layers.moe.topk._is_cuda", True),
        ):
            tk = TopK(top_k=10, renormalize=True, layer_id=0)
            tk.bind_runner_backend(MoeRunnerBackend.TRITON)
            self.assertEqual(tk.topk_config.ep_remap_policy.ep_size, 2)
            self.assertEqual(tk.topk_config.ep_remap_policy.ep_rank, 1)

    def test_dispatcher_local_mapped_no_double_remap_and_custom_guard(self):
        with self._parallel_ep(ep_size=2, ep_rank=1):
            rcfg = MoeRunnerConfig(
                num_experts=8,
                num_local_experts=4,
                num_fused_shared_experts=0,
                top_k=2,
                hidden_size=16,
                intermediate_size_per_partition=16,
                runner_backend=MoeRunnerBackend.TRITON,
            )
            disp = StandardDispatcher(rcfg)
            hidden = torch.zeros(2, 16)
            local_ids = torch.tensor([[0, -1], [-1, 3]], dtype=torch.int32)
            weights = torch.tensor([[0.6, 0.4], [0.5, 0.5]], dtype=torch.float32)
            logits = torch.zeros(2, 8)
            out = StandardTopKOutputLocalMapped(weights, local_ids, logits)

            with patch(
                "sglang.srt.layers.moe.token_dispatcher.standard.get_device",
                return_value="cpu",
            ):
                res = disp.dispatch(hidden, out)
                # Preserves local_expert_mapping contract without re-remapping local IDs.
                self.assertIsNotNone(disp.local_expert_mapping)
                self.assertTrue(torch.equal(res.topk_output.topk_ids, local_ids))

                # Custom external mapping must raise instead of silently skipping.
                disp.local_expert_mapping = torch.arange(8, dtype=torch.int32)
                with self.assertRaisesRegex(ValueError, "custom local_expert_mapping"):
                    disp.dispatch(hidden, out)

    def test_moe_fused_gate_ep_remap_bypasses_fast_paths(self):
        """EP remap must bypass moe_route_warp even when softmax shape is covered."""
        captured = {}

        class _FakeKernel:
            def __getitem__(self, _grid):
                def _launch(*_args, **kwargs):
                    captured.update(kwargs)
                    # args[6] = weights, args[7] = indices in _router_triton_kernel
                    _args[6].fill_(0.1)
                    _args[7].fill_(1)

                return _launch

        scores = torch.zeros(2, 512, dtype=torch.bfloat16)
        warp_weights = torch.full((2, 10), 0.1, dtype=torch.float32)
        warp_global_ids = torch.full((2, 10), 400, dtype=torch.int32)

        with (
            patch.object(moe_fused_gate_mod.moe_route_warp, "covered", return_value=True),
            patch.object(
                moe_fused_gate_mod.moe_route_warp, "bias_layout_ok", return_value=True
            ),
            patch.object(
                moe_fused_gate_mod.moe_route_warp,
                "moe_route_warp",
                return_value=(warp_weights, warp_global_ids),
            ) as mock_warp,
            patch.object(
                moe_fused_gate_mod, "_router_triton_kernel", _FakeKernel()
            ),
        ):
            _, remapped_ids = moe_fused_gate_mod.moe_fused_gate(
                scores,
                None,
                topk=10,
                scoring_func="softmax",
                renormalize=True,
                ep_start=256,
                ep_end=512,
            )
            mock_warp.assert_not_called()
            self.assertTrue(captured["HAS_EP_REMAP"])
            self.assertEqual(captured["EP_START"], 256)
            self.assertEqual(captured["EP_END"], 512)
            self.assertTrue(torch.equal(remapped_ids, torch.ones(2, 10, dtype=torch.int32)))

            _, global_ids = moe_fused_gate_mod.moe_fused_gate(
                scores,
                None,
                topk=10,
                scoring_func="softmax",
                renormalize=True,
            )
            mock_warp.assert_called_once()
            self.assertTrue(torch.equal(global_ids, warp_global_ids))

    def test_select_experts_dp_pad_rows_preserves_local_remap(self):
        """DP pad masking after merge keeps live local EP IDs and masks padding rows to -1."""
        cfg = TopKConfig(top_k=2, renormalize=True, scoring_func="softmax")
        hidden = torch.zeros(4, 16)
        logits = torch.zeros(4, 8)
        dp_real_rows = torch.tensor([1, 0], dtype=torch.int64)
        fake_w = torch.full((4, 2), 0.5, dtype=torch.float32)
        fake_i = torch.tensor(
            [[0, -1], [2, 3], [1, 0], [-1, 2]], dtype=torch.int32
        )

        with (
            self._parallel_ep(ep_size=2, ep_rank=1),
            envs.SGLANG_DISABLE_FUSED_EP_REMAP.override(False),
            patch("sglang.srt.layers.moe.topk._is_cuda", True),
            patch("sglang.srt.layers.moe.topk._resolve_dp_real_rows", return_value=dp_real_rows),
            patch("sglang.srt.layers.moe.topk._can_fuse_padded_region", return_value=False),
            patch("sglang.srt.layers.moe.topk.fused_topk", return_value=(fake_w, fake_i.clone())) as mock_ft,
        ):
            out = select_experts(hidden, logits, cfg)
            self.assertIsInstance(out, StandardTopKOutputLocalMapped)
            self.assertEqual(mock_ft.call_args.kwargs["ep_start"], 4)
            self.assertEqual(mock_ft.call_args.kwargs["ep_end"], 8)
            expected_ids = torch.tensor(
                [[0, -1], [-1, -1], [-1, -1], [-1, -1]], dtype=torch.int32
            )
            self.assertTrue(torch.equal(out.topk_ids, expected_ids))


if __name__ == "__main__":
    unittest.main()
