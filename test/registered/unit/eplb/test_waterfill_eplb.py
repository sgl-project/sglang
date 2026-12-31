"""Unit tests for Waterfill and EPLB updater compatibility."""

from sglang.srt.configs.shared_experts import SharedExpertsConfig
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.layers.moe import topk as topk_module
from sglang.srt.layers.moe.topk import TopKConfig
from sglang.srt.layers.moe.utils import MoeA2ABackend
from sglang.srt.layers.moe.waterfill import (
    WaterfillBalancer,
    expand_topk_with_shared_expert,
)
from sglang.srt.runtime_context import get_flags, get_parallel
from sglang.test.test_utils import CustomTestCase


def _topk_config():
    return TopKConfig(
        top_k=4,
        shared_experts=SharedExpertsConfig(num_fused_shared_experts=1),
        routed_scaling_factor=1.0,
    )


def _process_per_rank_ids(
    topk_ids, topk_weights, topk_config, dispatch_info, fake_eplb_postprocess
):
    with (
        patch.object(topk_module, "_is_cuda", True),
        patch.object(topk_module, "_use_aiter", False),
        patch.object(topk_module, "has_per_rank_fused_shared_slots", return_value=True),
        get_parallel().override(moe_ep_size=8, moe_ep_rank=7),
        patch.object(
            topk_module,
            "_biased_grouped_topk_postprocess",
            side_effect=fake_eplb_postprocess,
        ),
    ):
        processed_ids, _, recorder_ids = topk_module._post_process_topk_ids(
            topk_ids=topk_ids.clone(),
            topk_weights=topk_weights.clone(),
            topk_config=topk_config,
            router_logits=torch.empty((1, 256)),
            layer_id=0,
            expert_location_dispatch_info=dispatch_info,
        )
    return processed_ids, recorder_ids


def _waterfill_shared_slots(backend, num_tokens, static):
    """Stub only the remote-selection kernel; use the real local expansion."""
    calls = {"local": 0, "remote": 0}
    local_expand = expand_topk_with_shared_expert.__wrapped__

    def counted_local(*args, **kwargs):
        calls["local"] += 1
        return local_expand(*args, **kwargs)

    def remote_boundary(ids, weights, *_args, **_kwargs):
        calls["remote"] += 1
        remapped = ids + torch.div(ids, 32, rounding_mode="floor")
        remapped = torch.where(ids >= 0, remapped, ids)
        remote_shared = torch.full(
            (ids.shape[0], 1), 65, dtype=ids.dtype
        )  # Rank 0's shared expert assigned to rank 1.
        return (
            torch.cat((remapped, remote_shared), dim=1),
            torch.cat(
                (
                    torch.where(ids < 0, 0.0, weights),
                    torch.full_like(weights[:, :1], 0.25),
                ),
                dim=1,
            ),
        )

    with (
        get_flags().moe.override(a2a_backend=backend),
        get_parallel().override(
            tp_size=2,
            tp_rank=0,
            attn_tp_size=2,
            attn_tp_rank=0,
            moe_ep_size=2,
            moe_ep_rank=0,
            moe_tp_size=1,
            moe_tp_rank=0,
        ),
        patch(
            "sglang.srt.layers.moe.waterfill.expand_topk_with_shared_expert",
            side_effect=counted_local,
        ),
        patch(
            "sglang.srt.layers.moe.waterfill.materialize_waterfill_dispatch_fused",
            side_effect=remote_boundary,
        ),
    ):
        balancer = WaterfillBalancer(64, 2, 0, 17, 0.25)
        balancer.use_static_waterfill = static
        counts = torch.zeros(2, dtype=torch.int64)
        if static:
            plan = balancer._build_static_dispatch_plan(counts)
        else:
            plan = balancer._build_dynamic_dispatch_plan(counts, None, 2)
        ids = torch.arange(num_tokens * 2, dtype=torch.int32).reshape(num_tokens, 2)
        ids = ids % 65 - 1
        weights = torch.arange(1, ids.numel() + 1, dtype=torch.float32).reshape(
            ids.shape
        )
        actual_ids, actual_weights = balancer._materialize_dispatch(ids, weights, plan)

    expected_ids = torch.where(
        ids < 0, ids, ids + torch.div(ids, 32, rounding_mode="floor")
    )
    expected_weights = torch.where(ids < 0, 0.0, weights)
    torch.testing.assert_close(actual_ids[:, :-1], expected_ids)
    torch.testing.assert_close(actual_weights[:, :-1], expected_weights)
    torch.testing.assert_close(
        actual_weights[:, -1], torch.full_like(weights[:, 0], 0.25)
    )
    return actual_ids[:, -1], calls


class TestWaterfillEPLB(CustomTestCase):
    def test_megamoe_waterfill_expands_remote_shared_handoff_locally(self):
        """Above-cap MegaMoE fallback cannot transport a remote shared slot."""
        for backend in (MoeA2ABackend.MEGAMOE, MoeA2ABackend.DEEPEP):
            for static in (True, False):
                for num_tokens in (8, 64):
                    with self.subTest(backend=backend, static=static, batch=num_tokens):
                        shared, calls = _waterfill_shared_slots(
                            backend, num_tokens, static
                        )
                        expect_remote = (
                            backend == MoeA2ABackend.DEEPEP and num_tokens >= 64
                        )
                        self.assertEqual(calls["remote"], int(expect_remote))
                        self.assertEqual(calls["local"], int(not expect_remote))
                        expected = 65 if expect_remote else 32
                        self.assertTrue(
                            torch.equal(shared, torch.full_like(shared, expected))
                        )

    def test_topk_recorder_ids_exclude_per_rank_fused_shared_slots(self):
        topk_ids = torch.tensor([[0, 33, 263, 256]], dtype=torch.int32)
        topk_weights = torch.ones_like(topk_ids, dtype=torch.float32)
        topk_config = _topk_config()
        dispatch_info = SimpleNamespace(
            num_physical_experts=264, ep_dispatch_algorithm="static"
        )

        def fake_eplb_postprocess(
            ids, expert_location_dispatch_info, num_token_non_padded
        ):
            return ids

        processed_ids, recorder_ids = _process_per_rank_ids(
            topk_ids, topk_weights, topk_config, dispatch_info, fake_eplb_postprocess
        )

        self.assertTrue(torch.equal(processed_ids, torch.tensor([[0, 34, 270, 271]])))
        self.assertTrue(torch.equal(recorder_ids, torch.tensor([[0, 33, 263]])))

    def test_eplb_remaps_every_column_of_routed_only_per_rank_ids(self):
        """EPLB must remap all routed columns before shared-slot append and capture."""
        topk_ids = torch.tensor([[0, 33, 262]], dtype=torch.int32)
        topk_weights = torch.ones_like(topk_ids, dtype=torch.float32)
        topk_config = _topk_config()
        dispatch_info = SimpleNamespace(
            num_physical_experts=264, ep_dispatch_algorithm="static"
        )

        def fake_eplb_postprocess(
            ids, expert_location_dispatch_info, num_token_non_padded
        ):
            return ids + 1

        processed_ids, recorder_ids = _process_per_rank_ids(
            topk_ids, topk_weights, topk_config, dispatch_info, fake_eplb_postprocess
        )

        # Physical ids 1, 34, 263 in the EP8 per-rank layout; 271 is rank 7's shared slot.
        self.assertTrue(torch.equal(processed_ids, torch.tensor([[1, 35, 270, 271]])))
        self.assertTrue(torch.equal(recorder_ids, torch.tensor([[1, 34, 263]])))

    def test_topk_recorder_ids_exclude_global_fused_shared_slot(self):
        topk_ids = torch.tensor([[0, 33, 200, 256]], dtype=torch.int32)
        topk_weights = torch.ones_like(topk_ids, dtype=torch.float32)
        topk_config = _topk_config()
        dispatch_info = SimpleNamespace(
            num_physical_experts=256, ep_dispatch_algorithm="static"
        )

        def fake_eplb_postprocess(
            ids, expert_location_dispatch_info, num_token_non_padded
        ):
            return ids + 1

        with (
            patch.object(topk_module, "_is_cuda", True),
            patch.object(topk_module, "_use_aiter", False),
            patch.object(
                topk_module, "has_per_rank_fused_shared_slots", return_value=False
            ),
            patch.object(
                topk_module,
                "_biased_grouped_topk_postprocess",
                side_effect=fake_eplb_postprocess,
            ),
        ):
            processed_ids, _, recorder_ids = topk_module._post_process_topk_ids(
                topk_ids=topk_ids.clone(),
                topk_weights=topk_weights.clone(),
                topk_config=topk_config,
                router_logits=torch.empty((1, 256)),
                layer_id=0,
                expert_location_dispatch_info=dispatch_info,
            )

        self.assertTrue(torch.equal(processed_ids, torch.tensor([[1, 34, 201, 256]])))
        self.assertTrue(torch.equal(recorder_ids, torch.tensor([[1, 34, 201]])))


if __name__ == "__main__":
    unittest.main()
