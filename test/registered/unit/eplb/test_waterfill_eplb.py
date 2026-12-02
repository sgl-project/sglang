"""Unit tests for Waterfill and EPLB updater compatibility."""

from sglang.srt.configs.shared_experts import SharedExpertsConfig
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=11, suite="base-a-test-cpu")

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.layers.moe import topk as topk_module
from sglang.srt.layers.moe.topk import TopKConfig
from sglang.srt.runtime_context import get_parallel
from sglang.test.test_utils import CustomTestCase


class TestWaterfillEPLB(CustomTestCase):
    def test_topk_recorder_ids_exclude_per_rank_fused_shared_slots(self):
        topk_ids = torch.tensor([[0, 33, 263, 256]], dtype=torch.int32)
        topk_weights = torch.ones_like(topk_ids, dtype=torch.float32)
        topk_config = TopKConfig(
            top_k=4,
            shared_experts=SharedExpertsConfig(num_fused_shared_experts=1),
            routed_scaling_factor=1.0,
        )
        dispatch_info = SimpleNamespace(
            num_physical_experts=264, ep_dispatch_algorithm="static"
        )

        def fake_eplb_postprocess(
            ids, expert_location_dispatch_info, num_token_non_padded
        ):
            return ids

        with (
            patch.object(topk_module, "_is_cuda", True),
            patch.object(topk_module, "_use_aiter", False),
            patch.object(
                topk_module, "has_per_rank_fused_shared_slots", return_value=True
            ),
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

        self.assertTrue(torch.equal(processed_ids, torch.tensor([[0, 34, 270, 271]])))
        self.assertTrue(torch.equal(recorder_ids, torch.tensor([[0, 33, 263]])))

    def test_eplb_remaps_every_column_of_routed_only_per_rank_ids(self):
        """EPLB must remap all routed columns before shared-slot append and capture."""
        topk_ids = torch.tensor([[0, 33, 262]], dtype=torch.int32)
        topk_weights = torch.ones_like(topk_ids, dtype=torch.float32)
        topk_config = TopKConfig(
            top_k=4,
            shared_experts=SharedExpertsConfig(num_fused_shared_experts=1),
            routed_scaling_factor=1.0,
        )
        dispatch_info = SimpleNamespace(
            num_physical_experts=264, ep_dispatch_algorithm="static"
        )

        def fake_eplb_postprocess(
            ids, expert_location_dispatch_info, num_token_non_padded
        ):
            return ids + 1

        with (
            patch.object(topk_module, "_is_cuda", True),
            patch.object(topk_module, "_use_aiter", False),
            patch.object(
                topk_module, "has_per_rank_fused_shared_slots", return_value=True
            ),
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

        # Physical ids 1, 34, 263 in the EP8 per-rank layout; 271 is rank 7's shared slot.
        self.assertTrue(torch.equal(processed_ids, torch.tensor([[1, 35, 270, 271]])))
        self.assertTrue(torch.equal(recorder_ids, torch.tensor([[1, 34, 263]])))

    def test_topk_recorder_ids_exclude_global_fused_shared_slot(self):
        topk_ids = torch.tensor([[0, 33, 200, 256]], dtype=torch.int32)
        topk_weights = torch.ones_like(topk_ids, dtype=torch.float32)
        topk_config = TopKConfig(
            top_k=4,
            shared_experts=SharedExpertsConfig(num_fused_shared_experts=1),
            routed_scaling_factor=1.0,
        )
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

    def test_non_cuda_hip_remaps_all_routed_only_per_rank_ids(self):
        """A routed-only result still needs EPLB remapping for its last column."""
        topk_ids = torch.tensor([[0, 3, 6]], dtype=torch.int32)
        topk_config = TopKConfig(
            top_k=4,
            shared_experts=SharedExpertsConfig(num_fused_shared_experts=1),
            routed_scaling_factor=1.0,
        )
        dispatch_info = SimpleNamespace(
            num_physical_experts=8,
            ep_dispatch_algorithm="static",
            partial_logical_to_rank_dispatch_physical_map=torch.tensor(
                [1, 2, 3, 4, 5, 6, 7, 0], dtype=torch.int32
            ),
        )

        with (
            patch.object(topk_module, "_is_cuda", False),
            patch.object(topk_module, "_is_hip", False),
            patch.object(topk_module, "_use_aiter", False),
            patch.object(
                topk_module, "has_per_rank_fused_shared_slots", return_value=True
            ),
            get_parallel().override(moe_ep_size=2, moe_ep_rank=1),
            patch.object(
                topk_module,
                "topk_ids_logical_to_physical",
                wraps=topk_module.topk_ids_logical_to_physical,
            ) as remap,
        ):
            processed_ids, _, recorder_ids = topk_module._post_process_topk_ids(
                topk_ids=topk_ids,
                topk_weights=torch.ones_like(topk_ids, dtype=torch.float32),
                topk_config=topk_config,
                router_logits=torch.empty((1, 8)),
                layer_id=0,
                expert_location_dispatch_info=dispatch_info,
            )

        remap.assert_called_once()
        self.assertTrue(torch.equal(remap.call_args.args[0], topk_ids))
        self.assertTrue(torch.equal(recorder_ids, torch.tensor([[1, 4, 7]])))
        self.assertTrue(torch.equal(processed_ids, torch.tensor([[1, 5, 8, 9]])))

    def test_non_cuda_hip_excludes_router_written_shared_id_from_remap(self):
        """The router's shared ID is outside the EPLB table and recorder."""
        topk_ids = torch.tensor([[0, 3, 6, 8]], dtype=torch.int32)
        topk_config = TopKConfig(
            top_k=4,
            shared_experts=SharedExpertsConfig(num_fused_shared_experts=1),
            routed_scaling_factor=1.0,
        )
        dispatch_info = SimpleNamespace(
            num_physical_experts=8,
            ep_dispatch_algorithm="static",
            partial_logical_to_rank_dispatch_physical_map=torch.tensor(
                [1, 2, 3, 4, 5, 6, 7, 0], dtype=torch.int32
            ),
        )

        with (
            patch.object(topk_module, "_is_cuda", False),
            patch.object(topk_module, "_is_hip", False),
            patch.object(topk_module, "_use_aiter", False),
            patch.object(
                topk_module, "has_per_rank_fused_shared_slots", return_value=False
            ),
            patch.object(
                topk_module,
                "topk_ids_logical_to_physical",
                wraps=topk_module.topk_ids_logical_to_physical,
            ) as remap,
        ):
            processed_ids, _, recorder_ids = topk_module._post_process_topk_ids(
                topk_ids=topk_ids,
                topk_weights=torch.ones_like(topk_ids, dtype=torch.float32),
                topk_config=topk_config,
                router_logits=torch.empty((1, 8)),
                layer_id=0,
                expert_location_dispatch_info=dispatch_info,
            )

        remap.assert_called_once()
        self.assertTrue(torch.equal(remap.call_args.args[0], torch.tensor([[0, 3, 6]])))
        self.assertTrue(torch.equal(recorder_ids, torch.tensor([[1, 4, 7]])))
        self.assertTrue(torch.equal(processed_ids, torch.tensor([[1, 4, 7, 8]])))

    def test_non_cuda_hip_preserves_padding_after_per_rank_shared_append(self):
        """Padded tokens retain the no-expert sentinel in every dispatch slot."""
        topk_ids = torch.tensor([[0, 3, 6], [1, 2, 5]], dtype=torch.int32)
        topk_config = TopKConfig(
            top_k=4,
            shared_experts=SharedExpertsConfig(num_fused_shared_experts=1),
            routed_scaling_factor=1.0,
        )

        with (
            patch.object(topk_module, "_is_cuda", False),
            patch.object(topk_module, "_is_hip", False),
            patch.object(topk_module, "_is_npu", False),
            patch.object(topk_module, "_use_aiter", False),
            patch.object(
                topk_module, "has_per_rank_fused_shared_slots", return_value=True
            ),
            get_parallel().override(moe_ep_size=2, moe_ep_rank=1),
        ):
            processed_ids, _, _ = topk_module._post_process_topk_ids(
                topk_ids=topk_ids,
                topk_weights=torch.ones_like(topk_ids, dtype=torch.float32),
                topk_config=topk_config,
                router_logits=torch.empty((2, 8)),
                layer_id=0,
                num_token_non_padded=torch.tensor(1),
            )

        self.assertTrue(torch.equal(processed_ids[1], torch.tensor([-1, -1, -1, -1])))


if __name__ == "__main__":
    unittest.main()
