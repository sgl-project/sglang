"""NPU routing coverage requiring the registered MoE operator API."""

import unittest
from unittest.mock import patch

import torch

from sglang.srt.configs.shared_experts import SharedExpertsConfig
from sglang.srt.eplb.expert_location import ExpertLocationMetadata
from sglang.srt.hardware_backend.npu.moe import topk as npu_topk
from sglang.srt.hardware_backend.npu.moe.topk import fused_topk_npu
from sglang.srt.layers.moe import topk as topk_module
from sglang.srt.layers.moe.topk import TopK, fused_topk_torch_native
from sglang.srt.layers.moe.utils import initialize_moe_config
from sglang.srt.runtime_context import (
    get_context,
    get_model,
    get_parallel,
    get_resources,
)
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=10, suite="extra-b-test-1-npu-a3")


def _placement(num_layers=1):
    logical_to_physical = torch.tensor([[2, 0, 3, 1]], dtype=torch.int64).repeat(
        num_layers, 1
    )
    physical_to_logical = logical_to_physical.argsort(dim=-1)
    all_physical = torch.full((num_layers, 4, 4), -1, dtype=torch.int64)
    all_physical[:, :, 0] = logical_to_physical
    return ExpertLocationMetadata(
        physical_to_logical_map=physical_to_logical,
        physical_to_logical_map_cpu=physical_to_logical.clone(),
        logical_to_all_physical_map=all_physical,
        logical_to_all_physical_map_cpu=all_physical.clone(),
        logical_to_all_physical_map_num_valid=torch.ones(
            (num_layers, 4), dtype=torch.int64
        ),
        ep_size=1,
        logical_to_rank_dispatch_physical_map=logical_to_physical,
    )


class TestNPURoutingInputs(CustomTestCase):
    def setUp(self):
        super().setUp()
        config = get_context().override_server_args(
            ep_dispatch_algorithm="static", enable_eplb=True, eplb_async_rebalance=True
        )
        config.install()
        self.addCleanup(config.restore)
        initialize_moe_config()
        topology = get_parallel().override(
            attn_dp_size=1, attn_cp_size=1, attn_tp_size=1, attn_tp_rank=0
        )
        topology.__enter__()
        self.addCleanup(topology.__exit__, None, None, None)
        for name in ("_is_cuda", "_is_hip", "_use_aiter"):
            scope = patch.object(topk_module, name, False)
            scope.start()
            self.addCleanup(scope.stop)
        self.metadata = _placement()
        get_resources().expert_location_metadata = self.metadata
        self.addCleanup(setattr, get_resources(), "expert_location_metadata", None)
        self.hidden = torch.ones((4, 2))
        self.logits = torch.tensor([[9.0, 8.0, 1.0, 0.0]]).repeat(4, 1)

    def _router(self, **kwargs):
        shared_slots = kwargs.pop("num_fused_shared_experts", 0)
        layer_id = kwargs.pop("layer_id", 0)
        with get_model().override(
            shared_experts=SharedExpertsConfig(num_fused_shared_experts=shared_slots)
        ):
            return TopK(
                top_k=2 - shared_slots,
                layer_id=layer_id,
                custom_routing_function=fused_topk_torch_native,
                **kwargs,
            )

    def test_static_recording_preserves_padding_and_accumulates_once(self):
        _, info = self._router().routing_inputs()
        dispatch = self.metadata.logical_to_rank_dispatch_physical_map[0].npu()
        info.partial_logical_to_rank_dispatch_physical_map = dispatch
        ids = torch.tensor([[0, 1], [2, 3]], dtype=torch.int32).repeat(769, 1).npu()
        counts = torch.ones(4, dtype=torch.int32, device="npu")
        valid = torch.tensor(1501, dtype=torch.int32, device="npu")
        with patch.object(
            npu_topk, "get_global_expert_distribution_recorder"
        ) as get_recorder:
            recorder = get_recorder.return_value
            recorder.get_current_pass_count_buffer.return_value = counts
            routed = npu_topk._map_and_record_routes(ids, info, 0, valid)
            recorder.on_select_experts.assert_not_called()
        expected = dispatch.cpu()[ids.cpu()].int()
        torch.testing.assert_close(routed.cpu(), expected)
        histogram = torch.bincount(expected[:1501].flatten().long(), minlength=4)
        torch.testing.assert_close(counts.cpu(), 1 + histogram.int())

    def test_decode_counts_follow_live_dispatch_on_graph_replay(self):
        for logical, physical, top_k, tokens in [
            (19, 23, 8, 32),
            (384, 384, 6, 32),
            (384, 400, 6, 32),
            (384, 400, 8, 64),
            (384, 400, 6, 129),
        ]:
            with self.subTest(
                logical=logical, physical=physical, top_k=top_k, tokens=tokens
            ):
                self._check_decode_replay(logical, physical, top_k, tokens)

    def _check_decode_replay(self, logical, physical, top_k, tokens):
        _, info = self._router().routing_inputs()
        dispatch = torch.arange(logical, dtype=torch.int64, device="npu")
        info.partial_logical_to_rank_dispatch_physical_map = dispatch
        # Exercise both ends of the table even when a decode batch is small.
        ids = (torch.arange(tokens * top_k, dtype=torch.int32) - 1) % logical
        ids = ids.view(tokens, top_k).npu()
        counts = torch.zeros(physical, dtype=torch.int32, device="npu")
        valid = torch.tensor([tokens], dtype=torch.int32, device="npu")
        with patch.object(
            npu_topk, "get_global_expert_distribution_recorder"
        ) as get_recorder:
            recorder = get_recorder.return_value
            recorder.get_current_pass_count_buffer.return_value = counts
            npu_topk._map_and_record_routes(ids, info, 0, valid)
            graph = torch.npu.NPUGraph()
            with torch.npu.graph(graph):
                routed = npu_topk._map_and_record_routes(ids, info, 0, valid)
            recorder.on_select_experts.assert_not_called()

        counts.fill_(1)
        expected_counts = torch.ones_like(counts, device="cpu")
        for shift, rows in [(0, tokens), (physical - 1, 13), (1, 0)]:
            mapping = (torch.arange(logical) + shift) % physical
            dispatch.copy_(mapping)
            valid.fill_(rows)
            graph.replay()
            expected = mapping[ids.cpu()].int()
            expected_counts += torch.bincount(
                expected[:rows].flatten().long(), minlength=counts.numel()
            ).int()
            torch.testing.assert_close(routed.cpu(), expected)
            torch.testing.assert_close(counts.cpu(), expected_counts)

    def test_static_counts_without_padding_mask(self):
        _, info = self._router().routing_inputs()
        dispatch = self.metadata.logical_to_rank_dispatch_physical_map[0].npu()
        info.partial_logical_to_rank_dispatch_physical_map = dispatch
        ids = torch.tensor([[0, 1], [2, 3]], dtype=torch.int32).npu()
        counts = torch.zeros(4, dtype=torch.int32, device="npu")
        with patch.object(
            npu_topk, "get_global_expert_distribution_recorder"
        ) as get_recorder:
            get_recorder.return_value.get_current_pass_count_buffer.return_value = (
                counts
            )
            routed = npu_topk._map_and_record_routes(ids, info, 0, None)
        torch.testing.assert_close(routed.cpu(), dispatch.cpu()[ids.cpu()].int())
        torch.testing.assert_close(counts.cpu(), torch.ones(4, dtype=torch.int32))

    def test_npu_routes_keep_valid_ids_and_zero_only_padded_contributions(self):
        """NPU padding must stay inert without inventing invalid or duplicate routes."""
        router = self._router(num_fused_shared_experts=1)
        router.topk_config.scoring_func = "sqrtsoftplus"
        # The NPU gates return routed experts only; the shared slot (id 4) is
        # appended afterwards, so it must never reach the EPLB remap table.
        logical = torch.tensor([[0], [1], [2], [3]], dtype=torch.int32)
        weights = torch.tensor([[0.75]]).repeat(4, 1)

        class Capture:
            def capture(self, *, layer_id, topk_indices):
                self.ids = topk_indices.clone()

        capture = Capture()
        get_resources().experts_capturer = capture
        self.addCleanup(setattr, get_resources(), "experts_capturer", None)
        _, info = router.routing_inputs()
        with patch(
            "sglang.srt.hardware_backend.npu.moe.topk.moe_gating_top_k",
            return_value=(weights, logical, None),
        ) as gating_op:
            output = fused_topk_npu(
                hidden_states=self.hidden,
                router_logits=self.logits,
                topk_config=router.topk_config,
                num_token_non_padded=torch.tensor(2),
                expert_location_dispatch_info=info,
                layer_id=0,
            )
        # Only the routed columns are requested from the gate.
        self.assertEqual(gating_op.call_args.kwargs["k"], 1)
        self.assertEqual(output.topk_ids.tolist(), [[2, 4], [0, 4], [3, 4], [1, 4]])
        # Valid rows keep the routed weight; the appended shared slot defaults
        # to a unit weight when no routed scaling factor is set.
        torch.testing.assert_close(
            output.topk_weights[:2], torch.tensor([[0.75, 1.0]]).repeat(2, 1)
        )
        torch.testing.assert_close(output.topk_weights[2:], torch.zeros((2, 2)))
        self.assertEqual(capture.ids.tolist(), [[0], [1], [2], [3]])


if __name__ == "__main__":
    unittest.main()
