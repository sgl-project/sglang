"""Verify ownership and refresh of graph-resident dynamic replica maps."""

import unittest
from unittest.mock import patch

import torch

from sglang.test.ascend.test_ascend_utils import maybe_stub_npu
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=5, suite="extra-a-test-npu")

maybe_stub_npu()

from sglang.srt.eplb.expert_location import ExpertLocationMetadata
from sglang.srt.hardware_backend.npu.dsv4 import replica_maps


def _location(physical, shift):
    slots = (torch.arange(physical) + shift) % physical
    inverse = torch.empty_like(slots)
    inverse[slots] = torch.arange(physical) % 384
    inverse = inverse.repeat(2, 1)
    dense = torch.full((2, 384, 512), -1, dtype=torch.int64)
    dense[:, :, 0] = slots[:384]
    dense[:, : physical - 384, 1] = slots[384:]
    dense[1, 0, 1] = -1
    return ExpertLocationMetadata(
        physical_to_logical_map=inverse,
        physical_to_logical_map_cpu=inverse.clone(),
        logical_to_all_physical_map=dense,
        logical_to_all_physical_map_cpu=dense.clone(),
        logical_to_all_physical_map_num_valid=(dense != -1).sum(-1),
        ep_size=physical // 64,
        logical_to_rank_dispatch_physical_map=None,
    )


class TestReplicaMaps(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.location = _location(512, 0)
        self.enterContext(
            patch.object(
                replica_maps,
                "get_global_expert_location_metadata",
                return_value=self.location,
            )
        )
        self.capturing = self.enterContext(
            patch.object(
                torch.cpu,
                "is_current_stream_capturing",
                create=True,
                return_value=False,
            )
        )

    def _get(self, layer_id):
        return replica_maps.compact_replica_map(
            self.location.logical_to_all_physical_map[layer_id],
            self.location.logical_to_all_physical_map_num_valid[layer_id],
            layer_id,
            self.location.num_physical_experts,
        )

    def _check(self, layer_id, saved):
        values, starts = saved
        self.assertEqual(
            [value.data_ptr() for value in saved],
            [value.data_ptr() for value in self._get(layer_id)],
        )
        dense = self.location.logical_to_all_physical_map[layer_id]
        counts = self.location.logical_to_all_physical_map_num_valid[layer_id]
        expected = dense[dense != -1].int()
        torch.testing.assert_close(values[: expected.numel()], expected)
        self.assertFalse(values[expected.numel() :].any())
        torch.testing.assert_close(starts, (counts.cumsum(0) - counts).int())

    def test_partial_placement_and_elastic_resize(self):
        with torch.inference_mode():
            saved = [self._get(layer_id) for layer_id in range(2)]
        original = saved[1][0].clone()
        mega, replicas = self.location.mega_gate_maps("dynamic")
        self.location.update(_location(512, 27), [0])
        torch.testing.assert_close(saved[1][0], original)
        self.assertEqual(saved[0][0][0].item(), 27)
        for physical in (384, 512):
            self.location.adopt_scaled_in_place(_location(physical, 93))
            for layer_id, pair in enumerate(saved):
                self._check(layer_id, pair)
            torch.testing.assert_close(
                mega, self.location.logical_to_all_physical_map.int()
            )
            torch.testing.assert_close(
                replicas, self.location.logical_to_all_physical_map_num_valid.int()
            )

    def test_first_capture_never_packs_from_host(self):
        self.capturing.return_value = True
        self.assertIsNone(self._get(0))
        self.assertIsNone(self.location.dispatch_cache)
        self.capturing.return_value = False
        saved = self._get(0)
        self.capturing.return_value = True
        self._check(1, self._get(1))
        self._check(0, saved)

    def test_both_views_must_belong_to_the_selected_layer(self):
        dense = self.location.logical_to_all_physical_map[0]
        counts = self.location.logical_to_all_physical_map_num_valid[0]
        for mapping, replicas, layer, physical in (
            (dense.clone(), counts, 0, 512),
            (dense, counts.clone(), 0, 512),
            (dense, counts, 1, 512),
            (dense, counts, 2, 512),
            (dense, counts, 0, 384),
            (dense[:, :-1], counts, 0, 512),
        ):
            self.assertIsNone(
                replica_maps.compact_replica_map(mapping, replicas, layer, physical)
            )
        self.assertIsNone(self.location.dispatch_cache)

    def test_uneven_fanout_preserves_replica_order(self):
        location = self.location
        dense = location.logical_to_all_physical_map_cpu[0]
        dense[:, 1:] = -1
        dense[35, 1:129] = torch.arange(511, 383, -1)
        location.physical_to_logical_map_cpu[0, 384:] = 35
        packed = replica_maps._pack_layers(location, slice(None))[0]
        self.assertEqual(packed[36].item(), 164)
        self.assertEqual(packed[384:][35:38].tolist(), [35, 511, 510])
        self.assertEqual(packed[-1].item(), 383)

    def test_invalid_prefix_cannot_leave_a_stale_graph(self):
        broken = _location(512, 0)
        broken.logical_to_all_physical_map_cpu[0, 0, 0] = -1
        self.assertIsNone(replica_maps._pack_layers(broken, slice(None)))
        self._get(0)
        with self.assertRaisesRegex(ValueError, "Invalid dynamic replica table"):
            self.location.update(broken, [0])


if __name__ == "__main__":
    unittest.main()
