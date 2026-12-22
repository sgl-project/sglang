"""Unit tests for multi-lane symmetric workspaces and SymmEP config helpers."""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.kernels.ops.moe.symm_ep import symm_ep_push_slot_bytes
from sglang.srt.distributed.device_communicators import symm_workspace
from sglang.srt.layers.moe.utils import MoeA2ABackend
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, stage="base-a", runner_config="cpu")


class _FakeGroup:
    def __init__(self, name: str, rank: int = 0, world_size: int = 4) -> None:
        self.group_name = name
        self._rank = rank
        self._world_size = world_size


class _FakeWorkspace:
    """Minimal workspace stub recording lane, requests, and lifecycle calls."""

    def __init__(
        self, group: _FakeGroup, device: torch.device, lane: str = "default"
    ) -> None:
        self.group = group
        self.device = device
        self.lane = lane
        self.rank = group._rank
        self.world_size = group._world_size
        self.has_multicast = True
        self.multinode = False
        self._requests = []
        self.finalized = False
        self.closed = False
        self.epoch = torch.zeros((1,), dtype=torch.int64)

    def finalize(self) -> None:
        self.finalized = True

    def close(self) -> None:
        self.closed = True


class TestSymmWorkspaceLanes(CustomTestCase):
    def setUp(self) -> None:
        self._saved_workspaces = symm_workspace._WORKSPACES
        self._saved_supported = symm_workspace._SUPPORTED
        self._saved_multicast = symm_workspace._MULTICAST
        self._saved_v2 = symm_workspace._V2_PUSH_SLOT_BYTES
        symm_workspace._WORKSPACES = {}
        symm_workspace._SUPPORTED = {}
        symm_workspace._MULTICAST = {}
        symm_workspace._V2_PUSH_SLOT_BYTES = {}

    def tearDown(self) -> None:
        symm_workspace._WORKSPACES = self._saved_workspaces
        symm_workspace._SUPPORTED = self._saved_supported
        symm_workspace._MULTICAST = self._saved_multicast
        symm_workspace._V2_PUSH_SLOT_BYTES = self._saved_v2

    def test_default_lane_shares_workspace_and_named_lanes_are_isolated(self):
        group = _FakeGroup("tp_group")
        device = torch.device("cpu")
        with (
            patch.object(
                symm_workspace, "is_symm_workspace_supported", return_value=True
            ),
            patch.object(symm_workspace, "_Workspace", _FakeWorkspace),
        ):
            req_ar = symm_workspace.WorkspaceRequest(
                owner="custom_all_reduce_v2", push_slot_bytes=4096, semaphores=64
            )
            req_norm = symm_workspace.WorkspaceRequest(
                owner="ar_norm", push_slot_bytes=2048, semaphores=32
            )
            req_ep_a = symm_workspace.WorkspaceRequest(
                owner="symm_ep_a", push_slot_bytes=65536, semaphores=128
            )
            req_ep_b = symm_workspace.WorkspaceRequest(
                owner="symm_ep_b", push_slot_bytes=65536, semaphores=128
            )
            req_draft = symm_workspace.WorkspaceRequest(
                owner="symm_ep_draft", push_slot_bytes=16384, semaphores=64
            )

            # Backward-compatible calls without lane share the "default" lane workspace.
            lease_ar = symm_workspace.request_symm_workspace(group, device, req_ar)
            lease_norm = symm_workspace.request_symm_workspace(
                group, device, req_norm, lane="default"
            )
            lease_a = symm_workspace.request_symm_workspace(
                group, device, req_ep_a, lane="symm_ep_a"
            )
            lease_b = symm_workspace.request_symm_workspace(
                group, device, req_ep_b, lane="symm_ep_b"
            )
            lease_draft = symm_workspace.request_symm_workspace(
                group, device, req_draft, lane="symm_ep_draft"
            )

        self.assertIsNotNone(lease_ar)
        self.assertIsNotNone(lease_norm)
        self.assertIsNotNone(lease_a)
        self.assertIsNotNone(lease_b)
        self.assertIsNotNone(lease_draft)

        # Default lane shares one workspace and one epoch counter.
        self.assertEqual(lease_ar.lane, "default")
        self.assertEqual(lease_norm.lane, "default")
        self.assertIs(lease_ar._workspace, lease_norm._workspace)
        self.assertEqual(len(lease_ar._workspace._requests), 2)

        # Named lanes get completely independent workspaces and epoch counters.
        self.assertEqual(lease_a.lane, "symm_ep_a")
        self.assertEqual(lease_b.lane, "symm_ep_b")
        self.assertEqual(lease_draft.lane, "symm_ep_draft")
        ws_ids = {
            id(lease_ar._workspace),
            id(lease_a._workspace),
            id(lease_b._workspace),
            id(lease_draft._workspace),
        }
        self.assertEqual(len(ws_ids), 4)
        self.assertIsNot(lease_ar._workspace.epoch, lease_a._workspace.epoch)
        self.assertIsNot(lease_a._workspace.epoch, lease_b._workspace.epoch)

        # Default lane request list is not inflated by SymmEP lanes.
        self.assertEqual(
            [r.owner for r in lease_ar._workspace._requests],
            ["custom_all_reduce_v2", "ar_norm"],
        )
        self.assertEqual(
            [r.owner for r in lease_a._workspace._requests],
            ["symm_ep_a"],
        )

    def test_empty_lane_rejected(self):
        group = _FakeGroup("tp_group")
        req = symm_workspace.WorkspaceRequest(owner="bad", push_slot_bytes=1024)
        with self.assertRaises(ValueError):
            symm_workspace.request_symm_workspace(
                group, torch.device("cpu"), req, lane=""
            )

    def test_request_group_workspace_forwards_lane(self):
        group = _FakeGroup("ep_group")
        coord = SimpleNamespace(cpu_group=group, device=torch.device("cpu"))
        req = symm_workspace.WorkspaceRequest(owner="symm_ep", push_slot_bytes=8192)
        with (
            patch.object(
                symm_workspace, "is_symm_workspace_supported", return_value=True
            ),
            patch.object(symm_workspace, "_Workspace", _FakeWorkspace),
        ):
            lease = symm_workspace.request_group_workspace(coord, req, lane="symm_ep")
        self.assertIsNotNone(lease)
        self.assertEqual(lease.lane, "symm_ep")
        self.assertIn(("ep_group", "symm_ep"), symm_workspace._WORKSPACES)

    def test_close_group_closes_all_lanes_of_target_group_only(self):
        g1 = _FakeGroup("group_1")
        g2 = _FakeGroup("group_2")
        device = torch.device("cpu")
        req = symm_workspace.WorkspaceRequest(owner="op", push_slot_bytes=1024)
        with (
            patch.object(
                symm_workspace, "is_symm_workspace_supported", return_value=True
            ),
            patch.object(symm_workspace, "_Workspace", _FakeWorkspace),
        ):
            l1_def = symm_workspace.request_symm_workspace(g1, device, req)
            l1_ep = symm_workspace.request_symm_workspace(
                g1, device, req, lane="symm_ep"
            )
            l2_ep = symm_workspace.request_symm_workspace(
                g2, device, req, lane="symm_ep"
            )
            l1_ep._workspace.multinode = True

            self.assertTrue(symm_workspace.is_multinode_symm_group(g1))
            self.assertFalse(symm_workspace.is_multinode_symm_group(g2))

            symm_workspace.close_group_symm_workspaces(g1)

        self.assertTrue(l1_def._workspace.closed)
        self.assertTrue(l1_ep._workspace.closed)
        self.assertFalse(l2_ep._workspace.closed)
        self.assertNotIn(("group_1", "default"), symm_workspace._WORKSPACES)
        self.assertNotIn(("group_1", "symm_ep"), symm_workspace._WORKSPACES)
        self.assertIn(("group_2", "symm_ep"), symm_workspace._WORKSPACES)

    def test_symm_ep_backend_enum_and_slot_sizing(self):
        backend = MoeA2ABackend("symm_ep")
        self.assertEqual(backend, MoeA2ABackend.SYMM_EP)
        self.assertTrue(backend.is_symm_ep())
        self.assertTrue(backend.is_ep_a2a())
        self.assertFalse(backend.is_none())

        s_fp8 = symm_ep_push_slot_bytes(
            64, 7168, 8, world_size=4, allow_bf16_dispatch=False
        )
        s_bf16 = symm_ep_push_slot_bytes(
            64, 7168, 8, world_size=4, allow_bf16_dispatch=True
        )
        s_routes = symm_ep_push_slot_bytes(
            64,
            7168,
            8,
            world_size=4,
            allow_bf16_dispatch=True,
            allow_routes_combine=True,
        )
        self.assertEqual(s_fp8 % 128, 0)
        self.assertEqual(s_bf16 % 128, 0)
        self.assertEqual(s_routes % 128, 0)
        self.assertLessEqual(s_fp8, s_bf16)
        self.assertLessEqual(s_bf16, s_routes)


if __name__ == "__main__":
    unittest.main()
