"""
Test file to verify the correctness of parallel group calculations.
Also tests variable-size collectives with two CPU/Gloo ranks.

This test validates that the parallel group initialization creates the correct
groups for different parallelism configurations including:
- Tensor parallelism (TP)
- Pipeline parallelism (PP)
- Attention context parallelism (attn_cp)
- Attention data parallelism (attn_dp)
- MoE expert parallelism (EP)
- MoE data parallelism (moe_dp)

These tests call the ACTUAL initialize_model_parallel() function with mocked
distributed backend to verify the group construction logic.

## How These Tests Work

initialize_model_parallel() creates ALL groups for ALL ranks in a single call.
For example, when creating TP groups with tp_size=2 and world_size=8:

    group_ranks = [[0,1], [2,3], [4,5], [6,7]]  # ALL groups created
    _TP = init_model_parallel_group(group_ranks, local_rank, ...)

ALL ranks call this function and get the same complete group structure. Each rank
then figures out which specific group(s) it belongs to.

Our tests:
1. Mock the distributed backend (no real GPUs needed)
2. Mock GroupCoordinator construction to capture the effective group configuration
3. Call the real initialize_model_parallel()
4. Verify the resulting group structure and policies

We only need to simulate rank 0 because we're testing the group creation logic,
not the per-rank group membership logic.
"""

from __future__ import annotations

import pickle
import sys
from datetime import timedelta
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, publish_build_topology

register_cpu_ci(est_time=50, suite="base-a-test-cpu")

# Import the actual parallel_state module
parallel_state = pytest.importorskip("sglang.srt.distributed.parallel_state")


@pytest.mark.parametrize("rank", range(4))
@pytest.mark.parametrize("inplace_allreduce", [False, True])
@pytest.mark.parametrize("alias_output", [False, True])
def test_deterministic_reduce_scatter_preserves_input_and_selects_rank_shard(
    monkeypatch, rank, inplace_allreduce, alias_output
):
    monkeypatch.setenv("SGLANG_ENABLE_DETERMINISTIC_INFERENCE", "1")
    coordinator = parallel_state.GroupCoordinator.__new__(
        parallel_state.GroupCoordinator
    )
    coordinator.rank_in_group = rank
    coordinator.world_size = 4
    # Flattened input is a valid reduce-scatter layout too.
    input_ = torch.arange(24, dtype=torch.float32)
    original = input_.clone()
    output = input_.view(4, 2, 3)[rank] if alias_output else torch.empty((2, 3))
    reduced = original + 100

    def all_reduce(tensor):
        assert tensor.data_ptr() != input_.data_ptr()
        torch.testing.assert_close(tensor, original)
        if inplace_allreduce:
            tensor.copy_(reduced)
            return tensor
        return reduced

    coordinator.all_reduce = Mock(side_effect=all_reduce)
    coordinator._reduce_scatter_tensor = Mock(side_effect=AssertionError)
    coordinator.reduce_scatter_tensor(output, input_)
    torch.testing.assert_close(output, reduced.view(4, 2, 3)[rank])
    if alias_output:
        original.view(4, 2, 3)[rank].copy_(output)
    torch.testing.assert_close(input_, original)
    coordinator.all_reduce.assert_called_once()


@pytest.mark.parametrize("rank", range(4))
@pytest.mark.parametrize("sizes", [None, [1, 3, 2, 0]])
def test_deterministic_reduce_scatterv_selects_rank_shard(monkeypatch, rank, sizes):
    monkeypatch.setenv("SGLANG_ENABLE_DETERMINISTIC_INFERENCE", "1")
    coordinator = parallel_state.GroupCoordinator.__new__(
        parallel_state.GroupCoordinator
    )
    coordinator.rank_in_group = rank
    coordinator.world_size = 4
    rows = 8 if sizes is None else sum(sizes)
    input_ = torch.arange(rows * 3, dtype=torch.float32).view(rows, 3)
    original = input_.clone()
    reduced = original + 100

    def all_reduce(tensor):
        assert tensor.data_ptr() != input_.data_ptr()
        torch.testing.assert_close(tensor, original)
        return reduced

    coordinator.all_reduce = Mock(side_effect=all_reduce)
    # pynccl must not be touched on the deterministic path.
    coordinator.pynccl_comm = None
    output = coordinator.reduce_scatterv(input_, sizes=sizes)

    offset = (rows // 4) * rank if sizes is None else sum(sizes[:rank])
    chunk = rows // 4 if sizes is None else sizes[rank]
    torch.testing.assert_close(output, reduced.narrow(0, offset, chunk))
    torch.testing.assert_close(input_, original)
    coordinator.all_reduce.assert_called_once()


@pytest.mark.parametrize(
    "tp,cp,dp,pp,shared", [(8, 8, 1, 1, 8), (16, 8, 2, 2, 8), (8, 4, 1, 2, 4)]
)
def test_shared_tp_spans_pcp_without_crossing_dp_or_pp(tp, cp, dp, pp, shared):
    from contextlib import ExitStack

    created = {}

    def coordinator(*, group_ranks, group_name, **kwargs):
        created[group_name] = group_ranks
        group = Mock()
        group.world_size = len(group_ranks[0])
        group.rank_in_group = 0
        return group

    with ExitStack() as stack:
        for name in (
            "_WORLD",
            "_TP",
            "_ATTN_CP",
            "_ATTN_TP",
            "_PP",
            "_MOE_EP",
            "_MOE_TP",
            "_MOE_DP",
            "_SHARED_EXPERTS_TP",
            "_DCP",
        ):
            stack.enter_context(patch.object(parallel_state, name, None))
        stack.enter_context(
            patch("torch.distributed.is_initialized", return_value=True)
        )
        stack.enter_context(
            patch("torch.distributed.get_world_size", return_value=tp * pp)
        )
        stack.enter_context(patch("torch.distributed.get_rank", return_value=0))
        stack.enter_context(patch("torch.distributed.get_backend", return_value="nccl"))
        stack.enter_context(
            patch.object(parallel_state, "GroupCoordinator", side_effect=coordinator)
        )
        stack.enter_context(
            patch.object(
                parallel_state, "get_world_group", return_value=Mock(local_rank=0)
            )
        )
        publish_build_topology(
            tp_size=tp,
            pp_size=pp,
            attn_cp_size=cp,
            attn_dp_size=dp,
            shared_experts_tp_size=shared,
            enable_prefill_cp=True,
            cp_strategy="interleave",
        )
        try:
            parallel_state.initialize_model_parallel()
            groups = created["shared_experts_tp"]
            assert groups == [
                list(range(start, start + shared))
                for start in range(0, tp * pp, shared)
            ]
            for ranks in groups:
                assert len({r // tp for r in ranks}) == 1
                assert len({(r % tp) // (tp // dp) for r in ranks}) == 1
        finally:
            parallel_state.destroy_model_parallel()


@pytest.mark.parametrize(
    "tp,dp,pp,vp,alias",
    [(8, 2, 1, 8, "tp"), (8, 2, 1, 4, "attn_tp"), (16, 4, 2, 8, None)],
)
def test_lm_head_vp_groups_alias_or_stay_inside_a_pp_stage(tp, dp, pp, vp, alias):
    from contextlib import ExitStack

    created = {}

    def coordinator(*, group_ranks, group_name, **kwargs):
        created[group_name] = group_ranks
        group = Mock()
        group.world_size = len(group_ranks[0])
        group.rank_in_group = 0
        return group

    with ExitStack() as stack:
        for name in (
            "_WORLD",
            "_TP",
            "_ATTN_CP",
            "_ATTN_TP",
            "_PP",
            "_MOE_EP",
            "_MOE_TP",
            "_MOE_DP",
            "_SHARED_EXPERTS_TP",
            "_DCP",
            "_LM_HEAD_VP",
        ):
            stack.enter_context(patch.object(parallel_state, name, None))
        stack.enter_context(
            patch("torch.distributed.is_initialized", return_value=True)
        )
        stack.enter_context(
            patch("torch.distributed.get_world_size", return_value=tp * pp)
        )
        stack.enter_context(patch("torch.distributed.get_rank", return_value=0))
        stack.enter_context(patch("torch.distributed.get_backend", return_value="nccl"))
        stack.enter_context(
            patch.object(parallel_state, "GroupCoordinator", side_effect=coordinator)
        )
        stack.enter_context(
            patch.object(
                parallel_state, "get_world_group", return_value=Mock(local_rank=0)
            )
        )
        publish_build_topology(
            tp_size=tp,
            pp_size=pp,
            attn_dp_size=dp,
            lm_head_vp_size=vp,
        )
        try:
            parallel_state.initialize_model_parallel()
            if alias == "tp":
                assert parallel_state._LM_HEAD_VP is parallel_state._TP
            elif alias == "attn_tp":
                assert parallel_state._LM_HEAD_VP is parallel_state._ATTN_TP
            else:
                groups = created["lm_head_vp"]
                assert groups == [
                    list(range(start, start + vp)) for start in range(0, tp * pp, vp)
                ]
                assert all(len({r // tp for r in ranks}) == 1 for ranks in groups)
        finally:
            parallel_state.destroy_model_parallel()


@pytest.mark.parametrize("custom_allreduce_enabled", [False, True])
def test_parallel_group_construction_tp8_attn_cp2(custom_allreduce_enabled):
    """
    Test parallel group construction for 8 GPU configuration with:
    - tensor_model_parallel_size = 8
    - attention_context_model_parallel_size = 2

    Expected groups based on docstring example:
        1 tensor model-parallel group:
            [g0, g1, g2, g3, g4, g5, g6, g7]
        4 attention context-parallel groups:
            [g0, g4], [g1, g5], [g2, g6], [g3, g7]

    This test calls the ACTUAL initialize_model_parallel() and verifies the groups.

    Note: We simulate only rank 0 here, but initialize_model_parallel() creates
    ALL groups for ALL ranks in a single call. We capture GroupCoordinator
    construction and verify the complete group structure and effective policy.
    """
    world_size = 8

    # Mock the distributed backend
    # Note: get_rank() returns 0 because we're testing from a single process,
    # but initialize_model_parallel() still creates all groups for all ranks
    with (
        patch.object(parallel_state, "_WORLD", None),
        patch.object(parallel_state, "_TP", None),
        patch.object(parallel_state, "_ATTN_CP", None),
        patch.object(parallel_state, "_ATTN_TP", None),
        patch.object(parallel_state, "_PP", None),
        patch.object(
            parallel_state,
            "_ENABLE_CUSTOM_ALL_REDUCE",
            custom_allreduce_enabled,
        ),
        patch("torch.distributed.is_initialized", return_value=True),
        patch("torch.distributed.get_world_size", return_value=world_size),
        patch("torch.distributed.get_rank", return_value=0),
        patch("torch.distributed.get_backend", return_value="nccl"),
    ):
        # Capture the effective configuration after init_model_parallel_group
        # has resolved inherited policies.
        created_groups = {}

        def mock_group_coordinator(
            *, group_ranks, group_name, use_custom_allreduce, **kwargs
        ):
            created_groups[group_name] = group_ranks

            mock_group = Mock()
            mock_group.device_group = Mock()
            mock_group.use_custom_allreduce = use_custom_allreduce
            return mock_group

        with (
            patch.object(
                parallel_state,
                "GroupCoordinator",
                side_effect=mock_group_coordinator,
            ),
            patch.object(parallel_state, "get_world_group") as mock_world_group,
        ):
            # Mock world group
            mock_world = Mock()
            mock_world.device_group = Mock()
            mock_world.local_rank = 0
            mock_world_group.return_value = mock_world

            # Call the actual function
            publish_build_topology(tp_size=8, pp_size=1, attn_cp_size=2)
            parallel_state.initialize_model_parallel()

            # Verify TP groups
            tp_groups = created_groups.get("tp", [])
            assert len(tp_groups) == 1, f"Expected 1 TP group, got {len(tp_groups)}"
            assert tp_groups[0] == [
                0,
                1,
                2,
                3,
                4,
                5,
                6,
                7,
            ], f"Wrong TP group: {tp_groups[0]}"

            # Verify ATTN_CP groups
            attn_cp_groups = created_groups.get("attn_cp", [])
            assert len(attn_cp_groups) == 4, (
                f"Expected 4 ATTN_CP groups, got {len(attn_cp_groups)}"
            )
            expected_attn_cp = [
                [0, 4],
                [1, 5],
                [2, 6],
                [3, 7],
            ]
            assert attn_cp_groups == expected_attn_cp, (
                f"Wrong ATTN_CP groups: {attn_cp_groups}"
            )

            # Derived attention-TP groups inherit the effective global policy;
            # the communicator performs the final per-group capability check.
            assert (
                parallel_state.get_attn_tp_group().use_custom_allreduce
                is custom_allreduce_enabled
            )

            print("TP=8, Attn CP=2 group construction verified")

            # Cleanup
            parallel_state.destroy_model_parallel()


def test_parallel_group_construction_tp8_moe_ep4_cp2():
    """
    Test parallel group construction for 8 GPU configuration with:
    - tensor_model_parallel_size = 8
    - expert_model_parallel_size = 4
    - moe_data_model_parallel_size = 2

    Expected groups:
        1 tensor model-parallel group:
            [g0, g1, g2, g3, g4, g5, g6, g7]
        2 MoE expert-parallel groups:
            [g0, g1, g2, g3], [g4, g5, g6, g7]
        4 MoE data-parallel groups:
            [g0, g4], [g1, g5], [g2, g6], [g3, g7]
    """
    world_size = 8

    # Mock the distributed backend
    with (
        patch.object(parallel_state, "_WORLD", None),
        patch.object(parallel_state, "_TP", None),
        patch.object(parallel_state, "_MOE_EP", None),
        patch.object(parallel_state, "_MOE_DP", None),
        patch.object(parallel_state, "_MOE_TP", None),
        patch.object(parallel_state, "_PP", None),
        patch("torch.distributed.is_initialized", return_value=True),
        patch("torch.distributed.get_world_size", return_value=world_size),
        patch("torch.distributed.get_rank", return_value=0),
        patch("torch.distributed.get_backend", return_value="nccl"),
    ):
        # Mock init_model_parallel_group to capture the groups being created
        created_groups = {}

        def mock_init_model_parallel_group(group_ranks, local_rank, backend, **kwargs):
            group_name = kwargs.get("group_name", "unknown")
            created_groups[group_name] = group_ranks

            # Create a mock group object
            mock_group = Mock()
            mock_group.device_group = Mock()
            return mock_group

        with (
            patch.object(
                parallel_state,
                "init_model_parallel_group",
                side_effect=mock_init_model_parallel_group,
            ),
            patch.object(parallel_state, "get_world_group") as mock_world_group,
        ):
            # Mock world group
            mock_world = Mock()
            mock_world.device_group = Mock()
            mock_world.local_rank = 0
            mock_world_group.return_value = mock_world

            # Call the actual function
            publish_build_topology(tp_size=8, ep_size=4, pp_size=1, moe_dp_size=2)
            parallel_state.initialize_model_parallel()

            # Verify TP groups
            tp_groups = created_groups.get("tp", [])
            assert len(tp_groups) == 1, f"Expected 1 TP group, got {len(tp_groups)}"
            assert tp_groups[0] == [
                0,
                1,
                2,
                3,
                4,
                5,
                6,
                7,
            ], f"Wrong TP group: {tp_groups[0]}"

            # Verify MOE_EP groups
            moe_ep_groups = created_groups.get("moe_ep", [])
            assert len(moe_ep_groups) == 2, (
                f"Expected 2 MOE_EP groups, got {len(moe_ep_groups)}"
            )
            expected_moe_ep = [
                [0, 1, 2, 3],
                [4, 5, 6, 7],
            ]
            assert moe_ep_groups == expected_moe_ep, (
                f"Wrong MOE_EP groups: {moe_ep_groups}"
            )

            # Verify MOE_DP groups
            moe_dp_groups = created_groups.get("moe_dp", [])
            assert len(moe_dp_groups) == 4, (
                f"Expected 4 MOE_DP groups, got {len(moe_dp_groups)}"
            )
            expected_moe_dp = [
                [0, 4],
                [1, 5],
                [2, 6],
                [3, 7],
            ]
            assert moe_dp_groups == expected_moe_dp, (
                f"Wrong MOE_DP groups: {moe_dp_groups}"
            )

            print("TP=8, MoE EP=4, MoE CP=2 group construction verified")

            # Cleanup
            parallel_state.destroy_model_parallel()


def _init_tp8_dcp(
    is_hip,
    dcp_size=8,
    tp_quick_allreduce=None,
    other_rank_qr_runs=False,
    elastic_ep_backend=None,
):
    # tp_quick_allreduce: None (no QR communicator), "disabled" or "enabled".
    # other_rank_qr_runs: the flag another rank contributes to the world all-reduce.
    created = {}

    def mock_init_model_parallel_group(group_ranks, local_rank, backend, **kwargs):
        group = Mock()
        group.device_group = Mock()
        group.qr_comm = None
        if tp_quick_allreduce is not None and kwargs.get("use_quick_allreduce", True):
            group.qr_comm = Mock(disabled=tp_quick_allreduce == "disabled")
        created[kwargs.get("group_name", "unknown")] = group
        return group

    mock_world = Mock(world_size=8, local_rank=0)

    def fake_world_all_reduce(tensor, op=None, group=None, async_op=False):
        assert elastic_ep_backend is None, "no world vote under elastic EP"
        assert op == torch.distributed.ReduceOp.MAX
        assert group is mock_world.cpu_group
        tensor.fill_(max(int(tensor.item()), int(other_rank_qr_runs)))

    with (
        patch.multiple(
            parallel_state,
            _WORLD=None,
            _TP=None,
            _DCP=None,
            _ATTN_CP=None,
            _ATTN_TP=None,
            _PP=None,
            _MOE_EP=None,
            _MOE_TP=None,
            _MOE_DP=None,
            _SHARED_EXPERTS_TP=None,
        ),
        patch.object(parallel_state, "is_hip", return_value=is_hip),
        patch.object(parallel_state, "is_cuda", return_value=not is_hip),
        patch("torch.distributed.is_initialized", return_value=True),
        patch("torch.distributed.get_world_size", return_value=8),
        patch("torch.distributed.get_rank", return_value=0),
        patch("torch.distributed.get_backend", return_value="nccl"),
        patch("torch.distributed.all_reduce", side_effect=fake_world_all_reduce),
        patch.dict(
            sys.modules,
            {"sglang.srt.layers.sampler": Mock(SYNC_TOKEN_IDS_ACROSS_TP=False)},
        ),
        patch.object(
            parallel_state,
            "init_model_parallel_group",
            side_effect=mock_init_model_parallel_group,
        ),
        patch.object(parallel_state, "get_world_group", return_value=mock_world),
        patch.object(
            parallel_state,
            "get_exec",
            return_value=SimpleNamespace(
                moe=SimpleNamespace(elastic_ep_backend=elastic_ep_backend)
            ),
        ),
    ):
        publish_build_topology(tp_size=8, pp_size=1, dcp_size=dcp_size)
        parallel_state.initialize_model_parallel()
        tp, dcp = parallel_state._TP, parallel_state._DCP
        parallel_state.destroy_model_parallel()
        dcp_destroys = dcp.destroy.call_count if dcp is not None else 0
        return created, tp, dcp, dcp_destroys, tp.destroy.call_count


class TestDcpReusesTpGroup(CustomTestCase):
    def test_hip_full_width_dcp_reuses_tp_group(self):
        """On ROCm, full-width DCP reuses TP; teardown skips destroying TP again."""
        created, tp, dcp, _, tp_destroys = _init_tp8_dcp(is_hip=True)
        self.assertNotIn("dcp", created)
        self.assertIs(dcp, tp)
        *_, tp_destroys_without_dcp = _init_tp8_dcp(is_hip=True, dcp_size=1)
        self.assertEqual(tp_destroys, tp_destroys_without_dcp)

    def test_non_hip_full_width_dcp_keeps_separate_group(self):
        created, tp, dcp, dcp_destroys, _ = _init_tp8_dcp(is_hip=False)
        self.assertIn("dcp", created)
        self.assertIsNot(dcp, tp)
        self.assertEqual(dcp_destroys, 1)

    def test_hip_partial_width_dcp_keeps_separate_group(self):
        """On ROCm, DCP narrower than TP has different ranks, so it keeps its own group."""
        created, tp, dcp, dcp_destroys, _ = _init_tp8_dcp(is_hip=True, dcp_size=4)
        self.assertIs(created["dcp"], dcp)
        self.assertIsNot(dcp, tp)
        self.assertEqual(dcp_destroys, 1)

    def test_hip_full_width_dcp_keeps_separate_group_under_elastic_ep(self):
        """Elastic EP joiners skip the world vote, so DCP keeps its own group (no hang)."""
        created, tp, dcp, _, _ = _init_tp8_dcp(
            is_hip=True, elastic_ep_backend="mooncake"
        )
        self.assertIs(created["dcp"], dcp)
        self.assertIsNot(dcp, tp)

    def test_hip_full_width_dcp_keeps_separate_group_when_tp_quick_allreduce_runs(self):
        """An enabled TP QuickAllReduce keeps DCP on its own QR-free group."""
        created, tp, dcp, dcp_destroys, _ = _init_tp8_dcp(
            is_hip=True, tp_quick_allreduce="enabled"
        )
        self.assertIsNot(dcp, tp)
        self.assertIs(created["dcp"], dcp)
        self.assertIsNone(dcp.qr_comm)
        self.assertEqual(dcp_destroys, 1)

    def test_hip_full_width_dcp_follows_any_rank_whose_tp_quick_allreduce_runs(self):
        """If another rank's TP QR runs, a rank with a disabled QR builds DCP too."""
        created, tp, dcp, _, _ = _init_tp8_dcp(
            is_hip=True, tp_quick_allreduce="disabled", other_rank_qr_runs=True
        )
        self.assertIsNot(dcp, tp)
        self.assertIs(created["dcp"], dcp)

    def test_hip_full_width_dcp_reuses_tp_group_when_tp_quick_allreduce_is_disabled(
        self,
    ):
        """A disabled QR (the default) never dispatches, so DCP still reuses TP."""
        created, tp, dcp, _, _ = _init_tp8_dcp(
            is_hip=True, tp_quick_allreduce="disabled"
        )
        self.assertNotIn("dcp", created)
        self.assertIs(dcp, tp)

    def test_destroy_model_parallel_destroys_each_aliased_group_once(self):
        """Each coordinator is destroyed once, whichever slots alias it."""
        tp, pp = Mock(), Mock()
        with (
            patch.object(parallel_state, "_SHARED_EXPERTS_TP", tp),
            patch.object(parallel_state, "_TP", tp),
            patch.object(parallel_state, "_PP", pp),
            patch.object(parallel_state, "_DCP", tp),
            patch.object(parallel_state, "_MOE_EP", tp),
            patch.object(parallel_state, "_MOE_TP", tp),
            patch.object(parallel_state, "_MOE_DP", tp),
            patch.object(parallel_state, "_ATTN_CP", tp),
            patch.object(parallel_state, "_ATTN_TP", tp),
        ):
            parallel_state.destroy_model_parallel()
            self.assertIsNone(parallel_state._TP)
            self.assertIsNone(parallel_state._ATTN_TP)
        self.assertEqual(tp.destroy.call_count, 1)
        self.assertEqual(pp.destroy.call_count, 1)


def _read_group_descs(group_name):
    """Build a real ``GroupCoordinator`` over a single-rank gloo world and read the
    ``group_desc`` back off the live ProcessGroup objects it created.

    Returns ``(device_group.group_desc, cpu_group.group_desc)``.

    Unlike a mocked ``new_group``, this drives the *actual*
    ``torch.distributed.new_group`` in the normal (NCCL/Gloo) branch, so:

    * it fails if the installed PyTorch does not accept the ``group_desc`` kwarg
      -- the only real risk of this change; and
    * it asserts on the value read back from the constructed ProcessGroup, not on
      the string handed to a patched ``new_group`` (which would just mirror the
      implementation).

    gloo + ``world_size=1`` needs no GPU/NCCL and no extra process, so this stays
    in the CPU suite. The mooncake branch is structurally identical but needs a
    built ``mooncake`` backend that the CPU runner does not have, so it is not
    exercised separately here.
    """
    import torch.distributed as dist

    dist.init_process_group(
        backend="gloo", store=dist.HashStore(), rank=0, world_size=1
    )
    try:
        coord = parallel_state.GroupCoordinator(
            group_ranks=[[0]],
            local_rank=0,
            torch_distributed_backend="gloo",
            use_pynccl=False,
            use_mscclpp=False,
            use_custom_allreduce=False,
            use_torch_symm_mem_all_reduce=False,
            use_hpu_communicator=False,
            use_xpu_communicator=False,
            use_message_queue_broadcaster=False,
            group_name=group_name,
        )
        return coord.device_group.group_desc, coord.cpu_group.group_desc
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


@pytest.mark.parametrize("group_name", ["tp", "pp"])
def test_group_desc_propagated_via_real_new_group(group_name):
    """Regression guard: ``GroupCoordinator`` must tag the ProcessGroups it creates
    with ``group_desc=f"{group_name}:{device|cpu}"``.

    This is the metadata NCCL Inspector reads to distinguish TP/PP communicators;
    dropping it in the ``new_group`` calls reintroduces the PP-misclassified-as-TP
    bug. Read back from the real ProcessGroups so a real ``new_group`` actually
    accepts and stores the kwarg.
    """
    assert _read_group_descs(group_name) == (
        f"{group_name}:device",
        f"{group_name}:cpu",
    )


def _run_variable_collectives_gloo(rank, init_method):
    world_size = 2
    dist.init_process_group(
        backend="gloo",
        init_method=init_method,
        rank=rank,
        world_size=world_size,
        timeout=timedelta(seconds=60),
    )
    comm = None
    try:
        comm = parallel_state.init_model_parallel_group(
            group_ranks=[list(range(world_size))],
            local_rank=rank,
            backend="gloo",
            use_pynccl=False,
            use_custom_allreduce=False,
            use_mscclpp=False,
            use_torch_symm_mem_allreduce=False,
        )
        with (
            patch.object(parallel_state, "_is_cpu", True),
            parallel_state.envs.SGLANG_ENABLE_DETERMINISTIC_INFERENCE.override(False),
        ):
            for sizes in (None, [2, 2], [1, 3], [0, 2], [2, 0], [0, 0]):
                counts = sizes if sizes is not None else [2, 2]
                base = torch.arange(sum(counts) * 3, dtype=torch.float32).reshape(-1, 3)
                source = base + rank
                expected = 2 * base + 1
                reduced = comm.reduce_scatterv(source, sizes=sizes)
                gathered = torch.empty_like(base)
                outputs = comm.all_gatherv(reduced, sizes=sizes, output=gathered)
                assert len(outputs) == 1 and outputs[0] is gathered
                torch.testing.assert_close(
                    reduced, expected.split(counts)[rank], rtol=0, atol=0
                )
                torch.testing.assert_close(gathered, expected, rtol=0, atol=0)
                torch.testing.assert_close(source, base + rank, rtol=0, atol=0)
    finally:
        if comm is not None:
            comm.destroy()
        dist.destroy_process_group()


def test_variable_collectives_on_gloo(tmp_path):
    """Uneven and empty shards must work without a PyNccl communicator."""
    mp.spawn(
        _run_variable_collectives_gloo,
        args=((tmp_path / "rendezvous").as_uri(),),
        nprocs=2,
        join=True,
    )


def _run_pp_tensor_dict_gloo(rank, init_method):
    dist.init_process_group(
        backend="gloo",
        init_method=init_method,
        rank=rank,
        world_size=4,
        timeout=timedelta(seconds=30),
    )
    pp, tp = None, None
    try:

        def make_group(ranks):
            return parallel_state.init_model_parallel_group(
                group_ranks=ranks,
                local_rank=rank,
                backend="gloo",
                use_pynccl=False,
                use_custom_allreduce=False,
                use_mscclpp=False,
                use_torch_symm_mem_allreduce=False,
            )

        pp = make_group([[0, 2], [1, 3]])
        tp = make_group([[0, 1], [2, 3]])
        tp_rank = tp.rank_in_group
        local_keys = {"topk_indices", "dcp_topk_length", "empty"}

        def message(stage, rank_local):
            offset = 100 * stage + (10 * tp_rank if rank_local else 0)
            return {
                "hidden_states": torch.arange(8).view(2, 4) + stage,
                "topk_indices": torch.arange(8, dtype=torch.int32).view(2, 4) + offset,
                "dcp_topk_length": torch.arange(2, dtype=torch.int32) + offset,
                "empty": torch.empty((0, 4), dtype=torch.int32),
                "odd": torch.arange(3) + stage,
            }

        def check_message(received, stage, rank_local, gathered):
            expected = message(stage, rank_local)
            assert received.keys() == expected.keys()
            for key, tensor in expected.items():
                torch.testing.assert_close(received[key], tensor, rtol=0, atol=0)

            # Check the actual input to the TP collective: hidden_states still
            # travels as one slice, and only replicated divisible tensors gather.
            keys = (
                ["hidden_states"]
                if rank_local
                else ["hidden_states", "topk_indices", "dcp_topk_length"]
            )
            assert len(gathered.call_args_list) == len(keys)
            for key, call in zip(keys, gathered.call_args_list):
                torch.testing.assert_close(
                    call.args[0], expected[key].reshape(2, -1)[tp_rank]
                )

        with patch.object(parallel_state, "is_shm_available", return_value=False):
            for rank_local, split_host_recv in (
                (True, False),
                (False, False),
                (True, True),
            ):
                if pp.is_first_rank:
                    opts = {"no_all_gather_keys": local_keys} if rank_local else {}
                    pp.send_tensor_dict(
                        message(0, rank_local), all_gather_group=tp, **opts
                    )
                else:
                    with patch.object(tp, "all_gather", wraps=tp.all_gather) as gather:
                        host_part = (
                            pp.recv_tensor_dict_host_part(all_gather_group=tp)
                            if split_host_recv
                            else None
                        )
                        received = pp.recv_tensor_dict(
                            all_gather_group=tp, host_part=host_part
                        )
                        check_message(received, 0, rank_local, gather)

            # The directions intentionally use different policies for the same
            # keys. Each receiver must obey the metadata from its peer.
            stage = pp.rank_in_group
            for local_stage in (0, 1):
                rank_local = stage == local_stage
                with patch.object(tp, "all_gather", wraps=tp.all_gather) as gather:
                    received = pp.send_recv_tensor_dict(
                        message(stage, rank_local),
                        send_all_gather_group=tp,
                        recv_all_gather_group=tp,
                        no_all_gather_keys=local_keys if rank_local else None,
                    )
                    check_message(received, 1 - stage, not rank_local, gather)
    finally:
        if tp is not None:
            tp.destroy()
        if pp is not None:
            pp.destroy()
        dist.destroy_process_group()


class TestPPTensorDict(CustomTestCase):
    def test_rank_local_tensors_do_not_mix_tp_slots(self):
        """Mixing two DCP ranks' physical slot IDs corrupts the PP payload."""
        with TemporaryDirectory() as temp_dir:
            mp.spawn(
                _run_pp_tensor_dict_gloo,
                args=((Path(temp_dir) / "rendezvous").as_uri(),),
                nprocs=4,
                join=True,
            )

    def test_three_field_metadata_can_still_be_unpickled(self):
        class LegacyMetadata:
            def __reduce__(self):
                return parallel_state.TensorMetadata, (
                    "cpu",
                    torch.int32,
                    torch.Size([2]),
                )

        metadata = pickle.loads(pickle.dumps(LegacyMetadata()))
        self.assertTrue(metadata.allow_all_gather)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
