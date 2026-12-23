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

import sys
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, publish_build_topology

register_cpu_ci(est_time=35, suite="base-a-test-cpu")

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


def test_explicit_l4_tor_resolution_and_cli_validation(monkeypatch):
    """ToR/SU IDs come exclusively from explicit CLI flags or SLURM_TOPOLOGY_ADDR."""
    from sglang.srt.distributed.topo_align import (
        parse_node_tor_ids,
        resolve_local_tor_id,
    )

    monkeypatch.delenv("SLURM_TOPOLOGY_ADDR", raising=False)
    # Unspecified -> None (ToR/SU is intentionally never auto-guessed from NIC GIDs).
    assert resolve_local_tor_id() is None

    # Per-node --tor-id takes precedence.
    assert resolve_local_tor_id(tor_id="tor-a") == "tor-a"

    # Cluster-wide --node-tor-ids selects by node_rank.
    assert (
        resolve_local_tor_id(
            node_tor_ids="tor-a,tor-b,tor-b,tor-a", node_rank=1, nnodes=4
        )
        == "tor-b"
    )
    assert (
        resolve_local_tor_id(
            node_tor_ids="tor-a,tor-b,tor-b,tor-a", node_rank=3, nnodes=4
        )
        == "tor-a"
    )

    # Matching --tor-id and --node-tor-ids is allowed; conflicting values raise.
    assert (
        resolve_local_tor_id(
            tor_id="tor-b",
            node_tor_ids="tor-a,tor-b",
            node_rank=1,
            nnodes=2,
        )
        == "tor-b"
    )
    with pytest.raises(ValueError, match="Conflicting ToR/SU topology arguments"):
        resolve_local_tor_id(
            tor_id="tor-a",
            node_tor_ids="tor-a,tor-b",
            node_rank=1,
            nnodes=2,
        )

    # Wrong length --node-tor-ids raises.
    with pytest.raises(ValueError, match="must specify exactly nnodes=4"):
        parse_node_tor_ids("tor-a,tor-b", nnodes=4)

    # Scheduler-provided SLURM_TOPOLOGY_ADDR extracts leaf switch prefix.
    monkeypatch.setenv("SLURM_TOPOLOGY_ADDR", "spine0.leaf3.node12")
    assert resolve_local_tor_id() == "slurm:spine0.leaf3"

    # CLI flags parse cleanly via ServerArgs.
    import argparse

    from sglang.srt.server_args import ServerArgs

    parser = argparse.ArgumentParser()
    ServerArgs.add_cli_args(parser)
    parsed = parser.parse_args(
        [
            "--model-path",
            "dummy-model",
            "--nnodes",
            "4",
            "--node-rank",
            "1",
            "--enable-topo-align",
            "--node-tor-ids",
            "tor-a,tor-b,tor-b,tor-a",
            "--nvlink-domain-id",
            "nvl-0",
        ]
    )
    assert parsed.enable_topo_align is True
    assert parsed.node_tor_ids == "tor-a,tor-b,tor-b,tor-a"
    assert parsed.nvlink_domain_id == "nvl-0"


def test_tor_aware_initialize_model_parallel_colocates_tp16_and_ep16():
    """On a [ToR-A, ToR-B, ToR-B, ToR-A] 4-node split, TP16/EP16 must stay single-ToR."""
    from contextlib import ExitStack

    from sglang.srt.distributed.topo_align import (
        build_tor_topology,
        get_tor_topology,
    )

    node_tors = ["tor-a", "tor-b", "tor-b", "tor-a"]
    topo = build_tor_topology(node_tor_ids=node_tors, gpus_per_node=8)
    assert topo.num_tors == 2
    assert topo.nodes_per_tor == (2, 2)
    assert topo.is_uniform_tors
    assert topo.logical_to_physical_node == (0, 3, 1, 2)
    # Physical rank 0 must stay pinned at logical rank 0, and permutation is a bijection.
    assert topo.logical_to_physical_rank[0] == 0
    assert sorted(topo.logical_to_physical_rank) == list(range(32))
    for log_r, phys_r in enumerate(topo.logical_to_physical_rank):
        assert topo.physical_to_logical_rank[phys_r] == log_r

    created = {}

    def coordinator(*, group_ranks, group_name, **kwargs):
        created[group_name] = group_ranks
        group = Mock()
        group.world_size = len(group_ranks[0])
        group.rank_in_group = next(
            ranks.index(24) for ranks in group_ranks if 24 in ranks
        )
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
            "_SELF_PP",
        ):
            stack.enter_context(patch.object(parallel_state, name, None))
        stack.enter_context(
            patch("torch.distributed.is_initialized", return_value=True)
        )
        stack.enter_context(patch("torch.distributed.get_world_size", return_value=32))
        # Simulate physical rank 24 (Node 3, ToR-A) -> logical rank 8 (PP0, TP8).
        stack.enter_context(patch("torch.distributed.get_rank", return_value=24))
        stack.enter_context(patch("torch.distributed.get_backend", return_value="nccl"))
        stack.enter_context(
            patch.object(parallel_state, "GroupCoordinator", side_effect=coordinator)
        )
        stack.enter_context(
            patch.object(
                parallel_state,
                "get_world_group",
                return_value=Mock(local_rank=0, rank=24, cpu_group=Mock()),
            )
        )
        stack.enter_context(
            patch(
                "sglang.srt.distributed.topo_align.gather_cluster_tor_topology",
                return_value=topo,
            )
        )
        publish_build_topology(
            world_rank=24,
            tp_size=16,
            pp_size=2,
            ep_size=16,
            attn_dp_size=16,
            nnodes=4,
        )
        stack.enter_context(
            parallel_state.get_parallel().override(enable_topo_align=True)
        )
        try:
            parallel_state.initialize_model_parallel()
            assert get_tor_topology() == topo
            # Both TP16 (= EP16) groups must be 100% single-ToR: [N0, N3] and [N1, N2].
            tp_groups = created["tp"]
            assert tp_groups == [
                list(range(0, 8)) + list(range(24, 32)),
                list(range(8, 16)) + list(range(16, 24)),
            ]
            for grp in tp_groups:
                assert grp == sorted(grp)
                tors_in_group = {node_tors[r // 8] for r in grp}
                assert len(tors_in_group) == 1
            # Runtime context ranks for physical rank 24 must reflect logical rank 8.
            par = parallel_state.get_parallel()
            assert par.tp_rank == 8
            assert par.pp_rank == 0
            assert par.moe_ep_rank == 8
            assert par.attn_dp_rank == 8
            assert par.attn_tp_rank == 0
        finally:
            parallel_state.destroy_model_parallel()
            assert get_tor_topology() is None


def test_multilevel_hierarchy_nvlink_numa_rail_alignment():
    """Verify L0 PCIe-rail matching, L2 MNNVL grouping, and L3 rail alignment."""
    from pathlib import Path

    from sglang.srt.distributed.topo_align import (
        GpuTopoCoord,
        build_hierarchy_topology,
        match_gpu_rail_id,
    )

    # 1. Longest PCIe ancestor path matches GPU4 -> rdma_vf_rail4 under same root bridge.
    ib_paths = [
        (
            "rdma_vf_rail0",
            Path(
                "/sys/devices/pci0000:07/0000:07:01.0/0000:0f:00.0/0000:10:00.0/0000:11:00.4"
            ),
        ),
        (
            "rdma_vf_rail4",
            Path(
                "/sys/devices/pci0000:81/0000:81:01.0/0000:89:00.0/0000:8a:00.0/0000:8b:00.4"
            ),
        ),
    ]
    gpu4_path = Path(
        "/sys/devices/pci0000:81/0000:81:01.0/0000:89:00.0/0000:8a:02.0/0000:8e:00.0"
    )
    assert (
        match_gpu_rail_id(
            gpu_sysfs_path=gpu4_path, ib_device_paths=ib_paths, fallback_rail_id=0
        )
        == 4
    )

    # 2. Multi-NVLink domain + scrambled CUDA_VISIBLE_DEVICES on Node 1 (single default ToR).
    # Node 0 & Node 3 share nvl-A; Node 1 & Node 2 share nvl-B.
    # Node 1 has scrambled intra-node rail order [4, 5, 6, 7, 0, 1, 2, 3].
    coords = []
    node_specs = [
        ("default", "nvl-A", "node-0", [0, 1, 2, 3, 4, 5, 6, 7]),
        ("default", "nvl-B", "node-1", [4, 5, 6, 7, 0, 1, 2, 3]),
        ("default", "nvl-B", "node-2", [0, 1, 2, 3, 4, 5, 6, 7]),
        ("default", "nvl-A", "node-3", [0, 1, 2, 3, 4, 5, 6, 7]),
    ]
    for n_idx, (tor_id, nvl_id, node_id, rails) in enumerate(node_specs):
        for lr, rail in enumerate(rails):
            coords.append(
                GpuTopoCoord(
                    tor_id=tor_id,
                    nvlink_domain_id=nvl_id,
                    node_id=node_id,
                    numa_id=0 if rail < 4 else 1,
                    rail_id=rail,
                    local_rank=lr,
                    physical_rank=n_idx * 8 + lr,
                )
            )
    topo = build_hierarchy_topology(coords=coords)
    assert topo.num_tors == 1
    assert topo.num_nvlink_domains == 2
    assert topo.logical_to_physical_node == (0, 3, 1, 2)
    assert topo.hierarchy_fanouts == (2, 2, 8)
    assert topo.logical_to_physical_rank[0] == 0
    # Every cross-node strided slot k (0..7) must have identical rail_id across all 4 nodes.
    for slot in range(8):
        rails_at_slot = {
            topo.logical_rank_rail_ids[node * 8 + slot] for node in range(4)
        }
        assert rails_at_slot == {slot}
    # Every 4-GPU NUMA half inside every node must be single-NUMA.
    for half in range(8):
        numas = set(topo.logical_rank_numa_ids[half * 4 : (half + 1) * 4])
        assert len(numas) == 1


def test_infiniband_compute_hca_filtering_dense_rails_and_multiport(
    tmp_path, monkeypatch
):
    """IB nodes with 800G compute (incl. dual-port) + 100G storage HCAs filter to dense 0..7."""
    from pathlib import Path

    from sglang.srt.distributed.topo_align import (
        _iter_compute_ib_devices,
        _normalize_pci_bdf,
        _visible_gpu_selector,
        match_gpu_rail_id,
    )

    # Multi-domain PCIe NVML BDFs (e.g., domain 0001 on dual-socket servers).
    assert _normalize_pci_bdf("00000000:14:00.0") == "0000:14:00.0"
    assert _normalize_pci_bdf("00000001:1A:00.0") == "0001:1a:00.0"

    # CUDA_VISIBLE_DEVICES supports both integer indices and GPU/MIG UUIDs.
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "4,5,6,7,0,1,2,3")
    assert _visible_gpu_selector(0) == 4
    assert _visible_gpu_selector(4) == 0
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-aaaa-1111,GPU-bbbb-2222")
    assert _visible_gpu_selector(0) == "GPU-aaaa-1111"
    assert _visible_gpu_selector(1) == "GPU-bbbb-2222"
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)

    # 8x 800G XDR compute HCAs (with one dual-port HCA active on port 2) + 4x 100G storage HCAs.
    compute_names = [
        "mlx5_0",
        "mlx5_1",
        "mlx5_7",
        "mlx5_8",
        "mlx5_9",
        "mlx5_10",
        "mlx5_12",
        "mlx5_13",
    ]
    storage_names = ["mlx5_3", "mlx5_4", "mlx5_5", "mlx5_6"]
    for idx, name in enumerate(compute_names):
        if idx == 0:
            # Dual-port HCA: port 1 DOWN, port 2 ACTIVE at 800G.
            p1 = tmp_path / name / "ports" / "1"
            p1.mkdir(parents=True)
            (p1 / "state").write_text("1: DOWN\n")
            p2 = tmp_path / name / "ports" / "2"
            p2.mkdir(parents=True)
            (p2 / "state").write_text("4: ACTIVE\n")
            (p2 / "rate").write_text("800 Gb/sec (4X XDR)\n")
        else:
            p1 = tmp_path / name / "ports" / "1"
            p1.mkdir(parents=True)
            (p1 / "state").write_text("4: ACTIVE\n")
            (p1 / "rate").write_text("800 Gb/sec (4X XDR)\n")
    for name in storage_names:
        p1 = tmp_path / name / "ports" / "1"
        p1.mkdir(parents=True)
        (p1 / "state").write_text("4: ACTIVE\n")
        (p1 / "rate").write_text("100 Gb/sec (2X HDR)\n")

    compute_devs, canonical = _iter_compute_ib_devices(tmp_path, nccl_ib_hca="")
    assert sorted(d.name for d in compute_devs) == sorted(compute_names)
    assert canonical is None

    # Sparse IB compute names must normalize to dense rail IDs 0..7.
    ib_paths = [
        (
            name,
            Path(
                f"/sys/devices/pci0000:{idx:02x}/0000:{idx:02x}:01.0/0000:{idx:02x}:00.0"
            ),
        )
        for idx, name in enumerate(compute_names)
    ]
    for expected_rail, (name, path) in enumerate(ib_paths):
        gpu_path = path.parent / f"0000:{expected_rail:02x}:00.1"
        assert (
            match_gpu_rail_id(
                gpu_sysfs_path=gpu_path,
                ib_device_paths=ib_paths,
                fallback_rail_id=99,
            )
            == expected_rail
        )

    # Natural-sort tie-breaking: at equal PCIe depth, mlx5_2 beats mlx5_10.
    tie_paths = [
        ("mlx5_10", Path("/sys/devices/pci0000:10/0000:10:01.0/0000:10:00.2")),
        ("mlx5_2", Path("/sys/devices/pci0000:10/0000:10:01.0/0000:10:00.3")),
    ]
    assert (
        match_gpu_rail_id(
            gpu_sysfs_path=Path("/sys/devices/pci0000:10/0000:10:01.0/0000:10:00.0"),
            ib_device_paths=tie_paths,
            fallback_rail_id=99,
        )
        == 0
    )

    # Down-port stability: with NCCL_IB_HCA set, marking mlx5_1 DOWN must NOT
    # shift mlx5_7 from rail 2 down to rail 1.
    (tmp_path / "mlx5_1" / "ports" / "1" / "state").write_text("1: DOWN\n")
    hca_spec = "=" + ",".join(f"{name}:1" for name in compute_names)
    active_devs, canonical_order = _iter_compute_ib_devices(
        tmp_path, nccl_ib_hca=hca_spec
    )
    assert "mlx5_1" not in {d.name for d in active_devs}
    assert canonical_order == compute_names
    active_ib_paths = [(n, p) for n, p in ib_paths if n != "mlx5_1"]
    assert (
        match_gpu_rail_id(
            gpu_sysfs_path=ib_paths[2][1].parent / "0000:02:00.1",
            ib_device_paths=active_ib_paths,
            fallback_rail_id=99,
            canonical_rail_names=canonical_order,
        )
        == 2
    )


def test_topo_align_pp_tp_rank_parity_under_scrambled_rails_and_tor_remap():
    """Verify PP peers always share identical tp_rank/attn_dp_rank and exact peer global ranks.

    Covers two critical multi-node PP > 1 cases:
      1. Permuted intra-node CUDA_VISIBLE_DEVICES rails across nodes (TP8 x PP4):
         PyTorch c10d sorts `_TP` ascending, so `_PP` must align to the sorted
         `_TP` grid rather than pairing Stage 0 `tp_rank=0` with Stage 1 `tp_rank=7`.
      2. Whole-node ToR remapping (`su-1,su-0,su-1,su-2` -> logical nodes (0, 2, 1, 3)):
         `_PP` preserves stage order `[0, 16, 8, 24]` with `use_pynccl=False` and
         `prev_rank`/`next_rank` routing `0 -> 16 -> 8 -> 24 -> 0` (never self-recv).
    """
    from contextlib import ExitStack
    from unittest.mock import Mock, patch

    from sglang.srt.distributed import parallel_state
    from sglang.srt.distributed.topo_align import (
        GpuTopoCoord,
        build_hierarchy_topology,
        build_tor_topology,
    )

    def _run_init(*, topo, target_rank: int):
        created = {}
        pp_kwargs = {}

        def coordinator(*, group_ranks, group_name, **kwargs):
            created[group_name] = group_ranks
            if group_name == "pp":
                pp_kwargs.update(kwargs)
            ranks = next(r for r in group_ranks if target_rank in r)
            idx = ranks.index(target_rank)
            group = Mock()
            group.ranks = ranks
            group.rank = target_rank
            group.world_size = len(ranks)
            group.rank_in_group = idx
            group.next_rank = ranks[(idx + 1) % len(ranks)]
            group.prev_rank = ranks[(idx - 1) % len(ranks)]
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
                "_SELF_PP",
            ):
                stack.enter_context(patch.object(parallel_state, name, None))
            stack.enter_context(
                patch("torch.distributed.is_initialized", return_value=True)
            )
            stack.enter_context(
                patch("torch.distributed.get_world_size", return_value=32)
            )
            stack.enter_context(
                patch("torch.distributed.get_rank", return_value=target_rank)
            )
            stack.enter_context(
                patch("torch.distributed.get_backend", return_value="nccl")
            )
            stack.enter_context(
                patch.object(
                    parallel_state, "GroupCoordinator", side_effect=coordinator
                )
            )
            stack.enter_context(
                patch.object(
                    parallel_state,
                    "get_world_group",
                    return_value=Mock(
                        local_rank=target_rank % 8,
                        rank=target_rank,
                        cpu_group=Mock(),
                    ),
                )
            )
            stack.enter_context(
                patch(
                    "sglang.srt.distributed.topo_align.gather_cluster_tor_topology",
                    return_value=topo,
                )
            )
            publish_build_topology(
                world_rank=target_rank,
                tp_size=8,
                pp_size=4,
                ep_size=8,
                attn_dp_size=8,
                nnodes=4,
            )
            stack.enter_context(
                parallel_state.get_parallel().override(enable_topo_align=True)
            )
            try:
                parallel_state.initialize_model_parallel()
                par = parallel_state.get_parallel()
                return (
                    created,
                    pp_kwargs,
                    {
                        "tp_rank": par.tp_rank,
                        "pp_rank": par.pp_rank,
                        "attn_dp_rank": par.attn_dp_rank,
                        "attn_tp_rank": par.attn_tp_rank,
                        "pp_prev": par.pp_group.prev_rank,
                        "pp_next": par.pp_group.next_rank,
                    },
                )
            finally:
                parallel_state.destroy_model_parallel()

    # Case 1: Reversed intra-node rails on Nodes 1 and 3 (PP4 x DP8 x EP8).
    coords = []
    for n_idx in range(4):
        rails = list(range(7, -1, -1)) if n_idx % 2 == 1 else list(range(8))
        for lr, rail in enumerate(rails):
            coords.append(
                GpuTopoCoord(
                    tor_id="su-0",
                    nvlink_domain_id=f"node-{n_idx}",
                    node_id=f"node-{n_idx}",
                    numa_id=0 if rail < 4 else 1,
                    rail_id=rail,
                    local_rank=lr,
                    physical_rank=n_idx * 8 + lr,
                )
            )
    rail_topo = build_hierarchy_topology(coords=coords)
    assert rail_topo.needs_remap
    created_rail, _, info_r15 = _run_init(topo=rail_topo, target_rank=15)
    # Every PP group must connect identical tp_rank slots across all 4 stages.
    tp_groups = created_rail["tp"]
    pp_groups = created_rail["pp"]
    for tp_idx, pp_grp in enumerate(pp_groups):
        assert pp_grp == [tp_groups[stage][tp_idx] for stage in range(4)]
    # Physical rank 15 is tp_rank=7 on Stage 1, paired with Stage 0 rank 7 (NOT rank 0).
    assert info_r15["tp_rank"] == 7
    assert info_r15["attn_dp_rank"] == 7
    assert info_r15["pp_rank"] == 1
    assert info_r15["pp_prev"] == 7
    assert info_r15["pp_next"] == 23

    # Case 2: Whole-node ToR remapping (`su-1,su-0,su-1,su-2` -> logical nodes (0, 2, 1, 3)).
    tor_topo = build_tor_topology(
        node_tor_ids=["su-1", "su-0", "su-1", "su-2"], gpus_per_node=8
    )
    assert tor_topo.logical_to_physical_node == (0, 2, 1, 3)
    created_tor, pp_kw, info_r8 = _run_init(topo=tor_topo, target_rank=8)
    assert pp_kw.get("use_pynccl") is False
    assert created_tor["pp"][0] == [0, 16, 8, 24]
    # Physical rank 8 is Stage 2 (pp_rank=2): prev is Stage 1 (rank 16), next is Stage 3 (rank 24).
    assert info_r8["pp_rank"] == 2
    assert info_r8["tp_rank"] == 0
    assert info_r8["attn_dp_rank"] == 0
    assert info_r8["pp_prev"] == 16
    assert info_r8["pp_next"] == 24
    assert info_r8["pp_prev"] != 8


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
