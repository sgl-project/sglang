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

import os
import sys
from contextlib import nullcontext
from datetime import timedelta
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
import torch.distributed as dist

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, fork_ranks, publish_build_topology

register_cpu_ci(est_time=35, suite="base-a-test-cpu")

# Import the actual parallel_state module
parallel_state = pytest.importorskip("sglang.srt.distributed.parallel_state")


@pytest.fixture(autouse=True)
def isolate_parallel_topology():
    # publish_build_topology also publishes widths that outlive the groups.
    from sglang.srt.runtime_context import ParallelContext, RuntimeContext, use_context

    with use_context(RuntimeContext(ParallelContext())):
        yield


def _comm(**predicates):
    return SimpleNamespace(
        disabled=False, **{name: Mock(return_value=v) for name, v in predicates.items()}
    )


@pytest.mark.parametrize(
    "expected,fields,flashinfer",
    [
        ("pynccl_symm", dict(symmetric=True), False),
        # A one-shot custom all-reduce outranks the symmetric-memory pynccl path.
        ("ca", dict(symmetric=True, ca_comm=_comm(should_custom_ar=True)), False),
        ("flashinfer", dict(ca_comm=_comm(should_custom_ar=True)), True),
        ("qr", dict(qr_comm=_comm(should_quick_allreduce=True)), False),
        ("inplace", dict(ca_comm=_comm(should_custom_ar=False)), False),
    ],
)
def test_all_reduce_method_names_the_path_all_reduce_takes(
    expected, fields, flashinfer
):
    # A two-rank group with every communicator off; the process groups are mocked.
    with (
        patch.dict("os.environ", {"LOCAL_SIZE": "2"}),
        patch.object(torch.distributed, "get_rank", return_value=0),
        patch.object(torch.distributed, "new_group", return_value=Mock()),
        patch.object(
            parallel_state,
            "_group_coordinator_device",
            return_value=torch.device("cpu"),
        ),
    ):
        group = parallel_state.GroupCoordinator(
            group_ranks=[[0, 1]],
            local_rank=0,
            torch_distributed_backend="gloo",
            use_pynccl=False,
            use_mscclpp=False,
            use_custom_allreduce=False,
            use_torch_symm_mem_all_reduce=False,
            use_hpu_communicator=False,
            use_xpu_communicator=False,
            group_name="all_reduce_method",
        )
    pynccl = SimpleNamespace(
        available=True, change_state=Mock(return_value=nullcontext()), all_reduce=Mock()
    )
    group.pynccl_comm = pynccl
    group.ca_comm = fields.get("ca_comm")
    group.qr_comm = fields.get("qr_comm")
    group.is_symmetric_memory_enabled = lambda: fields.get("symmetric", False)
    group.debug_check_symmetric_mempool = Mock()
    group._can_use_flashinfer_allreduce = Mock(return_value=flashinfer)
    group.hpu_communicator = SimpleNamespace(disabled=True, all_reduce=Mock())
    group.xpu_communicator = SimpleNamespace(disabled=True)
    # Not on CPU, so the device dispatch is taken.
    input_ = torch.empty(8, device="meta")
    assert _path_taken(group, input_) == expected

    group.world_size = 1
    assert _path_taken(group, input_) == "none"
    group.world_size = 2
    for shm in (True, False):
        with patch.object(parallel_state, "is_shm_available", return_value=shm):
            path = _path_taken(group, torch.empty(8, device="cpu"))
        assert path == ("cpu_shm" if shm else "cpu")
    group.hpu_communicator.disabled = False
    assert _path_taken(group, input_) == "hpu"
    group.hpu_communicator.disabled = True
    group.xpu_communicator.disabled = False
    assert _path_taken(group, input_) == "xpu"
    group.xpu_communicator.disabled = True
    with patch.object(torch.compiler, "is_compiling", return_value=True):
        path = _path_taken(group, input_)
    # Dynamo tracing defers the method choice to the out-of-place op.
    assert path == ("flashinfer" if flashinfer else "auto")


_OUTPLACE_METHODS = (
    "tlx",
    "ca",
    "pcie_ipc",
    "qr",
    "pymscclpp",
    "torch_symm_mem",
    "pynccl",
    "auto",
)


def _path_taken(group, input_) -> str:
    with (
        patch.object(
            parallel_state.torch.ops,
            "sgl_kernel",
            SimpleNamespace(shm_allreduce=Mock()),
        ) as sgl_kernel,
        patch.object(torch.distributed, "all_reduce") as cpu,
        patch.object(parallel_state, "flashinfer_allreduce") as fi,
        patch.object(parallel_state, "outplace_all_reduce") as outplace,
        patch.object(parallel_state, "inplace_all_reduce") as inplace,
    ):
        method = group.all_reduce_method(input_)
        group.all_reduce(input_)
    taken = [
        name
        for name, mock in (
            ("cpu_shm", sgl_kernel.shm_allreduce),
            ("cpu", cpu),
            ("hpu", group.hpu_communicator.all_reduce),
            ("pynccl_symm", group.pynccl_comm.all_reduce),
            ("flashinfer", fi),
            ("inplace" if group.xpu_communicator.disabled else "xpu", inplace),
        )
        if mock.called
    ]
    if outplace.called:
        outplace_method = outplace.call_args.kwargs["outplace_all_reduce_method"]
        assert outplace_method in _OUTPLACE_METHODS
        taken.append(outplace_method)
    group.pynccl_comm.all_reduce.reset_mock()
    group.hpu_communicator.all_reduce.reset_mock()
    assert taken == ([] if method == "none" else [method])
    return method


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


class TestDestroyAliasedParallelGroups(CustomTestCase):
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
    fork_ranks(
        _run_variable_collectives_gloo,
        args=((tmp_path / "rendezvous").as_uri(),),
        nprocs=2,
    )


def test_init_cpu_threads_env_isolates_pp_shm_when_master_port_unset(monkeypatch):
    """PP stages must get distinct CPU shm namespaces even with file:// and no MASTER_PORT,
    and restore MASTER_PORT's original absence afterward."""
    from sglang.srt.distributed import bootstrap

    monkeypatch.delenv("MASTER_ADDR", raising=False)
    monkeypatch.delenv("MASTER_PORT", raising=False)
    monkeypatch.delenv("LOCAL_SIZE", raising=False)

    seen_ports = {}

    def fake_initialize(tp_size, tp_rank):
        seen_ports[current_pp_rank] = os.environ.get("MASTER_PORT")

    fake_ops = SimpleNamespace(
        sgl_kernel=SimpleNamespace(
            init_cpu_threads_env=lambda cpuid: None,
            initialize=fake_initialize,
        )
    )

    for current_pp_rank in (0, 1):
        fake_parallel = SimpleNamespace(
            tp_size=2, tp_rank=0, pp_size=2, pp_rank=current_pp_rank
        )
        with (
            patch.object(bootstrap, "_is_cpu_amx_available", True),
            patch.object(bootstrap, "get_parallel", return_value=fake_parallel),
            patch.object(bootstrap, "torch", SimpleNamespace(ops=fake_ops)),
        ):
            bootstrap._init_cpu_threads_env(
                local_omp_cpuid=[0, 1],
                dist_init_method="file:///tmp/sglang_rendezvous",
            )
        assert "MASTER_PORT" not in os.environ

    assert seen_ports[0] == "_pp0"
    assert seen_ports[1] == "_pp1"
    assert seen_ports[0] != seen_ports[1]

    # When MASTER_PORT is present (via tcp:// init), the PP suffix is appended
    # and the original value is restored even if initialize raises.
    def failing_initialize(tp_size, tp_rank):
        seen_ports["tcp"] = os.environ.get("MASTER_PORT")
        raise RuntimeError("boom")

    failing_ops = SimpleNamespace(
        sgl_kernel=SimpleNamespace(
            init_cpu_threads_env=lambda cpuid: None,
            initialize=failing_initialize,
        )
    )
    fake_parallel = SimpleNamespace(tp_size=2, tp_rank=0, pp_size=2, pp_rank=1)
    with (
        patch.object(bootstrap, "_is_cpu_amx_available", True),
        patch.object(bootstrap, "get_parallel", return_value=fake_parallel),
        patch.object(bootstrap, "torch", SimpleNamespace(ops=failing_ops)),
        pytest.raises(RuntimeError, match="boom"),
    ):
        bootstrap._init_cpu_threads_env(
            local_omp_cpuid=[0, 1],
            dist_init_method="tcp://127.0.0.1:29505",
        )
    assert seen_ports["tcp"] == "29505_pp1"
    assert os.environ.get("MASTER_PORT") == "29505"


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
