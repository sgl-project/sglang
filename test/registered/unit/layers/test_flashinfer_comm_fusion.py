import contextlib
import datetime
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from sglang.srt.environ import envs
from sglang.srt.layers import flashinfer_comm_fusion as fusion
from sglang.srt.runtime_context import (
    get_context,
    get_parallel,
    get_resources,
    override_platform,
)
from sglang.srt.utils.device import is_confidential_compute
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

# Collectives are mocked and world_size is a plain int, so the world_size=4
# cases need one real CUDA device.
register_cuda_ci(est_time=13, stage="base-b", runner_config="1-gpu-small")


@contextlib.contextmanager
def _confidential_compute(enabled: bool):
    # is_confidential_compute is lru_cached, so clear it on both edges.
    is_confidential_compute.cache_clear()
    try:
        with envs.SGLANG_FORCE_CONFIDENTIAL_COMPUTE.override(enabled):
            yield
    finally:
        is_confidential_compute.cache_clear()


class _FakeWorkspace:
    def __init__(self, backend, world_size, dtype=torch.bfloat16):
        self.backend = backend
        self.world_size = world_size
        self.metadata = {"use_fp32_lamport": dtype == torch.float32}
        self.destroyed = False

    def is_buffer_size_sufficient(self, **_kwargs):
        return True

    def destroy(self):
        self.destroyed = True


class _FakeFlashInferComm:
    class AllReduceFusionPattern:
        kAllReduce = object()
        kARResidualRMSNorm = object()

    def __init__(self):
        self.calls = []
        self.fusion_kwargs = None

    def create_allreduce_fusion_workspace(self, **kwargs):
        self.calls.append(kwargs)
        return _FakeWorkspace(
            kwargs["backend"], kwargs["world_size"], dtype=kwargs["dtype"]
        )

    def allreduce_fusion(
        self,
        *,
        input,
        workspace,
        pattern,
        output=None,
        residual_out=None,
        norm_out=None,
        residual_in=None,
        rms_gamma=None,
        rms_eps=None,
        **_kwargs,
    ):
        self.fusion_kwargs = _kwargs
        if pattern is self.AllReduceFusionPattern.kAllReduce:
            allreduced = input * workspace.world_size
            if output is None:
                return allreduced
            output.copy_(allreduced)
            return output

        if pattern is not self.AllReduceFusionPattern.kARResidualRMSNorm:
            raise ValueError(f"Unexpected pattern: {pattern}")

        allreduced = input * workspace.world_size
        expected_residual = allreduced + residual_in
        variance = expected_residual.to(torch.float32).pow(2).mean(dim=-1, keepdim=True)
        expected_norm = (
            expected_residual.to(torch.float32)
            * torch.rsqrt(variance + rms_eps)
            * rms_gamma.to(torch.float32)
        ).to(input.dtype)
        residual_out.copy_(expected_residual)
        norm_out.copy_(expected_norm)


def _torch_allreduce_residual_rmsnorm_baseline(
    input_tensor, residual, weight, world_size, eps
):
    allreduced = input_tensor * world_size
    residual_out = allreduced + residual
    variance = residual_out.to(torch.float32).pow(2).mean(dim=-1, keepdim=True)
    norm_out = (
        residual_out.to(torch.float32)
        * torch.rsqrt(variance + eps)
        * weight.to(torch.float32)
    ).to(input_tensor.dtype)
    return norm_out, residual_out


class TestFlashInferCommFusion(CustomTestCase):
    """The arch dispatch is `_resolve_backend(backend, is_multi_node)`.

    The public entry above it takes no arguments -- it reads
    `exec.comm.flashinfer_allreduce_fusion_backend` and `parallel.nnodes` off the
    published bags -- so the cases here drive the dispatch directly.
    """

    def setUp(self):
        super().setUp()
        self.enterContext(_confidential_compute(False))

    def test_auto_backend_resolves_by_arch(self):
        single_node = ("auto", False)
        multi_node = ("auto", True)

        # Blackwell: mnnvl on both single-node and multi-node.
        with override_platform(is_sm100=True):
            self.assertEqual(
                fusion._resolve_backend(*single_node),
                "mnnvl",
            )
            self.assertEqual(fusion._resolve_backend(*multi_node), "mnnvl")

        # SM90: auto uses trtllm on single-node, multi-node is unsupported.
        with (
            override_platform(is_sm100=False),
            override_platform(is_sm90=True),
        ):
            self.assertEqual(
                fusion._resolve_backend(*single_node),
                "trtllm",
            )
            with self.assertRaises(ValueError):
                fusion._resolve_backend(*multi_node)

        # Architectures outside SM90/SM10X are unsupported. Both pre-SM90
        # and post-SM10X devices (e.g. SM120) must fail closed.
        for arch in ("pre_sm90", "post_sm10x"):
            with (
                self.subTest(arch=arch),
                override_platform(is_sm100=False),
                override_platform(is_sm90=False),
            ):
                with self.assertRaises(ValueError):
                    fusion._resolve_backend(*single_node)
                with self.assertRaises(ValueError):
                    fusion._resolve_backend(*multi_node)

    def test_explicit_backend_validation(self):
        single_node_mnnvl = ("mnnvl", False)
        multi_node_mnnvl = ("mnnvl", True)
        single_node_trtllm = ("trtllm", False)
        multi_node_trtllm = ("trtllm", True)

        with (
            override_platform(is_sm100=False),
            override_platform(is_sm90=True),
        ):
            self.assertEqual(
                fusion._resolve_backend(*single_node_mnnvl),
                "mnnvl",
            )
            self.assertEqual(
                fusion._resolve_backend(*single_node_trtllm),
                "trtllm",
            )
            with self.assertRaises(ValueError):
                fusion._resolve_backend(*multi_node_mnnvl)
            with self.assertRaises(ValueError):
                fusion._resolve_backend(*multi_node_trtllm)

        with override_platform(is_sm100=True):
            self.assertEqual(
                fusion._resolve_backend(*multi_node_mnnvl),
                "mnnvl",
            )
            with self.assertRaises(ValueError):
                fusion._resolve_backend(*multi_node_trtllm)

        for arch in ("pre_sm90", "post_sm10x"):
            with (
                self.subTest(arch=arch),
                override_platform(is_sm100=False),
                override_platform(is_sm90=False),
            ):
                for args in (
                    single_node_mnnvl,
                    multi_node_mnnvl,
                    single_node_trtllm,
                    multi_node_trtllm,
                ):
                    with self.subTest(backend=args[0], multi_node=args[1]):
                        with self.assertRaises(ValueError):
                            fusion._resolve_backend(*args)

    def test_confidential_compute_allows_only_single_node_trtllm(self):
        with override_platform(is_sm100=True), _confidential_compute(True):
            self.assertEqual(fusion._resolve_backend("auto", False), "trtllm")
            for backend in ("mnnvl", "cutedsl"):
                with self.subTest(backend=backend), self.assertRaises(ValueError):
                    fusion._resolve_backend(backend, False)
            with self.assertRaises(ValueError):
                fusion._resolve_backend("auto", True)

    def test_allreduce_fusion_backends_match_torch_baseline(self):
        fake_comm = _FakeFlashInferComm()
        original_comm = fusion._flashinfer_comm
        original_create = fusion._create_allreduce_fusion_workspace
        original_unavailable = fusion._flashinfer_allreduce_unavailable
        from sglang.srt.runtime_context import get_resources

        buffers = get_resources().buffers
        manager_key = "flashinfer_fusion_attn_tp_workspace"
        original_manager = buffers.get(manager_key)
        try:
            fusion._flashinfer_comm = fake_comm
            fusion._create_allreduce_fusion_workspace = (
                fake_comm.create_allreduce_fusion_workspace
            )
            fusion._flashinfer_allreduce_unavailable = False

            for backend in ("trtllm", "mnnvl"):
                with self.subTest(backend=backend):
                    world_size = 4
                    manager = fusion.FlashInferWorkspaceManager()
                    manager.workspace = _FakeWorkspace(backend, world_size)
                    manager.backend = backend
                    manager.initialized = True
                    buffers[manager_key] = manager
                    if not torch.cuda.is_available():
                        self.skipTest("FlashInfer allreduce custom op is CUDA-only")
                    device = torch.device("cuda")
                    torch.manual_seed(0)
                    input_tensor = torch.randn(4, 8, dtype=torch.float32, device=device)
                    residual = torch.randn(4, 8, dtype=torch.float32, device=device)
                    weight = torch.randn(8, dtype=torch.float32, device=device)
                    eps = 1e-6

                    expected_norm, expected_residual = (
                        _torch_allreduce_residual_rmsnorm_baseline(
                            input_tensor, residual, weight, world_size, eps
                        )
                    )

                    with (
                        patch.object(
                            fusion, "is_flashinfer_available", return_value=True
                        ),
                        get_parallel().override(attn_tp_size=world_size),
                        patch.object(
                            fusion, "ensure_workspace_initialized", return_value=True
                        ),
                    ):
                        norm_out, residual_out = (
                            fusion.flashinfer_allreduce_residual_rmsnorm(
                                input_tensor=input_tensor,
                                residual=residual,
                                weight=weight,
                                eps=eps,
                                max_token_num=8,
                            )
                        )

                    torch.testing.assert_close(norm_out, expected_norm)
                    torch.testing.assert_close(residual_out, expected_residual)
                    self.assertEqual(
                        fake_comm.fusion_kwargs.get("fp32_acc", False),
                        backend == "trtllm",
                    )
        finally:
            fusion._flashinfer_comm = original_comm
            fusion._create_allreduce_fusion_workspace = original_create
            if original_manager is None:
                buffers.pop(manager_key, None)
            else:
                buffers[manager_key] = original_manager
            fusion._flashinfer_allreduce_unavailable = original_unavailable


_GROUP_KEY = ("device_group", "cpu_group")
_OTHER_GROUP_KEY = ("other_device_group", "other_cpu_group")


class TestFlashInferAllReduceOnly(CustomTestCase):
    def _make_manager(self, world_size, group_key=_GROUP_KEY, backend="trtllm"):
        manager = fusion.FlashInferWorkspaceManager()
        manager.workspace = _FakeWorkspace(backend, world_size)
        manager.initialized = True
        manager.world_size = world_size
        manager.group = group_key
        manager.max_token_num = 2048
        manager.hidden_dim = 4096
        manager.dtype = torch.float32
        manager.backend = backend
        manager.use_fp32_lamport = True
        return manager

    @contextlib.contextmanager
    def _patched_attn_workspace(self, manager):
        from sglang.srt.runtime_context import get_resources

        buffers = get_resources().buffers
        manager_key = "flashinfer_fusion_attn_tp_workspace"
        original_manager = buffers.get(manager_key)
        original_comm = fusion._flashinfer_comm
        original_unavailable = fusion._flashinfer_allreduce_unavailable

        buffers[manager_key] = manager
        fake_comm = _FakeFlashInferComm()
        fusion._flashinfer_comm = fake_comm
        fusion._flashinfer_allreduce_unavailable = False
        try:
            yield fake_comm
        finally:
            fusion._flashinfer_comm = original_comm
            fusion._flashinfer_allreduce_unavailable = original_unavailable
            if original_manager is None:
                buffers.pop(manager_key, None)
            else:
                buffers[manager_key] = original_manager

    def _can_use(self, input_, world_size=4, group_key=_GROUP_KEY):
        return fusion.can_use_flashinfer_allreduce(
            input_,
            use_attn_tp_group=True,
            expected_world_size=world_size,
            expected_group_key=group_key,
        )

    def test_allreduce_output_equals_input_times_world_size(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA required for flashinfer custom op")
        world_size = 4
        manager = self._make_manager(world_size)
        manager.dtype = torch.bfloat16
        manager.use_fp32_lamport = False
        with self._patched_attn_workspace(manager) as fake_comm:
            input_ = torch.randn(8, 16, dtype=torch.bfloat16, device="cuda")
            expected = input_ * world_size

            with get_parallel().override(attn_tp_size=world_size):
                self.assertTrue(self._can_use(input_, world_size=world_size))
                result = fusion.flashinfer_allreduce(input_, use_attn_tp_group=True)

            torch.testing.assert_close(result, expected)
            # trtllm rounds to the input dtype on every rank without this
            self.assertTrue(fake_comm.fusion_kwargs["fp32_acc"])

    def test_shape_guard_rejects_non_2d(self):
        with self._patched_attn_workspace(self._make_manager(4)):
            self.assertFalse(self._can_use(torch.randn(16)))
            self.assertFalse(self._can_use(torch.randn(2, 8, 16)))

    def test_shape_guard_rejects_non_contiguous(self):
        with self._patched_attn_workspace(self._make_manager(4)):
            non_contiguous = torch.randn(16, 8).t()
            self.assertFalse(non_contiguous.is_contiguous())
            self.assertFalse(self._can_use(non_contiguous))

    def test_rejects_when_unavailable(self):
        original_unavailable = fusion._flashinfer_allreduce_unavailable
        try:
            fusion._flashinfer_allreduce_unavailable = True
            self.assertFalse(self._can_use(torch.randn(8, 16)))
        finally:
            fusion._flashinfer_allreduce_unavailable = original_unavailable

    def test_rejects_when_workspace_uninitialized(self):
        with self._patched_attn_workspace(fusion.FlashInferWorkspaceManager()):
            with get_parallel().override(attn_tp_size=4):
                self.assertFalse(self._can_use(torch.randn(8, 16)))

    def test_rejects_when_workspace_group_differs(self):
        """A workspace rendezvoused on other peers must not be reused.

        Under hybrid EP+TP (e.g. tp=4, ep=2) the MoE-TP and MoE-EP groups have
        the same world size but pair different ranks, so a workspace built for
        one silently reduces across the wrong peers when used by the other --
        wrong output rather than a crash.
        """
        with self._patched_attn_workspace(self._make_manager(2)):
            self.assertFalse(
                self._can_use(
                    torch.randn(8, 16), world_size=2, group_key=_OTHER_GROUP_KEY
                )
            )

    def test_rejects_when_workspace_world_size_differs(self):
        with self._patched_attn_workspace(self._make_manager(4)):
            self.assertFalse(self._can_use(torch.randn(8, 16), world_size=2))

    def test_fp32_initialization_caches_allocated_lamport_mode(self):
        """FP32 startup allocation must remain eligible for FP32 all-reduce.

        The initialization API's legacy use_fp32_lamport argument defaults to
        False, while FlashInfer derives the allocated TRT-LLM mode from dtype.
        Eligibility must follow the workspace metadata rather than that input.
        """
        fake_comm = _FakeFlashInferComm()
        manager = fusion.FlashInferWorkspaceManager()
        with (
            patch.object(fusion, "_flashinfer_comm", fake_comm),
            patch.object(
                fusion,
                "_create_allreduce_fusion_workspace",
                fake_comm.create_allreduce_fusion_workspace,
            ),
            patch.object(
                fusion, "_preflight_check_workspace_memory", return_value=True
            ),
        ):
            manager.initialize(
                world_size=4,
                rank=0,
                max_token_num=8,
                hidden_dim=4096,
                backend="trtllm",
                dtype=torch.float32,
            )

        self.assertTrue(manager.use_fp32_lamport)
        with self._patched_attn_workspace(manager):
            self.assertTrue(
                self._can_use(
                    torch.randn(8, 16, dtype=torch.float32), group_key=(None, None)
                )
            )

    def test_rejects_when_token_num_exceeds_workspace_capacity(self):
        """Oversized all-reduces fall back without triggering a warning.

        TRT-LLM warns whenever its size validator rejects an operation. The
        total element count already proves that this operation cannot use the
        workspace, so the validator must not be invoked.
        """
        manager = self._make_manager(4)
        manager.max_token_num = 8
        manager.workspace.is_buffer_size_sufficient = MagicMock(return_value=True)
        with self._patched_attn_workspace(manager):
            self.assertFalse(self._can_use(torch.randn(9, 4096)))

        manager.workspace.is_buffer_size_sufficient.assert_not_called()

    def test_reshaped_input_within_total_capacity_reaches_validator(self):
        manager = self._make_manager(4)
        manager.max_token_num = 8
        manager.workspace.is_buffer_size_sufficient = MagicMock(return_value=True)
        input_ = torch.randn(9, 16)
        with self._patched_attn_workspace(manager):
            self.assertTrue(self._can_use(input_))

        manager.workspace.is_buffer_size_sufficient.assert_called_once_with(
            tp_size=4,
            num_tokens=9,
            hidden_dim=16,
            dtype=input_.dtype,
        )

    def test_non_fp32_dtype_change_reaches_validator(self):
        manager = self._make_manager(4)
        manager.dtype = torch.bfloat16
        manager.use_fp32_lamport = False
        manager.workspace.is_buffer_size_sufficient = MagicMock(return_value=True)
        input_ = torch.randn(8, 16, dtype=torch.float16)
        with self._patched_attn_workspace(manager):
            self.assertTrue(self._can_use(input_))

        manager.workspace.is_buffer_size_sufficient.assert_called_once()

    def test_mnnvl_capacity_decision_reaches_validator(self):
        manager = self._make_manager(4, backend="mnnvl")
        manager.max_token_num = 8
        manager.workspace.is_buffer_size_sufficient = MagicMock(return_value=False)
        with self._patched_attn_workspace(manager):
            self.assertFalse(self._can_use(torch.randn(9, 4096)))

        manager.workspace.is_buffer_size_sufficient.assert_called_once()

    def test_compiling_rejects_when_token_num_exceeds_workspace_capacity(self):
        manager = self._make_manager(4)
        manager.max_token_num = 8
        with self._patched_attn_workspace(manager):
            with patch.object(torch.compiler, "is_compiling", return_value=True):
                self.assertTrue(self._can_use(torch.randn(8, 16)))
                self.assertFalse(self._can_use(torch.randn(9, 16)))

    def test_rejects_when_hidden_dim_exceeds_workspace_capacity(self):
        manager = self._make_manager(4)
        manager.hidden_dim = 16
        with self._patched_attn_workspace(manager):
            with patch.object(torch.compiler, "is_compiling", return_value=True):
                self.assertTrue(self._can_use(torch.randn(8, 16)))
                self.assertFalse(self._can_use(torch.randn(8, 17)))

    def test_rejects_when_dtype_mismatches_workspace(self):
        manager = self._make_manager(4)
        manager.dtype = torch.bfloat16
        with self._patched_attn_workspace(manager):
            with patch.object(torch.compiler, "is_compiling", return_value=True):
                self.assertTrue(self._can_use(torch.randn(8, 16, dtype=torch.bfloat16)))
                self.assertFalse(self._can_use(torch.randn(8, 16, dtype=torch.float32)))


class _FakeGroupCoordinator:
    def __init__(self, world_size):
        self.world_size = world_size
        self._fi_workspace_hint = None


class TestTagGroupsForFlashInferAllReduceOnly(CustomTestCase):
    """The MoE workspace rendezvouses on the EP group when moe_ep_size > 1 and
    on the MoE-TP group otherwise, so only that one group may be tagged."""

    def _tag(self, *, attn_tp, moe_ep, moe_tp):
        from sglang.srt.distributed import parallel_state as ps

        with (
            patch.object(ps, "_ENABLE_FLASHINFER_ALLREDUCE_ONLY", True),
            patch.object(ps, "_ATTN_TP", attn_tp),
            patch.object(ps, "_MOE_EP", moe_ep),
            patch.object(ps, "_MOE_TP", moe_tp),
        ):
            ps._tag_groups_for_flashinfer_allreduce_only()

    def test_hybrid_ep_tp_tags_only_the_ep_group(self):
        attn_tp = _FakeGroupCoordinator(4)
        moe_ep = _FakeGroupCoordinator(2)
        moe_tp = _FakeGroupCoordinator(2)

        self._tag(attn_tp=attn_tp, moe_ep=moe_ep, moe_tp=moe_tp)

        self.assertEqual(attn_tp._fi_workspace_hint, "attn_tp")
        self.assertEqual(moe_ep._fi_workspace_hint, "moe")
        self.assertIsNone(moe_tp._fi_workspace_hint)

    def test_pure_moe_tp_tags_only_the_moe_tp_group(self):
        attn_tp = _FakeGroupCoordinator(4)
        moe_ep = _FakeGroupCoordinator(1)
        moe_tp = _FakeGroupCoordinator(4)

        self._tag(attn_tp=attn_tp, moe_ep=moe_ep, moe_tp=moe_tp)

        self.assertEqual(moe_tp._fi_workspace_hint, "moe")
        self.assertIsNone(moe_ep._fi_workspace_hint)

    def test_shared_coordinator_prefers_attn_tp(self):
        # tp=4, ep=4: _ATTN_TP is _MOE_EP is _TP. Either workspace spans the
        # same peers, but the choice must be deterministic.
        shared = _FakeGroupCoordinator(4)
        moe_tp = _FakeGroupCoordinator(1)

        self._tag(attn_tp=shared, moe_ep=shared, moe_tp=moe_tp)

        self.assertEqual(shared._fi_workspace_hint, "attn_tp")
        self.assertIsNone(moe_tp._fi_workspace_hint)


class TestWorkspacePreflightVote(CustomTestCase):
    """No rank may enter FlashInfer's workspace exchange unless all ranks can.

    FlashInfer allocates the workspace locally and then exchanges handles across
    ranks; a rank that fails alone leaves its peers waiting in the exchange.
    """

    def setUp(self):
        super().setUp()
        self._saved = fusion._flashinfer_allreduce_unavailable
        fusion._flashinfer_allreduce_unavailable = False

    def tearDown(self):
        fusion._flashinfer_allreduce_unavailable = self._saved
        super().tearDown()

    def _initialize(self, *, cc, free_bytes, peers_ok=True):
        fake_comm = _FakeFlashInferComm()
        create = MagicMock(side_effect=fake_comm.create_allreduce_fusion_workspace)
        vmm_probe = MagicMock(return_value=True)

        def vote(flag, op=None, group=None):
            if not peers_ok:
                flag.zero_()

        manager = fusion.FlashInferWorkspaceManager()
        with (
            _confidential_compute(cc),
            patch.object(fusion, "_flashinfer_comm", fake_comm),
            patch.object(fusion, "_create_allreduce_fusion_workspace", create),
            patch.object(fusion, "in_the_same_node_as", return_value=[True] * 4),
            patch.object(fusion, "get_cuda_driver_bindings"),
            patch.object(fusion, "_make_flashinfer_workspace_allocation_prop"),
            patch.object(
                fusion,
                "_flashinfer_trtllm_workspace_allocation_sizes",
                return_value=[1 << 21],
            ),
            patch.object(fusion, "_probe_cumem_create_sequence", vmm_probe),
            patch.object(torch.cuda, "mem_get_info", return_value=(free_bytes, 0)),
            patch.object(torch.distributed, "all_reduce", side_effect=vote),
            patch.object(torch.distributed, "get_rank", return_value=0),
        ):
            manager.initialize(
                world_size=4,
                rank=0,
                max_token_num=8,
                hidden_dim=4096,
                backend="trtllm",
                cpu_group=MagicMock(),
            )
        return manager, create, vmm_probe

    def test_cc_rank_without_memory_stops_every_rank(self):
        manager, create, vmm_probe = self._initialize(cc=True, free_bytes=0)
        create.assert_not_called()
        # CC blocks the VMM probe, so it must not run there.
        vmm_probe.assert_not_called()
        self.assertFalse(manager.initialized)
        self.assertTrue(fusion.is_flashinfer_allreduce_unavailable())

    def test_cc_peer_without_memory_stops_this_rank(self):
        manager, create, _ = self._initialize(
            cc=True, free_bytes=1 << 40, peers_ok=False
        )
        create.assert_not_called()
        self.assertFalse(manager.initialized)

    def test_cc_proceeds_when_every_rank_fits(self):
        manager, create, _ = self._initialize(cc=True, free_bytes=1 << 40)
        create.assert_called_once()
        self.assertTrue(manager.initialized)

    def test_vmm_probe_runs_off_cc(self):
        # Off CC FlashInfer allocates its VMM workspace: the cuMemCreate probe
        # decides, and free memory is not consulted.
        _, create, vmm_probe = self._initialize(cc=False, free_bytes=0)
        vmm_probe.assert_called_once()
        create.assert_called_once()


class TestMnnvlCliqueGate(CustomTestCase):
    """MNNVL fusion must be declined when a cross-node group is not one clique."""

    def setUp(self):
        self._saved = fusion._flashinfer_allreduce_unavailable
        fusion._flashinfer_allreduce_unavailable = False

    def tearDown(self):
        fusion._flashinfer_allreduce_unavailable = self._saved

    def _initialize(self, manager, one_clique, **kw):
        fake_comm = _FakeFlashInferComm()
        create = MagicMock(side_effect=fake_comm.create_allreduce_fusion_workspace)
        clique = MagicMock(return_value=one_clique)
        with (
            patch.object(fusion, "_flashinfer_comm", fake_comm),
            patch.object(fusion, "_create_allreduce_fusion_workspace", create),
            patch.object(
                fusion, "_preflight_check_workspace_memory", return_value=True
            ),
            patch.object(
                fusion, "in_the_same_node_as", return_value=[True] * 4 + [False] * 4
            ),
            patch.object(fusion, "is_one_nvlink_clique", clique),
            patch.object(torch.cuda, "current_device", return_value=0),
        ):
            manager.initialize(
                world_size=8,
                rank=0,
                max_token_num=8,
                hidden_dim=4096,
                backend="mnnvl",
                group=MagicMock(),
                **kw,
            )
        return create, clique

    def test_declines_when_not_one_clique(self):
        manager = fusion.FlashInferWorkspaceManager()
        with self.assertLogs(fusion.logger, level="WARNING") as logs:
            create, _ = self._initialize(manager, one_clique=False)
        create.assert_not_called()
        self.assertFalse(manager.initialized)
        self.assertTrue(fusion.is_flashinfer_allreduce_unavailable())
        self.assertIn("NVLink clique", "\n".join(logs.output))

    def test_proceeds_when_one_clique(self):
        manager = fusion.FlashInferWorkspaceManager()
        create, _ = self._initialize(manager, one_clique=True)
        create.assert_called_once()
        self.assertTrue(manager.initialized)


class _SizedWorkspace(_FakeWorkspace):
    def __init__(self, backend, world_size, max_tokens, hidden_dim, dtype):
        super().__init__(backend, world_size, dtype=dtype)
        self._max_tokens, self._hidden_dim = max_tokens, hidden_dim

    def is_buffer_size_sufficient(self, *, num_tokens, hidden_dim, dtype=None, **_kw):
        return num_tokens <= self._max_tokens and hidden_dim <= self._hidden_dim


def _coord():
    return MagicMock(device_group=object(), cpu_group=object())


def _pair_groups(attn, moe):
    return lambda *, use_attn_tp_group: attn if use_attn_tp_group else moe


def _node_mask(node_ids):
    return lambda source_rank=0: [n == node_ids[source_rank] for n in node_ids]


def _same_node_map(attn_c, attn_mask, moe_mask):
    def _lookup(pg, source_rank=0):
        spec = attn_mask if pg is attn_c.cpu_group else moe_mask
        return spec(source_rank) if callable(spec) else spec

    return _lookup


def _gloo_tp12_dp3_worker(rank: int, init_file: str) -> None:
    """Real Gloo subgroup worker for heterogeneous TP12/DP3 retry & reuse."""
    dist.init_process_group(
        backend="gloo",
        init_method=Path(init_file).as_uri(),
        rank=rank,
        world_size=6,
        timeout=datetime.timedelta(seconds=30),
    )
    try:
        subgroups = [
            dist.new_group(ranks=r, backend="gloo") for r in ([0, 1], [2, 3], [4, 5])
        ]
        sg_idx = rank // 2
        attn_pg = subgroups[sg_idx]
        moe_pg = dist.group.WORLD
        attn_c = SimpleNamespace(
            device_group=f"attn_{sg_idx}", cpu_group=attn_pg, world_size=4
        )
        moe_c = SimpleNamespace(device_group="moe", cpu_group=moe_pg, world_size=12)
        groups = _pair_groups((4, rank % 2, attn_c), (12, rank, moe_c))
        attn_spec = _node_mask([0, 0, 1, 1]) if sg_idx == 1 else [True] * 4
        sn = _same_node_map(attn_c, attn_spec, _node_mask([0] * 6 + [1] * 6))
        free_mib = [2048]
        created = []
        cr = _ws_factory(created)
        sargs = dict(
            flashinfer_allreduce_fusion_backend="mnnvl",
            tp_size=12,
            attn_dp_size=3,
            nnodes=2,
        )
        with (
            _confidential_compute(True),
            get_context().override_server_args(**sargs),
            get_parallel().override(tp_group=moe_c),
            override_platform(is_sm100=True, device_sm=103),
            patch.object(fusion, "is_flashinfer_available", return_value=True),
            patch.object(
                fusion,
                "resolve_flashinfer_allreduce_fusion_backend",
                return_value="mnnvl",
            ),
            patch.object(fusion, "_flashinfer_comm", _FakeFlashInferComm()),
            patch.object(fusion, "_TorchDistBackend", MagicMock()),
            patch.object(fusion, "_create_allreduce_fusion_workspace", cr),
            patch.object(fusion, "in_the_same_node_as", sn),
            patch.object(fusion, "resolve_fusion_group", groups),
            patch.object(fusion, "is_one_nvlink_clique", return_value=True),
            patch.object(torch.cuda, "current_device", return_value=0),
            patch.object(
                torch.cuda, "mem_get_info", side_effect=lambda: (free_mib[0] << 20, 0)
            ),
        ):
            unavail = fusion.is_flashinfer_allreduce_unavailable
            # 1) Rank 0 OOMs on enlarged 16384 Attn -> all 6 ranks fall back to base 2048.
            fusion.cleanup_flashinfer_workspace()
            fusion._flashinfer_allreduce_unavailable = False
            free_mib[0] = 200 if rank == 0 else 2048
            fusion.pre_initialize_workspaces(
                2048, 2560, torch.bfloat16, prefill_token_budget=16384
            )
            got1 = [c.kwargs["max_token_num"] for c in cr.call_args_list]
            assert got1 == [2048, 2048] and not unavail(), (rank, got1, unavail())

            # 2) Repeated warmup: middle subgroup reuses 2048 while outer subgroups retry;
            #    sub0 falls back to 2048 (rank 0=200 MiB) and sub2 enlarges to 16384.
            fusion.pre_initialize_workspaces(
                2048, 2560, torch.bfloat16, prefill_token_budget=16384
            )
            assert not unavail(), (rank, unavail())
            expected_calls = 2 if sg_idx == 1 else 3
            assert cr.call_count == expected_calls, (
                rank,
                cr.call_count,
                expected_calls,
            )

            # 3) Third warmup: middle (2048) and sub2 (16384) BOTH reuse while rank 0 hits
            #    base OOM (30 MiB) -> reusing subgroups still join TP vote and clean up.
            if rank == 0:
                free_mib[0] = 30
            fusion.pre_initialize_workspaces(
                2048, 2560, torch.bfloat16, prefill_token_budget=16384
            )
            assert unavail(), (rank, "expected unavailable after rank 0 OOM")
            assert all(ws.destroyed for ws in created), (rank, "live workspace leaked")

            # 4) Fresh base OOM on rank 5 only -> joint preflight fails globally, 0 allocs.
            fusion.cleanup_flashinfer_workspace()
            fusion._flashinfer_allreduce_unavailable = False
            created.clear()
            cr.reset_mock()
            free_mib[0] = 30 if rank == 5 else 2048
            fusion.pre_initialize_workspaces(
                2048, 2560, torch.bfloat16, prefill_token_budget=16384
            )
            assert unavail() and cr.call_count == 0, (rank, cr.call_count, unavail())

            # 5) Subgroup-0 initialize() node probe fails with SameNodeProbeError ->
            #    failing subgroup marks unavailable and joins TP vote so peers clean up.
            from sglang.srt.distributed import parallel_state

            fusion.cleanup_flashinfer_workspace()
            fusion._flashinfer_allreduce_unavailable = False
            created.clear()
            free_mib[0] = 2048

            def _sn_sub0_probe_fail(pg, source_rank=0):
                if pg is attn_c.cpu_group and sg_idx == 0:
                    raise parallel_state.SameNodeProbeError("No space left on device")
                return sn(pg, source_rank=source_rank)

            with patch.object(fusion, "in_the_same_node_as", _sn_sub0_probe_fail):
                fusion.pre_initialize_workspaces(
                    2048, 2560, torch.bfloat16, prefill_token_budget=16384
                )
            assert unavail() and all(ws.destroyed for ws in created), (
                rank,
                unavail(),
                len(created),
            )

        # 6) Real in_the_same_node_as: if the second host is out of /dev/shm inodes,
        #    its probe source broadcasts the error so every rank raises SameNodeProbeError
        #    together and _resolve_group_nnodes falls back to parallel_nnodes.
        if sg_idx == 0:
            from sglang.srt.distributed import parallel_state

            events = []

            class _FakeShm:
                def __init__(self, *, name, create=False, size=0):
                    if create:
                        if rank == 1:
                            events.append("create_fail")
                            raise OSError("No space left on device")
                        events.append("create")
                        self.name = name
                        self.buf = bytearray(size)
                    else:
                        events.append("open")
                        raise FileNotFoundError(name)

                def close(self):
                    pass

                def unlink(self):
                    pass

            with (
                get_context().override_server_args(
                    tp_size=12, attn_dp_size=3, nnodes=2
                ),
                patch.object(parallel_state.shared_memory, "SharedMemory", _FakeShm),
            ):
                try:
                    parallel_state.in_the_same_node_as(attn_pg, source_rank=1)
                    raise AssertionError("expected SameNodeProbeError on /dev/shm fail")
                except parallel_state.SameNodeProbeError as exc:
                    assert "No space left on device" in str(exc), (rank, exc)
                events.clear()
                nn = fusion._resolve_group_nnodes(2, attn_pg)
            expected_events = ["create"] if rank == 0 else ["open", "create_fail"]
            assert nn == 2 and events == expected_events, (rank, nn, events)
    finally:
        fusion.cleanup_flashinfer_workspace()
        fusion._flashinfer_allreduce_unavailable = False
        dist.destroy_process_group()


def _ws_factory(created=None, on_create=None):
    def _make(**kw):
        if on_create:
            on_create(kw)
        ws = _SizedWorkspace(
            kw["backend"],
            kw["world_size"],
            kw["max_token_num"],
            kw["hidden_dim"],
            kw["dtype"],
        )
        if created is not None:
            created.append(ws)
        return ws

    return MagicMock(side_effect=_make)


class TestMnnvlPrefillSizingAndHardening(CustomTestCase):
    """MNNVL workspace sizing, preflight math, fallback, tempdir, and shared-group."""

    def setUp(self):
        super().setUp()
        self.enterContext(_confidential_compute(False))
        self._saved_unavail = fusion._flashinfer_allreduce_unavailable
        self._reset()

    def tearDown(self):
        self._reset()
        fusion._flashinfer_allreduce_unavailable = self._saved_unavail
        super().tearDown()

    def _reset(self):
        fusion.cleanup_flashinfer_workspace()
        fusion._flashinfer_allreduce_unavailable = False

    def _pre_init(self, budget=16384, moe=None):
        kw = dict(prefill_token_budget=budget, moe_prefill_token_budget=moe)
        fusion.pre_initialize_workspaces(2048, 2560, torch.bfloat16, **kw)

    @contextlib.contextmanager
    def _env(self, create, groups, sn, **opts):
        def _p(obj, attr, val):
            kw = {"side_effect": val} if callable(val) else {"return_value": val}
            return patch.object(obj, attr, **kw)

        tp, nnodes, dp = opts.get("tp", 4), opts.get("nnodes", 1), opts.get("dp", 1)
        pf, sync, free = opts.get("pf", True), opts.get("sync"), opts.get("free")
        ar, dist_init = opts.get("ar"), opts.get("dist_init")
        sargs = dict(
            flashinfer_allreduce_fusion_backend="mnnvl",
            tp_size=tp,
            attn_dp_size=dp,
            nnodes=nnodes,
        )
        cms = [
            get_context().override_server_args(**sargs),
            override_platform(is_sm100=True, device_sm=103),
            _p(fusion, "is_flashinfer_available", True),
            patch.object(fusion, "_flashinfer_comm", _FakeFlashInferComm()),
            _p(fusion, "_TorchDistBackend", MagicMock()),
            patch.object(fusion, "_create_allreduce_fusion_workspace", create),
            _p(fusion, "in_the_same_node_as", sn),
            _p(fusion, "resolve_fusion_group", groups),
            _p(fusion, "_sync_allreduce_unavailable_across_tp", sync)
            if sync
            else patch.object(fusion, "_sync_allreduce_unavailable_across_tp"),
            _p(fusion, "_preflight_check_workspace_memory", pf)
            if pf is not None
            else _p(fusion, "resolve_flashinfer_allreduce_fusion_backend", "mnnvl"),
        ]
        if opts.get("cc"):
            cms.insert(0, _confidential_compute(True))
        if nnodes > 1:
            cms += [
                _p(fusion, "is_one_nvlink_clique", True),
                _p(torch.cuda, "current_device", 0),
            ]
        if free is not None:
            v = free if callable(free) else (free, 0)
            cms += [
                _p(torch.cuda, "mem_get_info", v),
                _p(torch.distributed, "get_rank", 0),
            ]
        if ar is not None or free is not None:
            cms.append(
                _p(torch.distributed, "all_reduce", ar)
                if ar
                else patch.object(torch.distributed, "all_reduce")
            )
        if dist_init is not None:
            cms.append(_p(torch.distributed, "is_initialized", dist_init))
        with contextlib.ExitStack() as st:
            for cm in cms:
                st.enter_context(cm)
            yield

    def test_resolve_max_token_num_and_preflight_sizes(self):
        fn, bf16 = fusion.resolve_flashinfer_allreduce_max_token_num, torch.bfloat16
        for be, dt, b, exp in [
            ("auto", bf16, 16640, 16640),
            ("auto", bf16, 4352, 4352),
            ("auto", torch.float32, 16640, 8601),
            ("auto", torch.float8_e4m3fn, 20000, 20000),
            ("trtllm", bf16, 16640, 2048),
        ]:
            sargs = dict(flashinfer_allreduce_fusion_backend=be, tp_size=4, nnodes=1)
            with (
                get_context().override_server_args(**sargs),
                override_platform(is_sm100=True, device_sm=103),
            ):
                self.assertEqual(fn(2048, 2560, dt, prefill_token_budget=b), exp)
        kw = dict(backend="mnnvl", world_size=4, nnodes=1, prefill_token_budget=16640)
        for sm in (90, 0):
            with override_platform(is_sm100=False, is_sm90=(sm == 90), device_sm=sm):
                self.assertEqual(fn(2048, 2560, bf16, **kw), 2048)

        sz = fusion._flashinfer_mnnvl_workspace_allocation_sizes
        e2s, m1 = 3 * 2 * 16640 * 2560 * 2 + (1 << 21), 3 * (1 << 20) + (1 << 21)
        for args, exp in [
            ((None, None, 4, 16640, 2560, bf16, False), [e2s]),
            ((None, None, 2, 3, 8, bf16, False, True), [3 * 96 + (1 << 21)]),
            ((None, None, 8, 100, 1024, bf16, False, None), [m1]),
        ]:
            self.assertEqual(sz(*args), exp)
        drv, prop = MagicMock(), MagicMock(requestedHandleTypes=1)
        drv.CUresult.CUDA_SUCCESS = 0
        drv.cuMemGetAllocationGranularity.return_value = (0, 2 << 20)
        drv.cuMulticastGetGranularity.return_value = (0, 32 << 20)
        self.assertEqual(sz(drv, prop, 4, 16384, 2560, bf16, True), [512 << 20])

    def test_enlarged_oom_fallback_high_water_and_short_tempdir(self):
        fake_comm, bf16, probed = _FakeFlashInferComm(), torch.bfloat16, []
        unavail = fusion.is_flashinfer_allreduce_unavailable

        def run_init(mgr, tokens, hidden, be, pf, cr, fb=None):
            with (
                patch.object(fusion, "_flashinfer_comm", fake_comm),
                patch.object(fusion, "_create_allreduce_fusion_workspace", cr),
                patch.object(
                    fusion, "_preflight_check_workspace_memory", side_effect=pf
                ),
                patch.object(fusion, "in_the_same_node_as", return_value=[True] * 4),
            ):
                a = (
                    4,
                    0,
                    tokens,
                    hidden,
                    be,
                    None,
                    False,
                    bf16,
                    None,
                    None,
                    MagicMock(),
                    fb,
                )
                mgr.initialize(*a)

        def pf_fb(**kw):
            probed.append((kw["max_token_num"], kw["hidden_dim"]))
            return kw["max_token_num"] <= 2048

        for pf, exp_t, exp_u in [
            (pf_fb, 2048, False),
            (lambda **kw: False, None, True),
        ]:
            self._reset()
            mgr = fusion.FlashInferWorkspaceManager()
            run_init(mgr, 16640, 2560, "mnnvl", pf, _ws_factory(), fb=2048)
            self.assertEqual((mgr.max_token_num, unavail()), (exp_t, exp_u))
        self.assertEqual(probed, [(16640, 2560), (2048, 2560)])

        self._reset()
        pf_calls, obs_tmp, mgr = [], [], fusion.FlashInferWorkspaceManager()
        mgr._max_token_num_seen, mgr._max_hidden_dim_seen = 4096, 2560
        saved = tempfile.tempdir
        try:
            tempfile.tempdir = "/a" * 45
            cr = _ws_factory(
                on_create=lambda kw: obs_tmp.append((kw["backend"], tempfile.tempdir))
            )
            sargs = dict(flashinfer_allreduce_fusion_backend="auto", nnodes=1)

            def pf_rec(**kw):
                pf_calls.append(kw)
                return True

            with (
                get_context().override_server_args(**sargs),
                override_platform(is_sm100=False, is_sm90=True),
            ):
                run_init(mgr, 2048, 4096, "auto", pf_rec, cr)
            got = (pf_calls[0]["max_token_num"], pf_calls[0]["hidden_dim"], obs_tmp)
            self.assertEqual(got, (4096, 4096, [("trtllm", "/tmp")]))

            tempfile.tempdir = saved
            with tempfile.TemporaryDirectory() as base_tmp:
                long_dir = os.path.join(base_tmp, "a" * 40, "b" * 40)
                os.makedirs(long_dir)
                tempfile.tempdir = None
                with patch.dict(os.environ, {"TMPDIR": long_dir}):
                    with fusion._short_af_unix_tempdir(4):
                        self.assertEqual(tempfile.tempdir, "/tmp")
                    with self.assertRaises(RuntimeError):
                        with fusion._short_af_unix_tempdir(4):
                            raise RuntimeError("boom")
                    self.assertIsNone(tempfile.tempdir)
                    self.assertTrue(fusion._TEMPDIR_LOCK.acquire(blocking=False))
                    fusion._TEMPDIR_LOCK.release()
            tempfile.tempdir = "/a" * 45
            with (
                patch.object(os, "access", return_value=False),
                self.assertLogs(fusion.logger, level="WARNING") as logs,
            ):
                with fusion._short_af_unix_tempdir(4):
                    self.assertEqual(tempfile.tempdir, "/a" * 45)
            self.assertIn("AF_UNIX", "\n".join(logs.output))
        finally:
            tempfile.tempdir = saved

    def test_shared_group_dedup_transition_and_per_group_nnodes(self):
        shared_c, moe_c = _coord(), _coord()
        create, bufs = _ws_factory(), get_resources().buffers
        ak, mk = fusion._ATTN_WORKSPACE_BUFFER_KEY, fusion._MOE_WORKSPACE_BUFFER_KEY
        with self._env(create, (4, 0, shared_c), [True] * 4):
            self._pre_init(16640)
        self.assertEqual(create.call_count, 1)
        self.assertIsNot(bufs[ak], bufs[mk])
        shared_ws = bufs[ak].workspace
        self.assertIs(shared_ws, bufs[mk].workspace)
        with self._env(
            create, _pair_groups((4, 0, shared_c), (2, 0, moe_c)), [True] * 2
        ):
            self._pre_init(16640)
        moe_ws = bufs[mk].workspace
        self.assertEqual((create.call_count, shared_ws.destroyed), (2, False))
        self.assertIsNot(moe_ws, shared_ws)
        fusion.cleanup_flashinfer_workspace()
        self.assertTrue(shared_ws.destroyed and moe_ws.destroyed)
        self.assertNotIn(fusion._GROUP_WORKSPACES_BUFFER_KEY, bufs)
        with self._env(create, (4, 0, shared_c), [True] * 4, pf=False):
            self._pre_init(16640)
        self.assertTrue(ak not in bufs and mk not in bufs)

        self._reset()
        cr2, g16 = _ws_factory(), _pair_groups((4, 0, shared_c), (16, 0, moe_c))
        sn4 = _same_node_map(
            shared_c,
            [True] * 4,
            _node_mask([0] * 4 + [1] * 4 + [2] * 4 + [3] * 4),
        )
        with self._env(cr2, g16, sn4, tp=16, nnodes=4):
            self._pre_init(16640)
        tokens = [c.kwargs["max_token_num"] for c in cr2.call_args_list]
        self.assertEqual(tokens, [2048, 16640])

        # Uneven 2+6 split across two nodes of a 4x6-GPU cluster counts 2 distinct nodes
        # (hitting the SM103 TP8 2-node entry) rather than ceil(8/2)=4.
        self._reset()
        uneven_c = _coord()
        sn_2_6 = _same_node_map(
            uneven_c, _node_mask([0, 0, 1, 1, 1, 1, 1, 1]), [True] * 8
        )
        with (
            get_context().override_server_args(tp_size=24, nnodes=4),
            patch.object(fusion, "in_the_same_node_as", sn_2_6),
        ):
            self.assertEqual(fusion._resolve_group_nnodes(8, uneven_c.cpu_group), 2)
        cr3, g24 = _ws_factory(), _pair_groups((8, 0, uneven_c), (24, 0, moe_c))
        sn24 = _same_node_map(
            uneven_c,
            _node_mask([0, 0, 1, 1, 1, 1, 1, 1]),
            _node_mask([0] * 6 + [1] * 6 + [2] * 6 + [3] * 6),
        )
        with self._env(cr3, g24, sn24, tp=24, dp=3, nnodes=4):
            self._pre_init(4096)
        tokens24 = [c.kwargs["max_token_num"] for c in cr3.call_args_list]
        self.assertEqual(tokens24, [2048, 4096])

        def min_ar(t, op=None, group=None):
            t.fill_(min(int(t.item()), 4096))

        with (
            patch.object(torch.distributed, "is_initialized", return_value=True),
            patch.object(torch.distributed, "all_reduce", side_effect=min_ar) as ar,
        ):
            synced = fusion._sync_max_token_num_across_group(16640, MagicMock())
        self.assertEqual(synced, 4096)
        ar.assert_called_once()

    def test_base_runner_token_budgets_and_draft_guard(self):
        from sglang.srt.model_executor.runner import base_runner

        r1 = base_runner._resolve_flashinfer_allreduce_prefill_token_budget
        r2 = base_runner._resolve_flashinfer_allreduce_token_budgets
        BaseRunner = base_runner.BaseRunner
        keys = (
            "disaggregation_mode chunked_prefill_size enable_mixed_chunk "
            "max_running_requests speculative_num_draft_tokens attn_dp_size "
            "pp_size enable_dynamic_chunking max_prefill_tokens"
        ).split()
        rows = [
            (("null", 4096, True, 2048, None, 1, 1, False, 16384), (4096, 4096)),
            (("null", 4096, True, 2048, 4, 1, 1, False, 16384), (8192, 8192)),
            (("null", 16384, False, 256, None, 1, 1, False, 16384), (16384, 16384)),
            (("prefill", 4096, True, 2048, 4, 1, 1, False, 16384), (4096, 4096)),
            (("decode", None, False, 1024, 4, 1, 1, False, 16384), (4096, 4096)),
            (("null", -1, False, None, None, 1, 1, False, 0), (2048, 2048)),
            (("null", 8192, False, None, None, 1, 2, True, 8192), (10240, 10240)),
            (("null", 8192, False, None, None, 1, 1, True, 8192), (8192, 8192)),
            (("null", 4096, True, 2048, None, 2, 1, False, 16384), (4096, 8192)),
            (("decode", None, False, 4096, None, 2, 1, False, 16384), (2048, 4096)),
            (("decode", None, False, 256, None, 2, 1, False, 16384), (2048, 2048)),
        ]
        for vals, exp in rows:
            kw = {k: v for k, v in zip(keys, vals) if v is not None or k != keys[1]}
            kw["tp_size"] = 8 if kw["attn_dp_size"] > 1 else 1
            with get_context().override_server_args(**kw):
                self.assertEqual((r2(2048), r1(2048)), (exp, exp[0]))

        class _Stub(BaseRunner):
            can_run_graph = execute = load_batch = lambda self, *a, **k: None

        runner = object.__new__(_Stub)
        cfg = MagicMock(hidden_size=2560)
        runner.model_runner = MagicMock(
            is_draft_worker=True, dtype=torch.bfloat16, model_config=cfg
        )
        sargs = dict(
            flashinfer_allreduce_fusion_backend="mnnvl",
            tp_size=8,
            attn_dp_size=2,
            chunked_prefill_size=4096,
            enable_mixed_chunk=True,
            max_running_requests=2048,
        )
        with (
            get_context().override_server_args(**sargs),
            patch.object(fusion, "pre_initialize_workspaces") as pi,
        ):
            runner._pre_initialize_flashinfer_allreduce_workspace()
            pi.assert_not_called()
            runner.model_runner.is_draft_worker = False
            runner._pre_initialize_flashinfer_allreduce_workspace()
            kw = pi.call_args.kwargs
            self.assertEqual(
                (kw["prefill_token_budget"], kw["moe_prefill_token_budget"]),
                (4096, 8192),
            )

    def test_live_workspace_no_resize_and_single_role_lookup(self):
        target_c, draft_c = _coord(), _coord()
        create, bufs = _ws_factory(), get_resources().buffers
        ak = fusion._ATTN_WORKSPACE_BUFFER_KEY
        ensure = fusion.ensure_workspace_initialized
        kw = dict(dtype=torch.bfloat16, token_num=64, allow_resize=False)
        with self._env(create, (4, 0, target_c), [True] * 4):
            self._pre_init(16384)
            ws = bufs[ak].workspace
            self.assertFalse(ensure(2048, 4096, **kw))
            self.assertEqual((create.call_count, ws.destroyed), (1, False))
            reads = []

            class _CountDict(dict):
                def get(self, k, d=None):
                    if k == ak:
                        reads.append(k)
                    return super().get(k, d)

            with get_resources().override(buffers=_CountDict(bufs)):
                self.assertTrue(ensure(2048, 2560, **kw))
            self.assertEqual(len(reads), 1)
            with patch.object(
                fusion, "resolve_fusion_group", return_value=(2, 0, draft_c)
            ):
                self.assertFalse(ensure(2048, 2560, **kw))
            self.assertIs(bufs[ak].workspace, ws)

    def test_distinct_groups_joint_preflight_fallback_and_repeated_base_reuse(self):
        moe_c, attn_c = _coord(), _coord()
        unavail = fusion.is_flashinfer_allreduce_unavailable
        split = _pair_groups((4, 0, attn_c), (8, 0, moe_c))
        sn = _same_node_map(attn_c, [True] * 4, [True] * 8)

        def record_vote(f, op=None, group=None):
            voted.append(group)

        for free_mib, budgets, exp, exp_u in [
            (600, (16384, None), [(8, 16384), (4, 2048)], False),
            (2048, (4096, 8192), [(8, 8192), (4, 4096)], False),
            (250, (4096, 8192), [(8, 2048), (4, 4096)], False),
            (520, (16384, None), [(8, 2048), (4, 2048)], False),
            (100, (16384, None), [], True),
        ]:
            self._reset()
            voted, cr = [], _ws_factory()
            ek = dict(tp=8, pf=None, cc=True, free=free_mib << 20, ar=record_vote)
            with self._env(cr, split, sn, **ek):
                self._pre_init(*budgets)
            got = [
                (c.kwargs["world_size"], c.kwargs["max_token_num"])
                for c in cr.call_args_list
            ]
            self.assertEqual((got, unavail()), (exp, exp_u))
            self.assertTrue(moe_c.cpu_group in voted and attn_c.cpu_group in voted)

        self._reset()
        created = []

        def fail_2nd(_kw):
            if len(created) == 1:
                raise RuntimeError("boom")

        with self._env(_ws_factory(created, fail_2nd), split, sn, tp=8):
            self._pre_init(16384)
        self.assertTrue(unavail() and created[0].destroyed)

        # Repeated warmup after base fallback (200 MiB -> 76 MiB free) reuses live pair.
        self._reset()
        live, reused = [0], []

        def track(kw):
            live[0] += 62 if kw["max_token_num"] == 2048 else 482

        cr = _ws_factory(reused, track)
        ek = dict(tp=8, pf=None, cc=True, free=lambda: ((200 - live[0]) << 20, 0))
        with self._env(cr, split, sn, **ek):
            self._pre_init(16384)
            self.assertEqual((cr.call_count, live[0]), (2, 124))
            self._pre_init(16384)
        self.assertEqual((cr.call_count, unavail()), (2, False))
        self.assertTrue(all(not ws.destroyed for ws in reused))

    def test_tp12_dp3_lockstep_retry_and_repeated_warmup_sync(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            init_file = os.path.join(tmp_dir, "gloo_init")
            mp.spawn(_gloo_tp12_dp3_worker, args=(init_file,), nprocs=6, join=True)


if __name__ == "__main__":
    unittest.main()
