import contextlib
import os
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import torch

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


class TestMnnvlPrefillSizingAndHardening(CustomTestCase):
    """MNNVL workspace sizing, preflight math, fallback, tempdir, and shared-group."""

    def setUp(self):
        super().setUp()
        self.enterContext(_confidential_compute(False))
        self._saved_unavailable = fusion._flashinfer_allreduce_unavailable
        fusion._flashinfer_allreduce_unavailable = False
        fusion.cleanup_flashinfer_workspace()

    def tearDown(self):
        fusion.cleanup_flashinfer_workspace()
        fusion._flashinfer_allreduce_unavailable = self._saved_unavailable
        super().tearDown()

    def test_resolve_mnnvl_max_token_num_covers_prefill_via_runtime_context(self):
        with (
            get_context().override_server_args(
                flashinfer_allreduce_fusion_backend="auto",
                tp_size=4,
                nnodes=1,
            ),
            override_platform(is_sm100=True, device_sm=103),
        ):
            # 84 MiB / (2560 * 2 B) = 17,203 tokens -> covers 16,640 mixed prefill.
            self.assertEqual(
                fusion.resolve_flashinfer_allreduce_max_token_num(
                    base_max_token_num=2048,
                    hidden_dim=2560,
                    dtype=torch.bfloat16,
                    prefill_token_budget=16640,
                ),
                16640,
            )
            # Bounded by smaller prefill budget when chunked_prefill_size is small.
            self.assertEqual(
                fusion.resolve_flashinfer_allreduce_max_token_num(
                    base_max_token_num=2048,
                    hidden_dim=2560,
                    dtype=torch.bfloat16,
                    prefill_token_budget=4352,
                ),
                4352,
            )
            # Respects dtype.itemsize: fp32 -> 84 MiB / (2560 * 4) = 8,601 tokens.
            self.assertEqual(
                fusion.resolve_flashinfer_allreduce_max_token_num(
                    base_max_token_num=2048,
                    hidden_dim=2560,
                    dtype=torch.float32,
                    prefill_token_budget=16640,
                ),
                8601,
            )
            # FP8 (itemsize=1): 84 MiB / (2560 * 1) = 34,406 tokens.
            self.assertEqual(
                fusion.resolve_flashinfer_allreduce_max_token_num(
                    base_max_token_num=2048,
                    hidden_dim=2560,
                    dtype=torch.float8_e4m3fn,
                    prefill_token_budget=20000,
                ),
                20000,
            )

        # Non-MNNVL backends keep the base cap.
        with (
            get_context().override_server_args(
                flashinfer_allreduce_fusion_backend="trtllm",
                tp_size=4,
                nnodes=1,
            ),
            override_platform(is_sm100=True, device_sm=103),
        ):
            self.assertEqual(
                fusion.resolve_flashinfer_allreduce_max_token_num(
                    base_max_token_num=2048,
                    hidden_dim=2560,
                    dtype=torch.bfloat16,
                    prefill_token_budget=16640,
                ),
                2048,
            )

        # SM90 and unavailable SM keep the base cap.
        for sm in (90, 0):
            with (
                self.subTest(device_sm=sm),
                override_platform(is_sm100=False, is_sm90=(sm == 90), device_sm=sm),
            ):
                self.assertEqual(
                    fusion.resolve_flashinfer_allreduce_max_token_num(
                        base_max_token_num=2048,
                        hidden_dim=2560,
                        dtype=torch.bfloat16,
                        backend="mnnvl",
                        world_size=4,
                        nnodes=1,
                        prefill_token_budget=16640,
                    ),
                    2048,
                )

    def test_mnnvl_preflight_allocation_size_twoshot_oneshot_and_threshold(self):
        # 16,640 * 2560 * 2 B = 81.25 MiB -> 2-shot = 162.5 MiB -> 3x = 487.5 MiB.
        sizes_tp4 = fusion._flashinfer_mnnvl_workspace_allocation_sizes(
            cuda_driver=None,
            prop=None,
            world_size=4,
            max_token_num=16640,
            hidden_dim=2560,
            dtype=torch.bfloat16,
            use_symm_device_memory=False,
        )
        sizes_tp8 = fusion._flashinfer_mnnvl_workspace_allocation_sizes(
            cuda_driver=None,
            prop=None,
            world_size=8,
            max_token_num=16640,
            hidden_dim=2560,
            dtype=torch.bfloat16,
            use_symm_device_memory=False,
        )
        expected = 3 * 2 * 16640 * 2560 * 2 + (1 << 21)
        self.assertEqual(sizes_tp4, [expected])
        self.assertEqual(sizes_tp8, [expected])

        # use_oneshot=True sizes strictly by ceil_align(oneshot_bytes, 32), not
        # max(oneshot_bytes, twoshot_bytes). For ws=2, T=3, H=8, bf16:
        # oneshot_bytes=96 (< twoshot_bytes=128).
        oneshot_sizes = fusion._flashinfer_mnnvl_workspace_allocation_sizes(
            cuda_driver=None,
            prop=None,
            world_size=2,
            max_token_num=3,
            hidden_dim=8,
            dtype=torch.bfloat16,
            use_symm_device_memory=False,
            use_oneshot=True,
        )
        self.assertEqual(oneshot_sizes, [3 * 96 + (1 << 21)])

        # Auto-oneshot threshold is 1 MiB (matching FlashInfer 0.7.5.post1):
        # ws=8, H=1024, bf16 -> denom=16384 -> oneshot_tokens=min(64, 100)=64
        # -> oneshot_bytes=1 MiB (> twoshot_bytes=425,984).
        threshold_sizes = fusion._flashinfer_mnnvl_workspace_allocation_sizes(
            cuda_driver=None,
            prop=None,
            world_size=8,
            max_token_num=100,
            hidden_dim=1024,
            dtype=torch.bfloat16,
            use_symm_device_memory=False,
            use_oneshot=None,
        )
        self.assertEqual(threshold_sizes, [3 * (1 << 20) + (1 << 21)])

    def test_mnnvl_preflight_symm_device_memory_rounds_480mib_with_signal_pad(self):
        # 16,384 tokens * 2560 * 2 B = 80 MiB -> 2-shot = 160 MiB -> 3x = 480 MiB.
        # 480 MiB is an exact multiple of 2 MiB and 32 MiB; SymmDeviceMemory adds
        # SIGNAL_PAD_SIZE=2048 so VMM/multicast alignment rounds up to 512 MiB.
        alloc_gran = 2 * (1 << 20)
        mc_gran = 32 * (1 << 20)
        cuda_driver = MagicMock()
        cuda_driver.CUresult.CUDA_SUCCESS = 0
        cuda_driver.cuMemGetAllocationGranularity.return_value = (0, alloc_gran)
        cuda_driver.cuMulticastGetGranularity.return_value = (0, mc_gran)
        prop = MagicMock()
        prop.requestedHandleTypes = 1

        sizes = fusion._flashinfer_mnnvl_workspace_allocation_sizes(
            cuda_driver=cuda_driver,
            prop=prop,
            world_size=4,
            max_token_num=16384,
            hidden_dim=2560,
            dtype=torch.bfloat16,
            use_symm_device_memory=True,
        )
        self.assertEqual(sizes, [512 * (1 << 20)])

    def test_enlarged_preflight_oom_falls_back_to_base_max_token_num(self):
        fake_comm = _FakeFlashInferComm()
        create = MagicMock(side_effect=fake_comm.create_allreduce_fusion_workspace)
        probed_tokens = []

        def fake_preflight(**kwargs):
            probed_tokens.append((kwargs["max_token_num"], kwargs["hidden_dim"]))
            return kwargs["max_token_num"] <= 2048

        manager = fusion.FlashInferWorkspaceManager()
        with (
            patch.object(fusion, "_flashinfer_comm", fake_comm),
            patch.object(fusion, "_create_allreduce_fusion_workspace", create),
            patch.object(
                fusion, "_preflight_check_workspace_memory", side_effect=fake_preflight
            ),
            patch.object(fusion, "in_the_same_node_as", return_value=[True] * 4),
        ):
            manager.initialize(
                world_size=4,
                rank=0,
                max_token_num=16640,
                hidden_dim=2560,
                backend="mnnvl",
                dtype=torch.bfloat16,
                cpu_group=MagicMock(),
                fallback_max_token_num=2048,
            )

        self.assertEqual(probed_tokens, [(16640, 2560), (2048, 2560)])
        create.assert_called_once()
        self.assertEqual(create.call_args.kwargs["max_token_num"], 2048)
        self.assertTrue(manager.initialized)
        self.assertEqual(manager.max_token_num, 2048)
        self.assertEqual(manager._max_token_num_seen, 2048)
        self.assertFalse(fusion.is_flashinfer_allreduce_unavailable())

        # If fallback also fails preflight, fusion is permanently marked unavailable.
        manager2 = fusion.FlashInferWorkspaceManager()
        create2 = MagicMock(side_effect=fake_comm.create_allreduce_fusion_workspace)
        with (
            patch.object(fusion, "_flashinfer_comm", fake_comm),
            patch.object(fusion, "_create_allreduce_fusion_workspace", create2),
            patch.object(
                fusion, "_preflight_check_workspace_memory", return_value=False
            ),
            patch.object(fusion, "in_the_same_node_as", return_value=[True] * 4),
        ):
            manager2.initialize(
                world_size=4,
                rank=0,
                max_token_num=16640,
                hidden_dim=2560,
                backend="mnnvl",
                dtype=torch.bfloat16,
                cpu_group=MagicMock(),
                fallback_max_token_num=2048,
            )
        create2.assert_not_called()
        self.assertFalse(manager2.initialized)
        self.assertTrue(fusion.is_flashinfer_allreduce_unavailable())

    def test_preflight_receives_high_water_dims_and_auto_trtllm_tempdir(self):
        fake_comm = _FakeFlashInferComm()
        preflight_calls = []
        observed_tempdir = []

        def fake_preflight(**kwargs):
            preflight_calls.append(kwargs)
            return True

        def fake_create(**kwargs):
            observed_tempdir.append((kwargs["backend"], tempfile.tempdir))
            return fake_comm.create_allreduce_fusion_workspace(**kwargs)

        manager = fusion.FlashInferWorkspaceManager()
        manager._max_token_num_seen = 4096
        manager._max_hidden_dim_seen = 2560
        saved_tempdir = tempfile.tempdir
        try:
            tempfile.tempdir = "/a" * 45
            with (
                get_context().override_server_args(
                    flashinfer_allreduce_fusion_backend="auto",
                    nnodes=1,
                ),
                override_platform(is_sm100=False, is_sm90=True),
                patch.object(fusion, "_flashinfer_comm", fake_comm),
                patch.object(
                    fusion,
                    "_create_allreduce_fusion_workspace",
                    side_effect=fake_create,
                ),
                patch.object(
                    fusion,
                    "_preflight_check_workspace_memory",
                    side_effect=fake_preflight,
                ),
                patch.object(fusion, "in_the_same_node_as", return_value=[True] * 4),
            ):
                manager.initialize(
                    world_size=4,
                    rank=0,
                    max_token_num=2048,
                    hidden_dim=4096,
                    backend="auto",
                    dtype=torch.bfloat16,
                    cpu_group=MagicMock(),
                )
        finally:
            tempfile.tempdir = saved_tempdir

        self.assertEqual(len(preflight_calls), 1)
        self.assertEqual(preflight_calls[0]["max_token_num"], 4096)
        self.assertEqual(preflight_calls[0]["hidden_dim"], 4096)
        self.assertEqual(preflight_calls[0]["backend"], "trtllm")
        self.assertEqual(observed_tempdir, [("trtllm", "/tmp")])

    def test_short_af_unix_tempdir_handles_none_exceptions_and_unwritable_tmp(self):
        saved = tempfile.tempdir
        try:
            # Restores None cleanly when TMPDIR resolves to a long real directory.
            with tempfile.TemporaryDirectory() as base_tmp:
                long_real_dir = os.path.join(base_tmp, "a" * 40, "b" * 40)
                os.makedirs(long_real_dir)
                tempfile.tempdir = None
                with patch.dict(os.environ, {"TMPDIR": long_real_dir}):
                    with fusion._short_af_unix_tempdir(world_size=4):
                        self.assertEqual(tempfile.tempdir, "/tmp")
                    self.assertIsNone(tempfile.tempdir)

                    # Restores tempfile.tempdir and releases lock on exception.
                    with self.assertRaises(RuntimeError):
                        with fusion._short_af_unix_tempdir(world_size=4):
                            self.assertEqual(tempfile.tempdir, "/tmp")
                            raise RuntimeError("boom")
                    self.assertIsNone(tempfile.tempdir)
                    self.assertTrue(fusion._TEMPDIR_LOCK.acquire(blocking=False))
                    fusion._TEMPDIR_LOCK.release()

            # Short path stays untouched.
            tempfile.tempdir = "/tmp"
            with fusion._short_af_unix_tempdir(world_size=4):
                self.assertEqual(tempfile.tempdir, "/tmp")
            self.assertEqual(tempfile.tempdir, "/tmp")

            # Unwritable /tmp logs a warning and preserves the original tempdir.
            long_dir = "/a" * 45
            tempfile.tempdir = long_dir
            with (
                patch.object(os, "access", return_value=False),
                self.assertLogs(fusion.logger, level="WARNING") as logs,
            ):
                with fusion._short_af_unix_tempdir(world_size=4):
                    self.assertEqual(tempfile.tempdir, long_dir)
            self.assertEqual(tempfile.tempdir, long_dir)
            self.assertIn("AF_UNIX", "\n".join(logs.output))
        finally:
            tempfile.tempdir = saved

    def test_shared_group_dedup_transition_and_failed_init_non_aliasing(self):
        shared_coord = MagicMock()
        shared_coord.device_group = object()
        shared_coord.cpu_group = object()
        moe_coord = MagicMock()
        moe_coord.device_group = object()
        moe_coord.cpu_group = object()

        fake_comm = _FakeFlashInferComm()
        create = MagicMock(side_effect=fake_comm.create_allreduce_fusion_workspace)
        buffers = get_resources().buffers

        with (
            get_context().override_server_args(
                flashinfer_allreduce_fusion_backend="mnnvl",
                tp_size=4,
                nnodes=1,
            ),
            override_platform(is_sm100=True, device_sm=103),
            patch.object(fusion, "is_flashinfer_available", return_value=True),
            patch.object(fusion, "_flashinfer_comm", fake_comm),
            patch.object(fusion, "_TorchDistBackend", return_value=MagicMock()),
            patch.object(fusion, "_create_allreduce_fusion_workspace", create),
            patch.object(
                fusion, "_preflight_check_workspace_memory", return_value=True
            ),
            patch.object(fusion, "in_the_same_node_as", return_value=[True] * 4),
            patch.object(fusion, "_sync_allreduce_unavailable_across_tp"),
            patch.object(
                fusion, "resolve_fusion_group", return_value=(4, 0, shared_coord)
            ),
        ):
            fusion.pre_initialize_workspaces(
                max_token_num=2048,
                hidden_dim=2560,
                dtype=torch.bfloat16,
                prefill_token_budget=16640,
            )

        # Shared group allocates once and exposes distinct non-owning views.
        create.assert_called_once()
        self.assertEqual(create.call_args.kwargs["max_token_num"], 16640)
        attn_slot = buffers["flashinfer_fusion_attn_tp_workspace"]
        moe_slot = buffers["flashinfer_fusion_moe_tp_workspace"]
        self.assertIsNot(attn_slot, moe_slot)
        self.assertIs(attn_slot.workspace, moe_slot.workspace)
        shared_ws = attn_slot.workspace

        # Subsequent same_group=False transition allocates an independent MoE
        # workspace without destroying or clobbering the live attn workspace.
        def split_groups(*, use_attn_tp_group):
            if use_attn_tp_group:
                return (4, 0, shared_coord)
            return (2, 0, moe_coord)

        with (
            get_context().override_server_args(
                flashinfer_allreduce_fusion_backend="mnnvl",
                tp_size=4,
                nnodes=1,
            ),
            override_platform(is_sm100=True, device_sm=103),
            patch.object(fusion, "is_flashinfer_available", return_value=True),
            patch.object(fusion, "_flashinfer_comm", fake_comm),
            patch.object(fusion, "_TorchDistBackend", return_value=MagicMock()),
            patch.object(fusion, "_create_allreduce_fusion_workspace", create),
            patch.object(
                fusion, "_preflight_check_workspace_memory", return_value=True
            ),
            patch.object(fusion, "in_the_same_node_as", return_value=[True] * 2),
            patch.object(fusion, "_sync_allreduce_unavailable_across_tp"),
            patch.object(fusion, "resolve_fusion_group", side_effect=split_groups),
        ):
            fusion.pre_initialize_workspaces(
                max_token_num=2048,
                hidden_dim=2560,
                dtype=torch.bfloat16,
                prefill_token_budget=16640,
            )

        self.assertEqual(create.call_count, 2)
        self.assertFalse(shared_ws.destroyed)
        self.assertIs(
            buffers["flashinfer_fusion_attn_tp_workspace"].workspace, shared_ws
        )
        moe_ws = buffers["flashinfer_fusion_moe_tp_workspace"].workspace
        self.assertIsNot(moe_ws, shared_ws)
        self.assertEqual(
            buffers["flashinfer_fusion_moe_tp_workspace"].group,
            (moe_coord.device_group, moe_coord.cpu_group),
        )

        # Cleanup destroys both owners and pops all slots cleanly.
        fusion.cleanup_flashinfer_workspace()
        self.assertTrue(shared_ws.destroyed)
        self.assertTrue(moe_ws.destroyed)
        self.assertNotIn("flashinfer_fusion_attn_tp_workspace", buffers)
        self.assertNotIn("flashinfer_fusion_moe_tp_workspace", buffers)
        self.assertNotIn("flashinfer_fusion_workspaces_by_group", buffers)

        # Failed shared-group init must not alias or bind either role slot.
        with (
            get_context().override_server_args(
                flashinfer_allreduce_fusion_backend="mnnvl",
                tp_size=4,
                nnodes=1,
            ),
            override_platform(is_sm100=True, device_sm=103),
            patch.object(fusion, "is_flashinfer_available", return_value=True),
            patch.object(fusion, "_flashinfer_comm", fake_comm),
            patch.object(fusion, "_TorchDistBackend", return_value=MagicMock()),
            patch.object(fusion, "_create_allreduce_fusion_workspace", create),
            patch.object(
                fusion, "_preflight_check_workspace_memory", return_value=False
            ),
            patch.object(fusion, "in_the_same_node_as", return_value=[True] * 4),
            patch.object(fusion, "_sync_allreduce_unavailable_across_tp"),
            patch.object(
                fusion, "resolve_fusion_group", return_value=(4, 0, shared_coord)
            ),
        ):
            fusion.pre_initialize_workspaces(
                max_token_num=2048,
                hidden_dim=2560,
                dtype=torch.bfloat16,
                prefill_token_budget=16640,
            )

        self.assertNotIn("flashinfer_fusion_attn_tp_workspace", buffers)
        self.assertNotIn("flashinfer_fusion_moe_tp_workspace", buffers)

    def test_per_group_nnodes_sizing_and_cross_rank_min_sync(self):
        attn_coord = MagicMock()
        attn_coord.device_group = object()
        attn_coord.cpu_group = object()
        moe_coord = MagicMock()
        moe_coord.device_group = object()
        moe_coord.cpu_group = object()

        fake_comm = _FakeFlashInferComm()
        create = MagicMock(side_effect=fake_comm.create_allreduce_fusion_workspace)

        def groups(*, use_attn_tp_group):
            # 4 nodes x 4 GPUs: intra-node attn TP=4 (1 node), MoE EP=16 (4 nodes).
            if use_attn_tp_group:
                return (4, 0, attn_coord)
            return (16, 0, moe_coord)

        def same_node(pg, source_rank=0):
            if pg is attn_coord.cpu_group:
                return [True] * 4
            return [True] * 4 + [False] * 12

        with (
            get_context().override_server_args(
                flashinfer_allreduce_fusion_backend="mnnvl",
                tp_size=16,
                nnodes=4,
            ),
            override_platform(is_sm100=True, device_sm=103),
            patch.object(fusion, "is_flashinfer_available", return_value=True),
            patch.object(fusion, "_flashinfer_comm", fake_comm),
            patch.object(fusion, "_TorchDistBackend", return_value=MagicMock()),
            patch.object(fusion, "_create_allreduce_fusion_workspace", create),
            patch.object(
                fusion, "_preflight_check_workspace_memory", return_value=True
            ),
            patch.object(fusion, "in_the_same_node_as", side_effect=same_node),
            patch.object(fusion, "is_one_nvlink_clique", return_value=True),
            patch.object(torch.cuda, "current_device", return_value=0),
            patch.object(fusion, "_sync_allreduce_unavailable_across_tp"),
            patch.object(fusion, "resolve_fusion_group", side_effect=groups),
        ):
            fusion.pre_initialize_workspaces(
                max_token_num=2048,
                hidden_dim=2560,
                dtype=torch.bfloat16,
                prefill_token_budget=16640,
            )

        # MoE (ws=16, nnodes=4 -> 8 MiB -> 2048); attn (ws=4, nnodes=1 -> 16640).
        self.assertEqual(
            [c.kwargs["max_token_num"] for c in create.call_args_list],
            [2048, 16640],
        )

        # Cross-rank MIN synchronization keeps every rank on the same token count.
        def reduce_min(tensor, op=None, group=None):
            self.assertEqual(op, torch.distributed.ReduceOp.MIN)
            tensor.fill_(min(int(tensor.item()), 4096))

        with (
            patch.object(torch.distributed, "is_initialized", return_value=True),
            patch.object(
                torch.distributed, "all_reduce", side_effect=reduce_min
            ) as ar_mock,
        ):
            synced = fusion._sync_max_token_num_across_group(16640, MagicMock())
        self.assertEqual(synced, 4096)
        ar_mock.assert_called_once()

    def test_base_runner_prefill_token_budget_and_draft_worker_guard(self):
        from sglang.srt.model_executor.runner.base_runner import (
            BaseRunner,
            _resolve_flashinfer_allreduce_prefill_token_budget,
            _resolve_flashinfer_allreduce_token_budgets,
        )

        # Mixed chunk: PrefillAdder deducts running decode rows from the chunk
        # budget, so do not double-count chunk + decode_headroom.
        with get_context().override_server_args(
            disaggregation_mode="null",
            chunked_prefill_size=4096,
            enable_mixed_chunk=True,
            max_running_requests=2048,
            speculative_num_draft_tokens=None,
        ):
            self.assertEqual(
                _resolve_flashinfer_allreduce_prefill_token_budget(2048), 4096
            )
        with get_context().override_server_args(
            disaggregation_mode="null",
            chunked_prefill_size=16384,
            enable_mixed_chunk=True,
            max_running_requests=256,
            speculative_num_draft_tokens=None,
        ):
            self.assertEqual(
                _resolve_flashinfer_allreduce_prefill_token_budget(2048), 16384
            )
        # When decode_headroom exceeds chunk (e.g. speculative verify), cover
        # the larger of the two without summing them.
        with get_context().override_server_args(
            disaggregation_mode="null",
            chunked_prefill_size=4096,
            enable_mixed_chunk=True,
            max_running_requests=2048,
            speculative_num_draft_tokens=4,
        ):
            self.assertEqual(
                _resolve_flashinfer_allreduce_prefill_token_budget(2048), 8192
            )

        # Mixed chunk disabled omits decode headroom.
        with get_context().override_server_args(
            disaggregation_mode="null",
            chunked_prefill_size=16384,
            enable_mixed_chunk=False,
            max_running_requests=256,
        ):
            self.assertEqual(
                _resolve_flashinfer_allreduce_prefill_token_budget(2048), 16384
            )

        # Prefill-only disagg omits decode headroom even if mixed chunk flag is set.
        with get_context().override_server_args(
            disaggregation_mode="prefill",
            chunked_prefill_size=4096,
            enable_mixed_chunk=True,
            max_running_requests=2048,
            speculative_num_draft_tokens=4,
        ):
            self.assertEqual(
                _resolve_flashinfer_allreduce_prefill_token_budget(2048), 4096
            )

        # Decode-only disagg uses max(base, decode_headroom).
        with get_context().override_server_args(
            disaggregation_mode="decode",
            max_running_requests=256,
            speculative_num_draft_tokens=None,
        ):
            self.assertEqual(
                _resolve_flashinfer_allreduce_prefill_token_budget(2048), 2048
            )
        with get_context().override_server_args(
            disaggregation_mode="decode",
            max_running_requests=1024,
            speculative_num_draft_tokens=4,
        ):
            self.assertEqual(
                _resolve_flashinfer_allreduce_prefill_token_budget(2048), 4096
            )

        # Disabled chunked prefill and non-positive max_prefill_tokens stay at base.
        with get_context().override_server_args(
            disaggregation_mode="null",
            chunked_prefill_size=-1,
            max_prefill_tokens=0,
        ):
            self.assertEqual(
                _resolve_flashinfer_allreduce_prefill_token_budget(2048), 2048
            )

        # PP dynamic chunking scales chunk by ceil(1.25x) only when pp_size > 1.
        with get_context().override_server_args(
            disaggregation_mode="null",
            chunked_prefill_size=8192,
            max_prefill_tokens=8192,
            enable_dynamic_chunking=True,
            enable_mixed_chunk=False,
            pp_size=2,
        ):
            self.assertEqual(
                _resolve_flashinfer_allreduce_prefill_token_budget(2048), 10240
            )
        with get_context().override_server_args(
            disaggregation_mode="null",
            chunked_prefill_size=8192,
            max_prefill_tokens=8192,
            enable_dynamic_chunking=True,
            enable_mixed_chunk=False,
            pp_size=1,
        ):
            self.assertEqual(
                _resolve_flashinfer_allreduce_prefill_token_budget(2048), 8192
            )

        # Draft worker skips pre-initialization so target CUDA graphs stay intact.
        class _StubRunner(BaseRunner):
            def can_run_graph(self, *args, **kwargs):
                return False

            def execute(self, *args, **kwargs):
                return None

            def load_batch(self, *args, **kwargs):
                return None

        runner = object.__new__(_StubRunner)
        runner.model_runner = MagicMock(
            is_draft_worker=True,
            dtype=torch.bfloat16,
            model_config=MagicMock(hidden_size=2560),
        )
        with (
            get_context().override_server_args(
                flashinfer_allreduce_fusion_backend="mnnvl",
                chunked_prefill_size=16384,
                enable_mixed_chunk=True,
                max_running_requests=256,
            ),
            patch.object(fusion, "pre_initialize_workspaces") as pre_init_mock,
        ):
            runner._pre_initialize_flashinfer_allreduce_workspace()
            pre_init_mock.assert_not_called()

            runner.model_runner.is_draft_worker = False
            runner._pre_initialize_flashinfer_allreduce_workspace()
            pre_init_mock.assert_called_once_with(
                max_token_num=2048,
                hidden_dim=2560,
                dtype=torch.bfloat16,
                prefill_token_budget=16384,
                moe_prefill_token_budget=16384,
            )

        # TP8 + attention DP2: two 4,096-row mixed batches gather into an
        # 8,192-row MoE/TP allreduce while attention stays at the local 4,096.
        with (
            get_context().override_server_args(
                flashinfer_allreduce_fusion_backend="mnnvl",
                disaggregation_mode="null",
                tp_size=8,
                attn_dp_size=2,
                chunked_prefill_size=4096,
                enable_mixed_chunk=True,
                max_running_requests=2048,
                speculative_num_draft_tokens=None,
            ),
            patch.object(fusion, "pre_initialize_workspaces") as pre_init_mock,
        ):
            self.assertEqual(
                _resolve_flashinfer_allreduce_token_budgets(2048),
                (4096, 8192),
            )
            runner._pre_initialize_flashinfer_allreduce_workspace()
            pre_init_mock.assert_called_once_with(
                max_token_num=2048,
                hidden_dim=2560,
                dtype=torch.bfloat16,
                prefill_token_budget=4096,
                moe_prefill_token_budget=8192,
            )

        # Decode-only disagg with attn_dp_size=2 scales MoE by gathered rows
        # while keeping per-rank attention local.
        with get_context().override_server_args(
            disaggregation_mode="decode",
            tp_size=8,
            attn_dp_size=2,
            max_running_requests=4096,
            speculative_num_draft_tokens=None,
        ):
            self.assertEqual(
                _resolve_flashinfer_allreduce_token_budgets(2048),
                (2048, 4096),
            )
        with get_context().override_server_args(
            disaggregation_mode="decode",
            tp_size=8,
            attn_dp_size=2,
            max_running_requests=256,
            speculative_num_draft_tokens=None,
        ):
            self.assertEqual(
                _resolve_flashinfer_allreduce_token_budgets(2048),
                (2048, 2048),
            )

    def test_fused_rmsnorm_falls_back_without_destroying_live_target_workspace(self):
        target_coord = MagicMock()
        target_coord.device_group = object()
        target_coord.cpu_group = object()
        draft_coord = MagicMock()
        draft_coord.device_group = object()
        draft_coord.cpu_group = object()

        class _SizedWorkspace(_FakeWorkspace):
            def __init__(self, backend, world_size, max_tokens, hidden_dim, dtype):
                super().__init__(backend, world_size, dtype=dtype)
                self._max_tokens = max_tokens
                self._hidden_dim = hidden_dim

            def is_buffer_size_sufficient(
                self, *, num_tokens, hidden_dim, dtype=None, **_kwargs
            ):
                return num_tokens <= self._max_tokens and hidden_dim <= self._hidden_dim

        fake_comm = _FakeFlashInferComm()

        def make_ws(**kwargs):
            fake_comm.calls.append(kwargs)
            return _SizedWorkspace(
                kwargs["backend"],
                kwargs["world_size"],
                kwargs["max_token_num"],
                kwargs["hidden_dim"],
                kwargs["dtype"],
            )

        create = MagicMock(side_effect=make_ws)
        buffers = get_resources().buffers

        with (
            get_context().override_server_args(
                flashinfer_allreduce_fusion_backend="mnnvl",
                tp_size=4,
                nnodes=1,
            ),
            override_platform(is_sm100=True, device_sm=103),
            patch.object(fusion, "is_flashinfer_available", return_value=True),
            patch.object(fusion, "_flashinfer_comm", fake_comm),
            patch.object(fusion, "_TorchDistBackend", return_value=MagicMock()),
            patch.object(fusion, "_create_allreduce_fusion_workspace", create),
            patch.object(
                fusion, "_preflight_check_workspace_memory", return_value=True
            ),
            patch.object(fusion, "in_the_same_node_as", return_value=[True] * 4),
            patch.object(fusion, "_sync_allreduce_unavailable_across_tp"),
            patch.object(
                fusion, "resolve_fusion_group", return_value=(4, 0, target_coord)
            ),
        ):
            fusion.pre_initialize_workspaces(
                max_token_num=2048,
                hidden_dim=2560,
                dtype=torch.bfloat16,
                prefill_token_budget=16384,
            )

            target_ws = buffers["flashinfer_fusion_attn_tp_workspace"].workspace
            self.assertFalse(target_ws.destroyed)
            self.assertEqual(create.call_count, 1)

            # A TP4 standalone draft with a wider hidden_dim reaches fused
            # RMSNorm after target CUDA graph capture: must fall back cleanly
            # instead of resizing/destroying the live target workspace.
            self.assertFalse(
                fusion.ensure_workspace_initialized(
                    max_token_num=2048,
                    hidden_dim=4096,
                    dtype=torch.bfloat16,
                    token_num=64,
                    use_attn_tp_group=True,
                    allow_resize=False,
                )
            )
            self.assertEqual(create.call_count, 1)
            self.assertFalse(target_ws.destroyed)
            self.assertIs(
                buffers["flashinfer_fusion_attn_tp_workspace"].workspace, target_ws
            )
            self.assertFalse(fusion.is_flashinfer_allreduce_unavailable())

            # Target-sized requests continue reusing the live workspace and
            # read the role slot only once on the ready hot path.
            role_lookups = []

            class _CountingDict(dict):
                def get(self, key, default=None):
                    if key == "flashinfer_fusion_attn_tp_workspace":
                        role_lookups.append(key)
                    return super().get(key, default)

            counting_buffers = _CountingDict(buffers)
            with get_resources().override(buffers=counting_buffers):
                self.assertTrue(
                    fusion.ensure_workspace_initialized(
                        max_token_num=2048,
                        hidden_dim=2560,
                        dtype=torch.bfloat16,
                        token_num=64,
                        use_attn_tp_group=True,
                        allow_resize=False,
                    )
                )
            self.assertEqual(len(role_lookups), 1)

            # A narrowed draft group reaching the runtime fused op must neither
            # allocate a second workspace nor overwrite the target role slot.
            with patch.object(
                fusion, "resolve_fusion_group", return_value=(2, 0, draft_coord)
            ):
                self.assertFalse(
                    fusion.ensure_workspace_initialized(
                        max_token_num=2048,
                        hidden_dim=2560,
                        dtype=torch.bfloat16,
                        token_num=64,
                        use_attn_tp_group=True,
                        allow_resize=False,
                    )
                )
            self.assertEqual(create.call_count, 1)
            self.assertFalse(target_ws.destroyed)
            self.assertIs(
                buffers["flashinfer_fusion_attn_tp_workspace"].workspace, target_ws
            )

    def test_distinct_groups_joint_preflight_budget_and_cleanup_on_failure(self):
        moe_coord = MagicMock()
        moe_coord.device_group = object()
        moe_coord.cpu_group = object()
        attn_coord = MagicMock()
        attn_coord.device_group = object()
        attn_coord.cpu_group = object()

        def split_groups(*, use_attn_tp_group):
            # MoE TP8 + Attention TP4 on a single 8-GPU node.
            if use_attn_tp_group:
                return (4, 0, attn_coord)
            return (8, 0, moe_coord)

        def same_node(pg, source_rank=0):
            return [True] * (4 if pg is attn_coord.cpu_group else 8)

        # Scenario A0: 600 MiB free under CC fits enlarged MoE + base Attn
        # (482 + 62 = 544 MiB), does NOT fit both enlarged (964 MiB). Joint
        # preflight must probe (16384, 2048) and keep MoE prefill fusion.
        # At H=2560 bf16:
        #   16384 tokens -> 3*2*16384*2560*2 + 2 MiB = 482 MiB
        #   2048 tokens  -> 3*2*2048*2560*2 + 2 MiB = 62 MiB
        free_600mib = 600 * (1 << 20)
        fake_comm = _FakeFlashInferComm()
        create_600 = MagicMock(side_effect=fake_comm.create_allreduce_fusion_workspace)
        with (
            _confidential_compute(True),
            get_context().override_server_args(
                flashinfer_allreduce_fusion_backend="mnnvl",
                tp_size=8,
                nnodes=1,
            ),
            override_platform(is_sm100=True, device_sm=103),
            patch.object(fusion, "is_flashinfer_available", return_value=True),
            patch.object(fusion, "_flashinfer_comm", fake_comm),
            patch.object(fusion, "_TorchDistBackend", return_value=MagicMock()),
            patch.object(fusion, "_create_allreduce_fusion_workspace", create_600),
            patch.object(fusion, "in_the_same_node_as", side_effect=same_node),
            patch.object(fusion, "_sync_allreduce_unavailable_across_tp"),
            patch.object(fusion, "resolve_fusion_group", side_effect=split_groups),
            patch.object(
                fusion,
                "resolve_flashinfer_allreduce_fusion_backend",
                return_value="mnnvl",
            ),
            patch.object(torch.cuda, "mem_get_info", return_value=(free_600mib, 0)),
            patch.object(torch.distributed, "all_reduce"),
            patch.object(torch.distributed, "get_rank", return_value=0),
        ):
            fusion.pre_initialize_workspaces(
                max_token_num=2048,
                hidden_dim=2560,
                dtype=torch.bfloat16,
                prefill_token_budget=16384,
            )

        self.assertEqual(
            [
                (c.kwargs["world_size"], c.kwargs["max_token_num"])
                for c in create_600.call_args_list
            ],
            [(8, 16384), (4, 2048)],
        )
        self.assertFalse(fusion.is_flashinfer_allreduce_unavailable())

        # Distinct budgets (TP8 + attn DP2: attn=4096, gathered MoE=8192).
        fusion.cleanup_flashinfer_workspace()
        create_dp2 = MagicMock(side_effect=fake_comm.create_allreduce_fusion_workspace)
        with (
            _confidential_compute(True),
            get_context().override_server_args(
                flashinfer_allreduce_fusion_backend="mnnvl",
                tp_size=8,
                attn_dp_size=2,
                nnodes=1,
            ),
            override_platform(is_sm100=True, device_sm=103),
            patch.object(fusion, "is_flashinfer_available", return_value=True),
            patch.object(fusion, "_flashinfer_comm", fake_comm),
            patch.object(fusion, "_TorchDistBackend", return_value=MagicMock()),
            patch.object(fusion, "_create_allreduce_fusion_workspace", create_dp2),
            patch.object(fusion, "in_the_same_node_as", side_effect=same_node),
            patch.object(fusion, "_sync_allreduce_unavailable_across_tp"),
            patch.object(fusion, "resolve_fusion_group", side_effect=split_groups),
            patch.object(
                fusion,
                "resolve_flashinfer_allreduce_fusion_backend",
                return_value="mnnvl",
            ),
            patch.object(torch.cuda, "mem_get_info", return_value=(2 * (1 << 30), 0)),
            patch.object(torch.distributed, "all_reduce"),
            patch.object(torch.distributed, "get_rank", return_value=0),
        ):
            fusion.pre_initialize_workspaces(
                max_token_num=2048,
                hidden_dim=2560,
                dtype=torch.bfloat16,
                prefill_token_budget=4096,
                moe_prefill_token_budget=8192,
            )

        self.assertEqual(
            [
                (c.kwargs["world_size"], c.kwargs["max_token_num"])
                for c in create_dp2.call_args_list
            ],
            [(8, 8192), (4, 4096)],
        )

        # Scenario A: 520 MiB free under CC fits one enlarged 16k workspace
        # (~482 MiB) alone, does NOT fit enlarged MoE + base Attn (544 MiB),
        # while base MoE + base Attn (124 MiB) fits easily.
        fusion.cleanup_flashinfer_workspace()
        free_520mib = 520 * (1 << 20)
        create = MagicMock(side_effect=fake_comm.create_allreduce_fusion_workspace)
        voted_groups = []

        def fake_all_reduce(flag, op=None, group=None):
            voted_groups.append(group)

        with (
            _confidential_compute(True),
            get_context().override_server_args(
                flashinfer_allreduce_fusion_backend="mnnvl",
                tp_size=8,
                nnodes=1,
            ),
            override_platform(is_sm100=True, device_sm=103),
            patch.object(fusion, "is_flashinfer_available", return_value=True),
            patch.object(fusion, "_flashinfer_comm", fake_comm),
            patch.object(fusion, "_TorchDistBackend", return_value=MagicMock()),
            patch.object(fusion, "_create_allreduce_fusion_workspace", create),
            patch.object(fusion, "in_the_same_node_as", side_effect=same_node),
            patch.object(fusion, "_sync_allreduce_unavailable_across_tp"),
            patch.object(fusion, "resolve_fusion_group", side_effect=split_groups),
            patch.object(
                fusion,
                "resolve_flashinfer_allreduce_fusion_backend",
                return_value="mnnvl",
            ),
            patch.object(torch.cuda, "mem_get_info", return_value=(free_520mib, 0)),
            patch.object(torch.distributed, "all_reduce", side_effect=fake_all_reduce),
            patch.object(torch.distributed, "get_rank", return_value=0),
        ):
            fusion.pre_initialize_workspaces(
                max_token_num=2048,
                hidden_dim=2560,
                dtype=torch.bfloat16,
                prefill_token_budget=16384,
            )

        # Joint preflight rejected (16384, 16384) and fell back BOTH groups to
        # base 2048 rows before allocating MoE, keeping decode fusion enabled.
        self.assertEqual(
            [
                (c.kwargs["world_size"], c.kwargs["max_token_num"])
                for c in create.call_args_list
            ],
            [(8, 2048), (4, 2048)],
        )
        self.assertFalse(fusion.is_flashinfer_allreduce_unavailable())
        self.assertIn(moe_coord.cpu_group, voted_groups)
        self.assertIn(attn_coord.cpu_group, voted_groups)

        # Scenario B: 100 MiB free fits one base workspace (62 MiB) alone, not
        # both (124 MiB) -> joint base preflight stops before allocating MoE.
        fusion.cleanup_flashinfer_workspace()
        fusion._flashinfer_allreduce_unavailable = False
        create2 = MagicMock(side_effect=fake_comm.create_allreduce_fusion_workspace)
        free_100mib = 100 * (1 << 20)
        with (
            _confidential_compute(True),
            get_context().override_server_args(
                flashinfer_allreduce_fusion_backend="mnnvl",
                tp_size=8,
                nnodes=1,
            ),
            override_platform(is_sm100=True, device_sm=103),
            patch.object(fusion, "is_flashinfer_available", return_value=True),
            patch.object(fusion, "_flashinfer_comm", fake_comm),
            patch.object(fusion, "_TorchDistBackend", return_value=MagicMock()),
            patch.object(fusion, "_create_allreduce_fusion_workspace", create2),
            patch.object(fusion, "in_the_same_node_as", side_effect=same_node),
            patch.object(fusion, "_sync_allreduce_unavailable_across_tp"),
            patch.object(fusion, "resolve_fusion_group", side_effect=split_groups),
            patch.object(
                fusion,
                "resolve_flashinfer_allreduce_fusion_backend",
                return_value="mnnvl",
            ),
            patch.object(torch.cuda, "mem_get_info", return_value=(free_100mib, 0)),
            patch.object(torch.distributed, "all_reduce"),
            patch.object(torch.distributed, "get_rank", return_value=0),
        ):
            fusion.pre_initialize_workspaces(
                max_token_num=2048,
                hidden_dim=2560,
                dtype=torch.bfloat16,
                prefill_token_budget=16384,
            )

        create2.assert_not_called()
        self.assertTrue(fusion.is_flashinfer_allreduce_unavailable())

        # Scenario C: if the second workspace's creation fails at runtime after
        # the first succeeded, the first workspace is destroyed (not leaked).
        fusion.cleanup_flashinfer_workspace()
        fusion._flashinfer_allreduce_unavailable = False
        created_workspaces = []

        def fail_second(**kwargs):
            if len(created_workspaces) == 1:
                raise RuntimeError("boom on attn workspace")
            ws = fake_comm.create_allreduce_fusion_workspace(**kwargs)
            created_workspaces.append(ws)
            return ws

        buffers = get_resources().buffers
        with (
            get_context().override_server_args(
                flashinfer_allreduce_fusion_backend="mnnvl",
                tp_size=8,
                nnodes=1,
            ),
            override_platform(is_sm100=True, device_sm=103),
            patch.object(fusion, "is_flashinfer_available", return_value=True),
            patch.object(fusion, "_flashinfer_comm", fake_comm),
            patch.object(fusion, "_TorchDistBackend", return_value=MagicMock()),
            patch.object(
                fusion, "_create_allreduce_fusion_workspace", side_effect=fail_second
            ),
            patch.object(
                fusion, "_preflight_check_workspace_memory", return_value=True
            ),
            patch.object(fusion, "in_the_same_node_as", side_effect=same_node),
            patch.object(fusion, "_sync_allreduce_unavailable_across_tp"),
            patch.object(fusion, "resolve_fusion_group", side_effect=split_groups),
        ):
            fusion.pre_initialize_workspaces(
                max_token_num=2048,
                hidden_dim=2560,
                dtype=torch.bfloat16,
                prefill_token_budget=16384,
            )

        self.assertTrue(fusion.is_flashinfer_allreduce_unavailable())
        self.assertEqual(len(created_workspaces), 1)
        self.assertTrue(created_workspaces[0].destroyed)
        self.assertNotIn("flashinfer_fusion_moe_tp_workspace", buffers)
        self.assertNotIn("flashinfer_fusion_attn_tp_workspace", buffers)
        self.assertNotIn("flashinfer_fusion_workspaces_by_group", buffers)

    def test_heterogeneous_dp3_tp12_joint_preflight_lockstep_retry(self):
        """TP12 + attention DP3 across two 6-GPU nodes: middle ranks (4..7)
        span both nodes so their local attention cap stays at 2048 while outer
        TP4 groups enlarge to 16384. All ranks must agree on the retry before
        branching so middle ranks never enter the TP unavailable vote early."""
        moe_coord = MagicMock()
        moe_coord.device_group = object()
        moe_coord.cpu_group = object()
        attn_coord = MagicMock()
        attn_coord.device_group = object()
        attn_coord.cpu_group = object()

        def split_groups(*, use_attn_tp_group):
            if use_attn_tp_group:
                return (4, 0, attn_coord)
            return (12, 4, moe_coord)

        def same_node_middle_rank(pg, source_rank=0):
            if pg is attn_coord.cpu_group:
                # Middle TP4 (ranks 4..7): 2 ranks on node 0, 2 on node 1.
                return [True, True, False, False]
            # MoE TP12: 6 ranks per node across 2 nodes.
            return [True] * 6 + [False] * 6

        for base_retry_passes in (True, False):
            fusion.cleanup_flashinfer_workspace()
            fusion._flashinfer_allreduce_unavailable = False

            events = []
            bor_calls = [0]
            joint_probe_calls = [0]

            def fake_all_reduce(tensor, op=None, group=None):
                if op == torch.distributed.ReduceOp.BOR:
                    bor_calls[0] += 1
                    # BOR 1-2: any_moe_enlarged across [moe, attn] -> stays 0.
                    # BOR 3-4: any_attn_enlarged across [moe, attn] -> outer
                    # TP4 peers set it to 1 even though middle rank is 0.
                    if bor_calls[0] >= 3:
                        tensor.fill_(1)

            def fake_preflight(**kwargs):
                is_joint = bool(kwargs.get("extra_specs"))
                if is_joint:
                    joint_probe_calls[0] += 1
                    events.append(
                        (
                            "joint_probe",
                            kwargs["max_token_num"],
                            kwargs["extra_specs"][0][1],
                        )
                    )
                    # Stage 1 fails on an outer rank; Stage 3 base retry passes
                    # or fails depending on the sub-case.
                    return False if joint_probe_calls[0] == 1 else base_retry_passes
                return True

            def record_unavail_sync():
                events.append(("unavail_sync",))

            fake_comm = _FakeFlashInferComm()
            create = MagicMock(side_effect=fake_comm.create_allreduce_fusion_workspace)
            with (
                get_context().override_server_args(
                    flashinfer_allreduce_fusion_backend="mnnvl",
                    tp_size=12,
                    attn_dp_size=3,
                    nnodes=2,
                ),
                override_platform(is_sm100=True, device_sm=103),
                patch.object(fusion, "is_flashinfer_available", return_value=True),
                patch.object(fusion, "_flashinfer_comm", fake_comm),
                patch.object(fusion, "_TorchDistBackend", return_value=MagicMock()),
                patch.object(fusion, "_create_allreduce_fusion_workspace", create),
                patch.object(
                    fusion,
                    "_preflight_check_workspace_memory",
                    side_effect=fake_preflight,
                ),
                patch.object(
                    fusion, "in_the_same_node_as", side_effect=same_node_middle_rank
                ),
                patch.object(fusion, "is_one_nvlink_clique", return_value=True),
                patch.object(torch.cuda, "current_device", return_value=0),
                patch.object(
                    fusion,
                    "_sync_allreduce_unavailable_across_tp",
                    side_effect=record_unavail_sync,
                ),
                patch.object(fusion, "resolve_fusion_group", side_effect=split_groups),
                patch.object(torch.distributed, "is_initialized", return_value=True),
                patch.object(
                    torch.distributed, "all_reduce", side_effect=fake_all_reduce
                ),
            ):
                fusion.pre_initialize_workspaces(
                    max_token_num=2048,
                    hidden_dim=2560,
                    dtype=torch.bfloat16,
                    prefill_token_budget=16384,
                )

            self.assertEqual(bor_calls[0], 4)
            if base_retry_passes:
                # Middle rank ran Stage 1 + Stage 3 in lockstep before allocating.
                self.assertEqual(
                    events,
                    [
                        ("joint_probe", 2048, 2048),
                        ("joint_probe", 2048, 2048),
                        ("unavail_sync",),
                        ("unavail_sync",),
                    ],
                )
                self.assertEqual(
                    [
                        (c.kwargs["world_size"], c.kwargs["max_token_num"])
                        for c in create.call_args_list
                    ],
                    [(12, 2048), (4, 2048)],
                )
                self.assertFalse(fusion.is_flashinfer_allreduce_unavailable())
            else:
                # Middle rank completed both Stage 1 and Stage 3 before
                # entering the TP unavailable vote (never early).
                self.assertEqual(
                    events,
                    [
                        ("joint_probe", 2048, 2048),
                        ("joint_probe", 2048, 2048),
                        ("unavail_sync",),
                    ],
                )
                create.assert_not_called()
                self.assertTrue(fusion.is_flashinfer_allreduce_unavailable())

    def test_repeated_warmup_reuse_still_syncs_unavailable_across_tp(self):
        """Repeated warmup (e.g. elastic graph recapture) where a cross-node
        subgroup reuses its 2048-token workspace must still enter the full-TP
        availability vote so resizing peers never hang, and must clean up its
        reused workspaces if a peer resize fails."""
        moe_coord = MagicMock()
        moe_coord.device_group = object()
        moe_coord.cpu_group = object()
        attn_coord = MagicMock()
        attn_coord.device_group = object()
        attn_coord.cpu_group = object()

        def split_groups(*, use_attn_tp_group):
            if use_attn_tp_group:
                return (4, 0, attn_coord)
            return (12, 4, moe_coord)

        def same_node_middle_rank(pg, source_rank=0):
            if pg is attn_coord.cpu_group:
                return [True, True, False, False]
            return [True] * 6 + [False] * 6

        fake_comm = _FakeFlashInferComm()
        created = []

        def make_ws(**kwargs):
            ws = fake_comm.create_allreduce_fusion_workspace(**kwargs)
            created.append(ws)
            return ws

        create = MagicMock(side_effect=make_ws)
        sync_calls = [0]
        fail_on_sync_call = [None]

        def fake_sync_unavail():
            sync_calls[0] += 1
            if fail_on_sync_call[0] == sync_calls[0]:
                fusion._flashinfer_allreduce_unavailable = True

        buffers = get_resources().buffers
        with (
            get_context().override_server_args(
                flashinfer_allreduce_fusion_backend="mnnvl",
                tp_size=12,
                attn_dp_size=3,
                nnodes=2,
            ),
            override_platform(is_sm100=True, device_sm=103),
            patch.object(fusion, "is_flashinfer_available", return_value=True),
            patch.object(fusion, "_flashinfer_comm", fake_comm),
            patch.object(fusion, "_TorchDistBackend", return_value=MagicMock()),
            patch.object(fusion, "_create_allreduce_fusion_workspace", create),
            patch.object(
                fusion, "_preflight_check_workspace_memory", return_value=True
            ),
            patch.object(
                fusion, "in_the_same_node_as", side_effect=same_node_middle_rank
            ),
            patch.object(fusion, "is_one_nvlink_clique", return_value=True),
            patch.object(torch.cuda, "current_device", return_value=0),
            patch.object(
                fusion,
                "_sync_allreduce_unavailable_across_tp",
                side_effect=fake_sync_unavail,
            ),
            patch.object(fusion, "resolve_fusion_group", side_effect=split_groups),
        ):
            # Warmup 1: allocates both 2048-token workspaces and syncs twice.
            fusion.pre_initialize_workspaces(
                max_token_num=2048,
                hidden_dim=2560,
                dtype=torch.bfloat16,
                prefill_token_budget=16384,
            )
            self.assertEqual(create.call_count, 2)
            self.assertEqual(sync_calls[0], 2)

            # Warmup 2: both workspaces are reused, yet both TP availability
            # votes still run so resizing outer subgroups never hang.
            fusion.pre_initialize_workspaces(
                max_token_num=2048,
                hidden_dim=2560,
                dtype=torch.bfloat16,
                prefill_token_budget=16384,
            )
            self.assertEqual(create.call_count, 2)
            self.assertEqual(sync_calls[0], 4)
            self.assertFalse(fusion.is_flashinfer_allreduce_unavailable())
            self.assertTrue(all(not ws.destroyed for ws in created))

            # Warmup 3: an outer peer fails during its attention resize (sync
            # call #6); reusing rank learns unavailability and cleans up.
            fail_on_sync_call[0] = 6
            fusion.pre_initialize_workspaces(
                max_token_num=2048,
                hidden_dim=2560,
                dtype=torch.bfloat16,
                prefill_token_budget=16384,
            )
            self.assertEqual(create.call_count, 2)
            self.assertEqual(sync_calls[0], 6)
            self.assertTrue(fusion.is_flashinfer_allreduce_unavailable())
            self.assertTrue(all(ws.destroyed for ws in created))
            self.assertNotIn("flashinfer_fusion_moe_tp_workspace", buffers)
            self.assertNotIn("flashinfer_fusion_attn_tp_workspace", buffers)
            self.assertNotIn("flashinfer_fusion_workspaces_by_group", buffers)


if __name__ == "__main__":
    unittest.main()
