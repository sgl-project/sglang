import contextlib
import unittest
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.environ import envs
from sglang.srt.layers import flashinfer_comm_fusion as fusion
from sglang.srt.runtime_context import get_parallel, override_platform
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

    def is_buffer_size_sufficient(self, **_kwargs):
        return True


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
    """MNNVL workspace sizing for prefill, preflight math, AF_UNIX tempdir, and dedup."""

    def test_resolve_mnnvl_max_token_num_covers_prefill(self):
        with override_platform(device_capability=(10, 3)):
            # 84 MiB / (2560 * 2 B) = 17,203 tokens -> covers 16,640 mixed prefill.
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
                16640,
            )
            # Bounded by smaller prefill budget when chunked_prefill_size is small.
            self.assertEqual(
                fusion.resolve_flashinfer_allreduce_max_token_num(
                    base_max_token_num=2048,
                    hidden_dim=2560,
                    dtype=torch.bfloat16,
                    backend="mnnvl",
                    world_size=4,
                    nnodes=1,
                    prefill_token_budget=4352,
                ),
                4352,
            )
            # Non-MNNVL backends keep the base cap.
            self.assertEqual(
                fusion.resolve_flashinfer_allreduce_max_token_num(
                    base_max_token_num=2048,
                    hidden_dim=2560,
                    dtype=torch.bfloat16,
                    backend="trtllm",
                    world_size=4,
                    nnodes=1,
                    prefill_token_budget=16640,
                ),
                2048,
            )

        # SM90 keeps the base cap.
        with override_platform(device_capability=(9, 0)):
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

    def test_mnnvl_preflight_allocation_size_matches_twoshot(self):
        # 16,640 tokens * 2560 * 2 B = 81.25 MiB -> 2-shot = 162.5 MiB -> 3 lamport = 487.5 MiB.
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

    def test_short_af_unix_tempdir_switches_only_for_long_paths(self):
        import tempfile

        saved = tempfile.tempdir
        try:
            long_dir = "/a" * 45
            tempfile.tempdir = long_dir
            with fusion._short_af_unix_tempdir(world_size=4):
                self.assertEqual(tempfile.tempdir, "/tmp")
            self.assertEqual(tempfile.tempdir, long_dir)

            short_dir = "/tmp"
            tempfile.tempdir = short_dir
            with fusion._short_af_unix_tempdir(world_size=4):
                self.assertEqual(tempfile.tempdir, short_dir)
            self.assertEqual(tempfile.tempdir, short_dir)
        finally:
            tempfile.tempdir = saved

    def test_pre_initialize_workspaces_deduplicates_shared_group(self):
        from sglang.srt.runtime_context import get_resources

        shared_coord = MagicMock()
        shared_coord.device_group = object()
        shared_coord.cpu_group = object()
        buffers = get_resources().buffers
        saved_attn = buffers.get("flashinfer_fusion_attn_tp_workspace")
        saved_moe = buffers.get("flashinfer_fusion_moe_tp_workspace")
        fake_mgr = fusion.FlashInferWorkspaceManager()
        try:
            buffers["flashinfer_fusion_attn_tp_workspace"] = fake_mgr
            buffers.pop("flashinfer_fusion_moe_tp_workspace", None)
            ensure_mock = MagicMock(return_value=True)
            with (
                patch.object(fusion, "_flashinfer_allreduce_unavailable", False),
                patch.object(fusion, "_flashinfer_comm", object()),
                patch.object(
                    fusion,
                    "resolve_fusion_group",
                    return_value=(4, 0, shared_coord),
                ),
                patch.object(fusion, "ensure_workspace_initialized", ensure_mock),
            ):
                fusion.pre_initialize_workspaces(
                    max_token_num=16640, hidden_dim=2560, dtype=torch.bfloat16
                )
            ensure_mock.assert_called_once()
            self.assertIs(
                buffers["flashinfer_fusion_moe_tp_workspace"],
                buffers["flashinfer_fusion_attn_tp_workspace"],
            )
        finally:
            if saved_attn is None:
                buffers.pop("flashinfer_fusion_attn_tp_workspace", None)
            else:
                buffers["flashinfer_fusion_attn_tp_workspace"] = saved_attn
            if saved_moe is None:
                buffers.pop("flashinfer_fusion_moe_tp_workspace", None)
            else:
                buffers["flashinfer_fusion_moe_tp_workspace"] = saved_moe


if __name__ == "__main__":
    unittest.main()
