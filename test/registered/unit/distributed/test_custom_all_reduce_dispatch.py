"""Unit tests for custom all-reduce dispatch on ROCm (no GPU, no server)."""

import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

import sglang.srt.distributed.device_communicators.custom_all_reduce as car
import sglang.srt.distributed.device_communicators.custom_all_reduce_utils as car_utils
import sglang.srt.distributed.device_communicators.custom_all_reduce_v2 as car_v2
import sglang.srt.distributed.device_communicators.pcie_ipc_ar as pcie_ipc_ar
from sglang.srt.environ import envs
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=5, stage="base-b", runner_config="1-gpu-small-amd")


class TestRocmCustomAllReduceDispatch(CustomTestCase):
    def setUp(self):
        env = patch.dict(os.environ)
        env.start()
        self.addCleanup(env.stop)
        envs.SGLANG_OPT_USE_CUSTOM_ALL_REDUCE_V2.clear()
        envs.SGLANG_USE_1STAGE_ALLREDUCE.clear()
        # Importing aiter probes the GPU arch; the non-v2 fallback needs no GPU.
        os.environ["SGLANG_USE_AITER_AR"] = "0"
        for target, value in (
            (car, {"_is_cuda": False, "_is_hip": True}),
            (car_v2, {"can_use_custom_all_reduce_v2": lambda **_: True}),
        ):
            p = patch.multiple(target, **value)
            p.start()
            self.addCleanup(p.stop)

    def dispatch(self, gfx1250=True, aiter_only=False, measured_group=True):
        with (
            patch.object(car_v2, "_is_gfx1250", return_value=gfx1250),
            patch.object(car_v2, "default_on_gfx1250", return_value=measured_group),
            patch.object(car, "_uses_aiter_only_collectives", return_value=aiter_only),
        ):
            return car.dispatch_custom_allreduce(None, torch.device("cuda", 0))

    def test_gfx1250_defaults_to_v2(self):
        self.assertIs(self.dispatch(), car_v2.CustomAllReduceV2)

    def test_unmeasured_gfx1250_groups_stay_opt_in(self):
        # layouts default_on_gfx1250 rejects keep AITER unless set
        self.assertIsNot(self.dispatch(measured_group=False), car_v2.CustomAllReduceV2)
        with envs.SGLANG_OPT_USE_CUSTOM_ALL_REDUCE_V2.override(True):
            self.assertIs(self.dispatch(measured_group=False), car_v2.CustomAllReduceV2)

    def test_rejected_group_falls_back(self):
        with patch.object(car_v2, "can_use_custom_all_reduce_v2", return_value=False):
            self.assertIsNot(self.dispatch(), car_v2.CustomAllReduceV2)

    def test_other_archs_stay_opt_in(self):
        self.assertIsNot(self.dispatch(gfx1250=False), car_v2.CustomAllReduceV2)
        with envs.SGLANG_OPT_USE_CUSTOM_ALL_REDUCE_V2.override(True):
            self.assertIs(self.dispatch(gfx1250=False), car_v2.CustomAllReduceV2)

    def test_gfx1250_exclusions_unless_set(self):
        with envs.SGLANG_OPT_USE_CUSTOM_ALL_REDUCE_V2.override(False):
            self.assertIsNot(self.dispatch(), car_v2.CustomAllReduceV2)
        self.assertIsNot(self.dispatch(aiter_only=True), car_v2.CustomAllReduceV2)
        with envs.SGLANG_USE_1STAGE_ALLREDUCE.override(True):
            self.assertIsNot(self.dispatch(), car_v2.CustomAllReduceV2)
        with envs.SGLANG_OPT_USE_CUSTOM_ALL_REDUCE_V2.override(True):
            self.assertIs(self.dispatch(aiter_only=True), car_v2.CustomAllReduceV2)

    def test_unpublished_config_keeps_platform_default(self):
        class Context:
            def is_config_namespace_published(self, name):
                return False

        with patch("sglang.srt.runtime_context.get_context", return_value=Context()):
            self.assertTrue(car._uses_aiter_only_collectives())

    def test_allreduce_fusion_keeps_v2_default(self):
        class Context:
            def is_config_namespace_published(self, name):
                return True

        fusion = SimpleNamespace(
            comm=SimpleNamespace(enable_aiter_allreduce_fusion=True)
        )
        for attn_dp in (False, True):
            with (
                patch("sglang.srt.runtime_context.get_context", return_value=Context()),
                patch("sglang.srt.runtime_context.get_exec", return_value=fusion),
                patch(
                    "sglang.srt.runtime_context.get_parallel",
                    return_value=SimpleNamespace(attn_dp_enabled=attn_dp),
                ),
            ):
                self.assertIs(car._uses_aiter_only_collectives(), attn_dp)

    def test_cuda_follows_env_only(self):
        with patch.multiple(car, _is_cuda=True, _is_hip=False):
            self.assertTrue(car._use_custom_all_reduce_v2(None, None))
            with envs.SGLANG_OPT_USE_CUSTOM_ALL_REDUCE_V2.override(False):
                self.assertFalse(car._use_custom_all_reduce_v2(None, None))


class TestGfx1250DefaultLayouts(CustomTestCase):
    """The gfx1250 layouts carv2 is the default on (no GPU)."""

    def default_on(self, world_size, spx=False, pairs=None, same_node=True):
        with (
            patch.object(car_v2.dist, "get_world_size", return_value=world_size),
            patch.object(
                car_v2, "in_the_same_node_as", return_value=[same_node] * world_size
            ),
            patch.object(car_v2, "probe_spx", return_value=spx),
            patch.object(car_v2, "probe_dpx_pairs", return_value=pairs),
        ):
            return car_v2.default_on_gfx1250(None, torch.device("cuda", 0))

    @staticmethod
    def pairs(world_size):
        return [[r, r + 1] for r in range(0, world_size, 2)]

    def test_spx(self):
        self.assertTrue(self.default_on(2, spx=True))
        self.assertTrue(self.default_on(4, spx=True))
        self.assertFalse(self.default_on(8, spx=True))

    def test_partition_pairs(self):
        for world_size in (4, 6, 8):
            self.assertTrue(self.default_on(world_size, pairs=self.pairs(world_size)))
        # both partitions of one accelerator: all-gathers would lose AITER's
        self.assertFalse(self.default_on(2, pairs=self.pairs(2)))
        self.assertFalse(self.default_on(8, pairs=None))
        self.assertFalse(self.default_on(8, pairs=[[0, 2], [1, 3], [4, 6], [5, 7]]))

    def test_multi_node_partition_pairs(self):
        # 6-8 accelerators across nodes; the dispatch then needs one fabric clique
        for world_size in (12, 16):
            self.assertTrue(
                self.default_on(
                    world_size, pairs=self.pairs(world_size), same_node=False
                )
            )
            self.assertFalse(self.default_on(world_size, pairs=None, same_node=False))
        misordered = [[0, 2], [1, 3]] + [[r, r + 1] for r in range(4, 16, 2)]
        self.assertFalse(self.default_on(16, pairs=misordered, same_node=False))
        self.assertFalse(self.default_on(16, spx=True, same_node=False))

    def test_multi_node_and_other_sizes(self):
        self.assertFalse(self.default_on(8, pairs=self.pairs(8), same_node=False))
        self.assertFalse(self.default_on(4, spx=True, same_node=False))
        self.assertFalse(self.default_on(16, pairs=self.pairs(16)))
        self.assertFalse(self.default_on(3, spx=True))


class TestGfx1250InboxRanges(CustomTestCase):
    """Size-only decisions of the gfx1250 inbox and all-gather (no GPU)."""

    @staticmethod
    def comm(world_size, gather_max=car_v2._GATHER_MAX):
        comm = object.__new__(car_v2.CustomAllReduceV2)
        comm.disabled = False
        comm._inbox = SimpleNamespace(has_gather=True, gather_max=gather_max)
        comm.world_size = world_size
        return comm

    def test_all_gather_limit(self):
        limits = [(2, car_v2._GATHER_MAX), (4, car_v2._GATHER_MAX)]
        limits += list(car_v2._PAIRS_GATHER_MAX.items())
        for world_size, limit in limits:
            comm = self.comm(world_size, limit)
            fits = torch.empty(limit // 2, dtype=torch.bfloat16)
            over = torch.empty(limit // 2 + 8, dtype=torch.bfloat16)
            self.assertTrue(comm.should_custom_ag(fits))
            self.assertFalse(comm.should_custom_ag(over))
            self.assertFalse(comm.should_custom_ag(fits[:-1]))
            self.assertFalse(comm.should_custom_ag(fits.view(2, -1).t()))
            self.assertFalse(comm.should_custom_ag(torch.empty(64, dtype=torch.int8)))

    def test_no_all_gather_without_inbox(self):
        comm = self.comm(4)
        comm._inbox = SimpleNamespace(has_gather=False)
        self.assertFalse(comm.should_custom_ag(torch.empty(64, dtype=torch.bfloat16)))
        comm._inbox = None
        self.assertFalse(comm.should_custom_ag(torch.empty(64, dtype=torch.bfloat16)))

    @staticmethod
    def inbox(one_shot_max, two_shot_min, two_shot_max):
        inbox = object.__new__(car_v2._Gfx1250Inbox)
        inbox.one_shot_max = one_shot_max
        inbox.two_shot_min, inbox.two_shot_max = two_shot_min, two_shot_max
        return inbox

    def test_inbox_choice(self):
        ranges = list(car_v2._INBOX_RANGES.items())
        ranges += list(car_v2._PAIRS_INBOX_RANGES.items())
        for world_size, (one_shot_max, two_shot_max) in ranges:
            inbox = self.inbox(one_shot_max, 0, two_shot_max)
            self.assertFalse(inbox.choose(one_shot_max))
            expected = True if two_shot_max else None
            self.assertIs(inbox.choose(one_shot_max + 16), expected)
            self.assertIsNone(inbox.choose(max(one_shot_max, two_shot_max) + 16))
            self.assertIsNone(inbox.choose(24))

    def test_fabric_inbox_choice(self):
        # TP12 / TP16 across nodes: the two-shot only, above its floor
        for world_size, (low, high) in car_v2._FABRIC_PAIRS_INBOX_RANGES.items():
            inbox = self.inbox(0, low, high)
            self.assertIsNone(inbox.choose(4096))
            self.assertIsNone(inbox.choose(low))
            self.assertIs(inbox.choose(low + 16), True)
            self.assertIs(inbox.choose(high), True)
            self.assertIsNone(inbox.choose(high + 16))


class TestCudaPcieAllReduceRouting(CustomTestCase):
    """CPU-only tests for CUDA PCIe switch vs root-complex AllReduce routing."""

    def setUp(self):
        env = patch.dict(os.environ)
        env.start()
        self.addCleanup(env.stop)
        envs.SGLANG_ENABLE_PCIE_IPC_ALLREDUCE.clear()
        envs.SGLANG_PCIE_IPC_MAX_NUMEL.clear()

    def _make_car(self, world_size, *, full_nvlink=False, pcie_switch=False):
        fake_ops = SimpleNamespace(
            IS_CUSTOM_AR_AVAILABLE=True,
            meta_size=lambda: 0,
            init_custom_ar=lambda *args: 1,
            register_buffer=lambda *args: None,
            dispose=lambda ptr: None,
        )
        with (
            patch.multiple(car, _is_cuda=True, _is_hip=False, ops=fake_ops),
            patch.object(car, "_allocator_settings", return_value={}),
            patch.object(car.dist, "get_rank", return_value=0),
            patch.object(car.dist, "get_world_size", return_value=world_size),
            patch.object(
                car, "can_use_custom_all_reduce_with_nvlink", return_value=full_nvlink
            ),
            patch.object(
                car, "gather_physical_device_ids", return_value=list(range(world_size))
            ),
            patch.object(car, "is_pcie_switch_fabric", return_value=pcie_switch),
            patch.object(
                car.CustomAllreduce,
                "create_shared_buffer",
                return_value=[1] * world_size,
            ),
            patch.object(car.CustomAllreduce, "free_shared_buffer", return_value=None),
        ):
            comm = car.CustomAllreduce(group=object(), device="cpu")
        self.addCleanup(setattr, comm, "_ptr", 0)
        return comm

    def test_pcie_switch_fabric_nvml_topology(self):
        fake_nvml = SimpleNamespace(
            NVML_TOPOLOGY_HOSTBRIDGE=30,
            nvmlInit=lambda: None,
            nvmlShutdown=lambda: None,
            nvmlDeviceGetHandleByIndex=lambda idx: idx,
            nvmlDeviceGetTopologyCommonAncestor=lambda a, b: (
                10 if (a // 4 == b // 4) else 50
            ),
        )
        with (
            patch.multiple(car_utils, _is_cuda=True, _is_hip=False),
            patch.object(car_utils, "pynvml", fake_nvml, create=True),
        ):
            self.assertTrue(car_utils.is_pcie_switch_fabric([0, 1, 2, 3]))
            self.assertTrue(car_utils.is_pcie_switch_fabric([4, 5]))
            self.assertFalse(car_utils.is_pcie_switch_fabric([0, 1, 4, 5]))
            self.assertFalse(car_utils.is_pcie_switch_fabric([0, 4]))

    def test_custom_ar_pcie_crossover_caps(self):
        with patch.multiple(car, _is_cuda=True, _is_hip=False):
            tp4_pix = self._make_car(4, pcie_switch=True)
            self.assertTrue(
                tp4_pix.should_custom_ar(torch.empty(24 * 1024, dtype=torch.bfloat16))
            )
            self.assertFalse(
                tp4_pix.should_custom_ar(
                    torch.empty(24 * 1024 + 8, dtype=torch.bfloat16)
                )
            )

            tp4_root = self._make_car(4, pcie_switch=False)
            self.assertFalse(
                tp4_root.should_custom_ar(torch.empty(64, dtype=torch.bfloat16))
            )

            tp2_pix = self._make_car(2, pcie_switch=True)
            self.assertTrue(
                tp2_pix.should_custom_ar(torch.empty(512 * 1024, dtype=torch.bfloat16))
            )

            tp2_root = self._make_car(2, pcie_switch=False)
            self.assertTrue(
                tp2_root.should_custom_ar(torch.empty(512 * 1024, dtype=torch.bfloat16))
            )

    def test_pcie_ipc_auto_eligibility(self):
        group = object()
        dev = torch.device("cuda", 0)
        with (
            patch.object(pcie_ipc_ar, "_is_cuda", True),
            patch.object(torch.cuda, "is_available", return_value=True),
            patch.object(
                pcie_ipc_ar, "_cuda_graph_persistence_enabled", return_value=False
            ),
            patch.object(pcie_ipc_ar, "is_root_complex_pcie_group", return_value=True),
        ):
            self.assertTrue(
                pcie_ipc_ar.eligible_group(
                    group_name="tp",
                    world_size=8,
                    deterministic=False,
                    use_custom_allreduce=True,
                    cpu_group=group,
                    device=dev,
                )
            )
            self.assertFalse(
                pcie_ipc_ar.eligible_group(
                    group_name="tp",
                    world_size=8,
                    deterministic=False,
                    use_custom_allreduce=False,
                    cpu_group=group,
                    device=dev,
                )
            )
            self.assertFalse(
                pcie_ipc_ar.eligible_group(
                    group_name="attn_tp",
                    world_size=8,
                    deterministic=False,
                    use_custom_allreduce=True,
                    cpu_group=group,
                    device=dev,
                )
            )
            with envs.SGLANG_ENABLE_PCIE_IPC_ALLREDUCE.override(False):
                self.assertFalse(
                    pcie_ipc_ar.eligible_group(
                        group_name="tp",
                        world_size=8,
                        deterministic=False,
                        use_custom_allreduce=True,
                        cpu_group=group,
                        device=dev,
                    )
                )

    def test_tune_batches_and_prefill_guard(self):
        batches = pcie_ipc_ar._tune_batches(
            48, capture_rows=(1, 2, 4, 8, 12, 16, 24, 32, 48, 64)
        )
        self.assertEqual(batches, (1, 2, 4, 8, 12, 16, 24, 32, 48))

        built = {}

        class _FakeWorkspace:
            def __init__(self, **kwargs):
                built.update(kwargs)

            def supports(self, inp):
                return inp.numel() <= built["max_numel"]

            def prepare(self, shapes, *, dtype):
                built["prepared"] = list(shapes)
                return {}

        fake_fi_comm = SimpleNamespace(PcieIpcAllReduceWorkspace=_FakeWorkspace)
        with (
            patch.dict("sys.modules", {"flashinfer.comm": fake_fi_comm}),
            patch.object(pcie_ipc_ar.dist, "get_world_size", return_value=8),
            patch.object(pcie_ipc_ar, "_autotune_disabled", return_value=True),
            patch.object(torch.cuda, "is_current_stream_capturing", return_value=False),
            patch.object(
                torch,
                "empty",
                side_effect=lambda shape, dtype=torch.bfloat16, device="cpu": (
                    torch.zeros(shape, dtype=dtype)
                ),
            ),
        ):
            comm = pcie_ipc_ar.PcieIpcCommunicator(
                group=object(), device=torch.device("cuda", 0)
            )
            comm.prepare(
                hidden=4096,
                max_rows=256,
                capture_rows=(1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128, 256),
            )

        # 1 MiB cap at TP8 hidden=4096 bf16 -> 128 rows max; non-power-of-two 12,24,48,96 included.
        self.assertEqual(comm.max_numel, 128 * 4096)
        self.assertEqual(
            built["tune_batches"], (1, 2, 4, 8, 12, 16, 24, 32, 48, 64, 96, 128)
        )
        self.assertEqual(len(built["prepared"]), 128)

        from sglang.srt.model_executor.forward_context import (
            ForwardContext,
            forward_context,
        )
        from sglang.srt.model_executor.forward_mode import ForwardMode

        inp = torch.zeros((16, 4096), dtype=torch.bfloat16)
        self.assertTrue(comm.should_pcie_ipc_ar(inp))
        for mode, expected in (
            (ForwardMode.EXTEND, False),
            (ForwardMode.MIXED, False),
            (ForwardMode.DLLM_EXTEND, False),
            (ForwardMode.TARGET_VERIFY, True),
            (ForwardMode.DRAFT_EXTEND_V2, True),
            (ForwardMode.DECODE, True),
            (ForwardMode.IDLE, True),
        ):
            fb = SimpleNamespace(
                forward_mode=mode,
                moe_num_token_non_padded=None,
                moe_dp_real_rows=None,
            )
            with forward_context(ForwardContext(attn_backend=None), forward_batch=fb):
                self.assertIs(comm.should_pcie_ipc_ar(inp), expected)
        # Context cleanup restores no-context state cleanly.
        self.assertTrue(comm.should_pcie_ipc_ar(inp))


if __name__ == "__main__":
    unittest.main()
