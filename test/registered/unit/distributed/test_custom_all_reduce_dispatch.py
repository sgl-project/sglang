"""Unit tests for custom all-reduce dispatch: ROCm defaults, the gfx1250 inbox and
the SM103 lamport_two_shot selection (no GPU, no server)."""

import os
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import msgspec
import torch

import sglang.srt.distributed.device_communicators.custom_all_reduce as car
import sglang.srt.distributed.device_communicators.custom_all_reduce_v2 as car_v2
import sglang.srt.distributed.device_communicators.lamport_two_shot_all_reduce as lamport
from sglang.srt.distributed.device_communicators.configs import (
    custom_all_reduce_v2 as configs,
)
from sglang.srt.distributed.device_communicators.configs.custom_all_reduce_v2 import (
    KB,
    MB,
    Range,
)
from sglang.srt.environ import envs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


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
        # DPX / CPX, multi-node and other world sizes keep AITER unless set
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


class TestGfx1250InboxRanges(CustomTestCase):
    """Size-only decisions of the gfx1250 inbox and all-gather (no GPU)."""

    def setUp(self):
        super().setUp()
        # Earlier tests in the same process may leave CUDA as the default device.
        self.enterContext(torch.device("cpu"))

    @staticmethod
    def comm(world_size):
        comm = object.__new__(car_v2.CustomAllReduceV2)
        comm.disabled = False
        comm._inbox = SimpleNamespace(has_gather=True)
        comm.world_size = world_size
        return comm

    def test_all_gather_limit(self):
        for world_size, limit in ((2, car_v2._GATHER_MAX), (4, car_v2._GATHER_MAX)):
            comm = self.comm(world_size)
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

    def test_inbox_choice(self):
        for world_size, (one_shot_max, two_shot_max) in car_v2._INBOX_RANGES.items():
            inbox = object.__new__(car_v2._Gfx1250Inbox)
            inbox.one_shot_max, inbox.two_shot_max = one_shot_max, two_shot_max
            self.assertFalse(inbox.choose(one_shot_max))
            expected = True if two_shot_max else None
            self.assertIs(inbox.choose(one_shot_max + 16), expected)
            self.assertIsNone(inbox.choose(max(one_shot_max, two_shot_max) + 16))
            self.assertIsNone(inbox.choose(24))


NUM_SM = 148
LAMPORT = Range(96 * KB, 2 * MB)


def _sm100(world_size):
    return configs._sm100_configs(NUM_SM)[world_size]


def _sm103(world_size):
    return configs._sm100_configs(NUM_SM, sm103=True)[world_size]


class TestSm103Table(CustomTestCase):
    def test_only_world_16_differs(self):
        sm100 = configs._sm100_configs(NUM_SM)
        sm103 = configs._sm100_configs(NUM_SM, sm103=True)
        self.assertEqual(sm100.keys(), sm103.keys())
        for world_size in sm100:
            if world_size != 16:
                self.assertEqual(sm100[world_size], sm103[world_size])

    def test_sm100_world_16_row(self):
        row = _sm100(16)
        for h in (row.graph, row.eager):
            self.assertEqual(h.one_shot_push_threshold, 256 * KB)
            self.assertEqual(h.one_shot_pull_threshold, 256 * KB)
            self.assertEqual(h.two_shot_pull_threshold, 128 * MB)
            self.assertEqual(h.mc, Range(256 * KB, 128 * MB))
            self.assertEqual(h.two_shot_push_threshold, 0)
            self.assertEqual(h.lamport_two_shot, Range(0, 0))

    def test_sm103_world_16_row(self):
        row = _sm103(16)
        for h in (row.graph, row.eager):
            self.assertEqual(h.one_shot_push_threshold, 192 * KB)
            self.assertEqual(h.two_shot_push_threshold, 2 * MB)
            self.assertEqual(h.mc, Range(256 * KB, 128 * MB))
            self.assertEqual(h.lamport_two_shot, LAMPORT)
        # the push slots keep the size 1shot_push needed on SM100
        self.assertEqual(row.max_push_bytes(16), _sm100(16).max_push_bytes(16))

    def test_clip_keeps_lamport_range(self):
        clipped = _sm103(16).clip(
            max_push_bytes=64 * KB, max_pull_bytes=0, world_size=16
        )
        self.assertEqual(clipped.graph.lamport_two_shot, LAMPORT)
        self.assertEqual(clipped.eager.lamport_two_shot, LAMPORT)

    def test_arch_picks_table(self):
        props = SimpleNamespace(multi_processor_count=NUM_SM, gcnArchName="")
        for minor, expected in ((3, LAMPORT), (0, Range(0, 0))):
            with (
                patch.object(torch.version, "hip", None),
                patch.object(torch.cuda, "get_device_properties", return_value=props),
                patch.object(
                    torch.cuda, "get_device_capability", return_value=(10, minor)
                ),
            ):
                table = configs._get_all_reduce_configs.__wrapped__()
            self.assertEqual(table[16].graph.lamport_two_shot, expected)
            self.assertEqual(table[8], _sm100(8))


class TestChooseAlgo(CustomTestCase):
    def choose(self, config, nbytes, eligible=True, graph=False):
        return car_v2.choose_algo(
            config, nbytes, can_use_graph=graph, lamport_eligible=eligible
        )

    def test_range_bounds(self):
        config = _sm103(16)
        for graph in (False, True):
            for nbytes in (96 * KB, 1 * MB, 2 * MB):
                self.assertTrue(self.choose(config, nbytes, graph=graph).use_lamport)
            below = self.choose(config, 96 * KB - 256, graph=graph)
            self.assertFalse(below.use_lamport)
            self.assertEqual(below.algo, car_v2.AllReduceAlgo.ONE_SHOT_PUSH)
            above = self.choose(config, 2 * MB + 256, graph=graph)
            self.assertFalse(above.use_lamport)

    def test_ineligible_falls_back_to_push(self):
        config = _sm103(16)
        choice = self.choose(config, 1 * MB, eligible=False)
        self.assertFalse(choice.use_lamport)
        self.assertEqual(choice.algo, car_v2.AllReduceAlgo.TWO_SHOT_PUSH)
        choice = self.choose(config, 128 * KB, eligible=False)
        self.assertEqual(choice.algo, car_v2.AllReduceAlgo.ONE_SHOT_PUSH)

    def test_no_range_never_lamport(self):
        for world_size in (8, 16):
            for nbytes in (96 * KB, 1 * MB, 2 * MB):
                self.assertFalse(self.choose(_sm100(world_size), nbytes).use_lamport)


class TestPlan(CustomTestCase):
    def test_served_on_world_16(self):
        config, served, reason = lamport.LamportTwoShotAllReduce.plan(
            _sm103(16), 16, 32 * MB
        )
        self.assertEqual(served, LAMPORT)
        self.assertIsNone(reason)
        self.assertEqual(config, _sm103(16))

    def test_no_range_no_reason(self):
        config, served, reason = lamport.LamportTwoShotAllReduce.plan(
            _sm100(16), 16, 32 * MB
        )
        self.assertEqual((config, served, reason), (_sm100(16), Range(0, 0), None))

    def test_unsupported_clears_range(self):
        for world_size, hip in ((12, None), (16, "7.0")):
            with patch.object(torch.version, "hip", hip):
                config, served, reason = lamport.LamportTwoShotAllReduce.plan(
                    _sm103(16), world_size, 32 * MB
                )
            self.assertEqual(served, Range(0, 0))
            self.assertIsNotNone(reason)
            self.assertEqual(config.graph.lamport_two_shot, Range(0, 0))
            self.assertEqual(config.eager.lamport_two_shot, Range(0, 0))

    def test_max_size_caps_range(self):
        config, served, reason = lamport.LamportTwoShotAllReduce.plan(
            _sm103(16), 16, 1 * MB
        )
        self.assertEqual(served, Range(96 * KB, 1 * MB))
        self.assertIsNone(reason)
        self.assertEqual(config.graph.lamport_two_shot, Range(96 * KB, 1 * MB))
        self.assertEqual(config.eager.lamport_two_shot, Range(96 * KB, 1 * MB))
        config, served, reason = lamport.LamportTwoShotAllReduce.plan(
            _sm103(16), 16, 64 * KB
        )
        self.assertEqual(served, Range(0, 0))
        self.assertIsNotNone(reason)
        self.assertEqual(config.eager.lamport_two_shot, Range(0, 0))

    def test_slot_bytes(self):
        self.assertEqual(
            lamport.lamport_slot_bytes(max_bytes=2 * MB, world_size=16), 128 * KB
        )
        self.assertEqual(
            lamport.lamport_slot_bytes(max_bytes=2 * MB, world_size=8), 256 * KB
        )
        self.assertEqual(
            lamport.lamport_slot_bytes(max_bytes=100 * KB, world_size=16), 8 * KB
        )

    def test_launch_blocks(self):
        self.assertEqual(lamport._launch_blocks(64 * KB, 132), 16)
        self.assertEqual(lamport._launch_blocks(64 * KB + 256, 132), 64)
        self.assertEqual(lamport._launch_blocks(256 * KB, 132), 64)
        self.assertEqual(lamport._launch_blocks(2 * MB, 132), 132)
        self.assertEqual(lamport._launch_blocks(2 * MB, 40), 40)


class TestCommunicatorApi(CustomTestCase):
    def setUp(self):
        super().setUp()
        # Earlier tests in the same process may leave CUDA as the default device.
        self.enterContext(torch.device("cpu"))

    @staticmethod
    def comm(config=None, built=True):
        """A 16-rank SM103 communicator built by its constructor on CPU, with the
        process group, the symmetric workspace and the lamport_two_shot buffer
        stubbed; ``config`` then swaps the table, ``built=False`` drops the buffer."""

        def all_gather_object(out, obj, group):
            out[:] = [obj] * len(out)

        plane = MagicMock()
        plane.plan = lamport.LamportTwoShotAllReduce.plan
        with (
            patch.object(car_v2, "can_use_custom_all_reduce_v2", return_value=True),
            patch.object(car_v2.dist, "get_rank", return_value=0),
            patch.object(car_v2.dist, "get_world_size", return_value=16),
            patch.object(car_v2, "get_all_reduce_config", return_value=_sm103(16)),
            patch.object(car_v2, "in_the_same_node_as", return_value=[True] * 16),
            patch.object(car_v2, "is_gfx1250_supported", return_value=False),
            patch.object(car_v2, "register_v2_push_slot_bytes"),
            patch.object(car_v2, "request_symm_workspace", return_value=MagicMock()),
            patch.object(car_v2, "LamportTwoShotAllReduce", plane),
            patch.object(
                car_v2, "build_lamport_two_shot", return_value=(132, None)
            ) as build,
            patch.object(car_v2.dist, "all_gather_object", all_gather_object),
            patch.object(car_v2, "IPCManager"),
            patch.object(car_v2, "VmmGraphInputManager"),
        ):
            comm = car_v2.CustomAllReduceV2(
                group=None, device=torch.device("cpu"), max_size=32 * MB
            )
        assert not comm.disabled and build.call_count == 1
        assert comm._lamport is plane.return_value
        assert comm.config.eager.lamport_two_shot == LAMPORT
        if config is not None:
            comm.config = config
        if not built:
            comm._lamport = None
        return comm

    def test_uses_lamport_two_shot_bounds(self):
        comm = self.comm()
        for nbytes in (96 * KB, 1 * MB, 2 * MB):
            self.assertTrue(comm.uses_lamport_two_shot(nbytes))
        for nbytes in (0, 96 * KB - 256, 2 * MB + 256, 1 * MB + 16):
            self.assertFalse(comm.uses_lamport_two_shot(nbytes))

    def test_uses_lamport_two_shot_off(self):
        self.assertFalse(self.comm(built=False).uses_lamport_two_shot(1 * MB))
        self.assertFalse(self.comm(config=_sm100(16)).uses_lamport_two_shot(1 * MB))
        comm = self.comm()
        comm.forced_algo = car_v2.AllReduceAlgo.TWO_SHOT_PUSH
        self.assertFalse(comm.uses_lamport_two_shot(1 * MB))
        comm = self.comm()
        comm.disabled = True
        self.assertFalse(comm.uses_lamport_two_shot(1 * MB))

    def test_view(self):
        comm = self.comm()
        self.assertIs(comm.lamport_two_shot_view(), comm._lamport.view.return_value)
        self.assertIsNone(self.comm(built=False).lamport_two_shot_view())
        comm.disabled = True
        self.assertIsNone(comm.lamport_two_shot_view())

    def test_view_is_frozen(self):
        view = lamport.LamportTwoShotView(
            peer_ptrs=(1, 2),
            slot_bytes=4096,
            epoch_counter=torch.zeros(2, dtype=torch.int64),
            min_bytes=LAMPORT.min_bytes,
            max_bytes=LAMPORT.max_bytes,
        )
        with self.assertRaises(AttributeError):
            view.slot_bytes = 0
        self.assertIsInstance(view, msgspec.Struct)

    def test_workspace_lease(self):
        comm = self.comm()
        self.assertIs(comm.workspace_lease, comm._lease)
        comm.disabled = True
        self.assertIsNone(comm.workspace_lease)

    def test_eager_plan(self):
        comm = self.comm()
        self.assertEqual(
            comm._eager_plan(1 * MB, torch.bfloat16), (None, "lamport_two_shot", False)
        )
        with patch.object(car_v2, "get_all_reduce_module", return_value="module"):
            module, algo_name, _ = comm._eager_plan(1 * MB, torch.float16)
            self.assertEqual((module, algo_name), ("module", "2shot_push"))
            module, algo_name, _ = comm._eager_plan(1 * MB + 16, torch.bfloat16)
            self.assertEqual((module, algo_name), ("module", "2shot_push"))

    def test_eager_dispatch(self):
        comm = self.comm()
        inp = torch.zeros(512 * KB, dtype=torch.bfloat16)
        with patch.object(car_v2, "_KERNEL_API_LOG_LEVEL", 0):
            out = comm.custom_all_reduce(inp)
        comm._lamport.all_reduce.assert_called_once_with(inp)
        self.assertIs(out, comm._lamport.all_reduce.return_value)

    @staticmethod
    def init_lamport(comm, results):
        """``comm._init_lamport()`` with each rank's build result given."""

        def all_gather_object(out, obj, group):
            out[:] = results if results is not None else [obj] * len(out)

        plane = MagicMock()
        plane.plan = lamport.LamportTwoShotAllReduce.plan
        with (
            patch.object(car_v2, "LamportTwoShotAllReduce", plane),
            patch.object(
                car_v2, "build_lamport_two_shot", return_value=(132, None)
            ) as build,
            patch.object(car_v2.dist, "all_gather_object", all_gather_object),
        ):
            result = comm._init_lamport()
        return result, plane, build

    def test_build_only_with_range(self):
        for config, world_size, built in (
            (_sm103(16), 16, True),
            (_sm100(16), 16, False),
            (_sm103(16), 12, False),
        ):
            comm = self.comm(config=config)
            comm.world_size = world_size
            comm.group = comm.device = None
            result, plane, build = self.init_lamport(comm, results=None)
            self.assertEqual(result is not None, built)
            self.assertEqual(plane.call_count, int(built))
            self.assertEqual(build.call_count, int(built))
            if built:
                self.assertEqual(plane.call_args.kwargs["served"], LAMPORT)
                self.assertEqual(plane.call_args.kwargs["max_blocks"], 132)
            else:
                self.assertEqual(comm.config.eager.lamport_two_shot, Range(0, 0))

    def test_a_failed_build_on_one_rank_turns_it_off_on_all(self):
        """A rank that runs lamport_two_shot waits on peers that do not: one
        failed build must keep every rank off it, and keep the rest of v2."""
        for rank in (0, 5):
            comm = self.comm()
            comm.rank = rank
            comm.group = comm.device = None
            planned = comm.config
            results = [(132, None)] * 16
            results[7] = (0, "RuntimeError: nvcc failed")
            with patch.object(car_v2.logger, "info") as info:
                result, plane, _ = self.init_lamport(comm, results=results)
            self.assertIsNone(result)
            self.assertEqual(plane.call_count, 0)
            self.assertEqual(comm.config, lamport.clear_lamport_ranges(planned))
            self.assertFalse(comm.disabled)
            self.assertEqual(info.call_count, int(rank == 0))
            if rank == 0:
                self.assertIn("rank 7: RuntimeError: nvcc failed", info.call_args[0][1])

    def test_agreed_width_is_the_narrowest_rank(self):
        self.assertEqual(
            lamport.agree_on_build([(132, None), (96, None), (120, None)]), (96, None)
        )

    def test_build_errors_are_returned_not_raised(self):
        with patch.object(
            lamport, "get_lamport_two_shot_module", side_effect=RuntimeError("boom")
        ):
            blocks, error = lamport.build_lamport_two_shot(
                world_size=16, device=torch.device("cuda", 0)
            )
        self.assertEqual((blocks, error), (0, "RuntimeError: boom"))


if __name__ == "__main__":
    unittest.main()
