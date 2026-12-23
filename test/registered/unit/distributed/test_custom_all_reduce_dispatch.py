"""Unit tests for custom all-reduce dispatch: ROCm defaults, the gfx1250 inbox and
the SM103 lamport_two_shot selection (no GPU, no server)."""

import os
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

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
    OFF,
    Range,
    Route,
)
from sglang.srt.environ import envs
from sglang.srt.kernel_plugins.nvidia import collective_binding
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

    def setUp(self):
        super().setUp()
        # Earlier tests in the same process may leave CUDA as the default device.
        self.enterContext(torch.device("cpu"))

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


NUM_SM = 148
LAMPORT = Range(96 * KB, 2 * MB)


def _sm100(world_size):
    return configs._sm100_configs(NUM_SM)[world_size]


def _sm103(world_size):
    return configs._sm100_configs(NUM_SM, sm103=True)[world_size]


def _group(ca_comm, **routes):
    """The GroupCoordinator fields the binding reads; FlashInfer and pymscclpp off."""
    fields = dict(ca_comm=ca_comm, pymscclpp_comm=None, _fi_workspace_hint=None)
    return SimpleNamespace(**(fields | routes))


class TestSm103Table(CustomTestCase):
    def test_only_world_16_differs(self):
        sm100 = configs._sm100_configs(NUM_SM)
        sm103 = configs._sm100_configs(NUM_SM, sm103=True)
        self.assertEqual(sm100.keys(), sm103.keys())
        for world_size in sm100:
            if world_size != 16:
                self.assertEqual(sm100[world_size], sm103[world_size])

    def test_sm103_world_16_push_slot_bytes(self):
        # the push slots keep the size 1shot_push needed on SM100
        self.assertEqual(_sm103(16).max_push_bytes(16), _sm100(16).max_push_bytes(16))

    def test_clip_keeps_lamport_range(self):
        clipped = _sm103(16).clip(
            max_push_bytes=64 * KB, max_pull_bytes=0, world_size=16
        )
        self.assertEqual(clipped.graph[Route.LAMPORT_TWO_SHOT], LAMPORT)
        self.assertEqual(clipped.eager[Route.LAMPORT_TWO_SHOT], LAMPORT)

    def test_arch_picks_table(self):
        props = SimpleNamespace(multi_processor_count=NUM_SM, gcnArchName="")
        for minor, expected in ((3, LAMPORT), (0, OFF)):
            with (
                patch.object(torch.version, "hip", None),
                patch.object(torch.cuda, "get_device_properties", return_value=props),
                patch.object(
                    torch.cuda, "get_device_capability", return_value=(10, minor)
                ),
            ):
                table = configs._get_all_reduce_configs.__wrapped__()
            self.assertEqual(table[16].graph[Route.LAMPORT_TWO_SHOT], expected)
            self.assertEqual(table[8], _sm100(8))


class TestChooseRoute(CustomTestCase):
    def route(self, config, nbytes, eligible=True, graph=False):
        return car_v2.choose_route(
            config, nbytes, can_use_graph=graph, lamport_eligible=eligible
        ).route

    def test_range_bounds(self):
        config = _sm103(16)
        for graph in (False, True):
            for nbytes in (96 * KB, 1 * MB, 2 * MB):
                self.assertIs(
                    self.route(config, nbytes, graph=graph), Route.LAMPORT_TWO_SHOT
                )
            below = self.route(config, 96 * KB - 256, graph=graph)
            self.assertIs(below, Route.ONE_SHOT_PUSH)
            above = self.route(config, 2 * MB + 256, graph=graph)
            self.assertIsNot(above, Route.LAMPORT_TWO_SHOT)

    def test_ineligible_falls_back_to_push(self):
        config = _sm103(16)
        self.assertIs(self.route(config, 1 * MB, eligible=False), Route.TWO_SHOT_PUSH)
        self.assertIs(self.route(config, 128 * KB, eligible=False), Route.ONE_SHOT_PUSH)

    def test_no_range_never_lamport(self):
        for world_size in (8, 16):
            for nbytes in (96 * KB, 1 * MB, 2 * MB):
                self.assertIsNot(
                    self.route(_sm100(world_size), nbytes), Route.LAMPORT_TWO_SHOT
                )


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
        self.assertEqual((config, served, reason), (_sm100(16), OFF, None))

    def test_unsupported_clears_range(self):
        for world_size, hip in ((12, None), (16, "7.0")):
            with patch.object(torch.version, "hip", hip):
                config, served, reason = lamport.LamportTwoShotAllReduce.plan(
                    _sm103(16), world_size, 32 * MB
                )
            self.assertEqual(served, OFF)
            self.assertIsNotNone(reason)
            self.assertEqual(config.served(Route.LAMPORT_TWO_SHOT), OFF)

    def test_max_size_caps_range(self):
        config, served, reason = lamport.LamportTwoShotAllReduce.plan(
            _sm103(16), 16, 1 * MB
        )
        self.assertEqual(served, Range(96 * KB, 1 * MB))
        self.assertIsNone(reason)
        self.assertEqual(config.graph[Route.LAMPORT_TWO_SHOT], Range(96 * KB, 1 * MB))
        self.assertEqual(config.eager[Route.LAMPORT_TWO_SHOT], Range(96 * KB, 1 * MB))
        config, served, reason = lamport.LamportTwoShotAllReduce.plan(
            _sm103(16), 16, 64 * KB
        )
        self.assertEqual(served, OFF)
        self.assertIsNotNone(reason)
        self.assertEqual(config.served(Route.LAMPORT_TWO_SHOT), OFF)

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

    def test_launch_blocks_capped_by_max_blocks(self):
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
        assert comm.config.eager[Route.LAMPORT_TWO_SHOT] == LAMPORT
        if config is not None:
            comm.config = config
        if not built:
            comm._lamport = None
        return comm

    def test_binding_routes_like_the_communicator(self):
        """A kernel joining the lamport_two_shot rounds must take exactly the sizes
        the communicator sends there, or the ranks' epochs drift apart."""
        group = _group(self.comm())
        uses = collective_binding.uses_lamport_two_shot
        for nbytes in (96 * KB, 1 * MB, 2 * MB):
            self.assertTrue(uses(nbytes, group=group))
        for nbytes in (0, 96 * KB - 256, 2 * MB + 256, 1 * MB + 16):
            self.assertFalse(uses(nbytes, group=group))
        with patch.object(car_v2, "get_all_reduce_module", return_value="module"):
            for nbytes in (96 * KB - 256, 96 * KB, 1 * MB, 1 * MB + 16, 2 * MB):
                self.assertEqual(
                    uses(nbytes, group=group),
                    group.ca_comm._eager_plan(nbytes, torch.bfloat16)[1]
                    == "lamport_two_shot",
                )
        self.assertFalse(uses(1 * MB, group=_group(self.comm(built=False))))
        self.assertFalse(uses(1 * MB, group=_group(self.comm(config=_sm100(16)))))
        group.ca_comm.forced_algo = car_v2.AllReduceAlgo.TWO_SHOT_PUSH
        self.assertFalse(uses(1 * MB, group=group))

    def test_binding_leaves_sizes_flashinfer_or_pymscclpp_may_take(self):
        """A group's all-reduce that FlashInfer or an enabled pymscclpp may serve
        must not be reported as running lamport_two_shot."""
        uses = collective_binding.uses_lamport_two_shot
        comm = self.comm()
        pymscclpp = SimpleNamespace(disabled=True)  # pymscclpp is off outside capture
        group = _group(comm, pymscclpp_comm=pymscclpp)
        self.assertTrue(uses(1 * MB, group=group))
        pymscclpp.disabled = False
        self.assertFalse(uses(1 * MB, group=group))
        for hint in ("attn_tp", "moe"):
            self.assertFalse(uses(1 * MB, group=_group(comm, _fi_workspace_hint=hint)))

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

    def test_every_route_has_a_runner(self):
        """A route added to ``Route`` must also get a kernel or a backend."""
        comm = self.comm()
        for route in configs.Route:
            if route not in car_v2._KERNEL_ROUTES:
                comm._own_buffer_backend(route)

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
                self.assertEqual(comm.config.served(Route.LAMPORT_TWO_SHOT), OFF)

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
            self.assertEqual(
                comm.config, planned.replace_ranges({Route.LAMPORT_TWO_SHOT: OFF})
            )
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
