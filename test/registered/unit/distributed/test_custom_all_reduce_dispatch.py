"""Unit tests for custom all-reduce dispatch on ROCm (no GPU, no server)."""

import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

import sglang.srt.distributed.device_communicators.custom_all_reduce as car
import sglang.srt.distributed.device_communicators.custom_all_reduce_v2 as car_v2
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


class _StubCarV2(car_v2.CustomAllReduceV2):
    def close(self) -> None:
        pass


class TestGfx1250HierRingShardGuards(CustomTestCase):
    """Negative-branch, device, overflow, and local-staging contracts for hier_ring RS/AG (no GPU)."""

    @staticmethod
    def _fake_tensor(
        numel,
        dtype=torch.bfloat16,
        *,
        ptr=0x10000,
        device=torch.device("cuda:0"),
        contiguous=True,
        conj=False,
        neg=False,
    ):
        elem_size = torch.empty((), dtype=dtype).element_size()
        copied = []
        resolved = SimpleNamespace(
            dtype=dtype,
            device=device,
            numel=lambda: numel,
            element_size=lambda: elem_size,
            is_contiguous=lambda: True,
            is_conj=lambda: False,
            is_neg=lambda: False,
            data_ptr=lambda: 0xA0000,
        )
        resolved.resolve_conj = lambda: resolved
        resolved.resolve_neg = lambda: resolved
        resolved.clone = lambda *, memory_format: resolved
        return SimpleNamespace(
            dtype=dtype,
            device=device,
            numel=lambda: numel,
            element_size=lambda: elem_size,
            is_contiguous=lambda: contiguous,
            is_conj=lambda: conj,
            is_neg=lambda: neg,
            data_ptr=lambda: ptr,
            resolve_conj=lambda: resolved,
            resolve_neg=lambda: resolved,
            copy_=lambda src: copied.append(src),
            _copied=copied,
        )

    @staticmethod
    def _comm(
        world_size=8, *, disabled=False, has_ring=True, device=torch.device("cuda:0")
    ):
        calls = []
        with patch.object(car_v2, "can_use_custom_all_reduce_v2", return_value=False):
            comm = _StubCarV2(group=None, device=device)
        comm.disabled = disabled
        comm.world_size = world_size
        comm.device = device
        comm._hier_ring = (
            SimpleNamespace(
                reduce_scatter=lambda out, inp: calls.append(("rs", out, inp)),
                all_gather=lambda out, inp: calls.append(("ag", out, inp)),
            )
            if has_ring
            else None
        )
        return comm, calls

    def test_reduce_scatter_guards_staging_and_dispatch(self):
        comm, calls = self._comm(world_size=8)
        inp = self._fake_tensor(512, ptr=0x10000)
        out = self._fake_tensor(64, ptr=0x20000)
        self.assertTrue(comm.has_hier_ring_shard())
        self.assertTrue(comm.hier_ring_reduce_scatter(out, inp))
        self.assertEqual(len(calls), 1)
        self.assertIs(calls[0][1], out)
        self.assertIs(calls[0][2], inp)

        self.assertFalse(
            comm.hier_ring_reduce_scatter(
                self._fake_tensor(64, dtype=torch.float16, ptr=0x20000), inp
            )
        )
        self.assertFalse(
            comm.hier_ring_reduce_scatter(
                self._fake_tensor(63, ptr=0x20000),
                self._fake_tensor(63 * 8, ptr=0x10000),
            )
        )
        self.assertFalse(
            comm.hier_ring_reduce_scatter(
                self._fake_tensor(1 << 35, ptr=0x100000000000),
                self._fake_tensor(8 << 35, ptr=0x200000000000),
            )
        )
        with self.assertRaises(ValueError):
            comm.hier_ring_reduce_scatter(
                self._fake_tensor(64, device=torch.device("cpu"), ptr=0x20000),
                self._fake_tensor(512, device=torch.device("cpu"), ptr=0x10000),
            )
        with self.assertRaises(ValueError):
            comm.hier_ring_reduce_scatter(
                self._fake_tensor(64, device=torch.device("cuda:1"), ptr=0x20000),
                self._fake_tensor(512, device=torch.device("cuda:1"), ptr=0x10000),
            )
        self.assertEqual(len(calls), 1)

        misaligned_inp = self._fake_tensor(512, ptr=0x10002)
        direct_out = self._fake_tensor(64, ptr=0x10020)
        self.assertTrue(comm.hier_ring_reduce_scatter(direct_out, misaligned_inp))
        self.assertEqual(len(calls), 2)
        self.assertIs(calls[1][1], direct_out)
        self.assertEqual(calls[1][2].data_ptr(), 0xA0000)
        self.assertEqual(direct_out._copied, [])

        staged_out = self._fake_tensor(64, ptr=0xB0000)
        aliased_out = self._fake_tensor(64, ptr=0x10020)
        with patch.object(torch, "empty_like", return_value=staged_out):
            self.assertTrue(comm.hier_ring_reduce_scatter(aliased_out, inp))
        self.assertEqual(len(calls), 3)
        self.assertIs(calls[2][1], staged_out)
        self.assertIs(calls[2][2], inp)
        self.assertEqual(aliased_out._copied, [staged_out])

        neg_inp = self._fake_tensor(512, ptr=0x10000, neg=True)
        neg_out = self._fake_tensor(64, ptr=0x20000, neg=True)
        with patch.object(torch, "empty_like", return_value=staged_out):
            self.assertTrue(comm.hier_ring_reduce_scatter(neg_out, neg_inp))
        self.assertEqual(len(calls), 4)
        self.assertIs(calls[3][1], staged_out)
        self.assertEqual(calls[3][2].data_ptr(), 0xA0000)
        self.assertEqual(neg_out._copied, [staged_out])

        comm_off, _ = self._comm(disabled=True)
        self.assertFalse(comm_off.has_hier_ring_shard())
        self.assertFalse(comm_off.hier_ring_reduce_scatter(out, inp))

    def test_all_gather_guards_staging_and_dispatch(self):
        comm, calls = self._comm(world_size=8)
        inp = self._fake_tensor(64, dtype=torch.int32, ptr=0x10000)
        out = self._fake_tensor(512, dtype=torch.int32, ptr=0x20000)
        self.assertTrue(comm.hier_ring_all_gather(out, inp))
        self.assertEqual(len(calls), 1)

        with self.assertRaises(ValueError):
            comm.hier_ring_all_gather(
                self._fake_tensor(
                    512, dtype=torch.int32, device=torch.device("cuda:1"), ptr=0x20000
                ),
                self._fake_tensor(
                    64, dtype=torch.int32, device=torch.device("cuda:1"), ptr=0x10000
                ),
            )
        self.assertFalse(
            comm.hier_ring_all_gather(
                self._fake_tensor(256, dtype=torch.int32, ptr=0x20000), inp
            )
        )
        self.assertFalse(
            comm.hier_ring_all_gather(
                self._fake_tensor(512, dtype=torch.float32, ptr=0x20000), inp
            )
        )
        self.assertFalse(
            comm.hier_ring_all_gather(
                self._fake_tensor(8 << 34, dtype=torch.int32, ptr=0x200000000000),
                self._fake_tensor(1 << 34, dtype=torch.int32, ptr=0x100000000000),
            )
        )
        self.assertEqual(len(calls), 1)

        staged_out = self._fake_tensor(512, dtype=torch.int32, ptr=0xB0000)
        aliased_out = self._fake_tensor(512, dtype=torch.int32, ptr=0x10000)
        with patch.object(torch, "empty_like", return_value=staged_out):
            self.assertTrue(comm.hier_ring_all_gather(aliased_out, inp))
        self.assertEqual(len(calls), 2)
        self.assertIs(calls[1][1], staged_out)
        self.assertEqual(aliased_out._copied, [staged_out])

        conj_inp = self._fake_tensor(64, dtype=torch.complex64, ptr=0x10000, conj=True)
        conj_out = self._fake_tensor(512, dtype=torch.complex64, ptr=0x20000, conj=True)
        with patch.object(torch, "empty_like", return_value=staged_out):
            self.assertTrue(comm.hier_ring_all_gather(conj_out, conj_inp))
        self.assertEqual(len(calls), 3)
        self.assertIs(calls[2][1], staged_out)
        self.assertEqual(calls[2][2].data_ptr(), 0xA0000)
        self.assertEqual(conj_out._copied, [staged_out])

        comm_none, _ = self._comm(has_ring=False)
        self.assertFalse(comm_none.has_hier_ring_shard())
        self.assertFalse(comm_none.hier_ring_all_gather(out, inp))


if __name__ == "__main__":
    unittest.main()
