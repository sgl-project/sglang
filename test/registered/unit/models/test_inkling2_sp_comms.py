"""Inkling2 prefill SP (inkling2_sp_hip._Comms) picks the layers' collectives: AITER's FlyDSLQuickRsAg
(ROCm/aiter#9522) where every rank's AITER has it and it serves the group, else QuickRsAg, also when
FlyDSLQuickRsAg fails to build. The ranks vote before either constructor. On AITER, SpStep's calls reach
FlyDSLQuickRsAg with its level names. No GPU: both classes are stand-ins."""

import os
import types
import unittest
from unittest import mock

import torch

from sglang.kernels.ops.communication.quick_rs_ag_hip import INT4
from sglang.srt.models.inkling_common import inkling2_sp_hip as sp_hip
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

_AITER = "aiter.dist.device_communicators.flydsl_backends"
WORLD, MAX_TOKENS, HIDDEN, TOP_K = 8, 64, 512, 8
MAX_BYTES = MAX_TOKENS * HIDDEN * 3 * 2


def _aiter_module(supported=True, build_error=None):
    """A stand-in for AITER's flydsl_backends that has FlyDSLQuickRsAg, recording its instances and calls."""

    class FlyDSLQuickRsAg:
        instances = []

        @staticmethod
        def supported(world_size):
            return supported

        def __init__(self, group, device=None, *, level=None, max_bytes=None):
            if build_error is not None:
                raise build_error
            self.args, self.calls, self.inbox_bytes = (group, level, max_bytes), [], 0
            FlyDSLQuickRsAg.instances.append(self)

        def reduce_scatter(self, full, out=None, *, halo_rows=0):
            self.calls.append(("reduce_scatter", tuple(full.shape), halo_rows))
            return full

        def all_gather(self, shard, out=None, *, level=None):
            self.calls.append(("all_gather", tuple(shard.shape), level))
            return shard

        def all_gather_parts(self, *parts):
            self.calls.append(("all_gather_parts", len(parts)))
            return parts

    return types.SimpleNamespace(FlyDSLQuickRsAg=FlyDSLQuickRsAg)


class TestSpComms(CustomTestCase):
    def _comms(self, aiter_module, level="INT4", votes=None):
        """_Comms on rank 1; votes: every rank's vote on AITER (default: all vote like rank 1, recorded in
        self.cast)."""
        self.cast = []

        def all_gather_object(out, obj, group=None):
            self.cast.append(obj)
            out[:] = [obj] * WORLD if votes is None else votes

        group = types.SimpleNamespace(
            world_size=WORLD, rank_in_group=1, cpu_group=object(),
            require_pynccl_comm=lambda name: None,
        )  # fmt: skip
        parallel = types.SimpleNamespace(attn_tp_group=group)
        with (
            mock.patch.dict("sys.modules", {_AITER: aiter_module}),
            mock.patch.dict(os.environ, {"ROCM_QUICK_REDUCE_QUANTIZATION": level}),
            mock.patch.object(sp_hip, "get_parallel", return_value=parallel),
            mock.patch.object(sp_hip, "QuickRsAg") as quick_rs_ag,
            mock.patch.object(
                torch.distributed, "all_gather_object", all_gather_object
            ),
        ):
            return sp_hip._Comms(MAX_TOKENS, HIDDEN, TOP_K), quick_rs_ag, group

    def test_quick_rs_ag_without_aiter_rs_ag(self):
        cases = [
            ("no flydsl_backends module", None),
            ("AITER without FlyDSLQuickRsAg", types.SimpleNamespace()),
            ("a group FlyDSLQuickRsAg does not serve", _aiter_module(supported=False)),
        ]
        for name, module in cases:
            with self.subTest(name):
                comms, quick_rs_ag, group = self._comms(module)
                quick_rs_ag.assert_called_once_with(group.cpu_group, MAX_BYTES, INT4)
                self.assertIs(comms.layers, quick_rs_ag.return_value)
                self.assertEqual(self.cast, [False])

    def test_quick_rs_ag_when_aiter_fails_to_build(self):
        module = _aiter_module(build_error=RuntimeError("a peer rank failed"))
        with self.assertLogs(sp_hip.__name__, "WARNING"):
            comms, quick_rs_ag, group = self._comms(module)
        quick_rs_ag.assert_called_once_with(group.cpu_group, MAX_BYTES, INT4)
        self.assertIs(comms.layers, quick_rs_ag.return_value)

    def test_quick_rs_ag_on_every_rank_when_a_peer_lacks_aiter_rs_ag(self):
        """A missing FlyDSL install or a failed probe on one rank turns AITER's collectives off on every rank."""
        module = _aiter_module()
        votes = [True] * 3 + [False] + [True] * (WORLD - 4)
        comms, quick_rs_ag, group = self._comms(module, votes=votes)
        self.assertEqual(module.FlyDSLQuickRsAg.instances, [])
        self.assertEqual(self.cast, [True])
        quick_rs_ag.assert_called_once_with(group.cpu_group, MAX_BYTES, INT4)
        self.assertIs(comms.layers, quick_rs_ag.return_value)

    def test_aiter_rs_ag_follows_the_quick_reduce_level(self):
        for level, aiter_level in (("INT6", "INT6"), ("NONE", "FP")):
            with self.subTest(level):
                module = _aiter_module()
                self._comms(module, level)
                (engine,) = module.FlyDSLQuickRsAg.instances
                self.assertEqual(engine.args[1], aiter_level)

    def test_aiter_rs_ag_serves_the_step(self):
        module = _aiter_module()
        comms, quick_rs_ag, group = self._comms(module)
        quick_rs_ag.assert_not_called()
        (engine,) = module.FlyDSLQuickRsAg.instances
        self.assertEqual(engine.args, (group.cpu_group, "INT4", MAX_BYTES))

        shard = 8
        step = sp_hip.SpStep(
            comms=comms, tokens=WORLD * shard - 1, shard=shard, offset=0, block_start=sp_hip.HALO, conv={},
            query_start_loc=torch.zeros(2, dtype=torch.int32), slots=torch.zeros(1, dtype=torch.int64),
            owned=torch.ones(1, dtype=torch.bool), track_rows=None, staged=[],
        )  # fmt: skip
        step.gather(torch.zeros(shard, HIDDEN, dtype=torch.bfloat16))
        step.reduce_scatter(torch.zeros(WORLD * shard - 1, HIDDEN))
        step.gather_rows(
            torch.zeros(shard, 16, dtype=torch.uint8), torch.zeros(shard, 4)
        )
        self.assertEqual(
            engine.calls,
            [
                ("all_gather", (shard, HIDDEN), "RAW"),
                ("reduce_scatter", (WORLD * shard, HIDDEN), sp_hip.HALO),
                ("all_gather_parts", 2),
            ],
        )


if __name__ == "__main__":
    unittest.main()
