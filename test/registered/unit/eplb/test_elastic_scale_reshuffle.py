"""EPLB work an elastic scale runs between forward passes: the post-shrink reshuffle,
deferred out of the pause."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

import sys
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

import sglang.srt.eplb.eplb_manager as eplb_manager
from sglang.srt.eplb.eplb_manager import EPLBManager, ExpertLayoutDivergence
from sglang.test.test_utils import CustomTestCase

_LPLB_MODULE = "sglang.srt.model_executor.model_runner_components.moe_ep_setup"
_P2L = [[0, 0, 1, 1, 2, 3], [0, 1, 2, 3, 0, 1], [1, 1, 0, 0, 3, 2]]
_SHORT = eplb_manager._DEFERRED_VOTE_TIMEOUT_S


class _ElasticScaleEPLBCase(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.events, self.vote_args = [], []
        self.fail_layers = set()
        self.scale_pending = False
        self.metadata = SimpleNamespace(
            num_physical_experts=6,
            num_logical_experts=4,
            ep_size=3,
            physical_to_logical_map=torch.tensor(_P2L),
        )

        state = eplb_manager.ElasticEPStateManager
        device = SimpleNamespace(synchronize=lambda: self.events.append("sync"))
        parallel = SimpleNamespace(tp_rank=0, ep_join_rank_offset=0)
        for patch in (
            mock.patch.object(
                eplb_manager,
                "get_global_expert_location_metadata",
                lambda: self.metadata,
            ),
            mock.patch.object(state, "is_scale_pending", lambda: self.scale_pending),
            mock.patch.object(eplb_manager.dist, "get_rank", lambda: 0),
            mock.patch.object(eplb_manager, "get_parallel", lambda: parallel),
            mock.patch.object(
                eplb_manager.ExpertLocationMetadata,
                "init_by_mapping",
                lambda *args, **kwargs: "new_metadata",
            ),
            mock.patch.object(torch, "get_device_module", lambda *args: device),
            mock.patch.dict(
                sys.modules, {_LPLB_MODULE: SimpleNamespace(init_lplb_solvers=None)}
            ),
        ):
            patch.start()
            self.addCleanup(patch.stop)
        self.mgr = self._manager()

    def _manager(self):
        mgr = EPLBManager.__new__(EPLBManager)
        mgr._model_config = None
        mgr._get_model = lambda: SimpleNamespace(
            routed_experts_weights_of_layer=dict.fromkeys(
                range(len(self.metadata.physical_to_logical_map))
            )
        )
        mgr._rebalance_layers_per_chunk = None
        mgr._rebalance_num_iterations = 1000
        mgr._rebalance_disabled_reason = None
        mgr._rebalance_disabled_logged = False
        mgr.reset_generator()

        def prepare(ok, cohort_size, timeout_s, *, tag="reshuffle_prepare", label=""):
            self.events.append(f"vote:prepare:{ok}")
            self.vote_args.append((tag, cohort_size, timeout_s))
            return ok, "round"

        def vote(ok, cohort_size, tag, *, round_key=None, timeout_s=60.0, label=""):
            self.events.append(f"vote:{tag}:{ok}")
            self.vote_args.append((tag, round_key, timeout_s))
            return ok

        def update(metadata, layer_ids, init_lplb_solvers, *, flat):
            self.events.append(f"update:{layer_ids}")
            if self.fail_layers.intersection(layer_ids):
                raise RuntimeError("p2p failed")

        mgr._scaled_p2l = lambda metadata, logical_count: torch.tensor(_P2L).flip(1)
        mgr._share_p2l = lambda p2l, **kwargs: self.events.append("share")
        mgr._cohort_prepare = prepare
        mgr._cohort_accepts = vote
        mgr._update_chunk = update
        return mgr

    def _step(self):
        self.events.clear()
        self.mgr.on_forward_pass_end()
        return list(self.events)

    @staticmethod
    def _chunk(index, layer):
        go, chunk = f"vote:go{index}:True", f"vote:chunk{index}:True"
        return ["sync", go, f"update:[{layer}]", chunk]


class TestScaleReshuffle(_ElasticScaleEPLBCase):
    def _defer(self):
        self.mgr.defer_reshuffle_for_scale(2, logical_count=torch.zeros(1))

    def test_in_place_takes_one_prepare_vote_then_one_per_chunk(self):
        self.assertTrue(self.mgr.reshuffle_for_scale(2, logical_count=torch.zeros(1)))
        self.assertEqual(
            self.events,
            ["share", "vote:prepare:True", "update:[0, 1, 2]", "vote:chunk0:True"],
        )
        self.assertEqual(
            self.vote_args,
            [("reshuffle_prepare", 2, 60.0), ("chunk0", "round", 60.0)],
        )

    def test_owner_layout_failure_aborts_before_any_install(self):
        self.mgr._scaled_p2l = mock.Mock(side_effect=ValueError("no layout"))
        self.assertFalse(self.mgr.reshuffle_for_scale(2, logical_count=torch.zeros(1)))
        # Peers block on the shared map, so the owner shares even with no proposal.
        self.assertEqual(self.events, ["share", "vote:prepare:False"])

    def test_deferred_installs_one_chunk_per_forward_under_the_prepare_round(self):
        """A rank stepping a forward its peers skip must not strand them in a round
        it gave up on, nor hold their next batch for a full vote timeout."""
        self._defer()
        self.assertEqual(self._step(), [], "the first forward runs untouched")
        self.assertEqual(
            self._step(),
            ["sync", "share", "vote:prepare:True", "update:[0]", "vote:chunk0:True"],
        )
        self.assertEqual(self._step(), self._chunk(1, 1))
        self.assertEqual(self._step(), self._chunk(2, 2))
        self.assertEqual(self._step(), [], "back on the periodic schedule")
        self.assertEqual(
            self.vote_args,
            [
                ("reshuffle_prepare", 2, _SHORT),
                ("chunk0", "round", 60.0),
                ("go1", "round", _SHORT),
                ("chunk1", "round", 60.0),
                ("go2", "round", _SHORT),
                ("chunk2", "round", 60.0),
            ],
        )

    def test_a_scale_request_survives_disable_and_stops_at_the_next_vote(self):
        stops = {
            1: ["sync", "share", "vote:prepare:False"],
            2: ["sync", "vote:go1:False"],
        }
        for steps_before, expected in stops.items():
            with self.subTest(steps_before=steps_before):
                self.scale_pending = False
                self._defer()
                for _ in range(steps_before):
                    self._step()
                self.scale_pending = True
                # The scheduler's request path; peers may not have seen it yet.
                self.mgr.disable_rebalance("elastic EP scale-up is pending")
                self.assertEqual(self._step(), expected)
                self.assertFalse(self.mgr._deferred_scale_reshuffle_armed)

    def test_a_failed_chunk_raises_divergence_out_of_the_forward(self):
        self.fail_layers = {1}
        self._defer()
        self._step()
        self._step()
        with self.assertRaises(ExpertLayoutDivergence):
            self._step()


if __name__ == "__main__":
    unittest.main()
