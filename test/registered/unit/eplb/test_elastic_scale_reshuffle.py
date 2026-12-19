"""EPLB work an elastic scale runs between forward passes: the post-shrink reshuffle,
deferred out of the pause, and the shrink prestage during the drain."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

import sys
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

import sglang.srt.elastic_ep.elastic_ep as eep
import sglang.srt.eplb.eplb_manager as eplb_manager
from sglang.srt.environ import envs
from sglang.srt.eplb.eplb_manager import EPLBManager, ExpertLayoutDivergence
from sglang.test.test_utils import CustomTestCase

_LPLB_MODULE = "sglang.srt.model_executor.model_runner_components.moe_ep_setup"
# Three ranks of two slots shrinking to two. Layers 0 and 2 hold logicals 2 and 3
# only on the retiree; layer 1 is covered by the survivors already.
_P2L = [[0, 0, 1, 1, 2, 3], [0, 1, 2, 3, 0, 1], [1, 1, 0, 0, 3, 2]]
_SHORT = eplb_manager._DEFERRED_VOTE_TIMEOUT_S


class _ElasticScaleEPLBCase(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.events, self.vote_args, self.installed, self.flags = [], [], [], {}
        self.fail_layers = set()
        self.scale_pending = False
        self.pending_size = 2
        self.aligned = False
        self.now = 100.0
        # How many of the two peers saw a sparse forward gap at each go vote.
        self.sparse_peers = 0
        self.metadata = SimpleNamespace(
            num_physical_experts=6,
            num_logical_experts=4,
            ep_size=3,
            physical_to_logical_map=torch.tensor(_P2L),
        )

        def init_by_mapping(model_config, p2l, *, moe_ep_rank):
            self.installed.append(p2l.clone())
            return "new_metadata"

        state = eplb_manager.ElasticEPStateManager
        clock = SimpleNamespace(monotonic=lambda: self.now, perf_counter=lambda: 0.0)
        device = SimpleNamespace(synchronize=lambda: self.events.append("sync"))
        parallel = SimpleNamespace(tp_rank=0, ep_join_rank_offset=0)
        for patch in (
            mock.patch.object(
                eplb_manager,
                "get_global_expert_location_metadata",
                lambda: self.metadata,
            ),
            mock.patch.object(state, "is_scale_pending", lambda: self.scale_pending),
            mock.patch.object(state, "get_pending_ep_size", lambda: self.pending_size),
            mock.patch.object(state, "get_effective_ep_size", lambda: 3),
            mock.patch.object(eep, "shrink_drain_aligned", lambda: self.aligned),
            mock.patch.object(eep, "live_cohort_size", lambda: 3),
            mock.patch.object(eplb_manager, "time", clock),
            mock.patch.object(eplb_manager.dist, "get_rank", lambda: 0),
            mock.patch.object(eplb_manager, "get_parallel", lambda: parallel),
            mock.patch.object(
                eplb_manager.ExpertLocationMetadata, "init_by_mapping", init_by_mapping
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
        mgr._shrink_prestage_finished_at = float("-inf")
        mgr._shrink_prestage_progress_at = float("-inf")
        mgr.reset_generator()

        def prepare(ok, cohort_size, timeout_s, *, tag="reshuffle_prepare", label=""):
            self.events.append(f"vote:prepare:{ok}")
            self.vote_args.append((tag, cohort_size, timeout_s))
            return ok, "round"

        def vote(ok, cohort_size, tag, *, round_key=None, timeout_s=60.0, label=""):
            self.events.append(f"vote:{tag}:{ok}")
            self.vote_args.append((tag, round_key, timeout_s))
            return ok

        def verdict(ok, cohort_size, tag, *, flag=None, **kwargs):
            if flag is not None:
                self.flags[tag] = flag
            accepted = vote(ok, cohort_size, tag, **kwargs)
            return accepted, bool(accepted and flag and self.sparse_peers == 2)

        def update(metadata, layer_ids, init_lplb_solvers, *, flat):
            self.events.append(f"update:{layer_ids}")
            if self.fail_layers.intersection(layer_ids):
                raise RuntimeError("p2p failed")

        mgr._scaled_p2l = lambda metadata, logical_count: torch.tensor(_P2L).flip(1)
        mgr._share_p2l = lambda p2l, **kwargs: self.events.append("share")
        mgr._cohort_prepare = prepare
        mgr._cohort_accepts = vote
        mgr._cohort_verdict = verdict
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


class TestShrinkPrestage(_ElasticScaleEPLBCase):
    def test_waits_for_drain_then_installs_the_repair_one_layer_per_forward(self):
        self.assertEqual(self._step(), [], "not every rank is in DRAIN yet")
        self.aligned = True
        self.assertEqual(
            self._step(),
            ["vote:prepare:True", "sync", "update:[0]", "vote:chunk0:True"],
        )
        self.assertEqual(self._step(), self._chunk(1, 2))
        self.assertFalse(self.mgr._shrink_prestage_armed)
        self.assertEqual(self._step(), [], "once per DRAIN")
        (p2l,) = self.installed
        expected = torch.tensor(_P2L)
        expected[0, :4] = torch.tensor([2, 0, 3, 1])
        expected[2, :4] = torch.tensor([2, 1, 3, 0])
        self.assertTrue(torch.equal(p2l, expected))
        self.assertEqual(
            self.vote_args,
            [
                ("shrink_prestage", 3, _SHORT),
                ("chunk0", "round", 60.0),
                ("go1", "round", _SHORT),
                ("chunk1", "round", 60.0),
            ],
        )
        self.aligned = False
        self._step()
        self.aligned = True
        self.assertIn("vote:prepare:True", self._step(), "re-arms on the next DRAIN")

    def test_survives_a_rank_local_disable_and_stops_when_the_shrink_changes(self):
        self.aligned = True
        self._step()
        self.mgr.disable_rebalance("elastic EP scale-up is pending")
        self.pending_size = None
        self.assertEqual(self._step(), ["sync", "vote:go1:False"])
        self.assertFalse(self.mgr._shrink_prestage_armed)

    def test_takes_no_votes_and_never_holds_drain_when_off_or_not_needed(self):
        for case in ("disabled", "covered"):
            enabled = case != "disabled"
            with (
                self.subTest(case=case),
                envs.SGLANG_ELASTIC_SHRINK_PRESTAGE.override(enabled),
            ):
                if case == "covered":
                    self.metadata.physical_to_logical_map = torch.tensor(
                        [[0, 1, 2, 3, 0, 1]]
                    )
                self.mgr = self._manager()
                self.aligned = True
                self.assertEqual(self._step(), [])
                self.assertTrue(self.mgr.shrink_prestage_settled(self.now))

    def test_drain_holds_until_this_drain_finishes_the_prestage(self):
        since = self.now
        self.assertFalse(self.mgr.shrink_prestage_settled(since))
        self.aligned = True
        self._step()
        self.assertFalse(self.mgr.shrink_prestage_settled(since))
        self.now += 0.1
        self._step()
        self.assertTrue(self.mgr.shrink_prestage_settled(since))
        self.assertFalse(
            self.mgr.shrink_prestage_settled(self.now + 1.0),
            "a later DRAIN does not count an earlier prestage",
        )

    def test_drain_stops_holding_after_the_arm_stall_or_total_budget(self):
        since, settled = self.now, self.mgr.shrink_prestage_settled
        with (
            envs.SGLANG_ELASTIC_SHRINK_PRESTAGE_ARM_S.override(1.0),
            envs.SGLANG_ELASTIC_SHRINK_PRESTAGE_STALL_S.override(3.0),
            envs.SGLANG_ELASTIC_SHRINK_PRESTAGE_MAX_S.override(10.0),
        ):
            for progress_at, now, expected, why in (
                (None, 0.9, False, "an idle cohort, within the arm budget"),
                (None, 1.1, True, "an idle cohort, past the arm budget"),
                (0.5, 3.4, False, "armed, within the stall budget"),
                (0.5, 3.6, True, "stalled"),
                (9.0, 9.5, False, "progressing, within the total budget"),
                (9.0, 10.5, True, "a trickle of progress, past the total budget"),
            ):
                if progress_at is not None:
                    self.mgr._shrink_prestage_progress_at = since + progress_at
                self.now = since + now
                self.assertEqual(settled(since), expected, why)

    def test_installs_the_rest_at_once_only_when_every_rank_sees_sparse_forwards(self):
        self.metadata.physical_to_logical_map = torch.tensor([[0, 0, 1, 1, 2, 3]] * 4)
        self.aligned = True
        self._step()
        self.now += 1.0
        self.sparse_peers = 1
        self.assertEqual(self._step(), self._chunk(1, 1), "one dense peer")
        self.now += 1.0
        self.sparse_peers = 2
        self.assertEqual(
            self._step(), self._chunk(2, 2) + ["update:[3]", "vote:chunk3:True"]
        )
        self.assertEqual(self.flags, {"go1": True, "go2": True})
        self.assertFalse(self.mgr._shrink_prestage_armed)


if __name__ == "__main__":
    unittest.main()
