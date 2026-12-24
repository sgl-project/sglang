"""CPU checks for two independent PP continuations, one partial row per batch."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from sglang.srt.managers.schedule_policies.rankers.shortest_prefill import (
    ShortestPrefillFirstRanker,
)
from sglang.srt.managers.scheduler_components.pp_chunk_pair import PPChunkPair
from sglang.srt.managers.scheduler_components.request_list import (
    IndexedReqList,
    ListKind,
    move,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

STEP = 8192


def _prompt(rid, total, cached):
    return SimpleNamespace(
        rid=rid,
        owner_list=None,
        session=None,
        beam_group=None,
        input_embeds=None,
        multimodal_inputs=None,
        bidir_prefix_len=-1,
        return_logprob=False,
        is_dllm=lambda: False,
        origin_input_ids=range(total),
        full_untruncated_fill_ids=range(total),
        output_ids=[],
        pp_linker_verdict_pending=False,
        pending_bootstrap=True,
        external_cache_hit_length=cached,
        prefix_len=cached,
        host_hit_length=0,
        extend_end=cached,
        arrival_processed_tokens=0,
    )


class TestPPChunkPair(unittest.TestCase):
    def setUp(self):
        self.pair = PPChunkPair()
        self.active = _prompt("long", STEP * 16, STEP * 2)
        self.head = _prompt("mid", STEP * 12, STEP * 10)
        self.s = SimpleNamespace(
            chunked_reqs=IndexedReqList(ListKind.CHUNKED),
            waiting_queue=IndexedReqList(ListKind.WAITING),
            truncation_align_size=128,
            schedule_planner=SimpleNamespace(
                ranker=ShortestPrefillFirstRanker(None, aging_factor=0.2)
            ),
            processed_tokens_counter=0,
        )
        move([self.active], self.s.chunked_reqs)
        move([self.head], self.s.waiting_queue)
        self.adder = SimpleNamespace(
            chunk_budget=lambda req: STEP, add_chunked_req=Mock()
        )

    def _choose(self, available=1):
        self.s.chunked_req = self.s.chunked_reqs[0]
        return self.pair.prepare(self.s, self.adder, available)

    def test_only_opted_in_deferred_minimax_pp4(self):
        import sglang.srt.managers.scheduler as module

        s = module.Scheduler.__new__(module.Scheduler)
        s.schedule_policy = "shortest-prefill-first"
        s.enable_priority_scheduling = False
        s.enable_unified_cache_external_linker = True
        s.model_config = SimpleNamespace(is_multimodal=False, hf_config=None)
        schedule = SimpleNamespace(
            chunked_prefill_size=STEP,
            prefill_decode_interval=0,
            prefill_decode_interval_min_bs=1,
            enable_mixed_chunk=False,
            enable_dynamic_chunking=False,
        )
        topology = SimpleNamespace(pp_size=4, tp_size=1)
        disagg = SimpleNamespace(disaggregation_mode="prefill")
        with (
            patch.object(module, "get_schedule", return_value=schedule),
            patch.object(module, "get_parallel", return_value=topology),
            patch.object(module, "get_disagg", return_value=disagg),
            patch.object(module, "get_resolved_model_impl", return_value=None),
            patch.object(module, "is_minimax_sparse", return_value=True),
            module.envs.SGLANG_M31_PP_PREFILL_STEP_TOKENS.override(0),
        ):
            for enabled, policy, pp, expected in (
                (False, "prefill_start", 4, False),
                (True, "early", 4, False),
                (True, "prefill_start", 1, False),
                (True, "prefill_start", 4, True),
                (True, "prefill_complete", 4, True),
            ):
                topology.pp_size = pp
                disagg.disaggregation_decode_allocation_policy = policy
                with module.envs.SGLANG_M31_PP_DUAL_CHUNK.override(enabled):
                    s.init_chunked_prefill()
                    self.assertEqual(isinstance(s.pp_chunk_pair, PPChunkPair), expected)
            s.schedule_policy = "uniboost"
            with module.envs.SGLANG_M31_PP_DUAL_CHUNK.override(True):
                s.init_chunked_prefill()
                self.assertIsNone(s.pp_chunk_pair)

    def test_second_prompt_runs_without_losing_original(self):
        self.assertIs(self._choose(), self.head)
        self.assertTrue(self.pair.may_interrupt(self.head, STEP))
        move([self.head], self.s.chunked_reqs, at=0)
        third = _prompt("third", STEP * 3, STEP)
        move([third], self.s.waiting_queue)
        for _ in range(2):
            self.assertIsNone(self._choose(available=0))
            self.adder.add_chunked_req.assert_called_once_with(self.active, 0, 128)
            self.adder.add_chunked_req.reset_mock()
        self.assertEqual(list(self.s.chunked_reqs), [self.head, self.active])
        move([self.head], IndexedReqList(ListKind.PREFILL_LAUNCHED))
        self.assertIsNone(self._choose())
        self.assertIs(self.s.chunked_req, self.active)
        self.assertIs(self._choose(), third)

    def test_failed_admission_never_skips_twice(self):
        self.assertIs(self._choose(), self.head)
        self.head.prefix_len = 0
        self.assertFalse(self.pair.may_interrupt(self.head, STEP))
        self.assertIsNone(self._choose())
        self.assertIs(self.active.owner_list, self.s.chunked_reqs)
        self.assertIs(self.head.owner_list, self.s.waiting_queue)

    def test_aging_keeps_a_long_waiter_first(self):
        self.s.processed_tokens_counter = self.head.arrival_processed_tokens = 80 * STEP
        self.assertIsNone(self._choose())
        self.head.arrival_processed_tokens = 0
        self.assertIs(self._choose(), self.head)

    def test_zero_hit_no_room_and_out_of_range_work(self):
        self.assertIsNone(self._choose(available=0))
        for cached in (None, 0, 7 * STEP, 11 * STEP):
            self.head.external_cache_hit_length = cached
            self.assertIsNone(self._choose())
        self.head.external_cache_hit_length = 8 * STEP
        self.assertIs(self._choose(), self.head)

    def test_no_interrupt_before_checkpoint_or_while_waiting_for_linker(self):
        self.active.extend_end += STEP
        self.assertIsNone(self._choose())
        self.active.prefix_len += STEP
        self.active.pp_linker_verdict_pending = True
        self.assertIsNone(self._choose())
        self.active.pp_linker_verdict_pending = False
        self.assertIs(self._choose(), self.head)

    def test_excludes_non_deferred_and_non_text(self):
        for req in (self.active, self.head):
            for field, value in (
                ("pending_bootstrap", False),
                ("input_embeds", object()),
                ("multimodal_inputs", object()),
                ("session", object()),
                ("bidir_prefix_len", 0),
                ("return_logprob", True),
                ("output_ids", [2]),
            ):
                previous = getattr(req, field)
                setattr(req, field, value)
                self.assertIsNone(self._choose())
                setattr(req, field, previous)

    def test_four_stages_use_published_boundary_for_ranking(self):
        for stage in range(4):
            self.pair = PPChunkPair()
            self.head.num_matched_prefix_tokens = stage * STEP
            self.head.prefix_len = stage * STEP
            self.head.host_hit_length = (10 - stage) * STEP
            self.assertIs(self._choose(), self.head)
            self.assertTrue(self.pair.may_interrupt(self.head, STEP))


if __name__ == "__main__":
    unittest.main()
