"""Adaptive PP producer budget with eight PP4 microbatch slots."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.managers.scheduler_components.pp_prefill_budget import PPPrefillBudget
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="base-a-test-cpu")

SMALL, FULL = 8192, 16384


def _policy(**changes):
    args = {
        "tokens": SMALL,
        "producer": True,
        "pp_size": 4,
        "page_size": 128,
        "chunk_size": FULL,
        "max_prefill_tokens": FULL,
        "dynamic": False,
        "mixed": False,
        "direct_linker": False,
    }
    return PPPrefillBudget.create(**(args | changes))


def _req(n, device=0, host=0):
    return SimpleNamespace(
        origin_input_ids=range(n),
        output_ids=[],
        full_untruncated_fill_ids=range(n),
        num_matched_prefix_tokens=device + host,
        prefix_len=device,
        host_hit_length=host,
        bidir_prefix_len=-1,
        multimodal_inputs=None,
        input_embeds=None,
    )


class TestPPPrefillBudget(unittest.TestCase):
    def setUp(self):
        self.policy = _policy()
        self.scheduler = SimpleNamespace(
            mbs=[None] * 8,
            last_mbs=[None] * 8,
            waiting_queue=[],
            chunked_req=None,
        )

    def test_only_pp_chunked_prefill_producer(self):
        for config in (
            {"tokens": 0},
            {"tokens": -1},
            {"producer": False},
            {"pp_size": 1},
            {"chunk_size": None},
            {"chunk_size": SMALL},
            {"max_prefill_tokens": SMALL},
            {"dynamic": True},
            {"mixed": True},
        ):
            with self.subTest(config=config):
                self.assertIsNone(_policy(**config))
        self.assertEqual(_policy(tokens=SMALL + 3).small, SMALL)

    def test_scheduler_launch_gate(self):
        import sglang.srt.managers.scheduler as sched

        scheduler = sched.Scheduler.__new__(sched.Scheduler)
        scheduler.page_size = 128
        scheduler.max_prefill_tokens = FULL
        scheduler.enable_unified_cache_external_linker = True
        scheduler.model_config = SimpleNamespace(is_multimodal=False)
        schedule = SimpleNamespace(
            chunked_prefill_size=FULL,
            prefill_decode_interval=0,
            prefill_decode_interval_min_bs=1,
            enable_mixed_chunk=False,
            enable_dynamic_chunking=False,
        )
        disagg = SimpleNamespace(disaggregation_mode="prefill")
        flag = sched.envs.SGLANG_PP_PREFILL_STEP_TOKENS
        with (
            patch.object(sched, "get_schedule", return_value=schedule),
            patch.object(
                sched, "get_parallel", return_value=SimpleNamespace(pp_size=4)
            ),
            patch.object(sched, "get_disagg", return_value=disagg),
            patch.object(sched, "get_resolved_model_impl", return_value=None),
        ):
            with flag.override(0):
                scheduler.init_chunked_prefill()
                self.assertIsNone(scheduler.pp_prefill_budget)
            with flag.override(SMALL):
                scheduler.init_chunked_prefill()
                self.assertEqual(
                    scheduler.pp_prefill_budget, _policy(direct_linker=True)
                )
                self.assertEqual(scheduler.chunked_prefill_size, FULL)
                disagg.disaggregation_mode = "decode"
                scheduler.init_chunked_prefill()
                self.assertIsNone(scheduler.pp_prefill_budget)

    def test_threshold_uses_uncached_tokens_and_pp_size(self):
        s = self.scheduler
        s.waiting_queue = [_req(65536, device=49152, host=8192)] * 11
        self.assertEqual(self.policy.start_pass(s, 0), SMALL)
        s.waiting_queue.append(_req(SMALL - 1))
        self.assertEqual(self.policy.start_pass(s, 0), SMALL)
        s.waiting_queue.append(_req(1))
        self.assertEqual(self.policy.start_pass(s, 0), FULL)
        self.assertEqual(self.policy.start_pass(s, 1), SMALL)

    def test_retired_slot_is_not_in_flight(self):
        s = self.scheduler
        s.mbs[2] = SimpleNamespace(extend_num_tokens=FULL)
        s.waiting_queue = [_req(SMALL)] * 10
        self.assertEqual(self.policy.start_pass(s, 0), FULL)
        s.last_mbs[2] = s.mbs[2]
        self.assertEqual(self.policy.start_pass(s, 0), SMALL)
        # A new batch with the same shape uses the slot again.
        s.mbs[2] = SimpleNamespace(extend_num_tokens=FULL)
        self.assertEqual(self.policy.start_pass(s, 0), FULL)

    def test_direct_linker_uses_only_pp0_published_boundary(self):
        policy = _policy(direct_linker=True)
        # PP0 had a longer match before applying the draft cap, and some
        # stages have a device miss or no ranking match under FCFS.
        for rank, local in enumerate((65536, 49152, 0, 32768)):
            for published, choice, adjusted in (
                (65536 - SMALL, SMALL, FULL),
                (32768, FULL, SMALL),
                (0, FULL, SMALL),
                (None, FULL, SMALL),
            ):
                with self.subTest(rank=rank, published=published):
                    req = _req(65536, device=local)
                    req.external_cache_hit_length = published
                    self.scheduler.waiting_queue = [req] * 4
                    self.assertEqual(policy.start_pass(self.scheduler, 0), choice)
                    adder = SimpleNamespace(
                        rem_input_tokens=FULL, rem_chunk_tokens=FULL
                    )
                    policy.step = FULL
                    self.assertTrue(policy.adjust(adder, req))
                    self.assertEqual(policy.step, adjusted)
                    self.assertEqual(adder.rem_chunk_tokens, adjusted)

    def test_warmup_pressure_and_drain_with_depth_four(self):
        # Replay the PP loop: schedule into i, retire (i + 1) % 8.
        s = self.scheduler
        choices = []
        for tick in range(18):
            choices.append(self.policy.start_pass(s, 0))
            i = tick % 8
            s.mbs[i] = SimpleNamespace(extend_num_tokens=FULL) if tick < 9 else None
            next_i = (i + 1) % 8
            s.last_mbs[next_i] = s.mbs[next_i]
        self.assertEqual(choices, [SMALL] * 6 + [FULL] * 5 + [SMALL] * 7)

    def test_partial_tail_counts_but_long_prompt_stays_small(self):
        s = self.scheduler
        s.waiting_queue = [_req(SMALL)] * 11
        s.chunked_req = _req(FULL, device=SMALL)
        self.assertEqual(self.policy.start_pass(s, 0), FULL)
        s.chunked_req = _req(FULL + 1, device=SMALL)
        self.assertEqual(self.policy.start_pass(s, 0), SMALL)

    def test_match_respects_host_hits_and_overfull_narrowing(self):
        adder = SimpleNamespace(rem_input_tokens=SMALL, rem_chunk_tokens=SMALL)
        hit = _req(65536, device=32768, host=16384)
        self.policy.step = FULL
        self.assertTrue(self.policy.adjust(adder, hit))
        self.assertEqual(self.policy.step, FULL)
        self.assertEqual(adder.rem_chunk_tokens, SMALL)
        # Already charged 8K. Defer this long prompt to a fresh small step.
        self.assertFalse(self.policy.adjust(adder, _req(FULL + 1)))
        self.assertEqual(self.policy.step, SMALL)
        self.assertEqual((adder.rem_input_tokens, adder.rem_chunk_tokens), (0, 0))

    def test_whole_prefill_widens_without_recrediting_prior_charges(self):
        adder = SimpleNamespace(
            rem_input_tokens=SMALL - 128, rem_chunk_tokens=SMALL - 128
        )
        req = _req(SMALL + 1)
        req.bidir_prefix_len = SMALL + 1
        self.policy.step = SMALL
        self.assertTrue(self.policy.adjust(adder, req))
        self.assertEqual(self.policy.step, FULL)
        self.assertEqual(adder.rem_input_tokens, FULL - 128)
        self.assertEqual(adder.rem_chunk_tokens, FULL - 128)


if __name__ == "__main__":
    unittest.main()
