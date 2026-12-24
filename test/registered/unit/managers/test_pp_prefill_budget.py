"""Adaptive PP producer budget with eight PP4 microbatch slots."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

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
        flag = sched.envs.SGLANG_M31_PP_PREFILL_STEP_TOKENS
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
        self.assertEqual(self.policy.choose(s, 0), SMALL)
        s.waiting_queue.append(_req(SMALL - 1))
        self.assertEqual(self.policy.choose(s, 0), SMALL)
        s.waiting_queue.append(_req(1))
        self.assertEqual(self.policy.choose(s, 0), FULL)
        self.assertEqual(self.policy.choose(s, 1), SMALL)

    def test_retired_slot_is_not_in_flight(self):
        s = self.scheduler
        s.mbs[2] = SimpleNamespace(extend_num_tokens=FULL)
        s.waiting_queue = [_req(SMALL)] * 10
        self.assertEqual(self.policy.choose(s, 0), FULL)
        s.last_mbs[2] = s.mbs[2]
        self.assertEqual(self.policy.choose(s, 0), SMALL)
        # A new batch with the same shape uses the slot again.
        s.mbs[2] = SimpleNamespace(extend_num_tokens=FULL)
        self.assertEqual(self.policy.choose(s, 0), FULL)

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
                    self.assertEqual(policy.choose(self.scheduler, 0), choice)
                    adder = SimpleNamespace(
                        rem_input_tokens=FULL, rem_chunk_tokens=FULL
                    )
                    self.assertEqual(policy.adjust(adder, req, FULL), adjusted)
                    self.assertEqual(adder.rem_chunk_tokens, adjusted)

    def test_warmup_pressure_and_drain_with_depth_four(self):
        # Replay the PP loop: schedule into i, retire (i + 1) % 8.
        s = self.scheduler
        choices = []
        for tick in range(18):
            choices.append(self.policy.choose(s, 0))
            i = tick % 8
            s.mbs[i] = SimpleNamespace(extend_num_tokens=FULL) if tick < 9 else None
            next_i = (i + 1) % 8
            s.last_mbs[next_i] = s.mbs[next_i]
        self.assertEqual(choices, [SMALL] * 6 + [FULL] * 5 + [SMALL] * 7)

    def test_partial_tail_counts_but_long_prompt_stays_small(self):
        s = self.scheduler
        s.waiting_queue = [_req(SMALL)] * 11
        s.chunked_req = _req(FULL, device=SMALL)
        self.assertEqual(self.policy.choose(s, 0), FULL)
        s.chunked_req = _req(FULL + 1, device=SMALL)
        self.assertEqual(self.policy.choose(s, 0), SMALL)

    def test_match_respects_host_hits_and_overfull_narrowing(self):
        adder = SimpleNamespace(rem_input_tokens=SMALL, rem_chunk_tokens=SMALL)
        hit = _req(65536, device=32768, host=16384)
        self.assertEqual(self.policy.adjust(adder, hit, FULL), FULL)
        self.assertEqual(adder.rem_chunk_tokens, SMALL)
        # Already charged 8K. Defer this long prompt to a fresh small step.
        self.assertEqual(self.policy.adjust(adder, _req(FULL + 1), FULL), SMALL)
        self.assertEqual((adder.rem_input_tokens, adder.rem_chunk_tokens), (0, 0))

    def test_whole_prefill_widens_without_recrediting_prior_charges(self):
        adder = SimpleNamespace(
            rem_input_tokens=SMALL - 128, rem_chunk_tokens=SMALL - 128
        )
        req = _req(SMALL + 1)
        req.bidir_prefix_len = SMALL + 1
        self.assertEqual(self.policy.adjust(adder, req, SMALL), FULL)
        self.assertEqual(adder.rem_input_tokens, FULL - 128)
        self.assertEqual(adder.rem_chunk_tokens, FULL - 128)


class TestDraftBoundaryObservation(unittest.TestCase):
    def _arrival(
        self,
        images,
        target,
        *,
        observe=True,
        start=4096,
        admitted=None,
        select_earlier=False,
        stored=None,
    ):
        import sglang.srt.managers.scheduler as sched
        from sglang.srt.mem_cache.storage.mooncake_store.minimax_draft_state import (
            state_keys,
        )
        from sglang.srt.mem_cache.storage.mooncake_store.minimax_pp_store import (
            StoreObserver,
        )

        # At 9,501 tokens PP0 can query up to 9,472. Safe rebuild is 5,248.
        req = SimpleNamespace(
            origin_input_ids=range(9501),
            extra_key="private",
            multimodal_inputs=None,
            positional_embed_overrides=None,
            _compute_max_prefix_len=Mock(return_value=9500),
            m31_draft_restore_tokens=0,
            external_cache_store_start=start,
            external_cache_store_prefix=stored,
            host_loaded_length=0,
        )
        keys = set(state_keys(req, images))
        probe = Mock(side_effect=lambda ks: [int(key in keys) for key in ks])
        observer = StoreObserver(0, 128) if observe else None
        linker = SimpleNamespace(
            m31_ring=True,
            m31_observer=observer,
            m31_select_earlier_draft=select_earlier,
            _m31_pp_stores=SimpleNamespace(probe_draft=probe),
        )
        scheduler = sched.Scheduler.__new__(sched.Scheduler)
        scheduler.tree_cache = SimpleNamespace(
            linker=SimpleNamespace(cache_linker=linker)
        )

        def match(*args, **kwargs):
            req.external_cache_hit_length = min(target, req.m31_draft_prefix_cap)

        req.init_next_round_input = Mock(side_effect=match)
        wire = SimpleNamespace()
        with patch.object(
            sched, "get_parallel", return_value=SimpleNamespace(pp_rank=0)
        ):
            scheduler._bind_pp_linker_arrival(req, wire, batch_ingress=False)
        probe.assert_called_once()
        req.init_next_round_input.assert_called_once()
        self.assertFalse(hasattr(wire, "_m31_boundary_sample"))
        self.assertIsNone(getattr(req, "_m31_earlier_images", None))
        if select_earlier:
            from sglang.srt.managers.req import Req

            # Every rank replays the original arrival lookup cap before using
            # PP0's exact selected boundary. Peers must never probe the Store.
            for rank in (1, 2, 3):
                peer = SimpleNamespace(
                    origin_input_ids=req.origin_input_ids,
                    m31_draft_restore_tokens=0,
                )
                replayed = []
                peer.init_next_round_input = lambda *a, **kw: replayed.append(
                    peer.m31_draft_prefix_cap
                )
                with patch.object(
                    sched, "get_parallel", return_value=SimpleNamespace(pp_rank=rank)
                ):
                    scheduler._bind_pp_linker_arrival(peer, wire, batch_ingress=False)
                self.assertEqual(replayed, [wire.m31_draft_prefix_cap])
                self.assertEqual(peer.m31_draft_prefix_cap, req.m31_draft_prefix_cap)
                self.assertEqual(
                    peer.m31_draft_restore_tokens, req.m31_draft_restore_tokens
                )
                self.assertEqual(
                    peer.external_cache_hit_length, req.external_cache_hit_length
                )
                self.assertEqual(
                    peer.external_cache_store_prefix, req.external_cache_store_prefix
                )
                self.assertEqual(
                    Req.pp_linker_owed_verdict_end(peer),
                    Req.pp_linker_owed_verdict_end(req),
                )
            probe.assert_called_once()
        if observer is None:
            req._compute_max_prefix_len.assert_not_called()
            self.assertFalse(hasattr(req, "_m31_boundary_sample"))
            return wire, None
        req.prefix_len = req.external_cache_hit_length if admitted is None else admitted
        observer.admission(req)
        self.assertIsNone(req._m31_boundary_sample)
        return wire, observer.totals

    def test_newer_image_overshoots_earlier_image_is_available(self):
        baseline, _ = self._arrival([6400, 7680, 9216], 8192, observe=False)
        with self.assertLogs(
            "sglang.srt.mem_cache.storage.mooncake_store", "INFO"
        ) as logs:
            wire, stats = self._arrival([6400, 7680, 9216], 8192)
        self.assertEqual(wire, baseline)
        self.assertEqual(wire.external_cache_hit_length, 5248)
        self.assertEqual(stats["boundary"]["earlier_tokens"], 7680 - 5248)
        self.assertEqual(stats["boundary"]["clipped"], 8192 - 5248)
        self.assertIn("latest=9216 target=8192 usable=7680", str(logs.output))
        self.assertNotIn("private", str(logs.output))

    def test_missing_image_only_bounds_unknown_residency(self):
        for target, upper in ((9472, 4224), (5248, 4224), (5120, 0)):
            with self.subTest(target=target):
                _, stats = self._arrival([], target)
                self.assertEqual(stats["boundary"]["absent_cap_upper"], upper)
                self.assertEqual(stats["boundary"]["clipped"], 0)
                self.assertEqual(stats["boundary"]["earlier_tokens"], 0)

    def test_selects_latest_common_checkpoint_with_or_without_telemetry(self):
        images = [6400, 7680, 9216]
        for target, expected in (
            (8192, 7680),
            (7680, 7680),
            (7552, 6400),
            (6400, 6400),
        ):
            with self.subTest(target=target):
                wire, stats = self._arrival(images, target, select_earlier=True)
                no_stats, _ = self._arrival(
                    images, target, observe=False, select_earlier=True
                )
                self.assertEqual(wire, no_stats)
                self.assertEqual(wire.m31_draft_prefix_cap, 9216)
                self.assertEqual(wire.external_cache_hit_length, expected)
                self.assertEqual(stats["admit"]["checkpoint"], 1)
                self.assertEqual(stats["boundary"]["earlier_tokens"], 0)
                self.assertEqual(stats["boundary"]["selected_tokens"], expected - 5248)

    def test_preserves_latest_or_exact_rebuild_when_no_earlier_image_fits(self):
        for images, target in (
            ([], 8192),
            ([9216], 8192),
            ([6400, 9216], 6144),
            ([6400, 9216], 4992),
            ([6400, 9216], 9216),
        ):
            with self.subTest(images=images, target=target):
                original, _ = self._arrival(images, target)
                wire, stats = self._arrival(images, target, select_earlier=True)
                self.assertEqual(wire, original)
                self.assertEqual(stats["boundary"]["selected_earlier"], 0)

    def test_exact_checkpoint_and_unusable_images_have_no_earlier_credit(self):
        for images, target in (([8192], 8192), ([9216], 8192), ([6400], 6144)):
            with self.subTest(images=images):
                _, stats = self._arrival(images, target)
                self.assertEqual(stats["boundary"]["earlier_tokens"], 0)
                self.assertEqual(stats["boundary"]["absent_cap_upper"], 0)
                self.assertEqual(
                    stats["admit"]["checkpoint"], int(images[-1] == target)
                )

    def test_partial_store_prefix_leaves_a_draft_window_to_rebuild(self):
        # (checkpoints, target, stored) -> stored length published to every stage.
        for images, target, stored, expected in (
            ([8192], 8192, 8192, 8192),  # Whole: the checkpoint applies.
            ([8192], 8192, 7680, 5248),  # Short of it: rebuild from safe.
            ([8192], 8192, 4992, 4992),
            ([9216], 8192, 6144, 6144),  # Boundary already clipped to safe.
            ([8192], 8192, None, 0),
        ):
            with self.subTest(stored=stored):
                wire, _ = self._arrival(
                    images, target, stored=stored, select_earlier=True
                )
                self.assertEqual(wire.external_cache_store_prefix, expected)

    def test_unreachable_checkpoint_is_dropped_inside_the_rebuild_window(self):
        from sglang.srt.managers.scheduler import Scheduler

        # Safe rebuild is 5,248 and the checkpoint is at 8,192.
        for prefix, loaded, slot, dropped in (
            (8192, 0, None, False),
            (0, 8192, None, False),
            (6144, 0, None, True),
            (4096, 2048, None, True),
            (5248, 0, None, False),
            (0, 0, None, False),
            (6144, 0, 3, False),  # A running chunk keeps its draft history.
        ):
            with self.subTest(prefix=prefix, loaded=loaded, slot=slot):
                req = SimpleNamespace(
                    origin_input_ids=range(9501),
                    m31_draft_restore_tokens=8192,
                    m31_draft_prefix_cap=8192,
                    prefix_len=prefix,
                    host_hit_length=loaded,
                    kv=SimpleNamespace(req_pool_idx=slot),
                )
                self.assertEqual(Scheduler._drop_unreachable_draft(req), dropped)
                self.assertEqual(req.m31_draft_restore_tokens, 0 if dropped else 8192)
                self.assertEqual(req.m31_draft_prefix_cap, 5248 if dropped else 8192)

    def test_anchor_loss_excludes_prefix_clipped_to_device(self):
        _, stats = self._arrival([9216], 8192, start=6144, admitted=4096)
        self.assertEqual(stats["admit"]["lost_device"], 5248 - 4096)
        self.assertEqual(stats["admit"]["lost_anchor_tail"], 0)
        _, stats = self._arrival([8192], 8192, start=6144, admitted=4096)
        self.assertEqual(stats["admit"]["lost_anchor"], 8192 - 4096)
        self.assertEqual(stats["admit"]["lost_anchor_tail"], 8192 - 6144)


if __name__ == "__main__":
    unittest.main()
