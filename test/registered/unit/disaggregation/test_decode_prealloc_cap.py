"""Unit tests for TP-deterministic Decode prealloc KV cap and aging."""

from __future__ import annotations

import unittest
from types import SimpleNamespace

from sglang.srt.disaggregation.decode import DecodePreallocQueue


class _FakeQueue:
    def __init__(self, items=None):
        self._items = list(items or [])

    def __bool__(self):
        return bool(self._items)

    def __len__(self):
        return len(self._items)

    def __iter__(self):
        return iter(self._items)

    def items(self):
        return list(self._items)

    def extend(self, more):
        self._items.extend(more)

    def remove(self, item):
        self._items.remove(item)


class _FakeDecodeReq:
    def __init__(self, rid: str, fill_len: int, l1_prefix_len: int = 0):
        self.waiting_for_input = True
        self.is_rebootstrap = False
        self.host_staged = False
        self.prefix_match = None
        self.metadata_buffer_index = None
        self.awaiting_publish = False
        self.kv_receiver = SimpleNamespace(
            supports_host_destination=False,
            prefill_info=None,
            poll=lambda: 0,
            clear=lambda: None,
        )
        self.req = SimpleNamespace(
            rid=rid,
            origin_input_ids=[0] * fill_len,
            fill_ids=[0] * fill_len,
            output_ids=[],
            finished_reason=None,
            lock=None,
            lora_id=None,
            priority=0,
            extend_end=fill_len,
            _l1_prefix_len=l1_prefix_len,
            kv=SimpleNamespace(protect_prefix=lambda _n: None),
            time_stats=SimpleNamespace(set_decode_transfer_queue_entry_time=lambda: None),
            sampling_params=SimpleNamespace(max_new_tokens=64),
        )


def _make_prealloc_queue(
    total_kv_tokens: int,
    initial_prealloc_used: int,
    initial_inflight: int,
    pending: list[_FakeDecodeReq],
    *,
    enable_radix: bool = True,
):
    q = object.__new__(DecodePreallocQueue)
    q.pp_size = 1
    q.queue = _FakeQueue(pending)
    q.retracted_queue = _FakeQueue()
    q.transfer_queue = SimpleNamespace(
        queue=_FakeQueue([SimpleNamespace() for _ in range(initial_inflight)])
    )
    q.scheduler = SimpleNamespace(
        max_total_num_tokens=total_kv_tokens,
        running_batch=SimpleNamespace(reqs=[]),
        enable_priority_scheduling=False,
        enable_hisparse=False,
        enable_lora=False,
        enable_decode_hicache=False,
    )
    q._defer_publish = False
    q.draft_kv_ring = None
    q.corrector_context = None
    q.req_to_metadata_buffer_idx_allocator = SimpleNamespace(available_size=lambda: 1024)
    q.req_to_token_pool = SimpleNamespace(available_size=lambda: 1024)
    q.token_to_kv_pool_allocator = SimpleNamespace(page_size=128, state=None)
    q.kv_manager = SimpleNamespace(enable_deferred_decode_kv_release=False)

    unlocked: list[str] = []
    budget_refreshes = [0]
    prealloc_used = [initial_prealloc_used]

    q.tree_cache = SimpleNamespace(
        unlock=lambda lock: unlocked.append(lock),
    )

    q._resolve_pending_reqs = lambda: None
    q._update_handshake_waiters = lambda *_a, **_kw: None
    q._uses_swa_tail_prealloc = lambda: False
    q._uses_swa_reservation = lambda: False
    q._hicache_pending_restore_tokens = lambda: 0
    q.pre_allocated_token_counts = lambda windows=(): (prealloc_used[0], {})

    def _budgets(**_kw):
        budget_refreshes[0] += 1
        return total_kv_tokens - prealloc_used[0]

    q._allocatable_token_budgets = _budgets
    q._match_prefix_and_lock = lambda req: (
        setattr(req, "lock", f"lock:{req.rid}") or None,
        SimpleNamespace(
            prefix_indices=None,
            l1_prefix_len=req._l1_prefix_len,
            decode_prefix_len=req._l1_prefix_len,
            restore_token_count=0,
        ),
    )[1]
    q._required_alloc_tokens = lambda *, fill_len, prefix_len: max(0, fill_len - prefix_len)
    q._required_admission_tokens = lambda _req, req_alloc, _pl, _rt: req_alloc
    q._pending_state_slots = lambda _req: 0
    q._prealloc_demand = lambda _req, full, **_kw: full
    q._prealloc_reservation_fits = (
        lambda demand, *, full_allocatable_tokens, **_kw: demand <= full_allocatable_tokens
    )
    q._reclaim_prealloc_capacity = lambda *_a, **_kw: None

    def _pre_alloc(req, _pi, pl, _tpl):
        prealloc_used[0] += max(0, len(req.origin_input_ids) - pl)
        return []

    q._pre_alloc = _pre_alloc
    q._publish_destination = lambda **_kw: None
    q.note_destinations_queued = lambda _n: None
    q._enable_radix = enable_radix
    return q, unlocked, budget_refreshes, prealloc_used


class TestDecodePreallocCap(unittest.TestCase):
    def _run_pop(self, q, dst, *, enable_radix: bool = True):
        from unittest.mock import patch

        disagg_cfg = SimpleNamespace(
            disaggregation_decode_host_receive_threshold=1.0,
            disaggregation_decode_enable_radix_cache=enable_radix,
        )
        with (
            patch("sglang.srt.disaggregation.decode.get_disagg", return_value=disagg_cfg),
            patch("sglang.srt.disaggregation.decode.ensure_mamba_capacity", return_value=True),
            patch("sglang.srt.disaggregation.decode._is_fake_transfer", return_value=False),
            patch("sglang.srt.disaggregation.decode.pre_alloc_fill_len", side_effect=lambda r: len(r.origin_input_ids)),
            patch(
                "sglang.srt.disaggregation.decode.move",
                side_effect=lambda items, target: (
                    [q.queue.remove(x) for x in items],
                    target.extend(items),
                ),
            ),
        ):
            return q.move_preallocated(dst)

    def test_cap_bypasses_long_heads_for_short_and_warm_and_ages_to_progress(self):
        total = 1_000_000
        # Already at 500K prealloc (50%), cap is 550K (55%), 4 inflight.
        long_cold = _FakeDecodeReq("long_cold", 300_000, l1_prefix_len=128)
        short_req = _FakeDecodeReq("short_req", 8_000, l1_prefix_len=0)
        warm_long = _FakeDecodeReq("warm_long", 250_000, l1_prefix_len=246_000)
        q, unlocked, refreshes, _ = _make_prealloc_queue(
            total, 500_000, 4, [long_cold, short_req, warm_long]
        )
        dst = q.transfer_queue.queue

        admitted, failed = self._run_pop(q, dst)
        self.assertEqual(failed, [])
        # long_cold skipped & unlocked (with budget refresh), short_req + warm_long admitted!
        self.assertEqual([r.req.rid for r in admitted], ["short_req", "warm_long"])
        self.assertEqual(unlocked, ["lock:long_cold"])
        self.assertIsNone(long_cold.req.lock)
        self.assertEqual(long_cold._prealloc_aging_skips, 1)
        self.assertGreaterEqual(refreshes[0], 3)

        # After 255 more ticks (total 256 skips), long_cold ages out and makes progress!
        for _ in range(255):
            adm, _ = self._run_pop(q, dst)
            self.assertEqual(adm, [])
        self.assertEqual(long_cold._prealloc_aging_skips, 256)

        adm, _ = self._run_pop(q, dst)
        self.assertEqual([r.req.rid for r in adm], ["long_cold"])

    def test_over_64_long_heads_short_bypasses_and_single_head_ages_without_stampede(self):
        total = 10_000_000
        # 65 long heads (>64) followed by a short follower.
        longs = [_FakeDecodeReq(f"long_{i}", 300_000) for i in range(65)]
        short_tail = _FakeDecodeReq("short_tail", 4_000)
        q, _, _, prealloc_used = _make_prealloc_queue(
            total, 5_400_000, 4, [*longs, short_tail], enable_radix=False
        )
        dst = q.transfer_queue.queue

        # Tick 1: all 65 longs skip, short_tail admits immediately, and ONLY long_0 ages.
        admitted, _ = self._run_pop(q, dst, enable_radix=False)
        self.assertEqual([r.req.rid for r in admitted], ["short_tail"])
        self.assertEqual(longs[0]._prealloc_aging_skips, 1)
        self.assertEqual(getattr(longs[1], "_prealloc_aging_skips", 0), 0)
        self.assertEqual(getattr(longs[64], "_prealloc_aging_skips", 0), 0)

        # After 255 more ticks, ONLY long_0 ages out (no stampede of long_1..long_64!).
        for _ in range(255):
            adm, _ = self._run_pop(q, dst, enable_radix=False)
            self.assertEqual(adm, [])
        prealloc_used[0] = 5_400_000  # keep cap active
        admitted, _ = self._run_pop(q, dst, enable_radix=False)
        self.assertEqual([r.req.rid for r in admitted], ["long_0"])
        self.assertEqual(longs[1]._prealloc_aging_skips, 1)
        self.assertEqual(getattr(longs[2], "_prealloc_aging_skips", 0), 0)

    def test_aged_head_waits_for_delayed_kv_release_then_admits_head_and_followers(self):
        total = 1_000_000
        # Physical KV is tight: 550K prealloc + 350K running = 900K used (only 100K free).
        # long_0 (300K) cannot physically fit until running KV releases, while short_late (8K) would.
        long_0 = _FakeDecodeReq("long_0", 300_000)
        long_1 = _FakeDecodeReq("long_1", 300_000)
        short_early = _FakeDecodeReq("short_early", 8_000)
        q, _, _, prealloc_used = _make_prealloc_queue(
            total, 550_000, 4, [long_0, long_1, short_early], enable_radix=False
        )
        running_used = [350_000]
        q._allocatable_token_budgets = (
            lambda **_kw: total - prealloc_used[0] - running_used[0]
        )
        dst = q.transfer_queue.queue

        # Tick 1: before aging out, short_early bypasses both longs while physical KV is tight.
        admitted, _ = self._run_pop(q, dst, enable_radix=False)
        self.assertEqual([r.req.rid for r in admitted], ["short_early"])
        self.assertEqual(long_0._prealloc_aging_skips, 1)

        # Advance long_0 to 256 skips.
        for _ in range(255):
            adm, _ = self._run_pop(q, dst, enable_radix=False)
            self.assertEqual(adm, [])
        self.assertEqual(long_0._prealloc_aging_skips, 256)

        # Now short_late arrives while only 92K physical KV is free (< 300K for long_0).
        short_late = _FakeDecodeReq("short_late", 8_000)
        q.queue.extend([short_late])

        # For 5 delayed-release ticks, aged long_0 holds priority (breaks before short_late)
        # so short followers cannot steal freed slices and starve long_0 indefinitely.
        wait_ticks = 0
        for _ in range(5):
            adm, _ = self._run_pop(q, dst, enable_radix=False)
            self.assertEqual(adm, [])
            wait_ticks += 1
        self.assertEqual(wait_ticks, 5)

        # Delayed KV release: running requests free 250K -> 342K free (>= 300K + 8K).
        running_used[0] -= 250_000
        adm, _ = self._run_pop(q, dst, enable_radix=False)
        # On the exact release tick, aged long_0 admits, long_1 skips under cap (ages to 1),
        # and short_late bypasses long_1 and admits in the SAME tick!
        self.assertEqual([r.req.rid for r in adm], ["long_0", "short_late"])
        self.assertEqual(long_1._prealloc_aging_skips, 1)

    def test_hard_cap_and_inflight_cap_protect_decode_vram_and_radix_cache(self):
        total = 1_000_000
        # At 56% prealloc with 8 inflight, even short requests must stop admitting
        # so Decode retains >=45% VRAM for running decodes and L1 radix cache.
        short_a = _FakeDecodeReq("short_a", 8_000)
        q, _, _, _ = _make_prealloc_queue(
            total, 560_000, 8, [short_a], enable_radix=False
        )
        adm, failed = self._run_pop(q, q.transfer_queue.queue, enable_radix=False)
        self.assertEqual(failed, [])
        self.assertEqual(adm, [])

        # At 36 inflight (even with low prealloc KV), stop admitting to prevent
        # Prefill #inflight-req from spiking to 96+ and saturating Prefill VRAM.
        short_b = _FakeDecodeReq("short_b", 8_000)
        q2, _, _, _ = _make_prealloc_queue(
            total, 100_000, 36, [short_b], enable_radix=False
        )
        adm2, failed2 = self._run_pop(q2, q2.transfer_queue.queue, enable_radix=False)
        self.assertEqual(failed2, [])
        self.assertEqual(adm2, [])

    def test_hard_kv_head_skips_and_ages_for_fitting_follower_and_delayed_release(self):
        # 8 inflight, 400K/1M reserved (< 55% hard cap), 300K head exceeds 55% alone,
        # 8K follower fits cleanly under 55%. Head must skip & age so follower admits,
        # then once aged to 256 skips, hold priority under tight physical KV until release.
        total = 1_000_000
        head = _FakeDecodeReq("head_300k", 300_000)
        follower = _FakeDecodeReq("short_8k", 8_000)
        q, _, _, prealloc_used = _make_prealloc_queue(
            total, 400_000, 8, [head, follower], enable_radix=False
        )
        running_used = [400_000]  # 800K total used -> only 200K physical free (<300K)
        q._allocatable_token_budgets = (
            lambda **_kw: total - prealloc_used[0] - running_used[0]
        )
        dst = q.transfer_queue.queue

        adm, failed = self._run_pop(q, dst, enable_radix=False)
        self.assertEqual(failed, [])
        self.assertEqual([r.req.rid for r in adm], ["short_8k"])
        self.assertEqual(head._prealloc_aging_skips, 1)

        # Age head to 256 skips while physical KV stays tight.
        for _ in range(255):
            adm, _ = self._run_pop(q, dst, enable_radix=False)
            self.assertEqual(adm, [])
        self.assertEqual(head._prealloc_aging_skips, 256)

        # Late short follower arrives while head is aged and physical KV is tight:
        # aged head holds priority (breaks) until delayed KV release arrives.
        short_late = _FakeDecodeReq("short_late", 8_000)
        q.queue.extend([short_late])
        adm, _ = self._run_pop(q, dst, enable_radix=False)
        self.assertEqual(adm, [])

        # Release running KV -> aged head admits first, then short_late stops because
        # prealloc_used (408K + 300K = 708K) now exceeds hard 55% cap at inflight >= 8!
        running_used[0] = 0
        adm, _ = self._run_pop(q, dst, enable_radix=False)
        self.assertEqual([r.req.rid for r in adm], ["head_300k"])

    def test_7_to_8_inflight_transition_enforces_hard_cap_without_blocking_fit(self):
        total = 1_000_000
        # Start at 7 inflight, 540K/1M reserved: short_1 (8K) takes inflight 7->8
        # and reserved to 548K (< 550K). Next 50K req exceeds 550K at inflight=8 so
        # it skips & ages, while trailing 1K req (549K <= 550K) still fits, and a
        # subsequent 4K req (553K > 550K) skips.
        s1 = _FakeDecodeReq("s1_8k", 8_000)
        m50 = _FakeDecodeReq("m_50k", 50_000)
        s2 = _FakeDecodeReq("s2_1k", 1_000)
        s3 = _FakeDecodeReq("s3_4k", 4_000)
        q, _, _, _ = _make_prealloc_queue(
            total, 540_000, 7, [s1, m50, s2, s3], enable_radix=False
        )
        adm, failed = self._run_pop(q, q.transfer_queue.queue, enable_radix=False)
        self.assertEqual(failed, [])
        self.assertEqual([r.req.rid for r in adm], ["s1_8k", "s2_1k"])
        self.assertEqual(m50._prealloc_aging_skips, 1)
        self.assertEqual(getattr(s3, "_prealloc_aging_skips", 0), 0)


if __name__ == "__main__":
    unittest.main()
