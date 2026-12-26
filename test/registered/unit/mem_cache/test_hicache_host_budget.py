import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.mem_cache.hicache_host_budget import (
    coordinate_group_host_budget,
    hicache_pool_alloc_reporter,
    load_budget_ledger,
    process_non_file_rss_bytes,
    release_host_budget,
    reserve_host_budget,
    update_host_allocated,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestHiCacheHostBudget(unittest.TestCase):
    def test_process_non_file_rss_counts_anon_and_shmem_excluding_file(self):
        fake_status = (
            "Name:\tpython\n"
            "VmRSS:\t  500000 kB\n"
            "RssAnon:\t  100000 kB\n"
            "RssFile:\t  300000 kB\n"
            "RssShmem:\t  100000 kB\n"
        )
        with mock.patch("builtins.open", mock.mock_open(read_data=fake_status)):
            rss = process_non_file_rss_bytes(12345)
        self.assertEqual(rss, 200_000 * 1024)

    def test_per_rank_reservation_and_external_workload_isolation(self):
        gb = 10**9
        # Four co-located TP ranks with slightly uneven layer-striped demands.
        rank_needs = [260 * gb, 250 * gb, 260 * gb, 250 * gb]
        total_need = sum(rank_needs)
        my_pid = os.getpid()

        with tempfile.TemporaryDirectory() as tmpdir:
            lock_path = os.path.join(tmpdir, "budget.lock")
            state_path = os.path.join(tmpdir, "budget.json")

            rss_map = {my_pid + i: 10 * gb for i in range(4)}

            def read_rss(pid: int):
                return rss_map.get(pid)

            engine1_ranks = [
                {
                    "reservation_id": f"e1_r{i}",
                    "pid": my_pid + i,
                    "need_bytes": rank_needs[i],
                }
                for i in range(4)
            ]
            # Engine 1 reserves 1020 GB out of 2200 GB free.
            eff1, ok1 = reserve_host_budget(
                lock_path=lock_path,
                state_path=state_path,
                fresh_free_bytes=2200 * gb,
                rank_reservations=engine1_ranks,
                group_id="engine1",
                now=100.0,
                rss_reader=read_rss,
                pid_alive_fn=lambda p: True,
            )
            self.assertTrue(ok1)
            self.assertEqual(eff1, 2200 * gb)

            # An unrelated workload consumes 300 GB (free drops 2200 -> 1900 GB)
            # while engine 1 has not allocated yet (RSS unchanged).
            # Engine 2 sees effective_free = 1900 - 1020 = 880 GB < 1020 GB -> rejected.
            engine2_ranks = [
                {
                    "reservation_id": f"e2_r{i}",
                    "pid": my_pid + 10 + i,
                    "need_bytes": rank_needs[i],
                }
                for i in range(4)
            ]
            eff2, ok2 = reserve_host_budget(
                lock_path=lock_path,
                state_path=state_path,
                fresh_free_bytes=1900 * gb,
                rank_reservations=engine2_ranks,
                group_id="engine2",
                now=101.0,
                rss_reader=read_rss,
                pid_alive_fn=lambda p: True,
            )
            self.assertFalse(ok2)
            self.assertEqual(eff2, 1900 * gb - total_need)

            # Now engine 1 allocates 200 GB per rank (RSS +200 GB each, free drops
            # by 800 GB to 1400 GB, no external workload): effective_free stays
            # 1400 - (1020 - 800) = 1180 GB >= 1020 GB -> engine 2 is admitted.
            for i in range(4):
                rss_map[my_pid + i] += 200 * gb
                update_host_allocated(
                    lock_path=lock_path,
                    state_path=state_path,
                    reservation_id=f"e1_r{i}",
                    allocated_bytes=200 * gb,
                    delta=True,
                    now=102.0,
                    pid_alive_fn=lambda p: True,
                )
            eff3, ok3 = reserve_host_budget(
                lock_path=lock_path,
                state_path=state_path,
                fresh_free_bytes=1400 * gb,
                rank_reservations=engine2_ranks,
                group_id="engine2",
                now=103.0,
                rss_reader=read_rss,
                pid_alive_fn=lambda p: True,
            )
            self.assertTrue(ok3)
            self.assertEqual(eff3, 1400 * gb - (total_need - 800 * gb))

            release_host_budget(
                lock_path=lock_path,
                state_path=state_path,
                group_id="engine1",
                now=104.0,
                pid_alive_fn=lambda p: True,
            )
            remaining = load_budget_ledger(
                state_path, 105.0, pid_alive_fn=lambda p: True
            )
            self.assertEqual(
                sorted(remaining.keys()), ["e2_r0", "e2_r1", "e2_r2", "e2_r3"]
            )

    def test_rss_before_free_order_prevents_optimistic_toctou(self):
        gb = 10**9
        with tempfile.TemporaryDirectory() as tmpdir:
            lock_path = os.path.join(tmpdir, "budget.lock")
            state_path = os.path.join(tmpdir, "budget.json")

            # Engine 1 reserves 1000 GB when free=1500 GB.
            _, ok1 = reserve_host_budget(
                lock_path=lock_path,
                state_path=state_path,
                fresh_free_bytes=1500 * gb,
                need_bytes=1000 * gb,
                reservation_id="e1",
                pid=1001,
                start_rss=10 * gb,
                now=10.0,
                rss_reader=lambda p: 10 * gb,
                pid_alive_fn=lambda p: True,
            )
            self.assertTrue(ok1)

            # Verify strict call ordering: peer RSS is sampled BEFORE free memory.
            events: list[str] = []

            def read_rss(pid: int) -> int:
                events.append("rss")
                return 10 * gb

            def read_free() -> int:
                events.append("free")
                return 1500 * gb

            eff, ok2 = reserve_host_budget(
                lock_path=lock_path,
                state_path=state_path,
                fresh_free_bytes=read_free,
                need_bytes=600 * gb,
                reservation_id="e2",
                pid=1002,
                start_rss=10 * gb,
                now=11.0,
                rss_reader=read_rss,
                pid_alive_fn=lambda p: True,
            )
            self.assertFalse(ok2)
            self.assertEqual(eff, 500 * gb)
            self.assertEqual(events[:2], ["rss", "free"])

    def test_seqlock_retry_avoids_false_reject_on_surplus_and_exact_boundary(self):
        gb = 10**9
        for surplus_gb in (10, 0):
            with self.subTest(surplus_gb=surplus_gb):
                with tempfile.TemporaryDirectory() as tmpdir:
                    lock_path = os.path.join(tmpdir, "budget.lock")
                    state_path = os.path.join(tmpdir, "budget.json")

                    # Engine 1 reserves 1000 GB with start_rss=10 GB.
                    _, ok1 = reserve_host_budget(
                        lock_path=lock_path,
                        state_path=state_path,
                        fresh_free_bytes=(2000 + surplus_gb) * gb,
                        need_bytes=1000 * gb,
                        reservation_id="e1",
                        pid=2001,
                        start_rss=10 * gb,
                        now=10.0,
                        rss_reader=lambda p: 10 * gb,
                        pid_alive_fn=lambda p: True,
                    )
                    self.assertTrue(ok1)

                    # During engine 2's first snapshot, peer RSS is read before peer
                    # pins 400 GB, then free memory drops by 400 GB before read_free.
                    # Seqlock re-reads peer RSS, sees 400 GB progress, and retries
                    # with stabilized free memory -> admitted without false reject!
                    rss_seq = iter([10 * gb, 410 * gb, 410 * gb])
                    free_seq = iter(
                        [(1600 + surplus_gb) * gb, (1600 + surplus_gb) * gb]
                    )

                    def read_rss(pid: int) -> int:
                        if pid == 2001:
                            return next(rss_seq, 410 * gb)
                        return 10 * gb

                    eff, ok2 = reserve_host_budget(
                        lock_path=lock_path,
                        state_path=state_path,
                        fresh_free_bytes=lambda: next(
                            free_seq, (1600 + surplus_gb) * gb
                        ),
                        need_bytes=1000 * gb,
                        reservation_id="e2",
                        pid=2002,
                        start_rss=10 * gb,
                        now=11.0,
                        rss_reader=read_rss,
                        pid_alive_fn=lambda p: True,
                    )
                    self.assertTrue(ok2)
                    self.assertEqual(eff, (1000 + surplus_gb) * gb)

    def test_dead_pid_and_expired_ttl_entries_are_pruned(self):
        gb = 10**9
        with tempfile.TemporaryDirectory() as tmpdir:
            lock_path = os.path.join(tmpdir, "budget.lock")
            state_path = os.path.join(tmpdir, "budget.json")

            reserve_host_budget(
                lock_path=lock_path,
                state_path=state_path,
                fresh_free_bytes=1000 * gb,
                rank_reservations=[
                    {"reservation_id": "dead", "pid": 9001, "need_bytes": 400 * gb},
                    {"reservation_id": "stale", "pid": 9002, "need_bytes": 400 * gb},
                ],
                group_id="g1",
                now=100.0,
                rss_reader=lambda p: 0,
                pid_alive_fn=lambda p: True,
            )
            # dead PID is gone, stale entry exceeds TTL=60s -> both pruned.
            entries = load_budget_ledger(
                state_path,
                now=200.0,
                ttl_s=60.0,
                pid_alive_fn=lambda p: p != 9001,
            )
            self.assertEqual(entries, {})

    def test_multinode_2x2_unanimous_consensus_and_rollback(self):
        gb = 10**9

        def run_2x2(host_a_free_gb: int, host_b_free_gb: int):
            with tempfile.TemporaryDirectory() as tmpdir:
                host_tags = ["hostAAAA", "hostAAAA", "hostBBBB", "hostBBBB"]
                needs = [250 * gb, 250 * gb, 250 * gb, 250 * gb]
                free_by_host = {
                    "hostAAAA": host_a_free_gb * gb,
                    "hostBBBB": host_b_free_gb * gb,
                }
                decisions = []

                # Simulate 4 ranks across 2 hosts executing all_gather_object.
                gathered_stage1 = [
                    {
                        "rank": r,
                        "pid": 3000 + r,
                        "need_bytes": needs[r],
                        "reservation_id": f"r{r}",
                        "host_tag": host_tags[r],
                    }
                    for r in range(4)
                ]
                leader_payloads = [None] * 4

                # Phase 1: run leaders first to populate leader_payloads via real
                # ledger reservations on each host, then check unanimous result.
                def fake_all_gather(out_list, obj, group=None):
                    if isinstance(obj, dict):
                        for i, item in enumerate(gathered_stage1):
                            out_list[i] = dict(item)
                    else:
                        for i, item in enumerate(leader_payloads):
                            out_list[i] = item

                # Precompute leader reservations on both hosts to feed stage 2.
                for leader_rank, htag in ((0, "hostAAAA"), (2, "hostBBBB")):
                    lock_p = os.path.join(tmpdir, f"sglang_hicache_alloc_{htag}.lock")
                    state_p = os.path.join(
                        tmpdir, f"sglang_hicache_reserved_{htag}.json"
                    )
                    local_items = [
                        r for r in gathered_stage1 if r["host_tag"] == htag
                    ]
                    local_need = sum(r["need_bytes"] for r in local_items)
                    eff, res = reserve_host_budget(
                        lock_path=lock_p,
                        state_path=state_p,
                        fresh_free_bytes=free_by_host[htag],
                        rank_reservations=local_items,
                        group_id="r0",
                        rss_reader=lambda p: 0,
                        pid_alive_fn=lambda p: True,
                    )
                    fits = local_need <= eff
                    leader_payloads[leader_rank] = (
                        htag,
                        eff,
                        eff,
                        True,
                        res,
                        fits,
                        local_need,
                    )
                    # Clear before actual context manager run for leader_rank == 0.
                    if leader_rank == 0:
                        release_host_budget(
                            lock_path=lock_p,
                            state_path=state_p,
                            group_id="r0",
                            pid_alive_fn=lambda p: True,
                        )

                with (
                    mock.patch.object(
                        torch.distributed, "is_available", return_value=True
                    ),
                    mock.patch.object(
                        torch.distributed, "is_initialized", return_value=True
                    ),
                    mock.patch.object(
                        torch.distributed,
                        "all_gather_object",
                        side_effect=fake_all_gather,
                    ),
                ):
                    with coordinate_group_host_budget(
                        rank=0,
                        world_size=4,
                        rank_need_bytes=needs[0],
                        sync_group=object(),
                        shm_dir=tmpdir,
                        host_tag="hostAAAA",
                        free_bytes_reader=lambda: free_by_host["hostAAAA"],
                        rss_reader=lambda p: 0,
                        pid_alive_fn=lambda p: True,
                    ) as dec:
                        decisions.append(dec)
                        # Check host A ledger state INSIDE the block:
                        # when host B failed, host A must already be rolled back!
                        state_a = os.path.join(
                            tmpdir, "sglang_hicache_reserved_hostAAAA.json"
                        )
                        entries_inside = load_budget_ledger(
                            state_a, 1e12, ttl_s=1e12, pid_alive_fn=lambda p: True
                        )
                        return dec, entries_inside

        # Case 1: both hosts fit (600 GB >= 500 GB) -> admitted and reserved inside.
        dec_ok, inside_ok = run_2x2(600, 600)
        self.assertTrue(dec_ok.all_hosts_fit)
        self.assertIsNone(dec_ok.reject_detail)
        self.assertEqual(len(inside_ok), 2)

        # Case 2: host A fits (600 GB), host B fails (300 GB < 500 GB) ->
        # unanimous reject AND host A reservation immediately rolled back!
        dec_fail, inside_fail = run_2x2(600, 300)
        self.assertFalse(dec_fail.all_hosts_fit)
        self.assertIn("hostBBBB", dec_fail.reject_detail)
        self.assertEqual(inside_fail, {})

    def test_single_engine_context_reports_alloc_and_releases_on_exit(self):
        gb = 10**9
        with tempfile.TemporaryDirectory() as tmpdir:
            with coordinate_group_host_budget(
                rank=0,
                world_size=1,
                rank_need_bytes=300 * gb,
                sync_group=None,
                shm_dir=tmpdir,
                host_tag="single01",
                free_bytes_reader=lambda: 500 * gb,
                rss_reader=lambda p: 10 * gb,
                pid_alive_fn=lambda p: True,
            ) as dec:
                self.assertTrue(dec.all_hosts_fit)
                self.assertEqual(dec.per_rank_budget_bytes, 500 * gb)
                reporter = hicache_pool_alloc_reporter.get()
                self.assertIsNotNone(reporter)
                reporter(120 * gb)
                state_path = os.path.join(
                    tmpdir, "sglang_hicache_reserved_single01.json"
                )
                live = load_budget_ledger(
                    state_path, 1e12, ttl_s=1e12, pid_alive_fn=lambda p: True
                )
                self.assertEqual(len(live), 1)
                only_entry = next(iter(live.values()))
                self.assertEqual(only_entry["allocated_bytes"], 120 * gb)

            # After context exit, reservation is released and ContextVar is reset.
            self.assertIsNone(hicache_pool_alloc_reporter.get())
            after = load_budget_ledger(
                state_path, 1e12, ttl_s=1e12, pid_alive_fn=lambda p: True
            )
            self.assertEqual(after, {})


if __name__ == "__main__":
    unittest.main()
