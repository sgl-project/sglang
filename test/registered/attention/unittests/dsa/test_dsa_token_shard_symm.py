"""Token-sharded DSA prefill symmetric-memory exchanges (dsa_token_shard_symm).

* Plan balance (CPU): the separate indexer (key-weighted) and MLA (96-head
  cost) splits cover the rows contiguously, give every rank a row, and balance
  each phase at least as well as the shared split; the shared split is kept
  when splitting does not pay for the top-k move.
* Exchanges (>= 2 GPUs, symmetric memory): the multicast KV / index-K gathers
  and the peer-store query / output / top-k all-to-alls return exactly the
  bytes of the NCCL path (PyNccl all-to-all, NCCL all-gather + the DCP
  reorder), over several rounds with arena growth; plus a timing printout.
"""

from __future__ import annotations

import os
import random
import socket
import unittest
from typing import List

import torch

from sglang.srt.layers.attention.dsa import dsa_token_shard_cuda as ts
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=180, stage="base-b-kernel-unit", runner_config="4-gpu-b200")

TOPK = 2048
FP8 = torch.float8_e4m3fn


def _split(reqs, tp=8, topk=TOPK):
    seq = [p + e for p, e in reqs]
    ext = [e for _, e in reqs]
    return ts.split_plan_bounds(seq, ext, tp, topk)


def _phase_imbalance(reqs, bounds_idx, bounds_mla, topk=TOPK):
    kv = ts._row_kv([p + e for p, e in reqs], [e for _, e in reqs])
    ci = ts.phase_costs(bounds_idx, ts.indexer_row_weight(kv))
    cm = ts.phase_costs(bounds_mla, ts.mla_row_weight(kv, topk))
    return max(ci) / (sum(ci) / len(ci)), max(cm) / (sum(cm) / len(cm))


class TestSplitPlans(CustomTestCase):
    CASES = [
        [(0, 16384)],
        [(200_000, 16384)],
        [(120_000, 4096), (0, 6000), (0, 6288)],
        [(60_000, 2048), (0, 3000), (150_000, 1500), (0, 9836)],
        [(300_000, 2000), (0, 14384)],
        [(0, 3001), (70_000, 1999), (0, 5)],
    ]

    def test_bounds_cover_rows_and_balance_each_phase(self):
        for reqs in self.CASES:
            total = sum(e for _, e in reqs)
            for tp in (4, 8):
                b_idx, b_mla, info = _split(reqs, tp)
                shared = ts.token_shard_bounds(
                    [p + e for p, e in reqs], [e for _, e in reqs], tp, TOPK
                )
                for b in (b_idx, b_mla):
                    self.assertEqual(b[0], 0)
                    self.assertEqual(b[-1], total)
                    self.assertEqual(len(b), tp + 1)
                    self.assertTrue(all(y > x for x, y in zip(b[:-1], b[1:])), b)
                si, sm = _phase_imbalance(reqs, shared, shared)
                ii, im = _phase_imbalance(reqs, b_idx, b_mla)
                print(
                    f"[symm split] tp={tp} reqs={reqs} split={info['split']} "
                    f"indexer max/mean shared={si:.3f} plan={ii:.3f} | "
                    f"mla max/mean shared={sm:.3f} plan={im:.3f} | predicted "
                    f"{info['predicted_shared']} -> {info['predicted_split']}"
                )
                if info["split"]:
                    # each phase at least as balanced as under the shared split
                    # (up to the cut granularity of one row)
                    self.assertLessEqual(ii, si + 0.02)
                    self.assertLessEqual(im, sm + 0.02)
                    self.assertLess(info["predicted_split"], info["predicted_shared"])
                else:
                    self.assertEqual(b_idx, shared)
                    self.assertEqual(b_mla, shared)

    def test_zero_cached_long_pass_splits_and_cuts_mla_rows(self):
        b_idx, b_mla, info = _split([(0, 16384)], 8)
        self.assertTrue(info["split"])
        shared = ts.token_shard_bounds([16384], [16384], 8, TOPK)
        rows_shared = [y - x for x, y in zip(shared[:-1], shared[1:])]
        rows_mla = [y - x for x, y in zip(b_mla[:-1], b_mla[1:])]
        self.assertLess(max(rows_mla), max(rows_shared))
        print(f"[symm split] 0-cached 16k MLA rows {rows_shared} -> {rows_mla}")

    def test_plan_indexer_rows_drive_stash_and_restore(self):
        class G:
            world_size, rank_in_group = 4, 1

        b_idx, b_mla = [0, 10, 20, 30, 40], [0, 5, 25, 35, 40]
        plan = ts.TokenShardPlan(
            group=G(),
            tp=4,
            rank=1,
            num_rows=40,
            bounds=b_mla,
            idx_bounds=b_idx,
            use_symm=True,
        )
        self.assertTrue(plan.split)
        self.assertEqual((plan.idx_row_lo, plan.idx_row_hi), (10, 20))
        self.assertEqual((plan.row_lo, plan.row_hi), (5, 25))
        full = torch.zeros(40, 4, dtype=torch.int32)
        plan.stash(full, torch.zeros(10, 4, dtype=torch.int32), 3)
        self.assertIsNotNone(plan.take(full))
        with self.assertRaises(AssertionError):
            plan.stash(full, torch.zeros(20, 4, dtype=torch.int32), 3)


def _random_32k_batch(rng, chunk=32768):
    reqs, left = [], chunk
    while left > 0:
        e = min(left, rng.randint(1, 20000))
        reqs.append((rng.choice([0, 0, rng.randint(1, 300_000)]), e))
        left -= e
    return reqs


def _rows(b):
    return [y - x for x, y in zip(b[:-1], b[1:])]


class TestSplitPlans32k(CustomTestCase):
    """32k prefill chunks on the symmetric-memory path: the MLA split stays within the Prims-TS
    capacity cap, and a capped plan keeps the indexer on its own split."""

    def test_32k_split_mla_rows_within_cap(self):
        rng = random.Random(5)
        n_split = 0
        for _ in range(200):
            reqs = _random_32k_batch(rng)
            b_idx, b_mla, info = _split(reqs, 8)
            n_split += int(info["split"])
            if info["split"]:
                self.assertLessEqual(max(_rows(b_mla)), ts.MAX_ROWS_PER_RANK, reqs)
        self.assertGreater(n_split, 150)

    def _build(self, reqs, use_symm, forced_split=None):
        from unittest import mock

        class Group:
            world_size, rank_in_group = 8, 0

            def get_available_pynccl_comm(self):
                return object()

        seq = [p + e for p, e in reqs]
        ext = [e for _, e in reqs]
        patches = [
            mock.patch(
                "sglang.srt.runtime_context.get_parallel",
                return_value=mock.Mock(attn_tp_group=Group()),
            ),
            mock.patch.object(ts, "symm_enabled", return_value=use_symm),
        ]
        if forced_split is not None:
            patches.append(
                mock.patch.object(ts, "split_plan_bounds", return_value=forced_split)
            )
        for p in patches:
            p.start()
        try:
            before = ts._stats["capped_batches"]
            plan = ts.build_token_shard_plan(
                seq_lens_cpu=seq, extend_lens_cpu=ext, num_rows=sum(ext), topk=TOPK
            )
            return plan, ts._stats["capped_batches"] - before
        finally:
            for p in reversed(patches):
                p.stop()

    def test_capped_plan_keeps_indexer_split(self):
        # A fresh 16k prompt + a 16k turn on a 150k prefix: the shared split
        # puts > 8192 rows on rank 0. Force the shared plan (as split_plan_bounds
        # returns when splitting does not pay) and check the capped plan.
        reqs = [(0, 16384), (150_000, 16384)]
        seq = [p + e for p, e in reqs]
        ext = [e for _, e in reqs]
        shared = ts.token_shard_bounds(seq, ext, 8, TOPK)
        self.assertGreater(max(_rows(shared)), ts.MAX_ROWS_PER_RANK)
        info = {"predicted_shared": 1, "predicted_split": 1, "split": False}
        plan, n_capped = self._build(reqs, True, (shared, shared, info))
        self.assertIsNotNone(plan)
        self.assertEqual(n_capped, 1)
        self.assertLessEqual(max(plan.rows_per_rank), ts.MAX_ROWS_PER_RANK)
        self.assertEqual(
            plan.bounds,
            ts.capped_token_shard_bounds(seq, ext, 8, TOPK, ts.MAX_ROWS_PER_RANK),
        )
        self.assertEqual(plan.indexer_bounds, shared)
        self.assertTrue(plan.split and plan.use_symm)
        # the real symmetric-memory plan for this batch splits and needs no cap
        plan2, n2 = self._build(reqs, True)
        self.assertEqual(n2, 0)
        self.assertTrue(plan2.split)
        self.assertLessEqual(max(plan2.rows_per_rank), ts.MAX_ROWS_PER_RANK)
        # without the symmetric-memory path both phases use the capped split (no top-k move)
        plan3, n3 = self._build(reqs, False)
        self.assertEqual(n3, 1)
        self.assertIsNone(plan3.idx_bounds)
        self.assertFalse(plan3.split)
        self.assertLessEqual(max(plan3.rows_per_rank), ts.MAX_ROWS_PER_RANK)

    def test_rows_beyond_tp_times_cap_fall_back(self):
        reqs = [(0, 8 * ts.MAX_ROWS_PER_RANK + 8)]
        seq = [p + e for p, e in reqs]
        ext = [e for _, e in reqs]
        shared = ts.token_shard_bounds(seq, ext, 8, TOPK)
        info = {"predicted_shared": 1, "predicted_split": 1, "split": False}
        plan, _ = self._build(reqs, True, (shared, shared, info))
        self.assertIsNone(plan)


class TestSymmEnabled(CustomTestCase):
    """symm_enabled() runs the rank-agreement check (regression: a
    function-local `import torch.x` once made `torch` unbound in it)."""

    def test_enable_check_runs_and_needs_matching_dcp_ranks(self):
        from unittest import mock

        import torch.distributed as dist

        own = not dist.is_initialized()
        if own:
            dist.init_process_group(
                "gloo",
                init_method=f"tcp://127.0.0.1:{_free_port()}",
                rank=0,
                world_size=1,
            )
        try:
            cpu = dist.group.WORLD

            def parallel(dcp_rank):
                group = mock.Mock(world_size=8, rank_in_group=0, cpu_group=cpu)
                return mock.Mock(
                    attn_tp_group=group, attn_dcp_size=8, attn_dcp_rank=dcp_rank
                )

            sm100 = (
                torch.cuda.is_available()
                and torch.cuda.get_device_capability()[0] == 10
            )
            for dcp_rank, want in ((0, sm100), (3, False)):
                ts._symm_state.update(checked=False, ok=False)
                with mock.patch(
                    "sglang.srt.runtime_context.get_parallel",
                    return_value=parallel(dcp_rank),
                ):
                    self.assertEqual(ts.symm_enabled(), want, dcp_rank)
        finally:
            ts._symm_state.update(checked=False, ok=False)
            if own:
                dist.destroy_process_group()


class TestDcpDstRows(CustomTestCase):
    def test_matches_interleaved_layout(self):
        from sglang.srt.layers.attention.dsa import dsa_token_shard_symm as symm

        lens = [70001, 3, 1, 129, 64, 0, 16384]
        for world in (2, 4, 8):
            seen = []
            for r in range(world):
                d = symm.dcp_dst_rows(lens, world, r).tolist()
                exp = []
                off = 0
                for L in lens:
                    exp += [off + p for p in range(L) if p % world == r]
                    off += L
                self.assertEqual(d, exp)
                seen += d
            self.assertEqual(sorted(seen), list(range(sum(lens))))


# ------------------------------------------------------------------------------
# Multi-GPU exchanges
# ------------------------------------------------------------------------------


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _rand_bytes(shape, gen, device):
    return torch.randint(0, 256, shape, dtype=torch.uint8, generator=gen, device=device)


def _ref_dcp_gather(dist, nccl_pg, local_rows, lens, world, rank, pad_to):
    """The NCCL path's layout (all_gather_kv_cache_for_dcp, interleave 1):
    pad every request's local rows to ceil(L / W), NCCL all-gather, reorder."""
    lens_t = torch.as_tensor(lens, dtype=torch.int64)
    padded = (lens_t + world - 1) // world
    local = torch.clamp((lens_t - rank + world - 1) // world, min=0)
    parts, off = [], 0
    for L, P, n in zip(lens, padded.tolist(), local.tolist()):
        t = local_rows.new_zeros((P, local_rows.shape[1]))
        t[:n] = local_rows[off : off + n]
        parts.append(t)
        off += n
    padded_local = torch.cat(parts)
    out = padded_local.new_empty((world * padded_local.shape[0], padded_local.shape[1]))
    dist.all_gather_into_tensor(out, padded_local, group=nccl_pg)
    g = out.view(world, -1, out.shape[1])
    res, poff = [], 0
    for L, P in zip(lens, padded.tolist()):
        blk = g[:, poff : poff + P].transpose(0, 1).reshape(P * world, -1)[:L]
        res.append(blk)
        poff += P
    res = torch.cat(res)
    pad = -res.shape[0] % pad_to
    if pad:
        res = torch.cat([res, res.new_zeros(pad, res.shape[1])])
    return res


def _exchange_worker(rank, world, port, result_q):
    import torch.distributed as dist

    from sglang.srt.distributed.device_communicators.pynccl import PyNcclCommunicator
    from sglang.srt.layers.attention.dsa import dsa_token_shard_symm as symm

    torch.cuda.set_device(rank)
    dev = torch.device("cuda", rank)
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group("nccl", rank=rank, world_size=world, device_id=dev)
    cpu_pg = dist.new_group(backend="gloo")
    nccl_pg = dist.group.WORLD
    comm = PyNcclCommunicator(group=cpu_pg, device=dev)

    class Group:
        world_size = world
        rank_in_group = rank
        device_group = nccl_pg
        cpu_group = cpu_pg

        def get_available_pynccl_comm(self):
            return comm

    group = Group()
    failures: List[str] = []
    timings = {}

    def check(name, a, b):
        a8 = a.contiguous().view(torch.uint8)
        b8 = b.contiguous().view(torch.uint8)
        if a8.shape != b8.shape or not torch.equal(a8, b8):
            failures.append(f"{name}: shape {tuple(a.shape)} vs {tuple(b.shape)}")

    try:
        h, D, DV = 96 // world, 576, 512
        rounds = [
            [(0, 3001), (70_000, 1999), (0, 5)],
            [(0, 16384)],
            [(120_000, 4096), (0, 6000), (0, 6288)],
            [(0, 777), (5, 64)],
            [(200_000, 16384)],
        ]
        for it, reqs in enumerate(rounds):
            seq = [p + e for p, e in reqs]
            ext = [e for _, e in reqs]
            T = sum(ext)
            b_idx, b_mla, _ = ts.split_plan_bounds(seq, ext, world, TOPK)
            if b_idx == b_mla:  # force a differing split to exercise the move
                b_idx = ts._balanced_bounds(
                    ts.indexer_row_weight(ts._row_kv(seq, ext)), world
                )
            gen = torch.Generator(device=dev).manual_seed(1000 + it)
            # every rank builds every rank's inputs from the same seed
            qs = [_rand_bytes((T, h, D), gen, dev).view(FP8) for _ in range(world)]
            plan = ts.TokenShardPlan(
                group=group, tp=world, rank=rank, num_rows=T, bounds=b_mla
            )
            # --- query heads -> tokens
            q_nccl = ts.heads_to_tokens(plan, qs[rank])
            q_symm = symm.heads_to_tokens(group, b_mla, qs[rank], layer_id=it)
            check(f"q r{it}", q_symm, q_nccl)
            lo, hi = b_mla[rank], b_mla[rank + 1]
            exp = torch.cat([qs[s][lo:hi] for s in range(world)], dim=1)
            check(f"q-expected r{it}", q_symm, exp)
            # --- top-k: indexer split -> MLA split
            topk_full = torch.randint(
                -1, 1 << 30, (T, TOPK), dtype=torch.int32, generator=gen, device=dev
            )
            ilo, ihi = b_idx[rank], b_idx[rank + 1]
            moved = symm.move_topk(
                group,
                b_idx,
                b_mla,
                topk_full[ilo:ihi].contiguous(),
                max(b - a for a, b in zip(b_mla[:-1], b_mla[1:])) * world * h * D,
                layer_id=it,
            )
            check(f"topk r{it}", moved, topk_full[lo:hi])
            # q_symm (same arena, lower region) must be intact after the move
            check(f"q-after-move r{it}", q_symm, q_nccl)
            # --- output tokens -> heads
            outs = [
                _rand_bytes((b - a, world * h, DV * 2), gen, dev).view(torch.bfloat16)
                for a, b in zip(b_mla[:-1], b_mla[1:])
            ]
            o_nccl = ts.tokens_to_heads(plan, outs[rank])
            o_symm = symm.tokens_to_heads(group, b_mla, outs[rank], layer_id=it)
            check(f"out r{it}", o_symm, o_nccl)
            exp_o = torch.cat(
                [outs[p][:, rank * h : (rank + 1) * h] for p in range(world)]
            )
            check(f"out-expected r{it}", o_symm, exp_o)
            # --- KV gather (pool rows by index, page padded)
            lens = seq
            local_n = [max(0, (L - rank + world - 1) // world) for L in lens]
            n = sum(local_n)
            pool = _rand_bytes((n * 2 + 7, D), gen, dev)
            idx = torch.randperm(
                pool.shape[0], generator=torch.Generator().manual_seed(rank + 7 * it)
            )[:n].to(dev)
            kv = symm.gather_rows(
                group, pool, idx, lens, pad_to=64, kind="kv_gather", layer_id=it
            )
            ref = _ref_dcp_gather(dist, nccl_pg, pool[idx], lens, world, rank, 64)
            check(f"kv r{it}", kv[0], ref)
            # --- index-K gather (key rows + one scale word each)
            kb = _rand_bytes((n, 128), gen, dev)
            sw = torch.randint(
                -(1 << 31),
                (1 << 31) - 1,
                (n,),
                dtype=torch.int32,
                generator=gen,
                device=dev,
            )
            got = symm.gather_rows(
                group, kb, None, lens, side=sw, kind="indexk_gather", layer_id=it
            )
            check(
                f"indexk r{it}",
                got[0],
                _ref_dcp_gather(dist, nccl_pg, kb, lens, world, rank, 1),
            )
            ref_s = _ref_dcp_gather(
                dist, nccl_pg, sw.view(torch.uint8).view(n, 4), lens, world, rank, 1
            )
            check(f"indexk-scale r{it}", got[1].view(torch.uint8).view(-1, 4), ref_s)
            torch.cuda.synchronize()

        # --- timing (TP-sized shapes for this world size)
        def bench(fn, iters=20):
            for _ in range(3):
                fn()
            torch.cuda.synchronize()
            dist.barrier(group=cpu_pg)
            s, e = (
                torch.cuda.Event(enable_timing=True),
                torch.cuda.Event(enable_timing=True),
            )
            s.record()
            for _ in range(iters):
                fn()
            e.record()
            torch.cuda.synchronize()
            return s.elapsed_time(e) / iters

        T = 16384
        bounds = ts.token_shard_bounds([T + 200_000], [T], world, TOPK)
        plan = ts.TokenShardPlan(
            group=group, tp=world, rank=rank, num_rows=T, bounds=bounds
        )
        gen = torch.Generator(device=dev).manual_seed(5)
        q = _rand_bytes((T, h, D), gen, dev).view(FP8)
        out = _rand_bytes((plan.local_rows, world * h, DV * 2), gen, dev).view(
            torch.bfloat16
        )
        timings["q_nccl_ms"] = bench(lambda: ts.heads_to_tokens(plan, q))
        timings["q_symm_ms"] = bench(lambda: symm.heads_to_tokens(group, bounds, q))
        timings["out_nccl_ms"] = bench(lambda: ts.tokens_to_heads(plan, out))
        timings["out_symm_ms"] = bench(lambda: symm.tokens_to_heads(group, bounds, out))
        lens = [T + 200_000]
        n = (lens[0] - rank + world - 1) // world
        pool = _rand_bytes((n, D), gen, dev)
        idx = torch.arange(n, device=dev)
        nccl_rows = pool[idx]
        timings["kv_nccl_ms"] = bench(
            lambda: _ref_dcp_gather(dist, nccl_pg, nccl_rows, lens, world, rank, 64)
        )
        timings["kv_symm_ms"] = bench(
            lambda: symm.gather_rows(group, pool, idx, lens, pad_to=64)
        )
        q_bytes = T * h * D * (world - 1) / world
        o_bytes = T * h * DV * 2 * (world - 1) / world
        kv_bytes = lens[0] * D * (world - 1) / world
        timings["q_symm_GBps_in"] = q_bytes / timings["q_symm_ms"] / 1e6
        timings["out_symm_GBps_in"] = o_bytes / timings["out_symm_ms"] / 1e6
        timings["kv_symm_GBps_in"] = kv_bytes / timings["kv_symm_ms"] / 1e6
        timings["kv_nccl_GBps_in"] = kv_bytes / timings["kv_nccl_ms"] / 1e6
        result_q.put((rank, not failures, failures, timings))
    except Exception as exc:  # noqa: BLE001
        import traceback

        result_q.put(
            (rank, False, [repr(exc), traceback.format_exc()[-3000:]], timings)
        )
    finally:
        try:
            dist.destroy_process_group()
        except Exception:
            pass


@unittest.skipUnless(
    torch.cuda.is_available()
    and torch.cuda.device_count() >= 2
    and torch.cuda.get_device_capability()[0] == 10,
    "needs >= 2 SM100 GPUs",
)
class TestSymmExchanges(CustomTestCase):
    def test_symmetric_exchanges_are_bit_identical_to_nccl(self):
        import torch.multiprocessing as mp

        world = min(torch.cuda.device_count(), 8)
        world = 1 << (world.bit_length() - 1)
        ctx = mp.get_context("spawn")
        q = ctx.Queue()
        port = _free_port()
        procs = [
            ctx.Process(target=_exchange_worker, args=(r, world, port, q))
            for r in range(world)
        ]
        for p in procs:
            p.start()
        results = [q.get(timeout=1200) for _ in range(world)]
        for p in procs:
            p.join(timeout=60)
        for r in sorted(results):
            print(
                f"[symm exchange] world={world} rank={r[0]} ok={r[1]} failures={r[2]} timings={ {k: round(v, 3) for k, v in r[3].items()} }"
            )
        bad = [r for r in results if not r[1]]
        self.assertFalse(bad, bad)


if __name__ == "__main__":
    unittest.main()
