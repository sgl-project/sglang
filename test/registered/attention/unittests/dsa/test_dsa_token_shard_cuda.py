"""Token-sharded DSA sparse-MLA prefill on CUDA (``dsa_token_shard_cuda``).

The head-sharded DCP prefill runs Prims-TS for every query row with this rank's
1/tp of the heads; the token-sharded route all-to-alls the FP8 query to "every
head, this rank's indexer rows", runs Prims-TS once and all-to-alls the BF16
output back. Pins:

- the row split (contiguous, every rank >= 1 row, balanced, cached-prefix aware);
- the two layout exchanges (bit-exact round trip, global head order), first with
  a scripted in-process exchange over emulated ranks, then over real PyNccl on
  every visible GPU;
- token-sharded vs head-sharded Prims-TS output on random FP8 inputs with
  cached prefixes and uneven splits (FP8 / BF16 tolerance);
- the stash / take / fallback hand-off between the indexer and attention.

Usage:
    python -m pytest test_dsa_token_shard_cuda.py -v -s
"""

from __future__ import annotations

import os
import random
import socket
import threading
import unittest
from typing import Sequence, Tuple

import torch

from sglang.srt.layers.attention.dsa import dsa_token_shard_cuda as ts
from sglang.srt.layers.attention.dsa.prims_ts import _plan_capacity
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=120, stage="base-b-kernel-unit", runner_config="4-gpu-b200")

FP8 = torch.float8_e4m3fn
KV_LORA, ROPE, QK_NOPE, TOPK = 512, 64, 128, 2048
DIM = KV_LORA + ROPE
SM_SCALE = (QK_NOPE + ROPE) ** -0.5
TP, HEADS_PER_RANK = 8, 12


def _sm100() -> bool:
    return torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 10


def _row_weights(reqs: Sequence[Tuple[int, int]], topk: int) -> torch.Tensor:
    w = []
    for prefix, ext in reqs:
        kv = torch.arange(prefix + 1, prefix + ext + 1, dtype=torch.int64)
        w.append(kv + ts._MLA_KEY_WEIGHT * (ts._MLA_ROW_KEYS + kv.clamp(max=topk)))
    return torch.cat(w)


def _bounds(reqs, tp=TP, topk=TOPK):
    seq = [p + e for p, e in reqs]
    ext = [e for _, e in reqs]
    return ts.token_shard_bounds(seq, ext, tp, topk)


class TestTokenShardBounds(CustomTestCase):
    def test_bounds_cover_rows_contiguously(self):
        rng = random.Random(0)
        for _ in range(300):
            n = rng.randint(1, 6)
            reqs = [
                (rng.choice([0, 0, rng.randint(1, 250_000)]), rng.randint(1, 9000))
                for _ in range(n)
            ]
            total = sum(e for _, e in reqs)
            if total < TP:
                continue
            b = _bounds(reqs)
            self.assertEqual(len(b), TP + 1)
            self.assertEqual(b[0], 0)
            self.assertEqual(b[-1], total)
            self.assertTrue(all(lo < hi for lo, hi in zip(b[:-1], b[1:])), b)

    def test_bounds_balance_the_row_weights(self):
        rng = random.Random(1)
        for _ in range(100):
            reqs = [
                (rng.choice([0, rng.randint(1000, 220_000)]), rng.randint(2000, 9000))
                for _ in range(rng.randint(1, 4))
            ]
            w = _row_weights(reqs, TOPK)
            b = _bounds(reqs)
            per = [int(w[lo:hi].sum()) for lo, hi in zip(b[:-1], b[1:])]
            mean = int(w.sum()) / TP
            # a contiguous cut is within one row of the ideal share
            self.assertLessEqual(max(per), mean + int(w.max()) + 1, (reqs, per))

    def test_cached_prefix_offsets_rows(self):
        # A long cached prefix makes every row's indexer cost large and uniform,
        # so the split approaches equal row counts.
        b = _bounds([(200_000, 16384)])
        rows = [hi - lo for lo, hi in zip(b[:-1], b[1:])]
        # row weights grow only ~7% across the chunk: near-equal row counts
        self.assertLessEqual(max(rows) - min(rows), 16384 // TP // 10, rows)
        # No prefix: early causal rows are cheaper, so rank 0 takes more rows.
        b0 = _bounds([(0, 16384)])
        rows0 = [hi - lo for lo, hi in zip(b0[:-1], b0[1:])]
        self.assertGreater(rows0[0], rows0[-1])
        self.assertLessEqual(max(rows0), ts.MAX_ROWS_PER_RANK)

    def test_tiny_batch_gives_every_rank_a_row(self):
        b = _bounds([(0, TP)])
        self.assertEqual(b, list(range(TP + 1)))

    def _capped(self, reqs, cap=None):
        cap = ts.MAX_ROWS_PER_RANK if cap is None else cap
        seq = [p + e for p, e in reqs]
        ext = [e for _, e in reqs]
        return ts.capped_token_shard_bounds(seq, ext, TP, TOPK, cap)

    def _assert_valid_capped(self, reqs, capped, cap):
        total = sum(e for _, e in reqs)
        self.assertIsNotNone(capped)
        self.assertEqual(len(capped), TP + 1)
        self.assertEqual(capped[0], 0)
        self.assertEqual(capped[-1], total)
        rows = [hi - lo for lo, hi in zip(capped[:-1], capped[1:])]
        self.assertTrue(all(1 <= r <= cap for r in rows), (reqs, rows))

    def test_cap_leaves_a_split_within_the_cap_unchanged(self):
        rng = random.Random(2)
        for _ in range(200):
            reqs = [
                (rng.choice([0, rng.randint(1, 250_000)]), rng.randint(1, 4000))
                for _ in range(rng.randint(1, 4))
            ]
            if sum(e for _, e in reqs) < TP:
                continue
            b = _bounds(reqs)
            if max(hi - lo for lo, hi in zip(b[:-1], b[1:])) > ts.MAX_ROWS_PER_RANK:
                continue
            self.assertEqual(self._capped(reqs), b)

    def test_cap_resplits_a_mixed_32k_batch(self):
        # A fresh 16k prompt (cheap early causal rows) beside a 16k turn on a
        # 150k cached prefix: the cost-balanced split puts > 8192 rows on rank 0,
        # which used to drop the whole batch to the head-sharded route.
        reqs = [(0, 16384), (150_000, 16384)]
        b = _bounds(reqs)
        self.assertGreater(
            max(hi - lo for lo, hi in zip(b[:-1], b[1:])), ts.MAX_ROWS_PER_RANK
        )
        capped = self._capped(reqs)
        self._assert_valid_capped(reqs, capped, ts.MAX_ROWS_PER_RANK)
        # every rank's plan capacity stays within the pre-planned set
        self.assertLessEqual(
            max(
                _plan_capacity(hi - lo, ts.MIN_PACKED_CAPACITY)
                for lo, hi in zip(capped[:-1], capped[1:])
            ),
            ts.MAX_ROWS_PER_RANK,
        )
        # the ranks after the capped ones share the remaining weight evenly
        w = _row_weights(reqs, TOPK)
        per = [int(w[lo:hi].sum()) for lo, hi in zip(capped[:-1], capped[1:])]
        self.assertLessEqual(max(per), 1.15 * int(w.sum()) / TP, per)

    def test_cap_random_32k_mixes(self):
        rng = random.Random(3)
        n_capped = 0
        for _ in range(300):
            reqs, left = [], 32768
            while left > 0:
                e = min(left, rng.randint(1, 20000))
                reqs.append((rng.choice([0, 0, rng.randint(1, 300_000)]), e))
                left -= e
            b = _bounds(reqs)
            over = max(hi - lo for lo, hi in zip(b[:-1], b[1:])) > ts.MAX_ROWS_PER_RANK
            n_capped += over
            for cap in (ts.MAX_ROWS_PER_RANK, 4096):
                capped = self._capped(reqs, cap)
                self._assert_valid_capped(reqs, capped, cap)
                if max(hi - lo for lo, hi in zip(b[:-1], b[1:])) <= cap:
                    self.assertEqual(capped, b)
        # mixed 32k batches do exceed the cap (the case this path exists for)
        self.assertGreater(n_capped, 0)

    def test_cap_refuses_rows_that_cannot_fit(self):
        self.assertIsNone(self._capped([(0, 8 * 4096 + 1)], cap=4096))
        self._assert_valid_capped(
            [(0, 8 * 4096)], self._capped([(0, 8 * 4096)], cap=4096), 4096
        )

    def test_metadata_carries_plan_at_construction(self):
        # DSAMetadata is frozen: the backend must pass the plan to the
        # constructor (assigning it afterwards raises FrozenInstanceError).
        import dataclasses

        from sglang.srt.layers.attention.dsa_backend import DSAMetadata

        fields = {f.name: f for f in dataclasses.fields(DSAMetadata)}
        self.assertIn("token_shard_plan", fields)
        self.assertIsNone(fields["token_shard_plan"].default)
        self.assertFalse(fields["token_shard_plan"].compare)
        self.assertTrue(DSAMetadata.__dataclass_params__.frozen)
        import inspect

        from sglang.srt.layers.attention import dsa_backend

        src = inspect.getsource(
            dsa_backend.DeepseekSparseAttnBackend.init_forward_metadata
        )
        compact = "".join(src.split())
        self.assertIn(
            "token_shard_plan=self._token_shard_plan(forward_batch,indexer_seq_lens_cpu)",
            compact,
        )
        self.assertNotIn("metadata.token_shard_plan =", src)

    def test_forced_packed_capacity(self):
        self.assertEqual(_plan_capacity(1, 1024), 1024)
        self.assertEqual(_plan_capacity(1024, 1024), 1024)
        self.assertEqual(_plan_capacity(1025, 1024), 2048)
        self.assertEqual(_plan_capacity(3300, 1024), 4096)
        self.assertIsNone(_plan_capacity(300))

    def test_preplan_covers_every_token_shard_capacity(self):
        # Every per-rank row count the split allows maps onto a pre-planned
        # capacity, so no packed plan is first compiled mid-serving.
        caps = ts.preplan_capacities()
        self.assertEqual(caps, [1024, 2048, 4096, 8192])
        for rows in (1, 1023, 1024, 1025, 2049, 4097, ts.MAX_ROWS_PER_RANK):
            self.assertIn(_plan_capacity(rows, ts.MIN_PACKED_CAPACITY), caps)

    def test_preplan_packed_plans_each_capacity_once(self):
        from sglang.srt.layers.attention.dsa.prims_ts import PrimsTSSparseMLA

        planned = []
        mla = PrimsTSSparseMLA.__new__(PrimsTSSparseMLA)
        mla._plans, mla._qo_indptr = {}, {}

        def fake_wrapper(*, rows, heads, width, min_packed_capacity=None):
            cap = _plan_capacity(rows, min_packed_capacity)
            planned.append(cap)
            mla._plans[(cap, heads, width, True)] = object()
            return mla._plans[(cap, heads, width, True)], None

        mla._wrapper = fake_wrapper
        mla._plans[(2048, 96, 2048, True)] = object()  # already used once
        new = mla.preplan_packed(
            capacities=ts.preplan_capacities(),
            heads=96,
            width=2048,
            min_packed_capacity=ts.MIN_PACKED_CAPACITY,
        )
        self.assertEqual(new, [1024, 4096, 8192])
        self.assertEqual(planned, [1024, 4096, 8192])
        again = mla.preplan_packed(
            capacities=ts.preplan_capacities(),
            heads=96,
            width=2048,
            min_packed_capacity=ts.MIN_PACKED_CAPACITY,
        )
        self.assertEqual(again, [])

    def test_backend_preplans_on_first_token_shard_pass(self):
        import inspect

        from sglang.srt.layers.attention import dsa_backend

        src = inspect.getsource(
            dsa_backend.DeepseekSparseAttnBackend._forward_prims_ts_token_shard
        )
        self.assertLess(
            src.index("preplan_packed("), src.index("self._prims_ts.forward(")
        )


class _FakeComm:
    available = True


class _FakeGroup:
    """One emulated attention-TP rank; ``_all_to_all_rows`` is scripted below."""

    def __init__(self, hub, rank, world):
        self.hub, self.rank_in_group, self.world_size = hub, rank, world
        self.gathered = None

    def get_available_pynccl_comm(self):
        return _FakeComm()

    def all_gatherv(self, inp, sizes, output):
        hub = self.hub
        hub["ag"][self.rank_in_group] = inp
        hub["barrier"].wait()
        off = 0
        for peer, n in enumerate(sizes):
            output[off : off + n].copy_(hub["ag"][peer])
            off += n
        torch.cuda.synchronize()
        hub["barrier"].wait()


def _scripted_all_to_all(group, out, inp, send_rows, recv_rows):
    hub = group.hub
    torch.cuda.synchronize()
    hub["a2a"][group.rank_in_group] = (inp, list(send_rows))
    hub["barrier"].wait()
    r_off = 0
    me = group.rank_in_group
    for peer in range(group.world_size):
        pinp, psend = hub["a2a"][peer]
        s_off = sum(psend[:me])
        n = psend[me]
        assert n == recv_rows[peer], (me, peer, n, recv_rows[peer])
        out[r_off : r_off + n].copy_(pinp[s_off : s_off + n])
        r_off += n
    torch.cuda.synchronize()
    hub["barrier"].wait()


def _run_ranks(world, fn):
    hub = {"barrier": threading.Barrier(world), "a2a": {}, "ag": {}}
    results, errors = [None] * world, []

    def worker(r):
        try:
            torch.cuda.set_device(0)
            results[r] = fn(_FakeGroup(hub, r, world), r)
        except BaseException as exc:  # noqa: BLE001
            errors.append((r, exc))
            hub["barrier"].abort()

    threads = [threading.Thread(target=worker, args=(r,)) for r in range(world)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if errors:
        raise errors[0][1]
    return results


def _plan(group, rank, world, bounds) -> ts.TokenShardPlan:
    return ts.TokenShardPlan(
        group=group, tp=world, rank=rank, num_rows=bounds[-1], bounds=list(bounds)
    )


@unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
class TestTokenShardLayout(CustomTestCase):
    def setUp(self):
        self._orig = ts._all_to_all_rows
        ts._all_to_all_rows = _scripted_all_to_all

    def tearDown(self):
        ts._all_to_all_rows = self._orig

    def _round_trip(self, reqs, world=TP, h=HEADS_PER_RANK):
        torch.manual_seed(7)
        bounds = _bounds(reqs, tp=world)
        T = bounds[-1]
        # each rank's [T, h, 576] FP8 query (its own heads)
        qs = [(torch.randn(T, h, DIM, device="cuda") * 2).to(FP8) for _ in range(world)]

        def fwd(group, r):
            plan = _plan(group, r, world, bounds)
            q_tok = ts.heads_to_tokens(plan, qs[r])
            lo, hi = plan.row_lo, plan.row_hi
            # global head order: head s*h + j is rank s's head j
            for s in range(world):
                self.assertTrue(
                    torch.equal(
                        q_tok[:, s * h : (s + 1) * h].view(torch.uint8),
                        qs[s][lo:hi].view(torch.uint8),
                    )
                )
            # identity "kernel" on the 512 NoPE dims, as BF16
            out_tok = q_tok[..., :KV_LORA].to(torch.bfloat16).contiguous()
            return ts.tokens_to_heads(plan, out_tok)

        outs = _run_ranks(world, fwd)
        for r in range(world):
            self.assertTrue(
                torch.equal(outs[r], qs[r][..., :KV_LORA].to(torch.bfloat16))
            )

    def test_round_trip_uneven_split_with_prefix(self):
        self._round_trip([(0, 3000), (50_000, 2500), (0, 1)])

    def test_round_trip_single_long_prefix(self):
        self._round_trip([(200_000, 4096)])

    def test_round_trip_four_ranks(self):
        self._round_trip([(0, 777), (1234, 555)], world=4, h=24)

    def test_stash_take_and_fallback_restore(self):
        bounds = _bounds([(0, 5000)])
        T = bounds[-1]
        full_ref = torch.randint(0, 5000, (T, 64), dtype=torch.int32, device="cuda")

        def fwd(group, r):
            plan = _plan(group, r, TP, bounds)
            full = torch.full((T, 64), -1, dtype=torch.int32, device="cuda")
            local = full_ref[plan.row_lo : plan.row_hi].clone()
            plan.stash(full, local, 7)
            self.assertIsNone(plan.take(full.clone()))  # a different tensor
            with self.assertRaises(RuntimeError):
                plan.check_not_lost(7)  # this layer's hand-off was lost
            plan.check_not_lost(8)  # a later layer with its own full top-k
            self.assertIs(plan.take(full), local)
            plan.restore_full_topk(full, local)
            self.assertIsNone(plan.take(full))
            return full

        for full in _run_ranks(TP, fwd):
            self.assertTrue(torch.equal(full, full_ref))


def _make_inputs(reqs, seed=0):
    """Ragged FP8 MLA rows (request after request) and per-row top-k into them:
    distinct keys (one per stratum of [0, ctx)) for long rows, every key with
    -1 holes at the tail for rows of at most TOPK keys."""
    g = torch.Generator(device="cuda")
    g.manual_seed(seed)
    idx_rows, len_rows, kv_off = [], [], 0
    j = torch.arange(TOPK, device="cuda")
    for prefix, ext in reqs:
        ctx = torch.arange(prefix + 1, prefix + ext + 1, device="cuda")
        u = torch.rand((ext, TOPK), device="cuda", generator=g)
        strata = ((j[None, :] + u) * ctx[:, None] / TOPK).long()
        strata = torch.minimum(strata, ctx[:, None] - 1)
        dense = torch.where(j[None, :] < ctx[:, None], j[None, :], -1)
        keys = torch.where((ctx > TOPK)[:, None], strata, dense)
        keys = torch.where(keys >= 0, keys + kv_off, -1).int()
        idx_rows.append(keys)
        len_rows.append(torch.clamp(ctx, max=TOPK).int())
        kv_off += prefix + ext
    n_kv = kv_off + (-kv_off % 64)
    kv = (torch.randn((n_kv, DIM), device="cuda", generator=g) * 0.5).to(FP8)
    return kv, torch.cat(idx_rows).contiguous(), torch.cat(len_rows).contiguous()


@unittest.skipUnless(_sm100(), "Prims-TS sparse MLA needs SM100/SM103/SM107")
class TestTokenShardPrimsTs(CustomTestCase):
    def setUp(self):
        from sglang.srt.layers.attention.dsa.prims_ts import (
            PrimsTSSparseMLA,
            check_prims_ts_sparse_mla_support,
        )

        try:
            check_prims_ts_sparse_mla_support(
                device=torch.device("cuda"),
                num_heads=TP * HEADS_PER_RANK,
                kv_lora_rank=KV_LORA,
                qk_rope_head_dim=ROPE,
            )
        except (ValueError, RuntimeError) as exc:
            self.skipTest(str(exc))
        self.mla = PrimsTSSparseMLA(torch.device("cuda"))
        self._orig = ts._all_to_all_rows
        ts._all_to_all_rows = _scripted_all_to_all

    def tearDown(self):
        ts._all_to_all_rows = self._orig

    def _check(self, reqs, seed):
        kv, indices, lengths = _make_inputs(reqs, seed)
        bounds = _bounds(reqs)
        T = bounds[-1]
        torch.manual_seed(seed)
        q96 = (torch.randn((T, TP * HEADS_PER_RANK, DIM), device="cuda") * 0.3).to(FP8)
        qs = [
            q96[:, r * HEADS_PER_RANK : (r + 1) * HEADS_PER_RANK].contiguous()
            for r in range(TP)
        ]
        # head-sharded reference, exactly the stock call (all rows, 12 heads)
        refs = [
            self.mla.forward(
                q=qs[r],
                kv_cache=kv,
                indices=indices,
                lengths=lengths,
                sm_scale=SM_SCALE,
                kv_scale=1.0,
            )[0]
            for r in range(TP)
        ]
        # token-sharded: exchange (threads), kernel per rank (serial), exchange back
        q_tok = _run_ranks(
            TP, lambda g, r: ts.heads_to_tokens(_plan(g, r, TP, bounds), qs[r])
        )
        out_tok = []
        for r in range(TP):
            lo, hi = bounds[r], bounds[r + 1]
            o, _ = self.mla.forward(
                q=q_tok[r],
                kv_cache=kv,
                indices=indices[lo:hi].contiguous(),
                lengths=lengths[lo:hi].contiguous(),
                sm_scale=SM_SCALE,
                kv_scale=1.0,
                min_packed_capacity=ts.MIN_PACKED_CAPACITY,
            )
            out_tok.append(o)
        outs = _run_ranks(
            TP, lambda g, r: ts.tokens_to_heads(_plan(g, r, TP, bounds), out_tok[r])
        )
        worst, exact, n = 0.0, 0, 0
        rows_per_rank = [hi - lo for lo, hi in zip(bounds[:-1], bounds[1:])]
        for r in range(TP):
            a, b = outs[r].float(), refs[r].float()
            self.assertEqual(outs[r].shape, refs[r].shape)
            self.assertFalse(torch.isnan(a).any())
            row_diff = (a - b).abs().amax(dim=(1, 2))
            row_ref = b.abs().amax(dim=(1, 2))
            bad = torch.nonzero(row_diff > 4e-3 + 2e-2 * row_ref).flatten()
            if bad.numel():
                owner = torch.bucketize(bad.cpu(), torch.tensor(bounds[1:]), right=True)
                print(
                    f"[mismatch] head-rank {r}: {bad.numel()} rows, e.g. rows {bad[:8].tolist()} "
                    f"(token owners {owner[:8].tolist()}), lengths {lengths[bad[:8]].tolist()}, "
                    f"diff {row_diff[bad[:8]].tolist()}, ref {row_ref[bad[:8]].tolist()}, "
                    f"tok {a[bad[:2], :2, :4].tolist()} ref {b[bad[:2], :2, :4].tolist()}"
                )
            worst = max(worst, row_diff.max().item())
            exact += int((a == b).sum())
            n += a.numel()
        tok = torch.cat([o.float() for o in outs], dim=1)  # [T, 96, 512], global heads
        head = torch.cat([o.float() for o in refs], dim=1)
        rel_pair = ((tok - head).norm() / head.norm()).item()
        # fp32 reference on sampled rows (every head): both routes must be equally accurate
        gen = torch.Generator().manual_seed(seed)
        sample = torch.randperm(T, generator=gen)[:96].tolist() + [0, T - 1]
        qf, kvf = q96.float(), kv.float()
        ref = torch.empty((len(sample), TP * HEADS_PER_RANK, KV_LORA), device="cuda")
        for i, row in enumerate(sample):
            k = kvf[indices[row, : lengths[row]].long()]
            sc = (qf[row] @ k.T) * SM_SCALE
            ref[i] = torch.softmax(sc, dim=-1) @ k[:, :KV_LORA]
        rel = lambda a: ((a[sample] - ref).norm() / ref.norm()).item()  # noqa: E731
        rel_tok, rel_head = rel(tok), rel(head)
        print(
            f"[token-shard vs head-shard] reqs={reqs} rows/rank={rows_per_rank} max|diff|={worst:.3e} "
            f"exact={exact / n:.4f} rel_norm(tok-head)={rel_pair:.2e} vs fp32: tok {rel_tok:.2e} head {rel_head:.2e}"
        )
        # Both routes carry the kernel's ~1-3% FP8 (E4M3 q / P) error vs fp32
        # (test_dsa_prims_ts bounds it at 3%); the split-KV / P-quantization order
        # differs between the 12- and 96-head plans, so their errors are
        # independent: the pair differs by up to ~sqrt(2) x that, while each
        # route stays exactly as accurate as the other.
        self.assertLess(rel_pair, 0.045)
        self.assertLess(rel_tok, 0.03)
        self.assertLess(rel_tok, rel_head * 1.1 + 1e-3)
        torch.testing.assert_close(tok, head, atol=1.5e-2, rtol=5e-2)

    def test_zero_cached_two_requests(self):
        self._check([(0, 6000), (0, 4000)], seed=1)

    def test_long_cached_prefix(self):
        self._check([(150_000, 4096)], seed=2)

    def test_mixed_prefix_uneven(self):
        self._check([(30_000, 1500), (0, 900), (4000, 2600), (0, 3)], seed=3)


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _nccl_worker(rank, world, port, result_q):
    import torch.distributed as dist

    from sglang.srt.distributed.device_communicators.pynccl import PyNcclCommunicator

    torch.cuda.set_device(rank)
    os.environ.update(MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port))
    dist.init_process_group("gloo", rank=rank, world_size=world)
    comm = PyNcclCommunicator(group=dist.group.WORLD, device=torch.device("cuda", rank))

    class Group:
        world_size = world
        rank_in_group = rank

        def get_available_pynccl_comm(self):
            return comm

    try:
        reqs = [(0, 3001), (70_000, 1999), (0, 5)]
        bounds = ts.token_shard_bounds(
            [p + e for p, e in reqs], [e for _, e in reqs], world, TOPK
        )
        T, h = bounds[-1], 96 // world
        gen = torch.Generator(device="cuda").manual_seed(11)
        qs = [
            (torch.randn(T, h, DIM, device="cuda", generator=gen) * 2).to(FP8)
            for _ in range(world)
        ]
        plan = ts.TokenShardPlan(
            group=Group(), tp=world, rank=rank, num_rows=T, bounds=bounds
        )
        q_tok = ts.heads_to_tokens(plan, qs[rank])
        lo, hi = plan.row_lo, plan.row_hi
        ok = all(
            torch.equal(
                q_tok[:, s * h : (s + 1) * h].view(torch.uint8),
                qs[s][lo:hi].view(torch.uint8),
            )
            for s in range(world)
        )
        back = ts.tokens_to_heads(
            plan, q_tok[..., :KV_LORA].to(torch.bfloat16).contiguous()
        )
        ok = ok and torch.equal(back, qs[rank][..., :KV_LORA].to(torch.bfloat16))
        torch.cuda.synchronize()
        result_q.put((rank, bool(ok), None))
    except Exception as exc:  # noqa: BLE001
        result_q.put((rank, False, repr(exc)))
    finally:
        dist.destroy_process_group()


@unittest.skipUnless(
    torch.cuda.is_available() and torch.cuda.device_count() >= 2, "needs >= 2 GPUs"
)
class TestTokenShardPyNccl(CustomTestCase):
    def test_real_pynccl_exchange_round_trip(self):
        import torch.multiprocessing as mp

        world = min(torch.cuda.device_count(), 8)
        ctx = mp.get_context("spawn")
        q = ctx.Queue()
        port = _free_port()
        procs = [
            ctx.Process(target=_nccl_worker, args=(r, world, port, q))
            for r in range(world)
        ]
        for p in procs:
            p.start()
        results = [q.get(timeout=600) for _ in range(world)]
        for p in procs:
            p.join(timeout=60)
        bad = [r for r in results if not r[1]]
        print(f"[pynccl token-shard exchange] world={world} results={sorted(results)}")
        self.assertFalse(bad, bad)


if __name__ == "__main__":
    unittest.main()
