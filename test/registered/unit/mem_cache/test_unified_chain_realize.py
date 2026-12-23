"""A layout the chain planner finds is one the allocator can reach.

Over random histories (holes, pending pages, pins, fixed pages, network
transfers, unfinished forwards), whenever `feasible` admits a demand, realizing
it keeps every live page's bytes under its virtual id and every fixed page in
place, no two bands share a byte, and each band takes exactly its demand.
"""

import random
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.mem_cache.capacity import create_prefill_budget
from sglang.srt.mem_cache.decode_prealloc import DecodePreallocator
from sglang.srt.mem_cache.kv.alloc import band as band_module
from sglang.srt.mem_cache.kv.alloc.band import allocator_operation
from sglang.srt.mem_cache.kv.alloc.demand import KVDemand
from sglang.srt.mem_cache.kv.alloc.pricing import feasible, first_plan
from sglang.srt.mem_cache.kv.alloc.signals import NetworkTransfer
from sglang.srt.mem_cache.kv.build import UnifiedBuildContext, build_kv_storage
from sglang.srt.mem_cache.kv.decl import (
    MHAGeometry,
    StateGeometry,
    WindowLayers,
    kv_layer_decls,
)
from sglang.srt.mem_cache.kv.plan import plan_kv_storage
from sglang.srt.mem_cache.kv.sizing import KVSizingInputs, size_plan
from sglang.srt.runtime_context import mamba_cache_chunk_size
from sglang.test.ci.ci_register import register_cpu_ci, register_cuda_ci
from sglang.test.test_utils import CustomTestCase
from sglang.test.token_demand import demand_windows, token_demand
from sglang.test.unified_allocator_fixtures import (
    build_test_unified_pools,
    hold_band,
    largest_take,
    setup_allocator_context,
)

register_cpu_ci(est_time=76, suite="base-a-test-cpu")
register_cuda_ci(est_time=54, stage="extra-a", runner_config="1-gpu-small")


def _allocator(device, chain, lazy):
    """full + window (two ends), or state + window + full (a float between)."""
    state = dict(
        mamba_layer_ids=[0],
        mamba2_cache_params=SimpleNamespace(
            shape=SimpleNamespace(conv=[(3, 8)], temporal=(1, 4, 8)),
            dtype=SimpleNamespace(conv=torch.bfloat16, temporal=torch.float32),
            layers=[0],
        ),
        max_mamba_cache_size=8,
        model_context_len=256,
        req_to_token_row_width=257,
        max_num_reqs=4,
        enable_mamba_extra_buffer=False,
        enable_mamba_extra_buffer_lazy=False,
        sliding_window_size=32,
    )
    bundle = build_test_unified_pools(
        device=device,
        kv_cache_dtype=torch.float16,
        head_num=1,
        head_dim=8,
        v_head_dim=8,
        swa_head_num=1,
        swa_head_dim=8,
        swa_v_head_dim=8,
        page_size=1,
        start_layer=0,
        end_layer=2,
        swa_attention_layer_ids=[1],
        full_attention_layer_ids=[0],
        full_max_total_num_tokens=48,
        swa_max_total_num_tokens=48,
        enable_memory_saver=False,
        need_sort=False,
        lazy_compaction=lazy,
        **(state if chain == "tri" else {}),
    )
    return bundle.token_to_kv_pool_allocator


_MHA = MHAGeometry(head_num=1, head_dim=8, v_head_dim=8, kv_cache_dtype=torch.float16)


def _several_floats(device, windows, state, lazy):
    """full + several window floats, with a state end below them or not."""
    first_window = 2 if state else 1
    decls = kv_layer_decls(
        full_layer_ids=(0,),
        full_geometry=_MHA,
        windows=[
            WindowLayers(layer_ids=(first_window + i,), geometry=_MHA, window=w)
            for i, w in enumerate(windows)
        ],
        state_layer_ids=(1,) if state else (),
        state_geometry=(
            StateGeometry(
                conv_state_shapes=((3, 8),),
                conv_dtype=torch.bfloat16,
                temporal_state_shape=(1, 4, 8),
                temporal_dtype=torch.float32,
            )
            if state
            else None
        ),
        checkpoint_interval=mamba_cache_chunk_size() if state else None,
    )
    plan = plan_kv_storage(decls, page_size=1)
    sized = size_plan(
        plan,
        KVSizingInputs(
            full_tokens=48,
            window_tokens=24,
            state_slots=8 if state else 0,
            max_running_requests=4,
            context_len=64,
            req_to_token_row_width=64,
            alignment=1,
        ),
    )
    ctx = UnifiedBuildContext(
        device=device,
        start_layer=0,
        end_layer=first_window + len(windows),
        enable_memory_saver=False,
        need_sort=False,
        max_num_reqs=4,
        lazy_compaction=lazy,
        state_cache_params=SimpleNamespace(layers=(1,)) if state else None,
    )
    return build_kv_storage(plan, sized, ctx).allocator


def _live_bytes(allocator):
    """Every live page's bytes, keyed by (band, virtual page)."""
    raw = allocator.arena.raw.cpu()
    out = {}
    for band in allocator.bands:
        e = band.entry_bytes_per_page
        p2v = band.ids.physical_to_virtual.cpu().tolist()
        for page, virtual in enumerate(p2v):
            if virtual >= 0 and page >= band.min_page_index:
                out[band.sub_pool_name, virtual] = raw[
                    page * e : (page + 1) * e
                ].clone()
    return out


def _live_pages(band):
    p2v = band.ids.physical_to_virtual.cpu().tolist()
    return [p for p, v in enumerate(p2v) if v >= 0 and p >= band.min_page_index]


def _fixed(allocator):
    """Every fixed page holding a live page, and the virtual page it holds;
    a freed fixed page holds nothing to keep, and a take may reuse it."""
    out = {}
    for band in allocator.bands:
        p2v = band.ids.physical_to_virtual
        for page in band.fixed_pages():
            virtual = int(p2v[page])
            if virtual >= 0:
                out[band.sub_pool_name, page] = virtual
    return out


def _page_bytes(allocator, taken):
    """Byte ranges of every live page and every page just taken, per band."""
    ranges = []
    for band in allocator.bands:
        e = band.entry_bytes_per_page
        p2v = band.ids.physical_to_virtual.cpu().tolist()
        pages = {p for p, v in enumerate(p2v) if v >= 0 and p >= band.min_page_index}
        if band.sub_pool_name in taken:
            fresh = set(taken[band.sub_pool_name].cpu().tolist())
            assert not fresh & pages, "a take handed out a live page"
            pages |= fresh
        ranges += [(p * e, (p + 1) * e, band.sub_pool_name) for p in pages]
    return sorted(ranges)


class TestChainRealize(CustomTestCase):
    def _assert_fixed_kept(self, allocator, fixed):
        """Every fixed page that held a live page still holds it, still fixed."""
        now = {
            (band.sub_pool_name, page): int(band.ids.physical_to_virtual[page])
            for band in allocator.bands
            for page in band.fixed_pages()
        }
        for key, virtual in fixed.items():
            self.assertEqual(now.get(key), virtual, key)

    def _history(self, rng, allocator):
        held, slots = [], []
        state = allocator.mamba_allocator
        for _ in range(rng.randint(3, 10)):
            got = allocator.alloc(rng.randint(1, 8))
            if got is not None:
                held.append(got)
            if state is not None and rng.random() < 0.5:
                got = allocator.alloc_state_slots(1)
                if got is not None:
                    slots.append(got)
        windows = sorted(getattr(allocator, "window_allocators", None) or ())
        for ids in held:
            choice = rng.random()
            if choice < 0.3:
                allocator.free(ids)
            elif choice < 0.5 and len(windows) > 1:
                allocator.free_window(
                    rng.choice(windows), ids[: rng.randint(1, ids.numel())]
                )
            elif choice < 0.5 and allocator.swa_attn_allocator is not None:
                allocator.free_swa(ids[: rng.randint(1, ids.numel())])
        for slot in slots:
            if rng.random() < 0.4:
                state.free(slot)
        for band in allocator.bands:
            if rng.random() < 0.2:
                hold_band(band)
            elif rng.random() < 0.3:
                live = _live_pages(band)
                if live:
                    band.fix_pages("held", rng.sample(live, min(len(live), 2)))

    def _check(self, device, seed, count):
        rng = random.Random(seed)
        realized = refused = 0
        while realized < count:
            setup_allocator_context()
            chain = rng.choice(("swa", "tri"))
            allocator = _allocator(device, chain, lazy=True)
            raw = allocator.arena.raw
            raw.copy_(torch.randint(0, 256, raw.shape, dtype=torch.uint8))
            self._history(rng, allocator)
            snapshot = allocator.pricing_snapshot()
            demands = {
                b.name: rng.choice((0, 1, 2, 4, 8, 16, 24, 32)) for b in snapshot.bands
            }
            if not feasible(snapshot, demands):
                refused += 1
                continue
            growth = {b.name: rng.choice((0, 1, 2)) for b in snapshot.bands}
            before = _live_bytes(allocator)
            fixed = _fixed(allocator)
            taken = allocator.realize(first_plan(snapshot, demands, growth=growth))
            realized += 1
            self._assert_fixed_kept(allocator, fixed)
            after = _live_bytes(allocator)
            self.assertEqual(before.keys(), after.keys())
            for key, payload in before.items():
                self.assertTrue(torch.equal(payload, after[key]), key)
            for name, pages in demands.items():
                self.assertEqual(0 if name not in taken else taken[name].numel(), pages)
            ranges = _page_bytes(allocator, taken)
            for (_, end, a), (start, _, b) in zip(ranges, ranges[1:]):
                self.assertLessEqual(end, start, (a, b))
        self.assertGreater(refused, 0)

    def _check_several_floats(self, device, seed, count):
        # Two or three window floats between the owner's end and a state end
        # (or none), with transfers on live pages finishing while the
        # rearrangement waits for them.
        rng = random.Random(seed)
        shapes = (
            ((32, 16), False),
            ((32, 16, 8), False),
            ((32, 16), True),
            ((32, 16, 8), True),
        )
        realized = refused = 0
        floats = set()
        while realized < count:
            setup_allocator_context()
            windows, state = shapes[realized % len(shapes)]
            allocator = _several_floats(device, windows, state, True)
            # The engines are done by the time a move must wait for them.
            allocator.set_network_waiter(lambda transfers: None)
            raw = allocator.arena.raw
            raw.copy_(torch.randint(0, 256, raw.shape, dtype=torch.uint8))
            self._history(rng, allocator)
            running = []
            for band in allocator.bands:
                live = _live_pages(band)
                if live and rng.random() < 0.4:
                    transfer = NetworkTransfer()
                    running.append(transfer)
                    band.record_transfer(
                        transfer,
                        rng.sample(live, min(len(live), 3)),
                        writes=rng.random() < 0.5,
                        release=transfer,
                        unit_tokens=band.pool_page_size,
                    )
            snapshot = allocator.pricing_snapshot()
            demands = {b.name: rng.choice((0, 1, 2, 4, 8, 16)) for b in snapshot.bands}
            if not feasible(snapshot, demands):
                refused += 1
                continue
            growth = {b.name: rng.choice((0, 1, 2)) for b in snapshot.bands}
            before = _live_bytes(allocator)
            fixed = _fixed(allocator)
            taken = allocator.realize(first_plan(snapshot, demands, growth=growth))
            if device == "cuda":
                torch.cuda.synchronize()
            realized += 1
            floats.add((windows, state))
            self._assert_fixed_kept(allocator, fixed)
            after = _live_bytes(allocator)
            self.assertEqual(before.keys(), after.keys())
            for key, payload in before.items():
                self.assertTrue(torch.equal(payload, after[key]), key)
            for name, pages in demands.items():
                self.assertEqual(0 if name not in taken else taken[name].numel(), pages)
            ranges = _page_bytes(allocator, taken)
            for (_, end, a), (start, _, b) in zip(ranges, ranges[1:]):
                self.assertLessEqual(end, start, (a, b))
        self.assertGreater(refused, 0)
        self.assertEqual(floats, set(shapes))

    def test_growth_follows_the_bands_takes_extend(self):
        # Two chains with the same history keep the same growth averages, read
        # from their plans alone. A take that extends a band adds to its
        # average; one that only reuses its holes leaves the average decaying.
        def history():
            setup_allocator_context()
            allocator = _allocator("cpu", "tri", lazy=True)
            for _ in range(4):
                allocator.alloc_state_slots(1)
            held = allocator.alloc(6)
            return allocator, held

        first, held = history()
        second, _ = history()
        self.assertEqual(first._growth, second._growth)
        state = first.mamba_allocator.sub_pool_name
        owner = first.full_attn_allocator.sub_pool_name
        self.assertGreater(first._growth[state], 0)
        grown = first._growth[owner]
        self.assertGreater(grown, 0)
        first.free(held)
        self.assertIsNotNone(first.alloc(6))
        self.assertEqual(first._growth[owner], grown - grown // 16)

    def test_a_load_reservation_is_fixed_until_submitted_or_cancelled(self):
        # A HiCache load reserves window pages before its copy is submitted;
        # the band compacts around them instead of refusing to move at all.
        setup_allocator_context()
        allocator = _allocator("cpu", "swa", lazy=True)
        window = allocator.swa_attn_allocator
        held = allocator.alloc(12)
        allocator.free_swa(held[2:10])
        tokens = window.alloc_physical(3)
        reserved = set(tokens.tolist())
        self.assertEqual(window.fixed_pages(), reserved)
        before = {p: int(window.ids.physical_to_virtual[p]) for p in reserved}
        self.assertGreater(window.flush_for_allocation(), 0)
        self.assertEqual(
            {p: int(window.ids.physical_to_virtual[p]) for p in reserved}, before
        )
        # Packed as far as the reservation allows, which stays below the frontier.
        live = len(_live_pages(window)) + len(reserved)
        if window.grow_direction == "up":
            self.assertEqual(
                window.watermark_physical,
                max(window.min_page_index + live, max(reserved) + 1),
            )
        else:
            self.assertEqual(
                window.watermark_physical + 1,
                min(window.num_pages - live, min(reserved)),
            )
        window.cancel_physical_reservation(tokens[:1])
        self.assertEqual(window.fixed_pages(), reserved - {int(tokens[0])})
        window.end_load_reservation()
        self.assertEqual(window.fixed_pages(), set())

    def test_only_a_reserved_take_lists_its_pages_on_the_host(self):
        # A host load's reservation fixes the pages its take handed out, read
        # on the host; an ordinary take (holes and frontier) builds no list.
        setup_allocator_context()
        allocator = _allocator("cpu", "swa", lazy=True)
        window = allocator.swa_attn_allocator
        held = allocator.alloc(12)
        allocator.free_swa(held[2:10])
        for band in (allocator.full_attn_allocator, window):
            band._acquired_host = None
        self.assertIsNotNone(allocator.alloc(16))
        for band in (allocator.full_attn_allocator, window):
            self.assertIsNone(band._acquired_host, band.sub_pool_name)
        tokens = window.alloc_physical(3)
        self.assertEqual(window.fixed_pages(), set(tokens.tolist()))
        self.assertFalse(window._record_acquired_host)
        window.cancel_physical_reservation(tokens)
        window.end_load_reservation()
        self.assertEqual(window.fixed_pages(), set())

    def _check_answers_are_takes(self, device, seed, count):
        # The allocator's own answers: `ensure_capacity` is exactly whether the
        # take succeeds, and admission (no cache to evict) never says yes to a
        # take that would fail.
        rng = random.Random(seed)
        outcomes = set()
        for _ in range(count):
            setup_allocator_context()
            chain = rng.choice(("swa", "tri"))
            allocator = _allocator(device, chain, lazy=True)
            self._history(rng, allocator)
            tokens = rng.choice((1, 2, 4, 8, 16, 24, 32))
            if rng.random() < 0.5 or allocator.mamba_allocator is None:
                fits = allocator.ensure_capacity(
                    token_demand(allocator, tokens, tokens)
                )
                admitted = allocator.admits(
                    KVDemand(tokens, demand_windows(allocator, tokens, tokens))
                )
                taken = allocator.alloc(tokens)
            else:
                fits = allocator.ensure_capacity(
                    token_demand(allocator, 0, 0, state_slots=tokens % 4 + 1)
                )
                admitted = fits
                taken = allocator.alloc_state_slots(tokens % 4 + 1)
            self.assertEqual(fits, taken is not None)
            if admitted:
                self.assertIsNotNone(taken)
            outcomes.add(fits)
            self.assertFalse(allocator.verify_byte_accounting())
        self.assertEqual(outcomes, {False, True})

    def _check_transfers_leave_answers(self, device, seed, count):
        # Network transfers in flight read or write physical pages; they order
        # moves and never change pricing, so `ensure_capacity` stays exactly
        # whether the take succeeds while they run.
        rng = random.Random(seed)
        outcomes = set()
        for _ in range(count):
            setup_allocator_context()
            chain = rng.choice(("swa", "tri"))
            allocator = _allocator(device, chain, lazy=True)
            # The engines are done by the time a move must wait for them.
            allocator.set_network_waiter(lambda transfers: None)
            self._history(rng, allocator)
            before = allocator.pricing_snapshot()
            running = []
            for band in allocator.bands:
                live = _live_pages(band)
                if live and rng.random() < 0.7:
                    transfer = NetworkTransfer()
                    running.append(transfer)
                    band.record_transfer(
                        transfer,
                        rng.sample(live, min(len(live), 3)),
                        writes=rng.random() < 0.5,
                        release=transfer,
                        unit_tokens=band.pool_page_size,
                    )
            self.assertEqual(allocator.pricing_snapshot(), before)
            tokens = rng.choice((1, 2, 4, 8, 16, 24, 32))
            fits = allocator.ensure_capacity(token_demand(allocator, tokens, tokens))
            taken = allocator.alloc(tokens)
            self.assertEqual(fits, taken is not None)
            outcomes.add(fits)
            if device == "cuda":
                torch.cuda.synchronize()
            self.assertFalse(allocator.verify_byte_accounting())
        self.assertEqual(outcomes, {False, True})

    def _check_reads_are_takes(self, device, seed, count):
        # Each sub-pool's largest take alone succeeds and the observers' estimate
        # never falls below it; the joint largest take of every token sub-pool too.
        rng = random.Random(seed)
        shared = 0
        for _ in range(count):
            setup_allocator_context()
            chain = rng.choice(("swa", "tri"))
            allocator = _allocator(device, chain, lazy=True)
            self._history(rng, allocator)
            page = allocator.page_size
            units = {}
            for band in allocator.bands:
                name = band.sub_pool_name
                # Its id owner's room: an owner's own free ids; a window
                # binds the token owner's.
                owner = allocator.full_attn_allocator
                bound = (
                    len(band.free_virtual_ids)
                    if band.is_id_owner
                    else owner.ids.num_virtual_ids - owner.min_page_index
                )
                largest = max(
                    n
                    for n in range(bound + 2)
                    if n == 0 or allocator.units_fit({name: n})
                )
                unit = 1 if band is allocator.mamba_allocator else page
                self.assertEqual(largest_take(allocator, name), largest * unit)
                self.assertGreaterEqual(
                    allocator.estimated_units_available(name), largest * unit
                )
                units[name] = largest
            joint = largest_take(allocator)
            # Bands share bytes: the joint read can be below every one alone.
            tokens = [
                units[b.sub_pool_name] * page
                for b in allocator.bands
                if b is not allocator.mamba_allocator
            ]
            shared += joint < min(tokens)
            self.assertTrue(
                allocator.ensure_capacity(token_demand(allocator, joint, joint))
            )
            self.assertFalse(
                allocator.ensure_capacity(
                    token_demand(allocator, joint + page, joint + page)
                )
            )
            # Taking exactly a read succeeds, through the allocator's takes: a
            # token take binds the owner and every window together.
            state = allocator.mamba_allocator
            if state is not None and rng.random() < 0.5:
                slots = units[state.sub_pool_name]
                if slots:
                    self.assertIsNotNone(allocator.alloc_state_slots(slots))
            elif joint:
                self.assertIsNotNone(allocator.alloc(joint))
            self.assertFalse(allocator.verify_byte_accounting())
        self.assertGreater(shared, 0)

    def _check_relief(self, device, seed, count, *, last_resort=False):
        # Every feasible demand is taken with live bytes kept, and network rows
        # stay put whenever a layout around them serves the demand. With
        # ``last_resort``, a plan that moved the rows runs first, leaving bytes
        # the sends still read outside the bands for the next relief to avoid.
        rng = random.Random(seed)
        side = torch.cuda.Stream() if device == "cuda" else None
        shapes = (((32, 16), False), ((32, 16, 8), True))
        waits = []
        realized = refused = kept_in_place = 0
        while realized < count:
            setup_allocator_context()
            windows, state = shapes[realized % len(shapes)]
            allocator = _several_floats(device, windows, state, lazy=True)
            allocator.set_network_waiter(lambda ts: waits.append(len(ts)))
            raw = allocator.arena.raw
            raw.copy_(torch.randint(0, 256, raw.shape, dtype=torch.uint8))
            self._history(rng, allocator)
            owner = allocator.full_attn_allocator
            if side is not None:
                p2v = owner.ids.physical_to_virtual.cpu().tolist()
                # Live owner pages only: the reserved pages below the band
                # (the padding sink) are no request's to free.
                virtual = [
                    v for p, v in enumerate(p2v) if v >= 0 and p >= owner.min_page_index
                ]
                if virtual:
                    done = torch.cuda.Event()
                    with torch.cuda.stream(side):
                        torch.cuda._sleep(rng.randint(0, 2_000_000))
                        done.record()
                    written = rng.sample(virtual, min(len(virtual), 6))
                    ids = torch.tensor(written, dtype=torch.int64, device=device)
                    allocator.set_latest_forward_done_event(done)
                    allocator.set_inflight_forward(done, ids)
                    allocator.free(ids[: rng.randint(0, ids.numel())])
            running = []
            for band in allocator.bands:
                live = _live_pages(band)
                if live and rng.random() < 0.5:
                    transfer = NetworkTransfer()
                    running.append(transfer)
                    band.record_transfer(
                        transfer,
                        rng.sample(live, min(len(live), 2)),
                        writes=rng.random() < 0.5,
                        release=transfer,
                        unit_tokens=band.pool_page_size,
                    )
            if last_resort and running:
                snapshot = allocator.pricing_snapshot()
                earlier = first_plan(
                    snapshot,
                    {b.name: rng.choice((0, 2, 8, 16)) for b in snapshot.bands},
                )
                if earlier is not None:
                    allocator._lay_out(earlier)
                    if device == "cuda":
                        torch.cuda.synchronize()
            snapshot = allocator.pricing_snapshot()
            demands = {b.name: rng.choice((0, 1, 2, 4, 8, 16)) for b in snapshot.bands}
            if not feasible(snapshot, demands):
                refused += 1
                continue
            rows = {}
            for band in allocator.bands:
                pages = band.network_rows()
                p2v = band.ids.physical_to_virtual.cpu().tolist()
                rows[band.sub_pool_name] = {p: p2v[p] for p in pages}
                band.fix_pages("probe", sorted(pages))
            held = first_plan(allocator.held_snapshot(), demands) is not None
            for band in allocator.bands:
                band.unfix_pages("probe")
            before = _live_bytes(allocator)
            fixed = _fixed(allocator)
            waits.clear()
            taken = allocator._plan_and_take(demands)
            if device == "cuda":
                torch.cuda.synchronize()
            realized += 1
            self.assertIsNotNone(taken)
            self._assert_fixed_kept(allocator, fixed)
            after = _live_bytes(allocator)
            self.assertEqual(before.keys(), after.keys())
            for key, payload in before.items():
                self.assertTrue(torch.equal(payload, after[key]), key)
            for name, pages in demands.items():
                self.assertEqual(0 if name not in taken else taken[name].numel(), pages)
            if held:
                kept_in_place += 1
                self.assertEqual(waits, [], "a layout around the rows waited")
                for band in allocator.bands:
                    p2v = band.ids.physical_to_virtual.cpu().tolist()
                    for page, virtual in rows[band.sub_pool_name].items():
                        if virtual >= 0:
                            self.assertEqual(p2v[page], virtual, "a network row moved")
            ranges = _page_bytes(allocator, taken)
            for (_, end, a), (start, _, b) in zip(ranges, ranges[1:]):
                self.assertLessEqual(end, start, (a, b))
        self.assertGreater(refused, 0)
        self.assertGreater(kept_in_place, 0)

    def test_reliefs_keep_bytes_and_network_rows_on_cpu(self):
        self._check_relief("cpu", seed=51, count=300)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_reliefs_keep_bytes_and_network_rows_on_cuda(self):
        self._check_relief("cuda", seed=52, count=60)

    def test_feasible_demands_realize_on_cpu(self):
        self._check("cpu", seed=7, count=400)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_feasible_demands_realize_on_cuda(self):
        self._check("cuda", seed=8, count=100)


class _FiredEvent:
    """A forward's event that has fired: nothing waits on it, while the
    ledger keeps the forward unretired until it is processed."""

    def query(self):
        return True


def _layout(allocator):
    """Every band's tables, extent, and free pages (pending ones included)."""
    out = {}
    for band in allocator.bands:
        free = band._free_phys_pages.cpu().tolist()
        free += [
            p for part in band._pending_until_retire.pages() for p in part.tolist()
        ]
        out[band.sub_pool_name] = (
            band.ids.virtual_to_physical.cpu().tolist(),
            band.ids.physical_to_virtual.cpu().tolist(),
            band._span_range(),
            sorted(free + sorted(band.usage.pending_pages)),
        )
    return out


class TestEndsPackOnTheDevice(CustomTestCase):
    """An end packed on the device (`Band.pack_on_device`) is laid out as an
    urgent host flush lays it out, whatever its holes, the pages pending
    under an unfinished forward and those a move vacated under it: the same
    tables and frontier, every live page's bytes under its virtual id, and
    byte accounting kept. These histories record no transfer, and a relief
    takes that route only when no page is fixed; its takes match a host
    relief's.
    Every rank must lay its bands out alike, and a device pack is chosen from
    logical state alone, so any difference from the host route would split
    them. A nightly sweep runs the same checks over many more histories."""

    # Seeded histories per check; the nightly sweep raises them.
    CPU_PACKS, CUDA_PACKS, CPU_RELIEFS, CUDA_RELIEFS = 40, 12, 80, 20

    def _build(self, device, seed, *, fixed: bool):
        """A chain with a seeded history: holes, a forward still in flight
        (writing some live pages), pages a move vacated under it, pages
        freed under it, and with ``fixed`` some fixed pages."""
        rng = random.Random(seed)
        setup_allocator_context()
        allocator = _allocator(device, rng.choice(("swa", "tri")), lazy=True)
        raw = allocator.arena.raw
        generator = torch.Generator().manual_seed(seed)
        raw.copy_(
            torch.randint(0, 256, raw.shape, dtype=torch.uint8, generator=generator)
        )
        held, slots = [], []
        state = allocator.mamba_allocator
        for _ in range(rng.randint(4, 12)):
            got = allocator.alloc(rng.randint(1, 6))
            if got is not None:
                held.append(got)
            if state is not None and rng.random() < 0.5:
                got = allocator.alloc_state_slots(1)
                if got is not None:
                    slots.append(got)
        rng.shuffle(held)
        for ids in held[: len(held) // 3]:
            allocator.free(ids)
        held = held[len(held) // 3 :]
        if device == "cuda":
            done = torch.cuda.Event()
            done.record()
        else:
            done = _FiredEvent()
        steps = allocator.forward_steps
        steps.forward_launched()
        steps.forward_recorded(done)
        allocator.set_latest_forward_done_event(done)
        written = [ids for ids in held if rng.random() < 0.3]
        allocator.set_inflight_forward(
            done,
            torch.cat(written) if written else None,
            torch.cat(slots) if slots and rng.random() < 0.5 else None,
        )
        if rng.random() < 0.7:
            # Survivors move into the holes while the forward may read them.
            allocator.flush_opportunistic()
        for ids in held:
            if rng.random() < 0.3:
                allocator.free(ids)
        for slot in slots:
            if rng.random() < 0.4:
                state.free(slot)
        if fixed:
            for band in allocator.bands:
                live = _live_pages(band)
                if live:
                    band.fix_pages("held", rng.sample(live, 1))
                    break
        return allocator, rng

    def _assert_same(self, device_route, host_route, *, bound=True):
        """The same layout and live bytes; with every taken page ``bound``,
        byte accounting kept too."""
        self.assertEqual(_layout(device_route), _layout(host_route))
        before, after = _live_bytes(device_route), _live_bytes(host_route)
        self.assertEqual(before.keys(), after.keys())
        for key, payload in before.items():
            self.assertTrue(torch.equal(payload, after[key]), key)
        if bound:
            self.assertEqual(device_route.verify_byte_accounting(), [])
            self.assertEqual(host_route.verify_byte_accounting(), [])

    def _check_packs(self, device, seed, count):
        packed = refused = 0
        for case in range(count):
            fixed = case % 4 == 0
            device_route, _ = self._build(device, seed + case, fixed=fixed)
            host_route, _ = self._build(device, seed + case, fixed=fixed)
            self.assertEqual(
                _live_bytes(device_route).keys(), _live_bytes(host_route).keys()
            )
            ends = [b for b in device_route.bands if b.grow_direction != "float"]
            for band in ends:
                twin = next(
                    b for b in host_route.bands if b.sub_pool_name == band.sub_pool_name
                )
                if not band.can_pack_on_device():
                    self.assertTrue(band.usage.fixed)
                    refused += 1
                    continue
                absorbed = band._stats_n_pages_absorbed
                twin_absorbed = twin._stats_n_pages_absorbed
                device_packs = band._stats_n_device_packs
                with allocator_operation(device_route.members):
                    band.pack_on_device()
                with allocator_operation(host_route.members):
                    twin.flush_for_allocation()
                packed += 1
                # The compaction stats see the pages a device pack absorbs, as
                # they see a host flush's.
                self.assertEqual(
                    band._stats_n_pages_absorbed - absorbed,
                    twin._stats_n_pages_absorbed - twin_absorbed,
                )
                self.assertEqual(band._stats_n_device_packs, device_packs + 1)
                if device == "cuda":
                    torch.cuda.synchronize()
                self._assert_same(device_route, host_route)
        self.assertGreater(packed, 0)
        self.assertGreater(refused, 0)

    @staticmethod
    def _relief_demands(rng, allocator):
        """A feasible demand that does not fit in place, or None."""
        snapshot = allocator.pricing_snapshot()
        for _ in range(20):
            demands = {
                b.name: rng.randint(0, b.num_pages - b.min_page - b.live) // 2
                for b in snapshot.bands
            }
            if feasible(snapshot, demands) and allocator.plan_in_place(demands) is None:
                return demands
        return None

    def _check_reliefs(self, device, seed, count):
        on_device = on_host = 0
        for case in range(count):
            fixed = case % 4 == 0
            device_route, rng = self._build(device, seed + case, fixed=fixed)
            host_route, _ = self._build(device, seed + case, fixed=fixed)
            demands = self._relief_demands(rng, device_route)
            if demands is None:
                continue
            packs = []
            real = band_module.Band.pack_on_device

            def counting(band, *args):
                packs.append(band.sub_pool_name)
                real(band, *args)

            with patch.object(band_module.Band, "pack_on_device", counting):
                taken = device_route._plan_and_take(demands)
            with patch.object(
                type(host_route), "_pack_ends_on_device", return_value=None
            ):
                expected = host_route._plan_and_take(demands)
            if device == "cuda":
                torch.cuda.synchronize()
            if packs:
                on_device += 1
                self.assertFalse(fixed)
            else:
                on_host += 1
            self.assertEqual(taken.keys(), expected.keys())
            for name, pages in taken.items():
                self.assertEqual(
                    None if pages is None else pages.tolist(),
                    None if expected[name] is None else expected[name].tolist(),
                    name,
                )
            # The takes are not bound to virtual pages yet.
            self._assert_same(device_route, host_route, bound=False)
        self.assertGreater(on_device, 0)
        self.assertGreater(on_host, 0)

    def test_packs_match_host_flushes_on_cpu(self):
        self._check_packs("cpu", seed=1000, count=self.CPU_PACKS)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_packs_match_host_flushes_on_cuda(self):
        self._check_packs("cuda", seed=2000, count=self.CUDA_PACKS)

    def test_reliefs_match_host_reliefs_on_cpu(self):
        self._check_reliefs("cpu", seed=3000, count=self.CPU_RELIEFS)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_reliefs_match_host_reliefs_on_cuda(self):
        self._check_reliefs("cuda", seed=4000, count=self.CUDA_RELIEFS)


class TestAdmissionIsATake(CustomTestCase):
    """Whenever admission says yes, evicting exactly the credited entries and then
    taking the request's state slots and tokens succeeds, held bands included."""

    def _history(self, rng, allocator):
        """Leave holes and pending pages; return the cached entries (token ids
        and state slots) the tree could evict."""
        held, slots = [], []
        state = allocator.mamba_allocator
        for _ in range(rng.randint(3, 10)):
            got = allocator.alloc(rng.randint(1, 8))
            if got is not None:
                held.append(got)
            if state is not None and rng.random() < 0.5:
                got = allocator.alloc_state_slots(1)
                if got is not None:
                    slots.append(got)
        kept = []
        for ids in held:
            choice = rng.random()
            if choice < 0.25:
                allocator.free(ids)
            elif choice < 0.45 and allocator.swa_attn_allocator is not None:
                allocator.free_swa(ids[: rng.randint(1, ids.numel())])
                kept.append(ids)
            else:
                kept.append(ids)
        cached = [ids for ids in kept if rng.random() < 0.5]
        cached_slots = [slot for slot in slots if rng.random() < 0.5]
        # Pins and fixed pages only on entries that stay: an evicted page must
        # be free to go.
        protected = set()
        for ids in kept:
            if not any(ids is c for c in cached):
                protected.update(ids.cpu().tolist())
        for band in allocator.bands:
            # A band held where it stands: its cached entries are fixed too.
            if rng.random() < 0.15:
                hold_band(band)
            elif rng.random() < 0.3 and band is not state:
                p2v = band.ids.physical_to_virtual.cpu().tolist()
                live = [p for p in _live_pages(band) if p2v[p] in protected]
                if live:
                    band.fix_pages("held", rng.sample(live, min(len(live), 2)))
        return cached, cached_slots

    def _credit(self, allocator, cached, cached_slots):
        """What evicting the cached entries frees in each sub-pool."""
        tokens = (
            torch.cat(cached).cpu() if cached else torch.empty(0, dtype=torch.int64)
        )
        credit = {allocator.full_attn_allocator.sub_pool_name: tokens.numel()}
        for window in allocator._windows:
            bound = window.ids.virtual_to_physical.cpu()[tokens] > 0
            credit[window.sub_pool_name] = int(bound.sum())
        if allocator.mamba_allocator is not None:
            credit[allocator.mamba_allocator.sub_pool_name] = len(cached_slots)
        return credit

    def _check(self, device, seed, count):
        rng = random.Random(seed)
        admitted = refused = 0
        while admitted < count:
            setup_allocator_context()
            allocator = _allocator(device, rng.choice(("swa", "tri")), lazy=True)
            cached, cached_slots = self._history(rng, allocator)
            tokens = rng.choice((1, 2, 4, 8, 16, 24, 32, 48, 64))
            state_slots = (
                rng.choice((0, 1, 2)) if allocator.mamba_allocator is not None else 0
            )
            if not allocator.admits(
                KVDemand(
                    tokens,
                    {w.sub_pool_name: tokens for w in allocator._windows},
                    state_slots,
                ),
                evictable=self._credit(allocator, cached, cached_slots),
            ):
                refused += 1
                continue
            admitted += 1
            for ids in cached:
                allocator.free(ids)
            for slot in cached_slots:
                allocator.mamba_allocator.free(slot)
            if state_slots:
                self.assertIsNotNone(allocator.alloc_state_slots(state_slots))
            self.assertIsNotNone(allocator.alloc(tokens))
        self.assertGreater(refused, 0)

    def test_cpu(self):
        self._check("cpu", seed=31, count=300)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_cuda(self):
        self._check("cuda", seed=37, count=60)


def _empty_tree():
    """A prefix tree with nothing evictable."""
    return SimpleNamespace(
        full_evictable_size=lambda: 0,
        window_evictable_size=lambda component: 0,
        mamba_evictable_size=lambda: 0,
        supports_mamba=lambda: True,
        window_retain_size=lambda component: 32,
        supports_prefix_sharing=lambda: False,
        window_checkpoint_interval=lambda: 0,
        window_reprefill_tail_tokens=lambda: 0,
    )


class TestDecodePreallocationTakesItsStateSlots(CustomTestCase):
    """A decode preallocation's state slot and tokens come from the same bytes:
    admission prices them together, refusing what separate checks admit."""

    def _queue(self, allocator):
        from sglang.srt.disaggregation.decode import DecodePreallocQueue

        queue = object.__new__(DecodePreallocQueue)
        queue.tree_cache = _empty_tree()
        queue.token_to_kv_pool_allocator = allocator
        queue.req_to_token_pool = SimpleNamespace(
            holds_state_slots=True,
            enable_mamba_extra_buffer=False,
            mamba_initial_tracking_slots=0,
        )
        return queue

    def _check(self, device):
        req = SimpleNamespace(kv=SimpleNamespace(holds_mamba=False))
        split_admits = 0
        for lazy in (True,):
            for held_slots in range(8):
                for held_tokens in (0, 4, 8, 16):
                    for tokens in range(8, 80, 4):
                        setup_allocator_context()
                        allocator = _allocator(device, "tri", lazy=lazy)
                        if held_slots:
                            self.assertIsNotNone(
                                allocator.alloc_state_slots(held_slots)
                            )
                        if held_tokens:
                            self.assertIsNotNone(allocator.alloc(held_tokens))
                        queue = self._queue(allocator)
                        slots = DecodePreallocator(
                            queue.req_to_token_pool,
                            queue.token_to_kv_pool_allocator,
                            0,
                            bind_window_tails=False,
                        ).pending_state_slots(req)
                        self.assertEqual(slots, 1)
                        budget = create_prefill_budget(allocator, queue.tree_cache)
                        alone = queue._prealloc_reservation_fits(
                            token_demand(allocator, tokens, tokens), budget=budget
                        )
                        if not queue._prealloc_reservation_fits(
                            token_demand(allocator, tokens, tokens, state_slots=slots),
                            budget=budget,
                        ):
                            split_admits += alone
                            continue
                        self.assertIsNotNone(allocator.alloc_state_slots(slots))
                        self.assertIsNotNone(allocator.alloc(tokens))
        # Requests the slot-alone and tokens-alone checks admitted, refused now.
        self.assertGreater(split_admits, 0)

    def test_cpu(self):
        self._check("cpu")


class TestDevicePackStreamReaderFences(CustomTestCase):
    """Device packing (`Band.pack_on_device` / `_pack_ends_on_device`) must not
    blanket-fence its whole vacated interval behind unrelated `StreamTransfer`
    readers (such as HiCache D2H backups): disjoint readers emit no fence,
    forced moves past a reader fence only the exact intersection, own-take
    interior holes are kept on both device pack and host flush, and rank-local
    `event.query()` pruning never diverges layout across ranks."""

    class _UnfiredEvent:
        def query(self) -> bool:
            return False

    class _FiredEvent:
        def query(self) -> bool:
            return True

    def _allocator_with_holes(self):
        setup_allocator_context()
        allocator = _allocator("cpu", "swa", lazy=True)
        # Fill full (grow_down) and window (grow_up) nearly to meeting (40 of 48
        # pages in each band) so freeing two interior chunks creates 10 holes.
        chunks = [allocator.alloc(5) for _ in range(8)]
        self.assertTrue(all(c is not None for c in chunks))
        return allocator, chunks

    def test_disjoint_stream_reader_emits_no_fence_on_vacated(self):
        allocator, chunks = self._allocator_with_holes()
        full = allocator.full_attn_allocator
        win = allocator.swa_attn_allocator
        # Free interior chunk (near full's base) so full has holes, while
        # chunk[0] lives deepest near full's base (inside the kept packed span).
        allocator.free(chunks[2])
        allocator.free(chunks[4])
        ev = self._UnfiredEvent()
        full.record_transfer(ev, chunks[0], writes=False)
        first, end = full._span_range()
        packed = full._packed_span(full.live_page_count)
        self.assertGreater(packed[0], first)
        # chunk[0]'s pages sit inside [packed[0], end), disjoint from vacated.
        pages0 = full.ids.virtual_to_physical[chunks[0]].tolist()
        self.assertTrue(all(p >= packed[0] for p in pages0))
        with band_module.allocator_operation(allocator.bands, moves=True):
            full.pack_on_device()
        clearance = full._range_clearance(
            first, packed[0], (band_module.Consumer.FORWARD,)
        )
        self.assertEqual(clearance.waits(), ())
        self.assertEqual(allocator.verify_byte_accounting(), [])

    def test_rank_uniform_layout_when_stream_reader_pruned_on_one_rank(self):
        """TP rank 0 whose HiCache `StreamTransfer` event has already fired and
        pruned MUST pick the exact same flush plan, packed extents, taken pages,
        and growth EMA as TP rank 1 whose backup is still in flight."""
        rank0, chunks0 = self._allocator_with_holes()
        rank1, chunks1 = self._allocator_with_holes()
        for alloc, chunks in ((rank0, chunks0), (rank1, chunks1)):
            alloc.free(chunks[1])
            alloc.free(chunks[3])
        # Rank 0's StreamTransfer has already fired (pruned on next prune);
        # Rank 1's StreamTransfer is still unfired on chunks[-2].
        rank0.full_attn_allocator.record_transfer(
            self._FiredEvent(), chunks0[-2], writes=False
        )
        rank0.full_attn_allocator.usage.prune()
        rank1.full_attn_allocator.record_transfer(
            self._UnfiredEvent(), chunks1[-2], writes=False
        )
        self.assertFalse(rank0.full_attn_allocator.has_stream_readers())
        self.assertTrue(rank1.full_attn_allocator.has_stream_readers())
        full0, win0 = rank0.full_attn_allocator, rank0.swa_attn_allocator
        gap_bytes = (
            full0._span_range()[0] * full0.entry_bytes_per_page
            - win0._span_range()[1] * win0.entry_bytes_per_page
        )
        need_win = (
            win0._free_phys_pages.numel() + gap_bytes // win0.entry_bytes_per_page + 2
        )
        demands = {win0.sub_pool_name: need_win}
        self.assertIsNone(rank0.plan_in_place(demands))
        taken0 = rank0._plan_and_take(demands)
        taken1 = rank1._plan_and_take(demands)
        self.assertEqual(_layout(rank0), _layout(rank1))
        self.assertEqual(rank0._growth, rank1._growth)
        self.assertEqual(taken0.keys(), taken1.keys())
        for name in taken0:
            self.assertEqual(taken0[name].tolist(), taken1[name].tolist())

    def test_op_waited_skips_stream_reader_readback_safely(self):
        """When an earlier stream wait already ran inside the same operation
        (`op.waited=True`), `_pack_ends_on_device` must not attempt a host read
        for stream reader bounds and falls back cleanly to the conservative
        vacated-span fence."""
        allocator, chunks = self._allocator_with_holes()
        full = allocator.full_attn_allocator
        win = allocator.swa_attn_allocator
        allocator.free(chunks[1])
        allocator.free(chunks[3])
        full.record_transfer(self._UnfiredEvent(), chunks[-1], writes=False)
        gap_bytes = (
            full._span_range()[0] * full.entry_bytes_per_page
            - win._span_range()[1] * win.entry_bytes_per_page
        )
        demands = {
            win.sub_pool_name: (
                win._free_phys_pages.numel() + gap_bytes // win.entry_bytes_per_page + 2
            )
        }
        with band_module.allocator_operation(allocator.members) as op:
            op.waited = True
            plan = allocator._pack_ends_on_device(demands)
        self.assertIsNotNone(plan)
        self.assertEqual(allocator.verify_byte_accounting(), [])

    def test_forced_overlap_fences_only_tight_intersection(self):
        allocator, chunks = self._allocator_with_holes()
        full = allocator.full_attn_allocator
        # Free chunks[1] and chunks[2] to create 10 interior holes in full.
        allocator.free(chunks[1])
        allocator.free(chunks[2])
        first, end = full._span_range()
        packed = full._packed_span(full.live_page_count)
        vac_lo, vac_hi = first, packed[0]
        self.assertGreaterEqual(vac_hi - vac_lo, 4)
        # Pick ONE live page strictly in the upper half of vacated (vac_hi - 1)
        # as the reader target, leaving [vac_lo, vac_hi - 1) strictly disjoint!
        target_p = vac_hi - 1
        target_v = int(full.ids.physical_to_virtual[target_p].item())
        self.assertGreaterEqual(target_v, 0)
        ev = self._UnfiredEvent()
        full.record_transfer(
            ev, torch.tensor([target_v], dtype=torch.int64), writes=False
        )
        with band_module.allocator_operation(allocator.bands, moves=True):
            full.pack_on_device()
        # Lower part of vacated [vac_lo, target_p) MUST have ZERO wait!
        c_free = full._range_clearance(
            vac_lo, target_p, (band_module.Consumer.FORWARD,)
        )
        self.assertEqual(c_free.waits(), ())
        # Exact reader page [target_p, target_p + 1) MUST carry the reader fence!
        c_hit = full._range_clearance(
            target_p, target_p + 1, (band_module.Consumer.FORWARD,)
        )
        self.assertEqual(len(c_hit.waits()), 1)
        self.assertEqual(allocator.verify_byte_accounting(), [])

    def test_keep_own_take_holes_prevents_self_stall_on_stream_reader(self):
        """When window has surplus holes (H > D_win) and an active StreamTransfer
        reader at its frontier while full needs a few pages from window, window
        must keep D_win interior holes instead of evacuating all H pages and
        immediately re-extending into its own reader fence."""
        allocator, chunks = self._allocator_with_holes()
        full = allocator.full_attn_allocator
        win = allocator.swa_attn_allocator
        # Create 15 holes in win (chunks 1, 2, 3) and 5 holes in full (chunk 1),
        # leaving chunks[-1] at win's frontier with an active StreamTransfer reader!
        allocator.free(chunks[1])
        win_only = [chunks[2], chunks[3]]
        for c in win_only:
            allocator.free(c)
        ev = self._UnfiredEvent()
        # Reader sits right at win's frontier (chunks[-1]) AND inside [packed_end, end)!
        win.record_transfer(ev, chunks[-1], writes=False)
        # Demand: win takes 10 pages (<= its 15 holes!), full takes 15 holes + gap + 3
        # pages so win MUST retract by 3 pages to feed full, while win's own 10-page
        # take MUST come from kept interior holes with ZERO wait on ev!
        gap_pages = (
            full._span_range()[0] * full.entry_bytes_per_page
            - win._span_range()[1] * win.entry_bytes_per_page
        ) // full.entry_bytes_per_page
        demands = {
            win.sub_pool_name: 10,
            full.sub_pool_name: full._free_phys_pages.numel() + gap_pages + 3,
        }
        self.assertIsNone(allocator.plan_in_place(demands))
        self.assertTrue(allocator.lay_out_for(demands))
        # win MUST have kept >= 10 interior holes, so win.take_physical_pages(10)
        # hits ZERO wait on ev!
        self.assertGreaterEqual(win._free_phys_pages.numel(), 10)
        waited = []
        orig_wait = band_module.wait_signals

        def record_wait(sig, stream, **kw):
            waited.append(sig)
            return orig_wait(sig, stream, **kw)

        with patch.object(band_module, "wait_signals", record_wait):
            got_win = win.take_physical_pages(10)
        self.assertIsNotNone(got_win)
        self.assertEqual(waited, [])
        self.assertEqual(allocator.verify_byte_accounting(), [])

    def test_window_forward_bind_keeps_retained_tail_away_from_frontier(self):
        """A full-prompt forward allocation on a window end places early tokens
        (which SWA retires after prefill) at the frontier-most physical pages
        and the retained tail (which HiCache backs up) deeper toward the base,
        so retiring the prefix leaves the frontier free of backup readers."""
        setup_allocator_context()
        allocator = _allocator("cpu", "swa", lazy=True)
        win = allocator.swa_attn_allocator
        tokens = allocator.alloc(16)
        self.assertIsNotNone(tokens)
        prefix, tail = tokens[:12], tokens[12:]
        prefix_phys = win.ids.virtual_to_physical[prefix].tolist()
        tail_phys = win.ids.virtual_to_physical[tail].tolist()
        self.assertGreater(min(prefix_phys), max(tail_phys))
        # Retire the SWA prefix and start a HiCache backup on the retained tail.
        allocator.free_window(win.sub_pool_name, prefix)
        ev = self._UnfiredEvent()
        win.record_transfer(ev, tail, writes=False)
        first, end = win._span_range()
        # Packing window retreats past the retired prefix with ZERO fence on vacated!
        with band_module.allocator_operation(allocator.bands, moves=True):
            win.pack_on_device()
        new_end = win._span_range()[1]
        self.assertLess(new_end, end)
        c = win._range_clearance(new_end, end, (band_module.Consumer.FORWARD,))
        self.assertEqual(c.waits(), ())
        self.assertEqual(allocator.verify_byte_accounting(), [])


if __name__ == "__main__":
    unittest.main()
