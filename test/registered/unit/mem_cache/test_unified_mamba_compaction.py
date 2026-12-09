"""Physical Mamba relocation preserves payloads without a main-state gather."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from test_unified_mamba_views import _make_pool

from sglang.srt.environ import InvariantCheckLevel, envs
from sglang.srt.mem_cache.kv.alloc import page_usage
from sglang.srt.mem_cache.kv.alloc.band import Band
from sglang.srt.mem_cache.kv.layout.state import StateView
from sglang.test.ci.ci_register import register_cpu_ci, register_cuda_ci
from sglang.test.test_utils import CustomTestCase
from sglang.test.unified_allocator_fixtures import (
    UnifiedGeometry,
    build_unified_bundle,
    setup_allocator_context,
)

register_cpu_ci(est_time=11, suite="base-a-test-cpu")
register_cuda_ci(est_time=18, stage="extra-a", runner_config="1-gpu-small")


class TestMambaCompaction(CustomTestCase):
    def _fixture(self, device, direction="up", count=32):
        pool, spec = _make_pool(
            mamba_layer_num=2,
            conv_state_shapes=[(8, 3), (4, 2)],
            conv_dtype=torch.bfloat16,
            temporal_state_shape=(16, 64, 128) if device == "cuda" else (2, 4, 8),
            temporal_dtype=torch.float32,
            want_slots=count + 8,
            device=device,
            grow_direction=direction,
        )
        kv = StateView(
            arena=pool,
            spec=pool.spec("mamba"),
            mamba_layer_ids=[1, 3],
        )
        alloc = Band(
            arena=pool,
            sub_pool_name="mamba",
            device=device,
            is_id_owner=True,
        )
        full = Band(
            arena=pool,
            sub_pool_name="full",
            device=device,
            is_id_owner=True,
        )
        alloc.bind_peer(full)
        full.bind_peer(alloc)
        full_ids = full.alloc(4).clone()
        full_pages = full.ids.virtual_to_physical[full_ids].cpu().tolist()
        ids = alloc.alloc(count).clone()
        ids = ids[torch.argsort(alloc.ids.virtual_to_physical[ids])]
        original_pages = alloc.ids.virtual_to_physical[ids].cpu().tolist()
        # Independent, byte-varying reference. Keep floating values finite for COW.
        gen = torch.Generator().manual_seed(42137)
        raw = torch.randint(0, 64, pool.raw.shape, dtype=torch.uint8, generator=gen)
        pool.raw.copy_(raw)
        # Unit moves of the state band, as (dst, src) per call.
        move = Mock()
        arena_move = pool.move_units

        def recorded(name, dst, src):
            if name == "mamba":
                move(dst, src)
            return arena_move(name, dst, src)

        pool.move_units = recorded
        return SimpleNamespace(
            pool=pool,
            spec=spec,
            kv=kv,
            alloc=alloc,
            full=full,
            ids=ids,
            original_pages=original_pages,
            full_pages=full_pages,
            raw=raw,
            move=move,
            count=count,
        )

    def _verify(self, f, freed):
        raw = f.pool.raw.cpu()
        current = f.alloc.ids.virtual_to_physical[f.ids].cpu().tolist()
        expected_pairs = set()
        for i, (v, old, new) in enumerate(
            zip(f.ids.cpu().tolist(), f.original_pages, current)
        ):
            if i in freed:
                self.assertEqual(new, -1)
                continue
            if old != new:
                expected_pairs.add((old, new))
            n = f.spec.entry_bytes()
            self.assertTrue(
                torch.equal(
                    raw[new * n : (new + 1) * n], f.raw[old * n : (old + 1) * n]
                )
            )
            self.assertEqual(int(f.alloc.ids.physical_to_virtual[new]), v)
        self.assertTrue(
            torch.equal(raw[: f.spec.entry_bytes()], f.raw[: f.spec.entry_bytes()])
        )
        for p in f.full_pages:
            n = f.full.entry_bytes
            self.assertTrue(
                torch.equal(raw[p * n : (p + 1) * n], f.raw[p * n : (p + 1) * n])
            )
        actual_pairs = set()
        for call in f.move.call_args_list:
            dst, src = call.args
            src, dst = src.cpu().tolist(), dst.cpu().tolist()
            self.assertFalse(set(src) & set(dst))
            self.assertEqual(len(dst), len(set(dst)))
            actual_pairs.update(zip(src, dst))
        self.assertEqual(actual_pairs, expected_pairs)
        self.assertTrue(expected_pairs)

    def _exercise(self, device, direction, mode, count=32):
        f = self._fixture(device, direction, count=count)
        holes = f.count // 4
        if device == "cuda":
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            before = torch.cuda.memory_allocated()
        f.alloc.free(f.ids[holes : 2 * holes])
        if mode == "urgent":
            self.assertEqual(f.alloc.flush_for_allocation(), holes)
        elif mode == "opportunistic":
            self.assertEqual(f.alloc.flush_opportunistic(), holes)
        if device == "cuda":
            torch.cuda.synchronize()
            extra_peak = torch.cuda.max_memory_allocated() - before
            # A unit move copies in place: no entry-sized scratch.
            self.assertLess(extra_peak, f.spec.entry_bytes())
        self._verify(f, set(range(holes, 2 * holes)))
        self.assertEqual(sum(c.args[0].numel() for c in f.move.call_args_list), holes)
        self.assertEqual(f.alloc.flush_for_allocation(), 0)
        # Ordinary COW copies whole entries after relocation, as one unit move
        # of the band on the int32 slot ids a forward passes, and writes no
        # other byte of the arena.
        cow_ids = f.alloc.alloc(2).clone()
        dst = f.alloc.ids.virtual_to_physical[cow_ids].to(torch.int32)
        src = f.alloc.ids.virtual_to_physical[f.ids[-2:]].to(torch.int32)
        before_cow = f.pool.raw.cpu()
        expected = before_cow.clone()
        n = f.spec.entry_bytes()
        for s, d in zip(src.tolist(), dst.tolist()):
            expected[d * n : (d + 1) * n] = before_cow[s * n : (s + 1) * n]
        moves = len(f.move.call_args_list)
        f.kv.copy_from(src, dst)
        self.assertTrue(torch.equal(f.pool.raw.cpu(), expected))
        self.assertEqual(len(f.move.call_args_list), moves + 1)
        state_tensors = [*f.kv.mamba_cache.conv, f.kv.mamba_cache.temporal]
        sources = [t[:, src].clone() for t in state_tensors]
        f.kv.clear_slots(dst)
        for tensor, source in zip(state_tensors, sources):
            self.assertEqual(torch.count_nonzero(tensor[:, dst]).item(), 0)
            self.assertTrue(torch.equal(tensor[:, src], source))
        before_empty = f.pool.raw.clone()
        f.pool.move_units("mamba", f.ids[:0], f.ids[:0])
        self.assertTrue(torch.equal(f.pool.raw, before_empty))

    def test_state_copy_onto_its_own_source_is_refused(self):
        """A state copy runs its pairs concurrently on the device, so a slot
        that is both a source and a destination would read a half-written
        entry; invariant checks refuse it."""
        f = self._fixture("cpu", "down", count=4)
        slots = f.alloc.ids.virtual_to_physical[f.ids].to(torch.int32)
        with envs.SGLANG_INVARIANT_CHECK.override(int(InvariantCheckLevel.STRICT)):
            with self.assertRaisesRegex(RuntimeError, "state.copy_disjoint"):
                f.kv.copy_from(slots[:2], slots[1:3])

    def test_side_states_beside_the_entry_are_refused(self):
        f = self._fixture("cpu", "down", count=4)
        with self.assertRaisesRegex(ValueError, "whole state in its entry"):
            f.kv.register_slot_state(object())


class _Event:
    """A forward's done event, fired by the test."""

    def __init__(self):
        self.fired = False

    def query(self):
        return self.fired


class TestForwardWriteSets(CustomTestCase):
    def _allocator(self):
        setup_allocator_context()
        bundle = build_unified_bundle(
            UnifiedGeometry(chain="mamba", full_layer_ids=(0,), state_layer_ids=(1,))
        )
        return bundle.token_to_kv_pool_allocator

    def test_state_band_records_every_slot_the_forward_writes(self):
        # State kernels write the working slots of the batch's rows in place,
        # plus its tracking and copy-on-write slots; compaction must see them.
        allocator = self._allocator()
        storage = allocator.storage
        storage.requests.req_index_to_mamba_index_mapping[torch.tensor([1, 2])] = (
            torch.tensor([5, 6], dtype=torch.int32)
        )
        tokens = torch.tensor([10, 11])
        track = torch.tensor([7, -1])
        with patch.object(page_usage, "_owned", wraps=page_usage._owned) as owned:
            storage.record_forward(
                _Event(),
                written_tokens=tokens,
                token_writes_unknown=False,
                req_pool_indices=torch.tensor([1, 2]),
                state_slots=(track, None),
            )
        # The state ids are built fresh for the ledger, so only the token ids
        # the caller keeps are copied.
        self.assertEqual(owned.call_count, 1)
        tokens.fill_(0)
        track.fill_(0)
        state = allocator.mamba_allocator.usage.forwards()
        self.assertEqual(state[-1].ids.tolist(), [5, 6, 7, -1])
        owner = allocator.full_attn_allocator.usage.forwards()
        # The ledger keeps its own copy of the ids it is handed.
        self.assertEqual(owner[-1].ids.tolist(), [10, 11])

    def test_host_copies_are_recorded_on_the_members_they_touch(self):
        # A submitted host copy names its rows per sub-pool view; a move then
        # waits it, or releases what it reads, only for those rows.
        allocator = self._allocator()
        storage = allocator.storage
        owner_ids, state_slots = torch.tensor([3, 4]), torch.tensor([1])
        # A host pool without DCP: controller ids are the pool's own.
        host_pool = SimpleNamespace(dcp_size=1)
        transfers = [
            SimpleNamespace(
                device_pool=storage.view(name), device_indices=ids, host_pool=host_pool
            )
            for name, ids in (
                (allocator.roles.owner, owner_ids),
                (allocator.roles.state, state_slots),
            )
        ]
        # A fused draft's view is not a sub-pool: its rows ride in the target's.
        transfers.append(
            SimpleNamespace(
                device_pool=object(),
                device_indices=torch.tensor([9]),
                host_pool=host_pool,
            )
        )
        done = _Event()
        storage.record_host_transfer(done, transfers, writes=True)
        for band, ids in (
            (allocator.full_attn_allocator, owner_ids),
            (allocator.mamba_allocator, state_slots),
        ):
            (use,) = band.usage.transfers()
            self.assertIs(use.signal.events, done)
            self.assertEqual(use.ids.tolist(), ids.tolist())
            self.assertIsNot(use.ids, ids)
            self.assertTrue(use.writes)
            self.assertIsNone(use.release)
            self.assertIsNone(use.unit_tokens)  # controller ids, translated when read
        done.fired = True
        allocator.full_attn_allocator.usage.prune()
        self.assertEqual(allocator.full_attn_allocator.usage.transfers(), [])

    def test_unknown_token_writes_hold_non_urgent_moves(self):
        # A pipeline stage's verify forward produces its own write slots, so
        # nothing may move until it ends, even with a newer forward recorded.
        allocator = self._allocator()
        owner = allocator.full_attn_allocator
        ids = owner.alloc(4)
        owner.free(ids[1:3])
        unknown, known = _Event(), _Event()
        for event, tokens in ((unknown, None), (known, ids[3:])):
            allocator.storage.record_forward(
                event,
                written_tokens=tokens,
                token_writes_unknown=tokens is None,
                req_pool_indices=torch.tensor([0]),
                state_slots=(),
            )
        self.assertEqual(owner.flush_opportunistic(), 0)
        # Retiring the newer forward retires the older one with it.
        unknown.fired = known.fired = True
        allocator.storage.retire_forward(known)
        self.assertGreater(owner.flush_opportunistic(), 0)


if __name__ == "__main__":
    unittest.main()
