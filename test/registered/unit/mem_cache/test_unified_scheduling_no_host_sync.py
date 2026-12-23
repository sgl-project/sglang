"""The unified pool's per-step allocation and release paths issue no host
sync. On the scheduler stream a sync waits for every queued op; behind the WAR
barrier that parks the host until the in-flight forward's shared reads end,
which for an extend is the whole forward."""

import unittest
from unittest import mock

import torch

from sglang.srt.environ import InvariantCheckLevel, envs
from sglang.srt.mem_cache.kv.alloc import band as band_module
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase
from sglang.test.unified_allocator_fixtures import (
    UnifiedGeometry,
    build_unified_bundle,
    setup_allocator_context,
)

register_cuda_ci(est_time=20, stage="base-b", runner_config="1-gpu-small")

PAGE_SIZE = 4
CHAINS = {
    "full+window": dict(chain="swa", full_layer_ids=(0,), swa_layer_ids=(1,)),
    "full+state": dict(chain="mamba", full_layer_ids=(0,), state_layer_ids=(1,)),
    "full+window+state": dict(
        chain="tri", full_layer_ids=(0,), swa_layer_ids=(1,), state_layer_ids=(2,)
    ),
}


def _sync_error(fn):
    """The RuntimeError torch raises if `fn` synchronizes, or None."""
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        fn()
    except RuntimeError as exc:
        return exc
    finally:
        torch.cuda.set_sync_debug_mode("default")
        torch.cuda.synchronize()
    return None


def _cuda(values):
    return torch.tensor(values, dtype=torch.int64).cuda()


class _Step:
    """One scheduling step's allocator calls on a two-request batch: extend,
    decode, a window's tail-only extend, window retirement, a fresh request's
    state clear and release."""

    def __init__(self, allocator):
        self.allocator = allocator
        self.has_window = allocator.swa_attn_allocator is not None
        self.has_state = allocator.mamba_allocator is not None
        # Host lengths are computed before the checked call, as the scheduler
        # stages them; the device copies come from pinned-free CPU tensors.
        self.seq = torch.tensor([2 * PAGE_SIZE, PAGE_SIZE + 2], dtype=torch.int64)
        self.zero = torch.zeros(2, dtype=torch.int64)
        self.seq_d, self.zero_d, self.no_last = (
            _cuda(self.seq.tolist()),
            _cuda([0, 0]),
            _cuda([-1, -1]),
        )
        self.decode = self.seq + 1
        self.decode_d = _cuda(self.decode.tolist())
        self.tail_seq = torch.tensor([3 * PAGE_SIZE], dtype=torch.int64)
        self.tail_seq_d = _cuda(self.tail_seq.tolist())
        self.tail_prefix = torch.zeros(1, dtype=torch.int64)
        self.tail_prefix_d = _cuda([0])
        self.tail_last = _cuda([-1])
        if self.has_state:
            name = allocator.mamba_allocator.sub_pool_name
            first = allocator.arena.first_entry(name)
            self.state_entries = _cuda([first, first + 1])

    def extend(self):
        self.out = self.allocator.alloc_extend(
            self.zero_d,
            self.zero,
            self.seq_d,
            self.seq,
            self.no_last,
            int(self.seq.sum()),
        )
        assert self.out is not None

    def decode_step(self):
        first = int(self.seq[0])
        self.last = self.out[torch.tensor([first - 1, int(self.seq.sum()) - 1])].cuda()
        return lambda: self.allocator.alloc_decode(
            self.decode_d, self.decode, self.last
        )

    def tail_extend(self):
        tokens = int(self.tail_seq[0])
        return self.allocator.alloc_extend_swa_tail(
            self.tail_prefix_d,
            self.tail_prefix,
            self.tail_seq_d,
            self.tail_seq,
            self.tail_last,
            tokens,
            window_tail_lens=dict.fromkeys(
                self.allocator.window_pool_names(), PAGE_SIZE + 1
            ),
        )

    def retire_window(self):
        self.allocator.free_window_segment(
            self.allocator.roles.window, self.out[:PAGE_SIZE], start_pos=0
        )

    def release(self, decoded):
        first = int(self.seq[0])
        # The first request's row with its decoded token: two whole pages and
        # one token of the third.
        row = torch.cat([self.out[:first], decoded[:1]])
        if self.has_window:
            # The retired first page left the window; the rest are still in it.
            self.allocator.free_full_segment(row[:PAGE_SIZE], start_pos=0)
            self.allocator.free_segment(row[PAGE_SIZE:], start_pos=PAGE_SIZE)
        else:
            self.allocator.free_segment(row, start_pos=0)

    def state_slots(self):
        slots = self.allocator.alloc_state_slots(2)
        assert slots is not None
        # A request's 0-d slot id, as PD preallocation translates it to clear it.
        self.allocator.state.slots.translate(slots[0])
        self.allocator.mamba_allocator.free(slots)

    def clear_state(self):
        self.allocator.state.pool.clear_slots(self.state_entries)


class TestUnifiedSchedulingNoHostSync(CustomTestCase):
    def _allocator(self, chain):
        setup_allocator_context()
        return build_unified_bundle(
            UnifiedGeometry(
                **CHAINS[chain],
                page_size=PAGE_SIZE,
                full_tokens=64 * PAGE_SIZE,
                swa_tokens=64 * PAGE_SIZE,
                device="cuda",
            )
        ).token_to_kv_pool_allocator

    def _run(self, step):
        """Every call once, checking each for a host sync; the second pass
        runs with every kernel loaded and the allocator's memory cached."""
        errors = {}
        for checked in (False, True):
            check = _sync_error if checked else (lambda fn: fn())
            errors["extend"] = check(step.extend)
            decode = step.decode_step()
            decoded = []
            errors["decode"] = check(lambda: decoded.append(decode()))
            if step.has_state:
                errors["state slots"] = check(step.state_slots)
                errors["state clear"] = check(step.clear_state)
            if step.has_window:
                tail = []
                errors["window tail extend"] = check(
                    lambda: tail.append(step.tail_extend())
                )
                errors["window retirement"] = check(step.retire_window)
            errors["release"] = check(lambda: step.release(decoded[0]))
            torch.cuda.synchronize()
            step.allocator.clear()
        return {name: error for name, error in errors.items() if error is not None}

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_per_step_paths_do_not_synchronize(self):
        for chain in CHAINS:
            with self.subTest(chain=chain):
                errors = self._run(_Step(self._allocator(chain)))
                self.assertEqual(errors, {}, f"{chain} synchronized: {errors}")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_a_checked_state_copy_does_not_synchronize(self):
        """A prefill's copy-on-write of prefix-hit states with invariant checks
        on: 32 pairs, several of them copying one cached source."""
        setup_allocator_context()
        allocator = build_unified_bundle(
            UnifiedGeometry(
                **CHAINS["full+state"],
                page_size=PAGE_SIZE,
                full_tokens=64 * PAGE_SIZE,
                swa_tokens=64 * PAGE_SIZE,
                state_slots=40,
                device="cuda",
            )
        ).token_to_kv_pool_allocator
        name = allocator.mamba_allocator.sub_pool_name
        self.assertGreaterEqual(allocator.arena.num_entries(name), 36)
        first = allocator.arena.first_entry(name)
        src = torch.tensor(
            [first + i % 4 for i in range(32)], dtype=torch.int32, device="cuda"
        )
        dst = torch.arange(first + 4, first + 36, dtype=torch.int32, device="cuda")
        pool = allocator.state.pool
        with envs.SGLANG_INVARIANT_CHECK.override(int(InvariantCheckLevel.WARN)):
            pool.copy_from(src, dst)
            self.assertIsNone(_sync_error(lambda: pool.copy_from(src, dst)))


class TestNoHostReadAfterAStreamWait(CustomTestCase):
    """Once a take has made the schedule stream wait for the running forward
    (a hole it may still read is zeroed after it), any host read in the same
    step waits for that forward too. A later take that chooses its pages on
    the host, in another band of the chain, must find everything it reads
    already on the host."""

    def _step(self, sleep_cycles: int, armed: bool):
        """Free rows under a forward running ``sleep_cycles`` late, then take
        as many pages again: the owner end waits the forward before it zeroes
        the holes it takes, then the window end chooses its holes on the host.
        With ``armed``, any host sync after the first stream wait raises.
        Returns the error raised, or None."""
        setup_allocator_context()
        allocator = build_unified_bundle(
            UnifiedGeometry(
                **CHAINS["full+window"],
                page_size=PAGE_SIZE,
                full_tokens=16 * PAGE_SIZE,
                swa_tokens=16 * PAGE_SIZE,
                device="cuda",
            )
        ).token_to_kv_pool_allocator
        bands = (allocator.full_attn_allocator, allocator.swa_attn_allocator)
        self.assertTrue(all(band._zero_pages_on_alloc for band in bands))
        rows = allocator.alloc(8 * PAGE_SIZE)
        self.assertIsNotNone(rows)
        done = torch.cuda.Event()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            torch.cuda._sleep(sleep_cycles)
            done.record(stream)
        # The step is launched and its forward recorded, as the scheduler
        # does: the rows freed below stay pending under it.
        allocator.forward_steps.forward_launched()
        allocator.forward_steps.forward_recorded(done)
        allocator.set_latest_forward_done_event(done)
        # The forward writes every row (a released row's next slot, in an
        # overlapped batch), so every page freed below is one it may still
        # write, in both ends.
        allocator.set_inflight_forward(done, rows, None)
        allocator.free(rows[4 * PAGE_SIZE :])
        wait = band_module.wait_signals
        waits = []

        def wait_then_arm(*args, **kwargs):
            wait(*args, **kwargs)
            waits.append(1)
            if armed:
                torch.cuda.set_sync_debug_mode("error")

        error = None
        try:
            with mock.patch.object(band_module, "wait_signals", wait_then_arm):
                taken = allocator.alloc(4 * PAGE_SIZE)
        except RuntimeError as exc:
            error = exc
        finally:
            torch.cuda.set_sync_debug_mode("default")
        torch.cuda.synchronize()
        if armed:
            # The take waited the running forward (its pending pages), which
            # armed the guard for the rest of it.
            self.assertTrue(waits, "the take queued no wait: the guard never armed")
        if error is None:
            self.assertIsNotNone(taken)
            self.assertEqual(allocator.verify_byte_accounting(), [])
        return error

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_a_pending_reuse_take_reads_nothing(self):
        """Rows freed under a launched forward stay pending; a take that needs
        them settles them with a stream wait alone. With host syncs refused
        from the allocation's entry, it raises nothing."""
        for armed in (False, True):  # the first run loads every kernel
            setup_allocator_context()
            allocator = build_unified_bundle(
                UnifiedGeometry(
                    **CHAINS["full+window"],
                    page_size=PAGE_SIZE,
                    full_tokens=16 * PAGE_SIZE,
                    swa_tokens=16 * PAGE_SIZE,
                    device="cuda",
                )
            ).token_to_kv_pool_allocator
            steps = allocator.forward_steps
            rows = allocator.alloc(allocator.available_size())
            self.assertIsNotNone(rows)
            done = torch.cuda.Event()
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                torch.cuda._sleep(2_000_000_000 if armed else 0)
                done.record(stream)
            steps.forward_launched()
            steps.forward_recorded(done)
            allocator.set_latest_forward_done_event(done)
            allocator.set_inflight_forward(done, rows, None)
            allocator.free(rows[: 4 * PAGE_SIZE])
            self.assertTrue(
                any(band._pending_until_retire for band in allocator.members)
            )
            error = None
            if armed:
                torch.cuda.set_sync_debug_mode("error")
            try:
                taken = allocator.alloc(4 * PAGE_SIZE)
            except RuntimeError as exc:
                error = exc
            finally:
                torch.cuda.set_sync_debug_mode("default")
            torch.cuda.synchronize()
            self.assertIsNone(error, f"a pending reuse read the host: {error}")
            self.assertIsNotNone(taken)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_a_host_take_after_a_zeroing_wait_reads_nothing(self):
        # Load every kernel and pinned buffer the path uses first.
        self.assertIsNone(self._step(0, armed=False))
        error = self._step(2_000_000_000, armed=True)
        self.assertIsNone(error, f"a host read followed a stream wait: {error}")


class TestAStateTakeLeavesAFencedOwnerUnread(CustomTestCase):
    """A state-slot take that reuses slots freed under the running forward
    waits that forward on the stream. A fence in the owner's span orders only
    the owner's takes: the state take must not read the owner's free or
    pending pages on the host, which would park the scheduler until the
    forward ends."""

    def _take(self, sleep_cycles: int, armed: bool):
        """Free two state slots and some owner rows under a forward running
        ``sleep_cycles`` late, fence a page of the owner's span, then take two
        slots again. Returns the error a host sync raised (with ``armed``),
        and whether the forward was still running after the take."""
        setup_allocator_context()
        allocator = build_unified_bundle(
            UnifiedGeometry(
                **CHAINS["full+state"],
                page_size=PAGE_SIZE,
                full_tokens=16 * PAGE_SIZE,
                device="cuda",
            )
        ).token_to_kv_pool_allocator
        owner, state = allocator.full_attn_allocator, allocator.mamba_allocator
        rows = allocator.alloc(8 * PAGE_SIZE)
        slots = allocator.alloc_state_slots(2)
        self.assertIsNotNone(rows)
        self.assertIsNotNone(slots)
        done = torch.cuda.Event()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            torch.cuda._sleep(sleep_cycles)
            done.record(stream)
        steps = allocator.forward_steps
        steps.forward_launched()
        steps.forward_recorded(done)
        allocator.set_latest_forward_done_event(done)
        allocator.set_inflight_forward(done, rows, slots)
        allocator.free(rows[4 * PAGE_SIZE :])
        state.free(slots)
        self.assertTrue(owner._pending_until_retire)
        self.assertTrue(state._pending_until_retire)
        page = owner._span_range()[0]
        owner.usage.vacate(
            done, [(page, page + 1)], page_bytes=owner.entry_bytes_per_page
        )
        self.assertTrue(owner._fence_may_order_takes())
        self.assertFalse(state._fence_may_order_takes())
        error = None
        if armed:
            torch.cuda.set_sync_debug_mode("error")
        try:
            taken = allocator.alloc_state_slots(2)
        except RuntimeError as exc:
            error = exc
        finally:
            torch.cuda.set_sync_debug_mode("default")
        running = not done.query()
        torch.cuda.synchronize()
        if error is None:
            self.assertIsNotNone(taken)
        return error, running

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_the_take_reads_nothing_of_the_owner(self):
        # Load every kernel and pinned buffer the path uses first.
        self.assertIsNone(self._take(0, armed=False)[0])
        error, running = self._take(2_000_000_000, armed=True)
        self.assertIsNone(error, f"the state take read the host: {error}")
        # Sync debug does not see an event wait on the host; this does.
        self.assertTrue(running, "the state take waited for the forward")


class TestAReliefReadsNothing(CustomTestCase):
    """A state slot that needs the owner packed first, with the owner's freed
    rows still pending under the running forward: the owner is packed on the
    device behind that forward, so the relief neither reads a page id on the
    host nor waits for the forward there."""

    def _relieve(self, sleep_cycles: int, armed: bool):
        """Fill the owner up to the state end, free its rows but the first
        and last page under a forward running ``sleep_cycles`` late, then take
        one state slot. Returns the error a host sync raised (with
        ``armed``), whether the forward was still running after the take, and
        the bands packed on the device."""
        setup_allocator_context()
        allocator = build_unified_bundle(
            UnifiedGeometry(
                **CHAINS["full+state"],
                page_size=PAGE_SIZE,
                full_tokens=64 * PAGE_SIZE,
                device="cuda",
            )
        ).token_to_kv_pool_allocator
        owner, state = allocator.full_attn_allocator, allocator.mamba_allocator
        rows = allocator.alloc(owner.available_size())
        self.assertIsNotNone(rows)
        self.assertFalse(allocator.state_slots_fit(1))
        done = torch.cuda.Event()
        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            torch.cuda._sleep(sleep_cycles)
            done.record(stream)
        steps = allocator.forward_steps
        steps.forward_launched()
        steps.forward_recorded(done)
        allocator.set_latest_forward_done_event(done)
        allocator.set_inflight_forward(done, rows, None)
        allocator.free(rows[PAGE_SIZE:-PAGE_SIZE])
        self.assertTrue(owner._pending_until_retire)
        packed = []
        real = band_module.Band.pack_on_device

        def counting(band, *args):
            packed.append(band.sub_pool_name)
            real(band, *args)

        error = None
        if armed:
            torch.cuda.set_sync_debug_mode("error")
        try:
            with mock.patch.object(band_module.Band, "pack_on_device", counting):
                slot = allocator.alloc_state_slots(1)
        except RuntimeError as exc:
            error = exc
        finally:
            torch.cuda.set_sync_debug_mode("default")
        running = not done.query()
        torch.cuda.synchronize()
        if error is None:
            self.assertIsNotNone(slot)
            self.assertEqual(allocator.verify_byte_accounting(), [])
        return error, running, packed, owner.sub_pool_name

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_the_owner_packs_on_the_device(self):
        # Load every kernel and pinned buffer the path uses first.
        error, _, packed, owner = self._relieve(0, armed=False)
        self.assertIsNone(error)
        self.assertEqual(packed, [owner])
        error, running, _, _ = self._relieve(2_000_000_000, armed=True)
        self.assertIsNone(error, f"the relief read the host: {error}")
        # Sync debug does not see an event wait on the host; this does.
        self.assertTrue(running, "the relief waited for the forward")


if __name__ == "__main__":
    unittest.main()
