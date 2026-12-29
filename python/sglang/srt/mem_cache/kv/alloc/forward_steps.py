"""The forwards a lazily compacting unified pool may still be read or written by.

Under the overlap scheduler, the forward launched before a result is processed
may still read the pages of a request that result ends and write the request's
next slot. Its shared metadata reads end before the result is processed (the
scheduler's write-after-read barrier), so a free returns the ids at once. Only
the physical pages wait: the pool writes a freed page from the schedule stream
when it hands it out (zeroing) or compacts into it, and the schedule stream is
not ordered after that forward.

Each band therefore keeps the physical pages freed while a forward is in flight
pending under the newest unprocessed forward that recorded its `forward_done`
event. They join the free list once the scheduler has processed that forward's
result (`Band.release_pending_through`): the result processor has synchronized
a completion that covers `forward_done` by then (`Scheduler._on_step_processed`),
so every forward up to it has finished, and other consumers (HiCache copies,
disaggregation peers) inherit that order through the schedule stream. Pending
pages count as free in capacity checks; a take or an urgent recovery may reuse
them earlier only by settling (`Band.settle_pending`), which queues a stream
wait on their events.

No managed page is freed or allocated between a step's launch and the recording
of its event (`ForwardSteps.forward_recorded` asserts it), so every pending page
has an event to wait.

A copy that reads pages about to be freed (a retraction backup) runs behind
the newest unprocessed forward and registers its end there
(`ForwardSteps.copy_pending`): until that forward is processed, pages
freed also wait for the copy when they settle, and processing it makes the
current stream wait for the copy, ahead of every later reuse.
"""

from __future__ import annotations

from typing import Dict, List, NamedTuple, Optional, Tuple

import torch

from sglang.srt.mem_cache.kv.alloc.signals import wait_signals


def record_forward_writes(
    storage, batch, forward_done, written_tokens: torch.Tensor | None
) -> None:
    """Register the slots that compaction must leave alone until this forward ends.

    Speculation writes past the known token range and builds state indices
    on another stream. Neither write set is safe to gather on this stream.
    """
    unknown = not batch.spec_algorithm.is_none()
    state_slots = ()
    if not unknown:
        track = batch.mamba_track_indices
        if track is not None and batch.forward_mode.is_decode():
            plan = batch.decode_tracking
            if plan is not None and plan.boundaries is not None:
                if not any(plan.boundaries.mask):
                    track = None
        cow = batch.pending_state_init.cow_destinations
        if track is not None or cow is not None:
            state_slots = (track, cow)
    storage.record_forward(
        forward_done,
        written_tokens=written_tokens,
        token_writes_unknown=unknown,
        req_pool_indices=batch.req_pool_indices,
        state_slots=state_slots,
        state_writes_unknown=unknown,
    )


class ForwardLaunch(NamedTuple):
    """A launched step's record, carried by its result to processing."""

    seq: int


class _Batch(NamedTuple):
    """The physical pages freed while ``step`` was the newest unprocessed
    recorded forward, as freed (one chunk per free), the event that forward
    records, their host-known count, and the ends of copies still reading
    some of them."""

    step: int
    event: Optional[torch.cuda.Event]
    pages: Tuple[torch.Tensor, ...]
    count: int
    copies: Tuple[torch.cuda.Event, ...] = ()


class PendingPages:
    """A band's physical pages pending until their forward is processed,
    oldest forward first, one batch per forward. Immutable: every change
    returns a new value, so a band rebinds it (a capacity field, which bumps
    the capacity epoch) and an allocation rollback restores the old one.
    Shared by end and float bands."""

    __slots__ = ("_batches", "count")

    def __init__(self, batches: Tuple[_Batch, ...] = ()) -> None:
        self._batches = batches
        self.count = sum(batch.count for batch in batches)

    def __bool__(self) -> bool:
        return self.count > 0

    def __len__(self) -> int:
        """The number of batches."""
        return len(self._batches)

    def pages(self) -> List[torch.Tensor]:
        """Every pending chunk, in batch order."""
        return [pages for batch in self._batches for pages in batch.pages]

    def batches_for(self, count: int) -> int:
        """The fewest oldest batches holding ``count`` pages; all of them when
        they hold fewer."""
        held = 0
        for n, batch in enumerate(self._batches, 1):
            held += batch.count
            if held >= count:
                return n
        return len(self._batches)

    def oldest(
        self, n: int
    ) -> Tuple[List[torch.Tensor], List[Optional[torch.cuda.Event]], PendingPages]:
        """Detach the ``n`` oldest batches, whole: their chunks, each distinct
        event they wait, and what stays pending."""
        taken = self._batches[:n]
        events: List[Optional[torch.cuda.Event]] = []
        for event in [e for batch in taken for e in (batch.event, *batch.copies)]:
            if all(event is not e for e in events):
                events.append(event)
        chunks = [pages for batch in taken for pages in batch.pages]
        return chunks, events, PendingPages(self._batches[n:])

    def add(
        self,
        step: int,
        event: Optional[torch.cuda.Event],
        pages: torch.Tensor,
        count: int,
        copies: Tuple[torch.cuda.Event, ...] = (),
    ) -> PendingPages:
        """These pages were freed while ``step`` was the key, before the
        ``copies`` reading them end."""
        batches = self._batches
        if batches and batches[-1].step == step:
            last = batches[-1]
            merged = _Batch(
                step,
                event,
                last.pages + (pages,),
                last.count + count,
                last.copies + tuple(c for c in copies if c not in last.copies),
            )
            return PendingPages(batches[:-1] + (merged,))
        assert not batches or batches[-1].step < step, (
            f"pages pending for forward {step} after forward {batches[-1].step}"
        )
        return PendingPages(batches + (_Batch(step, event, (pages,), count, copies),))

    def processed_through(self, step: int) -> Tuple[List[torch.Tensor], PendingPages]:
        """Detach the batches of forwards up to ``step``, processed: their
        chunks, and what stays pending."""
        n = 0
        while n < len(self._batches) and self._batches[n].step <= step:
            n += 1
        if n == 0:
            return [], self
        out = [pages for batch in self._batches[:n] for pages in batch.pages]
        return out, PendingPages(self._batches[n:])


NO_PENDING_PAGES = PendingPages()


class ForwardSteps:
    """Launch records, and the `forward_done` event of each unprocessed
    forward that recorded one; one per lazy unified chain."""

    def __init__(self, bands) -> None:
        self._bands = tuple(bands)
        for band in self._bands:
            band.forward_steps = self
        self._launched = 0
        # The newest launch, until its forward records its event or its result
        # is processed.
        self._open: Optional[int] = None
        # Managed frees and allocations while a launch is open.
        self._open_activity = 0
        # Unprocessed recorded forwards, in launch order, with their events.
        self._events: Dict[int, Optional[torch.cuda.Event]] = {}
        # The newest recorded forward processed: the processed prefix.
        self._processed = 0
        # Copies reading pages being freed, by the forward they run behind.
        self._copies: List[Tuple[int, torch.cuda.Event]] = []

    def forward_launched(self) -> ForwardLaunch:
        """A step was launched; its forward, if it has one, is enqueued next."""
        self._launched += 1
        self._open = self._launched
        self._open_activity = 0
        return ForwardLaunch(self._launched)

    def forward_recorded(self, event: Optional[torch.cuda.Event]) -> None:
        """The newest step's forward is enqueued and ``event`` records its end:
        pages freed from now on stay pending under this forward."""
        seq = self._open
        assert seq is not None and seq == self._launched, (
            "a forward was recorded with no step launched"
        )
        assert self._open_activity == 0, (
            f"{self._open_activity} managed frees or allocations between step "
            f"{seq}'s launch and its forward's event"
        )
        # A fresh event per forward: pending pages wait the one they name.
        assert event is None or all(e is not event for e in self._events.values()), (
            "a forward_done event recorded again while a forward in flight holds it"
        )
        self._events[seq] = event
        self._open = None

    def copy_pending(self, end: torch.cuda.Event) -> None:
        """A copy that ends at ``end``, queued behind the newest unprocessed
        forward, reads pages about to be freed."""
        key = self.pending_key()
        assert key is not None, "a pending copy needs a forward in flight"
        self._copies.append((key[0], end))

    @property
    def copies(self) -> Tuple[torch.cuda.Event, ...]:
        """The copies a page freed now waits for besides its forward."""
        return tuple(end for _, end in self._copies)

    def wait_copies(self) -> None:
        """Order the current stream after every registered copy, and forget
        them."""
        if self._copies:
            wait_signals(self.copies)
            self._copies = []

    def note_activity(self) -> None:
        """A band freed or allocated managed pages."""
        if self._open is not None:
            self._open_activity += 1

    def pending_key(self) -> Optional[Tuple[int, Optional[torch.cuda.Event]]]:
        """The forward, and its event, that pages freed now stay pending under:
        the newest unprocessed recorded forward. None when none is in flight:
        the page is free at once."""
        if not self._events:
            return None
        seq = next(reversed(self._events))
        return seq, self._events[seq]

    def forward_processed(self, launch: Optional[ForwardLaunch]) -> None:
        """The result of the step launched as ``launch`` was processed. A
        recorded forward, and every earlier one, retires from each band's
        ledger, and the pages pending under them join their band's free list.
        A step without a recorded forward advances nothing."""
        if launch is None:
            return
        if self._open == launch.seq:
            self._open = None
        if launch.seq not in self._events:
            return
        oldest = next(iter(self._events))
        assert launch.seq == oldest, (
            f"recorded forward {launch.seq} processed before forward {oldest}"
        )
        event = self._events.pop(oldest)
        self._processed = oldest
        ended = [end for seq, end in self._copies if seq <= oldest]
        if ended:
            # Pages freed from now on are free at once: what writes them next
            # follows the current stream, which waits for the copies first.
            self._copies = [(seq, end) for seq, end in self._copies if seq > oldest]
            wait_signals(tuple(ended))
        for band in self._bands:
            if event is not None:
                # The same proof retires the forward's ledger records (and every
                # earlier forward's): what it writes, and what it may read.
                band.retire_forward(event)
            band.release_pending_through(oldest)
        if not self._events:
            self.check_idle()

    def in_flight(self) -> bool:
        """Whether a recorded forward is unprocessed."""
        return bool(self._events)

    def check_idle(self) -> None:
        """With no recorded forward in flight, no page is pending."""
        for band in self._bands:
            assert not band._pending_until_retire, (
                f"{band.sub_pool_name}: {band._pending_until_retire_pages} pages "
                f"pending with no forward in flight"
            )


def forward_steps_of(allocator) -> Optional[ForwardSteps]:
    """The pool's forward steps, if its freed pages wait for forwards in flight."""
    steps = getattr(allocator, "forward_steps", None)
    return steps if isinstance(steps, ForwardSteps) else None
