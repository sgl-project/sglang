"""Load snapshot: publish scheduler load metrics for DP balancing and /v1/loads.

Architecture
------------

Each scheduler periodically publishes a ``LoadSnapshot`` containing its
current load metrics (running reqs, tokens, throughput, ...).  Two
transport backends are supported:

**SHM mode** (single-node, default)::

    Scheduler  ──ShmLoadSnapshotWriter──▶  /dev/shm mmap file
                                               ▲
    TokenizerManager  ──ShmLoadSnapshotReader───┘  (for /v1/loads)
    DataParallelController  ──ShmLoadSnapshotReader─┘  (for dispatch)

With the embedded Rust server (``SGLANG_RUST_SERVER``), each DP rank's
listener runs in that rank's scheduler process and reads only that rank's
slot, so SHM mode also covers multi-node DP attention: every node's ranks
write a node-local file.

**ZMQ mode** (multi-node DP attention without the Rust server, or
``SGLANG_LOAD_SNAPSHOT_USE_ZMQ=1``)::

    Scheduler (any node)  ──ZmqLoadSnapshotWriter (PUSH)──▶  network
                                                               │
    ZmqShmLoadSnapshotReader (PULL, node 0)  ◀─────────────────┘
        │  drains zmq, writes to SHM
        ▼
    /dev/shm mmap file (node 0)
        ▲
    TokenizerManager / DataParallelController  ──ShmLoadSnapshotReader──┘

Shared memory does not work across nodes, so multi-node DP attention
requires the ZMQ transport to reach node 0.  The ``ZmqShmLoadSnapshotReader`` on node 0
receives snapshots from all schedulers via zmq PUSH/PULL and writes them
into the local SHM file.  All readers (TokenizerManager,
DataParallelController) on
node 0 then read from SHM.

``zmq_reader_owner()`` decides which process on node 0 binds the zmq
PULL socket (only one can bind); the other reads plain SHM.
"""

from __future__ import annotations

import asyncio
import fcntl
import hashlib
import logging
import mmap
import os
import struct
from contextlib import contextmanager
from typing import Iterator, Optional

import msgspec
import msgspec.msgpack
import msgspec.structs

from sglang.srt.environ import envs
from sglang.srt.managers.io_struct import num_input_tokens, tokenized_requests
from sglang.srt.runtime_context import get_parallel, get_serving
from sglang.srt.utils.network import (
    is_zmq_endpoint_ipv6,
    restrict_zmq_peers,
    zmq_connect,
)

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def should_use_zmq() -> bool:
    """Whether to use zmq PUSH/PULL instead of shared memory for load snapshots.

    Shared memory (mmap) only works within a single node.  When schedulers
    run on multiple nodes (multi-node DP attention), they cannot write to
    the SHM file on node 0, so we fall back to zmq transport.  The Rust
    server needs no collector: each listener reads its own rank's slot from
    the file on its own node.  The env var ``SGLANG_LOAD_SNAPSHOT_USE_ZMQ``
    forces zmq mode for testing.
    """
    return (
        get_parallel().attn_dp_enabled
        and get_parallel().nnodes > 1
        and not envs.SGLANG_RUST_SERVER.get()
    ) or envs.SGLANG_LOAD_SNAPSHOT_USE_ZMQ.get()


_LOAD_AWARE_METHODS = frozenset({"total_requests", "total_tokens"})


def _tokenizer_load_snapshot_owner_caller() -> str:
    """The caller that plays the tokenizer-side zmq owner role.

    In multi-tokenizer mode (``tokenizer_worker_num > 1``) there are N
    independent tokenizer worker processes that would all try to bind the
    same zmq PULL endpoint.  Instead, the single ``MultiTokenizerRouter``
    process owns the socket (polls zmq -> SHM) and every worker reads SHM.
    """
    if get_serving().tokenizer_worker_num > 1:
        return "MultiTokenizerRouter"
    return "TokenizerManager"


def zmq_reader_owner(caller: str) -> bool:
    """Decide which process owns the zmq PULL socket.

    Exactly one of ``"DataParallelController"``, ``"TokenizerManager"``, or
    ``"MultiTokenizerRouter"`` must return True when zmq mode is active.  The
    owner polls zmq -> SHM; the others read SHM.

    Rules:
      - Non-zero node_rank: no TokenizerManager, DataParallelController only
        launches schedulers and waits -> nobody owns it.
      - dp_size == 1: no DataParallelController exists -> tokenizer-side owner
        owns it.
      - dp_size > 1, load-aware method: DataParallelController polls on every
        dispatch via refresh_load_budget() -> DataParallelController owns it.
      - dp_size > 1, round-robin / other: DataParallelController never reads
        load data -> tokenizer-side owner owns it (polls on /v1/loads calls).

    The tokenizer-side owner is the ``"MultiTokenizerRouter"`` caller in
    multi-tokenizer mode, otherwise the ``"TokenizerManager"`` caller. Which of
    the two it is only matters to a tokenizer-side caller, and asking costs the
    DP controller a `serving` read its role is not audited for -- so the
    controller answers from the parallel leaves alone.
    """
    if not should_use_zmq():
        return False
    if get_parallel().node_rank != 0:
        return False
    if caller == "DataParallelController":
        return (
            get_parallel().num_dp_ranks > 1
            and get_parallel().load_balance_method.lower() in _LOAD_AWARE_METHODS
        )
    if get_parallel().num_dp_ranks > 1 and (
        get_parallel().load_balance_method.lower() in _LOAD_AWARE_METHODS
    ):
        return False
    return caller == _tokenizer_load_snapshot_owner_caller()


# ---------------------------------------------------------------------------
# LoadSnapshot data class
# ---------------------------------------------------------------------------


class MemoryMetrics(msgspec.Struct, array_like=True):
    """Memory breakdown metrics."""

    weight_gb: float
    kv_cache_gb: float
    graph_gb: float
    token_capacity: int


class SpeculativeMetrics(msgspec.Struct, array_like=True):
    """Speculative decoding metrics."""

    accept_length: float
    accept_rate: float


class LoRAMetrics(msgspec.Struct, array_like=True):
    """LoRA adapter pool metrics."""

    slots_used: int
    slots_total: int
    utilization: float


class DisaggregationMetrics(msgspec.Struct, array_like=True):
    """PD disaggregation metrics."""

    mode: str  # "prefill", "decode", or "null"
    prefill_bootstrap_queue_reqs: int = 0
    prefill_inflight_queue_reqs: int = 0
    decode_prealloc_queue_reqs: int = 0
    decode_transfer_queue_reqs: int = 0
    decode_retracted_queue_reqs: int = 0
    kv_transfer_speed_gb_s: float = 0.0
    kv_transfer_latency_ms: float = 0.0
    # 1 while a full host staging pool holds back ready decode prealloc requests;
    # host-staged transfers whose KV landed but wait for device admission.
    decode_host_pool_blocked: int = 0
    decode_host_staged_landed_reqs: int = 0
    # Bootstrap requests decode reserved KV for (subset of the bootstrap queue).
    prefill_bootstrap_reserved_reqs: int = 0


class QueueMetrics(msgspec.Struct, array_like=True):
    """Detailed queue info breakdown."""

    waiting: int
    grammar: int
    paused: int
    retracted: int
    prealloc_ready: int


class PrefetchLoadStats(msgspec.Struct, frozen=True):
    """L3 prefetch queue depth and cumulative transfer counters."""

    num_waiting_prefetch_tokens: int = 0
    total_prefetch_tokens: int = 0
    total_prefetch_busy_us: int = 0
    total_prefetch_reqs: int = 0


# LoadSnapshot's nested sub-struct fields; every other struct field is a flat
# scalar returned under "core".
_SECTION_FIELDS = frozenset(
    {"memory", "speculative", "lora", "disaggregation", "queues"}
)


class LoadSnapshot(msgspec.Struct, omit_defaults=True):
    """Per-DP-rank load metrics: the SHM/zmq wire format and the /v1/loads source."""

    timestamp: float = 0.0
    dp_rank: int = 0
    num_running_reqs: int = 0
    num_waiting_reqs: int = 0
    num_waiting_uncached_tokens: int = 0
    # Generation requests that the frontend serving /v1/loads has pushed to
    # this rank's scheduler and this snapshot has not received yet
    # (``total_received_*``): work that no queue above shows while the
    # scheduler is busy in a forward. With their estimated uncached input
    # tokens: no prefix match has run for them, so their input tokens are
    # scaled by ``1 - recent_cache_hit_rate``, the same windowed rate
    # num_waiting_uncached_tokens uses for a waiting request without one. The
    # frontend fills these in when it serves the snapshot; the scheduler
    # leaves them 0.
    num_unreceived_reqs: int = 0
    num_unreceived_uncached_tokens: int = 0
    num_used_tokens: int = 0
    num_total_tokens: int = 0
    # num_total_tokens minus tokens still awaiting a KV transfer (equal to it
    # outside disaggregated decode).
    num_active_tokens: int = 0
    num_prealloc_ready_tokens: int = 0
    max_total_num_tokens: int = 0
    max_running_requests: int = 0
    token_usage: float = 0.0
    gen_throughput: float = 0.0
    cache_hit_rate: float = 0.0
    # The scheduler's windowed prefill hit rate, used by num_waiting_uncached_tokens.
    recent_cache_hit_rate: float = 0.0
    utilization: float = 0.0
    # cumulative counters
    total_prefill_uncached_tokens: int = 0
    # Causal query-key pairs those prefill tokens attended: per chunk,
    # extend * prefix + extend * (extend + 1) / 2, summed over requests.
    # Every layer is priced as full attention, so a model with sliding-window
    # layers (which attend at most their window) is overstated.
    total_prefill_attention_pairs: int = 0
    total_prefill_busy_us: int = 0
    # Generation requests, and their input tokens, the scheduler has taken in
    # from its frontend (see ``IntakeCounter``)
    total_received_reqs: int = 0
    total_received_tokens: int = 0
    # Cumulative L3 storage-prefetch tokens: storage-hit tokens L3 queries
    # returned, and those that did not become a usable prefetch, by reason
    # (sglang:storage_prefetch_*_tokens_total). None without storage metrics.
    total_storage_prefetch_hit_tokens: Optional[int] = None
    total_storage_prefetch_unfulfilled_tokens: Optional[dict[str, int]] = None
    # Cumulative L3 backup tokens: written to storage, and dropped before any
    # write (sglang:backuped_tokens_total,
    # sglang:hicache_backup_dropped_tokens_total). None without storage metrics.
    total_backuped_tokens: Optional[int] = None
    total_backup_dropped_tokens: Optional[int] = None
    # Seconds since the most recently evicted GPU KV page was last accessed;
    # None before any GPU KV eviction has occurred.
    gpu_cache_eviction_age_s: Optional[float] = None
    total_prefill_steps: int = 0
    # L3 prefetch queue & cumulative transfer counters
    num_waiting_prefetch_tokens: int = 0
    total_prefetch_tokens: int = 0
    total_prefetch_busy_us: int = 0
    total_prefetch_reqs: int = 0
    # Decode step-time moment sums
    decode_moments: Optional[list[float]] = None
    # The same sums [n, ΣB, Σt_us, ΣB², ΣB·t] for the attention-DP ranks,
    # which step in lockstep; attention-DP rank 0 (DP gather slot 0) only. A
    # sample is a step that rank launches (its own decode, or the idle batch
    # it runs while the others decode) in which every rank decodes, idles or
    # runs a prebuilt batch: B the requests summed over the ranks (> 0), t the
    # interval since its previous launch. The two launches before it must be
    # such steps too: the interval times the step one launch back, two under
    # the overlap schedule (so t and B are up to two steps apart, as in
    # decode_moments). Not reported under PP.
    decode_moments_gang: Optional[list[float]] = None

    memory: Optional[MemoryMetrics] = None
    speculative: Optional[SpeculativeMetrics] = None
    lora: Optional[LoRAMetrics] = None
    disaggregation: Optional[DisaggregationMetrics] = None
    queues: Optional[QueueMetrics] = None

    VALID_SECTIONS = frozenset(
        {"core", "memory", "spec", "lora", "disagg", "queues", "all"}
    )

    def to_dict(self, include: Optional[set[str]] = None) -> dict:
        load = {key: getattr(self, key) for key in _CORE_KEYS}

        if include is None or "all" in include:
            include_all = True
        else:
            if not (include <= self.VALID_SECTIONS):
                raise ValueError(
                    f"Invalid include sections: {include - self.VALID_SECTIONS}. "
                    f"Valid options: {sorted(self.VALID_SECTIONS)}"
                )
            if include == {"core"}:
                return load
            include_all = False

        for field, include_name, section in (
            ("memory", "memory", self.memory),
            ("speculative", "spec", self.speculative),
            ("lora", "lora", self.lora),
            ("disaggregation", "disagg", self.disaggregation),
            ("queues", "queues", self.queues),
        ):
            if section is None or (not include_all and include_name not in include):
                continue
            load[field] = msgspec.structs.asdict(section)

        return load


# Flat scalar fields returned under "core": every struct field but the sections.
_CORE_KEYS = tuple(
    f for f in LoadSnapshot.__struct_fields__ if f not in _SECTION_FIELDS
)


class IntakeCounter:
    """Cumulative generation requests, and their input tokens, a scheduler took
    in from its frontend, published in each of its load snapshots
    (``total_received_*``). Counted where the frontend's channel hands them
    over, before anything can hold or drop them, so every request the
    frontend counted as sent (``PushedToRanks``) is counted here once.
    """

    __slots__ = ("reqs", "tokens")

    def __init__(self) -> None:
        self.reqs = 0
        self.tokens = 0

    def add(self, num_tokens: int) -> None:
        """Count one request of ``num_tokens`` input tokens."""
        self.reqs += 1
        self.tokens += num_tokens


# A rank's (requests, tokens) in ``PushedToRanks``: two int64s.
_PUSHED_COUNTS = struct.Struct("<qq")


def _counted_rank(dp_rank: Optional[int], num_dp_ranks: int) -> Optional[int]:
    """The rank a request naming ``dp_rank`` counts toward: the only one if it
    names none, or None if it names none of several or a rank past the
    launch-time ones, which has no snapshot slot either."""
    if dp_rank is None and num_dp_ranks == 1:
        return 0
    if dp_rank is None or not 0 <= dp_rank < num_dp_ranks:
        return None
    return dp_rank


class PushedToRanks:
    """The generation requests, and their input tokens, sent toward each DP
    rank's scheduler, from which /v1/loads reports each snapshot's
    ``num_unreceived_*``. Counted by the one process that sends them: the
    TokenizerManager or, with several tokenizer workers, the
    MultiTokenizerRouter relaying for all of them, which keeps the counts in a
    file every worker reads (``shared``). Under elastic EP a rank's scheduler
    can rejoin and count from 0 again, so /v1/loads reports nothing
    unreceived.

    A request counts toward the rank it names, or the only one; the sender
    cannot tell where the data parallel controller sends the rest, so neither
    it nor the scheduler counts those.
    """

    def __init__(self, num_dp_ranks: int, buffer=None) -> None:
        self.num_dp_ranks = num_dp_ranks
        if buffer is None:
            buffer = bytearray(_PUSHED_COUNTS.size * num_dp_ranks)
        # One writer, and each count is one aligned 8-byte store, so a reader
        # in another process never sees half of a count. It reads a rank's
        # requests and tokens one after the other, so a request relayed in
        # between shows in its tokens only, until the next read.
        self._counts = memoryview(buffer).cast("q")

    @classmethod
    def shared(cls, path: str, num_dp_ranks: int, *, create: bool) -> PushedToRanks:
        """Counts kept in the file at ``path``: zeroed and writable for the
        process that sends (``create``), read-only for the others."""
        size = _PUSHED_COUNTS.size * num_dp_ranks
        flags = os.O_CREAT | os.O_RDWR | os.O_TRUNC if create else os.O_RDONLY
        fd = os.open(path, flags, 0o600)
        try:
            if create:
                os.ftruncate(fd, size)
            buffer = mmap.mmap(
                fd, size, access=mmap.ACCESS_WRITE if create else mmap.ACCESS_READ
            )
        finally:
            os.close(fd)
        return cls(num_dp_ranks, buffer)

    def add(self, reqs, sign: int = 1) -> None:
        """Count the tokenized requests ``reqs`` (``sign`` -1: take them back)."""
        for req in reqs:
            dp_rank = _counted_rank(req.routed_dp_rank, self.num_dp_ranks)
            if dp_rank is None:
                continue
            self._counts[2 * dp_rank] += sign
            self._counts[2 * dp_rank + 1] += sign * num_input_tokens(req)

    @contextmanager
    def sending(self, obj) -> Iterator[tuple]:
        """Count the requests ``obj`` carries around its send: before it, so a
        scheduler never takes in one not counted yet, and taken back if the
        send raises or is cancelled. Yields them for
        ``take_back_unless_sent``."""
        reqs = tokenized_requests(obj)
        self.add(reqs)
        try:
            yield reqs
        except BaseException:
            self.add(reqs, -1)
            raise

    def take_back_unless_sent(self, reqs: tuple, future) -> None:
        """Take back ``reqs``, counted by ``sending``, if ``future``, the
        asyncio send ``sock_send`` returned for them, is cancelled or fails:
        a send still pending while the socket is not writable never reaches
        the scheduler then, as when a client disconnect cancels it."""
        if not reqs or not asyncio.isfuture(future):
            return

        def take_back(future) -> None:
            if future.cancelled() or future.exception() is not None:
                self.add(reqs, -1)

        future.add_done_callback(take_back)

    def get(self, dp_rank: int) -> tuple[int, int]:
        """``(requests, tokens)`` sent toward ``dp_rank`` so far."""
        return self._counts[2 * dp_rank], self._counts[2 * dp_rank + 1]

    def fill(
        self,
        snapshot: LoadSnapshot,
        unsent: Optional[list[tuple[int, int]]] = None,
    ) -> LoadSnapshot:
        """``snapshot``, read before this call, with ``num_unreceived_*``: the
        requests and tokens accepted toward its rank beyond what it received,
        those not sent yet included, each at least 0, the tokens scaled by
        the snapshot's windowed miss rate. ``unsent`` is
        ``UnsentToRanks.totals()``, also read before this call: a request is
        counted as sent before it leaves those counts."""
        unsent_reqs, unsent_tokens = (
            (0, 0) if unsent is None else unsent[snapshot.dp_rank]
        )
        pushed_reqs, pushed_tokens = self.get(snapshot.dp_rank)
        accepted_reqs = unsent_reqs + pushed_reqs
        accepted_tokens = unsent_tokens + pushed_tokens
        unreceived_tokens = max(0, accepted_tokens - snapshot.total_received_tokens)
        return msgspec.structs.replace(
            snapshot,
            num_unreceived_reqs=max(0, accepted_reqs - snapshot.total_received_reqs),
            num_unreceived_uncached_tokens=int(
                unreceived_tokens * (1.0 - snapshot.recent_cache_hit_rate)
            ),
        )


class UnsentToRanks:
    """The generation requests a TokenizerManager accepted toward each DP rank
    (``generate_request``) and has not sent to the scheduler yet, and their
    input ids at acceptance: being tokenized, their media fetched and
    preprocessed, or held by a pause. /v1/loads adds them to each snapshot's
    ``num_unreceived_*``. A request counts toward the rank it names, or the
    only one, as in ``PushedToRanks``.

    A token-in request counts its ``input_ids`` from acceptance, media
    placeholders included; a text request counts no tokens until it is
    tokenized. Once sent, ``PushedToRanks`` counts its final ids and it
    leaves these counts, so the total moves by the difference (negative after
    a truncation) and what was sent is exactly what the scheduler receives.

    Each TokenizerManager counts its own requests in a row of its own. With
    several tokenizer workers the rows live in one file every worker reads
    (``shared``), and a worker claims its row with a lock that ends with the
    worker, so the one that replaces it takes the row over, and readers skip
    a row whose worker is gone until then. uvicorn starts a replacement only
    once the old worker is gone, so the file's rows beyond
    ``tokenizer_worker_num`` are for the workers SIGTTIN adds, and for a
    starting worker whose claim fails on a row another worker is briefly
    probing (``_is_live``); such a worker claims a row once one is free, as
    it counts its next request. Between a worker's send and the
    MultiTokenizerRouter's relay to the scheduler, a request is in neither
    count.
    """

    def __init__(self, num_dp_ranks: int, buffer=None, row: Optional[int] = 0):
        self.num_dp_ranks = num_dp_ranks
        if buffer is None:
            buffer = bytearray(_UNSENT_COUNT.size * num_dp_ranks)
        # As in ``PushedToRanks``: one writer per row, each count one aligned
        # 8-byte store.
        self._counts = memoryview(buffer).cast("q")
        self.num_rows = len(self._counts) // (2 * num_dp_ranks)
        # None: no row of its own, so it counts nothing (until ``add`` claims
        # one, for counts kept in a shared file).
        self.row = row
        self._lock_fd: Optional[int] = None

    @staticmethod
    def create_shared(path: str, num_dp_ranks: int, num_rows: int) -> None:
        """Create the zeroed file at ``path`` that ``num_rows`` tokenizer
        workers count in (``shared``)."""
        fd = os.open(path, os.O_CREAT | os.O_RDWR | os.O_TRUNC, 0o600)
        try:
            os.ftruncate(fd, _UNSENT_COUNT.size * num_dp_ranks * num_rows)
        finally:
            os.close(fd)

    @classmethod
    def shared(cls, path: str, num_dp_ranks: int) -> UnsentToRanks:
        """Counts kept in the file ``create_shared`` made at ``path``, in the
        first row no live worker holds (``_claim_row``)."""
        fd = os.open(path, os.O_RDWR)
        try:
            buffer = mmap.mmap(fd, os.fstat(fd).st_size, access=mmap.ACCESS_WRITE)
        except BaseException:
            os.close(fd)
            raise
        counts = cls(num_dp_ranks, buffer, row=None)
        counts._lock_fd = fd
        if not counts._claim_row():
            logger.warning(
                "Every row of %s is held: this tokenizer worker counts no "
                "unsent requests until a claim, retried as it counts them, "
                "succeeds",
                path,
            )
        return counts

    def _claim_row(self) -> bool:
        """Claim the first row no live worker holds, zeroed of what a dead
        worker left in it, as this process's row; whether one was free."""
        row_size = _UNSENT_COUNT.size * self.num_dp_ranks
        for candidate in range(self.num_rows):
            try:
                # A POSIX record lock: it ends with the process, or once the
                # process closes any descriptor of this file, so ``_lock_fd``
                # stays open for the counts' lifetime.
                fcntl.lockf(
                    self._lock_fd,
                    fcntl.LOCK_EX | fcntl.LOCK_NB,
                    row_size,
                    candidate * row_size,
                )
            except OSError:
                continue
            start = 2 * candidate * self.num_dp_ranks
            for i in range(start, start + 2 * self.num_dp_ranks):
                self._counts[i] = 0
            self.row = candidate
            return True
        return False

    def add(
        self, dp_rank: Optional[int], num_tokens: int, sign: int = 1
    ) -> Optional[int]:
        """Count one request of ``num_tokens`` toward ``dp_rank`` (``sign``
        -1: take it back); the rank it counted toward, or None when it counts
        toward none. A worker without a row tries to claim one first: a
        reader probing the last free row (``_is_live``) can fail its claim
        at start."""
        dp_rank = _counted_rank(dp_rank, self.num_dp_ranks)
        if dp_rank is None:
            return None
        if self.row is None and (self._lock_fd is None or not self._claim_row()):
            return None
        i = 2 * (self.row * self.num_dp_ranks + dp_rank)
        self._counts[i] += sign
        self._counts[i + 1] += sign * num_tokens
        return dp_rank

    def totals(self) -> list[tuple[int, int]]:
        """Every rank's ``(requests, tokens)``, summed over the live rows
        (probed once for all ranks)."""
        live_rows = [row for row in range(self.num_rows) if self._is_live(row)]
        totals = []
        for dp_rank in range(self.num_dp_ranks):
            reqs = tokens = 0
            for row in live_rows:
                i = 2 * (row * self.num_dp_ranks + dp_rank)
                reqs += self._counts[i]
                tokens += self._counts[i + 1]
            totals.append((reqs, tokens))
        return totals

    def _is_live(self, row: int) -> bool:
        """Whether ``row`` is this process's or a live worker's: a row no
        worker holds the lock of keeps what a dead worker left in it until a
        new worker claims and zeroes it."""
        if self._lock_fd is None or row == self.row:
            return True
        row_size = _UNSENT_COUNT.size * self.num_dp_ranks
        try:
            fcntl.lockf(
                self._lock_fd, fcntl.LOCK_SH | fcntl.LOCK_NB, row_size, row * row_size
            )
        except OSError:
            return True
        fcntl.lockf(self._lock_fd, fcntl.LOCK_UN, row_size, row * row_size)
        return False


# A rank's unsent (requests, tokens) in a row of ``UnsentToRanks``: two int64s.
_UNSENT_COUNT = struct.Struct("<qq")


def pushed_counts_path(instance_id: str) -> str:
    """The file a MultiTokenizerRouter keeps its ``PushedToRanks`` in."""
    return shm_path_for(f"{instance_id}-pushed")


def unsent_counts_path(instance_id: str) -> str:
    """The file the tokenizer workers keep their ``UnsentToRanks`` in."""
    return shm_path_for(f"{instance_id}-unsent")


def unlink_pushed_counts(instance_id: str) -> None:
    """Remove the MultiTokenizerRouter's and its workers' count files once the
    workers are gone (a killed server leaves them, like the snapshot file, to
    the sweep of ``sglang_loads_*`` files)."""
    for path in (pushed_counts_path(instance_id), unsent_counts_path(instance_id)):
        try:
            os.unlink(path)
        except FileNotFoundError:
            pass


def _enc_hook(obj):
    """Coerce numpy scalars to native Python; msgpack has no numpy types."""
    to_item = getattr(obj, "item", None)
    if to_item is not None:
        return to_item()
    raise NotImplementedError(f"cannot encode {type(obj).__name__} in load snapshot")


snapshot_encoder = msgspec.msgpack.Encoder(enc_hook=_enc_hook)
snapshot_decoder = msgspec.msgpack.Decoder(LoadSnapshot)


# ---------------------------------------------------------------------------
# SHM file layout utilities
# ---------------------------------------------------------------------------

MAGIC = b"SLNS"
VERSION = 2
HEADER_STRUCT = struct.Struct("<4sHHI")
SLOT_LEN_STRUCT = struct.Struct("<I")
SLOT_SIZE = 16 * 1024


@contextmanager
def file_lock(fd: int, lock_type: int):
    fcntl.flock(fd, lock_type)
    try:
        yield
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)


def shm_path_for(ipc_name: str) -> str:
    name = os.path.basename(ipc_name.rstrip("/")) or "default"
    safe_name = "".join(c if c.isalnum() or c in "._-" else "_" for c in name)
    digest = hashlib.blake2s(ipc_name.encode(), digest_size=4).hexdigest()
    return f"/dev/shm/sglang_loads_{safe_name}_{digest}.shm"


def remove_instance_load_snapshot(instance_id: str) -> None:
    """The launcher removes the shared file after all of its workers stop."""
    if not instance_id:
        return
    path = shm_path_for(instance_id)
    try:
        os.unlink(path)
    except FileNotFoundError:
        pass
    except OSError as exc:
        logger.warning("Could not remove load snapshot %s: %s", path, exc)


def file_size(dp_size: int, slot_size: int = SLOT_SIZE) -> int:
    return HEADER_STRUCT.size + dp_size * slot_size


def slot_offset(dp_rank: int, slot_size: int = SLOT_SIZE) -> int:
    return HEADER_STRUCT.size + dp_rank * slot_size


# ---------------------------------------------------------------------------
# Writers
# ---------------------------------------------------------------------------


class ShmLoadSnapshotWriter:
    def __init__(
        self, path: str, dp_size: int, dp_rank: int, publish_interval: int = 1
    ):
        if dp_rank < 0 or dp_rank >= dp_size:
            raise ValueError(f"invalid dp_rank={dp_rank} for dp_size={dp_size}")
        self.publish_interval = max(1, publish_interval)
        self.publish_counter = 0

        self.path = path
        self.dp_size = dp_size
        self.dp_rank = dp_rank
        self.slot_size = SLOT_SIZE
        self.fd = -1
        size = file_size(dp_size, self.slot_size)

        self.fd = os.open(path, os.O_CREAT | os.O_RDWR, 0o600)
        try:
            with file_lock(self.fd, fcntl.LOCK_EX):
                os.ftruncate(self.fd, size)
                self.mmap = mmap.mmap(self.fd, size, access=mmap.ACCESS_WRITE)
                HEADER_STRUCT.pack_into(
                    self.mmap, 0, MAGIC, VERSION, dp_size, self.slot_size
                )
                self._copy_payload(self._encode_payload(LoadSnapshot(dp_rank=dp_rank)))
        except Exception:
            if self.fd >= 0:
                os.close(self.fd)
            raise

    def write(self, snapshot: LoadSnapshot) -> None:
        if snapshot.dp_rank != self.dp_rank:
            raise ValueError(
                f"snapshot dp_rank={snapshot.dp_rank} does not match writer dp_rank={self.dp_rank}"
            )

        # Encode before taking the lock so readers wait only for the copy.
        payload = self._encode_payload(snapshot)
        with file_lock(self.fd, fcntl.LOCK_EX):
            self._copy_payload(payload)

    def _encode_payload(self, snapshot: LoadSnapshot) -> bytes:
        payload = snapshot_encoder.encode(snapshot)
        max_payload_size = self.slot_size - SLOT_LEN_STRUCT.size
        if len(payload) > max_payload_size:
            raise ValueError(
                f"load snapshot payload size {len(payload)} exceeds slot payload "
                f"capacity {max_payload_size}"
            )
        return payload

    def _copy_payload(self, payload: bytes) -> None:
        offset = slot_offset(self.dp_rank, self.slot_size)
        payload_start = offset + SLOT_LEN_STRUCT.size
        payload_end = payload_start + len(payload)
        slot_end = offset + self.slot_size

        SLOT_LEN_STRUCT.pack_into(self.mmap, offset, 0)
        self.mmap[payload_start:payload_end] = payload
        self.mmap[payload_end:slot_end] = b"\0" * (slot_end - payload_end)
        SLOT_LEN_STRUCT.pack_into(self.mmap, offset, len(payload))

    def close(self) -> None:
        self.mmap.close()
        os.close(self.fd)


class ZmqLoadSnapshotWriter:
    """Sends load snapshots via zmq PUSH to a ZmqShmLoadSnapshotReader.

    CONFLATE is set so only the latest message is kept in the send
    buffer when the reader is slower than the writer.
    """

    def __init__(
        self, endpoint: str, dp_size: int, dp_rank: int, publish_interval: int = 1
    ):
        import zmq as _zmq

        if dp_rank < 0 or dp_rank >= dp_size:
            raise ValueError(f"invalid dp_rank={dp_rank} for dp_size={dp_size}")
        self.publish_interval = max(1, publish_interval)
        self.publish_counter = 0
        self.dp_size = dp_size
        self.dp_rank = dp_rank

        self._zmq = _zmq
        self._ctx = _zmq.Context.instance()
        self._socket = self._ctx.socket(_zmq.PUSH)
        if is_zmq_endpoint_ipv6(endpoint):
            self._socket.setsockopt(_zmq.IPV6, 1)
        self._socket.setsockopt(_zmq.LINGER, 0)
        self._socket.setsockopt(_zmq.CONFLATE, 1)
        zmq_connect(self._socket, endpoint)

    def write(self, snapshot: LoadSnapshot) -> None:
        if snapshot.dp_rank != self.dp_rank:
            raise ValueError(
                f"snapshot dp_rank={snapshot.dp_rank} does not match "
                f"writer dp_rank={self.dp_rank}"
            )
        try:
            self._socket.send(snapshot_encoder.encode(snapshot), self._zmq.NOBLOCK)
        except self._zmq.Again:
            pass

    def close(self) -> None:
        self._socket.close()


# ---------------------------------------------------------------------------
# Readers
# ---------------------------------------------------------------------------


class ShmLoadSnapshotReader:
    def __init__(self, path: str, dp_size: int):
        self.path = path
        self.dp_size = dp_size
        self.mmap: Optional[mmap.mmap] = None
        self.fd: Optional[int] = None
        self.slot_size = SLOT_SIZE
        self._header_warning_logged = False
        self._attach()

    def _attach(self) -> bool:
        if self.mmap is not None:
            return True

        try:
            fd = os.open(self.path, os.O_RDONLY)
        except FileNotFoundError:
            return False

        size = os.fstat(fd).st_size
        if size < HEADER_STRUCT.size:
            os.close(fd)
            return False

        try:
            with file_lock(fd, fcntl.LOCK_SH):
                mapped = mmap.mmap(fd, size, access=mmap.ACCESS_READ)
                magic, version, dp_size, slot_size = HEADER_STRUCT.unpack_from(
                    mapped, 0
                )
        except (OSError, ValueError):
            os.close(fd)
            return False

        if (
            magic != MAGIC
            or version != VERSION
            or dp_size != self.dp_size
            or slot_size < SLOT_LEN_STRUCT.size
            or size < file_size(self.dp_size, slot_size)
        ):
            mapped.close()
            os.close(fd)
            if not self._header_warning_logged:
                logger.warning("load shm header mismatch at %s", self.path)
                self._header_warning_logged = True
            return False

        self.mmap = mapped
        self.fd = fd
        self.slot_size = slot_size
        return True

    def read(self, dp_rank: int) -> Optional[LoadSnapshot]:
        if dp_rank < 0 or dp_rank >= self.dp_size:
            return None
        if not self._attach():
            return None

        assert self.fd is not None
        with file_lock(self.fd, fcntl.LOCK_SH):
            return self._read_slot(dp_rank)

    def _read_slot(self, dp_rank: int) -> Optional[LoadSnapshot]:
        assert self.mmap is not None
        offset = slot_offset(dp_rank, self.slot_size)
        (payload_len,) = SLOT_LEN_STRUCT.unpack_from(self.mmap, offset)
        max_payload_size = self.slot_size - SLOT_LEN_STRUCT.size
        if payload_len == 0 or payload_len > max_payload_size:
            return None

        payload_start = offset + SLOT_LEN_STRUCT.size
        payload_end = payload_start + payload_len
        try:
            return snapshot_decoder.decode(self.mmap[payload_start:payload_end])
        except Exception as e:
            logger.debug("load snapshot decode failed for rank %s: %s", dp_rank, e)
            return None

    def read_all(self) -> list[LoadSnapshot]:
        if not self._attach():
            return []

        assert self.fd is not None
        with file_lock(self.fd, fcntl.LOCK_SH):
            loads = []
            for r in range(self.dp_size):
                load = self._read_slot(r)
                if load is not None:
                    loads.append(load)
            return loads

    def close(self) -> None:
        if self.mmap is not None:
            self.mmap.close()
            self.mmap = None
        if self.fd is not None:
            os.close(self.fd)
            self.fd = None


class ZmqShmLoadSnapshotReader:
    """Receives snapshots via zmq PULL from writers, writes to SHM, reads from SHM.

    Transparently wraps a ShmLoadSnapshotReader.  Every read() / read_all()
    first drains the PULL socket into SHM so callers always see fresh data.
    """

    def __init__(self, endpoint: str, shm_path: str, dp_size: int):
        import zmq as _zmq

        self._zmq = _zmq
        self._ctx = _zmq.Context.instance()
        self._socket = self._ctx.socket(_zmq.PULL)
        if is_zmq_endpoint_ipv6(endpoint):
            self._socket.setsockopt(_zmq.IPV6, 1)
        self._socket.setsockopt(_zmq.LINGER, 0)
        self._socket.setsockopt(_zmq.CONFLATE, 1)
        if endpoint.startswith("tcp://"):
            restrict_zmq_peers(self._ctx, self._socket)
        self._socket.bind(endpoint)

        self._endpoint = endpoint
        self._shm_path = shm_path
        self.dp_size = dp_size
        self._shm_reader = ShmLoadSnapshotReader(shm_path, dp_size)
        self._shm_writers: dict[int, ShmLoadSnapshotWriter] = {}

    def _poll(self) -> None:
        """Drain zmq messages and write latest per dp_rank to SHM."""
        latest: dict[int, LoadSnapshot] = {}
        while True:
            try:
                data = self._socket.recv(self._zmq.NOBLOCK)
            except self._zmq.Again:
                break
            try:
                snapshot = snapshot_decoder.decode(data)
                if 0 <= snapshot.dp_rank < self.dp_size:
                    latest[snapshot.dp_rank] = snapshot
            except Exception as e:
                logger.warning("load snapshot zmq decode failed: %s", e)

        for dp_rank, snapshot in latest.items():
            if dp_rank not in self._shm_writers:
                self._shm_writers[dp_rank] = ShmLoadSnapshotWriter(
                    self._shm_path, self.dp_size, dp_rank
                )
            try:
                self._shm_writers[dp_rank].write(snapshot)
            except Exception as e:
                logger.warning(
                    "load snapshot shm write failed for rank %d: %s", dp_rank, e
                )

    def fileno(self) -> int:
        """Edge-triggered fd that becomes readable when zmq messages arrive.

        Lets an owner process register the reader with an event loop and drain
        it via ``poll()`` instead of polling on a timer.
        """
        return self._socket.getsockopt(self._zmq.FD)

    def poll(self) -> None:
        """Drain the zmq PULL socket into SHM.

        Public entry point so an owner process (e.g. MultiTokenizerRouter) can
        keep SHM fresh without touching internals.
        """
        self._poll()

    def read(self, dp_rank: int) -> Optional[LoadSnapshot]:
        self._poll()
        return self._shm_reader.read(dp_rank)

    def read_all(self) -> list[LoadSnapshot]:
        self._poll()
        return self._shm_reader.read_all()

    def close(self) -> None:
        for w in self._shm_writers.values():
            w.close()
        self._shm_writers.clear()
        self._shm_reader.close()
        self._socket.close()
        if self._endpoint.startswith("ipc://"):
            try:
                os.unlink(self._endpoint[len("ipc://") :])
            except OSError:
                pass


# ---------------------------------------------------------------------------
# Factory functions
# ---------------------------------------------------------------------------


def _zmq_addr_for(port_args) -> str:
    """Return the zmq PUSH/PULL address from PortArgs.

    For dp_attention (TCP mode), uses the ``load_collector_ipc_name`` field
    stored in PortArgs.  For single-node IPC (env-var override), derives
    a deterministic IPC path from ``instance_id``.
    """
    ipc_name = getattr(port_args, "load_collector_ipc_name", "")
    if ipc_name:
        return ipc_name
    safe = "".join(
        c if c.isalnum() or c in "._-" else "_" for c in port_args.instance_id
    )
    digest = hashlib.blake2s(port_args.instance_id.encode(), digest_size=4).hexdigest()
    return f"ipc:///tmp/sglang_load_collector_{safe}_{digest}.sock"


def create_load_snapshot_writer(
    port_args,
    dp_size: int,
    dp_rank: int,
    publish_interval: int = 1,
):
    """Return a SHM or ZMQ writer based on server configuration."""
    if should_use_zmq():
        return ZmqLoadSnapshotWriter(
            _zmq_addr_for(port_args), dp_size, dp_rank, publish_interval
        )
    return ShmLoadSnapshotWriter(
        shm_path_for(port_args.instance_id), dp_size, dp_rank, publish_interval
    )


def create_load_snapshot_reader(port_args, caller: str):
    """Create a load snapshot reader.

    Args:
        caller: ``"DataParallelController"``, ``"TokenizerManager"``, or
            ``"MultiTokenizerRouter"`` -- determines who binds the zmq PULL
            socket when zmq mode is active.
    """
    num_dp_ranks = get_parallel().num_dp_ranks
    if zmq_reader_owner(caller):
        return ZmqShmLoadSnapshotReader(
            _zmq_addr_for(port_args), shm_path_for(port_args.instance_id), num_dp_ranks
        )
    return ShmLoadSnapshotReader(shm_path_for(port_args.instance_id), num_dp_ranks)
