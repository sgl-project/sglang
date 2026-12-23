"""What an allocation takes from each sub-pool, and what a request needs."""

from __future__ import annotations

import enum
import functools
import math
from typing import Callable, Dict, Iterable, Mapping, Optional

import msgspec

from sglang.srt.utils.common import ceil_align


class KVDemand(msgspec.Struct, frozen=True):
    """What an allocation takes: tokens of the token sub-pool, tokens of each
    window sub-pool by its name, state slots, and request rows to bind (a unit
    of every request sub-pool each). Admission and the take must name every
    window (`checked`); an eviction request may name only the sub-pools it is
    short of (`completed`)."""

    full_tokens: int = 0
    window_tokens: Mapping[str, int] = msgspec.field(default_factory=dict)
    state_slots: int = 0
    request_rows: int = 0

    @classmethod
    def same_tokens(cls, allocator, tokens: int, *, state_slots: int = 0) -> KVDemand:
        """Every token sub-pool takes ``tokens``: the new tokens of an extend
        or decode step, which every window keeps."""
        return cls(
            tokens,
            {name: tokens for name in allocator.window_pool_names()},
            state_slots,
        )

    def checked(self, window_pool_names: Iterable[str]) -> KVDemand:
        """This demand, once it names exactly the windows listed."""
        names = set(window_pool_names)
        if set(self.window_tokens) != names:
            raise ValueError(
                f"a demand must name every window pool: it names "
                f"{sorted(self.window_tokens)}, the allocator keeps {sorted(names)}"
            )
        if self.full_tokens < 0 or self.state_slots < 0 or self.request_rows < 0:
            raise ValueError(f"negative demand {self}")
        if any(t < 0 for t in self.window_tokens.values()):
            raise ValueError(f"negative window demand {self}")
        return self

    def completed(self, window_pool_names: Iterable[str]) -> KVDemand:
        """This demand with every listed window named, those it leaves out
        taking nothing; a window it names that is not listed is an error."""
        names = tuple(window_pool_names)
        unknown = set(self.window_tokens) - set(names)
        if unknown:
            raise ValueError(
                f"no window pools {sorted(unknown)}; the allocator keeps "
                f"{sorted(names)}"
            )
        windows = {name: int(self.window_tokens.get(name, 0)) for name in names}
        return msgspec.structs.replace(self, window_tokens=windows).checked(names)

    def is_empty(self) -> bool:
        return not (
            self.full_tokens > 0
            or self.state_slots > 0
            or self.request_rows > 0
            or any(t > 0 for t in self.window_tokens.values())
        )


class PrefillWrite(msgspec.Struct, frozen=True):
    """One selected write. Raw lengths determine locks and window coverage.
    Storage can differ from the page ceiling when a shard reuses padding.
    A capacity check counts remaining decode, a reservation the admitted span.
    """

    extend_input_len: int
    max_new_tokens: int
    storage_tokens: int | None = None
    extra_tokens: int = 0
    state_slots: int = 0
    # Only shared pools price request rows alongside token storage.
    request_rows: int = 0
    chunk_limit: int | None = None
    admitted_chunk_limit: int | None = None
    cached_tokens: int = 0
    credited_window_tokens: Mapping[str, int] | None = None
    unfinished_input_len: int = 0
    deferred_max_new_tokens: int = 0
    is_chunked_continuation: bool = False
    commit_unfinished: bool = False
    decode_check_override: int | None = None
    # The gate counts host rows at the scheduler's page width. A DCP
    # allocation can reserve a wider group after that check.
    checked_input_tokens: int | None = None
    window_host_hit_lengths: Mapping[str, int] | None = None

    @property
    def decode_to_check(self) -> int:
        return (
            self.max_new_tokens
            if self.decode_check_override is None
            else self.decode_check_override
        )


class PrefillCost(msgspec.Struct, frozen=True, kw_only=True):
    """Physical costs of a selected write. The shape check can include a
    host restore that will already be resident when we reserve the write.
    Current and committed demand are alternative horizons, never additive.
    """

    step: KVDemand
    committed: KVDemand
    required: KVDemand


def retained_window_tokens(
    sliding_window_size: int,
    page_size: int,
    *,
    supports_prefix_sharing: bool = True,
    reprefill_tail_tokens: int = 0,
) -> int:
    """Rows behind a request's frontier that `retire_window_rows` keeps: for a
    prefix-sharing cache, max(window, page) rounded up to whole pages, plus
    any replay-tail window kept behind the trimmed match boundary."""
    if not supports_prefix_sharing:
        return sliding_window_size
    retained = ceil_align(max(sliding_window_size, page_size), page_size)
    if reprefill_tail_tokens > 0:
        retained = max(
            retained,
            ceil_align(sliding_window_size, page_size)
            + ceil_align(reprefill_tail_tokens, page_size),
        )
    return retained


def window_retire_to(
    cursor: int,
    frontier: int,
    *,
    window: int,
    page_size: int,
    shares_prefixes: bool,
    reprefill_tail_tokens: int = 0,
    replay_page_size: Optional[int] = None,
    retain_floor: Optional[int] = None,
    group_size: int = 1,
) -> int:
    """Where retirement moves a window cursor at ``cursor`` once the request's
    frontier is ``frontier`` (`retire_window_rows`): a kept length behind the
    frontier (`retained_window_tokens`) and never below the cursor; with
    ``shares_prefixes``, no later than a window behind the replay-trimmed match
    boundary and than ``retain_floor``; floored to a page, then to a group of
    ``group_size`` rows. `WindowRetirement.kept_bound` is the most rows this
    leaves a decode past the cursor."""
    threshold = frontier - retained_window_tokens(
        window, page_size, supports_prefix_sharing=shares_prefixes
    )
    if reprefill_tail_tokens and shares_prefixes:
        # Matching excludes the replay tail before page alignment, so a match
        # can end a page below the window kept above. Keep the window behind
        # that boundary too, or the first repeat falls back to an older
        # checkpoint despite a Full-KV hit.
        replay_page = page_size if replay_page_size is None else replay_page_size
        replay_boundary = (
            (frontier - reprefill_tail_tokens) // replay_page * replay_page
        )
        threshold = min(threshold, replay_boundary - window)
    if retain_floor is not None and shares_prefixes:
        # The caller owns where the floor is (see BasePrefixCache.swa_retain_floor);
        # this only promises not to free past it. Without prefix sharing a retained
        # checkpoint could never be matched, so holding it is pure cost.
        threshold = min(threshold, retain_floor)
    new_cursor = max(cursor, threshold)
    if page_size > 1:
        new_cursor = new_cursor // page_size * page_size
    if group_size > 1:
        # Release complete logical groups so every rank frees the same span.
        new_cursor = new_cursor // group_size * group_size
    return new_cursor


class WindowRetirement(msgspec.Struct, frozen=True):
    """When the scheduler retires a request's window rows, as
    `request_demand` takes it (`window_retirement`)."""

    prefill_retire_lag: int
    decode_retire_lag: int
    eviction_interval: int
    # Whether the cache shares prefixes: its tree then locks a prompt's rows,
    # and retirement keeps the window in whole pages.
    shares_prefixes: bool = True
    # Whether a prefill's previous chunk may still run when its next chunk
    # retires window rows (`launches_before_result`): retirement then waits for
    # the second chunk and, without prefix sharing, lags a chunk behind.
    prefill_waits_for_result: bool = False
    # Whether decode retires on a fixed forward cadence instead of token rows.
    retire_by_forward: bool = False

    def kept_bound(
        self,
        window: int,
        page_size: int,
        *,
        ahead: int,
        checkpoint_interval: int,
        reprefill_tail_tokens: int = 0,
    ) -> int:
        """The most rows `window_retire_to` lets a decode keep past a
        page-aligned cursor, before the decode's own length caps them
        (`_decode_window_rows`).

        Decode retires (`ScheduleBatch.maybe_evict_swa`) once the frontier is
        ``eviction_interval`` rows (or a checkpoint interval) past the cursor
        plus the window, to a page floor a kept length behind the frontier.
        The allocation leads the frontier (the processed length less one) by
        ``ahead + 1`` rows, and a retirement that frees no whole page leaves
        the cursor until the frontier is a page past the kept length."""
        retention = max(self.eviction_interval, checkpoint_interval)
        kept = retained_window_tokens(
            window,
            page_size,
            supports_prefix_sharing=self.shares_prefixes,
            reprefill_tail_tokens=reprefill_tail_tokens,
        )
        lead = ahead + 1
        own = ceil_align(
            max(window + retention, kept + page_size) - 1 + lead, page_size
        )
        if checkpoint_interval:
            # The checkpoint's floor (`swa_retain_floor`) is cut to a page too.
            own += page_size
        return own


def _prefill_window_rows(
    retained: int,
    page_size: int,
    *,
    input_tokens: int,
    last_chunk: int,
    prefill_retire_lag: int,
    checkpoint_interval: int,
    retention: int,
    ahead: int,
) -> int:
    """The most window rows a request keeps while its prompt is placed, before
    its cached prefix and the rows it holds already are taken off: the retained
    window, what retirement keeps beside it, and the first decode's rows."""
    # Past its latest checkpoint a chunk keeps up to an interval less a
    # row, or the whole chunk when it takes a branch early in it: a state
    # branch (`branch_checkpoint`) or a window-only cache's branch window.
    tail = max(checkpoint_interval - 1, last_chunk)
    beside = max(prefill_retire_lag + last_chunk + tail, retention - 1)
    if checkpoint_interval:
        # A publication with no replacement slot moves no tree lock, so
        # what the last published checkpoint locks stays beside the
        # request's retained window and a page while the next chunk is
        # written. The lock takes whole nodes until they span the window
        # (`SWAComponent.acquire_component_lock`): those before the last
        # span less than the window, and each was published as a leaf of
        # at most a retained window (`_maybe_split_leaf_for_swa_lock`), so
        # it keeps at most two retained windows less a page. All of these
        # are rows of the input.
        beside = max(
            beside,
            min(last_chunk + 2 * retained - page_size, input_tokens),
        )
    # The last chunk is still live when the first decode allocates ahead, so
    # they add up.
    return retained + beside + ahead


def decode_window_cap(
    window: int,
    page_size: int,
    *,
    eviction_interval: int,
    checkpoint_interval: int = 0,
    decode_retire_lag: int = 0,
    headroom: int = 0,
    shares_prefixes: bool = False,
    reprefill_tail_tokens: int = 0,
    retire_by_forward: bool = False,
) -> int:
    """Upper bound on live rows a decoding request holds in one finite window
    sub-pool: `WindowRetirement.kept_bound` (plus forward-cadence residue when
    ``retire_by_forward`` is set) and speculative headroom."""
    if (
        window <= 0
        or page_size < 1
        or decode_retire_lag < 0
        or eviction_interval < 1
        or checkpoint_interval < 0
        or headroom < 0
        or reprefill_tail_tokens < 0
    ):
        raise ValueError(
            f"window {window}, page size {page_size}, retirement lag "
            f"{decode_retire_lag}, interval {eviction_interval}, "
            f"checkpoint interval {checkpoint_interval}, headroom {headroom} "
            f"and reprefill tail {reprefill_tail_tokens}"
        )
    own = WindowRetirement(
        prefill_retire_lag=0,
        decode_retire_lag=decode_retire_lag,
        eviction_interval=eviction_interval,
        shares_prefixes=shares_prefixes,
    ).kept_bound(
        window,
        page_size,
        ahead=decode_retire_lag,
        checkpoint_interval=checkpoint_interval,
        reprefill_tail_tokens=reprefill_tail_tokens,
    )
    if retire_by_forward:
        # Forward-cadence retirement leaves up to a page-floor remainder behind
        # the kept tail (or checkpoint floor) after a retirement, then commits
        # up to `eviction_interval` rows before the next retiring forward.
        kept = retained_window_tokens(
            window,
            page_size,
            supports_prefix_sharing=shares_prefixes,
            reprefill_tail_tokens=reprefill_tail_tokens,
        )
        post_retire = kept
        if checkpoint_interval:
            post_retire = max(post_retire, window + checkpoint_interval)
        own = max(
            own,
            ceil_align(
                post_retire + page_size + eviction_interval + decode_retire_lag,
                page_size,
            ),
        )
    return own + headroom


def decode_window_peak_tokens(
    tail: int,
    max_new_tokens: int,
    *,
    window: Optional[int],
    page_size: int,
    eviction_interval: int,
    checkpoint_interval: int = 0,
    decode_retire_lag: int = 0,
    headroom: int = 0,
    shares_prefixes: bool = False,
    reprefill_tail_tokens: int = 0,
    retire_by_forward: bool = False,
) -> int:
    """Peak rows a decode request can hold in one window sub-pool.

    A request enters decode with ``tail`` live window tokens and may generate
    up to ``max_new_tokens`` tokens. Without a finite sliding window, every
    token stays live (``tail + max_new_tokens``). With a finite window, decode
    retirement (`ScheduleBatch.maybe_evict_swa`) caps the live rows past the
    retirement cursor to `decode_window_cap`.
    """
    tail = max(0, tail)
    max_new_tokens = max(0, max_new_tokens)
    if page_size < 1:
        raise ValueError(f"page size {page_size}")
    if window is None or window <= 0:
        return tail + max_new_tokens
    initial = ceil_align(tail, page_size)
    if max_new_tokens == 0:
        return initial
    own_cap = decode_window_cap(
        window,
        page_size,
        eviction_interval=eviction_interval,
        checkpoint_interval=checkpoint_interval,
        decode_retire_lag=decode_retire_lag,
        headroom=headroom,
        shares_prefixes=shares_prefixes,
        reprefill_tail_tokens=reprefill_tail_tokens,
        retire_by_forward=retire_by_forward,
    )
    unbounded = (
        ceil_align(tail + max_new_tokens + decode_retire_lag, page_size) + headroom
    )
    return max(initial, min(unbounded, own_cap))


def _decode_window_rows(
    retirement: WindowRetirement,
    window: int,
    page_size: int,
    *,
    checkpoint_interval: int,
    ahead: int,
    prompt_end: int,
    new_prompt_rows: int,
    max_new_tokens: int,
    held: int = 0,
    reprefill_tail_tokens: int = 0,
) -> int:
    """The most window rows a decode keeps, in whole pages: its own rows past
    the retirement cursor and, with ``shares_prefixes``, the prompt rows this
    request wrote that the tree keeps locked. ``held`` are the rows past the
    cursor the request holds already."""
    own = retirement.kept_bound(
        window,
        page_size,
        ahead=ahead,
        checkpoint_interval=checkpoint_interval,
        reprefill_tail_tokens=reprefill_tail_tokens,
    )
    if not retirement.shares_prefixes:
        return own
    # Rows below the page the prompt ends in belong to the tree; the request
    # owns at most the rest of that page, the rows it holds past its cursor
    # already, and what it allocates past them.
    own = min(
        own,
        ceil_align(
            prompt_end % page_size + held + max_new_tokens - 1 + ahead, page_size
        ),
    )
    # The tree keeps whole pages of the prompt rows this request wrote locked,
    # at most two retained windows less a page (see `request_demand`); a cached
    # prefix was pinned before admission.
    retained = retained_window_tokens(
        window, page_size, reprefill_tail_tokens=reprefill_tail_tokens
    )
    written = max(
        0, prompt_end // page_size * page_size - (prompt_end - new_prompt_rows)
    )
    return own + min(written, 2 * retained - page_size)


def request_demand(
    input_tokens: int,
    max_new_tokens: int,
    *,
    windows: Mapping[str, Optional[int]],
    page_size: int,
    prefill_retire_lag: int,
    eviction_interval: int,
    checkpoint_interval: int = 0,
    decode_retire_lag: int = 0,
    reprefill_tail_tokens: int = 0,
    chunk_size: Optional[int] = None,
    state_slots: int = 0,
    request_rows: int = 0,
    host_hit_lengths: Optional[Mapping[str, int]] = None,
    extra_tokens: int = 0,
    cached_tokens: int = 0,
    held_window_tokens: Optional[Mapping[str, int]] = None,
    credited_window_tokens: Optional[Mapping[str, int]] = None,
    shares_prefixes: bool = True,
) -> KVDemand:
    """What one request still needs to place ``input_tokens`` prompt tokens in
    chunks of at most ``chunk_size`` and then decode ``max_new_tokens``.

    The token sub-pool takes the page-ceiled prompt, the decode, the rows a
    decode step allocates ahead (``decode_retire_lag``, the decode-ahead) and
    one rounding page, plus
    ``extra_tokens``. Each window of ``windows`` (name to retained window) takes
    one bound over every phase: the request's own rows, capped by the retained
    window plus the larger of a prefill chunk with what retirement keeps beside
    it and what decode keeps past the window, less the rows ``cached_tokens``
    already hold and the window's rows ``held_window_tokens`` names (by window);
    plus a rounding page and the pages a host hit restores. Decode is bounded
    on its own as well: the most rows decode retirement keeps, and, with
    ``shares_prefixes``, the prompt rows the tree keeps locked beside them.

    The bound never falls as the chunk grows. Every site that prices a request
    (the ceiling clip, admission, a chunked request's commitment) calls this,
    so a request the clip lets through is one its chunks can finish.

    ``credited_window_tokens`` (by window) limits how many of the
    ``cached_tokens`` count as window rows the request holds already; all of
    them by default."""
    hits = host_hit_lengths or {}
    own_rows = held_window_tokens or {}

    if (
        prefill_retire_lag < 0
        or decode_retire_lag < 0
        or eviction_interval < 1
        or checkpoint_interval < 0
        or reprefill_tail_tokens < 0
    ):
        raise ValueError(
            f"retirement lags {prefill_retire_lag} and {decode_retire_lag}, "
            f"interval {eviction_interval}, checkpoint interval "
            f"{checkpoint_interval} and reprefill tail {reprefill_tail_tokens}"
        )
    decodes = max_new_tokens > 0
    retirement = WindowRetirement(
        prefill_retire_lag, decode_retire_lag, eviction_interval, shares_prefixes
    )
    # Rows a decode keeps past the window, and rows a decode step allocates
    # ahead of its processed length: none without a decode.
    retention = max(eviction_interval, checkpoint_interval) if decodes else 0
    ahead = decode_retire_lag if decodes else 0
    rows = input_tokens + max_new_tokens
    last_chunk = input_tokens if chunk_size is None else min(input_tokens, chunk_size)

    def window_bound(name: str, window: Optional[int]) -> int:
        hit = hits.get(name, 0)
        hit_pages = -(-hit // page_size) * page_size if hit > 0 else 0
        held = rows + ahead
        if window is not None and window > 0:
            # The bound over every phase of the rows `window_retire_to` leaves
            # the request: the prompt phase (`_prefill_window_rows`) and the
            # decode (`_decode_window_rows`, from `WindowRetirement.kept_bound`).
            # Assumes a checkpoint every checkpoint_interval rows that the
            # prefix-sharing cache takes, retiring the window behind it. A
            # checkpoint no free state slot can take is dropped rather than kept
            # as an older floor: a decode boundary that wrote no snapshot (no
            # second lazy slot, or a decode row of a mixed chunked-prefill step)
            # drops it once it has run (`SchedulerBatchResultProcessor`), and a
            # publication with no replacement slot inserts nothing and retires
            # behind the request's frontier (`checkpoint_into_tree`).
            # For nonfinal cuts, see `prefill_alignment` at startup and
            # `PrefillCuts.continuation_length` after pricing a continuation.
            base_retained = retained_window_tokens(window, page_size)
            retained = retained_window_tokens(
                window,
                page_size,
                reprefill_tail_tokens=reprefill_tail_tokens if shares_prefixes else 0,
            )
            credited = (
                cached_tokens
                if credited_window_tokens is None
                else min(cached_tokens, credited_window_tokens.get(name, 0))
            )
            in_prefix = min(base_retained, credited)
            # The cached prefix's rows are held already, as are the rows the
            # request holds itself, uncapped: retirement lets those run past the
            # retained window.
            own = own_rows.get(name, 0)
            prefill = (
                _prefill_window_rows(
                    retained,
                    page_size,
                    input_tokens=input_tokens,
                    last_chunk=last_chunk,
                    prefill_retire_lag=prefill_retire_lag,
                    checkpoint_interval=checkpoint_interval,
                    retention=retention,
                    ahead=ahead,
                )
                - in_prefix
                - own
            )
            decode = (
                _decode_window_rows(
                    retirement,
                    window,
                    page_size,
                    checkpoint_interval=checkpoint_interval,
                    ahead=ahead,
                    prompt_end=cached_tokens + input_tokens,
                    new_prompt_rows=input_tokens,
                    max_new_tokens=max_new_tokens,
                    held=own,
                    reprefill_tail_tokens=reprefill_tail_tokens,
                )
                - own
                if decodes
                else 0
            )
            # The decode bound counts its rounding already.
            held = min(held, max(0, prefill, decode - page_size))
        return held + page_size + hit_pages

    return KVDemand(
        -(-input_tokens // page_size) * page_size
        + max_new_tokens
        + max(0, ahead - 1)
        + page_size
        + extra_tokens,
        {name: window_bound(name, window) for name, window in windows.items()},
        state_slots,
        request_rows,
    )


class DemandPurpose(enum.Enum):
    """Why a request's demand is asked. Each purpose builds the inputs of
    `request_demand` by its row of `DEMAND_RULES`."""

    # A lone request in an empty pool: whether it can ever run. The memory
    # clip of an arriving request and a decode node's capacity check.
    CEILING = "ceiling"
    # A prefill's admission, its final shape check and its commitment.
    ADMIT = "admit"
    # The rows a selected admission realizes before its host load-back.
    LOAD_BACK = "load_back"
    # A decode node's preallocation of a transferred request.
    DECODE_PREALLOC = "decode_prealloc"
    # What a running request may still add as it decodes, which each
    # admission pass commits beside the requests it admits.
    RUNNING = "running"


class StateSlots(enum.Enum):
    # What acquire allocates for a request that holds no state yet.
    FRESH = "fresh"
    # What the request still lacks.
    PENDING = "pending"


class DemandRule(msgspec.Struct, frozen=True, kw_only=True):
    """How one purpose differs from the others; everything else is built alike."""

    # Price the scheduler's decode estimate; a ceiling prices all of
    # ``max_new_tokens``, since the generation it lets through must fit.
    estimates_decode: bool
    state_slots: StateSlots
    # Whether evictable cached entries count as room. A load-back reclaims
    # first and asks what is free then; a ceiling asks an empty pool.
    credits_evictable: bool
    # Whether the request still has a prompt to place, whose chunks window
    # retirement lags (``prefill_retire_lag``); a running request has none.
    prefills: bool = True


DEMAND_RULES: Mapping[DemandPurpose, DemandRule] = {
    DemandPurpose.CEILING: DemandRule(
        estimates_decode=False,
        state_slots=StateSlots.FRESH,
        credits_evictable=False,
    ),
    DemandPurpose.ADMIT: DemandRule(
        estimates_decode=True,
        state_slots=StateSlots.PENDING,
        credits_evictable=True,
    ),
    DemandPurpose.LOAD_BACK: DemandRule(
        estimates_decode=True,
        state_slots=StateSlots.PENDING,
        credits_evictable=False,
    ),
    DemandPurpose.DECODE_PREALLOC: DemandRule(
        estimates_decode=True,
        state_slots=StateSlots.PENDING,
        credits_evictable=True,
    ),
    DemandPurpose.RUNNING: DemandRule(
        estimates_decode=True,
        state_slots=StateSlots.PENDING,
        credits_evictable=True,
        prefills=False,
    ),
}


def decode_estimate_tokens(max_new_tokens: int) -> int:
    """The decode the scheduler expects of a request that may generate
    ``max_new_tokens``: at most SGLANG_CLIP_MAX_NEW_TOKENS_ESTIMATION."""
    from sglang.srt.environ import envs

    return min(max_new_tokens, envs.SGLANG_CLIP_MAX_NEW_TOKENS_ESTIMATION.get())


class _RunningWindow(msgspec.Struct, frozen=True):
    """One window's request-independent terms of `RunningWindowPricing`."""

    name: str
    # The retained window; None or 0 when the sub-pool retires no row.
    window: Optional[int]
    # The prefill term before the request's held rows, with no decode left
    # and with one.
    prefill_idle: int = 0
    prefill_decoding: int = 0
    # The rows decode retirement keeps past a page-aligned cursor.
    decode_kept: int = 0


class RunningWindowPricing(msgspec.Struct, frozen=True):
    """`request_demand`'s window bound for a running request
    (`DemandPurpose.RUNNING`), with the terms that depend only on the pool
    computed once, as every admission pass prices every running request. Must
    equal `request_demand`'s window tokens for the same inputs."""

    page_size: int
    decode_retire_lag: int
    shares_prefixes: bool
    windows: tuple[_RunningWindow, ...]

    def add_window_tokens(
        self,
        offsets: Dict[str, float],
        max_new_tokens: float,
        held_window_tokens: Mapping[str, int],
    ) -> None:
        """Add to ``offsets`` (by window) what a running request holding
        ``held_window_tokens`` may still add decoding ``max_new_tokens``, the
        decode estimate (`decode_estimate_tokens`) applied already."""
        page = self.page_size
        decodes = max_new_tokens > 0
        ahead = self.decode_retire_lag if decodes else 0
        # With prefix sharing, the rows it holds and the decode's own length
        # cap what it keeps.
        capped = decodes and self.shares_prefixes
        for w in self.windows:
            held = max_new_tokens + ahead
            if w.window is not None and w.window > 0:
                own = held_window_tokens.get(w.name, 0)
                if decodes:
                    kept = w.decode_kept
                    if capped:
                        kept = min(
                            kept, ceil_align(own + max_new_tokens - 1 + ahead, page)
                        )
                    held = min(
                        held, max(0, w.prefill_decoding - own, kept - own - page)
                    )
                else:
                    held = min(held, max(0, w.prefill_idle - own))
            offsets[w.name] += held + page


@functools.lru_cache(maxsize=64)
def running_window_pricing(
    windows: tuple[tuple[str, Optional[int]], ...],
    *,
    page_size: int,
    eviction_interval: int,
    checkpoint_interval: int,
    decode_retire_lag: int,
    reprefill_tail_tokens: int = 0,
    shares_prefixes: bool,
) -> RunningWindowPricing:
    """`RunningWindowPricing` for ``windows`` ((name, retained window) pairs)
    under these retirement parameters, as `request_demand` prices a request
    with no prompt left (no prefill lag, nothing cached)."""
    if (
        decode_retire_lag < 0
        or eviction_interval < 1
        or checkpoint_interval < 0
        or reprefill_tail_tokens < 0
    ):
        raise ValueError(
            f"retirement lag {decode_retire_lag}, interval {eviction_interval}, "
            f"checkpoint interval {checkpoint_interval} and reprefill tail "
            f"{reprefill_tail_tokens}"
        )
    retention = max(eviction_interval, checkpoint_interval)
    retirement = WindowRetirement(
        0, decode_retire_lag, eviction_interval, shares_prefixes
    )
    # No prompt is left: the last chunk is empty and nothing is cached.
    prefill = functools.partial(
        _prefill_window_rows,
        page_size=page_size,
        input_tokens=0,
        last_chunk=0,
        prefill_retire_lag=0,
        checkpoint_interval=checkpoint_interval,
    )
    priced = []
    for name, window in windows:
        if window is None or window <= 0:
            priced.append(_RunningWindow(name=name, window=window))
            continue
        retained = retained_window_tokens(
            window,
            page_size,
            reprefill_tail_tokens=(reprefill_tail_tokens if shares_prefixes else 0),
        )
        priced.append(
            _RunningWindow(
                name=name,
                window=window,
                prefill_idle=prefill(retained, retention=0, ahead=0),
                prefill_decoding=prefill(
                    retained, retention=retention, ahead=decode_retire_lag
                ),
                decode_kept=retirement.kept_bound(
                    window,
                    page_size,
                    ahead=decode_retire_lag,
                    checkpoint_interval=checkpoint_interval,
                    reprefill_tail_tokens=reprefill_tail_tokens,
                ),
            )
        )
    return RunningWindowPricing(
        page_size=page_size,
        decode_retire_lag=decode_retire_lag,
        shares_prefixes=shares_prefixes,
        windows=tuple(priced),
    )


def window_retire_interval() -> int:
    """How often decode retires a request's window rows: once this many rows
    fell out of a window past its cursor, or, where windows retire by forward
    (`windows_retire_by_forward`), every this many forwards."""
    from sglang.srt.environ import envs

    return max(1, envs.SGLANG_SWA_EVICTION_INTERVAL.get())


def windows_retire_by_forward() -> bool:
    """Whether decode retires window rows every SGLANG_SWA_EVICTION_INTERVAL
    forwards rather than rows, as Aiter MegaMoE on ROCm does
    (`window_retirement._window_eviction_trigger`)."""
    from sglang.srt.utils import is_hip

    if not is_hip():
        return False
    from sglang.srt.layers.moe.utils import get_moe_a2a_backend

    return get_moe_a2a_backend().is_megamoe()


def window_retirement(*, shares_prefixes: bool) -> WindowRetirement:
    """When the scheduler retires a request's window rows
    (`ScheduleBatch.maybe_evict_swa`). Without prefix sharing, a loop that
    launches before the previous result retires a prefill's rows a chunk behind
    its frontier; decode retires once SGLANG_SWA_EVICTION_INTERVAL rows fell
    out of the window, behind the processed length, while each step allocates
    ahead of it by the decode-ahead (`get_decode_ahead`)."""
    from sglang.srt.mem_cache.allocation_sizing import get_decode_ahead
    from sglang.srt.runtime_context import get_schedule, get_spec

    schedule = get_schedule()
    chunk = schedule.chunked_prefill_size or 0
    waits = schedule.launches_before_result
    prefill_lag = chunk if waits and not shares_prefixes and chunk > 0 else 0
    decode_lag = get_decode_ahead()
    interval = window_retire_interval()
    retire_by_forward = windows_retire_by_forward()
    if retire_by_forward:
        # Between two retirements every forward but the retiring one commits
        # its rows past the window, up to all of its draft tokens each.
        from sglang.srt.runtime_context import max_speculative_num_draft_tokens

        per_forward = (
            max_speculative_num_draft_tokens() or 1
            if get_spec().speculative_algorithm
            else 1
        )
        interval *= per_forward
    return WindowRetirement(
        prefill_lag,
        decode_lag,
        interval,
        shares_prefixes,
        prefill_waits_for_result=waits,
        retire_by_forward=retire_by_forward,
    )


class DemandInputs(msgspec.Struct, frozen=True, kw_only=True):
    """The inputs of `request_demand` for one purpose (`demand_inputs`)."""

    purpose: DemandPurpose
    input_tokens: int
    max_new_tokens: int
    windows: Mapping[str, Optional[int]]
    page_size: int
    prefill_retire_lag: int
    eviction_interval: int
    checkpoint_interval: int
    decode_retire_lag: int
    chunk_size: Optional[int]
    state_slots: int
    request_rows: int
    host_hit_lengths: Mapping[str, int]
    extra_tokens: int
    cached_tokens: int
    held_window_tokens: Mapping[str, int]
    shares_prefixes: bool
    reprefill_tail_tokens: int = 0
    credited_window_tokens: Optional[Mapping[str, int]] = None

    @property
    def rule(self) -> DemandRule:
        return DEMAND_RULES[self.purpose]

    def demand(self) -> KVDemand:
        return request_demand(
            self.input_tokens,
            self.max_new_tokens,
            windows=self.windows,
            page_size=self.page_size,
            prefill_retire_lag=self.prefill_retire_lag,
            eviction_interval=self.eviction_interval,
            checkpoint_interval=self.checkpoint_interval,
            decode_retire_lag=self.decode_retire_lag,
            reprefill_tail_tokens=self.reprefill_tail_tokens,
            chunk_size=self.chunk_size,
            state_slots=self.state_slots,
            request_rows=self.request_rows,
            host_hit_lengths=self.host_hit_lengths,
            extra_tokens=self.extra_tokens,
            cached_tokens=self.cached_tokens,
            held_window_tokens=self.held_window_tokens,
            credited_window_tokens=self.credited_window_tokens,
            shares_prefixes=self.shares_prefixes,
        )


def demand_inputs(
    purpose: DemandPurpose,
    input_tokens: int,
    max_new_tokens: int,
    *,
    windows: Mapping[str, Optional[int]],
    page_size: int,
    chunk_limit: Optional[int],
    prefill_retire_lag: int,
    eviction_interval: int,
    checkpoint_interval: int = 0,
    decode_retire_lag: int = 0,
    reprefill_tail_tokens: int = 0,
    state_slots: int = 0,
    request_rows: int = 0,
    cached_tokens: int = 0,
    host_hit_lengths: Optional[Mapping[str, int]] = None,
    extra_tokens: int = 0,
    held_window_tokens: Optional[Mapping[str, int]] = None,
    credited_window_tokens: Optional[Mapping[str, int]] = None,
    shares_prefixes: bool = True,
) -> DemandInputs:
    """The `request_demand` inputs every pricing site builds alike; the
    purpose's `DEMAND_RULES` row sets what differs. ``chunk_limit`` is the
    chunk the caller admitted, so a request's admission, shape check and
    commitment price the same chunk."""
    rule = DEMAND_RULES[purpose]
    if purpose is DemandPurpose.CEILING and (
        cached_tokens or host_hit_lengths or held_window_tokens
    ):
        raise ValueError("a ceiling prices a request with nothing cached")
    if not rule.prefills:
        if input_tokens:
            raise ValueError(f"a {purpose.value} request has no prompt left to place")
        prefill_retire_lag = 0
    if rule.estimates_decode:
        max_new_tokens = decode_estimate_tokens(max_new_tokens)
    return DemandInputs(
        purpose=purpose,
        input_tokens=input_tokens,
        max_new_tokens=max_new_tokens,
        windows=dict(windows),
        page_size=page_size,
        prefill_retire_lag=prefill_retire_lag,
        eviction_interval=eviction_interval,
        checkpoint_interval=checkpoint_interval,
        decode_retire_lag=decode_retire_lag,
        reprefill_tail_tokens=reprefill_tail_tokens,
        chunk_size=chunk_limit,
        state_slots=state_slots,
        request_rows=request_rows,
        host_hit_lengths=dict(host_hit_lengths or {}),
        extra_tokens=extra_tokens,
        cached_tokens=cached_tokens,
        held_window_tokens=dict(held_window_tokens or {}),
        credited_window_tokens=(
            None if credited_window_tokens is None else dict(credited_window_tokens)
        ),
        shares_prefixes=shares_prefixes,
    )


def largest_fitting_chunk(
    fits: Callable[[int], bool], chunk_limit: int, granule: int
) -> int:
    """The largest multiple of ``granule`` up to ``chunk_limit`` that ``fits``,
    or 0; a binary search, since demand never falls as the chunk grows."""
    low, high = 0, max(0, chunk_limit) // granule
    while low < high:
        mid = (low + high + 1) // 2
        if fits(mid * granule):
            low = mid
        else:
            high = mid - 1
    return low * granule


def chunk_granule(page_size: int, align: Optional[int] = None) -> int:
    """The step a truncated chunk is cut on: a page, or lcm(page, ``align``)
    where the scheduler sets a truncation alignment."""
    return page_size if not align else math.lcm(page_size, align)


def smallest_admissible_chunk(
    chunk_size: Optional[int], page_size: int, align: Optional[int] = None
) -> Optional[int]:
    """The smallest chunk admission may cut a prompt to: the `chunk_granule`
    step, or 0 when ``chunk_size`` is below it; None without chunking. A
    request fits at some searched chunk exactly when it fits at this one."""
    if chunk_size is None:
        return None
    granule = chunk_granule(page_size, align)
    return granule if chunk_size >= granule else 0
