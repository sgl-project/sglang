"""Compare session-aware eviction rules on a serial CPU RadixCache replay."""

import argparse
import heapq
import math
from array import array
from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path

import msgspec

from sglang.srt.mem_cache.base_prefix_cache import InsertParams, MatchPrefixParams
from sglang.srt.mem_cache.radix_cache import RadixCache, RadixKey, TreeNode

POLICIES = (
    "whole-lru",
    "lru",
    "coverage",
    "count",
    "sum",
    "coverage+max",
    "coverage+sum",
)
HORIZON_S = 120
Owners = dict[int, dict[str, tuple[int, list[float]]]]


class Turn(msgspec.Struct, frozen=True, forbid_unknown_fields=True):
    time_ms: int
    session: str
    pages: list[int]
    rates: list[float]


def _examples() -> Iterator[tuple[str, list[Turn]]]:
    def blocks(*ids):
        return [i for i in ids for _ in range(64)]

    for time_ms in (119_999, 120_000):
        yield (
            f"rewrite-{time_ms}ms",
            [
                Turn(0, "a", blocks(1), [0.1]),
                Turn(1000, "b", blocks(2, 3), [0.2]),
                Turn(2000, "b", blocks(2, 4), [0.2]),
                Turn(time_ms, "c", blocks(5, 6), [0.1]),
                Turn(121000, "a", blocks(1, 7), [0.1]),
            ],
        )
    for target, pages in (("a", blocks(1, 2, 7)), ("c", blocks(3, 4, 7))):
        yield (
            "shared returns" if target == "a" else "single returns",
            [
                Turn(0, "a", blocks(1, 2), [0.12]),
                Turn(1000, "b", blocks(1, 2), [0.12]),
                Turn(2000, "c", blocks(3, 4), [0.2]),
                Turn(3000, "d", blocks(5, 6), [0.1]),
                Turn(4000, target, pages, [0.1]),
            ],
        )
    for target, pages in (("a", blocks(1, 2, 7)), ("b", blocks(3, 4, 7))):
        yield (
            "high-rate returns" if target == "a" else "low-rate returns",
            [
                Turn(0, "a", blocks(1, 2), [0.3]),
                Turn(1000, "b", blocks(3, 4), [0.1]),
                Turn(2000, "c", blocks(5, 6), [0.2]),
                Turn(3000, target, pages, [0.1]),
            ],
        )


def _trace(path: Path) -> Iterator[Turn]:
    decoder = msgspec.json.Decoder(Turn)
    with path.open("rb") as stream:
        for i, line in enumerate(stream, 1):
            try:
                yield decoder.decode(line)
            except msgspec.DecodeError as exc:
                raise ValueError(f"{path}:{i}: {exc}") from exc


def _priority(policy: str, owners: Owners, time_ms: int) -> Callable[[TreeNode], tuple]:
    def key(node: TreeNode):
        recency = node.last_access_time, node.id
        if policy in ("whole-lru", "lru"):
            return recency

        tip = node.key.token_ids[len(node.key) - 1]
        sessions = owners.get(tip, {})
        if policy == "count":
            return (len(sessions), *recency)
        if policy == "coverage":
            return (bool(sessions), *recency)

        # Expiry zeroes a rate without removing the session's coverage.
        score = 0.0
        for done_ms, rates in reversed(sessions.values()):
            age = (time_ms - done_ms) // 1000
            if age < HORIZON_S:
                rate = rates[min(age, len(rates) - 1)]
                score = max(score, rate) if policy == "coverage+max" else score + rate
        if policy == "sum":
            return (score, *recency)
        return (bool(sessions), score, *recency)

    return key


def _evict(
    cache: RadixCache, needed: int, max_tail: int, priority: Callable[[TreeNode], tuple]
) -> None:
    heap = [(priority(n), n) for n in cache.evictable_leaves]
    heapq.heapify(heap)
    while needed > 0:
        _, leaf = heapq.heappop(heap)
        keep = len(leaf.key) - max_tail
        if keep > 0:
            parent = cache._split_node(leaf.key, leaf, keep)
            parent.last_access_time = leaf.last_access_time
        needed -= len(leaf.key)
        # The simulated cache has no physical KV allocator.
        cache._delete_leaf(leaf)
        if leaf.parent in cache.evictable_leaves:
            heapq.heappush(heap, (priority(leaf.parent), leaf.parent))


def replay(turns: Iterable[Turn], capacity: int, max_tail: int) -> dict[str, int]:
    if min(capacity, max_tail) <= 0:
        raise ValueError("capacity and tail size must be positive")
    caches = {p: RadixCache.create_simulated() for p in POLICIES}
    recomputed = dict.fromkeys(POLICIES, 0)
    prefixes = {}
    latest = {}
    owners: Owners = defaultdict(dict)
    previous_ms = 0
    for i, turn in enumerate(turns, 1):
        if turn.time_ms < previous_ms or not turn.session:
            raise ValueError(f"Turn {i} needs a session and nondecreasing time_ms")
        if not 0 < len(turn.pages) <= capacity:
            raise ValueError(f"Turn {i} must contain 1 to {capacity} pages")
        if not 1 <= len(turn.rates) <= HORIZON_S or any(
            not math.isfinite(r) or r < 0 for r in turn.rates
        ):
            raise ValueError(
                f"Turn {i} needs 1 to {HORIZON_S} finite nonnegative rates"
            )
        previous_ms = turn.time_ms

        # One simulated token identifies a whole prefix ending at this page.
        path = array("q")
        prefix = history = 0
        prior_count = len(prefixes)
        for page in turn.pages:
            prefix = prefixes.setdefault((prefix, page), len(prefixes) + 1)
            path.append(prefix)
            history += prefix <= prior_count
        # A page-aligned prompt still needs its last page for the forward pass.
        match_key = RadixKey(token_ids=path, limit=len(path) - 1)
        full_key = RadixKey(token_ids=path)
        history = min(history, len(match_key))
        for policy, cache in caches.items():
            match = cache.match_prefix(MatchPrefixParams(key=match_key))
            hit = match.device_prefix_len
            recomputed[policy] += history - hit
            needed = cache.evictable_size() + len(path) - hit - capacity
            if needed > 0:
                cache.inc_lock_ref(match.last_device_node)
                _evict(
                    cache=cache,
                    needed=needed,
                    max_tail=capacity if policy == "whole-lru" else max_tail,
                    priority=_priority(policy, owners, turn.time_ms),
                )
                cache.dec_lock_ref(match.last_device_node)
            cache.insert(InsertParams(key=full_key))

        # A rewrite replaces coverage only after this turn completes on all trees.
        for page in latest.get(turn.session, ()):
            del owners[page][turn.session]
            if not owners[page]:
                del owners[page]
        latest[turn.session] = path
        record = turn.time_ms, turn.rates
        for page in path:
            owners[page][turn.session] = record
    if not latest:
        raise ValueError("Expected at least one turn")
    return recomputed


def main():
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--trace", type=Path, help="One pool's turns in JSONL format")
    parser.add_argument(
        "--capacity-pages", type=int, default=320, help="Pages per tree"
    )
    parser.add_argument(
        "--max-tail-pages",
        type=int,
        default=64,
        help="Maximum pages per eviction step except for whole-lru",
    )
    args = parser.parse_args()
    cases = [(args.trace.name, _trace(args.trace))] if args.trace else _examples()
    print("case", *(f"{p}_recomputed_pages" for p in POLICIES), sep="\t")
    for name, turns in cases:
        try:
            result = replay(
                turns, capacity=args.capacity_pages, max_tail=args.max_tail_pages
            )
        except (ValueError, OSError) as exc:
            parser.error(str(exc))
        print(name, *result.values(), sep="\t")


if __name__ == "__main__":
    main()
