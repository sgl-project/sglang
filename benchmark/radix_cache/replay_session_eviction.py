"""Compare session-aware eviction rules on a serial CPU RadixCache replay."""

import argparse
import heapq
import math
from array import array
from pathlib import Path

import msgspec

from sglang.srt.mem_cache.base_prefix_cache import InsertParams, MatchPrefixParams
from sglang.srt.mem_cache.radix_cache import RadixCache, RadixKey, TreeNode

POLICIES = ("lru", "coverage", "rate", "coverage+rate")
HORIZON_S = 120


class Turn(msgspec.Struct, frozen=True):
    time_ms: int
    session: str
    pages: list[int]
    rates: list[float]


def _examples():
    def blocks(*ids):
        return [i for i in ids for _ in range(64)]

    yield (
        "rewrite",
        [
            Turn(0, "a", blocks(1), [0.1]),
            Turn(1000, "b", blocks(2, 3), [0.2]),
            Turn(2000, "b", blocks(2, 4), [0.2]),
            Turn(120000, "c", blocks(5, 6), [0.1]),
            Turn(121000, "a", blocks(1, 7), [0.1]),
        ],
    )
    yield (
        "shared prefix",
        [
            Turn(0, "a", blocks(1, 2), [0.12]),
            Turn(1000, "b", blocks(1, 2), [0.12]),
            Turn(2000, "c", blocks(3, 4), [0.2]),
            Turn(3000, "d", blocks(5, 6), [0.1]),
            Turn(4000, "a", blocks(1, 2, 7), [0.1]),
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


def _trace(path: Path):
    decoder = msgspec.json.Decoder(Turn)
    with path.open("rb") as stream:
        for line in stream:
            yield decoder.decode(line)


def _priority(policy, latest, time_ms):
    use_coverage = policy in ("coverage", "coverage+rate")
    use_rate = policy in ("rate", "coverage+rate")
    snapshot = []
    if policy != "lru":
        for done_ms, path, rates in reversed(latest.values()):
            age = (time_ms - done_ms) // 1000
            rate = rates[min(age, len(rates) - 1)] if age < HORIZON_S else 0.0
            snapshot.append((path, rate))

    def key(node: TreeNode):
        tip = node.key.token_ids[len(node.key) - 1]
        covered = False
        score = 0.0
        for path, rate in snapshot:
            if tip in path:
                covered = True
                score += rate
        return (
            use_coverage and covered,
            score if use_rate else 0.0,
            node.last_access_time,
            node.id,
        )

    return key


def _evict(cache, needed, max_tail, priority):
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


def replay(turns, capacity, max_tail):
    if min(capacity, max_tail) <= 0:
        raise ValueError("capacity and tail size must be positive")
    caches = {p: RadixCache.create_simulated() for p in POLICIES}
    recomputed = dict.fromkeys(POLICIES, 0)
    prefixes = {}
    latest = {}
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
        key = RadixKey(token_ids=path)
        history = min(history, len(path) - 1)
        for policy, cache in caches.items():
            match = cache.match_prefix(MatchPrefixParams(key=key))
            hit = match.device_prefix_len
            recomputed[policy] += max(0, history - hit)
            needed = cache.evictable_size() + len(path) - hit - capacity
            if needed > 0:
                cache.inc_lock_ref(match.last_device_node)
                _evict(cache, needed, max_tail, _priority(policy, latest, turn.time_ms))
                cache.dec_lock_ref(match.last_device_node)
            cache.insert(InsertParams(key=key))

        # Replace coverage only after prefill, keeping newest owners first for summation.
        latest.pop(turn.session, None)
        latest[turn.session] = turn.time_ms, set(path), turn.rates
    if not latest:
        raise ValueError("Expected at least one turn")
    return recomputed


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--trace", type=Path, help="One pool's turns in JSONL format")
    parser.add_argument("--capacity-pages", type=int, default=320)
    parser.add_argument("--max-tail-pages", type=int, default=64)
    args = parser.parse_args()
    cases = [(args.trace.name, _trace(args.trace))] if args.trace else _examples()
    print("Recomputed prefix pages (lower is better)")
    print("case", *POLICIES, sep="\t")
    for name, turns in cases:
        result = replay(
            turns, capacity=args.capacity_pages, max_tail=args.max_tail_pages
        )
        print(name, *result.values(), sep="\t")


if __name__ == "__main__":
    main()
