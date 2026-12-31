# Session eviction replay

When an agent replaces a tool result with a summary, the discarded suffix
may be more recent than another session's live prefix. If both have a reuse
score of zero, which one should the cache evict?

Run from the repository root with the SGLang Python dependencies installed.
The benchmark uses `RadixCache.create_simulated()` on CPU. It needs no model,
server or GPU.

```bash
PYTHONPATH=python python benchmark/radix_cache/replay_session_eviction.py
```

The TSV reports **recomputed prefix pages** (lower is better). For each turn,
subtract the resident match from the longest prefix shared with any earlier
input in the pool. Both lengths exclude the final prompt page, which must
be processed for a page-aligned forward pass. Sum the difference across
turns. New input material contributes zero.

## Expected results

The default capacity is 320 pages per tree with a 64-page tail limit.
Run with `--capacity-pages 512` to check that all six cases give all zeros.

| Case | whole-lru | lru | coverage | count | sum | coverage+max | coverage+sum |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| rewrite-119999ms | 64 | 64 | 0 | 0 | 0 | 0 | 0 |
| rewrite-120000ms | 64 | 64 | 0 | 0 | 64 | 0 | 0 |
| shared returns | 128 | 65 | 65 | 0 | 0 | 65 | 0 |
| single returns | 0 | 0 | 0 | 64 | 64 | 0 | 64 |
| high-rate returns | 128 | 64 | 64 | 64 | 0 | 0 | 0 |
| low-rate returns | 0 | 0 | 0 | 0 | 64 | 64 | 64 |

- **Expiry.** Move cache pressure forward by 1 ms to age 120 s. Session A's
  rate becomes zero and ties with B's abandoned suffix under `sum`. Recency
  then evicts A first. Coverage still distinguishes the two.
- **Sharing.** Two sessions value a shared path at 0.12 each. Their sum
  exceeds a single session's 0.20 but their maximum does not. Changing only
  who comes back reverses the winner. The repeated 128-page prompt matches
  127 pages, leaving a one-page tip. Removing it and then a 64-page tail
  accounts for the 65-page loss.
- **Prediction error.** With equal coverage and counts, keeping the higher
  rate saves 64 pages if that session returns and costs 64 if the other does.

## Replay one prefill pool

```bash
cat > turns.jsonl <<'EOF'
{"time_ms":0,"session":"a","pages":[1],"rates":[0.1]}
{"time_ms":1000,"session":"b","pages":[2,3],"rates":[0.2]}
{"time_ms":2000,"session":"b","pages":[2,4],"rates":[0.2]}
{"time_ms":120000,"session":"c","pages":[5,6],"rates":[0.1]}
{"time_ms":121000,"session":"a","pages":[1,7],"rates":[0.1]}
EOF
PYTHONPATH=python python benchmark/radix_cache/replay_session_eviction.py \
    --trace turns.jsonl --capacity-pages 5 --max-tail-pages 1
```

This prints `1 1 0 0 1 0 0` in the column order above. With seven pages all
policies give zero.

- Each line is one completed input. Use nonnegative, nondecreasing integer
  timestamps in milliseconds and a stable, nonempty session string. File
  order breaks timestamp ties.
- `pages` lists stable integer labels for the entire page-aligned prompt,
  which must fit in the cache. Each simulated token identifies the full
  prefix ending at that page, so equal labels after different paths diverge.
- `rates` holds 1 to 120 finite, nonnegative reuse estimates available at
  completion, one per whole second starting at age zero. The last value
  holds until age 120 s, when the rate becomes zero.

## Eviction rules and scope

Each policy has its own tree. A session covers every prefix of its latest
completed input until its next completion replaces that path. This coverage
survives eviction and applies if another session reinserts the path.
Rank eligible leaf tips by the following keys, smallest first. Break ties by
least recent access and then node ID.

- `whole-lru` removes whole leaves. `lru` uses the same order with bounded tails.
- `coverage` evicts uncovered tips first. `count` evicts the tips covered by
  the fewest sessions first, including sessions with zero rates in the count.
- `sum` ranks by the sum of covering sessions' rates alone.
- `coverage+max` and `coverage+sum` compare coverage first, then the maximum
  or sum of rates. A covered zero outranks an uncovered tip in both.

The matched prefix stays locked while making room. Except for `whole-lru`,
each step removes up to the tail limit from one leaf even if fewer pages
are needed, then ranks any newly exposed parent again.

This serial replay assumes completion at arrival and retains all distinct
prefixes for history. It models eviction order only. It omits concurrent
requests, decode, session release, hard protection and storage transfers.
The whole-leaf and count controls use the same simulated tree as the other
rules. They do not exercise the serving allocator or session cache lifecycle.
