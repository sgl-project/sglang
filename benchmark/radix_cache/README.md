# Session eviction replay

A tool call can replace a long suffix with a summary. The abandoned suffix is
still recent. Does keeping each session's latest completed input help, even
after its predicted return rate drops to zero?

Run from a checkout with the SGLang Python dependencies installed. The replay
uses `RadixCache.create_simulated()` on CPU and needs no model or server.

```bash
PYTHONPATH=python python benchmark/radix_cache/replay_session_eviction.py
```

Expected recomputed prefix pages with the default 320-page capacity and
64-page tail limit (lower is better):

| Case | LRU | Coverage | Rate | Coverage + rate |
| --- | ---: | ---: | ---: | ---: |
| Rewrite | 64 | 0 | 64 | 0 |
| Shared prefix | 64 | 64 | 0 | 0 |
| High-rate session returns | 64 | 64 | 0 | 0 |
| Low-rate session returns | 0 | 0 | 64 | 64 |

In the rewrite case, session A's rate expires at 120 seconds. Its prefix
ties with B's abandoned suffix under rate alone, so LRU evicts A first.
Coverage breaks that tie. In the shared case two rates of 0.12 together
outweigh 0.20. The last two cases vary only which session comes back.

## Replay one prefill pool

Supply a JSONL file in nondecreasing time order. Each row is a complete
page-aligned prompt. Use stable integer page labels. The same page after
different prefixes gets a different identity in the replay.

```jsonl
{"time_ms":0,"session":"a","pages":[1,2],"rates":[0.3,0.2]}
{"time_ms":1000,"session":"b","pages":[3,4],"rates":[0.1]}
{"time_ms":2000,"session":"a","pages":[1,5],"rates":[0.2]}
```

```bash
PYTHONPATH=python python benchmark/radix_cache/replay_session_eviction.py \
    --trace turns.jsonl --capacity-pages 16384 --max-tail-pages 64
```

- Each rate is a nonnegative reuse estimate for the corresponding whole
  second since completion, starting at age zero. Supply 1 to 120 estimates
  using information available at that turn. The last estimate holds until
  age 120, when the rate becomes zero. A new completion replaces the path.
- Coverage ranks uncovered leaf tips first. Rate evicts the lowest sum over
  sessions covering the tip. The combined rule compares coverage first,
  then rate. All ties use LRU and then node ID.
- Each policy has its own tree. One simulated token represents one page.
  The matched prefix is locked while making room. Each step removes up to
  the tail limit from one leaf, even if the deficit is smaller, then ranks
  the exposed parent again. This limit also applies to the LRU baseline.
- Recomputed pages are the positive gap between the longest prefix seen in
  earlier inputs and the resident match. The former excludes the final
  prompt page to reserve a forward pass. New prompt material costs zero
  against this metric.

Use a separate run per pool. The replay retains an index of all distinct page
prefixes for the history metric. It assumes each input completes at its
timestamp and omits batching, concurrent requests, decode and offloading.
It measures policy decisions only. Serving latency and native whole-leaf
eviction require separate experiments.
