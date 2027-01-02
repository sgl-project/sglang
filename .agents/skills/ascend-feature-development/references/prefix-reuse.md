# Isolate an Ascend prefix cache failure

Use this check on a dedicated SGLang text generation instance with ordinary
paged full attention, radix caching enabled and one attention DP rank. Keep
graph mode fixed. Start without speculation, disaggregation or hierarchical
storage to separate local reuse from routing, transfers and external hits.
For an existing failure, retain the original configuration for a final rerun.

## Check reuse without flushing the server

Set `BASE` to the test server origin, e.g. `http://127.0.0.1:30000`.
This sends three single-token generation requests. Use a regular
vocabulary ID for the model (42 in this example). The [request limit](../../../../python/sglang/srt/managers/req.py)
in `_compute_max_prefix_len` reserves at least the last input token.
[Radix matching](../../../../python/sglang/srt/mem_cache/radix_cache.py)
rounds down to whole pages. An input exactly one page long can therefore
miss even on repetition. Use one extra token and leave input logprobs off.

```bash
python3 - "${BASE:?set BASE}" <<'PY'
import json
import sys
import uuid
from urllib.request import Request, urlopen

base = sys.argv[1].rstrip("/")
with urlopen(base + "/server_info", timeout=10) as response:
    info = json.load(response)
page = info["page_size"]
if info["disable_radix_cache"] or not isinstance(page, int) or page <= 0:
    raise SystemExit("Check radix settings and resolved page size")
salt = uuid.uuid4().hex
for label, key in [("cold", salt), ("repeat", salt), ("isolated", uuid.uuid4().hex)]:
    payload = {"input_ids": [42] * (page + 1), "cache_salt": key,
               "sampling_params": {"temperature": 0, "max_new_tokens": 1}}
    request = Request(base + "/generate", json.dumps(payload).encode(),
                      {"Content-Type": "application/json"})
    with urlopen(request, timeout=60) as response:
        result = json.load(response)
    meta = result["meta_info"]
    print(label, meta["prompt_tokens"], meta["cached_tokens"], result["output_ids"])
PY
```

## Interpret the three rows

Expect the same prompt length and one generated token per row. Under the
conditions above and without eviction, expect cached token counts of
`0, page, 0`. Verify each observation before using it as a control.

| Observation | What to check next |
| --- | --- |
| No repeat hit | Verify worker affinity, token IDs, cache namespace and eviction. Inspect the active [radix](../../../../python/sglang/srt/mem_cache/radix_cache.py) or [unified](../../../../python/sglang/srt/mem_cache/unified_radix_cache.py) implementation at `match_prefix`. Compare the match with [batch accounting](../../../../python/sglang/srt/managers/schedule_batch.py) in `prepare_for_extend`. |
| Fresh salt hits | Trace `cache_salt` from the [request](../../../../python/sglang/srt/managers/io_struct.py) through [scheduler admission](../../../../python/sglang/srt/managers/scheduler.py) into the cache key. Distinguish a reporting error from an actual namespace collision. |
| Repeat hits but the token changes | Compare aligned scores and calibrate NPU kernel and HCCL shape effects using [Ascend KL diagnosis](../../ascend-model-develop/references/model-debug.md#prefill-and-decode-kl-on-ascend). Trace logical positions to physical pages, writes, read indices and release at the first differing layer. |

For a page boundary regression, repeat with fresh salts at lengths `page`
and `page + 1`. Assert misses and hits separately. On a configured A3 test
host, [the NPU radix suite](../../../../test/registered/npu/basic_function/HiCache/test_npu_radix_cache.py)
also covers identical and different prompts. It starts and flushes its own
server and expects the [Qwen3-8B test weights](../../../../python/sglang/test/ascend/test_ascend_utils.py).
Run from the repository root with the test port available.

```bash
python3 test/registered/npu/basic_function/HiCache/test_npu_radix_cache.py
```

A repeat hit covers reuse of prompt tokens. Test decode-state reuse, distributed
routing or other cache implementations separately when those paths are involved.
