# Radix-aware decode retraction

## Decision

Keep the current victim order pending a pressure replay. A large prompt can
return almost no allocatable pages when its prefix is shared. A victim that
returns more private KV can also cost more to resume, and an apparently large
release can leave the constraining pool full. The code establishes those cases.
The frequency and end-to-end cost on real decode pressure are unmeasured.

Source baseline is upstream `main` at `81faa210fdf3387cacfd5439229a0610f37a7ab7`,
verified against GitHub. The proposed first experiment covers colocated,
single-rank decode with a fixed full-attention KV pool and device-only radix
caching. It keeps the current priority semantics and the allocator's live
capacity check.

## Current behavior and PR overlap

- `decode_retraction_order` favors keeping requests with more output tokens,
  then shorter prompts. With the priority policy, priority sorts first. The
  loop prefers ordinary victims over beam groups, checks remaining decode
  demand after each victim, and can abort the last request if it still cannot
  fit. [Victim order, loop, and next-step check](https://github.com/sgl-project/sglang/blob/81faa210fdf3387cacfd5439229a0610f37a7ab7/python/sglang/srt/managers/schedule_batch.py#L328)
- `RequestRetirer.retract` determines whether the request can resume, backs up
  PD decode KV where applicable, releases without a checkpoint, tries eviction
  for the remaining requests, then resets the victim for readmission. Ordinary
  prefill already checkpoints a live request before it joins decode, so even a
  cold prompt can be tree-owned by the time we choose a victim. Prompt length
  measures neither the private pages nor the last lock on the prefix.
  [Retraction lifecycle](https://github.com/sgl-project/sglang/blob/81faa210fdf3387cacfd5439229a0610f37a7ab7/python/sglang/srt/managers/scheduler_components/request_retirer.py#L120),
  [prefill checkpoint](https://github.com/sgl-project/sglang/blob/81faa210fdf3387cacfd5439229a0610f37a7ab7/python/sglang/srt/managers/scheduler_components/batch_result_processor.py#L582)
- Open PR #29471 guards a missing radix anchor and proposes matching and locking
  a PD decode prefix on resume, then restoring only the suffix when supported.
  Its `schedule_batch.py` hunk changes the old restore API. The current main
  PD path uses `move_resumed` and `restore_kv_cache`. A future victim policy
  can use the current release contract. Re-measure PD resume cost if a partial
  restore lands. [PR #29471](https://github.com/sgl-project/sglang/pull/29471),
  [current PD resume](https://github.com/sgl-project/sglang/blob/81faa210fdf3387cacfd5439229a0610f37a7ab7/python/sglang/srt/disaggregation/decode.py#L1410)
- Open PR #57452 estimates committed private pages for priority-driven prefill
  admission. Open PR #48076 proposes a per-edge FULL lock snapshot and virtual
  unlock accounting for UniBoost's checkpointing release. These are the closest
  accounting overlaps. Coordinate a reusable fixed-pool helper with #57452
  and use the tree snapshot from #48076 if it lands. Decode OOM retraction
  also frees reserved tail pages and reduces immediate decode demand.
  [PR #57452](https://github.com/sgl-project/sglang/pull/57452), [PR #48076](https://github.com/sgl-project/sglang/pull/48076)
- Open PR #45686 would let some victims checkpoint their KV, changing how much
  is returned directly versus made evictable. #54478 changes SWA headroom and
  when the scheduler retires stale window rows, which can eliminate SWA
  retractions before victim selection. #55991 addresses unified-memory
  prefill admission and #56353 changes session retention on retraction.
  The targeted open PR searches turned up no direct replacement for the decode
  OOM victim order. [PR #45686](https://github.com/sgl-project/sglang/pull/45686),
  [PR #54478](https://github.com/sgl-project/sglang/pull/54478),
  [PR #55991](https://github.com/sgl-project/sglang/pull/55991),
  [PR #56353](https://github.com/sgl-project/sglang/pull/56353)

## Estimate the marginal release

**Private full-attention pages.** `release_kv_cache(checkpoint=False)` returns
the private interval `[cache_protected_len, owned_kv_len())`, then the allocated
tail from `ceil_align(owned_kv_len(), page_size)` to `kv_allocated_len`. For an
ordinary resident row in a fixed unsharded pool with a page-aligned protected
boundary, count both in pages as `ceil(kv_allocated_len / P) - cache_protected_len / P`.
The first range frees the last partially filled private page, and the aligned
tail starts on the next page. Use `P = tree_cache.logical_page_size` for the
release boundary. Count stock token and paged allocators first, where the
logical and allocator page sizes agree. A session may park its row and lock,
so its lengths alone give no reliable release credit. Treat special row
ownership, beam aliases, HiSparse, and sharded pages as unsupported by this
scalar estimate. [Release ranges](https://github.com/sgl-project/sglang/blob/81faa210fdf3387cacfd5439229a0610f37a7ab7/python/sglang/srt/mem_cache/common.py#L441),
[session row claim](https://github.com/sgl-project/sglang/blob/81faa210fdf3387cacfd5439229a0610f37a7ab7/python/sglang/srt/session/streaming_session.py#L197)

**Tree-owned prefix.** Walk the actual `req.lock` and its release receipt. In
plain `RadixCache`, each resident non-root edge transitions to evictable when
the victim releases the last reference. An edge with two holders gives zero
credit for the first release and can contribute on the second. A session,
transfer, prefetch, or other pin outside the running batch still counts.
For several hypothetical victims, track decrements by node and component,
or recompute against the live tree after each actual release. Exclude host-only
and already-evictable data. Newly unlocked pages stay in the tree until the
eviction policy can reach them. Track them independently from private pages,
and keep their credit out of the first policy trial. Unified `dec_lock_ref`
does not return meaningful component deltas, and `path_token_lens` exposes
lengths without ownership counts. [Plain radix unlock and leaf eviction](https://github.com/sgl-project/sglang/blob/81faa210fdf3387cacfd5439229a0610f37a7ab7/python/sglang/srt/mem_cache/radix_cache.py#L642),
[unified tree unlock](https://github.com/sgl-project/sglang/blob/81faa210fdf3387cacfd5439229a0610f37a7ab7/python/sglang/srt/mem_cache/unified_cache/unified_tree_core.py#L889)

**Hybrid and unified pools.** For fixed SWA pools count full pages and live
window pages separately. For each window intersect the private release ranges
with resident window ranges, excluding the window's retired interval from
`window_dead_lo` through its eviction cursor. Use the allocator's actual
ownership for request-local rings and account for Mamba state in slots.
In a unified tree, window tombstones, early window unlocks, skipped receipt
components, and independent pins can give FULL, window, and state different
answers for the same node. Keep one vector of released pages per pool and
released state slots. Assess it against the remaining `KVDemand` and the
allocator's virtual-page and shared-memory constraints. A release in one
band can help another, subject to the allocator's geometry. The scalar
`available_size` on shared memory is an observer estimate. An initial unified
implementation would need a read-only allocator feasibility query over a
hypothetical release and an appropriate rank-consensus contract. Keep live
`check_decode_capacity` as the final gate for every pool.
[Per-window row release](https://github.com/sgl-project/sglang/blob/81faa210fdf3387cacfd5439229a0610f37a7ab7/python/sglang/srt/mem_cache/kv/storage.py#L521),
[unified allocator fit](https://github.com/sgl-project/sglang/blob/81faa210fdf3387cacfd5439229a0610f37a7ab7/python/sglang/srt/mem_cache/kv/alloc/chain.py#L713),
[capacity dispatch](https://github.com/sgl-project/sglang/blob/81faa210fdf3387cacfd5439229a0610f37a7ab7/python/sglang/srt/mem_cache/capacity.py#L291)

## First policy to measure

On real OOM in the fixed-pool experiment, take `D` as the next-step demand
minus free tokens after the failed capacity check has attempted eviction. For
each eligible candidate compute `gain = private_release + avoided_next_step`,
using `new_tokens_required_next_decode`'s page-aligned allocation sizing for
the avoided demand. When the baseline victim covers `D`, keep it. Otherwise
consider candidates in the same priority tier, using the existing order for
ties, and choose the first eligible candidate whose conservative gain covers
`D`. If none does, use the baseline victim. Compare only ordinary resumable
requests in the initial experiment. Keep the existing survivor ordering after
removing the chosen index, including stable ties, and check actual capacity
after release before evaluating another victim. Keep baseline behavior for
forced retractions and for configurations outside the trial. A future
checkpointing release needs its own estimate.

Example with 16-token pages and a 48-token deficit. Both candidates have a
fully tree-owned prompt shared with surviving holders and zero next-step
allocation. A has the longer prompt, shorter output, and one private page.
B has three private pages. The current order removes A, then needs another
victim. The proposed order removes B alone. This shows the possible gain in
victim count. The replay needs to measure whether the additional output lost
by B costs more to recover than all the work saved by retaining A.

## Validate before changing the default

1. Add a temporary shadow trace at `retract_decode` after the failed scheduler
   check and immediately after each real victim release. Record baseline and
   suggested victim, allocated and protected lengths, per-pool next-step
   demand, estimated private release and newly unlocked pages, plus observed
   free and evictable counts. For the real victim, sample immediately before
   and after `release_kv_cache` and again after the eviction attempt in the
   retirer so pages moving from evictable to free are counted once. Capture
   whether the live check passed, each victim's resume delay, and actual
   recomputed or restored tokens and bytes. The scheduler's net token gain
   alone includes eviction and covers the whole retraction event. Timing and
   tracing stay on the pressure path and avoid device reads for candidate
   scoring. Shadow estimates for unselected victims need paired runs to
   verify them. [Scheduler accounting](https://github.com/sgl-project/sglang/blob/81faa210fdf3387cacfd5439229a0610f37a7ab7/python/sglang/srt/managers/scheduler.py#L5940)
2. Use the same model, traffic trace, hardware, batch settings, and KV cap
   for both arms. On single-GPU full-attention serving, replay with
   `python -m sglang.benchmark.server_traffic`, a fixed seed and arrival rate,
   and a `--max-total-tokens` sweep until real OOM retractions recur without
   single-request OOM. Include `generated-shared-prefix` with a few hot long
   groups, `random-ids` for a low-sharing control, and mixed output lengths
   from a traffic trace or two client cohorts. Include a no-pressure control,
   token and paged allocators, and a radix-disabled control. Run at least
   three matched seeds. Use `SGLANG_TEST_RETRACT=1` with strict memory checks
   as a lifecycle smoke test. Score the policy on real pressure events with
   forced retraction off. Repeat shadow-only on fixed SWA with independently
   exhausted full and window pools, unified SWA/SSM, and PD radix with host
   backup, recording which resource blocked the actual take.
3. Compare victims per pressure event, fraction resolved with one victim,
   repeated retractions per request, aborts, recomputed or restored work per
   completed request, prefix hits, goodput, p95 TTFT, and p99 inter-token
   latency including the gap across resume. Proposed trial bar is at least
   10% fewer victims per true pressure event on shared-prefix traffic, with
   no increase in aborts or total replay work and no more than 2% degradation
   in goodput or tail latency on the matched controls. Report paired results
   by workload before deciding whether the effect justifies a policy change.
4. With a measured win, add CPU regressions alongside `test_retraction_order.py`
   and a real small cache fixture. Cover page size 1 and 16, a partial last
   page plus reserved tail, a shared prefix still pinned by another holder,
   last-lock release, a candidate whose own next decode would take a page,
   same-priority promotion, cross-priority protection, stable survivor order,
   and baseline fallbacks for beams, retained session rows and unsupported
   pools. Verify the selected victim and the real release/fit result. Add
   synthetic full-versus-window and shared-memory geometry cases before any
   extension beyond fixed pools.

## Run the initial shadow experiment

This worktree has a temporary observation-only trace for eligible colocated
decode OOM events. It records the proposed candidate, actual victims and
aborts, free tokens before and after retraction, and each candidate's
private tokens, avoided demand, and committed and protected lengths. The
summary counts how often the policy would switch when the baseline already
fit with one victim. It also reports a suffix-token replay proxy assuming
the protected prefix is still resident on resume. Switches with an abort
count toward `proposed_switches` and `switches_with_aborts`. They are
excluded from both replay proxies and potential victim savings because
an aborted request never resumes. Actual replay, restore
cost, and end-to-end outcomes require the paired runtime experiment above.

On a configured single-GPU host, start a server from this worktree with an
installed full-attention model. The example cap is a starting point for a
sweep and should be reduced or increased based on observed pressure.

```bash
export PYTHONPATH="$PWD/python${PYTHONPATH:+:$PYTHONPATH}"
export MODEL=Qwen/Qwen2.5-1.5B-Instruct
SGLANG_TRACE_DECODE_RETRACTION=1 python3 -m sglang.launch_server \
  --model-path "$MODEL" --port 30000 --page-size 16 \
  --max-total-tokens 16384 --max-running-requests 64 --enable-metrics \
  > decode-pressure.log 2>&1
```

From another shell with the same checkout and model variable, drive the
server and then summarize its log.

```bash
python3 -m sglang.benchmark.server_traffic --backend sglang --port 30000 \
  --model "$MODEL" --request-rate 16 --dataset-name generated-shared-prefix \
  --gsp-num-groups 4 --gsp-prompts-per-group 32 --gsp-system-prompt-len 2048 \
  --gsp-question-len 128 --gsp-output-len 512 --num-prompts 128 --seed 42

python3 python/sglang/srt/managers/scheduler_components/retraction_shadow.py \
  decode-pressure.log
```
