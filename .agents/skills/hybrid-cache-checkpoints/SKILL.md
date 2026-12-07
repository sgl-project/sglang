---
name: hybrid-cache-checkpoints
description: Choose, explain and verify --hybrid-cache-checkpoints-level for hybrid (Mamba / GDN / KDA) models -- where the prefix cache keeps recurrent-state checkpoints, what each level costs, how it interacts with HiCache, the linker and PD, and how to prove a level change on real traffic. Use when a user asks which level to run, why a prefix stopped hitting on a hybrid model, why host or L3 writes are high, or when reviewing a change to Mamba checkpoint placement.
---

# Hybrid cache checkpoint levels (`--hybrid-cache-checkpoints-level`)

A hybrid model can resume a prefix only from a position where the tree holds a recurrent-state checkpoint; KV alone is not enough. The level decides where those checkpoints are taken.

| Level | Checkpoints taken | Per-path cap |
|---|---|---|
| `3` | Every prefill chunk and every `--mamba-track-interval` decode boundary, plus fork points and request ends. | Unlimited (or `--mamba-max-states-per-path N`). |
| `2` (default) | Fork points (`mamba_branching_seqlen`), prompt ends, and request ends. | Soft cap of 1 (or `--mamba-max-states-per-path N`). |

`--mamba-max-states-per-path` is deprecated; an explicit value still sets the soft cap at either level (`-1` = unlimited). Its old meaning is the cap only; level 2 additionally skips intermediate checkpoints except on the paths described below. The cap is a pruning target, not a hard bound: tail, fork, locked, and device-leaf states can be preserved. Budget and measure retained checkpoints as well as running states; do not assume one state slot per session. With a HiCache host tier in cache mode the cap counts host copies too, and a pruned checkpoint loses its host copy unless that copy is host-locked or has a backup or load-back in flight (`MambaComponent._evict_excess_path_states`, enabled at HiCache init by `UnifiedRadixCache._init_mamba_path_cap_counts_host`).

## Where it lives

- `MambaComponent._defers_checkpoint` / `prepare_for_caching_req` (`mem_cache/unified_cache/components/mamba.py`): below level 3 a running request's checkpoint donates nothing and inserts nothing, except at its fork point or once its prompt is complete (the last tracked boundary within the prompt). `InsertParams.mamba_checkpoint_deferred` tells `cleanup_after_caching_req` to keep `mamba_last_track_seqlen`, so the finished insert still lands the prompt-end state. A checkpoint that finds no free state slot is deferred the same way, except in a tree with window slots: there it sets `mamba_checkpoint_dropped`, because a kept checkpoint would hold window rows behind it, and window retirement measures from the request's frontier instead.
- `exec.mamba.mamba_path_state_cap` (derived, `arg_groups/overrides.py::mamba_path_state_cap_of`) feeds the cap to both tree cores.
- A tree with sliding-window slots keeps checkpointing every chunk at level 2: prefill frees window rows only behind a checkpoint the tree takes.

## Choosing a level

- **Level 2** when reuse is continuation: multi-turn chat, agents, tool loops, where the next request extends the previous request's prompt. Level 2 keeps prompt-end and request-end checkpoints for this reuse pattern. Actual hits depend on checkpoint placement, KV and state capacity, eviction, and usable host backups. Host and L3 receive published checkpoints, including fork, prompt-end, and request-end states; skipping intermediate checkpoints can reduce write traffic and pressure on other sessions' tails, but does not guarantee equal hit rates or higher throughput.
- **Level 3** when reuse forks from the *middle* of an earlier prompt that has not forked before: a shared system prompt or few-shot block whose first user arrives alone, regenerating from an earlier turn, exact re-sends of a finished prompt. If level 2 has no usable checkpoint at the shared-prefix boundary, the late arrival recomputes from the nearest usable earlier state (possibly the root), even if more KV is cached. An eligible fork checkpoint can help later siblings while it and its KV remain available. Level 3 provides more intermediate restore positions, not a checkpoint at every possible split.
- At level 2 ordinary requests defer intermediate tree insertion until the prompt completes, except at eligible fork points and on the sliding-window path. This limits sharing with concurrent requests during prefill; the tree only inserts KV up to a published state.

## Measured (B300)

Historical observations from [#49886](https://github.com/sgl-project/sglang/pull/49886), specific to the listed traffic and cache configurations. Do not generalize them into guaranteed equal continuation hits, write reductions, or throughput gains. Evaluate the benefit against late-fork recomputation on the target workload.

| Model / setting | Continuation hit | Late-fork hit | Mamba states written to host | Throughput |
|---|---|---|---|---|
| GLM-5.3-Flash, AgentX, HiCache, level 3 + cap 1 | 0.943 | | | 42,741 out tok/min/GPU |
| GLM-5.3-Flash, AgentX, HiCache, level 2 | 0.961 | | | 45,442 |
| GLM-5.3-Flash, AgentX, device, `extra_buffer_lazy` + cap 1 vs level 2 | 0.886 vs 0.888 | | | 34,814 vs 36,406 |
| Qwen3.8-27B probe, HiCache, level 3 vs level 2 | 0.993 vs 0.993 | 1.0 vs 0.0 | 304 vs 87 | host write bytes 66.7 GB vs 33.4 GB |
| Qwen3.8-Flash-Next, AgentX (cookbook B300 TP1 MTP, conc 24), level 3 vs level 2 | 0.961 vs 0.960 | | | 59,480 vs 60,525 |

## Verifying a level on a deployment

Prefix-cache claims need path evidence, not just a hit rate.

1. Launch with `--enable-metrics --enable-cache-report` (and HiCache / the linker as deployed), once per level, same flags otherwise.
2. Drive multi-turn sessions where each turn extends the previous turn's prompt plus output, with filler traffic between turns when you want the device copy gone. Then send a late fork: half of an earlier first prompt plus a new suffix.
3. Report per-turn `cached_tokens`, the late-fork `cached_tokens`, and the `/metrics` deltas: `sglang:hicache_backup_tokens_total{pool=...}`, `sglang:load_back_tokens_total{pool=...}`, `sglang:hicache_host_mamba_used_states`, `sglang:storage_prefetch_hit_tokens_total`.
4. Compare rather than require equal continuation hit rates. If they differ, inspect checkpoint placement, residency, eviction, and host restore coverage. Where level 2 skips intermediate checkpoints, check whether Mamba backup counts decrease; late forks without a matching checkpoint should resume from the nearest usable earlier state. Neither write reduction nor throughput improvement is guaranteed.
5. Size the host pool from the boot line `Allocating kv hierarchical KV host pool: N tokens`: a `--hicache-size` that leaves the host pool smaller than the probe's working set can cause eviction before reuse and zero host hits at both levels. Check occupancy and eviction before attributing zero hits to checkpoint placement.

## Pitfalls

- `--mamba-max-states-per-path -1` is an explicit "unlimited", not "unset"; it overrides level 2's soft cap of 1.
- The prompt-end checkpoint keys on `len(origin_input_ids)`: the insert that covers the whole prompt keeps its state. A chat's next turn usually diverges just before the previous prompt's end (the template does not replay the generation prompt or reasoning), so the request-end state alone does not serve it.
- Only a request whose tracking reached its prompt end publishes it: an aggregated or PD prefill worker. With an extra-buffer strategy, a PD decode worker's prebuilt request arrives with the prompt's live state but no tracked snapshot (`mamba_last_track_seqlen` is `None`), so its prebuilt checkpoint publishes nothing; the prefill worker published that prompt end. By default a PD decode worker's radix cache keeps no recurrent state at all.
- Publishing the prompt end moves the request's lock off the state it resumed from. If that state has a single child, the request's finish can let the cap prune it (and its host copy, when the cap counts host copies), where previously the request held it until it finished. A later request that branches at that state recomputes up to it once; its fork checkpoint then keeps the state. This shows up when a prefix is seeded on its own, one request extends it, and siblings arrive after that request finishes.
- Pool splits tuned on AgentX (see the `compute-mamba-ratio` skill) depend on the workload and checkpoint configuration. Recheck both state and KV residency when changing levels; do not copy a tuned split without validation.
