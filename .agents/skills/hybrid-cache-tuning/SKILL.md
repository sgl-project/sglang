---
name: hybrid-cache-tuning
description: Tune --mamba-full-memory-ratio, --max-mamba-cache-size, and --hybrid-cache-checkpoints-level for hybrid Mamba/GDN/KDA models.
---

# Hybrid Cache Tuning (Pool Ratio & Checkpoint Levels)

Hybrid models (attention + linear-attention recurrent layers: Mamba/SSM, GDN, KDA) split serving memory into two startup-fixed pools and can reuse a cached prefix only up to a position with a recurrent-state checkpoint:

- **State pool** (recurrent state): hard concurrency cap (whole slots, worst-case reserved, fail-loud).
- **Full-KV pool** (attention KV): soft context * concurrency cap (paged, over-committable via retraction).

For full checkpoint policy semantics and examples, see [hybrid_cache_checkpoints.mdx](../../../docs/docs/advanced_features/hybrid_cache_checkpoints.mdx).

---

## 1. Dual-pool ratio (`--mamba-full-memory-ratio` / `--max-mamba-cache-size`)

`--mamba-full-memory-ratio r` allocates `mamba_budget = rest * r / (1 + r)` (`mamba_budget : kv_budget = r`). The balanced split where neither pool bottlenecks first for active running requests is:

```
r*          = (S + D) * token_equiv * dcp_size / L
token_equiv = state_bytes_per_slot / kv_bytes_per_token
```

- `L`: average context per request (input + output tokens).
- `S`: state slots per running request (table below; mirrors `kv_cache_configurator._calculate_mamba_ratio`).
- `D`: `--speculative-num-draft-tokens` (`0` if NOSPEC, and **`0` when ReplaySSM spec-verify is enabled** -- see Caveats).
- `dcp_size`: `--dcp-size` (`1` without DCP; DCP shards per-rank KV by `dcp_size`).

### Measuring `token_equiv` (prefer boot logs over derivation)

Read one boot log at any ratio (`GB` in boot logs is GiB = `1024^3`; ratio cancels units, convert consistently for absolute bytes):
- `Mamba Cache is allocated. max_mamba_cache_size: N, conv_state size: C GB, ssm_state size: S GB` -> `state_bytes_per_slot = (C + S) / N`
- `KV Cache is allocated. #tokens: M, KV size: Y GB` -> `kv_bytes_per_token = Y / M`

Mental estimates for dtype changes (`conv` is fixed bf16 via `SGLANG_MAMBA_CONV_DTYPE`, usually <10% of state):
- `--kv-cache-dtype fp8_e4m3` vs bf16: `token_equiv` * 2 (exact).
- `--mamba-ssm-dtype float32` vs `bfloat16`: `token_equiv` * ~2 (`(2*SSM + conv) / (SSM + conv)`).
- Both (`fp32` ssm + `fp8` KV): * ~4.

### `S` by `--mamba-radix-cache-strategy`

`S = base + ping_pong`, where `base = 3` (2 with `SGLANG_OPT_MAMBA_SKIP_DECODE_LOCK=1`, except `no_buffer` stays 3 due to prefill-to-decode peak), and `ping_pong` = 2 (overlap on, non-lazy), 1 (lazy or overlap off), or 0 (`no_buffer`). Overlap is off when `--disable-overlap-schedule` is set **or** `--pp-size > 1`.

| Strategy | S | S (`SKIP_DECODE_LOCK=1`) | Notes |
|---|---|---|---|
| `--disable-radix-cache` | 1 | 1 | Prefix cache off; highest concurrency, no reuse |
| `no_buffer` | 3 | 3 | Requires overlap off (+ `page_size 1`); lower decode throughput |
| `extra_buffer` (default), overlap on | 5 | 4 | Track buffer reserved per running request |
| `extra_buffer`, overlap off / PP > 1 | 4 | 3 | Ping-pong costs 1 slot instead of 2 |
| `extra_buffer_lazy` (recommended) | 4 | 3 | Lazy track buffer at boundary; requires overlap on |

### Sizing procedure

```python
r_star = (S + D) * (state_bytes_per_slot / kv_bytes_per_token) * dcp_size / L
slots = (rest_bytes * r / (1 + r)) / state_bytes_per_slot
mamba_clamp = int(slots // (S + D))  # use D=0 for NOSPEC or ReplaySSM
kv_cap = kv_tokens * dcp_size / L    # binding pool = min(mamba_clamp, kv_cap)
```

1. **Raise `--mem-fraction-static` first** if boot logs show large idle `Memory pool end. avail mem` (e.g. 30-40 GB at 0.85 -> try 0.92 after checking graph-capture headroom); this grows `rest` for both pools for free.
2. Compute `r*` from measured boot-log byte constants. Report `r`, predicted `mamba_clamp`, and binding pool (`min(mamba_clamp, kv_cap)`).
3. **Pin `--max-mamba-cache-size = target_concurrency * (S + D)`** instead of dialing `r` when `r* < 0.15` (very long `L`, fragile ratio) or under DCP (state pool almost always binds first). `--max-mamba-cache-size` overrides `r` and draws extra bytes from KV 1:1.

Worked check (TP8 B300, fp32 ssm + fp8 KV: `56.4 MB/slot`, `13.8 KB/tok` -> `token_equiv ~= 4080`, `extra_buffer_lazy` `S=4`, `L=9216`, NOSPEC):
- TP (`dcp=1`): `r* ~= 1.8` -> measured clamp 88 vs KV cap 87 (balanced).
- DCP8 (`dcp=8`): `r* ~= 14` -> measured clamp 125 vs KV cap 129 (balanced; naive `r=1.8` leaves KV 8x over-provisioned).

---

## 2. Multi-turn / agentic residency & checkpoint levels

For multi-turn chat and agents, size pools for **retained sessions**, not just active concurrency:
- **KV demand** ~= `retained_sessions * avg_session_context`.
- **State demand** = running slots `(S + D) * peak_concurrency` + retained device checkpoints for idle sessions + margin (count any overlapping running checkpoint once; account separately for HiCache host restore slots).
- Pin `--max-mamba-cache-size` to cover simultaneous running + retained checkpoints, verify remaining KV holds retained session context, and prefer `extra_buffer_lazy` (and `SGLANG_OPT_MAMBA_SKIP_DECODE_LOCK=1` where applicable). Always measure occupancy across workloads with `sessions >> peak_concurrency`; do not transfer tuned ratios across models (e.g. GLM-5.3-Flash defaults to `r=0.25` with `extra_buffer_lazy`, while Kimi-K3.1 agentic PD decode uses `r=1.2`).

### Choosing `--hybrid-cache-checkpoints-level` and `--hybrid-cache-checkpoint-policy`

| Flag / value | Checkpoints taken | Default soft cap / path | Use when |
|---|---|---|---|
| `--hybrid-cache-checkpoints-level 2` (default) | Branch points (`mamba_branching_seqlen`) + policy endpoints below. PD prefill always publishes full prompt. Sliding-window models still checkpoint every chunk. | `2` (`both`), `1` (`prefill` or `decode`) | Chat, agents, tool loops continuing from prompt or reply end; reduces intermediate host/L3 writes. |
| `--hybrid-cache-checkpoints-level 3` | Every prefill chunk + every `--mamba-track-interval` (default 256) decode boundary + forks/ends. | Unlimited | Late forks from the *middle* of an unbranched earlier prompt (shared system/few-shot prompt whose first user arrived alone, mid-history regeneration). |
| `--hybrid-cache-checkpoint-policy` (level 2) | `both` (default: prompt + finish), `prefill` (prompt only), `decode` (finish, falling back to prompt). | `2` / `1` / `1` | Match chat-template reuse (`both` when templates may strip reasoning; `decode` for strict full-reply continuation). |

Key implementation facts:
- `--mamba-max-states-per-path` is **deprecated**; use `--hybrid-cache-checkpoints-level` + `--hybrid-cache-checkpoint-policy` instead. If set explicitly, `--mamba-max-states-per-path N` still overrides the soft cap at either level (`-1` = unlimited).
- The per-path cap is a **soft pruning target**, not a hard bound: tail, fork, locked, and device-leaf states are preserved. Budget margin and verify actual occupancy.
- With HiCache in `cache` mode, the cap counts host copies too; pruned checkpoints drop their host copy unless host-locked or in flight (`UnifiedRadixCache._init_mamba_path_cap_counts_host` -> `MambaComponent._evict_excess_path_states`).
- Code locations: `MambaComponent._defers_checkpoint` / `prepare_for_caching_req` (`mem_cache/unified_cache/components/mamba.py`) and derived leaf `exec.mamba.mamba_path_state_cap` (`arg_groups/overrides.py::mamba_path_state_cap_of`). Never truncate a decode state's key to label it as a prompt state.

### Verifying checkpoint level on a deployment

1. Launch with `--enable-metrics --enable-cache-report` (plus HiCache/linker as deployed) once per level, identical flags otherwise.
2. Replay multi-turn sessions (with filler traffic if testing device eviction), then send a late fork (half of an earlier first prompt + new suffix).
3. Compare per-turn `cached_tokens`, late-fork `cached_tokens`, and `/metrics` deltas: `sglang:hicache_backup_tokens_total{pool=...}`, `sglang:load_back_tokens_total{pool=...}`, `sglang:hicache_host_mamba_used_states`, `sglang:storage_prefetch_hit_tokens_total`.
4. Check `Allocating kv hierarchical KV host pool: N tokens` in boot logs first: an undersized `--hicache-size` causes host eviction and zero host hits at both levels.

---

## 3. Caveats and pitfalls

- **Spec + ReplaySSM -> use `D = 0`**: ReplaySSM moves the `D` intermediate SSM states onto a fixed ring (one-time deduction from `rest`, not per-request slots), so clamp is `slots // S` and `r*` returns to the NOSPEC value. Plain spec keeps `D = --speculative-num-draft-tokens`.
- **DCP + spec**: A replicated (non-DCP-sharded) draft KV does not shard by `dcp_size`; at long `L` it dominates per-token cost, so solve directly with `target_kv / dcp_size + draft_kv` instead of multiplying by `dcp_size`.
- **Precision accuracy gates**: Validate output accuracy before enabling `--kv-cache-dtype fp8_e4m3` or `--mamba-ssm-dtype bfloat16`. Note `--mamba-ssm-dtype bfloat16` can switch the linear-attention decode backend on SM100+; pin `--linear-attn-decode-backend triton` if needed.
- **Asymmetry**: State pool is fail-loud while KV degrades via retraction. Under spiky/uncertain `L`, bias `r` **up**.
- **PD disaggregation**: Prefill keys its forced prompt checkpoint on `len(origin_input_ids)`. Under extra-buffer strategies, a PD decode worker receives the prompt's live state with `mamba_last_track_seqlen = None` (prefill already published prompt end).
- **Recheck pool splits when changing checkpoint levels**: Lowering from level 3 to level 2 or switching `both` vs `decode` changes retained-checkpoint pressure; re-validate occupancy and hit rate together.
