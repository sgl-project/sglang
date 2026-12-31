"""Versioned record schema of atrium's metrics.

Every record kind is a table with a fixed column tuple; the hot path appends tuples in exactly this order. Column
types: ``t`` timestamp (seconds on the caller's clock in memory, int ns in the file), ``i8`` int64, ``f8`` float64,
``str`` text, ``dev`` device id (int; ``Recorder.dev_id`` registers a name once per process, -1 = none; the file's
meta lists the names), ``ref`` request / object reference (int or text; ints stay int64, anything else text).

Enumerations are stored as their index. Change a table or an enum only
by appending (new columns at the end, new enum values at the end) and bump SCHEMA_VERSION; readers accept any older
version and fill missing trailing columns with NULL.
"""

SCHEMA_VERSION = 6
# v6: SGLang member counters use the adapter registration namespace, not the shared enum.
# v2: clock, step_sec, why_sec, proc_sec, decode, invariant; copy census; gen_fetched
# v3: evict rows at level 1 (sampled 1/N) with the d3 tier, the candidate source and the location making room; run
# lengths in the census; candidate pools of make_room (table cands)
# v4: rule / ev_reason "local" (a gen rank's own drops, local reclaim)
# v5: one stage name, one event (STAGE_EVENTS). New: first_chunk_launched, prefill_launched, prefill_gpu_done (the
# ranks), prefill_reported, lease_released, decode_reported (the service), perf_* (TensorRT-LLM perf_metrics). No
# longer written: first_chunk, prefill_done, handoff_start (RETIRED_STAGES); landed and decode_done are the ranks' only.

# ---------------------------------------------------------------------------------------------------- enumerations
STAGES = ("arrive", "lookup", "place", "load_start", "landed", "batched", "first_chunk", "prefill_done",
          "handoff_start", "handoff_done", "gen_admit", "first_token", "decode_done", "offload_done", "released",
          "gen_fetched", "fetched", "admit_sent", "plan_recv", "land_start", "slots_ready", "nic_done", "ready",
          # v5
          "first_chunk_launched", "prefill_launched", "prefill_gpu_done", "prefill_reported", "lease_released",
          "decode_reported", "perf_arrival", "perf_ctx_first_scheduled", "perf_ctx_first_token",
          "perf_ctx_kv_xfer_start", "perf_gen_kv_xfer_start", "perf_gen_kv_xfer_end", "perf_first_token",
          "perf_last_token")
# Each stage name is one event, stamped by one kind of writer on its own clock:
#   rank     an engine rank's time.monotonic() (the thread named)
#   service  the service's time per message (the core hooks)
#   perf     TensorRT-LLM's perf_metrics (process "perf-frontend", the frontend's clock)
# A GPU event is never timed by the GPU: "the host saw X" is the pool thread's time at the poll that found X done.
STAGE_EVENTS = {
    "arrive": ("rank", "the request arrived (the simulator's arrival; hardware: perf_arrival)"),
    "place": ("service", "the directory planned the request (acquire)"),
    "landed": ("rank", "ctx pool thread: the host saw the landing's bytes in (successful landings only)"),
    "batched": ("rank", "ctx executor: the first gate pass that let the request through"),
    "handoff_done": ("service", "the gen's claim handled (the hand-off's end at the service)"),
    "gen_admit": ("rank", "gen executor: the prompt KV arrived (the transfer's end)"),
    "first_token": ("rank", "gen executor: the step that produced the first decoded token (x: TTFT when known)"),
    "decode_done": ("rank", "gen executor: the request finished decoding (its cache adopted)"),
    "released": ("rank", "ctx executor: the request's pages freed after the hand-off"),
    "gen_fetched": ("rank", "gen executor: took the request in (its transfer starts)"),
    "fetched": ("rank", "ctx executor: took the request in (its admission)"),
    "admit_sent": ("rank", "ctx pool thread: the lookup sent (keys hashed)"),
    "plan_recv": ("rank", "ctx pool thread: the directory's plan read"),
    "land_start": ("rank", "ctx pool thread: the landing left the landing queue (again on each retry)"),
    "slots_ready": ("rank", "ctx pool thread: the host saw the fresh receive slots free of their previous users"),
    "nic_done": ("rank", "ctx pool thread: the host saw the NIC reads complete"),
    "ready": ("rank", "ctx pool thread: published and schedulable (hit, miss or failure)"),
    "first_chunk_launched": ("rank", "ctx executor: the first chunk's forward queued (v: its end position)"),
    "prefill_launched": ("rank", "ctx executor: the last chunk's forward queued (v: tokens computed, U)"),
    "prefill_gpu_done": ("rank", "ctx pool thread: the host saw the last forward and its snapshot copies done, "
                                 "before the prefill report"),
    "prefill_reported": ("service", "the ctx's prefill report handled (the FA blocks published)"),
    "lease_released": ("service", "the landing's lease released (landed or failed)"),
    "decode_reported": ("service", "the service ended the request on its gen (its decode end reported)"),
    "perf_arrival": ("perf", "the frontend's arrival (disagg_arrival)"),
    "perf_ctx_first_scheduled": ("perf", "the ctx scheduled the request first (ctx first_scheduled_time)"),
    "perf_ctx_first_token": ("perf", "the ctx's response (ctx first_token_time)"),
    "perf_ctx_kv_xfer_start": ("perf", "the ctx transceiver's send start"),
    "perf_gen_kv_xfer_start": ("perf", "the gen's KV transfer start"),
    "perf_gen_kv_xfer_end": ("perf", "the gen's KV transfer end"),
    "perf_first_token": ("perf", "the client-visible first token (disagg_server_first_token_time; x: TTFT)"),
    "perf_last_token": ("perf", "the gen's last token"),
}
# names no v5 writer stamps (kept so older files decode; the requests table has no column for them): lookup,
# load_start and offload_done never had a writer; first_chunk, prefill_done, handoff_start had several meanings
RETIRED_STAGES = ("lookup", "load_start", "offload_done", "first_chunk", "prefill_done", "handoff_start")
PATHS = ("c2c_out", "c2c_in", "nvl_read", "nvl_write", "fabric_read", "fabric_write", "nic_read", "nic_write",
         "nic_host", "local", "other")
REASONS = ("load", "handoff", "spill", "demote", "prefetch", "host_move", "promote", "other")
KINDS = ("fa", "snap")
SNAP_KINDS = ("none", "newest", "rewind", "superseded", "fork_confirmed", "fork_candidate")
# what limited the resume point of a request (checked in this order by the core hooks)
MISS = ("none", "cold", "evicted", "no_snapshot", "snapshot_evicted", "excluded", "load_failed", "not_landed",
        "timeout")
# where the prefix of a request came from, relative to the GPU it was computed on
TIERS = ("local_vram", "ctx_vram", "gen_vram", "local_host", "ctx_host", "gen_host")
# (v4: "local" = dropped by a gen rank itself, local reclaim: Directory.drop_offered)
EVICT_RULES = ("superseded", "dead", "no_snapshot_tail", "value", "lru", "other", "local")
# why a unit was dropped (Directory._drop_unit reason) and where the d3 order put it: superseded snapshot, idle
# beyond the dead age (ladder: max_idle_s + idle_margin_s, else H), the rest by value per byte
EVICT_REASONS = ("capacity", "rest_cap", "other", "local")
EVICT_TIERS = ("superseded", "dead", "value", "other")
# where an eviction / demotion candidate came from (core Unit.src): the pool's oldest-first lists, its random
# sample, the location's own oldest-first lists, its sample
CAND_SRCS = ("scan", "sample", "local", "local_sample", "unknown")
FORECASTS = ("decode_end", "next_arrival", "demand_peak")
ROLES = ("ctx", "gen", "none")
# why a first chunk was not scheduled in a scheduler pass (counted per pass per rank: sum over a second =
# request-passes)
WHY = ("plan_pending",  # the directory's plan has not come back yet
       "not_landed",  # its prefix is still landing
       "landing_budget",  # its landing waits for room in the ctx pool (landing admission)
       "aged_wait",  # waiting behind an aged landing that does not fit (landing admission order)
       "sched_budget",  # passed atrium's gate, but the engine's scheduler did not start it (token / page budget)
       "no_late_bind_room",  # ingress: no rank had late-bind room (placed later by the router)
       "admit_timeout",  # the plan did not come back in time: computes without a hit
       "placed",  # ingress placements on this rank (not a hold: the denominator of the placement balance)
       # the engine's scheduler held a context request this pass (TensorRT-LLM kv_hooks on_ctx_pass): its token / cost
       # budget, its page budget, anything else (started bound, reserve, ...). Counted every pass and for started
       # chunks too, so not a breakdown of sched_budget (first chunks, the step's last pass): reported apart
       "sched_tokens", "sched_pages", "sched_other")
# why a gen request stopped decoding (TensorRT-LLM executor FinishReason; beam 0)
FINISHES = ("not_finished", "end_id", "stop_words", "length", "timed_out", "cancelled")
# kinds of sampled invariant violations of the copy model (one main per block, secondaries never main)
INVARIANTS = ("gap", "overlap", "secondary_main", "count")
# age buckets of the reusable prefix (seconds; those of the workload model): 0-5 / 5-60 / 60-250 / 250-330 / >330
AGE_EDGES = (5.0, 60.0, 250.0, 330.0)
AGE_LABELS = ("0-5", "5-60", "60-250", "250-330", ">330")

ENUMS = {"stage": STAGES, "path": PATHS, "reason": REASONS, "kind": KINDS, "snap_kind": SNAP_KINDS, "miss": MISS,
         "snap_tier": TIERS, "rule": EVICT_RULES, "lost_rule": EVICT_RULES, "fkind": FORECASTS, "role": ROLES,
         "why": WHY, "inv": INVARIANTS, "finish": FINISHES, "ev_reason": EVICT_REASONS, "ev_tier": EVICT_TIERS,
         "src": CAND_SRCS, "pick_tier": EVICT_TIERS, "pick_src": CAND_SRCS}


def _ids(names, prefix):
    return {f"{prefix}{n.upper().replace('-', '_')}": i for i, n in enumerate(names)}


globals().update(_ids(STAGES, "ST_"))
globals().update(_ids(PATHS, "P_"))
globals().update(_ids(REASONS, "R_"))
globals().update(_ids(SNAP_KINDS, "SK_"))
globals().update(_ids(MISS, "M_"))
globals().update(_ids(TIERS, "TIER_"))
globals().update(_ids(EVICT_RULES, "EV_"))
globals().update(_ids(EVICT_REASONS, "EVR_"))
globals().update(_ids(EVICT_TIERS, "EVT_"))
globals().update(_ids(CAND_SRCS, "CS_"))
globals().update(_ids(FORECASTS, "FC_"))
globals().update(_ids(ROLES, "ROLE_"))
globals().update(_ids(WHY, "WHY_"))
globals().update(_ids(INVARIANTS, "INV_"))
globals().update(_ids(FINISHES, "FINISH_"))

# ---------------------------------------------------------------------------------------------------- tables
# (name, type). The first column of every table is its time.
TABLES = {
    # A. capacity: one row per device per second (cheap columns) and per census (content columns; NaN otherwise)
    "capacity": (
        ("t", "t"), ("dev", "dev"),
        ("cap", "f8"),  # KV pool bytes the directory manages here
        ("used", "f8"),  # bytes the directory accounts here (main copies, working copies, move destinations, snapshots)
        ("ext", "f8"),  # engine-side bytes beyond that: prefill chunks in progress, decode windows, generated tokens
        ("fa", "f8"),  # FA bytes of main copies (unique)
        ("snap", "f8"),  # window snapshot bytes (all kinds)
        ("outgoing", "f8"),  # bytes of planned moves out of here
        ("free", "f8"),  # cap - used - ext (tightest pool)
        ("red", "f8"),  # occupancy (bytes) at the red line: below `red` free bytes the location must give room now
        ("green", "f8"),  # occupancy at the green line: above it the location demotes ahead of demand
        ("forecast_peak", "f8"),  # predicted in-flight demand peak (bytes; NaN: no forecast)
        ("n_req", "i8"),  # requests with a working copy here (prefill / decode)
        ("census", "i8"),  # 1: the content columns below are from a census taken now
        ("fa_active", "f8"),  # main-copy FA pinned by an active request (being computed on / decoding)
        ("fa_rest", "f8"),  # main-copy FA at rest (the shared pool)
        ("snap_newest", "f8"), ("snap_superseded", "f8"), ("snap_fork_confirmed", "f8"),
        ("snap_fork_candidate", "f8"),
        ("replica", "f8"),  # secondary copies' FA bytes (in free space, not counted as used; = fa_secondary)
        ("dup", "f8"),  # temporary duplicates: working copies of loads / prefill / hand-off, move destinations
        ("dead", "f8"),  # at-rest bytes idle longer than H (likely dead)
        ("age_0_5", "f8"), ("age_5_60", "f8"), ("age_60_250", "f8"), ("age_250_330", "f8"), ("age_gt330", "f8"),
        ("n_runs", "i8"), ("n_snaps", "i8"),
        # v2 copy census (the one-main model): FA bytes here by copy kind, and by how many copies the block has in
        # the whole pool (counting this one); window snapshots split by lifecycle (target model vs drafter windows)
        ("fa_main", "f8"), ("fa_secondary", "f8"), ("fa_inflight", "f8"),
        ("fa_mult1", "f8"), ("fa_mult2", "f8"), ("fa_mult3", "f8"),
        ("snap_target", "f8"), ("snap_drafter", "f8"), ("snap_secondary", "f8"),
        # v3: length (blocks) of the at-rest main FA each run holds here: mean, p90, max over the runs
        ("run_blk_mean", "f8"), ("run_blk_p90", "f8"), ("run_blk_max", "f8"),
    ),
    # device inventory (once per device and process start): total / fixed (weights, activations) / KV pool
    "device": (("t", "t"), ("dev", "dev"), ("total", "f8"), ("fixed", "f8"), ("kv_pool", "f8")),
    # B. one row per request at placement (the directory's plan)
    "request": (
        ("t", "t"), ("req", "ref"), ("dev", "dev"), ("n_blocks", "i8"), ("matched", "i8"), ("resumed", "i8"),
        ("src_local_vram", "i8"), ("src_ctx_vram", "i8"), ("src_gen_vram", "i8"), ("src_local_host", "i8"),
        ("src_ctx_host", "i8"), ("src_gen_host", "i8"),  # blocks per source tier
        ("snap_kind", "i8"), ("snap_tier", "i8"), ("rewind_blocks", "i8"), ("miss", "i8"),
        ("prefix_age_s", "f8"), ("est_cost_ms", "f8"),
        ("lost_blocks", "i8"), ("lost_since_s", "f8"), ("lost_rule", "i8"),  # an evicted prefix this request wanted
        ("n_loads", "i8"), ("load_bytes", "f8"),
        ("n_sources", "i8"),  # v2: distinct locations the resumed prefix (FA and snapshot) is read from
    ),
    # request facts known to the front end / engine (ISL, max tokens, session, the trace's ideal reuse in the sim)
    "req_meta": (("t", "t"), ("req", "ref"), ("isl", "i8"), ("osl", "i8"), ("session", "ref"),
                 ("reuse_blocks", "i8"), ("reuse_age_s", "f8"), ("flags", "i8")),
    # D. stage timestamps (one row per request and stage; v / x: stage-specific value, e.g. prefill_done: U;
    # first_token: TTFT in seconds when the producer knows it)
    "stage": (("t", "t"), ("req", "ref"), ("stage", "i8"), ("dev", "dev"), ("v", "i8"), ("x", "f8")),
    # C. one row per transfer (level 2); level 1 keeps only the per-second link aggregate below
    "transfer": (("t", "t"), ("t_start", "t"), ("t_end", "t"), ("src", "dev"), ("dst", "dev"), ("path", "i8"),
                 ("reason", "i8"), ("kind", "i8"), ("bytes", "f8"), ("ranges", "i8"), ("initiator", "dev"),
                 ("req", "ref"), ("ok", "i8")),
    # per second (bin start), device, path, direction (0 out / 1 in): bytes and busy time (written by the flusher)
    "link": (("t", "t"), ("dev", "dev"), ("path", "i8"), ("dir", "i8"), ("bytes", "f8"), ("busy_s", "f8"),
             ("n", "i8")),
    # F. decisions
    "evict": (("t", "t"), ("dev", "dev"), ("kind", "i8"), ("rule", "i8"), ("bytes", "f8"), ("blocks", "i8"),
              ("age_s", "f8"), ("value", "f8"), ("H", "f8"),
              # v3: drop reason, d3 tier, candidate source, the location whose make_room dropped it (-1: none), the
              # sampling (1 row per `every` evictions, chosen by a hash of the unit)
              ("ev_reason", "i8"), ("ev_tier", "i8"), ("src", "i8"), ("room_dev", "dev"), ("every", "i8")),
    # v3: one make_room candidate pool (sampled 1 in `every` per location and scope): its size and sources, how the d3
    # order splits it, its idle ages and values, and the unit put first (the one taken unless no longer valid)
    "cands": (("t", "t"), ("dev", "dev"), ("scope", "i8"), ("n", "i8"), ("n_sample", "i8"), ("n_sup", "i8"),
              ("n_dead", "i8"), ("n_value", "i8"), ("age_p10", "f8"), ("age_p50", "f8"), ("age_p90", "f8"),
              ("v_p50", "f8"), ("pick_age", "f8"), ("pick_v", "f8"), ("pick_tier", "i8"), ("pick_src", "i8"),
              ("pick_bytes", "f8"), ("need", "f8"), ("every", "i8")),
    "regret": (("t", "t"), ("req", "ref"), ("kind", "i8"), ("rule", "i8"), ("since_drop_s", "f8"),
               ("age_at_drop_s", "f8"), ("lost_blocks", "i8"), ("recompute_ms", "f8")),
    "plan_move": (("t", "t"), ("src", "dev"), ("dst", "dev"), ("reason", "i8"), ("kind", "i8"), ("bytes", "f8"),
                  ("age_s", "f8"), ("value", "f8")),
    "route": (("t", "t"), ("req", "ref"), ("dev", "dev"), ("cost", "f8"), ("alt_min", "f8"), ("alt_mean", "f8"),
              ("alt_max", "f8"), ("n_alt", "i8"), ("load_s", "f8")),
    # G. per lockstep step (level 2): DEP balance = max / mean over the ranks of the server
    "step": (("t", "t"), ("dur_s", "f8"), ("server", "dev"), ("role", "i8"), ("n_ranks", "i8"),
             ("tok_max", "f8"), ("tok_mean", "f8"), ("pairs_max", "f8"), ("pairs_mean", "f8"),
             ("batch_max", "f8"), ("batch_mean", "f8"), ("kv_max", "f8"), ("kv_mean", "f8"), ("xfer_bytes", "f8")),
    "forecast": (("t", "t"), ("fkind", "i8"), ("ref", "ref"), ("predicted_s", "f8"), ("actual_s", "f8"),
                 ("err_s", "f8")),
    "prefetch": (("t", "t"), ("req", "ref"), ("dev", "dev"), ("bytes", "f8"), ("lead_s", "f8"), ("used", "i8")),
    # ---- v2
    # one NTP-style sample per CLOCK round trip with the service: service clock - this clock (s), round trip (s)
    "clock": (("t", "t"), ("offset_s", "f8"), ("rtt_s", "f8")),
    # per executor rank per second (level 1): what the rank's lockstep steps did. host_s: loop wall time; dev_s: the
    # engine's GPU forward time (dev_n steps had one); busy: steps with real work; dummy: steps run with none (ADP pad);
    # real_tok: this rank's real tokens (ctx: chunk tokens, gen: decoding requests x tokens per step); sched_tok: the
    # tokens the engine ran (with padding); queue: first chunks waiting at the last pass and the oldest one's wait;
    # kv_*: the engine's own KV pool view (KVCM); dep_*: per-step max / mean of active tokens / requests over the
    # server's ranks (rank 0 of a server only)
    "step_sec": (("t", "t"), ("dev", "dev"), ("server", "dev"), ("role", "i8"), ("n_ranks", "i8"), ("steps", "i8"),
                 ("host_s", "f8"), ("dev_s", "f8"), ("dev_n", "i8"), ("busy_s", "f8"), ("busy_steps", "i8"),
                 ("dummy_steps", "i8"), ("real_tok", "f8"), ("sched_tok", "f8"), ("reqs", "f8"), ("hook_s", "f8"),
                 ("max_step_s", "f8"), ("passes", "i8"), ("queue_n", "i8"), ("queue_oldest_s", "f8"),
                 ("kv_used", "f8"), ("kv_cap", "f8"), ("dep_tok_bal", "f8"), ("dep_req_bal", "f8")),
    # per rank per second: request-passes held back by reason (WHY)
    "why_sec": (("t", "t"), ("dev", "dev"), ("why", "i8"), ("n", "i8")),
    # per process per flush: CPU seconds used (all threads) over wall seconds, resident set
    "proc_sec": (("t", "t"), ("cpu_s", "f8"), ("wall_s", "f8"), ("rss", "f8")),
    # per request at decode end (gen): tokens generated, decode steps, draft tokens proposed / accepted (DFlash), why it
    # stopped (FINISHES), whether its output opened a tool call (1 / 0; -1: no tool-call marker known)
    "decode": (("t", "t"), ("req", "ref"), ("dev", "dev"), ("gen_tokens", "i8"), ("steps", "i8"), ("drafted", "i8"),
               ("accepted", "i8"), ("finish", "i8"), ("tool_call", "i8")),
    # a sampled check of the copy model that failed (must never happen): run, kind, first position
    "invariant": (("t", "t"), ("dev", "dev"), ("run", "i8"), ("inv", "i8"), ("pos", "i8")),
}
TABLE_IDS = {name: i for i, name in enumerate(TABLES)}
TABLE_NAMES = tuple(TABLES)
COLS = {name: tuple(c for c, _ in cols) for name, cols in TABLES.items()}
TYPES = {name: tuple(t for _, t in cols) for name, cols in TABLES.items()}
# minimum level at which a table is written (the helpers do not check the level: the flusher derives the level-1
# aggregates from every row, then drops the rows of tables above the recorder's level; only CoreHooks.plan_moves skips
# its rows below level 2)
TABLE_LEVEL = {"transfer": 2, "plan_move": 2, "step": 2}  # (evict: level 1 since v3, sampled)

globals().update({f"T_{name.upper()}": i for name, i in TABLE_IDS.items()})

# ---------------------------------------------------------------------------------------------------- counters
# Static counter names (index = id). Processes register more at run time (Recorder.counter_id).
COUNTERS = (
    "requests", "prompt_blocks", "matched_blocks", "resumed_blocks",
    *(f"miss_{m}" for m in MISS),
    *(f"src_{t}_blocks" for t in TIERS),
    *(f"evict_{r}_n" for r in EVICT_RULES[:6]), *(f"evict_{r}_bytes" for r in EVICT_RULES[:6]),
    "regret_n", "regret_blocks",
    *(f"xfer_{r}_bytes" for r in REASONS), *(f"xfer_{r}_n" for r in REASONS),
    "gen_read_bytes",  # bytes read out of a gen GPU over NVLink (target ~0)
    "prefetch_issued", "prefetch_used", "prefetch_wasted_bytes",
    "census_n", "capacity_rows",
    "invariant_checked", "invariant_violations",
    "evict_local_n", "evict_local_bytes",  # (v4)
)
C = {n: i for i, n in enumerate(COUNTERS)}

# ---------------------------------------------------------------------------------------------------- histograms
# fixed log buckets: 4 per octave over int64 (bucket of v>0: (bit_length << 2) | 2 next bits); 256 buckets
NB = 256
HISTS = (
    ("prefix_age_ms", "ms"),
    ("ttft_ms", "ms"),
    ("transfer_ns", "ns"), ("transfer_queue_ns", "ns"), ("transfer_mbps", "MB/s"),
    ("ctx_step_ns", "ns"), ("gen_step_ns", "ns"),
    ("ctx_dep_tok_balance_milli", "x1000"), ("gen_dep_batch_balance_milli", "x1000"),
    ("gen_dep_kv_balance_milli", "x1000"),
    ("exec_hook_ctx_ns", "ns"), ("exec_hook_gen_ns", "ns"), ("kvcm_lock_wait_ns", "ns"),
    ("service_cpu_ns", "ns"), ("service_msgs_per_req", "n"),
    ("census_ns", "ns"), ("capacity_sample_ns", "ns"), ("metrics_flush_ns", "ns"),
    ("forecast_decode_err_ms", "ms"), ("forecast_arrival_err_ms", "ms"),
    ("regret_since_drop_ms", "ms"),
    ("load_sources", "n"),  # v2: distinct source locations per resumed prefix
    ("pool_pump_ns", "ns"),  # an engine rank's pool thread: one pump's work (its message wait excluded)
    ("pool_digest_ns", "ns"),  # one checksum digest call of the pool thread (checksum mode)
)
H = {n: i for i, (n, _) in enumerate(HISTS)}
MAX_COUNTERS = 2048
MAX_HISTS = 256


def bucket(v):
    """Histogram bucket of an int value (the hot path inlines this)."""
    v = int(v)
    if v <= 0:
        return 0
    b = v.bit_length()
    return (b << 2) | ((v << 3 >> b) & 3)


def bucket_bounds(i):
    """[lo, hi) of bucket i (lo of bucket 0 is 0, its hi 1)."""
    if i <= 0:
        return 0.0, 1.0
    b, s = i >> 2, i & 3
    lo = (4 + s) * 2.0 ** b / 8
    return lo, lo * (5 + s) / (4 + s)


def table_defs():
    """JSON-able description of the schema (written into every file's header)."""
    return {"version": SCHEMA_VERSION, "tables": {k: [list(c) for c in v] for k, v in TABLES.items()},
            "enums": {k: list(v) for k, v in ENUMS.items()}, "nb": NB}
