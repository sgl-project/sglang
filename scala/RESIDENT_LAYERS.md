# Resident layers

`--scala-resident-layers ID ...` selects layers whose state stays in HBM. A
KDA ID keeps that layer's complete native state pool resident; an MLA ID gives
that layer its own HBM arena so its token pages stay resident (see
[Resident MLA layers](#resident-mla-layers)). It requires `--enable-scala` and
supports Kimi Linear 48B-A3B and Kimi K3 (K3: MLA layers are `3 7 11 ... 91 92`,
KDA every other layer in 0..92). IDs are **zero-based global model-layer
IDs**, not KDA ordinals or a layer count. Omit the option for the existing
all-streamed SCALA behavior. Execution without SCALA is unchanged.

The model configuration has 27 layers:

- KDA: `0 1 2 4 5 6 8 9 10 12 13 14 16 17 18 20 21 22 24 25`
- MLA: `3 7 11 15 19 23 26`

For example, append this to an otherwise supported Kimi launch:

```bash
--enable-scala --scala-resident-layers 1 4 6 9 12 14 17 20 22 25
```

This keeps ten **complete** KDA layer-state pools resident, including their
allocated cached and ping-pong checkpoint capacity. The remaining ten KDA
layers and all seven MLA layers stream. This is a previously explored
configuration, not a universally optimal selection. Listing all 20 valid
KDA IDs uses native recurrent pools with no KDA arenas or canonical DRAM
allocation.

Startup rejects use without SCALA, other models/topologies, duplicate IDs,
negative IDs, out-of-range IDs, and ReplaySSM. There is no automatic
placement, runtime migration, or compatibility alias. The knob changes no
weights, state precision, kernels, or checkpoint settings.

## Resident MLA layers

MLA IDs in the same list select layers whose pages stay in HBM the way the
native pool holds them: each such layer owns one fixed arena, has no canonical
DRAM copy, issues no transfers, and is never gated by the READY/CONSUMED state
machine. The other MLA layers form the streamed MLA family as before (two
alternating arenas by default, pages staged per unit from canonical DRAM, new
rows written back). Residency is per layer, not per page: every decode step
reads a request's whole context on every layer, so a resident layer removes its
share of the recurring transfer volume in both directions, and the token pool
is bounded by the HBM the `len(residents) + 2` MLA arenas take: an explicit
`--max-total-tokens` is honoured up to the count whose arena rows fit the
profiled HBM budget, and without it the pool keeps SGLang's all-layer count.
Which MLA layers are chosen does not change the transfer volume; any `N`
layers save `N / layer_count` of it.

Listing every MLA layer keeps all MLA pages resident and leaves only the KDA
family streaming. `SGLANG_SCALA_MLA_ARENA_COUNT` counts the arenas the
streamed layers alternate over (1 up to the streamed layer count); one arena per
MLA layer for the whole model is rejected in favour of the layer list. PD
disaggregation still requires a fully streamed selection; retraction backups
copy resident rows from HBM and streamed rows from canonical DRAM.

```bash
# Kimi K3: 12 of 24 MLA layers resident (every other MLA layer), KDA streamed.
--enable-scala --scala-resident-layers 3 11 19 27 35 43 51 59 67 75 83 91
```

## Ownership and accounting

Partial residency composes a native `MambaPool` with the existing SCALA pool.
SGLang retains the slot allocator, slot/page identities, request lifecycle,
prefix matching, sharing and COW. Resident copy/clear operations delegate to
the native pool. Streamed layers checkpoint with the per-layer copy inside their consumer bracket, before the arena is released; all-KDA residency uses the native pool and its fused checkpoint path.

Only streamed layers have canonical Grace DRAM storage and transfer programs.
They retain independent transfer streams and two fixed arenas per geometry.
There is no redundant writeback of resident state.

Allocated sequence-state HBM includes all resident/live/cached/checkpoint
capacity (even unused slots), padded rows, streamed arenas, and SCALA control
words. At a fixed logical capacity, partial count N allocates N+2 KDA pool
equivalents; all 20 allocate 20, not 22. Thus count 19 can use more HBM than
count 20: its unused second streamed arena is intentionally retained.
`scala_transfer_stats.device_bytes` includes residents, arenas and control
words; `resident_state_bytes` includes complete resident checkpoint capacity.
Weights, allocator/request metadata, graph buffers and workspaces belong to
total HBM, not the sequence-state payload counter.
