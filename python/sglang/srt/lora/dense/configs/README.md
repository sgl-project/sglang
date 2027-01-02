# Dense LoRA execution plans

`<arch>.plans.json` selects kernels, routing tiles and overlap for
`--lora-backend triton_v2`. Capability major 9 selects `sm90`, major 10 or
above selects `sm100`, and other devices select `default`.

## Selection and overrides

The first compatible entry in `rows` wins. Selectors cover phase, layer kind,
token count, pool rank and input/output widths. Put narrow rules before broad
ones. The windowed Inkling sink-down site cannot use an all-slots shrink.

An optional `when` list groups alternative selectors under one name and spec.
Each alternative inherits the outer selectors and expands in place. It cannot
repeat an outer field or change the name or payload.

The optional `overlaps` list uses the same first-match order and supports `when`.
Each rule requires `kinds: ["linear"]` and an `overlap` of `none` or `a`. It
applies only to a matched linear plan with overlap `none`, preserving the tile
and reduction. Existing `a` and `ab_delta` plans and unmatched fallbacks stay
unchanged. Both lists contribute token boundaries to the cache. On SM100,
linear prefill up to rank 64 and 96 physical rows uses A overlap.

Only explicit `grouped_wo_a` rows tune the grouped output projection.
Specify `phase` for decode or prefill, or omit it to match both. The first
matching row wins. `max_tokens` counts physical token rows before expansion.
`max_pair_rows` limits tokens times local groups for tile selection only.
Pair routing requires grouped A/B, overlap `none` or `a`, and no split-K.
Unmatched shapes use the phase-specific `_mla_plan`.

`SGLANG_LORA_DENSE_CONFIG_DIR` can supply an override file for an architecture.
Missing files or unmatched queries use the defaults in `../plan.py`. Tables
are cached within the process; use a fresh server to evaluate a changed file.
Malformed tables fail loading, including invalid rows that the current model
would not select.

Each plan contains:

- `a_family`: grouped, per-row or all-slots shrink;
- `b_family`: grouped or per-row expand;
- `overlap`: `none`, `a`, or `ab_delta`;
- `block_size`: aligned routing tile;
- `a_tiles` and `b_tiles`: complete launch configurations.

Grouped stages use aligned routes; per-row stages use raw routes. All-slots A
writes slot planes and requires per-row B. Split-K is grouped-A only, with
deterministic `serial` or `planes` reduction. These compatibility rules are
independent of which configuration is fastest.

## Tuning

Use the [dense tuner](../../../../../../benchmark/kernels/lora_dense/README.md)
for explicit resident shapes and devices. Independent validation of a kernel
candidate does not qualify an entire production selector region. Check every
affected kind/rank/geometry/phase, then measure model throughput with the actual
graphs and base backend before promoting a row.

Historical exploration and measurements remain in Git history; they are not
instructions for the maintained tuner or a current no-regression guarantee.
