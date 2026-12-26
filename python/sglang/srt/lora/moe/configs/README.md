# MoE LoRA execution plans

`<arch>.plans.json` selects the base row layout and LoRA execution stages for
`lora_triton`, `lora_cutedsl` and `lora_marlin`. Supported capability majors
9 and 10 select `sm90` and `sm100`, respectively. Other architectures,
including SM120, are unsupported.

## Selection and overrides

`SGLANG_LORA_MOE_CONFIG_DIR` supplies override files before packaged files.
Tables are process-cached; use a fresh server to evaluate an override.

The file contains a tuned `domain`, ordered `scenarios`, and conservative
`fallback` rows. Scenario selection matches adapter layout, phase, pool rank (a ceiling, a floor,
and a multiple a kernel's tiles need: `max_rank`, `min_rank`, `rank_multiple`),
resident expert count, quantization family, base-GEMM vendor and the
activation-scale mode a kernel implements (`act_scale`: `static`,
`per_token`; absent means any). Shapes
outside the tuned domain use fallback rows. Row names are labels, not
selectors.

An optional `when` list shares a row's plan and tiles across selector
alternatives. Each branch adds conditions to the common selectors without
replacing them. Branches expand in file order. The first match wins.
A scenario's `max_tokens` limits it to that many physical rows including
padding. Larger batches continue to the next match. Every schedule ends
with an unbounded row. Initialization binds all reachable variants and
reserves workspace across both scenario and tile boundaries.

Each row declares:

- `base_gemm_rows`: `expert_major` or `route_major`;
- `plan`: A/B, activation and finalization families plus overlap and routing;
- `tiles`: ordered rank/token rules containing per-site launch configurations.

Rank filters are applied before the first matching token bound is selected.
An unbounded token rule ends that rank's ladder. `{ "sites": {} }` or no
surviving rank rule uses launch defaults; a supplied site section must be
complete. Invalid keys, tiles or shadowed ladders fail at loading, even in an
unselected row.

The optional `decode_down_a` list also applies to fallback rows. For a rank
without an explicit token ladder, the first matching kernel family, rank
range and local expert ceiling can reduce down-A `BLOCK_SIZE_N` through
`max_tokens` physical rows. All other tile settings come from the selected
row. An explicit token ladder always takes precedence. Initialization
validates the resulting launch config when binding each applicable
override, including phase wildcards and fallback rows.

The plan determines which route views and buffers are consumed. Per-expert
adapters have factors for each resident expert; shared-outer adapters share
the gate/up A and down B factors across experts. Raw views retain token/expert
pairs. Aligned views bucket and pad pairs for grouped kernels. Shared-token
plans instead group one row per token. Route construction must not create
views the selected stages do not need.

Runtime orchestration remains in `srt/lora`: MoE plans, runner and base-GEMM
providers under `srt/lora/moe`, the shared workspace in `srt/lora/workspace.py`.
Device kernels live in `kernels/ops/lora/common` for
shared routing/A/B operations and `kernels/ops/lora/moe` for MoE stages and
CuTeDSL kernels. Existing upstream LoRA registry and dense token kernels keep
their paths.

## Tuning and evidence

Search bounded launch tiles while retaining plan families and base-GEMM
configurations. Whole-runner fixture timings are not model TPS. Base-GEMM
tables have a separate schema and admission policy.

New production rows need numerical checks, independent locked validation and
model-level target/control measurements on their exact device and affected
selector regions. Do not copy isolated kernel winners into broader rules or
treat aggregate gains as proof that every cell is regression-free.

Historical exploration and measurements remain in Git history; private
campaign paths and retired tools are not part of the public tuning contract.
