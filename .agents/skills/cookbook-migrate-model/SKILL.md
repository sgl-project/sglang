---
name: cookbook-migrate-model
description: Migrate a legacy SGLang cookbook page to the config-driven template; run /cookbook-migrate-model.
disable-model-invocation: true
---

# Cookbook Migrate Model

Convert one legacy cookbook page to the config-driven format faithfully. The legacy page -- its wrapped-legacy generator (`docs/src/snippets/configs/<vendor>/<slug>.jsx`, an IIFE with `// Migrated from legacy ...`, `cells: []`, and `resolveCommand`) and its measured benchmark blocks -- is the **single source of truth**. Transcribe it in place into the cell-based literal; do not modernize or improve it.

**Shared assets (read on demand):**
- `../cookbook-add-model/templates/config.jsx.tmpl`, `page.mdx.tmpl`, `benchmarks.jsx.tmpl`
- [authoring-reference.md](../cookbook-add-model/references/authoring-reference.md) -- config/cells/playground contract + shared rules (strategy mapping, accuracy-degrading flags, benchmarks, rating keys, Community notes, output examples).
- [mintlify-authoring.md](../cookbook-add-model/references/mintlify-authoring.md) -- MDX rules.
- [references/dimension-mapping.md](references/dimension-mapping.md) -- legacy-control -> new-dimension mapping, alias rewrites, per-family strategy sets, and the Qwen3.5 pilot (PR #27848).

Expect the round's per-model inventory (scope, batch order, quirks) in your dispatch prompt or ask the maintainer, and re-verify every dimension against live legacy files before mapping.

## Hard rules (non-negotiable)

1. **Never modernize.** Copy env vars, flags, TP values, docker tags, and version strings verbatim from the legacy page, even if defaults changed. Allowed rewrites are ONLY the five aliases in `references/dimension-mapping.md` Section 2 (`launch_server` -> `sglang serve`, `--model` -> `--model-path`, `--tp-size` -> `--tp`, `--speculative-algo` -> `--speculative-algorithm`, `--expert-parallel-size` -> `--ep`). Apply the deterministic accuracy-degrading flag rule from `authoring-reference.md` (selectable legacy option -> keep cells safe + preserve as Playground axis; baked into legacy default command -> keep verbatim).
2. **Never invent versions or numbers.** Transcribe measured benchmark blocks only when `sglang_version` is a reproducible anchor (release tag, commit hash, or Day-0 PR pin) per `authoring-reference.md`. Drop the entire result (speed and accuracy) for moving refs (`main`, `main (YYYY-MM-DD)`, `0.5.8+`) or cross-model numbers, while keeping `benchmarkCommands`. Pin only docker tags the legacy page pinned (unmapped hw falls back to `:dev`).
3. **Verified policy (strictest tier).** Set `verified: true` ONLY when (a) the legacy page has concrete measured data for that exact 5-dim combo AND (b) the cell's flags equal the measured deployment command modulo `{{HOST_IP}}`/`{{PORT}}`, the five alias rewrites, and stripped parser flags (`--reasoning-parser`/`--tool-call-parser` are Playground-only; note in the benchmarks header if the measured run enabled them). When the measured command diverges from the generator default, the verified cell follows the measured command and the generator default stays as a sibling strategy/cell or tips note. Leave everything else unverified (including seemingly memory-infeasible combos; keep verbatim and flag in the PR body).
4. **Engines are read-only.** Never modify `_deployment.jsx` or `_playground.jsx` in a migration PR. Model-specific controls are config data; titled single-selects that strip a flag family (KV cache dtype, mamba cache strategy) use the generic `flagSelects` axis (`{ id, title, stripPrefixes, options }`). Only an inexpressible new control shape requires a separate prior generic engine PR (`engine-axis.md`).
5. **`github.cookbookModel` required.** Set `<hf-org>/<page-slug>` and never prune the `github` block (otherwise Submit mislabels issues as `deepseek-v4`).
6. **Signal-driven strategies.** Follow the strategy mapping rules in `authoring-reference.md` and `references/dimension-mapping.md` Section 4: never derive latency/throughput tiers from hardware intuition, and never invent recipes to fill chips.

## Workflow (one model = one PR)

### 1. Inventory legacy assets

- Read the wrapped-legacy `options` and `generateCommand` end to end (every radio/checkbox/dynamic control, support matrix, env prefixes, `# Error` pseudo-commands).
- Read the legacy MDX: install docker tags -> `dockerImages`; tips -> Section 2; invocation examples + real outputs -> Section 3; measured benchmark blocks -> deploy command, workload (`dataset`/`isl`/`osl`/`num_prompts`/`concurrency`), P50 TTFT/TPOT, output tok/s, hardware, version string.
- Run an inbound-anchor sweep: `grep -rn "<PageName>" docs/ --include='*.mdx'` (`mint broken-links` skips `#fragments`). Fix referrers or add `<a id="old-anchor" />` shims in the same PR.

### 2. Design the 5-dim mapping

Apply [references/dimension-mapping.md](references/dimension-mapping.md) and the strategy/rating rules in [authoring-reference.md](../cookbook-add-model/references/authoring-reference.md):
- Any toggle that couples other parts of the command (TP, mem) or is labeled with operating-point words (e.g. `dpattention` subtitled Low Latency / High Throughput) becomes `strategies`. Other pure flag toggles become Playground axes (baked into cells if legacy default was ON, except parsers which are Playground-only).
- Every legacy interactive control survives as a dimension or Playground axis (never degraded to tips prose).
- Record a concise **strategy mapping table** for the PR body (grouped by shared legacy signal + one-line rationale) for hardware-owner sign-off.
- Preserve `hw` ids, `pickerId`, `syncHash` (at most one picker per page owns URL hash), page path, and any `## Community notes` section. State in the PR body that moving from legacy dim ids to the 5 cell dims resets recipe ratings.

### 3. Generate config and run equivalence audit

- For >~30 cells, port legacy `generateCommand()` into a throwaway Node script that emits the flat `cells: [...]` literal (no runtime spreads/calls; Mintlify forbids module-scope refs) and applies verified-cell overrides.
- **Independent equivalence audit (required)**: load the original wrapped-legacy config from git (`git show main:<path>`, NOT `HEAD:`), call `config.resolveCommand(sel)` for every combo (hardware keyed as `hw`), and diff token-by-token against the new cells. Allowed deltas: `--host {{HOST_IP}}`/`--port {{PORT}}`, engine-injected multi-node flags, the five alias rewrites, and intentional verified-cell overrides. Include the PASS count and collapsed `<details>` audit script in the PR body.
- Self-check: every cell resolves `modelNames`; no literal `--nnodes`/`--node-rank`/`--dist-init-addr`/`--host`/`--port`; every `{{KEY}}` declared; every `supportedHardware` id has `>= 1` cell.

### 4. Benchmarks file

Follow the benchmark rules in [authoring-reference.md](../cookbook-add-model/references/authoring-reference.md): one entry per measured block (no bare `{match}` stubs), total `(in+out)/GPU` throughput, P50 TTFT/TPOT (or temporary `latencyPercentile: "Mean"`), `num_prompts` in `workload`, required `accuracyLabels` when accuracy data is present, and `notes` for extra context. Omit the benchmarks file/prop when there are zero kept measurements, but keep `benchmarkCommands`.

### 5. Rewrite the MDX

From `page.mdx.tmpl`: preserve original `title` and `modalities`/`use_cases` tags; write a top-level SEO `description` (delete `metatags.description`); set **no `tag: NEW`** and **no `mode:`**. Keep legacy install content + pinned images in the Install accordion, DSv4-style serving-semantics strategy bullets, and fold unique flags from deleted legacy prose deploy commands into Section 2 tips. Delete legacy benchmark prose. Wrap Section 3 runnable code in `<Accordion title="... (Python)">` and verbatim outputs in `<Accordion title="Example Output">`.

### 6. Retire the wrapped generator

Replace the wrapped-legacy config in place so nothing of the wrapper remains. Verify `grep -n "resolveCommand\|generateCommand\|Migrated from legacy" <config>` returns nothing. Add `Playground` (and `benchmarks` if present) imports to the MDX. Site wiring (`docs.json`, vendor card, logo) needs no changes.

### 7. Validate

- `grep -rn '__[A-Z_]*__' <changed files>` returns nothing.
- `node docs/scripts/check_cookbook_configs.mjs` and `cd docs && mint validate && mint broken-links` (note any pre-existing breaks on `main` in the PR body).
- `mint dev` browser smoke: initial selection = verified cell (green badge); multi-node trio + hints; AMD env prefixes; Docker mode pinned images + `--env`; unavailable combos grey out; benchmark values; no parser flags in Deploy commands; Playground parser toggles add flags (green) and spec toggles strike baked flags (red); Submit prefills `cookbookModel`. **Probe pitfall**: drive at most one programmatic click per evaluation and wait for React to settle.
- Token-level equivalence audit from Step 3 passes.

### 8. PR, review, and skill upkeep

- One PR per model. PR body includes: migration framing, verified policy applied, strategy mapping table, equivalence audit PASS count + script, rating-reset note, and any inherited memory-infeasible combos flagged for re-verification. (Fork PRs do not build Mintlify previews; a maintainer can re-push in-repo if needed.)
- Run `/cookbook-review-pr <N>` and resolve findings.
- Feed any newly discovered convention, engine behavior, or pitfall back into this skill.
