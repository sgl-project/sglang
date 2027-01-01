---
name: cookbook-review-pr
description: Review a PR against the SGLang Cookbook (Mintlify docs/) checklist; run /cookbook-review-pr.
disable-model-invocation: true
---

# Cookbook Review PR

Fetch the PR diff, run every checklist item below, and report per-file verdicts plus an overall recommendation. Cookbook pages are **config-driven**: shared engines (`_deployment.jsx`, `_playground.jsx`) contain no model-specific code; each model contributes data (`config` + optional `benchmarks`) under `docs/src/snippets/configs/<vendor>/` plus an MDX page.

Defer detailed schemas and shared rules to:
- [authoring-reference.md](../cookbook-add-model/references/authoring-reference.md) -- config/cells/playground contract + shared rules (strategy mapping, accuracy-degrading flags, benchmarks, rating keys, ComfyUI, hardware/quant sanity).
- [mintlify-authoring.md](../cookbook-add-model/references/mintlify-authoring.md) -- Mintlify MDX syntax, JSX tables, frontmatter, and Section 3 invocation rules.
- [engine-axis.md](../cookbook-add-model/references/engine-axis.md) -- review checklist when an engine PR adds a new generic Playground axis.

## Usage and steps

Run `/cookbook-review-pr <PR number>`:
1. `gh pr view <N> --repo sgl-project/sglang --json title,body,files,author,baseRefName,headRefName,commits,reviews`
2. `gh pr diff <N> --repo sgl-project/sglang`
3. `gh pr list --repo sgl-project/sglang --state open --search "<model name>"` (duplicate check)
4. Run checklist items 1-11 against the diff.
5. Output per-file verdicts + overall recommendation.

## Checklist

### 1. File hygiene
- Allowed paths: `docs/src/snippets/configs/<vendor>/*.jsx`, `docs/cookbook/**/*.mdx`, `docs/docs.json`, `docs/src/snippets/cookbook/model-index.jsx` (generated), `docs/src/snippets/cookbook/provider-marks.jsx` and `docs/cards/providers/*` (new vendor only). Flag stray files (`settings.local.json`, lockfiles, IDE configs) and unrelated commits.
- Pages must be `.mdx` (not `.md`) with trailing newlines.
- **Engines untouched**: `_deployment.jsx` / `_playground.jsx` must not change in a model-add or migration PR; review generic axis PRs against `engine-axis.md`.

### 2. Config quality
- `export const config` is self-contained (plain `{ ... }` literal for new autoregressive models, or self-contained IIFE for `commandBuilder` / wrapped-legacy configs) with no module-scope references or `!(x in y)` (use `obj.key === undefined`).
- **Wrapped-legacy configs** (`resolveCommand` + `cells: []`, `// Migrated from legacy ...`): flag `resolveCommand` on any new model page. On existing wrapped-legacy pages, skip cell-keyed checks in Section 2 and all of Section 3; verify any edit to `generateCommand`/`options` is explained in the PR body and no id was silently renamed.
- `supportedHardware` is a subset of `HARDWARE_CATALOG` union `config.hardware` (unlisted model-specific GPUs go in `config.hardware`, not the engine catalog, unless justified as shared). Every id has `>= 1` cell or is a deliberate greyed "coming soon"; AMD is pruned or kept intentionally.
- `placeholders` declares every `{{KEY}}`; `modelNames` covers every cell; `dockerImages` covers every hw with cells (more specific keys like `hw|quant` are valid).
- `multiNodeHints` appears only for fabric-specific hw (e.g. `gb200`) and is mode-agnostic (`docker run` flags belong in `multiNodeDockerFlags`).
- `github.cookbookModel` is set to `<hf-org>/<model-slug>` (missing block mislabels submissions as `deepseek-v4`).
- `playgroundFeatures` is opt-out: general axes (`attention`, `moe` for MoE, `parsers`, `speculative`, `pdDisagg`, `hicache`) ship by default unless genuinely inapplicable; model-specific axes (`megamoe`/`megamoeQuant` gated by `requiresHw`, `hisparse` for DSA) only where applicable; inapplicable sub-knobs use `disable` + `disableReason`; no empty stubs.
- No leftover `__TOKEN__` placeholders (`grep -rn '__[A-Z_]*__'`).
- Verify **strategy mapping** and **ratingKey / Community notes** rules in `authoring-reference.md` (flag model-specific strategy ids, no-slant recipes under `low-latency`/`high-throughput`, inverted spec mapping without maintainer sign-off, unnoted id/path renames that reset ratings or orphan Community notes).

### 3. Cells / 5-dim matrix (skip for wrapped-legacy configs)
- Every `match` has exact 5 keys (`hw`, `variant`, `quant`, `strategy`, `nodes`); `env`/`flags` are flat literals (no shared `commonFlags`).
- No literal `--nnodes`/`--node-rank`/`--dist-init-addr`, no literal `--host`/`--port` (use `{{HOST_IP}}`/`{{PORT}}`), and no `--reasoning-parser`/`--tool-call-parser` in cells (Playground-only).
- Flag **accuracy-degrading flags** in cells (runtime quant below checkpoint, lossy `--kv-cache-dtype`) unless explicit maintainer sign-off is recorded (see `authoring-reference.md`).
- **Diffusion `commandBuilder` minimalism**: flag redundant CLI/platform/model default-equal flags (`--num-gpus 1`, `--tp-size 1`, `--ulysses-degree 1`, `--ring-degree 1`, `--sp-degree 1`, `--kv-gather-degree 1`, `--performance-mode auto`, `--warmup-mode server`, `--encoder-parallel auto`, `--backend sglang`, literal `--host 127.0.0.1` / `--port 30000`, default `--attention-backend` such as `aiter` on ROCm, redundant `--use-fsdp-inference false` / `--enable-torch-compile false`) and non-runnable `--model-path "$MODEL_PATH"` placeholders (require direct `--model-path <hf-org>/<repo>` per `diffusion-authoring.md`).
- Flag order: `--model-path` first (optional `--trust-remote-code` before it), then parallelism, MoE, tuning, `--host`/`--port` last.
- Verify **TP/memory** and **quantization** sanity (NVFP4 Blackwell-only; AMD FP4 only with verified MXFP4 checkpoint) per `authoring-reference.md`.

### 4. Benchmarks
Verify every benchmark rule in `authoring-reference.md`:
- Every `benchmarks[]` `match` corresponds to a real cell and a quantization the model actually ships.
- `accuracyLabels` is present whenever accuracy data exists, covers all `defaultAccuracy` / per-cell `accuracy` / `benchmarkCommands.accuracy` keys, and uses a consistent eval harness per column (or explicit per-entry note).
- `benchmarkCommands.speed` uses `python3 -m sglang.benchmark.server_traffic` with `--flush-cache`.
- `sglang_version` is a reproducible build anchor (no placeholder `0.0.0`, no moving refs, no cross-model numbers).
- `latencyPercentile` matches TTFT/TPOT (`entry -> config -> "P50"`), and `tokens_per_sec_per_gpu` is total `(in+out)/GPU` (flag output-only values).

### 5. Doc <-> config parity and diffusion ComfyUI section
- **Doc/config parity (top finding)**: every `sglang serve` command in MDX prose must match the corresponding cell emitted by the engine (same flags, same order).
- **ComfyUI (diffusion pages)**: page ends with `## <n>. Run in ComfyUI` rendering `<ComfyUISupport model="<key>" />` with a verified key per `authoring-reference.md`; flag inline ComfyUI support prose or unbacked model-specific keys.

### 6. Commands and ports
- Launch uses `sglang serve` (flag `python -m sglang.launch_server` / `python3 -m sglang.launch_server`).
- Diffusion `commandBuilder` commands must be directly runnable with `--model-path <hf-org>/<repo>` (flag `"$MODEL_PATH"` placeholders) and must not emit CLI-default flags (`--num-gpus 1`, `--tp-size 1`, `--ulysses-degree 1`, `--ring-degree 1`, `--sp-degree 1`, `--kv-gather-degree 1`, `--performance-mode auto`, `--warmup-mode server`, `--encoder-parallel auto`, literal `--host 127.0.0.1` / `--port 30000`).
- Port `30000` consistently across launch, curl, client `base_url`, and bench (flag `8000` or mismatches).

### 7. Frontmatter and widget wiring
- Top-level `title:` and `description:` (no `metatags.description`); no `mode: wide` on model pages (preserves right-hand ToC; `mode: wide` is only for category `intro.mdx`).
- Verify `modalities`, `use_cases`, `capabilities`, and `highlights` against the recipe, and run `node docs/scripts/gen_cookbook_model_index.mjs --check`.
- `tag: NEW` only on genuine new launches, with at most one per `<category>/<Vendor>/` (`grep -RlE "^tag: NEW" docs/cookbook/`).
- MDX imports `Deployment` and `Playground` from `/src/snippets/...`; headings slug to `deployment` (or `deploy`) and `playground` (no numbered prefixes).

### 8. Navigation and homepage
- New page added to `docs/docs.json` under the right vendor group (root-relative, no `.mdx`).
- Category overviews (`docs/cookbook/autoregressive/intro.mdx`, `docs/cookbook/diffusion/intro.mdx`) render from `model-index.jsx` and `provider-marks.jsx`. New vendors register their transparent mark in `docs/src/snippets/cookbook/provider-marks.jsx` with artwork under `docs/cards/providers/` (track PNGs via `git add -f` since `*.png` is gitignored repo-wide). Do not edit `docs/cookbook/intro.mdx` for individual model adds.

### 9. Links, factual accuracy, and Mintlify MDX
- HF URLs resolve, license matches HF, Docker images use `lmsysorg/sglang` (no `sgl-project-dev`, real tags), no Google Drive images, shell placeholders use `export VAR=<value>` (not `${VAR}`).
- Internal links are root-relative without `.md`/`.mdx` or `../`; `docs.sglang.io` is canonical.
- Parser IDs exist in `reasoning_parser.py` / `function_call_parser.py` (`auto` only when `template_detection.py` matches the model's chat template).
- Enforce `mintlify-authoring.md`: no Docusaurus `:::`, `@site`/`@theme`, GitHub alerts, Markdown pipe tables (use JSX `<table>`), inline `<details>`, or `<CardGroup>`/`<Card>` on model pages; labeled code fences (4 backticks when nested); Section 3 runnable examples in `<Accordion>` + `<Accordion title="Example Output">` (flag bare blocks and `**Output Example:**`); reasoning example matches parser output shape; no hardcoded sampling params (`temperature`/`top_p`) in sample code.

### 10. Scope and duplicate PRs
- Changes match the PR title (flag global changes hidden behind a platform-specific title; unmentioned side-fixes belong in the PR body).
- Flag overlapping open PRs for the same model (compare completeness, note `docs.json` / provider-mark merge conflicts, flag superseded older PRs).

### 11. Build, reviewer feedback, and prose
- Run `node docs/scripts/check_cookbook_configs.mjs` and `cd docs && mint validate && mint broken-links` (`mint dev` optional).
- Check `gh api repos/sgl-project/sglang/pulls/<N>/comments` for unaddressed prior reviewer requests.
- Check added/changed prose for typos and grammar; report exact wrong text + correction.

## Output

Per file:
- `PASS`
- `ISSUE: <what>`
- `BLOCK: <what>`

Overall: **APPROVE** / **REQUEST CHANGES** / **BLOCKED**
