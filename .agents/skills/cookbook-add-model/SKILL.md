---
name: cookbook-add-model
description: Add a new model to SGLang Cookbook (Mintlify docs/ JSX/MDX/nav); run /cookbook-add-model.
disable-model-invocation: true
---

# Add a model to the SGLang Cookbook

> Migrating an **existing legacy page** (wrapped-legacy config with `resolveCommand` + `cells: []`, header `// Migrated from legacy ...`)? Use `cookbook-migrate-model` instead -- same target format, but the legacy page (not the user) is the source of truth.

The cookbook is **config-driven**: two shared engines contain no model-specific code -- `docs/src/snippets/_deployment.jsx` (5-dim deploy matrix) and `docs/src/snippets/_playground.jsx` (diff-based override Playground). They sync via URL hash, the `sglang-deploy-sel` custom event, and the `sglang-deploy-env` localStorage key. Adding a model = adding data (`config` + optional `benchmarks`) plus an MDX page; no engine edits.

**Instantiate the model-agnostic template** (do not clone a live cookbook):
- `templates/config.jsx.tmpl` -> `docs/src/snippets/configs/<hf-org>/<model-slug>.jsx`
- `templates/benchmarks.jsx.tmpl` -> `docs/src/snippets/configs/<hf-org>/<model-slug>-benchmarks.jsx` (skip if no numbers)
- `templates/page.mdx.tmpl` -> `docs/cookbook/<category>/<Vendor>/<ModelName>.mdx`

Diffusion pages use `templates/diffusion-page.mdx.tmpl` and `templates/diffusion-config.jsx.tmpl` with [references/diffusion-authoring.md](references/diffusion-authoring.md); omni pages follow their category structure. All categories obey the shared Mintlify, NEW-tag, `docs.json`, and validation rules below.

**Deep references (read on demand):**
- [references/authoring-reference.md](references/authoring-reference.md) -- config/cells/playground/MDX contract + shared cookbook rules (strategy mapping, accuracy-degrading flags, benchmarks, rating keys, ComfyUI, hardware/quant sanity).
- [references/mintlify-authoring.md](references/mintlify-authoring.md) -- MDX rules (forbidden syntax, JSX tables, labeled fences) + invocation-example patterns. Read before Phase 5.
- [references/engine-axis.md](references/engine-axis.md) -- adding a new Playground feature axis (rare engine work).
- [references/vendor-logo.md](references/vendor-logo.md) -- new-vendor provider mark spec (`docs/cards/providers/*` + `provider-marks.jsx`).
- [references/diffusion-authoring.md](references/diffusion-authoring.md) -- opening, tags, command-picker, and feature-overlay contract for diffusion pages.

**Interactive, multi-step workflow. Collect inputs incrementally -- do not ask for everything upfront.**

## Phase 1 -- Collect inputs

1. **Model card**: fetch the HuggingFace page and extract description, param count, architecture, context length, and **license** (ask the user if private).
2. **Variants and quantizations**: keep variants (size/mode) separate from quantizations (BF16/FP8/FP4); default to BF16 when a full-precision repo exists.
3. **Tested hardware and parallelism**: list only tested platforms (unlisted platforms grey out) and their TP/EP/DP degrees.
4. **Verified launch recipes**: collect full `sglang serve` flags per `(hw * variant * quant * strategy * nodes)` combo for `cells[]` (rewrite any `python -m sglang.launch_server` to `sglang serve`).
5. **sglang version / image tag**: ask which build ran the recipes and benchmarks (release tag like `0.5.x`, commit/PR, or nightly); never guess. Default unmapped images to `lmsysorg/sglang-nightly:dev`.
6. **Pre-flight duplicate check**: `gh pr list --repo sgl-project/sglang --search "<model>"`.

**Shared `HARDWARE_CATALOG` in `_deployment.jsx`** (add unlisted GPUs like RTX PRO 6000 or GH200 to `config.hardware` as `{id, label, vram, vendor}` instead of editing the engine):

| Platform | Vendor | VRAM | Docker image |
|---|---|---|---|
| H100 / H200 / B200 | NVIDIA | 80GB / 141GB / 192GB | `lmsysorg/sglang:<ver>` |
| B300 / GB200 / GB300 | NVIDIA | 288GB / 192GB / 288GB | `lmsysorg/sglang:<ver>` (or `-cu130` when required) |
| DGX Spark | NVIDIA | 128GB (unified) | `lmsysorg/sglang:<ver>` (needs CUDA 13 build) |
| MI300X / MI325X | AMD | 192GB / 256GB | `lmsysorg/sglang-rocm:<ver>-rocm720-mi30x` |
| MI350X / MI355X | AMD | 288GB / 288GB | `lmsysorg/sglang-rocm:<ver>-rocm720-mi35x` |

Platform heuristics (see [references/authoring-reference.md](references/authoring-reference.md) for TP/quant sizing): Blackwell may need `--attention-backend trtllm_mha`; AMD typically needs `--attention-backend triton` + `SGLANG_USE_AITER=1` / `SGLANG_ROCM_FUSED_DECODE_MLA=0` (verify AITER TP constraints such as `heads_per_gpu % 16 == 0`); MoE EP uses `--tp 8 --ep 8` on 8-GPU NVIDIA, `EP = TP` on AMD, and omits `--ep` on small NVIDIA (`TP <= 4`) unless benchmarked.

## Phase 2 -- Instantiate the template

For diffusion models, use `templates/diffusion-page.mdx.tmpl` + `templates/diffusion-config.jsx.tmpl` per [references/diffusion-authoring.md](references/diffusion-authoring.md): put the compact install command and builder in Section 1 Quick start; state capability range, strongest differentiator, when to choose it, and at least one real boundary in the first two paragraphs of Section 2; put orthogonal runtime features in `scope: "serve"` or `scope: "request"`; and end with `## <n>. Run in ComfyUI` rendering `<ComfyUISupport model="<key>" />` per the ComfyUI rule in [references/authoring-reference.md](references/authoring-reference.md).

1. **Copy** the template files to target paths (`configs/<hf-org>/` uses HuggingFace org; `cookbook/<category>/<Vendor>/` uses display vendor).
2. **Replace every `__TOKEN__`** (`__MODEL_DISPLAY__`, `__MODEL_SLUG__`, `__HF_ORG__`, `__HF_REPO__`, `__REASONING_PARSER__`, `__TOOLCALL_PARSER__`, `__ONE_LINER__`) and verify: `grep -rn '__[A-Z_]*__' <new files>`.
3. **Prune** unsupported entries (delete, do not stub) per [references/authoring-reference.md](references/authoring-reference.md): drop untested `supportedHardware` + EXAMPLE cells (remove `mi*` if no AMD recipe), prune inapplicable `playgroundFeatures` axes (`megamoe`/`megamoeQuant` on non-Blackwell-MoE, `hisparse` on non-DSA, `pdDisagg`/`router`, `parsers`), and collapse `variants` to single `default` if unused.
4. **Fill `cells[]`**, `modelNames`, `dockerImages` (keyed by `hw|variant|quant` -> `variant|quant` -> `hw|quant|strategy` -> `hw|quant` -> `hw`, never a guessed release), `multiNodeHints` (only for fabric-specific hw like `gb200`), and `github.cookbookModel`. Follow the strategy, accuracy-degrading flag, and parser-free cell rules in [references/authoring-reference.md](references/authoring-reference.md).

### Site wiring (do all)

- **`docs/docs.json`**: insert `cookbook/<category>/<Vendor>/<Model>` (no `.mdx`) at the **top** of that vendor's `pages` under Cookbook -> `<category>` -> `<Vendor>`.
- **Browse tags**: set output `modalities`, curated `use_cases`, and verified `capabilities` (`moe`, `reasoning`, `tool-calling`, `vlm`, `mllm`, `dllm`) in frontmatter; reserve `highlights` for non-clickable details. Note autoregressive-only recipes in `description` for `dllm` models.
- **NEW-tag hygiene**: keep `tag: NEW` on the new page and strip it from siblings; verify `grep -rn 'tag: NEW' docs/cookbook/<category>/<Vendor>/` returns at most one result.
- **Category overviews** (`docs/cookbook/autoregressive/intro.mdx`, `docs/cookbook/diffusion/intro.mdx`): both render `<ModelDirectory>` from the generated model index; do not add a manual `<Card>` to either overview. If the vendor is **new**, add its transparent mark under `docs/cards/providers/` and register it in `docs/src/snippets/cookbook/provider-marks.jsx` per [references/vendor-logo.md](references/vendor-logo.md) (track PNGs with `git add -f`, since `*.png` is gitignored repo-wide). Never invent or copy a logo.

## Phase 3 -- Validate

```bash
node docs/scripts/gen_cookbook_model_index.mjs        # exits 1 if it updated files
node docs/scripts/gen_cookbook_model_index.mjs --check
node docs/scripts/check_cookbook_configs.mjs
cd docs && mint validate && mint broken-links
```

Preview with `cd docs && mint dev` at `http://localhost:3000/cookbook/<category>/<Vendor>/<Model>` and spot-check: cell commands, URL-hash persistence across reload, live Deploy -> Playground sync, axis diffs, Docker mode images, multi-node hints + `--nnodes N`, cURL model resolution, NEW-tag hygiene, and category overview listing.

**Day-0**: if the model PR is not on `main` yet, add the model to `BRANCH_ONLY_CLI_MODES` in `test/registered/unit/cli/test_guide.py` (the model PR removes it).

## Phase 4 -- Interactive testing

After the user runs each cell and shares results:
- Mark tested `cells[]` entries `verified: true` (absent = yellow unverified badge).
- Populate `<model>-benchmarks.jsx` per the benchmark rules in [references/authoring-reference.md](references/authoring-reference.md) (reproducible `sglang_version`, total `(in+out)/GPU` throughput, `accuracyLabels`, `defaultAccuracy`). Leave unmeasured cells as bare `match` stubs or omit them.

## Phase 5 -- Prose and config tips

Read [references/mintlify-authoring.md](references/mintlify-authoring.md) first. Rewrite the MDX prose from the HF card and user notes:
- Section 1 Model Introduction (description, links, params, license, JSX variants table).
- Section 2 Configuration Tips (hw-specific tuning and caveats; maintain doc/config parity).
- Section 3 Advanced Usage (keep only applicable sections; match the reasoning example to the parser's output shape; wrap every runnable example in `<Accordion title="... (Python)">` followed by `<Accordion title="Example Output">` with real verbatim output -- never inline `**Output Example:**` headings).

For diffusion pages, follow [references/diffusion-authoring.md](references/diffusion-authoring.md) and rerun `node docs/scripts/check_cookbook_configs.mjs`.

## Phase 6 -- Review and git workflow

Run `/cookbook-review-pr <PR number>` after opening the PR. Always branch (never commit to `main` directly):

```bash
git checkout -b add-<model>-cookbook
git add docs/src/snippets/configs/<hf-org>/<slug>.jsx \
        docs/src/snippets/configs/<hf-org>/<slug>-benchmarks.jsx \
        docs/cookbook/<category>/<Vendor>/<Model>.mdx \
        docs/src/snippets/cookbook/model-index.jsx \
        docs/docs.json
# For a new vendor, also stage docs/src/snippets/cookbook/provider-marks.jsx (and git add -f new provider mark PNGs under docs/cards/providers/).
git commit -m "Add <Display-Name> cookbook"
git push -u origin add-<model>-cookbook
gh pr create --title "[Doc] cookbook: Add <Display-Name> cookbook" --body "..."
```
