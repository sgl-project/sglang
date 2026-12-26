# Cookbook config reference (fields · cells · playground · MDX)

Loaded on demand by the `cookbook-add-model` skill. This is the field-by-field
contract for when the clone needs more than a rename. The two engine files are
the canonical specs — read their headers first:

- [`_deployment.jsx`](../../../../docs/src/snippets/_deployment.jsx) — the matrix widget; its header lists every config field. Dimensions are the legacy fixed five by default, or config-declared via `matchDims` / `overlayDims` (§2.1b).
- [`_playground.jsx`](../../../../docs/src/snippets/_playground.jsx) — the diff-based override widget; lists the `playgroundFeatures` axes + the `AXIS_HANDLERS` interface.

Engine extension (adding a new playground axis) lives in [engine-axis.md](engine-axis.md).

---

## 2.1 Create the config file

**Path**: `docs/src/snippets/configs/<vendor>/<model>.jsx`. The vendor folder is
the HuggingFace org (`deepseek-ai`, `Qwen`, `moonshotai`, ...); the file
name is a short hyphenated model id (`deepseek-v4`, `qwen3.5`, ...).

**Shape**: write a single `export const config = { ... }` literal. Mintlify
re-evaluates this export at hydration time with module-level identifiers out
of scope, so anything that reads a module-level name (a helper call, a
spread, a fragment ref) crashes with `ReferenceError`. A self-contained IIFE
does hydrate — the `commandBuilder` configs and the wrapped-legacy configs
are written that way — but a new model config has no use for one. Never give
a new config `resolveCommand`: that field exists only for pages carried over
from the retired per-model pickers (see the `cookbook-migrate-model` skill).

**Required fields** (engine reads these — see the `_deployment.jsx` header for
the full contract):

| Field | Type | Purpose |
|---|---|---|
| `modelName` | string | Display label only. Not used for HF slug — see `modelNames`. |
| `supportedHardware` | `string[]` | Which hw ids appear in the catalog. Subset of `HARDWARE_CATALOG` (in `_deployment.jsx`) ∪ `config.hardware`. Listing an id makes its button appear; if no cell uses it, the engine greys it out automatically. |
| `hardware` | `{id,label,vram,vendor}[]` | Optional. GPUs the shared `HARDWARE_CATALOG` doesn't carry (workstation / desktop / future chips, e.g. RTX PRO 6000). The engine merges these into the catalog, so a model-specific GPU is config data — **no engine-catalog edit**. Also add the id to `supportedHardware`. A catalog entry (shared or per-model) may add `multiNodeDockerFlags: string[]` — `docker run` flags the platform's multi-node fabric needs, emitted into the Docker command for multi-node cells only (e.g. DGX Spark's ConnectX-7 RDMA: `--ulimit memlock=-1:-1 --cap-add IPC_LOCK --device /dev/infiniband`). Platform-invariant, so it lives on the hardware entry, not in each model's config. |
| `variants` | `{id, label, subtitle?}[]` | 2nd-dim option list. Use `default` / single-element if the model has no variant axis. |
| `quantizations` | `{id, label}[]` | 3rd-dim option list. |
| `strategies` | `{id, label}[]` | 4th-dim option list. Canonical ids: `low-latency` / `balanced` / `high-throughput` (never model-specific ids like `mtp`). **The count follows the page's operating points**: one recipe → a single `balanced`; two → `low-latency` + `high-throughput`; three → the full trio (the ideal). Tiers apply per (hw × variant × quant) combination — a single-recipe combination parks under its semantically honest tier (clear slant → that tier, e.g. DSv4's RTX 6000 → `low-latency`; no slant → `balanced`, e.g. Qwen3.5's Xeon); the page's list is the union and the engine greys unused chips per selection. Never invent a recipe just to fill chips. When two recipes differ by MTP / speculative decoding, the assignment is deterministic: spec ON → `low-latency`, spec OFF → `high-throughput` (at saturation the draft+verify overhead outweighs the speedup — same reason DSv4's high-throughput recipes disable MTP). The recurring markers in the other direction: dp-attention ON (MLA-attention models) and EP / DP+EP ON (MoE models) → `high-throughput`. |
| `nodesOptions` | `{id, label}[]` | 5th-dim option list. The `id` MUST be `single` or `multi-N` — the engine parses N from the id for `--nnodes`. |
| `cells` | `{match, verified?, verificationStatus?, nnodes?, env, flags}[]` | One per supported (hw × match-dim) combination. See §2.2. `nnodes` supplies the node count when the config declares no `nodes` dim (default 1). |
| `modelNames` | `{[key]: string}` | HF slug lookup. Keys are either `hw\|variant\|quant` (most specific) or `variant\|quant` (fallback). |
| `placeholders` | `{[key]: {target, label, default?}}` | `{{KEY}}` interpolation map for command + curl. `target` is `'command'` or `'curl'`. Editable through the Env modal. |
| `curl` | string | cURL template. Uses `{{MODEL_NAME}}` + placeholder keys. |

**Optional fields**:

| Field | Type | Purpose |
|---|---|---|
| `multiNodeHints` | `{[hwId]: string[]}` | Lines prepended as `# ...` comments to multi-node commands (env-var hints). Per-hw, and only for hw whose **cluster fabric needs manual NIC config** (e.g. `gb200` NVL72/MNNVL → NVSHMEM/Gloo hints). NOT every multi-N hw needs an entry — standard-IB DeepEP (h200) auto-detects the HCA, and Marlin multi-node (h100) uses no DeepEP/NVSHMEM at all. Hints render above **both** run modes, so keep them mode-agnostic: `docker run` flags belong in the hardware entry's `multiNodeDockerFlags` (above), which the engine puts in the command itself. |
| `dockerImages` | `{[key]: string}` | Image for `docker run` framing, keyed by `hw\|variant\|quant` (most specific), then `variant\|quant`, `hw\|quant\|strategy`, `hw\|quant`, `hw`. Key by plain `hw` unless a subset needs a different image: `hw\|quant` when one quant on a shared GPU needs its own build (e.g. an NVFP4 dev build on b300/gb300 while FP8/BF16 stay on the release image); the `variant` keys when one checkpoint needs its own build (e.g. a preview image for a not-yet-released variant); the `strategy` key when one tier needs one (e.g. a spec-decoding preview). **Ask the user which sglang build the recipes ran on; don't guess a supporting release.** Falls back to `lmsysorg/sglang-nightly:dev` if missing — also the sensible default when unsure. |
| `playgroundFeatures` | `{[axisId]: {...}}` | Opts into the Playground widget. See §2.3. |
| `benchmarkCommands` | `{speed: string, accuracy: {[accKey]: string \| {[variant]: string}}, numPromptsByConc?: {[c]: number}}` | Powers the benchmark card's **"⚡ Reproduce"** modal. `speed` is ONE `server_traffic` template; the engine fills `{{DATASET}}`/`{{ISL}}`/`{{OSL}}` from each cell's `speed[].workload`, the chip-picked `{{MAX_CONCURRENCY}}`, and `{{NUM_PROMPTS}}` (resolved `workload.num_prompts ?? numPromptsByConc[c] ?? max(c*2, 200)`). `accuracy` maps an accuracy field (e.g. `gsm8k_pct`) to a per-eval template — a string, OR a `{flash, pro, …}` object keyed by variant when the command differs per variant (e.g. GPQA/AIME `--max-tokens`). The modal renders a chip per eval (one command area, like Speed). Both also use `{{MODEL_NAME}}` + `{{CURL_HOST}}`/`{{CURL_PORT}}` like `curl`. `speed` should carry `--flush-cache` (server_traffic's `random` prompts are deterministic — warm reruns hit the radix cache and inflate throughput; measure cache-cold). Optional; the button only appears when this AND `benchmarks` are present. |
| `defaultAccuracy` | `{[variant]: {[accKey]: number}}` | Model-level accuracy applied to **every** cell of a variant (e.g. GPQA Diamond / AIME25 — hardware-independent). Merged UNDER each cell's measured `accuracy` (a per-cell value wins), so you set a variant's score once instead of copying it onto every benchmark entry. Keys must match `accuracyLabels` (below) + `benchmarkCommands.accuracy`. |
| `accuracyLabels` | `[key, label, unit][]` | The eval set rendered in the benchmark card and the "⚡ Reproduce" modal — **the engine ships no default**, every config declares its own (e.g. DSv4: GPQA/AIME25/GSM8K; Qwen3.5: GSM8K/MMMU). Required whenever the benchmarks carry accuracy data; without it the accuracy rows silently don't render. Every key used in `benchmarks[].accuracy`, `defaultAccuracy`, and `benchmarkCommands.accuracy` must appear here. |
| `latencyPercentile` | `"Mean" \| "P50"` | Optional, **temporary**; the percentile the benchmark TTFT/TPOT values are. **Default `"P50"`** — the card renders `TTFT (<pct>)` / `TPOT (<pct>)`. Set `"Mean"` only for legacy data recorded as Mean (being re-measured to P50). A benchmarks entry may carry its own `latencyPercentile` to override the page value per cell (entry → config → `"P50"`). `tokens_per_sec_per_gpu` is stored as **total (in+out)/GPU** = `output tok/s/GPU × (isl+osl)/osl`, shown by the card as-is. |
| `github` | `{owner?, repo?, issueTemplate?, cookbookModel?}` | Overrides for the "Submit verified cell" CTA in the playground. Defaults: `sgl-project/sglang` + `3-playground-verified-cell.yml` + `"deepseek-ai/deepseek-v4"`. Set `cookbookModel` to the model's HF id (`<hf-org>/<model-slug>`); it prefills the issue template's free-form `model` input when the issue opens. **Don't prune this block** — without it the engine falls back to `deepseek-ai/deepseek-v4` and submissions from your page get mislabeled. |
| `ratings` | `false` | Optional. Hides the per-recipe 👍/👎 row under the command (on by default; always off for `commandBuilder` pages and redirect cells). Set it only for a page whose recipes should not collect feedback. |

## 2.1b Custom dimensions (`matchDims` / `overlayDims`)

The legacy shape above is a fixed five dimensions. A model whose axes don't fit
(no variant axis, a deployment-shape axis, an orthogonal feature toggle) declares
its own instead. Declaring `matchDims` replaces `variants`/`quantizations`/
`strategies`/`nodesOptions` wholesale; omitting it keeps the legacy behaviour, so
existing pages need no change.

| Field | Shape | Notes |
|---|---|---|
| `matchDims` | `{id, title, options}[]` | Rows that key the cell lookup. `hw` is always the implicit first dim, so cells match on (hw × these ids). Order is priority: lower rows adapt to higher ones. |
| `overlayDims` | `{id, title, default?, showWhen?, options}[]` | Rows that do NOT key the lookup — the picked option layers onto whichever cell matched. Use this for a knob that is orthogonal to the grid (speculative decoding, hierarchical cache): as a match dim it would multiply the cell count, as an overlay it costs nothing. |

Option shape, both kinds:

| Key | Meaning |
|---|---|
| `id`, `label` | as usual |
| `showWhen(sel)` | option is hidden unless the predicate accepts the current selection — this is how one row shows a different option set per mode |
| `disabled`, `disableReason` | `true` or a predicate over the selection; greys the option out and supplies the tooltip. Use it for a combination the server rejects, so the reader learns why instead of hitting a startup error |

Overlay options additionally take `flags`, `env` and `hints` — each a literal array
or a function of the whole selection (so an "auto" value can resolve against another
row). `hints` render as `# ...` comment lines above the command, for setup the
launch line cannot express on its own.

`_playground.jsx` sees the overlay dims in its `base`, so a playground axis can gate
on them with its own `showWhen(base)` — an axis whose feature the Deploy panel never
switched on is not rendered at all. Changing the Deploy selection resets every
playground axis back to inherit-from-base.

Overlay dims do not key the cell lookup, but they **do** key the recipe ratings:
a recipe is the page path plus `hw`, every match dim and every overlay dim whose
pick applies, i.e. its row is showing and the pick is not disabled (`ratingKey`
in `_deployment.jsx`, same test as `overlayPick`), so a speculative-decoding
overlay's on and off states are rated apart. See *Ids are rating keys* under
Pitfalls.

> The overlay resolution rule is written in BOTH engines (snippets can't import each
> other); each copy is marked `MIRROR`. Change both or neither, or the Deploy command
> and the playground base silently disagree.

## 2.2 Author the matrix (`cells[]`)

Each cell describes one verified (or auto-estimated) launch recipe.

```js
{
  match: { hw: "b200", variant: "flash", quant: "fp4",
           strategy: "low-latency", nodes: "single" },
  verified: true,                  // green "Verified" badge; absence = yellow
  env: [
    "SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=1024",
  ],
  flags: [
    "--trust-remote-code",
    "--model-path {{MODEL_NAME}}", // {{MODEL_NAME}} resolves from modelNames
    "--tp 4",
    "--moe-runner-backend flashinfer_mxfp4",
    "--host {{HOST_IP}}",
    "--port {{PORT}}",
  ],
},
```

**Rules**:

- `match` MUST contain exactly the 5 keys: `hw`, `variant`, `quant`,
  `strategy`, `nodes`. The engine looks up cells by tuple equality.
- `verified` is the badge baseline (`true` → green **Verified**, absent →
  yellow **Not Verified**). `verificationStatus` overrides it with a third
  state — `"verified" | "in-progress" | "unverified"` — for a recipe whose
  verification round is OPEN rather than absent. It may also be a FUNCTION of
  the selection, which is how a cell reports a per-pick state: e.g.
  `verificationStatus: (sel) => sel.spec === "dflash" ? "in-progress" :
  "verified"` marks one speculative option as still being validated while the
  cell's other picks stay Verified. An unrecognized string falls back to
  `unverified`, so a typo can never render as a green badge — and
  `check_cookbook_configs.mjs` probes the function over every reachable
  selection, so a typo or a crash fails the check instead of reaching the page.
- `env` and `flags` are FLAT literals. The engine does NOT expand
  fragments, aliases, or templates — it consumes them verbatim
  (only `{{PLACEHOLDER}}` substitutions happen at render time).
- DO NOT include `--nnodes` / `--node-rank` / `--dist-init-addr` in
  `cell.flags` for multi-node cells. The renderer injects them
  automatically from `match.nodes` (`multi-N` → N nodes).
- DO NOT include `--host` / `--port` literally — use `{{HOST_IP}}` /
  `{{PORT}}` placeholders so users can override through the Env modal.
- Order flags as: `--model-path` first (after any `--trust-remote-code`),
  then parallelism (`--tp`, `--attn-dp-size`), then MoE
  flags, then tuning knobs, with `--host` / `--port` last. The playground
  engine assumes this ordering when inserting overrides (its anchors target
  `--model-path` / `--tp` / etc., and inserts before the `--host` tail).
- Accuracy-degrading flags don't belong in cells by default: a cell's
  output quality should be exactly what its quantization chip declares.
  Runtime quant below the checkpoint's precision (e.g. MegaMoE **W4A4** —
  DSv4 gates it behind the Playground's `megamoeQuant` opt-in) and lossy
  KV-cache dtypes (`--kv-cache-dtype fp8_e4m3` over a higher-precision-KV
  checkpoint) default to Playground opt-ins or §2-tips material. If the
  model's recipe genuinely needs one in a cell, **flag it to the user and
  get explicit confirmation** — never ship it silently. (Migrations are the
  sanctioned exception: a flag baked into the legacy recipe's default
  command keeps verbatim — see the migrate skill.)

**Cells are denormalized on purpose** — common flags repeat across cells.
This makes each cell self-contained and easy to verify. When sweeping a
common change, edit every cell.

**Avoid premature cells**: only add a cell for a (hw × variant × quant ×
strategy × nodes) combination if you have a recipe that has been tested or
at least sanity-checked. The engine greys out un-listed combinations
automatically.

## 2.3 Configure `playgroundFeatures` (optional)

The Playground is **opt-out, not opt-in**: every cookbook ships the general
axes by default — `attention` (TP/CP/DP-Attn), `moe` (backend + EP, for MoE
models), `parsers`, `speculative`, `pdDisagg`, `hicache` — then adds
model-specific axes (e.g. MegaMoE for DeepSeek-V4) and deletes ONLY the axes
this model genuinely cannot use (e.g. `hisparse` on non-DSA models, `moe` on a
pure-dense model). Knobs that don't apply to a subset of variants/hw get
`disable` + `disableReason`, not removal. Recognised axis keys and their
schemas (full reference in the `_playground.jsx` header):

| Axis key | Widget | Use when |
|---|---|---|
| `attention` | TP / CP / DP-Attention sub-knobs (DP-Attention is a single knob: its value is the attention DP size, emitted as `--attn-dp-size N`) | Model exposes parallelism knobs in its cells (§2.2) and you want users to override them. |
| `moe` | Backend select (incl. MegaMoE) + EP knob; picking the MegaMoE backend reveals a Quantization sub-select (W4A8/W4A4) | Model is MoE and supports multiple `--moe-*-backend` choices. For Blackwell MoE kernel-fusion, give the `megamoe` backend option a `requiresHw` (and optional `excludesStrategy`) gate, then add a sibling `megamoeQuant` block (`{stripEnv, options}`): W4A8 = `NUM_MAX` only, W4A4 adds the FP4-activations env vars; both strip the DeepEP dispatch env. |
| `parsers` | Multi-toggle | Model has reasoning / tool-call parsers. |
| `speculative` | Single-select chip group | Model has spec-decoding presets you want to expose. |
| `pdDisagg` | Mode + transfer backend (+ optional per-backend env via `envWhen` hw-gate) + IB device + optional `router{port, command}` | Model supports prefill/decode disaggregation. A `modes[]` entry may carry `flags` / `env` that only that role needs (`prefill`'s `--load-balance-method`, `decode`'s `--disaggregation-decode-polling-interval`, ...); they are emitted only while that role is selected, and a flag whose head the base cell already sets is replaced rather than duplicated. Put role-specific settings here, NOT in the cells — a cell carries one recipe, and the role is a Playground overlay. In `router.command` the ports MUST be `{{PREFILL_PORT}}` / `{{DECODE_PORT}}` / `{{ROUTER_PORT}}`: the engine substitutes them from its own `PD_PORTS` (prefill 30000, decode **30100**), so a literal port silently points the router at something the generated decode command never binds. When a PD role is active and `router` is set, the playground shows the router (`sgl-router`) launch command as a companion block and retargets the cURL modal to `router.port`. |
| `hicache` | Enable + storage + write policy | Model is large enough that hierarchical KV cache matters. |
| `hisparse` | Enable + host-ratio select; whole card gated on the live PD-Disagg mode being `decode` | DSA-style model (DeepSeek-V3.2 / V4, GLM-5) that supports decode-side hierarchical sparse attention. |
| `flagSelects` | A config-declared **list** of single-selects, each `{ id, title, stripPrefixes, options }` (option = `{ id, label, flags?, hide?, disable?, disableReason? }`); a flagless option is the "none"/accuracy-safe choice | A titled single-select that picks one value of a flag family the other axes don't model — e.g. KV-cache dtype (`--kv-cache-dtype`), mamba scheduler strategy (`--mamba-radix-cache-strategy`). Generic: no engine change to add another. |

**Per-chip constraints**: any chip entry in any axis can be wrapped with
`hide` / `disable` constraint objects:

```js
{ value: 16, disable: { nodes: ["single"] },
  disableReason: "TP=16 requires 16 ranks — switch the Deploy panel's Nodes to Multi-Nodes first." }
```

- `hide` — chip omitted entirely (use for hard impossibilities).
- `disable` — chip greyed out with tooltip (soft warning).
- Constraints are AND across keys, OR within each key's array.
- Bare `disabled: true` / `disable: true` is a static always-disabled form
  (used for "Coming soon" chips).
- `disable` may also be an ARRAY of `{when: constraint, reason}` items (OR
  across items, first match wins and supplies its own tooltip) — for
  conditions that need OR across keys or per-condition reasons, e.g. the
  GLM-5.2 CP knob (grayed on non-Hopper hw OR multi-node, different reasons).
- Constraint keys are the 5 cell dims (`hw`/`variant`/`quant`/`strategy`/
  `nodes`) plus cross-axis live facts: `dpAttnOn` (effective DP-Attention on),
  `cpOn` (effective prefill-CP on), `cpStrategy` (effective CP layout),
  `cpSizeTarget` (the only enable-able CP size — see below), `effTp`
  (effective TP degree — override else derived), and `pdMode` (live
  PD-Disagg role).
- On the `attention` axis, knob-level `hide`/`disable` (on the knob object,
  not a value entry) hides/grays the whole select; apply() skips
  knobs/values that are disabled under the live facts, so stale picks never
  emit a blocked combination. Interleave prefill-CP + DP-Attention is
  deliberately NOT grayed (combined support is planned upstream even though
  current releases assert `attn_dp_size == 1` for interleave) — the engine shows
  a warning hint below the command box instead.
- The CP knob emits `--attn-cp-size N --enable-prefill-cp --cp-strategy S`,
  where S is: an optional `{ id: "cpStrategy", values: [null, "interleave",
  "zigzag"] }` knob's pick > the strategy already baked in the base cell
  (legacy mode flags map in: in-seq-split → zigzag, round-robin-split →
  interleave) > "interleave". Declare the cpStrategy knob only on models
  whose runtime accepts both layouts (DeepSeek-V4 rejects zigzag; DSA
  zigzag forces deepep + ep=tp + batch_size=1 — label it experimental).
- CP sizes auto-gate in the engine to the runtime derivation
  `attn_cp_size = tp/dp` (both in the grayed options and in apply), so
  configs list plain size values — no per-value `effTp` constraints needed.
  A model whose runtime honors arbitrary `--attn-cp-size` opts out with
  `freeSize: true` on the cp knob.
- Only expose a CP knob on models with model-side CP integration in SGLang
  (DeepSeek-family / Qwen-MoE / Mellum); on others the emitted flags do
  nothing or crash (that's why Hy3 and MiniMax-M3 have no CP knob).

## 2.4 Create the MDX page

Path: `docs/cookbook/<category>/<Vendor>/<Model>.mdx`. Import both widgets and
the per-model config, render them inside the relevant sections:

```mdx
## Deployment

import { Deployment } from "/src/snippets/_deployment.jsx";
import { config }     from "/src/snippets/configs/<vendor>/<model>.jsx";
import { benchmarks } from "/src/snippets/configs/<vendor>/<model>-benchmarks.jsx";

{/* Install is a PREREQUISITE — keep it compact + collapsed at the top of the
    Deploy section (NOT a numbered section). Tabs mirror the widget's
    Python/Docker toggle. */}
<a id="install" />
<Accordion title="Install SGLang">
  <Tabs>
    <Tab title="Python (pip / uv)">…pip / uv install…</Tab>
    <Tab title="Docker">…docker pull + a `docker run … sglang serve` example…</Tab>
  </Tabs>
</Accordion>

<Deployment config={config} benchmarks={benchmarks} />

[model-specific tuning notes, caveats, links]

## Playground

import { Playground } from "/src/snippets/_playground.jsx";

<Playground config={config} />
```

**Heading slugs matter** — the two widgets cross-link by scrolling to each
other's section id (Mintlify auto-slugs headings: lowercase, spaces →
hyphens, punctuation dropped). The engines look up:

- the **Deploy** panel by id `deployment` (falls back to `deploy`) — used
  by the Playground's "↑ Switch base" button and by deep-link scroll-on-
  load. Title the section `## Deployment` (or `## Deploy`).
- the **Playground** by id `playground` — used by `_deployment.jsx`'s
  "Open the Playground →" link. Title the section `## Playground`.

Avoid numbered headings like `## 3. Model Deployment` (slug
`3-model-deployment`) for these two sections — the cross-links would break.
The Playground reads the Deploy selection live via the URL hash + the
`sglang-deploy-sel` custom event, so the two can live in different parts
of the page.

The `benchmarks` prop is **optional**. It points at a sibling
`<model>-benchmarks.jsx` file (one entry per cell, keyed by the same
`match` tuple) that renders an accuracy + speed sub-card under the command
box; omit the import and the prop if the cookbook has no measured numbers
yet. See the `_deployment.jsx` header and `deepseek-v4-benchmarks.jsx` for
the full speed/accuracy schema.

Each entry's `sglang_version` must be a **reproducible anchor** — a release
tag/version (`v0.5.9`), a commit hash, or (for **Day-0 support**, before the
enabling PR merges or a release is cut) a specific PR (`PR #27944`) or commit
you can `gh pr checkout` / `git checkout`. Never a moving ref like `"main"` /
`"main (2026-06-11)"` (not reproducible). A spec-decoding model whose cell
carries `--speculative-algorithm` but no `--max-running-requests` auto-shows
an amber Deploy + Playground callout (SGLang otherwise caps it at 48) — it is
flag-driven, so no per-page prose is needed.

To let users *reproduce* those numbers, add a `benchmarkCommands` block to
the config (§2.1, next to `curl`). When present alongside `benchmarks`, the
benchmark card grows a **"⚡ Reproduce"** button that opens a modal listing
the runnable commands for the current cell — one `server_traffic` command for
Speed (with concurrency chips that rewrite `--max-concurrency`) plus an
Accuracy command with a chip per eval. No separate benchmark section needed.

---

## Pitfalls (authoring)

**Stale URL hash hydration** — If a user shares a link from an old cell
catalog and the hash names an impossible combination, `_deployment.jsx`'s
`validateSelection` snaps to the nearest real cell. The Playground reads
the hash too — make sure cookbook removals don't leave dangling shared
links pointing at hardware/quant combos that no longer exist.

**Ids are rating keys** — Readers rate each recipe 👍/👎, stored under
`<page path>|hw=…&<dim>=<option id>…`. Renaming a hardware id, a dim id or an
option id, or moving/renaming the MDX page, starts every affected recipe's
ratings from zero (the old rows stay but no page reads them). Pick stable ids
when adding a model; for a rename on a live page, say in the PR which recipes
it resets. `node docs/scripts/export_rating_ids.mjs` lists every current key.

**Community notes** — A page can carry reader notes (GitHub sign-in, each note
reviewed before it shows) by ending with a section, after the model's own
sections:

```mdx
## Community notes

Tips and workarounds from readers who ran this model. Every note is reviewed before it appears; notes are not verified by SGLang.

import { CommunityNotes } from "/src/snippets/_community.jsx";

<CommunityNotes />
```

There is no config field: the section is the opt-in. Notes are stored under the
page path and tagged with the same ids as the ratings (the Deployment panel
broadcasts them as a `sglang-deploy-recipe` event). So the same rule applies:
moving/renaming a page with this section orphans its notes (they need a manual
`page_path` migration in the notes database), and renaming a hardware, dim or
option id stops notes tagged with the old id from matching "This setup" (they
still show under "Whole page").

**Mintlify constraints** — Module-level statements are stripped. The config
MUST be self-contained — for a new model, a single
`export const config = { ... }` literal with no calls to, spreads of, or refs
to anything at module scope (Mintlify re-evaluates the export at hydration
with module-level identifiers out of scope; reading one crashes with
`ReferenceError`). In MDX, capitalized JSX tags get rebound — use the built-in
Mintlify components (`<Accordion>`, `<Tabs>`, `<Card>`, ...) as documented.
Avoid `!(x in y)` anywhere (Mintlify's AST walker crashes on it) — use
`obj.key === undefined`.

**Per-cell denormalization** — Cells repeat common flags on purpose. Do
not factor them into a shared `commonFlags` array — Mintlify will fail
to inline the reference. If you need to sweep a flag across cells, do it
with a global find-replace in the config file.

---

## Shared Cookbook Rules (add / migrate / review)

Canonical rules shared across `cookbook-add-model`, `cookbook-migrate-model`,
and `cookbook-review-pr`. Follow these directly rather than restating them per skill.

### Strategy mapping

- **Canonical IDs**: `low-latency`, `balanced`, `high-throughput` (never model-specific IDs like `mtp`).
- **Count**: 1 recipe -> `balanced`; 2 recipes -> `low-latency` + `high-throughput`; 3 recipes -> full trio. Never invent a recipe just to fill strategy chips.
- **Per-combo placement**: tiers apply per `(hw * variant * quant)` combination; the page's `strategies` list is the union and unused chips grey out automatically. A single-recipe combination parks under its semantically honest tier (clear slant -> that tier, e.g. workstation card -> `low-latency`; no slant -> `balanced`, e.g. CPU/Xeon).
- **Signal-driven tiering**: assign `low-latency` or `high-throughput` only on an explicit signal (performance toggle, named recipe, or operating-point prose); no signal -> `balanced`.
- **Deterministic speculative default**: when two recipes differ by MTP / speculative decoding, MTP ON -> `low-latency`, MTP OFF -> `high-throughput` (at saturation, draft+verify overhead outweighs speedup). Reversing requires explicit maintainer confirmation.
- **Other markers**: dp-attention ON (MLA models) and EP / DP+EP ON (MoE models) -> `high-throughput`.
- **MDX prose**: strategy bullets describe serving semantics (DSv4 style: single-user chat / typical multi-user / batch throughput), not internal toggles or migration mechanics.

### Accuracy-degrading flags

- A cell's output quality must match what its quantization chip declares.
- Runtime quant below checkpoint precision (e.g. MegaMoE W4A4) and lossy `--kv-cache-dtype` (e.g. `fp8_e4m3` over higher-precision KV) default to Playground opt-ins (`megamoeQuant`, `flagSelects`) or Section 2 tips, not cells.
- **New models / PR reviews**: flag any accuracy-degrading flag inside `cells[]` for explicit maintainer confirmation before allowing it.
- **Migrations**: deterministic rule -- if offered as a legacy selectable option, keep cells on the accuracy-safe side and preserve the option as a Playground axis (`flagSelects` or an existing axis); if baked into the legacy recipe's default/unconditional command, keep it verbatim (the recipe was measured with it, and stripping FP8 KV could OOM).

### Benchmarks and reproducibility

- **Reproducible `sglang_version` anchor**: required for every kept result -- a release tag/version (`v0.5.9`), commit hash, or (for Day-0 support before merge/release) a specific PR (`PR #27944`) or commit. Never guess a release, leave placeholder `0.0.0`, keep moving refs (`main`, `main (YYYY-MM-DD)`, `0.5.8+` -- drop both speed and accuracy), or inherit cross-model measurements.
- **Throughput**: store `tokens_per_sec_per_gpu` as total `(in+out)/GPU` = `output tok/s/GPU * (isl+osl)/osl` (equivalently `output tok/s / (tp * nnodes) * (isl+osl)/osl`); the card renders it as-is.
- **Latency percentile**: `config.latencyPercentile` defaults to `"P50"`; `"Mean"` is temporary for legacy Mean-recorded data only. Entry-level `latencyPercentile` overrides config-level per cell (`entry -> config -> "P50"`). Put `num_prompts` into `workload`.
- **Accuracy**: `config.accuracyLabels` is required whenever benchmarks carry accuracy data (no engine default). Every key in `defaultAccuracy`, per-cell `accuracy`, and `benchmarkCommands.accuracy` must appear in `accuracyLabels`. Every value in one `accuracyLabels` column must come from the same eval harness (matching `benchmarkCommands.accuracy`) or carry an explicit per-entry note.
- **Speed reproduce command**: `benchmarkCommands.speed` uses `python3 -m sglang.benchmark.server_traffic` with `--flush-cache` (random prompts are deterministic; warm reruns inflate throughput). Zero-measured-data pages omit the benchmarks file/prop while keeping `benchmarkCommands`.
- **Quantization match**: each benchmark entry's `match` tuple must match a real cell and a quantization actually shipped by the model.

### Rating keys, multi-picker pages, and Community notes

- `_deployment.jsx` builds each recipe's rating key (`ratingKey`) from `<page path>|hw=...&<dim>=<option id>...` (including visible non-disabled `overlayDims` and `pickerId`).
- Renaming/removing a hardware, dim, or option id, or moving/renaming the MDX page, resets affected recipe ratings to zero -- name the affected recipes in the PR body.
- Migrating a wrapped-legacy page replaces legacy dim ids (`quantization=...`, multi-select `strategy=dp,tp`, ...) with the 5 cell dims, which restarts ratings; state this in the PR body and keep `hw` ids and `pickerId` unchanged. On multi-picker pages, keep each `pickerId` and ensure at most one picker sets `syncHash`.
- On pages with `## Community notes` (`<CommunityNotes />`), keep the section at the end of the page and keep the page path to avoid orphaning notes (moving/renaming requires a `page_path` DB migration; renaming ids prevents older notes from matching "This setup").

### Output examples, parsers, and doc/config parity

- **Collapsible examples**: Section 3 Advanced Usage commands and outputs must be collapsible (DeepSeek-V4 pattern): code inside `<Accordion title="... (Python)">`, real verbatim output in an immediately following `<Accordion title="Example Output">` (`Pending update...` only with explicit user acknowledgement). Never use inline `**Output Example:**` headings or bare example blocks.
- **Doc/config parity**: any `sglang serve` command in MDX prose must match the corresponding cell emitted by the engine (same flags, same order).
- **Parser flags**: never bake `--reasoning-parser` or `--tool-call-parser` into `cells[]` (Playground-only). Every parser id named in prose or `playgroundFeatures.parsers` must exist in `python/sglang/srt/parser/reasoning_parser.py` (DetectorMap) or `python/sglang/srt/function_call/function_call_parser.py` (ToolCallParserEnum); `auto` is valid only when `python/sglang/srt/parser/template_detection.py` matches the model's chat template.

### ComfyUI section (diffusion pages)

- Every diffusion cookbook page ends with `## <n>. Run in ComfyUI` importing `{ ComfyUISupport } from '/src/snippets/diffusion/comfyui-support.jsx'` and rendering `<ComfyUISupport model="<key>" />`. Never inline ComfyUI support prose (facts drift from the plugin).
- Pick `model` from `docs/src/snippets/diffusion/comfyui-support.jsx`: use a model-specific key only when the plugin treats it specially -- an entry in `executor_class_dict` (`python/sglang/multimodal_gen/apps/ComfyUI_SGLDiffusion/core/generator.py`) or a dedicated node. Otherwise use the generic `image` or `video` key.

### Hardware catalog and quantization sanity

- **Quantization**: NVFP4 is Blackwell-only (`b200`/`b300`/`gb200`/`gb300`/`dgx-spark`), never AMD. An AMD FP4 cell is valid only when the vendor published an MXFP4 checkpoint (verify the HF repo resolves); otherwise omit or disable AMD FP4. BF16 and FP8 work on NVIDIA and AMD.
- **TP sizing**: sanity-check `weight_GB / gpu_mem` rounded up to a power of 2 with ~20-30% headroom (BF16 ~= params * 2 GB, FP8 ~= * 1, FP4 ~= * 0.5; MoE uses total weights, not active params). GB200/GB300 single-node hosts are typically 4 GPUs (TP=4 ceiling); DGX Spark is 1 GPU (multi-GPU = TP=2 across 2 nodes).
