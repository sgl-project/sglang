// Engine half of the SGLang cookbook playground widget. Pairs with a
// per-model config under `/src/snippets/configs/<vendor>/<model>.jsx`.
// See the cookbook-add-model skill (.claude/skills/cookbook-add-model/) for the
// authoring workflow; references/engine-axis.md covers adding a new axis.
//
// Consumes the same config shape as `_deployment.jsx`, plus
// `config.playgroundFeatures` — a keyed map where each present key opts that
// axis in. Recognised axes:
//   attention   — TP/CP/DP-Attention knobs
//   moe         — backend (+ MegaMoE quantization sub-select) + EP
//   parsers     — per-item toggle flags
//   speculative — single-select preset; an option may carry `note` (a
//                 prerequisite line rendered under the chips while that option
//                 is the one in effect)
//
// Axis-level `showWhen(base)` (any axis): the card is not rendered when the Deploy
// panel has not switched that feature on. `base` carries the cell match dims plus
// the Deploy panel's overlay dims, so an axis can gate on either.
// flagSelects extras: `control: "slider"` renders the option list as a range input
// (option order is the scale), and a per-select `showWhen(base)` gates one row.
// A row may set `default` (initial pick instead of inherit) and options may carry
// `env` (stripped/re-added like the MoE backend card) or `flags` as a FUNCTION
// `(rowValues, base) => [...]` for cross-row composition (e.g. preset x cluster
// size); a function returning null means "leave the base untouched".
// Changing the Deploy selection resets every axis back to inherit-from-base.
// flagSelects may use `range: {min, max, step?, flag}` with a slider instead of
// listing numeric options, or `control: "toggle"` with two off/on options.
// Parsers may set `items[].default` to override the inherited initial state.
// PD may set `ports: {prefill, decode}` and `modes[].stripPrefixes`; role strips
// run last so later Playground overrides cannot restore a forbidden flag.
// moe.ep.matchCp limits EP to 1 or the effective CP size while CP is enabled;
// invalid/stale picks fall back to 1 in both the selector and command. Optional
// moe.ep.denseTpMatchesCp emits --moe-dense-tp-size CP for CP+EP configurations.
// config.playgroundExclusiveGroups declares {axes, when, note} groups whose
// Enable controls turn each other off for matching selections.
//   pdDisagg     — role + transfer backend + IB device + optional router
//   hicache     — enable + backend + write policy, gated by excludesPdModes
//   hisparse    — enable + host ratio (decode-only)
//   flagSelects — generic: a config-declared LIST of single-selects, each with
//                 its own title + strip-prefixes + options (no per-feature code)
//
// Adding an axis = one entry in AXIS_HANDLERS below; nothing else switches on
// an axis id. Each handler implements initState / apply /
// render, plus optional deriveFromBase (recover state from base cell flags)
// and getRenderHints.
//
// Mintlify caveats (same as _deployment.jsx):
//   - Module-level statements are stripped → everything lives in the wrapper.
//   - Capitalized JSX tags get rebound → lowercase HTML tags only.
//   - `!(x in y)` crashes the AST walker → use `obj.key === undefined`.

export const Playground = ({ config }) => {
  if (!config) {
    return <div style={{padding: 12, color: "#b91c1c"}}>Playground: missing <code>config</code> prop</div>;
  }

  // ==========================================================================
  // 1. Constants
  // ==========================================================================
  const DIMENSIONS = ["hw", ...((config.matchDims
    || [{ id: "variant" }, { id: "quant" }, { id: "strategy" }, { id: "nodes" }])
    .map((d) => d.id))];

  // The Deploy panel layers its overlay dims (speculation, hicache, ...) on top of
  // the matched cell, so the playground's "base" is cell + overlay — otherwise the
  // diff shows overlay flags as playground additions and deriveFromBase can't see
  // what Deploy already resolved.
  //
  // ==== MIRROR in _deployment.jsx — keep the two copies identical ====
  // Snippets cannot import each other, so the overlay-resolution rule is written
  // twice. A divergence makes the Deploy command and the playground base disagree,
  // which shows up as phantom +/- lines in the diff and no error anywhere.
  // Guarded by docs/scripts/check_cookbook_configs.mjs.
  const optionVisible = (opt, sel) =>
    typeof opt.showWhen !== "function" || opt.showWhen(sel);
  const optionDisabled = (opt, sel) =>
    typeof opt.disabled === "function" ? opt.disabled(sel) : !!opt.disabled;
  const visibleOptions = (spec, sel) =>
    (spec.options || []).filter((o) => optionVisible(o, sel));
  const rowVisible = (spec, sel) =>
    (typeof spec.showWhen !== "function" || spec.showWhen(sel)) &&
    visibleOptions(spec, sel).length > 0;
  const overlayPick = (sel) => {
    const picked = [];
    for (const spec of (config.overlayDims || [])) {
      if (!rowVisible(spec, sel)) continue;
      const opt = (spec.options || []).find((o) => o.id === sel[spec.id]);
      if (opt && !optionDisabled(opt, sel)) picked.push(opt);
    }
    return picked;
  };
  const overlayPart = (sel, key) => {
    const out = [];
    for (const opt of overlayPick(sel)) {
      const add = typeof opt[key] === "function" ? opt[key](sel) : opt[key];
      if (add) out.push(...add);
    }
    return out;
  };
  // An overlay option may also REMOVE cell flags, declared as `stripPrefixes`
  // (a static list, or a function of the selection). L3 uses it to drop the
  // whole DCP operating point, which the server rejects with an L3 backend.
  //
  // Overlay flags append, except a flag whose family the same overlay stripped:
  // that one is spliced back where the stripped flag was, so a rewritten
  // parallelism block (DSPARK folding a pipeline flat) stays put instead of
  // landing past the --host/--port tail with the multi-node trio behind it.
  const overlayCompose = (cellFlags, sel) => {
    const strip = overlayPart(sel, "stripPrefixes");
    const add = overlayPart(sel, "flags");
    if (!strip.length) return [...(cellFlags || []), ...add];
    const used = new Set();
    // Consumed once, so a family the cell carries twice is not emitted twice.
    const replacementsFor = (tok) => {
      const out = [];
      add.forEach((f, i) => {
        if (used.has(i) || f.split(/[\s=]/)[0] !== tok) return;
        used.add(i);
        out.push(f);
      });
      return out;
    };
    const out = [];
    for (const f of (cellFlags || [])) {
      const tok = f.split(/[\s=]/)[0];
      if (!strip.includes(tok)) out.push(f);
      else out.push(...replacementsFor(tok));
    }
    add.forEach((f, i) => { if (!used.has(i)) out.push(f); });
    return out;
  };
  // ==== end MIRROR ====
  const withOverlay = (cell, sel) => (cell && {
    ...cell,
    flags: overlayCompose(cell.flags, sel),
    env: [...(cell.env || []), ...overlayPart(sel, "env")],
  }) || cell;
  // Shared with `_deployment.jsx` (HOST/PORT/etc. unified across the page).
  const STORAGE_KEY = "sglang-deploy-env";
  // ==== MIRROR of DEPLOYMENT_COMPONENT_ID in _deployment.jsx — keep identical ====
  // Snippets cannot import each other. The Deploy panel puts this id on its
  // root (carrying its own scrollMarginTop), which is what "jump to the base"
  // should land on.
  const DEPLOYMENT_COMPONENT_ID = "deployment-configurator";

  const pgFeatures = config.playgroundFeatures || {};
  // Single-host PD runs prefill + decode as two engines on one box. Each derives
  // 5 consecutive ZMQ/dist ports from its --port (port+233, see server_args.py
  // ZMQ_TCP_PORT_DELTA), so the serve ports are spaced 100 apart to keep those
  // derived ranges from overlapping — no --dist-init-addr needed single-host.
  // `dist` is only used by the multi-node renderer (cross-node rendezvous).
  const PD_PORTS = {
    prefill: { serve: pgFeatures.pdDisagg?.ports?.prefill ?? 30000, dist: 30335 },
    decode:  { serve: pgFeatures.pdDisagg?.ports?.decode ?? 30100, dist: 30435 },
  };

  // ==========================================================================
  // 2. Pure data helpers
  // ==========================================================================
  const findCell = (cells, sel) => {
    const cell = cells.find((c) => DIMENSIONS.every((d) => c.match[d] === sel[d]));
    return cell && typeof config.resolveRecipe === "function"
      ? config.resolveRecipe(cell, sel) : cell;
  };

  // Verification status helper mirroring _deployment.jsx so in-progress
  // and dynamic verificationStatus cells resolve accurately in Playground.
  const VERIFY_LABEL = {
    verified: "Verified",
    "in-progress": "Verifying",
    unverified: "Not Verified",
  };
  const verifyStatusOf = (v) =>
    typeof v === "string"
      ? (VERIFY_LABEL[v] ? v : "unverified")
      : (v ? "verified" : "unverified");
  const cellVerifyStatus = (c, sel) => {
    if (!c) return "unverified";
    const v =
      typeof c.verificationStatus === "function"
        ? c.verificationStatus(sel)
        : c.verificationStatus;
    return verifyStatusOf(v ?? c.verified);
  };

  // After applying overrides, the resulting (env, flags) may equal another
  // cell sharing every match dim except strategy. Keep this generic so custom
  // grids (for example K3's PD mode) cannot match across unrelated base cells.
  // flags compared ordered; env compared as a set; exact base match preferred.
  const findMatchingCell = (cells, sel, pgEnv, pgFlags) => {
    const fixedDims = DIMENSIONS.filter((d) => d !== "strategy");
    const flagsEq = (a, b) =>
      a.length === b.length && a.every((x, i) => x === b[i]);
    const envEq = (a, b) => {
      if (a.length !== b.length) return false;
      const set = new Set(a);
      for (const x of b) if (!set.has(x)) return false;
      return true;
    };
    let fallbackMatch = null;
    for (const raw of cells) {
      const candidateSel = { ...sel, ...raw.match };
      const resolved = typeof config.resolveRecipe === "function"
        ? config.resolveRecipe(raw, candidateSel) : raw;
      const c = withOverlay(resolved, candidateSel);
      if (fixedDims.some((d) => c.match[d] !== sel[d])) continue;
      if (flagsEq(c.flags || [], pgFlags || []) && envEq(c.env || [], pgEnv || [])) {
        if (DIMENSIONS.every((d) => c.match[d] === sel[d])) return c;
        if (!fallbackMatch) fallbackMatch = c;
      }
    }
    return fallbackMatch;
  };

  // hw|variant|quant → variant|quant → hw|quant → quant → hw → default.
  const resolveModelName = (sel) => {
    const keys = [
      `${sel.hw}|${sel.variant}|${sel.quant}`,
      `${sel.variant}|${sel.quant}`,
      `${sel.hw}|${sel.quant}`,
      sel.quant,
      sel.hw,
      "default",
    ];
    for (const k of keys) {
      const hit = config.modelNames[k];
      if (hit) return hit;
    }
    return "";
  };

  const interpolate = (text, env, modelName) =>
    text.replace(/{{(\w+)}}/g, (_, key) =>
      key === "MODEL_NAME" ? modelName : (env[key] ?? `{{${key}}}`));

  const parseNnodes = (id) => {
    if (id === "single") return 1;
    const m = /^multi-(\d+)$/.exec(id);
    return m ? parseInt(m[1], 10) : 1;
  };

  const placeholderDefaults = (schema) => {
    const out = {};
    for (const [k, v] of Object.entries(schema || {})) out[k] = v.default ?? "";
    return out;
  };

  // ==========================================================================
  // 3. Per-chip constraint evaluation
  // ==========================================================================
  // A chip entry is a bare value, a `{value, hide?, disable?, ...}` wrapper,
  // or a rich `{id, ...}` option. `hide`/`disable` are constraint objects
  // mapping base-cell dims to allowed-value arrays; matches when every key
  // matches (AND across keys, OR within a key). Empty/malformed never match.
  // `disabled: true` / `disable: true` are static always-disabled forms.
  // `disable` may also be an ARRAY of `{when: constraint, reason?}` items
  // (OR across items, first match wins and supplies its own reason) for
  // conditions that need OR across keys or per-condition tooltips.
  const matchConstraint = (base, constraint) => {
    if (!constraint || typeof constraint !== "object") return false;
    const entries = Object.entries(constraint);
    if (entries.length === 0) return false;
    return entries.every(([k, vs]) =>
      Array.isArray(vs) && vs.includes(base[k]));
  };

  // Opt-in mutual exclusion is applied to UI state atomically, including
  // inherited enablement, so the chips agree with the generated command.
  const exclusiveGroupsFor = (axisId, base) =>
    (config.playgroundExclusiveGroups || []).filter((group) =>
      group.axes.includes(axisId) && matchConstraint(base, group.when));
  const updateAxisDeltas = (deltas, axisId, next, base) => {
    const updated = { ...deltas, [axisId]: next };
    if (next?.enable === true) {
      for (const group of exclusiveGroupsFor(axisId, base)) {
        for (const peer of group.axes) {
          if (peer !== axisId && updated[peer]) {
            updated[peer] = { ...updated[peer], enable: false };
          }
        }
      }
    }
    return updated;
  };

  // Backend tuning can be scoped to one recipe without replacing the shared
  // backend defaults used by the other model/hardware combinations.
  const backendEnv = (entry, base) => {
    if (!entry) return [];
    const override = (entry.envOverrides || []).find((r) =>
      matchConstraint(base, r.when));
    return override ? (override.env || []) : (entry.env || []);
  };

  // The PD router is shared by every cell, so a platform whose prefill/decode
  // pair wants a different routing policy declares `routerOverrides: [{when,
  // port?, command}]` instead of rewriting the default out from under the rest.
  // First match wins; fields the override omits fall back to the default.
  const resolveRouter = (fc, sel) => {
    if (!fc || !fc.router) return null;
    const hit = (fc.routerOverrides || []).find(
      (r) => r && matchConstraint(sel, r.when));
    return hit ? { ...fc.router, ...hit } : fc.router;
  };

  // Normalize a chip entry into `{value, label?, hidden, disabled,
  // disableReason, ...rest}`. `value` resolves to `entry.id` (rich form) or
  // `entry.value` (wrapper form), or the entry itself for bare values.
  const evaluateChip = (entry, base) => {
    if (entry === null || typeof entry !== "object") {
      return {
        value: entry, label: undefined,
        hidden: false, disabled: false, disableReason: "",
      };
    }
    const hidden = entry.hide ? matchConstraint(base, entry.hide) : false;
    let disabled = entry.disabled === true || entry.disable === true;
    let disableReason = typeof entry.disableReason === "function"
      ? entry.disableReason(base)
      : entry.disableReason || "";
    if (!disabled && entry.disable && typeof entry.disable === "object") {
      if (Array.isArray(entry.disable)) {
        for (const item of entry.disable) {
          const cond = (item && item.when) || item;
          if (matchConstraint(base, cond)) {
            disabled = true;
            if (item && item.reason) disableReason = item.reason;
            break;
          }
        }
      } else {
        disabled = matchConstraint(base, entry.disable);
      }
    }
    // `labelWhen: [{when, label}]` renames an entry for the selections it
    // matches, first match wins. One option can be the same flag value behind
    // two different implementations (MegaMoE is DeepGEMM on Blackwell and
    // MORI-backed Aiter MegaMoEv2 on ROCm); the label should say which.
    const labelOverride = (entry.labelWhen || []).find(
      (l) => l && l.when && matchConstraint(base, l.when));
    return {
      ...entry,
      value: entry.id !== undefined ? entry.id : entry.value,
      label: labelOverride ? labelOverride.label : entry.label,
      hidden,
      disabled,
      disableReason,
    };
  };

  const findEntry = (entries, picked) => {
    for (const e of (entries || [])) {
      const v = (e === null || typeof e !== "object")
        ? e : (e.id !== undefined ? e.id : e.value);
      if (v === picked) return e;
    }
    return null;
  };
  const isHidden = (entries, picked, base) => {
    const e = findEntry(entries, picked);
    if (e === null || e === undefined) return false;
    return evaluateChip(e, base).hidden;
  };

  // ==========================================================================
  // 4. Flag/env mutation primitives
  // ==========================================================================
  // Strip flags whose first whitespace/equals-delimited token is in `prefixes`.
  const stripFlagsByFirstToken = (flags, prefixes) => {
    const set = new Set(prefixes);
    return flags.filter((f) => !set.has(f.split(/[\s=]/)[0]));
  };

  // Strip env entries whose name (before `=`) is in `prefixes`.
  const stripEnvByPrefix = (envList, prefixes) => {
    if (!prefixes || !prefixes.length) return envList;
    const set = new Set(prefixes);
    return envList.filter((e) => !set.has(e.split("=")[0]));
  };

  // Insert new flags just before the trailing --host/--port pair.
  const insertBeforeTail = (flags, additions) => {
    const idx = flags.findIndex((f) => f.startsWith("--host"));
    const at = idx === -1 ? flags.length : idx;
    const out = flags.slice();
    out.splice(at, 0, ...additions);
    return out;
  };

  // Insert after the first present anchor in priority-ordered `afterAnyOf`,
  // falling back to right-after --model-path. Priority order keeps insertion
  // position-stable so the diff doesn't drop shared lines around the swap.
  const insertAfter = (flags, afterAnyOf, additions) => {
    let idx = -1;
    for (const anchor of afterAnyOf) {
      idx = flags.findIndex((f) => f.split(/[\s=]/)[0] === anchor);
      if (idx !== -1) break;
    }
    if (idx === -1) idx = flags.findIndex((f) => f.startsWith("--model-path"));
    const out = flags.slice();
    out.splice(idx + 1, 0, ...additions);
    return out;
  };

  // -------- Flag-reading helpers (used by `deriveFromBase` methods) ------
  // First integer arg of `--prefix N` (space/`=`-delimited), or null.
  const parseIntFlag = (flags, prefix) => {
    for (const f of (flags || [])) {
      if (f.split(/[\s=]/)[0] !== prefix) continue;
      const rest = f.slice(prefix.length).replace(/^[\s=]+/, "");
      const n = parseInt(rest, 10);
      if (!isNaN(n)) return n;
    }
    return null;
  };
  // True if any flag's first token equals `name` (boolean flags).
  const hasFlag = (flags, name) =>
    (flags || []).some((f) => f.split(/[\s=]/)[0] === name);
  // String arg of `--prefix arg` (space/`=`-delimited), or null.
  const findFlagArg = (flags, prefix) => {
    for (const f of (flags || [])) {
      if (f.split(/[\s=]/)[0] !== prefix) continue;
      const rest = f.slice(prefix.length).replace(/^[\s=]+/, "");
      return rest.length ? rest : null;
    }
    return null;
  };

  // --tp / --ep / --dp spelling families: configs write either the canonical
  // --tp-size / --ep-size / --dp-size, a short alias, or the long form. Parse
  // and strip every spelling; when re-emitting, keep the spelling the base
  // already uses.
  const TP_HEADS = ["--tp-size", "--tp", "--tensor-parallel-size"];
  const EP_HEADS = ["--ep-size", "--ep", "--expert-parallel-size"];
  const DP_HEADS = ["--dp-size", "--dp", "--data-parallel-size"];
  const ATTN_DP_HEADS = ["--attn-dp-size", "--attention-data-parallel-size"];
  const parseIntFlagAny = (flags, heads) => {
    for (const head of heads) {
      const n = parseIntFlag(flags, head);
      if (n !== null) return n;
    }
    return null;
  };
  const flagSpelling = (flags, heads, fallback) =>
    heads.find((head) =>
      (flags || []).some((f) => f.split(/[\s=]/)[0] === head)) || fallback;
  // DP-Attention is on when the attention DP size is above 1 (1 = off).
  const dpAttnOnIn = (flags) => (parseIntFlagAny(flags, ATTN_DP_HEADS) ?? 1) > 1;

  // Insertion-anchor sets (priority-ordered; each includes siblings so
  // insertion still works in partial cells).
  const ANCHOR_NEAR_MODEL_PATH = ["--model-path"];
  const ANCHOR_NEAR_TP         = ["--tp-size", "--tp", "--model-path"];
  const ANCHOR_NEAR_DP         = ["--dp-size", "--dp", "--tp-size", "--tp", "--model-path"];
  const ANCHOR_NEAR_DPATTN     = [...ATTN_DP_HEADS, "--dp-size", "--dp", "--tp-size", "--tp", "--model-path"];
  const ANCHOR_NEAR_MOE        = ["--moe-a2a-backend", "--moe-runner-backend",
                                  ...ATTN_DP_HEADS, "--dp-size", "--dp", "--tp-size", "--tp", "--model-path"];

  // Helper bundle passed to every axis handler.
  const helpers = {
    matchConstraint, evaluateChip, findEntry, isHidden,
    stripFlagsByFirstToken, stripEnvByPrefix, insertBeforeTail, insertAfter,
    parseIntFlag, hasFlag, findFlagArg,
    TP_HEADS, EP_HEADS, DP_HEADS, ATTN_DP_HEADS, parseIntFlagAny, flagSpelling,
    dpAttnOnIn,
    ANCHOR_NEAR_MODEL_PATH, ANCHOR_NEAR_TP, ANCHOR_NEAR_DP,
    ANCHOR_NEAR_DPATTN, ANCHOR_NEAR_MOE,
  };

  // -------- HiCache flag family --------
  // Shared because two axes own it: `hicache` emits it, and `umbp` strips the
  // whole family when it takes the tier over (the two are mutually exclusive).
  const HICACHE_HEADS = [
    "--enable-hierarchical-cache", "--hicache-ratio", "--hicache-size",
    "--hicache-write-policy", "--hicache-mem-layout", "--hicache-io-backend",
    "--hicache-storage-backend", "--hicache-storage-prefetch-policy",
    "--hicache-storage-backend-extra-config",
  ];

  // `umbp.roleOverrides: [{mode, when, enable, allowTp, env?, flags?, note?}]` —
  // first entry whose PD role and `when` match the live selection. `enable` is
  // the default when the reader has not toggled the card; `allowTp` lifts
  // requiresDpAttention; env / flags join the recipe while it is on.
  const umbpRoleOverride = (fc, sel, h) => (fc.roleOverrides || []).find((r) =>
    r && sel && r.mode === sel.pdMode && (!r.when || h.matchConstraint(sel, r.when)));

  // -------- Prefill-CP flag family (shared by the attention axis) --------
  // Every flag head that toggles/parameterizes prefill context parallelism:
  // the canonical pair plus all per-family legacy spellings.
  const CP_ENABLE_HEADS = [
    "--enable-prefill-cp",
    "--enable-nsa-prefill-context-parallel",
    "--enable-dsa-prefill-context-parallel",
    "--enable-prefill-context-parallel",
  ];
  const CP_MODE_HEADS = [
    "--nsa-prefill-cp-mode", "--dsa-prefill-cp-mode", "--prefill-cp-mode",
  ];
  const CP_OWNED_HEADS = [
    ...CP_ENABLE_HEADS, ...CP_MODE_HEADS, "--cp-strategy", "--attn-cp-size",
  ];
  // Legacy mode spellings → new-style --cp-strategy values.
  const CP_MODE_TO_STRATEGY = {
    "in-seq-split": "zigzag",
    "round-robin-split": "interleave",
  };
  const cpEnabledIn = (flags) =>
    CP_ENABLE_HEADS.some((head) => hasFlag(flags, head));

  // Keep the original preset recognition rules for tuned base recipes.
  const LEGACY_SPECULATIVE_PRESET_HEADS = new Set([
    "--speculative-algorithm",
    "--speculative-num-steps",
    "--speculative-eagle-topk",
    "--speculative-num-draft-tokens",
    // Adaptive draft depth is part of an EAGLE preset.
    "--speculative-adaptive",
    "--speculative-dspark-block-size",
    "--speculative-use-block-verification",
    "--enable-linear-replayssm-spec",
    "--linear-replayssm-cache-len",
    "--speculative-ngram-max-bfs-breadth",
  ]);

  const isSpeculativeFlag = (flag) => {
    const head = flag.split(/[\s=]/)[0];
    return head.startsWith("--speculative-") ||
      ["--enable-linear-replayssm-spec", "--linear-replayssm-cache-len"].includes(head);
  };

  // Apply a speculative preset's CLI flags and environment as one selection.
  const applySpeculativeOption = ({ flags, env, value, fc, sel, h, derived }) => {
    if (value === "current") return { flags, env };
    if (derived && value === derived) return { flags, env };
    const picked = (fc.options || []).find((p) => p.id === value);
    if (picked && h.evaluateChip(picked, {
      ...sel,
      dpAttnOn: h.dpAttnOnIn(flags),
      cpOn: cpEnabledIn(flags),
    }).disabled) return { flags, env };

    // Adaptive draft depth must be cleared when switching to another algorithm.
    // Only EAGLE/EAGLE3 honor it.
    flags = flags.filter((flag) => !isSpeculativeFlag(flag));
    const preset = (fc.options || []).find((p) => p.id === value);
    if (preset?.flags?.length) flags = h.insertBeforeTail(flags, preset.flags);

    // Preset environment variables are owned by this axis: remove a previous
    // preset's values before adding the selected preset's environment.
    const envKeys = [...(fc.stripEnv || [])];
    for (const option of (fc.options || [])) {
      for (const entry of (option.env || [])) envKeys.push(entry.split("=")[0]);
    }
    if (envKeys.length) env = h.stripEnvByPrefix(env, envKeys);
    if (preset?.env?.length) env = [...env, ...preset.env];
    return { flags, env };
  };
  // Strategy a cell's flags carry: --cp-strategy first, else a mapped legacy
  // mode flag, else null (no strategy baked).
  const bakedCpStrategy = (flags) =>
    findFlagArg(flags, "--cp-strategy")
    || CP_MODE_TO_STRATEGY[findFlagArg(flags, "--nsa-prefill-cp-mode")]
    || CP_MODE_TO_STRATEGY[findFlagArg(flags, "--dsa-prefill-cp-mode")]
    || CP_MODE_TO_STRATEGY[findFlagArg(flags, "--prefill-cp-mode")]
    || null;

  // ==========================================================================
  // 5. AXIS_HANDLERS — the built-in playground axis registry
  // ==========================================================================
  // Each entry implements initState / apply / render (plus
  // optional deriveFromBase / getRenderHints). Iterated in insertion order;
  // axes absent from config.playgroundFeatures are skipped.
  //   - inherit-from-base sentinels: null / "current" / "auto" / "off" /
  //     "disabled" / false — apply no-ops on these (except always-strip axes).
  //   - apply must not mutate its inputs.
  //   - strip policy: most axes strip ONLY when overridden; pdDisagg and
  //     hicache strip unconditionally.
  const flagSelectOptions = (spec) => {
    if (!spec.range) return spec.options || [];
    const { min, max, flag } = spec.range;
    const step = spec.range.step || 1;
    return Array.from({ length: Math.floor((max - min) / step) + 1 }, (_, i) => {
      const value = String(min + i * step);
      return { id: value, label: value, flags: [`${flag} ${value}`] };
    });
  };
  const rangeOptionFor = (spec, val) => {
    if (!spec.range || val === null || val === undefined || val === "") return null;
    const n = Number(val);
    if (!Number.isInteger(n) || n < spec.range.min || n > spec.range.max) return null;
    const str = String(n);
    return { id: str, label: str, flags: [`${spec.range.flag} ${str}`] };
  };

  // Optional config constraints are shared by UI changes and command output.
  const normalizeDeltas = (deltas, derived, base, changedAxis = null) =>
    typeof pgFeatures.normalizeDeltas === "function"
      ? pgFeatures.normalizeDeltas(deltas, derived || {}, base, changedAxis)
      : deltas;

  // Namespaced sibling values let chip constraints depend on another row
  // without overwriting Deployment selection keys such as "speculative".
  const flagSelectFacts = (value, derived) => Object.fromEntries(
    Object.keys({ ...derived, ...value }).map((id) => [
      `flagSelect.${id}`, value?.[id] ?? derived?.[id],
    ]));

  const AXIS_HANDLERS = {

    // ---- Axis: Attention Parallelism ----------------------------------------
    // TP / CP / DP-Attention sub-knobs; `null` = inherit. DP-Attention's
    // value is the attention DP size: a numeric value emits
    // `--attn-dp-size N`, `false` strips it. An optional `cpStrategy` knob
    // (values from --cp-strategy: "zigzag" / "interleave") picks the CP
    // layout; without it the strategy baked in the base is preserved,
    // defaulting to "interleave" (the legacy knob's round-robin-split).
    attention: {
      initState: () => ({ tp: null, cp: null, cpStrategy: null, dpAttn: null }),

      // DP-Attention: `--attn-dp-size N` → N; absent → false. CP: any enable
      // spelling → `--attn-cp-size N` (bare enable → 2, the legacy
      // convention), plus the baked strategy (legacy mode flags mapped to
      // zigzag/interleave).
      deriveFromBase: (cell, fc, h) => {
        const flags = (cell && cell.flags) || [];
        const dpVal = h.parseIntFlagAny(flags, h.ATTN_DP_HEADS);
        const dpAttn = dpVal !== null ? dpVal : false;
        const cpSize = h.parseIntFlag(flags, "--attn-cp-size");
        return {
          tp: h.parseIntFlagAny(flags, h.TP_HEADS),
          cp: cpEnabledIn(flags) ? (cpSize !== null ? cpSize : 2) : null,
          cpStrategy: bakedCpStrategy(flags),
          dpAttn,
        };
      },

      apply: ({ flags, env, value, fc, sel, h }) => {
        // Live facts for constraint checks (same keys the render-side
        // constraintBase exposes), recomputed after each mutation.
        const knobEntry = (id) => (fc.knobs || []).find((k) => k.id === id) || {};
        const factsNow = () => ({
          ...(sel || {}),
          dpAttnOn: h.dpAttnOnIn(flags),
          cpOn: cpEnabledIn(flags),
          cpStrategy: bakedCpStrategy(flags) || "interleave",
          effTp: h.parseIntFlagAny(flags, h.TP_HEADS),
          hicacheOn: h.hasFlag(flags, "--enable-hierarchical-cache"),
        });
        // The runtime derives the prefill-CP size as attn_cp_size = tp/dp
        // (a mismatched --attn-cp-size is overridden), so with DP-Attention
        // off only CP == TP is real. With DP-Attention on the sizes are NOT
        // gated: CP + DP-Attention is an allowed experiment (warning hint
        // below the command box). Mirrors the render-side auto-gating; a
        // config opts out entirely with `freeSize: true` on the cp knob.
        const cpSizeTargetNow = () => {
          if (knobEntry("cp").freeSize) return null;
          const dpIntent = (value.dpAttn !== null && value.dpAttn !== undefined)
            ? value.dpAttn
            : (h.parseIntFlagAny(flags, h.ATTN_DP_HEADS) ?? false);
          if (typeof dpIntent === "number" && dpIntent > 1) return null;
          return h.parseIntFlagAny(flags, h.TP_HEADS);
        };
        // Skip a knob whose entry or picked value is hidden/disabled under
        // the live facts — mirrors the grayed controls, so stale state never
        // emits a blocked combination.
        const blocked = (id, v) => {
          const facts = factsNow();
          const kc = h.evaluateChip(knobEntry(id), facts);
          if (kc.hidden || kc.disabled) return true;
          if (id === "cp" && typeof v === "number" && v > 1) {
            const target = cpSizeTargetNow();
            if (target !== null && v !== target) return true;
          }
          const e = h.findEntry(knobEntry(id).values || [], v);
          return !!(e !== null && e !== undefined
            && h.evaluateChip(e, facts).disabled);
        };
        // NOTE: interleave prefill-CP + DP-Attention currently fails the
        // runtime's attn_dp_size == 1 assert, but combined support is planned
        // upstream — the combination is allowed here (with a warning hint
        // below the command box) rather than banned.

        if (value.tp !== null && !blocked("tp", value.tp)) {
          // An existing flag keeps its line, so picking the base value again restores the base command.
          const tpHead = h.flagSpelling(flags, h.TP_HEADS, "--tp");
          const tpAt = flags.findIndex((f) => h.TP_HEADS.includes(f.split(/[\s=]/)[0]));
          flags = h.stripFlagsByFirstToken(flags, h.TP_HEADS);
          if (tpAt === -1) flags = h.insertAfter(flags, h.ANCHOR_NEAR_MODEL_PATH, [`${tpHead} ${value.tp}`]);
          else flags.splice(tpAt, 0, `${tpHead} ${value.tp}`);
        }
        // CP override: an explicit size pick, or a strategy-only pick on a
        // base that already carries CP. Strategy precedence: explicit knob >
        // baked-in-base > "interleave" (the legacy knob's round-robin-split).
        const cpStrategyOverride =
          (value.cpStrategy && !blocked("cpStrategy", value.cpStrategy))
            ? value.cpStrategy : null;
        const cpPick = (value.cp !== null)
          ? value.cp
          : ((cpStrategyOverride && cpEnabledIn(flags))
              ? (h.parseIntFlag(flags, "--attn-cp-size") ?? 2)
              : null);
        const cpStrategyPick =
          cpStrategyOverride || bakedCpStrategy(flags) || "interleave";
        if (cpPick !== null && !blocked("cp", cpPick)) {
          // Own the whole CP flag family (canonical + every legacy spelling)
          // so an override fully replaces (or removes) whatever the base
          // recipe baked in.
          flags = h.stripFlagsByFirstToken(flags, CP_OWNED_HEADS);
          if (cpPick > 1) {
            flags = h.insertAfter(flags, h.ANCHOR_NEAR_DPATTN, [
              `--attn-cp-size ${cpPick}`,
              "--enable-prefill-cp",
              `--cp-strategy ${cpStrategyPick}`,
            ]);
          }
        }
        // `forceOff: [{when, stripEnv, reason}]` on a knob — the selection
        // dictates the value, so neither the pick nor the base cell gets a say.
        // Used where a PD role runs a different topology than the aggregated
        // cell it derives from: the role is TP-only, but the cell is DP.
        const dpForced = (knobEntry("dpAttn").forceOff || []).find(
          (r) => r && h.matchConstraint(factsNow(), r.when));
        if (dpForced) {
          flags = h.stripFlagsByFirstToken(flags, [
            ...h.ATTN_DP_HEADS,
            "--enable-dp-attention-local-control-broadcast",
          ]);
          // The cell's DP-only env would otherwise outlive the flags it tunes.
          const stripEnv = dpForced.stripEnv || [];
          if (stripEnv.length) {
            env = env.filter((e) => !stripEnv.includes(e.split("=")[0]));
          }
        } else if (value.dpAttn !== null && value.dpAttn !== undefined
            && !blocked("dpAttn", value.dpAttn)) {
          // Capture the spelling before stripping — the TP/EP handlers do the
          // same, and a lookup on the stripped array always hits the fallback.
          const dpHead = h.flagSpelling(flags, h.ATTN_DP_HEADS, "--attn-dp-size");
          // The local-control-broadcast companion only means anything with DP
          // attention on, so it has to go down with it — stripping just
          // `--attn-dp-size` would leave it orphaned in the command.
          // apply re-seeds from the base cell, so this restores it when the
          // cell had it and the user is only re-sizing DP rather than disabling.
          const hadLocalBroadcast =
            h.hasFlag(flags, "--enable-dp-attention-local-control-broadcast");
          flags = h.stripFlagsByFirstToken(flags, [
            ...h.ATTN_DP_HEADS,
            "--enable-dp-attention-local-control-broadcast",
          ]);
          if (typeof value.dpAttn === "number" && value.dpAttn > 0) {
            flags = h.insertAfter(flags, h.ANCHOR_NEAR_TP, [
              `${dpHead} ${value.dpAttn}`,
              ...(hadLocalBroadcast
                ? ["--enable-dp-attention-local-control-broadcast"] : []),
            ]);
          }
        }
        return { flags, env };
      },

      render: ({ axisId, value, setValue, fc, base, s, h, renderSelect, derived }) => {
        const knobs = fc.knobs || [];
        if (!knobs.length) return null;
        const setKnob = (k, v) => setValue({ ...value, [k]: v });
        // Interleave prefill-CP + DP-Attention is deliberately NOT grayed:
        // current releases assert attn_dp_size == 1 for interleave, but combined
        // support is planned upstream — a warning hint below the command box
        // covers it instead.
        const labelFor = (knob) => (c) => {
          if (c.label !== undefined) return c.label;
          if (knob.id === "dpAttn") {
            const labelMap = knob.labels || { "auto": "Auto", "false": "Off" };
            const k = c.value === null ? "auto" : String(c.value);
            return labelMap[k] || k;
          }
          return c.value === null ? "Auto" : String(c.value);
        };
        // Display: explicit pick > derived > null sentinel.
        const knobDisplay = (knob) => {
          const v = value[knob.id];
          if (v !== null && v !== undefined) return v;
          if (derived && derived[knob.id] !== undefined) return derived[knob.id];
          return null;
        };
        const hideNullFor = (knob) => {
          const d = derived ? derived[knob.id] : null;
          return (d !== null && d !== undefined) ? [null] : [];
        };
        // Auto-gate CP sizes to the runtime derivation attn_cp_size = tp/dp
        // (mirrors apply's cpSizeTargetNow; `freeSize: true` opts out).
        const entriesFor = (knob) => {
          const vals = knob.values || [null];
          if (knob.id !== "cp" || knob.freeSize) return vals;
          const target = base.cpSizeTarget;
          if (target === null || target === undefined) return vals;
          return vals.map((entry) => {
            const v = (entry === null || typeof entry !== "object")
              ? entry : (entry.id !== undefined ? entry.id : entry.value);
            if (typeof v !== "number" || v <= 1 || v === target) return entry;
            const wrapped = (entry === null || typeof entry !== "object")
              ? { value: entry } : { ...entry };
            return {
              ...wrapped,
              disabled: true,
              disableReason: `SGLang derives the prefill-CP size as attn_cp_size = TP / DP-Attention (= ${target} here), so only that size can be enabled.`,
            };
          });
        };
        return (
          <div key={axisId} className="sg-pg-axis" style={s.axisRow}>
            <div className="sg-pg-row" style={s.compactRow}>
              <span className="sg-pg-axis-title" style={s.axisTitle}>Attention</span>
              <div className="sg-pg-row-controls">
                {knobs.map((knob) => {
                  const kc = h.evaluateChip(knob, base);
                  if (kc.hidden) return null;
                  // Mirror apply's forceOff: show the value the command actually
                  // gets, grayed, instead of a live-looking pick apply discards.
                  const forced = (knob.forceOff || []).find(
                    (r) => r && h.matchConstraint(base, r.when));
                  const fieldLabelId = `sg-pg-lbl-${axisId}-${knob.id}`;
                  return (
                    <span key={knob.id} className="sg-pg-field" style={s.field}>
                      <span id={fieldLabelId} style={s.fieldLabel}>{knob.label || knob.id.toUpperCase()}</span>
                      {renderSelect(forced ? false : knobDisplay(knob), entriesFor(knob),
                        (nv) => setKnob(knob.id, nv), base, labelFor(knob),
                        { selectId: `${axisId}-${knob.id}`,
                          labelId: fieldLabelId,
                          hideValues: hideNullFor(knob),
                          disabled: kc.disabled || !!forced,
                          disabledReason: forced ? forced.reason : kc.disableReason })}
                    </span>
                  );
                })}
              </div>
            </div>
          </div>
        );
      },
    },

    // ---- Axis: MoE Parallelism ----------------------------------------------
    // Backend single-select + EP numeric knob; either is optional. Picking the
    // "megamoe" backend reveals a Quantization sub-select (W4A8 / W4A4) in the same
    // row — W4A4 adds the FP4-activations server flag.
    moe: {
      initState: () => ({ backend: null, ep: null, mmQuant: null }),

      // One policy shared by rendering and command generation. Opt-in only:
      // other cookbooks retain their existing EP choices and inherited value.
      resolveEp: (value, fc, derived, cpSize) => {
        const coupled = !!fc.ep?.matchCp && cpSize > 1;
        const picked = value.ep ?? derived?.ep ?? null;
        return {
          coupled,
          ep: coupled ? (picked === cpSize ? cpSize : 1) : picked,
          entries: coupled ? [1, cpSize] : (fc.ep?.values || [null]),
        };
      },

      // Prefer --moe-a2a-backend over --moe-runner-backend when both present.
      // mmQuant is derived from the base flag (FP4 activations present → W4A4).
      deriveFromBase: (cell, fc, h) => {
        const flags = (cell && cell.flags) || [];
        const a2a    = h.findFlagArg(flags, "--moe-a2a-backend");
        const runner = h.findFlagArg(flags, "--moe-runner-backend");
        const w4a4 = h.hasFlag(flags, "--enable-w4a4-mxfp4-megamoe");
        return {
          backend: a2a || runner || null,
          ep: h.parseIntFlagAny(flags, h.EP_HEADS),
          mmQuant: w4a4 ? "w4a4" : "w4a8",
        };
      },

      apply: ({ flags, env, value, fc, sel, h, derived }) => {
        // A pick made before another axis changed (e.g. TP) can be disabled
        // under the live facts; drop it back to inherit, as the attention axis does.
        const facts = {
          ...(sel || {}),
          dpAttnOn: h.dpAttnOnIn(flags),
          cpOn: cpEnabledIn(flags),
          effTp: h.parseIntFlagAny(flags, h.TP_HEADS),
        };
        const pickBlocked = (entries, picked) => {
          const e = picked === null ? null : h.findEntry(entries || [], picked);
          return !!(e !== null && e !== undefined && h.evaluateChip(e, facts).disabled);
        };
        if (pickBlocked(fc.backend?.options, value.backend)) value = { ...value, backend: null };
        if (pickBlocked(fc.ep?.values, value.ep)) value = { ...value, ep: null };
        if (value.backend !== null) {
          flags = h.stripFlagsByFirstToken(flags, [
            "--moe-a2a-backend", "--moe-runner-backend",
          ]);
          // Backend options may carry their own env (e.g. the FlashInfer MXFP4
          // backend-specific path): strip every backend option's env keys, then
          // re-add the selected option's.
          const backendEnvKeys = [];
          for (const o of (fc.backend?.options || [])) {
            const allEnv = [...(o.env || []),
              ...(o.envOverrides || []).flatMap((r) => r.env || [])];
            for (const e of allEnv) backendEnvKeys.push(e.split("=")[0]);
          }
          if (backendEnvKeys.length) env = h.stripEnvByPrefix(env, backendEnvKeys);
          const opt = (fc.backend?.options || []).find((o) => o.id === value.backend);
          if (opt?.flags?.length) {
            flags = h.insertAfter(flags, h.ANCHOR_NEAR_DPATTN, opt.flags);
          }
          // `envWhen` scopes a backend option's env to the selections that need
          // it (same shape as a PD transfer backend's). MegaMoE is configured by
          // a different env family on ROCm than on Blackwell, so the option
          // carries the ROCm one and gates it on the hardware.
          const selectedEnv = backendEnv(opt, sel);
          if (selectedEnv.length
              && (!opt.envWhen || h.matchConstraint(sel, opt.envWhen))) {
            env = [...env, ...selectedEnv];
          }
        }
        // MegaMoE owns the MoE path: when the effective backend is megamoe, strip the
        // DeepEP dispatch + any prior MegaMoE quant settings, then re-add the
        // selected quant's flags/env. When the backend is explicitly switched
        // away from MegaMoE, only drop the MegaMoE quant settings (leave DeepEP
        // dispatch intact).
        // `hideHw` drops the quant SELECTION where its env family does not apply:
        // the ROCm FlyDSL MegaMoE path is configured by the backend option's own
        // env (`SGLANG_AMD_FLYDSL_MEGA_*`), not by the DeepGEMM per-rank token
        // budget these options set. The family STRIP stays unconditional — it is
        // what keeps a stale quant flag from surviving a backend switch — so the
        // gate is applied to the emit branches, not to `mq` itself.
        const mq = fc.megamoeQuant;
        const mqActive = !!mq && !(mq.hideHw || []).includes(sel && sel.hw);
        if (mq && (value.backend !== null || value.mmQuant != null)) {
          const quantKeys = [];
          const quantFlagHeads = [];
          for (const o of (mq.options || [])) {
            for (const e of (o.env || [])) quantKeys.push(e.split("=")[0]);
            for (const f of (o.flags || [])) quantFlagHeads.push(f.split(/[\s=]/)[0]);
          }
          flags = h.stripFlagsByFirstToken(flags, quantFlagHeads);
          const effBackend = value.backend !== null
            ? value.backend : (derived && derived.backend);
          if (effBackend === "megamoe" && mqActive) {
            env = h.stripEnvByPrefix(env, [...(mq.stripEnv || []), ...quantKeys]);
            const quant = value.mmQuant != null
              ? value.mmQuant : ((derived && derived.mmQuant) || "w4a8");
            const opt = (mq.options || []).find((o) => o.id === quant);
            if (opt?.flags?.length) {
              flags = h.insertAfter(flags, h.ANCHOR_NEAR_MOE, opt.flags);
            }
            if (opt?.env?.length) env = [...env, ...opt.env];
          } else if (value.backend !== null) {
            env = h.stripEnvByPrefix(env, quantKeys);
          }
        }
        const cpSize = cpEnabledIn(flags) ? h.parseIntFlag(flags, "--attn-cp-size") : 1;
        const epState = AXIS_HANDLERS.moe.resolveEp(value, fc, derived, cpSize);
        if (value.ep !== null || epState.coupled) {
          const epHead = h.flagSpelling(flags, h.EP_HEADS, "--ep");
          flags = h.stripFlagsByFirstToken(flags, h.EP_HEADS);
          if (epState.ep > 1) {
            flags = h.insertAfter(flags, h.ANCHOR_NEAR_MOE, [`${epHead} ${epState.ep}`]);
          }
        }
        if (fc.ep?.denseTpMatchesCp && cpSize > 1) {
          flags = h.stripFlagsByFirstToken(flags, ["--moe-dense-tp-size"]);
          if (epState.ep > 1) {
            flags = h.insertAfter(flags, h.ANCHOR_NEAR_MOE, [`--moe-dense-tp-size ${cpSize}`]);
          }
        }
        return { flags, env };
      },

      render: ({ axisId, value, setValue, fc, base, s, renderSelect, derived }) => {
        if (!fc.backend && !fc.ep) return null;
        const epState = AXIS_HANDLERS.moe.resolveEp(value, fc, derived, base.effCp);
        const setSlot = (k, v) => setValue({ ...value, [k]: v });
        // Display: explicit > derived > null.
        const slotDisplay = (k) => {
          const v = value[k];
          if (v !== null && v !== undefined) return v;
          if (derived && derived[k] !== undefined) return derived[k];
          return null;
        };
        const hideNull = (k) => {
          const d = derived ? derived[k] : null;
          return (d !== null && d !== undefined) ? [null] : [];
        };
        // Hide the MegaMoE backend option where its requiresHw / excludesStrategy exclude this base.
        const mmOpt = (fc.backend?.options || []).find((o) => o.id === "megamoe");
        const mmAvail = !!mmOpt
          && (!mmOpt.requiresHw || mmOpt.requiresHw.includes(base.hw))
          && (!mmOpt.excludesStrategy || !mmOpt.excludesStrategy.includes(base.strategy));
        const backendIsMega = slotDisplay("backend") === "megamoe";
        // `ep.showWhen` (function of base) drops the whole EP select on bases
        // where EP is not a supported lever (e.g. the single-shape A3 Series recipe).
        const epShown = !!fc.ep
          && !(typeof fc.ep.showWhen === "function" && !fc.ep.showWhen(base));
        return (
          <div key={axisId} className="sg-pg-axis" style={s.axisRow}>
            <div className="sg-pg-row" style={s.compactRow}>
              <span className="sg-pg-axis-title" style={s.axisTitle}>MoE</span>
              <div className="sg-pg-row-controls">
                {fc.backend && (
                  <span className="sg-pg-field" style={s.field}>
                    <span id={`sg-pg-lbl-${axisId}-backend`} style={s.fieldLabel}>Backend</span>
                    {renderSelect(slotDisplay("backend"), fc.backend.options || [],
                      (v) => setSlot("backend", v), base, undefined,
                      { selectId: `${axisId}-backend`, labelId: `sg-pg-lbl-${axisId}-backend`, hideValues: [...hideNull("backend"), ...(mmAvail ? [] : ["megamoe"])] })}
                  </span>
                )}
                {fc.megamoeQuant && backendIsMega
                  && !(fc.megamoeQuant.hideHw || []).includes(base.hw) && (
                  <span className="sg-pg-field" style={s.field}>
                    <span id={`sg-pg-lbl-${axisId}-megamoe`} style={s.fieldLabel}>Quantization</span>
                    {renderSelect(
                      value.mmQuant != null ? value.mmQuant : ((derived && derived.mmQuant) || "w4a8"),
                      fc.megamoeQuant.options || [],
                      (v) => setSlot("mmQuant", v), base, undefined,
                      { selectId: `${axisId}-megamoe`, labelId: `sg-pg-lbl-${axisId}-megamoe` })}
                  </span>
                )}
                {epShown && (
                  <span className="sg-pg-field" style={s.field}>
                    <span id={`sg-pg-lbl-${axisId}-ep`} style={s.fieldLabel}>{fc.ep.label || "EP"}</span>
                    {renderSelect(epState.ep, epState.entries,
                      (v) => setSlot("ep", v), base, undefined,
                      { selectId: `${axisId}-ep`, labelId: `sg-pg-lbl-${axisId}-ep`, hideValues: hideNull("ep") })}
                  </span>
                )}
              </div>
            </div>
          </div>
        );
      },
    },

    // ---- Axis: Parsers ------------------------------------------------------
    // Per-item toggles (tri-state: null = inherit). Strips only when overridden,
    // then re-emits one item.flag per toggled-on item.
    parsers: {
      initState: (fc) => {
        const out = {};
        for (const item of (fc.items || [])) out[item.id] = item.default ?? null;
        return out;
      },

      deriveFromBase: (cell, fc, h) => {
        const flags = (cell && cell.flags) || [];
        const out = {};
        for (const item of (fc.items || [])) {
          const prefix = item.flag.split(/[\s=]/)[0];
          out[item.id] = h.hasFlag(flags, prefix);
        }
        return out;
      },

      apply: ({ flags, env, value, fc, h, derived }) => {
        const items = fc.items || [];
        // Effective state per item: explicit > derived > false. Skip
        // strip+emit when nothing differs from base.
        const eff = {};
        const baseOf = {};
        const cur = value || {};
        for (const item of items) {
          baseOf[item.id] = derived ? !!derived[item.id] : false;
          const v = cur[item.id];
          eff[item.id] = (v === null || v === undefined) ? baseOf[item.id] : v;
        }
        const anyOverride = items.some((it) => eff[it.id] !== baseOf[it.id]);
        if (!anyOverride) return { flags, env };
        flags = h.stripFlagsByFirstToken(flags, ["--reasoning-parser", "--tool-call-parser"]);
        const adds = [];
        for (const item of items) {
          if (eff[item.id]) adds.push(item.flag);
        }
        if (adds.length) flags = h.insertBeforeTail(flags, adds);
        return { flags, env };
      },

      render: ({ axisId, value, setValue, fc, base, s, h, renderChip, renderAxisNote, derived }) => {
        const visible = (fc.items || [])
          .map((item) => ({ item, c: h.evaluateChip(item, base) }))
          .filter(({ c }) => !c.hidden);
        if (visible.length === 0) return null;
        const cur = value || {};
        // Effective on/off: explicit pick > derived > off.
        const effOn = (id) => {
          const v = cur[id];
          if (v !== null && v !== undefined) return v;
          if (derived && derived[id] !== undefined) return derived[id];
          return false;
        };
        return (
          <div key={axisId} className="sg-pg-axis" style={s.axisRow}>
            <div className="sg-pg-row" style={s.compactRow}>
              <span className="sg-pg-axis-title" style={s.axisTitle}>Parsers</span>
              <div className="sg-pg-row-controls">
                {visible.map(({ item, c }) => (
                  <span key={item.id} className="sg-pg-field" style={s.field}>
                    {renderChip(item.label, effOn(item.id), true,
                      () => setValue({ ...cur, [item.id]: !effOn(item.id) }),
                      { isToggle: true, disabled: c.disabled, disabledReason: c.disableReason })}
                  </span>
                ))}
              </div>
            </div>
          </div>
        );
      },
    },

    // ---- Axis: Speculative Decoding -----------------------------------------
    // Single-select. "current" = leave base untouched, "off" = strip (greedy),
    // <other> = strip + splice option.flags.
    speculative: {
      initState: () => "current",

      deriveFromBase: (cell, fc) => {
        const flags = (cell && cell.flags) || [];
        const options = fc.options || [];
        const baseSpec = flags.filter((flag) =>
          LEGACY_SPECULATIVE_PRESET_HEADS.has(flag.split(/[\s=]/)[0]));
        if (baseSpec.length === 0) return "off";
        for (const opt of options) {
          if (!opt.flags || opt.flags.length !== baseSpec.length) continue;
          const ok = opt.flags.every((pf) => baseSpec.includes(pf));
          if (ok) return opt.id;
        }
        // Resolved PD recipes display their inherited algorithm even when
        // their block size is tuned.
        if (cell.pd) {
          const algorithm = flags.find((f) => f.startsWith("--speculative-algorithm "));
          const algorithmOnly = options.find((opt) =>
            opt.flags && opt.flags.length === 1 && opt.flags[0] === algorithm);
          if (algorithmOnly) return algorithmOnly.id;
        }

        // Try the full flag list for presets with additional parameters, such as DFlash2.
        const speculativeFlags = flags.filter(isSpeculativeFlag).sort();
        const exactMatches = options.filter((opt) =>
          opt.flags?.length === speculativeFlags.length &&
          [...opt.flags].sort().every((flag, i) => flag === speculativeFlags[i]));
        return exactMatches.length === 1 ? exactMatches[0].id : "current";
      },

      apply: (args) => applySpeculativeOption(args),

      render: ({ axisId, value, setValue, fc, base, s, h, renderChip, renderAxisNote, derived }) => {
        const opts = fc.options || [];
        if (!opts.length) return null;
        // Display: explicit pick (!= "current") > derived.
        const display = (value !== "current") ? value
                       : (derived ? derived : "current");
        // Hide "current" when derive resolved to a real preset.
        const hideCurrent = !!(derived && derived !== "current");
        const visible = opts
          .map((opt) => h.evaluateChip(opt, base))
          .filter((c) => !c.hidden && !(hideCurrent && c.value === "current"));
        if (visible.length === 0) return null;
        // An option may carry a `note`: a prerequisite the reader must act on
        // before the composed command runs at all (an algorithm whose support
        // is not in the page's pinned image yet, a draft checkpoint to fetch).
        // Shown only for the option in effect, so the card stays a chip row
        // until the pick actually needs something.
        const note = (visible.find((c) => c.value === display) || {}).note;
        const enabledOpts = visible.filter((c) => !c.disabled);
        const firstTabVal = enabledOpts.some((c) => c.value === display)
          ? display
          : (enabledOpts[0] ? enabledOpts[0].value : null);
        const onRadioArrow = (e, curVal) => {
          if (!enabledOpts.length) return;
          const idx = enabledOpts.findIndex((c) => c.value === curVal);
          let nextIdx = -1;
          if (e.key === "ArrowRight" || e.key === "ArrowDown") {
            nextIdx = (idx + 1) % enabledOpts.length;
          } else if (e.key === "ArrowLeft" || e.key === "ArrowUp") {
            nextIdx = (idx - 1 + enabledOpts.length) % enabledOpts.length;
          } else if (e.key === "Home") {
            nextIdx = 0;
          } else if (e.key === "End") {
            nextIdx = enabledOpts.length - 1;
          }
          if (nextIdx === -1) return;
          e.preventDefault();
          const nextOpt = enabledOpts[nextIdx];
          setValue(nextOpt.value);
          const group = e.currentTarget.closest('[role="radiogroup"]');
          const nextEl = group && group.querySelector(`[data-radio-val="${CSS.escape(String(nextOpt.value))}"]`);
          if (nextEl && typeof nextEl.focus === "function") nextEl.focus();
        };
        const titleId = `sg-pg-title-${axisId}`;
        return (
          <div key={axisId} className="sg-pg-axis" style={s.axisRow}>
            <div className="sg-pg-row" style={s.compactRow}>
              <span id={titleId} className="sg-pg-axis-title" style={s.axisTitle}>Speculative</span>
              <div className="sg-pg-row-controls" role="radiogroup" aria-labelledby={titleId}>
                {visible.map((c) => (
                  <span key={c.value} className="sg-pg-field" style={s.field}>
                    {renderChip(c.label, display, c.value,
                      () => setValue(c.value),
                      { disabled: c.disabled, disabledReason: c.disableReason,
                        tabIndex: !c.disabled && c.value === firstTabVal ? 0 : -1,
                        onRadioArrow })}
                  </span>
                ))}
              </div>
            </div>
            {note && renderAxisNote(note)}
          </div>
        );
      },
    },

    // ---- Axis: PD Disaggregation --------------------------------------------
    // Role (off/prefill/decode) + transfer backend + optional IB device.
    // Owns the `--disaggregation-*` flags (unconditional strip). A backend may
    // carry hw-gated env (transferBackends[].env + .envWhen).
    pdDisagg: {
      // The transport default is the config's first entry that is VISIBLE for
      // this selection, so a model whose recipes standardize on one backend does
      // not silently start on another. Skipping hidden entries is what lets a
      // transport be listed first for the platform it belongs to without
      // becoming the default on platforms that hide it. An entry with
      // `defaultWhen` takes over for the selections it matches (e.g. the rdmaN
      // NIC list on ROCm).
      initState: (fc, base) => {
        const visible = (entries) => (entries || []).filter((e) =>
          e && !(e.hide && base && matchConstraint(base, e.hide)));
        const pick = (entries) => (entries || []).find((e) =>
          e && e.defaultWhen && base && matchConstraint(base, e.defaultWhen));
        const backends = visible(fc && fc.transferBackends);
        const cell = findCell(config.cells, base || {});
        return {
          mode: cell && cell.pd ? cell.pdMode : "off",
          transferBackend: (pick(backends) || backends[0] || {}).id || "mooncake",
          ibDevice: (pick(visible(fc && fc.ibDevices)) || {}).id || "auto",
        };
      },

      apply: ({ flags, env, value, sel, fc, h }) => {
        const cell = findCell(config.cells, sel);
        if (cell && cell.pd) {
          const replace = (head, arg) => {
            const line = arg ? `${head} ${arg}` : null;
            const present = flags.some((f) => f.split(/[\s=]/)[0] === head);
            flags = flags.flatMap((f) => f.split(/[\s=]/)[0] === head ? (line ? [line] : []) : [f]);
            if (!present && line) flags = h.insertBeforeTail(flags, [line]);
          };
          replace("--disaggregation-transfer-backend", value.transferBackend);
          replace("--disaggregation-ib-device", value.ibDevice === "auto" ? null : value.ibDevice);
          return { flags, env };
        }
        // The bootstrap port is the base cell's to choose — the router's
        // --prefill positional has to match it — so carry it across the strip
        // rather than dropping it and silently falling back to the default.
        const bootstrapPort = h.findFlagArg(flags, "--disaggregation-bootstrap-port");
        flags = h.stripFlagsByFirstToken(flags, [
          "--disaggregation-mode", "--disaggregation-transfer-backend",
          "--disaggregation-ib-device", "--disaggregation-bootstrap-port",
        ]);
        env = h.stripEnvByPrefix(env, fc.stripEnv || []);
        const backends = fc.transferBackends || [];
        // A config that omits `modes` has the role on the Deploy panel instead;
        // this card then only tunes the transport for whatever role is selected.
        const mode = (fc.modes || []).length
          ? value.mode
          : ((sel && sel.pdMode) || "off");

        if (mode === "prefill" || mode === "decode") {
          // PD and some speculative algorithms cannot run together. Keep the
          // PD card reachable for a speculative base recipe, then make the
          // user's explicit PD-role selection win by removing the whole
          // speculative flag family before composing the role command.
          const specAlgorithm = (h.findFlagArg(
            flags, "--speculative-algorithm") || "").toUpperCase();
          if ((fc.incompatibleSpeculativeAlgorithms || []).includes(specAlgorithm)) {
            flags = flags.filter((flag) =>
              !flag.split(/[\s=]/)[0].startsWith("--speculative-"));
          }
          const backend = value.transferBackend || (backends[0] || {}).id || "mooncake";
          const adds = [
            `--disaggregation-mode ${mode}`,
            `--disaggregation-transfer-backend ${backend}`,
          ];
          // Re-emitted in the base cell's own order, so an untouched Prefill
          // recipe renders byte-identical to the Deploy panel.
          if (bootstrapPort) {
            adds.push(`--disaggregation-bootstrap-port ${bootstrapPort}`);
          }
          if (value.ibDevice && value.ibDevice !== "auto") {
            adds.push(`--disaggregation-ib-device ${value.ibDevice}`);
          }
          // A `modes[]` entry may declare `flags` / `env` that only the PD role
          // it names needs (the prefill worker's balance policy, the decode
          // worker's polling interval, ...). Strip the same heads first so the
          // role's value wins over a base cell that sets one for its own
          // reasons, instead of emitting the flag twice. This runs only inside
          // the role branch: applyAllDeltas re-seeds from the base cell on every
          // render, so a base flag is never left over from an earlier selection
          // and must not be stripped when the role is Off.
          const modeMeta = (fc.modes || []).find((m) => m.id === mode);
          // A role may scope its flags/env to a subset of hardware via `when`
          // (same shape as a backend's `envWhen`), so a ROCm-only prefill recipe
          // doesn't leak onto CUDA. Absent `when`, the role applies everywhere.
          //
          // `roleOverrides: [{when, mode, flags, env}]` then re-specifies a role
          // for a narrower selection — a second operating point (low-latency vs
          // high-throughput sizing) is a different flag set for the SAME role,
          // so it belongs here rather than as a duplicate entry in the Mode
          // select. First match wins and replaces the role's own flags/env.
          const roleOverride = (fc.roleOverrides || []).find((r) =>
            r && r.mode === mode && r.when && h.matchConstraint(sel, r.when));
          const roleSpec = roleOverride || modeMeta;
          const modeGate = roleOverride ? null : (modeMeta && modeMeta.when);
          const modeOk = !modeGate || Object.keys(modeGate).every(
            (k) => (modeGate[k] || []).includes(sel[k]));
          if (modeOk && roleSpec && roleSpec.flags && roleSpec.flags.length) {
            // In-place substitution, the same policy flagSelects uses: a flag
            // the base cell already carries changes value WHERE IT STANDS, so
            // the rendered command keeps the base cell's argument order and the
            // diff shows one changed line instead of a removal mid-command plus
            // an addition at the end. Only flags the base cell does not have
            // join `adds` and append before the --host/--port tail.
            const byHead = new Map();
            for (const f of roleSpec.flags) {
              const t = f.split(/[\s=]/)[0];
              if (!byHead.has(t)) byHead.set(t, []);
              byHead.get(t).push(f);
            }
            const consumed = new Set();
            const next = [];
            for (const f of flags) {
              const t = f.split(/[\s=]/)[0];
              if (!byHead.has(t)) { next.push(f); continue; }
              if (consumed.has(t)) continue;      // drop a duplicate head
              consumed.add(t);
              for (const r of byHead.get(t)) next.push(r);
            }
            flags = next;
            for (const [t, fs] of byHead) {
              if (!consumed.has(t)) adds.push(...fs);
            }
          }
          // `stripFlags` / `stripEnv` drop base-cell flags and env keys the role
          // has no use for (an aggregated-serving knob, a comm scheme the role's
          // MoE backend replaces) without re-emitting a value of its own.
          if (modeOk && roleSpec && roleSpec.stripFlags && roleSpec.stripFlags.length) {
            flags = h.stripFlagsByFirstToken(flags, roleSpec.stripFlags);
          }
          // Single-host needs no --dist-init-addr: prefill/decode derive their
          // ZMQ/dist ports from the role-specific --port (spaced 100 apart, see
          // PD_PORTS), so the ranges don't overlap. Multi-node still gets a
          // cross-node --dist-init-addr from the renderer.
          flags = h.insertBeforeTail(flags, adds);

          // Role-specific serving port so the router's prefill / decode targets
          // line up (and prefill+decode don't collide on a single host). When
          // the base cell already carries this PD role, renderCommandLines
          // applies the role port so untouched flags stay matched to baseCell.
          if (sel.pdMode !== mode) {
            const servePort = PD_PORTS[mode].serve;
            flags = flags.map((f) =>
              f.split(/[\s=]/)[0] === "--port" ? `--port ${servePort}` : f);
          }

          // `stripEnv` drops BASE-CELL env keys the role re-values, so a role
          // that disagrees with the base on a key emits one assignment rather
          // than two conflicting ones (the appends below de-dupe on the whole
          // `K=V` string, not on the key). It runs before the transport and role
          // env are merged in: those are the role's own values and are never the
          // thing being stripped.
          if (modeOk && roleSpec && roleSpec.stripEnv && roleSpec.stripEnv.length) {
            env = h.stripEnvByPrefix(env, roleSpec.stripEnv);
          }
          // Add the selected backend's env (gated by hw via `envWhen`), keeping
          // any the base cell already carries in place. We don't strip base env
          // (e.g. gb200 NCCL_*): a blanket strip would drop it when PD is off and
          // show a spurious remove+add in the diff. apply is pure from baseEnv, so
          // no stale backend env accumulates across renders.
          const meta = backends.find((b) => b.id === backend);
          const selectedEnv = backendEnv(meta, sel);
          if (meta && selectedEnv.length) {
            const gate = meta.envWhen;
            const ok = !gate || Object.keys(gate).every(
              (k) => (gate[k] || []).includes(sel[k]));
            if (ok) env = [...env, ...selectedEnv.filter((e) => !env.includes(e))];
          }
          // Same for env declared on the selected role.
          if (modeOk && roleSpec && roleSpec.env && roleSpec.env.length) {
            env = [...env, ...roleSpec.env.filter((e) => !env.includes(e))];
          }
        }
        return { flags, env };
      },

      getRenderHints: (value, fc, context) => {
        const specAlgorithm = (context.h.findFlagArg(
          context.flags, "--speculative-algorithm") || "").toUpperCase();
        if ((fc.incompatibleSpeculativeAlgorithms || []).includes(specAlgorithm)) {
          return null;
        }
        const cell = findCell(config.cells, context.sel);
        const mode = cell && cell.pd ? cell.pdMode : value.mode;
        if (mode === "prefill" || mode === "decode") {
          return { pdMode: mode };
        }
        return null;
      },

      render: ({ axisId, value, setValue, fc, base, s, h, renderSelect, renderAxisNote }) => {
        const setSlot = (k, v) => setValue({ ...value, [k]: v });
        const showModes = (fc.modes || []).length > 0 && !findCell(config.cells, base)?.pd;
        const showBackends = (fc.transferBackends || []).length > 0;
        const showIb       = (fc.ibDevices        || []).length > 0;
        if (!showModes && !showBackends && !showIb) return null;
        // `notes: [{when, mode, text}]` — a prerequisite the role needs from
        // another card, surfaced only while the selection actually trips it.
        // `when` matches against constraintBase, so it can key off cross-axis
        // facts like dpAttnOn, not just the five cell dimensions.
        const note = (fc.notes || []).find(
          (n) => n && (!n.mode || [].concat(n.mode).includes(value.mode))
                 && h.matchConstraint(base, n.when));
        return (
          <div key={axisId} className="sg-pg-axis" style={s.axisRow}>
            <div className="sg-pg-row" style={s.compactRow}>
              <span className="sg-pg-axis-title" style={s.axisTitle}>PD Disagg</span>
              <div className="sg-pg-row-controls">
                {showModes && (
                  <span className="sg-pg-field" style={s.field}>
                    <span id={`sg-pg-lbl-${axisId}-mode`} style={s.fieldLabel}>Mode</span>
                    {renderSelect(value.mode, fc.modes,
                      (v) => setSlot("mode", v), base, undefined,
                      { selectId: `${axisId}-mode`, labelId: `sg-pg-lbl-${axisId}-mode` })}
                  </span>
                )}
                {showBackends && (
                  <span className="sg-pg-field" style={s.field}>
                    <span id={`sg-pg-lbl-${axisId}-transfer`} style={s.fieldLabel}>Transfer Backend</span>
                    {renderSelect(value.transferBackend, fc.transferBackends,
                      (v) => setSlot("transferBackend", v), base, undefined,
                      { selectId: `${axisId}-transfer`, labelId: `sg-pg-lbl-${axisId}-transfer` })}
                  </span>
                )}
                {showIb && (
                  <span className="sg-pg-field" style={s.field}>
                    <span id={`sg-pg-lbl-${axisId}-ib`} style={s.fieldLabel}>IB Device</span>
                    {renderSelect(value.ibDevice, fc.ibDevices,
                      (v) => setSlot("ibDevice", v), base, undefined,
                      { selectId: `${axisId}-ib`, labelId: `sg-pg-lbl-${axisId}-ib` })}
                  </span>
                )}
              </div>
            </div>
            {note && renderAxisNote(note.text)}
          </div>
        );
      },
    },

    // ---- Axis: HiSparse (hierarchical sparse attention) ---------------------
    // Enable + host_to_device_ratio. Owns `--enable-hisparse`/`--hisparse-config`
    // plus fc.requiredFlags (unconditional strip, re-added when enabled).
    // Decode-only: gated on PD-Disagg mode == "decode" in both render and apply.
    hisparse: {
      initState: (fc) => ({ enable: false, hostRatio: (fc && fc.defaultHostRatio) || null }),

      apply: ({ flags, env, value, fc, h }) => {
        const ownedHeads = [
          "--enable-hisparse", "--hisparse-config",
          ...((fc.requiredFlags || []).map((f) => f.split(/\s/)[0])),
        ];
        flags = h.stripFlagsByFirstToken(flags, ownedHeads);
        // Decode gate: pdDisagg runs first and inserts this flag.
        const isDecode = flags.includes("--disaggregation-mode decode");
        if (value.enable && isDecode) {
          const ratio = (value.hostRatio !== null && value.hostRatio !== undefined)
            ? value.hostRatio
            : (fc.defaultHostRatio || 10);
          const cfg = { ...(fc.config || {}), host_to_device_ratio: ratio };
          const adds = [
            ...(fc.requiredFlags || []),
            "--enable-hisparse",
            `--hisparse-config '${JSON.stringify(cfg)}'`,
          ];
          flags = h.insertBeforeTail(flags, adds);
        }
        return { flags, env };
      },

      render: ({ axisId, value, setValue, fc, base, s, renderChip, renderSelect }) => {
        if (base.pdMode !== "decode") return null;
        const setSlot = (k, v) => setValue({ ...value, [k]: v });
        const hasRatios = (fc.hostRatios || []).length > 0;
        return (
          <div key={axisId} className="sg-pg-axis" style={s.axisRow}>
            <div className="sg-pg-row" style={s.compactRow}>
              <span className="sg-pg-axis-title" style={s.axisTitle}>HiSparse</span>
              <div className="sg-pg-row-controls">
                {typeof fc.showWhen !== "function" && (
                  <span className="sg-pg-field" style={s.field}>
                    {renderChip("Enable", value.enable, true,
                      () => setSlot("enable", !value.enable), { isToggle: true })}
                  </span>
                )}
                {hasRatios && (
                  <span className="sg-pg-field" style={s.field}>
                    <span id={`sg-pg-lbl-${axisId}-host-ratio`} style={s.fieldLabel}>Host Ratio</span>
                    {renderSelect(value.hostRatio, fc.hostRatios,
                      (v) => setSlot("hostRatio", v), base, undefined,
                      { selectId: `${axisId}-host-ratio`, labelId: `sg-pg-lbl-${axisId}-host-ratio` })}
                  </span>
                )}
              </div>
            </div>
          </div>
        );
      },
    },

    // ---- Axis: Hierarchical KV Cache ----------------------------------------
    // Enable + optional backend + write policy. `null` inherits the base cell,
    // so a verified HiCache recipe remains byte-identical until it is changed.
    hicache: {
      initState: () => ({ enable: null, backend: null, writePolicy: "auto" }),

      deriveFromBase: (cell, fc, h) => {
        const flags = (cell && cell.flags) || [];
        return {
          enable: h.hasFlag(flags, "--enable-hierarchical-cache"),
          backend: h.findFlagArg(flags, "--hicache-storage-backend"),
          writePolicy: h.findFlagArg(flags, "--hicache-write-policy") || "auto",
        };
      },

      apply: ({ flags, env, value, fc, sel, h, derived }) => {
        if (fc.excludesHw && sel && fc.excludesHw.includes(sel.hw)) return { flags, env };
        const excludedRole = fc.excludesPdModes?.includes(
          sel?.pdMode || h.findFlagArg(flags, "--disaggregation-mode") || "off");
        // When the Deploy panel owns enablement (`showWhen`), the base already
        // carries a complete, verified hicache recipe. Rebuilding it from this
        // axis's own defaults would silently swap ratio/layout/io-backend, so
        // only the two knobs this card actually exposes are touched.
        if (!excludedRole && typeof fc.showWhen === "function") {
          const set = (name, val) => {
            flags = h.stripFlagsByFirstToken(flags, [name]);
            if (val) flags = h.insertBeforeTail(flags, [`${name} ${val}`]);
          };
          if (value.backend) set("--hicache-storage-backend", value.backend);
          if (value.writePolicy && value.writePolicy !== "auto") {
            set("--hicache-write-policy", value.writePolicy);
          }
          return { flags, env };
        }

        const hasOverride = value.enable !== null
          || value.backend !== null
          || (value.writePolicy && value.writePolicy !== "auto");
        if (!excludedRole && !hasOverride) return { flags, env };

        const backendOptions = fc.backends || [];
        const ownedHeads = [
          ...HICACHE_HEADS,
          ...((fc.requiredFlags || []).map((f) => f.split(/\s/)[0])),
          ...backendOptions.flatMap((o) => (o.flags || []).map((f) => f.split(/\s/)[0])),
        ];
        const ownedEnvKeys = [
          ...(fc.requiredEnv || []),
          ...backendOptions.flatMap((o) => o.env || []),
        ].map((e) => e.split("=")[0]);
        flags = h.stripFlagsByFirstToken(flags, ownedHeads);
        if (ownedEnvKeys.length) env = h.stripEnvByPrefix(env, ownedEnvKeys);
        if (excludedRole) return { flags, env };

        const enabled = value.enable !== null
          ? value.enable : !!(derived && derived.enable);
        const backend = value.backend !== null
          ? value.backend
          : ((derived && derived.backend) || fc.defaultBackend || null);
        if (enabled) {
          const isAmd = sel && /^mi\d/.test(sel.hw);
          const pdMode = h.findFlagArg(flags, "--disaggregation-mode") || "off";
          const pdBackend = h.findFlagArg(flags, "--disaggregation-transfer-backend");
          const roleOverride = (fc.roleOverrides || []).find((item) => {
            if (!item || item.mode !== pdMode) return false;
            if (item.transferBackend && item.transferBackend !== pdBackend) return false;
            return !item.when || h.matchConstraint(sel, item.when);
          });
          // Per-hardware io override: fc.ioByHw[hw] = { memLayout, ioBackend, ratio,
          // writePolicy?, prefetchPolicy?, storage? } (storage: false = host tier only,
          // no storage backend flags). fc.amdIo is the legacy AMD-only form.
          const hwIo = sel && fc.ioByHw && fc.ioByHw[sel.hw];
          const amdIo = roleOverride || hwIo || (isAmd && fc.amdIo);
          const ratio = (amdIo && amdIo.ratio) || 2;
          const useAmdIo = !!(amdIo && (isAmd || hwIo));
          const storageAllowed = !(hwIo && hwIo.storage === false);
          const adds = [
            "--enable-hierarchical-cache",
            `--hicache-ratio ${ratio}`,
          ];
          if (!useAmdIo) {
            adds.push("--hicache-size 0");
          }
          // Per-model configs can declare fc.amdIo = { memLayout, ioBackend, ratio }
          // for AMD ROCm overrides (e.g. page_first_direct + direct on MI355X).
          // Default (NVIDIA): page_first_direct + direct, ratio 2.
          if (useAmdIo) {
            adds.push(`--hicache-mem-layout ${amdIo.memLayout}`,
                      `--hicache-io-backend ${amdIo.ioBackend}`);
          } else if (backend) {
            adds.push("--hicache-mem-layout page_first_direct",
                      "--hicache-io-backend direct");
          }
          const writePolicy = (value.writePolicy && value.writePolicy !== "auto")
            ? value.writePolicy : ((amdIo && amdIo.writePolicy) || "write_through");
          adds.push(`--hicache-write-policy ${writePolicy}`);
          // When amdStorageFileOnly is set, AMD emits storage flags only for "file".
          if (storageAllowed && ((isAmd && fc.amdStorageFileOnly) ? backend === "file" : !!backend)) {
            adds.push(`--hicache-storage-backend ${backend}`,
                      `--hicache-storage-prefetch-policy ${(amdIo && amdIo.prefetchPolicy) || "wait_complete"}`);
          } else if (amdIo && amdIo.prefetchPolicy) {
            adds.push(`--hicache-storage-prefetch-policy ${amdIo.prefetchPolicy}`);
          }
          const backendOption = backendOptions.find((o) => o.id === backend);
          adds.push(...(backendOption?.flags || []), ...(fc.requiredFlags || []));
          // A decode server disables its radix cache unless this flag is set, and
          // sglang rejects --enable-hierarchical-cache with the radix cache off.
          if (pdMode === "decode"
            && !h.hasFlag(flags, "--disaggregation-decode-enable-radix-cache")) {
            adds.push("--disaggregation-decode-enable-radix-cache");
          }
          flags = h.insertBeforeTail(flags, adds);
          env = [
            ...env,
            ...(backendOption?.env || []),
            ...(fc.requiredEnv || []),
          ];
        }
        return { flags, env };
      },

      render: ({ axisId, value, setValue, fc, base, s, renderChip, renderSelect, derived }) => {
        if (fc.excludesHw && fc.excludesHw.includes(base.hw)) return null;
        if (fc.excludesPdModes?.includes(base.pdMode)) return null;
        const setSlot = (k, v) => setValue({ ...value, [k]: v });
        const hasBackends = (fc.backends || []).length > 0;
        const hasPolicies = (fc.writePolicies || []).length > 0;
        const enabled = value.enable !== null
          ? value.enable : !!(derived && derived.enable);
        const hasAutoBackend = (fc.backends || []).some((o) => o.id === null);
        const backend = value.backend !== null
          ? value.backend
          : (hasAutoBackend ? null : ((derived && derived.backend) || fc.defaultBackend || null));
        const writePolicy = value.writePolicy !== "auto"
          ? value.writePolicy : ((derived && derived.writePolicy) || "auto");
        return (
          <div key={axisId} className="sg-pg-axis" style={s.axisRow}>
            <div className="sg-pg-row" style={s.compactRow}>
              <span className="sg-pg-axis-title" style={s.axisTitle}>HiCache</span>
              <div className="sg-pg-row-controls">
                {typeof fc.showWhen !== "function" && (
                  <span className="sg-pg-field" style={s.field}>
                    {renderChip("Enable", enabled, true,
                      () => setSlot("enable", !enabled), { isToggle: true })}
                  </span>
                )}
                {hasBackends && (
                  <span className="sg-pg-field" style={s.field}>
                    <span id={`sg-pg-lbl-${axisId}-backend`} style={s.fieldLabel}>Storage</span>
                    {renderSelect(backend, fc.backends,
                      (v) => setSlot("backend", v), base, undefined,
                      { selectId: `${axisId}-backend`, labelId: `sg-pg-lbl-${axisId}-backend` })}
                  </span>
                )}
                {hasPolicies && (
                  <span className="sg-pg-field" style={s.field}>
                    <span id={`sg-pg-lbl-${axisId}-write-policy`} style={s.fieldLabel}>Write</span>
                    {renderSelect(writePolicy, fc.writePolicies,
                      (v) => setSlot("writePolicy", v), base, undefined,
                      { selectId: `${axisId}-write-policy`, labelId: `sg-pg-lbl-${axisId}-write-policy` })}
                  </span>
                )}
              </div>
            </div>
          </div>
        );
      },
    },

    // ---- Axis: UMBP (unified cache external linker) -------------------------
    // A SIBLING of HiCache, not a tier inside it: the unified radix tree loads
    // and offloads straight against an external store with no host cache tier,
    // and sglang refuses the pair outright (arg_groups/hicache_hook.py raises on
    // --enable-hierarchical-cache or --hicache-storage-backend alongside it).
    // So enabling this strips the whole HiCache family instead of layering on
    // it, and it is declared after hicache so that strip runs last.
    umbp: {
      initState: () => ({ enable: null, backend: null }),

      deriveFromBase: (cell, fc, h) => {
        const flags = (cell && cell.flags) || [];
        return {
          enable: h.hasFlag(flags, "--enable-unified-cache-external-linker"),
          backend: h.findFlagArg(flags, "--unified-cache-external-linker-backend"),
        };
      },

      apply: ({ flags, env, value, fc, sel, h, derived }) => {
        const roleOverride = umbpRoleOverride(fc, sel, h);
        const inherited = derived && derived.enable && findCell(config.cells, sel)?.pd;
        const ownsOptimisticPrefill = inherited || exclusiveGroupsFor("umbp", sel).length > 0;
        // Returning to the inherited settings is a no-op even when the UI
        // stores explicit true / the original backend after a toggle. Keep
        // the current order (and any unrelated playground overrides).
        if (inherited && value.enable !== false
          && (value.backend === null || value.backend === derived.backend)
          && h.hasFlag(flags, "--enable-unified-cache-external-linker")
          && !h.hasFlag(flags, "--enable-hierarchical-cache")) return { flags, env };
        const linkerConfig = h.findFlagArg(flags, "--unified-cache-external-linker-config");
        const optimisticPrefill = h.findFlagArg(flags, "--optimistic-prefill-attempts");
        const ownedHeads = [
          ...(inherited ? ["--unified-cache-external-linker-config"] : []),
          ...(ownsOptimisticPrefill ? ["--optimistic-prefill-attempts"] : []),
          "--enable-unified-cache-external-linker",
          "--unified-cache-external-linker-backend",
          ...((fc.requiredFlags || []).map((f) => f.split(/\s/)[0])),
        ];
        flags = h.stripFlagsByFirstToken(flags, ownedHeads);
        const ownedEnv = [...(fc.requiredEnv || []), ...((roleOverride && roleOverride.env) || [])];
        const standalone = env.find((e) => e.startsWith("UMBP_STANDALONE_ADDRESS="));
        if (inherited && standalone) ownedEnv.push(standalone);
        if (ownedEnv.length) {
          env = h.stripEnvByPrefix(env, ownedEnv.map((e) => e.split("=")[0]));
        }
        const enabled = value.enable !== null
          ? value.enable
          : (roleOverride ? !!roleOverride.enable : !!(derived && derived.enable));
        if (!enabled) return { flags, env };
        if (fc.onlyHw && sel && !fc.onlyHw.includes(sel.hw)) return { flags, env };
        // The linker keys by DP rank; under pure TP each rank opens its own
        // keyspace and the store holds TP copies of the same tokens, so the
        // recipe is only meaningful with DP attention on. Read it off the live
        // flags rather than the Deploy dims — the attention axis runs first.
        // A role override with `allowTp` is a TP-only shape validated as-is.
        if (fc.requiresDpAttention && !(roleOverride && roleOverride.allowTp)
          && !h.dpAttnOnIn(flags)) {
          return { flags, env };
        }
        flags = h.stripFlagsByFirstToken(flags, HICACHE_HEADS);
        const backend = value.backend
          || (derived && derived.backend) || fc.defaultBackend || "mori";
        flags = h.insertBeforeTail(flags, [
          "--enable-unified-cache-external-linker",
          `--unified-cache-external-linker-backend ${backend}`,
          ...(fc.requiredFlags || []),
          ...((roleOverride && roleOverride.flags) || []),
          ...(ownsOptimisticPrefill && optimisticPrefill ? [`--optimistic-prefill-attempts ${optimisticPrefill}`] : []),
          ...(inherited && backend === "mori" && linkerConfig
            ? [`--unified-cache-external-linker-config ${linkerConfig}`] : []),
        ]);
        const extraEnv = [...(fc.requiredEnv || []), ...((roleOverride && roleOverride.env) || [])];
        if (inherited && backend === "mori" && standalone) extraEnv.push(standalone);
        env = [...env, ...extraEnv.filter((e) => !env.includes(e))];
        return { flags, env };
      },

      render: ({ axisId, value, setValue, fc, base, s, h, renderChip, renderSelect, renderAxisNote, derived, renderUiIcon, armRoll, paintRoll, commitRangeNumber }) => {
        if (fc.onlyHw && !fc.onlyHw.includes(base.hw)) return null;
        const setSlot = (k, v) => setValue({ ...value, [k]: v });
        const roleOverride = umbpRoleOverride(fc, base, h);
        const enabled = value.enable !== null
          ? value.enable
          : (roleOverride ? !!roleOverride.enable : !!(derived && derived.enable));
        const needsDp = !!fc.requiresDpAttention && !base.dpAttnOn
          && !(roleOverride && roleOverride.allowTp);
        const backend = value.backend !== null
          ? value.backend : ((derived && derived.backend) || fc.defaultBackend || "mori");
        return (
          <div key={axisId} className="sg-pg-axis" style={s.axisRow}>
            <div className="sg-pg-row" style={s.compactRow}>
              {/* Named after the flags it owns (--enable-unified-cache-external-linker,
                  --unified-cache-external-linker-backend). UMBP is one backend of
                  this feature, not the feature itself. */}
              <span className="sg-pg-axis-title" style={s.axisTitle}>Unified Cache External Linker</span>
              <div className="sg-pg-row-controls">
                <span className="sg-pg-field" style={s.field}>
                  {renderChip("Enable", enabled, true,
                    () => setSlot("enable", !enabled),
                    { isToggle: true,
                      disabled: needsDp,
                      disabledReason: needsDp
                        ? "Needs DP Attention: the linker keyspace is per DP rank, so under pure TP the store holds one copy per TP rank."
                        : "" })}
                </span>
                {(fc.backends || []).length > 0 && (
                  <span className="sg-pg-field" style={s.field}>
                    <span id={`sg-pg-lbl-${axisId}-backend`} style={s.fieldLabel}>Backend</span>
                    {renderSelect(backend, fc.backends,
                      (v) => setSlot("backend", v), base, undefined,
                      { selectId: `${axisId}-backend`, labelId: `sg-pg-lbl-${axisId}-backend` })}
                  </span>
                )}
              </div>
            </div>
            {enabled && !needsDp && roleOverride && roleOverride.note && (
              renderAxisNote(roleOverride.note)
            )}
          </div>
        );
      },
    },

    // ---- Axis: Flag Selects (generic, config-declared) ----------------------
    // A LIST of single-selects, each declared entirely in config:
    //   { id, title, stripPrefixes: [...], stripEnv?: [...],
    //     options: [{ id, label, flags?, env? }] }
    // Same shape as `speculative` minus its hardcoded title + strip list: pick
    // an option → strip the family, splice the option's flags. A flagless
    // option is the "none" / accuracy-safe choice (matches a base carrying none
    // of the family). Model-specific controls (KV-cache dtype, mamba scheduler
    // strategy, …) live here as DATA — no per-feature engine code. Supports
    // multiple selects per page. State: { [selectId]: optionId | null }
    // (null = inherit base). `default` may be an option id or a function of the
    // base selection (re-evaluated on every base change).
    flagSelects: {
      initState: (fc, base) => {
        const out = {};
        for (const spec of (fc || [])) {
          const d = typeof spec.default === "function" ? spec.default(base) : spec.default;
          out[spec.id] = d ?? null;
        }
        return out;
      },

      // Per select: match base's family flags (first token ∈ stripPrefixes)
      // against each option's flags. A flagless option matches an empty family.
      // Function-flag options (computed from the row values) never match.
      deriveFromBase: (cell, fc) => {
        const flags = (cell && cell.flags) || [];
        const out = {};
        for (const spec of (fc || [])) {
          const prefixes = spec.stripPrefixes || [];
          const fam = flags.filter((f) => prefixes.includes(f.split(/[\s=]/)[0]));
          let hit = null;
          if (spec.range && fam.length === 1) {
            const m = /^(\S+)[\s=]+(-?\d+)$/.exec(fam[0].trim());
            if (m && m[1] === spec.range.flag) {
              const n = Number(m[2]);
              if (Number.isInteger(n) && n >= spec.range.min && n <= spec.range.max) {
                hit = String(n);
              }
            }
          }
          if (hit === null) {
            for (const opt of flagSelectOptions(spec)) {
              if (typeof opt.flags === "function") continue;
              const of = opt.flags || [];
              if (of.length === fam.length && of.every((x) => fam.includes(x))) {
                hit = opt.id; break;
              }
            }
          }
          out[spec.id] = hit;
        }
        return out;
      },

      apply: ({ flags, env, value, fc, sel, h, derived }) => {
        const evalBase = {
          ...(sel || {}),
          ...flagSelectFacts(value, derived),
          dpAttnOn: h.dpAttnOnIn(flags),
          pdMode: h.findFlagArg(flags, "--disaggregation-mode") || "off",
        };
        for (const spec of (fc || [])) {
          // Hidden rows must not emit: showWhen also receives the sibling row
          // values (explicit picks + derived), so a row can gate on another's pick.
          if (typeof spec.showWhen === "function" && !spec.showWhen(sel, value, derived)) continue;
          const v = value ? value[spec.id] : null;
          if (v === null || v === undefined) continue;          // inherit base
          const d = derived ? derived[spec.id] : null;
          if (v === d) continue;                                // already == base
          const opt = flagSelectOptions(spec).find((o) => o.id === v) || rangeOptionFor(spec, v);
          if (!opt) continue;
          if (h.evaluateChip(opt, evalBase).disabled) continue;
          // `flags` may be a function of the whole row-value object (cross-row
          // presets, e.g. preset x cluster-size). A function returning null
          // means "leave the base untouched" (a true no-op Off).
          const optFlags = typeof opt.flags === "function"
            ? opt.flags(value, evalBase)
            : (opt.flags || []);
          if (optFlags === null) continue;
          // In-place substitution keeps the rendered diff minimal: a family the
          // base already carries changes value at its original position; families
          // stripped and not re-emitted vanish in place; only net-new flags
          // append as a block before the tail.
          const strip = new Set(spec.stripPrefixes || []);
          const byTok = new Map();
          for (const f of optFlags) {
            const t = f.split(/[\s=]/)[0];
            if (!byTok.has(t)) byTok.set(t, []);
            byTok.get(t).push(f);
          }
          const consumed = new Set();
          const next = [];
          for (const f of flags) {
            const t = f.split(/[\s=]/)[0];
            if (byTok.has(t)) {
              if (!consumed.has(t)) {
                next.push(...byTok.get(t));
                consumed.add(t);
              }
            } else if (!strip.has(t)) {
              next.push(f);
            }
          }
          const fresh = [];
          for (const [t, fs] of byTok) {
            if (!consumed.has(t)) fresh.push(...fs);
          }
          flags = fresh.length ? h.insertBeforeTail(next, fresh) : next;
          // Option env (env-var toggles, preset env): strip spec.stripEnv plus
          // every option's env keys, then add the picked option's — mirrors the
          // MoE backend card's strip-then-emit shape.
          const envKeys = [...(spec.stripEnv || [])];
          for (const o of flagSelectOptions(spec)) {
            for (const e of (o.env || [])) envKeys.push(e.split("=")[0]);
          }
          if (envKeys.length) env = h.stripEnvByPrefix(env, envKeys);
          if (opt.env && opt.env.length) env = [...env, ...opt.env];
        }
        return { flags, env };
      },

      render: ({ axisId, value, setValue, fc, base, s, h, renderChip, renderAxisNote, derived }) => {
        const renderSpecTitle = (title) => {
          const m = typeof title === "string" ? /^(.+?)\s+\((--[^)]+)\)$/.exec(title) : null;
          if (!m) return title;
          return (
            <>
              <span>{m[1]}</span>
              <span className="sg-pg-flag-paren"> (</span>
              <span className="sg-pg-flag-sub">{m[2]}</span>
              <span className="sg-pg-flag-paren">)</span>
            </>
          );
        };
        const cards = [];
        for (const spec of (fc || [])) {
          // Row-level gate: a select whose whole family is meaningless under the
          // current base (e.g. draft tokens with speculation off) is not rendered.
          // Also receives (rowValues, derived) for sibling-dependent rows.
          if (typeof spec.showWhen === "function" && !spec.showWhen(base, value, derived)) continue;
          const opts = flagSelectOptions(spec)
            .map((o) => h.evaluateChip(o, { ...base, ...flagSelectFacts(value, derived) }))
            .filter((c) => !c.hidden);
          if (!opts.length) continue;
          const explicit = value ? value[spec.id] : null;
          const display = (explicit !== null && explicit !== undefined)
            ? explicit : (derived ? derived[spec.id] : null);
          if (spec.control === "toggle" && opts.length === 2) {
            const on = display === opts[1].value;
            cards.push(
              <div key={`${axisId}-${spec.id}`} className="sg-pg-axis" style={s.axisRow}>
                <div className="sg-pg-row" data-pg-control="toggle" style={s.compactRow}>
                  <span className="sg-pg-axis-title" style={s.axisTitle}>{renderSpecTitle(spec.title)}</span>
                  <div className="sg-pg-row-controls">
                    <button type="button" className="sg-command-visualizer-choice" aria-label={spec.title} aria-pressed={on}
                      style={{ ...s.chip, ...(on ? s.chipChecked : {}) }}
                      onClick={() => setValue({ ...value, [spec.id]: opts[on ? 0 : 1].value })}>
                      {on ? opts[1].label : opts[0].label}
                    </button>
                  </div>
                </div>
              </div>
            );
            continue;
          }
          // `control: "slider"` renders ordered numeric scales as a range input
          // with rolling digit readouts. Non-numeric checkpoint default options
          // stay accessible through a companion Default button so the track
          // stays purely numeric and positioned accurately.
          if (spec.control === "slider") {
            const autoOpt = !spec.range ? opts.find((o) => !/^-?\d+$/.test(String(o.value))) : null;
            const trackOpts = autoOpt ? opts.filter((o) => /^-?\d+$/.test(String(o.value))) : opts;
            const isDefault = Boolean(autoOpt && display === autoOpt.value);
            const resolvedNum = spec.resolvedDefault !== undefined && spec.resolvedDefault !== null
              ? Number(spec.resolvedDefault)
              : null;
            const resolvedIdx = resolvedNum !== null
              ? trackOpts.findIndex((o) => Number(o.value) === resolvedNum)
              : -1;
            const activeIdx = isDefault
              ? (resolvedIdx >= 0 ? resolvedIdx : 0)
              : Math.max(0, trackOpts.findIndex((c) => c.value === display));
            const cur = isDefault && resolvedIdx < 0 ? autoOpt : trackOpts[activeIdx];
            const minVal = spec.range ? spec.range.min : 0;
            const maxVal = spec.range ? spec.range.max : Math.max(0, trackOpts.length - 1);
            const stepVal = spec.range ? (spec.range.step || 1) : 1;
            const parsedDisplay = spec.range && display !== null && display !== undefined && display !== "" ? Number(display) : NaN;
            const curVal = spec.range
              ? (Number.isFinite(parsedDisplay) ? Math.min(maxVal, Math.max(minVal, parsedDisplay)) : (cur ? Number(cur.value) : minVal))
              : activeIdx;
            const ratio = maxVal > minVal ? Math.max(0, Math.min(1, (curVal - minVal) / (maxVal - minVal))) : 0;
            const tickCount = maxVal > minVal ? Math.round((maxVal - minVal) / stepVal) + 1 : 0;
            const ticks = tickCount >= 2 && tickCount <= 12
              ? Array.from({ length: tickCount }, (_, ti) => ti / (tickCount - 1))
              : [];
            const shownLabel = spec.range
              ? String(curVal)
              : (isDefault ? (resolvedNum !== null ? String(resolvedNum) : autoOpt.label) : (cur ? cur.label : "-"));
            const sizerPool = autoOpt && resolvedNum !== null ? trackOpts : opts;
            const sizerLabels = sizerPool.length <= 20
              ? sizerPool.map((o) => o.label)
              : [sizerPool.reduce((best, o) => (String(o.label || "").length > String(best || "").length ? o.label : best), shownLabel)];
            const hasNumericInput = Boolean(spec.range && spec.range.numericInput);
            const unitSuffix = spec.unit ? ` ${spec.unit}` : "";
            const sliderRollId = `pg-slider-${axisId}-${spec.id}`;
            const curNumeric = /^-?\d+$/.test(shownLabel) ? Number(shownLabel) : null;
            const onSliderChange = (e) => {
              const nextOpt = spec.range ? null : trackOpts[Number(e.target.value)];
              const nextRaw = spec.range ? e.target.value : (nextOpt ? nextOpt.value : "");
              const nextNumeric = /^-?\d+$/.test(String(nextRaw)) ? Number(nextRaw) : null;
              if (curNumeric !== null && nextNumeric !== null && nextNumeric !== curNumeric) {
                armRoll(null, sliderRollId, nextNumeric > curNumeric ? 1 : -1);
              }
              setValue({ ...value, [spec.id]: nextRaw });
            };
            cards.push(
              <div key={`${axisId}-${spec.id}`} className="sg-pg-axis" style={s.axisRow}>
                <div className="sg-pg-row" data-pg-control="slider" style={s.compactRow}>
                  <span className="sg-pg-axis-title" style={s.axisTitle}>{renderSpecTitle(spec.title)}</span>
                  <div className="sg-pg-row-controls sg-pg-slider-controls">
                    <div className="sg-pg-slider-wrap" style={{ "--sg-slider-ratio": String(ratio) }}>
                      <div className="sg-pg-slider-track" aria-hidden="true">
                        <div className="sg-pg-slider-fill" />
                        {ticks.map((tr, ti) => (
                          <span
                            key={ti}
                            className="sg-pg-slider-tick"
                            data-filled={tr <= ratio + 1e-6 ? "true" : "false"}
                            style={{ "--sg-tick-ratio": String(tr) }}
                          />
                        ))}
                      </div>
                      <div className="sg-pg-slider-thumb" aria-hidden="true" />
                      <input
                        type="range"
                        className="sg-pg-slider-input"
                        aria-label={spec.unit ? `${spec.title} (${spec.unit})` : spec.title}
                        aria-valuetext={spec.range ? `${curVal}${unitSuffix}` : (isDefault ? autoOpt.label : shownLabel)}
                        min={minVal}
                        max={maxVal}
                        step={stepVal}
                        value={curVal}
                        onChange={onSliderChange}
                      />
                    </div>
                    {!hasNumericInput ? (
                      <span
                        className="sg-pg-slider-val"
                        data-default={isDefault ? "true" : undefined}
                        style={s.sliderVal}
                      >
                        {sizerLabels.map((lbl, li) => (
                          <span key={li} className="sg-pg-slider-val-sizer" aria-hidden="true">{lbl}</span>
                        ))}
                        <span className="sg-pg-slider-val-live">{shownLabel}</span>
                        <i
                          className="sg-num-roll sg-pg-slider-roll"
                          aria-hidden="true"
                          ref={(el) => paintRoll(el, sliderRollId, shownLabel)}
                        />
                      </span>
                    ) : (
                      <span className="sg-pg-slider-num-group">
                        <span className="sg-pg-slider-num-box">
                          <input
                            type="number"
                            inputMode="numeric"
                            className="sg-pg-slider-num"
                            aria-label={spec.unit ? `${spec.title} (${spec.unit})` : spec.title}
                            min={minVal}
                            max={maxVal}
                            step={1}
                            ref={(el) => {
                              if (!el) return;
                              const canonical = `${curVal}|${minVal}|${maxVal}`;
                              const changedExternally = el.dataset.canonical !== canonical;
                              el.dataset.canonical = canonical;
                              if (changedExternally || document.activeElement !== el) {
                                const next = String(curVal);
                                if (el.value !== next) el.value = next;
                              }
                            }}
                            defaultValue={String(curVal)}
                            onBlur={(e) => commitRangeNumber(e, curVal, minVal, maxVal, (v) => setValue({ ...value, [spec.id]: String(v) }))}
                            onKeyDown={(e) => {
                              if (e.key === "Enter") {
                                commitRangeNumber(e, curVal, minVal, maxVal, (v) => setValue({ ...value, [spec.id]: String(v) }));
                                e.currentTarget.blur();
                              } else if (e.key === "Escape") {
                                e.currentTarget.value = String(curVal);
                                e.currentTarget.blur();
                              }
                            }}
                          />
                          <i
                            className="sg-num-roll sg-pg-slider-num-roll"
                            aria-hidden="true"
                            ref={(el) => paintRoll(el, sliderRollId, String(curVal))}
                          />
                        </span>
                        {spec.unit && <span className="sg-pg-slider-unit">{spec.unit}</span>}
                      </span>
                    )}
                    {autoOpt && (
                      <button
                        type="button"
                        className="sg-command-action-btn sg-dep-reset-btn"
                        style={s.iconButton}
                        disabled={isDefault}
                        title={isDefault ? autoOpt.label : `Reset to ${autoOpt.label}`}
                        onClick={() => setValue({ ...value, [spec.id]: autoOpt.value })}
                      >
                        {renderUiIcon("reset", 12)}
                        <span>Default</span>
                      </button>
                    )}
                  </div>
                </div>
              </div>
            );
            continue;
          }
          const enabledOpts = opts.filter((c) => !c.disabled);
          const firstTabVal = enabledOpts.some((c) => c.value === display)
            ? display
            : (enabledOpts[0] ? enabledOpts[0].value : null);
          const onRadioArrow = (e, curVal) => {
            if (!enabledOpts.length) return;
            const idx = enabledOpts.findIndex((c) => c.value === curVal);
            let nextIdx = -1;
            if (e.key === "ArrowRight" || e.key === "ArrowDown") {
              nextIdx = (idx + 1) % enabledOpts.length;
            } else if (e.key === "ArrowLeft" || e.key === "ArrowUp") {
              nextIdx = (idx - 1 + enabledOpts.length) % enabledOpts.length;
            } else if (e.key === "Home") {
              nextIdx = 0;
            } else if (e.key === "End") {
              nextIdx = enabledOpts.length - 1;
            }
            if (nextIdx === -1) return;
            e.preventDefault();
            const nextOpt = enabledOpts[nextIdx];
            setValue({ ...value, [spec.id]: nextOpt.value });
            const group = e.currentTarget.closest('[role="radiogroup"]');
            const nextEl = group && group.querySelector(`[data-radio-val="${CSS.escape(String(nextOpt.value))}"]`);
            if (nextEl && typeof nextEl.focus === "function") nextEl.focus();
          };
          const specTitleId = `sg-pg-title-${axisId}-${spec.id}`;
          cards.push(
            <div key={`${axisId}-${spec.id}`} className="sg-pg-axis" style={s.axisRow}>
              <div className="sg-pg-row" style={s.compactRow}>
                <span id={specTitleId} className="sg-pg-axis-title" style={s.axisTitle}>{renderSpecTitle(spec.title)}</span>
                <div className="sg-pg-row-controls" role="radiogroup" aria-labelledby={specTitleId}>
                  {opts.map((c) => (
                    <span key={c.value} className="sg-pg-field" style={s.field}>
                      {renderChip(c.label, display, c.value,
                        () => setValue({ ...value, [spec.id]: c.value }),
                        { disabled: c.disabled, disabledReason: c.disableReason,
                          tabIndex: !c.disabled && c.value === firstTabVal ? 0 : -1,
                          onRadioArrow })}
                    </span>
                  ))}
                </div>
              </div>
            </div>
          );
        }
        return cards.length ? cards : null;
      },
    },

  };

  // ==========================================================================
  // 6. Apply pipeline + render command
  // ==========================================================================
  // Thread the base cell's (flags, env) through every declared axis's apply,
  // in declaration order; collect render hints (pdDisagg's role banner).
  const applyAllDeltas = (baseFlags, baseEnv, allDeltas, sel, derivedMap) => {
    allDeltas = normalizeDeltas(allDeltas, derivedMap, sel);
    let flags = [...baseFlags];
    let env = [...(baseEnv || [])];
    let pdMode = null;
    // The selected PD role, resolved up front rather than from the loop's
    // getRenderHints: axes that run BEFORE pdDisagg still need it, since a role
    // can constrain what another axis is allowed to emit (a TP-only role has to
    // force DP-Attention off in the attention axis, which composes earlier).
    const pdFc = pgFeatures.pdDisagg;
    const pdDelta = allDeltas.pdDisagg;
    const resolvedCell = findCell(config.cells, sel);
    const pdRoleSel = resolvedCell && resolvedCell.pd ? resolvedCell.pdMode
      : (pdFc && (pdFc.modes || []).length && pdDelta)
        ? pdDelta.mode : ((sel && sel.pdMode) || "off");
    // Same for the picked speculative algorithm: the attention axis composes
    // first, and its CP gate must see the algorithm the command ends with.
    const specPick = ((pgFeatures.speculative && pgFeatures.speculative.options) || [])
      .find((o) => o.id === allDeltas.speculative && o.id !== "current");
    let pendingSpecAlgorithm = specPick
      ? ((findFlagArg(specPick.flags || [], "--speculative-algorithm") || "").toUpperCase() || null)
      : undefined;
    for (const [axisId, handler] of Object.entries(AXIS_HANDLERS)) {
      const fc = pgFeatures[axisId];
      if (!fc) continue;
      const value = allDeltas[axisId];
      if (value === undefined) continue;
      const derived = derivedMap ? derivedMap[axisId] : null;
      const specAlgorithm = pendingSpecAlgorithm !== undefined ? pendingSpecAlgorithm
        : (findFlagArg(flags, "--speculative-algorithm") || "").toUpperCase() || null;
      if (axisId === "speculative") pendingSpecAlgorithm = undefined;
      const liveSel = { ...sel, specAlgorithm, pdMode: pdRoleSel,
        workerNnodes: resolvedCell?.nnodes ?? parseNnodes(sel.nodes) };
      const out = handler.apply({ flags, env, value, fc, sel: liveSel, h: helpers, derived });
      flags = out.flags;
      env = out.env;
      if (handler.getRenderHints) {
        const hints = handler.getRenderHints(
          value, fc, { flags, env, sel: liveSel, h: helpers }) || {};
        if (hints.pdMode) pdMode = hints.pdMode;
      }
    }
    // Apply role exclusions after every axis: an explicit slider or toggle
    // must not restore a flag excluded by the selected role.
    const roleOverride = (pdFc?.roleOverrides || []).find((r) =>
      r && r.mode === pdRoleSel && r.when && matchConstraint(sel, r.when));
    const role = (pdFc?.modes || []).find((m) => m.id === pdRoleSel);
    for (const spec of [role, roleOverride]) {
      if (spec && (!spec.when || matchConstraint(sel, spec.when))) {
        flags = stripFlagsByFirstToken(flags, spec.stripPrefixes || []);
      }
    }
    return { flags, env, pdMode };
  };

  // Renderer (same shape as _deployment.jsx). pdMode prepends a PD-role
  // banner; mode is "python" | "docker"; cellEnv is decoupled from cell so
  // callers can pass a modified env (e.g. MegaMoE's stripEnv + append).
  const renderCommandLines = (cell, flags, cellEnv, sel, envValues, pdMode = null, mode = "python") => {
    const modelName = resolveModelName(sel);
    if (cell.pd && cell.commands) return interpolate(cell.commands[mode] || cell.commands.python, envValues, modelName);
    pdMode = cell.pd ? cell.pdMode : pdMode;
    let f = [...flags];
    // Presets may replace the base cell's topology by emitting --nnodes
    // directly (for example, B300 1-node -> large-scale 4/8-node). Use that
    // effective value for Docker networking, hints, and the command banner.
    const nnodesFlag = f.find((x) => x.split(/[\s=]/)[0] === "--nnodes");
    const nnodesMatch = nnodesFlag && /^--nnodes(?:\s+|=)(\d+)$/.exec(nnodesFlag.trim());
    const baseNnodes = cell && cell.pd ? (cell.nnodes || 1)
      : sel.nodes !== undefined ? parseNnodes(sel.nodes) : ((cell && cell.nnodes) || 1);
    const nnodes = nnodesMatch ? parseInt(nnodesMatch[1], 10) : baseNnodes;
    const multinode = nnodes > 1;
    if (multinode && !f.some((x) => x.startsWith("--nnodes"))) {
      // Insert the multi-node trio after the last parallelism flag (matches
      // _deployment.jsx so untouched-base output is byte-identical).
      const PARALLELISM_ANCHORS = [...ATTN_DP_HEADS, "--dp-size", "--dp", "--tp-size", "--tp"];
      let at = -1;
      for (const anchor of PARALLELISM_ANCHORS) {
        at = f.findIndex((x) => x.split(/[\s=]/)[0] === anchor);
        if (at !== -1) break;
      }
      if (at === -1) at = f.findIndex((x) => x.startsWith("--model-path"));
      // PD roles need distinct rendezvous ports so prefill+decode don't collide on a
      // shared head host; non-PD multi-node keeps :20000 (matches _deployment.jsx).
      const distPort = (pdMode && PD_PORTS[pdMode]) ? PD_PORTS[pdMode].dist : 20000;
      f.splice(at + 1, 0,
        `--nnodes ${nnodes}`,
        `--node-rank {{NODE_RANK}}`,
        `--dist-init-addr {{NODE0_IP}}:${distPort}`);
    }
    const effectivePdServePort = (pdMode && PD_PORTS[pdMode]) ? PD_PORTS[pdMode].serve
      : (!cell.pd && !config.resolveRecipe && sel.pdMode && PD_PORTS[sel.pdMode])
        ? PD_PORTS[sel.pdMode].serve : undefined;
    if (effectivePdServePort !== undefined) {
      f = f.map((x) => x.split(/[\s=]/)[0] === "--port" ? `--port ${effectivePdServePort}` : x);
    }
    let cmd;
    if (mode === "docker") {
      // Image keyed by `hw|variant|quant` (most specific), then `variant|quant`,
      // then `hw|quant|strategy`, `hw|quant`, `hw`; `:dev` if unmapped (matches
      // _deployment.jsx). The variant keys cover a checkpoint that needs its own
      // build (e.g. a new-variant preview image) and the strategy key a tier that
      // needs one (e.g. a spec-decoding preview image), so the playground base
      // must resolve them too or it hands back an image that cannot run the
      // command.
      const di = config.dockerImages || {};
      const image = (cell.pd && cell.dockerImage) || di[`${sel.hw}|${sel.variant}|${sel.quant}`]
        || di[`${sel.variant}|${sel.quant}`]
        || di[`${sel.hw}|${sel.quant}|${sel.strategy}`]
        || di[`${sel.hw}|${sel.quant}`] || di[sel.hw] || "lmsysorg/sglang-nightly:dev";
      const dockerRunCommand = typeof config.dockerRunCommand === "function"
        ? config.dockerRunCommand(sel)
        : (config.dockerRunCommand || "sglang serve");
      const portFlag = f.find((x) => x.split(/[\s=]/)[0] === "--port");
      const servePort = portFlag ? portFlag.slice("--port".length).trim() : "{{PORT}}";
      const hostNetwork = multinode || pdMode || (typeof config.dockerHostNetworkWhen === "function"
        && config.dockerHostNetworkWhen(sel, { flags: f, env: cellEnv }));
      // Mirrors `multiNodeDockerFlags` on the _deployment.jsx HARDWARE_CATALOG
      // (Mintlify strips module state, so the engines cannot share it).
      const AMD_RDMA_DOCKER_FLAGS = [
        "--device /dev/infiniband", "--cap-add IPC_LOCK",
        "--ulimit memlock=-1", "--ulimit stack=67108864",
        "--ulimit nofile=1048576:1048576",
      ];
      const HW_MULTINODE_DOCKER_FLAGS = {
        "dgx-spark": [
          "--ulimit memlock=-1:-1", "--cap-add IPC_LOCK", "--device /dev/infiniband",
        ],
        mi300x: AMD_RDMA_DOCKER_FLAGS,
        mi325x: AMD_RDMA_DOCKER_FLAGS,
        mi350x: AMD_RDMA_DOCKER_FLAGS,
        mi355x: AMD_RDMA_DOCKER_FLAGS,
      };
      const fabricFlags = HW_MULTINODE_DOCKER_FLAGS[sel.hw] || [];
      // Mirrors the vendor branches in _deployment.jsx: ROCm reaches its GPUs
      // through /dev/kfd + /dev/dri and the video group (not --gpus all), and
      // Ascend NPUs are reached with --device, one per /dev/davinciN core (16
      // on an A3 Series node, 8 on a 950PR/DT Series node — the catalog's
      // `npuDevices`).
      const isAmdHw = /^mi\d/.test(sel.hw || "");
      const HW_NPU_DEVICES = { a3: 16, a5: 8 };
      const npuDevices = HW_NPU_DEVICES[sel.hw];
      const davinciLines = (devices) => {
        const lines = [];
        for (let i = 0; i < devices; i += 4) {
          const group = [];
          for (let k = i; k < Math.min(i + 4, devices); k++) {
            group.push(`--device=/dev/davinci${k}`);
          }
          lines.push("  " + group.join(" "));
        }
        return lines;
      };
      const dockerLines = [
        ...(isAmdHw
          ? [
              "docker run",
              "  --device=/dev/kfd --device=/dev/dri",
              "  --group-add video",
              "  --cap-add=SYS_PTRACE --security-opt seccomp=unconfined",
              "  --shm-size 32g",
            ]
          : npuDevices
          ? [
              // NPU: --privileged grants the davinci devices; the host CANN
              // driver/firmware/state must be mounted in.
              "docker run --privileged --shm-size=16g",
              ...davinciLines(npuDevices),
              "  --device=/dev/davinci_manager",
              "  --device=/dev/hisi_hdc",
              "  -v /usr/local/sbin:/usr/local/sbin",
              "  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver",
              "  -v /usr/local/Ascend/firmware:/usr/local/Ascend/firmware",
              "  -v /etc/ascend_install.info:/etc/ascend_install.info",
              "  -v /var/queue_schedule:/var/queue_schedule",
              "  -v ~/.cache/:/root/.cache/",
            ]
          : (config.hardware || []).some((hw) => hw.id === sel.hw && hw.vendor === "tpu")
          ? [
              "docker run --privileged",
              "  --shm-size 64g",
            ]
          : [
              "docker run --gpus all",
              "  --shm-size 32g",
            ]),
        hostNetwork ? "  --network host" : `  -p ${servePort}:${servePort}`,
        // A PD pair is cross-host even when each role is a single-node cell, so
        // the RDMA fabric flags are needed for `pdMode` too, not just multinode.
        ...((multinode || pdMode) ? fabricFlags.map((x) => "  " + x) : []),
        // The NPU device block already mounts ~/.cache/.
        ...(npuDevices ? [] : ["  -v ~/.cache/huggingface:/root/.cache/huggingface"]),
        ...[
          ...(typeof config.dockerMounts === "function" ? config.dockerMounts(sel) : config.dockerMounts || []),
          ...(cell.pd ? cell.dockerMounts || [] : []),
        ].map((mount) => `  -v ${mount}`),
        ...(config.placeholders && config.placeholders.HF_TOKEN
          ? [`  --env "HF_TOKEN={{HF_TOKEN}}"`] : []),
        ...cellEnv.map((e) => `  --env ${e}`),
        "  --ipc=host",
        `  ${image}`,
        `  ${dockerRunCommand}`,
        ...f.map((x) => "    " + x),
      ];
      cmd = dockerLines.join(" \\\n");
    } else {
      const flagBlock = f.map((x) => "  " + x).join(" \\\n");
      const envBlock = pdMode && pgFeatures.pdDisagg?.exportEnv
        ? cellEnv.map((e) => `export ${e}\n`).join("")
        : cellEnv.length ? cellEnv.join(" \\\n") + " \\\n" : "";
      const pythonSetupCommand = typeof config.pythonSetupCommand === "function"
        ? config.pythonSetupCommand(sel)
        : (config.pythonSetupCommand || "");
      const pythonCommand = typeof config.pythonCommand === "function"
        ? config.pythonCommand(sel)
        : (config.pythonCommand || "sglang serve");
      const setupBlock = pythonSetupCommand ? `${pythonSetupCommand} &&\n` : "";
      cmd = `${setupBlock}${envBlock}${pythonCommand} \\\n${flagBlock}`;
    }
    const cellHints = (cell.pd ? cell.hints || [] : []).filter(() =>
      f.some((x) => x === "--enable-unified-cache-external-linker"));
    if (cellHints.length) cmd = cellHints.map((line) => "# " + line).join("\n") + "\n" + cmd;
    if (multinode && config.multiNodeHints && config.multiNodeHints[sel.hw]) {
      const hint = config.multiNodeHints[sel.hw]
        .map((line) => (line.length ? "# " + line : "#")).join("\n");
      cmd = `${hint}\n${cmd}`;
    }
    cmd = interpolate(cmd, envValues, modelName);
    if (multinode) {
      const header =
        `# Multi-node (${nnodes} nodes). Run the same command on every node with:\n` +
        `#   <node-rank> = 0 on the head node, 1..${nnodes - 1} on the others\n` +
        `#   <node0-ip>  = IP of the head node (reachable from all others)`;
      cmd = `${header}\n${cmd}`;
    }
    if (!cell.pd && (pdMode === "prefill" || pdMode === "decode")) {
      const sibling = pdMode === "prefill" ? "decode" : "prefill";
      const routerCfg = resolveRouter(config.playgroundFeatures
        && config.playgroundFeatures.pdDisagg, sel);
      const routerPort = (routerCfg && routerCfg.port) || 8000;
      const routerLine = routerCfg
        ? `# then front BOTH with the Router shown below.\n`
          + `# Client traffic (cURL) targets the router (:${routerPort}), not this role server.`
        : `# then front BOTH with a router; client traffic targets the router, not this role server.`;
      const hicacheCfg = config.playgroundFeatures
        && config.playgroundFeatures.hicache;
      const pdBackend = findFlagArg(f, "--disaggregation-transfer-backend");
      const hicacheEnabled = f.some((x) => x === "--enable-hierarchical-cache");
      const hicacheNotice = hicacheEnabled && hicacheCfg
        ? (hicacheCfg.notices || []).find((item) => {
            if (!item || item.mode !== pdMode) return false;
            if (item.transferBackend && item.transferBackend !== pdBackend) return false;
            return !item.when || matchConstraint(sel, item.when);
          })
        : null;
      const noticeLine = hicacheNotice && hicacheNotice.text
        ? `# Note: ${hicacheNotice.text}\n` : "";
      const banner =
        `# === PD Disaggregation: ${pdMode.toUpperCase()} role ===\n` +
        noticeLine +
        `# Runs the ${pdMode} server. Also run the ${sibling} role on its peer host,\n` +
        routerLine;
      cmd = `${banner}\n${cmd}`;
    }
    return cmd;
  };

  // ==========================================================================
  // 7. Diff (line-level, true LCS)
  // ==========================================================================
  // DP LCS + backtrace → unchanged / added / removed lines. Full LCS (not
  // greedy) because apply may reorder flags; greedy would drop shared lines
  // around a swap. Commands are ~15 lines so O(m·n) is trivial.
  const computeDiff = (baseStr, pgStr) => {
    const a = baseStr.split("\n");
    const b = pgStr.split("\n");
    const m = a.length, n = b.length;
    const dp = Array(m + 1).fill(null).map(() => new Array(n + 1).fill(0));
    for (let i = 1; i <= m; i++) {
      for (let j = 1; j <= n; j++) {
        if (a[i - 1] === b[j - 1]) dp[i][j] = dp[i - 1][j - 1] + 1;
        else dp[i][j] = Math.max(dp[i - 1][j], dp[i][j - 1]);
      }
    }
    const out = [];
    let i = m, j = n;
    while (i > 0 || j > 0) {
      if (i > 0 && j > 0 && a[i - 1] === b[j - 1]) {
        out.unshift({ line: a[i - 1], kind: "unchanged" });
        i--; j--;
      } else if (j > 0 && (i === 0 || dp[i][j - 1] >= dp[i - 1][j])) {
        out.unshift({ line: b[j - 1], kind: "added" });
        j--;
      } else {
        out.unshift({ line: a[i - 1], kind: "removed" });
        i--;
      }
    }
    return out;
  };

  // ==========================================================================
  // 7b. Verified-cell submission helpers
  // ==========================================================================
  // Format a cell object as the cookbook config does, for paste into
  // `cells: [...]`. Keeps {{MODEL_NAME}} etc. as raw placeholders.
  const activeSelEntries = (sel) => Object.entries(sel || {}).filter(
    ([k, v]) => v !== undefined && v !== ""
      && (!pgFeatures.baseSummaryDims || pgFeatures.baseSummaryDims.includes(k))
      && (!config.resolveRecipe || !(config.overlayDims || []).some(
        (d) => d.id === k && !rowVisible(d, sel)))
  );
  const serializeCell = (sel, env, flags) => {
    const matchEntries = activeSelEntries(sel)
      .map(([k, v]) => `${k}: ${JSON.stringify(v)}`)
      .join(", ");
    const fmtList = (items) => {
      if (!items || items.length === 0) return "[]";
      const lines = items.map((s) => `        ${JSON.stringify(s)},`).join("\n");
      return `[\n${lines}\n      ]`;
    };
    return [
      "    {",
      `      match: { ${matchEntries} },`,
      "      verified: true,",
      `      env: ${fmtList(env)},`,
      `      flags: ${fmtList(flags)},`,
      "    },",
    ].join("\n");
  };

  // GitHub Issue prefill URL. Query keys must match the `id:` values in
  // .github/ISSUE_TEMPLATE/3-playground-verified-cell.yml. `config.github`
  // overrides the repo/template; defaults match the SGLang repo.
  const buildSubmitUrl = (sel, fields) => {
    const gh = (config.github) || {};
    const owner = gh.owner || "sgl-project";
    const repo  = gh.repo  || "sglang";
    const tmpl  = gh.issueTemplate || "3-playground-verified-cell.yml";
    const cookbookModel = gh.cookbookModel || config.modelName || "";
    const combo = activeSelEntries(sel).map(([, v]) => String(v)).join(" / ");
    const params = new URLSearchParams({
      template: tmpl,
      title: `[Playground] Verified cell: ${combo}`,
      model: cookbookModel,
      combination: combo,
      "cell-snippet": fields.cellSnippet || "",
      "existing-cell": fields.existingCell || "",
      "sglang-version": fields.sglangVersion || "",
      "bench-result": fields.benchResult || "",
      notes: fields.notes || "",
    });
    return `https://github.com/${owner}/${repo}/issues/new?${params.toString()}`;
  };

  // ==========================================================================
  // 8. Styles. Colors, radii, and type sizes come from the --sg-* tokens in custom.css
  // ==========================================================================
  const s = {
    container: { maxWidth: "900px", margin: "0 auto", display: "flex", flexDirection: "column", gap: "3px" },
    card: {
      padding: "8px 12px",
      border: "1px solid var(--sg-line)",
      borderRadius: "var(--sg-radius-card)",
      background: "var(--sg-surface)",
      minWidth: 0,
      maxWidth: "100%",
      boxSizing: "border-box",
    },
    axesCard: {
      border: "1px solid var(--sg-line)",
      borderRadius: "var(--sg-radius-card)",
      background: "var(--sg-surface)",
      minWidth: 0,
      maxWidth: "100%",
      boxSizing: "border-box",
    },
    axisRow: {
      padding: "8px 12px",
      minWidth: 0,
      maxWidth: "100%",
      boxSizing: "border-box",
    },
    cardStack: { display: "flex", flexDirection: "column", gap: "3px" },
    baseStrip: {
      padding: "8px 12px",
      borderRadius: "var(--sg-radius-card)",
      border: "1px solid var(--sg-line)",
      background: "var(--sg-surface)",
      color: "var(--sg-ink)",
      fontSize: "var(--sg-text-sm)",
      display: "flex", flexWrap: "wrap", alignItems: "flex-start", justifyContent: "space-between", gap: "8px 10px",
      maxWidth: "100%",
      boxSizing: "border-box",
    },
    baseStripBody: {
      display: "flex", flexWrap: "wrap", alignItems: "center", justifyContent: "space-between",
      gap: "8px 10px", flex: "1 1 0%", minWidth: 0, maxWidth: "100%",
    },
    baseStripInfo: {
      display: "flex", flexWrap: "wrap", alignItems: "center", gap: "6px 8px", flex: "0 0 auto", minWidth: 0, maxWidth: "100%",
    },
    baseStripLabel: {
      display: "inline-flex", alignItems: "center", minHeight: "24px",
      fontSize: "var(--sg-text-md)", fontWeight: 500, lineHeight: "1.2", whiteSpace: "nowrap",
      color: "var(--sg-muted)",
    },
    baseStripSummary: {
      display: "inline-flex", alignItems: "center",
      fontFamily: "var(--sg-mono)",
      fontSize: "var(--sg-text-xs)", fontWeight: 500, lineHeight: "1",
      minHeight: "26px",
      padding: "3px 8px",
      borderRadius: "var(--sg-radius-control)",
      background: "var(--sg-well)",
      border: "1px solid var(--sg-line)",
      color: "var(--sg-ink)",
      maxWidth: "100%",
      boxSizing: "border-box",
      overflowWrap: "anywhere",
    },
    baseStripTokens: {
      display: "inline-flex", flexWrap: "wrap", alignItems: "center", gap: "4px",
      minWidth: 0, maxWidth: "100%",
    },
    baseStripActions: {
      display: "inline-flex", alignItems: "center", gap: "6px", flexShrink: 0,
    },
    title: { fontSize: "var(--sg-text-md)", fontWeight: "600", color: "var(--sg-ink)", marginBottom: "8px" },
    compactRow: {
      display: "flex", flexWrap: "wrap",
      gap: "10px", rowGap: "6px",
      minWidth: 0,
    },
    axisTitle: {
      fontSize: "var(--sg-text-md)", fontWeight: 500,
      color: "var(--sg-muted)",
      lineHeight: "1.35",
      maxWidth: "100%",
      overflowWrap: "anywhere",
    },
    sliderVal: {
      fontSize: "var(--sg-text-md)", fontWeight: 600,
      color: "var(--sg-ink)",
      minWidth: "24px",
      textAlign: "right",
      whiteSpace: "nowrap",
    },
    field: {
      display: "inline-flex", flexWrap: "wrap", alignItems: "center",
      gap: "6px", maxWidth: "100%", minWidth: 0,
    },
    fieldLabel: {
      fontSize: "var(--sg-text-xs)", fontWeight: 500,
      color: "var(--sg-muted)",
      maxWidth: "100%",
      overflowWrap: "anywhere",
    },
    select: { minWidth: "68px", maxWidth: "100%" },
    rowFlex: { display: "flex", flexWrap: "wrap", gap: "6px", alignItems: "center", flex: 1, minWidth: 0 },
    subRow: { display: "flex", flexWrap: "wrap", alignItems: "center", gap: "10px", minWidth: 0 },
    subLabel: {
      fontSize: "var(--sg-text-xs)", fontWeight: 500,
      color: "var(--sg-muted)",
      minWidth: "96px", maxWidth: "100%",
      letterSpacing: "0.02em",
      overflowWrap: "anywhere",
    },
    chipRow: { display: "flex", flexWrap: "wrap", gap: "6px", flex: 1, minWidth: 0 },
    chip: {
      display: "inline-flex",
      alignItems: "center",
      justifyContent: "center",
      minHeight: "28px",
      padding: "4px 10px",
      borderWidth: "1px", borderStyle: "solid",
      borderRadius: "var(--sg-radius-control)",
      cursor: "pointer",
      fontSize: "var(--sg-text-md)",
      fontWeight: 500,
      lineHeight: "1.3",
      userSelect: "none",
      textAlign: "center",
      maxWidth: "100%",
      boxSizing: "border-box",
      whiteSpace: "normal",
      overflowWrap: "anywhere",
    },
    // Terracotta matches _deployment.jsx's selected button.
    chipChecked: {
      background: "#C54E36", color: "white", borderColor: "#C54E36",
    },
    chipDisabled: { cursor: "not-allowed", opacity: "var(--sg-disabled-opacity)" },
    commandWrap: {
      position: "relative", minWidth: 0, maxWidth: "100%", boxSizing: "border-box",
      background: "var(--sg-well)",
      borderRadius: "var(--sg-radius-inner)",
      border: "1px solid var(--sg-line)",
      overflow: "hidden",
    },
    commandHeader: {
      display: "flex", flexWrap: "wrap", justifyContent: "space-between", alignItems: "center",
      gap: "6px 10px",
      padding: "6px 10px",
      borderBottom: "1px solid var(--sg-line)",
      background: "var(--sg-bar)",
    },
    commandFooter: {
      display: "flex", flexWrap: "wrap", justifyContent: "space-between", alignItems: "center",
      gap: "6px 12px",
      padding: "6px 10px",
      borderTop: "1px solid var(--sg-line)",
      background: "var(--sg-bar)",
      fontSize: "var(--sg-text-sm)",
      color: "var(--sg-muted)",
    },
    ratingGroup: {
      display: "inline-grid",
      gridTemplateColumns: "minmax(50px, 1fr) 1px minmax(50px, 1fr)",
      alignItems: "center",
      borderRadius: "9999px",
      border: "1px solid var(--sg-ctrl-line)",
      background: "var(--sg-field)",
    },
    ratingDivider: {
      width: "1px",
      height: "14px",
      alignSelf: "center",
      background: "var(--sg-ctrl-line)",
    },
    ratingButton: (vote, active, busy) => ({
      display: "inline-flex", alignItems: "center", justifyContent: "center", gap: "5px",
      height: "26px",
      padding: "0 10px",
      border: "none",
      borderRadius: vote === "up" ? "9999px 0 0 9999px" : "0 9999px 9999px 0",
      ...(active
        ? {
            background: vote === "up"
              ? "var(--sg-ok-bg)"
              : "var(--sg-down-bg)",
            color: vote === "up"
              ? "var(--sg-ok-ink)"
              : "var(--sg-down-ink)",
          }
        : {}),
      fontSize: "var(--sg-text-sm)", fontWeight: active ? 600 : 500,
      lineHeight: "1",
      cursor: busy ? "not-allowed" : "pointer",
      opacity: busy ? 0.6 : 1,
    }),
    commandPre: {
      padding: "12px 16px",
      fontFamily: "var(--sg-mono)",
      fontSize: "var(--sg-text-sm)", lineHeight: "1.5",
      color: "var(--sg-ink)",
      whiteSpace: "pre-wrap", overflowX: "auto", margin: 0,
    },
    // Amber callout for a prerequisite an axis option carries — rendered
    // inside the axis card, so it reads as a condition on the pick rather
    // than on the composed command.
    axisNote: {
      display: "flex", alignItems: "flex-start", gap: "7px",
      margin: "6px 0 0", padding: "6px 10px", borderRadius: "var(--sg-radius-inner)",
      fontSize: "var(--sg-text-sm)", lineHeight: "18px",
      background: "var(--sg-warn-bg)",
      color: "var(--sg-warn-ink)",
      border: "1px solid var(--sg-warn-border)",
    },
    // Amber callout under the playground command when the effective (post-
    // override) command turns speculative decoding on without setting
    // --max-running-requests (SGLang then caps it at 48).
    mtpWarn: {
      display: "flex", alignItems: "flex-start", gap: "8px",
      margin: "0 10px 10px", padding: "8px 12px", borderRadius: "var(--sg-radius-inner)",
      fontSize: "var(--sg-text-sm)", lineHeight: "18px",
      background: "var(--sg-warn-bg)",
      color: "var(--sg-warn-ink)",
      border: "1px solid var(--sg-warn-border)",
    },
    mtpWarnIcon: {
      display: "inline-flex", flexShrink: 0, marginTop: "1px", color: "var(--sg-warn-icon)",
    },
    // Hanging indent: wrapped rows start at the flag column and stay clear of the 2ch diff gutter.
    commandLine: { display: "block", paddingInlineStart: "2ch", textIndent: "-2ch" },
    diffLineUnchanged: { display: "block", paddingInlineStart: "4ch", textIndent: "-4ch" },
    diffLineAdded: {
      display: "block",
      background: "var(--sg-add-bg)",
      color: "var(--sg-ok-ink)",
      boxShadow: "inset 3px 0 0 #10b981",
      paddingInline: "calc(8px + 4ch) 8px", marginInline: "-8px", textIndent: "-4ch",
    },
    diffLineRemoved: {
      display: "block",
      background: "var(--sg-del-bg)",
      color: "var(--sg-err-ink)",
      boxShadow: "inset 3px 0 0 #ef4444",
      paddingInline: "calc(8px + 4ch) 8px", marginInline: "-8px", textIndent: "-4ch",
    },
    iconButton: {
      minHeight: "26px", padding: "0 10px", boxSizing: "border-box",
      borderWidth: "1px", borderStyle: "solid",
      borderRadius: "var(--sg-radius-control)",
      fontSize: "var(--sg-text-sm)", fontWeight: 500, lineHeight: "16px", cursor: "pointer",
      display: "inline-flex", alignItems: "center", justifyContent: "center", gap: "5px",
      whiteSpace: "nowrap",
    },
    copyLabelStack: {
      display: "inline-grid", alignItems: "center", justifyItems: "center",
    },
    copyLabelItem: {
      gridArea: "1 / 1", display: "inline-flex", alignItems: "center", gap: "5px",
    },
    iconRow: {
      display: "inline-grid",
      gridAutoFlow: "column",
      gridAutoColumns: "1fr",
      gap: "6px",
    },
    runModeWrap: {
      display: "inline-flex", alignItems: "center",
      border: "1px solid var(--sg-ctrl-line)",
      borderRadius: "var(--sg-radius-control)",
      background: "var(--sg-well)",
      fontSize: "var(--sg-text-sm)", fontWeight: 600,
      userSelect: "none",
    },
    runModeChip: (active, index = 0, count = 2) => ({
      display: "inline-flex",
      alignItems: "center",
      justifyContent: "center",
      height: "24px",
      padding: "0 8px",
      boxSizing: "border-box",
      border: "none",
      borderRadius: count === 1
        ? "5px"
        : index === 0
          ? "5px 0 0 5px"
          : index === count - 1
            ? "0 5px 5px 0"
            : "0",
      ...(index < count - 1
        ? { borderRight: "1px solid var(--sg-ctrl-line)" }
        : {}),
      cursor: "pointer",
      lineHeight: "1",
      fontSize: "var(--sg-text-sm)",
      fontWeight: 600,
      ...(active
        ? {
            background: "var(--sg-raised)",
            color: "var(--sg-ink)",
            boxShadow: "var(--sg-raised-shadow)",
          }
        : {}),
    }),
    headerLeft: { display: "inline-flex", flexWrap: "wrap", alignItems: "center", gap: "6px" },
    // Native <dialog> in top-layer mode (.showModal()) escapes Mintlify's
    // `container-type: inline-size` trap that catches plain fixed-position
    // modals. ::backdrop can't be styled inline (injected via useEffect).
    dialog: {
      background: "var(--sg-surface)",
      color: "var(--sg-ink)",
      borderRadius: "var(--sg-radius-surface)", padding: "20px",
      maxWidth: "720px", width: "92%",
      maxHeight: "min(85dvh, calc(100% - 24px))", overflowY: "auto",
      border: "1px solid var(--sg-line)",
      boxShadow: "0 10px 25px rgba(0,0,0,0.25)",
      margin: "auto",
      outline: "none",
    },
    modalHeader: { display: "flex", justifyContent: "space-between", alignItems: "center", gap: "12px", marginBottom: "14px" },
    modalTitle: { fontSize: "var(--sg-text-lg)", fontWeight: 600, lineHeight: "1.3" },
    modalSubtitle: {
      fontSize: "var(--sg-text-xs)", marginTop: "3px",
      fontFamily: "var(--sg-mono)",
      color: "var(--sg-muted)",
      wordBreak: "break-all",
    },
    modalCloseBtn: {
      display: "inline-flex", alignItems: "center", justifyContent: "center",
      width: "28px", height: "28px", padding: 0, boxSizing: "border-box", lineHeight: 0,
      borderWidth: "1px", borderStyle: "solid", borderRadius: "var(--sg-radius-control)", cursor: "pointer", flexShrink: 0,
    },
    formGrid: {
      display: "grid", gridTemplateColumns: "repeat(auto-fit, minmax(220px, 1fr))",
      gap: "10px 12px",
    },
    formField: { display: "flex", flexDirection: "column", justifyContent: "flex-start", gap: "5px" },
    formLabel: {
      display: "flex", justifyContent: "space-between", alignItems: "center", gap: "8px",
      fontSize: "var(--sg-text-sm)", fontWeight: 500, lineHeight: "1.4", color: "var(--sg-ink)",
    },
    formKeyBadge: {
      fontFamily: "var(--sg-mono)",
      fontSize: "var(--sg-text-xs)", fontWeight: 400,
      color: "var(--sg-muted)",
    },
    formInput: {
      height: "34px", padding: "0 10px", boxSizing: "border-box", fontSize: "var(--sg-text-md)", lineHeight: "normal",
      border: "1px solid var(--sg-ctrl-line)",
      borderRadius: "var(--sg-radius-control)",
      background: "var(--sg-field)",
      color: "var(--sg-ink)",
      fontFamily: "var(--sg-mono)",
    },
    sectionHeading: {
      fontSize: "var(--sg-text-xs)", fontWeight: 600, textTransform: "uppercase",
      letterSpacing: "0.05em",
      color: "var(--sg-muted)",
      margin: "14px 0 8px 0",
    },
    modalFooter: {
      display: "flex", flexWrap: "wrap", justifyContent: "space-between", alignItems: "center",
      gap: "10px", marginTop: "16px", paddingTop: "12px",
      borderTop: "1px solid var(--sg-line)",
    },
    modalFooterCode: {
      fontFamily: "var(--sg-mono)",
      fontSize: "var(--sg-text-xs)", fontWeight: 500,
      color: "var(--sg-ink)",
    },
    modalFooterNote: {
      fontSize: "var(--sg-text-xs)", lineHeight: "1.4", color: "var(--sg-muted)", margin: 0,
    },
    modalActionGrid: {
      display: "inline-grid", gridAutoFlow: "column", gridAutoColumns: "1fr", gap: "8px",
    },
    modalActionBtn: {
      minHeight: "28px", padding: "0 14px", boxSizing: "border-box", fontSize: "var(--sg-text-sm)", lineHeight: "1", justifyContent: "center",
    },
    primaryBtn: {
      display: "inline-flex", alignItems: "center", justifyContent: "center",
      minHeight: "28px", padding: "0 14px", boxSizing: "border-box",
      background: "#C54E36",
      color: "white",
      border: "1px solid #C54E36", borderRadius: "var(--sg-radius-control)", cursor: "pointer",
      fontSize: "var(--sg-text-sm)", fontWeight: 500, lineHeight: "1",
    },
  };

  // ==========================================================================
  // 9. React state + effects
  // ==========================================================================

  // Env / placeholder values, shared with _deployment.jsx via STORAGE_KEY.
  const [env, setEnv] = useState(() => placeholderDefaults(config.placeholders));
  // Host, port and token apply to every page. Paths and other fields belong to one page.
  const SHARED_ENV_KEYS = ["HOST_IP", "PORT", "HF_TOKEN", "CURL_HOST", "CURL_PORT"];
  const pageEnvKey = () => `${STORAGE_KEY}:${window.location.pathname}`;
  const loadEnvStore = (key) => {
    try { return JSON.parse(window.localStorage.getItem(key)) || {}; } catch { return {}; }
  };
  const readEnv = () => {
    const defaults = placeholderDefaults(config.placeholders);
    const shared = loadEnvStore(STORAGE_KEY);
    const own = loadEnvStore(pageEnvKey());
    const out = { ...defaults };
    for (const key of Object.keys(defaults)) {
      const value = (SHARED_ENV_KEYS.includes(key) ? shared : own)[key];
      if (typeof value === "string" && value.trim()) out[key] = value;
    }
    if (!shared.CURL_PORT && defaults.CURL_PORT === defaults.PORT) out.CURL_PORT = out.PORT;
    return out;
  };
  useEffect(() => {
    const sync = () => setEnv(readEnv());
    sync();
    window.addEventListener("sglang-env-change", sync);
    window.addEventListener("storage", sync);
    return () => {
      window.removeEventListener("sglang-env-change", sync);
      window.removeEventListener("storage", sync);
    };
  }, []);
  const saveEnv = (next) => {
    const shared = loadEnvStore(STORAGE_KEY);
    const own = loadEnvStore(pageEnvKey());
    for (const key of Object.keys(placeholderDefaults(config.placeholders))) {
      const value = String(next[key] ?? "").trim();
      if (value === env[key]) continue;
      const store = SHARED_ENV_KEYS.includes(key) ? shared : own;
      if (value) store[key] = value;
      else delete store[key];
    }
    for (const key of Object.keys(shared)) if (!SHARED_ENV_KEYS.includes(key)) delete shared[key];
    try {
      window.localStorage.setItem(STORAGE_KEY, JSON.stringify(shared));
      window.localStorage.setItem(pageEnvKey(), JSON.stringify(own));
    } catch {}
    window.dispatchEvent(new Event("sglang-env-change"));
  };

  // Base selection — live-linked to the Deployment panel via URL hash + custom event
  // (history.replaceState doesn't fire hashchange, hence the event too).
  const overlayDefaults = () => {
    const out = {};
    for (const d of (config.overlayDims || [])) {
      const opts = d.options || [];
      out[d.id] = d.default !== undefined ? d.default : ((opts[0] && opts[0].id) || "");
    }
    return out;
  };
  const baseFallback = () => ({ ...config.cells[0].match, ...overlayDefaults() });

  const initialBaseFromHash = () => {
    const fallback = baseFallback();
    if (typeof window === "undefined") return { ...fallback };
    const raw = window.location.hash.replace(/^#/, "");
    if (!raw) return { ...fallback };
    const params = new URLSearchParams(raw);
    const out = { ...fallback };
    params.forEach((value, key) => { if (key in out) out[key] = value; });
    return out;
  };
  const [base, setBase] = useState(() => initialBaseFromHash());
  useEffect(() => {
    const onSelEvent = (e) => {
      const fallback = baseFallback();
      const incoming = (e && e.detail) || {};
      const next = { ...fallback };
      for (const k of Object.keys(next)) {
        if (incoming[k] !== undefined) next[k] = incoming[k];
      }
      setBase(next);
    };
    window.addEventListener("sglang-deploy-sel", onSelEvent);
    return () => {
      window.removeEventListener("sglang-deploy-sel", onSelEvent);
    };
  }, []);

  // Rating state of the selected recipe, owned and broadcast by the Deployment card.
  const [recipeRating, setRecipeRating] = useState(null);
  useEffect(() => {
    const onRating = (e) => setRecipeRating((e && e.detail) || null);
    setRecipeRating(window.__sglangRecipeRating || null);
    window.addEventListener("sglang-recipe-rating-updated", onRating);
    return () => window.removeEventListener("sglang-recipe-rating-updated", onRating);
  }, []);

  const [openSelectKey, setOpenSelectKey] = useState(null);
  const [openSelectActiveIdx, setOpenSelectActiveIdx] = useState(0);
  const [openSelectAlignEnd, setOpenSelectAlignEnd] = useState(true);
  const [openSelectPlaceTop, setOpenSelectPlaceTop] = useState(false);
  const [openSelectMenuMaxH, setOpenSelectMenuMaxH] = useState(240);
  const selectWrapRefs = useRef({});
  const selectTriggerRefs = useRef({});
  const rollIntentRef = useRef(null);
  const scrollBehavior = () =>
    typeof window !== "undefined" &&
    window.matchMedia &&
    window.matchMedia("(prefers-reduced-motion: reduce)").matches
      ? "instant"
      : "smooth";
  const armRoll = (event, identity, trend) => {
    rollIntentRef.current = !event || event.detail > 0 ? { identity, trend } : null;
  };
  const paintRoll = (el, identity, value) => {
    if (!el) return;
    const next = String(value);
    const prev = el.dataset.value;
    const intent = rollIntentRef.current;
    const trend = intent && intent.identity === identity ? intent.trend : 0;
    if (trend) rollIntentRef.current = null;
    if (prev === next) return;
    el.dataset.value = next;
    const host = el.parentElement;
    const stop = () => {
      el.replaceChildren();
      if (host) delete host.dataset.rolling;
    };
    if (prev === undefined || !/^\d+$/.test(prev) || !/^\d+$/.test(next) || !trend || scrollBehavior() === "instant") {
      stop();
      return;
    }
    const cell = (strip, slot, digit) => {
      const node = [...strip.children].find((c) => c.dataset.slot === String(slot))
        || strip.appendChild(document.createElement("span"));
      node.dataset.slot = String(slot);
      node.style.top = `${slot * 100}%`;
      node.textContent = digit;
    };
    const place = (digit) => {
      const strip = document.createElement("span");
      strip.dataset.slot = "0";
      cell(strip, 0, digit);
      const wrap = document.createElement("span");
      wrap.append(strip);
      return wrap;
    };
    if (!el.childElementCount) el.append(...[...prev].map(place));
    while (el.childElementCount < next.length) el.prepend(place(""));
    if (host) host.dataset.rolling = "true";
    el.getBoundingClientRect();
    const digits = next.padStart(el.childElementCount, " ");
    [...el.children].forEach((wrap, index) => {
      const strip = wrap.firstElementChild;
      const slot = Number(strip.dataset.slot);
      const digit = digits[index].trim();
      const shown = [...strip.children].find((c) => c.dataset.slot === String(slot));
      if (shown && shown.textContent === digit) return;
      cell(strip, slot + trend, digit);
      strip.dataset.slot = String(slot + trend);
    });
    requestAnimationFrame(() => {
      for (const { firstElementChild: strip } of el.children) {
        strip.style.transform = `translateY(${Number(strip.dataset.slot) * -100}%)`;
      }
      Promise.allSettled(el.getAnimations({ subtree: true }).map((a) => a.finished)).then(() => {
        if (!el.getAnimations({ subtree: true }).length) stop();
      });
    });
  };
  const commitRangeNumber = (event, currentValue, minVal, maxVal, commit) => {
    const raw = event.currentTarget.value.trim();
    const parsed = event.currentTarget.valueAsNumber;
    if (raw === "" || !Number.isInteger(parsed)) {
      event.currentTarget.value = String(currentValue);
      return;
    }
    const clamped = Math.min(maxVal, Math.max(minVal, parsed));
    event.currentTarget.value = String(clamped);
    if (clamped !== Number(currentValue)) commit(clamped);
  };
  useEffect(() => {
    setOpenSelectKey(null);
  }, [base]);
  const closeSelect = () => {
    const key = openSelectKey;
    const menu = document.getElementById(`sg-pg-select-menu-${String(key).replace(/[^a-zA-Z0-9_-]/g, "-")}`);
    closeWithExit(menu, () => setOpenSelectKey((cur) => (cur === key ? null : cur)));
  };
  const syncSelectMenuLayout = (selectKey, optionCount) => {
    const trigger = selectTriggerRefs.current[selectKey];
    if (trigger && typeof window !== "undefined") {
      const rect = trigger.getBoundingClientRect();
      const estimatedWidth = Math.max(rect.width, 180);
      setOpenSelectAlignEnd(rect.right >= estimatedWidth + 16);
      const nav = typeof document !== "undefined" ? document.getElementById("navbar") : null;
      const topSafe = Math.max(12, Math.ceil(nav ? Math.max(0, nav.getBoundingClientRect().bottom) : 0) + 8);
      // Menus stop above the floating assistant bar while it is on screen.
      const bar = document.querySelector('[data-assistant-bar]:not([data-sg-bar-hidden="true"]) .chat-assistant-floating-input > div > div');
      const barRect = bar ? bar.getBoundingClientRect() : null;
      const bottomSafe = barRect && barRect.height ? Math.min(window.innerHeight, barRect.top) : window.innerHeight;
      const spaceBelow = Math.max(0, bottomSafe - rect.bottom - 12);
      const spaceAbove = Math.max(0, rect.top - topSafe);
      const estH = Math.min(240, Math.max(1, optionCount) * 32 + 10);
      const placeTop = spaceBelow < estH && spaceAbove > spaceBelow;
      setOpenSelectPlaceTop(placeTop);
      setOpenSelectMenuMaxH(Math.max(88, Math.min(240, Math.floor(placeTop ? spaceAbove : spaceBelow))));
    } else {
      setOpenSelectAlignEnd(false);
      setOpenSelectPlaceTop(false);
      setOpenSelectMenuMaxH(240);
    }
  };
  useEffect(() => {
    if (!openSelectKey) return;
    const onPointerDown = (e) => {
      const wrap = selectWrapRefs.current[openSelectKey];
      if (wrap && !wrap.contains(e.target)) closeSelect();
    };
    const onKeyDown = (e) => {
      if (e.key === "Escape") {
        e.preventDefault();
        const trigger = selectTriggerRefs.current[openSelectKey];
        closeSelect();
        if (trigger && typeof trigger.focus === "function") trigger.focus();
      }
    };
    const openWidth = window.innerWidth;
    const onResize = () => {
      // A rotation or fold moves the trigger, so the menu closes with it.
      if (window.innerWidth !== openWidth) {
        setOpenSelectKey(null);
        return;
      }
      const menuId = `sg-pg-select-menu-${String(openSelectKey).replace(/[^a-zA-Z0-9_-]/g, "-")}`;
      const menu = document.getElementById(menuId);
      const count = menu ? menu.querySelectorAll("[role=\"option\"]").length : 4;
      syncSelectMenuLayout(openSelectKey, count);
    };
    document.addEventListener("pointerdown", onPointerDown);
    window.addEventListener("keydown", onKeyDown);
    window.addEventListener("resize", onResize);
    return () => {
      document.removeEventListener("pointerdown", onPointerDown);
      window.removeEventListener("keydown", onKeyDown);
      window.removeEventListener("resize", onResize);
    };
  }, [openSelectKey]);
  useEffect(() => {
    if (!openSelectKey || openSelectActiveIdx < 0) return;
    const menuId = `sg-pg-select-menu-${String(openSelectKey).replace(/[^a-zA-Z0-9_-]/g, "-")}`;
    const optEl = document.getElementById(`${menuId}-opt-${openSelectActiveIdx}`);
    if (optEl && typeof optEl.scrollIntoView === "function") {
      optEl.scrollIntoView({ block: "nearest" });
    }
  }, [openSelectKey, openSelectActiveIdx]);

  // Calculator-computed --mamba-full-memory-ratio pair (K3): `eff` matches the
  // composed command (with playground overrides), `base` matches the base view.
  // Rendered into the command views below; never part of the broadcast flags.
  const [pgRatios, setPgRatios] = useState({ eff: null, base: null });
  useEffect(() => {
    const onRatio = (e) => setPgRatios({
      eff: (e.detail && e.detail.ratio) || null,
      base: (e.detail && (e.detail.baseRatio || e.detail.ratio)) || null,
    });
    window.addEventListener("sglang-k3-mamba-ratio", onRatio);
    return () => window.removeEventListener("sglang-k3-mamba-ratio", onRatio);
  }, []);

  // Deltas: one slot per declared axis.
  const initialDeltas = () => {
    const out = {};
    for (const [axisId, handler] of Object.entries(AXIS_HANDLERS)) {
      const fc = pgFeatures[axisId];
      if (fc) out[axisId] = handler.initState(fc, base);
    }
    return out;
  };
  const [rawDeltas, setDeltas] = useState(initialDeltas);

  // Picking a different base is picking a different starting point, so the
  // playground goes back to inheriting everything. Carrying overrides across a
  // base change silently mixes knobs from a config the reader already left.
  useEffect(() => {
    setDeltas(initialDeltas());
  }, [Object.keys(base).sort().map((k) => `${k}=${base[k]}`).join("&")]);

  const [modal, setModal] = useState(null); // 'curl' | 'env' | 'submit' | null
  const modalTriggerRef = useRef(null);
  const activeDialogRef = useRef(null);
  const [modalSwap, setModalSwap] = useState(false);
  // Plays the CSS exit on `el`, then commits the state change that unmounts it.
  const closeWithExit = (el, commit) => {
    if (!el || !el.isConnected || scrollBehavior() === "instant") {
      commit();
      return;
    }
    if (el.dataset.closing) return;
    const token = String(performance.now());
    el.dataset.closing = token;
    Promise.allSettled(el.getAnimations().map((a) => a.finished)).then(() => {
      if (el.dataset.closing === token) commit();
    });
  };
  const cancelExit = (el) => {
    if (!el || !el.dataset.closing) return false;
    delete el.dataset.closing;
    return true;
  };
  const closeModal = () => {
    closeWithExit(activeDialogRef.current, () => setModal((cur) => (cur === modal ? null : cur)));
  };
  const openModal = (next, triggerEl) => {
    if (modal === next && cancelExit(activeDialogRef.current)) return;
    setModalSwap(modal !== null);
    if (modal === null) {
      modalTriggerRef.current = triggerEl
        || (typeof document !== "undefined" && document.activeElement instanceof HTMLElement
          ? document.activeElement
          : null);
    }
    setModal(next);
  };
  useEffect(() => {
    if (modal !== null) return;
    const trigger = modalTriggerRef.current;
    modalTriggerRef.current = null;
    if (trigger && typeof trigger.focus === "function" && trigger.isConnected) {
      trigger.focus({ preventScroll: true });
    }
  }, [modal]);

  // Callback-ref: show on mount. .showModal() (not .show()) gives the top
  // layer plus native ESC / focus-trap / scroll-lock. On coarse pointers, focus
  // the dialog box itself so WebKit never draws a stray focus outline on Close
  // and never raises the iOS keyboard automatically when opening Env.
  const isCoarsePointer = () =>
    typeof window !== "undefined" && Boolean(window.matchMedia?.("(pointer: coarse)")?.matches);
  const openDialog = (el) => {
    activeDialogRef.current = el;
    if (el && !el.open) {
      el.setAttribute("autofocus", "");
      try { el.showModal(); } catch { /* already open or unsupported */ }
      if (isCoarsePointer()) {
        el.focus({ preventScroll: true });
      } else {
        const firstField = el.querySelector("input.sg-command-input, input:not([type=\x27hidden\x27]), textarea");
        if (firstField) firstField.focus({ preventScroll: true });
        else el.focus({ preventScroll: true });
      }
    }
  };

  const onDialogCancel = (e) => {
    e.preventDefault();
    closeModal();
  };
  const onDialogPointerDown = (e) => {
    e.currentTarget.dataset.press = e.target === e.currentTarget ? "1" : "";
  };
  // Click-outside-to-close: backdrop clicks hit the dialog element with
  // coordinates outside its rect.
  const onDialogClick = (e) => {
    if (e.target !== e.currentTarget || !e.currentTarget.dataset.press) return;
    const r = e.currentTarget.getBoundingClientRect();
    const { clientX: x, clientY: y } = e;
    if (x < r.left || x > r.right || y < r.top || y > r.bottom) closeModal();
  };

  // ::backdrop can't be styled inline — inject one dim-overlay rule.
  useEffect(() => {
    const ID = "__playground_dialog_backdrop";
    if (document.getElementById(ID)) return undefined;
    const style = document.createElement("style");
    style.id = ID;
    style.textContent = `dialog::backdrop { background: rgba(0, 0, 0, 0.5); }`;
    document.head.appendChild(style);
    return () => { const el = document.getElementById(ID); if (el) el.remove(); };
  }, []);

  const [copied, setCopied] = useState(false);
  const [curlCopied, setCurlCopied] = useState(false);
  const [routerCopied, setRouterCopied] = useState(false);
  const copyTimerRef = useRef(null);
  const curlCopyTimerRef = useRef(null);
  const routerCopyTimerRef = useRef(null);
  useEffect(() => () => {
    if (copyTimerRef.current) clearTimeout(copyTimerRef.current);
    if (curlCopyTimerRef.current) clearTimeout(curlCopyTimerRef.current);
    if (routerCopyTimerRef.current) clearTimeout(routerCopyTimerRef.current);
  }, []);
  const [envDraft, setEnvDraft] = useState(env);
  useEffect(() => { if (modal === "env") setEnvDraft(env); }, [modal, env]);
  // Honor the same per-platform output modes as the Deployment panel.
  const configuredRunModes = typeof config.runModes === "function"
    ? config.runModes(base) : config.runModes;
  const runModes = configuredRunModes || ["python", "docker"];
  const [runMode, setRunMode] = useState(runModes[0]);
  const hasRunMode = runModes.includes(runMode);
  const fallbackRunMode = runModes[0];
  const activeRunMode = hasRunMode ? runMode : fallbackRunMode;
  useEffect(() => {
    if (!hasRunMode) setRunMode(fallbackRunMode);
  }, [hasRunMode, fallbackRunMode]);

  // Submit-verified-cell modal state: persists across accidental close/reopen
  // and resets only when the active proposed command changes.
  const [submitDraft, setSubmitDraft] = useState({
    sglangVersion: "", benchResult: "", notes: "",
  });
  const [submitAttest, setSubmitAttest] = useState({
    ranCommand: false, reachedReady: false, outputCorrect: false,
  });

  // ==========================================================================
  // 10. Derived values
  // ==========================================================================
  const baseCell = withOverlay(findCell(config.cells, base), base);
  const modelName = resolveModelName(base);

  // Per-axis state recovered from the base cell's flags (deriveFromBase).
  const derivedMap = {};
  if (baseCell) {
    for (const [axisId, handler] of Object.entries(AXIS_HANDLERS)) {
      const fc = pgFeatures[axisId];
      if (!fc || !handler.deriveFromBase) continue;
      derivedMap[axisId] = handler.deriveFromBase(baseCell, fc, helpers);
    }
  }

  const deltas = normalizeDeltas(rawDeltas, derivedMap, base);

  // Cross-axis facts folded into the `base` handed to chip-constraint
  // matching, so `hide`/`disable` can react to another axis's live state
  // (render path only; the raw base stays untouched).
  //   dpAttnOn — effective DP-Attention resolves to "on" (positive degree
  //              or true), explicit override else derived-from-base.
  //   cpOn     — effective prefill-CP resolves to "on" (degree > 1),
  //              explicit override else derived-from-base.
  //   cpStrategy — effective CP layout ("zigzag" / "interleave"; explicit
  //              override else baked-in-base else "interleave").
  //   cpSizeTarget — the only enable-able CP size (runtime derives
  //              attn_cp_size = tp/dp); null when TP is unknown or the cp
  //              knob opts out via `freeSize: true`.
  //   effTp    — effective TP degree (override else derived).
  //   pdMode   — live PD-Disagg role; gates the decode-only HiSparse card.
  const attnDelta   = deltas.attention || {};
  const attnDerived = derivedMap.attention || {};
  const attnKnobs   = ((pgFeatures.attention || {}).knobs) || [];
  const effTp = (attnDelta.tp !== null && attnDelta.tp !== undefined)
    ? attnDelta.tp
    : (attnDerived.tp !== undefined ? attnDerived.tp : null);
  // A picked value whose entry is disabled under the live facts is skipped
  // by apply() and must not count as "on" (stale-state corner: e.g. CP=8
  // picked, then TP switched to 4). Only explicit picks can go stale;
  // derived-from-base values are always real.
  const staleExplicit = (knobId, picked) => {
    const knob = attnKnobs.find((k) => k.id === knobId);
    const e = knob ? findEntry(knob.values || [], picked) : null;
    return !!(e !== null && e !== undefined
      && evaluateChip(e, { ...base, effTp }).disabled);
  };
  const effDpAttn = (attnDelta.dpAttn !== null && attnDelta.dpAttn !== undefined)
    ? (staleExplicit("dpAttn", attnDelta.dpAttn) ? null : attnDelta.dpAttn)
    : (attnDerived.dpAttn !== undefined ? attnDerived.dpAttn : null);
  const dpAttnOn = (effDpAttn === true)
    || (typeof effDpAttn === "number" && effDpAttn > 1);
  const cpDpForbidCfg = (pgFeatures.attention || {}).interleaveCpRequiresDp1;
  const interleaveCpRequiresDp1 = typeof cpDpForbidCfg === "function"
    ? !!cpDpForbidCfg(base)
    : !!cpDpForbidCfg;
  // Runtime derivation attn_cp_size = tp/dp: models that allow interleave
  // CP + DP-Attention (e.g. GLM-5.3) derive TP / DP per attention-DP group;
  // models with `interleaveCpRequiresDp1` (e.g. DeepSeek-V4 on CUDA/HIP)
  // leave DP > 1 ungated so the startup-assert warning hint covers it.
  const dpDegEff = (typeof effDpAttn === "number" && effDpAttn > 0)
    ? effDpAttn : 1;
  const cpKnobFreeSize = !!(attnKnobs.find((k) => k.id === "cp") || {}).freeSize;
  const cpSizeTarget =
    (!cpKnobFreeSize
     && (interleaveCpRequiresDp1 ? dpDegEff === 1 : dpDegEff >= 1)
     && typeof effTp === "number" && effTp > 0 && effTp % dpDegEff === 0)
      ? effTp / dpDegEff : null;
  const cpSizeStale = (v) => typeof v === "number" && v > 1
    && cpSizeTarget !== null && v !== cpSizeTarget;
  const effCp = (attnDelta.cp !== null && attnDelta.cp !== undefined)
    ? ((staleExplicit("cp", attnDelta.cp) || cpSizeStale(attnDelta.cp))
        ? null : attnDelta.cp)
    : (attnDerived.cp !== undefined ? attnDerived.cp : null);
  const cpOn = typeof effCp === "number" && effCp > 1;
  const cpStrategy = ((attnDelta.cpStrategy
      && !staleExplicit("cpStrategy", attnDelta.cpStrategy))
    ? attnDelta.cpStrategy
    : (attnDerived.cpStrategy !== undefined ? attnDerived.cpStrategy : null))
    || "interleave";
  const constraintEffective = baseCell
    ? applyAllDeltas(baseCell.flags, baseCell.env, deltas, base, derivedMap)
    : null;
  const pdCardOwnsMode = ((pgFeatures.pdDisagg && pgFeatures.pdDisagg.modes) || []).length > 0;
  const pdMode = pdCardOwnsMode
    ? ((constraintEffective && constraintEffective.pdMode) || "off")
    : (base.pdMode || "off");
  const specAlgorithm = constraintEffective
    ? ((findFlagArg(constraintEffective.flags,
        "--speculative-algorithm") || "").toUpperCase() || null)
    : null;
  const constraintBase = {
    ...base, dpAttnOn, cpOn, cpStrategy, cpSizeTarget, effTp, pdMode,
    effCp: constraintEffective && cpEnabledIn(constraintEffective.flags)
      ? parseIntFlag(constraintEffective.flags, "--attn-cp-size") : 1,
    workerNnodes: baseCell?.nnodes ?? parseNnodes(base.nodes), specAlgorithm,
  };

  let baseCommand = "";
  let playgroundCommand = "";
  let diffLines = [];
  let pgFlagsLatest = [];
  let pgEnvLatest = [];
  // Render-only ratio injection (before the host/port tail); skipped if the
  // flags already carry the family, or the base cell sizes the pool explicitly
  // with --max-mamba-cache-size (the ratio would contradict its slot count).
  const withRatio = (fl, value) => {
    if (!value) return fl;
    if (fl.some((f) =>
      f.startsWith("--mamba-full-memory-ratio") || f.startsWith("--max-mamba-cache-size"))) return fl;
    const out = [...fl];
    const line = `--mamba-full-memory-ratio ${value}`;
    const i = out.findIndex((f) => f.startsWith("--host"));
    if (i >= 0) out.splice(i, 0, line);
    else out.push(line);
    return out;
  };
  if (baseCell) {
    baseCommand = renderCommandLines(baseCell, withRatio(baseCell.flags, pgRatios.base), baseCell.env, base, env, null, activeRunMode);
    const { flags: pgFlags, env: pgEnv, pdMode } = applyAllDeltas(baseCell.flags, baseCell.env, deltas, base, derivedMap);
    pgFlagsLatest = pgFlags;
    pgEnvLatest = pgEnv;
    playgroundCommand = renderCommandLines(baseCell, withRatio(pgFlags, pgRatios.eff), pgEnv, base, env, pdMode, activeRunMode);
    diffLines = computeDiff(baseCommand, playgroundCommand);
  }
  const hasDiff = diffLines.some((d) => d.kind !== "unchanged");
  // Broadcast both configs for outside consumers (the mamba ratio calculator):
  // `baseFlags`/`baseEnv` = cell + Deploy overlays (what the Deploy command
  // shows); `flags`/`env` = that plus playground overrides. Keyed on content
  // so re-renders don't spam events.
  const effectiveKey =
    pgFlagsLatest.join("\n") + " " + pgEnvLatest.join("\n") + " " +
    (baseCell ? baseCell.flags.join("\n") + " " + baseCell.env.join("\n") : "");
  useEffect(() => {
    if (typeof window === "undefined" || !baseCell) return;
    window.dispatchEvent(
      new CustomEvent("sglang-k3-effective-config", {
        detail: {
          flags: pgFlagsLatest,
          env: pgEnvLatest,
          baseFlags: baseCell.flags,
          baseEnv: baseCell.env,
        },
      })
    );
  }, [effectiveKey]);

  // Cross-cell verified detection: the emitted (env, flags) may match the
  // base cell itself or a sibling (different strategy). Only a verified sibling
  // shows the "Matches verified recipe" switch prompt; unverified or in-progress
  // cells retain the Submit action so readers can contribute verified results.
  const matchedCell = baseCell
    ? findMatchingCell(config.cells, base, pgEnvLatest, pgFlagsLatest)
    : null;
  const matchedStatus = matchedCell
    ? cellVerifyStatus(matchedCell, { ...base, ...matchedCell.match })
    : "unverified";
  const playgroundVerified = matchedStatus === "verified";
  const matchedSiblingCell = (matchedCell
    && DIMENSIONS.some((d) => matchedCell.match[d] !== base[d]))
    ? matchedCell : null;
  const verifiedSibling = matchedStatus === "verified" ? matchedSiblingCell : null;
  const showRecipeRating = !!(playgroundVerified && !verifiedSibling && baseCell
    && recipeRating && recipeRating.recipeId && recipeRating.available);
  const rating = showRecipeRating ? recipeRating.rating : null;
  const ratingBusy = showRecipeRating && recipeRating.busy;
  const castVote = (vote) => window.dispatchEvent(new CustomEvent("sglang-recipe-rating-vote", {
    detail: { recipeId: recipeRating.recipeId, vote },
  }));
  const pgSpecAlgoFlag = pgFlagsLatest.find(
    (f) => f.split(/[\s=]/)[0] === "--speculative-algorithm");
  // Off PD, the hint is a "you forgot to set it" warning and disappears once
  // the ceiling is explicit. A PD role always ships one, so that form would
  // never fire there — but the role is exactly where the sizing rule bites,
  // since the ceiling has to be set on both roles and the decode graphs sized
  // to what it leaves per rank. Under a role the hint switches to that form and
  // shows whether or not the flag is present.
  const pgPdRole = pdMode === "prefill" || pdMode === "decode";
  const pgSpecHint =
    !!pgSpecAlgoFlag &&
    (pgPdRole
      || !pgFlagsLatest.some(
        (f) => f.split(/[\s=]/)[0] === "--max-running-requests"));
  const specAlgoLabels = {
    EAGLE: "MTP", EAGLE3: "MTP", FROZEN_KV_MTP: "MTP",
    DSPARK: "DSpark", DFLASH: "DFlash", NGRAM: "N-gram",
    STANDALONE: "standalone draft",
  };
  const pgSpecAlgoValue = pgSpecAlgoFlag
    ? (pgSpecAlgoFlag.split(/[\s=]/).filter(Boolean)[1] || "") : "";
  const pgSpecAlgoName = specAlgoLabels[pgSpecAlgoValue.toUpperCase()]
    || pgSpecAlgoValue || "MTP";
  const specDefaultMrr = config.specDefaultMaxRunningRequests ?? 48;

  // Interleave prefill-CP + DP-Attention hint on the EFFECTIVE command:
  // models with `interleaveCpRequiresDp1` (e.g. DeepSeek-V4 on CUDA/HIP)
  // still assert attn_dp_size == 1 at startup; other models assign
  // tp_size / attn_dp_size CP ranks per DP group and require divisibility.
  const effectiveCpVal = parseIntFlag(pgFlagsLatest, "--attn-cp-size") || 1;
  const effectiveDpVal = parseIntFlag(pgFlagsLatest, "--attn-dp-size") || (dpAttnOnIn(pgFlagsLatest) ? dpDegEff : 1);
  const cpDpActive =
    cpEnabledIn(pgFlagsLatest)
    && (bakedCpStrategy(pgFlagsLatest) || "interleave") === "interleave"
    && dpAttnOnIn(pgFlagsLatest);
  const pgCpDpHint = cpDpActive && (
    interleaveCpRequiresDp1
    || (typeof effTp === "number" && effTp > 0
        && (effectiveDpVal * effectiveCpVal > effTp || effTp % (effectiveDpVal * effectiveCpVal) !== 0))
  );

  // Submission snippets: proposed cell + existing cell at the same match,
  // preserving any calculator-computed ratio shown in the command above.
  const proposedFlagsWithRatio = baseCell ? withRatio(pgFlagsLatest, pgRatios.eff) : [];
  const existingFlagsWithRatio = baseCell ? withRatio(baseCell.flags, pgRatios.base) : [];
  const proposedCellSnippet = baseCell
    ? serializeCell(base, pgEnvLatest, proposedFlagsWithRatio) : "";
  const existingCellSnippet = baseCell
    ? serializeCell(base, baseCell.env || [], existingFlagsWithRatio) : "";
  const submitResetRef = useRef("");
  useEffect(() => {
    if (submitResetRef.current && submitResetRef.current !== proposedCellSnippet) {
      setSubmitDraft({ sglangVersion: "", benchResult: "", notes: "" });
      setSubmitAttest({ ranCommand: false, reachedReady: false, outputCorrect: false });
    }
    submitResetRef.current = proposedCellSnippet;
  }, [proposedCellSnippet]);
  const submitUrl = baseCell ? buildSubmitUrl(base, {
    cellSnippet: proposedCellSnippet,
    existingCell: existingCellSnippet,
    sglangVersion: submitDraft.sglangVersion,
    benchResult: submitDraft.benchResult,
    notes: submitDraft.notes,
  }) : "";
  const submitReady =
    submitAttest.ranCommand && submitAttest.reachedReady && submitAttest.outputCorrect
    && submitDraft.sglangVersion.trim().length > 0;

  // PD-Disagg router, if configured. When a PD role is active, cURL retargets
  // to the router port and a companion router block renders below the command.
  const pdRouter = (baseCell && baseCell.pd && baseCell.router) || (pgPdRole
    && resolveRouter(config.playgroundFeatures
      && config.playgroundFeatures.pdDisagg, base)) || null;
  const curlPort = (pdRouter && pdRouter.port != null)
    ? pdRouter.port : PD_PORTS[pdMode]?.serve;
  const curlEnv = curlPort != null
    ? { ...env, CURL_PORT: String(curlPort), CURL_DECODE_PORT: String(curlPort),
        ASCEND_1214_PORT: String(curlPort) }
    : env;
  const curlTemplate = typeof config.curl === "function"
    ? config.curl({ ...base, pdMode }, baseCell) : config.curl;
  const curlText = interpolate(curlTemplate || "", curlEnv, modelName);
  const routerText = pdRouter && pdRouter.command
    ? interpolate(pdRouter.command, {
        ...env,
        PREFILL_PORT: PD_PORTS.prefill.serve,
        DECODE_PORT: PD_PORTS.decode.serve,
        ROUTER_PORT: pdRouter.port,
      }, modelName)
    : "";

  const resetAll = () => setDeltas(initialDeltas());

  const placeholderGroups = (() => {
    const out = { command: [], curl: [] };
    for (const [key, meta] of Object.entries(config.placeholders || {})) {
      if (typeof meta.showWhen === "function" && !meta.showWhen(base)) continue;
      (out[meta.target] || (out[meta.target] = [])).push({ key, ...meta });
    }
    return out;
  })();

  const handleSaveEnv = () => {
    saveEnv(envDraft);
    closeModal();
  };
  const writeClipboard = async (text) => {
    if (!text) return false;
    try {
      if (typeof navigator !== "undefined" && navigator.clipboard && typeof navigator.clipboard.writeText === "function") {
        await navigator.clipboard.writeText(text);
        return true;
      }
    } catch {}
    let ta = null;
    const prevFocus = typeof document !== "undefined" ? document.activeElement : null;
    try {
      const activeDialog = activeDialogRef.current && activeDialogRef.current.open && activeDialogRef.current.isConnected
        ? activeDialogRef.current
        : (typeof document.querySelector === "function" ? document.querySelector("dialog[open]") : null);
      const mount = activeDialog || document.body;
      if (!mount) return false;
      ta = document.createElement("textarea");
      ta.value = text;
      ta.setAttribute("readonly", "");
      ta.style.position = "fixed";
      ta.style.top = "-9999px";
      ta.style.left = "-9999px";
      ta.style.opacity = "0";
      mount.appendChild(ta);
      if (typeof ta.focus === "function") ta.focus({ preventScroll: true });
      ta.select();
      if (typeof ta.setSelectionRange === "function") ta.setSelectionRange(0, text.length);
      return !!document.execCommand("copy");
    } catch {
      return false;
    } finally {
      if (ta && ta.parentNode) ta.parentNode.removeChild(ta);
      if (prevFocus && prevFocus !== ta && typeof prevFocus.focus === "function" && prevFocus.isConnected) {
        try { prevFocus.focus({ preventScroll: true }); } catch {}
      }
    }
  };
  useEffect(() => {
    if (copyTimerRef.current) clearTimeout(copyTimerRef.current);
    setCopied(false);
  }, [playgroundCommand]);
  useEffect(() => {
    if (curlCopyTimerRef.current) clearTimeout(curlCopyTimerRef.current);
    setCurlCopied(false);
  }, [curlText]);
  useEffect(() => {
    if (routerCopyTimerRef.current) clearTimeout(routerCopyTimerRef.current);
    setRouterCopied(false);
  }, [routerText]);
  const handleCopy = async () => {
    if (!playgroundCommand) return;
    const ok = await writeClipboard(playgroundCommand);
    if (copyTimerRef.current) clearTimeout(copyTimerRef.current);
    setCopied(ok ? "copied" : "failed");
    copyTimerRef.current = setTimeout(() => setCopied(false), 1400);
  };
  const copyCurl = async () => {
    const ok = await writeClipboard(curlText);
    if (curlCopyTimerRef.current) clearTimeout(curlCopyTimerRef.current);
    setCurlCopied(ok ? "copied" : "failed");
    curlCopyTimerRef.current = setTimeout(() => setCurlCopied(false), 1400);
  };
  const copyRouter = async () => {
    const ok = await writeClipboard(routerText);
    if (routerCopyTimerRef.current) clearTimeout(routerCopyTimerRef.current);
    setRouterCopied(ok ? "copied" : "failed");
    routerCopyTimerRef.current = setTimeout(() => setRouterCopied(false), 1400);
  };

  // Summarize whichever dims the Deploy panel actually has — a config may drop
  // variant/quant/nodes or add its own (PD mode, ...), so nothing is hardcoded.
  const baseTokens = baseCell
    ? Object.entries(base)
        .filter(([k, v]) => v !== undefined && v !== ""
          && (!pgFeatures.baseSummaryDims || pgFeatures.baseSummaryDims.includes(k))
          && (!config.resolveRecipe || !(config.overlayDims || []).some(
            (d) => d.id === k && !rowVisible(d, base))))
        .map(([k, v]) => (k === "hw" ? String(v).toUpperCase() : String(v)))
    : [];

  const parseCurlEndpoint = (text) => {
    const src = String(text || "");
    const methodMatch = src.match(/(?:^|\s)(?:-X|--request)\s+(GET|POST|PUT|DELETE|PATCH)\b/i);
    const urlMatch = src.match(/https?:\/\/[^\s\x27\x22/]+(\/[^\s\x27\x22\\]*)/);
    if (urlMatch && urlMatch[1]) {
      const method = methodMatch
        ? methodMatch[1].toUpperCase()
        : (/\s(-d|--data|--data-raw|--data-binary|-F|--form)\b/.test(src) ? "POST" : "GET");
      return `${method} ${urlMatch[1]}`;
    }
    return "cURL";
  };

  const describeCurlFooter = (template, text, overriddenPort, hasRouter) => {
    const raw = String(template || "");
    const usesHost = /\{\{CURL_HOST\}\}/.test(raw);
    const portVarMatch = raw.match(/\{\{(CURL_DECODE_PORT|CURL_PORT|ASCEND_1214_PORT)\}\}/);
    const portVar = portVarMatch ? portVarMatch[1] : null;
    if (usesHost && portVar && overriddenPort == null) {
      return { kind: "host-and-port", portVar };
    }
    if (usesHost && portVar && overriddenPort != null) {
      return { kind: hasRouter ? "host-routed" : "host-role", port: String(overriddenPort) };
    }
    const fixedMatch = !portVar ? String(text || "").match(/https?:\/\/[^\s\x27\x22/:]+:(\d+)\b/) : null;
    if (usesHost && fixedMatch) {
      return { kind: "host-fixed", port: fixedMatch[1] };
    }
    if (usesHost) {
      return { kind: "host-only" };
    }
    return { kind: "generic" };
  };

  const curlEndpointLabel = parseCurlEndpoint(curlText);
  const curlFooterInfo = describeCurlFooter(curlTemplate, curlText, curlPort, Boolean(pdRouter));

  // ==========================================================================
  // 11. Render helpers
  // ==========================================================================
  const renderUiIcon = (name, size) => {
    const defaultSizes = { warning: 16, chevron: 13 };
    const dim = size || defaultSizes[name] || 14;
    const box = name === "up" || name === "down" ? 18 : 16;
    const svgProps = {
      width: dim,
      height: dim,
      viewBox: `0 0 ${box} ${box}`,
      fill: "none",
      stroke: "currentColor",
      // A 1.25px line at every size.
      strokeWidth: Number(((1.25 * box) / dim).toFixed(3)),
      strokeLinecap: "round",
      strokeLinejoin: "round",
      style: { display: "block", flexShrink: 0 },
      "aria-hidden": "true",
    };
    if (name === "up") {
      return (
        <svg {...svgProps}>
          <path d="M5.25 8.244C5.25 7.764 5.423 7.3 5.736 6.937L10 2C10.854 2.427 11.25 3.428 10.92 4.324L9.75 7.5H14.152C15.465 7.5 16.421 8.743 16.085 10.012L14.894 14.512C14.662 15.389 13.868 16 12.961 16H7.25C6.145 16 5.25 15.105 5.25 14" />
          <path d="M4.25 7.5H2.75C2.19772 7.5 1.75 7.94772 1.75 8.5V15C1.75 15.5523 2.19772 16 2.75 16H4.25C4.80228 16 5.25 15.5523 5.25 15V8.5C5.25 7.94772 4.80228 7.5 4.25 7.5Z" />
        </svg>
      );
    }
    if (name === "down") {
      return (
        <svg {...svgProps}>
          <path d="M5.25 9.756C5.25 10.236 5.423 10.7 5.736 11.063L10 16C10.854 15.573 11.25 14.572 10.92 13.676L9.75 10.5H14.152C15.465 10.5 16.421 9.257 16.085 7.988L14.894 3.488C14.662 2.611 13.868 2 12.961 2H7.25C6.145 2 5.25 2.895 5.25 4" />
          <path d="M4.25 2H2.75C2.19772 2 1.75 2.44772 1.75 3V9.5C1.75 10.0523 2.19772 10.5 2.75 10.5H4.25C4.80228 10.5 5.25 10.0523 5.25 9.5V3C5.25 2.44772 4.80228 2 4.25 2Z" />
        </svg>
      );
    }
    if (name === "copy") {
      return (
        <svg {...svgProps}>
          <rect x="2.75" y="5.5" width="7.75" height="7.75" rx="1.85" />
          <path d="M5.5 5.5V4.6a1.85 1.85 0 0 1 1.85-1.85h4.05a1.85 1.85 0 0 1 1.85 1.85v4.05a1.85 1.85 0 0 1-1.85 1.85h-.9" />
        </svg>
      );
    }
    if (name === "check") {
      return (
        <svg {...svgProps}>
          <path d="M2.75 8.65 6.15 12.05 13.25 3.95" />
        </svg>
      );
    }
    if (name === "curl") {
      return (
        <svg {...svgProps}>
          <rect x="2.75" y="2.75" width="10.5" height="10.5" rx="2" />
          <path d="M5.4 6.5 7.15 8 5.4 9.5" />
          <path d="M8.5 9.5h2.1" />
        </svg>
      );
    }
    if (name === "arrow-up") {
      return (
        <svg {...svgProps}>
          <path d="M4.25 6.5 8 2.75l3.75 3.75" />
          <path d="M8 13.25V2.75" />
        </svg>
      );
    }
    if (name === "arrow-right") {
      return (
        <svg {...svgProps}>
          <path d="M2.75 8h10.5" />
          <path d="M9.5 4.25 13.25 8 9.5 11.75" />
        </svg>
      );
    }
    if (name === "reset") {
      return (
        <svg {...svgProps}>
          <path d="M3.45 5.38A5.25 5.25 0 1 1 2.75 8" />
          <path d="M3.45 2.75v2.63h2.63" />
        </svg>
      );
    }
    if (name === "upload") {
      return (
        <svg {...svgProps}>
          <path d="M8 9.75v-7" />
          <path d="M5.25 5.5 8 2.75l2.75 2.75" />
          <path d="M2.75 9.75v1.5a2 2 0 0 0 2 2h6.5a2 2 0 0 0 2-2v-1.5" />
        </svg>
      );
    }
    if (name === "external") {
      return (
        <svg {...svgProps}>
          <path d="M7.65 2.75H4.75a2 2 0 0 0-2 2v6.5a2 2 0 0 0 2 2h6.5a2 2 0 0 0 2-2V8.35" />
          <path d="M9.95 2.75h3.3v3.3" />
          <path d="M7.5 8.5 13.05 2.95" />
        </svg>
      );
    }
    if (name === "close") {
      return (
        <svg {...svgProps}>
          <path d="M4.25 4.25 11.75 11.75" />
          <path d="M11.75 4.25 4.25 11.75" />
        </svg>
      );
    }
    if (name === "warning") {
      return (
        <svg {...svgProps}>
          <path d="M6.75 3.6a1.42 1.42 0 0 1 2.5 0l4.2 7.65a1.42 1.42 0 0 1-1.25 2.15H3.8a1.42 1.42 0 0 1-1.25-2.15l4.2-7.65Z" />
          <path d="M8 6.55v2.75" />
          <circle cx="8" cy="11.3" r="0.68" fill="currentColor" stroke="none" />
        </svg>
      );
    }
    if (name === "chevron") {
      return (
        <svg {...svgProps}>
          <path d="M4.5 6.25 8 9.75l3.5-3.5" />
        </svg>
      );
    }
    return (
      <svg {...svgProps}>
        <path d="M2.75 4.65h1.5" />
        <path d="M8.05 4.65h5.2" />
        <circle cx="6.15" cy="4.65" r="1.9" />
        <path d="M2.75 11.35h5.2" />
        <path d="M11.75 11.35h1.5" />
        <circle cx="9.85" cy="11.35" r="1.9" />
      </svg>
    );
  };

  const renderCopyLabel = (copyState) => {
    const isCopied = copyState === true || copyState === "copied";
    const isFailed = copyState === "failed";
    return (
      <span style={s.copyLabelStack}>
        <span style={{ ...s.copyLabelItem, visibility: (!isCopied && !isFailed) ? "visible" : "hidden" }} aria-hidden={isCopied || isFailed}>
          {renderUiIcon("copy")}
          <span>Copy</span>
        </span>
        <span style={{ ...s.copyLabelItem, visibility: isCopied ? "visible" : "hidden" }} aria-hidden={!isCopied}>
          {renderUiIcon("check")}
          <span>Copied</span>
        </span>
        <span style={{ ...s.copyLabelItem, visibility: isFailed ? "visible" : "hidden" }} aria-hidden={!isFailed}>
          {renderUiIcon("warning", 14)}
          <span>Failed</span>
        </span>
      </span>
    );
  };

  const renderAutoParenthetical = (text) => {
    if (typeof text !== "string") return text;
    const parts = text.split(/(\([^)]{1,28}\))/g);
    if (parts.length === 1) return text;
    return parts.map((part, i) =>
      part.startsWith("(") && part.endsWith(")")
        ? <span key={i} style={{ display: "inline-block", whiteSpace: "nowrap", maxWidth: "100%" }}>{part}</span>
        : part
    );
  };

  // Chip: checked when `current === value`; disabled chips are unclickable.
  const renderChip = (label, current, value, onPick, opts = {}) => {
    const checked = current === value;
    const disabled = !!opts.disabled;
    const isToggle = !!opts.isToggle;
    const tabIdx = disabled ? -1 : (opts.tabIndex !== undefined ? opts.tabIndex : 0);
    return (
      <span
        key={`${label}-${value === null ? "auto" : value}`}
        className="sg-command-visualizer-choice"
        data-radio-val={!isToggle ? String(value) : undefined}
        role={isToggle ? "switch" : "radio"}
        aria-checked={checked}
        aria-disabled={disabled}
        tabIndex={tabIdx}
        style={{
          ...s.chip,
          ...(checked ? s.chipChecked : {}),
          ...(disabled ? s.chipDisabled : {}),
        }}
        title={disabled ? (opts.disabledReason || "Not available") : ""}
        onClick={() => { if (!disabled) onPick(value); }}
        onKeyDown={(e) => {
          if (disabled) return;
          if (!isToggle && typeof opts.onRadioArrow === "function"
            && (e.key === "ArrowLeft" || e.key === "ArrowRight" || e.key === "ArrowUp" || e.key === "ArrowDown" || e.key === "Home" || e.key === "End")) {
            opts.onRadioArrow(e, value);
            return;
          }
          if (e.key !== "Enter" && e.key !== " ") return;
          e.preventDefault();
          onPick(value);
        }}
      >
        <span>{renderAutoParenthetical(label)}</span>
      </span>
    );
  };

  // Custom accessible dropdown over a chip-schema `entries` array. Hidden
  // entries are excluded; disabled entries show "(n/a)" and cannot be picked.
  // Renders an anchored listbox with adaptive width spawning below the trigger.
  const renderAxisNote = (text) => {
    const clean = typeof text === "string" ? text.replace(/^⚠️?\s*/, "") : text;
    return (
      <div className="sg-pg-axis-alert" style={s.axisNote}>
        <span style={s.mtpWarnIcon} aria-hidden="true">{renderUiIcon("warning")}</span>
        <div>{clean}</div>
      </div>
    );
  };

  const renderSelect = (current, entries, onPick, base, labelFor, opts = {}) => {
    const hideSet = new Set(opts.hideValues || []);
    const items = [];
    for (const entry of (entries || [])) {
      const c = helpers.evaluateChip(entry, base);
      if (c.hidden) continue;
      if (hideSet.has(c.value)) continue;
      const lbl = labelFor
        ? labelFor(c)
        : (c.label !== undefined ? c.label
          : c.value === null ? "Auto" : String(c.value));
      items.push({ ...c, label: lbl });
    }
    let idx = items.findIndex((c) => c.value === current);
    if (idx === -1) idx = 0;
    const selectKey = opts.selectId || items.map((c) => c.label).join("|");
    const menuId = `sg-pg-select-menu-${String(selectKey).replace(/[^a-zA-Z0-9_-]/g, "-")}`;
    const isDisabled = !!opts.disabled || items.length === 0;
    const isOpen = !isDisabled && openSelectKey === selectKey;
    const currentItem = items[idx] || { label: "" };
    const currentText = `${currentItem.label}${currentItem.disabled ? " (n/a)" : ""}`;
    const findNextEnabled = (start, delta) => {
      if (!items.length) return -1;
      for (let step = 1; step <= items.length; step += 1) {
        const candidate = (start + delta * step + items.length) % items.length;
        if (!items[candidate].disabled) return candidate;
      }
      return -1;
    };
    const openMenu = () => {
      if (isDisabled) return;
      syncSelectMenuLayout(selectKey, items.length);
      setOpenSelectActiveIdx(items[idx] && !items[idx].disabled ? idx : findNextEnabled(-1, 1));
      setOpenSelectKey(selectKey);
    };
    const chooseItem = (item) => {
      if (!item || item.disabled) return;
      onPick(item.value);
      closeSelect();
      const trigger = selectTriggerRefs.current[selectKey];
      if (trigger && typeof trigger.focus === "function") trigger.focus();
    };
    return (
      <div
        className="sg-command-select-wrap"
        data-open={isOpen ? "true" : "false"}
        ref={(el) => { selectWrapRefs.current[selectKey] = el; }}
      >
        <button
          type="button"
          ref={(el) => { selectTriggerRefs.current[selectKey] = el; }}
          className="sg-command-select"
          role="combobox"
          aria-haspopup="listbox"
          aria-expanded={isOpen}
          aria-controls={isOpen ? menuId : undefined}
          aria-labelledby={opts.labelId}
          aria-label={opts.labelId ? undefined : opts.ariaLabel}
          aria-activedescendant={isOpen && openSelectActiveIdx >= 0 ? `${menuId}-opt-${openSelectActiveIdx}` : undefined}
          style={{ ...s.select, ...(isDisabled ? s.chipDisabled : {}) }}
          disabled={isDisabled}
          title={opts.disabled ? (opts.disabledReason || "Not available") : ""}
          onClick={() => {
            if (isOpen) cancelExit(document.getElementById(menuId)) || closeSelect();
            else openMenu();
          }}
          onKeyDown={(e) => {
            if (isDisabled) return;
            if (e.key === "ArrowDown" || e.key === "ArrowUp") {
              e.preventDefault();
              if (!isOpen) openMenu();
              else setOpenSelectActiveIdx((cur) => findNextEnabled(cur < 0 ? -1 : cur, e.key === "ArrowDown" ? 1 : -1));
            } else if (e.key === "Home" && isOpen) {
              e.preventDefault();
              setOpenSelectActiveIdx(findNextEnabled(-1, 1));
            } else if (e.key === "End" && isOpen) {
              e.preventDefault();
              setOpenSelectActiveIdx(findNextEnabled(0, -1));
            } else if (e.key === "Enter" || e.key === " ") {
              e.preventDefault();
              if (!isOpen) openMenu();
              else if (openSelectActiveIdx >= 0) chooseItem(items[openSelectActiveIdx]);
            } else if (e.key === "Tab" && isOpen) {
              setOpenSelectKey(null);
            }
          }}
        >
          <span className="sg-command-select-sizer" aria-hidden="true">
            {items.map((c, i) => (
              <span key={i}>{c.label}{c.disabled ? " (n/a)" : ""}</span>
            ))}
          </span>
          <span className="sg-command-select-value">{currentText}</span>
          <span className="sg-command-select-chevron" aria-hidden="true">{renderUiIcon("chevron")}</span>
        </button>
        {isOpen && (
          <div
            id={menuId}
            role="listbox"
            className="sg-command-select-menu"
            data-align={openSelectAlignEnd ? "end" : undefined}
            data-placement={openSelectPlaceTop ? "top" : "bottom"}
            style={{ maxHeight: `${openSelectMenuMaxH}px` }}
          >
            {items.map((c, i) => {
              const active = i === idx;
              const highlighted = i === openSelectActiveIdx;
              return (
                <button
                  key={i}
                  id={`${menuId}-opt-${i}`}
                  type="button"
                  role="option"
                  tabIndex={-1}
                  aria-selected={active}
                  disabled={c.disabled}
                  aria-disabled={c.disabled ? "true" : undefined}
                  data-highlighted={!c.disabled && highlighted ? "true" : "false"}
                  className="sg-command-select-option"
                  onMouseEnter={() => { if (!c.disabled) setOpenSelectActiveIdx(i); }}
                  onMouseDown={(e) => e.preventDefault()}
                  onClick={() => chooseItem(c)}
                >
                  <span className="sg-command-select-option-label">
                    {c.label}{c.disabled ? " (n/a)" : ""}
                  </span>
                  {active && <span className="sg-command-select-check" aria-hidden="true">{renderUiIcon("check")}</span>}
                </button>
              );
            })}
          </div>
        )}
      </div>
    );
  };

  // Mirrors renderWarn in _deployment.jsx (Mintlify strips module state, so the
  // engines cannot share it): [label](#anchor) links become scrollIntoView
  // buttons, so the hash that carries the selection is not overwritten.
  const renderWarn = (text) => {
    const out = [];
    const re = /\[([^\]]+)\]\(#([^)]+)\)/g;
    let last = 0;
    for (let m; (m = re.exec(text)); last = m.index + m[0].length) {
      if (m.index > last) out.push(text.slice(last, m.index));
      const anchor = m[2];
      out.push(
        <button
          key={m.index}
          type="button"
          onClick={() => {
            const el = document.getElementById(anchor);
            if (el) el.scrollIntoView({ behavior: scrollBehavior(), block: "start" });
          }}
          style={{
            background: "transparent",
            border: "none",
            padding: 0,
            color: "var(--sg-link)",
            cursor: "pointer",
            font: "inherit",
            fontWeight: 600,
            textDecoration: "underline",
            textUnderlineOffset: "0.34em",
            textDecorationThickness: "1px",
            textDecorationSkipInk: "none",
          }}
        >
          {m[1]}
        </button>
      );
    }
    if (last < text.length) out.push(text.slice(last));
    return out;
  };

  // ==========================================================================
  // 12. JSX render
  // ==========================================================================
  if (baseCell && baseCell.pd && baseCell.pdMode === "router") return (
    <div style={s.container} className="not-prose sg-command-visualizer" data-sg-playground="true">
      <div style={{ ...s.baseStrip, display: "block", lineHeight: "1.55" }}>
        Select Prefill or Decode in the Deployment panel to tune that worker.
        The Router tab contains the shared frontend command.
      </div>
    </div>
  );
  // A redirect cell's flags are a pointer, not a launch command, so there is
  // nothing to compose on top of it; show the same banner as the Deploy panel.
  if (baseCell && baseCell.redirect) return (
    <div style={s.container} className="not-prose sg-command-visualizer" data-sg-playground="true">
      <div style={{ ...s.baseStrip, display: "flex", alignItems: "flex-start", gap: "8px", lineHeight: "1.55" }}>
        <span style={s.mtpWarnIcon} aria-hidden="true">{renderUiIcon("warning")}</span>
        <div>
          {baseCell.warn
            ? renderWarn(baseCell.warn)
            : "This platform is not configured through the Playground."}
        </div>
      </div>
    </div>
  );
  return (
    <div style={s.container} className="not-prose sg-command-visualizer" data-sg-playground="true">
      <div className="sg-visualizer-flow" style={{ display: "flex", flexDirection: "column", gap: "8px" }}>
      <div className="sg-pg-controls" style={s.cardStack}>
      {/* Inherited base summary */}
      <div className="sg-pg-base" style={s.baseStrip}>
        <span className="sg-pg-base-label" style={s.baseStripLabel}>Inherited base</span>
        <div className="sg-pg-base-body" style={s.baseStripBody}>
          <div className="sg-pg-base-info" style={s.baseStripInfo}>
            {baseTokens.length > 0 ? (
              <div className="sg-pg-base-tokens" style={s.baseStripTokens}>
                {baseTokens.map((tok, i) => (
                  <code key={`${tok}-${i}`} style={s.baseStripSummary}>{tok}</code>
                ))}
              </div>
            ) : (
              <code style={s.baseStripSummary}>
                (No verified cell at the current Deployment selection, showing Playground overrides only)
              </code>
            )}
          </div>
          {/* scrollIntoView (not hash nav) so the base-cell hash survives.
              Target the configurator ITSELF: the "## Deployment" heading sits
              above the install accordion and a screenful of prose, so landing on
              the heading leaves the panel you came for off-screen. The heading
              slugs stay as fallbacks for a page that renders no configurator. */}
          <div className="sg-pg-base-actions" style={s.baseStripActions}>
            <button
              type="button"
              className="sg-command-action-btn"
              data-accent="warm"
              style={s.iconButton}
              onClick={() => {
                const el = document.getElementById(DEPLOYMENT_COMPONENT_ID)
                  || document.getElementById("deployment")
                  || document.getElementById("deploy");
                if (el) el.scrollIntoView({ behavior: scrollBehavior(), block: "start" });
              }}
            >
              {renderUiIcon("arrow-up")}
              <span>Switch base</span>
            </button>
            <button
              type="button"
              className="sg-command-action-btn"
              style={s.iconButton}
              aria-label="Reset all overrides"
              title="Reset all overrides"
              onClick={resetAll}
            >
              {renderUiIcon("reset")}
              <span>Reset</span>
            </button>
          </div>
        </div>
      </div>

      {/* Unified axis controls card matching Deployment selector layout. */}
      {(() => {
        const renderedAxes = [];
        for (const [axisId, handler] of Object.entries(AXIS_HANDLERS)) {
          const fc = pgFeatures[axisId];
          if (!fc) continue;
          // An axis whose feature is not switched on in the Deploy panel has
          // nothing to tune — declared per config as `showWhen(base)`.
          if (typeof fc.showWhen === "function" && !fc.showWhen(constraintBase)) continue;
          const setValue = (next) => setDeltas((d) =>
            normalizeDeltas(
              updateAxisDeltas(d, axisId, next, constraintBase), derivedMap, base, axisId));
          const axisValue = deltas[axisId] !== undefined ? deltas[axisId] : handler.initState(fc, base);
          const rendered = handler.render({
            axisId, value: axisValue, setValue,
            // constraintBase = 5 cell dims + cross-axis facts (dpAttnOn, pdMode).
            fc, base: constraintBase, s, h: helpers, renderChip, renderSelect, renderAxisNote,
            derived: derivedMap[axisId] || null,
            renderUiIcon, armRoll, paintRoll, commitRangeNumber,
          });
          if (!rendered) continue;
          const group = exclusiveGroupsFor(axisId, constraintBase).find(
            (g) => g.axes[0] === axisId && g.note);
          renderedAxes.push(group ? (
            <div key={axisId} className="sg-pg-axis-group">
              {rendered}
              <div role="note" className="sg-pg-axis-note" style={{ fontSize: "var(--sg-text-xs)", opacity: 0.75 }}>
                {group.note}
              </div>
            </div>
          ) : rendered);
        }
        return renderedAxes.length > 0 ? (
          <div className="sg-pg-axes" style={s.axesCard}>{renderedAxes}</div>
        ) : null;
      })()}
      </div>

      {/* Command box (diff vs verified base) */}
      <div className="sg-pg-cmd-card sg-pg-cmd-card--split" style={s.card}>
        <div className="sg-pg-cmd-title">
          <span>Command</span>
          <small>Compare with base</small>
        </div>
        <div style={s.commandWrap}>
          <div className="sg-cmd-head" style={s.commandHeader}>
            <div className="sg-cmd-head-left" style={s.headerLeft}>
              <div
                className="sg-badge"
                data-status={matchedStatus}
                title={matchedStatus === "in-progress" ? "Final verification in progress" : undefined}
              >
                <span>{VERIFY_LABEL[matchedStatus]}</span>
              </div>
              <div style={s.runModeWrap} role="tablist" aria-label="Output format">
                {runModes.map((mode, index) => (
                  <button
                    key={mode}
                    type="button"
                    className="sg-command-visualizer-tab"
                    tabIndex={activeRunMode === mode ? 0 : -1}
                    style={s.runModeChip(activeRunMode === mode, index, runModes.length)}
                    onClick={() => setRunMode(mode)}
                    onKeyDown={(e) => {
                      if (runModes.length < 2) return;
                      let nextIndex = -1;
                      if (e.key === "ArrowRight" || e.key === "ArrowDown") {
                        nextIndex = (index + 1) % runModes.length;
                      } else if (e.key === "ArrowLeft" || e.key === "ArrowUp") {
                        nextIndex = (index - 1 + runModes.length) % runModes.length;
                      } else if (e.key === "Home") {
                        nextIndex = 0;
                      } else if (e.key === "End") {
                        nextIndex = runModes.length - 1;
                      }
                      if (nextIndex === -1) return;
                      e.preventDefault();
                      setRunMode(runModes[nextIndex]);
                      const tabs = e.currentTarget.parentElement && e.currentTarget.parentElement.querySelectorAll('[role="tab"]');
                      if (tabs && tabs[nextIndex]) tabs[nextIndex].focus();
                    }}
                    role="tab"
                    id={`${DEPLOYMENT_COMPONENT_ID}-pg-tab-${mode}`}
                    aria-controls={`${DEPLOYMENT_COMPONENT_ID}-pg-panel`}
                    aria-selected={activeRunMode === mode}
                  >
                    <span>{mode === "docker" ? "Docker" : "Python"}</span>
                  </button>
                ))}
              </div>
            </div>
            <div className="sg-cmd-head-actions" style={s.iconRow}>
              <button
                type="button"
                className="sg-command-action-btn"
                data-copied={copied === "copied" || copied === true ? "true" : undefined}
                data-copy-failed={copied === "failed" ? "true" : undefined}
                disabled={!playgroundCommand}
                style={{ ...s.iconButton, ...(!playgroundCommand ? { opacity: 0.45, cursor: "not-allowed" } : {}) }}
                onClick={handleCopy}
              >
                {renderCopyLabel(copied)}
              </button>
              <button type="button" className="sg-command-action-btn" style={s.iconButton} onClick={(e) => openModal("curl", e.currentTarget)}>
                {renderUiIcon("curl")}
                <span>cURL</span>
              </button>
              <button type="button" className="sg-command-action-btn" style={s.iconButton} onClick={(e) => openModal("env", e.currentTarget)}>
                {renderUiIcon("env")}
                <span>Env</span>
              </button>
            </div>
          </div>
          <pre
            className="sg-cmd-pre"
            role="tabpanel"
            id={`${DEPLOYMENT_COMPONENT_ID}-pg-panel`}
            aria-labelledby={`${DEPLOYMENT_COMPONENT_ID}-pg-tab-${activeRunMode}`}
            style={s.commandPre}
          >
            {baseCell ? (
              <span className="sg-cmd-diff-inner">
                {diffLines.map((d, i) => (
                  <span
                    key={i}
                    style={{
                      ...(d.kind === "added" ? s.diffLineAdded :
                      d.kind === "removed" ? s.diffLineRemoved :
                      hasDiff ? s.diffLineUnchanged : s.commandLine),
                      ...(d.kind === "removed" ? { userSelect: "none", WebkitUserSelect: "none" } : {}),
                    }}
                  >
                    {hasDiff && (
                      <span style={{ userSelect: "none", WebkitUserSelect: "none" }} aria-hidden="true">
                        {d.kind === "added" ? "+ " : d.kind === "removed" ? "- " : "  "}
                      </span>
                    )}
                    {d.line}{"\n"}
                  </span>
                ))}
              </span>
            ) : "# No verified base cell at the current Deployment selection.\n# Pick a supported hardware/variant in the Deployment panel to populate the playground base."}
          </pre>
          {pgSpecHint && (
            <div className="sg-cmd-warn" style={s.mtpWarn}>
              <span style={s.mtpWarnIcon} aria-hidden="true">{renderUiIcon("warning")}</span>
              <div>
                {pgPdRole ? (
                  <>Speculative decoding ({pgSpecAlgoName}) is on. For a target concurrency of N, set <code>--max-running-requests &lt;N*2&gt;</code> on <strong>both</strong> the prefill and decode roles. That ceiling is server-wide and floor-divided by <code>attn_dp_size</code>, so size the decode graphs to the per-rank batch it leaves: <code>--cuda-graph-bs-decode</code> up to <code>N*2 / dp_size</code>.</>
                ) : (
                  <>Speculative decoding ({pgSpecAlgoName}) is on. SGLang {specDefaultMrr === 48 ? "resets" : "defaults"} <code>--max-running-requests</code> to <strong>{specDefaultMrr}</strong> when it isn't set. Add <code>--max-running-requests &lt;N&gt;</code> sized for your target concurrency.</>
                )}
              </div>
            </div>
          )}
          {pgCpDpHint && (
            <div className="sg-cmd-warn" style={s.mtpWarn}>
              <span style={s.mtpWarnIcon} aria-hidden="true">{renderUiIcon("warning")}</span>
              <div>
                {interleaveCpRequiresDp1 ? (
                  <>Interleave prefill-CP together with DP-Attention: current SGLang releases assert <code>attn_dp_size == 1</code> for the interleave layout, so this command fails at startup. Combined CP + DP-Attention support is planned upstream. Keep one of the two off until it lands.</>
                ) : (
                  <>Interleave prefill-CP with DP-Attention requires <code>tp_size</code> to be divisible by <code>attn_dp_size * attn_cp_size</code> (each attention-DP group owns <code>tp_size / attn_dp_size</code> CP ranks). Choose a CP size equal to <code>TP / DP</code> or lower DP-Attention.</>
                )}
              </div>
            </div>
          )}
          {showRecipeRating && (
            <div style={s.commandFooter} className="sg-recipe-rating-bar" aria-busy={!rating || ratingBusy}>
              <span>Did this recipe work for you?</span>
              <div style={s.ratingGroup} role="group" aria-label="Recipe feedback">
                <button
                  type="button"
                  className="sg-recipe-rating-btn"
                  aria-disabled={ratingBusy}
                  aria-pressed={rating ? rating.mine === "up" : false}
                  aria-label={rating ? `This recipe worked (${rating.up})` : "This recipe worked"}
                  onClick={() => castVote("up")}
                  style={s.ratingButton("up", rating ? rating.mine === "up" : false, false)}
                >
                  {renderUiIcon("up", 14)}
                  <span style={{ lineHeight: 1 }}>{rating ? rating.up : 0}</span>
                </button>
                <span style={s.ratingDivider} aria-hidden="true" />
                <button
                  type="button"
                  className="sg-recipe-rating-btn"
                  aria-disabled={ratingBusy}
                  aria-pressed={rating ? rating.mine === "down" : false}
                  aria-label={rating ? `This recipe did not work (${rating.down})` : "This recipe did not work"}
                  onClick={() => castVote("down")}
                  style={s.ratingButton("down", rating ? rating.mine === "down" : false, false)}
                >
                  {renderUiIcon("down", 14)}
                  <span style={{ lineHeight: 1 }}>{rating ? rating.down : 0}</span>
                </button>
              </div>
              {recipeRating.error && (
                <span role="status" style={{ flexBasis: "100%", color: "var(--sg-err-ink)" }}>
                  {recipeRating.error}
                </span>
              )}
            </div>
          )}
          {(verifiedSibling || (!playgroundVerified && baseCell)) && (
            <div className="sg-pg-cmd-footer" style={s.commandFooter}>
              {verifiedSibling ? (
                <>
                  <span className="sg-pg-matched-hint" style={{ display: "inline-flex", alignItems: "center", gap: "6px", flexWrap: "wrap" }}>
                    <span>Matches verified recipe</span>
                    <code style={{ fontFamily: "var(--sg-mono)", fontSize: "var(--sg-text-xs)" }}>
                      {verifiedSibling.match.strategy}
                    </code>
                  </span>
                  <button
                    type="button"
                    className="sg-command-action-btn"
                    style={s.iconButton}
                    onClick={() => {
                      const m = verifiedSibling.match;
                      setDeltas(initialDeltas());
                      const req = new CustomEvent("sglang-deploy-request-selection", {
                        detail: m,
                        cancelable: true,
                      });
                      const unhandled = window.dispatchEvent(req);
                      if (unhandled) {
                        const merged = { ...base, ...m };
                        const hash = new URLSearchParams(merged).toString();
                        window.history.replaceState(
                          window.history.state,
                          "",
                          `${window.location.pathname}${window.location.search}#${hash}`,
                        );
                        setBase(merged);
                      }
                    }}
                  >
                    <span>Switch base</span>
                    {renderUiIcon("arrow-right", 14)}
                  </button>
                </>
              ) : (
                <>
                  <span>Verified this setup on your hardware?</span>
                  <button
                    type="button"
                    className="sg-command-action-btn"
                    data-accent="warm"
                    style={{ ...s.iconButton, fontWeight: 600 }}
                    onClick={(e) => openModal("submit", e.currentTarget)}
                    title="I verified this command on my hardware. Open a pre-filled GitHub issue to land it as a cookbook cell."
                  >
                    {renderUiIcon("upload")}
                    <span>Submit</span>
                  </button>
                </>
              )}
            </div>
          )}
        </div>
      </div>

      {/* PD-Disagg router companion (separate block so the role diff stays pure). */}
      {pdRouter && routerText && (
        <div className="sg-pg-cmd-card" style={s.card}>
          <div style={s.title}>Router</div>
          <div style={{ fontSize: "var(--sg-text-xs)", color: "var(--sg-muted)", margin: "0 0 6px" }}>
            Run after both roles are up. Substitute <code>{"<prefill-host>"}</code> /{" "}
            <code>{"<decode-host>"}</code> with reachable hosts (both <code>127.0.0.1</code>{" "}
            on a same-host deployment). Client traffic (cURL) targets this router.
          </div>
          <div style={s.commandWrap}>
            <div className="sg-cmd-modal-code-head" style={{ ...s.commandHeader, paddingLeft: "16px" }}>
              <div style={{ fontSize: "var(--sg-text-xs)", fontWeight: 600, color: "var(--sg-muted)" }}>Port {pdRouter.port}</div>
              <button
                type="button"
                className="sg-command-action-btn"
                data-copied={routerCopied === "copied" || routerCopied === true ? "true" : undefined}
                data-copy-failed={routerCopied === "failed" ? "true" : undefined}
                style={s.iconButton}
                onClick={copyRouter}
              >
                {renderCopyLabel(routerCopied)}
              </button>
            </div>
            <pre className="sg-cmd-pre" style={s.commandPre}>{routerText}</pre>
          </div>
        </div>
      )}
      </div>

      {/* cURL modal — native <dialog> in top layer (escapes @container) */}
      {modal === "curl" && (
        <dialog ref={openDialog} tabIndex={-1} className="sg-modal-box" data-swap={modalSwap ? "true" : undefined} style={s.dialog}
                aria-labelledby="sg-pg-modal-curl-title"
                onClose={() => setModal(null)} onCancel={onDialogCancel} onPointerDown={onDialogPointerDown} onClick={onDialogClick}>
          <div className="sg-modal-head" style={s.modalHeader}>
            <div>
              <div id="sg-pg-modal-curl-title" style={s.modalTitle}>cURL example</div>
              <div style={s.modalSubtitle}>{modelName || "(unresolved)"}</div>
            </div>
            <button type="button" className="sg-modal-close-btn" style={s.modalCloseBtn} onClick={closeModal} aria-label="Close">
              {renderUiIcon("close")}
            </button>
          </div>
          <div className="sg-modal-body">
          <div style={s.commandWrap}>
            <div className="sg-cmd-modal-code-head" style={{ ...s.commandHeader, paddingLeft: "16px" }}>
              <span style={{ fontFamily: "var(--sg-mono)", fontSize: "var(--sg-text-xs)", fontWeight: 600, color: "var(--sg-muted)" }}>
                {curlEndpointLabel}
              </span>
              <button
                type="button"
                className="sg-command-action-btn sg-curl-head-copy"
                data-copied={curlCopied === "copied" || curlCopied === true ? "true" : undefined}
                data-copy-failed={curlCopied === "failed" ? "true" : undefined}
                style={s.iconButton}
                onClick={copyCurl}
              >
                {renderCopyLabel(curlCopied)}
              </button>
            </div>
            <pre className="sg-cmd-pre" style={s.commandPre}>{curlText}</pre>
          </div>
          {pdRouter && (
            <p style={{ fontSize: "var(--sg-text-xs)", opacity: 0.85, marginTop: 8 }}>
              <strong>PD disaggregation active.</strong>{" "}
              {curlFooterInfo.kind === "host-routed" ? (
                <>This targets the router on <code>:{pdRouter.port}</code>. Client traffic must not hit the role servers directly.</>
              ) : curlFooterInfo.kind === "host-fixed" ? (
                <>This recipe fixes the cURL example to <code>:{curlFooterInfo.port}</code>, while the PD router listens on <code>:{pdRouter.port}</code>. Send PD client traffic to <code>:{pdRouter.port}</code>.</>
              ) : (
                <>The PD router listens on <code>:{pdRouter.port}</code>. Send PD client traffic to <code>:{pdRouter.port}</code>.</>
              )}
            </p>
          )}
          </div>
          <div className="sg-modal-foot" style={s.modalFooter}>
            <p style={s.modalFooterNote}>
              {curlFooterInfo.kind === "host-and-port" && (<>Host and port come from <span style={s.modalFooterCode}>CURL_HOST</span> and <span style={s.modalFooterCode}>{curlFooterInfo.portVar || "CURL_PORT"}</span>.</>)}
              {curlFooterInfo.kind === "host-routed" && (<>Host comes from <span style={s.modalFooterCode}>CURL_HOST</span>. Port <span style={s.modalFooterCode}>{curlFooterInfo.port}</span> is set by the PD router.</>)}
              {curlFooterInfo.kind === "host-role" && (<>Host comes from <span style={s.modalFooterCode}>CURL_HOST</span>. Port <span style={s.modalFooterCode}>{curlFooterInfo.port}</span> is set by the PD role.</>)}
              {curlFooterInfo.kind === "host-fixed" && (<>Host comes from <span style={s.modalFooterCode}>CURL_HOST</span>. Port <span style={s.modalFooterCode}>{curlFooterInfo.port}</span> is fixed by this recipe.</>)}
              {curlFooterInfo.kind === "host-only" && (<>Host comes from <span style={s.modalFooterCode}>CURL_HOST</span>.</>)}
              {curlFooterInfo.kind === "generic" && "Edit placeholder values in the Env panel."}
            </p>
            <div className="sg-curl-foot-actions">
              <button
                type="button"
                className="sg-command-action-btn sg-curl-foot-copy"
                data-copied={curlCopied === "copied" || curlCopied === true ? "true" : undefined}
                data-copy-failed={curlCopied === "failed" ? "true" : undefined}
                style={s.iconButton}
                onClick={copyCurl}
              >
                {renderCopyLabel(curlCopied)}
              </button>
              <button type="button" className="sg-command-action-btn" style={s.iconButton} onClick={() => openModal("env")}>
                {renderUiIcon("env")}
                <span>Open Env</span>
              </button>
            </div>
          </div>
        </dialog>
      )}

      {/* Env modal — native <dialog> in top layer */}
      {modal === "env" && (
        <dialog ref={openDialog} tabIndex={-1} className="sg-modal-box" data-swap={modalSwap ? "true" : undefined} style={s.dialog}
                aria-labelledby="sg-pg-modal-env-title"
                onClose={() => setModal(null)} onCancel={onDialogCancel} onPointerDown={onDialogPointerDown} onClick={onDialogClick}>
          <div className="sg-modal-head" style={s.modalHeader}>
            <div id="sg-pg-modal-env-title" style={s.modalTitle}>Env / placeholder values</div>
            <button type="button" className="sg-modal-close-btn" style={s.modalCloseBtn} onClick={closeModal} aria-label="Close">
              {renderUiIcon("close")}
            </button>
          </div>
          <div className="sg-modal-body">
            {placeholderGroups.curl.length > 0 && (
              <div>
                <div style={{ ...s.sectionHeading, marginTop: 0 }}>cURL placeholders</div>
                <div className="sg-modal-form-grid" style={s.formGrid}>
                  {placeholderGroups.curl.map(({ key, label }, fieldIndex) => (
                    <div key={key} style={s.formField}>
                      <label htmlFor={`sg-pg-env-curl-${key}`} style={s.formLabel}>
                        <span>{label}</span>
                        <span style={s.formKeyBadge}>{key}</span>
                      </label>
                      <input
                        id={`sg-pg-env-curl-${key}`}
                        className="sg-command-input"
                        style={s.formInput}
                        autoFocus={!isCoarsePointer() && fieldIndex === 0}
                        value={envDraft[key] ?? ""}
                        onChange={(e) => setEnvDraft({ ...envDraft, [key]: e.target.value })}
                      />
                    </div>
                  ))}
                </div>
              </div>
            )}
            {placeholderGroups.command.length > 0 && (
              <div>
                <div style={s.sectionHeading}>Command placeholders</div>
                <div className="sg-modal-form-grid" style={s.formGrid}>
                  {placeholderGroups.command.map(({ key, label }, fieldIndex) => (
                    <div key={key} style={s.formField}>
                      <label htmlFor={`sg-pg-env-cmd-${key}`} style={s.formLabel}>
                        <span>{label}</span>
                        <span style={s.formKeyBadge}>{key}</span>
                      </label>
                      <input
                        id={`sg-pg-env-cmd-${key}`}
                        className="sg-command-input"
                        style={s.formInput}
                        autoFocus={!isCoarsePointer() && placeholderGroups.curl.length === 0 && fieldIndex === 0}
                        value={envDraft[key] ?? ""}
                        onChange={(e) => setEnvDraft({ ...envDraft, [key]: e.target.value })}
                      />
                    </div>
                  ))}
                </div>
              </div>
            )}
          </div>
          <div className="sg-modal-foot" style={s.modalFooter}>
            <p style={s.modalFooterNote}>
              Shared with the Deployment panel. Host, port, and token also apply to other cookbook pages.
            </p>
            <div className="sg-modal-actions" style={s.modalActionGrid}>
              <button type="button" className="sg-command-action-btn" style={{ ...s.iconButton, ...s.modalActionBtn }} onClick={closeModal}><span>Cancel</span></button>
              <button type="button" style={s.primaryBtn} onClick={handleSaveEnv}><span>Save</span></button>
            </div>
          </div>
        </dialog>
      )}

      {/* Submit-verified-cell modal — native <dialog> in top layer */}
      {modal === "submit" && (
        <dialog ref={openDialog} tabIndex={-1} className="sg-modal-box" data-swap={modalSwap ? "true" : undefined} style={s.dialog}
                aria-labelledby="sg-pg-modal-submit-title"
                onClose={() => setModal(null)} onCancel={onDialogCancel} onPointerDown={onDialogPointerDown} onClick={onDialogClick}>
            <div className="sg-modal-head" style={s.modalHeader}>
              <div id="sg-pg-modal-submit-title" style={s.modalTitle}>Submit verified cell</div>
              <button type="button" className="sg-modal-close-btn" style={s.modalCloseBtn} onClick={closeModal} aria-label="Close">
                {renderUiIcon("close")}
              </button>
            </div>
            <div className="sg-modal-body">
            <p style={{ fontSize: "var(--sg-text-sm)", opacity: 0.85, marginTop: 0, marginBottom: 12 }}>
              You've put together a combination that isn't in the verified
              catalog yet. After you've run the command end-to-end on the
              target hardware, this submits a pre-filled GitHub issue that a
              maintainer can convert into a PR.
            </p>

            <div style={s.sectionHeading}>Combination</div>
            <code style={{ fontFamily: "var(--sg-mono)", fontSize: "var(--sg-text-xs)" }}>
              {baseTokens.length > 0 ? baseTokens.join(" / ") : [base.hw, base.variant, base.quant, base.strategy, base.nodes].filter(Boolean).join(" / ")}
            </code>
            {/* Overrides summary — the diff vs base in flag form. */}
            {(() => {
              const adds = diffLines.filter((d) => d.kind === "added");
              const rems = diffLines.filter((d) => d.kind === "removed");
              if (adds.length === 0 && rems.length === 0) return null;
              return (
                <>
                  <div style={{ ...s.sectionHeading, marginTop: 10 }}>
                    Overrides vs base ({adds.length} added, {rems.length} removed)
                  </div>
                  <pre className="sg-cmd-pre" style={{
                    margin: 0, padding: "8px 10px",
                    background: "var(--sg-well)",
                    border: "1px solid var(--sg-line)",
                    borderRadius: "var(--sg-radius-inner)",
                    fontFamily: "var(--sg-mono)",
                    fontSize: "var(--sg-text-sm)", lineHeight: "18px",
                    maxHeight: 160, overflowY: "auto",
                    whiteSpace: "pre-wrap",
                  }}>
                    <span className="sg-cmd-diff-inner">
                      {[...rems, ...adds].map((d, i) => (
                        <span
                          key={i}
                          style={d.kind === "added" ? s.diffLineAdded : s.diffLineRemoved}
                        >
                          {d.kind === "added" ? "+ " : "- "}
                          {d.line.replace(/^\s*/, "")}
                        </span>
                      ))}
                    </span>
                  </pre>
                </>
              );
            })()}

            <div style={{ ...s.sectionHeading, marginTop: 14 }}>Attestation (all required)</div>
            <div style={s.formField}>
              <label className="sg-checkbox-row" style={{ fontSize: "var(--sg-text-sm)", lineHeight: 1.45 }}>
                <input type="checkbox" checked={submitAttest.ranCommand}
                  onChange={(e) => setSubmitAttest({ ...submitAttest, ranCommand: e.target.checked })} />
                <span>I ran this exact command on the listed hardware.</span>
              </label>
              <label className="sg-checkbox-row" style={{ fontSize: "var(--sg-text-sm)", lineHeight: 1.45 }}>
                <input type="checkbox" checked={submitAttest.reachedReady}
                  onChange={(e) => setSubmitAttest({ ...submitAttest, reachedReady: e.target.checked })} />
                <span>The server reached READY and answered a cURL request successfully.</span>
              </label>
              <label className="sg-checkbox-row" style={{ fontSize: "var(--sg-text-sm)", lineHeight: 1.45 }}>
                <input type="checkbox" checked={submitAttest.outputCorrect}
                  onChange={(e) => setSubmitAttest({ ...submitAttest, outputCorrect: e.target.checked })} />
                <span>Output looked correct on at least one prompt.</span>
              </label>
            </div>

            <label htmlFor="sg-pg-submit-version" style={{ ...s.sectionHeading, display: "block", marginTop: 14 }}>SGLang version (required)</label>
            <input
              id="sg-pg-submit-version"
              className="sg-command-input"
              style={{ ...s.formInput, width: "100%", boxSizing: "border-box" }}
              placeholder="sglang==0.5.4 (or git SHA abc1234)"
              value={submitDraft.sglangVersion}
              onChange={(e) => setSubmitDraft({ ...submitDraft, sglangVersion: e.target.value })}
            />

            <label htmlFor="sg-pg-submit-bench" style={{ ...s.sectionHeading, display: "block", marginTop: 14 }}>Benchmark result (optional)</label>
            <input
              id="sg-pg-submit-bench"
              className="sg-command-input"
              style={{ ...s.formInput, width: "100%", boxSizing: "border-box" }}
              placeholder="TTFT 95 ms / TPOT 18 ms / 1820 tok/s @ bs=64"
              value={submitDraft.benchResult}
              onChange={(e) => setSubmitDraft({ ...submitDraft, benchResult: e.target.value })}
            />

            <label htmlFor="sg-pg-submit-notes" style={{ ...s.sectionHeading, display: "block", marginTop: 14 }}>Notes / caveats (optional)</label>
            <textarea
              id="sg-pg-submit-notes"
              className="sg-command-input"
              style={{ ...s.formInput, height: "auto", width: "100%", boxSizing: "border-box",
                       minHeight: 110, resize: "vertical", fontFamily: "inherit", lineHeight: 1.45 }}
              placeholder="Cluster config, env-var quirks, NIC mappings, multi-node bootstrap details, …"
              value={submitDraft.notes}
              onChange={(e) => setSubmitDraft({ ...submitDraft, notes: e.target.value })}
            />

            <p style={{ fontSize: "var(--sg-text-xs)", lineHeight: 1.65, color: "var(--sg-muted)", marginTop: 10, marginBottom: 0 }}>
              This button opens a pre-filled GitHub issue using the{" "}
              <code>3-playground-verified-cell.yml</code> template. A
              maintainer with the listed hardware will review and convert it
              into a cookbook PR.
            </p>
            </div>

            <div className="sg-modal-foot" style={s.modalFooter}>
              <p data-done={submitReady ? "true" : undefined} style={{ ...s.modalFooterNote, visibility: submitReady ? "hidden" : "visible" }}>
                Check all attestations and enter an SGLang version to enable submission.
              </p>
              <div className="sg-modal-actions" style={{ display: "inline-flex", gap: 8, marginLeft: "auto" }}>
                <button type="button" className="sg-command-action-btn" style={{ ...s.iconButton, ...s.modalActionBtn }} onClick={closeModal}><span>Cancel</span></button>
                <a
                  href={submitReady ? submitUrl : undefined}
                  aria-disabled={!submitReady ? "true" : undefined}
                  target="_blank" rel="noopener noreferrer"
                  onClick={(e) => { if (!submitReady) e.preventDefault(); else closeModal(); }}
                  style={{
                    ...s.primaryBtn,
                    textDecoration: "none",
                    display: "inline-flex", alignItems: "center", gap: "6px",
                    ...(submitReady ? {} : {
                      background: "var(--sg-well)",
                      borderColor: "var(--sg-ctrl-line)",
                      color: "var(--sg-muted)",
                    }),
                    cursor: submitReady ? "pointer" : "not-allowed",
                  }}
                >
                  <span>Open submission on GitHub</span>
                  {renderUiIcon("external", 14)}
                </a>
              </div>
            </div>
        </dialog>
      )}
    </div>
  );
};
