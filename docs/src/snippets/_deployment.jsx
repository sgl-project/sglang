// ENGINE half of the SGLang cookbook deployment-command generator. Reads a
// per-model `config` prop (no model-specific code here). Full field semantics
// (resolution rules, key layering) live in the cookbook-add-model skill:
// .claude/skills/cookbook-add-model/references/authoring-reference.md.
//
// Config fields the engine reads:
//   modelName          display label
//   supportedHardware  hw ids shown in the catalog (subset of HARDWARE_CATALOG ∪ config.hardware)
//   hardware           optional — per-model GPUs the shared HARDWARE_CATALOG lacks:
//                      {id, label, vram, vendor}[] merged into the catalog at render
//                      (so a model-specific GPU never needs an engine-catalog edit);
//                      vendor picks the selector group: blackwell | hopper | amd |
//                      npu | cpu | tpu (cpu and tpu drop GPU passthrough from docker run).
//                      `multiNodeDockerFlags: string[]` (either source) adds
//                      `docker run` flags the platform's fabric needs
//   groupHardware      optional — set false to show one flat hardware row
//   hardwareGroups     optional — custom hardware rows [{ label, items: hwId[] }]
//                      overriding the default vendor rows from HARDWARE_CATALOG
//   variants/quantizations/strategies/nodesOptions  LEGACY 4-dim option lists,
//                      used when `matchDims` is absent (nodesOptions id is
//                      `single` or `multi-N` → --nnodes N)
//   matchDims          optional — replaces the legacy four. {id, title, options}[]
//                      where each option is {id, label, showWhen?(sel), disabled?,
//                      disableReason?, soft?, softReason?}. `hw` is always the
//                      implicit first dim. Cells are then keyed on (hw × <these
//                      ids>). `disabled` is for combinations that cannot work;
//                      an option that runs but sits outside the verified matrix
//                      should declare `soft` instead — it stays selectable and
//                      announces itself as unverified (tooltip + in-cell note).
//                      Blocked options flash their disableReason under the row
//                      when tapped, so the reason also reaches touch readers.
//                      Set disableReason to false for a silent disabled radio.
//   overlayDims        optional — rows that do NOT participate in cell lookup; the
//                      picked option layers onto the matched cell, so an orthogonal
//                      knob does not multiply the cell count. Same option shape plus
//                      `flags` / `env` / `hints` (each a literal array or a function
//                      of the whole selection), and a row-level `default` / `showWhen`.
//                      `hints` render as `# ...` lines above the command.
//                      Builder-aware dimensions may additionally declare
//                      `scope: "base" | "serve" | "request"`, `description`,
//                      `quality`, `verifiedWhen`, and `learnMore`. Legacy configs
//                      omit these fields and keep the original renderer.
//   commandBuilder     optional — opts this config into the responsive diffusion
//                      builder while reusing this engine's overlay composition and
//                      command rendering. Shape:
//                      {defaultSelection, resource: {limits, verifiedRecipes,
//                      recommendedRecipe?(sel),
//                      autoTopology(sel), validateTopology(sel)},
//                      resolveDeployment(sel)}. Recipes may use verifiedWhen(sel)
//                      to qualify the recommendation badge by checkpoint or mode.
//                      The resolver returns a cell plus
//                      `builder` metadata (topologySummary, errors, warnings,
//                      verification, resolvedSettings). UI-only scope/expand and
//                      local head-address/rank state never enter the URL hash.
//   cells              {match, verified?, verificationStatus?, nnodes?, warn?, redirect?,
//                      env, flags}[] — one per
//                      (hw × match dims); env/flags are flat literals, only
//                      {{PLACEHOLDER}} subst applied. `nnodes` supplies the node
//                      count for configs with no `nodes` dim (default 1). `warn`
//                      renders as a ⚠️ banner under the cell's command; it may
//                      embed [label](#anchor) links. `redirect: true` renders the
//                      banner ALONE — no command, header, or copy buttons — for
//                      cells that only point somewhere else.
//                      `verified` is the boolean badge baseline.
//                      `verificationStatus` can also distinguish "in-progress"
//                      and "offline" (inference tested outside a server). It
//                      may also be a function of the selection, for a cell whose
//                      verification depends on an overlay pick (e.g. one
//                      speculative option still being validated).
//   resolveRecipe      optional — (cell, selection) => resolved cell. Used for
//                      PD role/concurrency recipes; shared with the playground.
//                      For cell.pd, cell.nnodes is the per-worker node count
//                      (a 1P1D deployment has two nodes, one per worker).
//                      cell.pd, pdMode, router, commands, hints, dockerImage,
//                      dockerMounts carry role-specific rendering metadata.
//   modelNames         HF slug lookup, `hw|variant|quant`, `variant|quant`,
//                      `hw|quant`, `quant`, `hw`, then `default`
//   placeholders       {{KEY}} → {target: 'command'|'curl', label, default?, showWhen?(sel)}
//   curl               cURL template (uses {{MODEL_NAME}} + placeholders), or
//                      `(selection, cell) => template` when the request payload
//                      depends on a custom match/overlay dimension
//   benchmarkCommands  optional — powers the "Reproduce" modal (speed +
//                      per-eval accuracy templates)
//   defaultAccuracy    optional — per-variant accuracy merged under cell.accuracy
//   accuracyLabels     [key, label, unit][] — the eval set shown in the
//                      benchmark card + "Reproduce". NO engine default:
//                      required whenever benchmarks carry accuracy data
//   latencyPercentile  optional, TEMPORARY — "Mean" | "P50" (default "P50"); the
//                      percentile the TTFT/TPOT values are, shown as "TTFT (<pct>)".
//                      A benchmarks entry may carry its own latencyPercentile to
//                      override the page value per cell (entry → config → "P50").
//                      Legacy "Mean" data is being re-measured to P50; drop once done
//   specDefaultMaxRunningRequests optional — positive integer overriding the
//                      generic default in the speculative-decoding
//                      --max-running-requests hint banner (default 48–128)
//   multiNodeHints     optional — {[hwId]: string[]} prepended as `# ...` lines
//   dockerImages       optional — `docker run` image, keyed by
//                      `hw|variant|quant` then `variant|quant` then
//                      `hw|quant|strategy` then `hw|quant` then `hw`;
//                      falls back to `lmsysorg/sglang-nightly:dev`
//   dockerHostNetworkWhen optional — `(selection, {flags, env}) => boolean`
//   dockerMounts       optional — additional `-v` mount specs, as an array or
//                      `(selection) => array`
//   dockerRunCommand   optional — command placed after the image and before
//                      generated server flags; string or
//                      `(selection) => string`
//   pythonCommand      optional — command used in Python mode; string or
//                      `(selection) => string`; defaults to `sglang serve`
//   runModes           optional — command output tabs to show (`python` and/or
//                      `docker`), as an array or `(selection) => array`;
//                      defaults to both, in that order
//   showPlaygroundLink optional — false hides the "Open the Playground" footer
//                      for cookbooks that only expose the deployment matrix
//   ratings            optional — false hides the per-recipe 👍/👎 row (it is
//                      also off for commandBuilder pages and redirect cells).
//                      A recipe is keyed by page path + hw, match-dim and applied
//                      overlay-dim ids (ratingKey), so renaming any of them
//                      resets that recipe's ratings
// Recipe broadcast: the panel dispatches a "sglang-deploy-recipe" window event
// ({tags, command}: the selection as ratingKey tags and the shown command with
// placeholders unfilled) and leaves the latest on window.__sglangDeployRecipe.
// The Community notes section (_community.jsx) reads it.
// Component props besides `config` / `benchmarks`:
//   agenticLink        optional — heading id of the page's agentic long-context
//                      section; adds a footer link to it under the Playground link
//   github             optional — "Submit verified cell" issue-template overrides
//   playgroundFeatures optional — consumed by _playground.jsx (see its header)
//
// Mintlify caveats this file routes around:
//   - Module-level statements are stripped — everything lives inside the
//     wrapper function body.
//   - Capitalized JSX tags get rebound by _provideComponents() — lowercase
//     HTML tags only; factor into helper functions, not sub-components.
//   - Import plain-data config from the MDX file, pass through as a prop.

export const Deployment = ({ config, benchmarks, agenticLink }) => {
  if (!config) {
    return <div style={{padding: 12, color: "#b91c1c"}}>Deployment: missing <code>config</code> prop</div>;
  }

  // ==== COMMAND ENGINE ====
  // docs/scripts/export_commands.mjs runs this block in Node; keep it free of JSX and React.

  // ==== 1. Hardware catalog (shared across cookbooks) ====
  // VRAM is per-GPU on-chip memory, not per-module.
  const AMD_RDMA_DOCKER_FLAGS = [
    "--device /dev/infiniband", "--cap-add IPC_LOCK",
    "--ulimit memlock=-1", "--ulimit stack=67108864",
    "--ulimit nofile=1048576:1048576",
  ];
  const HARDWARE_CATALOG = {
    blackwell: [
      { id: "b300",  label: "B300",  vram: "288GB" },
      { id: "gb300", label: "GB300", vram: "288GB" },
      { id: "b200",  label: "B200",  vram: "192GB" },
      { id: "gb200", label: "GB200", vram: "192GB" },
      // GB10 Grace Blackwell — 128 GB coherent unified system memory (not discrete VRAM).
      // Multi-node runs over ConnectX-7 RDMA (pinned memory + IB passthrough).
      { id: "dgx-spark", label: "DGX Spark", vram: "128GB",
        multiNodeDockerFlags: [
          "--ulimit memlock=-1:-1", "--cap-add IPC_LOCK", "--device /dev/infiniband",
        ] },
    ],
    hopper: [
      { id: "h200",  label: "H200",  vram: "141GB" },
      { id: "h100",  label: "H100",  vram: "80GB"  },
      { id: "h20-3e", label: "H20-3e", vram: "141GB" },
      { id: "h800",  label: "H800",  vram: "80GB"  },
    ],
    rubin: [],
    // ROCm multi-node runs the RDMA NICs straight through: /dev/infiniband
    // covers rdma_cm plus the per-NIC uverbsN nodes, IPC_LOCK + an unlimited
    // memlock let the transport pin its registered buffers, and the stack /
    // nofile raises are for the per-QP file descriptors a full 8-NIC mesh opens.
    amd: [
      { id: "mi300x", label: "MI300X", vram: "192GB",
        multiNodeDockerFlags: [...AMD_RDMA_DOCKER_FLAGS] },
      { id: "mi325x", label: "MI325X", vram: "256GB",
        multiNodeDockerFlags: [...AMD_RDMA_DOCKER_FLAGS] },
      { id: "mi350x", label: "MI350X", vram: "288GB",
        multiNodeDockerFlags: [...AMD_RDMA_DOCKER_FLAGS] },
      { id: "mi355x", label: "MI355X", vram: "288GB",
        multiNodeDockerFlags: [...AMD_RDMA_DOCKER_FLAGS] },
    ],
    // Ascend device layout: one /dev/davinciN per core. An A3 Series card is
    // the exception — 2 dies per card, so an 8-card node exposes 16 devices
    // and --tp-size is twice the card count. A 950PR/DT Series card is a
    // single core, so the device count and --tp-size follow the cards. Both
    // counts feed the docker `--device` list (`npuDevices`).
    npu: [
      { id: "a3", label: "A3 Series",        vram: "64GB/die", npuDevices: 16 },
      { id: "a5", label: "950PR/DT Series",  vram: "128GB / 96GB",    npuDevices: 8  },
    ],
  };

  // ==== 2. Styles. Colors, radii, and type sizes come from the --sg-* tokens in custom.css ====
  const s = {
    container: { maxWidth: "900px", margin: "0 auto", display: "flex", flexDirection: "column", gap: "3px" },
    card: {
      padding: "8px 12px",
      border: "1px solid var(--sg-line)",
      borderRadius: "var(--sg-radius-card)",
      display: "flex", flexWrap: "wrap", alignItems: "center", gap: "10px var(--sg-label-gap)",
      background: "var(--sg-surface)",
    },
    cardColumn: {
      padding: "8px 12px",
      border: "1px solid var(--sg-line)",
      borderRadius: "var(--sg-radius-card)",
      display: "flex", flexDirection: "column", gap: "8px",
      background: "var(--sg-surface)",
    },
    title: { fontSize: "var(--sg-text-md)", fontWeight: "600", minWidth: "var(--sg-label-col)", flexShrink: 0, color: "var(--sg-ink)" },
    vendorRow: { display: "flex", flexWrap: "wrap", alignItems: "flex-start", gap: "6px var(--sg-label-gap)" },
    vendorRowSeparated: {
      display: "flex", flexWrap: "wrap", alignItems: "flex-start", gap: "6px var(--sg-label-gap)",
      paddingTop: "8px",
      borderTop: "1px solid var(--sg-hairline)",
    },
    selectorRow: { display: "flex", alignItems: "flex-start", gap: "6px var(--sg-label-gap)", flexWrap: "wrap" },
    selectorRowSeparated: {
      display: "flex", alignItems: "flex-start", gap: "6px var(--sg-label-gap)", flexWrap: "wrap",
      paddingTop: "8px",
      borderTop: "1px solid var(--sg-hairline)",
    },
    selectorRowLabel: {
      display: "flex", alignItems: "center",
      fontSize: "var(--sg-text-md)", fontWeight: 500, lineHeight: "16px",
      width: "var(--sg-label-col)", minHeight: "28px", flexShrink: 0,
      textWrap: "balance",
      color: "var(--sg-muted)",
    },
    fixedChoicePill: {
      display: "inline-flex", flexWrap: "wrap", alignItems: "center", gap: "4px 6px",
      maxWidth: "100%", minHeight: "28px", boxSizing: "border-box",
      padding: "5px 10px", borderRadius: "var(--sg-radius-control)",
      border: "1px solid var(--sg-line)",
      background: "var(--sg-well)",
      color: "var(--sg-ink)",
      fontSize: "var(--sg-text-md)", fontWeight: 500, lineHeight: "16px",
    },
    fixedChoiceDot: {
      width: "6px", height: "6px", borderRadius: "50%",
      background: "var(--sg-dot)",
      alignSelf: "center", flexShrink: 0,
    },
    // Fixed width so every row's chips start at the same x regardless of the
    // group name ("BLACKWELL" is the widest).
    vendorLabel: {
      display: "flex", alignItems: "center",
      fontSize: "var(--sg-text-xs)", fontWeight: "600", lineHeight: "16px",
      color: "var(--sg-muted)",
      width: "var(--sg-label-col)", minHeight: "28px", flexShrink: 0,
      textTransform: "uppercase", letterSpacing: "0.05em",
    },
    hwItemsRow: {
      display: "flex", flexWrap: "wrap", gap: "6px", flex: "1 1 220px", minWidth: 0,
    },
    hwChoiceBase: {
      padding: "5px 10px",
      maxWidth: "100%", minHeight: "28px", boxSizing: "border-box",
      borderWidth: "1px", borderStyle: "solid",
      borderRadius: "var(--sg-radius-control)", cursor: "pointer",
      display: "inline-flex", flexDirection: "row", flexWrap: "wrap",
      alignItems: "center", justifyContent: "flex-start", gap: "2px 6px",
      fontWeight: "500", fontSize: "var(--sg-text-md)", lineHeight: "16px",
      userSelect: "none", textAlign: "left",
    },
    multiChipBase: {
      padding: "5px 10px",
      maxWidth: "100%", minHeight: "28px", boxSizing: "border-box",
      borderWidth: "1px", borderStyle: "solid",
      borderRadius: "var(--sg-radius-control)", cursor: "pointer",
      display: "inline-flex", flexDirection: "row", flexWrap: "wrap",
      alignItems: "center", justifyContent: "flex-start", gap: "2px 5px",
      fontWeight: "500", fontSize: "var(--sg-text-md)", lineHeight: "16px",
      userSelect: "none", textAlign: "left",
    },
    inlineTextInput: {
      width: "100%", maxWidth: "420px", height: "28px",
      padding: "4px 10px", boxSizing: "border-box",
      borderRadius: "var(--sg-radius-control)", fontSize: "var(--sg-text-sm)", lineHeight: "18px",
      fontFamily: "var(--sg-mono)",
      background: "var(--sg-field)",
      color: "var(--sg-ink)",
      border: "1px solid var(--sg-ctrl-line)",
    },
    rowCaption: {
      flexBasis: "100%", margin: "2px 0 0",
      fontSize: "var(--sg-text-sm)", lineHeight: "1.5",
      color: "var(--sg-muted)",
    },
    cardNote: {
      display: "flex", alignItems: "flex-start", gap: "7px",
      paddingTop: "8px",
      borderTop: "1px solid var(--sg-hairline)",
      fontSize: "var(--sg-text-sm)", lineHeight: "1.5",
      color: "var(--sg-muted)",
    },
    commandFormatLabel: {
      fontSize: "var(--sg-text-xs)", fontWeight: 600, letterSpacing: "0.02em",
      color: "var(--sg-muted)",
      padding: "2px 2px",
    },
    stackedChoiceBase: {
      padding: "6px 10px",
      maxWidth: "100%", boxSizing: "border-box",
      borderWidth: "1px", borderStyle: "solid",
      borderRadius: "var(--sg-radius-control)", cursor: "pointer",
      display: "inline-flex", flexDirection: "column",
      alignItems: "flex-start", justifyContent: "flex-start", gap: "2px",
      fontWeight: "500", fontSize: "var(--sg-text-md)", lineHeight: "1.3",
      userSelect: "none", textAlign: "left",
    },
    checked: { background: "#C54E36", color: "white", borderColor: "#C54E36" },
    disabled: { cursor: "not-allowed", opacity: "var(--sg-disabled-opacity)" },
    hwSubtitle: {
      fontSize: "var(--sg-text-xs)", fontWeight: 400, lineHeight: "1.25",
      whiteSpace: "normal", overflowWrap: "anywhere", flexShrink: 1, minWidth: 0,
      color: "var(--sg-muted)",
    },
    commandWrap: {
      position: "relative", flex: "1 1 240px", minWidth: 0, maxWidth: "100%", boxSizing: "border-box",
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
    // Hanging indent: wrapped rows start at the flag column.
    commandLine: { display: "block", paddingInlineStart: "2ch", textIndent: "-2ch" },
    // Amber callout under the command when speculative decoding (MTP, DSpark, ...)
    // is on but --max-running-requests isn't set (SGLang then caps it at 48–128).
    mtpWarn: {
      display: "flex", alignItems: "flex-start", gap: "8px",
      margin: "0 10px 10px", padding: "8px 12px", borderRadius: "var(--sg-radius-inner)",
      fontSize: "var(--sg-text-sm)", lineHeight: "18px",
      background: "var(--sg-warn-bg)",
      color: "var(--sg-warn-ink)",
      border: "1px solid var(--sg-warn-border)",
    },
    mtpError: {
      display: "flex", alignItems: "flex-start", gap: "8px",
      margin: "0 10px 10px", padding: "8px 12px", borderRadius: "var(--sg-radius-inner)",
      fontSize: "var(--sg-text-sm)", lineHeight: "18px",
      background: "var(--sg-err-bg)",
      color: "var(--sg-err-ink)",
      border: "1px solid var(--sg-err-border)",
    },
    mtpWarnIcon: {
      display: "inline-flex", flexShrink: 0, marginTop: "1px", color: "var(--sg-warn-icon)",
    },
    iconButton: {
      minHeight: "26px", padding: "0 10px", boxSizing: "border-box",
      borderWidth: "1px", borderStyle: "solid",
      borderRadius: "var(--sg-radius-control)",
      fontSize: "var(--sg-text-sm)", fontWeight: 500, lineHeight: "16px", cursor: "pointer",
      display: "inline-flex", alignItems: "center", justifyContent: "center", gap: "5px",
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
      fontSize: "var(--sg-text-sm)",
      fontWeight: 600,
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
    headerLeft: { display: "inline-flex", flexWrap: "wrap", alignItems: "center", gap: "8px" },
    modalBackdrop: {
      position: "fixed", inset: 0,
      background: "rgba(0,0,0,0.5)",
      display: "flex", alignItems: "center", justifyContent: "center",
      zIndex: 9999,
    },
    modalBox: {
      background: "var(--sg-surface)",
      color: "var(--sg-ink)",
      borderRadius: "var(--sg-radius-surface)", padding: "20px",
      maxWidth: "720px", width: "92%", maxHeight: "min(85dvh, calc(100% - 24px))", overflowY: "auto",
      border: "1px solid var(--sg-line)",
      boxShadow: "0 10px 25px rgba(0,0,0,0.25)",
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
      minHeight: "28px", padding: "0 14px", boxSizing: "border-box", background: "#C54E36", color: "white",
      border: "1px solid #C54E36", borderRadius: "var(--sg-radius-control)", cursor: "pointer",
      fontSize: "var(--sg-text-sm)", fontWeight: 500, lineHeight: "1",
    },

    benchCard: {
      padding: "8px 12px",
      border: "1px solid var(--sg-line)",
      borderRadius: "var(--sg-radius-card)",
      background: "var(--sg-surface)",
      display: "flex", flexDirection: "column", gap: "8px",
      minWidth: 0, maxWidth: "100%", boxSizing: "border-box",
    },
    benchHeader: {
      display: "flex", flexWrap: "wrap", alignItems: "center", justifyContent: "space-between",
      gap: "6px 12px", minWidth: 0,
    },
    benchTitle: {
      fontSize: "var(--sg-text-md)", fontWeight: 600, lineHeight: "1.2",
      color: "var(--sg-ink)",
    },
    benchVersion: {
      display: "inline-flex", alignItems: "center", flexWrap: "wrap", gap: "5px",
      fontSize: "var(--sg-text-xs)", lineHeight: "1.2",
      color: "var(--sg-muted)",
      minWidth: 0, maxWidth: "100%", overflowWrap: "anywhere",
    },
    benchHeaderRight: {
      display: "flex", flexWrap: "wrap", alignItems: "center", gap: "6px 10px",
      minWidth: 0, maxWidth: "100%",
    },
    benchChipRow: {
      display: "flex", alignItems: "center", gap: "6px", flexWrap: "wrap",
      margin: "2px 0 8px",
    },
    benchChip: {
      display: "inline-flex", alignItems: "center", justifyContent: "center",
      height: "28px", padding: "0 10px", boxSizing: "border-box",
      fontSize: "var(--sg-text-md)", fontWeight: 500, lineHeight: 1, cursor: "pointer",
      borderWidth: "1px", borderStyle: "solid",
      borderRadius: "var(--sg-radius-control)",
    },
    benchChipActive: { background: "#C54E36", color: "white", borderColor: "#C54E36" },
    benchBlock: {
      border: "1px solid var(--sg-line)",
      borderRadius: "var(--sg-radius-inner)",
      padding: "8px 10px",
      background: "var(--sg-well)",
    },
    benchBlockTitle: {
      fontSize: "var(--sg-text-xs)", fontWeight: 600, textTransform: "uppercase",
      letterSpacing: "0.04em",
      color: "var(--sg-muted)",
      marginBottom: "4px",
    },
    benchWorkload: {
      fontSize: "var(--sg-text-xs)", fontStyle: "italic",
      color: "var(--sg-muted)",
      marginBottom: "6px",
      lineHeight: "1.3",
    },
    benchRow: {
      display: "flex", justifyContent: "space-between",
      fontSize: "var(--sg-text-sm)", padding: "2px 0",
    },
    benchKey: { color: "var(--sg-muted)" },
    benchVal: {
      color: "var(--sg-ink)",
      fontWeight: 500,
    },
    benchNotes: {
      fontSize: "var(--sg-text-xs)", fontStyle: "italic",
      color: "var(--sg-muted)",
    },
    benchLegend: {
      fontSize: "var(--sg-text-xs)", fontStyle: "italic",
      color: "var(--sg-muted)",
      marginTop: "6px",
    },
    benchEmpty: {
      fontSize: "var(--sg-text-sm)", fontStyle: "italic",
      color: "var(--sg-muted)",
    },

    // grid (not <table>) — Mintlify wraps <table> with scroll wrappers.
    // gridTemplateColumns set inline (depends on measurements.length).
    // Horizontal-scroll box for a table wider than the card. The class is
    // what opts it out of the site-wide scrollbar suppression at the top of
    // custom.css: without it the box scrolls but paints NO scrollbar, so the
    // off-card columns look like they do not exist.
    // marginTop lives here rather than on benchTable because overflow makes
    // this box a BFC — a margin inside it would stop collapsing with the
    // preceding sibling's margin-bottom and silently add 4px.
    benchTableScroll: {
      overflowX: "auto",
      // Pin the block axis: a lone overflow-x would compute overflow-y to
      // `auto` and clip anything painting outside the box.
      overflowY: "hidden",
      marginTop: "4px",
    },
    benchTable: {
      display: "grid",
      // columnGap 0 so cells' bottom borders form one continuous line.
      columnGap: 0,
      rowGap: "3px",
      alignItems: "baseline",
      // Without this the grid box stays at the scroll container's width while
      // the tracks overflow past it, and the sticky label column — which can
      // only stick inside its containing block — slides away after that
      // width. Growing the box to the tracks makes the whole scroll range its
      // containing block. Inert when the table fits: max-content is then
      // narrower than the card and `width: auto` still wins.
      minWidth: "max-content",
    },
    benchTableHead: {
      textAlign: "right",
      fontWeight: 500, fontSize: "var(--sg-text-xs)",
      color: "var(--sg-muted)",
      whiteSpace: "nowrap",
    },
    benchTableCornerHead: {
      // Pinned with the label column below it; background must match
      // benchBlock's so scrolled-under values do not show through.
      position: "sticky",
      left: 0,
      background: "var(--sg-well)",
      zIndex: 1,
      alignSelf: "stretch",
    },
    // Header underline — one div spanning all columns (continuous line).
    benchTableSeparator: {
      gridColumn: "1 / -1",
      height: "1px",
      background: "var(--sg-line)",
      marginTop: "-3px", // negate the rowGap so it hugs the header row
    },
    benchTableLabel: {
      textAlign: "left", fontSize: "var(--sg-text-sm)",
      color: "var(--sg-muted)",
      whiteSpace: "nowrap",
      // The table scrolls horizontally, so this column has to stay put:
      // scrolled to the right end the rows are otherwise four unlabeled
      // numbers in four different units. Inert when nothing overflows.
      position: "sticky",
      left: 0,
      background: "var(--sg-well)",
      zIndex: 1,
    },
    benchTableValue: {
      textAlign: "right", fontSize: "var(--sg-text-sm)", fontVariantNumeric: "tabular-nums",
      color: "var(--sg-ink)",
      fontWeight: 500,
      whiteSpace: "nowrap",
    },
    benchTableValueMissing: {
      color: "var(--sg-muted)",
    },
  };

  // ==== 3. Pure helpers (no React state) ====
  // Verification badge state. A cell's boolean `verified` is the baseline;
  // `cell.verificationStatus` overrides it, which is how a recipe whose
  // verification round is open reports that instead of collapsing into the flat
  // Verified / Not Verified pair.
  const VERIFY_LABEL = {
    verified: "Verified",
    "in-progress": "Verifying",
    offline: "Offline tested",
    unverified: "Not Verified",
    error: "Invalid",
  };
  // Booleans keep their historical meaning; an unrecognized status id falls
  // back to "unverified" rather than to truthiness (a typo must never read as
  // a green Verified badge).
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

  // Two kinds of selector row:
  //   match dims    participate in cell lookup (cell.match[dim] === sel[dim])
  //   overlay dims  never touch cell lookup; the picked option contributes flags
  //                 on top of the matched cell (so an orthogonal knob like
  //                 speculative decoding does not multiply the cell count)
  // A config that declares neither keeps the legacy fixed 5-dim shape, so model
  // pages written before this existed render unchanged.
  const LEGACY_MATCH_DIMS = [
    { id: "variant",  title: "Model Variant", optionsKey: "variants" },
    { id: "quant",    title: "Quantization",  optionsKey: "quantizations" },
    { id: "strategy", title: "Strategy",      optionsKey: "strategies" },
    { id: "nodes",    title: "Nodes",         optionsKey: "nodesOptions" },
  ];
  // `hw` is always the first match dim; it has its own vendor-grouped renderer.
  const matchDimSpecs = (config.matchDims || LEGACY_MATCH_DIMS).map((d) => ({
    ...d,
    options: d.options || config[d.optionsKey] || [],
  }));
  const overlayDimSpecs = config.overlayDims || [];
  const commandBuilder = config.commandBuilder || null;
  const supportsKvGather = Boolean(
    commandBuilder
    && ("kv_gather_degree" in (commandBuilder.defaultSelection || {})
      || commandBuilder.resource?.supportsKvGather),
  );
  const builderTopologyKeys = supportsKvGather
    ? ["tp_size", "ulysses_degree", "ring_degree", "kv_gather_degree"]
    : ["tp_size", "ulysses_degree", "ring_degree"];
  const isDynamic = typeof config.resolveCommand === "function";
  // DIMENSIONS is ordered by priority — higher-index dims adapt to lower-index
  // picks, never the reverse. Drives the grey-out/snap logic below.
  const DIMENSIONS = ["hw", ...matchDimSpecs.map((d) => d.id)];

  // An option is visible when it declares no `showWhen`, or its predicate accepts
  // the current selection. Hidden options are excluded from snapping and from the
  // grey-out scan, so a stale pick can never survive a dependent-row switch.
  // ==== MIRROR in _playground.jsx — keep the two copies identical ====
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
  const resolveDimOptions = (spec, sel) => {
    if (!spec) return [];
    const raw = typeof spec.options === "function" ? spec.options(sel) : (spec.options || []);
    return raw.filter((o) => optionVisible(o, sel));
  };
  const dynamicDimVisible = (spec, sel) => {
    if (typeof spec.showWhen === "function" && !spec.showWhen(sel)) return false;
    if (spec.kind === "text") return true;
    return resolveDimOptions(spec, sel).length > 0;
  };
  const initialDynamicSelection = () => {
    const sel = { ...(config.defaultSelection || {}) };
    if (sel.hw === undefined && (config.supportedHardware || []).length) {
      sel.hw = config.supportedHardware[0];
    }
    for (const spec of matchDimSpecs) {
      if (sel[spec.id] !== undefined) continue;
      if (spec.kind === "text") {
        sel[spec.id] = spec.default ?? "";
      } else if (spec.kind === "multi") {
        const opts = resolveDimOptions(spec, sel);
        sel[spec.id] = opts.filter((o) => o.default || o.required).map((o) => o.id);
      } else {
        const opts = resolveDimOptions(spec, sel);
        const def = opts.find((o) => o.default && !optionDisabled(o, sel))
          || opts.find((o) => !optionDisabled(o, sel))
          || opts[0];
        sel[spec.id] = spec.default ?? (def && def.id) ?? "";
      }
    }
    return typeof config.normalizeSelection === "function"
      ? config.normalizeSelection(sel, null, null, sel)
      : sel;
  };
  const normalizeDynamicSelection = (prev, dimId = null, nextValue = null) => {
    let next = dimId ? { ...prev, [dimId]: nextValue } : { ...prev };
    if ((config.supportedHardware || []).length && !config.supportedHardware.includes(next.hw)) {
      next.hw = config.defaultSelection?.hw || config.supportedHardware[0];
    }
    if (typeof config.normalizeSelection === "function") {
      next = config.normalizeSelection(next, dimId, nextValue, prev);
    }
    const hwMeta = config.hardware || [];
    if (hwMeta.length) {
      const hwDisabled = (id) => {
        const entry = hwMeta.find((h) => h.id === id);
        return entry ? optionDisabled(entry, next) : false;
      };
      if (hwDisabled(next.hw)) {
        const enabledHw = (config.supportedHardware || []).find((id) => !hwDisabled(id));
        if (enabledHw) next = { ...next, hw: enabledHw };
      }
    }
    for (const spec of matchDimSpecs) {
      if (spec.kind === "text") {
        if (typeof next[spec.id] !== "string") next[spec.id] = String(spec.default ?? "");
        continue;
      }
      const opts = resolveDimOptions(spec, next);
      if (!opts.length) continue;
      if (spec.kind === "multi") {
        const cur = Array.isArray(next[spec.id]) ? next[spec.id] : [];
        const allowed = new Set(opts.map((o) => o.id));
        const kept = cur.filter((id) => {
          if (!allowed.has(id)) return false;
          const opt = opts.find((o) => o.id === id);
          return opt && (opt.required || !optionDisabled(opt, next));
        });
        for (const opt of opts) {
          if (opt.required && !kept.includes(opt.id)) kept.unshift(opt.id);
        }
        next = { ...next, [spec.id]: kept };
      } else {
        const currentOpt = opts.find((o) => o.id === next[spec.id]);
        if (!currentOpt || optionDisabled(currentOpt, next)) {
          const fallback = opts.find((o) => o.default && !optionDisabled(o, next))
            || opts.find((o) => !optionDisabled(o, next));
          if (fallback) next = { ...next, [spec.id]: fallback.id };
        }
      }
    }
    return next;
  };
  const isCommentOnlyCommand = (text) => {
    const trimmed = String(text || "").trim();
    if (!trimmed) return false;
    return trimmed.split("\n").every((line) => !line.trim() || line.trim().startsWith("#"));
  };
  const extractCommandFlags = (text) => {
    const flags = [];
    for (const raw of String(text || "").split("\n")) {
      const line = raw.trim().replace(/\s*\\$/, "").trim();
      if (!line || line.startsWith("#")) continue;
      const matches = line.matchAll(/(--[a-z0-9-]+)(?:(?:=|\s+)([^\s\\]+))?/gi);
      for (const m of matches) {
        flags.push(m[2] && !m[2].startsWith("--") ? `${m[1]} ${m[2]}` : m[1]);
      }
    }
    return flags;
  };
  // Recipe-rating key for a selection: every dim that shapes the command, i.e.
  // the match dims plus the overlay dims whose pick applies (an overlay such
  // as speculative decoding changes the command, so its on and off states are
  // rated apart). Same test as overlayPick: a visible row holding a disabled
  // pick (every option disabled on this hardware) adds nothing to the command,
  // so it stays out of the key. These ids are the ratings' storage keys:
  // renaming hw, a dim, or an option id (or moving the page) starts its
  // recipes from zero. docs/scripts/export_rating_ids.mjs lists every
  // reachable key.
  const ratingKey = (sel) => {
    if (isDynamic) {
      const parts = [];
      if (config.pickerId) parts.push(`picker=${config.pickerId}`);
      if ((config.supportedHardware || []).length) parts.push(`hw=${sel.hw}`);
      for (const spec of matchDimSpecs) {
        if (spec.kind === "text" || !dynamicDimVisible(spec, sel)) continue;
        const rawVal = typeof spec.getValue === "function" ? spec.getValue(sel) : sel[spec.id];
        const val = Array.isArray(rawVal) ? [...rawVal].sort().join(",") : String(rawVal ?? "");
        parts.push(`${spec.id}=${val}`);
      }
      return parts.join("&");
    }
    const applied = overlayDimSpecs.filter((spec) => {
      if (!rowVisible(spec, sel)) return false;
      const opt = (spec.options || []).find((o) => o.id === sel[spec.id]);
      return !!opt && !optionDisabled(opt, sel);
    });
    const prefix = config.pickerId ? [`picker=${config.pickerId}`] : [];
    return [...prefix, ...DIMENSIONS.map((d) => `${d}=${sel[d]}`), ...applied.map((d) => `${d.id}=${sel[d.id]}`)]
      .join("&");
  };
  // `soft` marks an option that is plausible but outside the verified matrix:
  // it stays selectable (the status badge reports verification separately),
  // where `disabled` is reserved for combinations that cannot work at all.
  const optionSoft = (opt, sel) =>
    typeof opt.soft === "function" ? opt.soft(sel) : !!opt.soft;
  const findCell = (cells, sel) => {
    if (isDynamic) return { dynamic: true, flags: [], env: [] };
    const cell = cells.find((c) => DIMENSIONS.every((d) => c.match[d] === sel[d]));
    return cell && typeof config.resolveRecipe === "function"
      ? config.resolveRecipe(cell, sel) : cell;
  };

  // Entries may also key on overlay dims (e.g. kvDsaPair): an entry applies
  // only when every declared key equals the selection, and the most specific
  // match wins, so plain hw×strategy entries stay the fallback.
  const findBenchmark = (list, sel) => {
    const hits = (list || []).filter((b) =>
      Object.entries(b.match || {}).every(([k, v]) => sel[k] === v));
    return hits.sort((a, b) => Object.keys(b.match).length - Object.keys(a.match).length)[0] || null;
  };

  // Accepts a single measurement object or an array; always returns an array.
  const normalizeSpeed = (speed) => {
    if (!speed) return [];
    return Array.isArray(speed) ? speed : [speed];
  };

  // Variant default accuracy merged UNDER per-cell measured accuracy — but ONLY when
  // a benchmark entry exists for the cell. A cell with no entry was never measured, so
  // it shows the empty/"pending" state instead of borrowing the variant's accuracy.
  const effectiveAccuracy = (entry, sel) =>
    entry
      ? {
          ...((config.defaultAccuracy && config.defaultAccuracy[sel.variant]) || {}),
          ...(entry.accuracy || {}),
        }
      : {};

  // Empty = every speed measurement null-only AND accuracy null-only. `workload`
  // is metadata, not a measurement — skip it so a workload-only stub stays empty.
  const benchmarkIsEmpty = (entry, accuracy) => {
    for (const m of normalizeSpeed(entry && entry.speed)) {
      if (m && typeof m === "object") {
        for (const [key, v] of Object.entries(m)) {
          if (key === "workload") continue;
          if (v !== null && v !== undefined) return false;
        }
      }
    }
    if (accuracy && typeof accuracy === "object") {
      for (const v of Object.values(accuracy)) {
        if (v !== null && v !== undefined) return false;
      }
    }
    return true;
  };

  // Grey-out predicate: (dim, value) is enabled iff some cell matches every
  // HIGHER-priority dim in `sel` AND has dim === value. Lower dims may differ
  // (snapToValidCell adapts them on click).
  const isOptionAvailable = (cells, sel, dim, value) => {
    const idx = DIMENSIONS.indexOf(dim);
    const higher = DIMENSIONS.slice(0, idx);
    return cells.some(
      (c) => c.match[dim] === value && higher.every((d) => c.match[d] === sel[d]),
    );
  };

  // Snap to a real cell on click: higher dims stay locked, `dim` := value,
  // lower dims adopt the best-fit cell (the one preserving the most lower picks).
  const snapToValidCell = (cells, sel, dim, value) => {
    const idx = DIMENSIONS.indexOf(dim);
    const higher = DIMENSIONS.slice(0, idx);
    const lower = DIMENSIONS.slice(idx + 1);
    let best = null, bestLowerMatches = -1;
    for (const c of cells) {
      if (c.match[dim] !== value) continue;
      if (!higher.every((d) => c.match[d] === sel[d])) continue;
      let s = 0;
      for (const d of lower) if (c.match[d] === sel[d]) s++;
      if (s > bestLowerMatches) { bestLowerMatches = s; best = c; }
    }
    if (!best) return sel; // defensive — shouldn't be reachable
    const next = { ...sel, [dim]: value };
    for (const d of lower) next[d] = best.match[d];
    return next;
  };

  // Snap a parsed (possibly stale) URL-hash selection to a real cell, walking
  // dims in priority order and falling back per-dim to the first consistent cell.
  const validateSelection = (cells, parsed) => {
    const valid = {};
    for (const dim of DIMENSIONS) {
      const want = parsed[dim];
      const works = cells.some(
        (c) =>
          c.match[dim] === want &&
          DIMENSIONS.slice(0, DIMENSIONS.indexOf(dim)).every((d) => c.match[d] === valid[d]),
      );
      if (works) {
        valid[dim] = want;
      } else {
        const fallback = cells.find((c) =>
          DIMENSIONS.slice(0, DIMENSIONS.indexOf(dim)).every((d) => c.match[d] === valid[d]),
        );
        valid[dim] = fallback ? fallback.match[dim] : want;
      }
    }
    // Overlay dims ride along: they never key cells, so snapping must not drop
    // them (it did — a strict-mode hash round-trip lost the spec default).
    // Keep the parsed value when it names a real option, else the row default.
    // A hash can also name an option that showWhen hides (or a rule disables)
    // for the composed selection; snap those like an interactive reseat would.
    for (const spec of overlayDimSpecs) {
      const want = parsed[spec.id];
      const opts = spec.options || [];
      const picked = opts.some((o) => o.id === want)
        ? want
        : spec.default ?? (opts[0] && opts[0].id) ?? "";
      const withPick = { ...valid, [spec.id]: picked };
      const usable = visibleOptions(spec, withPick).filter((o) => !optionDisabled(o, withPick));
      valid[spec.id] = usable.some((o) => o.id === picked)
        ? picked
        : (usable[0] && usable[0].id) ?? picked;
    }
    return valid;
  };

  // Lookup walks most-specific to least so a config that drops the variant/quant
  // dims can key its HF slug on `hw` alone, or on the single "default" entry.
  // The `hw|quant` and bare `quant` rungs cover a `matchDims` config that declares
  // no variant dim at all — there `sel.variant` is undefined, so the two leading
  // keys can never hit.
  const resolveModelName = (sel) => {
    if (!config.modelNames) return "";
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

  // Node count comes from the `nodes` dim when the config has one; without that
  // dim it is a property of the cell itself (`nnodes`), since the deployment
  // shape is then fixed by the hardware rather than picked by the reader.
  const parseNnodes = (id) => {
    if (Number.isInteger(id)) return id;
    if (/^\d+$/.test(id || "")) return parseInt(id, 10);
    if (id === "single") return 1;
    const m = /^multi-(\d+)$/.exec(id || "");
    return m ? parseInt(m[1], 10) : 1;
  };
  const cellNnodes = (cell, sel) =>
    cell.pd ? (cell.nnodes || 1)
      : sel.nodes !== undefined ? parseNnodes(sel.nodes) : (cell.nnodes || 1);

  // Role-specific serving ports for PD deployments — keep in sync with PD_PORTS
  // in _playground.jsx, which the generated router command targets. Each role
  // derives 5 ZMQ/dist ports from its --port, so the serve ports are spaced 100
  // apart to keep those ranges from overlapping on a same-host deployment.
  const PD_SERVE_PORTS = { prefill: 30000, decode: 30100 };

  // `flags` / `env` / `hints` may each be a function of the whole selection, so an
  // "Auto" option can resolve against another row (draft tokens per strategy).
  const overlayEnv = (sel) => overlayPart(sel, "env");
  const overlayHints = (sel) => overlayPart(sel, "hints");

  // python mode → bare `sglang serve`; docker mode → wrapped in `docker run`.
  const renderCommand = (cell, sel, envValues, mode = "python") => {
    if (isDynamic) return String(config.resolveCommand(sel) ?? "");
    if (!cell) return "# No command available for the current selection.";
    const modelName = resolveModelName(sel);
    if (cell.pd && cell.commands) return interpolate(cell.commands[mode] || cell.commands.python, envValues, modelName);
    const nnodes = cellNnodes(cell, sel);
    // Xeon's "nodes" selector sizes --tp-size, not a real multi-machine launch.
    const multinode = nnodes > 1 && sel.hw !== "xeon";
    const cellEnv = [...(cell.env || []), ...overlayEnv(sel)];
    const flags = overlayCompose(cell.flags, sel);
    if (multinode) {
      // Insert the multi-node trio after the last parallelism flag,
      // falling back to right after --model-path.
      const PARALLELISM_ANCHORS = new Set([
        "--attn-dp-size", "--attention-data-parallel-size",
        "--dp-size", "--dp", "--tp-size", "--tp",
        "--sp-degree", "--ulysses-degree", "--ring-degree", "--kv-gather-degree",
      ]);
      let i = flags.reduce(
        (last, flag, index) => PARALLELISM_ANCHORS.has(flag.split(/[\s=]/)[0]) ? index : last,
        -1,
      );
      if (i === -1) i = flags.findIndex((f) => f.startsWith("--model-path"));
      flags.splice(i + 1, 0,
        `--nnodes ${nnodes}`,
        `--node-rank {{NODE_RANK}}`,
        `--dist-init-addr {{NODE0_IP}}:20000`);
    }

    // A resolved recipe owns its role; hidden picks from that overlay must
    // not alter a legacy cell after switching hardware or model.
    const pdServePort = PD_SERVE_PORTS[cell.pd ? cell.pdMode
      : config.resolveRecipe ? null : sel.pdMode];
    if (pdServePort !== undefined) {
      for (let j = 0; j < flags.length; j++) {
        if (flags[j].split(/[\s=]/)[0] === "--port") {
          flags[j] = `--port ${pdServePort}`;
        }
      }
    }

    const resolveFlag = (flag) => interpolate(flag, envValues || {}, modelName).trim();
    const isDefaultPort = (flag) => /^--port(?:=|\s+)30000$/.test(resolveFlag(flag));
    const isDefaultHost = (flag) => /^--host(?:=|\s+)127\.0\.0\.1$/.test(resolveFlag(flag));
    const isHostFlag = (flag) => flag.split(/[\s=]/)[0] === "--host";
    const formatCommandBuilderFlags = (dockerBridge) => {
      if (!commandBuilder) return flags;
      const out = [];
      let hasHost = false;
      for (const f of flags) {
        if (isDefaultPort(f)) continue;
        if (isHostFlag(f)) {
          if (isDefaultHost(f)) {
            if (dockerBridge) {
              out.push("--host 0.0.0.0");
              hasHost = true;
            }
            continue;
          }
          hasHost = true;
        }
        out.push(f);
      }
      // Bridge-networked Docker (-p port:port) cannot reach a server bound to
      // container loopback 127.0.0.1; bind 0.0.0.0 unless a non-loopback host is set.
      if (dockerBridge && !hasHost) out.push("--host 0.0.0.0");
      return out;
    };

    let cmd;
    if (mode === "docker") {
      // Image keyed by `hw|variant|quant` (most specific), then `variant|quant`,
      // then `hw|quant|strategy`, `hw|quant`, `hw`; `:dev` if unmapped. The
      // variant keys cover a checkpoint that needs its own build (e.g. a
      // new-variant preview image); the strategy key covers a tier that needs
      // one (e.g. a spec-decoding preview image).
      const di = config.dockerImages || {};
      const image = (cell.pd && cell.dockerImage) || di[`${sel.hw}|${sel.variant}|${sel.quant}`]
        || di[`${sel.variant}|${sel.quant}`]
        || di[`${sel.hw}|${sel.quant}|${sel.strategy}`]
        || di[`${sel.hw}|${sel.quant}`] || di[sel.hw] || "lmsysorg/sglang-nightly:dev";
      const dockerRunCommand = typeof config.dockerRunCommand === "function"
        ? config.dockerRunCommand(sel)
        : (config.dockerRunCommand || "sglang serve");
      const portFlag = flags.find((x) => x.split(/[\s=]/)[0] === "--port");
      const servePort = portFlag ? portFlag.slice("--port".length).trim() : "{{PORT}}";
      const hostNetwork = multinode || cell.pd || (typeof config.dockerHostNetworkWhen === "function"
        && config.dockerHostNetworkWhen(sel, { flags, env: cellEnv }));
      const vendorOf = (hwId) => {
        for (const [vendor, list] of Object.entries(HARDWARE_CATALOG)) {
          if (list.some((h) => h.id === hwId)) return vendor;
        }
        const extra = (config.hardware || []).find((h) => h.id === hwId);
        return (extra && extra.vendor) || "nvidia";
      };
      // `config.hardware` overrides by id, as in buildHardwareGroups.
      const catalogEntryOf = (hwId) => {
        const extra = (config.hardware || []).find((h) => h.id === hwId);
        if (extra) return extra;
        for (const list of Object.values(HARDWARE_CATALOG)) {
          const hit = list.find((h) => h.id === hwId);
          if (hit) return hit;
        }
        return null;
      };
      const fabricFlagsOf = (hwId) =>
        (catalogEntryOf(hwId) || {}).multiNodeDockerFlags || [];
      // NPU cards are reached with --device, one per /dev/davinciN core;
      // `npuDevices` carries the per-product-line count (16 on an A3 Series
      // node, 8 on a 950PR/DT Series node), four devices per line as the host
      // docs show.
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
      const gpuAccessLines = vendorOf(sel.hw) === "amd"
        ? [
            "docker run",
            "  --device=/dev/kfd --device=/dev/dri",
            "  --group-add video",
            "  --cap-add=SYS_PTRACE --security-opt seccomp=unconfined",
            "  --shm-size 32g",
          ]
        : vendorOf(sel.hw) === "npu"
        ? [
            // NPU: --privileged grants the davinci devices; the host CANN
            // driver/firmware/state must be mounted in.
            "docker run --privileged --shm-size=16g",
            ...davinciLines((catalogEntryOf(sel.hw) || {}).npuDevices || 16),
            "  --device=/dev/davinci_manager",
            "  --device=/dev/hisi_hdc",
            "  -v /usr/local/sbin:/usr/local/sbin",
            "  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver",
            "  -v /usr/local/Ascend/firmware:/usr/local/Ascend/firmware",
            "  -v /etc/ascend_install.info:/etc/ascend_install.info",
            "  -v /var/queue_schedule:/var/queue_schedule",
            "  -v ~/.cache/:/root/.cache/",
          ]
        : vendorOf(sel.hw) === "cpu"
        ? [
            // CPU-only platform: no GPU device passthrough. --privileged and a
            // large /dev/shm are what the CPU TP ranks need for their shared
            // memory transport.
            "docker run --privileged",
            "  --shm-size 32g",
          ]
        : vendorOf(sel.hw) === "tpu"
        ? [
            "docker run --privileged",
            "  --shm-size 64g",
          ]
        : vendorOf(sel.hw) === "intel"
        ? [
            // Intel XPU: The GPU is reached through the render-node device plus
            // the host's video group GID, per docs/docs/hardware-platforms/xpu.mdx.
            "docker run --privileged",
            "  --user root",
            "  --group-add $(getent group video | cut -d: -f3)",
            "  --device /dev/dri",
            "  -v /dev/dri/by-path:/dev/dri/by-path",
            "  -v /dev/shm:/dev/shm",
            "  --shm-size 32g",
          ]
        : [
            "docker run --gpus all",
            "  --shm-size 32g",
          ];
      const dockerLines = [
        ...gpuAccessLines,
        // Multi-node needs host networking so the cross-node rendezvous port
        // (--dist-init-addr) and NCCL/GLOO traffic are reachable; single-node
        // just maps the serve port.
        hostNetwork ? "  --network host" : `  -p ${servePort}:${servePort}`,
        // A single-node PD role on the host network moves KV over RDMA too.
        ...((multinode || cell.pd || (hostNetwork && PD_SERVE_PORTS[sel.pdMode] !== undefined))
          ? fabricFlagsOf(sel.hw).map((f) => "  " + f) : []),
        // The NPU device block already mounts ~/.cache/.
        ...(vendorOf(sel.hw) === "npu"
          ? [] : ["  -v ~/.cache/huggingface:/root/.cache/huggingface"]),
        ...[
          ...(typeof config.dockerMounts === "function" ? config.dockerMounts(sel) : config.dockerMounts || []),
          ...(cell.pd ? cell.dockerMounts || [] : []),
        ].map((mount) => `  -v ${mount}`),
        // HF token only for gated checkpoints — configs that declare an HF_TOKEN placeholder.
        ...(config.placeholders && config.placeholders.HF_TOKEN
          ? [`  --env "HF_TOKEN={{HF_TOKEN}}"`] : []),
        ...cellEnv.map((e) => `  --env ${e}`),
        "  --ipc=host",
        `  ${image}`,
        `  ${dockerRunCommand}`,
        ...formatCommandBuilderFlags(!hostNetwork).map((f) => "    " + f),
      ];
      cmd = dockerLines.join(" \\\n");
    } else {
      const flagBlock = formatCommandBuilderFlags(false).map((f) => "  " + f).join(" \\\n");
      const envBlock = cellEnv.length ? cellEnv.join(" \\\n") + " \\\n" : "";
      const pythonSetupCommand = typeof config.pythonSetupCommand === "function"
        ? config.pythonSetupCommand(sel)
        : (config.pythonSetupCommand || "");
      const pythonCommand = typeof config.pythonCommand === "function"
        ? config.pythonCommand(sel)
        : (config.pythonCommand || "sglang serve");
      const setupBlock = pythonSetupCommand ? `${pythonSetupCommand} &&\n` : "";
      cmd = `${setupBlock}${envBlock}${pythonCommand} \\\n${flagBlock}`;
    }

    const hintLines = [
      ...(cell.pd ? cell.hints || [] : []),
      ...overlayHints(sel),
      ...(multinode && config.multiNodeHints && config.multiNodeHints[sel.hw]
        ? config.multiNodeHints[sel.hw]
        : []),
    ];
    if (hintLines.length) {
      const hint = hintLines
        .map((line) => (line.length ? "# " + line : "#")).join("\n");
      cmd = `${hint}\n${cmd}`;
    }
    cmd = interpolate(cmd, envValues, modelName);
    if (multinode) {
      const rankRange = nnodes === 2 ? "1 on the worker node" : `1..${nnodes - 1} on the worker nodes`;
      const header = commandBuilder
        ? `# Multi-node (${nnodes} nodes). Run on every node, setting --node-rank to 0 on the head node and ${rankRange}.`
        : `# Multi-node (${nnodes} nodes). Run the same command on every node with:\n` +
          `#   <node-rank> = 0 on the head node, 1..${nnodes - 1} on the others\n` +
          `#   <node0-ip>  = IP of the head node (reachable from all others)`;
      cmd = `${header}\n${cmd}`;
    }
    return cmd;
  };

  const applyBuilderTopologyEdit = (prev, key, value) => {
    const parsed = Math.max(1, Number.parseInt(value, 10) || 1);
    const baseTopology =
      prev.topology_mode === "manual"
        ? prev
        : (commandBuilder.resolveDeployment(prev).builder.topology || {});
    const next = {
      ...prev,
      ...Object.fromEntries(
        builderTopologyKeys.map((k) => [k, Number(baseTopology[k]) || 1]),
      ),
      topology_mode: "manual",
      [key]: parsed,
    };
    // Ring and K/V-gather share the outer sequence-sharding slot and cannot
    // both exceed 1 (ServerArgs rejects ring_degree > 1 with kv_gather_degree > 1).
    if (supportsKvGather && parsed > 1) {
      if (key === "kv_gather_degree") next.ring_degree = 1;
      else if (key === "ring_degree") next.kv_gather_degree = 1;
    }
    return next;
  };

  const commandHeaderModeDisplay = (
    modes,
    activeMode,
    isBuilder = Boolean(commandBuilder),
    dynamicMode = isDynamic,
  ) => {
    if (modes.length > 1) {
      return {
        kind: "tabs",
        tabs: modes.map((mode) => ({
          mode,
          label: mode === "docker" ? "Docker" : (isBuilder ? "Shell" : "Python"),
        })),
      };
    }
    if (isBuilder) {
      return activeMode === "docker"
        ? { kind: "label", label: "Docker" }
        : { kind: "none", label: null };
    }
    return {
      kind: "label",
      label: dynamicMode ? "Shell" : (activeMode === "docker" ? "Docker" : "Python"),
    };
  };
  // ==== end COMMAND ENGINE ====

  // Accuracy labels: [field-key, display-label, unit]. Declared per model via
  // `config.accuracyLabels` — the engine ships NO default eval set. A config
  // without it renders no accuracy rows (and no Accuracy section in the
  // "Reproduce" modal). Keys must match the `accuracy` fields in the
  // benchmarks file + `benchmarkCommands.accuracy`.
  const ACCURACY_LABELS = config.accuracyLabels || [];

  const renderBenchmarkCard = (entry) => {
    // [key, label, unit, compute?]. Optional compute(measurement) supplies
    // derived metrics (preferred over measurement[key] when present).
    const pct = (entry && entry.latencyPercentile) || config.latencyPercentile || "P50";
    const SPEED_LABELS = [
      ["ttft_ms",                `TTFT (${pct})`,      "ms"],
      ["tpot_ms",                `TPOT (${pct})`,      "ms"],
      // throughput per gpu = total(input+output)/elapsed/GPU;
      // stored directly in the benchmarks file (= output tok/s/GPU × (isl+osl)/osl).
      ["tokens_per_sec_per_gpu", "Throughput per GPU", "tok/s"],
      ["interactivity",          "Interactivity",   "tokens/s/user",
        (m) => (m.tpot_ms != null && m.tpot_ms !== 0)
          ? Math.round((1000 / m.tpot_ms) * 10) / 10
          : null],
    ];
    const WORKLOAD_KEYS = ["dataset", "isl", "osl", "max_concurrency"];

    const fmt = (val, unit) => {
      if (val === null || val === undefined) return null;
      return `${val}${unit ? " " + unit : ""}`;
    };

    // Format a subset of workload keys into a comma-separated phrase.
    const formatWorkloadParts = (workload, keys) => {
      if (!workload) return "";
      const parts = [];
      if (keys.has("dataset") && workload.dataset) parts.push(workload.dataset);
      // in/out rendered as one token even if only one of isl/osl is present.
      if (keys.has("isl") || keys.has("osl")) {
        if (workload.isl != null || workload.osl != null) {
          parts.push(`in/out=${workload.isl != null ? workload.isl : "?"}/${workload.osl != null ? workload.osl : "?"}`);
        }
      }
      if (keys.has("max_concurrency") && workload.max_concurrency != null) {
        parts.push(`max-concurrency=${workload.max_concurrency}`);
      }
      return parts.join(", ");
    };

    // Split workload fields into shared (uniform → context line) vs differing
    // (→ per-column header). max_concurrency is always per-column.
    const ALWAYS_PER_COLUMN = new Set(["max_concurrency"]);
    // isl and osl print as one `in/out=I/O` token, so they have to be
    // classified together. Classified apart — isl varying, osl uniform — the
    // shared context line rendered the FIRST measurement's isl as if it held
    // for every column: the GLM-5.3-Flash FP8 + TRT-LLM cell says
    // "in/out=1000/1000" above a table that is half 8000/1000.
    const ATOMIC_WORKLOAD_GROUPS = [["isl", "osl"]];
    const partitionWorkload = (measurements) => {
      const shared = new Set();
      const differing = new Set();
      for (const k of WORKLOAD_KEYS) {
        const seen = new Set();
        let anyPresent = false;
        for (const m of measurements) {
          const v = m && m.workload ? m.workload[k] : undefined;
          if (v != null) anyPresent = true;
          seen.add(v);
        }
        if (!anyPresent) continue;
        if (ALWAYS_PER_COLUMN.has(k) || seen.size > 1) differing.add(k);
        else shared.add(k);
      }
      for (const group of ATOMIC_WORKLOAD_GROUPS) {
        if (!group.some((k) => differing.has(k))) continue;
        for (const k of group) if (shared.delete(k)) differing.add(k);
      }
      return { shared, differing };
    };

    const renderBenchTable = ({ title, sharedText, colHeaders, rows, colCount, legend }) => {
      if (rows.length === 0) return null;
      const showColHeaders = colHeaders.length > 0
        && colHeaders.some((h) => h !== "");
      return (
        <div style={s.benchBlock}>
          <div style={s.benchBlockTitle}>{title}</div>
          {sharedText && (
            <div style={s.benchWorkload}>{sharedText}</div>
          )}
          {/* tabIndex + role: a scroll box with no focusable child is
              unreachable without a pointer (WCAG 2.1.1). A lone value column
              is `max-content` + `1fr` and so can never exceed the card — no
              scrolling, hence no tab stop. */}
          <div className="sg-bench-scroll-wrap">
            <div
              className="sg-bench-scroll"
              style={s.benchTableScroll}
              ref={bindOverflowX(`bench-${title}`)}
              onScroll={(e) => syncOverflowAttr(e.currentTarget)}
              {...(colCount > 1 ? {
                tabIndex: 0,
                role: "region",
                "aria-label": sharedText ? `${title}: ${sharedText}` : title,
              } : {})}
            >
              <table className="sg-bench-table">
                {showColHeaders && (
                  <thead>
                    <tr>
                      <th scope="col" style={s.benchTableCornerHead}><span className="sr-only">Metric</span></th>
                      {colHeaders.map((h, i) => (
                        <th key={`hdr-${i}`} scope="col" style={s.benchTableHead}>{h}</th>
                      ))}
                    </tr>
                  </thead>
                )}
                <tbody>
                  {rows.map((r) => (
                    <tr key={`row-${r.label}`}>
                      <th scope="row" style={s.benchTableLabel}>{r.label}</th>
                      {r.values.map((v, i) => (
                        <td
                          key={`val-${r.label}-${i}`}
                          style={
                            v === null
                              ? { ...s.benchTableValue, ...s.benchTableValueMissing }
                              : s.benchTableValue
                          }
                        >
                          {v !== null ? v : "-"}
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
            </div>
          </div>
          {legend && (
            <div style={s.benchLegend}>
              {(Array.isArray(legend) ? legend : [legend]).map((line, i) => (
                <div key={`legend-${i}`}>{line}</div>
              ))}
            </div>
          )}
        </div>
      );
    };

    // All four metric rows always render (unmeasured cells show "—") so the
    // table shape is identical across every cell.
    const buildSpeedTable = (measurements) => {
      if (measurements.length === 0) return null;
      const { shared, differing } = partitionWorkload(measurements);
      const sharedText = formatWorkloadParts(
        measurements[0] && measurements[0].workload, shared);
      const colHeaders = measurements.map((m) =>
        formatWorkloadParts(m && m.workload, differing));
      const rows = SPEED_LABELS.map((tup) => {
        const [key, label, unit, compute] = tup;
        const values = measurements.map((m) => {
          const raw = compute ? compute(m) : m[key];
          return fmt(raw, unit);
        });
        return { label, values };
      });
      return { title: "Speed", sharedText, colHeaders, rows,
               colCount: measurements.length,
               legend: [
                 `Throughput per GPU = (input + output tokens) / elapsed / GPU`,
                 `Interactivity = 1000 / TPOT (ms) (tokens/s/user)`,
               ] };
    };

    // One row per ACCURACY_LABELS entry with a non-null value; single value column.
    const buildAccuracyTable = (accuracy) => {
      if (!accuracy) return null;
      const rows = ACCURACY_LABELS
        .map(([key, label, unit]) => {
          const v = fmt(accuracy[key], unit);
          if (v === null) return null;
          return { label, values: [v] };
        })
        .filter((r) => r !== null);
      if (rows.length === 0) return null;
      return { title: "Accuracy", sharedText: null, colHeaders: [],
               rows, colCount: 1 };
    };

    const accuracy = effectiveAccuracy(entry, sel);
    const isEmpty = benchmarkIsEmpty(entry, accuracy);
    const measurements = !isEmpty ? normalizeSpeed(entry && entry.speed) : [];
    const accuracyTable = !isEmpty ? buildAccuracyTable(accuracy) : null;
    const speedTable = !isEmpty ? buildSpeedTable(measurements) : null;
    const hasBenchCmds = !isEmpty && buildBenchCommands(entry, sel) !== null;

    return (
      <div style={s.benchCard} className="sg-bench-card">
        <div style={s.benchHeader} className="sg-bench-head">
          <div style={s.benchTitle} className="sg-bench-title">Benchmark</div>
          <div style={s.benchHeaderRight} className="sg-bench-right">
            {!isEmpty && entry && entry.sglang_version && (
              <div style={s.benchVersion} className="sg-bench-ver">
                <span>Measured on SGLang</span>
                <code>{entry.sglang_version}</code>
              </div>
            )}
            {hasBenchCmds && (
              <button type="button" className="sg-command-action-btn sg-bench-repro" style={s.iconButton} onClick={(e) => openModal("bench", e.currentTarget)}>
                {renderUiIcon("bench")}
                <span>Reproduce</span>
              </button>
            )}
          </div>
        </div>
        {isEmpty ? (
          <div style={s.benchEmpty}>
            Benchmark data pending for this combination. Submit yours via the Playground Submit button.
          </div>
        ) : (
          <>
            {accuracyTable && renderBenchTable(accuracyTable)}
            {speedTable && renderBenchTable(speedTable)}
            {entry && entry.notes && (
              <div style={s.benchNotes}>{renderWarn(entry.notes)}</div>
            )}
          </>
        )}
      </div>
    );
  };

  const renderDiffusionBenchmarkCard = (activeHwLabel, activeTopology) => {
    if (!benchmarks || benchmarks.kind !== "diffusion") return null;
    const entries = Array.isArray(benchmarks.entries) ? benchmarks.entries : [];
    const qualitySamples = Array.isArray(benchmarks.qualitySamples) ? benchmarks.qualitySamples : [];
    const hasAudio = benchmarks.hasAudio !== false;
    const refShortLabel = benchmarks.referenceShortLabel || "Reference";
    const refBadgeLabel = benchmarks.referenceBadgeLabel || "Baseline";

    const effectiveSel = activeTopology
      ? {
          ...sel,
          tp_size: activeTopology.tp_size ?? sel.tp_size,
          ulysses_degree: activeTopology.ulysses_degree ?? sel.ulysses_degree,
          ring_degree: activeTopology.ring_degree ?? sel.ring_degree,
          ...(supportsKvGather
            ? { kv_gather_degree: activeTopology.kv_gather_degree ?? sel.kv_gather_degree }
            : {}),
        }
      : sel;

    const matchesPartial = (state, spec) => {
      if (!spec || typeof spec !== "object") return false;
      return Object.entries(spec).every(([k, expected]) => {
        const actual = String(state[k]);
        if (Array.isArray(expected)) return expected.some((v) => String(v) === actual);
        return actual === String(expected);
      });
    };

    const exactEntry = entries.find((e) => e && matchesPartial(effectiveSel, e.match)) || null;
    const sglangVersion = exactEntry?.sglang_version ?? benchmarks.sglang_version;
    const weightsRevision = exactEntry?.weights_revision ?? benchmarks.weights_revision;
    const sameHwGpu = entries.filter(
      (e) =>
        e && e.match &&
        String(e.match.hw) === String(sel.hw) &&
        String(e.match.gpus_per_node) === String(sel.gpus_per_node) &&
        (e.match.nodes == null || String(e.match.nodes) === String(sel.nodes)),
    );
    const sameHwSecondary = sameHwGpu.filter((e) => {
      const primaryDim = Array.isArray(benchmarks.summaryDims) ? benchmarks.summaryDims[0] : null;
      return primaryDim && e.match[primaryDim] != null && String(e.match[primaryDim]) === String(sel[primaryDim]);
    });
    const sameHwOnly = entries.filter(
      (e) => e && e.match && String(e.match.hw) === String(sel.hw),
    );
    const nearbyEntries = (
      sameHwSecondary.length > 0
        ? sameHwSecondary
        : sameHwGpu.length > 0
          ? sameHwGpu
          : sameHwOnly
    ).slice(0, 3);

    const applyPartialSelection = (patch) => {
      if (!patch || typeof patch !== "object") return;
      const scalarPatch = {};
      for (const [k, v] of Object.entries(patch)) {
        scalarPatch[k] = Array.isArray(v) ? v[0] : v;
      }
      const resetsTopology =
        ("hw" in scalarPatch || "gpus_per_node" in scalarPatch || "nodes" in scalarPatch || "tp_size" in scalarPatch) &&
        !("topology_mode" in scalarPatch);
      if (resetsTopology) {
        scalarPatch.topology_mode = "auto";
        if (!("ulysses_degree" in scalarPatch)) scalarPatch.ulysses_degree = 1;
        if (!("ring_degree" in scalarPatch)) scalarPatch.ring_degree = 1;
        if (supportsKvGather && !("kv_gather_degree" in scalarPatch)) scalarPatch.kv_gather_degree = 1;
      }
      setSel((prev) =>
        reseatHiddenPicks(
          normalizeBuilderSelection({ ...prev, ...scalarPatch }),
        ),
      );
    };

    const workloadDimIds = Array.isArray(benchmarks.workloadDims) ? benchmarks.workloadDims : [];
    const workloadDims = workloadDimIds
      .map((id) => overlayDimSpecs.find((d) => d.id === id))
      .filter((d) => d && rowVisible(d, sel));

    const shortOptionLabels = benchmarks.shortOptionLabels || {};
    const shortDimOptLabel = (dimId, optId, fallbackLabel) =>
      (shortOptionLabels[dimId] && shortOptionLabels[dimId][optId]) || String(fallbackLabel || optId || "");

    const humanOptLabel = (dimId) => {
      const dim = overlayDimSpecs.find((d) => d.id === dimId);
      const opt = dim && (dim.options || []).find((o) => String(o.id) === String(sel[dimId]));
      const text = opt ? shortDimOptLabel(dimId, opt.id, opt.label) : String(sel[dimId] || "");
      const prefix = benchmarks.summaryPrefixes && benchmarks.summaryPrefixes[dimId];
      return prefix && text ? `${prefix} ${text}` : text;
    };

    const summaryDimIds = Array.isArray(benchmarks.summaryDims) ? benchmarks.summaryDims : workloadDimIds;
    const omitSummary = benchmarks.omitSummaryValues || {};
    const hwCountPrefix = Number(sel.nodes) > 1
      ? `${sel.nodes}×${sel.gpus_per_node} ${activeHwLabel || sel.hw}`
      : `${sel.gpus_per_node}× ${activeHwLabel || sel.hw}`;
    const selectionHumanSummary = [
      hwCountPrefix,
      ...summaryDimIds
        .filter((dimId) => sel[dimId] != null && String(sel[dimId]) !== String(omitSummary[dimId]))
        .map((dimId) => humanOptLabel(dimId)),
    ].filter(Boolean).join(" · ");

    const isBaselineSelection = benchmarks.referenceMatch
      ? matchesPartial(effectiveSel, benchmarks.referenceMatch)
      : Boolean(exactEntry && exactEntry.is_reference);

    const matchedQualitySample = (() => {
      if (qualitySamples.length === 0) return null;
      if (isBaselineSelection) {
        return qualitySamples.find((qs) => qs.id === diffSamplePick) || qualitySamples[0];
      }
      let best = null;
      let bestPrio = -Infinity;
      for (const qs of qualitySamples) {
        const preds = Array.isArray(qs.matchAny) ? qs.matchAny : [];
        if (preds.some((pred) => matchesPartial(effectiveSel, pred))) {
          const prio = typeof qs.priority === "number" ? qs.priority : 0;
          if (prio > bestPrio) {
            best = qs;
            bestPrio = prio;
          }
        }
      }
      return best || qualitySamples[0];
    })();

    const activeComparison = (() => {
      if (matchedQualitySample && matchedQualitySample.comparison && matchedQualitySample.comparison.candVideo) {
        return {
          kind: isBaselineSelection ? "showcase" : "representative",
          badge: isBaselineSelection
            ? `Preview quality vs ${refShortLabel}`
            : "Representative sample · consistent across clip lengths",
          cmp: matchedQualitySample.comparison,
          speedup: matchedQualitySample.speedupHint || null,
          metrics: matchedQualitySample.sampleMetrics || null,
          note: matchedQualitySample.scopeNote || null,
          sampleId: matchedQualitySample.id,
          sample: matchedQualitySample,
        };
      }
      return null;
    })();

    const fmtSec = (sec) => {
      const safe = Number.isFinite(sec) && sec >= 0 ? sec : 0;
      const mins = Math.floor(safe / 60);
      const rem = safe - mins * 60;
      const whole = Math.floor(rem);
      const tenths = Math.floor((rem - whole) * 10);
      return `${mins}:${String(whole).padStart(2, "0")}.${tenths}`;
    };

    const cmp = activeComparison ? activeComparison.cmp : null;
    diffRenderedMediaRef.current = cmp
      ? { refVideo: cmp.refVideo || null, candVideo: cmp.candVideo || null }
      : { refVideo: null, candVideo: null };
    const activeAudio = hasAudio ? diffAudioSource : "none";

    const syncVideoAudio = (source) => {
      const refEl = diffRefVideoRef.current;
      const candEl = diffCandVideoRef.current;
      if (refEl) refEl.muted = !hasAudio || source !== "ref";
      if (candEl) candEl.muted = !hasAudio || source !== "cand";
    };

    const selectDiffAudio = (source) => {
      if (!hasAudio) return;
      setDiffAudioSource(source);
      syncVideoAudio(source);
    };

    const clampTargetTime = (el, target) => {
      const safe = Number.isFinite(target) && target > 0 ? target : 0;
      if (el && Number.isFinite(el.duration) && el.duration > 0) {
        return Math.min(safe, Math.max(0, el.duration - 0.04));
      }
      return safe;
    };

    const onSyncFrameReady = () => {
      if (diffWantPlayRef.current || diffTargetTimeRef.current == null) return;
      const target = diffTargetTimeRef.current;
      const refReady = syncDiffVideoEl(diffRefVideoRef.current, "ref", target);
      const candReady = syncDiffVideoEl(diffCandVideoRef.current, "cand", target);
      if (refReady && candReady) {
        diffTargetTimeRef.current = null;
        setDiffLoading(false);
      }
    };

    const onVideoLoadedMetadata = (el, isRef) => {
      if (isRef && el && Number.isFinite(el.duration) && el.duration > 0) {
        diffDurationRef.current = el.duration;
        setDiffDuration(el.duration);
      }
      const target = diffTargetTimeRef.current;
      if (target == null) return;
      if (diffWantPlayRef.current) {
        const refEl = diffRefVideoRef.current;
        const candEl = diffCandVideoRef.current;
        syncDiffVideoEl(refEl, "ref", target);
        syncDiffVideoEl(candEl, "cand", target);
        if (refEl && refEl.readyState >= 1 && (!candEl || candEl.readyState >= 1)) {
          diffTargetTimeRef.current = null;
        }
        return;
      }
      syncDiffVideoEl(el, isRef ? "ref" : "cand", target);
      onSyncFrameReady();
    };

    const startSyncedPlay = (refEl, candEl) => {
      if (!refEl) return;
      const token = ++diffPlayTokenRef.current;
      const seekSeqAtStart = diffSeekSeqRef.current;
      const pendingTarget = diffTargetTimeRef.current;
      diffTargetTimeRef.current = null;
      diffWantPlayRef.current = true;
      diffStartingPlayRef.current = true;
      diffMediaRequestedRef.current = true;
      setDiffError(null);
      setDiffMediaRequested(true);
      if (refEl.preload !== "auto") refEl.preload = "auto";
      if (candEl && candEl.preload !== "auto") candEl.preload = "auto";
      if (refEl.error || refEl.networkState === 3) {
        try { refEl.load(); } catch {}
      }
      if (candEl && (candEl.error || candEl.networkState === 3)) {
        try { candEl.load(); } catch {}
      }
      const needBuffer = refEl.readyState < 3 || (candEl && candEl.readyState < 3);
      if (needBuffer) setDiffLoading(true);
      syncVideoAudio(activeAudio);
      const resumeTarget = pendingTarget != null
        ? pendingTarget
        : (refEl.currentTime || diffTimeRef.current || 0);
      if (refEl.readyState >= 1 && Math.abs((refEl.currentTime || 0) - resumeTarget) > 0.04) {
        try { refEl.currentTime = clampTargetTime(refEl, resumeTarget); } catch {}
      }
      if (candEl && candEl.readyState >= 1 && Math.abs((candEl.currentTime || 0) - resumeTarget) > 0.04) {
        try { candEl.currentTime = clampTargetTime(candEl, resumeTarget); } catch {}
      }

      // Invoke .play() synchronously inside the click gesture so Safari/iOS/Chrome
      // unlock unmuted audio playback before network buffering completes.
      const safePlay = (el) => {
        if (!el) return Promise.resolve();
        try {
          const p = el.play();
          return p && typeof p.then === "function" ? p : Promise.resolve();
        } catch (err) {
          return Promise.reject(err);
        }
      };

      const startedNearZero = resumeTarget < 0.08;
      // Hold whichever clip becomes ready first until both reach readyState >= 3.
      const p1 = safePlay(refEl).then(() => {
        if (candEl && candEl.readyState < 3 && !refEl.paused) refEl.pause();
      });
      const p2 = safePlay(candEl).then(() => {
        if (candEl && refEl.readyState < 3 && !candEl.paused) candEl.pause();
      });
      Promise.all([p1, p2]).then(
        () => {
          diffStartingPlayRef.current = false;
          if (diffPlayTokenRef.current !== token || !diffWantPlayRef.current) {
            refEl.pause();
            if (candEl) candEl.pause();
            return;
          }
          const userSeeked = diffSeekSeqRef.current !== seekSeqAtStart;
          const postStartupTarget = userSeeked
            ? diffTargetTimeRef.current
            : pendingTarget;
          if (postStartupTarget != null) {
            const clampedRef = clampTargetTime(refEl, postStartupTarget);
            if (Math.abs((refEl.currentTime || 0) - clampedRef) > 0.04) {
              try { refEl.currentTime = clampedRef; } catch {}
            }
            if (candEl) {
              const clampedCand = clampTargetTime(candEl, postStartupTarget);
              if (Math.abs((candEl.currentTime || 0) - clampedCand) > 0.04) {
                try { candEl.currentTime = clampedCand; } catch {}
              }
            }
            diffTargetTimeRef.current = null;
          } else if (!userSeeked && startedNearZero && refEl.currentTime > 0.15) {
            try { refEl.currentTime = 0; } catch {}
            if (candEl) {
              try { candEl.currentTime = 0; } catch {}
            }
          } else if (candEl && Math.abs(candEl.currentTime - refEl.currentTime) > 0.04) {
            try { candEl.currentTime = refEl.currentTime; } catch {}
          }
          if (refEl.paused) void safePlay(refEl).catch(() => {});
          if (candEl && candEl.paused) void safePlay(candEl).catch(() => {});
          setDiffLoading(false);
          setDiffPlaying(true);
        },
        (err) => {
          diffStartingPlayRef.current = false;
          if (diffPlayTokenRef.current !== token) return;
          if (err && err.name === "AbortError") {
            setDiffLoading(false);
            return;
          }
          // Fallback: if browser autoplay policy blocked unmuted playback, retry muted.
          if (err && err.name === "NotAllowedError" && hasAudio) {
            refEl.muted = true;
            if (candEl) candEl.muted = true;
            diffStartingPlayRef.current = true;
            Promise.all([safePlay(refEl), safePlay(candEl)]).then(
              () => {
                diffStartingPlayRef.current = false;
                if (diffPlayTokenRef.current !== token || !diffWantPlayRef.current) return;
                setDiffLoading(false);
                setDiffPlaying(true);
                setDiffError("Started muted due to browser autoplay policy — click an Audio button to unmute.");
              },
              () => {
                diffStartingPlayRef.current = false;
                if (diffPlayTokenRef.current !== token) return;
                diffWantPlayRef.current = false;
                refEl.pause();
                if (candEl) candEl.pause();
                setDiffLoading(false);
                setDiffPlaying(false);
                setDiffError("Could not start playback. Check network access and try again.");
              },
            );
            return;
          }
          diffWantPlayRef.current = false;
          refEl.pause();
          if (candEl) candEl.pause();
          setDiffLoading(false);
          setDiffPlaying(false);
          setDiffError("Could not load comparison video — check network access and click Play to retry.");
        },
      );
    };

    const onPeerWaiting = (waitingEl) => {
      if (!diffWantPlayRef.current || diffStartingPlayRef.current) return;
      const refEl = diffRefVideoRef.current;
      const candEl = diffCandVideoRef.current;
      const otherEl = waitingEl === refEl ? candEl : refEl;
      if (otherEl && !otherEl.paused) otherEl.pause();
      setDiffLoading(true);
    };

    const onPeerCanPlay = () => {
      if (!diffWantPlayRef.current) {
        onSyncFrameReady();
        return;
      }
      if (diffStartingPlayRef.current) return;
      const refEl = diffRefVideoRef.current;
      const candEl = diffCandVideoRef.current;
      if (!refEl || refEl.readyState < 3 || (candEl && candEl.readyState < 3)) return;
      if (candEl && Math.abs(candEl.currentTime - refEl.currentTime) > 0.05) {
        try { candEl.currentTime = refEl.currentTime; } catch {}
      }
      if (refEl.paused) void refEl.play().catch(() => {});
      if (candEl && candEl.paused) void candEl.play().catch(() => {});
      setDiffLoading(false);
    };

    const onVideoError = () => {
      diffPlayTokenRef.current += 1;
      diffWantPlayRef.current = false;
      diffStartingPlayRef.current = false;
      diffTargetTimeRef.current = null;
      if (diffRefVideoRef.current) diffRefVideoRef.current.pause();
      if (diffCandVideoRef.current) diffCandVideoRef.current.pause();
      setDiffLoading(false);
      setDiffPlaying(false);
      setDiffError("Could not load comparison video — check network access and click Play to retry.");
    };

    const toggleDiffPlay = () => {
      const refEl = diffRefVideoRef.current;
      const candEl = diffCandVideoRef.current;
      if (!refEl) return;
      if (diffPlaying || (diffLoading && diffWantPlayRef.current)) {
        diffPlayTokenRef.current += 1;
        diffWantPlayRef.current = false;
        diffStartingPlayRef.current = false;
        diffTargetTimeRef.current = null;
        refEl.pause();
        if (candEl) candEl.pause();
        const pausedAt = refEl.currentTime || 0;
        diffTimeRef.current = pausedAt;
        setDiffTime(pausedAt);
        setDiffPlaying(false);
        setDiffLoading(false);
        return;
      }
      startSyncedPlay(refEl, candEl);
    };

    const seekDiffVideos = (nextTime) => {
      const t = Number(nextTime);
      if (!Number.isFinite(t)) return;
      diffSeekSeqRef.current += 1;
      diffTimeRef.current = t;
      diffMediaRequestedRef.current = true;
      diffSeekAppliedRef.current = { ref: null, cand: null };
      setDiffMediaRequested(true);
      const refEl = diffRefVideoRef.current;
      const candEl = diffCandVideoRef.current;
      const refReady = syncDiffVideoEl(refEl, "ref", t);
      const candReady = syncDiffVideoEl(candEl, "cand", t);
      if (diffWantPlayRef.current) {
        const bothHaveMeta = Boolean(refEl && refEl.readyState >= 1 && (!candEl || candEl.readyState >= 1));
        diffTargetTimeRef.current = bothHaveMeta ? null : t;
      } else if (refReady && candReady) {
        diffTargetTimeRef.current = null;
        setDiffLoading(false);
      } else {
        diffTargetTimeRef.current = t;
        setDiffLoading(true);
      }
      setDiffTime(t);
    };

    const onRefTimeUpdate = () => {
      const refEl = diffRefVideoRef.current;
      const candEl = diffCandVideoRef.current;
      if (!refEl) return;
      if (diffTargetTimeRef.current != null && !diffWantPlayRef.current) return;
      const t = refEl.currentTime || 0;
      diffTimeRef.current = t;
      setDiffTime(t);
      if (Number.isFinite(refEl.duration) && refEl.duration > 0) {
        diffDurationRef.current = refEl.duration;
        setDiffDuration(refEl.duration);
      }
      if (candEl && !refEl.paused && Math.abs(candEl.currentTime - t) > 0.08) {
        try { candEl.currentTime = t; } catch {}
      }
    };

    const onRefEnded = () => {
      const refEl = diffRefVideoRef.current;
      const candEl = diffCandVideoRef.current;
      if (diffLoop) {
        seekDiffVideos(0);
        startSyncedPlay(refEl, candEl);
      } else {
        diffWantPlayRef.current = false;
        diffStartingPlayRef.current = false;
        if (candEl) candEl.pause();
        setDiffPlaying(false);
        setDiffLoading(false);
      }
    };

    const updateSliderFromClientX = (clientX) => {
      const stage = diffStageRef.current;
      if (!stage) return;
      const rect = stage.getBoundingClientRect();
      if (!rect || rect.width <= 0) return;
      const pct = ((clientX - rect.left) / rect.width) * 100;
      setDiffSliderPct(Math.max(2, Math.min(98, pct)));
    };

    const q = exactEntry && exactEntry.quality ? exactEntry.quality : null;
    const pcmVal = q && typeof q.pcm_cos === "number" ? q.pcm_cos : null;
    const stftVal = q && typeof q.audio_stft_cos === "number" ? q.audio_stft_cos : null;
    const audioWarn = Boolean((q && q.audio_warn) || (pcmVal !== null && pcmVal < 0.9));
    const audioGood = Boolean(!audioWarn && pcmVal !== null && pcmVal >= 0.95);

    const sampleQ = activeComparison && activeComparison.metrics ? activeComparison.metrics : null;
    const samplePcm = sampleQ && typeof sampleQ.pcm_cos === "number" ? sampleQ.pcm_cos : null;
    const sampleStft = sampleQ && typeof sampleQ.audio_stft_cos === "number" ? sampleQ.audio_stft_cos : null;
    const sampleAudioWarn = Boolean((sampleQ && sampleQ.audio_warn) || (samplePcm !== null && samplePcm < 0.9));

    const playBtnLabel = diffLoading ? "Loading…" : diffPlaying ? "Pause" : "Play synced";

    return (
      <div style={s.benchCard} className="sg-bench-card sgd-bench-card">
        <div style={s.benchHeader} className="sg-bench-head">
          <div style={{ display: "inline-flex", alignItems: "center", gap: "8px", minWidth: 0, flexWrap: "wrap" }}>
            <div style={s.benchTitle} className="sg-bench-title">Benchmark &amp; Quality</div>
            {exactEntry && exactEntry.is_reference && (
              <span className="sgd-bench-pill sgd-bench-pill--ref">{refBadgeLabel}</span>
            )}
            {exactEntry && !exactEntry.is_reference && exactEntry.speedup && (
              <span className="sgd-bench-pill sgd-bench-pill--fast">{exactEntry.speedup} faster</span>
            )}
          </div>
          <div style={s.benchHeaderRight} className="sg-bench-right">
            {sglangVersion && (
              <div style={s.benchVersion} className="sg-bench-ver">
                <span>Measured on</span>
                <code>{sglangVersion}</code>
              </div>
            )}
            {weightsRevision && (
              <div style={s.benchVersion} className="sg-bench-ver">
                <code>{weightsRevision}</code>
              </div>
            )}
          </div>
        </div>

        {workloadDims.length > 0 && (
          <div className="sgd-bench-workload-bar" role="region" aria-label="Measured request workload">
            {workloadDims.map((dim) => (
              <div key={dim.id} className="sgd-bench-wl-group">
                <span className="sgd-bench-wl-label">{dim.title}</span>
                <div className="sgd-bench-wl-pills" role="radiogroup" aria-label={dim.title}>
                  {visibleOptions(dim, sel).map((opt) => {
                    const active = String(sel[dim.id]) === String(opt.id);
                    const disabled = !isEnabled(dim.id, opt.id);
                    return (
                      <button
                        key={opt.id}
                        type="button"
                        role="radio"
                        aria-checked={active}
                        disabled={disabled}
                        className="sgd-bench-wl-btn"
                        data-active={active ? "true" : "false"}
                        title={disabled ? (opt.disableReason || "Unavailable for this server profile") : opt.description || opt.label}
                        onClick={() => {
                          if (!disabled) handleSelect(dim.id, opt.id);
                        }}
                      >
                        {shortDimOptLabel(dim.id, opt.id, opt.label)}
                      </button>
                    );
                  })}
                </div>
              </div>
            ))}
          </div>
        )}

        {exactEntry ? (
          <>
            <div className={hasAudio ? "sgd-bench-metrics-grid" : "sgd-bench-metrics-grid sgd-bench-metrics-grid--3col"}>
              <div className="sgd-bench-metric">
                <span className="sgd-bench-metric-label">Generation time</span>
                <div className="sgd-bench-metric-val-row">
                  <strong className="sgd-bench-metric-val">
                    {exactEntry.latency_s != null ? `${exactEntry.latency_s.toFixed(2)} s` : "—"}
                  </strong>
                  {exactEntry.speedup && !exactEntry.is_reference && (
                    <span className="sgd-bench-metric-delta">{exactEntry.speedup}</span>
                  )}
                </div>
              </div>

              <div className="sgd-bench-metric">
                <span className="sgd-bench-metric-label">Peak VRAM / device</span>
                <div className="sgd-bench-metric-val-row">
                  <strong className="sgd-bench-metric-val">
                    {exactEntry.peak_vram_gib != null ? `${exactEntry.peak_vram_gib.toFixed(1)} GiB` : "—"}
                  </strong>
                </div>
              </div>

              <div className="sgd-bench-metric">
                <span className="sgd-bench-metric-label">{`Video vs ${refShortLabel}`}</span>
                <div className="sgd-bench-metric-val-row">
                  {exactEntry.is_reference ? (
                    <strong className="sgd-bench-metric-val sgd-bench-val--good">Reference</strong>
                  ) : q && (q.psnr_db != null || q.lpips != null || q.clip_score != null) ? (
                    <strong className="sgd-bench-metric-val">
                      {q.psnr_db != null ? `${q.psnr_db.toFixed(2)} dB` : "—"}
                      {q.lpips != null ? <span className="sgd-bench-metric-sub">{` · LPIPS ${q.lpips.toFixed(3)}`}</span> : null}
                      {q.clip_score != null ? <span className="sgd-bench-metric-sub">{` · CLIP ${q.clip_score.toFixed(3)}`}</span> : null}
                    </strong>
                  ) : (
                    <strong className="sgd-bench-metric-val sgd-bench-val--muted">Pending</strong>
                  )}
                </div>
              </div>

              {hasAudio && (
                <div className="sgd-bench-metric">
                  <span className="sgd-bench-metric-label">Audio PCM cos ↑</span>
                  <div className="sgd-bench-metric-val-row">
                    {exactEntry.is_reference ? (
                      <strong className="sgd-bench-metric-val sgd-bench-val--good">1.000 (Ref)</strong>
                    ) : pcmVal !== null ? (
                      <strong
                        className={
                          audioWarn
                            ? "sgd-bench-metric-val sgd-bench-val--warn"
                            : audioGood
                              ? "sgd-bench-metric-val sgd-bench-val--good"
                              : "sgd-bench-metric-val"
                        }
                      >
                        {pcmVal.toFixed(4)}
                        {stftVal !== null ? <span className="sgd-bench-metric-sub">{` · STFT ${stftVal.toFixed(3)}`}</span> : null}
                        {audioWarn && <span className="sgd-bench-metric-sub"> · listen</span>}
                      </strong>
                    ) : (
                      <strong className="sgd-bench-metric-val sgd-bench-val--muted">Pending</strong>
                    )}
                  </div>
                </div>
              )}
            </div>
            {(exactEntry.notes || benchmarks.methodologyNote) && (
              <div className="sgd-bench-note-text">
                {exactEntry.notes || benchmarks.methodologyNote}
              </div>
            )}
          </>
        ) : (
          <div className="sgd-bench-empty-callout" role="status">
            <div className="sgd-bench-empty-head">
              <span className="sgd-bench-empty-icon" aria-hidden="true">{renderUiIcon("info", 14)}</span>
              <div className="sgd-bench-empty-copy">
                <strong className="sgd-bench-empty-title">No latency benchmark recorded for this combination</strong>
                <div className="sgd-bench-empty-selection">{selectionHumanSummary}</div>
              </div>
            </div>
            {nearbyEntries.length > 0 && (
              <div className="sgd-bench-nearby-inline">
                <span className="sgd-bench-nearby-label">Measured nearby:</span>
                {nearbyEntries.map((ne, idx) => (
                  <button
                    key={idx}
                    type="button"
                    className="sgd-bench-nearby-link"
                    onClick={() => applyPartialSelection(ne.match)}
                  >
                    <span>{ne.label}</span>
                    {ne.latency_s != null && <span className="sgd-bench-nearby-time">{`(${ne.latency_s.toFixed(1)}s)`}</span>}
                  </button>
                ))}
              </div>
            )}
          </div>
        )}

        {activeComparison && cmp && (
          <div className="sgd-quality-section" role="region" aria-label="Perceptual quality comparison">
            <div className="sgd-quality-header">
              <div className="sgd-quality-title-group">
                <span className="sgd-quality-title">Quality Comparison</span>
                <span className="sgd-quality-scope-badge">
                  {activeComparison.badge}
                </span>
                {sampleQ && (
                  <span className="sgd-quality-sample-metrics">
                    {sampleQ.psnr_db != null ? `PSNR ${sampleQ.psnr_db.toFixed(1)} dB` : ""}
                    {sampleQ.lpips != null ? ` · LPIPS ${sampleQ.lpips.toFixed(3)}` : ""}
                    {sampleQ.clip_score != null ? ` · CLIP ${sampleQ.clip_score.toFixed(3)}` : ""}
                    {hasAudio && samplePcm != null ? (
                      <span className={sampleAudioWarn ? "sgd-bench-val--warn" : ""}>
                        {` · PCM ${samplePcm.toFixed(3)}${sampleStft != null ? ` · STFT ${sampleStft.toFixed(3)}` : ""}${sampleAudioWarn ? " (listen)" : ""}`}
                      </span>
                    ) : null}
                  </span>
                )}
              </div>

              <div className="sgd-quality-header-actions">
                {diffCompareOpen && (
                  <div className="sgd-view-switch" role="group" aria-label="Comparison view layout">
                    <button
                      type="button"
                      className="sgd-view-switch-btn"
                      aria-pressed={diffCompareLayout === "slider"}
                      data-active={diffCompareLayout === "slider" ? "true" : "false"}
                      onClick={() => setDiffCompareLayout("slider")}
                    >
                      Split Slider
                    </button>
                    <button
                      type="button"
                      className="sgd-view-switch-btn"
                      aria-pressed={diffCompareLayout === "sbs"}
                      data-active={diffCompareLayout === "sbs" ? "true" : "false"}
                      onClick={() => setDiffCompareLayout("sbs")}
                    >
                      Side-by-Side
                    </button>
                  </div>
                )}
                <button
                  type="button"
                  className="sgd-quality-collapse-btn"
                  aria-expanded={diffCompareOpen}
                  onClick={() => setDiffCompareOpen((open) => !open)}
                >
                  <span>{diffCompareOpen ? "Hide" : "Show video"}</span>
                  <span
                    className="sg-dep-disclosure-chevron"
                    style={{
                      display: "inline-flex",
                      transform: diffCompareOpen ? "rotate(180deg)" : "rotate(0deg)",
                      transition: "transform 160ms ease",
                    }}
                    aria-hidden="true"
                  >
                    {renderUiIcon("chevron")}
                  </span>
                </button>
              </div>
            </div>

            {diffCompareOpen && (
              <div className="sgd-sbs-drawer">
                {activeComparison.kind === "showcase" && qualitySamples.length > 1 && (
                  <div className="sgd-showcase-bar">
                    <span className="sgd-showcase-label">{`Compare ${refShortLabel} vs`}</span>
                    <div className="sgd-showcase-tabs">
                      {qualitySamples.map((qs) => {
                        const isCur = qs.id === activeComparison.sampleId;
                        return (
                          <button
                            key={qs.id}
                            type="button"
                            className="sgd-showcase-tab"
                            aria-pressed={isCur}
                            data-active={isCur ? "true" : "false"}
                            onClick={() => setDiffSamplePick(qs.id)}
                          >
                            <span>{qs.tabLabel}</span>
                            {qs.speedupHint && <span className="sgd-showcase-speed">{qs.speedupHint}</span>}
                          </button>
                        );
                      })}
                    </div>
                  </div>
                )}

                {/* Placed above the video stage so floating page widgets never obscure the scrubber */}
                <div className="sgd-sbs-controls">
                  <button
                    type="button"
                    className="sgd-sbs-play-btn"
                    onClick={toggleDiffPlay}
                    aria-label={diffLoading ? "Loading comparison" : diffPlaying ? "Pause comparison" : "Play synchronized comparison"}
                  >
                    {diffLoading && <span className="sgd-spinner" aria-hidden="true" />}
                    <span>{playBtnLabel}</span>
                  </button>

                  <div className="sgd-sbs-scrubber-wrap">
                    <input
                      type="range"
                      min={0}
                      max={diffDuration > 0 ? diffDuration : 5}
                      step={0.04}
                      value={Math.min(diffTime, diffDuration > 0 ? diffDuration : 5)}
                      aria-label="Synchronized video position"
                      className="sgd-sbs-scrubber"
                      onChange={(e) => seekDiffVideos(e.target.value)}
                    />
                    <span className="sgd-sbs-timecode">
                      {`${fmtSec(diffTime)} / ${fmtSec(diffDuration > 0 ? diffDuration : 5.0)}`}
                    </span>
                  </div>

                  {hasAudio && (
                    <div className="sgd-sbs-audio-switch" role="group" aria-label="Active audio track">
                      <span className="sgd-sbs-audio-label">Audio</span>
                      <button
                        type="button"
                        aria-pressed={activeAudio === "ref"}
                        className="sgd-sbs-audio-seg"
                        data-active={activeAudio === "ref" ? "true" : "false"}
                        onClick={() => selectDiffAudio("ref")}
                      >
                        {`${refShortLabel} Ref`}
                      </button>
                      <button
                        type="button"
                        aria-pressed={activeAudio === "cand"}
                        className="sgd-sbs-audio-seg"
                        data-active={activeAudio === "cand" ? "true" : "false"}
                        onClick={() => selectDiffAudio("cand")}
                      >
                        Selected
                      </button>
                    </div>
                  )}

                  <button
                    type="button"
                    className="sgd-sbs-loop-btn"
                    aria-pressed={diffLoop}
                    data-active={diffLoop ? "true" : "false"}
                    onClick={() => setDiffLoop((v) => !v)}
                  >
                    Loop
                  </button>
                </div>

                {diffCompareLayout === "slider" ? (
                  <div className="sgd-slider-shell">
                    <div
                      ref={diffStageRef}
                      className="sgd-slider-stage"
                      onPointerDown={(e) => {
                        if (e.target.closest("button")) return;
                        diffDraggingRef.current = true;
                        try { e.currentTarget.setPointerCapture(e.pointerId); } catch {}
                        updateSliderFromClientX(e.clientX);
                      }}
                      onPointerMove={(e) => {
                        if (!diffDraggingRef.current) return;
                        updateSliderFromClientX(e.clientX);
                      }}
                      onPointerUp={(e) => {
                        if (!diffDraggingRef.current) return;
                        diffDraggingRef.current = false;
                        try { e.currentTarget.releasePointerCapture(e.pointerId); } catch {}
                      }}
                      onPointerCancel={() => { diffDraggingRef.current = false; }}
                    >
                      <video
                        key={`slider-cand-${cmp.candVideo}`}
                        ref={diffCandVideoRef}
                        src={cmp.candVideo}
                        poster={cmp.candPoster}
                        preload={diffMediaRequested ? "auto" : "none"}
                        playsInline
                        muted={!hasAudio || activeAudio !== "cand"}
                        onLoadedMetadata={(e) => onVideoLoadedMetadata(e.currentTarget, false)}
                        onLoadedData={onSyncFrameReady}
                        onSeeked={onSyncFrameReady}
                        onWaiting={(e) => onPeerWaiting(e.currentTarget)}
                        onCanPlay={onPeerCanPlay}
                        onError={onVideoError}
                        className="sgd-slider-video"
                      />
                      <video
                        key={`slider-ref-${cmp.refVideo}`}
                        ref={diffRefVideoRef}
                        src={cmp.refVideo}
                        poster={cmp.refPoster}
                        preload={diffMediaRequested ? "auto" : "none"}
                        playsInline
                        muted={!hasAudio || activeAudio !== "ref"}
                        onTimeUpdate={onRefTimeUpdate}
                        onLoadedMetadata={(e) => onVideoLoadedMetadata(e.currentTarget, true)}
                        onLoadedData={onSyncFrameReady}
                        onSeeked={onSyncFrameReady}
                        onWaiting={(e) => onPeerWaiting(e.currentTarget)}
                        onCanPlay={onPeerCanPlay}
                        onError={onVideoError}
                        onEnded={onRefEnded}
                        className="sgd-slider-video sgd-slider-video--ref"
                        style={{ clipPath: `inset(0 ${100 - diffSliderPct}% 0 0)` }}
                      />

                      <button
                        type="button"
                        className="sgd-slider-corner sgd-slider-corner--left"
                        data-audio-active={hasAudio && activeAudio === "ref" ? "true" : "false"}
                        onClick={() => selectDiffAudio("ref")}
                        title={hasAudio ? `Click to listen to ${cmp.refLabel || refShortLabel} audio` : undefined}
                      >
                        {hasAudio && <span className="sgd-slider-audio-dot" aria-hidden="true" />}
                        <span>{cmp.refLabel || `${refShortLabel} Reference`}</span>
                        {hasAudio && <span className="sgd-slider-corner-sub">{activeAudio === "ref" ? "Audio" : "Muted"}</span>}
                      </button>

                      <button
                        type="button"
                        className="sgd-slider-corner sgd-slider-corner--right"
                        data-audio-active={hasAudio && activeAudio === "cand" ? "true" : "false"}
                        onClick={() => selectDiffAudio("cand")}
                        title={hasAudio ? "Click to listen to Selected profile audio" : undefined}
                      >
                        {hasAudio && <span className="sgd-slider-audio-dot" aria-hidden="true" />}
                        <span>{cmp.candLabel || "Selected"}</span>
                        {activeComparison.speedup && (
                          <span className="sgd-slider-corner-speed">{activeComparison.speedup}</span>
                        )}
                        {hasAudio && <span className="sgd-slider-corner-sub">{activeAudio === "cand" ? "Audio" : "Muted"}</span>}
                      </button>

                      <div
                        className="sgd-slider-divider"
                        style={{ left: `${diffSliderPct}%` }}
                        role="slider"
                        tabIndex={0}
                        aria-label={`Drag to compare ${cmp.refLabel || refShortLabel} and ${cmp.candLabel || "Selected"}`}
                        aria-valuemin={2}
                        aria-valuemax={98}
                        aria-valuenow={Math.round(diffSliderPct)}
                        onKeyDown={(e) => {
                          if (e.key === "ArrowLeft") {
                            e.preventDefault();
                            setDiffSliderPct((p) => Math.max(2, p - 4));
                          } else if (e.key === "ArrowRight") {
                            e.preventDefault();
                            setDiffSliderPct((p) => Math.min(98, p + 4));
                          } else if (e.key === "Home") {
                            e.preventDefault();
                            setDiffSliderPct(2);
                          } else if (e.key === "End") {
                            e.preventDefault();
                            setDiffSliderPct(98);
                          }
                        }}
                      >
                        <div className="sgd-slider-handle" aria-hidden="true">
                          <svg width="16" height="16" viewBox="0 0 16 16" fill="none" stroke="currentColor" strokeWidth="1.25" strokeLinecap="round" strokeLinejoin="round">
                            <path d="M5.5 4.5 2 8l3.5 3.5" />
                            <path d="M10.5 4.5 14 8l-3.5 3.5" />
                          </svg>
                        </div>
                      </div>

                      {diffLoading && (
                        <div className="sgd-stage-loading" role="status" aria-live="polite">
                          <span className="sgd-spinner" aria-hidden="true" />
                          <span>Loading synced clips…</span>
                        </div>
                      )}

                      {!diffPlaying && !diffLoading && diffTime < 0.05 && (
                        <button
                          type="button"
                          className="sgd-slider-play-overlay"
                          onClick={toggleDiffPlay}
                          aria-label="Play synchronized video comparison"
                        >
                          <svg width="12" height="12" viewBox="0 0 16 16" fill="currentColor" aria-hidden="true">
                            <path d="M4 2.8v10.4L13.2 8 4 2.8Z" />
                          </svg>
                          <span>Play synced · drag divider to inspect</span>
                        </button>
                      )}
                    </div>
                  </div>
                ) : (
                  <div className="sgd-sbs-grid">
                    <div
                      className="sgd-sbs-pane"
                      data-audio-active={hasAudio && activeAudio === "ref" ? "true" : "false"}
                    >
                      <div className="sgd-sbs-pane-head">
                        <span className="sgd-sbs-pane-title">{cmp.refLabel || `${refShortLabel} Reference`}</span>
                        {hasAudio && (
                          <button
                            type="button"
                            className="sgd-sbs-audio-chip"
                            data-active={activeAudio === "ref" ? "true" : "false"}
                            onClick={() => selectDiffAudio("ref")}
                          >
                            {activeAudio === "ref" ? "Audio on" : "Listen"}
                          </button>
                        )}
                      </div>
                      <div className="sgd-sbs-video-wrap" onClick={toggleDiffPlay}>
                        <video
                          key={`sbs-ref-${cmp.refVideo}`}
                          ref={diffRefVideoRef}
                          src={cmp.refVideo}
                          poster={cmp.refPoster}
                          preload={diffMediaRequested ? "auto" : "none"}
                          playsInline
                          muted={!hasAudio || activeAudio !== "ref"}
                          onTimeUpdate={onRefTimeUpdate}
                          onLoadedMetadata={(e) => onVideoLoadedMetadata(e.currentTarget, true)}
                          onLoadedData={onSyncFrameReady}
                          onSeeked={onSyncFrameReady}
                          onWaiting={(e) => onPeerWaiting(e.currentTarget)}
                          onCanPlay={onPeerCanPlay}
                          onError={onVideoError}
                          onEnded={onRefEnded}
                          className="sgd-sbs-video"
                        />
                        {diffLoading && (
                          <div className="sgd-stage-loading" role="status" aria-live="polite">
                            <span className="sgd-spinner" aria-hidden="true" />
                            <span>Loading…</span>
                          </div>
                        )}
                      </div>
                    </div>

                    <div
                      className="sgd-sbs-pane"
                      data-audio-active={hasAudio && activeAudio === "cand" ? "true" : "false"}
                    >
                      <div className="sgd-sbs-pane-head">
                        <span className="sgd-sbs-pane-title">
                          <span>{cmp.candLabel || "Selected"}</span>
                          {activeComparison.speedup ? (
                            <span className="sgd-sbs-pane-badge">{activeComparison.speedup}</span>
                          ) : null}
                        </span>
                        {hasAudio && (
                          <button
                            type="button"
                            className="sgd-sbs-audio-chip"
                            data-active={activeAudio === "cand" ? "true" : "false"}
                            onClick={() => selectDiffAudio("cand")}
                          >
                            {activeAudio === "cand" ? "Audio on" : "Listen"}
                          </button>
                        )}
                      </div>
                      <div className="sgd-sbs-video-wrap" onClick={toggleDiffPlay}>
                        <video
                          key={`sbs-cand-${cmp.candVideo}`}
                          ref={diffCandVideoRef}
                          src={cmp.candVideo}
                          poster={cmp.candPoster}
                          preload={diffMediaRequested ? "auto" : "none"}
                          playsInline
                          muted={!hasAudio || activeAudio !== "cand"}
                          onLoadedMetadata={(e) => onVideoLoadedMetadata(e.currentTarget, false)}
                          onLoadedData={onSyncFrameReady}
                          onSeeked={onSyncFrameReady}
                          onWaiting={(e) => onPeerWaiting(e.currentTarget)}
                          onCanPlay={onPeerCanPlay}
                          onError={onVideoError}
                          className="sgd-sbs-video"
                        />
                        {diffLoading && (
                          <div className="sgd-stage-loading" role="status" aria-live="polite">
                            <span className="sgd-spinner" aria-hidden="true" />
                            <span>Loading…</span>
                          </div>
                        )}
                      </div>
                    </div>
                  </div>
                )}

                {diffError && (
                  <div className="sgd-sbs-error" role="status">
                    <span>{diffError}</span>
                  </div>
                )}

                <div className="sgd-sbs-meta">
                  {activeComparison.note && <div>{activeComparison.note}</div>}
                  {cmp.prompt && <div><strong>Sample:</strong> {cmp.prompt}</div>}
                </div>
              </div>
            )}
          </div>
        )}
      </div>
    );
  };

  // Build "Reproduce" modal data (raw templates + fill metadata). The {{...}}
  // interpolation happens in the modal where `env` is in scope. Returns null
  // when nothing is renderable (caller hides the button).
  const buildBenchCommands = (entry, sel) => {
    const bc = config.benchmarkCommands;
    if (!bc) return null;

    // One entry per eval with a value AND a template. A template is a string,
    // or a {[variant]: string} object resolved by sel.variant.
    const acc = effectiveAccuracy(entry, sel);
    const accuracy = [];
    if (bc.accuracy) {
      for (const [key, label] of ACCURACY_LABELS) {
        if (acc[key] == null) continue;
        const tmpl = bc.accuracy[key];
        const resolved = (typeof tmpl === "string")
          ? tmpl
          : (tmpl && tmpl[sel.variant]) || null;
        if (resolved) accuracy.push({ key, label, template: resolved });
      }
    }

    let speed = null;
    if (bc.speed && entry) {
      const ms = normalizeSpeed(entry.speed)
        .filter((m) => m && m.workload && m.workload.max_concurrency != null);
      const concurrencies = [...new Set(ms.map((m) => m.workload.max_concurrency))]
        .sort((a, b) => a - b);
      if (concurrencies.length) {
        speed = {
          template: bc.speed,
          concurrencies,
          workload: ms[0].workload,
          // {{NUM_PROMPTS}} priority: per-row override → numPromptsByConc[c]
          // → max(c*2, 200).
          numPromptsOf: (c) => {
            const m = ms.find((x) => x.workload.max_concurrency === c);
            if (m && m.workload.num_prompts != null) return m.workload.num_prompts;
            const tbl = bc.numPromptsByConc;
            if (tbl && tbl[c] != null) return tbl[c];
            return Math.max(c * 2, 200);
          },
        };
      }
    }

    if (accuracy.length === 0 && !speed) return null;
    return { accuracy, speed };
  };

  const buildHardwareGroups = () => {
    const supported = new Set(config.supportedHardware || []);
    // Effective catalog = shared common GPUs + the model's own `config.hardware`
    // (model-specific / desktop / future GPUs the shared catalog doesn't carry).
    // A model-specific GPU is therefore pure config data — no engine-catalog edit.
    const catalog = {};
    for (const [vendor, list] of Object.entries(HARDWARE_CATALOG)) catalog[vendor] = [...list];
    for (const hw of (config.hardware || [])) {
      const vendor = hw.vendor || "nvidia";
      for (const [otherVendor, otherList] of Object.entries(catalog)) {
        if (otherVendor === vendor) continue;
        const idx = otherList.findIndex((x) => x.id === hw.id);
        if (idx >= 0) otherList.splice(idx, 1);
      }
      const list = catalog[vendor] || (catalog[vendor] = []);
      const entry = { id: hw.id, label: hw.label, vram: hw.vram, description: hw.description, disabled: hw.disabled, disableReason: hw.disableReason };
      const i = list.findIndex((x) => x.id === hw.id);
      if (i >= 0) list[i] = entry; else list.push(entry); // config overrides by id
    }
    if (Array.isArray(config.hardwareGroups) && config.hardwareGroups.length) {
      const byId = new Map();
      for (const list of Object.values(catalog)) {
        for (const hw of list) byId.set(hw.id, hw);
      }
      const groups = [];
      for (const g of config.hardwareGroups) {
        const items = (g.items || [])
          .filter((id) => supported.has(id) && byId.has(id))
          .map((id) => {
            const hw = byId.get(id);
            return { id: hw.id, label: hw.label, subtitle: hw.vram, description: hw.description, disabled: hw.disabled, disableReason: hw.disableReason };
          });
        if (items.length) groups.push({ label: g.label, items });
      }
      return groups;
    }
    const VENDOR_ORDER = [
      "blackwell", "hopper", "rubin", "ada", "ampere", "nvidia",
      "consumer", "amd", "intel", "npu", "tpu", "ppu", "apple", "cpu",
    ];
    const orderedVendors = Object.keys(catalog).sort((a, b) => {
      const ia = VENDOR_ORDER.indexOf(a);
      const ib = VENDOR_ORDER.indexOf(b);
      return (ia < 0 ? 999 : ia) - (ib < 0 ? 999 : ib) || a.localeCompare(b);
    });
    const groups = [];
    for (const vendor of orderedVendors) {
      const list = catalog[vendor];
      const items = list.filter((hw) => supported.has(hw.id))
        .map((hw) => ({ id: hw.id, label: hw.label, subtitle: hw.vram, description: hw.description, disabled: hw.disabled, disableReason: hw.disableReason }));
      if (items.length) groups.push({ label: vendor.toUpperCase(), items });
    }
    if (config.groupHardware === false) {
      return [{ label: null, items: groups.flatMap((group) => group.items) }];
    }
    return groups;
  };

  // Match dims seed from the first cell (authoring convention: put the flagship
  // verified cell first). Overlay dims seed from their own `default`, or the
  // first option, since no cell carries them.
  const initialSelectionFromCells = () => {
    if (isDynamic) return initialDynamicSelection();
    const first = (config.cells || [])[0];
    const sel = Object.fromEntries(
      DIMENSIONS.map((d) => [d, first ? first.match[d] : ""]),
    );
    for (const spec of overlayDimSpecs) {
      const opts = spec.options || [];
      sel[spec.id] = spec.default ?? (opts[0] && opts[0].id) ?? "";
    }
    if (!commandBuilder) return sel;
    return {
      ...sel,
      hw: commandBuilder.defaultSelection?.hw || config.supportedHardware?.[0] || "",
      ...(commandBuilder.defaultSelection || {}),
    };
  };

  // Builder hashes are semantic rather than cell ids. Keep known dimension
  // values, clamp bounded resources, and discard stale topology overrides.
  // UI state (active scope, expanded cards, head IP, node rank) is deliberately
  // absent from this object, so shared links stay portable and credential-free.
  const normalizeBuilderSelection = (parsed) => {
    const out = { ...initialSelectionFromCells(), ...parsed };
    if (!(config.supportedHardware || []).includes(out.hw)) {
      out.hw = commandBuilder.defaultSelection?.hw || config.supportedHardware?.[0] || "";
    }
    for (const spec of overlayDimSpecs) {
      if (spec.kind === "number") {
        const value = Number.parseInt(out[spec.id], 10);
        out[spec.id] = Math.min(
          spec.max,
          Math.max(spec.min, Number.isFinite(value) ? value : Number(spec.default ?? spec.min)),
        );
        continue;
      }
      const options = spec.options || [];
      if (!options.some((option) => option.id === out[spec.id])) {
        out[spec.id] = spec.default ?? options[0]?.id ?? "";
      }
    }
    for (const [key, bounds] of Object.entries(commandBuilder.resource?.limits || {})) {
      if (typeof bounds.disabledWhen === "function" && bounds.disabledWhen(out)) {
        out[key] = bounds.disabledValue ?? 0;
        continue;
      }
      const fallback = Number(commandBuilder.defaultSelection?.[key] ?? bounds.min ?? 1);
      const value = Number.parseInt(out[key], 10);
      const values = typeof bounds.allowedValues === "function"
        ? bounds.allowedValues(out)
        : (bounds.allowedValues || []);
      const bounded = Math.min(bounds.max, Math.max(bounds.min, Number.isFinite(value) ? value : fallback));
      out[key] = values.length
        ? values.reduce((closest, candidate) =>
            Math.abs(candidate - bounded) < Math.abs(closest - bounded) ? candidate : closest,
          values[0])
        : bounded;
    }
    for (const key of builderTopologyKeys) {
      const value = Number.parseInt(out[key], 10);
      out[key] = Number.isFinite(value) && value > 0 ? value : 1;
    }
    out.topology_mode = out.topology_mode === "manual" ? "manual" : "auto";
    return out;
  };

  const placeholderDefaults = (schema) => {
    const out = {};
    for (const [k, v] of Object.entries(schema || {})) out[k] = v.default ?? "";
    return out;
  };

  // ==== 4. React state + effects ====

  const STORAGE_KEY = "sglang-deploy-env";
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
  const onBackdropPointerDown = (e) => {
    e.currentTarget.dataset.press = e.target === e.currentTarget ? "1" : "";
  };
  const onBackdropClick = (e) => {
    if (e.currentTarget.dataset.press) closeModal();
  };

  const [sel, setSel] = useState(() => initialSelectionFromCells());
  const [selectionHydrated, setSelectionHydrated] = useState(false);
  const INTERNAL_HASH_STATE_KEY = "__sglangDeployInternalHash";
  const DEPLOYMENT_COMPONENT_ID = config.pickerId
    ? `deployment-configurator-${config.pickerId}`
    : "deployment-configurator";
  const syncHash = config.syncHash !== false;
  useEffect(() => {
    if (!syncHash) {
      setSelectionHydrated(true);
      return;
    }
    const hydrate = () => {
      const raw = window.location.hash.replace(/^#/, "");
      if (!raw) return;
      const params = new URLSearchParams(raw);
      const initial = initialSelectionFromCells();
      const parsed = { ...initial };
      let touched = false;
      params.forEach((value, key) => {
        if (!(key in parsed)) return;
        const spec = matchDimSpecs.find((d) => d.id === key);
        if (spec && spec.kind === "text") return;
        parsed[key] = spec && spec.kind === "multi"
          ? value.split(",").filter(Boolean)
          : value;
        touched = true;
      });
      if (!touched) return;
      // Cell configs snap to a real recipe; builders normalize their semantic
      // resource state without forcing a custom-but-valid topology to a preset.
      setSel(
        commandBuilder
          ? normalizeBuilderSelection(parsed)
          : isDynamic
            ? normalizeDynamicSelection(parsed)
            : validateSelection(config.cells, parsed),
      );
      const historyState = window.history.state;
      const isInternalHash =
        historyState &&
        typeof historyState === "object" &&
        historyState[INTERNAL_HASH_STATE_KEY] === `#${raw}`;
      if (isInternalHash) return;
      // External selection hashes land on the interactive configurator. Hashes
      // written internally while initializing or changing chips do not scroll.
      const el = document.getElementById(DEPLOYMENT_COMPONENT_ID);
      if (el) el.scrollIntoView({ behavior: scrollBehavior(), block: "start" });
    };
    const onSelectionRequest = (e) => {
      const incoming = e && e.detail;
      if (!incoming || typeof incoming !== "object") return;
      e.preventDefault();
      setSel((prev) => {
        const merged = { ...prev };
        for (const [key, val] of Object.entries(incoming)) {
          if (val !== undefined && key in merged) merged[key] = val;
        }
        return commandBuilder
          ? reseatHiddenPicks(normalizeBuilderSelection(merged))
          : isDynamic
            ? normalizeDynamicSelection(merged)
            : reseatHiddenPicks(validateSelection(config.cells, merged));
      });
    };
    hydrate();
    setSelectionHydrated(true);
    window.addEventListener("hashchange", hydrate);
    window.addEventListener("sglang-deploy-request-selection", onSelectionRequest);
    return () => {
      window.removeEventListener("hashchange", hydrate);
      window.removeEventListener("sglang-deploy-request-selection", onSelectionRequest);
    };
  }, []);
  // history.replaceState does NOT fire hashchange — dispatch a custom event so
  // the Playground hears chip-click selection changes.
  useEffect(() => {
    if (!selectionHydrated || !syncHash) return;
    const hashParams = new URLSearchParams();
    for (const [key, val] of Object.entries(sel)) {
      const spec = matchDimSpecs.find((d) => d.id === key);
      if (spec && spec.kind === "text") continue;
      hashParams.set(key, Array.isArray(val) ? val.join(",") : String(val ?? ""));
    }
    const target = "#" + hashParams.toString();
    if (window.location.hash !== target) {
      const historyState =
        window.history.state && typeof window.history.state === "object"
          ? window.history.state
          : {};
      window.history.replaceState(
        { ...historyState, [INTERNAL_HASH_STATE_KEY]: target },
        "",
        target
      );
    }
    window.dispatchEvent(new CustomEvent("sglang-deploy-sel", { detail: sel }));
  }, [sel, selectionHydrated, syncHash]);

  const [modal, setModal] = useState(null); // 'curl' | 'env' | 'bench' | null
  // Diffusion benchmark & quality comparison state (used only when benchmarks.kind === "diffusion").
  const [diffCompareOpen, setDiffCompareOpen] = useState(true);
  const [diffCompareLayout, setDiffCompareLayout] = useState("slider"); // 'slider' | 'sbs'
  const [diffSamplePick, setDiffSamplePick] = useState(null);
  const [diffAudioSource, setDiffAudioSource] = useState("cand"); // 'ref' | 'cand'
  const [diffPlaying, setDiffPlaying] = useState(false);
  const [diffLoading, setDiffLoading] = useState(false);
  const [diffMediaRequested, setDiffMediaRequested] = useState(false);
  const [diffError, setDiffError] = useState(null);
  const [diffLoop, setDiffLoop] = useState(true);
  const [diffTime, setDiffTime] = useState(0);
  const [diffDuration, setDiffDuration] = useState(0);
  const [diffSliderPct, setDiffSliderPct] = useState(50);
  const diffRefVideoRef = useRef(null);
  const diffCandVideoRef = useRef(null);
  const diffStageRef = useRef(null);
  const diffDraggingRef = useRef(false);
  const diffPlayTokenRef = useRef(0);
  const diffSeekSeqRef = useRef(0);
  const diffWantPlayRef = useRef(false);
  const diffStartingPlayRef = useRef(false);
  const diffTimeRef = useRef(0);
  const diffDurationRef = useRef(0);
  const diffTargetTimeRef = useRef(null);
  const diffSeekAppliedRef = useRef({ ref: null, cand: null });
  const diffMediaRequestedRef = useRef(false);
  const diffRenderedMediaRef = useRef({ refVideo: null, candVideo: null });
  const diffLastMediaStateRef = useRef(null);

  const syncDiffVideoEl = (el, slotKey, target) => {
    if (!el) return true;
    if (el.preload !== "auto") el.preload = "auto";
    if (el.error || el.networkState === 3 || el.networkState === 0) {
      try { el.load(); } catch {}
      return false;
    }
    if (el.readyState < 1) return false;
    const safe = Number.isFinite(target) && target > 0 ? target : 0;
    const clamped = Number.isFinite(el.duration) && el.duration > 0
      ? Math.min(safe, Math.max(0, el.duration - 0.04))
      : safe;
    const appliedKey = `${el.currentSrc || el.src || ""}@${clamped.toFixed(3)}`;
    if (Math.abs((el.currentTime || 0) - clamped) > 0.015 && diffSeekAppliedRef.current[slotKey] !== appliedKey) {
      diffSeekAppliedRef.current[slotKey] = appliedKey;
      try { el.currentTime = clamped; } catch {}
      return false;
    }
    return el.readyState >= 2 && !el.seeking;
  };

  useEffect(() => {
    const cur = diffRenderedMediaRef.current;
    const prev = diffLastMediaStateRef.current;
    diffLastMediaStateRef.current = {
      refVideo: cur.refVideo,
      candVideo: cur.candVideo,
      layout: diffCompareLayout,
      open: diffCompareOpen,
    };

    if (
      prev &&
      prev.refVideo === cur.refVideo &&
      prev.candVideo === cur.candVideo &&
      prev.layout === diffCompareLayout &&
      prev.open === diffCompareOpen
    ) {
      return;
    }

    diffPlayTokenRef.current += 1;
    diffWantPlayRef.current = false;
    diffStartingPlayRef.current = false;
    diffSeekAppliedRef.current = { ref: null, cand: null };
    const refEl = diffRefVideoRef.current;
    const candEl = diffCandVideoRef.current;
    if (refEl) refEl.pause();
    if (candEl) candEl.pause();
    setDiffPlaying(false);
    setDiffError(null);

    if (!diffCompareOpen || !cur.refVideo) {
      diffTargetTimeRef.current = null;
      setDiffLoading(false);
      return;
    }

    const sameRef = Boolean(prev && prev.refVideo && prev.refVideo === cur.refVideo);
    if (!sameRef) {
      diffTimeRef.current = 0;
      diffDurationRef.current = 0;
      diffTargetTimeRef.current = null;
      diffMediaRequestedRef.current = false;
      if (refEl) { try { refEl.currentTime = 0; } catch {} }
      if (candEl) { try { candEl.currentTime = 0; } catch {} }
      setDiffMediaRequested(false);
      setDiffLoading(false);
      setDiffTime(0);
      setDiffDuration(0);
      return;
    }

    const savedTime = (refEl && prev.layout === diffCompareLayout && prev.open && refEl.readyState >= 1)
      ? (refEl.currentTime || 0)
      : (diffTimeRef.current || 0);
    diffTimeRef.current = savedTime;
    if (savedTime <= 0.01 && !diffMediaRequestedRef.current) {
      diffTargetTimeRef.current = null;
      setDiffLoading(false);
      return;
    }

    diffTargetTimeRef.current = savedTime;
    diffMediaRequestedRef.current = true;
    setDiffMediaRequested(true);
    setDiffTime(savedTime);
    if (diffDurationRef.current > 0) setDiffDuration(diffDurationRef.current);

    const refReady = syncDiffVideoEl(refEl, "ref", savedTime);
    const candReady = syncDiffVideoEl(candEl, "cand", savedTime);
    if (refReady && candReady) {
      diffTargetTimeRef.current = null;
      setDiffLoading(false);
    } else {
      setDiffLoading(true);
    }
  }, [sel, diffCompareLayout, diffSamplePick, diffCompareOpen]);
  const modalBoxRef = useRef(null);
  const modalTriggerRef = useRef(null);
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
    closeWithExit(modalBoxRef.current, () => setModal((cur) => (cur === modal ? null : cur)));
  };
  // The backdrop opens in the browser's top layer, above the header and outside page stacking.
  const [showInTopLayer] = useState(() => (el) => {
    if (el && typeof el.showPopover === "function" && !el.matches(":popover-open")) el.showPopover();
  });
  const openModal = (next, triggerEl) => {
    if (modal === next && cancelExit(modalBoxRef.current)) return;
    setModalSwap(modal !== null);
    if (modal === null) {
      modalTriggerRef.current = triggerEl
        || (typeof document !== "undefined" && document.activeElement instanceof HTMLElement
          ? document.activeElement
          : null);
    }
    setModal(next);
  };
  const isCoarsePointer = () =>
    typeof window !== "undefined" && Boolean(window.matchMedia?.("(pointer: coarse)")?.matches);
  useEffect(() => {
    if (modal === null) {
      const trigger = modalTriggerRef.current;
      modalTriggerRef.current = null;
      if (trigger && typeof trigger.focus === "function" && trigger.isConnected) {
        trigger.focus({ preventScroll: true });
      }
      return;
    }
    if (modalBoxRef.current && !modalBoxRef.current.contains(document.activeElement)) {
      const initialTarget = isCoarsePointer() || modal !== "env"
        ? modalBoxRef.current
        : (modalBoxRef.current.querySelector(
            "input.sg-command-input, .sg-modal-close-btn, button:not(:disabled)"
          ) || modalBoxRef.current);
      if (initialTarget) initialTarget.focus({ preventScroll: true });
    }
    const onKey = (e) => {
      if (e.key === "Escape") {
        closeModal();
        return;
      }
      if (e.key === "Tab" && modalBoxRef.current) {
        const focusables = [...modalBoxRef.current.querySelectorAll(
          'button:not(:disabled), input:not(:disabled), select:not(:disabled), textarea:not(:disabled), a[href], [tabindex]:not([tabindex="-1"])'
        )];
        if (!focusables.length) return;
        const first = focusables[0];
        const last = focusables[focusables.length - 1];
        if (e.shiftKey && (document.activeElement === first || !modalBoxRef.current.contains(document.activeElement))) {
          e.preventDefault();
          last.focus();
        } else if (!e.shiftKey && (document.activeElement === last || !modalBoxRef.current.contains(document.activeElement))) {
          e.preventDefault();
          first.focus();
        }
      }
    };
    // Lock the root scroller. Locking body turns it into a scroll container and detaches the sticky header.
    const page = document.documentElement;
    const prev = page.style.overflow;
    page.style.overflow = "hidden";
    window.addEventListener("keydown", onKey);
    return () => {
      window.removeEventListener("keydown", onKey);
      page.style.overflow = prev;
    };
  }, [modal]);

  const [copied, setCopied] = useState(false);
  const [curlCopied, setCurlCopied] = useState(false);
  const [envDraft, setEnvDraft] = useState(env);
  // "Reproduce" modal: chip-selected concurrency / eval / last-copied block.
  // null falls back to the first option in the render.
  const [benchConc, setBenchConc] = useState(null);
  const [benchAcc, setBenchAcc] = useState(null);
  const [benchCopied, setBenchCopied] = useState(null);
  const configuredRunModes = typeof config.runModes === "function"
    ? config.runModes(sel)
    : config.runModes;
  const runModes = configuredRunModes || (isDynamic ? ["python"] : ["python", "docker"]);
  const [runMode, setRunMode] = useState(runModes[0]); // "python" | "docker"
  const [builderServerOpen, setBuilderServerOpen] = useState(false);
  const [builderAdvanced, setBuilderAdvanced] = useState(false);
  const [openTopologySelect, setOpenTopologySelect] = useState(null);
  const [topologyActiveIdx, setTopologyActiveIdx] = useState(0);
  const [topologyAlignEnd, setTopologyAlignEnd] = useState(true);
  const [topologyPlaceTop, setTopologyPlaceTop] = useState(false);
  const [topologyMenuMaxH, setTopologyMenuMaxH] = useState(220);
  const topologyFieldRefs = useRef({});
  const topologyTriggerRefs = useRef({});
  const rollIntentRef = useRef(null);
  const overflowObserversRef = useRef(new Map());
  const syncOverflowAttr = (el) => {
    if (!el || !el.parentElement) return;
    const hasOverflow = el.scrollWidth - el.clientWidth > 2;
    const hasOverflowY = el.scrollHeight - el.clientHeight > 2;
    const hbarH = Math.max(0, el.offsetHeight - el.clientHeight);
    const vbarW = Math.max(0, el.offsetWidth - el.clientWidth);
    const hasHbar = hbarH > 2;
    const hasVbar = vbarW > 2;
    const more = el.scrollWidth - el.clientWidth - el.scrollLeft > 2;
    el.parentElement.dataset.overflowX = hasOverflow ? "true" : "false";
    el.parentElement.dataset.overflowY = hasOverflowY ? "true" : "false";
    el.parentElement.dataset.hasHbar = hasHbar ? "true" : "false";
    el.parentElement.dataset.hasVbar = hasVbar ? "true" : "false";
    el.parentElement.dataset.overflowXEnd = more ? "true" : "false";
    el.parentElement.dataset.overflowXStart = el.scrollLeft > 2 ? "true" : "false";
    el.parentElement.style.setProperty("--sg-hbar-h", `${hbarH}px`);
    el.parentElement.style.setProperty("--sg-vbar-w", `${vbarW}px`);
  };
  const bindOverflowX = (key) => (el) => {
    const prev = overflowObserversRef.current.get(key);
    if (prev) {
      prev.disconnect();
      overflowObserversRef.current.delete(key);
    }
    if (!el) return;
    syncOverflowAttr(el);
    if (typeof ResizeObserver !== "undefined") {
      const ro = new ResizeObserver(() => syncOverflowAttr(el));
      ro.observe(el);
      if (el.firstElementChild) ro.observe(el.firstElementChild);
      overflowObserversRef.current.set(key, ro);
    }
  };
  useEffect(() => () => {
    for (const ro of overflowObserversRef.current.values()) ro.disconnect();
    overflowObserversRef.current.clear();
  }, []);
  const copyTimerRef = useRef(null);
  const curlCopyTimerRef = useRef(null);
  const benchCopyTimerRef = useRef(null);
  const [builderHeadAddress, setBuilderHeadAddress] = useState("<head-node-ip>");
  const [builderNodeRank, setBuilderNodeRank] = useState(0);
  useEffect(() => {
    if (!builderAdvanced) setOpenTopologySelect(null);
  }, [builderAdvanced]);
  useEffect(() => {
    if (!openTopologySelect) return;
    const menuId = `${DEPLOYMENT_COMPONENT_ID}-topo-menu-${openTopologySelect}`;
    const optEl = document.getElementById(`${menuId}-opt-${topologyActiveIdx}`);
    if (optEl && typeof optEl.scrollIntoView === "function") {
      optEl.scrollIntoView({ block: "nearest" });
    }
  }, [openTopologySelect, topologyActiveIdx]);
  useEffect(() => {
    return () => {
      if (copyTimerRef.current) clearTimeout(copyTimerRef.current);
      if (curlCopyTimerRef.current) clearTimeout(curlCopyTimerRef.current);
      if (benchCopyTimerRef.current) clearTimeout(benchCopyTimerRef.current);
    };
  }, []);
  const closeTopologySelect = () => {
    const key = openTopologySelect;
    const menu = document.getElementById(`${DEPLOYMENT_COMPONENT_ID}-topo-menu-${key}`);
    closeWithExit(menu, () => setOpenTopologySelect((cur) => (cur === key ? null : cur)));
  };
  const syncTopologyMenuLayout = (key, optionCount) => {
    const trig = topologyTriggerRefs.current[key];
    if (!trig || typeof window === "undefined") return;
    const r = trig.getBoundingClientRect();
    setTopologyAlignEnd(r.right >= 220 + 16);
    const nav = typeof document !== "undefined" ? document.getElementById("navbar") : null;
    const topSafe = Math.max(12, Math.ceil(nav ? Math.max(0, nav.getBoundingClientRect().bottom) : 0) + 8);
    // Menus stop above the floating assistant bar while it is on screen.
    const bar = document.querySelector('[data-assistant-bar]:not([data-sg-bar-hidden="true"]) .chat-assistant-floating-input > div > div');
    const barRect = bar ? bar.getBoundingClientRect() : null;
    const bottomSafe = barRect && barRect.height ? Math.min(window.innerHeight, barRect.top) : window.innerHeight;
    const spaceBelow = Math.max(0, bottomSafe - r.bottom - 12);
    const spaceAbove = Math.max(0, r.top - topSafe);
    const estH = Math.min(220, Math.max(1, optionCount) * 32 + 10);
    const placeTop = spaceBelow < estH && spaceAbove > spaceBelow;
    setTopologyPlaceTop(placeTop);
    setTopologyMenuMaxH(Math.max(88, Math.min(220, Math.floor(placeTop ? spaceAbove : spaceBelow))));
  };
  useEffect(() => {
    if (!openTopologySelect) return;
    const onPointerDown = (e) => {
      const wrap = topologyFieldRefs.current[openTopologySelect];
      if (wrap && !wrap.contains(e.target)) closeTopologySelect();
    };
    const onKeyDown = (e) => {
      if (e.key === "Escape") {
        e.preventDefault();
        const trigger = topologyTriggerRefs.current[openTopologySelect];
        closeTopologySelect();
        if (trigger && typeof trigger.focus === "function") trigger.focus();
      }
    };
    const openWidth = window.innerWidth;
    const onResize = () => {
      // A rotation or fold moves the trigger, so the menu closes with it.
      if (window.innerWidth !== openWidth) {
        setOpenTopologySelect(null);
        return;
      }
      const menu = document.getElementById(`${DEPLOYMENT_COMPONENT_ID}-topo-menu-${openTopologySelect}`);
      const count = menu ? menu.querySelectorAll("[role=\"option\"]").length : 4;
      syncTopologyMenuLayout(openTopologySelect, count);
    };
    document.addEventListener("pointerdown", onPointerDown);
    window.addEventListener("keydown", onKeyDown);
    window.addEventListener("resize", onResize);
    return () => {
      document.removeEventListener("pointerdown", onPointerDown);
      window.removeEventListener("keydown", onKeyDown);
      window.removeEventListener("resize", onResize);
    };
  }, [openTopologySelect]);
  // Tapping a disabled option surfaces its reason under the row — hover-only
  // tooltips never reach touch readers. Kept until the next valid selection so
  // the layout never jumps back unexpectedly mid-read.
  const [blockedNote, setBlockedNote] = useState(null);
  const flashBlockedNote = (dim, reason) => {
    setBlockedNote({ dim, reason });
  };
  useEffect(() => {
    setBlockedNote(null);
  }, [sel]);
  useEffect(() => {
    if (builderNodeRank >= Number(sel.nodes || 1)) setBuilderNodeRank(0);
  }, [sel.nodes, builderNodeRank]);
  const hasRunMode = runModes.includes(runMode);
  const fallbackRunMode = runModes[0];
  const activeRunMode = hasRunMode ? runMode : fallbackRunMode;
  useEffect(() => {
    if (!hasRunMode) setRunMode(fallbackRunMode);
  }, [hasRunMode, fallbackRunMode]);
  useEffect(() => { if (modal === "env") setEnvDraft(env); }, [modal, env]);

  // Live --mamba-full-memory-ratio from the ratio calculator (K3 pages):
  // pool sizing is consolidated into this one flag, computed from the
  // calculator's request length plus the current panel selection.
  const [mambaRatio, setMambaRatio] = useState(null);
  useEffect(() => {
    // Deploy shows base flags only, so it takes the base-config ratio (the
    // effective one belongs to the playground's composed command).
    const onRatio = (e) =>
      setMambaRatio((e.detail && (e.detail.baseRatio || e.detail.ratio)) || null);
    window.addEventListener("sglang-k3-mamba-ratio", onRatio);
    return () => window.removeEventListener("sglang-k3-mamba-ratio", onRatio);
  }, []);

  // ==== 5. Derived values ====
  const cell = commandBuilder
    ? commandBuilder.resolveDeployment(sel)
    : findCell(config.cells, sel);
  const builderMeta = (cell && cell.builder) || {};
  const verifyStatus = cellVerifyStatus(cell, sel);

  // ==== Recipe ratings (👍/👎 per cell) ====
  // Votes live in an external service (sgl-project/sglang-cookbook-ratings);
  // the browser talks to it directly. It answers only https://docs.sglang.io
  // (CORS and an Origin check), so local and preview builds show no row.
  // Off when the endpoint is empty, for builder pages (no discrete cells to
  // rate), or when a page sets `config.ratings: false`.
  const RATINGS_ENDPOINT = "https://sglang-cookbook-ratings.vercel.app/";
  const ratingsEnabled =
    !!RATINGS_ENDPOINT && !commandBuilder && config.ratings !== false;
  // Keyed by page path + ratingKey(sel) (see the engine). The path is read
  // after mount because the static render has no window.
  const [ratingPath, setRatingPath] = useState(null);
  const [ratings, setRatings] = useState({
    cache: {},
    available: false,
    hasSucceeded: false,
    busyById: {},
    errorById: {},
  });
  const ratingRevRef = useRef({});
  const ratingInflightRef = useRef(new Map());
  const ratingPostInFlightRef = useRef({});
  const ratingPendingGetRef = useRef({});
  useEffect(() => {
    setRatingPath(window.location.pathname.replace(/\/+$/, "").toLowerCase() || "/");
    if (window.location.origin === "https://docs.sglang.io") {
      setRatings((prev) => (prev.available ? prev : { ...prev, available: true }));
    }
    return () => {
      for (const ctrl of ratingInflightRef.current.values()) ctrl.abort();
      ratingInflightRef.current.clear();
      ratingPendingGetRef.current = {};
    };
  }, []);
  const dynamicCommentOnly = isDynamic && isCommentOnlyCommand(renderCommand(cell, sel, env, activeRunMode));
  const recipeId =
    ratingsEnabled && ratingPath && cell && !cell.redirect && !dynamicCommentOnly
      ? `${ratingPath}|${ratingKey(sel)}`
      : null;
  // Fingerprint of the command the reader saw, stored with each vote so votes
  // cast before a recipe fix can be told apart from votes cast after it. It
  // hashes the whole rendered command (env, model, image, flags, PD commands)
  // in the first run mode, with placeholders unfilled and no calculator
  // ratio, so it depends on the recipe alone, not on the reader's inputs.
  const recipeFingerprint = (() => {
    if (!recipeId) return "";
    let h = 0x811c9dc5; // FNV-1a, 32-bit
    const text = renderCommand(cell, sel, {}, runModes[0]);
    for (let i = 0; i < text.length; i++) {
      h ^= text.charCodeAt(i);
      h = Math.imul(h, 0x01000193) >>> 0;
    }
    return h.toString(16).padStart(8, "0");
  })();
  // Cache answers per recipeId with per-recipe monotonic POST revisions so
  // background GETs never cancel or overwrite an in-flight or saved POST vote,
  // while failed POSTs recover counts/vote from any pending or subsequent GET.
  const rating = recipeId ? ratings.cache[recipeId] || null : null;
  const ratingAvailable = ratings.available;
  const ratingBusy = !!(recipeId && ratings.busyById[recipeId]);
  const ratingError = recipeId ? ratings.errorById[recipeId] || null : null;
  const createRatingActions = ({ endpoint, fetchImpl, refs, setRatings }) => {
    const fetchRecipeRating = (id, isPrimary) => {
      if (!id || refs.inflight.current.has(id) || refs.postInFlight.current[id]) return null;
      const ctrl = new AbortController();
      const startRev = refs.rev.current[id] || 0;
      refs.inflight.current.set(id, ctrl);
      return fetchImpl(`${endpoint}?id=${encodeURIComponent(id)}`, { signal: ctrl.signal })
        .then((r) => (r && r.ok ? r.json() : null))
        .then((data) => {
          if ((refs.rev.current[id] || 0) !== startRev) return;
          if (refs.postInFlight.current[id]) {
            if (data) {
              refs.pendingGet.current[id] = { rev: startRev, data };
            }
            return;
          }
          if (data) {
            setRatings((prev) => ({
              ...prev,
              available: true,
              hasSucceeded: true,
              cache: { ...prev.cache, [id]: data },
            }));
          } else if (isPrimary) {
            setRatings((prev) => (prev.hasSucceeded || !prev.available ? prev : { ...prev, available: false }));
          }
        })
        .catch((err) => {
          if (err && err.name === "AbortError") return;
          if ((refs.rev.current[id] || 0) !== startRev || refs.postInFlight.current[id]) return;
          if (isPrimary) {
            setRatings((prev) => (prev.hasSucceeded || !prev.available ? prev : { ...prev, available: false }));
          }
        }) // A down rating service must never break the page.
        .finally(() => {
          if (refs.inflight.current.get(id) === ctrl) {
            refs.inflight.current.delete(id);
          }
        });
    };

    const castVote = (votedId, vote, currentRating, isBusy, fingerprint) => {
      if (!votedId || isBusy || refs.postInFlight.current[votedId]) return null;
      // Clicking the active thumb again withdraws the vote.
      const next = currentRating && currentRating.mine === vote ? "none" : vote;
      const startRev = refs.rev.current[votedId] || 0;
      const expected = currentRating && {
        ...currentRating,
        mine: next === "none" ? null : next,
        up: currentRating.up + (next === "up" ? 1 : 0) - (currentRating.mine === "up" ? 1 : 0),
        down: currentRating.down + (next === "down" ? 1 : 0) - (currentRating.mine === "down" ? 1 : 0),
      };
      refs.postInFlight.current[votedId] = true;
      setRatings((prev) => ({
        ...prev,
        ...(expected ? { cache: { ...prev.cache, [votedId]: expected } } : {}),
        busyById: { ...prev.busyById, [votedId]: true },
        errorById: { ...prev.errorById, [votedId]: null },
      }));
      let failed = false;
      let restoredFromPending = false;
      const applyFailure = () => {
        failed = true;
        const pending = refs.pendingGet.current[votedId];
        delete refs.pendingGet.current[votedId];
        if (pending && pending.rev === startRev && (refs.rev.current[votedId] || 0) === startRev) {
          restoredFromPending = true;
          setRatings((prev) => ({
            ...prev,
            available: true,
            hasSucceeded: true,
            cache: { ...prev.cache, [votedId]: pending.data },
            errorById: { ...prev.errorById, [votedId]: "Could not save vote." },
          }));
        } else {
          setRatings((prev) => ({
            ...prev,
            ...(currentRating ? { cache: { ...prev.cache, [votedId]: currentRating } } : {}),
            errorById: { ...prev.errorById, [votedId]: "Could not save vote." },
          }));
        }
      };
      return fetchImpl(endpoint, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ id: votedId, vote: next, fp: fingerprint }),
      })
        .then((r) => (r && r.ok ? r.json() : null))
        .then((data) => {
          if (data) {
            refs.rev.current[votedId] = (refs.rev.current[votedId] || 0) + 1;
            delete refs.pendingGet.current[votedId];
            setRatings((prev) => ({
              ...prev,
              available: true,
              hasSucceeded: true,
              cache: { ...prev.cache, [votedId]: data },
              errorById: { ...prev.errorById, [votedId]: null },
            }));
          } else {
            applyFailure();
          }
        })
        .catch(() => {
          applyFailure();
        })
        .finally(() => {
          refs.postInFlight.current[votedId] = false;
          setRatings((prev) => ({
            ...prev,
            busyById: { ...prev.busyById, [votedId]: false },
          }));
          if (failed && !restoredFromPending && !currentRating && !refs.inflight.current.has(votedId)) {
            fetchRecipeRating(votedId, true);
          }
        });
    };

    return { fetchRecipeRating, castVote };
  };
  const ratingActions = createRatingActions({
    endpoint: RATINGS_ENDPOINT,
    fetchImpl: (url, init) => fetch(url, init),
    refs: {
      rev: ratingRevRef,
      inflight: ratingInflightRef,
      postInFlight: ratingPostInFlightRef,
      pendingGet: ratingPendingGetRef,
    },
    setRatings,
  });
  const fetchRecipeRating = ratingActions.fetchRecipeRating;
  useEffect(() => {
    if (!recipeId || ratings.cache[recipeId]) return;
    fetchRecipeRating(recipeId, true);
  }, [recipeId]);
  const renderUiIcon = (name, size) => {
    const defaultSizes = { warning: 16, info: 16, book: 13, minus: 13, plus: 13, chevron: 13, "chevrons-up-down": 13, "chevrons-down-up": 13 };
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
    if (name === "bench") {
      return (
        <svg {...svgProps}>
          <path d="M3.9 4.15c0-1.15 1.24-1.85 2.22-1.26l6.16 3.85c.92.57.92 1.95 0 2.52l-6.16 3.85c-.98.59-2.22-.11-2.22-1.26V4.15Z" />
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
    if (name === "info") {
      return (
        <svg {...svgProps}>
          <circle cx="8" cy="8" r="5.25" />
          <path d="M8 7.55v3" />
          <circle cx="8" cy="5.5" r="0.68" fill="currentColor" stroke="none" />
        </svg>
      );
    }
    if (name === "book") {
      return (
        <svg {...svgProps}>
          <path d="M3.25 12.25A1.5 1.5 0 0 1 4.75 10.75h8" />
          <path d="M4.75 2.5h8v11h-8a1.5 1.5 0 0 1-1.5-1.5v-8a1.5 1.5 0 0 1 1.5-1.5Z" />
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
    if (name === "minus") {
      return (
        <svg {...svgProps}>
          <path d="M3.5 8h9" />
        </svg>
      );
    }
    if (name === "plus") {
      return (
        <svg {...svgProps}>
          <path d="M8 3.5v9" />
          <path d="M3.5 8h9" />
        </svg>
      );
    }
    if (name === "chevrons-up-down") {
      return (
        <svg {...svgProps}>
          <path d="M5.2 5.75 8 2.95l2.8 2.8" />
          <path d="M5.2 10.25 8 13.05l2.8-2.8" />
        </svg>
      );
    }
    if (name === "chevrons-down-up") {
      return (
        <svg {...svgProps}>
          <path d="M5.2 3.15 8 6.15l2.8-3" />
          <path d="M5.2 12.85 8 9.85l2.8 3" />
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

  const scrollBehavior = () => (
    typeof window !== "undefined"
    && typeof window.matchMedia === "function"
    && window.matchMedia("(prefers-reduced-motion: reduce)").matches
      ? "instant"
      : "smooth"
  );

  const renderCopyLabel = (copyState) => {
    const isCopied = copyState === true || copyState === "copied";
    const isFailed = copyState === "failed";
    return (
      <span style={s.copyLabelStack}>
        <span style={{ ...s.copyLabelItem, visibility: (isCopied || isFailed) ? "hidden" : "visible" }} aria-hidden={isCopied || isFailed}>
          {renderUiIcon("copy")}
          <span>Copy</span>
        </span>
        <span style={{ ...s.copyLabelItem, visibility: isCopied ? "visible" : "hidden" }} aria-hidden={!isCopied}>
          {renderUiIcon("check")}
          <span>Copied</span>
        </span>
        {isFailed && (
          <span style={{ ...s.copyLabelItem, color: "var(--sg-err-ink)" }}>
            {renderUiIcon("warning", 14)}
            <span>Failed</span>
          </span>
        )}
      </span>
    );
  };

  const castVote = (vote) => ratingActions.castVote(recipeId, vote, rating, ratingBusy, recipeFingerprint);
  // This card owns rating state and requests. The Playground mirrors the row
  // from this broadcast and sends its votes back here, so both cards agree.
  const playgroundVoteRef = useRef(null);
  playgroundVoteRef.current = (id, vote) => (id && id === recipeId ? castVote(vote) : null);
  useEffect(() => {
    const onVote = (e) => {
      const { recipeId: id, vote } = (e && e.detail) || {};
      if (vote === "up" || vote === "down") playgroundVoteRef.current(id, vote);
    };
    window.addEventListener("sglang-recipe-rating-vote", onVote);
    return () => {
      window.removeEventListener("sglang-recipe-rating-vote", onVote);
      window.__sglangRecipeRating = null;
    };
  }, []);
  useEffect(() => {
    const detail = {
      recipeId,
      recipeFingerprint,
      rating,
      available: ratingAvailable,
      busy: ratingBusy,
      error: ratingError,
    };
    window.__sglangRecipeRating = detail;
    window.dispatchEvent(new CustomEvent("sglang-recipe-rating-updated", { detail }));
  }, [recipeId, recipeFingerprint, rating, ratingAvailable, ratingBusy, ratingError]);

  // Pin the calculator-computed ratio into the rendered command (before the
  // host/port tail); cells themselves stay ratio-free. Cells sizing the pool
  // with --max-mamba-cache-size opt out.
  const cellWithRatio = (() => {
    if (!cell || !mambaRatio) return cell;
    if (cell.flags.some((f) =>
      f.startsWith("--mamba-full-memory-ratio") || f.startsWith("--max-mamba-cache-size"))) return cell;
    const flags = [...cell.flags];
    const line = `--mamba-full-memory-ratio ${mambaRatio}`;
    const i = flags.findIndex((f) => f.startsWith("--host"));
    if (i >= 0) flags.splice(i, 0, line);
    else flags.push(line);
    return { ...cell, flags };
  })();
  const commandEnv = commandBuilder
    ? {
        ...env,
        NODE_RANK: String(builderNodeRank),
        NODE0_IP: builderHeadAddress || "<head-node-ip>",
      }
    : env;
  const command = renderCommand(cellWithRatio, sel, commandEnv, activeRunMode);
  // Broadcast the recipe for the Community notes section (_community.jsx): the
  // selection as note tags (the dims the recipe key uses) and the command with
  // placeholders unfilled, so a note never carries the reader's own values.
  const recipeTags = (() => {
    if (!cell || commandBuilder) return {};
    const out = {};
    for (const kv of ratingKey(sel).split("&")) {
      const [k, v] = kv.split("=");
      if (/^[A-Za-z0-9_]{1,40}$/.test(k) && /^[A-Za-z0-9_.+-]{1,60}$/.test(v || "")) out[k] = v;
    }
    return out;
  })();
  const recipeCommand = cell && !cell.redirect ? renderCommand(cellWithRatio, sel, {}, activeRunMode) : "";
  const recipeTagsKey = JSON.stringify(recipeTags);
  useEffect(() => {
    const detail = { tags: recipeTags, command: recipeCommand };
    window.__sglangDeployRecipe = detail;
    window.dispatchEvent(new CustomEvent("sglang-deploy-recipe", { detail }));
  }, [recipeTagsKey, recipeCommand]);
  // Speculative-decoding hint on the EFFECTIVE flags — speculation can arrive via
  // the Spec Decode overlay as well as the cell. SGLang resets
  // --max-running-requests to 48–128 when spec is on and it's unset; see
  // _default_speculative_max_running_requests in arg_groups/speculative_hook.py.
  const isCommentOnlyCmd = isDynamic && isCommentOnlyCommand(command);
  const effFlags = isCommentOnlyCmd
    ? []
    : isDynamic
      ? extractCommandFlags(command)
      : (cell ? overlayCompose(cell.flags, sel) : []);
  const specAlgoFlag = effFlags.find(
    (f) => f.split(/[\s=]/)[0] === "--speculative-algorithm");
  const specMrrFlag = effFlags.find(
    (f) => f.split(/[\s=]/)[0] === "--max-running-requests");
  // Two cases, both worth surfacing when speculation is on:
  //   mtpHint       — the flag is MISSING, so SGLang silently caps it (a hazard)
  //   specPinnedHint— the recipe PINS it, which is safe but is a fixed number the
  //                   reader still has to match to their own concurrency
  const mtpHint = !!specAlgoFlag && !specMrrFlag;
  const specPinnedHint = !!specAlgoFlag && !!specMrrFlag;
  const specMrrValue = specMrrFlag
    ? (specMrrFlag.split(/[\s=]/).filter(Boolean)[1] || "")
    : "";
  const specDefaultMrr = config.specDefaultMaxRunningRequests ?? "48–128 (by GPU memory and draft length)";
  // Name the algorithm in the banner rather than hardcoding "MTP" — the same reset
  // applies to DSpark and friends, and a DSpark user reading "(MTP)" would be
  // misled. The cookbook calls the EAGLE-based path MTP, so keep that mapping.
  const SPEC_ALGO_LABEL = {
    EAGLE: "MTP", EAGLE3: "MTP", FROZEN_KV_MTP: "MTP", NEXTN: "MTP",
    DSPARK: "DSpark", DFLASH: "DFlash", NGRAM: "N-gram",
    STANDALONE: "standalone draft",
  };
  const specAlgoName = (() => {
    if (!specAlgoFlag) return "MTP";
    const v = specAlgoFlag.split(/[\s=]/).filter(Boolean)[1] || "";
    return SPEC_ALGO_LABEL[v.toUpperCase()] || v || "MTP";
  })();
  // cell.warn may embed [label](#anchor), [label](https://...), and `code` spans.
  // Anchor links render as scrollIntoView buttons so the selection hash is preserved.
  const renderWarn = (text) => {
    const out = [];
    const re = /\[([^\]]+)\]\((#[^)]+|https:\/\/[^)]+)\)|\x60([^\x60]+)\x60/g;
    const linkStyle = {
      color: "var(--sg-link)",
      fontWeight: 600,
      textDecoration: "underline",
      textUnderlineOffset: "0.34em",
      textDecorationThickness: "1px",
      textDecorationSkipInk: "none",
    };
    let last = 0;
    for (let m; (m = re.exec(text)); last = m.index + m[0].length) {
      if (m.index > last) out.push(text.slice(last, m.index));
      if (m[3] !== undefined) {
        out.push(<code key={m.index}>{m[3]}</code>);
      } else if (m[2].startsWith("#")) {
        const anchor = m[2].slice(1);
        out.push(
          <button
            key={m.index}
            type="button"
            onClick={() => {
              const el = document.getElementById(anchor);
              if (el) el.scrollIntoView({ behavior: scrollBehavior(), block: "start" });
            }}
            style={{
              font: "inherit",
              ...linkStyle,
              background: "transparent",
              border: "none",
              padding: 0,
              cursor: "pointer",
            }}
          >
            {m[1]}
          </button>
        );
      } else {
        out.push(
          <a
            key={m.index}
            href={m[2]}
            target="_blank"
            rel="noopener noreferrer"
            style={linkStyle}
          >
            {m[1]}
          </a>
        );
      }
    }
    if (last < text.length) out.push(text.slice(last));
    return out;
  };
  const modelName = resolveModelName(sel);
  const curlTemplate =
    typeof config.curl === "function" ? config.curl(sel, cell) : config.curl;
  const curlText = interpolate(curlTemplate || "",
    cell && cell.pd && cell.router ? { ...env, CURL_PORT: String(cell.router.port) } : env, modelName);
  const hwGroups = buildHardwareGroups();
  const benchEntry = benchmarks && !benchmarks.kind ? findBenchmark(benchmarks, sel) : null;

  // Overlay dims have no cells to constrain them, so an option is selectable
  // unless it says otherwise; only match dims get the grey-out scan.
  const isOverlayDim = (dim) => overlayDimSpecs.some((d) => d.id === dim);
  const findOption = (dim, value) => {
    if (dim === "hw") {
      for (const g of hwGroups) {
        const hit = g.items.find((o) => o.id === value);
        if (hit) return hit;
      }
      return null;
    }
    const spec = [...matchDimSpecs, ...overlayDimSpecs].find((d) => d.id === dim);
    if (!spec) return null;
    const opts = isDynamic ? resolveDimOptions(spec, sel) : (spec.options || []);
    return opts.find((o) => o.id === value);
  };
  const isEnabled = (dim, value) => {
    const opt = findOption(dim, value);
    if (opt && optionDisabled(opt, sel)) return false;
    if (isDynamic) return true;
    if (commandBuilder && dim === "hw") return true;
    return isOverlayDim(dim) || isOptionAvailable(config.cells || [], sel, dim, value);
  };

  // Switching a match dim can hide the option a dependent row currently holds
  // (Strategy's option set differs per PD mode). Re-seat any overlay/match pick
  // that just became invisible onto the first visible option of its row.
  const reseatHiddenPicks = (next) => {
    let out = next;
    for (const spec of [...matchDimSpecs, ...overlayDimSpecs]) {
      const opts = visibleOptions(spec, out).filter((o) => !optionDisabled(o, out));
      if (!opts.length) continue;
      if (!opts.some((o) => o.id === out[spec.id])) {
        out = { ...out, [spec.id]: opts[0].id };
      }
    }
    return out;
  };

  // Prefetch 1-click reachable sibling ratings once the initial rating GET
  // succeeds so switching strategies or hardware renders live counts at 0ms.
  useEffect(() => {
    if (!ratingsEnabled || !ratingPath || !ratings.hasSucceeded || !recipeId) return;
    const siblingIds = [];
    const seen = new Set([recipeId]);
    const enqueue = (nextSel) => {
      if (isDynamic) {
        if (isCommentOnlyCommand(config.resolveCommand(nextSel))) return;
      } else {
        const c = findCell(config.cells || [], nextSel);
        if (!c || c.redirect) return;
      }
      const id = `${ratingPath}|${ratingKey(nextSel)}`;
      if (seen.has(id) || ratings.cache[id] || ratingInflightRef.current.has(id) || ratingPostInFlightRef.current[id]) return;
      seen.add(id);
      siblingIds.push(id);
    };
    for (const spec of [...matchDimSpecs, ...overlayDimSpecs]) {
      if (isDynamic) {
        if (spec.kind === "text" || !dynamicDimVisible(spec, sel)) continue;
        const opts = resolveDimOptions(spec, sel);
        if (spec.kind === "multi") {
          const cur = Array.isArray(sel[spec.id]) ? sel[spec.id] : [];
          for (const opt of opts) {
            if (opt.required || optionDisabled(opt, sel)) continue;
            const nextList = cur.includes(opt.id)
              ? cur.filter((id) => id !== opt.id)
              : [...cur, opt.id];
            enqueue(normalizeDynamicSelection(sel, spec.id, nextList));
          }
        } else {
          for (const opt of opts) {
            if (opt.id === sel[spec.id] || optionDisabled(opt, sel)) continue;
            enqueue(normalizeDynamicSelection(sel, spec.id, opt.id));
          }
        }
        continue;
      }
      if (!rowVisible(spec, sel)) continue;
      for (const opt of visibleOptions(spec, sel)) {
        if (opt.id === sel[spec.id] || !isEnabled(spec.id, opt.id)) continue;
        const nextSel = reseatHiddenPicks(
          isOverlayDim(spec.id)
            ? { ...sel, [spec.id]: opt.id }
            : snapToValidCell(config.cells || [], sel, spec.id, opt.id),
        );
        enqueue(nextSel);
      }
    }
    for (const g of hwGroups) {
      for (const item of g.items) {
        if (item.id === sel.hw || !isEnabled("hw", item.id)) continue;
        enqueue(
          isDynamic
            ? normalizeDynamicSelection(sel, "hw", item.id)
            : reseatHiddenPicks(snapToValidCell(config.cells || [], sel, "hw", item.id)),
        );
      }
    }
    if (!siblingIds.length) return;
    let cursor = 0;
    const workers = Array.from({ length: Math.min(4, siblingIds.length) }, async () => {
      while (cursor < siblingIds.length) {
        const nextId = siblingIds[cursor++];
        const p = fetchRecipeRating(nextId, false);
        if (p) await p;
      }
    });
    void Promise.all(workers);
  }, [ratingsEnabled, ratingPath, ratings.hasSucceeded, recipeId]);

  const recommendedBuilderRecipe = (hw, selection) => {
    // Model-specific recommendations can preserve the selected capacity and
    // workload. Hardware switches still use the platform default below.
    if (selection && typeof commandBuilder.resource?.recommendedRecipe === "function") {
      return commandBuilder.resource.recommendedRecipe(selection);
    }
    const recipes = commandBuilder.resource?.verifiedRecipes || [];
    return recipes.find((entry) => entry.hw === hw && entry.default)
      || recipes.find((entry) => entry.hw === hw);
  };

  const handleSelect = (dim, value) => {
    if (commandBuilder) {
      setSel((prev) => {
        if (prev[dim] === value) return prev;
        let next = { ...prev, [dim]: value };
        if (dim === "hw") {
          const currentRecipe = recommendedBuilderRecipe(prev.hw);
          const nextRecipe = recommendedBuilderRecipe(value);
          const gpuBounds = commandBuilder.resource?.limits?.gpus_per_node;
          const fixedGpuCount = typeof gpuBounds?.disabledWhen === "function"
            && gpuBounds.disabledWhen(next);
          const previousFixedGpuCount = typeof gpuBounds?.disabledWhen === "function"
            && gpuBounds.disabledWhen(prev);
          const resourcesFollowPlatformDefault = fixedGpuCount || previousFixedGpuCount || (!!currentRecipe
            && Number(prev.nodes) === Number(currentRecipe.nodes)
            && Number(prev.gpus_per_node) === Number(currentRecipe.gpus_per_node));
          next = {
            ...next,
            ...Object.fromEntries(resourcesFollowPlatformDefault && nextRecipe
              ? overlayDimSpecs
                .filter((spec) => spec.scope === "serve" && nextRecipe[spec.id] !== undefined)
                .map((spec) => [spec.id, nextRecipe[spec.id]])
              : []),
            nodes: resourcesFollowPlatformDefault
              ? (nextRecipe?.nodes ?? next.nodes)
              : next.nodes,
            gpus_per_node: (() => {
              const bounds = commandBuilder.resource?.limits?.gpus_per_node;
              if (typeof bounds?.disabledWhen === "function" && bounds.disabledWhen(next)) {
                return bounds.disabledValue ?? 0;
              }
              return resourcesFollowPlatformDefault
                ? (nextRecipe?.gpus_per_node ?? next.gpus_per_node)
                : next.gpus_per_node;
            })(),
            topology_mode: "auto",
            tp_size: resourcesFollowPlatformDefault
              ? (nextRecipe?.tp_size ?? 1)
              : next.tp_size,
            ulysses_degree: resourcesFollowPlatformDefault
              ? (nextRecipe?.ulysses_degree ?? 1)
              : next.ulysses_degree,
            ring_degree: resourcesFollowPlatformDefault
              ? (nextRecipe?.ring_degree ?? 1)
              : next.ring_degree,
            ...(supportsKvGather
              ? {
                  kv_gather_degree: resourcesFollowPlatformDefault
                    ? (nextRecipe?.kv_gather_degree ?? 1)
                    : next.kv_gather_degree,
                }
              : {}),
            // Placement and encoder are per-hardware recipe facts just like
            // the resource shape: keeping the previous card's picks produces
            // a command the new card cannot run (e.g. a resident 61.7 GB DiT
            // on a single consumer GPU) shown as "unverified".
            placement: resourcesFollowPlatformDefault
              ? (nextRecipe?.placement || "auto")
              : next.placement,
            encoder: resourcesFollowPlatformDefault
              ? (nextRecipe?.encoder || "auto")
              : next.encoder,
          };
        }
        return reseatHiddenPicks(normalizeBuilderSelection(next));
      });
      return;
    }
    if (isDynamic) {
      setSel((prev) => normalizeDynamicSelection(prev, dim, value));
      return;
    }
    setSel((prev) =>
      reseatHiddenPicks(
        isOverlayDim(dim)
          ? { ...prev, [dim]: value }
          : snapToValidCell(config.cells, prev, dim, value),
      ),
    );
  };
  const handleMultiToggle = (dim, itemId) => {
    setSel((prev) => {
      const cur = Array.isArray(prev[dim]) ? prev[dim] : [];
      const nextList = cur.includes(itemId)
        ? cur.filter((id) => id !== itemId)
        : [...cur, itemId];
      return normalizeDynamicSelection(prev, dim, nextList);
    });
  };
  const handleTextChange = (dim, value) => {
    setSel((prev) => ({ ...prev, [dim]: value }));
  };

  const commitBuilderNumber = (event, currentValue, bounds, commit) => {
    const raw = event.currentTarget.value.trim();
    const parsed = event.currentTarget.valueAsNumber;
    if (raw === "" || !Number.isInteger(parsed)) {
      event.currentTarget.value = String(currentValue);
      return;
    }
    const value = Math.min(bounds.max, Math.max(bounds.min, parsed));
    event.currentTarget.value = String(value);
    if (value !== Number(currentValue)) commit(value);
  };

  // Draws a rolling copy of a number over its input. Only a pointer press on
  // plus or minus arms it; typing, keyboard activation, and resets stay instant.
  const armRoll = (event, identity, trend) => {
    rollIntentRef.current = event.detail > 0 ? { identity, trend } : null;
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
    if (prev === undefined || !trend || scrollBehavior() === "instant") {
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
    // Reading layout gives a new strip a starting frame before transitioning.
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

  const renderBuilderNumberInput = ({ identity, value, min, max, label, disabled, className, onCommit }) => (
    <input
      key={identity}
      className={className}
      ref={(el) => {
        if (!el) return;
        const canonical = `${value}|${min}|${max}|${disabled ? 1 : 0}`;
        const changedExternally = el.dataset.canonical !== canonical;
        el.dataset.canonical = canonical;
        if (changedExternally || document.activeElement !== el) {
          const next = String(value);
          if (el.value !== next) el.value = next;
        }
      }}
      type="number"
      inputMode="numeric"
      disabled={disabled}
      min={min}
      max={max}
      step="1"
      defaultValue={value}
      aria-label={label}
      onFocus={(event) => event.currentTarget.select()}
      onMouseUp={(event) => event.preventDefault()}
      onBlur={(event) => commitBuilderNumber(
        event,
        value,
        { min, max },
        onCommit,
      )}
      onKeyDown={(event) => {
        if (event.key === "Escape") {
          event.preventDefault();
          event.currentTarget.value = String(value);
          event.currentTarget.blur();
        } else if (event.key === "Enter") {
          event.currentTarget.blur();
        }
      }}
    />
  );

  const validResourceValues = (key, selection) => {
    if (!commandBuilder) return [];
    const bounds = commandBuilder.resource?.limits?.[key] || { min: 1, max: 1 };
    if (typeof bounds.disabledWhen === "function" && bounds.disabledWhen(selection)) {
      return [Number(bounds.disabledValue ?? selection[key] ?? bounds.min ?? 1)];
    }
    const declared = typeof bounds.allowedValues === "function"
      ? bounds.allowedValues(selection)
      : (bounds.allowedValues || []);
    const candidates = declared.length
      ? declared
      : Array.from(
          { length: Math.max(0, Number(bounds.max) - Number(bounds.min) + 1) },
          (_, i) => Number(bounds.min) + i,
        );
    const valid = candidates.filter((v) => {
      const next = normalizeBuilderSelection({ ...selection, [key]: v, topology_mode: "auto" });
      return !(commandBuilder.resolveDeployment(next)?.builder?.errors || []).length;
    });
    return valid.length ? valid : candidates;
  };

  const updateBuilderResource = (key, delta) => {
    if (!commandBuilder) return;
    const bounds = commandBuilder.resource?.limits?.[key] || { min: 1, max: 8 };
    setSel((prev) => {
      if (typeof bounds.disabledWhen === "function" && bounds.disabledWhen(prev)) return prev;
      const values = validResourceValues(key, prev);
      const current = Number(prev[key]);
      let idx = values.indexOf(current);
      if (idx < 0) {
        idx = delta > 0
          ? values.findIndex((v) => v > current)
          : values.findLastIndex((v) => v < current);
        const value = idx >= 0 ? values[idx] : (delta > 0 ? values[values.length - 1] : values[0]);
        return normalizeBuilderSelection({ ...prev, [key]: value, topology_mode: "auto" });
      }
      const nextIdx = Math.max(0, Math.min(values.length - 1, idx + delta));
      return normalizeBuilderSelection({ ...prev, [key]: values[nextIdx], topology_mode: "auto" });
    });
  };

  const setBuilderResource = (key, rawValue) => {
    if (!commandBuilder) return;
    const value = Number.parseInt(rawValue, 10);
    if (!Number.isFinite(value)) return;
    const bounds = commandBuilder.resource?.limits?.[key] || { min: 1, max: 8 };
    setSel((prev) => {
      if (typeof bounds.disabledWhen === "function" && bounds.disabledWhen(prev)) return prev;
      const values = validResourceValues(key, prev);
      const bounded = Math.min(bounds.max, Math.max(bounds.min, value));
      return normalizeBuilderSelection({
        ...prev,
        [key]: values.length
          ? values.reduce((closest, candidate) =>
              Math.abs(candidate - bounded) < Math.abs(closest - bounded) ? candidate : closest,
            values[0])
          : bounded,
        topology_mode: "auto",
      });
    });
  };

  const editBuilderTopology = (key, value) => {
    if (!commandBuilder) return;
    setSel((prev) => normalizeBuilderSelection(applyBuilderTopologyEdit(prev, key, value)));
  };

  const writeClipboard = async (text) => {
    if (!text) return false;
    if (typeof navigator !== "undefined" && navigator.clipboard && typeof navigator.clipboard.writeText === "function" && window.isSecureContext) {
      try {
        await navigator.clipboard.writeText(text);
        return true;
      } catch {
        // Fall through to legacy textarea copy.
      }
    }
    let ta = null;
    const prevFocus = typeof document !== "undefined" ? document.activeElement : null;
    try {
      const activeDialog = typeof document.querySelector === "function" ? document.querySelector("dialog[open]") : null;
      const mount = activeDialog || document.body;
      if (!mount) return false;
      ta = document.createElement("textarea");
      ta.value = text;
      ta.setAttribute("readonly", "");
      ta.style.position = "fixed";
      ta.style.top = "-1000px";
      ta.style.left = "-1000px";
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
  }, [command]);
  useEffect(() => {
    if (curlCopyTimerRef.current) clearTimeout(curlCopyTimerRef.current);
    setCurlCopied(false);
  }, [curlText]);
  const handleCopy = async () => {
    const ok = await writeClipboard(command);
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
  // `key` identifies which Reproduce-modal block flashed "✓ Copied" or failed.
  const copyBench = async (key, text) => {
    const ok = await writeClipboard(text);
    if (benchCopyTimerRef.current) clearTimeout(benchCopyTimerRef.current);
    setBenchCopied(ok ? key : `${key}:failed`);
    benchCopyTimerRef.current = setTimeout(() => setBenchCopied(null), 1400);
  };

  // Group placeholders by `target` for the Env modal.
  const placeholderGroups = (() => {
    const out = { command: [], curl: [] };
    for (const [key, meta] of Object.entries(config.placeholders || {})) {
      if (typeof meta.showWhen === "function" && !meta.showWhen(sel)) continue;
      (out[meta.target] || (out[meta.target] = [])).push({ key, ...meta });
    }
    return out;
  })();

  // ==== 6. JSX render ====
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

  const describeCurlFooter = (template, text, routedPort) => {
    const raw = String(template || "");
    const usesHost = /\{\{CURL_HOST\}\}/.test(raw);
    const portVarMatch = raw.match(/\{\{(CURL_DECODE_PORT|CURL_PORT|ASCEND_1214_PORT)\}\}/);
    const portVar = portVarMatch ? portVarMatch[1] : null;
    if (usesHost && portVar && (routedPort == null || portVar !== "CURL_PORT")) {
      return { kind: "host-and-port", portVar };
    }
    if (usesHost && portVar === "CURL_PORT" && routedPort != null) {
      return { kind: "host-routed", port: String(routedPort) };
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
  const routedCurlPort = cell && cell.pd && cell.router ? cell.router.port : null;
  const curlFooterInfo = describeCurlFooter(curlTemplate, curlText, routedCurlPort);

  const renderAutoParenthetical = (text) => {
    if (typeof text !== "string") return text;
    const normalized = text.replace(/\s*\u00b7\s*/g, ", ");
    const parts = normalized.split(/(\([^)]{1,28}\))/g);
    if (parts.length === 1) return normalized;
    return parts.map((part, i) =>
      part.startsWith("(") && part.endsWith(")")
        ? <span key={i} style={{ display: "inline-block", whiteSpace: "nowrap", maxWidth: "100%" }}>{part}</span>
        : part
    );
  };

  const renderButton = (item, dim, selectedId, stacked = false) => {
    const checked = selectedId === item.id;
    const disabled = !isEnabled(dim, item.id);
    const rawReason = item.disableReason ?? item.disabledReason;
    const disableReason = disabled && rawReason !== false
      ? (typeof rawReason === "function"
          ? rawReason(sel)
          : rawReason) || "Not supported for the current selection"
      : "";
    const baseStyle = stacked ? s.stackedChoiceBase : s.hwChoiceBase;
    return (
      <label
        key={item.id}
        className="sg-command-visualizer-choice"
        role="radio"
        aria-checked={checked}
        aria-disabled={disabled}
        tabIndex={disabled ? -1 : (checked ? 0 : -1)}
        style={{
          ...baseStyle,
          ...(checked ? s.checked : {}),
          ...(disabled ? (checked ? { cursor: "default" } : s.disabled) : {}),
        }}
        title={disabled && !checked ? disableReason : ""}
        onClick={(e) => {
          if (disabled) {
            e.preventDefault();
            if (!checked && disableReason) flashBlockedNote(dim, disableReason);
            return;
          }
          handleSelect(dim, item.id);
        }}
        onKeyDown={(e) => {
          if (disabled) return;
          if (e.key === "ArrowRight" || e.key === "ArrowDown" || e.key === "ArrowLeft" || e.key === "ArrowUp") {
            const scope = e.currentTarget.closest('[role="radiogroup"]');
            if (!scope) return;
            const radios = [...scope.querySelectorAll('[role="radio"][aria-disabled="false"]')];
            const pos = radios.indexOf(e.currentTarget);
            if (pos < 0 || radios.length < 2) return;
            e.preventDefault();
            const delta = (e.key === "ArrowRight" || e.key === "ArrowDown") ? 1 : -1;
            const target = radios[(pos + delta + radios.length) % radios.length];
            if (target) {
              target.focus();
              target.click();
            }
            return;
          }
          if (e.key !== "Enter" && e.key !== " ") return;
          e.preventDefault();
          handleSelect(dim, item.id);
        }}
      >
        <input type="radio" checked={checked} disabled={disabled} readOnly style={{ display: "none" }} />
        <span>{typeof item.label === "string" ? item.label.replace(/\s*\u00b7\s*/g, ", ") : item.label}</span>
        {item.subtitle && (
          <small style={{ ...s.hwSubtitle, ...(checked ? { color: "#ffffff" } : {}) }}>
            {renderAutoParenthetical(item.subtitle)}
          </small>
        )}
      </label>
    );
  };

  const renderMultiChip = (item, dim, selectedIds) => {
    if (item.required) {
      return (
        <span
          key={item.id}
          style={s.fixedChoicePill}
          data-fixed="true"
          title="Always enabled"
        >
          <span style={s.fixedChoiceDot} aria-hidden="true" />
          <span>{typeof item.label === "string" ? item.label.replace(/\s*\u00b7\s*/g, ", ") : item.label}</span>
          {item.subtitle && (
            <small style={s.hwSubtitle}>{renderAutoParenthetical(item.subtitle)}</small>
          )}
        </span>
      );
    }
    const checked = selectedIds.includes(item.id);
    const disabled = optionDisabled(item, sel);
    const rawReason = item.disableReason ?? item.disabledReason;
    const disableReason = disabled
      ? (typeof rawReason === "function" ? rawReason(sel) : rawReason) || "Not supported for the current selection"
      : "";
    return (
      <button
        key={item.id}
        type="button"
        className="sg-command-visualizer-choice sg-multi-chip"
        aria-pressed={checked}
        aria-disabled={disabled}
        style={{
          ...s.multiChipBase,
          ...(checked ? s.checked : {}),
          ...(disabled ? s.disabled : {}),
        }}
        title={disableReason}
        onClick={(e) => {
          if (disabled) {
            e.preventDefault();
            flashBlockedNote(dim, disableReason);
            return;
          }
          handleMultiToggle(dim, item.id);
        }}
      >
        <span
          className="sg-multi-chip-icon"
          aria-hidden="true"
          style={{ display: "inline-flex", alignItems: "center", opacity: checked ? 1 : 0.65 }}
        >
          {renderUiIcon(checked ? "check" : "plus", 12)}
        </span>
        <span>{typeof item.label === "string" ? item.label.replace(/\s*\u00b7\s*/g, ", ") : item.label}</span>
        {item.subtitle && (
          <small style={{ ...s.hwSubtitle, ...(checked ? { color: "rgba(255,255,255,0.88)" } : {}) }}>
            {renderAutoParenthetical(item.subtitle)}
          </small>
        )}
      </button>
    );
  };

  const visibleSelectorDims = isDynamic
    ? matchDimSpecs.filter((d) => dynamicDimVisible(d, sel))
    : [
        ...matchDimSpecs.filter((d) => rowVisible(d, sel)),
        ...overlayDimSpecs.filter((d) => rowVisible(d, sel)),
      ];

  if (commandBuilder) {
    const scopedDims = (scope) => overlayDimSpecs.filter((dim) => {
      if ((dim.scope || "base") !== scope) return false;
      if (dim.kind === "number") {
        return typeof dim.showWhen !== "function" || dim.showWhen(sel);
      }
      return rowVisible(dim, sel);
    });
    const baseDims = scopedDims("base");
    const serveDims = scopedDims("serve");
    const requestDims = scopedDims("request");
    const errors = builderMeta.errors || [];
    const warnings = builderMeta.warnings || [];
    const invalid = errors.length > 0;
    const totalGpus = Number(sel.nodes) * Number(sel.gpus_per_node);
    const topology = builderMeta.topology || {};
    const verification = builderMeta.verification || {};
    const scopeIsVerified = (scope) => scopedDims(scope).every((dim) => {
      const option = (dim.options || []).find((entry) => entry.id === sel[dim.id]);
      // A pick whose soft predicate is active is outside the verified matrix,
      // so the scope badge must not keep reading Verified.
      if (option && optionSoft(option, sel)) return false;
      const predicate = option?.verifiedWhen ?? dim.verifiedWhen;
      return typeof predicate === "function" ? !!predicate(sel) : predicate !== false;
    });
    const serveStatus = invalid
      ? "error"
      : (scopeIsVerified("serve") ? (verification.serve || verifyStatus) : "unverified");
    const requestStatus = invalid
      ? "error"
      : (scopeIsVerified("request") ? (verification.request || verifyStatus) : "unverified");
    const selectedOption = (dim) => (dim.options || []).find((option) => option.id === sel[dim.id]);
    const hardwareLabel = hwGroups.flatMap((group) => group.items)
      .find((hardware) => hardware.id === sel.hw)?.label || sel.hw.toUpperCase();
    const selectedHwDesc = hwGroups.flatMap((g) => g.items).find((item) => item.id === sel.hw)?.description || "";
    const recommendedRecipe = recommendedBuilderRecipe(sel.hw, sel);
    const recommendedIsVerified = !!recommendedRecipe && !recommendedRecipe.unverified
      && (typeof recommendedRecipe.verifiedWhen !== "function" || recommendedRecipe.verifiedWhen(sel));
    const recommendedInUse = !!recommendedRecipe
      && (!recommendedIsVerified || serveStatus === "verified")
      && Number(sel.nodes) === recommendedRecipe.nodes
      && Number(sel.gpus_per_node) === recommendedRecipe.gpus_per_node
      && sel.topology_mode === "auto"
      && serveDims.every((dim) => {
        if (typeof dim.showWhen === "function" && !dim.showWhen(sel)) return true;
        const expected = recommendedRecipe[dim.id] ?? dim.default;
        return expected === undefined
          || String(sel[dim.id]) === String(expected)
          || (sel[dim.id] === "auto" && (dim.id === "placement" || dim.default === "auto"));
      });
    const recGpus = recommendedRecipe
      ? Number(recommendedRecipe.nodes) * Number(recommendedRecipe.gpus_per_node)
      : 0;

    const restoreRecommendedRecipe = () => {
      if (!recommendedRecipe) return;
      setSel((prev) => reseatHiddenPicks(normalizeBuilderSelection({
        ...prev,
        ...Object.fromEntries(serveDims
          .map((dim) => [dim.id, recommendedRecipe[dim.id] ?? dim.default ?? dim.options?.[0]?.id])),
        nodes: recommendedRecipe.nodes,
        gpus_per_node: recommendedRecipe.gpus_per_node,
        topology_mode: "auto",
        tp_size: recommendedRecipe.tp_size,
        ulysses_degree: recommendedRecipe.ulysses_degree,
        ring_degree: recommendedRecipe.ring_degree,
        ...(supportsKvGather
          ? { kv_gather_degree: recommendedRecipe.kv_gather_degree ?? 1 }
          : {}),
        ...(serveDims.some((dim) => dim.id === "placement")
          ? { placement: recommendedRecipe.placement || "auto" }
          : {}),
      })));
    };

    const cleanBuilderText = (text) => (typeof text === "string" ? text.replace(/\s*\u00b7\s*/g, ", ") : text);

    const validNodes = validResourceValues("nodes", sel);
    const validGpus = validResourceValues("gpus_per_node", sel);
    const showNodesStepper = validNodes.length > 1;
    const showGpusStepper = validGpus.length > 1;
    const hasResourceControls = showNodesStepper || showGpusStepper;
    const activeFactors = [
      Number(topology.tp_size) > 1 && `TP ${topology.tp_size}`,
      Number(topology.ulysses_degree) > 1 && `Ulysses ${topology.ulysses_degree}`,
      Number(topology.ring_degree) > 1 && `Ring ${topology.ring_degree}`,
      Number(topology.kv_gather_degree) > 1 && `K/V gather ${topology.kv_gather_degree}`,
    ].filter(Boolean);
    const activeTopoText = activeFactors.join(", ");
    const deviceLabel = config.hardware?.find((hw) => hw.id === sel.hw)?.vendor === "npu" ? "NPU" : "GPU";
    const fixedResourceLabel = [
      `${totalGpus} ${deviceLabel}${totalGpus === 1 ? "" : "s"}`,
      ...activeFactors,
    ].join(", ");
    const showTopologyToggle = hasResourceControls || totalGpus > 1;
    const topoPanelId = `${DEPLOYMENT_COMPONENT_ID}-topo-panel`;
    const serverPanelId = `${DEPLOYMENT_COMPONENT_ID}-server-options`;

    const renderResourceStepper = (key, label, validValues) => {
      const bounds = commandBuilder.resource?.limits?.[key] || { min: 1, max: 8 };
      const disabled = typeof bounds.disabledWhen === "function" && bounds.disabledWhen(sel);
      const current = Number(sel[key]);
      const minValid = validValues.length ? validValues[0] : bounds.min;
      const maxValid = validValues.length ? validValues[validValues.length - 1] : bounds.max;
      const identity = `resource-${key}`;
      return (
        <div className="sg-dep-stepper-field">
          <span className="sg-dep-stepper-label">{label}</span>
          <div className="sg-dep-stepper" role="group" aria-label={label}>
            <button
              type="button"
              aria-label={`Decrease ${label}`}
              disabled={disabled || current <= minValid}
              onClick={(event) => {
                armRoll(event, identity, -1);
                updateBuilderResource(key, -1);
              }}
            >{renderUiIcon("minus", 11)}</button>
            {renderBuilderNumberInput({
              identity,
              value: sel[key],
              min: minValid,
              max: maxValid,
              label,
              disabled,
              onCommit: (value) => setBuilderResource(key, value),
            })}
            <i
              className="sg-num-roll"
              aria-hidden="true"
              ref={(el) => paintRoll(el, identity, sel[key])}
            />
            <button
              type="button"
              aria-label={`Increase ${label}`}
              disabled={disabled || current >= maxValid}
              onClick={(event) => {
                armRoll(event, identity, 1);
                updateBuilderResource(key, 1);
              }}
            >{renderUiIcon("plus", 11)}</button>
          </div>
        </div>
      );
    };

    const renderBuilderOption = (item, dim, stacked = false) => {
      const checked = sel[dim.id] === item.id;
      const disabled = !isEnabled(dim.id, item.id);
      const soft = !disabled && optionSoft(item, sel);
      const rawReason = item.disableReason ?? item.disabledReason;
      const reason = disabled
        ? ((typeof rawReason === "function" ? rawReason(sel) : rawReason) || "Not available for this configuration")
        : soft
          ? ((typeof item.softReason === "function" ? item.softReason(sel) : item.softReason)
            || "Runs, but this combination is not a verified recipe yet.")
          : "";
      const baseStyle = stacked ? s.stackedChoiceBase : s.hwChoiceBase;
      return (
        <label
          key={item.id}
          className="sg-command-visualizer-choice"
          role="radio"
          aria-checked={checked}
          aria-disabled={disabled}
          data-soft={soft ? "true" : undefined}
          tabIndex={disabled ? -1 : (checked ? 0 : -1)}
          style={{
            ...baseStyle,
            ...(checked ? s.checked : {}),
            ...(disabled ? (checked ? { cursor: "default" } : s.disabled) : {}),
          }}
          title={reason}
          onClick={(e) => {
            if (disabled) {
              e.preventDefault();
              if (!checked && reason) flashBlockedNote(dim.id, reason);
              return;
            }
            handleSelect(dim.id, item.id);
          }}
          onKeyDown={(e) => {
            if (disabled) return;
            if (e.key === "ArrowRight" || e.key === "ArrowDown" || e.key === "ArrowLeft" || e.key === "ArrowUp") {
              const scope = e.currentTarget.closest('[role="radiogroup"]');
              if (!scope) return;
              const radios = [...scope.querySelectorAll('[role="radio"][aria-disabled="false"]')];
              const pos = radios.indexOf(e.currentTarget);
              if (pos < 0 || radios.length < 2) return;
              e.preventDefault();
              const delta = (e.key === "ArrowRight" || e.key === "ArrowDown") ? 1 : -1;
              const target = radios[(pos + delta + radios.length) % radios.length];
              if (target) {
                target.focus();
                target.click();
              }
              return;
            }
            if (e.key !== "Enter" && e.key !== " ") return;
            e.preventDefault();
            handleSelect(dim.id, item.id);
          }}
        >
          <input type="radio" checked={checked} disabled={disabled} readOnly style={{ display: "none" }} />
          <span style={{ display: "inline-flex", alignItems: "center", gap: "5px" }}>
            {soft && (
              <span
                className="sg-dep-soft-dot"
                aria-hidden="true"
                style={{
                  width: "6px",
                  height: "6px",
                  borderRadius: "50%",
                  flexShrink: 0,
                  background: checked ? "rgba(255,255,255,0.85)" : "#f59e0b",
                }}
              />
            )}
            <span>{cleanBuilderText(item.label)}</span>
          </span>
          {item.subtitle && (
            <small style={{ ...s.hwSubtitle, ...(checked ? { color: "#ffffff" } : {}) }}>
              {renderAutoParenthetical(cleanBuilderText(item.subtitle))}
            </small>
          )}
        </label>
      );
    };

    const renderBuilderRow = (dim, separated = true) => {
      if (!dim) return null;
      const options = dim.kind === "number" ? [] : visibleOptions(dim, sel);
      const currentOption = selectedOption(dim);
      const resolvedValue = cleanBuilderText(builderMeta.resolvedSettings?.[dim.id]);
      const currentLabel = cleanBuilderText(currentOption?.label);
      const showResolved = Boolean(resolvedValue && resolvedValue !== currentLabel);
      const dimDesc = cleanBuilderText(dim.description);
      const optionDesc = cleanBuilderText(currentOption?.description);
      const singleCaption = optionDesc || dimDesc || "";
      const isCurrentSoft = Boolean(currentOption && optionSoft(currentOption, sel));
      const softNoteText = isCurrentSoft
        ? (cleanBuilderText(
            typeof currentOption.softReason === "function"
              ? currentOption.softReason(sel)
              : currentOption.softReason
          ) || "Not verified yet for this hardware configuration.")
        : "";
      const isSingle = dim.kind !== "number" && options.length === 1;
      const stackRow = dim.kind !== "number" && options.some((o) => o.subtitle && (
        String(o.subtitle).length > 14
        || (String(o.label || "").length + String(o.subtitle).length) > 28
      ));
      return (
        <div
          key={dim.id}
          className="sg-dep-row"
          style={{
            ...(separated ? s.selectorRowSeparated : s.selectorRow),
            ...(isSingle && stackRow ? { alignItems: "center" } : {}),
          }}
        >
          <div
            className="sg-dep-row-label"
            style={{
              ...s.selectorRowLabel,
              flexDirection: "column",
              alignItems: "flex-start",
              justifyContent: "center",
              gap: "2px",
              ...(stackRow && !isSingle ? { minHeight: "44px" } : {}),
            }}
          >
            <span>{dim.title}</span>
            {showResolved && (
              <small className="sg-dep-resolved-val">{resolvedValue}</small>
            )}
          </div>
          <div
            className="sg-sel-choices"
            role={dim.kind === "number" || isSingle ? undefined : "radiogroup"}
            aria-label={dim.kind === "number" || isSingle ? undefined : dim.title}
            data-stacked={stackRow && !isSingle ? "true" : undefined}
            style={s.hwItemsRow}
          >
            {dim.kind === "number" ? (() => {
              const unitText = dim.unit ?? "outputs";
              const wideNumber = Number(dim.max) >= 10000;
              const identity = `dim-${dim.id}`;
              if (wideNumber) {
                return (
                  <div className="sg-dep-stepper-field">
                    {renderBuilderNumberInput({
                      identity,
                      value: sel[dim.id],
                      min: dim.min,
                      max: dim.max,
                      label: dim.title,
                      className: "sg-command-input sg-dep-wide-num-input",
                      onCommit: (value) => setSel((prev) => ({ ...prev, [dim.id]: value })),
                    })}
                    {unitText && <span className="sg-dep-stepper-unit">{unitText}</span>}
                  </div>
                );
              }
              return (
                <div className="sg-dep-stepper-field">
                  <div
                    className="sg-dep-stepper"
                    role="group"
                    aria-label={dim.title}
                  >
                    <button
                      type="button"
                      aria-label={`Decrease ${dim.title}`}
                      disabled={Number(sel[dim.id]) <= dim.min}
                      onClick={(event) => {
                        armRoll(event, identity, -1);
                        setSel((prev) => ({
                          ...prev,
                          [dim.id]: Math.max(dim.min, Number(prev[dim.id]) - 1),
                        }));
                      }}
                    >{renderUiIcon("minus", 11)}</button>
                    {renderBuilderNumberInput({
                      identity,
                      value: sel[dim.id],
                      min: dim.min,
                      max: dim.max,
                      label: dim.title,
                      onCommit: (value) => setSel((prev) => ({ ...prev, [dim.id]: value })),
                    })}
                    <i
                      className="sg-num-roll"
                      aria-hidden="true"
                      ref={(el) => paintRoll(el, identity, sel[dim.id])}
                    />
                    <button
                      type="button"
                      aria-label={`Increase ${dim.title}`}
                      disabled={Number(sel[dim.id]) >= dim.max}
                      onClick={(event) => {
                        armRoll(event, identity, 1);
                        setSel((prev) => ({
                          ...prev,
                          [dim.id]: Math.min(dim.max, Number(prev[dim.id]) + 1),
                        }));
                      }}
                    >{renderUiIcon("plus", 11)}</button>
                  </div>
                  {unitText && <span className="sg-dep-stepper-unit">{unitText}</span>}
                </div>
              );
            })() : isSingle ? (
              <span
                style={{
                  ...s.fixedChoicePill,
                  ...(stackRow ? { flexDirection: "column", alignItems: "flex-start", gap: "2px" } : {}),
                }}
                data-fixed="true"
              >
                {stackRow ? (
                  <>
                    <span style={{ display: "inline-flex", alignItems: "center", gap: "6px" }}>
                      <span style={s.fixedChoiceDot} aria-hidden="true" />
                      <span>{cleanBuilderText(options[0].label)}</span>
                    </span>
                    {options[0].subtitle && <small style={s.hwSubtitle}>{renderAutoParenthetical(cleanBuilderText(options[0].subtitle))}</small>}
                  </>
                ) : (
                  <>
                    <span style={s.fixedChoiceDot} aria-hidden="true" />
                    <span>{cleanBuilderText(options[0].label)}</span>
                    {options[0].subtitle && <small style={s.hwSubtitle}>{renderAutoParenthetical(cleanBuilderText(options[0].subtitle))}</small>}
                  </>
                )}
              </span>
            ) : (
              options.map((option) => renderBuilderOption(option, dim, stackRow))
            )}
            {blockedNote && blockedNote.dim === dim.id && (
              <p className="sg-dep-blocked-note" role="status" style={{ flexBasis: "100%", margin: "2px 0 0" }}>
                <span aria-hidden="true">{renderUiIcon("warning")}</span>
                <span>{blockedNote.reason}</span>
              </p>
            )}
            {isCurrentSoft ? (
              <p style={{ ...s.rowCaption, color: "var(--sg-warn-icon)" }}>{softNoteText}</p>
            ) : singleCaption ? (
              <p style={s.rowCaption}>{singleCaption}</p>
            ) : null}
          </div>
        </div>
      );
    };

    const summarizeOverrides = (dims) => {
      const changed = [];
      for (const dim of dims) {
        if (String(sel[dim.id]) === String(dim.default)) continue;
        if (dim.kind === "number") {
          changed.push(`${dim.title}: ${sel[dim.id]}`);
        } else {
          const opt = selectedOption(dim);
          if (opt) changed.push(`${dim.title}: ${cleanBuilderText(opt.label)}`);
        }
      }
      return changed.slice(0, 3).join(", ") + (changed.length > 3 ? ` +${changed.length - 3}` : "");
    };

    const collapseServeDims = serveDims.length >= 3;
    const isServerOpen = collapseServeDims ? builderServerOpen : true;
    const showCurlBtn = Boolean(config.curl);
    const showEnvBtn = Object.keys(config.placeholders || {}).length > 0;
    const serveOverrideSummary = collapseServeDims ? summarizeOverrides(serveDims) : "";
    const serverGuideHref = serveDims.find((d) => d.learnMore)?.learnMore || serveDims.find((d) => d.docsHref)?.docsHref || "";
    const visibleMainDims = [...baseDims, ...(isServerOpen ? serveDims : [])];
    const hasVisibleSoftOption = (dims) => dims.some((dim) =>
      dim.kind !== "number"
      && visibleOptions(dim, sel).some((opt) => isEnabled(dim.id, opt.id) && optionSoft(opt, sel))
    );
    const showMainSoftLegend = hasVisibleSoftOption(visibleMainDims);
    const showRequestSoftLegend = hasVisibleSoftOption(requestDims);
    // Avoid repeating request-scoped soft captions inside the server Command callout.
    const activeRequestSoftNotes = requestDims
      .map((dim) => {
        const opt = selectedOption(dim);
        if (!opt || !optionSoft(opt, sel)) return "";
        return cleanBuilderText(typeof opt.softReason === "function" ? opt.softReason(sel) : opt.softReason) || "";
      })
      .filter(Boolean);
    const commandWarnings = warnings.filter((msg) => {
      const norm = cleanBuilderText(msg);
      return !activeRequestSoftNotes.some((note) => note && (norm === note || norm.includes(note.slice(0, 36))));
    });

    return (
      <div
        id={DEPLOYMENT_COMPONENT_ID}
        style={s.container}
        className="not-prose sg-command-visualizer sgd-ar-builder"
      >
        <div className="sg-visualizer-flow" style={{ display: "flex", flexDirection: "column", gap: "8px" }}>
          {/* Card 1: Hardware Platform (grouped by vendor/architecture, matching AR) */}
          {hwGroups.length > 0 && (
            <div style={s.cardColumn} role="radiogroup" aria-label="Hardware Platform">
              <div style={s.title}>Hardware Platform</div>
              {hwGroups.map((g, groupIndex) => (
                <div
                  key={g.label || "hardware"}
                  className="sg-dep-row"
                  style={groupIndex > 0 ? s.vendorRowSeparated : s.vendorRow}
                >
                  {g.label && (
                    <div className="sg-dep-row-label" style={s.vendorLabel}>
                      {g.label}
                    </div>
                  )}
                  <div className="sg-hw-choices" style={s.hwItemsRow}>
                    {g.items.map((item) => renderButton(item, "hw", sel.hw))}
                    {selectedHwDesc && g.items.some((item) => item.id === sel.hw) && (
                      <p style={s.rowCaption}>{selectedHwDesc}</p>
                    )}
                  </div>
                </div>
              ))}
              {blockedNote && blockedNote.dim === "hw" && (
                <p className="sg-dep-blocked-note" role="status">
                  <span aria-hidden="true">{renderUiIcon("warning")}</span>
                  <span>{blockedNote.reason}</span>
                </p>
              )}
            </div>
          )}

          {/* Card 2: Resources + Model/Server options (unified AR card) */}
          <div style={s.cardColumn}>
            <div className="sg-dep-row" style={s.selectorRow}>
              <div className="sg-dep-row-label" style={s.selectorRowLabel}>Resources</div>
              <div className="sg-sel-choices sg-dep-resources-body" style={s.hwItemsRow}>
                {!hasResourceControls ? (
                  <div className="sg-dep-resources-bar">
                    <span style={s.fixedChoicePill} data-fixed="true">
                      <span style={s.fixedChoiceDot} aria-hidden="true" />
                      <span>{fixedResourceLabel}</span>
                    </span>
                    {showTopologyToggle && (
                      <button
                        type="button"
                        className="sg-command-action-btn sg-dep-disclosure-btn"
                        style={s.iconButton}
                        aria-expanded={builderAdvanced}
                        aria-controls={topoPanelId}
                        onClick={() => setBuilderAdvanced((open) => !open)}
                      >
                        <span>Topology</span>
                        <span className="sg-dep-disclosure-chevron" aria-hidden="true">{renderUiIcon("chevron")}</span>
                      </button>
                    )}
                  </div>
                ) : (
                  <div className="sg-dep-resources-bar">
                    {showNodesStepper && renderResourceStepper("nodes", "Nodes", validNodes)}
                    {showGpusStepper && renderResourceStepper("gpus_per_node", "GPUs / node", validGpus)}
                    {showTopologyToggle && (
                      <button
                        type="button"
                        className="sg-command-action-btn sg-dep-disclosure-btn"
                        style={s.iconButton}
                        aria-expanded={builderAdvanced}
                        aria-controls={topoPanelId}
                        onClick={() => setBuilderAdvanced((open) => !open)}
                      >
                        <span>{activeTopoText ? `Topology: ${activeTopoText}` : "Topology"}</span>
                        <span className="sg-dep-disclosure-chevron" aria-hidden="true">{renderUiIcon("chevron")}</span>
                      </button>
                    )}
                    {recommendedRecipe && !recommendedInUse && serveStatus !== "verified" && (
                      <button
                        type="button"
                        className="sg-command-action-btn sg-dep-recommend-btn"
                        style={s.iconButton}
                        onClick={restoreRecommendedRecipe}
                      >
                        {renderUiIcon("reset", 12)}
                        <span>{`Reset to ${recGpus} GPU${recGpus === 1 ? "" : "s"}`}</span>
                      </button>
                    )}
                  </div>
                )}
                {Number(sel.nodes) > 1 && (
                  <p style={s.rowCaption}>
                    {sel.nodes} nodes × {sel.gpus_per_node} {hardwareLabel} = {totalGpus} GPUs
                  </p>
                )}
                {showTopologyToggle && builderAdvanced && (
                  <div id={topoPanelId} className="sg-dep-topology-panel">
                    <div className="sg-dep-topology-inputs">
                      {[
                        ["tp_size", "Tensor parallel", [1, 2, 4, 8]],
                        ["ulysses_degree", "Ulysses", [1, 2, 4, 8, 16]],
                        ["ring_degree", "Ring", [1, 2, 4, 8]],
                        ...(supportsKvGather ? [["kv_gather_degree", "K/V gather", [1, 2, 4, 8]]] : []),
                      ].map(([key, label, values]) => {
                        const currentVal = Number(sel.topology_mode === "manual" ? sel[key] : (topology[key] || 1));
                        const isOpen = openTopologySelect === key;
                        const labelId = `${DEPLOYMENT_COMPONENT_ID}-topo-label-${key}`;
                        const menuId = `${DEPLOYMENT_COMPONENT_ID}-topo-menu-${key}`;
                        const selectedIdx = Math.max(0, values.indexOf(currentVal));
                        const openMenu = (startIdx) => {
                          syncTopologyMenuLayout(key, values.length);
                          setTopologyActiveIdx(Math.max(0, startIdx));
                          setOpenTopologySelect(key);
                        };
                        const chooseValue = (value) => {
                          editBuilderTopology(key, value);
                          closeTopologySelect();
                          const trigger = topologyTriggerRefs.current[key];
                          if (trigger && typeof trigger.focus === "function") trigger.focus();
                        };
                        return (
                          <div
                            key={key}
                            className="sgd-builder-topology-field"
                            data-open={isOpen ? "true" : "false"}
                            ref={(el) => { topologyFieldRefs.current[key] = el; }}
                          >
                            <span
                              id={labelId}
                              className="sgd-builder-topology-label"
                              onClick={() => {
                                const trigger = topologyTriggerRefs.current[key];
                                if (trigger) trigger.focus();
                                if (isOpen) cancelExit(document.getElementById(menuId)) || closeTopologySelect();
                                else openMenu(selectedIdx);
                              }}
                            >{label}</span>
                            <div className="sgd-builder-select-wrap">
                              <button
                                type="button"
                                ref={(el) => { topologyTriggerRefs.current[key] = el; }}
                                className="sgd-builder-select-trigger"
                                role="combobox"
                                aria-haspopup="listbox"
                                aria-expanded={isOpen}
                                aria-controls={isOpen ? menuId : undefined}
                                aria-labelledby={labelId}
                                aria-activedescendant={isOpen ? `${menuId}-opt-${topologyActiveIdx}` : undefined}
                                onClick={() => {
                                  if (isOpen) cancelExit(document.getElementById(menuId)) || closeTopologySelect();
                                  else openMenu(selectedIdx);
                                }}
                                onKeyDown={(e) => {
                                  if (e.key === "ArrowDown" || e.key === "ArrowUp") {
                                    e.preventDefault();
                                    if (!isOpen) {
                                      openMenu(selectedIdx);
                                    } else {
                                      const delta = e.key === "ArrowDown" ? 1 : -1;
                                      setTopologyActiveIdx((idx) => (idx + delta + values.length) % values.length);
                                    }
                                  } else if (e.key === "Home" && isOpen) {
                                    e.preventDefault();
                                    setTopologyActiveIdx(0);
                                  } else if (e.key === "End" && isOpen) {
                                    e.preventDefault();
                                    setTopologyActiveIdx(values.length - 1);
                                  } else if (e.key === "Enter" || e.key === " ") {
                                    e.preventDefault();
                                    if (!isOpen) openMenu(selectedIdx);
                                    else chooseValue(values[topologyActiveIdx] ?? currentVal);
                                  } else if (e.key === "Tab" && isOpen) {
                                    setOpenTopologySelect(null);
                                  }
                                }}
                              >
                                <span className="sgd-builder-select-value">{currentVal}</span>
                                <span className="sgd-builder-select-chevron" aria-hidden="true">{renderUiIcon("chevron")}</span>
                              </button>
                              {isOpen && (
                                <div
                                  id={menuId}
                                  role="listbox"
                                  aria-labelledby={labelId}
                                  className="sgd-builder-select-menu"
                                  data-align={topologyAlignEnd ? "end" : "start"}
                                  data-placement={topologyPlaceTop ? "top" : "bottom"}
                                  style={{ maxHeight: `${topologyMenuMaxH}px` }}
                                >
                                  {values.map((value, idx) => {
                                    const active = value === currentVal;
                                    const highlighted = idx === topologyActiveIdx;
                                    return (
                                      <button
                                        key={value}
                                        id={`${menuId}-opt-${idx}`}
                                        type="button"
                                        role="option"
                                        tabIndex={-1}
                                        aria-selected={active}
                                        data-highlighted={highlighted ? "true" : "false"}
                                        className="sgd-builder-select-option"
                                        onMouseEnter={() => setTopologyActiveIdx(idx)}
                                        onMouseDown={(e) => e.preventDefault()}
                                        onClick={() => chooseValue(value)}
                                      >
                                        <span>{value}</span>
                                        {active && <span className="sgd-builder-select-check" aria-hidden="true">{renderUiIcon("check")}</span>}
                                      </button>
                                    );
                                  })}
                                </div>
                              )}
                            </div>
                          </div>
                        );
                      })}
                      <button
                        type="button"
                        className="sg-command-action-btn sg-dep-reset-btn"
                        style={s.iconButton}
                        disabled={sel.topology_mode === "auto"}
                        onClick={() => setSel((prev) => normalizeBuilderSelection({ ...prev, topology_mode: "auto" }))}
                      >
                        {renderUiIcon("reset", 12)}
                        <span>Auto</span>
                      </button>
                    </div>
                    <p style={{ ...s.rowCaption, margin: "4px 0 0" }}>
                      Auto selects a verified recipe when available. Manual values are allowed while model constraints hold.
                    </p>
                  </div>
                )}
              </div>
            </div>

            {baseDims.map((dim) => renderBuilderRow(dim, true))}

            {serveDims.length > 0 && !collapseServeDims && serveDims.map((dim) => renderBuilderRow(dim, true))}

            {collapseServeDims && (
              <div className="sg-dep-row" style={s.selectorRowSeparated}>
                <div className="sg-dep-row-label" style={s.selectorRowLabel}>Server Options</div>
                <div className="sg-sel-choices" style={{ ...s.hwItemsRow, alignItems: "center" }}>
                  <button
                    type="button"
                    className="sg-command-action-btn sg-dep-disclosure-btn"
                    style={s.iconButton}
                    aria-expanded={isServerOpen}
                    aria-controls={serverPanelId}
                    onClick={() => setBuilderServerOpen((open) => !open)}
                  >
                    <span>
                      {isServerOpen
                        ? `Hide ${serveDims.length} ${serveDims.length === 1 ? "option" : "options"}`
                        : `Show ${serveDims.length} ${serveDims.length === 1 ? "option" : "options"}`}
                    </span>
                    <span className="sg-dep-disclosure-chevron" aria-hidden="true">{renderUiIcon("chevron")}</span>
                  </button>
                  {serverGuideHref && isServerOpen && (
                    <a href={serverGuideHref} className="sg-dep-row-link">
                      {renderUiIcon("info", 12)}
                      <span>Server option guide</span>
                    </a>
                  )}
                  {!isServerOpen && serveOverrideSummary && (
                    <span className="sg-dep-override-summary">{serveOverrideSummary}</span>
                  )}
                </div>
              </div>
            )}
            {collapseServeDims && isServerOpen && (
              <div id={serverPanelId} className="sg-dep-server-panel">
                {serveDims.map((dim) => renderBuilderRow(dim, true))}
              </div>
            )}

            {showMainSoftLegend && (
              <div role="note" className="sg-dep-soft-legend" style={s.cardNote}>
                <span
                  aria-hidden="true"
                  style={{ width: "6px", height: "6px", borderRadius: "50%", background: "#f59e0b", flexShrink: 0, marginTop: "6px" }}
                />
                <span>Amber dot indicates an option that runs outside the verified recipe matrix on this hardware.</span>
              </div>
            )}
          </div>

          {/* Card 3: Command box (unified AR design) */}
          <div className="sg-dep-cmd-card" style={{ ...s.card, alignItems: "flex-start" }}>
            <div
              className="sg-dep-cmd-title"
              style={{
                ...s.title,
                display: "flex",
                alignItems: "center",
                boxSizing: "border-box",
                minHeight: "39px",
                paddingTop: "1px",
                lineHeight: "16px",
              }}
            >
              <span>Command</span>
            </div>
            <div style={s.commandWrap}>
              <div className="sg-cmd-head" style={s.commandHeader}>
                <div className="sg-cmd-head-left" style={s.headerLeft}>
                  <div
                    className="sg-badge"
                    data-status={serveStatus}
                    title={serveStatus === "in-progress" ? "Final verification in progress" : undefined}
                  >
                    <span>{VERIFY_LABEL[serveStatus]}</span>
                  </div>
                  {(() => {
                    const headerMode = commandHeaderModeDisplay(runModes, activeRunMode, true, false);
                    if (headerMode.kind === "tabs") {
                      return (
                        <div style={s.runModeWrap} role="tablist" aria-label="Output format">
                          {headerMode.tabs.map(({ mode, label }, index) => (
                            <button
                              key={mode}
                              type="button"
                              className="sg-command-visualizer-tab"
                              tabIndex={activeRunMode === mode ? 0 : -1}
                              style={s.runModeChip(activeRunMode === mode, index, runModes.length)}
                              onClick={() => setRunMode(mode)}
                              onKeyDown={(e) => {
                                if (runModes.length < 2) return;
                                if (e.key !== "ArrowLeft" && e.key !== "ArrowRight" && e.key !== "Home" && e.key !== "End") return;
                                e.preventDefault();
                                const nextIdx = e.key === "Home" ? 0
                                  : e.key === "End" ? runModes.length - 1
                                  : (index + (e.key === "ArrowRight" ? 1 : -1) + runModes.length) % runModes.length;
                                setRunMode(runModes[nextIdx]);
                                const btns = e.currentTarget.parentElement?.querySelectorAll('[role="tab"]');
                                if (btns && btns[nextIdx]) btns[nextIdx].focus();
                              }}
                              role="tab"
                              id={`${DEPLOYMENT_COMPONENT_ID}-run-tab-${mode}`}
                              aria-controls={`${DEPLOYMENT_COMPONENT_ID}-run-panel`}
                              aria-selected={activeRunMode === mode}
                            >
                              <span>{label}</span>
                            </button>
                          ))}
                        </div>
                      );
                    }
                    return headerMode.kind === "label" ? (
                      <span style={s.commandFormatLabel}>{headerMode.label}</span>
                    ) : null;
                  })()}
                </div>
                <div className="sg-cmd-head-actions" style={s.iconRow}>
                  <button
                    type="button"
                    className="sg-command-action-btn"
                    disabled={invalid}
                    data-copied={copied === "copied" || copied === true ? "true" : undefined}
                    data-copy-failed={copied === "failed" ? "true" : undefined}
                    style={{ ...s.iconButton, ...(invalid ? s.disabled : {}) }}
                    onClick={handleCopy}
                  >
                    {renderCopyLabel(copied)}
                  </button>
                  {showCurlBtn && (
                    <button
                      type="button"
                      className="sg-command-action-btn"
                      style={s.iconButton}
                      onClick={(e) => openModal("curl", e.currentTarget)}
                    >
                      {renderUiIcon("curl")}
                      <span>cURL</span>
                    </button>
                  )}
                  {showEnvBtn && (
                    <button
                      type="button"
                      className="sg-command-action-btn"
                      style={s.iconButton}
                      onClick={(e) => openModal("env", e.currentTarget)}
                    >
                      {renderUiIcon("env")}
                      <span>Env</span>
                    </button>
                  )}
                </div>
              </div>
              {Number(sel.nodes) > 1 && (
                <div className="sg-dep-node-fields">
                  <label className="sg-dep-node-field">
                    <span>Head address</span>
                    <input
                      className="sg-command-input"
                      value={builderHeadAddress}
                      disabled={sel.hw === "xeon"}
                      onChange={(event) => setBuilderHeadAddress(event.target.value)}
                    />
                  </label>
                  <label className="sg-dep-node-field sg-dep-node-rank">
                    <span>Node rank</span>
                    {renderBuilderNumberInput({
                      identity: "node-rank",
                      value: builderNodeRank,
                      min: 0,
                      max: Number(sel.nodes) - 1,
                      label: "Node rank",
                      disabled: sel.hw === "xeon",
                      className: "sg-command-input",
                      onCommit: setBuilderNodeRank,
                    })}
                  </label>
                </div>
              )}
              <pre
                className="sg-cmd-pre"
                role={runModes.length > 1 ? "tabpanel" : undefined}
                id={runModes.length > 1 ? `${DEPLOYMENT_COMPONENT_ID}-run-panel` : undefined}
                aria-labelledby={runModes.length > 1 ? `${DEPLOYMENT_COMPONENT_ID}-run-tab-${activeRunMode}` : undefined}
                style={s.commandPre}
              >
                {command.split("\n").map((line, i, lines) => (
                  <span key={i} style={s.commandLine}>{line}{i < lines.length - 1 ? "\n" : ""}</span>
                ))}
              </pre>
              {errors.length > 0 && (
                <div className="sg-cmd-warn" role="alert" style={s.mtpError}>
                  <span style={{ ...s.mtpWarnIcon, color: "inherit" }} aria-hidden="true">{renderUiIcon("warning")}</span>
                  <div style={{ display: "flex", flexDirection: "column", gap: "2px" }}>
                    {errors.map((message, index) => <div key={index}>{message}</div>)}
                  </div>
                </div>
              )}
              {errors.length === 0 && commandWarnings.length > 0 && (
                <div className="sg-cmd-warn" role="status" style={s.mtpWarn}>
                  <span style={s.mtpWarnIcon} aria-hidden="true">{renderUiIcon("warning")}</span>
                  <div style={{ display: "flex", flexDirection: "column", gap: "2px" }}>
                    {commandWarnings.map((message, index) => <div key={index}>{message}</div>)}
                  </div>
                </div>
              )}
            </div>
          </div>

          {benchmarks && benchmarks.kind === "diffusion" && renderDiffusionBenchmarkCard(hardwareLabel, topology)}

          <div
            role="note"
            className="sg-dep-footer-note sg-dep-cli-tip"
            style={{
              padding: "6px 12px",
              fontSize: "var(--sg-text-sm)",
              color: "var(--sg-muted)",
              display: "flex",
              flexWrap: "wrap",
              alignItems: "center",
              gap: "2px 5px",
            }}
          >
            <strong style={{ color: "var(--sg-ink)" }}>Tip:</strong>
            <span>
              {requestDims.length > 0
                ? "Customize request options inside cURL, or see the"
                : "For more server options, see the"}
            </span>
            <a
              href="/docs/sglang-diffusion/api/cli"
              className="sg-dep-cli-link"
              style={{
                color: "var(--sg-link)",
                fontWeight: 600,
                textDecoration: "underline",
                textUnderlineOffset: "0.34em",
                textDecorationThickness: "1px",
                textDecorationSkipInk: "none",
                textDecorationColor: "currentColor",
              }}
            >
              CLI reference
            </a>
          </div>
        </div>

        {/* cURL modal (AR design + interactive diffusion request options) */}
        {modal === "curl" && (
          <div className="sg-modal-backdrop" popover="manual" ref={showInTopLayer} data-swap={modalSwap ? "true" : undefined} style={s.modalBackdrop} onPointerDown={onBackdropPointerDown} onClick={onBackdropClick}>
            <div ref={modalBoxRef} tabIndex={-1} role="dialog" aria-modal="true" aria-label="cURL example" className="sg-modal-box" style={s.modalBox} onClick={(e) => e.stopPropagation()}>
              <div className="sg-modal-head" style={s.modalHeader}>
                <div>
                  <div style={s.modalTitle}>cURL example</div>
                  <div style={s.modalSubtitle}>{config.modelName}</div>
                </div>
                <button type="button" className="sg-modal-close-btn" style={s.modalCloseBtn} onClick={closeModal} aria-label="Close">
                  {renderUiIcon("close")}
                </button>
              </div>
              <div className="sg-modal-body" style={{ display: "flex", flexDirection: "column", gap: "12px" }}>
                {requestDims.length > 0 && (
                  <div className="sg-curl-req-dims" style={{ display: "flex", flexDirection: "column", gap: "8px" }}>
                    {requestDims.map((dim, idx) => renderBuilderRow(dim, idx > 0))}
                    {showRequestSoftLegend && (
                      <div role="note" className="sg-dep-soft-legend" style={s.cardNote}>
                        <span
                          aria-hidden="true"
                          style={{ width: "6px", height: "6px", borderRadius: "50%", background: "#f59e0b", flexShrink: 0, marginTop: "6px" }}
                        />
                        <span>Amber dot indicates a request setting outside the verified matrix on this hardware.</span>
                      </div>
                    )}
                  </div>
                )}
                <div style={{ ...s.commandWrap, flex: "0 0 auto" }}>
                  <div className="sg-cmd-modal-code-head" style={{ ...s.commandHeader, paddingLeft: "14px" }}>
                    <div style={{ display: "inline-flex", flexWrap: "wrap", alignItems: "center", gap: "8px", minWidth: 0 }}>
                      <div className="sg-badge" data-status={requestStatus}>
                        <span>{VERIFY_LABEL[requestStatus]}</span>
                      </div>
                      <span style={{ fontFamily: "var(--sg-mono)", fontSize: "var(--sg-text-xs)", fontWeight: 600, lineHeight: 1.2, color: "var(--sg-muted)" }}>
                        {curlEndpointLabel}
                      </span>
                    </div>
                    <button
                      type="button"
                      className="sg-command-action-btn sg-curl-head-copy"
                      disabled={invalid}
                      data-copied={curlCopied === "copied" || curlCopied === true ? "true" : undefined}
                      data-copy-failed={curlCopied === "failed" ? "true" : undefined}
                      style={{ ...s.iconButton, ...(invalid ? s.disabled : {}) }}
                      onClick={copyCurl}
                    >
                      {renderCopyLabel(curlCopied)}
                    </button>
                  </div>
                  <pre className="sg-cmd-pre" style={s.commandPre}>{curlText}</pre>
                  {invalid && (
                    <div className="sg-cmd-warn" role="alert" style={s.mtpError}>
                      <span style={{ ...s.mtpWarnIcon, color: "inherit" }} aria-hidden="true">{renderUiIcon("warning")}</span>
                      <div>{errors[0]}</div>
                    </div>
                  )}
                </div>
              </div>
              <div className="sg-modal-foot" style={s.modalFooter}>
                <p style={s.modalFooterNote}>
                  {curlFooterInfo.kind === "host-and-port" && (<>Host and port come from <span style={s.modalFooterCode}>CURL_HOST</span> and <span style={s.modalFooterCode}>{curlFooterInfo.portVar || "CURL_PORT"}</span>.</>)}
                  {curlFooterInfo.kind === "host-routed" && (<>Host comes from <span style={s.modalFooterCode}>CURL_HOST</span>. Port <span style={s.modalFooterCode}>{curlFooterInfo.port}</span> is set by the PD router.</>)}
                  {curlFooterInfo.kind === "host-fixed" && (<>Host comes from <span style={s.modalFooterCode}>CURL_HOST</span>. Port <span style={s.modalFooterCode}>{curlFooterInfo.port}</span> is fixed by this recipe.</>)}
                  {curlFooterInfo.kind === "host-only" && (<>Host comes from <span style={s.modalFooterCode}>CURL_HOST</span>.</>)}
                  {curlFooterInfo.kind === "generic" && "Edit placeholder values in the Env panel."}
                </p>
                <div className="sg-curl-foot-actions">
                  <button
                    type="button"
                    className="sg-command-action-btn sg-curl-foot-copy"
                    disabled={invalid}
                    data-copied={curlCopied === "copied" || curlCopied === true ? "true" : undefined}
                    data-copy-failed={curlCopied === "failed" ? "true" : undefined}
                    style={{ ...s.iconButton, ...(invalid ? s.disabled : {}) }}
                    onClick={copyCurl}
                  >
                    {renderCopyLabel(curlCopied)}
                  </button>
                  {showEnvBtn && (
                    <button type="button" className="sg-command-action-btn" style={s.iconButton} onClick={() => openModal("env")}>
                      {renderUiIcon("env")}
                      <span>Open Env</span>
                    </button>
                  )}
                </div>
              </div>
            </div>
          </div>
        )}

        {/* Env modal (unified AR design) */}
        {modal === "env" && (
          <div className="sg-modal-backdrop" popover="manual" ref={showInTopLayer} data-swap={modalSwap ? "true" : undefined} style={s.modalBackdrop} onPointerDown={onBackdropPointerDown} onClick={onBackdropClick}>
            <div ref={modalBoxRef} tabIndex={-1} role="dialog" aria-modal="true" aria-label="Env and placeholder values" className="sg-modal-box" style={s.modalBox} onClick={(e) => e.stopPropagation()}>
              <div className="sg-modal-head" style={s.modalHeader}>
                <div style={s.modalTitle}>Env / placeholder values</div>
                <button type="button" className="sg-modal-close-btn" style={s.modalCloseBtn} onClick={closeModal} aria-label="Close">
                  {renderUiIcon("close")}
                </button>
              </div>
              <div className="sg-modal-body">
              {placeholderGroups.curl.length > 0 && (
                <div>
                  <div style={{ ...s.sectionHeading, marginTop: 0 }}>cURL placeholders</div>
                  <div className="sg-modal-form-grid" style={s.formGrid}>
                    {placeholderGroups.curl.map(({ key, label }, fieldIndex) => {
                      const inputId = `sg-dep-builder-env-curl-${key}`;
                      return (
                        <div key={key} style={s.formField}>
                          <label htmlFor={inputId} style={s.formLabel}>
                            <span>{label}</span>
                            <span style={s.formKeyBadge}>{key}</span>
                          </label>
                          <input
                            id={inputId}
                            className="sg-command-input"
                            style={s.formInput}
                            autoFocus={!isCoarsePointer() && fieldIndex === 0}
                            value={envDraft[key] ?? ""}
                            onChange={(event) => setEnvDraft({ ...envDraft, [key]: event.target.value })}
                          />
                        </div>
                      );
                    })}
                  </div>
                </div>
              )}
              {placeholderGroups.command.length > 0 && (
                <div>
                  <div style={s.sectionHeading}>Command placeholders</div>
                  <div className="sg-modal-form-grid" style={s.formGrid}>
                    {placeholderGroups.command.map(({ key, label }, fieldIndex) => {
                      const inputId = `sg-dep-builder-env-command-${key}`;
                      return (
                        <div key={key} style={s.formField}>
                          <label htmlFor={inputId} style={s.formLabel}>
                            <span>{label}</span>
                            <span style={s.formKeyBadge}>{key}</span>
                          </label>
                          <input
                            id={inputId}
                            className="sg-command-input"
                            style={s.formInput}
                            autoFocus={!isCoarsePointer() && placeholderGroups.curl.length === 0 && fieldIndex === 0}
                            value={envDraft[key] ?? ""}
                            onChange={(event) => setEnvDraft({ ...envDraft, [key]: event.target.value })}
                          />
                        </div>
                      );
                    })}
                  </div>
                </div>
              )}
              </div>
              <div className="sg-modal-foot" style={s.modalFooter}>
                <p style={s.modalFooterNote}>
                  Host, port, and token apply to every cookbook page. Other values apply to this page.
                </p>
                <div className="sg-modal-actions" style={s.modalActionGrid}>
                  <button type="button" className="sg-command-action-btn" style={{ ...s.iconButton, ...s.modalActionBtn }} onClick={closeModal}><span>Cancel</span></button>
                  <button type="button" style={s.primaryBtn} onClick={() => { saveEnv(envDraft); closeModal(); }}><span>Save</span></button>
                </div>
              </div>
            </div>
          </div>
        )}
      </div>
    );
  }

  const selectedHwDesc = hwGroups.flatMap((g) => g.items).find((item) => item.id === sel.hw)?.description || "";
  const dynamicNote = typeof config.note === "function" ? config.note(sel) : config.note;
  const showVerifyBadge = !isDynamic || typeof config.verificationStatus === "function" || !!config.verifyStatus;
  const showCurlBtn = !!config.curl;
  const showEnvBtn = Object.keys(config.placeholders || {}).length > 0;
  const commentOnlyLines = isCommentOnlyCmd
    ? command.trim().split("\n").map((line) => line.replace(/^#\s?/, "").trim()).filter(Boolean)
    : [];

  return (
    <div
      id={DEPLOYMENT_COMPONENT_ID}
      style={s.container}
      className="not-prose sg-command-visualizer"
    >
      <div className="sg-visualizer-flow" style={{ display: "flex", flexDirection: "column", gap: "8px" }}>
      {hwGroups.length > 0 && (
        <div style={s.cardColumn} role="radiogroup" aria-label="Hardware Platform">
          <div style={s.title}>Hardware Platform</div>
          {hwGroups.map((g, groupIndex) => (
            <div
              key={g.label || "hardware"}
              className="sg-dep-row"
              style={groupIndex > 0 ? s.vendorRowSeparated : s.vendorRow}
            >
              {g.label && (
                <div className="sg-dep-row-label" style={s.vendorLabel}>
                  {g.label}
                </div>
              )}
              <div className="sg-hw-choices" style={s.hwItemsRow}>
                {g.items.map((item) => renderButton(item, "hw", sel.hw))}
                {selectedHwDesc && g.items.some((item) => item.id === sel.hw) && (
                  <p style={s.rowCaption}>{selectedHwDesc}</p>
                )}
              </div>
            </div>
          ))}
          {blockedNote && blockedNote.dim === "hw" && (
            <p className="sg-dep-blocked-note" role="status">
              <span aria-hidden="true">{renderUiIcon("warning")}</span>
              <span>{blockedNote.reason}</span>
            </p>
          )}
        </div>
      )}

      {visibleSelectorDims.length > 0 && (
        <div style={s.cardColumn}>
          {visibleSelectorDims.map((d, rowIndex) => {
            const rowTitle = typeof d.title === "function" ? d.title(sel) : d.title;
            if (d.kind === "text") {
              const inputId = `${DEPLOYMENT_COMPONENT_ID}-field-${d.id}`;
              return (
                <div key={d.id} className="sg-dep-row" style={rowIndex > 0 ? s.selectorRowSeparated : s.selectorRow}>
                  <label htmlFor={inputId} className="sg-dep-row-label" style={s.selectorRowLabel}>
                    {rowTitle}
                  </label>
                  <div className="sg-sel-choices" style={s.hwItemsRow}>
                    <input
                      id={inputId}
                      type="text"
                      className="sg-command-input"
                      value={String(sel[d.id] ?? "")}
                      placeholder={d.placeholder || ""}
                      onChange={(e) => handleTextChange(d.id, e.target.value)}
                      style={s.inlineTextInput}
                    />
                  </div>
                </div>
              );
            }
            const opts = isDynamic ? resolveDimOptions(d, sel) : visibleOptions(d, sel);
            const displayVal = typeof d.getValue === "function" ? d.getValue(sel) : sel[d.id];
            if (d.kind === "multi") {
              const selectedList = Array.isArray(displayVal) ? displayVal : [];
              return (
                <div key={d.id} className="sg-dep-row" style={rowIndex > 0 ? s.selectorRowSeparated : s.selectorRow}>
                  <div className="sg-dep-row-label" style={s.selectorRowLabel}>{rowTitle}</div>
                  <div
                    className="sg-sel-choices"
                    role="group"
                    aria-label={rowTitle}
                    style={s.hwItemsRow}
                  >
                    {opts.map((item) => renderMultiChip(item, d.id, selectedList))}
                    {blockedNote && blockedNote.dim === d.id && (
                      <p className="sg-dep-blocked-note" role="status" style={{ flexBasis: "100%", margin: "2px 0 0" }}>
                        <span aria-hidden="true">{renderUiIcon("warning")}</span>
                        <span>{blockedNote.reason}</span>
                      </p>
                    )}
                  </div>
                </div>
              );
            }
            const isSingle = opts.length === 1;
            const stackRow = opts.some((o) => o.subtitle && (
              String(o.subtitle).length > 14
              || (String(o.label || "").length + String(o.subtitle).length) > 28
            ));
            const selectedDesc = opts.find((o) => o.id === displayVal)?.description || "";
            return (
              <div key={d.id} className="sg-dep-row" style={{ ...(rowIndex > 0 ? s.selectorRowSeparated : s.selectorRow), ...(isSingle && stackRow ? { alignItems: "center" } : {}) }}>
                <div className="sg-dep-row-label" style={{ ...s.selectorRowLabel, ...(stackRow && !isSingle ? { minHeight: "44px" } : {}) }}>{rowTitle}</div>
                <div
                  className="sg-sel-choices"
                  role={isSingle ? undefined : "radiogroup"}
                  aria-label={isSingle ? undefined : rowTitle}
                  data-stacked={stackRow && !isSingle ? "true" : undefined}
                  style={s.hwItemsRow}
                >
                  {isSingle ? (
                    <span
                      style={{
                        ...s.fixedChoicePill,
                        ...(stackRow ? { flexDirection: "column", alignItems: "flex-start", gap: "2px" } : {}),
                      }}
                      data-fixed="true"
                    >
                      {stackRow ? (
                        <>
                          <span style={{ display: "inline-flex", alignItems: "center", gap: "6px" }}>
                            <span style={s.fixedChoiceDot} aria-hidden="true" />
                            <span>{typeof opts[0].label === "string" ? opts[0].label.replace(/\s*\u00b7\s*/g, ", ") : opts[0].label}</span>
                          </span>
                          {opts[0].subtitle && <small style={s.hwSubtitle}>{typeof opts[0].subtitle === "string" ? opts[0].subtitle.replace(/\s*\u00b7\s*/g, ", ") : opts[0].subtitle}</small>}
                        </>
                      ) : (
                        <>
                          <span style={s.fixedChoiceDot} aria-hidden="true" />
                          <span>{typeof opts[0].label === "string" ? opts[0].label.replace(/\s*\u00b7\s*/g, ", ") : opts[0].label}</span>
                          {opts[0].subtitle && <small style={s.hwSubtitle}>{typeof opts[0].subtitle === "string" ? opts[0].subtitle.replace(/\s*\u00b7\s*/g, ", ") : opts[0].subtitle}</small>}
                        </>
                      )}
                    </span>
                  ) : (
                    opts.map((item) => renderButton(item, d.id, displayVal, stackRow))
                  )}
                  {selectedDesc && <p style={s.rowCaption}>{selectedDesc}</p>}
                  {blockedNote && blockedNote.dim === d.id && (
                    <p className="sg-dep-blocked-note" role="status" style={{ flexBasis: "100%", margin: "2px 0 0" }}>
                      <span aria-hidden="true">{renderUiIcon("warning")}</span>
                      <span>{blockedNote.reason}</span>
                    </p>
                  )}
                </div>
              </div>
            );
          })}
          {dynamicNote && (
            <div role="note" style={s.cardNote}>
              <span style={{ display: "inline-flex", flexShrink: 0, marginTop: "2px" }} aria-hidden="true">
                {renderUiIcon("info", 13)}
              </span>
              <span>{dynamicNote}</span>
            </div>
          )}
        </div>
      )}

      {/* Command box */}
      <div className="sg-dep-cmd-card" style={{ ...s.card, alignItems: "flex-start" }}>
        <div
          className="sg-dep-cmd-title"
          style={{
            ...s.title,
            display: "flex",
            alignItems: "center",
            boxSizing: "border-box",
            ...(((cell && cell.redirect) || isCommentOnlyCmd)
              ? { minHeight: "38px", paddingTop: "18px", lineHeight: "16px" }
              : { minHeight: "39px", paddingTop: "1px", lineHeight: "16px" }),
          }}
        >
          <span>Command</span>
        </div>
        <div style={s.commandWrap}>
          {cell && cell.redirect ? (
            cell.warn && (
              <div style={s.mtpWarn}>
                <span style={s.mtpWarnIcon} aria-hidden="true">{renderUiIcon("warning")}</span>
                <div>{renderWarn(cell.warn)}</div>
              </div>
            )
          ) : isCommentOnlyCmd ? (
            <div style={s.mtpWarn} role="status">
              <span style={s.mtpWarnIcon} aria-hidden="true">{renderUiIcon("warning")}</span>
              <div style={{ display: "flex", flexDirection: "column", gap: "2px" }}>
                {commentOnlyLines.map((line, i) => <div key={i}>{line}</div>)}
              </div>
            </div>
          ) : (<>
            <div className="sg-cmd-head" style={s.commandHeader}>
              <div className="sg-cmd-head-left" style={s.headerLeft}>
                {showVerifyBadge && (
                  <div
                    className="sg-badge"
                    data-status={verifyStatus}
                    title={verifyStatus === "in-progress" ? "Final verification in progress" : undefined}
                  >
                    <span>{VERIFY_LABEL[verifyStatus]}</span>
                  </div>
                )}
                {runModes.length > 1 ? (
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
                          if (e.key !== "ArrowLeft" && e.key !== "ArrowRight" && e.key !== "Home" && e.key !== "End") return;
                          e.preventDefault();
                          const nextIdx = e.key === "Home" ? 0
                            : e.key === "End" ? runModes.length - 1
                            : (index + (e.key === "ArrowRight" ? 1 : -1) + runModes.length) % runModes.length;
                          setRunMode(runModes[nextIdx]);
                          const btns = e.currentTarget.parentElement?.querySelectorAll('[role="tab"]');
                          if (btns && btns[nextIdx]) btns[nextIdx].focus();
                        }}
                        role="tab"
                        id={`${DEPLOYMENT_COMPONENT_ID}-run-tab-${mode}`}
                        aria-controls={`${DEPLOYMENT_COMPONENT_ID}-run-panel`}
                        aria-selected={activeRunMode === mode}
                      >
                        <span>{mode === "docker" ? "Docker" : "Python"}</span>
                      </button>
                    ))}
                  </div>
                ) : (
                  <span style={s.commandFormatLabel}>
                    {isDynamic ? "Shell" : (activeRunMode === "docker" ? "Docker" : "Python")}
                  </span>
                )}
              </div>
              <div className="sg-cmd-head-actions" style={s.iconRow}>
                <button
                  type="button"
                  className="sg-command-action-btn"
                  data-copied={copied === "copied" || copied === true ? "true" : undefined}
                  data-copy-failed={copied === "failed" ? "true" : undefined}
                  style={s.iconButton}
                  onClick={handleCopy}
                >
                  {renderCopyLabel(copied)}
                </button>
                {showCurlBtn && (
                  <button type="button" className="sg-command-action-btn" style={s.iconButton} onClick={(e) => openModal("curl", e.currentTarget)}>
                    {renderUiIcon("curl")}
                    <span>cURL</span>
                  </button>
                )}
                {showEnvBtn && (
                  <button type="button" className="sg-command-action-btn" style={s.iconButton} onClick={(e) => openModal("env", e.currentTarget)}>
                    {renderUiIcon("env")}
                    <span>Env</span>
                  </button>
                )}
              </div>
            </div>
            <pre
              className="sg-cmd-pre"
              role={runModes.length > 1 ? "tabpanel" : undefined}
              id={runModes.length > 1 ? `${DEPLOYMENT_COMPONENT_ID}-run-panel` : undefined}
              aria-labelledby={runModes.length > 1 ? `${DEPLOYMENT_COMPONENT_ID}-run-tab-${activeRunMode}` : undefined}
              style={s.commandPre}
            >
              {command.split("\n").map((line, i, lines) => (
                <span key={i} style={s.commandLine}>{line}{i < lines.length - 1 ? "\n" : ""}</span>
              ))}
            </pre>
            {cell && cell.warn && (
              <div className="sg-cmd-warn" style={s.mtpWarn}>
                <span style={s.mtpWarnIcon} aria-hidden="true">{renderUiIcon("warning")}</span>
                <div>{renderWarn(cell.warn)}</div>
              </div>
            )}
            {mtpHint && (
              <div className="sg-cmd-warn" style={s.mtpWarn}>
                <span style={s.mtpWarnIcon} aria-hidden="true">{renderUiIcon("warning")}</span>
                <div>Speculative decoding ({specAlgoName}) is on. SGLang {specDefaultMrr === 48 ? "resets" : "defaults"} <code>--max-running-requests</code> to <strong>{specDefaultMrr}</strong> when it isn't set. Add <code>--max-running-requests &lt;N&gt;</code> sized for your target concurrency.</div>
              </div>
            )}
            {specPinnedHint && (
              <div className="sg-cmd-warn" style={s.mtpWarn}>
                <span style={s.mtpWarnIcon} aria-hidden="true">{renderUiIcon("info")}</span>
                <div>Speculative decoding ({specAlgoName}) is on and this recipe pins <code>--max-running-requests</code> to <strong>{specMrrValue}</strong>. Adjust it to match your target concurrency. Removing the flag falls back to <strong>{specDefaultMrr}</strong>.</div>
              </div>
            )}
            {recipeId && ratingAvailable && (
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
                {ratingError && (
                  <span role="status" style={{ flexBasis: "100%", color: "var(--sg-err-ink)" }}>
                    {ratingError}
                  </span>
                )}
              </div>
            )}
          </>)}
        </div>
      </div>
      {activeRunMode === "python" && config.pythonCommandNote && (() => {
        const note = typeof config.pythonCommandNote === "function"
          ? config.pythonCommandNote(sel)
          : config.pythonCommandNote;
        return note ? (
          <div role="note" className="sg-dep-footer-note" style={{
            padding: "6px 12px",
            fontSize: "var(--sg-text-sm)",
            color: "var(--sg-muted)",
            display: "flex",
            flexWrap: "wrap",
            alignItems: "center",
            gap: "2px 6px",
          }}>
            <strong style={{ color: "var(--sg-ink)" }}>
              {note.text}
            </strong>{" "}
            <a href={note.href} style={{
              color: "var(--sg-link)",
              fontWeight: 600,
              textDecoration: "underline",
              textUnderlineOffset: "0.34em",
              textDecorationThickness: "1px",
              textDecorationSkipInk: "none",
              textDecorationColor: "currentColor",
            }}>
              {note.label}
            </a>
          </div>
        ) : null;
      })()}

      {/* Benchmark card (only with a `benchmarks` prop + matched cell). */}
      {benchmarks && !benchmarks.kind && cell && renderBenchmarkCard(benchEntry)}

      {/* Playground link — scrollIntoView, not an href, so the hash (which
          carries the selection) isn't overwritten. */}
      {(isDynamic ? config.showPlaygroundLink === true : config.showPlaygroundLink !== false) && (
        <div
          className="sg-dep-footer-note"
          style={{
            padding: "6px 12px",
            fontSize: "var(--sg-text-sm)",
            color: "var(--sg-muted)",
            display: "flex",
            flexWrap: "wrap",
            alignItems: "center",
            gap: "2px 6px",
          }}
        >
          <span>Need to go beyond the verified matrix?</span>
          <button
            type="button"
            onClick={() => {
              const el = document.getElementById("playground");
              if (el) el.scrollIntoView({ behavior: scrollBehavior(), block: "start" });
            }}
            style={{
              background: "transparent",
              border: "none",
              padding: 0,
              color: "var(--sg-link)",
              cursor: "pointer",
              fontSize: "var(--sg-text-sm)",
              fontWeight: 600,
              display: "inline-flex",
              alignItems: "center",
              gap: "4px",
            }}
          >
            <span style={{ textDecoration: "underline", textUnderlineOffset: "0.34em", textDecorationThickness: "1px", textDecorationSkipInk: "none" }}>Open the Playground</span>
            {renderUiIcon("arrow-right", 12)}
          </button>
        </div>
      )}

      {/* Agentic long-context link (opt-in per page) — same scroll-only pattern. */}
      {agenticLink && (
        <div
          className="sg-dep-footer-note"
          style={{
            padding: "0 12px 6px",
            fontSize: "var(--sg-text-sm)",
            color: "var(--sg-muted)",
            display: "flex",
            flexWrap: "wrap",
            alignItems: "center",
            gap: "2px 6px",
          }}
        >
          <span>Need to serve agentic long-context workloads?</span>
          <button
            type="button"
            onClick={() => {
              const el = document.getElementById(agenticLink);
              if (el) el.scrollIntoView({ behavior: scrollBehavior(), block: "start" });
            }}
            style={{
              background: "transparent",
              border: "none",
              padding: 0,
              color: "var(--sg-link)",
              cursor: "pointer",
              fontSize: "var(--sg-text-sm)",
              fontWeight: 600,
              lineHeight: "1.55",
              textAlign: "left",
              display: "inline-flex",
              alignItems: "center",
            }}
          >
            <span
              style={{
                textDecoration: "underline",
                textUnderlineOffset: "0.34em",
                textDecorationThickness: "1px",
                textDecorationSkipInk: "none",
              }}
            >
              Jump to the Agentic Long-Context{" "}
              <span style={{ whiteSpace: "nowrap" }}>
                section
                <span
                  style={{
                    display: "inline-flex",
                    alignItems: "center",
                    verticalAlign: "-0.15em",
                    marginLeft: "4px",
                  }}
                >
                  {renderUiIcon("arrow-right", 12)}
                </span>
              </span>
            </span>
          </button>
        </div>
      )}
      </div>

      {/* cURL modal */}
      {modal === "curl" && (
        <div className="sg-modal-backdrop" popover="manual" ref={showInTopLayer} data-swap={modalSwap ? "true" : undefined} style={s.modalBackdrop} onPointerDown={onBackdropPointerDown} onClick={onBackdropClick}>
          <div ref={modalBoxRef} tabIndex={-1} role="dialog" aria-modal="true" aria-label="cURL example" className="sg-modal-box" style={s.modalBox} onClick={(e) => e.stopPropagation()}>
            <div className="sg-modal-head" style={s.modalHeader}>
              <div>
                <div style={s.modalTitle}>cURL example</div>
                <div style={s.modalSubtitle}>{modelName || "(unresolved)"}</div>
              </div>
              <button type="button" className="sg-modal-close-btn" style={s.modalCloseBtn} onClick={closeModal} aria-label="Close">
                {renderUiIcon("close")}
              </button>
            </div>
            <div className="sg-modal-body">
              <div style={s.commandWrap}>
                <div className="sg-cmd-modal-code-head" style={{ ...s.commandHeader, paddingLeft: "16px" }}>
                  <span style={{ fontFamily: "var(--sg-mono)", fontSize: "var(--sg-text-xs)", fontWeight: 600, lineHeight: 1.2, color: "var(--sg-muted)" }}>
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
            </div>
            <div className="sg-modal-foot" style={s.modalFooter}>
              <p style={s.modalFooterNote}>
                {curlFooterInfo.kind === "host-and-port" && (<>Host and port come from <span style={s.modalFooterCode}>CURL_HOST</span> and <span style={s.modalFooterCode}>{curlFooterInfo.portVar || "CURL_PORT"}</span>.</>)}
                {curlFooterInfo.kind === "host-routed" && (<>Host comes from <span style={s.modalFooterCode}>CURL_HOST</span>. Port <span style={s.modalFooterCode}>{curlFooterInfo.port}</span> is set by the PD router.</>)}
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
          </div>
        </div>
      )}

      {/* Env modal */}
      {modal === "env" && (
        <div className="sg-modal-backdrop" popover="manual" ref={showInTopLayer} data-swap={modalSwap ? "true" : undefined} style={s.modalBackdrop} onPointerDown={onBackdropPointerDown} onClick={onBackdropClick}>
          <div ref={modalBoxRef} tabIndex={-1} role="dialog" aria-modal="true" aria-label="Env and placeholder values" className="sg-modal-box" style={s.modalBox} onClick={(e) => e.stopPropagation()}>
            <div className="sg-modal-head" style={s.modalHeader}>
              <div style={s.modalTitle}>Env / placeholder values</div>
              <button type="button" className="sg-modal-close-btn" style={s.modalCloseBtn} onClick={closeModal} aria-label="Close">
                {renderUiIcon("close")}
              </button>
            </div>
            <div className="sg-modal-body">
            {placeholderGroups.curl.length > 0 && (
              <div>
                <div style={{ ...s.sectionHeading, marginTop: 0 }}>cURL placeholders</div>
                <div className="sg-modal-form-grid" style={s.formGrid}>
                  {placeholderGroups.curl.map(({ key, label }, fieldIndex) => {
                    const inputId = `sg-dep-env-curl-${key}`;
                    return (
                      <div key={key} style={s.formField}>
                        <label htmlFor={inputId} style={s.formLabel}>
                          <span>{label}</span>
                          <span style={s.formKeyBadge}>{key}</span>
                        </label>
                        <input
                          id={inputId}
                          className="sg-command-input"
                          style={s.formInput}
                          autoFocus={!isCoarsePointer() && fieldIndex === 0}
                          value={envDraft[key] ?? ""}
                          onChange={(e) => setEnvDraft({ ...envDraft, [key]: e.target.value })}
                        />
                      </div>
                    );
                  })}
                </div>
              </div>
            )}
            {placeholderGroups.command.length > 0 && (
              <div>
                <div style={s.sectionHeading}>Command placeholders</div>
                <div className="sg-modal-form-grid" style={s.formGrid}>
                  {placeholderGroups.command.map(({ key, label }, fieldIndex) => {
                    const inputId = `sg-dep-env-cmd-${key}`;
                    return (
                      <div key={key} style={s.formField}>
                        <label htmlFor={inputId} style={s.formLabel}>
                          <span>{label}</span>
                          <span style={s.formKeyBadge}>{key}</span>
                        </label>
                        <input
                          id={inputId}
                          className="sg-command-input"
                          style={s.formInput}
                          autoFocus={!isCoarsePointer() && placeholderGroups.curl.length === 0 && fieldIndex === 0}
                          value={envDraft[key] ?? ""}
                          onChange={(e) => setEnvDraft({ ...envDraft, [key]: e.target.value })}
                        />
                      </div>
                    );
                  })}
                </div>
              </div>
            )}
            </div>
            <div className="sg-modal-foot" style={s.modalFooter}>
              <p style={s.modalFooterNote}>
                Host, port, and token apply to every cookbook page. Other values apply to this page.
              </p>
              <div className="sg-modal-actions" style={s.modalActionGrid}>
                <button type="button" className="sg-command-action-btn" style={{ ...s.iconButton, ...s.modalActionBtn }} onClick={closeModal}><span>Cancel</span></button>
                <button type="button" style={s.primaryBtn} onClick={() => { saveEnv(envDraft); closeModal(); }}><span>Save</span></button>
              </div>
            </div>
          </div>
        </div>
      )}

      {/* "Reproduce" modal — benchmark commands for the current selection. */}
      {modal === "bench" && benchEntry && (() => {
        const bc = buildBenchCommands(benchEntry, sel);
        if (!bc) return null;
        const selSummary = [
          sel.hw && sel.hw.toUpperCase(),
          sel.variant,
          sel.quant && sel.quant.toUpperCase(),
          sel.strategy,
          sel.kvDsaPair,
          sel.nodes,
        ]
          .filter((part) => part !== undefined && part !== null && part !== "")
          .join(" / ");
        let selConc = null;
        let speedCmd = null;
        if (bc.speed) {
          selConc = bc.speed.concurrencies.includes(benchConc)
            ? benchConc : bc.speed.concurrencies[0];
          const w = bc.speed.workload;
          speedCmd = interpolate(bc.speed.template, {
            ...env,
            DATASET: w.dataset,
            ISL: w.isl,
            OSL: w.osl,
            MAX_CONCURRENCY: selConc,
            NUM_PROMPTS: bc.speed.numPromptsOf(selConc),
          }, modelName);
        }
        // Accuracy chip-selected; stale benchAcc falls back to the first eval.
        let selAcc = null;
        let accCmd = null;
        if (bc.accuracy.length > 0) {
          selAcc = bc.accuracy.find((a) => a.key === benchAcc) || bc.accuracy[0];
          accCmd = interpolate(selAcc.template, env, modelName);
        }
        return (
          <div className="sg-modal-backdrop" popover="manual" ref={showInTopLayer} data-swap={modalSwap ? "true" : undefined} style={s.modalBackdrop} onPointerDown={onBackdropPointerDown} onClick={onBackdropClick}>
            <div ref={modalBoxRef} tabIndex={-1} role="dialog" aria-modal="true" aria-label="Benchmark commands" className="sg-modal-box" style={s.modalBox} onClick={(e) => e.stopPropagation()}>
              <div className="sg-modal-head" style={s.modalHeader}>
                <div style={s.modalTitle}>Benchmark commands</div>
                <button type="button" className="sg-modal-close-btn" style={s.modalCloseBtn} onClick={closeModal} aria-label="Close">
                  {renderUiIcon("close")}
                </button>
              </div>
              <div className="sg-modal-body">
              <p style={{ fontSize: "var(--sg-text-xs)", lineHeight: 1.65, color: "var(--sg-muted)", margin: "0 0 12px" }}>
                For <code>{selSummary}</code>. Start the server with the Deploy command above, then run these against it.
              </p>

              {selAcc && (
                <div>
                  <div style={s.sectionHeading}>Accuracy</div>
                  {bc.accuracy.length > 1 && (
                    <div style={s.benchChipRow}>
                      <span style={{ fontSize: "var(--sg-text-xs)", opacity: 0.7 }}>Benchmark:</span>
                      {bc.accuracy.map((a) => (
                        <button
                          key={a.key}
                          type="button"
                          className="sg-command-visualizer-choice"
                          aria-pressed={a.key === selAcc.key}
                          style={{ ...s.benchChip, ...(a.key === selAcc.key ? s.benchChipActive : {}) }}
                          onClick={() => setBenchAcc(a.key)}
                        >
                          {a.label}
                        </button>
                      ))}
                    </div>
                  )}
                  <div style={{ ...s.commandWrap, marginBottom: 6 }}>
                    <div className="sg-cmd-modal-code-head" style={{ ...s.commandHeader, paddingLeft: "16px" }}>
                      <span style={{ fontSize: "var(--sg-text-xs)", lineHeight: 1.2, opacity: 0.7 }}>{selAcc.label}</span>
                      <button
                        type="button"
                        className="sg-command-action-btn"
                        data-copied={benchCopied === "acc" ? "true" : undefined}
                        data-copy-failed={benchCopied === "acc:failed" ? "true" : undefined}
                        style={s.iconButton}
                        onClick={() => copyBench("acc", accCmd)}
                      >
                        {renderCopyLabel(benchCopied === "acc" ? "copied" : benchCopied === "acc:failed" ? "failed" : false)}
                      </button>
                    </div>
                    <pre className="sg-cmd-pre" style={s.commandPre}>{accCmd}</pre>
                  </div>
                  {bc.accuracy.length > 1 && (
                    <p style={{ fontSize: "var(--sg-text-xs)", opacity: 0.7, margin: "0 0 4px" }}>
                      Switch the benchmark chip to see each evaluation command.
                    </p>
                  )}
                </div>
              )}

              {bc.speed && (
                <div>
                  <div style={s.sectionHeading}>Speed</div>
                  {bc.speed.concurrencies.length > 1 && (
                    <div style={s.benchChipRow}>
                      <span style={{ fontSize: "var(--sg-text-xs)", opacity: 0.7 }}>Max concurrency:</span>
                      {bc.speed.concurrencies.map((c) => (
                        <button
                          key={c}
                          type="button"
                          className="sg-command-visualizer-choice"
                          aria-pressed={c === selConc}
                          style={{ ...s.benchChip, ...(c === selConc ? s.benchChipActive : {}) }}
                          onClick={() => setBenchConc(c)}
                        >
                          {c}
                        </button>
                      ))}
                    </div>
                  )}
                  <div style={{ ...s.commandWrap, marginBottom: 6 }}>
                    <div className="sg-cmd-modal-code-head" style={{ ...s.commandHeader, paddingLeft: "16px" }}>
                      <span style={{ fontSize: "var(--sg-text-xs)", lineHeight: 1.2, opacity: 0.7 }}>max-concurrency = {selConc}</span>
                      <button
                        type="button"
                        className="sg-command-action-btn"
                        data-copied={benchCopied === "speed" ? "true" : undefined}
                        data-copy-failed={benchCopied === "speed:failed" ? "true" : undefined}
                        style={s.iconButton}
                        onClick={() => copyBench("speed", speedCmd)}
                      >
                        {renderCopyLabel(benchCopied === "speed" ? "copied" : benchCopied === "speed:failed" ? "failed" : false)}
                      </button>
                    </div>
                    <pre className="sg-cmd-pre" style={s.commandPre}>{speedCmd}</pre>
                  </div>
                  <p style={{ fontSize: "var(--sg-text-xs)", color: "var(--sg-muted)", margin: "0 0 4px" }}>
                    One command: switch the concurrency chip (or edit <code>--max-concurrency</code>) to reproduce each Speed column.
                  </p>
                </div>
              )}
              </div>
              <div className="sg-modal-foot" style={s.modalFooter}>
                <p style={s.modalFooterNote}>
                  Edit <span style={s.modalFooterCode}>CURL_HOST</span> / <span style={s.modalFooterCode}>CURL_PORT</span> in the Env panel.
                </p>
                <button type="button" className="sg-command-action-btn" style={s.iconButton} onClick={() => openModal("env")}>
                  {renderUiIcon("env")}
                  <span>Open Env</span>
                </button>
              </div>
            </div>
          </div>
        );
      })()}
    </div>
  );
};
