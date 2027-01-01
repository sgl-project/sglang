// Single source of truth for redundant CLI/platform default flags in diffusion
// commandBuilder recipes. Imported by check_cookbook_configs.mjs and unit tests.

export const AMD_HARDWARE = new Set(["mi300x", "mi325x", "mi350x", "mi355x", "rocm"]);

export const TRIVIAL_DEFAULT_FLAG_PATTERNS = [
  /^--host(?:=|\s+)127\.0\.0\.1$/,
  /^--port(?:=|\s+)30000$/,
  /^--num-gpus(?:=|\s+)1$/,
  /^--tp-size(?:=|\s+)1$/,
  /^--ulysses-degree(?:=|\s+)1$/,
  /^--ring-degree(?:=|\s+)1$/,
  /^--kv-gather-degree(?:=|\s+)1$/,
  /^--performance-mode(?:=|\s+)auto$/,
  /^--warmup-mode(?:=|\s+)server$/,
  /^--encoder-parallel(?:=|\s+)auto$/,
  /^--backend(?:=|\s+)sglang$/,
];

// Config updated in a parallel PR; remove once it lands.
export const DIFFUSION_DEFAULT_FLAG_SKIP = new Set([
  "snippets/configs/SandAI/magi-2-base.jsx",
]);

const splitFlagLines = (flags) =>
  flags
    .flatMap((flag) => flag.split(/\s*\\\n\s*/))
    .map((part) => part.trim())
    .filter(Boolean);

const flagValue = (parts, name) => {
  const rx = new RegExp(`^--${name}(?:=|\\s+)(\\S+)$`);
  for (const part of parts) {
    const match = rx.exec(part);
    if (match) return match[1];
  }
  return null;
};

/**
 * Return every flag in `flags` that equals a CLI/platform default and carries
 * no runtime override effect.
 *
 * Contextual exemptions (verified against ServerArgs):
 * - `--sp-degree 1` is allowed when it suppresses auto-CFG / implicit SP
 *   allocation in `_resolve_cfg_and_sp_degrees`: `num_gpus > tp_size`, no
 *   explicit CFG/Ulysses/Ring degree, and `--performance-mode` is not `manual`.
 * - `--attention-backend aiter` on AMD/ROCm is allowed when `--ring-degree > 1`
 *   because `_adjust_attention_backend` forces `fa` for Ring before running
 *   `_set_default_attention_backend()`, and forbidden otherwise.
 */
export const findRedundantDiffusionFlags = (flags, { hw } = {}) => {
  const parts = splitFlagLines(flags);
  const numGpus = Number(flagValue(parts, "num-gpus") ?? 1);
  const tpSize = Number(flagValue(parts, "tp-size") ?? 1);
  const ringDegree = Number(flagValue(parts, "ring-degree") ?? 1);
  const perfMode = (flagValue(parts, "performance-mode") ?? "auto").toLowerCase();
  const hasExplicitCfgOrSpAxis = parts.some((part) =>
    /^--(?:cfg-parallel-size|enable-cfg-parallel|ulysses-degree|ring-degree)(?:$|[=\s])/.test(part),
  );
  const spOneSuppressesAutoCfg =
    numGpus > tpSize && perfMode !== "manual" && !hasExplicitCfgOrSpAxis;
  const isAmd = typeof hw === "string" && AMD_HARDWARE.has(hw);

  const redundant = [];
  for (const part of parts) {
    if (TRIVIAL_DEFAULT_FLAG_PATTERNS.some((rx) => rx.test(part))) {
      redundant.push(part);
      continue;
    }
    if (/^--sp-degree(?:=|\s+)1$/.test(part) && !spOneSuppressesAutoCfg) {
      redundant.push(part);
      continue;
    }
    if (isAmd && /^--attention-backend(?:=|\s+)aiter$/.test(part) && !(ringDegree > 1)) {
      redundant.push(part);
    }
  }
  return redundant;
};
