// Run with: node --test docs/scripts/tests/deepseek-v4_1-playground.test.mjs
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";

const root = new URL("../../", import.meta.url);
const loadConfig = (name) => {
  const source = readFileSync(new URL(`src/snippets/configs/deepseek-ai/${name}.jsx`, root), "utf8");
  const literal = source
    .slice(source.indexOf("export const config =") + "export const config =".length)
    .trim()
    .replace(/;\s*$/, "");
  return new Function(`return (${literal});`)();
};
const config = loadConfig("deepseek-v4_1");

const playgroundSource = readFileSync(
  new URL("src/snippets/_playground.jsx", root),
  "utf8",
);
const speculativeHelperStart = playgroundSource.indexOf("  const applySpeculativeOption =");
const speculativeHelperEnd = playgroundSource.indexOf("\n  // Strategy a cell's flags", speculativeHelperStart);
assert.ok(
  speculativeHelperStart >= 0 && speculativeHelperEnd > speculativeHelperStart,
  "Could not locate applySpeculativeOption",
);
const applySpeculativeOption = new Function(
  "cpEnabledIn",
  `${playgroundSource.slice(speculativeHelperStart, speculativeHelperEnd)}\nreturn applySpeculativeOption;`,
)((flags) => flags.some((flag) => flag.startsWith("--attn-cp-size")));
const flagSelectStart = playgroundSource.indexOf("    flagSelects: {");
const flagSelectApplyStart = playgroundSource.indexOf("      apply: ", flagSelectStart);
const flagSelectApplyEnd = playgroundSource.indexOf("\n      },", flagSelectApplyStart);
assert.ok(flagSelectStart >= 0 && flagSelectApplyStart > flagSelectStart);
assert.ok(flagSelectApplyEnd > flagSelectApplyStart);
const applyFlagSelect = new Function(
  "flagSelectFacts",
  "flagSelectOptions",
  `return (${playgroundSource
    .slice(flagSelectApplyStart, flagSelectApplyEnd + "\n      }".length)
    .trimStart().replace(/^apply: /, "")});`,
)(() => ({}), (spec) => spec.options);
const rendererStart = playgroundSource.indexOf("  const renderCommandLines =");
const rendererEnd = playgroundSource.indexOf("\n  // ===", rendererStart);
assert.ok(rendererStart >= 0 && rendererEnd > rendererStart, "Could not locate renderCommandLines");
const rendererSource = playgroundSource.slice(rendererStart, rendererEnd);
const createRenderCommandLines = (cfg) => new Function(
  "config",
  "resolveModelName",
  "interpolate",
  "parseNnodes",
  "ATTN_DP_HEADS",
  "PD_PORTS",
  "pgFeatures",
  "findFlagArg",
  "resolveRouter",
  "matchConstraint",
  `${rendererSource}\nreturn renderCommandLines`,
)(
  cfg,
  (selection) => cfg.modelNames?.[`${selection.variant}|${selection.quant}`] || "test-model",
  (text, values, modelName) => text
    .replace(/\{\{([A-Z0-9_]+)\}\}/g, (_, key) => values[key] ?? `{{${key}}}`)
    .replaceAll("{{MODEL_NAME}}", modelName),
  (nodes) => Number.parseInt(nodes, 10) || 1,
  ["--attn-dp-size", "--attention-data-parallel-size"],
  {},
  cfg.playgroundFeatures || {},
  () => null,
  () => null,
  () => true,
);
const renderCommandLines = createRenderCommandLines(config);

const selection = {
  hw: "a5",
  variant: "flash-1017",
  quant: "fp4",
  strategy: "balanced",
  nodes: "single",
};
const cell = config.cells.find((candidate) =>
  candidate.match.hw === selection.hw
  && candidate.match.variant === selection.variant
  && candidate.match.quant === selection.quant
  && candidate.match.strategy === selection.strategy
  && candidate.match.nodes === selection.nodes,
);
assert.ok(cell, "A5 DeepSeek-V4.1 recipe was not found");
const envValues = {
  MODEL_PATH: "/models/dsv4.1",
  NODE0_IP: "192.168.25.209",
  NODE_RANK: "0",
  HCCL_INTERFACE: "lo",
  GLOO_INTERFACE: "lo",
  PORT: "30000",
  HF_TOKEN: "test-token",
};

test("A3 Flash-1017 renders the reduced W8A8 launch command", () => {
  const sel = { ...selection, hw: "a3", quant: "w8a8" };
  const recipe = config.cells.find(({ match }) =>
    Object.entries(sel).every(([key, value]) => match[key] === value),
  );
  assert.ok(recipe);
  const command = renderCommandLines(recipe, recipe.flags, recipe.env, sel,
    { ...envValues, A3_MODEL_PATH: "/models/w8a8" }, null, "python");
  for (const part of [
    "source /usr/local/Ascend/ascend-toolkit/latest/set_env.sh",
    "TORCH_EXTENSIONS_DIR=", "python3 -m sglang.launch_server",
    "--model-path /models/w8a8", "--tp-size 16", "--attn-dp-size 8",
    "--speculative-draft-model-path /models/w8a8",
    "--speculative-draft-model-quantization modelslim",
    "--speculative-algorithm DSPARK",
  ]) assert.ok(command.includes(part), part);
  assert.doesNotMatch(command, /SGLANG_DEFAULT_THINKING|DEEPEP_NORMAL_LONG_SEQ_ROUND|pkill/);
});

for (const [hw, quant, tp] of [["a3", "w4a8", 16], ["a5", "fp4", 8]]) {
  test(`Flash-1214 ${hw} uses the local checkpoint for static DSpark`, () => {
    const sel = { ...selection, hw, variant: "flash-1214", quant };
    const recipe = config.cells.find(({ match }) =>
      Object.entries(sel).every(([key, value]) => match[key] === value),
    );
    assert.ok(recipe);
    const inputs = Object.fromEntries(Object.entries(config.placeholders)
      .filter(([, spec]) => !spec.showWhen || spec.showWhen(sel))
      .map(([key, spec]) => [key, spec.default]));
    const command = renderCommandLines(recipe, recipe.flags, recipe.env, sel, inputs, null, "python");
    assert.doesNotMatch(command, /1017|\{\{/);
    assert.ok(command.includes("--model-path /path/to/DeepSeek-V4.1-Flash-1214"));
    assert.ok(command.includes(`--tp-size ${tp}`));
    assert.ok(command.includes(`--attn-dp-size ${tp}`));
    assert.ok(command.includes("--speculative-algorithm DSPARK"));
    assert.ok(command.includes("SGLANG_RAGGED_VERIFY_MODE=static"));
    assert.ok(command.includes("--served-model-name dsv41"));
    assert.ok(command.includes("--port 8001"));
    const curl = config.curl(sel).replace(/\{\{([A-Z0-9_]+)\}\}/g, (_, key) => inputs[key]);
    assert.ok(curl.includes(":8001/v1/chat/completions"));
    assert.ok(config.curl(sel).includes('"model": "dsv41"'));
    if (hw === "a3") {
      assert.ok(command.includes("--speculative-draft-model-path " + inputs.A3_1214_MODEL_PATH));
      assert.ok(command.includes("--speculative-draft-model-quantization modelslim"));
    }
  });
}

const v4Config = loadConfig("deepseek-v4");
for (const [cfg, select, variant, hw] of [
  [config, "dsparkBlockSize", "flash-1214", "a3"],
  [config, "dsparkBlockSize", "flash-1214", "a5"],
  [v4Config, "dsparkDraftTokens", "flash-official", "a3"],
  [v4Config, "dsparkDraftTokens", "pro-official", "a3"],
  [v4Config, "dsparkDraftTokens", "flash-official", "a5"],
]) {
  test(`${variant} ${hw} derives the verify window after changing DSpark block size`, () => {
    const recipe = cfg.cells.find(({ match }) => match.hw === hw && match.variant === variant);
    const sel = recipe.match;
    const fc = cfg.playgroundFeatures.flagSelects.filter(({ id }) => id === select);
    const h = {
      dpAttnOnIn: () => true,
      evaluateChip: () => ({ disabled: false }),
      findFlagArg: () => null,
      insertBeforeTail: (flags, additions) => [...flags, ...additions],
      stripEnvByPrefix: (env) => env,
    };
    for (const size of ["2", "auto"]) {
      const { flags } = applyFlagSelect({
        flags: recipe.flags, env: recipe.env, value: { [select]: size }, fc,
        sel: { ...sel, specAlgorithm: "DSPARK" }, h,
      });
      assert.ok(flags.includes("--speculative-algorithm DSPARK"));
      assert.ok(!flags.some((flag) => flag.startsWith("--speculative-num-draft-tokens ")));
      assert.equal(flags.find((flag) => flag.startsWith("--speculative-dspark-block-size ")),
        size === "auto" ? undefined : `--speculative-dspark-block-size ${size}`);
    }
  });
}

test("Ascend recipes select the V4.1 reasoning parser", () => {
  const ascend = config.cells.filter(({ match }) => ["a3", "a5"].includes(match.hw));
  assert.equal(ascend.length, 4);
  for (const { match, flags } of ascend) {
    assert.ok(flags.includes("--reasoning-parser deepseek-v41"), `${match.hw} ${match.variant}`);
  }
});

test("Flash-1214 Ascend launch and cURL use the same configured port", () => {
  for (const [hw, quant] of [["a3", "w4a8"], ["a5", "fp4"]]) {
    const sel = { ...selection, hw, variant: "flash-1214", quant };
    const recipe = config.cells.find(({ match }) =>
      Object.entries(sel).every(([key, value]) => match[key] === value),
    );
    const inputs = Object.fromEntries(Object.entries(config.placeholders)
      .map(([key, spec]) => [key, spec.default]));
    inputs.ASCEND_1214_PORT = "8123";
    const command = renderCommandLines(recipe, recipe.flags, recipe.env, sel, inputs, null, "python");
    const curl = config.curl(sel).replace(/\{\{([A-Z0-9_]+)\}\}/g, (_, key) => inputs[key]);
    assert.ok(command.includes("--port 8123"));
    assert.ok(curl.includes(":8123/v1/chat/completions"));
  }
});

test("A PD role points the Flash-1214 Ascend cURL at the router", () => {
  const start = playgroundSource.indexOf("  const curlPort =");
  const end = playgroundSource.indexOf("\n  const routerText =", start);
  assert.ok(start >= 0 && end > start, "Could not locate curlPort");
  const curlTextFor = new Function(
    "config", "base", "baseCell", "pdRouter", "PD_PORTS", "pdMode", "env", "modelName", "interpolate",
    `${playgroundSource.slice(start, end)}\nreturn curlText;`,
  );
  const router = config.playgroundFeatures.pdDisagg.router;
  const interpolate = (text, env) => text.replace(/{{(\w+)}}/g, (_, key) => env[key] ?? key);
  const env = { CURL_HOST: "localhost", CURL_PORT: "30000", ASCEND_1214_PORT: "8001" };
  const sel = { ...selection, variant: "flash-1214" };
  for (const [pdRouter, pdMode, port] of [[router, "prefill", router.port], [null, "off", 8001]]) {
    const curl = curlTextFor(config, sel, {}, pdRouter, {}, pdMode, env, "test-model", interpolate);
    assert.ok(curl.includes(`localhost:${port}/v1/chat/completions`), curl);
  }
});

test("Playground Env offers only the host and port fields that the selected recipe uses", () => {
  const start = playgroundSource.indexOf("  const placeholderGroups =");
  const end = playgroundSource.indexOf("\n  const handleSaveEnv", start);
  assert.ok(start >= 0 && end > start, "Could not locate placeholderGroups");
  const groupsFor = new Function(
    "config", "base", `${playgroundSource.slice(start, end)}\nreturn placeholderGroups;`,
  );
  const isEndpoint = (key) => /(^|_)(PORT|HOST|HOST_IP)$/.test(key);
  for (const recipe of config.cells) {
    const text = JSON.stringify([recipe.flags, recipe.env]) + config.curl(recipe.match);
    const used = Object.keys(config.placeholders)
      .filter((key) => isEndpoint(key) && text.includes(`{{${key}}}`));
    const offered = Object.values(groupsFor(config, recipe.match))
      .flat().map(({ key }) => key).filter(isEndpoint);
    assert.deepEqual(offered.sort(), used.sort(), JSON.stringify(recipe.match));
  }
});

test("A5 Playground Python mode uses the configured setup and launch hooks", () => {
  const command = renderCommandLines(cell, cell.flags, cell.env, selection, envValues, null, "python");
  assert.ok(command.includes("source /usr/local/Ascend/ascend-toolkit/latest/set_env.sh"));
  assert.ok(command.includes("source /usr/local/Ascend/nnal/atb/set_env.sh"));
  assert.ok(command.includes("sglang serve"));
  assert.ok(command.includes("HCCL_OP_EXPANSION_MODE=AIV"));
  assert.ok(command.includes("--attn-dp-size 8"));
  assert.doesNotMatch(command, /--enable-dp-attention|--dp-size 8/);
  assert.ok(command.includes("--model-path /models/dsv4.1"));
});

test("A5 Playground uses a shell-safe rendezvous address with default inputs", () => {
  const defaultValues = Object.fromEntries(
    Object.entries(config.placeholders).map(([key, placeholder]) => [key, placeholder.default]),
  );
  const command = renderCommandLines(cell, cell.flags, cell.env, selection, defaultValues, null, "python");

  assert.ok(command.includes("--dist-init-addr 127.0.0.1:5567"));
  assert.ok(command.includes("GLOO_SOCKET_IFNAME=lo"));
  assert.doesNotMatch(command, /--dist-init-addr <node-ip>:5567/);
});

test("A5 Playground DSpark selection emits its flags and environment", () => {
  const h = {
    evaluateChip: () => ({ disabled: false }),
    dpAttnOnIn: () => true,
    insertBeforeTail: (flags, additions) => [...flags, ...additions],
    stripEnvByPrefix: (env, prefixes) => {
      const keys = new Set(prefixes);
      return env.filter((entry) => !keys.has(entry.split("=")[0]));
    },
  };
  const fc = config.playgroundFeatures.speculative;
  const selected = applySpeculativeOption({
    flags: cell.flags,
    env: cell.env,
    value: "dspark-a5",
    fc,
    sel: selection,
    h,
    derived: undefined,
  });
  const command = renderCommandLines(cell, selected.flags, selected.env, selection, envValues, null, "python");

  assert.ok(command.includes("--speculative-algorithm DSPARK"));
  assert.ok(command.includes("--speculative-draft-attention-backend ascend"));
  assert.doesNotMatch(command, /--speculative-num-draft-tokens/);
  assert.ok(command.includes("--speculative-dspark-block-size 5"));
  assert.ok(command.includes("SGLANG_ENABLE_SPEC_V2=1"));
  assert.ok(command.includes("SGLANG_RAGGED_VERIFY_MODE=static"));
  assert.ok(command.includes("SGLANG_DSPARK_FAST_KERNEL=0"));

  const withoutDspark = applySpeculativeOption({
    flags: selected.flags,
    env: selected.env,
    value: "off",
    fc,
    sel: selection,
    h,
    derived: undefined,
  });
  assert.doesNotMatch(withoutDspark.flags.join("\n"), /--speculative-/);
  assert.doesNotMatch(withoutDspark.env.join("\n"), /SGLANG_(ENABLE_SPEC_V2|RAGGED_VERIFY_MODE|DSPARK_FAST_KERNEL)=/);
});

test("A5 Cookbook exposes only Python mode and has no A5 Docker recipe", () => {
  assert.deepEqual(config.runModes(selection), ["python"]);
  assert.equal(config.dockerImages.a5, undefined);
  assert.equal(config.dockerRunCommand, undefined);
  assert.equal(config.dockerMounts, undefined);
});

const helpersStart = playgroundSource.indexOf("  const matchConstraint =");
const helpersEnd = playgroundSource.indexOf("  // -------- Prefill-CP flag family", helpersStart);
const hicacheStart = playgroundSource.indexOf("    hicache: {");
const hicacheApplyStart = playgroundSource.indexOf("      apply: ", hicacheStart);
const hicacheApplyEnd = playgroundSource.indexOf("\n      render: ", hicacheApplyStart);
assert.ok(helpersStart >= 0 && helpersEnd > helpersStart);
assert.ok(hicacheStart >= 0 && hicacheApplyStart > hicacheStart && hicacheApplyEnd > hicacheApplyStart);
const hicacheApply = playgroundSource
  .slice(hicacheApplyStart + "      apply: ".length, hicacheApplyEnd)
  .trim()
  .replace(/,$/, "");
const { applyHiCache, h } = new Function(
  `${playgroundSource.slice(helpersStart, helpersEnd)}
return { applyHiCache: (${hicacheApply}), h: helpers };`,
)();
const hicacheConfig = config.playgroundFeatures.hicache;

function applyHiCacheForRole(cell, pdMode, enabled, baseFlags = cell.flags, fc = hicacheConfig) {
  const flags = h.stripFlagsByFirstToken(baseFlags, ["--disaggregation-mode"]);
  return applyHiCache({
    flags: pdMode === "off" ? flags : h.insertBeforeTail(flags, [`--disaggregation-mode ${pdMode}`]),
    env: cell.env || [],
    value: { enable: enabled, backend: null, writePolicy: "auto" },
    fc,
    sel: { ...cell.match, pdMode },
    h,
  }).flags;
}

const h200Recipe = (variant) => config.cells.find(({ match }) =>
  match.hw === "h200" && match.variant === variant
  && match.quant === "fp4" && match.strategy === "high-throughput" && match.nodes === "single"
);

test("DeepSeek-V4.1 Flash and 1017 decode commands omit HiCache even when enabled", () => {
  for (const variant of ["flash", "flash-1017"]) {
    const recipe = h200Recipe(variant);
    assert.ok(recipe, `Missing H200 recipe for ${variant}`);
    const flags = applyHiCacheForRole(recipe, "decode", true);
    assert.equal(h.findFlagArg(flags, "--disaggregation-mode"), "decode");
    assert.doesNotMatch(flags.join("\n"),
      /--enable-hierarchical-cache|--hicache-|--disaggregation-decode-enable-radix-cache/);
  }
});

test("DeepSeek-V4.1 keeps HiCache on aggregated and prefill and strips inherited flags on decode", () => {
  const recipe = h200Recipe("flash-1017");
  const aggregated = applyHiCacheForRole(recipe, "off", true);
  const prefill = applyHiCacheForRole(recipe, "prefill", true);
  for (const flags of [aggregated, prefill]) {
    assert.ok(h.hasFlag(flags, "--enable-hierarchical-cache"));
    assert.equal(h.findFlagArg(flags, "--hicache-ratio"), "2");
  }
  const decode = applyHiCacheForRole(recipe, "decode", null, prefill);
  assert.doesNotMatch(decode.join("\n"), /--enable-hierarchical-cache|--hicache-/);
});

test("HiCache configs without a role exclusion can still emit decode radix flags", () => {
  const recipe = h200Recipe("flash-1017");
  const { excludesPdModes, ...unrestrictedConfig } = hicacheConfig;
  const flags = applyHiCacheForRole(recipe, "decode", true, recipe.flags, unrestrictedConfig);
  assert.ok(h.hasFlag(flags, "--enable-hierarchical-cache"));
  assert.ok(h.hasFlag(flags, "--disaggregation-decode-enable-radix-cache"));
});

test("DeepSeek-V4 decode commands omit HiCache even when enabled", () => {
  const v4Source = readFileSync(
    new URL("src/snippets/configs/deepseek-ai/deepseek-v4.jsx", root),
    "utf8",
  );
  const v4Config = new Function(`return (${v4Source
    .slice(v4Source.indexOf("export const config =") + "export const config =".length)
    .trim()
    .replace(/;\s*$/, "")});`)();
  const recipe = v4Config.cells.find(({ match }) =>
    match.hw === "b200" && match.variant === "flash" && match.strategy === "low-latency"
  );
  assert.ok(recipe, "Missing DeepSeek-V4 B200 Flash low-latency recipe");
  const decode = applyHiCacheForRole(recipe, "decode", true, recipe.flags, v4Config.playgroundFeatures.hicache);
  assert.doesNotMatch(decode.join("\n"),
    /--enable-hierarchical-cache|--hicache-|--disaggregation-decode-enable-radix-cache/);
  const prefill = applyHiCacheForRole(recipe, "prefill", true, recipe.flags, v4Config.playgroundFeatures.hicache);
  assert.ok(h.hasFlag(prefill, "--enable-hierarchical-cache"));
});

test("Vera Rubin recipe uses the Hugging Face checkpoint and model context default", () => {
  const selection = { hw: "vera-rubin", variant: "flash-1017", quant: "fp4", strategy: "balanced", nodes: "single" };
  const source = readFileSync(new URL("src/snippets/_deployment.jsx", root), "utf8");
  const start = source.indexOf("// ==== COMMAND ENGINE ====");
  const end = source.indexOf("// ==== end COMMAND ENGINE ====");
  assert.ok(start >= 0 && end > start);
  const { findCell, renderCommand } = new Function(
    "config",
    source.slice(start, end) + "\nreturn { findCell, renderCommand };",
  )(config);
  const cell = findCell(config.cells, selection);
  assert.deepEqual(cell?.match, selection);
  const values = Object.fromEntries(
    Object.entries(config.placeholders).map(([key, placeholder]) => [key, placeholder.default]),
  );
  const command = renderCommand(cell, selection, values, "docker");
  for (const part of [
    "docker run --gpus all",
    "--network host",
    "nvcr.io/nvidia/sglang:26.11-py3",
    "-v ~/.cache/huggingface:/root/.cache/huggingface",
    "--model-path deepseek-ai/DeepSeek-V4.1-Flash-1017",
    "--tp 4",
    "--ep-size 4",
  ]) assert.ok(command.includes(part), part);
  for (const mode of ["docker", "python"]) {
    const rendered = renderCommand(cell, selection, values, mode);
    assert.ok(rendered.includes("--model-path deepseek-ai/DeepSeek-V4.1-Flash-1017"));
    assert.ok(!rendered.includes("--context-length"));
  }
});

test("Playground Docker mode emits HF_TOKEN only when declared in config.placeholders", () => {
  const nemotronSource = readFileSync(
    new URL("src/snippets/configs/nvidia/nemotron-3.5-decision.jsx", root),
    "utf8",
  );
  const nemotronConfig = new Function(`return (${nemotronSource
    .slice(nemotronSource.indexOf("export const config =") + "export const config =".length)
    .trim()
    .replace(/;\s*$/, "")})`)();
  const nemotronCell = nemotronConfig.cells[0];
  const noPlaceholdersConfig = { ...nemotronConfig, placeholders: undefined };
  const gatedConfig = {
    ...nemotronConfig,
    placeholders: {
      ...nemotronConfig.placeholders,
      HF_TOKEN: { target: "command", label: "HF token (Docker)", default: "<your-hf-token>" },
    },
  };
  for (const cfg of [nemotronConfig, noPlaceholdersConfig]) {
    const publicRender = createRenderCommandLines(cfg);
    for (const values of [
      { HOST_IP: "0.0.0.0", PORT: "30000" },
      { HOST_IP: "0.0.0.0", PORT: "30000", HF_TOKEN: "saved-token" },
    ]) {
      const cmd = publicRender(
        nemotronCell,
        nemotronCell.flags,
        nemotronCell.env || [],
        nemotronCell.match,
        values,
        null,
        "docker",
      );
      assert.doesNotMatch(cmd, /HF_TOKEN/);
      assert.ok(cmd.includes("-v ~/.cache/huggingface:/root/.cache/huggingface"));
    }
  }
  const gatedRender = createRenderCommandLines(gatedConfig);
  const gatedCmd = gatedRender(
    nemotronCell,
    nemotronCell.flags,
    nemotronCell.env || [],
    nemotronCell.match,
    { HOST_IP: "0.0.0.0", PORT: "30000", HF_TOKEN: "test-token" },
    null,
    "docker",
  );
  assert.ok(gatedCmd.includes('--env "HF_TOKEN=test-token"'));
});
