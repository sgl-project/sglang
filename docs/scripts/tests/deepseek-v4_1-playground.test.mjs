// Run with: node --test docs/scripts/tests/deepseek-v4_1-playground.test.mjs
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";

const root = new URL("../../", import.meta.url);
const configSource = readFileSync(
  new URL("src/snippets/configs/deepseek-ai/deepseek-v4_1.jsx", root),
  "utf8",
);
const configLiteral = configSource
  .slice(configSource.indexOf("export const config =") + "export const config =".length)
  .trim()
  .replace(/;\s*$/, "");
const config = new Function(`return (${configLiteral});`)();

const playgroundSource = readFileSync(
  new URL("src/snippets/_playground.jsx", root),
  "utf8",
);
const speculativeHelperStart = playgroundSource.indexOf("  const isSpeculativeFlag =");
const speculativeHelperEnd = playgroundSource.indexOf("\n  // Strategy a cell's flags", speculativeHelperStart);
assert.ok(
  speculativeHelperStart >= 0 && speculativeHelperEnd > speculativeHelperStart,
  "Could not locate the speculative preset helpers",
);
const applySpeculativeOption = new Function(
  "cpEnabledIn",
  `${playgroundSource.slice(speculativeHelperStart, speculativeHelperEnd)}\nreturn applySpeculativeOption;`,
)((flags) => flags.some((flag) => flag.startsWith("--attn-cp-size")));
const rendererStart = playgroundSource.indexOf("  const renderCommandLines =");
const rendererEnd = playgroundSource.indexOf("\n  // ===", rendererStart);
assert.ok(rendererStart >= 0 && rendererEnd > rendererStart, "Could not locate renderCommandLines");
const rendererSource = playgroundSource.slice(rendererStart, rendererEnd);
const renderCommandLines = new Function(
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
  `${rendererSource}\nreturn renderCommandLines;`,
)(
  config,
  (selection) => config.modelNames[`${selection.variant}|${selection.quant}`] || "test-model",
  (text, values, modelName) => text
    .replace(/\{\{([A-Z0-9_]+)\}\}/g, (_, key) => values[key] ?? `{{${key}}}`)
    .replaceAll("{{MODEL_NAME}}", modelName),
  (nodes) => Number.parseInt(nodes, 10) || 1,
  ["--attn-dp-size", "--attention-data-parallel-size"],
  {},
  config.playgroundFeatures || {},
  () => null,
  () => null,
  () => true,
);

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

test("A5 Playground Python mode uses the configured setup and launch hooks", () => {
  const command = renderCommandLines(cell, cell.flags, cell.env, selection, envValues, null, "python");
  assert.ok(command.includes("source /usr/local/Ascend/ascend-toolkit/latest/set_env.sh"));
  assert.ok(command.includes("source /usr/local/Ascend/nnal/atb/set_env.sh"));
  assert.ok(command.includes("python3 -m sglang.launch_server"));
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
  assert.ok(command.includes("--speculative-num-draft-tokens 6"));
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
