import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import test from "node:test";

const readSnippet = (path) =>
  readFileSync(new URL(`../../src/snippets/${path}`, import.meta.url), "utf8");

const source = readSnippet("_playground.jsx");
const slice = (startMarker, endMarker) => {
  const start = source.indexOf(startMarker);
  const end = source.indexOf(endMarker, start);
  assert.ok(start >= 0 && end > start, `Missing Playground section: ${startMarker}`);
  return source.slice(start, end);
};

// Load the production command logic without mounting the surrounding JSX.
const createEngine = new Function("config", `
  ${slice("  const DIMENSIONS", "  const AXIS_HANDLERS")}
  const { speculative } = { ${slice("    speculative: {", "      render:")} } };
  return { speculative, helpers };
`);

const assertInheritedPreset = async (path, sel, preset, requiredFlag) => {
  const { config } = await import("data:text/javascript," + encodeURIComponent(readSnippet(path)));
  const cell = config.cells.find(({ match }) =>
    Object.entries(sel).every(([key, value]) => match[key] === value));
  assert.ok(cell?.verified, "Expected a verified recipe for this selection");
  if (requiredFlag) assert.ok(cell.flags.includes(requiredFlag));

  const { speculative, helpers } = createEngine(config);
  const fc = config.playgroundFeatures.speculative;
  const derived = speculative.deriveFromBase(cell, fc, helpers);
  assert.equal(derived, preset);

  const expected = { flags: [...cell.flags], env: [...cell.env] };
  const result = speculative.apply({
    flags: cell.flags, env: cell.env, value: preset, fc, sel, h: helpers, derived,
  });
  assert.deepEqual(result, expected);
};

test("Reselecting Qwen4 DFlash2 on DGX Spark FP8 is a no-op", () => {
  const sel = { hw: "dgx-spark", variant: "35b-a3b", quant: "fp8", strategy: "dflash2" };
  return assertInheritedPreset("configs/Qwen/qwen4.jsx", sel, "dflash2");
});

test("Reselecting DeepSeek DSpark on DGX Spark preserves the draft MoE backend", () => {
  const sel = {
    hw: "dgx-spark", variant: "flash-official", quant: "nvfp4", strategy: "balanced", nodes: "multi-2",
  };
  return assertInheritedPreset(
    "configs/deepseek-ai/deepseek-v4.jsx", sel, "dspark", "--speculative-moe-runner-backend b12x",
  );
});
