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

const { config } = await import(
  "data:text/javascript," + encodeURIComponent(readSnippet("configs/Qwen/qwen4.jsx"))
);

test("Selecting DFlash2 on the verified DGX Spark FP8 DFlash2 recipe is a no-op", () => {
  const sel = { hw: "dgx-spark", variant: "35b-a3b", quant: "fp8", strategy: "dflash2" };
  const cell = config.cells.find(({ match }) =>
    Object.entries(sel).every(([key, value]) => match[key] === value));
  assert.ok(cell?.verified, "Expected the verified DGX Spark FP8 DFlash2 recipe");

  const { speculative, helpers } = createEngine(config);
  const fc = config.playgroundFeatures.speculative;
  const derived = speculative.deriveFromBase(cell, fc, helpers);
  assert.equal(derived, "dflash2");

  const expected = { flags: [...cell.flags], env: [...cell.env] };
  const result = speculative.apply({
    flags: cell.flags, env: cell.env, value: "dflash2", fc, sel, h: helpers, derived,
  });
  assert.deepEqual(result, expected);
});
