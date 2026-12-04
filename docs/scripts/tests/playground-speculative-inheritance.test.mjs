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
  ${slice("  const renderCommandLines", "  // 7b.")}
  return { speculative, helpers, renderCommandLines, computeDiff, findMatchingCell };
`);

const { config } = await import(
  "data:text/javascript," + encodeURIComponent(readSnippet("configs/Qwen/qwen4.jsx"))
);

const sel = { hw: "dgx-spark", variant: "35b-a3b", quant: "fp8", strategy: "dflash2" };
const cell = config.cells.find(({ match }) =>
  Object.entries(sel).every(([key, value]) => match[key] === value));
assert.ok(cell?.verified, "Expected the verified DGX Spark FP8 DFlash2 recipe");

const { speculative, helpers, renderCommandLines, computeDiff, findMatchingCell } =
  createEngine(config);
const fc = config.playgroundFeatures.speculative;
const derived = speculative.deriveFromBase(cell, fc, helpers);
const applyPreset = (value) =>
  speculative.apply({
    flags: cell.flags, env: cell.env, value, fc, sel, h: helpers, derived,
  });

test("Selecting DFlash2 on the verified DGX Spark FP8 DFlash2 recipe is a no-op", () => {
  assert.equal(derived, "dflash2");
  const { flags, env } = applyPreset("dflash2");
  const placeholders = Object.fromEntries(Object.entries(config.placeholders)
    .map(([key, value]) => [key, value.default]));
  const baseCommand = renderCommandLines(cell, cell.flags, cell.env, sel, placeholders);
  const playgroundCommand = renderCommandLines(cell, flags, env, sel, placeholders);

  assert.deepEqual({
    diff: computeDiff(baseCommand, playgroundCommand).filter(({ kind }) => kind !== "unchanged"),
    verified: Boolean(findMatchingCell(config.cells, sel, env, flags)?.verified),
  }, {
    diff: [],
    verified: true,
  });
});

test("Turning off speculative decoding removes the DFlash2 flags", () => {
  const dflashFlags = fc.options.find(({ id }) => id === "dflash2").flags;
  assert.deepEqual(applyPreset("off"), {
    flags: cell.flags.filter((flag) => !dflashFlags.includes(flag)),
    env: cell.env,
  });
});

test("Switching to NEXTN / MTP replaces the DFlash2 flags", () => {
  const dflashFlags = fc.options.find(({ id }) => id === "dflash2").flags;
  const mtpFlags = fc.options.find(({ id }) => id === "mtp").flags;
  const expected = cell.flags.filter((flag) => !dflashFlags.includes(flag));
  expected.splice(expected.findIndex((flag) => flag.startsWith("--host ")), 0, ...mtpFlags);
  assert.deepEqual(applyPreset("mtp"), { flags: expected, env: cell.env });
});
