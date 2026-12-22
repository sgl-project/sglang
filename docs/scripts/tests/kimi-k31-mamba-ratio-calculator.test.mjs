import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { test } from "node:test";

const root = new URL("../../", import.meta.url);
const calculatorSource = readFileSync(
  new URL("src/snippets/_kimi_k31_mamba_ratio_calculator.jsx", root),
  "utf8"
);

const extractDerive = (length) => {
  const start = calculatorSource.indexOf("  const derive = (flags, env) => {");
  const end = calculatorSource.indexOf("\n  // Two evaluations:", start);
  assert.ok(start >= 0 && end > start, "Could not locate derive() in Kimi-K3.1 calculator");
  return new Function("length", `${calculatorSource.slice(start, end)}\nreturn derive;`)(length);
};

test("Kimi-K3.1 Mamba ratio calculator defaults omitted host-receive threshold to 1", () => {
  const derive = extractDerive(32768);
  const baseFlags = [
    "--tp-size 8",
    "--dcp-size 8",
    "--speculative-algorithm DFLASH",
    "--speculative-draft-attention-backend cutedsl_mla",
    "--enable-linear-replayssm-spec",
    "--speculative-dflash-block-size 8",
  ];

  const omitted = derive(baseFlags, []);
  const explicitDefault = derive(
    [...baseFlags, "--disaggregation-decode-host-receive-threshold 1"],
    []
  );
  const disabledByThreshold = derive(
    [...baseFlags, "--disaggregation-decode-host-receive-threshold 0.5"],
    []
  );
  const disabledByZero = derive(
    [...baseFlags, "--disaggregation-decode-host-receive-threshold 0"],
    []
  );
  const disabledByEnv = derive(baseFlags, ["SGLANG_ENABLE_DFLASH_DRAFT_KV_RING=0"]);

  assert.equal(omitted.ringOn, true);
  assert.equal(explicitDefault.ringOn, true);
  assert.equal(omitted.ratio, explicitDefault.ratio);

  assert.equal(disabledByThreshold.ringOn, false);
  assert.equal(disabledByZero.ringOn, false);
  assert.equal(disabledByEnv.ringOn, false);
  assert.equal(disabledByThreshold.ratio, disabledByEnv.ratio);
  assert.ok(
    omitted.ratio > disabledByThreshold.ratio,
    `Expected ring-enabled ratio (${omitted.ratio}) > ring-disabled ratio (${disabledByThreshold.ratio})`
  );
});
