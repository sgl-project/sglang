// Guards every AgentX snippet under src/snippets/agentx/ against depending on
// file-level helpers, above or below the export.
//
// Mintlify's `mint dev` evaluates only the exported object, so an export that reads
// another top-level name blanks the page with `ReferenceError: <name> is not defined`
// (#56358). `mint broken-links` does not run snippet JS, so CI needs this check.
//
//   node --test docs/scripts/tests/agentx-snippets-selfcontained.test.mjs

import assert from "node:assert/strict";
import { readFileSync, readdirSync } from "node:fs";
import { join, relative } from "node:path";
import { fileURLToPath } from "node:url";
import test from "node:test";
import vm from "node:vm";

const docs = fileURLToPath(new URL("../..", import.meta.url));
const agentxDir = join(docs, "src/snippets/agentx");

const files = readdirSync(agentxDir, { recursive: true })
  .filter((path) => path.endsWith(".jsx"))
  .map((path) => join(agentxDir, path))
  .sort();

// The export statement alone (without `export`, and without the rest of the file).
// It ends at the first `;`, or at a line break before a line that starts at column 0 with
// a statement (not a closing bracket or a continuation like `.map`), where the text so far
// parses as a complete statement. A `;` inside a string, comment, or nested block is skipped
// (that prefix is a SyntaxError).
const exportStatement = (source) => {
  const start = source.search(/^export\s+const\s+\w+\s*=/m);
  if (start === -1) throw new Error("no `export const` statement found");
  const code = source.slice(start).replace(/^export\s+/, "");
  for (const { 0: token, index } of code.matchAll(/;|\n(?=[^\s)}\]])(?![.,?:=&|<>%^*+\-([`])/g)) {
    const end = token === ";" ? index + 1 : index;
    try {
      new vm.Script(code.slice(0, end));
      return code.slice(0, end);
    } catch (err) {
      if (!(err instanceof SyntaxError)) throw err;
      // Not a complete statement yet; try the next boundary.
    }
  }
  throw new Error("export statement has no end");
};

// The error thrown when the export is evaluated alone, or null if it evaluates cleanly.
const isolatedError = (source) => {
  try {
    vm.runInNewContext(exportStatement(source), {});
    return null;
  } catch (err) {
    return err;
  }
};

test("agentx snippets were found", () => {
  assert.ok(files.length > 0, `no .jsx files under ${relative(docs, agentxDir)}`);
});

for (const file of files) {
  const name = relative(agentxDir, file);
  test(`${name} exports a self-contained object`, () => {
    const err = isolatedError(readFileSync(file, "utf8"));
    assert.equal(err, null, `${name}: ${err?.name}: ${err?.message}`);
  });
}

// [source, whether the export must be reported as not self-contained]
const cases = {
  "helper above the export": ["const a = 1;\nexport const x = { a };", true],
  "function helper below the export (hoisted)": ["export const x = { a: f() };\nfunction f() { return 1; }", true],
  "const helper below the export": ["export const x = { a: b };\nconst b = 1;", true],
  "no `;`, function helper below the export": ["export const x = { a: f() }\nfunction f() { return 1; }", true],
  "no `;`, next line continues the expression": ["const y = 1;\nexport const x = [1]\n.map((n) => n + y);", true],
  "name inside a template interpolation": ["const b = 1;\nexport const x = { s: `a${b}` };", true],
  "`;` and braces in strings and comments": ["export const x = { s: 'a;}', /* ; */ t: 1 };", false],
  "code after the export is not run": ["export const x = { a: 1 };\nthrow new Error('no');", false],
};
for (const [name, [source, reported]] of Object.entries(cases)) {
  test(`${name} ${reported ? "is reported" : "passes"}`, () => {
    assert.equal(isolatedError(source)?.name, reported ? "ReferenceError" : undefined);
  });
}

test("a file without `export const` fails instead of passing", () => {
  assert.throws(() => exportStatement("export default { a: 1 };\n"), /no `export const`/);
});

test("a non-syntax error from the scanner is not swallowed", () => {
  // Only SyntaxError means "not complete yet"; anything else must propagate.
  const original = vm.Script;
  vm.Script = class {
    constructor() {
      throw new RangeError("boom");
    }
  };
  try {
    assert.throws(() => exportStatement("export const x = { a: 1 };"), RangeError);
  } finally {
    vm.Script = original;
  }
});
