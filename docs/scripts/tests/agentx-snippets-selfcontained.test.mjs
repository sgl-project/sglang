// Guards every AgentX snippet under src/snippets/agentx/ against depending on
// file-level helpers. Hardware and vendor are not filtered; every file is checked.
//
// Mintlify's `mint dev` evaluates an exported snippet object on its own. Top-level
// `const`s in the same file are not in scope there, so an export that reads them
// blanks the whole page with `ReferenceError: <name> is not defined` (#56358).
// `mint broken-links` does not execute snippet JS, so CI needs this check.
//
// Zero dependencies. Runs the exported literal alone in an empty VM context.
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

const walk = (dir) =>
  readdirSync(dir, { withFileTypes: true }).flatMap((entry) =>
    entry.isDirectory() ? walk(join(dir, entry.name)) : [join(dir, entry.name)],
  );

const files = walk(agentxDir).filter((path) => path.endsWith(".jsx")).sort();

// The exported literal, with `export` removed, exactly as an isolated eval sees it.
const exportedSource = (source) => {
  const start = source.search(/^export\s+const\s+\w+\s*=/m);
  return start === -1 ? null : source.slice(start).replace(/^export\s+/, "");
};

test("agentx snippets were found", () => {
  assert.ok(files.length > 0, `no .jsx files under ${relative(docs, agentxDir)}`);
});

for (const file of files) {
  const name = relative(agentxDir, file);
  test(`${name} exports a self-contained object`, () => {
    const source = readFileSync(file, "utf8");
    const code = exportedSource(source);
    if (code === null) return; // not an `export const` snippet; nothing to isolate
    try {
      vm.runInNewContext(code, {});
    } catch (err) {
      // Rethrow with the file name so the CI log points at the snippet.
      throw new Error(`${name}: export is not self-contained: ${err.name}: ${err.message}`, { cause: err });
    }
  });
}
