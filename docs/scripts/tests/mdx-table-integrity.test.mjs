import assert from "node:assert/strict";
import { readdirSync, readFileSync, statSync } from "node:fs";
import { join, relative } from "node:path";
import test from "node:test";
import { fileURLToPath } from "node:url";

const DOCS_ROOT = fileURLToPath(new URL("../../", import.meta.url));
const HTML_LBRACE = "\u0026#123" + String.fromCharCode(59);
const HTML_RBRACE = "\u0026#125" + String.fromCharCode(59);

function walkMdx(dir, out = []) {
  for (const name of readdirSync(dir)) {
    if (name === "node_modules" || name.startsWith(".")) continue;
    const full = join(dir, name);
    const st = statSync(full);
    if (st.isDirectory()) walkMdx(full, out);
    else if (name.endsWith(".mdx")) out.push(full);
  }
  return out;
}

test("Cookbook MDX pages use Accordion instead of raw HTML <details> blocks", () => {
  const cookbookFiles = walkMdx(join(DOCS_ROOT, "cookbook"));
  const hits = [];
  for (const file of cookbookFiles) {
    const src = readFileSync(file, "utf8");
    const stripped = src.replace(/`{3,}[\s\S]*?`{3,}/g, "");
    if (/<details\b/i.test(stripped)) {
      hits.push(relative(DOCS_ROOT, file));
    }
  }
  assert.deepEqual(
    hits,
    [],
    `Raw <details> blocks drop from Mintlify HTML, convert to <Accordion>: ${hits.join(", ")}`,
  );
});

test("MDX table cells protect CLI flags and JSON/dict literals from Smartypants", () => {
  const mdxFiles = walkMdx(DOCS_ROOT);
  const violations = [];
  const jsonEntityRe = new RegExp(HTML_LBRACE + "[^&]*[\x22\x27][^&]*" + HTML_RBRACE, "g");
  const inlineCodeRe = new RegExp("\\x60[^\\x60]*\\x60", "g");
  for (const file of mdxFiles) {
    const src = readFileSync(file, "utf8");
    for (const m of src.matchAll(/<td\b[^>]*>([\s\S]*?)<\/td>/g)) {
      const cell = m[1];
      // Strip inline backtick code spans and JSX string expressions.
      const bare = cell
        .replace(inlineCodeRe, "")
        .replace(/\{\s*\x22(?:[^\x22\\]|\\.)*\x22\s*\}/g, "")
        .replace(/\{\s*\x27(?:[^\x27\\]|\\.)*\x27\s*\}/g, "");
      const badFlags = bare.match(/(?:^|[\s(>])--[a-z][a-z0-9-]+/g) || [];
      const badJson = bare.match(jsonEntityRe) || [];
      if (badFlags.length || badJson.length) {
        const line = src.slice(0, m.index).split("\n").length;
        violations.push(`${relative(DOCS_ROOT, file)}:${line} (${[...badFlags, ...badJson].join(", ")})`);
      }
    }
  }
  assert.deepEqual(
    violations,
    [],
    `Protect --flags and JSON/dict examples inside <td> cells:\n${violations.join("\n")}`,
  );
});
