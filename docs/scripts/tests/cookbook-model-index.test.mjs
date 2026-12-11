import assert from "node:assert/strict";
import { mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import test from "node:test";

import { buildIndex, parseFrontmatter } from "../gen_cookbook_model_index.mjs";

test("the committed index matches the page tags", () => {
  const { source, failures } = buildIndex();
  assert.deepEqual(failures, []);
  const committed = readFileSync(new URL("../../src/snippets/cookbook/model-index.jsx", import.meta.url), "utf8");
  assert.equal(committed, source, "run node docs/scripts/gen_cookbook_model_index.mjs");
});

test("frontmatter lists parse in flow and block form", () => {
  const data = parseFrontmatter([
    "---",
    "title: \"Model: X\"",
    "description: >-",
    "  First line",
    "  second line",
    "    indented line",
    "summary: Wrapped",
    '  "quoted"',
    'quoted_wrap: "Line one',
    '  line two"',
    "metatags:",
    "    description: 'It''s nested'",
    "modalities: [video, \"audio\",]   # required: what the model outputs",
    "use_cases: # optional",
    "  - robotics",
    "---",
    "body",
  ].join("\n"));
  assert.equal(data.title, "Model: X");
  assert.equal(data.description, "First line second line\n  indented line");
  assert.equal(data.summary, 'Wrapped "quoted"');
  assert.equal(data.quoted_wrap, "Line one line two");
  assert.equal(data.metatags.description, "It's nested");
  assert.deepEqual(data.modalities, ["video", "audio"]);
  assert.deepEqual(data.use_cases, ["robotics"]);
  assert.equal(Array.isArray(parseFrontmatter("---\nmodalities: [video\n---\n").modalities), false);
});

// A two-page Cookbook with one browse page, laid out like the real one.
const fixture = (pages, browse) => {
  const dir = mkdtempSync(join(tmpdir(), "cookbook-index-"));
  const write = (path, text) => {
    mkdirSync(dirname(join(dir, path)), { recursive: true });
    writeFileSync(join(dir, path), text);
  };
  const vendor = (group, page) => ({ group, pages: [page] });
  write("docs.json", JSON.stringify({
    navigation: {
      tabs: [{
        tab: "Cookbook",
        groups: [{
          group: "Cookbook",
          pages: [
            { group: "Diffusion Models", pages: ["cookbook/diffusion/intro", vendor("Acme", "cookbook/diffusion/Acme/Policy"), vendor("Zed", "cookbook/diffusion/Zed/World")] },
            { group: "Browse", pages: ["cookbook/browse/page"] },
          ],
        }],
      }],
    },
  }));
  write("cookbook/diffusion/intro.mdx", pages.intro ?? "---\ntitle: Overview\n---\n");
  write("cookbook/diffusion/Acme/Policy.mdx", `---\ntitle: Policy\ndescription: Acts.\n${pages.policy}---\n`);
  write("cookbook/diffusion/Zed/World.mdx", `---\ntitle: World\ndescription: Rolls out.\n${pages.world}---\n`);
  write("cookbook/browse/page.mdx", `---\ntitle: Browse\n---\n${browse}`);
  try {
    return buildIndex(dir);
  } finally {
    rmSync(dir, { recursive: true, force: true });
  }
};
const SECTIONS = ["video", "action", "text", "image", "audio", "3d"]
  .map((tag) => `<ModelsByTag modality="${tag}" />`)
  .concat(['<ModelsByTag useCase="robotics" modality="action" />', '<ModelsByTag useCase="robotics" modality="video" />'])
  .join("\n");
const ok = { policy: "modalities: [action]\nuse_cases: [robotics]\n", world: "modalities: [video]\nuse_cases: [robotics]\n" };
// Sections for tags no fixture page carries would fail "matches no model page".
const sections = (tags) => SECTIONS.split("\n").filter((line) => tags.some((tag) => line.includes(`"${tag}"`))).join("\n");

test("a fixture with valid tags builds in sidebar order", () => {
  const { models, failures } = fixture(ok, sections(["action", "video", "robotics"]));
  assert.deepEqual(failures.filter((f) => !/no <ModelsByTag> lists modalities tag/.test(f)), []);
  assert.deepEqual(models.map((m) => [m.title, m.section, m.vendor, m.modalities]), [
    ["Policy", "Diffusion Models", "Acme", ["action"]],
    ["World", "Diffusion Models", "Zed", ["video"]],
  ]);
});

test("unknown, missing and stray tags fail", () => {
  const { failures } = fixture(
    { policy: "modalities: [actions]\n", world: "use_cases: [robotics]\n", intro: "---\ntitle: Overview\nmodalities: [text]\n---\n" },
    sections(["action", "video", "robotics"]),
  );
  const has = (pattern) => assert.ok(failures.some((f) => pattern.test(f)), `${pattern} not in\n${failures.join("\n")}`);
  has(/Policy\.mdx: unknown modalities tag "actions"/);
  has(/World\.mdx: missing `modalities`/);
  has(/intro\.mdx: declares `modalities` but is not a model page/);
});

test("filters must name known tags, match a page, and cover every tagged page", () => {
  const { failures } = fixture(
    { policy: "modalities: [action, image]\nuse_cases: [robotics]\n", world: "modalities: [video]\n" },
    "<ModelsByTag modality=\"action\" />\n<ModelsByTag modality=\"video\" />\n<ModelsByTag modality = 'image' />\n"
      + '<ModelsByTag modality="vidoe" />\n<ModelsByTag useCase="robotics" modality="video" />\n'
      + '{/* <ModelsByTag modality="3d" /> */}\n```mdx\n<ModelsByTag modality="3d" />\n````',
  );
  const has = (pattern) => assert.ok(failures.some((f) => pattern.test(f)), `${pattern} not in\n${failures.join("\n")}`);
  has(/<ModelsByTag modality="vidoe"> is not a modalities tag/);
  has(/<ModelsByTag modality="video" useCase="robotics"> matches no model page/);
  has(/Policy\.mdx: tagged use_cases "robotics", but no <ModelsByTag> for that tag lists the page/);
  has(/no <ModelsByTag> lists modalities tag "3d"/);
  assert.equal(failures.some((f) => /modalities tag "image"/.test(f)), false);
  const masked = fixture(ok, '<ModelsByTag modality="video" />\n<ModelsByTag useCase = "robotics" modality="action" />');
  assert.ok(masked.failures.some((f) => /no <ModelsByTag> lists modalities tag "action"/.test(f)));
});
