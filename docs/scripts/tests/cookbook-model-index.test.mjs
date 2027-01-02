import assert from "node:assert/strict";
import { existsSync, mkdirSync, mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join } from "node:path";
import test from "node:test";

import { buildIndex, parseFrontmatter, recencyFromLog, withTagRow } from "../gen_cookbook_model_index.mjs";

test("model families start collapsed under Overview and Browse Models stays last", () => {
  const docs = JSON.parse(readFileSync(new URL("../../docs.json", import.meta.url), "utf8"));
  const { groups } = docs.navigation.tabs.find((tab) => tab.tab === "Cookbook");
  assert.equal(groups[0].group, "Overview");
  const [intro, ...families] = groups[0].pages;
  assert.equal(intro, "cookbook/intro");
  assert.deepEqual(families.map((family) => family.group), ["Autoregressive Models", "Diffusion Models"]);
  assert.ok(families.every((family) => !family.expanded));
  assert.deepEqual(groups.at(-1), {
    group: "Browse Models",
    pages: ["cookbook/browse/by-modality", "cookbook/browse/by-use-case"],
  });
});

test("the committed index matches the page tags", () => {
  const { source, failures, updates } = buildIndex();
  assert.deepEqual([...updates.keys()], [], "run node docs/scripts/gen_cookbook_model_index.mjs");
  assert.deepEqual(failures, []);
  const committed = readFileSync(new URL("../../src/snippets/cookbook/model-index.jsx", import.meta.url), "utf8");
  assert.equal(committed, source, "run node docs/scripts/gen_cookbook_model_index.mjs");
});

test("recipe dates come from the committed file and skip site-wide commits", () => {
  const { source, models } = buildIndex();
  assert.doesNotMatch(buildIndex.toString(), /execFileSync/);
  assert.ok(source.includes('"updated":"'));
  for (const model of models) {
    if (model.updated) assert.match(model.updated, /^\d{4}-\d{2}-\d{2}$/, model.href);
  }

  const sweep = Array.from({ length: 11 }, (_, i) => `M\tdocs/cookbook/${i}.mdx`);
  const log = [
    ["2026-12-20", ...sweep],
    ["2026-12-10", "R100\tdocs/cookbook/old.mdx\tdocs/cookbook/1.mdx", "M\tdocs/cookbook/2.mdx"],
    ["2026-12-05", "D\tdocs/cookbook/gone.mdx", "M\tdocs/cookbook/old.mdx", "M\tdocs/cookbook/logo.png"],
    ["2026-11-01", "A\tdocs/cookbook/2.mdx", "A\tdocs/cookbook/old.mdx"],
  ].map((commit) => `\0${commit.join("\n")}\n`).join("");
  const dates = recencyFromLog(log);
  assert.equal(dates["docs/cookbook/1.mdx"], "2026-12-05", "edits before a rename count, the rename does not");
  assert.equal(dates["docs/cookbook/2.mdx"], "2026-12-10");
  assert.equal(dates["docs/cookbook/3.mdx"], "2026-12-20", "a page with only sweeps keeps its first date");
  assert.equal(dates["docs/cookbook/gone.mdx"], undefined);
});

test("every provider on a section overview has a mark that ships with the docs", () => {
  const load = (path, name) => {
    const source = readFileSync(new URL(`../../src/snippets/${path}`, import.meta.url), "utf8");
    return Function(`${source.replace(/^export const/m, "const")}\nreturn ${name}`)();
  };
  const { models } = load("cookbook/model-index.jsx", "cookbookModelIndex");
  const marks = load("cookbook/provider-marks.jsx", "providerMarks");
  // These publish no brand mark, so the shelf shows their initial.
  const unbranded = ["CircleStone", "Kev", "Unitree"];
  const vendors = [...new Set(models.map((m) => m.vendor))].sort();
  assert.deepEqual([...Object.keys(marks), ...unbranded].sort(), vendors,
    "add the vendor to src/snippets/cookbook/provider-marks.jsx, or to `unbranded` if it publishes no mark");
  for (const [vendor, { light, dark }] of Object.entries(marks)) {
    for (const path of [light, dark].filter(Boolean)) {
      const file = new URL(`../../${path.slice(1)}`, import.meta.url);
      assert.ok(existsSync(file), `${vendor}: ${path} is missing`);
      if (!path.endsWith(".svg")) continue;
      const svg = readFileSync(file, "utf8");
      assert.doesNotMatch(svg, /<(?:script|foreignObject|image|text)\b|\son\w+\s*=/i, `${vendor}: ${path}`);
    }
  }
});

test("providers with the same artwork share one file and one mark size", () => {
  const read = (path) => readFileSync(new URL(`../../${path}`, import.meta.url));
  const marks = Function(`${read("src/snippets/cookbook/provider-marks.jsx").toString().replace(/^export const/m, "const")}\nreturn providerMarks`)();
  assert.equal(marks["Tongyi-MAI"].light, marks.Wan.light);
  const files = [...new Set(Object.values(marks).flatMap(({ light, dark }) => [light, dark].filter(Boolean)))];
  const byContent = new Map();
  for (const path of files) {
    const key = read(path.slice(1)).toString("base64");
    if (!byContent.has(key)) byContent.set(key, []);
    byContent.get(key).push(path);
  }
  assert.deepEqual([...byContent.values()].filter((paths) => paths.length > 1), []);

  // A mark covers height squared times its ratio, so this scale gives every ratio from 1 to 4 the same area.
  assert.match(read("src/snippets/_model_directory.jsx").toString(), /"--sgc-mark-scale": Number\(\(1 \/ Math\.sqrt\(mark\.ratio\)\)\.toFixed\(3\)\)/);
  for (const [vendor, { ratio }] of Object.entries(marks)) assert.ok(ratio > 0, vendor);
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
    'highlights: ["1,024 pixels", "2D, 3D"]',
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
  assert.deepEqual(data.highlights, ["1,024 pixels", "2D, 3D"]);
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
        groups: [
          { group: "Overview", pages: [
            "cookbook/intro",
            { group: "Diffusion Models", pages: ["cookbook/diffusion/intro", vendor("Acme", "cookbook/diffusion/Acme/Policy"), vendor("Zed", "cookbook/diffusion/Zed/World")] },
          ] },
          { group: "Browse Models", pages: ["cookbook/browse/page"] },
        ],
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
const DIRECTORY = [
  '<div id="vlm-mllm" />',
  '<div id="action" />',
  '<div id="video" />',
  '<div id="robotics" />',
  '<div id="decision-making" />',
  '<div id="action-policies" />',
  '<div id="world-models-and-simulation" />',
  '<ModelDirectory index={cookbookModelIndex} mode="modalities" />',
  '<ModelDirectory index={cookbookModelIndex} mode="use-cases" />',
].join("\n");
const ok = { policy: "modalities: [action]\nuse_cases: [robotics]\n", world: "modalities: [video]\nuse_cases: [robotics]\n" };

test("a fixture with valid tags builds in sidebar order", () => {
  const { models, failures } = fixture(ok, DIRECTORY);
  assert.deepEqual(
    failures.filter(
      (f) =>
        !/(vocabulary (?:modalities|use_cases) tag|missing static anchor id=\x22(?:text|image|audio|3d|dllm|ocr|embeddings|reranking|image-generation|video-generation)\x22)/.test(
          f,
        ),
    ),
    [],
  );
  assert.deepEqual(models.map((m) => [m.title, m.section, m.vendor, m.modalities]), [
    ["Policy", "Diffusion Models", "Acme", ["action"]],
    ["World", "Diffusion Models", "Zed", ["video"]],
  ]);
});

test("unknown, missing and stray tags fail", () => {
  const { failures } = fixture(
    {
      policy: "modalities: [actions]\nuse_cases: [vlm-mllm, dllm]\n",
      world: "use_cases: [robotics]\n",
      intro: "---\ntitle: Overview\nmodalities: [text]\n---\n",
    },
    DIRECTORY,
  );
  const has = (pattern) => assert.ok(failures.some((f) => pattern.test(f)), `${pattern} not in\n${failures.join("\n")}`);
  has(/Policy\.mdx: unknown modalities tag "actions"/);
  has(/Policy\.mdx: use_cases tag "vlm-mllm" is derived from capabilities/);
  has(/Policy\.mdx: use_cases tag "dllm" is derived from capabilities/);
  has(/World\.mdx: missing `modalities`/);
  has(/intro\.mdx: declares `modalities` but is not a model page/);
});

test("only declared tags become links; highlights are plain text", () => {
  const { models, updates } = fixture({
    ...ok,
    policy: ok.policy + 'capabilities: [image-editing]\nhighlights: ["text-to-image", "4–15 seconds"]\n',
  }, DIRECTORY);
  assert.deepEqual(models[0].capabilities, ["i2i", "image-editing"]);
  const page = updates.get("cookbook/diffusion/Acme/Policy.mdx");
  assert.match(page, /href="\/cookbook\/browse\/by-modality#action">Action</);
  assert.match(page, /href="\/cookbook\/browse\/by-modality\?tag=image-editing">Image Editing</);
  assert.match(page, /<span>4–15 seconds<\/span>/);
  assert.doesNotMatch(page, /tag=t2i/);
  const { failures } = fixture({ ...ok, policy: ok.policy + "highlights: [<span>]\n" }, DIRECTORY);
  assert.ok(failures.some((f) => f.includes("plain-text labels")));
});

test("regeneration replaces a wrapped tag row without touching the recipe", () => {
  const header = "---\r\ntitle: Model\r\n---\r\n\r\n";
  const body = "## Setup\r\n\r\n<div>Keep me</div>\r\n";
  const row = '<div className="not-prose sgc-recipe-tags"><a href="/browse">Text</a></div>';
  const old = row.replace("><a", ">\r\n  <a").replace("Text", "Video");
  const expected = header + row + "\r\n\r\n" + body;
  assert.equal(withTagRow(header + old + "\r\n\r\n" + body, row), expected);
  assert.equal(withTagRow(expected, row), expected);
});

test("all diffusion recipes have searchable capabilities, including action policies", () => {
  const { models } = buildIndex();
  const diffusion = models.filter((m) => m.section === "Diffusion Models");
  assert.ok(diffusion.length);
  for (const m of diffusion) assert.ok(m.capabilities?.length, m.title);
  const caps = (name) => diffusion.find((m) => m.title === name).capabilities;
  assert.ok(caps("Vidu S3").includes("avatar"));
  assert.ok(caps("Vidu S3").includes("video-editing"));
  assert.ok(caps("Wan-Animate-2").includes("character-animation"));
  assert.ok(caps("Hunyuan3D-2").includes("image-to-3d"));
});

test("capabilities preserve model roles and overlapping document tasks", () => {
  const { models } = buildIndex();
  const page = (name) => models.find((m) => m.title === name);
  for (const name of ["Pi0.5", "LingBot-VLA 2.0"]) assert.ok(page(name).capabilities.includes("vla"));
  assert.deepEqual(page("LingBot-World 1.0").capabilities, ["i2v", "world-model"]);
  assert.deepEqual(page("FLUX 3 Action").capabilities, ["wam"]);
  assert.ok(page("Kandinsky6 SR").capabilities.includes("upscaling"));
  assert.ok(!page("LingBot-World 1.0").capabilities.includes("upscaling"));
  assert.deepEqual(page("PaddleOCR-VL").capabilities, ["vlm", "mllm", "text-recognition", "document-parsing"]);
  assert.deepEqual(page("ModernBERT-base").use_cases, ["embeddings"]);
  assert.deepEqual(page("Jina-reranker-m0").use_cases, ["reranking"]);
  const { failures } = fixture({ ...ok, policy: ok.policy + "capabilities: [typo]\n" }, DIRECTORY);
  assert.ok(failures.some((f) => f.includes('unknown capabilities tag "typo"')));
});

test("language model families, visual tasks and generation routes stay distinct", () => {
  const { models } = buildIndex();
  const page = (name) => models.find((m) => m.title === name);
  assert.deepEqual(page("Qwen3-VL").capabilities, ["vlm", "mllm", "vqa", "video-understanding", "moe", "reasoning", "tool-calling"]);
  assert.deepEqual(page("Chroma-1.0").capabilities, ["mllm"]);
  for (const m of models) {
    assert.equal(m.use_cases.includes("vlm-mllm"), (m.capabilities || []).some((c) => c === "vlm" || c === "mllm"));
    assert.equal(m.use_cases.includes("dllm"), (m.capabilities || []).includes("dllm"));
  }
  const zaya = page("Zaya1.5-8B-Diffusion");
  assert.deepEqual(zaya.capabilities, ["dllm", "moe", "reasoning", "tool-calling"]);
  assert.match(zaya.description, /Autoregressive decoding only/);
  assert.deepEqual(page("DiffusionGemma").capabilities, ["vlm", "mllm", "vqa", "dllm", "moe"]);
  assert.deepEqual(page("LLaDA 2.1").capabilities, ["dllm", "moe"]);
  assert.deepEqual(page("LLaDA 2.1").use_cases, ["dllm"]);
  assert.deepEqual(new Set(page("FLUX.3").capabilities), new Set(["t2i", "i2i", "image-editing"]));
  assert.deepEqual(new Set(page("Wan2.1").capabilities), new Set(["t2v", "i2v"]));
  for (const m of models.filter((m) => (m.capabilities || []).includes("image-editing"))) {
    assert.ok(m.capabilities.includes("i2i"), `${m.title} edits images but lacks i2i`);
  }
  assert.ok(!page("ModernBERT-base").use_cases.includes("vlm-mllm"));
  assert.ok(!page("Pi0.5").use_cases.includes("vlm-mllm"));
});

test("model directory validates index, mode, anchors, vocabulary tags, and robotics roles", () => {
  const missingProp = fixture(ok, '<ModelDirectory data-index={cookbookModelIndex} mode="modalities" />');
  assert.ok(missingProp.failures.some((f) => /<ModelDirectory> needs `index=\{cookbookModelIndex\}`/.test(f)));
  const quotedIndex = fixture(ok, '<ModelDirectory index="cookbookModelIndex" mode="modalities" />');
  assert.ok(quotedIndex.failures.some((f) => /<ModelDirectory> needs `index=\{cookbookModelIndex\}`/.test(f)));
  const arrayIndex = fixture(ok, '<ModelDirectory index={cookbookModelIndex.models} mode="modalities" />');
  assert.ok(arrayIndex.failures.some((f) => /<ModelDirectory> needs `index=\{cookbookModelIndex\}`/.test(f)));
  const badMode = fixture(
    ok,
    '<ModelDirectory index={cookbookModelIndex} mode="bad" />\n<ModelDirectory index={cookbookModelIndex} mode="constructor" />',
  );
  assert.ok(badMode.failures.some((f) => /<ModelDirectory mode="bad"> must be modalities or use-cases/.test(f)));
  assert.ok(badMode.failures.some((f) => /<ModelDirectory mode="constructor"> must be modalities or use-cases/.test(f)));
  const partialAnchors = fixture(
    ok,
    '<div id="action" />\n<div data-id="video" />\n<ModelDirectory index={cookbookModelIndex} mode="modalities" />\n<ModelDirectory index={cookbookModelIndex} mode="use-cases" />',
  );
  assert.ok(partialAnchors.failures.some((f) => /missing static anchor id="video"/.test(f)));
  assert.ok(partialAnchors.failures.some((f) => /missing static anchor id="robotics"/.test(f)));
  assert.ok(partialAnchors.failures.some((f) => /missing static anchor id="action-policies"/.test(f)));
  assert.ok(partialAnchors.failures.some((f) => /vocabulary modalities tag "text" matches no model page/.test(f)));
  assert.equal(partialAnchors.failures.some((f) => /missing static anchor id="action"/.test(f)), false);
  const missingRoleModel = fixture(
    { policy: "modalities: [action]\nuse_cases: [robotics]\n", world: "modalities: [video]\n" },
    DIRECTORY,
  );
  assert.ok(missingRoleModel.failures.some((f) => /use_cases "robotics" role "world-models-and-simulation" matches no model page/.test(f)));
  const commented = fixture(
    ok,
    '{/* <ModelDirectory index={cookbookModelIndex} mode="modalities" /> */}\n```mdx\n<ModelDirectory index={cookbookModelIndex} mode="use-cases" />\n```',
  );
  assert.ok(commented.failures.some((f) => /no <ModelDirectory> lists modalities/.test(f)));
  assert.ok(commented.failures.some((f) => /no <ModelDirectory> lists use_cases/.test(f)));
});
