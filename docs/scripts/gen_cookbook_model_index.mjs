#!/usr/bin/env node
// Generates the Cookbook directory index and each recipe's tag links from the same data.
//
//   node docs/scripts/gen_cookbook_model_index.mjs           # rewrite, exit 1 if it changed
//   node docs/scripts/gen_cookbook_model_index.mjs --check   # report only
//   node docs/scripts/gen_cookbook_model_index.mjs --refresh-recency   # update dates from git first
//
// The generate-cookbook-model-index pre-commit hook runs it; never edit the output by hand.
//
// Model pages are the pages inside a vendor group of the Cookbook sidebar in docs.json;
// `section` and `vendor` are the names of the groups around each page. Tags come from
// each page's own frontmatter, the single source of truth:
//
//   modalities: [video, audio]   # required: what the model outputs
//   use_cases: [robotics]        # optional
//   capabilities: [world-model]  # optional searchable tags
//   highlights: ["720p"]         # optional recipe details, not filters
// Tag the served interface, not its internal encoders. The VLM / MLLM preset
// includes recipes declaring either family; neither implies VQA or video input.
//
// Mintlify cannot read another page's frontmatter at runtime, hence a committed index.
//
// scripts/cookbook_recency.json holds the date of each page's last substantive change for the
// Recently Updated provider order. It is committed because CI clones are shallow. A page
// missing from it is newer than the file and sorts first.

import { execFileSync } from "node:child_process";
import { existsSync, mkdirSync, readFileSync, readdirSync, writeFileSync } from "node:fs";
import { dirname, join, relative } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const DOCS = join(dirname(fileURLToPath(import.meta.url)), "..");
const OUTPUT = "src/snippets/cookbook/model-index.jsx";
const RECENCY = "scripts/cookbook_recency.json";
const COOKBOOK_TAB = "Cookbook";

// The index stores each page's tags in this order, so cards list them in it; the browse
// pages order their sections themselves.
export const VOCABULARY = {
  modalities: {
    text: "Text",
    image: "Image",
    video: "Video",
    audio: "Audio",
    "3d": "3D",
    action: "Action",
  },
  use_cases: {
    "vlm-mllm": "VLM / MLLM",
    dllm: "dLLM",
    robotics: "Robotics & Physical AI",
    ocr: "OCR & Document Parsing",
    embeddings: "Embeddings",
    reranking: "Reranking",
    "decision-making": "Decision Scoring",
    "image-generation": "Image Generation & Editing",
    "video-generation": "Video Generation & Upscaling",
  },
};
// Display name first, then search aliases. The existing sidebar badges already
// identify dVLA and WAM policies; those pages do not need another tag.
const CAPABILITIES = {
  vlm: ["VLM", "vision-language model", "vision-language models"],
  mllm: ["MLLM", "multimodal LLM", "multimodal LLMs", "multimodal large language model", "multimodal large language models"],
  vqa: ["VQA", "visual question answering"],
  "video-understanding": ["Video Understanding"],
  dllm: ["dLLM", "diffusion language model", "diffusion language models", "diffusion LLM", "diffusion LLMs"],
  moe: ["MoE", "mixture of experts", "mixture of experts model"],
  reasoning: ["Reasoning", "thinking"],
  "tool-calling": ["Tool Calling", "function calling", "tool use"],
  t2i: ["T2I", "text-to-image"],
  i2i: ["I2I", "image-to-image"],
  "image-editing": ["Image Editing", "reference-image editing"],
  t2v: ["T2V", "text-to-video"],
  i2v: ["I2V", "image-to-video"],
  avatar: ["Avatar", "speech-driven avatar", "talking head"],
  "video-editing": ["Video Editing", "reference-guided editing"],
  "character-animation": ["Character Animation"],
  "image-to-3d": ["Image to 3D", "image-to-mesh"],
  vla: ["VLA", "vision-language-action"],
  wam: ["WAM", "world action model"],
  "world-model": ["World Model", "world simulation"],
  upscaling: ["Upscaling", "super-resolution", "SR"],
  "text-recognition": ["OCR", "optical character recognition", "text extraction"],
  "document-parsing": ["Document Parsing", "document parser"],
};
const BADGE_CAPABILITIES = { dVLA: "vla", WAM: "wam" };
const DERIVED_USE_CASES = { "vlm-mllm": ["vlm", "mllm"], dllm: ["dllm"] };
// Show specific tasks, not umbrella presets like "VLM / MLLM" alongside "VLM".
const TASKS = ["embeddings", "reranking", "decision-making"];
// <ModelDirectory> mode prop -> frontmatter field.
const DIRECTORY_MODES = { modalities: "modalities", "use-cases": "use_cases" };
const ROLE_SECTIONS = {
  robotics: [
    { id: "action-policies", modality: "action" },
    { id: "world-models-and-simulation", modality: "video" },
  ],
};

// ------------------------------------------------------------------- frontmatter
// Enough YAML for Cookbook frontmatter: top-level scalars, one level of nested maps
// (`metatags:`), and lists in flow (`[a, b]`) or block (`- a`) form.
const scalar = (raw) => {
  const value = raw.trim();
  if (value.length >= 2 && value.startsWith('"') && value.endsWith('"')) {
    try {
      return JSON.parse(value);
    } catch {
      return value.slice(1, -1);
    }
  }
  if (value.length >= 2 && value.startsWith("'") && value.endsWith("'")) {
    return value.slice(1, -1).replace(/''/g, "'");
  }
  return value.replace(/\s+#.*$/, "");
};

const flowList = (raw) => {
  const trimmed = raw.trim();
  const parts = [];
  let start = 1;
  let quote = null;
  let close = -1;
  for (let i = 1; i < trimmed.length; i += 1) {
    const ch = trimmed[i];
    if (quote) {
      if (quote === '"' && ch === "\\") i += 1;
      else if (quote === "'" && ch === "'" && trimmed[i + 1] === "'") i += 1;
      else if (ch === quote) quote = null;
    } else if (ch === '"' || ch === "'") {
      quote = ch;
    } else if (ch === ",") {
      parts.push(scalar(trimmed.slice(start, i)));
      start = i + 1;
    } else if (ch === "#" && /\s/.test(trimmed[i - 1])) {
      break;
    } else if (ch === "]") {
      close = i;
      break;
    }
  }
  if (close === -1 || !/^(?:\s+#.*)?$/.test(trimmed.slice(close + 1))) return scalar(trimmed);
  const last = trimmed.slice(start, close).trim();
  if (last) parts.push(scalar(last));
  return parts;
};

const stripQuotedComment = (raw) => {
  const quote = raw[0];
  for (let i = 1; i < raw.length; i += 1) {
    const ch = raw[i];
    if (quote === '"' && ch === "\\") {
      i += 1;
    } else if (quote === "'" && ch === "'" && raw[i + 1] === "'") {
      i += 1;
    } else if (ch === quote) {
      const rest = raw.slice(i + 1);
      if (/^(?:\s+#.*|\s*)$/.test(rest)) return raw.slice(0, i + 1);
      return null;
    }
  }
  return null;
};

const finishBlock = (block) => {
  const { target, key, style, chomp, lines } = block;
  let end = lines.length;
  while (end > 0 && lines[end - 1] === "") end -= 1;
  const trimmed = lines.slice(0, end);
  let text = "";
  if (style === "|") {
    text = trimmed.join("\n");
  } else {
    let blanks = 0;
    let prevIndented = false;
    for (const line of trimmed) {
      if (!line) {
        blanks += 1;
      } else {
        const indented = style === ">" && (line.startsWith(" ") || line.startsWith("\t"));
        if (text) {
          if (blanks) text += "\n".repeat(blanks + (indented || prevIndented ? 1 : 0));
          else text += indented || prevIndented ? "\n" : " ";
        }
        text += style === "plain" || style === "quoted" ? line.trim() : line;
        blanks = 0;
        prevIndented = indented;
      }
    }
  }
  if (style === "quoted") {
    target[key] = scalar(stripQuotedComment(text) || text);
    return;
  }
  if (style !== "plain") {
    if (chomp === "+") text += "\n".repeat(lines.length - end + (trimmed.length ? 1 : 0));
    else if (chomp !== "-" && trimmed.length) text += "\n";
  }
  target[key] = text;
};

export const parseFrontmatter = (source) => {
  const match = /^---\r?\n([\s\S]*?)\r?\n---(?:\r?\n|$)/.exec(source);
  if (!match) return null;
  const data = {};
  let open = null; // top-level key whose value continues on indented lines
  let block = null;
  for (const line of match[1].split(/\r?\n/)) {
    if (block) {
      if (!line.trim()) {
        block.lines.push("");
        continue;
      }
      const indent = line.length - line.trimStart().length;
      if (block.style === "quoted") {
        block.lines.push(line.trim());
        const joined = block.lines.filter(Boolean).join(" ");
        if (stripQuotedComment(joined) !== null) {
          finishBlock(block);
          block = null;
        }
        continue;
      }
      if (indent > block.parentIndent) {
        if (block.style === "plain") {
          if (line.trim().startsWith("#")) {
            finishBlock(block);
            block = null;
            continue;
          }
          block.lines.push(line.trim().replace(/\s+#.*$/, ""));
        } else {
          if (block.indent === null) block.indent = indent;
          block.lines.push(line.slice(Math.min(indent, block.indent)));
        }
        continue;
      }
      finishBlock(block);
      block = null;
    }
    if (!line.trim() || line.trim().startsWith("#")) continue;
    const item = /^\s*-\s+(.*)$/.exec(line);
    const pair = /^(\s*)([A-Za-z_][\w-]*):(?:\s+(.*))?$/.exec(line);
    if (item && open) {
      if (!Array.isArray(data[open])) data[open] = [];
      data[open].push(scalar(item[1]));
    } else if (pair && !pair[1]) {
      const [, , key, raw = ""] = pair;
      open = null;
      const trimmed = raw.trim();
      const value = trimmed.startsWith("#") ? "" : trimmed;
      const blockMatch = /^([>|])([+-]?)(?:\s+#.*)?$/.exec(value);
      if (!value) {
        data[key] = null;
        open = key;
      } else if (blockMatch) {
        block = { target: data, key, style: blockMatch[1], chomp: blockMatch[2], parentIndent: 0, indent: null, lines: [] };
      } else if (value.startsWith("[")) {
        data[key] = flowList(value);
      } else if (value.startsWith('"') || value.startsWith("'")) {
        const closed = stripQuotedComment(value);
        if (closed !== null) {
          data[key] = scalar(closed);
        } else {
          block = { target: data, key, style: "quoted", chomp: "-", parentIndent: 0, indent: null, lines: [value] };
        }
      } else {
        const parsed = scalar(value);
        data[key] = parsed;
        block = { target: data, key, style: "plain", chomp: "-", parentIndent: 0, indent: null, lines: [parsed] };
      }
    } else if (pair && open) {
      if (data[open] === null || Array.isArray(data[open])) data[open] = {};
      const key = pair[2];
      const trimmed = (pair[3] || "").trim();
      const value = trimmed.startsWith("#") ? "" : trimmed;
      const blockMatch = /^([>|])([+-]?)(?:\s+#.*)?$/.exec(value);
      if (blockMatch) {
        block = {
          target: data[open],
          key,
          style: blockMatch[1],
          chomp: blockMatch[2],
          parentIndent: pair[1].length,
          indent: null,
          lines: [],
        };
      } else if (value.startsWith('"') || value.startsWith("'")) {
        const closed = stripQuotedComment(value);
        if (closed !== null) {
          data[open][key] = scalar(closed);
        } else {
          block = {
            target: data[open],
            key,
            style: "quoted",
            chomp: "-",
            parentIndent: pair[1].length,
            indent: null,
            lines: [value],
          };
        }
      } else {
        const parsed = scalar(value);
        data[open][key] = parsed;
        if (value) {
          block = {
            target: data[open],
            key,
            style: "plain",
            chomp: "-",
            parentIndent: pair[1].length,
            indent: null,
            lines: [parsed],
          };
        }
      }
    }
  }
  if (block) finishBlock(block);
  return data;
};

// --------------------------------------------------------------------- sidebar
// Cookbook tab -> Overview -> model families -> vendor groups -> pages.
// A section whose pages include a nested group is a model family; the pages in its
// nested groups (at any depth) are model pages.
const modelPagesFromSidebar = (docsJson) => {
  const pages = [];
  const collect = (node, section, vendor) => {
    for (const page of node.pages || []) {
      if (typeof page === "string") pages.push({ page, section, vendor });
      else collect(page, section, vendor);
    }
  };
  for (const tab of docsJson.navigation?.tabs || []) {
    if (tab.tab !== COOKBOOK_TAB) continue;
    for (const top of tab.groups || []) {
      for (const section of top.pages || []) {
        if (typeof section === "string") continue;
        for (const vendor of section.pages || []) {
          if (typeof vendor !== "string") collect(vendor, section.group, vendor.group);
        }
      }
    }
  }
  return pages;
};

const walkMdx = (dir) =>
  readdirSync(dir, { withFileTypes: true }).flatMap((entry) =>
    entry.isDirectory()
      ? walkMdx(join(dir, entry.name))
      : entry.name.endsWith(".mdx")
        ? [join(dir, entry.name)]
        : [],
  );

const stripNonRenderedMdx = (source) => {
  const body = source.replace(/^---\r?\n[\s\S]*?\r?\n---(?:\r?\n|$)/, "");
  const kept = [];
  let fenceChar = null;
  let fenceLen = 0;
  for (const line of body.split(/\r?\n/)) {
    if (!fenceChar) {
      const open = /^[ ]{0,3}(\x60{3,}|~{3,})/.exec(line);
      if (open) {
        fenceChar = open[1][0];
        fenceLen = open[1].length;
        continue;
      }
      kept.push(line);
    } else {
      const close = /^[ ]{0,3}(\x60{3,}|~{3,})[ \t]*$/.exec(line);
      if (close && close[1][0] === fenceChar && close[1].length >= fenceLen) {
        fenceChar = null;
        fenceLen = 0;
      }
    }
  }
  return kept
    .join("\n")
    .replace(/\{\x2f\*[\s\S]*?\*\x2f\}/g, "")
    .replace(/\x60[^\x60\r\n]*\x60/g, "");
};

// ------------------------------------------------------------------------ build
// Render ordinary MDX links so recipes do not load the entire directory or
// depend on client-side hydration. Only the generated row is rewritten.
const tagRow = (model, highlights) => {
  const directory = "/cookbook/browse/by-modality";
  const links = [
    ...model.modalities.map((id) => `<a href="${directory}#${id}">${VOCABULARY.modalities[id]}</a>`),
    ...(model.capabilities || []).map((id) => `<a href="${directory}?tag=${id}">${CAPABILITIES[id][0]}</a>`),
    ...model.use_cases.filter((id) => TASKS.includes(id)).map((id) => `<a href="${directory}?tag=${id}">${VOCABULARY.use_cases[id]}</a>`),
  ];
  const details = highlights.map((label) => `<span>${label}</span>`);
  return `<div className="not-prose sgc-recipe-tags">${[...links, ...details].join("")}</div>`;
};

export const withTagRow = (source, row) => {
  const nl = source.includes("\r\n") ? "\r\n" : "\n";
  const frontmatter = /^---\r?\n[\s\S]*?\r?\n---(?:\r?\n|$)/.exec(source)[0];
  const body = source.slice(frontmatter.length).replace(/^(?:\r?\n)*/, "");
  const content = body.replace(/^<div className="not-prose sgc-recipe-tags">(?:\s*<(?:a|span)\b[^>]*>[^<]*<\/(?:a|span)>)*\s*<\/div>(?:\r?\n)*/, "");
  return [frontmatter.trimEnd(), row, content].join(nl + nl);
};

const loadRecency = (docsDir) => {
  const path = join(docsDir, RECENCY);
  return existsSync(path) ? JSON.parse(readFileSync(path, "utf8")) : {};
};

// Last commit date per page from `git log -M --name-status` output, newest commit first. Commits
// that touch many recipes are site-wide sweeps, so they only date a page that has nothing else.
export const recencyFromLog = (log, maxPages = 10) => {
  const substantive = {};
  const added = {};
  const currentPath = new Map();
  for (const commit of log.split("\0").slice(1)) {
    const [date, ...rows] = commit.trim().split("\n");
    const changes = rows.map((row) => row.split("\t")).filter((change) => change.at(-1).endsWith(".mdx"));
    for (const [status, ...paths] of changes) {
      if (status === "D") continue;
      const page = currentPath.get(paths.at(-1)) || paths.at(-1);
      added[page] = date;
      if (status !== "R100" && changes.length <= maxPages && !(page in substantive)) substantive[page] = date;
    }
    for (const [status, from, to] of changes) {
      if (status.startsWith("R")) currentPath.set(from, currentPath.get(to) || to);
    }
  }
  return { ...added, ...substantive };
};

const refreshRecency = (models) => {
  const git = (...args) => execFileSync("git", args, { cwd: DOCS, encoding: "utf8", maxBuffer: 1 << 28 });
  if (git("rev-parse", "--is-shallow-repository").trim() === "true") {
    console.error("cookbook model index: --refresh-recency needs full history, run git fetch --unshallow");
    process.exit(1);
  }
  const root = git("rev-parse", "--show-toplevel").trim();
  const log = git("-C", root, "log", "-M", "--format=%x00%cs", "--name-status", "--", "docs/cookbook", "docs_new/cookbook");
  const dates = recencyFromLog(log);
  const pages = models.map((model) => model.href.slice(1)).sort();
  const known = Object.fromEntries(
    pages.filter((page) => dates[`docs/${page}.mdx`]).map((page) => [page, dates[`docs/${page}.mdx`]]),
  );
  writeFileSync(join(DOCS, RECENCY), `${JSON.stringify(known, null, 2)}\n`);
};

export const buildIndex = (docsDir = DOCS) => {
  const failures = [];
  const fail = (where, message) => failures.push(`${where}: ${message}`);
  const docsJson = JSON.parse(readFileSync(join(docsDir, "docs.json"), "utf8"));
  const sidebar = modelPagesFromSidebar(docsJson);
  const modelPages = new Set(sidebar.map(({ page }) => page));

  const tagList = (where, data, field, required, vocabulary = VOCABULARY[field]) => {
    const value = data[field];
    if (value === undefined || value === null) {
      if (required) fail(where, `missing \`${field}\`; add e.g. \`${field}: [text]\` to the frontmatter`);
      return [];
    }
    if (!Array.isArray(value)) {
      fail(where, `\`${field}\` must be a list, e.g. \`${field}: [${Object.keys(vocabulary)[0]}]\``);
      return [];
    }
    if (required && !value.length) fail(where, `\`${field}\` needs at least one value`);
    const known = Object.keys(vocabulary);
    for (const tag of value) {
      if (field === "use_cases" && Object.hasOwn(DERIVED_USE_CASES, tag)) {
        fail(
          where,
          `use_cases tag "${tag}" is derived from capabilities (${DERIVED_USE_CASES[tag].join(" or ")}), declare it under \`capabilities\``,
        );
        continue;
      }
      if (!known.includes(tag)) fail(where, `unknown ${field} tag "${tag}"; expected one of ${known.join(", ")}`);
    }
    if (new Set(value).size !== value.length) fail(where, `\`${field}\` lists a tag twice`);
    // Store in vocabulary order so the output does not depend on how a page orders them.
    return known.filter((tag) => value.includes(tag));
  };

  const recency = loadRecency(docsDir);
  const models = [];
  const updates = new Map();
  for (const { page, section, vendor } of sidebar) {
    const where = `${page}.mdx`;
    const path = join(docsDir, `${page}.mdx`);
    if (!existsSync(path)) {
      fail(where, "listed in docs.json but the file does not exist");
      continue;
    }
    const source = readFileSync(path, "utf8");
    const data = parseFrontmatter(source);
    if (!data) {
      fail(where, "no frontmatter");
      continue;
    }
    const description = data.description || data.metatags?.description || "";
    const capabilities = tagList(where, data, "capabilities", false, CAPABILITIES);
    if (Object.hasOwn(BADGE_CAPABILITIES, data.tag)) capabilities.push(BADGE_CAPABILITIES[data.tag]);
    if (capabilities.includes("image-editing")) capabilities.push("i2i");
    const orderedCapabilities = Object.keys(CAPABILITIES).filter((tag) => capabilities.includes(tag));
    const useCases = new Set(tagList(where, data, "use_cases", false));
    for (const [useCase, sourceCaps] of Object.entries(DERIVED_USE_CASES)) {
      if (sourceCaps.some((cap) => orderedCapabilities.includes(cap))) useCases.add(useCase);
    }
    const orderedUseCases = Object.keys(VOCABULARY.use_cases).filter((tag) => useCases.has(tag));
    if (!data.title) fail(where, "missing `title`");
    const model = {
      title: data.title || page,
      href: `/${page}`,
      section,
      vendor,
      modalities: tagList(where, data, "modalities", true),
      use_cases: orderedUseCases,
      ...(orderedCapabilities.length ? { capabilities: orderedCapabilities } : {}),
      ...(recency[page] ? { updated: recency[page] } : {}),
      description: typeof description === "string" ? description : "",
    };
    models.push(model);
    const highlights = data.highlights ?? [];
    if (!Array.isArray(highlights) || highlights.some((s) => !s.trim() || /[<>{}]/.test(s))) {
      fail(where, "`highlights` must be a list of plain-text labels");
      continue;
    }
    const updated = withTagRow(source, tagRow(model, highlights));
    if (updated.indexOf("sgc-recipe-tags") !== updated.lastIndexOf("sgc-recipe-tags")) {
      fail(where, "duplicate or misplaced generated tag row; remove the extra row and regenerate");
    }
    if (source !== updated) updates.set(where, updated);
  }

  // Tags on a page the directory pages never list would silently do nothing.
  const cookbookDir = join(docsDir, "cookbook");
  const directories = [];
  for (const path of walkMdx(cookbookDir)) {
    const page = relative(docsDir, path).replaceAll("\\", "/").replace(/\.mdx$/, "");
    const where = `${page}.mdx`;
    const source = readFileSync(path, "utf8");
    const data = parseFrontmatter(source) || {};
    if (!modelPages.has(page)) {
      for (const field of [...Object.keys(VOCABULARY), "capabilities"]) {
        if (field in data) fail(where, `declares \`${field}\` but is not a model page in the Cookbook sidebar`);
      }
    }
    const rendered = stripNonRenderedMdx(source);
    const anchors = new Set(
      [...rendered.matchAll(/(?<![\w-])id\s*=\s*(?:\x22([^\x22]+)\x22|\x27([^\x27]+)\x27)/g)].map((m) => m[1] || m[2]),
    );
    for (const dirTag of rendered.matchAll(/<ModelDirectory\b([^>]*?)\/?>/g)) {
      const attrs = dirTag[1];
      const hasIndex = /(?:^|\s)index\s*=\s*\{\s*cookbookModelIndex\s*\}/.test(attrs);
      const hasModeAttr = /(?:^|\s)mode\s*=/.test(attrs);
      const modeMatch = /(?:^|\s)mode\s*=\s*(?:\{\s*(?:\x22([^\x22]*)\x22|\x27([^\x27]*)\x27)\s*\}|\x22([^\x22]*)\x22|\x27([^\x27]*)\x27)/.exec(
        attrs,
      );
      const mode = modeMatch ? modeMatch[1] ?? modeMatch[2] ?? modeMatch[3] ?? modeMatch[4] : hasModeAttr ? "" : "modalities";
      if (!hasIndex) fail(where, "<ModelDirectory> needs `index={cookbookModelIndex}`");
      if (!Object.hasOwn(DIRECTORY_MODES, mode)) {
        fail(where, `<ModelDirectory mode="${mode}"> must be ${Object.keys(DIRECTORY_MODES).join(" or ")}`);
      }
      if (hasIndex && Object.hasOwn(DIRECTORY_MODES, mode)) {
        directories.push({ where, field: DIRECTORY_MODES[mode], anchors });
      }
    }
  }

  // Every vocabulary field needs a directory page, every tag needs a matching model page
  // and static anchor id so fragment links stay valid.
  const canonicalBrowse = {
    modalities: existsSync(join(docsDir, "cookbook", "browse", "by-modality.mdx"))
      ? "cookbook/browse/by-modality.mdx"
      : null,
    use_cases: existsSync(join(docsDir, "cookbook", "browse", "by-use-case.mdx"))
      ? "cookbook/browse/by-use-case.mdx"
      : null,
  };
  for (const [field, vocabulary] of Object.entries(VOCABULARY)) {
    const fieldDirs = directories.filter(
      (d) => d.field === field && (canonicalBrowse[field] ? d.where === canonicalBrowse[field] : true),
    );
    if (!fieldDirs.length) {
      fail(OUTPUT, `no <ModelDirectory> lists ${field} - add it to a browse page`);
      continue;
    }
    for (const tag of Object.keys(vocabulary)) {
      if (!models.some((model) => model[field].includes(tag))) {
        fail(OUTPUT, `vocabulary ${field} tag "${tag}" matches no model page`);
      }
      if (!fieldDirs.some(({ anchors }) => anchors.has(tag))) {
        fail(fieldDirs[0].where, `missing static anchor id="${tag}" for ${field} tag "${tag}"`);
      }
      if (field === "use_cases" && Object.hasOwn(ROLE_SECTIONS, tag)) {
        for (const role of ROLE_SECTIONS[tag]) {
          if (!models.some((m) => m.use_cases.includes(tag) && m.modalities.includes(role.modality))) {
            fail(OUTPUT, `use_cases "${tag}" role "${role.id}" matches no model page`);
          }
          if (!fieldDirs.some(({ anchors }) => anchors.has(role.id))) {
            fail(fieldDirs[0].where, `missing static anchor id="${role.id}" for ${field} tag "${tag}"`);
          }
        }
      }
    }
  }

  const source = [
    "// Generated by docs/scripts/gen_cookbook_model_index.mjs from the Cookbook sidebar in",
    "// docs.json and each model's modalities, use_cases, and capabilities. Do not",
    "// edit: change the page's frontmatter and rerun the script (the pre-commit hook does).",
    "// Single `export const` literal: Mintlify re-evaluates it at hydration.",
    "",
    "export const cookbookModelIndex = {",
    `  vocabulary: ${JSON.stringify({ ...VOCABULARY, capabilities: CAPABILITIES, tasks: TASKS })},`,
    "  models: [",
    ...models.map((model) => `    ${JSON.stringify(model)},`),
    "  ],",
    "};",
    "",
  ].join("\n");
  return { source, models, failures, updates };
};

const PROVIDER_EYEBROW_BEGIN = "/* BEGIN GENERATED: provider-eyebrows */";
const PROVIDER_EYEBROW_END = "/* END GENERATED: provider-eyebrows */";
const PROVIDER_MARKS_JS_BEGIN = "    /* BEGIN GENERATED: provider-mark-urls */";
const PROVIDER_MARKS_JS_END = "    /* END GENERATED: provider-mark-urls */";

const loadProviderMarks = (docsDir) => {
  const marksPath = join(docsDir, "src/snippets/cookbook/provider-marks.jsx");
  if (!existsSync(marksPath)) return null;
  const marksSource = readFileSync(marksPath, "utf8");
  return Function(`${marksSource.replace(/^export const/m, "const")}\nreturn providerMarks`)();
};

// Artwork per overview, in the default shelf order, so a warmed section fills from the top.
const buildProviderMarkPreloadJs = (models, docsDir) => {
  const marks = loadProviderMarks(docsDir);
  if (!marks) return null;
  const sections = {};
  for (const section of ["autoregressive", "diffusion"]) {
    const counts = new Map();
    for (const { href, vendor } of models) {
      if (href.startsWith(`/cookbook/${section}/`)) counts.set(vendor, (counts.get(vendor) || 0) + 1);
    }
    const artwork = new Map([...counts.keys()]
      .filter((vendor) => Object.hasOwn(marks, vendor))
      .sort((a, b) => counts.get(b) - counts.get(a) || a.localeCompare(b, "en"))
      .map((vendor) => [marks[vendor].light, [marks[vendor].light, marks[vendor].dark].filter(Boolean)]));
    sections[section] = [...artwork.values()];
  }
  return [
    PROVIDER_MARKS_JS_BEGIN,
    `    ${JSON.stringify(sections)}`,
    PROVIDER_MARKS_JS_END,
  ].join("\n");
};

const buildProviderEyebrowCss = (models, docsDir) => {
  const marks = loadProviderMarks(docsDir);
  if (!marks) return null;
  const pathsByVendor = new Map();
  for (const model of models) {
    if (!model.vendor || !model.href) continue;
    if (!Object.hasOwn(marks, model.vendor)) continue;
    if (!pathsByVendor.has(model.vendor)) pathsByVendor.set(model.vendor, []);
    pathsByVendor.get(model.vendor).push(model.href);
  }
  // Vendors with the same artwork, such as Wan and Tongyi-MAI, share one rule.
  const rules = new Map();
  for (const vendor of [...pathsByVendor.keys()].sort()) {
    const mark = marks[vendor];
    if (!rules.has(mark.light)) rules.set(mark.light, { mark, paths: [] });
    rules.get(mark.light).paths.push(...pathsByVendor.get(vendor));
  }
  const lines = [
    PROVIDER_EYEBROW_BEGIN,
    "/* Generated by docs/scripts/gen_cookbook_model_index.mjs from provider-marks.jsx and docs.json. */",
  ];
  for (const { mark, paths } of rules.values()) {
    const hrefs = [...new Set(paths)].sort();
    const width = Math.min(16 * (mark.ratio || 1), 36).toFixed(1).replace(/\.0$/, "");
    const sel = hrefs.map((h) => `[data-current-path="${h}"]`).join(", ");
    lines.push(`html:is(${sel}) { --sg-eyebrow-c: ""; --sg-eyebrow-w: ${width}px; --sg-eyebrow-img: url(${mark.light}) }`);
    if (mark.dark) {
      lines.push(
        `html:is(.dark, [data-theme="dark"]):is(${sel}) { --sg-eyebrow-img: url(${mark.dark}) }`,
      );
    }
  }
  lines.push(PROVIDER_EYEBROW_END);
  return lines.join("\n");
};

// ------------------------------------------------------------------------- main
const main = () => {
  const check = process.argv.includes("--check");
  if (process.argv.includes("--refresh-recency")) refreshRecency(buildIndex().models);
  const { source, models, failures, updates } = buildIndex();
  if (failures.length) {
    console.error(`cookbook model index: FAIL (${failures.length})`);
    for (const failure of failures) console.error(`  - ${failure}`);
    process.exit(1);
  }
  const output = join(DOCS, OUTPUT);
  if (!existsSync(output) || readFileSync(output, "utf8") !== source) updates.set(OUTPUT, source);
  const customCssPath = join(DOCS, "custom.css");
  const eyebrowCss = buildProviderEyebrowCss(models, DOCS);
  if (eyebrowCss && existsSync(customCssPath)) {
    const cssText = readFileSync(customCssPath, "utf8");
    const beginIdx = cssText.indexOf(PROVIDER_EYEBROW_BEGIN);
    const endIdx = cssText.indexOf(PROVIDER_EYEBROW_END);
    if (beginIdx !== -1 && endIdx !== -1 && endIdx > beginIdx) {
      const nextCss =
        cssText.slice(0, beginIdx) + eyebrowCss + cssText.slice(endIdx + PROVIDER_EYEBROW_END.length);
      if (nextCss !== cssText) updates.set("custom.css", nextCss);
    }
  }
  const customJsPath = join(DOCS, "custom.js");
  const marksJs = buildProviderMarkPreloadJs(models, DOCS);
  if (marksJs && existsSync(customJsPath)) {
    const jsText = readFileSync(customJsPath, "utf8");
    const beginIdx = jsText.indexOf(PROVIDER_MARKS_JS_BEGIN);
    const endIdx = jsText.indexOf(PROVIDER_MARKS_JS_END);
    if (beginIdx !== -1 && endIdx !== -1 && endIdx > beginIdx) {
      const nextJs =
        jsText.slice(0, beginIdx) + marksJs + jsText.slice(endIdx + PROVIDER_MARKS_JS_END.length);
      if (nextJs !== jsText) updates.set("custom.js", nextJs);
    }
  }
  if (!updates.size) {
    console.log(`cookbook model index: ${models.length} model pages, up to date`);
    return;
  }
  if (check) {
    console.error(`${[...updates.keys()].join(", ")} out of date; run node docs/scripts/gen_cookbook_model_index.mjs`);
    process.exit(1);
  }
  mkdirSync(dirname(output), { recursive: true });
  for (const [path, content] of updates) writeFileSync(join(DOCS, path), content);
  // pre-commit only notices edits to tracked files, so a new file would pass unless this fails.
  console.log(`cookbook model index: updated ${updates.size} files (${models.length} model pages)`);
  process.exit(1);
};

if (process.argv[1] && import.meta.url === pathToFileURL(process.argv[1]).href) main();
