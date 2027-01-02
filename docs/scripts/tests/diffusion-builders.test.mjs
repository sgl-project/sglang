import assert from "node:assert/strict";
import { readFileSync, readdirSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { spawnSync } from "node:child_process";
import test from "node:test";
import { findRedundantDiffusionFlags } from "../diffusion_default_flags.mjs";

const docs = fileURLToPath(new URL("../..", import.meta.url));
const walk = (dir) =>
  readdirSync(dir, { withFileTypes: true }).flatMap((entry) =>
    entry.isDirectory() ? walk(join(dir, entry.name)) : [join(dir, entry.name)],
  );
const pages = walk(join(docs, "cookbook/diffusion")).filter((path) => path.endsWith(".mdx"));
const configs = new Map();
for (const page of pages) {
  const content = readFileSync(page, "utf8");
  const path = content.match(/import\s+\{\s*config\s*\}\s+from\s+["']([^"']+)["']/)?.[1];
  if (!path) continue;
  const source = readFileSync(join(docs, path), "utf8");
  configs.set(page, (await import("data:text/javascript," + encodeURIComponent(source))).config);
}
const get = (suffix) => [...configs].find(([path]) => path.endsWith(join(...suffix.split("/"))))[1];
const selection = (config, overrides = {}) => ({
  ...config.commandBuilder.defaultSelection,
  ...Object.fromEntries(config.overlayDims.map((dim) => [dim.id, dim.default])),
  ...overrides,
});
const resolve = (config, overrides = {}) => config.commandBuilder.resolveDeployment(selection(config, overrides));
const curl = (config, overrides = {}) =>
  typeof config.curl === "function" ? config.curl(selection(config, overrides)) : config.curl;
const body = (config, overrides = {}) => JSON.parse(curl(config, overrides).match(/-d '([\s\S]+)'$/)[1]);
const migrated = [...configs.values()].filter((config) =>
  config.commandBuilder.resource.verifiedRecipes.some((recipe) => recipe.id.endsWith("-documented")),
);

test("every diffusion model uses one shared builder before model capabilities", () => {
  const models = pages.filter((path) => readFileSync(path, "utf8").includes("## 1. Quick start"));
  assert.ok(models.length >= 29);
  for (const page of models) {
    const content = readFileSync(page, "utf8");
    const quick = content.indexOf("## 1. Quick start");
    const builder = content.search(/<Deployment\s+config=\{config\}(?:\s|\/)/);
    const capabilities = content.indexOf("## 2. Model capabilities");
    assert.ok(quick >= 0 && quick < builder && builder < capabilities, page);
    assert.equal(content.match(/<Deployment\b/g)?.length, 1, page);
    assert.ok(configs.get(page)?.commandBuilder, page);
    assert.doesNotMatch(content, /snippets\/diffusion\/[^\x27\x22\n]*-deployment\.jsx|Interactive Command Generator/, page);
  }
  assert.ok(!walk(join(docs, "src/snippets/diffusion")).some((path) => path.endsWith("-deployment.jsx")));
});

test("action quick starts pair checkpoints with matching observations", () => {
  const pi = get("OpenPI/Pi0.5.mdx");
  const flux = get("FLUX/FLUX-3-Action.mdx");
  const praxis = get("Runway/Praxis-1.mdx");
  for (const [config, weights, model, cameras, state] of [
    [pi, "base", "lerobot/pi05_base", ["base_0_rgb", "left_wrist_0_rgb", "right_wrist_0_rgb"], "[0.0] * 32"],
    [pi, "libero", "lerobot/pi05_libero_base", ["image", "image2"], "[0.0] * 8"],
    [flux, "base", "black-forest-labs/flux-3-action-droid", ["wrist", "left", "right"], "[0.0] * 8"],
    [praxis, "droid", "runwayml/praxis-1-droid-lerobot", ["exterior", "wrist"], "[arm]"],
    [praxis, "yam", "runwayml/praxis-1-yam-lerobot", ["exterior", "wrist_left", "wrist_right"], "[arm + arm]"],
  ]) {
    const result = resolve(config, { weights });
    assert.ok(result.flags.includes(`--model-path ${model}`));
    assert.ok(result.flags.includes("--model-type diffusion"));
    assert.deepEqual(result.builder.errors, []);
    assert.deepEqual(result.builder.verification, { serve: "unverified", request: "unverified" });
    assert.ok(resolve(config, { weights, gpus_per_node: 2 }).builder.errors.length);
    const request = curl(config, { weights });
    assert.match(request, /\/v1\/actions\/generations/);
    assert.deepEqual(JSON.parse(request.match(/^cameras = (.+)$/m)[1]), cameras);
    assert.ok(request.includes(`state = ${state}\n`));
    const metadata = { weights, request_type: "metadata" };
    assert.match(curl(config, metadata), /\/v1\/actions\/metadata$/);
    assert.deepEqual(resolve(config, metadata).flags, result.flags);
  }
  for (const weights of ["base", "fp8r", "gd", "gd-fp8r", "sd", "sd-fp8r"]) {
    const flags = resolve(flux, { weights }).flags.filter((flag) => flag.startsWith("--model-variant"));
    assert.deepEqual(flags, weights === "base" ? [] : [`--model-variant ${weights}`]);
    assert.equal(curl(flux, { weights }), curl(flux));
  }
});

test("server builder has a footer link to the CLI reference", () => {
  const shared = readFileSync(join(docs, "src/snippets/_deployment.jsx"), "utf8");
  const builderStart = shared.indexOf("\n  if (commandBuilder) {\n");
  assert.ok(builderStart >= 0);
  const builderSrc = shared.slice(builderStart, shared.indexOf("\n  const selectedHwDesc =", builderStart));
  const cmdCard = builderSrc.indexOf('className="sg-dep-cmd-card"');
  const tip = builderSrc.indexOf('className="sg-dep-footer-note sg-dep-cli-tip"');
  assert.ok(cmdCard >= 0 && tip > cmdCard);
  const href = builderSrc.slice(tip).match(/href=\x22([^\x22]+)\x22/)[1];
  assert.equal(href, "/docs/sglang-diffusion/api/cli");
  assert.match(readFileSync(join(docs, `${href}.mdx`), "utf8"), /title: CLI reference/);
});

test("migrated recipes retain unverified status, valid scopes and editable ports", () => {
  assert.equal(migrated.length, 23);
  const shared = readFileSync(join(docs, "src/snippets/_deployment.jsx"), "utf8");
  const builtInIds = new Set([...shared.matchAll(/\bid: \x22([^\x22]+)\x22/g)].map((match) => match[1]));
  for (const config of migrated) {
    for (const hw of config.supportedHardware) {
      assert.ok(builtInIds.has(hw) || config.hardware.some((entry) => entry.id === hw), `${config.modelName}: hidden ${hw}`);
    }
    for (const dim of config.overlayDims) assert.ok(["base", "serve", "request"].includes(dim.scope));
    for (const recipe of config.commandBuilder.resource.verifiedRecipes) {
      const result = resolve(config, { ...recipe, topology_mode: "manual" });
      assert.deepEqual(result.builder.errors, [], config.modelName + " " + recipe.hw);
      if (recipe.id.endsWith("-documented")) {
        assert.equal(recipe.unverified, true);
        assert.equal(result.verified, false);
        assert.deepEqual(result.builder.verification, { serve: "unverified", request: "unverified" });
      } else {
        assert.equal(result.verified, true);
        assert.deepEqual(result.builder.verification, { serve: "verified", request: "verified" });
      }
      assert.equal(result.flags.filter((flag) => flag.startsWith("--port ")).length, 1);
      assert.ok(result.flags.includes("--port {{PORT}}"));
      assert.equal(config.placeholders.PORT.default, config.placeholders.CURL_PORT.default);
    }
  }
});

test("migrated builders reject invalid resources and undocumented topology", () => {
  for (const config of migrated) {
    for (const overrides of [
      { hw: "unknown" },
      { nodes: 2 },
      { gpus_per_node: 0 },
      { gpus_per_node: 1.5 },
      { gpus_per_node: config.commandBuilder.resource.limits.gpus_per_node.max + 1 },
      { topology_mode: "manual", tp_size: 16, ulysses_degree: 16, ring_degree: 8 },
    ]) {
      const result = resolve(config, overrides);
      assert.ok(result.builder.errors.length, config.modelName + JSON.stringify(overrides));
      assert.deepEqual(result.builder.verification, { serve: "error", request: "error" });
      assert.equal(result.verified, false);
    }
  }
});

test("all reachable migrated options produce valid shell requests and no unresolved model", () => {
  let checked = 0;
  for (const config of migrated) {
    let states = config.supportedHardware.map((hw) => selection(config, { hw }));
    for (const dim of config.overlayDims) {
      states = states.flatMap((s) =>
        dim.options
          .filter((option) => !option.showWhen || option.showWhen(s))
          .map((option) => ({ ...s, [dim.id]: option.id })),
      );
    }
    for (const s of states) {
      const result = config.commandBuilder.resolveDeployment(s);
      assert.doesNotMatch(result.flags.join(" "), /undefined|NaN/);
      const command = typeof config.curl === "function" ? config.curl(s) : config.curl;
      assert.doesNotMatch(command, /undefined|\\n/);
      const shell = spawnSync("bash", ["-n"], { input: command, encoding: "utf8" });
      assert.equal(shell.status, 0, config.modelName + shell.stderr);
      const json = command.match(/-d '([\s\S]+)'$/)?.[1];
      if (json) assert.doesNotThrow(() => JSON.parse(json));
      checked++;
    }
  }
  assert.ok(checked > 300);
});

test("legacy image hardware, precision and checkpoint choices remain available", () => {
  const flux = get("/FLUX/FLUX.mdx");
  const qwen = get("/Qwen-Image/Qwen-Image.mdx");
  const edit = get("/Qwen-Image/Qwen-Image-Edit.mdx");
  const zimage = get("/Z-Image/Z-Image-Turbo.mdx");
  assert.equal(flux.supportedHardware.length, 11);
  assert.equal(qwen.supportedHardware.length, 10);
  assert.equal(edit.supportedHardware.length, 8);
  assert.equal(zimage.supportedHardware.length, 10);
  assert.ok(resolve(flux, { hw: "arc_b", version: "flux2-dev", gpus_per_node: 4 }).flags.includes("--tp-size 4"));
  assert.ok(resolve(flux, { hw: "a2", version: "flux2-dev", gpus_per_node: 2 }).flags.includes("--tp-size 2"));
  assert.ok(
    resolve(qwen, { hw: "b200", precision: "nvfp4" }).flags.includes(
      "--model-path lmsys/qwen-image-2512-modelopt-nvfp4-sglang",
    ),
  );
  assert.equal(qwen.overlayDims[0].options[1].showWhen({ hw: "h100" }), false);
  assert.ok(resolve(zimage, { hw: "a3", gpus_per_node: 2 }).flags.includes("--tp-size 2"));
  assert.match(curl(edit), /\/v1\/images\/edits/);
  assert.match(curl(edit), /image=@\{\{INPUT_IMAGE\}\}/);
});

test("H3-Image recommends the measured topology within the selected capacity", () => {
  const config = get("/MiniMax/MiniMax-H3-Image.mdx");
  const resource = config.commandBuilder.resource;
  for (const [gpus, ulysses] of [[1, 1], [2, 2]]) {
    const s = selection(config, { hw: "h200", gpus_per_node: gpus, size: "4736x3552" });
    const recipe = resource.recommendedRecipe(s);
    assert.equal(recipe.gpus_per_node, gpus);
    assert.equal(recipe.ulysses_degree, ulysses);
    assert.equal(recipe.verifiedWhen(s), true);
    assert.equal(recipe.verifiedWhen({ ...s, size: "5472x3072" }), false);
    assert.equal(recipe.verifiedWhen({ ...s, mode: "edit" }), false);
  }
  const four = resource.recommendedRecipe(selection(config, { hw: "h200", gpus_per_node: 4 }));
  assert.equal(four.gpus_per_node, 4);
  assert.equal(four.ulysses_degree, 4);
  assert.equal(four.unverified, true);
  assert.equal(four.verifiedWhen(selection(config, { hw: "h200", gpus_per_node: 4 })), false);
});

test("H3-Image derives capacity-aware commands without borrowing video-only features", () => {
  const config = get("/MiniMax/MiniMax-H3-Image.mdx");
  const resource = config.commandBuilder.resource;
  for (const [hw, gpus, tp, ulysses, placement] of [
    ["b200", 1, 1, 1, "auto"], ["gb300", 4, 1, 4, "auto"],
    ["h100", 1, 1, 1, "offload"], ["h100", 2, 1, 2, "resident"],
    ["h800", 2, 1, 2, "resident"],
    ["rtx3060", 1, 1, 1, "layerwise"], ["rtx4090", 1, 1, 1, "layerwise"],
    ["rtx5090", 1, 1, 1, "layerwise"], ["rtx6000ada", 1, 1, 1, "layerwise"],
    ["rtx3090", 2, 1, 2, "layerwise"],
  ]) {
    const selected = selection(config, { hw, gpus_per_node: gpus });
    const recipe = resource.recommendedRecipe(selected);
    assert.ok(recipe, hw);
    assert.equal(recipe.gpus_per_node, gpus);
    assert.equal(recipe.tp_size, tp);
    assert.equal(recipe.ulysses_degree, ulysses);
    assert.equal(recipe.placement, placement);
    assert.equal(recipe.encoder, gpus > 1 ? "fold" : "auto");
    assert.equal(recipe.adaln, "online");
    assert.equal(recipe.unverified, true);
    const result = resolve(config, { ...recipe, topology_mode: "manual" });
    assert.deepEqual(result.builder.errors, []);
    assert.deepEqual(result.builder.verification, { serve: "unverified", request: "unverified" });
    assert.equal(recipe.verifiedWhen(selected), false);
    assert.match(result.builder.warnings.join(" "), /[Dd]erived/);
  }
  for (const hw of config.supportedHardware) {
    const recipes = resource.verifiedRecipes.filter((recipe) => recipe.hw === hw);
    assert.ok(recipes.length, hw);
    const starting = recipes.find((recipe) => recipe.default) || recipes[0];
    assert.deepEqual(resolve(config, { ...starting, topology_mode: "manual" }).builder.errors, []);
  }
  const small = resolve(config, { hw: "rtx5090", gpus_per_node: 1 });
  assert.match(small.builder.errors.join(" "), /Layerwise offload/);
  assert.equal(small.verified, false);
  assert.equal(small.builder.verification.serve, "error");
  const flags = config.overlayDims.filter((dim) => dim.scope === "serve")
    .flatMap((dim) => dim.options.flatMap((option) => option.flags || []));
  assert.match(flags.join(" "), /all=layerwise-offload/);
  assert.match(flags.join(" "), /--layerwise-prefetch-size transformer=1,text_encoder=1,video_vae=1/);
});

test("H3-Image omits multi-GPU recipes without NVLink and streams small GPUs", () => {
  const config = get("/MiniMax/MiniMax-H3-Image.mdx");
  const resource = config.commandBuilder.resource;
  for (const hw of config.supportedHardware.filter((hw) => hw.startsWith("rtx") && hw !== "rtx3090")) {
    assert.equal(resource.limits.gpus_per_node.disabledWhen({ hw }), true);
    assert.ok(resource.verifiedRecipes.filter((recipe) => recipe.hw === hw).every((recipe) => recipe.gpus_per_node === 1));
    assert.match(resolve(config, { hw, gpus_per_node: 2 }).builder.errors.join(" "), /require NVLink/);
  }
  for (const gpus_per_node of [1, 2]) {
    const recipe = resource.recommendedRecipe(selection(config, { hw: "rtx3090", gpus_per_node }));
    assert.equal(recipe.placement, "layerwise");
    assert.deepEqual(resolve(config, recipe).builder.errors, []);
  }
  assert.match(resolve(config, { hw: "rtx3090", gpus_per_node: 4 }).builder.errors.join(" "), /two-card NVLink pair/);
});

test("H3-Image RTX PRO single-card coverage requires AdaLN precomputation", () => {
  const config = get("/MiniMax/MiniMax-H3-Image.mdx");
  const s = selection(config, { hw: "rtxpro6000" });
  const recipe = config.commandBuilder.resource.recommendedRecipe(s);
  assert.equal(recipe.placement, "resident");
  assert.equal(recipe.adaln, "auto");
  assert.equal(recipe.unverified, undefined);
  for (const placement of ["resident", "offload"]) {
    const selected = { ...s, placement, size: "4736x3552" };
    assert.equal(resolve(config, selected).verified, true);
    assert.equal(resolve(config, { ...selected, adaln: "resident" }).verified, false);
    assert.equal(resolve(config, { ...selected, gpus_per_node: 2, encoder: "fold" }).verified, false);
    assert.equal(resolve(config, { ...selected, mode: "edit", references: "two" }).verified, false);
    assert.equal(resolve(config, { ...selected, mode: "edit", size: "2048x2048", references: "two", quality: "lossless" }).verified, true);
    assert.deepEqual(resolve(config, { ...selected, mode: "edit", size: "2048x2048", references: "two", quality: "exact" }).builder.verification,
      { serve: "verified", request: "unverified" });
  }
});

test("H3-Image 4K verification stays within measured tasks and server settings", () => {
  const config = get("/MiniMax/MiniMax-H3-Image.mdx");
  for (const topology of [
    { gpus_per_node: 1, tp_size: 1, ulysses_degree: 1, ring_degree: 1, encoder: "auto" },
    { gpus_per_node: 2, tp_size: 2, ulysses_degree: 1, ring_degree: 1, encoder: "fold" },
    { gpus_per_node: 2, tp_size: 1, ulysses_degree: 2, ring_degree: 1, encoder: "fold" },
    { gpus_per_node: 2, tp_size: 1, ulysses_degree: 1, ring_degree: 2, encoder: "fold" },
  ]) {
    const base = { hw: "h200", topology_mode: "manual", ...topology };
    for (const quality of ["exact", "lossless"]) {
      for (const task of [
        { mode: "t2i", size: "4736x3552" },
        { mode: "t2i", size: "6272x2688" },
        { mode: "edit", size: "4096x4096" },
      ]) {
        assert.equal(resolve(config, { ...base, ...task, quality }).verified, true);
        for (const override of [{ placement: "resident" }, { placement: "offload" }, { adaln: "resident" }, { warmup: "off" }]) {
          const result = resolve(config, { ...base, ...task, quality, ...override });
          assert.equal(result.verified, false, JSON.stringify({ ...base, ...task, ...override }));
          assert.deepEqual(result.builder.errors, []);
        }
        assert.equal(resolve(config, { ...base, ...task, quality, hw: "b300", placement: "resident" }).verified, true);
      }
    }
    assert.equal(resolve(config, { ...base, mode: "edit", size: "4096x4096", references: "two" }).verified, false);
  }
  const invalid = resolve(config, { hw: "h200", gpus_per_node: 3 });
  assert.ok(invalid.builder.errors.length);
  assert.equal(invalid.verified, false);
  assert.equal(invalid.builder.verification.request, "error");
});

test("H3-Image request controls preserve reference order, seed and native canvas", () => {
  const config = get("/MiniMax/MiniMax-H3-Image.mdx");
  const command = curl(config, { mode: "edit", references: "two", size: "4096x4096", seed: 1234 });
  assert.equal(command.match(/-F \x27image=@/g).length, 2);
  assert.ok(command.indexOf("{{IMAGE_PATH}}") < command.indexOf("{{IMAGE_PATH_2}}"));
  assert.match(command, /seed=1234/);
  assert.match(command, /<Picture 1>.*<Picture 2>/);
  assert.equal(spawnSync("bash", ["-n"], { input: command }).status, 0);
  const json = JSON.parse(curl(config, { seed: 1234, size: "4736x3552" }).match(/-d '([\s\S]+)' \|/)[1]);
  assert.equal(json.seed, 1234);
  assert.equal(json.size, "4736x3552");
  assert.equal(json.generator_device, "cpu");
  assert.equal(json.min_generation_area, undefined);
  assert.deepEqual(resolve(config, { seed: 1234, size: "4736x3552" }).flags, resolve(config).flags);
});

test("H3-Image graph warmup matches the generated request and server references", () => {
  const config = get("/MiniMax/MiniMax-H3-Image.mdx");
  for (const mode of ["t2i", "edit"]) {
    const s = { mode, references: "two", size: "4096x4096", execution: "bcg", placement: "resident", adaln: "online" };
    const result = resolve(config, s);
    const flag = result.flags.find((value) => value.startsWith("--warmup-sampling-params "));
    const warmup = JSON.parse(flag.match(/'(.+)'$/)[1]);
    assert.equal(warmup.width, 4096);
    assert.equal(warmup.height, 4096);
    assert.equal(warmup.quality, "lossless");
    if (mode === "edit") {
      assert.deepEqual(warmup.image_path, ["{{WARMUP_IMAGE_PATH}}", "{{WARMUP_IMAGE_PATH_2}}"]);
      assert.ok(curl(config, s).includes(warmup.prompt));
    } else {
      assert.equal(warmup.image_path, undefined);
      assert.equal(warmup.prompt, JSON.parse(curl(config, s).match(/-d '([\s\S]+)' \|/)[1]).prompt);
    }
    assert.equal(spawnSync("bash", ["-n"], { input: "sglang serve " + result.flags.join(" ") }).status, 0);
  }
  assert.match(resolve(config, { execution: "bcg", warmup: "off" }).builder.errors.join(" "), /capture CUDA graphs/);
});

test("H3-Image quantization remains opt-in with separate hardware and placement coverage", () => {
  const config = get("/MiniMax/MiniMax-H3-Image.mdx");
  const dim = config.overlayDims.find((item) => item.id === "quantization");
  assert.equal(dim.default, "native");
  assert.ok(dim.options.find((option) => option.id === "mxfp8-all").flags.includes("--component-quantizations.text_encoder mxfp8"));
  assert.equal(resolve(config, { quantization: "fp8-all", placement: "layerwise", adaln: "online" }).builder.verification.serve, "verified");
  assert.equal(resolve(config, { quantization: "fp8-dit", placement: "layerwise", adaln: "online" }).builder.verification.serve, "unverified");
  assert.match(resolve(config, { hw: "rtx4090", quantization: "mxfp8-all", placement: "layerwise", adaln: "online" }).builder.errors.join(" "), /Hopper or newer/);
  assert.equal(resolve(config, { hw: "rtxpro6000", quantization: "mxfp8-all", placement: "resident" }).builder.verification.serve, "verified");
  assert.equal(resolve(config, { hw: "rtxpro6000", quantization: "mxfp8-dit", placement: "resident" }).builder.verification.serve, "unverified");
  assert.deepEqual(resolve(config, { quantization: "fp8-all", placement: "resident", adaln: "resident" }).builder.errors, []);
  assert.equal(resolve(config, { execution: "compile", placement: "resident" }).builder.verification.serve, "verified");
  assert.equal(resolve(config, { execution: "compile", placement: "layerwise", adaln: "online" }).builder.verification.serve, "unverified");
  assert.doesNotMatch(curl(config, { quantization: "fp8-all" }), /--quantization|component-quantizations/);
});

test("H3-Image file URLs couple persistent output with a separate image download", () => {
  const config = get("/MiniMax/MiniMax-H3-Image.mdx");
  const base = { hw: "b300", gpus_per_node: 2, encoder: "fold", size: "4736x3552" };
  const temporary = resolve(config, base);
  const persistent = resolve(config, { ...base, delivery: "url" });
  assert.ok(!temporary.flags.some((flag) => flag.startsWith("--output-path")));
  assert.ok(persistent.flags.includes("--output-path {{OUTPUT_DIR}}"));
  assert.deepEqual(persistent.flags.filter((flag) => !flag.startsWith("--output-path")), temporary.flags);
  assert.equal(persistent.verified, true);
  assert.equal(resolve(config, { ...base, delivery: "url", png: "none" }).verified, true);
  for (const override of [
    { hw: "h200" }, { gpus_per_node: 1, encoder: "auto" }, { quality: "exact" },
    { size: "2048x2048" }, { topology_mode: "manual", tp_size: 2, ulysses_degree: 1 },
    { mode: "edit", size: "4096x4096", references: "two" },
  ]) assert.equal(resolve(config, { ...base, delivery: "url", ...override }).verified, false);
  assert.match(config.overlayDims.find((dim) => dim.id === "delivery").description, /restart.*server process/);
  for (const mode of ["t2i", "edit"]) {
    const command = curl(config, { ...base, mode, delivery: "url" });
    assert.match(command, /urllib\.request\.urlretrieve/);
    assert.match(command, /urllib\.parse\.urljoin/);
    assert.doesNotMatch(command, /base64\.b64decode/);
    assert.equal(spawnSync("bash", ["-n"], { input: command }).status, 0);
    if (mode === "edit") assert.match(command, /response_format=url/);
    else assert.equal(JSON.parse(command.match(/-d '([\s\S]+)' \|/)[1]).response_format, "url");
  }
  assert.equal(JSON.parse(curl(config).match(/-d '([\s\S]+)' \|/)[1]).response_format, "b64_json");
});

test("H3-Image FP8 attention is explicit and scoped to measured Spark workloads", () => {
  const config = get("/MiniMax/MiniMax-H3-Image.mdx");
  const dim = config.overlayDims.find((item) => item.id === "attention");
  assert.equal(dim.default, "native");
  const fp8 = dim.options.find((option) => option.id === "fp8");
  assert.deepEqual(fp8.flags, ["--component-attention-backends.transformer fp8_fa_sm120"]);
  const server = { hw: "dgx-spark", quantization: "mxfp8-all", attention: "fp8" };
  for (const task of [
    { size: "2048x2048" }, { size: "4736x3552" },
    { mode: "edit", size: "4096x4096" },
  ]) assert.equal(resolve(config, { ...server, ...task }).verified, true);
  for (const task of [
    { size: "6272x2688" }, { quality: "exact" }, { mode: "edit", size: "2048x2048" },
    { mode: "edit", size: "4096x4096", references: "two" },
  ]) assert.deepEqual(resolve(config, { ...server, ...task }).builder.verification,
    { serve: "verified", request: "unverified" });
  assert.equal(resolve(config, { ...server, quantization: "native" }).verified, false);
  assert.equal(resolve(config, { ...server, hw: "rtxpro6000", placement: "resident" }).verified, false);
  assert.match(resolve(config, { ...server, hw: "h200" }).builder.errors.join(" "), /SM120\/SM121/);
  assert.match(resolve(config, { ...server, topology_mode: "manual", ring_degree: 2 }).builder.errors.join(" "), /Ring parallelism/);
  assert.doesNotMatch(curl(config, server), /attention-backends/);
});

test("H3-Image request coverage does not change measured server coverage", () => {
  const config = get("/MiniMax/MiniMax-H3-Image.mdx");
  const server = { hw: "h200", gpus_per_node: 2, encoder: "fold" };
  const baseline = resolve(config, server);
  assert.equal(baseline.verified, true);
  for (const request of [
    { size: "1024x1024" },
    { size: "5472x3072" },
    { quality: "exact" },
    { mode: "edit", size: "4096x4096", references: "two" },
  ]) {
    const result = resolve(config, { ...server, ...request });
    assert.deepEqual(result.flags, baseline.flags);
    assert.deepEqual(result.builder.verification, { serve: "verified", request: "unverified" });
  }
  assert.equal(resolve(config, { ...server, warmup: "off" }).builder.verification.serve, "unverified");
});

test("H3-Image Spark verifies native single-GB10 Auto recipes within measured scope", () => {
  const config = get("/MiniMax/MiniMax-H3-Image.mdx");
  const resource = config.commandBuilder.resource;
  const s = selection(config, { hw: "dgx-spark" });
  const recipe = resource.recommendedRecipe(s);
  assert.equal(recipe.unverified, undefined);
  assert.equal(recipe.adaln, "auto");
  assert.equal(recipe.encoder, "auto");
  assert.equal(recipe.placement, "auto");
  assert.equal(resource.limits.gpus_per_node.disabledWhen(s), true);
  assert.equal(resource.limits.gpus_per_node.disabledValue, 1);
  for (const task of [
    { size: "2048x2048" }, { mode: "edit", size: "2048x2048" },
    { size: "4736x3552" }, { mode: "edit", size: "4096x4096" }, { size: "6272x2688" },
  ]) {
    const result = resolve(config, { ...recipe, ...task });
    assert.deepEqual(result.builder.errors, []);
    assert.equal(result.builder.resolvedSettings.adaln, "Precompute");
    assert.deepEqual(result.builder.verification, { serve: "verified", request: "verified" });
    assert.equal(result.verified, true);
  }
  for (const override of [
    { size: "3552x4736" }, { size: "4096x4096" }, { delivery: "url" }, { png: "none" },
    { mode: "edit", size: "4096x4096", references: "two" }, { placement: "resident" },
    { placement: "offload" }, { warmup: "off" }, { conditioning: "off" },
    { mode: "edit", references: "two", quality: "exact" },
  ]) assert.equal(resolve(config, { ...recipe, ...override }).verified, false);
  assert.ok(resolve(config, { ...recipe, gpus_per_node: 2 }).builder.errors.length);
  assert.match(resolve(config, { ...recipe, adaln: "resident" }).builder.errors.join(" "), /requires native AdaLN precomputation/);
});

test("H3-Image conditioning reuse is a server choice with separate coverage", () => {
  const config = get("/MiniMax/MiniMax-H3-Image.mdx");
  const dim = config.overlayDims.find((entry) => entry.id === "conditioning");
  assert.equal(dim.scope, "serve");
  assert.deepEqual(dim.options.find((option) => option.id === "off").flags, ["--disable-conditioning-cache"]);
  const base = { hw: "h200", mode: "edit", size: "2048x2048" };
  assert.equal(resolve(config, base).verified, true);
  const off = resolve(config, { ...base, conditioning: "off" });
  assert.deepEqual(off.builder.errors, []);
  assert.deepEqual(off.builder.verification, { serve: "verified", request: "verified" });
  for (const request of [{ mode: "t2i" }, { size: "4096x4096" }, { references: "two" }, { quality: "exact" }]) {
    assert.deepEqual(resolve(config, { ...base, conditioning: "off", ...request }).builder.verification, { serve: "verified", request: "unverified" });
  }
  for (const server of [{ hw: "b300" }, { placement: "offload" }, { adaln: "online" }, { warmup: "off" }]) {
    assert.equal(resolve(config, { ...base, conditioning: "off", ...server }).verified, false);
  }
  assert.equal(curl(config, { ...base, conditioning: "off" }), curl(config, base));
  const recipe = config.commandBuilder.resource.recommendedRecipe(selection(config, { ...base, conditioning: "off" }));
  assert.equal(recipe.conditioning, "on");
  assert.equal(recipe.verifiedWhen(selection(config, { ...base, conditioning: "off" })), true);
});

test("H3-Image VAE scheduling keeps local coverage separate from request choices", () => {
  const config = get("/MiniMax/MiniMax-H3-Image.mdx");
  const dim = config.overlayDims.find((entry) => entry.id === "vae");
  assert.equal(dim.scope, "serve");
  assert.deepEqual(dim.options.find((option) => option.id === "local").flags, ["--vae-config.use-parallel-tiling false"]);
  const base = { hw: "h200", gpus_per_node: 2, encoder: "fold", size: "4736x3552" };
  assert.equal(resolve(config, { ...base, vae: "local" }).verified, true);
  assert.equal(resolve(config, { ...base, hw: "b300", vae: "local" }).verified, true);
  assert.deepEqual(resolve(config, { ...base, vae: "local", size: "2048x2048" }).builder.verification, { serve: "verified", request: "unverified" });
  for (const server of [{ conditioning: "off" }, { placement: "resident" }, { adaln: "online" }, { gpus_per_node: 1 }]) {
    assert.equal(resolve(config, { ...base, vae: "local", ...server }).verified, false);
  }
  assert.equal(curl(config, { ...base, vae: "local" }), curl(config, base));
  const recipe = config.commandBuilder.resource.recommendedRecipe(selection(config, { ...base, vae: "local" }));
  assert.equal(recipe.vae, "auto");
});

test("H3-Image PNG compression stays request-scoped and preserves the default payload", () => {
  const config = get("/MiniMax/MiniMax-H3-Image.mdx");
  assert.equal(config.overlayDims.find((dim) => dim.id === "png").scope, "request");
  assert.doesNotMatch(curl(config), /output_compression/);
  const server = { hw: "h200", gpus_per_node: 2, encoder: "fold", size: "4736x3552" };
  const uncompressed = resolve(config, { ...server, png: "none" });
  assert.deepEqual(uncompressed.flags, resolve(config, server).flags);
  assert.deepEqual(uncompressed.builder.verification, { serve: "verified", request: "verified" });
  assert.deepEqual(resolve(config, { ...server, hw: "b300", png: "none" }).builder.verification, { serve: "verified", request: "verified" });
  const payload = JSON.parse(curl(config, { ...server, png: "none" }).match(/-d '([\s\S]+)' \|/)[1]);
  assert.equal(payload.output_compression, 0);
  assert.equal(payload.output_format, "png");
  assert.equal(payload.quality, "lossless");
  const edit = curl(config, { ...server, mode: "edit", size: "4096x4096", png: "none" });
  assert.match(edit, /-F 'output_compression=0'/);
  assert.equal(spawnSync("bash", ["-n"], { input: edit }).status, 0);
  for (const request of [{ size: "2048x2048" }, { quality: "exact" }, { mode: "edit", size: "4096x4096", references: "two" }, { vae: "local" }]) {
    assert.equal(resolve(config, { ...server, png: "none", ...request }).builder.verification.request, "unverified");
  }
});

test("H3-Image AMD recipes use AITER Auto placement and their measured 4K scope", () => {
  const config = get("/MiniMax/MiniMax-H3-Image.mdx");
  const resource = config.commandBuilder.resource;
  for (const hw of ["mi355x", "mi350x", "mi325x", "mi300x"]) {
    assert.ok(config.supportedHardware.includes(hw), hw);
    assert.equal(config.hardware.find((entry) => entry.id === hw).vendor, "amd");
    for (const [gpus_per_node, tp_size, ulysses_degree] of [[1, 1, 1], [2, 2, 1], [2, 1, 2], [4, 4, 1], [4, 1, 4], [8, 1, 8], [8, 8, 1]]) {
      const base = { hw, gpus_per_node, topology_mode: "manual", tp_size, ulysses_degree, ring_degree: 1 };
      for (const task of [
        { size: "4736x3552" }, { size: "6272x2688" }, { mode: "edit", size: "4096x4096" },
        { size: "2048x2048" }, { mode: "edit", size: "2048x2048" },
      ]) {
        const result = resolve(config, { ...base, ...task });
        assert.deepEqual(result.builder.errors, []);
        assert.equal(result.verified, true, JSON.stringify({ ...base, ...task }));
        assert.equal(result.builder.resolvedSettings.attention, "AITER (auto)");
        assert.equal(result.builder.resolvedSettings.adaln, "Keep weights");
        assert.ok(!result.flags.some((flag) => flag.startsWith("--attention-backend")));
      }
      for (const override of [
        { size: "5472x3072" }, { quality: "exact" }, { placement: "resident" }, { adaln: "online" },
        { warmup: "off" }, { quantization: "fp8-all" }, { mode: "edit", size: "4096x4096", references: "two" },
      ]) assert.equal(resolve(config, { ...base, size: "4736x3552", ...override }).verified, false);
    }
    for (const gpus_per_node of [1, 2, 4, 8]) {
      const recipe = resource.recommendedRecipe(selection(config, { hw, gpus_per_node }));
      assert.equal(recipe.ulysses_degree, gpus_per_node);
      assert.equal(recipe.unverified, undefined);
    }
    const ring = resolve(config, { hw, gpus_per_node: 2, topology_mode: "manual", tp_size: 1, ulysses_degree: 1, ring_degree: 2 });
    assert.match(ring.builder.errors.join(" "), /Ring parallelism requires FlashAttention/);
  }
  assert.equal(resolve(config, { hw: "h200", size: "4736x3552" }).builder.resolvedSettings.attention, undefined);
});

test("H3-Image Ascend A3 recipes use LaserAttention, resident fold, online AdaLN and measured scope", () => {
  const config = get("/MiniMax/MiniMax-H3-Image.mdx");
  const resource = config.commandBuilder.resource;
  assert.ok(config.supportedHardware.includes("a3"));
  assert.equal(config.hardware.find((entry) => entry.id === "a3").vendor, "npu");
  const rec = resource.recommendedRecipe(selection(config, { hw: "a3", gpus_per_node: 4 }));
  assert.equal(rec.tp_size, 2);
  assert.equal(rec.ulysses_degree, 2);
  assert.equal(rec.ring_degree, 1);
  assert.equal(rec.placement, "resident");
  assert.equal(rec.encoder, "fold");
  assert.equal(rec.adaln, "online");
  assert.equal(rec.unverified, undefined);
  for (const [tp_size, ulysses_degree] of [[2, 2], [4, 1], [1, 4]]) {
    const base = {
      hw: "a3",
      gpus_per_node: 4,
      topology_mode: "manual",
      tp_size,
      ulysses_degree,
      ring_degree: 1,
      placement: "resident",
      encoder: "fold",
      adaln: "online",
    };
    for (const task of [
      { size: "2048x2048" },
      { size: "4736x3552" },
      { mode: "edit", size: "2048x2048", references: "one" },
      { mode: "edit", size: "2048x2048", references: "two" },
    ]) {
      const result = resolve(config, { ...base, ...task });
      assert.deepEqual(result.builder.errors, []);
      assert.equal(result.verified, true, JSON.stringify({ ...base, ...task }));
      assert.equal(result.builder.resolvedSettings.attention, "LaserAttention");
      assert.ok(result.flags.includes("--attention-backend laser_attn"));
    }
    for (const override of [
      { size: "6272x2688" },
      { mode: "edit", size: "4096x4096" },
      { quality: "exact" },
      { placement: "auto" },
      { adaln: "resident" },
      { warmup: "off" },
    ]) assert.equal(resolve(config, { ...base, size: "4736x3552", ...override }).verified, false);
  }
  const ring = resolve(config, {
    hw: "a3",
    gpus_per_node: 4,
    topology_mode: "manual",
    tp_size: 2,
    ulysses_degree: 1,
    ring_degree: 2,
    placement: "resident",
    encoder: "fold",
    adaln: "online",
  });
  assert.match(ring.builder.errors.join(" "), /LaserAttention on Ascend A3 does not support Ring/);
  const fp8 = resolve(config, {
    hw: "a3",
    gpus_per_node: 4,
    placement: "resident",
    encoder: "fold",
    adaln: "online",
    quantization: "fp8-all",
  });
  assert.match(fp8.builder.errors.join(" "), /Native BF16/);
});

test("Wan preserves standard, multi-GPU, Ascend and LoRA recipes", () => {
  const wan21 = get("/Wan/Wan2.1.mdx");
  assert.equal(wan21.overlayDims.find((dim) => dim.id === "variant").options.length, 3);
  for (const hw of wan21.supportedHardware.filter((id) => !["a2", "a3", "xeon"].includes(id))) {
    const result = resolve(wan21, { hw, gpus_per_node: 4 });
    assert.deepEqual(result.builder.errors, []);
    for (const flag of [
      "--dit-layerwise-offload true",
      "--num-gpus 4",
      "--ulysses-degree 2",
      "--enable-cfg-parallel",
    ])
      assert.ok(result.flags.includes(flag));
  }
  const ascend21 = resolve(wan21, { hw: "a3", gpus_per_node: 8 });
  for (const flag of ["--tp-size 2", "--sp-degree 4", "--num-gpus 8", "--attention-backend laser_attn"])
    assert.ok(ascend21.flags.includes(flag));
  assert.equal(body(wan21, { variant: "i2v-14b" }).input_reference, "{{INPUT_IMAGE}}");
  assert.ok(resolve(wan21).flags.includes("--lora-path NIVEDAN/wan2.1-lora"));

  const wan22 = get("/Wan/Wan2.2.mdx");
  assert.equal(wan22.overlayDims.find((dim) => dim.id === "variant").options.length, 3);
  for (const hw of ["b200", "b300", "h200"]) {
    for (const [gpus, cfg, ulysses] of [[1, 1, 1], [2, 2, 1], [4, 2, 2], [8, 2, 4]]) {
      const result = resolve(wan22, { hw, gpus_per_node: gpus });
      assert.deepEqual(result.builder.errors, []);
      assert.ok(result.flags.includes("--performance-mode speed"));
      assert.ok(!result.flags.some((flag) => flag.startsWith("--flow-shift")));
      assert.ok(!result.flags.some((flag) => flag.startsWith("--quantization")));
      assert.ok(result.flags.includes("--warmup-resolutions 1280x720"));
      if (gpus > 1) assert.ok(result.flags.includes(`--num-gpus ${gpus}`));
      if (cfg > 1) assert.ok(result.flags.includes(`--cfg-parallel-size ${cfg}`));
      if (ulysses > 1) assert.ok(result.flags.includes(`--ulysses-degree ${ulysses}`));

      const fp8 = resolve(wan22, { hw, gpus_per_node: gpus, precision: "fp8" });
      assert.deepEqual(fp8.builder.errors, []);
      assert.ok(fp8.flags.includes("--quantization fp8"));
      assert.equal(fp8.verified, hw === "b200" || hw === "b300");
    }
  }
  const h3 = get("/MiniMax/MiniMax-H3.mdx");
  assert.equal(
    resolve(h3, { hw: "b200", gpus_per_node: 4 }).builder.resolvedSettings.attention,
    "FlashInfer cute-dsl (main) / cuDNN / FA (auto)",
  );
  assert.equal(
    resolve(h3, { hw: "gb200", gpus_per_node: 4 }).builder.resolvedSettings.attention,
    "FlashInfer cute-dsl (main) / cuDNN / FA (auto)",
  );
  assert.equal(
    resolve(h3, { hw: "b300", gpus_per_node: 8 }).builder.resolvedSettings.attention,
    "Dynamic cuDNN / FA (auto)",
  );
  assert.equal(
    resolve(h3, { hw: "gb300", gpus_per_node: 4 }).builder.resolvedSettings.attention,
    "Dynamic cuDNN / FA (auto)",
  );
  const h100g4 = resolve(wan22, { hw: "h100", gpus_per_node: 4 });
  assert.deepEqual(h100g4.builder.errors, []);
  for (const flag of ["--num-gpus 4", "--cfg-parallel-size 1", "--ulysses-degree 4", "--performance-mode speed"])
    assert.ok(h100g4.flags.includes(flag));
  const h100g8 = resolve(wan22, { hw: "h100", gpus_per_node: 8 });
  assert.deepEqual(h100g8.builder.errors, []);
  for (const flag of ["--num-gpus 8", "--cfg-parallel-size 2", "--ulysses-degree 4", "--warmup-num-frames 21", "--performance-mode speed"])
    assert.ok(h100g8.flags.includes(flag));
  for (const hw of ["mi300x", "mi325x", "mi355x"]) {
    const result = resolve(wan22, { hw, gpus_per_node: 4 });
    assert.deepEqual(result.builder.errors, []);
    for (const flag of ["--dit-layerwise-offload true", "--num-gpus 4", "--ulysses-degree 2", "--enable-cfg-parallel"])
      assert.ok(result.flags.includes(flag));
  }
  const ascend22 = resolve(wan22, { hw: "a3", gpus_per_node: 8 });
  for (const flag of ["--tp-size 2", "--sp-degree 4", "--num-gpus 8", "--attention-backend laser_attn"])
    assert.ok(ascend22.flags.includes(flag));
  assert.equal(body(wan22, { variant: "i2v-14b" }).input_reference, "{{INPUT_IMAGE}}");
  assert.ok(!resolve(wan22).flags.some((flag) => flag.startsWith("--lora-path")));
});

test("LTX request controls do not leak into startup and decoder loading is explicit", () => {
  const config = get("/LTX/LTX2.5.mdx");
  const startup = resolve(config, { decoder_weights: "loaded" });
  const request = resolve(config, { decoder_weights: "loaded", decoder: "diffusion", duration: "auto" });
  assert.deepEqual(request.flags, startup.flags);
  assert.ok(request.flags.includes("--load-diffusion-decoder"));
  assert.ok(resolve(config, { decoder: "diffusion" }).builder.errors.length);
  assert.equal(body(config, { decoder: "diffusion", duration: "auto" }).use_diffusion_decoder, true);
  assert.equal(body(config, { duration: "auto" }).auto_duration, true);
  assert.equal(body(config, { duration: "auto" }).num_frames, undefined);
  assert.equal(body(config).num_frames, 121);
  assert.equal(body(config, { pipeline: "two-stage", weights: "dev" }).size, "1920x1088");
  assert.equal(body(config, { weights: "dev" }).guidance_scale, 3);
  const previous = get("/LTX/LTX2 & LTX2.3.mdx");
  assert.equal(
    previous.commandBuilder.resource.verifiedRecipes.find((recipe) => recipe.hw === "cuda").device,
    "original",
  );
  assert.ok(
    resolve(previous, { gpus_per_node: 4, lora: "transition" }).flags.includes(
      "--lora-weight-name ltx2.3-transition.safetensors",
    ),
  );
});

test("structured prompts and realtime protocols remain model-specific", () => {
  const ideogram = get("/Ideogram/Ideogram4.mdx");
  const fal = body(ideogram, { checkpoint: "instant" });
  assert.ok(JSON.parse(fal.prompt).compositional_deconstruction.elements.length);
  assert.equal(fal.preset, undefined);
  assert.equal(body(ideogram).preset, "V4_QUALITY_48");
  for (const [checkpoint, suffix] of [["dev46", ""], ["dev46fp8", "-fp8"], ["dev46nf4", "-nf4"]]) {
    const request = body(ideogram, { checkpoint });
    assert.equal(request.model, "ideogram-ai/Ideogram-4.6-dev" + suffix);
    assert.equal(request.preset, undefined);
    const editCurl = curl(ideogram, { hw: "rtx5090", checkpoint, mode: "edit" });
    assert.match(editCurl, /\/v1\/images\/edits/);
    assert.match(editCurl, /image=@\{\{IMAGE_PATH\}\}/);
    assert.match(editCurl, /image=@\{\{IMAGE_PATH_2\}\}/);
    for (const mode of ["t2i", "edit"]) {
      const rtx = resolve(ideogram, { hw: "rtx5090", checkpoint, mode });
      assert.equal(rtx.verified, true);
      assert.deepEqual(rtx.builder.errors, []);
      if (checkpoint === "dev46") {
        assert.ok(rtx.flags.includes("--component-residency dit=resident text_encoder=layerwise-offload vae=resident"));
      } else if (checkpoint === "dev46fp8") {
        assert.ok(rtx.env.includes("SGLANG_DIFFUSION_FP8_WEIGHT_DEQUANT_CACHE=0"));
        assert.ok(rtx.flags.includes("--component-residency all=resident"));
      } else {
        assert.ok(rtx.flags.includes("--component-residency all=resident"));
      }
    }
  }
  assert.ok(resolve(ideogram, { hw: "rtx5090", checkpoint: "nf4", mode: "edit" }).builder.errors.length);
  const gpuLimit = ideogram.commandBuilder.resource.limits.gpus_per_node;
  assert.equal(gpuLimit.disabledWhen(selection(ideogram, { hw: "rtx5090", checkpoint: "dev46" })), false);
  assert.equal(gpuLimit.disabledWhen(selection(ideogram, { hw: "rtx5090", checkpoint: "dev46fp8" })), false);
  assert.equal(gpuLimit.disabledWhen(selection(ideogram, { hw: "rtx5090", checkpoint: "dev46nf4" })), true);
  assert.equal(gpuLimit.disabledWhen(selection(ideogram, { hw: "h200", checkpoint: "dev46" })), false);
  assert.equal(gpuLimit.disabledWhen(selection(ideogram, { hw: "h200", checkpoint: "nf4" })), true);
  for (const checkpoint of ["dev46", "dev46fp8"]) {
    for (const mode of ["t2i", "edit"]) {
      const tp2 = resolve(ideogram, { hw: "rtx5090", gpus_per_node: 2, checkpoint, mode });
      assert.equal(tp2.verified, true);
      assert.deepEqual(tp2.builder.errors, []);
      assert.ok(tp2.flags.includes("--num-gpus 2"));
      assert.ok(tp2.flags.includes("--tp-size 2"));
      assert.ok(tp2.flags.includes("--component-residency all=resident"));
      if (checkpoint === "dev46fp8") assert.ok(tp2.env.includes("SGLANG_DIFFUSION_FP8_WEIGHT_DEQUANT_CACHE=0"));
    }
  }
  assert.ok(resolve(ideogram, { hw: "rtx5090", gpus_per_node: 2, checkpoint: "dev46nf4" }).builder.errors.length);
  assert.ok(resolve(ideogram, { hw: "h200", gpus_per_node: 2, checkpoint: "nf4" }).builder.errors.length);
  // Ideogram 4.6 dev unlocks unverified 4/8-GPU 2D Ulysses x K/V-Gather & TP x K/V-Gather layouts (18 heads).
  const h200u2k2 = resolve(ideogram, { hw: "h200", gpus_per_node: 4, checkpoint: "dev46", mode: "edit" });
  assert.deepEqual(h200u2k2.builder.errors, []);
  assert.equal(h200u2k2.verified, false);
  assert.deepEqual(h200u2k2.builder.topology, { tp_size: 1, ulysses_degree: 2, ring_degree: 1, kv_gather_degree: 2 });
  assert.ok(h200u2k2.flags.includes("--ulysses-degree 2") && h200u2k2.flags.includes("--kv-gather-degree 2"));
  const h200u2k4 = resolve(ideogram, { hw: "h200", gpus_per_node: 8, checkpoint: "dev46fp8", mode: "t2i" });
  assert.deepEqual(h200u2k4.builder.errors, []);
  assert.equal(h200u2k4.verified, false);
  assert.deepEqual(h200u2k4.builder.topology, { tp_size: 1, ulysses_degree: 2, ring_degree: 1, kv_gather_degree: 4 });
  const rtx5090t2k2 = resolve(ideogram, { hw: "rtx5090", gpus_per_node: 4, checkpoint: "dev46", mode: "edit" });
  assert.deepEqual(rtx5090t2k2.builder.errors, []);
  assert.equal(rtx5090t2k2.verified, false);
  assert.deepEqual(rtx5090t2k2.builder.topology, { tp_size: 2, ulysses_degree: 1, ring_degree: 1, kv_gather_degree: 2 });
  assert.ok(rtx5090t2k2.flags.includes("--component-residency all=resident"));
  // Explicit padded Ulysses (18 -> 20 heads) is allowed with a warning; non-dividing TP and Ring SP are rejected.
  const paddedU4 = resolve(ideogram, {
    hw: "h200", gpus_per_node: 4, checkpoint: "dev46",
    topology_mode: "manual", tp_size: 1, ulysses_degree: 4, ring_degree: 1, kv_gather_degree: 1,
  });
  assert.deepEqual(paddedU4.builder.errors, []);
  assert.equal(paddedU4.verified, false);
  assert.ok(paddedU4.flags.includes("--ulysses-degree 4"));
  assert.ok(paddedU4.builder.warnings.some((w) => w.includes("pads 18 TP-local attention heads to 20")));
  assert.ok(
    resolve(ideogram, {
      hw: "h200", gpus_per_node: 4, checkpoint: "dev46",
      topology_mode: "manual", tp_size: 4, ulysses_degree: 1, ring_degree: 1, kv_gather_degree: 1,
    }).builder.errors.length,
  );
  assert.ok(
    resolve(ideogram, {
      hw: "h200", gpus_per_node: 4, checkpoint: "dev46",
      topology_mode: "manual", tp_size: 1, ulysses_degree: 2, ring_degree: 2, kv_gather_degree: 1,
    }).builder.errors.length,
  );
  const lingbot = JSON.parse(body(get("/LingBot-Video/LingBot-Video-MoE.mdx")).prompt);
  assert.ok(lingbot.prominent_elements[0].actions.length);
  for (const suffix of ["/LingBot-World/LingBot-World.mdx", "/LingBot-World/LingBot-World-2.0.mdx"])
    assert.match(curl(get(suffix)), /\/v1\/models$/);
  const sana = get("/SANA-WM/SANA-WM.mdx");
  assert.match(curl(sana, { checkpoint: "streaming", mode: "realtime" }), /\/v1\/models$/);
  assert.equal(body(sana).diffusers_kwargs.action, "w-80,wl-80,l-80,wj-80");
  assert.ok(resolve(sana, { checkpoint: "dense", mode: "realtime" }).builder.errors.length);
});

test("Motubrain 2.0 VLA builder preserves locked single-GPU limits, MXFP8 gating, and quoted paths", async () => {
  const page = readFileSync(join(docs, "cookbook/diffusion/GensPI/Motubrain-2.0.mdx"), "utf8")
  assert.match(page, /href="\/cookbook\/browse\/by-modality\?tag=wam">WAM</)
  assert.ok(page.indexOf("## 1. Quick start") < page.search(/<Deployment\s+config=\{config\}(?:\s|\/)/))
  assert.ok(page.search(/<Deployment\s+config=\{config\}(?:\s|\/)/) < page.indexOf("## 2. Model capabilities"))
  const src = readFileSync(join(docs, "src/snippets/configs/GensPI/motubrain2.jsx"), "utf8")
  const { config: mb } = await import("data:text/javascript," + encodeURIComponent(src))
  for (const [key, bounds] of Object.entries(mb.commandBuilder.resource.limits)) {
    if (bounds.disabledWhen?.(selection(mb, { weights: "base" }))) {
      assert.equal(bounds.disabledValue, 1, `missing disabledValue on ${key}`)
    }
  }
  const bf16 = resolve(mb, { weights: "base", precision: "native", source: "hub" })
  assert.deepEqual(bf16.builder.errors, [])
  assert.equal(bf16.verified, false)
  assert.ok(!bf16.flags.includes("--mxfp8"))
  assert.ok(bf16.flags.includes("--pipeline-config-path '{{PIPELINE_CONFIG}}'"))
  const localMxfp8 = resolve(mb, { weights: "piper", precision: "mxfp8", source: "local" })
  assert.deepEqual(localMxfp8.builder.errors, [])
  assert.ok(localMxfp8.flags.includes("--model-path '{{LOCAL_MODEL_PATH}}'"))
  assert.ok(localMxfp8.flags.includes("--mxfp8"))
  assert.ok(resolve(mb, { precision: "mxfp8", source: "hub" }).builder.errors.length > 0)
  const precisionOpt = mb.overlayDims.find((d) => d.id === "precision").options.find((o) => o.id === "mxfp8")
  assert.equal(precisionOpt.disabled(selection(mb, { source: "hub" })), true)
  assert.equal(precisionOpt.disabled(selection(mb, { source: "local" })), false)
})

test("Vidu S3 verification follows the measured GPU and variant", () => {
  const config = get("GensPI/Vidu-S3.mdx");
  for (const hw of ["b300", "b200", "rtxpro6000", "rtx5090"]) {
    for (const weights of ["editing-mini", "avatar-mini", "editing-pro", "avatar-pro"]) {
      for (const gpus of [1, 4]) {
        const cell = resolve(config, { hw, weights, gpus_per_node: gpus });
        const mini = weights.endsWith("-mini");
        const oneGpuOnly = hw === "rtx5090" || hw === "rtxpro6000";
        const valid = mini ? gpus === 1 || !oneGpuOnly : gpus === 4;
        const measured = hw === "b300" || (hw === "b200" && gpus === 1) ||
          (hw === "rtxpro6000" && mini) || (hw === "rtx5090" && weights === "editing-mini");
        const expected = !valid ? "error" : measured ? "verified" : "unverified";
        assert.deepEqual(cell.builder.verification, { serve: expected, request: expected });
        assert.ok(!cell.flags.some((flag) => flag.startsWith("--revision")));
        assert.deepEqual(cell.flags.filter((flag) => flag.startsWith("--attention-backend")),
          hw === "b300" ? [] : ["--attention-backend torch_sdpa"]);
        assert.equal(cell.flags.includes("--text-encoder-cpu-offload true"), hw === "rtx5090");
      }
    }
  }
});

test("diffusion builder uses unified AR cards, vendor-grouped hardware, dimension help, resolved settings, clean text, and header-placed Copy", () => {
  const shared = readFileSync(join(docs, "src/snippets/_deployment.jsx"), "utf8");
  const builderStart = shared.indexOf("\n  if (commandBuilder) {\n");
  assert.ok(builderStart >= 0);
  const builderSrc = shared.slice(builderStart, shared.indexOf("\n  const selectedHwDesc =", builderStart));

  assert.doesNotMatch(builderSrc, /sgd-builder-setting-layout|sgd-builder-request-direct|builderServerSetting|sgd-builder-scope-tabs/);
  assert.match(builderSrc, /className="not-prose sg-command-visualizer sgd-ar-builder"/);
  assert.match(builderSrc, /\{hwGroups\.map\(\(g, groupIndex\) => \(/);

  const rowStart = builderSrc.indexOf("const renderBuilderRow =");
  const rowEnd = builderSrc.indexOf("const summarizeOverrides =", rowStart);
  assert.ok(rowStart >= 0 && rowEnd > rowStart);
  const rowSrc = builderSrc.slice(rowStart, rowEnd);
  assert.match(rowSrc, /const resolvedValue = cleanBuilderText\(builderMeta\.resolvedSettings\?\.\[dim\.id\]\)/);
  assert.match(rowSrc, /className="sg-dep-resolved-val">\{resolvedValue\}/);
  assert.match(rowSrc, /const dimDesc = cleanBuilderText\(dim\.description\)/);
  assert.match(rowSrc, /const singleCaption = optionDesc \|\| dimDesc \|\| ""/);
  assert.match(rowSrc, /singleCaption \? \(\s*<p style=\{s\.rowCaption\}>\{singleCaption\}<\/p>/);

  const minimax = get("/MiniMax/MiniMax-H3-Image.mdx");
  const minimaxRes = resolve(minimax);
  const vaeDim = minimax.overlayDims.find((d) => d.id === "vae");
  const quantDim = minimax.overlayDims.find((d) => d.id === "quantization");
  assert.equal(minimaxRes.builder.resolvedSettings.vae, "Local tiles");
  assert.notEqual(minimaxRes.builder.resolvedSettings.vae, vaeDim.options.find((o) => o.id === vaeDim.default).label);
  assert.match(quantDim.description, /Restart to change this setting/);

  const flux3 = get("/FLUX/FLUX.3.mdx");
  const flux3Res = resolve(flux3);
  const attnDim = flux3.overlayDims.find((d) => d.id === "attention");
  assert.equal(flux3Res.builder.resolvedSettings.attention, "Torch SDPA");
  assert.notEqual(flux3Res.builder.resolvedSettings.attention, attnDim.options.find((o) => o.id === attnDim.default).label);

  const cleanMatch = builderSrc.match(/const cleanBuilderText = (\([^)]*\) => [^\n]+);/);
  assert.ok(cleanMatch, "missing cleanBuilderText helper");
  const cleanBuilderText = new Function(`return ${cleanMatch[1]}`)();
  assert.equal(cleanBuilderText("Quality · 50-step, CFG 3.5"), "Quality, 50-step, CFG 3.5");
  assert.equal(cleanBuilderText("1024x1024 · square"), "1024x1024, square");
  assert.equal(cleanBuilderText(null), null);
  assert.doesNotMatch(builderSrc, /" \u00b7 "/);

  const cmdStart = builderSrc.indexOf('className="sg-cmd-head"');
  const preStart = builderSrc.indexOf('className="sg-cmd-pre"', cmdStart);
  assert.ok(cmdStart >= 0 && preStart > cmdStart);
  const headSrc = builderSrc.slice(cmdStart, preStart);
  assert.match(headSrc, /className="sg-cmd-head-actions"/);
  assert.match(headSrc, /onClick=\{handleCopy\}/);
  assert.match(headSrc, /openModal\("curl"/);
  assert.match(builderSrc, /recommendedRecipe && !recommendedInUse/);
});

test("diffusion builder and bare bash blocks enforce neutral palette, frameless steppers, flush corners, and overflow fade", () => {
  const css = readFileSync(join(docs, "custom.css"), "utf8");
  const start = css.indexOf("/* Unified AR-style Diffusion command builder controls");
  const end = css.indexOf("html.dark .sgc-dir-bar", start);
  assert.ok(start >= 0 && end > start);
  const builderCss = css.slice(start, end);

  assert.doesNotMatch(builderCss, /oklch\([^)]*258\)/);
  assert.doesNotMatch(builderCss, /sgd-builder-setting-layout|sgd-builder-request-direct/);
  assert.match(builderCss, /--sgdb-brand:\s*#D45D44;/);
  assert.match(builderCss, /\.sg-dep-stepper-field\s*\{[^}]*display:\s*inline-flex;/);
  assert.match(builderCss, /\.sg-dep-stepper\s*\{[^}]*height:\s*26px;[^}]*border-radius:\s*var\(--sg-radius-control\);/);
  assert.match(builderCss, /\.sgd-builder-select-menu\s*\{[^}]*top:\s*calc\(100% \+ 4px\);/);
  assert.doesNotMatch(builderCss, /overflow-wrap:\s*anywhere/);

  const bashStart = css.indexOf('.code-block[data-has-floating-buttons][language="shellscript"]');
  assert.ok(bashStart >= 0);
  const bashCss = css.slice(bashStart);
  assert.match(bashCss, /\.code-block\[data-has-floating-buttons\]\[language="shellscript"\]\s*\{[^}]*padding-top:\s*36px;[^}]*overflow:\s*hidden;/);
  assert.match(bashCss, /\.code-block\[data-has-floating-buttons\]\[language="shellscript"\]::before\s*\{[^}]*content:\s*"Command";[^}]*height:\s*36px;[^}]*box-sizing:\s*border-box;[^}]*font-size:\s*var\(--sg-text-sm\);[^}]*font-weight:\s*500;/);
  assert.match(bashCss, /\.code-block\[data-has-floating-buttons\]\[language="shellscript"\] > \[data-component-part="code-block-root"\]\s*\{[^}]*--code-padding-right:\s*16px;[^}]*border-top-left-radius:\s*0;[^}]*border-top-right-radius:\s*0;/);
  assert.match(bashCss, /\.code-block\[data-has-floating-buttons\]\[language="shellscript"\] > \[data-floating-buttons="true"\]\s*\{[^}]*top:\s*5px;[^}]*right:\s*12px;[^}]*z-index:\s*2;/);
  assert.doesNotMatch(bashCss, /display:\s*none|visibility:\s*hidden/);
  assert.match(bashCss, /\.code-block\[data-has-floating-buttons\]\[language="shellscript"\] > \.code-block-fade-overlay\s*\{[^}]*top:\s*36px;[^}]*bottom:\s*0;[^}]*height:\s*auto;[^}]*width:\s*48px;[^}]*border-top-right-radius:\s*0;[^}]*opacity:\s*0;/);
  assert.match(bashCss, /\.code-block\[data-has-floating-buttons\]\[language="shellscript"\]:has\(> \[data-component-part="code-block-root"\]\[data-overflow-x-end\]\) > \.code-block-fade-overlay\s*\{[^}]*opacity:\s*1;/);
});

test("MAGI-2 builder exposes official, GPTQ INT4 and NVFP4 derivative checkpoints with strict hardware guards", () => {
  const magi = get("SandAI/MAGI-2.mdx");
  assert.ok(magi.supportedHardware.includes("rtxpro6000"));
  assert.ok(magi.supportedHardware.includes("rtx5090"));

  // H200 GPTQ INT4 uses runtime auto-placement (omits redundant --component-residency).
  const h200Gptq2 = resolve(magi, {
    hw: "h200",
    gpus_per_node: 2,
    checkpoint: "gptq_int4",
    profile: "gptq_int4",
  });
  assert.equal(h200Gptq2.builder.errors.length, 0);
  assert.ok(h200Gptq2.flags.includes("--model-path RadixArk/MAGI-2-INT4"));
  assert.ok(h200Gptq2.env.includes("SGLANG_MAGI2_BASE_TIER=gptq_int4"));
  assert.ok(!h200Gptq2.flags.some((f) => f.startsWith("--component-residency")));
  for (const redundant of ["--use-fsdp-inference", "--attention-backend", "--host", "--port"]) {
    assert.ok(!h200Gptq2.flags.some((f) => f.startsWith(redundant)), `unexpected ${redundant}`);
  }

  // RTX PRO 6000 keeps dense layers resident; single-GPU omits --num-gpus 1 and --ulysses-degree 1.
  const pro6000Gptq = resolve(magi, {
    hw: "rtxpro6000",
    gpus_per_node: 1,
    checkpoint: "gptq_int4",
    profile: "gptq_int4",
  });
  assert.equal(pro6000Gptq.builder.errors.length, 0);
  assert.ok(pro6000Gptq.flags.includes("--model-path RadixArk/MAGI-2-INT4"));
  assert.ok(pro6000Gptq.flags.some((f) => f.includes("dit=resident")));
  assert.ok(!pro6000Gptq.flags.some((f) => f.startsWith("--num-gpus") || f.startsWith("--ulysses-degree")));

  const rtx5090Nvfp4 = resolve(magi, {
    hw: "rtx5090",
    gpus_per_node: 1,
    checkpoint: "nvfp4_prequant",
    profile: "nvfp4_w4a4",
  });
  assert.equal(rtx5090Nvfp4.builder.errors.length, 0);
  assert.equal(rtx5090Nvfp4.builder.verification.serve, "offline");
  assert.ok(rtx5090Nvfp4.flags.includes("--model-path mesmertech/MAGI-2-NVFP4"));
  assert.ok(rtx5090Nvfp4.env.includes("SGLANG_MAGI2_BASE_TIER=nvfp4_w4a4"));
  assert.ok(rtx5090Nvfp4.flags.includes("--dit-layerwise-resident-layers 0"));

  // Dual RTX PRO 6000 NVFP4 mixed resolves BF16 dense projections directly from HF.
  const dualProNvfp4 = resolve(magi, {
    hw: "rtxpro6000",
    gpus_per_node: 2,
    checkpoint: "nvfp4_prequant",
    profile: "rtx_sol",
  });
  assert.equal(dualProNvfp4.builder.errors.length, 0);
  assert.ok(dualProNvfp4.flags.includes("--model-path mesmertech/MAGI-2-NVFP4"));
  assert.ok(dualProNvfp4.flags.includes("--component-paths.dense RadixArk/MAGI-2-INT4/v1/MAGI-2-int4/base"));
  assert.ok(dualProNvfp4.flags.includes("--attention-backend sol_attn"));

  // B300 EP4 supports load-time NVFP4 from official checkpoint without SM103 FP8 overlap flag.
  const b300Nvfp4 = resolve(magi, {
    hw: "b300",
    gpus_per_node: 4,
    checkpoint: "official",
    profile: "nvfp4_cost",
  });
  assert.equal(b300Nvfp4.builder.errors.length, 0);
  assert.equal(b300Nvfp4.builder.verification.serve, "offline");
  assert.ok(b300Nvfp4.flags.includes("--model-path sand-ai/MAGI-2"));
  assert.ok(b300Nvfp4.env.includes("SGLANG_MAGI2_BASE_TIER=nvfp4_cost"));
  assert.ok(!b300Nvfp4.env.includes("SGLANG_MAGI2_SM103_EP_OVERLAP=1"));
  assert.ok(!b300Nvfp4.flags.some((f) => f.startsWith("--attention-backend")));

  // Non-Ring ROCm omits default --attention-backend aiter; Ascend keeps non-default ascend_sparse_attn.
  const mi355xDense = resolve(magi, { hw: "mi355x", gpus_per_node: 8, checkpoint: "official", profile: "dense" });
  assert.equal(mi355xDense.builder.errors.length, 0);
  assert.ok(mi355xDense.flags.includes("--model-path sand-ai/MAGI-2"));
  assert.ok(!mi355xDense.flags.some((f) => f.startsWith("--attention-backend")));
  const ascendMxfp8 = resolve(magi, { hw: "ascend950", gpus_per_node: 8, checkpoint: "official", profile: "mxfp8" });
  assert.equal(ascendMxfp8.builder.errors.length, 0);
  assert.ok(ascendMxfp8.flags.includes("--attention-backend ascend_sparse_attn"));

  // Illegal combos must error cleanly.
  const badB300Gptq = resolve(magi, {
    hw: "b300",
    gpus_per_node: 4,
    checkpoint: "gptq_int4",
    profile: "gptq_int4",
  });
  assert.ok(badB300Gptq.builder.errors.length > 0);
  const bad5090MultiNvfp4 = resolve(magi, {
    hw: "rtx5090",
    gpus_per_node: 2,
    checkpoint: "nvfp4_prequant",
    profile: "nvfp4_w4a4",
  });
  assert.ok(bad5090MultiNvfp4.builder.errors.length > 0);
  const bad5090Official = resolve(magi, {
    hw: "rtx5090",
    gpus_per_node: 1,
    checkpoint: "official",
    profile: "dense",
  });
  assert.ok(bad5090Official.builder.errors.length > 0);
  const badPro6000Official = resolve(magi, {
    hw: "rtxpro6000",
    gpus_per_node: 1,
    checkpoint: "official",
    profile: "dense",
  });
  assert.ok(badPro6000Official.builder.errors.length > 0);
});

test("MAGI-2 Ring x Ulysses enforces intra-node EP 4/8 residency and runtime constraints", () => {
  const magi = get("SandAI/MAGI-2.mdx");

  // Single-node Ring must reject EP < 4 so residency tables (30/18 BF16 layers) never land on EP1/EP2 ranks.
  for (const bad of [
    { hw: "b300", nodes: 1, gpus_per_node: 4, topology_mode: "manual", tp_size: 1, ulysses_degree: 1, ring_degree: 4 },
    { hw: "b300", nodes: 1, gpus_per_node: 4, topology_mode: "manual", tp_size: 1, ulysses_degree: 2, ring_degree: 2 },
    { hw: "mi355x", nodes: 1, gpus_per_node: 8, topology_mode: "manual", tp_size: 1, ulysses_degree: 2, ring_degree: 4 },
    { hw: "b300", nodes: 2, gpus_per_node: 4, topology_mode: "manual", tp_size: 1, ulysses_degree: 8, ring_degree: 1 },
    { hw: "b300", nodes: 2, gpus_per_node: 4, topology_mode: "manual", tp_size: 2, ulysses_degree: 2, ring_degree: 2 },
    { hw: "b300", nodes: 4, gpus_per_node: 4, topology_mode: "manual", tp_size: 1, ulysses_degree: 8, ring_degree: 2 },
    { hw: "b300", nodes: 2, gpus_per_node: 4, profile: "fp8_sol" },
    { hw: "mi355x", nodes: 2, gpus_per_node: 8, profile: "dense", quality: "exact" },
    { hw: "ascend950", nodes: 2, gpus_per_node: 8, profile: "mxfp8" },
  ]) {
    const res = resolve(magi, { checkpoint: "official", profile: "dense", ...bad });
    assert.ok(res.builder.errors.length > 0, `expected error for ${JSON.stringify(bad)}`);
  }

  // Single-node 8-GPU manual U4xR2 keeps EP=4 and maps to EP4 residency (30/40 BF16, 40/40 FP8).
  const mi355xU4R2 = resolve(magi, {
    hw: "mi355x",
    nodes: 1,
    gpus_per_node: 8,
    checkpoint: "official",
    profile: "dense",
    clip: "full",
    cache: "off",
    topology_mode: "manual",
    tp_size: 1,
    ulysses_degree: 4,
    ring_degree: 2,
  });
  assert.deepEqual(mi355xU4R2.builder.errors, []);
  assert.equal(mi355xU4R2.nnodes, 1);
  assert.ok(mi355xU4R2.flags.includes("--ring-degree 2"));
  assert.ok(mi355xU4R2.flags.includes("--attention-backend aiter"));
  assert.ok(mi355xU4R2.flags.includes("--dit-layerwise-resident-layers 30"));
  assert.equal(mi355xU4R2.builder.verification.serve, "offline");
  assert.equal(mi355xU4R2.builder.verification.request, "offline");

  // Multi-node 2x8 MI355X (U8xR2) emits multi-node flags, --encoder-parallel fold, and exact HTTP-verified coverage across BF16 / FP8 / A8W4.
  const mi355x16 = resolve(magi, {
    hw: "mi355x",
    nodes: 2,
    gpus_per_node: 8,
    checkpoint: "official",
    profile: "dense",
    clip: "full",
    cache: "off",
  });
  assert.deepEqual(mi355x16.builder.errors, []);
  assert.equal(mi355x16.nnodes, 2);
  assert.ok(mi355x16.flags.includes("--num-gpus 16"));
  assert.ok(mi355x16.flags.includes("--ulysses-degree 8"));
  assert.ok(mi355x16.flags.includes("--ring-degree 2"));
  assert.ok(mi355x16.flags.includes("--encoder-parallel fold"));
  assert.ok(mi355x16.flags.includes("--attention-backend aiter"));
  assert.ok(mi355x16.env.includes("SGLANG_ROCM_MHA_V4=1"));
  assert.equal(mi355x16.builder.verification.serve, "verified");
  assert.equal(mi355x16.builder.verification.request, "verified");

  for (const [profile, verifiedPairs, unverifiedPairs] of [
    [
      "dense",
      [["smoke", "off"], ["low", "off"], ["full", "off"], ["long", "off"]],
      [["full", "s5"], ["low", "s5"]],
    ],
    [
      "fp8_dense",
      [["smoke", "off"], ["low", "off"], ["low", "s5"], ["full", "off"], ["full", "s5"]],
      [["smoke", "s5"], ["long", "off"], ["long", "s5"]],
    ],
    [
      "a8w4",
      [["smoke", "off"], ["low", "s5"], ["full", "off"], ["full", "s5"], ["long", "off"]],
      [["low", "off"], ["smoke", "s5"], ["long", "s5"]],
    ],
  ]) {
    for (const [clip, cache] of verifiedPairs) {
      const res = resolve(magi, { hw: "mi355x", nodes: 2, gpus_per_node: 8, checkpoint: "official", profile, clip, cache });
      assert.deepEqual(res.builder.errors, [], `${profile} ${clip} ${cache}`);
      assert.equal(res.builder.verification.serve, "verified", `${profile} ${clip} ${cache} serve`);
      assert.equal(res.builder.verification.request, "verified", `${profile} ${clip} ${cache} request`);
      assert.ok(!res.builder.warnings.some((w) => w.includes("development weights")), `${profile} no dev-weight warning`);
    }
    for (const [clip, cache] of unverifiedPairs) {
      const res = resolve(magi, { hw: "mi355x", nodes: 2, gpus_per_node: 8, checkpoint: "official", profile, clip, cache });
      assert.deepEqual(res.builder.errors, [], `${profile} ${clip} ${cache}`);
      assert.equal(res.builder.verification.serve, "verified", `${profile} ${clip} ${cache} serve`);
      assert.equal(res.builder.verification.request, "unverified", `${profile} ${clip} ${cache} unverified request`);
    }
    // Reference-input mode remains unverified on 2x8 MI355X.
    const refsRes = resolve(magi, { hw: "mi355x", nodes: 2, gpus_per_node: 8, checkpoint: "official", profile, mode: "refs", clip: "full", cache: "off" });
    assert.equal(refsRes.builder.verification.request, "unverified", `${profile} refs unverified`);
  }

  // Ring > 1 + Cache-DiT s5 request payload must NOT emit audio_never_skip: true (runtime rejects it).
  const ringS5Payload = body(magi, {
    hw: "mi355x",
    nodes: 2,
    gpus_per_node: 8,
    checkpoint: "official",
    profile: "fp8_dense",
    clip: "full",
    cache: "s5",
  });
  assert.deepEqual(ringS5Payload.cache_dit_params, { scm_preset: "magi2_s5" });
  assert.equal("audio_never_skip" in ringS5Payload.cache_dit_params, false);

  // Multi-node 2x4 B300 / B200 BF16 dense emit 30 / 18 strided offload layers and remain unverified.
  for (const [hw, layers] of [["b300", "30"], ["b200", "18"]]) {
    const res = resolve(magi, { hw, nodes: 2, gpus_per_node: 4, checkpoint: "official", profile: "dense", cache: "s5" });
    assert.deepEqual(res.builder.errors, []);
    assert.equal(res.nnodes, 2);
    assert.ok(res.flags.includes(`--dit-layerwise-resident-layers ${layers}`));
    assert.equal(res.builder.verification.serve, "unverified");
    assert.ok(res.builder.warnings.some((w) => w.includes("modality-split TaylorSeer")));
  }
});

test("diffusion benchmark & quality card stays config-driven and validates MAGI-2 entries and playback invariants", async () => {
  const shared = readFileSync(join(docs, "src/snippets/_deployment.jsx"), "utf8");
  const start = shared.indexOf("const renderDiffusionBenchmarkCard =");
  const end = shared.indexOf("const buildBenchCommands =", start);
  assert.ok(start >= 0 && end > start);
  const diffBenchSrc = shared.slice(start, end);
  // Shared renderer must remain model-agnostic (zero hardcoded model profile/cache IDs).
  assert.doesNotMatch(diffBenchSrc, /sel\.profile\s*===|sel\.cache\s*===|"a8w4"|"fp8_dense"|"fp8_sol"/);
  assert.match(diffBenchSrc, /benchmarks\.referenceMatch/);
  assert.match(diffBenchSrc, /sgd-spinner/);
  assert.match(diffBenchSrc, /NotAllowedError/);
  assert.match(diffBenchSrc, /onPeerWaiting/);
  assert.match(diffBenchSrc, /onPeerCanPlay/);
  assert.match(diffBenchSrc, /diffStartingPlayRef/);
  assert.match(diffBenchSrc, /diffTargetTimeRef/);
  assert.match(diffBenchSrc, /onSyncFrameReady/);
  assert.match(diffBenchSrc, /syncDiffVideoEl/);
  assert.match(diffBenchSrc, /onSeeked=\{onSyncFrameReady\}/);
  assert.match(diffBenchSrc, /onLoadedData=\{onSyncFrameReady\}/);
  assert.match(diffBenchSrc, /topology_mode\s*=\s*"auto"/);
  assert.doesNotMatch(diffBenchSrc, /activeComparison\.kind\s*[!=]==\s*"exact"/);
  assert.match(diffBenchSrc, /refEl\.load\(\)/);
  assert.match(diffBenchSrc, /diffSeekSeqRef/);

  const magiCfg = get("SandAI/MAGI-2.mdx");
  const benchSrc = readFileSync(join(docs, "src/snippets/configs/SandAI/magi-2-base-benchmarks.jsx"), "utf8");
  const { benchmarks } = await import("data:text/javascript," + encodeURIComponent(benchSrc));
  assert.equal(benchmarks.kind, "diffusion");
  assert.ok(Array.isArray(benchmarks.entries) && benchmarks.entries.length > 0);
  assert.ok(Array.isArray(benchmarks.qualitySamples) && benchmarks.qualitySamples.length >= 2);
  for (const dimId of benchmarks.workloadDims) {
    assert.ok(magiCfg.overlayDims.some((d) => d.id === dimId), `unknown workloadDim ${dimId}`);
  }

  const matchesPartial = (state, spec) =>
    Object.entries(spec).every(([k, expected]) =>
      Array.isArray(expected)
        ? expected.some((v) => String(v) === String(state[k]))
        : String(state[k]) === String(expected),
    );
  const findEntry = (sel) => benchmarks.entries.find((e) => matchesPartial(sel, e.match)) || null;

  for (const entry of benchmarks.entries) {
    const scalarMatch = Object.fromEntries(
      Object.entries(entry.match).map(([k, v]) => [k, Array.isArray(v) ? v[0] : v]),
    );
    const res = resolve(magiCfg, scalarMatch);
    assert.equal(res.builder.errors.length, 0, `invalid benchmark entry ${entry.label}: ${res.builder.errors}`);
    assert.ok(entry.match.quality, `${entry.label} must declare quality gate`);
    assert.ok(entry.match.checkpoint, `${entry.label} must declare checkpoint`);
  }

  // Exact quality, TP > 1, multi-node / Ring > 1, and derivative checkpoints must NOT falsely match single-node lossless TP=1 official rows.
  const b300Base = {
    hw: "b300",
    nodes: 1,
    gpus_per_node: 4,
    checkpoint: "official",
    tp_size: 1,
    ring_degree: 1,
    profile: "dense",
    mode: "text",
    clip: "full",
    cache: "off",
    quality: "lossless",
  };
  assert.ok(findEntry(b300Base));
  assert.equal(findEntry({ ...b300Base, quality: "exact" }), null);
  assert.equal(findEntry({ ...b300Base, tp_size: 2 }), null);
  assert.equal(findEntry({ ...b300Base, nodes: 2, ring_degree: 2 }), null);
  assert.equal(findEntry({ ...b300Base, ring_degree: 2 }), null);
  assert.equal(findEntry({ ...b300Base, checkpoint: "gptq_int4" }), null);

  for (const qs of benchmarks.qualitySamples) {
    for (const key of ["refVideo", "candVideo", "refPoster", "candPoster"]) {
      assert.match(qs.comparison[key], /^https:\/\//, `qualitySample ${qs.id} ${key} must use external HTTPS media`);
    }
  }
});

test("MiniMax-H3 Local AI multi-GPU placement, TP sharding, offload flags, and cuda.py attention labels", () => {
  const h3 = get("/MiniMax/MiniMax-H3.mdx");
  const placementDim = h3.overlayDims.find((d) => d.id === "placement");
  const residentOpt = placementDim.options.find((o) => o.id === "resident");
  const autoOpt = placementDim.options.find((o) => o.id === "auto");
  const offloadOpt = placementDim.options.find((o) => o.id === "offload");

  // Resident must unlock on multi-GPU Local AI configs whose aggregate VRAM fits,
  // and stay disabled on single-card or insufficient-VRAM multi-GPU configs.
  for (const [hw, gpus, expectedDisabled] of [
    ["rtxpro6000", 1, true], ["rtxpro6000", 2, false], ["rtxpro6000", 4, false], ["rtxpro6000", 8, false],
    ["rtx6000ada", 2, true], ["rtx6000ada", 4, false], ["rtx6000ada", 8, false],
    ["rtx5090", 1, true], ["rtx5090", 2, true], ["rtx5090", 4, true], ["rtx5090", 8, false],
    ["rtx4090", 1, true], ["rtx4090", 2, true], ["rtx4090", 4, true], ["rtx4090", 8, false],
    ["dgx-spark", 1, true], ["rtx4080", 8, true], ["rtx4070", 8, true],
  ]) {
    const s = selection(h3, { hw, gpus_per_node: gpus, placement: "auto" });
    assert.equal(residentOpt.disabled(s), expectedDisabled, `${hw} ${gpus}g resident disabled`);
  }

  // Invalid direct selection of Resident on insufficient VRAM fails closed.
  assert.ok(resolve(h3, { hw: "rtx5090", gpus_per_node: 1, placement: "resident" }).builder.errors.length > 0);
  assert.ok(resolve(h3, { hw: "rtx4090", gpus_per_node: 4, placement: "resident" }).builder.errors.length > 0);

  // Multi-GPU Local AI autoTopology shards weights with TP and marks unverified combos unverified.
  for (const [hw, gpus, expectedTp, expectedUlysses, expectedPlacement] of [
    ["rtxpro6000", 2, 2, 1, "Resident"],
    ["rtxpro6000", 4, 2, 2, "Resident"],
    ["rtxpro6000", 8, 2, 4, "Resident"],
    ["rtx6000ada", 4, 4, 1, "Resident"],
    ["rtx6000ada", 8, 4, 2, "Resident"],
    ["rtx5090", 4, 4, 1, "Layerwise offload"],
    ["rtx5090", 8, 8, 1, "Resident"],
    ["rtx4090", 2, 2, 1, "Layerwise offload"],
    ["rtx4090", 4, 4, 1, "Layerwise offload"],
    ["rtx4090", 8, 8, 1, "Layerwise offload"],
  ]) {
    const s = selection(h3, { hw, gpus_per_node: gpus, placement: "auto" });
    const res = resolve(h3, { hw, gpus_per_node: gpus, placement: "auto" });
    assert.deepEqual(res.builder.errors, [], `${hw} ${gpus}g`);
    assert.equal(res.builder.topology.tp_size, expectedTp, `${hw} ${gpus}g tp`);
    assert.equal(res.builder.topology.ulysses_degree, expectedUlysses, `${hw} ${gpus}g ulysses`);
    assert.equal(res.builder.resolvedSettings.placement, expectedPlacement, `${hw} ${gpus}g placement`);
    assert.equal(res.verified, false, `${hw} ${gpus}g must remain unverified`);
    assert.equal(res.builder.verification.serve, "unverified", `${hw} ${gpus}g serve unverified`);
    const flags = [...res.flags, ...autoOpt.flags(s)];
    if (expectedPlacement === "Resident") {
      assert.ok(flags.includes("--performance-mode speed"), `${hw} ${gpus}g speed`);
    } else {
      // Never put vae into layerwise offload without pinning video_vae=36,
      // and never emit --dit-layerwise-resident-layers 20 on 24 GB / 4x5090 cards.
      assert.ok(flags.includes("--layerwise-resident-layers video_vae=36"), `${hw} ${gpus}g video_vae=36`);
      assert.ok(!flags.includes("--dit-layerwise-resident-layers 20"), `${hw} ${gpus}g no r20`);
    }
  }

  // FSDP on multi-GPU Local AI keeps TP=1 and scales Ulysses.
  const fsdpPro = resolve(h3, { hw: "rtxpro6000", gpus_per_node: 4, placement: "fsdp" });
  assert.deepEqual(fsdpPro.builder.errors, []);
  assert.deepEqual(fsdpPro.builder.topology, { tp_size: 1, ulysses_degree: 4, ring_degree: 1 });

  // Verified 1x/2x RTX 5090 and 1x RTX 4090 recipes remain verified; 8x RTX 4090 Resident is selectable.
  assert.equal(resolve(h3, { hw: "rtx5090", gpus_per_node: 1, placement: "offload" }).verified, true);
  assert.equal(resolve(h3, { hw: "rtx5090", gpus_per_node: 2, placement: "offload" }).verified, true);
  assert.equal(resolve(h3, { hw: "rtx4090", gpus_per_node: 1, placement: "offload" }).verified, true);
  const res4090x8 = resolve(h3, { hw: "rtx4090", gpus_per_node: 8, placement: "resident" });
  assert.deepEqual(res4090x8.builder.errors, []);
  assert.equal(res4090x8.verified, false);
  assert.equal(res4090x8.builder.topology.tp_size, 8);
  assert.ok(offloadOpt.flags(selection(h3, { hw: "rtx4090", gpus_per_node: 4, placement: "offload" })).includes("--layerwise-offload-components text_encoder,vae"));

  // Automatic attention labels must match cuda.py / xpu.py.
  for (const [hw, expectedAttn] of [
    ["rtx4090", "FlashAttention (auto)"],
    ["rtx6000ada", "FlashAttention (auto)"],
    ["rtx4080", "FlashAttention (auto)"],
    ["rtx4070", "FlashAttention (auto)"],
    ["rtx3090", "FlashAttention (auto)"],
    ["rtx5090", "Torch SDPA (auto)"],
    ["rtx5080", "Torch SDPA (auto)"],
    ["rtx5070ti", "Torch SDPA (auto)"],
    ["rtx5070", "Torch SDPA (auto)"],
    ["dgx-spark", "Torch SDPA (auto)"],
    ["rtxpro6000", "Dynamic cuDNN / SDPA (auto)"],
    ["b70", "XPU Attention (auto)"],
  ]) {
    const res = resolve(h3, { hw, gpus_per_node: hw === "b70" ? 4 : 1, placement: "offload" });
    assert.equal(res.builder.resolvedSettings.attention, expectedAttn, `${hw} auto attention`);
  }
});

test("Wan2.2 Local AI GPU recipes cover 1/2/4/8 GPUs across variants and stay unverified", () => {
  const wan22 = get("/Wan/Wan2.2.mdx");
  for (const hw of ["rtxpro6000", "dgx-spark", "rtx5090", "rtx4090"]) {
    assert.ok(wan22.supportedHardware.includes(hw), `missing ${hw}`);
  }
  assert.equal(wan22.commandBuilder.resource.limits.gpus_per_node.disabledWhen(selection(wan22, { hw: "dgx-spark" })), true);
  assert.ok(resolve(wan22, { hw: "dgx-spark", gpus_per_node: 2 }).builder.errors.length > 0);

  for (const [hw, gpus, variant, expectedTp, expectedUlysses, expectedPlacement, mustInclude] of [
    ["rtxpro6000", 1, "t2v-14b", 1, 1, "Resident", ["--performance-mode speed"]],
    ["rtxpro6000", 4, "t2v-14b", 1, 2, "Resident", ["--cfg-parallel-size 2", "--ulysses-degree 2", "--performance-mode speed"]],
    ["rtxpro6000", 8, "i2v-14b", 1, 4, "Resident", ["--cfg-parallel-size 2", "--ulysses-degree 4", "--performance-mode speed"]],
    ["dgx-spark", 1, "t2v-14b", 1, 1, "Resident", ["--performance-mode speed"]],
    ["rtx5090", 1, "t2v-14b", 1, 1, "Layerwise offload", ["--performance-mode memory", "--layerwise-offload-components dit,text_encoder"]],
    ["rtx5090", 2, "t2v-14b", 2, 1, "Layerwise offload", ["--tp-size 2", "--performance-mode memory", "--layerwise-offload-components text_encoder"]],
    ["rtx5090", 4, "t2v-14b", 4, 1, "Resident", ["--tp-size 4", "--performance-mode speed"]],
    ["rtx5090", 8, "t2v-14b", 4, 1, "Resident", ["--cfg-parallel-size 2", "--tp-size 4", "--performance-mode speed"]],
    ["rtx4090", 1, "t2v-14b", 1, 1, "Layerwise offload", ["--performance-mode memory", "--layerwise-offload-components dit,text_encoder"]],
    ["rtx4090", 4, "t2v-14b", 4, 1, "Layerwise offload", ["--tp-size 4", "--performance-mode memory", "--layerwise-offload-components text_encoder"]],
    ["rtx4090", 8, "t2v-14b", 8, 1, "Resident", ["--tp-size 8", "--performance-mode speed"]],
    ["rtx5090", 1, "ti2v-5b", 1, 1, "Layerwise offload", ["--layerwise-offload-components text_encoder"]],
    ["rtx4090", 2, "ti2v-5b", 2, 1, "Resident", ["--tp-size 2", "--performance-mode speed"]],
    ["rtx4090", 4, "ti2v-5b", 2, 1, "Resident", ["--cfg-parallel-size 2", "--tp-size 2", "--performance-mode speed"]],
  ]) {
    const res = resolve(wan22, { hw, gpus_per_node: gpus, variant, placement: "auto" });
    assert.deepEqual(res.builder.errors, [], `${hw} ${gpus}g ${variant}`);
    assert.equal(res.builder.topology.tp_size, expectedTp);
    assert.equal(res.builder.topology.ulysses_degree, expectedUlysses);
    assert.equal(res.builder.resolvedSettings.placement, expectedPlacement);
    assert.equal(res.verified, false, `${hw} ${gpus}g ${variant} must stay unverified`);
    assert.deepEqual(res.builder.verification, { serve: "unverified", request: "unverified" });
    for (const flag of mustInclude) assert.ok(res.flags.includes(flag), `${hw} ${gpus}g ${variant} missing ${flag}`);
    assert.ok(!res.flags.some((f) => /--layerwise-offload-components\s+.*vae/.test(f)), `${hw} ${gpus}g must keep Wan VAE resident`);
  }

  // Reject impossible Resident placements on 1/2x 24/32 GB A14B; allow 4x RTX 4090 Resident (unverified).
  for (const [hw, gpus] of [["rtx5090", 1], ["rtx5090", 2], ["rtx4090", 1], ["rtx4090", 2]]) {
    assert.ok(resolve(wan22, { hw, gpus_per_node: gpus, variant: "t2v-14b", placement: "resident" }).builder.errors.length > 0);
  }
  const r4090x4Res = resolve(wan22, { hw: "rtx4090", gpus_per_node: 4, variant: "t2v-14b", placement: "resident" });
  assert.deepEqual(r4090x4Res.builder.errors, []);
  assert.equal(r4090x4Res.verified, false);
  assert.ok(r4090x4Res.flags.includes("--tp-size 4") && r4090x4Res.flags.includes("--performance-mode speed"));
});

test("Qwen-Image 2.1 multi-GPU consumer autoTopology shards weights with TP2", () => {
  const qwen21 = get("/Qwen-Image/Qwen-Image-2.1.mdx");
  for (const hw of ["rtx5090", "rtx4090"]) {
    const two = resolve(qwen21, { hw, gpus_per_node: 2, placement: "resident" });
    assert.deepEqual(two.builder.errors, []);
    assert.deepEqual(two.builder.topology, { tp_size: 2, ulysses_degree: 1, ring_degree: 1 });
    assert.equal(two.verified, false);
    const four = resolve(qwen21, { hw, gpus_per_node: 4, placement: "resident" });
    assert.deepEqual(four.builder.errors, []);
    assert.deepEqual(four.builder.topology, { tp_size: 2, ulysses_degree: 2, ring_degree: 1 });
    assert.equal(four.verified, false);
    // Single-GPU verified offload remains intact.
    assert.equal(resolve(qwen21, { hw, gpus_per_node: 1, placement: "offload" }).verified, true);
  }
});

const createCommandEngine = (() => {
  const shared = readFileSync(join(docs, "src/snippets/_deployment.jsx"), "utf8");
  const start = shared.indexOf("// ==== COMMAND ENGINE ====");
  const end = shared.indexOf("// ==== end COMMAND ENGINE ====");
  assert.ok(start >= 0 && end > start);
  return new Function(
    "config",
    `${shared.slice(start, end)}\nreturn { renderCommand, applyBuilderTopologyEdit, supportsKvGather, builderTopologyKeys, commandHeaderModeDisplay };`,
  );
})();

test("shared deployment builder supports opt-in kv_gather_degree without changing non-opt-in pickers", () => {
  // Opt-in picker (Ideogram 4.6 dev, 4x H200 auto U2xK2): switching Ring -> K/V-gather
  // from auto mode preserves the active ulysses_degree, enforces mutual exclusion, and
  // renders the expected serve command.
  const ideogram = get("Ideogram/Ideogram4.mdx");
  const ideogramEngine = createCommandEngine(ideogram);
  assert.equal(ideogramEngine.supportsKvGather, true);
  assert.deepEqual(ideogramEngine.builderTopologyKeys, [
    "tp_size",
    "ulysses_degree",
    "ring_degree",
    "kv_gather_degree",
  ]);
  const autoSel = selection(ideogram, { hw: "h200", checkpoint: "dev46", gpus_per_node: 4 });
  assert.equal(autoSel.topology_mode, "auto");
  assert.equal(autoSel.ulysses_degree, 1);

  const ringSel = ideogramEngine.applyBuilderTopologyEdit(autoSel, "ring_degree", 2);
  assert.equal(ringSel.topology_mode, "manual");
  assert.equal(ringSel.tp_size, 1);
  assert.equal(ringSel.ulysses_degree, 2);
  assert.equal(ringSel.ring_degree, 2);
  assert.equal(ringSel.kv_gather_degree, 1);
  const ringRes = ideogram.commandBuilder.resolveDeployment(ringSel);
  assert.equal(ringRes.builder.errors.length, 1);
  assert.match(ringRes.builder.errors[0], /Ring SP is not supported/);

  const kvSel = ideogramEngine.applyBuilderTopologyEdit(ringSel, "kv_gather_degree", 2);
  assert.equal(kvSel.topology_mode, "manual");
  assert.equal(kvSel.tp_size, 1);
  assert.equal(kvSel.ulysses_degree, 2);
  assert.equal(kvSel.ring_degree, 1);
  assert.equal(kvSel.kv_gather_degree, 2);
  const kvRes = ideogram.commandBuilder.resolveDeployment(kvSel);
  assert.deepEqual(kvRes.builder.errors, []);
  assert.equal(kvRes.verified, false);
  assert.deepEqual(kvRes.builder.topology, {
    tp_size: 1,
    ulysses_degree: 2,
    ring_degree: 1,
    kv_gather_degree: 2,
  });
  const kvCmd = ideogramEngine.renderCommand(kvRes, kvSel, { PORT: "30010" }, "python");
  assert.match(kvCmd, /--num-gpus 4/);
  assert.match(kvCmd, /--ulysses-degree 2/);
  assert.match(kvCmd, /--kv-gather-degree 2/);
  assert.doesNotMatch(kvCmd, /--ring-degree/);

  // Non-opt-in picker stays free of kv_gather_degree while still preserving active auto topology.
  const h3 = get("MiniMax/MiniMax-H3.mdx");
  const h3Engine = createCommandEngine(h3);
  assert.equal(h3Engine.supportsKvGather, false);
  assert.deepEqual(h3Engine.builderTopologyKeys, ["tp_size", "ulysses_degree", "ring_degree"]);
  const h3AutoSel = selection(h3, { hw: "h200", nodes: 2, gpus_per_node: 8, placement: "resident" });
  const h3ManualSel = h3Engine.applyBuilderTopologyEdit(h3AutoSel, "ring_degree", 2);
  assert.equal("kv_gather_degree" in h3ManualSel, false);
  assert.equal(h3ManualSel.ulysses_degree, 8);
  assert.equal(h3ManualSel.ring_degree, 2);
  const h3Res = h3.commandBuilder.resolveDeployment(h3ManualSel);
  assert.deepEqual(h3Res.builder.errors, []);
  const h3Cmd = h3Engine.renderCommand(
    h3Res,
    h3ManualSel,
    { PORT: "30000", NODE_RANK: "0", NODE0_IP: "10.0.0.1" },
    "python",
  );
  assert.match(h3Cmd, /--ulysses-degree 8/);
  assert.match(h3Cmd, /--ring-degree 2/);
  assert.doesNotMatch(h3Cmd, /--kv-gather-degree/);

  // COMMAND ENGINE anchors multi-node flags right after --kv-gather-degree.
  const engine = createCommandEngine({
    modelName: "TestModel",
    supportedHardware: ["h200"],
    matchDims: [],
    overlayDims: [],
    cells: [],
  });
  const cmd = engine.renderCommand(
    {
      nnodes: 2,
      flags: [
        "--model-path org/test-model",
        "--num-gpus 16",
        "--ulysses-degree 4",
        "--kv-gather-degree 4",
        "--port 30000",
      ],
    },
    { hw: "h200", nodes: 2 },
    { NODE_RANK: "0", NODE0_IP: "10.0.0.1" },
    "python",
  );
  assert.match(
    cmd,
    /--kv-gather-degree 4[\s\\\n]+--nnodes 2[\s\\\n]+--node-rank 0[\s\\\n]+--dist-init-addr 10\.0\.0\.1:20000[\s\\\n]+--port 30000/,
  );
});

test("commandBuilder header mode display omits Python badge and labels multi-mode shell tab as Shell", () => {
  const { commandHeaderModeDisplay } = createCommandEngine({
    modelName: "TestModel",
    commandBuilder: { defaultSelection: { hw: "h200", nodes: 1, gpus_per_node: 1 } },
  });

  // Single-mode shell-only card renders neither tabs nor a "Python" badge.
  assert.deepEqual(commandHeaderModeDisplay(["python"], "python", true, false), {
    kind: "none",
    label: null,
  });
  // Multi-mode shell+docker card renders tabs labeled "Shell" and "Docker".
  assert.deepEqual(commandHeaderModeDisplay(["python", "docker"], "python", true, false), {
    kind: "tabs",
    tabs: [
      { mode: "python", label: "Shell" },
      { mode: "docker", label: "Docker" },
    ],
  });
  // Single-mode Docker card keeps the "Docker" badge.
  assert.deepEqual(commandHeaderModeDisplay(["docker"], "docker", true, false), {
    kind: "label",
    label: "Docker",
  });
  // Legacy non-builder cards preserve existing Python / Shell / Docker labels.
  assert.deepEqual(commandHeaderModeDisplay(["python"], "python", false, false), {
    kind: "label",
    label: "Python",
  });
  assert.deepEqual(commandHeaderModeDisplay(["python"], "python", false, true), {
    kind: "label",
    label: "Shell",
  });

  // Verify the commandBuilder card header delegates directly to commandHeaderModeDisplay.
  const shared = readFileSync(join(docs, "src/snippets/_deployment.jsx"), "utf8");
  const builderStart = shared.indexOf("\n  if (commandBuilder) {\n");
  const builderSrc = shared.slice(builderStart, shared.indexOf("\n  const selectedHwDesc =", builderStart));
  assert.match(builderSrc, /commandHeaderModeDisplay\(runModes, activeRunMode, true, false\)/);
});

test("commandBuilder renderCommand omits default host/port on shell, restores on Env override, and binds 0.0.0.0 in bridge Docker", () => {
  const mockConfig = {
    modelName: "TestModel",
    modelNames: { default: "org/test-model" },
    commandBuilder: { defaultSelection: { hw: "h200", nodes: 1, gpus_per_node: 1 } },
    placeholders: {
      HOST_IP: { target: "command", label: "Bind host", default: "127.0.0.1" },
      PORT: { target: "command", label: "Bind port", default: "30000" },
    },
    dockerImages: { h200: "lmsysorg/sglang:latest" },
  };
  const engine = createCommandEngine(mockConfig);
  const cell = {
    match: { hw: "h200" },
    nnodes: 1,
    flags: ["--model-path {{MODEL_NAME}}", "--host {{HOST_IP}}", "--port {{PORT}}"],
  };
  const sel = { hw: "h200", nodes: 1, gpus_per_node: 1 };

  // Default host (127.0.0.1) and port (30000) are omitted from rendered shell command.
  const defaultCmd = engine.renderCommand(cell, sel, { HOST_IP: "127.0.0.1", PORT: "30000" }, "python");
  assert.doesNotMatch(defaultCmd, /--host\b/);
  assert.doesNotMatch(defaultCmd, /--port\b/);
  assert.match(defaultCmd, /--model-path org\/test-model/);

  // Non-default overrides in Env immediately re-emit --host and --port.
  const customCmd = engine.renderCommand(cell, sel, { HOST_IP: "0.0.0.0", PORT: "30010" }, "python");
  assert.match(customCmd, /--host 0\.0\.0\.0/);
  assert.match(customCmd, /--port 30010/);

  // Equals-syntax defaults are also omitted on shell.
  const eqCell = { ...cell, flags: ["--model-path {{MODEL_NAME}}", "--host={{HOST_IP}}", "--port={{PORT}}"] };
  const eqCmd = engine.renderCommand(eqCell, sel, { HOST_IP: "127.0.0.1", PORT: "30000" }, "python");
  assert.doesNotMatch(eqCmd, /--host\b/);
  assert.doesNotMatch(eqCmd, /--port\b/);

  // Bridge-networked Docker (-p 30000:30000) preserves --host 0.0.0.0 and omits redundant --port 30000.
  const dockerCmd = engine.renderCommand(cell, sel, { HOST_IP: "0.0.0.0", PORT: "30000" }, "docker");
  assert.match(dockerCmd, /-p 30000:30000/);
  assert.match(dockerCmd, /--host 0\.0\.0\.0/);
  assert.doesNotMatch(dockerCmd, /--port 30000/);

  // Bridge-networked Docker rewrites loopback 127.0.0.1 (or missing --host) to 0.0.0.0 so host curl works.
  const dockerLoopbackCmd = engine.renderCommand(cell, sel, { HOST_IP: "127.0.0.1", PORT: "30000" }, "docker");
  assert.match(dockerLoopbackCmd, /-p 30000:30000/);
  assert.match(dockerLoopbackCmd, /--host 0\.0\.0\.0/);
  assert.doesNotMatch(dockerLoopbackCmd, /--host 127\.0\.0\.1/);
  const dockerNoHostCmd = engine.renderCommand(
    { ...cell, flags: ["--model-path {{MODEL_NAME}}", "--port {{PORT}}"] },
    sel,
    { PORT: "30000" },
    "docker",
  );
  assert.match(dockerNoHostCmd, /--host 0\.0\.0\.0/);
});

test("default-flag policy enforces contextual exemptions for ROCm Ring AITER, Ascend SP=1, and Xeon Anima fallback", () => {
  // Trivial CLI defaults are flagged by the single-source-of-truth validator.
  assert.deepEqual(
    findRedundantDiffusionFlags([
      "--model-path org/model",
      "--num-gpus 1",
      "--tp-size 1",
      "--performance-mode auto",
      "--warmup-mode server",
    ]),
    ["--num-gpus 1", "--tp-size 1", "--performance-mode auto", "--warmup-mode server"],
  );

  // AMD ROCm: --attention-backend aiter is redundant on non-Ring, required on Ring > 1.
  assert.deepEqual(
    findRedundantDiffusionFlags(
      ["--model-path org/model", "--num-gpus 8", "--ulysses-degree 8", "--attention-backend aiter"],
      { hw: "mi355x" },
    ),
    ["--attention-backend aiter"],
  );
  assert.deepEqual(
    findRedundantDiffusionFlags(
      ["--model-path org/model", "--num-gpus 16", "--ulysses-degree 8", "--ring-degree 2", "--attention-backend aiter"],
      { hw: "mi355x" },
    ),
    [],
  );

  // MiniMax-H3 ROCm: 2x8 MI355X (Ring 2) emits --attention-backend aiter; 1x8 omits it.
  const h3 = get("MiniMax/MiniMax-H3.mdx");
  const h3Engine = createCommandEngine(h3);
  const h3RingSel = selection(h3, { hw: "mi355x", nodes: 2, gpus_per_node: 8, placement: "resident" });
  const h3RingRes = h3.commandBuilder.resolveDeployment(h3RingSel);
  const h3RingCmd = h3Engine.renderCommand(h3RingRes, h3RingSel, { HOST_IP: "0.0.0.0", PORT: "30010", NODE_RANK: "0", NODE0_IP: "10.0.0.1" }, "python");
  assert.match(h3RingCmd, /--ring-degree 2/);
  assert.match(h3RingCmd, /--attention-backend aiter/);
  assert.equal(h3RingRes.builder.resolvedSettings.attention, "AITER");

  const h3SingleSel = selection(h3, { hw: "mi355x", nodes: 1, gpus_per_node: 8, placement: "resident" });
  const h3SingleRes = h3.commandBuilder.resolveDeployment(h3SingleSel);
  const h3SingleCmd = h3Engine.renderCommand(h3SingleRes, h3SingleSel, { HOST_IP: "0.0.0.0", PORT: "30010" }, "python");
  assert.doesNotMatch(h3SingleCmd, /--attention-backend aiter/);
  assert.equal(h3SingleRes.builder.resolvedSettings.attention, "AITER (auto)");

  // --sp-degree 1: allowed when num_gpus > tp_size suppresses auto-CFG, forbidden otherwise.
  assert.deepEqual(
    findRedundantDiffusionFlags(["--model-path Wan-AI/Wan2.2-T2V-A14B-Diffusers", "--tp-size 2", "--sp-degree 1", "--num-gpus 4"]),
    [],
  );
  assert.deepEqual(
    findRedundantDiffusionFlags(["--model-path Wan-AI/Wan2.2-T2V-A14B-Diffusers", "--tp-size 2", "--sp-degree 1", "--num-gpus 2"]),
    ["--sp-degree 1"],
  );
  assert.deepEqual(
    findRedundantDiffusionFlags(["--model-path org/model", "--sp-degree 1"]),
    ["--sp-degree 1"],
  );

  // Ascend Wan2.2 / Wan2.1: 4-chip A2 keeps --sp-degree 1; 2-chip A3 (num_gpus === tp_size) omits it.
  for (const page of ["/Wan/Wan2.1.mdx", "/Wan/Wan2.2.mdx"]) {
    const wan = get(page);
    const a2Four = resolve(wan, { hw: "a2", variant: "t2v-14b", gpus_per_node: 4 });
    assert.ok(a2Four.flags.includes("--tp-size 2") && a2Four.flags.includes("--sp-degree 1") && a2Four.flags.includes("--num-gpus 4"), page);
    const a3Two = resolve(wan, { hw: "a3", variant: "t2v-14b", gpus_per_node: 2 });
    assert.ok(a3Two.flags.includes("--tp-size 2") && a3Two.flags.includes("--num-gpus 2") && !a3Two.flags.includes("--sp-degree 1"), page);
  }

  // Anima Xeon automatic attention honestly reports the AMX / Torch SDPA fallback.
  const anima = get("/CircleStone/Anima.mdx");
  const animaXeon = resolve(anima, { hw: "xeon", execution: "eager" });
  assert.equal(animaXeon.builder.resolvedSettings.attention, "Auto (AMX / Torch SDPA)");
});

test("layerwise background copy is wired only onto discrete NVIDIA/AMD pageable-offload recipes", () => {
  const magi = get("SandAI/MAGI-2.mdx");
  const magiPreview = get("SandAI/MAGI-2-preview.mdx");
  const h3 = get("/MiniMax/MiniMax-H3.mdx");
  const wan22 = get("/Wan/Wan2.2.mdx");

  // MAGI-2 Base: --pin-cpu-memory false RTX prefetch, 1x H200 BF16, and RTX 5090 offload emit it;
  // resident configs, verified H200 configs, and Ascend 950 never do.
  for (const overrides of [
    { hw: "rtx5090", gpus_per_node: 1, checkpoint: "gptq_int4", profile: "rtx_prefetch" },
    { hw: "rtxpro6000", gpus_per_node: 1, checkpoint: "gptq_int4", profile: "rtx_prefetch" },
    { hw: "rtx5090", gpus_per_node: 1, checkpoint: "nvfp4_prequant", profile: "nvfp4_w4a4" },
    { hw: "h200", gpus_per_node: 1, checkpoint: "official", profile: "dense" },
  ]) {
    const res = resolve(magi, overrides);
    assert.deepEqual(res.builder.errors, []);
    assert.ok(res.flags.includes("--layerwise-background-copy"), JSON.stringify(overrides));
  }
  for (const overrides of [
    { hw: "mi355x", gpus_per_node: 8, checkpoint: "official", profile: "dense" },
    { hw: "b300", gpus_per_node: 4, checkpoint: "official", profile: "fp8_dense" },
    { hw: "h200", gpus_per_node: 4, checkpoint: "official", profile: "dense" },
    { hw: "ascend950", gpus_per_node: 8, checkpoint: "official", profile: "mxfp8" },
  ]) {
    const res = resolve(magi, overrides);
    assert.deepEqual(res.builder.errors, []);
    assert.ok(!res.flags.includes("--layerwise-background-copy"), JSON.stringify(overrides));
  }

  // MAGI-2 Preview: 2x H200 offload emits it; 4x/8x H200 resident do not.
  assert.ok(resolve(magiPreview, { hw: "h200", gpus_per_node: 2 }).flags.includes("--layerwise-background-copy"));
  assert.ok(!resolve(magiPreview, { hw: "h200", gpus_per_node: 4 }).flags.includes("--layerwise-background-copy"));
  assert.ok(!resolve(magiPreview, { hw: "h200", gpus_per_node: 8 }).flags.includes("--layerwise-background-copy"));

  // MiniMax-H3: unverified multi-GPU discrete NVIDIA/AMD offload emits it on nightly/shell
  // recipes; resident, FSDP, verified 1x/2x consumer recipes, pinned v1.0.1 datacenter Docker
  // recipes, DGX Spark, Arc B70, and Xeon (both auto and explicit offload) never do.
  const h3Engine = createCommandEngine(h3);
  const h3Env = { HOST_IP: "0.0.0.0", PORT: "30010", MEDIA_DIR: "/data" };
  const h3Placement = h3.overlayDims.find((d) => d.id === "placement");
  const h3Flags = (overrides) => {
    const s = selection(h3, overrides);
    const opt = h3Placement.options.find((o) => o.id === s.placement);
    const extra = typeof opt.flags === "function" ? opt.flags(s) : (opt.flags || []);
    return [...resolve(h3, overrides).flags, ...extra];
  };
  for (const overrides of [
    { hw: "rtx4090", gpus_per_node: 4, placement: "auto" },
    { hw: "rtx5090", gpus_per_node: 4, placement: "auto" },
    { hw: "mi355x", gpus_per_node: 4, placement: "offload" },
    { hw: "gb300", gpus_per_node: 4, placement: "offload" },
  ]) {
    assert.ok(h3Flags(overrides).includes("--layerwise-background-copy"), JSON.stringify(overrides));
  }
  // Multi-GPU consumer Docker commands fall back to sglang-nightly:dev, which supports the flag.
  for (const hw of ["rtx4090", "rtx5090"]) {
    const s = selection(h3, { hw, gpus_per_node: 4, placement: "auto" });
    const dockerCmd = h3Engine.renderCommand(h3.commandBuilder.resolveDeployment(s), s, h3Env, "docker");
    assert.match(dockerCmd, /lmsysorg\/sglang-nightly:dev/, hw);
    assert.match(dockerCmd, /--layerwise-background-copy/, hw);
  }
  for (const overrides of [
    { hw: "b200", gpus_per_node: 8, placement: "resident" },
    { hw: "b200", gpus_per_node: 4, placement: "offload" },
    { hw: "b300", gpus_per_node: 4, placement: "offload" },
    { hw: "h200", gpus_per_node: 4, placement: "offload" },
    { hw: "h100", gpus_per_node: 4, placement: "offload" },
    { hw: "a100", gpus_per_node: 4, placement: "offload" },
    { hw: "mi355x", gpus_per_node: 8, placement: "resident" },
    { hw: "dgx-spark", gpus_per_node: 1, placement: "offload" },
    { hw: "b70", gpus_per_node: 4, placement: "offload" },
    { hw: "rtx5090", gpus_per_node: 1, placement: "offload" },
    { hw: "rtx5090", gpus_per_node: 2, placement: "offload" },
    { hw: "xeon", nodes: 1, gpus_per_node: 0, placement: "auto" },
    { hw: "xeon", nodes: 1, gpus_per_node: 0, placement: "offload" },
  ]) {
    assert.ok(!h3Flags(overrides).includes("--layerwise-background-copy"), JSON.stringify(overrides));
  }
  // Pinned v1.0.1 datacenter Docker commands must not emit --layerwise-background-copy.
  for (const hw of ["b200", "b300", "h200", "h100", "a100"]) {
    const s = selection(h3, { hw, gpus_per_node: 4, placement: "offload" });
    const dockerCmd = h3Engine.renderCommand(h3.commandBuilder.resolveDeployment(s), s, h3Env, "docker");
    assert.match(dockerCmd, /lmsysorg\/sglang:v1\.0\.1/, hw);
    assert.doesNotMatch(dockerCmd, /--layerwise-background-copy/, hw);
  }

  // Wan2.2: discrete Local AI NVIDIA and AMD offload recipes emit it;
  // pinned v1.0.1 datacenter Docker recipes, resident recipes, DGX Spark (even under offload),
  // Ascend, and Xeon never do.
  const wan22Engine = createCommandEngine(wan22);
  const wan22Env = { HOST_IP: "0.0.0.0", PORT: "30000" };
  for (const overrides of [
    { hw: "rtx5090", gpus_per_node: 1, variant: "t2v-14b", placement: "auto" },
    { hw: "rtx4090", gpus_per_node: 4, variant: "t2v-14b", placement: "auto" },
    { hw: "rtxpro6000", gpus_per_node: 1, variant: "t2v-14b", placement: "offload" },
    { hw: "mi355x", gpus_per_node: 4, variant: "t2v-14b", placement: "auto" },
  ]) {
    const res = resolve(wan22, overrides);
    assert.deepEqual(res.builder.errors, []);
    assert.ok(res.flags.includes("--layerwise-background-copy"), JSON.stringify(overrides));
  }
  for (const overrides of [
    { hw: "b200", gpus_per_node: 4, variant: "t2v-14b", placement: "auto" },
    { hw: "b200", gpus_per_node: 4, variant: "t2v-14b", placement: "offload" },
    { hw: "b300", gpus_per_node: 4, variant: "t2v-14b", placement: "offload" },
    { hw: "h200", gpus_per_node: 4, variant: "t2v-14b", placement: "offload" },
    { hw: "h100", gpus_per_node: 4, variant: "t2v-14b", placement: "offload" },
    { hw: "mi355x", gpus_per_node: 4, variant: "t2v-14b", placement: "resident" },
    { hw: "dgx-spark", gpus_per_node: 1, variant: "t2v-14b", placement: "auto" },
    { hw: "dgx-spark", gpus_per_node: 1, variant: "t2v-14b", placement: "offload" },
    { hw: "a3", gpus_per_node: 8, variant: "t2v-14b", placement: "auto" },
    { hw: "xeon", gpus_per_node: 1, variant: "t2v-14b", placement: "auto" },
  ]) {
    const res = resolve(wan22, overrides);
    assert.deepEqual(res.builder.errors, []);
    assert.ok(!res.flags.includes("--layerwise-background-copy"), JSON.stringify(overrides));
  }
  for (const hw of ["b200", "b300", "h200", "h100"]) {
    const s = selection(wan22, { hw, gpus_per_node: 4, variant: "t2v-14b", placement: "offload" });
    const dockerCmd = wan22Engine.renderCommand(wan22.commandBuilder.resolveDeployment(s), s, wan22Env, "docker");
    assert.match(dockerCmd, /lmsysorg\/sglang:v1\.0\.1/, hw);
    assert.doesNotMatch(dockerCmd, /--layerwise-background-copy/, hw);
  }
});
