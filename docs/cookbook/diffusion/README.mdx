---
title: "Diffusion Cookbook"
description: "Author and review deployment-focused diffusion model recipes for SGLang."
metatags:
    description: "SGLang diffusion cookbook structure, model-page standards, and contribution guidance."
---

# SGLang Diffusion Cookbook

The diffusion cookbook is a set of model-specific, validated deployment guides. Each page
should let a reader answer three questions quickly: what the model is good at, which
checkpoint and base topology to choose, and which optional features change performance,
memory, or quality.

## What every model page includes

1. A compact tag row generated from the page's frontmatter.
2. A short introduction that states the model's capability range, strongest use case, and
   an important limitation or deployment tradeoff.
3. Verified base launch recipes for the hardware actually tested.
4. Matching request examples for every public task or checkpoint partition.
5. Optional attention, quantization, caching, compile, and offload recipes with explicit
   quality contracts and validation scope.

Declare outputs in `modalities: [video, audio]` and supported request modes in
`capabilities: [t2v, i2v]`. Add `use_cases: [video-generation]` where applicable.
Reserve `highlights: ["720p", "4–15 seconds"]` for non-clickable details.

## Keep the command picker small

The command picker selects a runnable base recipe: hardware topology, checkpoint partition,
request mode, and a validated placement profile. Independent feature knobs do not need to
become picker dimensions.

Document orthogonal controls as feature overlays instead:

| Feature class | Where it belongs | Required context |
| --- | --- | --- |
| Attention backend | Optional feature overlays | Default backend, precision/approximation contract, installation, measured hardware |
| Online or pre-quantized weights | Optional feature overlays | Weight source, protected precision-sensitive layers, quality and memory tradeoff |
| Cache-DiT and sampling controls | Request/sampling recipes | Quality level, incompatible placement modes, task-specific validation |
| TP, Ulysses, Ring, FSDP, residency | Base picker only for verified cells | Exact GPU count, topology, memory, and latency evidence |

For memory placement, prefer the unified
[`--component-residency`](/docs/sglang-diffusion/api/cli#component-residency)
selector. Each component resolves to exactly one of `resident`,
`component-offload`, `snapshot-offload`, or `layerwise-offload`. Existing options such as
`--dit-cpu-offload`, `--text-encoder-cpu-offload`,
`--image-encoder-cpu-offload`, and `--vae-cpu-offload` remain supported by all
recipes that already use them.

## Contributing a model

Use the repo-local `cookbook-add-model` skill and its
`templates/diffusion-page.mdx.tmpl` template. The full category contract lives in
`.claude/skills/cookbook-add-model/references/diffusion-authoring.md`.

Run `node docs/scripts/gen_cookbook_model_index.mjs` from the repository root to generate
the tag row and directory index from the same frontmatter. It exits 1 when it updates
files. Review and commit the generated changes. Before opening a PR, run:

```bash Command
node docs/scripts/gen_cookbook_model_index.mjs --check
node docs/scripts/check_cookbook_configs.mjs
cd docs
mint validate
mint broken-links --check-anchors --check-redirects
```

The static checks validate the generated tags, command configuration, and introduction.
Mintlify validation then catches MDX, navigation, and internal-link problems.

The [Diffusion overview](/cookbook/diffusion/intro) uses the generated index.
Keep checkpoint IDs and deployment limitations in the recipe, not in a separate
model list. For runtime concepts and platform support, see the
[SGLang Diffusion documentation](/docs/sglang-diffusion/index).
