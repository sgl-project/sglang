# Diffusion cookbook authoring contract

Use this contract for every model page under
`docs/cookbook/diffusion/<Vendor>/<Model>.mdx`.

## Opening structure

Declare outputs, applicable use cases, and supported request modes in frontmatter:

```yaml
modalities: [video, audio]
use_cases: [video-generation]
capabilities: [t2v, i2v]
highlights: ["720p", "4–15 seconds"]
```

Use `capabilities` for searchable tags. Reserve optional `highlights` for short,
non-clickable details such as resolution or duration. Omit unused fields.
After adding the page to `docs/docs.json`, run `node docs/scripts/gen_cookbook_model_index.mjs`
from the repository root. It generates both the tag row and directory index from the
frontmatter. Do not import a tag component or edit the generated row.

The page must start with `## 1. Quick start`: keep installation to one runnable
command, add at most one short orientation paragraph, and render the scoped command
builder before detailed capability tables or deployment commentary. A reader should
reach a generated Serve command without scrolling through model background first.

Follow it with `## 2. Model capabilities` and 2–3 short paragraphs:

- paragraph 1: what the model does and where it is genuinely strong;
- paragraph 2: when to choose it and the most important limitation or tradeoff;
- optional paragraph/table: checkpoint or mode routing that a user must understand before serving.

Keep the capability lead between roughly 45 and 180 words. Replace marketing superlatives with
concrete capabilities. A reader should learn more than “this is a powerful image/video
model,” but should not have to read the architecture section to choose the right model.

## Scoped command builder

New diffusion pages use `templates/diffusion-config.jsx.tmpl` and opt into the shared
`commandBuilder` renderer. Setup, Server, and Request choices share one semantic selection and
one command composer; do not create a second command engine or assemble fragments in MDX.

Classify every dimension by lifecycle:

- `scope: "base"`: the visible Setup tab—hardware-independent required decisions such as
  checkpoint weights and request mode. Hardware, Nodes × GPUs/node, and the recommended
  verified deployment are supplied by the shared builder.
- `scope: "serve"`: startup flags such as placement, attention, precision, encoder scheduling,
  and graph execution. They modify only the complete Serve command.
- `scope: "request"`: sampling fields such as quality and outputs. They modify only the complete
  Request command.

Keep the topology registry small and honest. `verifiedRecipes` contains only exact end-to-end
runs on that hardware and resource shape. `autoTopology(selection)` may construct a legal custom
shape, but `resolveDeployment` must mark it `unverified` unless it exactly matches a recipe.
`validateTopology` returns static errors for impossible world-size, head, partition, or placement
combinations; errors disable both Copy actions. Never silently label a nearby GPU or topology as
verified.

Expose topology-dependent best values explicitly. A Server row may remain `Auto`, but its summary
and generated flag must show the effective policy—for example, encoder `auto` resolving to
`replicate` across nodes. Reserve `disabled` for combinations that cannot work (a kernel the
platform does not ship, a mode the checkpoint cannot serve); an option that runs but has not
been through a verification round should declare `soft` instead, which keeps it selectable and
labels the pick as unverified. Keep `torch.compile` and similarly narrow experiments in the
detailed prose until they have a broadly compatible recipe.

Each dimension should provide a concise `description`, an optional quality label, and a
`learnMore` anchor. Each option should provide at most two lines of decision-relevant explanation,
its exact `flags`/`stripPrefixes`/`env`/`hints`, and a `disabled` (with `disableReason`), `soft`
(with `softReason`), or `verifiedWhen` predicate when support is conditional — the reason strings
are user-facing: blocked options flash theirs under the row on tap and expose it as a tooltip.
The builder stores all semantic choices in the URL hash; active scope, expanded state, head
address, and node rank stay local.

Legacy configs without `commandBuilder` continue to use the old matrix renderer. Do not migrate
an existing page opportunistically; use the new schema for new diffusion models and deliberate
model-by-model migrations.

## Minimal runnable commands (hard rule)

Every command rendered by a diffusion `commandBuilder` must be directly runnable and minimal:

- **Direct Hugging Face model paths**: pass `--model-path <hf-org>/<repo>` directly. Never emit
  `--model-path "$MODEL_PATH"` placeholders or require users to assemble multi-component local
  directories by hand. If the runtime cannot yet load directly from Hugging Face (or via
  `--component-paths`), fix the runtime loader first instead of encoding workarounds in the cookbook.
- **Strictly omit CLI, platform, and model default-equal flags**: verify every emitted flag against
  `python/sglang/multimodal_gen/runtime/server_args/server_args.py`, `auto_tune.py`, `cli/serve.py`,
  and the model's `pipeline_config` before emitting it. Never emit:
  - `--host 127.0.0.1` or `--port 30000` on native shell commands (keep `--host {{HOST_IP}}` /
    `--port {{PORT}}` in `flags` when the `Env` modal exposes bind host/port; `_deployment.jsx`
    omits them automatically at defaults `127.0.0.1` / `30000` on shell and re-emits them when the
    user overrides `Env`). For Docker commands using `-p` bridge port mapping, keep `--host 0.0.0.0`
    so host requests reach the container (`HOST_IP.default: "0.0.0.0"` in Docker-capable configs;
    `_deployment.jsx` also rewrites loopback `127.0.0.1` to `0.0.0.0` on bridge-mapped Docker);
  - `--num-gpus 1`, `--tp-size 1`, `--ulysses-degree 1`, `--ring-degree 1`, `--sp-degree 1`,
    `--kv-gather-degree 1` (only emit each flag when its value is `> 1`, except `--sp-degree 1`
    when `num_gpus > tp_size` and omitting it would let `_resolve_cfg_and_sp_degrees` auto-enable
    CFG splitting);
  - `--performance-mode auto`, `--warmup-mode server` (default for `sglang serve`),
    `--encoder-parallel auto`, `--backend sglang` (for native registered models);
  - `--use-fsdp-inference false` unless `auto_tune.py` / `fsdp_auto_min_available_memory_gb`
    auto-enables FSDP on that topology and the recipe intentionally disables it;
  - `--attention-backend <backend>` when the platform or model already picks that exact backend by
    default (e.g. `aiter` on non-Ring ROCm via `server_args.py`, `fa` on Hopper, `torch_sdpa` on
    SM120 GeForce); keep explicit `--attention-backend` when overriding the platform/model default
    (such as overriding `dynamic_cudnn_sdpa` on Blackwell or RTX PRO 6000, or passing
    `--attention-backend aiter` on ROCm when `--ring-degree > 1`, where `_adjust_attention_backend`
    otherwise forces `fa` before applying the ROCm default);
  - `--enable-torch-compile false` unless the model enables `speed_mode_enable_torch_compile_by_default`
    in `--performance-mode speed`.
- **No duplicate comment hints**: do not emit `# ...` hint lines inside the command block when the
  builder's warning banners already state the same caveat.

## Review checklist

- tags render before section 1 and describe the model rather than the runtime;
- Quick start puts installation and the generated commands before detailed model background;
- the capability section explains strength and boundary without marketing filler;
- checkpoint variants and request modes are unambiguous;
- Setup keeps both commands visible as a deployment overview; Server and Request each show only
  the command controlled by that scope;
- command bodies grow naturally up to their collapsed limit and do not reserve empty height;
- topology-dependent recommended defaults are explicit in the setting summary and generated command;
- legal custom topologies are Unverified and copyable; statically illegal combinations block Copy;
- attention, quantization, caching, compile, and similar orthogonal features have explicit
  quality contracts and verified scopes;
- commands pass `--model-path <hf-org>/<repo>` directly (no `"$MODEL_PATH"` placeholders) and omit
  all CLI/platform/model default-equal flags (`--num-gpus 1`, `--tp-size 1`, `--ulysses-degree 1`,
  `--ring-degree 1`, `--sp-degree 1`, `--kv-gather-degree 1`, `--performance-mode auto`,
  `--warmup-mode server`, `--encoder-parallel auto`, default `--host 127.0.0.1` / `--port 30000`,
  and redundant `--attention-backend` / `--use-fsdp-inference false` / `--enable-torch-compile false`);
- unverified hardware or performance claims are absent;
- `node docs/scripts/check_cookbook_configs.mjs` and Mintlify validation pass.
