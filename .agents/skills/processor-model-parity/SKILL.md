---
name: processor-model-parity
description: Add or verify a model's chat prompt rendering and tokenization in rust/sglang-processor so it matches SGLang's Python serving path exactly (same prompt text, same token ids). Use when adding a model to sglang-processor, porting a model's rendering from sgl-router, bumping Dynamo's renderer, or debugging a processor-vs-Python prompt mismatch.
---

# Processor model parity

`rust/sglang-processor` renders chat requests for SGLang's Rust hosts (the Rust
server, sgl-router, the renderer). A model is supported only when, for the same
request body, the processor produces **the same prompt text and the same prompt
token ids** as Python's `OpenAIServingChat`. Python is the reference, Dynamo is
the implementation, and SGLang code exists only where the two differ.

Scope: the request -> prompt -> token ids path, plus the checks that let hosts
serve the model's OpenAI requests through `/generate` (see "OpenAI layer").
Chat rendering with media is mostly not covered here: `render_request` fails on
media content parts, so hosts send those chats to the engine, and a text-only
fixture records that rejection. The exceptions are a fixture with
`"multimodal": true`, and MiniMax-M3's `render_request_with_media`, whose cases
set `with_images: true` and record the image sources in placeholder order.

Image preprocessing (`src/mm/`) has its own skill:
[`processor-mm-parity`](../processor-mm-parity/SKILL.md).

## Done means

- **All text should work**: every text chat the engine accepts renders and
  tokenizes in the processor (sgl-router's `AllText`). Only what SGLang rejects or
  the processor cannot reproduce goes to the engine; list it in the PR.
- **Chat and completions go through the engine's `/generate`**, with the router
  rendering, tokenizing and parsing (`lower_chat`, `lower_completion`); the
  engine's OpenAI route is only the `Unsupported` fallback. That needs the
  cookbook's `--reasoning-parser` and `--tool-call-parser` ported. Verify the route
  against a live engine.

The worked example is DeepSeek-V4-Flash-0731: `src/render/models/deepseek_v4.rs`
plus `tests/fixtures/parity/deepseek-v4-flash-0731.json`. Paths below are relative
to `rust/sglang-processor/` unless they start with `python/`.

## Where a model's code goes

| Piece | File | Needed when |
|---|---|---|
| Identity -> formatter | `src/render/selection.rs` (`select_chat_formatter`) | always; mirror the order of `chat_encoding.resolve_chat_encoding_spec` |
| Formatter variant | `src/render/mod.rs` (`ChatFormatter`, its `render_request` arm, plus the `render_prompt`, `stop_strs` and `resolve_thinking` arms) | always |
| SGLang-specific steps | `src/render/models/<model>.rs`, re-exported in `models/mod.rs` | only where Dynamo diverges from Python |
| Parity cases | `tests/fixtures/parity/<model-id>.json` (and `tests/fixtures/selection_parity.json` for parser/layout selection) | always |
| README row | the `render` table in `README.md` | always |

No new test code: `tests/parity.rs` checks every fixture in `tests/fixtures/parity/`, and `tests/selection_parity.rs` checks `tests/fixtures/selection_parity.json`.

`render_request(Value, ..)` takes the SGLang request **body**, not Dynamo's
`OAIChatLikeRequest`, because Python reads fields the trait lacks (`task`,
`continue_final_message`, the `reasoning` object). Pick the shape by how Python
renders the model:
- **Python calls its own encoder** (a non-`None` spec such as `dsv4` or `dsv32`):
  give the model a dedicated `ChatFormatter` variant and `render_request` arm, like
  DeepSeek-V4. If `selection.rs` already wires the model to a Dynamo
  `PromptFormatter`, replace that branch.
- **Python calls `apply_chat_template` with standard SGLang Jinja rules** (Jinja, spec `None`, no model-specific context overrides): `ChatFormatter::HuggingFace` with its generic strict `JinjaTemplate` (`src/render/template.rs`, exposed via `prepare_chat` / `PreparedChat::encode`) already handles Draft 2020-12 tool schema validation, `apply_chat_template` kwargs checks (`TokenizationKwargMode::Decline`), folded assistant `thinking`/`reasoning` content parts (via `Option<String>` so empty thinking emits `reasoning_content: ""`), content-format detection, and `continue_final_message` parity (see `tests/fixtures/parity/shared-jinja.json` and `qwen3.5-9b.json`). Plug narrow model-specific effort/tool-order rules (such as Hunyuan or Nemotron effort normalization) into `ModelReasoningHooks` and `ModelEffort` (`src/render/models/mod.rs`) rather than branching on model names in generic code. Add parity cases without creating a new `ChatFormatter` variant.
- **Python calls `apply_chat_template` with model-specific context/validation** (Jinja, spec `None`): give the model a
  variant holding Dynamo's Jinja `PromptFormatter`, picked in
  `ChatFormatter::from_tokenizer_config` from the template text (as
  `parser/template_detection.py` picks it, where it has a detector), and build the
  template context that `_process_messages` and `_apply_jinja_template` build, like
  GLM-5.3 (`models/glm53.rs`) and Qwen3.8 (`models/qwen38.rs`). Reuse the shared
  Jinja helpers in `src/render/models/template_context.rs` (`validate_jinja_kwargs`,
  `TokenizationKwargMode`, `prepare_model_jinja_args`, `template_tools`,
  `render_model_jinja`, `join_text_parts`, `has_negative_zero`,
  `prints_unlike_python`, `preserve_messages`, `preserve_jinja_context`) and
  `src/chat_protocol.rs` (`is_media_part_type`, `pydantic_bool`) instead of
  duplicating kwargs validation or formatter tail code.
  Dynamo's formatter rewrites shapes its load-time probes find the template rejects
  (a later system turn, for one); SGLang raises on them, so check those before
  rendering.

## Method

0. **Pick the checkpoint.** Use the one the model's cookbook page recommends
   (`docs/cookbook/`), pin its Hugging Face commit as `revision`, and cache it.
   Note whether its tokenizer ships a `chat_template`; that can change the spec.
1. **Trace the Python path for the model.** Write down every transformation
   between the HTTP body and `prompt_ids`, in order:
   - `protocol.py::ChatCompletionRequest.normalize_reasoning_inputs`: `reasoning`
     and `reasoning_effort` set the default `thinking` / `enable_thinking`.
     Reuse `render/reasoning.rs` for this rather than porting it again.
   - `serving_chat._prepare_reasoning_effort` + `_apply_request_defaults`:
     explicit non-null `chat_template_kwargs.reasoning_effort` is preserved over
     server `--default-chat-template-kwargs`, while server defaults override
     top-level `reasoning_effort` and backfill unset effort. Callers use
     `TemplateArgs::new` (or `render_request`).
   - `chat_encoding.resolve_chat_encoding_spec`: which branch renders the model
     (a spec such as `dsv41`, `dsv4`, `dsv32`, `kimi_k3` — shared by `KimiK3`
     and `KimiK31`, `inkling`, `inkling2`, or `None` for Jinja). It reads
     `hf_config`, whether `tokenizer.chat_template` is present, and the
     server's `--tool-call-parser` (whereas checkpoint template discovery and
     `--hf-chat-template-name` live in `TemplateManager.load_chat_template`,
     and `--reasoning-parser` configures response-template continuation checks
     and legacy reasoning prefix policies).
     If the deployment depends on a parser override, set `tool_call_parser` or
     `reasoning_parser` in the fixture and mirror Python's precedence in
     `select_chat_formatter` (`ChatFormatterOptions` carries `tool_call_parser`,
     `reasoning_parser`, and `hf_chat_template_name`):
     - `select_chat_formatter` resolves the full checkpoint (directory template
       discovery, `hf_chat_template_name`, `tool_call_parser`, `config.json`
       identity, and native/fallback encoders), whereas `load_chat_formatter`
       only resolves a single `tokenizer_config.json` path (built-in name ->
       inferred legacy -> explicit `--chat-template` -> config Jinja).
     - Precedence in `select_chat_formatter`: non-empty `hf_chat_template_name`
       miss and broken explicit `--chat-template` fail loudly; explicit legacy
       `--chat-template` (built-in or legacy JSON) and inferred legacy models
       win over native/parser overrides; valid `.jinja` overrides preserve
       `tool_call_parser` (`deepseekv41`, `deepseekv4`, `deepseekv32`,
       `kimi_k3`) and native identity (`DeepseekV41`, `DeepseekV4`,
       `KimiK3` / `KimiK31`, `Inkling` / exact `INKLING2_ARCHS`), followed by
       checkpoint templates and template-less native fallback (`DeepseekV3` /
       Dynamo native formatters). DeepSeek-V4 / V4.1 validate the checkpoint's
       fast `tokenizer.json` and required recipe tokens (failing startup when
       missing on a parser override or incompatible), while `kimi_k3` on a
       non-Kimi checkpoint with an HF Jinja template downgrades to
       `ChatFormatter::HuggingFace`.
     Note any per-checkpoint state the server resolves once.
   - That spec's branch in `serving_chat._apply_jinja_template` / `_encode_messages`:
     message dumping, content flattening, `_handle_last_assistant_message`, system
     insertion, tools, model-specific fields, the encoder or `apply_chat_template`
     call, and how the prompt is tokenized.
   - The encoder itself (for example deepseek-recipe), line by line. History
     rules live there: dropped turns, `</think>` on empty reasoning, argument
     formatting, and the errors it raises.

   This list is the **divergence inventory**.
2. **Find Dynamo's counterpart.** Check `dynamo_renderer::native_formatter_for`,
   the model's low-level encoder (for example `deepseek::v4::encode_messages_with_options`),
   or the Jinja template. Prefer the lowest-level Dynamo entry that lets SGLang own
   request semantics. Dynamo's OpenAI-level formatters apply their own defaults
   (they filter tools by `tool_choice`, inject `response_format`, and map effort),
   which often differ from SGLang's. Diff the low-level encoder against Python's
   for the rules in step 1.
3. **Write one request case per inventory item** in the fixture (`name` +
   `request` only), then generate the expected outputs from Python (below). Cover
   the checklist; reuse the request shapes from the DeepSeek-V4 fixture where they apply.
4. **Implement.** Start from a plain Dynamo call and run `tests/parity.rs`. For
   each failing case, add the smallest SGLang step that fixes it, with a one-line
   doc comment naming the Python source it mirrors. Never patch the fixture to
   match Rust.
5. **Verify** text offline, then token ids with the checkpoint cached (commands
   below). If sgl-router or the renderer uses the formatter, run their suites too.

## Checklist (DeepSeek-V4 case that covers each)

- **Message dump**: roles lowercased; unknown and null fields dropped; `user`
  reduced to role and content; null content becomes `""`; history tool calls keep
  only `ToolCall`'s fields. (`ignored_fields`, `tool_results`; GLM-5.3's `tool_call_extra_fields`)
- **Content parts**: which part types survive and the join separator. (`parts`)
- **Tools**: all request tools or only those `tool_choice` allows; field order
  and defaults of `Function.model_dump`; message-level tools; empty lists; schema
  types `_validate_request` rewrites (`varchar` becomes `string`). (`tools`,
  `tools_none`, `tools_named`, `message_tools`, `empty_message_tools`; GLM-5.3's
  `tool_schema_type_aliases`)
- **Template kwargs**: check reserved names (`apply_chat_template`'s own arguments)
  after the server's defaults merge in. (GLM-5.3's `kwargs_tokenize`, `default_tokenize`)
- **Pydantic coercion**: typed request fields are coerced before rendering. For
  example, `strict: 1` and `defer_loading: "false"` become booleans, and
  `strict: null` is rejected. Probe the pydantic model in Python to get its exact
  rules; don't guess them. (`tool_bool_coercion`, `tool_strict_null`, `continuation_coerced`)
- **Tool-call arguments**: how the encoder wants them. DeepSeek-V4 takes a compact
  JSON string; other encoders format them their own way. Keep key order
  (`serde_json` `preserve_order` is declared in `Cargo.toml`). Floats must print as
  Python's `json.dumps` prints them (`1e-06`, `1e+16`, `100.0`).
  (`tool_results`, `agentic_thinking`, `tool_float_values`, `history_float_arguments`)
- **Thinking**: kwargs `thinking` > request effort (`!= "none"`) > `reasoning.enabled`
  > server default kwargs > `SGLANG_DEFAULT_THINKING`. `enabled` follows Python
  truthiness (`1` is on); strings use Python's yes-word set.
  (`thinking_false`, `thinking_none`, `drop_thinking_ignored`, `reasoning_enabled_numeric`, `reasoning_enable_string`)
- **Effort**: precedence between kwargs, `reasoning`, `reasoning_effort` and env;
  the checkpoint's profile mapping. (`effort_high`, `effort_max`, `kwargs_effort`, `effort_conflict`, `reasoning_object`)
- **Final assistant turn**: becomes a user turn, or with `continue_final_message`
  a separately tokenized prefix. Check whether content is flattened before the
  split (it is for DeepSeek-V4). Run each check where Python runs it: a final
  assistant turn's tool calls are discarded, so object checks on their arguments
  belong after the split. Hosts reach the model through `render_prompt` too, so
  check their continuation handling as well.
  (`final_assistant`, `continuation_parts`, `continuation_bos`, `continuation_only`, `final_tool_call_no_arguments`, `continuation_tool_call_null_arguments`)
- **Model-specific fields and turns**: `task` placement, a system turn mid-conversation,
  inserted empty system turns. (`task_action`, `task_after_developer`, `consecutive_task`, `mid_system`)
- **History**: the encoder's rules for earlier turns: reasoning kept or dropped,
  whole turns dropped, closing tags on empty reasoning. (`multi_turn`, `thinking_multi_turn`)
- **Tokens**: Python encodes Jinja and native prompts without the tokenizer's own
  special tokens (`_render_and_encode_chat_template` passes
  `add_special_tokens=False` to a tokenizer that adds them), and the continuation
  prefix alone with them, less a leading BOS
  (`_append_assistant_prefix_to_prompt_ids`); legacy conversation templates encode
  the whole prompt with `add_special_tokens=True` (including any restored BOS).
  `tests/parity.rs` delegates both paths to `DynamoTokenizer::load` and
  `PreparedChat::encode` / `ChatFormatter::encode_chat_request` (which handles
  legacy BOS and `PromptChunking::KimiK3` internally); `render_prompt` returns
  the prefix as its own segment so hosts keep that boundary. A template that
  prints `{{ bos_token }}` itself (StepFun) over a
  tokenizer that adds BOS (`add_bos_token`) shows the difference.
  (`continuation_bos`, `continuation_after_text`, StepFun's `continuation_starts_with_bos`,
  `legacy-bos.json`)
- **Errors**: reject what Python rejects. A case Python raises on is recorded with
  `error`, and `tests/parity.rs` then requires `render_request` to fail. That
  includes pydantic rejections and Python crashes (a 500 is still a rejection).
  (`invalid_tool_arguments`, `continuation_only`) If Dynamo rejects a shape Python accepts, say in the
  PR that hosts fall back to the engine for it.
- **Known gaps**: when a mismatch is inside Dynamo and out of the processor's
  reach, fix it upstream and mark the case `known_gap` with the reason.
  `tests/parity.rs` requires `known_gap` cases to return `NeedsRenderFallback`
  (failing if the case is unexpectedly accepted or errors differently) so gaps
  stay explicit until fixed. Check a newer Dynamo release first. (`tool_float_values`: Dynamo's `deepseek::common::to_json`)

## Generating fixtures

`tests/scripts/generate_parity.py` loads the pinned snapshot (or a committed
offline directory named by `tokenizer_fixture` under `tests/fixtures/`, such as
`tiny-chat`, with no `revision`) and resolves the spec and per-checkpoint state
with SGLang's own resolvers, passing an optional `chat_template_name` (for
built-in legacy templates) to `TemplateManager.load_chat_template`. It then
validates every case with `OpenAIServingChat._validate_request`, which rewrites
tool schemas, and drives `OpenAIServingChat._convert_to_internal_request`
through `_process_messages` (or `OpenAIServingTokenize._tokenize_chat_request`
for `tokenize` cases), under the case's `default_chat_template_kwargs` (the
server's `--default-chat-template-kwargs`), and writes:
- `prompt`, `token_count`, `token_sha256` (plus exact `token_ids` for local
  `tokenizer_fixture` fixtures or short cached tokenizer cases) for each case,
  or `error` when Python raises (preserving input fields `name`, `request`,
  `default_chat_template_kwargs`, `known_gap`, `chat_template`, `with_images`,
  `model_type`, `reasoning_parser`, `render_fallback`, `encode_only`, `tokenize`,
  and writing `prompt_source` when prompt text is decoded from IDs). An
  `AttributeError` aborts instead: the stub server lacks something, so extend it;
- the fixture-level `config` (the `config.json` fields the processor reads, plus
  resolved overrides such as the effort profile), `bos_token_id`, and for a Jinja
  checkpoint its `chat_template` and the `special_tokens` its template context
  carries (`bos_token`, `eos_token`, `unk_token`, `pad_token`, `cls_token`,
  `sep_token`, `mask_token`, `additional_special_tokens`), so the test renders
  offline;
- preserved fixture header metadata for CI/local tokenizer caching:
  `tokenizer_files` (relative paths within the pinned Hugging Face snapshot to
  fetch) and optional `tokenizer_file_sha256` (a map of file path to expected
  SHA-256 hex digest).

The tokenizer is loaded with SGLang's `get_tokenizer`, which restores the
`tokenizer.json` pipeline a transformers v5 tokenizer class rebuilds
(`_fix_v5_tokenizer_components`): a bare `AutoTokenizer` can drop newlines
(StepFun's `LlamaTokenizerFast` declaration). A multimodal engine tokenizes through
its processor (`hf_transformers/processor.py`), which does not apply that fix, so
check its tokenizer against `get_tokenizer`'s before trusting the token ids.

```sh
cd rust/sglang-processor
PYTHONPATH=$REPO/python HF_HUB_CACHE=<hub cache> HF_HUB_OFFLINE=1 \
    python tests/scripts/generate_parity.py tests/fixtures/parity/<model-id>.json
```

When a new spec needs more, extend `serving_chat()` in the script (one place):
- **More server state:** set the extra attribute that `__init__` resolves, for
  example the chat encoding adapter (`_encoding_adapter`).

A spec that tokenizes inside `apply_chat_template(tokenize=True)` (Kimi K3) is
recorded by the template's text output. Its `prepare_chat` sets
`PromptChunking::KimiK3` on `PreparedChat`, and `PreparedChat::encode` /
`ChatFormatter::encode_chat_request` chunks and encodes the segments internally.

Checkpoint template discovery layouts, `--hf-chat-template-name`, and
`tool_call_parser` overrides live in `tests/fixtures/selection_parity.json`,
generated by `tests/scripts/generate_selection_parity.py` and verified by
`tests/selection_parity.rs`. Prerequisites: a SGLang Python environment with
`sgl-deepseek-recipe` installed and `moonshotai/Kimi-K3` cached at its pinned
revision (run `tests/scripts/cache_chat_tokenizers.sh` first). Regenerate with:

```sh
cd rust/sglang-processor
PYTHONPATH=$REPO/python HF_HUB_CACHE=<hub cache> HF_HUB_OFFLINE=1 \
    python tests/scripts/generate_selection_parity.py
```

Pin `revision` to a commit hash and regenerate only on purpose.

## Verify

```sh
rust/sglang-processor/tests/scripts/cache_chat_tokenizers.sh
rust/sglang-processor/tests/scripts/cache_deepseek_files.sh

cd rust
cargo test -p sglang-processor --locked                                       # text + offline fixtures
SGLANG_TEST_REQUIRE_TOKENIZERS=1 cargo test -p sglang-processor --all-features --locked
cargo clippy -p sglang-processor --all-targets --all-features --locked -- -D warnings
cargo test -p sglang-processor --no-default-features --features render,tokenizer --locked
```

`cache_chat_tokenizers.sh` iterates over `tests/fixtures/parity/*.json` and
downloads each fixture's `tokenizer_files` at its pinned `model`/`revision`
into `HF_HUB_CACHE`, verifying SHA-256 digests against `tokenizer_file_sha256`
when provided. The token check loads the pinned commit's snapshot from the
cache (set `HF_HUB_CACHE` if using a custom hub cache). With
`SGLANG_TEST_REQUIRE_TOKENIZERS=1`, missing pinned tokenizers for fixtures that
declare `tokenizer_files` (as well as DeepSeek-V4 and V4.1) fail the test
instead of printing `token ids not checked`. A formatter that encodes its own
prompts (DeepSeek-V4 and V4.1, through `encode_request`) is checked with the
checkpoint's own tokenizer.

## OpenAI layer

A host serves a model's OpenAI requests through `/generate` (`src/openai/`) only
once its render parity holds. Two more fixtures then cover the rest of Python's
OpenAI layer:
- `tests/fixtures/reasoning_parity/<parser>.json`, from
  `tests/scripts/generate_reasoning_parity.py`: SGLang's `ReasoningParser` on
  chunked outputs. A parser is served once `src/think/models/` ports it.
- `tests/fixtures/tool_parity/<parser>.json`, from
  `tests/scripts/generate_tool_parity.py`: SGLang's `FunctionCallParser` on
  chunked outputs, replayed by the test in `src/tool_call/models/mod.rs`. A tool
  parser is served once `src/tool_call/models/` ports it.
- DeepSeek-V4 and V4.1 have neither: deepseek-recipe parses their output ids
  (`src/deepseek_output.rs`), as `serving_deepseek_recipe.py` does, and the
  openai fixture checks it.
- `tests/fixtures/openai_parity/<model-id>.json`, from
  `tests/scripts/generate_openai_parity.py --model <dir> --engine-url <engine>`:
  the `/generate` body `OpenAIServingChat` builds for each case, a live engine's
  output for it, and the response Python builds from that output. Launch the
  engine with the model's cookbook flags, including its parsers. Without the
  weights, mark cases `synthetic` and write the engine output by hand, as GLM-5.3's
  fixture does.

## Pitfalls

- Dynamo version bumps change rendering silently: rerun every fixture after bumping
  `dynamo-renderer` or `dynamo-tokenizers`.
- `/generate` accepts only the API's sampling fields (`proto/sglang/api/v1/sampling.proto`).
  A field Python sets in-process, such as glm47's `ebnf_full_assistant`, cannot be
  sent, so such requests stay on the engine's route. Fixtures don't show this; a
  live engine does.
- Python mutates the request before rendering (`_validate_request` rewrites tool
  schemas), so fixture generators drive the server's own entry points.
- Env vars (`SGLANG_DEFAULT_THINKING`, `SGLANG_DSV4_REASONING_EFFORT`,
  `SGLANG_DSV41_REASONING_EFFORT`) are read per request, as in Python. The
  generator pins them and `tests/parity.rs` clears them, so fixtures do not
  depend on the machine.
- Typed hosts (the renderer's `OAIChatLikeRequest` path) cannot carry every field,
  such as `task` and message-level `tools`. Parity is defined on `render_request`;
  report host-adapter gaps separately rather than bending the model code.
- Keep model code in its own file: no model-specific branches in `render/mod.rs`
  beyond the dispatch arm.
