# SGLang processor

A thin wrapper over Dynamo's frontend crates (`dynamo-renderer`,
`dynamo-tokenizers`, `dynamo-parsers`, `dynamo-multimodal`), shared by SGLang's
Rust hosts.

**Rule.** Each feature calls Dynamo directly. SGLang code exists only where
Dynamo differs from SGLang's Python serving behavior, or lacks a model; that
code names the Python source it mirrors. Hosts own request types, sampling,
validation, transport and runtime.

Hosts use the re-exported `dynamo_protocols`, `dynamo_renderer`,
`dynamo_tokenizers` and `dynamo_multimodal` so their Dynamo versions match the
processor's.

The `render`, `tokenizer`, `parser`, `mm` and `openai` features (`render`,
`tokenizer`, `parser`, `mm` are default) gate each component and its Dynamo
crate, so a host that only renders and tokenizes skips `dynamo-parsers`, and
an OpenAI-only build can compile `chat_protocol` + `openai` with `--no-default-features --features openai`.

```text
src/
  model_files.rs   find files in a model dir or the HF cache
  chat_protocol.rs shared chat/tokenize protocol validation, media parts, and Pydantic scalars
  tokenizer/       encode prompts (including PreparedChat::encode)
  render/          chat request -> prompt (PreparedChat, ValidatedChat, ValidatedTokenizeChat, JinjaTemplate)
    models/        model-specific SGLang code
    legacy/        conversation.py templates
  mm/              image bytes + prompt ids -> model inputs
  parser/          engine output -> chat events
  beam_format.rs   Beam-1.0 XML tool/channel format, coercion, and stop settlement
  deepseek_output.rs  DeepSeek-V4 / V4.1 output ids -> reasoning, content, tool calls
  openai/          OpenAI requests over /generate
```

## model_files

```rust
resolve_model_file(path, revision, filename) -> Option<String>
resolve_tokenizer_file(path, revision) -> Option<String>
```

SGLang-only, because Dynamo has no file discovery. `path` is a file, a model
directory, or an HF repo id that is read from the local HF cache without
network access. Tokenizer discovery prefers `tiktoken.model` / `*.tiktoken`
when `tokenizer_config.json` names a tiktoken class, then falls back to
`tokenizer.json`.

## tokenizer

```rust
load_tokenizer(path, revision, add_special_tokens) -> Result<dynamo_tokenizers::Tokenizer, String>
DynamoTokenizer::load(path, revision) -> Result<DynamoTokenizer, String>
DynamoTokenizer::new(without_specials, with_specials)
trait TextTokenizer { encode(text, add_special_tokens), encode_segments(segments, add_special_tokens), encode_chat(segments, continuation), encode_chat_with_special_tokens(segments, continuation, add_special_tokens) }
```

`load_tokenizer` calls Dynamo's `Tokenizer::from_file_with_options`.
`DynamoTokenizer::load_with_backend` can use fastokens over a Hugging Face
tokenizer JSON for encoding, including its BOS/EOS post-processor. It uses
Hugging Face's effective added vocabulary for both encoders. Decoding stays
on Hugging Face, which also handles unsupported tokenizers or inputs. A
checkpoint resolved to a tiktoken file uses its native tiktoken backend.

`DynamoTokenizer::load` also reads `tokenizer_config.json`. For the classes whose
`add_bos_token` Python's `_fix_v5_add_bos_eos_token` restores (Llama, CodeLlama,
Gemma, Cohere; a missing flag means true), an encode with specials is the BOS
plus the encode without them, whatever `tokenizer.json`'s post-processor adds.

## chat_protocol

```rust
MEDIA_PART_TYPES: &[&str]
is_media_part_type(kind) -> bool
has_media_parts(&messages) -> bool
parse_chat_input_ids(&value) -> Result<Option<Vec<i64>>, String>         // render
normalize_tokenize_chat_options(&mut body) -> Result<(), String>         // render
pydantic_bool(&value) -> Result<bool, String>                            // render
```

Shared request-schema helpers mirroring `entrypoints/openai/protocol.py` for
both `render` and `openai`: media part detection (`image_url`, `input_image`,
`video_url`, `audio_url`, `input_audio`, `file`), message and assistant
`thinking`/`reasoning` content-part validation, `input_ids` coercion, tokenize
chat option normalization (including `response_format` JSON schema and
`structural_tag` checks), and Pydantic lax scalar coercion (`pydantic_bool`).

## render

```rust
select_chat_formatter(&ChatFormatterOptions) -> (Option<ChatFormatter>, Option<String>)
load_chat_formatter(tokenizer_config, model_path, model_type, chat_template) -> Result<ChatFormatter, TemplateError>
ChatFormatter::from_tokenizer_config_with_options(config, model_type, hf_chat_template_name) -> Result<ChatFormatter, TemplateError>
ChatFormatter::render_prompt(&dyn OAIChatLikeRequest) -> Result<RenderedPrompt, TemplateError>
ChatFormatter::render_request(serde_json::Value, &default_kwargs) -> Result<(RenderedPrompt, String), TemplateError>  // generic HF Jinja (`JinjaTemplate`), Beam, DeepSeek-V4, V4.1, GLM-5.3, Kimi K3, Kimi K3.1, Legacy, MiniMax-M3, Qwen3.8, StepFun
ChatFormatter::render_request_with(&Value, &default_kwargs, ChatPrepareOptions) -> Result<(RenderedPrompt, String), TemplateError>
ChatFormatter::render_request_with_media(serde_json::Value, &default_kwargs) -> Result<MediaPrompt, TemplateError>  // GLM-5.3, MiniMax-M3
ChatFormatter::render_request_with_media_with(&Value, &default_kwargs, ChatPrepareOptions) -> Result<MediaPrompt, TemplateError>  // GLM-5.3, MiniMax-M3
ChatFormatter::media_placeholders() -> MediaPlaceholders  // MiniMax-M3
ChatFormatter::render_template(&CreateChatCompletionRequest, &TemplateArgs) -> Result<(RenderedPrompt, String), TemplateError>
ChatFormatter::prepare_chat(&Value, &default_kwargs) -> Result<PreparedChat, TemplateError>
ChatFormatter::prepare_chat_with(&Value, &default_kwargs, ChatPrepareOptions) -> Result<PreparedChat, TemplateError>
ChatFormatter::prepare_chat_compat(&CreateChatCompletionRequest, &Value, &default_kwargs) -> Result<PreparedChat, TemplateError>
ChatFormatter::prepare_chat_format(&Value, &default_kwargs, add_generation_prompt, add_special_tokens, ChatPrepareOptions) -> Result<PreparedChat, TemplateError>
ChatFormatter::prepare_chat_format_compat(&CreateChatCompletionRequest, &Value, &default_kwargs, add_generation_prompt, add_special_tokens) -> Result<PreparedChat, TemplateError>
ChatFormatter::validate_chat_input(&Value, &default_kwargs, ChatPrepareOptions) -> Result<Vec<Value>, TemplateError>
ChatFormatter::validate_chat_format(&Value, &default_kwargs, add_generation_prompt, ChatPrepareOptions) -> Result<(), TemplateError>
ChatFormatter::validate_pretokenized_chat(Option<&ChatFormatter>, &Value, model_type, &default_kwargs) -> Result<(), TemplateError>
ChatFormatter::normalize_tokenize_effort(&mut Value) -> Result<(), TemplateError>
ChatFormatter::validate_chat_effort(&Value) -> Result<(), TemplateError>
ChatFormatter::validate_metadata_flags(&Value) -> Result<(), TemplateError>
ChatFormatter::allows_compat_fallback() -> bool
ChatFormatter::supports_openai_lowering() -> bool
ChatFormatter::encode_chat_request(&Value, &default_kwargs, &dyn TextTokenizer) -> Result<Vec<i32>, TemplateError>
ChatFormatter::encode_chat_request_with(&Value, &default_kwargs, &dyn TextTokenizer, ChatPrepareOptions) -> Result<Vec<i32>, TemplateError>
TemplateArgs::new(&Value, &default_kwargs) -> TemplateArgs
ValidatedChat::{with_tools, body, prepare}
ValidatedTokenizeChat::{new, body, prepare, prepare_compat}
PreparedChat::{new, into_text, encode(&dyn TextTokenizer)}
ChatFormatter::deepseek_v4(v41, tokenizer_json) -> Result<ChatFormatter, String>
ChatFormatter::kimi_k3_for(model_type, model_source) -> ChatFormatter  // selects `ChatFormatter::KimiK3` or `ChatFormatter::KimiK31`
ChatFormatter::encode_request(serde_json::Value, &default_kwargs) -> Option<Result<Vec<u32>, TemplateError>>  // DeepSeek-V4, V4.1
ChatFormatter::encode_multimodal_request(serde_json::Value, &default_kwargs) -> Option<Result<EncodedPrompt, TemplateError>>  // DeepSeek-V4, V4.1
ChatFormatter::encode_multimodal_request_with(&Value, &default_kwargs, ChatPrepareOptions) -> Option<Result<EncodedPrompt, TemplateError>>  // DeepSeek-V4, V4.1
ChatFormatter::adds_special_tokens_on_encode() -> bool
ChatFormatter::resolve_thinking(&mut kwargs, tools_enabled, named_tool_choice) -> Option<bool>
ChatFormatter::stop_strs() -> Option<OneOrMany<String>>
ChatFormatter::{is_unverified_native, owns_tokenizer, is_minimax_m31}() -> bool
ChatFormatter::forwarding_scope() -> ChatForwardingScope
ChatFormatter::compatible_with_parsers(reasoning_parser, tool_call_parser, has_prompt_affixes) -> bool
ChatPrepareOptions { allow_unverified_schema_regex: bool }
kimi_k3_chunks(segments) -> Vec<EncodeSegment>  // feature = "render" + "tokenizer"
requested_effort(&body) -> Option<&Value>
requested_thinking(&body) -> Option<bool>
extract_images(&messages) -> Result<Vec<String>, String>
extract_videos(&messages) -> Result<Vec<String>, String>
has_image_parts(&messages) -> bool
```

`select_chat_formatter` (`selection.rs`) is the full checkpoint resolver: it picks
a formatter from `config.json`, checkpoint template files (`chat_template.jinja`,
`additional_chat_templates/<stem>.jinja`, and `chat_template.json`),
`ChatFormatterOptions::tool_call_parser`,
`ChatFormatterOptions::reasoning_parser`, and
`ChatFormatterOptions::hf_chat_template_name`. `reasoning_parser` configures
response-template continuation checks (`beam` / `response_template`) on Jinja
and compat formatters and fail-closed `NeedsRenderFallback` declines on legacy
conversation formatters. In contrast, `load_chat_formatter`
(`loader.rs`) is the lower-level single-file loader over a `tokenizer_config.json`
path without checkpoint directory discovery, `hf_chat_template_name`,
`tool_call_parser`, `reasoning_parser`, or native encoder dispatch (though it
still attaches `ModelReasoningHooks` from `model_type` to both `JinjaTemplate`
and `LegacyFormatter`).

Selection precedence mirrors Python's `TemplateManager` and
`chat_encoding.resolve_chat_encoding_spec`:
1. An explicit non-empty `hf_chat_template_name` miss or broken `--chat-template`
   path fails loudly rather than falling through to native or parser overrides.
2. A legacy `ChatFormatterOptions::chat_template` override (built-in name or
   legacy JSON) or a model-path-inferred legacy template skips native and parser
   overrides, whereas a valid `.jinja` or HF-JSON override preserves
   `tool_call_parser` and native selection.
3. `ChatFormatterOptions::tool_call_parser` selects or overrides native encoders:
   `"deepseekv41"` and `"deepseekv4"` select DeepSeek-V4.1 / V4 and require the
   checkpoint's fast `tokenizer.json` with DeepSeek's recipe special tokens in its
   added vocabulary (failing startup when the fast tokenizer is missing or lacks
   required tokens; config-selected DeepSeek-V4 / V4.1 checkpoints with a loaded
   tokenizer validate the same recipe tokens); `"deepseekv32"` selects Dynamo's
   native DeepSeek-V3.2 compat formatter (`ChatFormatter::HuggingFace { mode: HuggingFaceMode::EncodingSpec, .. }`,
   declining `render_request`); `"kimi_k3"` selects `ChatFormatter::KimiK3`, or downgrades
   to `ChatFormatter::HuggingFace { mode: HuggingFaceMode::EncodingSpec, .. }` (declining `render_request` while
   preserving content-format, tool-flattening, and response-template-parser flags) on a
   non-Kimi checkpoint that ships its own HF Jinja template.
4. Otherwise `config.json` identity (`DeepseekV41`, `DeepseekV4`, `KimiK3`,
   `Inkling` / `INKLING2_ARCHS`), checkpoint Jinja templates, and template-less
   native fallbacks (`DeepseekV3` / Dynamo native formatters) apply in order.

| Model | Formatter |
|---|---|
| Beam (Beam-1.0) | `models/beam.rs` on the checkpoint's Jinja template, picked by the template |
| DeepSeek V4, V4.1 | `models/deepseek_v4.rs` on deepseek-recipe |
| GLM-5.3, GLM-5.3-Flash | `models/glm53.rs` on the checkpoint's Jinja template, picked by the template |
| Kimi K3 | `models/kimi_k3.rs` on Dynamo's K3 formatter |
| MiniMax-M3, MiniMax-M3.1-Flash | `models/minimax_m3.rs` on the checkpoint's Jinja template, picked by `model_type` (`minimax_m3_vl`), or by the template without a `config.json` |
| Qwen3.8 (Max, 27B, Flash-Next) | `models/qwen38.rs` on the checkpoint's Jinja template, picked by the template |
| Step-3.5-Flash, Step-3.7-Flash, Step-5-Preview | `models/step3p5.rs` on the checkpoint's Jinja template, picked by the template |
| DeepSeek V3.2, Inkling, other Dynamo native models | Dynamo native formatter (`ChatFormatter::HuggingFace { mode: HuggingFaceMode::EncodingSpec, .. }`), with SGLang's thinking defaults |
| Other HuggingFace Jinja templates | `JinjaTemplate` inside `ChatFormatter::HuggingFace { mode: HuggingFaceMode::Strict(_), .. }` |
| Legacy / built-in conversation templates | `LegacyFormatter` via `load_chat_formatter` / `select_chat_formatter` |

`load_chat_formatter` (`loader.rs`) follows Python's `template_manager.py`
order: a built-in name first; with no `--chat-template`, a legacy template
inferred from the model path, then the tokenizer config's Jinja template; with a
`--chat-template` file (`.jinja` or JSON), that file. When invoked via
`select_chat_formatter`, checkpoint template files (`chat_template.jinja` as
`"default"` and sorted `additional_chat_templates/<stem>.jinja`, with
`additional_chat_templates/default.jinja` overwriting root `chat_template.jinja`)
replace `tokenizer_config.json`'s embedded `chat_template`, matching
Transformers' single-string vs named-dict semantics for `hf_chat_template_name`
(a lone `"default"` file acts as a single unnamed string and ignores
`hf_chat_template_name`; non-default `additional_chat_templates/*.jinja` files
form a named map that completely replaces any embedded dict so shadowed names
are not exposed, failing loudly when a requested name is absent). On a missing
template, the error string is returned so the host can report it per request.
Legacy conversation templates encode whole prompts with `add_special_tokens=true`
via `TextTokenizer::encode_chat_with_special_tokens` and
`ChatFormatter::adds_special_tokens_on_encode` (prepending `restored_bos` when
applicable).

`render_prompt` is pass-through to `OAIPromptFormatter::render_prompt` for
native formatters. It keeps Dynamo's segments so Kimi K3 can encode with
`encode_segments`. Jinja templates render to one string, since SGLang tokenizes
the rendered prompt whole: a control-token spelling in request text encodes as
that control token, Harmony templates included.
`render_request` (along with the multimodal entry points
`render_request_with_media` and `encode_multimodal_request`) takes the SGLang
request body, validates effective tool declarations, `tool_choice`, and Draft
2020-12 tool `parameters` schemas (declining `pattern`/`patternProperties`
regex keywords to Python unless `allow_unverified_schema_regex` is set), and
dispatches to DeepSeek-V4/V4.1, generic HuggingFace Jinja (`JinjaTemplate`),
GLM-5.3, Kimi K3, Legacy, MiniMax-M3, Qwen3.8, Beam, and StepFun.
`prepare_chat` / `prepare_chat_with` / `prepare_chat_format` additionally run
full chat-field validation (including SGLang roles, media content parts,
`chat_template_kwargs`, metadata flags, effort, `continue_final_message`, and
configurable `ChatPrepareOptions::allow_unverified_schema_regex`) and return
a `PreparedChat` carrying the rendered prompt, continuation, pre-encoded IDs,
chunking mode, and `add_special_tokens` for `PreparedChat::encode`.
`ValidatedChat` and `ValidatedTokenizeChat` let hosts validate messages and tools
once before extracting sampling options or admitting caller-supplied `input_ids`
(with `ChatFormatter::validate_pretokenized_chat` checking model-specific rules
when supplied IDs skip rendering). It returns the continuation prefix separately,
since SGLang tokenizes it on its own. `default_kwargs` are the server's
`--default-chat-template-kwargs`, which apply after the request's own kwargs
(preserving explicit non-null `chat_template_kwargs.reasoning_effort` over server
defaults while letting server defaults override top-level `reasoning_effort` and
backfill unset effort, matching `serving_chat.py`).
On a DeepSeek formatter, `render_prompt` rebuilds the body from the trait; on
Kimi K3 it keeps Dynamo's request semantics, which typed hosts rely on.
DeepSeek prompts are segmented at their special tokens, and `encode_request`
encodes them with the checkpoint's `tokenizer.json`, plain text without the
added vocabulary, as SGLang's recipe path does; `deepseek_v4` lets a host that
fetches model files itself, such as sgl-router, build the formatter with that
file. `requested_effort` and
`requested_thinking` (`reasoning.rs`) port `protocol.py`'s `reasoning` handling
once, for the renderer, `TemplateArgs`, DeepSeek-V4/V4.1, and OpenAI lowering
alike, normalizing `"off"` to `"none"` and validating tiers and `[0, 0.99]`
numeric efforts (`ChatFormatter::normalize_tokenize_effort`,
`ChatFormatter::validate_chat_effort`, and `ChatFormatter::validate_metadata_flags`
expose the same front-door validators to hosts). Generic `JinjaTemplate`
rendering folds assistant `thinking`/`reasoning` content parts into
`reasoning_content` (including empty strings via `Option<String>`), rejects
malformed or non-assistant thinking parts with 400 (`TemplateError::Renderer`),
declines tokenization kwargs (`TokenizationKwargMode::Decline`) and
`-0`/Python-divergent floats, and applies narrow model hooks
(`ModelReasoningHooks`) for `minimax_m3_vl`, `gpt_oss`, and `gigachat4`.
Explicit model renderers decline assistant `thinking`/`reasoning` content parts
with `TemplateError::NeedsRenderFallback` so thinking history is never silently
dropped. The SGLang additions hook in as follows:

| Code | Mirrors | Hook |
|---|---|---|
| `thinking.rs`, `thinking/default_filters.rs` | `parser/template_detection.py` | Reads the Jinja template's thinking toggle and its default (`detect_reasoning_mode`, `preprocess_hf_jinja`, and AST-based guarded default-assignment inspection); `resolve_thinking` writes that default into the kwargs before rendering. |
| `template.rs` | `entrypoints/openai/serving_chat.py`, `parser/jinja_template_utils.py` | Strict generic HuggingFace Jinja rendering (`JinjaTemplate`), shared `TemplateArgs` and `template_reasoning_args`, folded assistant thinking parts, and legacy reasoning prefix checks. |
| `legacy/` | `parser/conversation.py` | Replaces Dynamo: a native port of `Conversation.get_prompt()`, built-in templates, model-path inference, and fail-closed `NeedsRenderFallback` when a legacy template is paired with `--reasoning-parser`. |
| `models/beam.rs` | `entrypoints/openai/serving_chat.py`, `parser/beam.py`, `parser/response_template.py`, `parser/template_detection.py` (`_is_beam`), `function_call/beam_detector.py` | Picked by the template (`<|channel|>` + `<rfl:parameter`). Validates `tool_choice`, `reasoning_effort`, and `chat_template_kwargs`, preserves Beam-1.0 messages (including `root` and `latest_reminder` roles, name-only tool results, and parsed tool arguments), and renders with Dynamo's Jinja formatter. Media, `-0` or >64-bit integer literals in tool arguments or schemas, tool arguments nested beyond serde_json's recursion limit, and `bos_token`/`eos_token`/`unk_token` kwargs are left to the engine. |
| `models/deepseek_v4.rs` | `entrypoints/openai/serving_deepseek_recipe.py`, `parser/deepseek_recipe_renderer.py` | Replaces the OAI formatter. It applies SGLang's request semantics (thinking, request and default effort, the env effort, V4.1 numeric budgets, the final assistant turn, `task`, the handler's tool dumps) around deepseek-recipe's Chat Completions conversion and V4 / V4.1 encodings. Media is left to the engine. |
| `models/pydantic_dump.rs` | `protocol.py`, `serving_chat.py` (`_validate_request`) | Shared Draft 2020-12 tool `parameters` schema validation (declining `pattern`/`patternProperties` regexes to Python unless allowed), `tool_choice` and declaration checks, and the message (`engine_message`), tool-call, and `Tool.model_dump()` dumps shared across `TemplateArgs` and explicit model renderers. |
| `models/schema_types.rs` | `function_call/utils.py` (`normalize_json_schema_types`) | Normalizes DB/ORM tool JSON Schema `type` aliases (e.g. `varchar`, `Int32`, `bool`, `list[str]`). |
| `models/template_context.rs` | `serving_chat.py` (`_apply_jinja_template`) | Shared Jinja kwargs validation (`TokenizationKwargMode`, `validate_jinja_kwargs`, `prepare_model_jinja_args`), tool dumps (`template_tools`), text/number checks (`decline_unrepresentable_numbers`, `has_negative_zero_or_huge_int_float`, `prints_unlike_python`), `render_model_jinja`, and `preserve_messages` / `preserve_jinja_context` so Dynamo's rewrites never reach preserved templates; `models/mod.rs` also hosts narrow `ModelReasoningHooks`. |
| `models/glm53.rs` | `serving_chat.py` (`_process_messages`, `_apply_jinja_template`), `template_detection.py` | Picked by the template (`_is_glm53`). Builds the template context SGLang builds (message and tool dumps, parsed tool arguments, kwargs over the effort, server defaults), then renders it with Dynamo's Jinja formatter, text parts concatenated as the template does. Media, a `chat_template` kwarg, and `-0` or >64-bit integer literals are left to the engine. |
| `models/hunyuan.rs` | `parser/hunyuan_reasoning.py` | Normalizes Hunyuan `reasoning_effort` (`none`/`no_think` -> `no_think`, `medium`/`high`/`xhigh`/`max`/default -> `high`, declining `minimal`/`low` to Python rather than parsing template ASTs) when `--reasoning-parser hunyuan` pairs with a Hunyuan effort template. |
| `models/nemotron.rs` | `parser/template_detection.py` (`nemotron_3_super_low_effort`) | Injects `low_effort: true` when `reasoning_effort == "low"` on Nemotron-3 effort templates. |
| `models/kimi_k25.rs` | the Kimi K2.5 checkpoint's tool encoder | Adds `tools_ts_str` (TypeScript tool declarations) to the kwargs before the Jinja render. |
| `models/kimi_k3.rs` | `serving_chat.py` (`_prepare_kimi_k3_messages`, `_encode_messages`), the checkpoint's `encoding_k3.py` | Replaces the OAI formatter's request handling for `ChatFormatter::KimiK3` and `ChatFormatter::KimiK31` (`emit_default_thinking_effort: false` when `thinking_effort` is explicitly `null`). It prepares the messages, tools, thinking effort, `tool_choice`, and `response_format` as SGLang does, then calls Dynamo's `KimiK3Formatter`. Tokenizer kwargs (`truncation`, `max_length`, `padding`, `return_tensors`) and shapes Dynamo renders differently are left to the engine. |
| `models/minimax_m3.rs` | `serving_chat.py` (`_validate_minimax_m3_request`, `_normalize_minimax_m3_request`, `_canonicalize_tool_message_order`, `_apply_jinja_template`), `template_detection.py` | Picked by `model_type == "minimax_m3_vl"` (`is_minimax_m3`), or by the template (`_is_minimax_m3`) without a `config.json`, for M3 and M3.1. Rejects what SGLang's M3 contract rejects (the `thinking` type, a `reasoning_effort` outside low/medium/high/xhigh/max, a `root` message not first, unanswered or unmatched tool calls), maps `thinking` onto `thinking_mode` and settles the effort before and after the server defaults, sorts tool results into tool-call order, preserves `tool_reference` parts in tool results, and renders with Dynamo's Jinja formatter. `render_request_with_media` also renders `image_url` parts, each as the template's `]<]image[>[`, and returns them as `MediaRef` items in placeholder order after the tool-result sort, as Python collects `image_data`; it declines image parts under a string content format, beside a `tool_reference` part or before a continued final message, and a prompt whose placeholder count differs from the image count. Other media, non-tool turns containing only `tool_reference` parts or non-empty parts lists containing only empty text, `-0` or >64-bit integer literals, tool arguments nested beyond serde_json's recursion limit, and a `chat_template` kwarg are left to the engine. |
| `models/qwen38.rs` | `serving_chat.py` (`_process_messages`, `_apply_jinja_template`), `jinja_template_utils.py` | Picked by the template. Builds the template context SGLang builds (message, tool and tool-call dumps, content as the template's content format takes it, kwargs over the effort, server defaults), then renders it with Dynamo's Jinja formatter. A later system turn fails as the template makes it fail, where Dynamo would demote it. Media, a `chat_template` kwarg, and `-0` or >64-bit integer literals are left to the engine. |
| `models/step3p5.rs` | `serving_chat.py` (`_validate_request`, `_process_messages`, `_apply_jinja_template`), `protocol.py` (`ReasoningEffortType`), `jinja_template_utils.py` | Picked by the template (its `tool_response` turn, `<im_patch>` and Qwen3-Coder tool-call tags), for Step-3.5-Flash, Step-3.7-Flash and Step-5-Preview. Rejects what SGLang rejects before rendering (empty messages, a `tool_choice` naming no tool, invalid or non-object tool arguments, an effort outside the tiers and [0, 0.99], kwargs `apply_chat_template` takes itself, the request's own `chat_template`), reads a numeric-string effort as the float pydantic makes it, builds the template context SGLang builds (message, tool and tool-call dumps, content as the template's content format takes it, kwargs over the effort, server defaults) and renders it with Dynamo's Jinja formatter, which prints argument scalars and floats as Python does. Media, `-0` or >64-bit integers in tool arguments or schemas, tool arguments nested beyond serde_json's recursion limit, a server-default `chat_template` kwarg, and `bos_token`, `eos_token` or `unk_token` kwargs (Dynamo's own win over them) are left to the engine. |

`extract_images` (`media.rs`) lists a chat's image sources (`image_url` and
`input_image` parts) in message then part order, any role, as Python's
`process_content_for_template_format` collects `image_data`, so a host can hand
them to `mm` in the order the rendered placeholders appear (`has_image_parts`
checks whether any such image part is present). MiniMax-M3 sorts tool
results before it collects them, so take its media from
`render_request_with_media` instead: it returns a `MediaPrompt` carrying the
rendered prompt, continuation prefix, `MediaRef` items (`kind`, `source`, and
request-level `options` such as `max_long_side_pixel`) in placeholder order, and
the formatter's `MediaPlaceholders` (also queryable without a request via
`media_placeholders`).

`stop_strs` returns the legacy template's stop strings; Jinja and native
formatters have none, as in Python.

MiniMax template overrides retain the checkpoint's request rules, but
`content_format.rs` detects the replacement template's content format as Python
does. String templates receive text parts joined with spaces; OpenAI-format
templates receive the individual parts. The renderer restores these prepared
messages in the template context so Dynamo cannot flatten or wrap them again.
Unknown content formats and non-empty parts lists containing only empty text
retain the host fallback.

**Parity.** Each `tests/fixtures/parity/<model>.json` holds requests that
SGLang's Python serving path rendered and tokenized, written by
`tests/scripts/generate_parity.py`. `tests/parity.rs` checks every fixture. To
add a model, follow the
[`processor-model-parity`](../../.agents/skills/processor-model-parity/SKILL.md)
skill.
`legacy-bos.json` includes an offline tokenizer (`tests/fixtures/tiny-chat/`)
and full expected IDs; `shared-jinja.json` and `qwen3.5-9b.json` cover generic
strict `JinjaTemplate` validation and rendering; pinned Kimi K3 and Qwen3.5
cases additionally exercise real checkpoint tokenizers
(`tests/scripts/cache_chat_tokenizers.sh`).
`tests/fixtures/selection_parity.json` (generated by
`tests/scripts/generate_selection_parity.py`, verified by
`tests/selection_parity.rs`) records Python prompts and token IDs for checkpoint
template discovery layouts, `--hf-chat-template-name`, and `tool_call_parser`
overrides (`deepseekv4` and `kimi_k3`). Regenerate it from `rust/sglang-processor`
in a SGLang Python environment with `sgl-deepseek-recipe` installed and
`moonshotai/Kimi-K3` cached at its pinned revision:

```sh
rust/sglang-processor/tests/scripts/cache_chat_tokenizers.sh
cd rust/sglang-processor
PYTHONPATH="$REPO/python" HF_HUB_CACHE=<hub cache> HF_HUB_OFFLINE=1 \
    python tests/scripts/generate_selection_parity.py
```

To reproduce the required CPU checks:

```sh
rust/sglang-processor/tests/scripts/cache_chat_tokenizers.sh
rust/sglang-processor/tests/scripts/cache_deepseek_files.sh
SGLANG_TEST_REQUIRE_TOKENIZERS=1 cargo test --locked --manifest-path rust/Cargo.toml -p sglang-processor --all-features --test parity --test selection_parity --test prepared_chat --test reasoning_parity
```

MiniMax cases can additionally carry `chat_template` to exercise a server-side
template override with the same checkpoint tokenizer, and `with_images` to render
on a multimodal server through `render_request_with_media`, checking the image
sources too.

## mm

```rust
MmProcessor::from_spec(ProcessorSpec, Option<VideoSampling>) -> Result<MmProcessor, ProcessorError>
MmProcessor::process(input_ids, images: &[&[u8]]) -> Result<MmOutput, ProcessorError>
MmProcessor::process_media(input_ids, images, videos: &[MmVideo], text: &dyn TextEncoder) -> Result<MmOutput, ProcessorError>
MmProcessor::process_decoded(input_ids, items: Vec<MmDecoded>, text: &dyn TextEncoder) -> Result<MmOutput, ProcessorError>
```

`process_media` adds videos (`mm/video.rs`, the frame rules of Python's
`qwen_vl_media_processing.py`) and returns images, then videos, as Python's `mm_items`.

`process_decoded` is the same request path after decode, for media a caller
already holds decoded (`DecodedMedia` plus a source hash). `process_media`
decodes into it, so both share the model's processing, prompt expansion and
positions. Video frames are used as given: SGLang's frame sampling and
pre-resize run only on encoded video.

`from_spec` builds Dynamo's family processor from a spec SGLang resolved from
the model's loaded HF processor (`rust_server/multimodal.py::RustMmProcessor.resolve_spec`,
which applies `--image-processor-backend` and `--mm-process-config`). An error
means Dynamo cannot serve that spec, and the host should refuse to start.

`process` (`mod.rs`) is Dynamo's pipeline in order: the content hash of the
encoded bytes, `decode_rgb`, `process_item`, `layout`, `apply_layout` and
`positions`. It returns the placeholder-expanded ids, one feature tensor and its
named aux tensors per image, the inclusive item offsets, and the positions. It
takes prompt ids, not text, and it fetches nothing: tokenizing, fetching and the
prompt length ceiling stay with the host. Dynamo is built without its `parallel`
and `fetch` features, so `process` spawns no threads
(`tests/mm_single_thread.rs`).

Families: Qwen-VL (Qwen2-VL, Qwen2.5-VL, Qwen3-VL (+MoE), Qwen3.5 (+MoE)).
The only SGLang step is in `mod.rs`, mirroring `utils/common.py::_load_image`:
decode without an EXIF transpose, under PIL's decompression-bomb limit.

To add a family, Dynamo implements its `process_item` and `ProcessorSpec` arm,
SGLang's Python gate resolves its spec, and a parity fixture checks it.

**Parity.** Each `tests/fixtures/mm_parity/<model>.json` holds cases that
SGLang's Python CPU path processed, each with the spec SGLang's gate resolved
for it, written by
`tests/scripts/generate_mm_parity.py`: PIL decode and the image processor's CPU
kernels, under the recorded Pillow version. `tests/mm_parity.rs` checks the
expanded ids, offsets, grids, M-RoPE positions and feature bytes of every case,
over the images in `tests/fixtures/mm_parity/images/`.


### Experimental native audio validation

Native gRPC `Generate.audio_data` and the Rust HTTP generate route accept a
single 16 kHz mono PCM16 WAV up to 30 seconds on the opt-in Qwen3-ASR
profile. Use a unified single-node server with TP, PP, and DP all set to 1.
The native launch requires the supported Whisper extractor and tokenizer
markers, with no `--mm-process-config` or processor override. Provide a prompt
with exactly one audio start/pad/end span. The native profile does not fill in
an empty transcription prompt or accept already-expanded pad spans.
The shared Qwen3-ASR family in [`dynamo-multimodal` 0.2.27](https://docs.rs/crate/dynamo-multimodal/0.2.27)
owns feature extraction, token expansion and positions. SGLang uses its
`audio-decode` feature and the PCM16 WAV entry point. The accepted input
formats stay the same even though the dependency builds other codecs.
The worker hands the scheduler Python's padded `[1, 128, 3000]` f32 features
and `[1, 3000]` attention mask, including for short clips.

From `rust/`, run the processor and worker buffer tests on Linux CPU:

```sh
cargo test --locked -p sglang-processor --test qwen3_asr --test mm_parity
cargo test --locked -p sglang-server --lib native_audio
```

For a serving check, use an installed SGLang GPU environment and run from the
repository root. Download `Qwen/Qwen3-ASR-0.6B` at revision
`5eb144179a02acc5e5ba31e748d22b0cf3e303b0` into a writable local `$MODEL_DIR`.
This checkpoint ships the vocabulary and merges. Export the fast tokenizer
beside them for the Rust tokenizer loader:

```sh
python - "$MODEL_DIR" <<'PY'
from pathlib import Path
import sys
from transformers import AutoTokenizer

model = Path(sys.argv[1])
tokenizer = AutoTokenizer.from_pretrained(model, use_fast=True, local_files_only=True)
tokenizer.backend_tokenizer.save(str(model / "tokenizer.json"))
PY
PYTHONPATH="$PWD/python" SGLANG_RUST_SERVER=1 SGLANG_ENABLE_EXPERIMENTAL_RUST_AUDIO=1 \
  python -m sglang.launch_server --host 127.0.0.1 --port 30000 \
  --grpc-port 50051 --model-path "$MODEL_DIR"
```

In another shell, set `WAV` to a short speech sample that meets the input
restrictions and send the same prompt and bytes used for the Python baseline:

```sh
python - "$WAV" <<'PY' | grpcurl -plaintext -import-path proto \
  -proto sglang/api/v1/service.proto -d @ 127.0.0.1:50051 \
  sglang.api.v1.SglangService/Generate
import base64, json, pathlib, sys

audio = base64.b64encode(pathlib.Path(sys.argv[1]).read_bytes()).decode()
prompt = "<|im_start|>user\n<|audio_start|><|audio_pad|><|audio_end|><|im_end|>\n<|im_start|>assistant\n"
print(json.dumps({
    "text": {"one": prompt},
    "audioData": {"item": {"source": "data:audio/wav;base64," + audio}},
    "samplingParams": {"one": {"temperature": 0, "maxNewTokens": "64"}},
    "returnPromptTokenIds": True,
    "stream": False,
}))
PY
```

Record the terminal frame text, prompt IDs and generated IDs. Compare
with Python `/generate` on the same checkpoint and GPU, using flat JSON
(`text`, `audio_data`, and `sampling_params`). Also send one malformed WAV
and one prompt missing the audio placeholder. Both must fail without output.
Qualifying the numerical backend requires comparing features against the
checkpoint's Python `WhisperFeatureExtractor`, in addition to the serving check.
The [audio fixture](tests/fixtures/audio_parity/qwen3-asr-0.6b.audio.json)
records the Qwen3-ASR log-mel rounding difference and eight-clip calibration.
The test checks every float against both limits (max absolute error `1e-4`,
RMS `2e-6`). Token IDs, feature shape, mask, positions and offsets stay exact.

## parser

```rust
ChatResponseProcessor::new(tool_parser, reasoning_parser, tools, tool_choice, uses_tool_call_structural_tag, parallel_tool_calls, choices)
    .with_reasoning_state(thinking)
    .process_stream(Stream<DecodedChatEvent>) -> Stream<ChatEvent>
split_reasoning(reasoning_parser, &options, text, token_ids) -> (reasoning, normal)
ReasoningStreamSplitter::new(reasoning_parser, options).split(text, token_ids)
prompt_starts_in_reasoning(reasoning_parser, prompt) -> bool  // Dynamo-backed parsers (gemma4, qwen4, deepseek-v4, deepseek-v41, minimax-m3)
GEMMA4_REASONING_START: &str
tool_constraint(tool_parser, &dynamo_tool_choice(&tool_choice), &tools, parallel_tool_calls)
    -> Result<Option<ToolConstraint>, ProcessorError>
tool_call_stream(tool_parser, tool_choice, tools, uses_tool_call_structural_tag, Stream<chunk>) -> Stream<chunk>
parse_tool_calls(tool_parser, text, tools).await -> Result<(calls, normal), String>
dynamo_tool_parser_name(sglang_name) -> &str
```

`mod.rs` holds the events and the stream processor, `reasoning.rs` the
reasoning split, and `tools.rs` tool schemas, constraints and call deltas.
`src/think/models/` and `src/tool_call/models/` list the parser names SGLang
ports from Python because Dynamo's parsers split them differently; `src/think/`
is the port of SGLang's `BaseReasoningFormatDetector` they configure and
`src/tool_call/` of its `BaseFormatDetector`, both free of Dynamo so `openai`
needs no `parser` feature. `tests/reasoning_parity.rs` and the test in
`tool_call/models/mod.rs` check them against SGLang's `ReasoningParser` and
`FunctionCallParser`. To port another model, add `think/models/<model>.rs` or
`tool_call/models/<model>.rs` and its names in that `models/mod.rs`. A detector
that overrides the base splitting, as Kimi-K3's does, is its own `ThinkConfig`
variant. Tool detectors get the request's tools: Qwen3-Coder's types argument
values by their schemas. Kimi-K3's `auto` tool-call structural tag is in `openai/tag/kimi_k3.rs`;
`tests/fixtures/openai_parity/kimi-k3.json` checks it byte for byte.

Pass-through for parsing:
- Other reasoning parsers go through
  `ReasoningParserType::get_reasoning_parser_from_name` and
  `parse_reasoning_streaming_incremental`.
- Other tool parsers stream through synchronous `dynamo-parsers-v2` scanners
  (`glm47`, `qwen25`/`hermes`, `deepseekv4`, `kimi_k2`, `minimax-m2`,
  `minimax-m3`, `gemma4`, and the guided JSON tool arrays that `required`/named
  choices constrain); the legacy formats (`llama3`, `pythonic`, `mistral`,
  `harmony`) still go through v1's `apply_tool_calling_jail`. Decoded output is
  wrapped as OpenAI stream chunks only to feed the parser, then unwrapped into
  `ChatEvent`.

SGLang additions:
- **Parser names** from SGLang are mapped onto Dynamo's before construction,
  mirroring `parser/reasoning_parser.py` and
  `function_call/function_call_parser.py`.
- **`prompt_starts_in_reasoning`** inspects the rendered prompt for
  Dynamo-backed parsers whose opening marker can already appear in the prompt
  (`gemma4`, `qwen4`, `deepseek-v4`, `deepseek-v41`, `minimax-m3`); native
  `think/models/` parsers decide initial reasoning state from template kwargs
  via `ChatModel::request_thinking`.
- **Special tokens after a tool call** (qwen25 and glm47 terminators) are
  dropped.
- **`parallel_tool_calls=false`** keeps only the first call.
- **`tool_constraint`** turns `tool_choice` into the parser's structural tag,
  or a `json_schema` array of calls for `required` and named choices.

## openai

```rust
lower_completion(body, &headers, &settings, tokenizer) -> Result<(GenerateRequest, CompletionResponder), Unsupported>
lower_chat(body, &headers, &settings, &chat_model, render, tokenizer) -> Result<(GenerateRequest, ChatResponder), Unsupported>
lower_chat_value(&body, &headers, &settings, &chat_model, render, tokenizer) -> Result<(GenerateRequest, ChatResponder), Unsupported>
responder.unary(items) / responder.stream_data(item) -> OpenAI JSON or SSE events
// item is Result<GenerateResponse, GenerateStreamError>; unary accepts a Vec of items
responder.stream_end() // after the transport receives [DONE]
```

SGLang-only: Python's OpenAI layer (`entrypoints/openai/`) over the engine's
`/generate`, for hosts that send generation there. `lower_chat_value` borrows an
already-parsed `serde_json::Value` so hosts can reuse the body on decline. Lowering returns the shared `sglang_api_types::api::v1::GenerateRequest`,
which hosts serialize to JSON at the transport boundary. It represents the
`GenerateReqInput` SGLang's handler would build. The responder turns `/generate`
output into the response SGLang's handler would return. Anything not reproduced
exactly is `Unsupported`, and the host sends it to the engine's own route.
`tests/openai_parity.rs` replays fixtures recorded by
`tests/scripts/generate_openai_parity.py`, which runs SGLang's handler on the
`/generate` output of a live engine, or on hand-written (`synthetic`) output.
Chat splits reasoning with `think/`, and serves only the parser names
`think/models/` ports.

Without a tool-call parser, a `required` or named `tool_choice` is constrained
by the JSON-schema array `get_json_schema_constraint` builds
(`openai/chat/tools.rs`), and the model's array comes back as `content`,
as SGLang returns it without a parser. A forced call or strict tools are
constrained by an xgrammar model tag (over the formats in `openai/tag/mod.rs`):
`deepseek_v4` / `deepseek_v4_1` for DeepSeek-V4 and V4.1 under their own
encoding spec, reasoning parser and tool-call parser (`openai/tag/deepseek.rs`),
and `qwen_3_coder` for the `qwen3_coder` tool-call parser under a chat template
(`openai/tag/qwen3_coder.rs`). As in `serving_chat`, a reasoning parser's think
tokens are dropped from the tags' excludes, and a constrained call is parsed
as under `auto`. A tag the port does not reproduce is `Unsupported`: over tools
xgrammar reads as builtins (a `type` other than `function`, `parameters` that
are no object), for a named choice matching several tools, and over parameters
with `$ref`s into their root structure, which Python localizes. A forced call
or strict tools under any other tool-call parser or chat encoding spec, and
tool schemas with definitions nested below their root, are `Unsupported`. The
tags model only the engine's default `SGLANG_TOOL_STRICT_LEVEL`.

```rust
chat_model.deepseek_output(reasoning_parser, tool_call_parser)? // Option<&DeepSeekOutput>
    .for_request(&body, &default_kwargs, separate_reasoning, parse_tool_calls)? // DeepSeekOutputOptions
    .parser() // one per choice: .step(ids, finish) -> DeepSeekDelta
```

DeepSeek-V4 and V4.1 output is parsed by `deepseek_output.rs` instead, once a
DeepSeek parser is configured, as `serving_deepseek_recipe.py` does: the
engine's `output_ids` go through deepseek-recipe's `StreamProcessor`, which
recognizes `</think>` and the DSML tags by token id. It decodes with the
checkpoint tokenizer, which `ChatModel::for_formatter` attaches as
`ChatModel::deepseek`; without it the chat is `Unsupported`. The tests decode
with the tokenizers the fixtures pin, which
`tests/scripts/cache_deepseek_files.sh` caches.

## Host example

```rust
let (formatter, error) = select_chat_formatter(&ChatFormatterOptions {
    tokenizer_path,
    model_path,
    ..Default::default()
});
let formatter = formatter.ok_or_else(|| {
    HostError::Startup(error.unwrap_or_else(|| "no chat template".into()))
})?;
// `prepare_chat` returns `TemplateError` (`NeedsRenderFallback` -> engine fallback,
// `Renderer` -> HTTP 400); `encode` returns `ProcessorError`.
let prepared = formatter
    .prepare_chat(&request_body, &default_kwargs)
    .map_err(HostError::Template)?;
let prompt_ids: Vec<i32> = prepared.encode(&tokenizer).map_err(HostError::Tokenizer)?;
let events = ChatResponseProcessor::new(
    tool_parser,
    reasoning_parser,
    tools,
    tool_choice,
    uses_tool_call_structural_tag,
    parallel_tool_calls,
    choice_count,
)
.with_reasoning_state(reasoning_state)
.process_stream(decoded);
```

```sh
cargo test --manifest-path rust/Cargo.toml -p sglang-processor --locked
```
