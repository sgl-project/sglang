# SGLang processor

A thin wrapper over Dynamo's frontend crates (`dynamo-renderer`,
`dynamo-tokenizers`, `dynamo-parsers`, `dynamo-multimodal`), shared by SGLang's
Rust hosts.

**Rule.** Each feature calls Dynamo directly. SGLang code exists only where
Dynamo differs from SGLang's Python serving behavior, or lacks a model; that
code names the Python source it mirrors. Hosts own request types, sampling,
validation, transport and runtime.

Hosts use the re-exported `dynamo_protocols`, `dynamo_renderer`,
`dynamo_tokenizers`, `dynamo_parsers` and `dynamo_multimodal` so their Dynamo
versions match the processor's.

The `render`, `tokenizer`, `parser` and `mm` features (all default), plus the
opt-in `openai` feature, gate each component and its dependencies, so a host
that only renders and tokenizes skips `dynamo-parsers` and `sglang-api-types`.

```text
src/
  model_files.rs      find files in a model dir or the HF cache
  chat_protocol.rs    shared SGLang chat message/input validation helpers
  tokenizer/          encode prompts
  render/             chat request -> prompt
    models/           model-specific SGLang code
    legacy/           conversation.py templates
  mm/                 image bytes + prompt ids -> model inputs
  think/              Dynamo-free ports of SGLang reasoning detectors
  tool_call/          Dynamo-free ports of SGLang tool-call detectors
  parser/             engine output -> chat events
  beam_format.rs      Beam-1.0 XML tool/channel format, coercion, and stop settlement
  deepseek_output.rs  DeepSeek-V4 / V4.1 output ids -> reasoning, content, tool calls
  openai/             OpenAI requests over /generate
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
trait TextTokenizer { encode(text, add_special_tokens), encode_segments(segments, add_special_tokens), encode_chat(segments, continuation) }
```

Pass-through. `load_tokenizer` calls `Tokenizer::from_file_with_options`, and
`encode` / `encode_segments` call the Dynamo tokenizer. Dynamo fixes
`add_special_tokens` at load time, so `DynamoTokenizer` holds one handle per
setting and picks one per request.

## render

```rust
select_chat_formatter(&ChatFormatterOptions) -> (Option<ChatFormatter>, Option<String>)
load_chat_formatter(tokenizer_config, model_path, model_type, chat_template) -> Result<ChatFormatter, TemplateError>
ChatFormatter::prepare_chat(&body, &default_kwargs) -> Result<PreparedChat, TemplateError>
ChatFormatter::prepare_chat_with(&body, &default_kwargs, ChatPrepareOptions) -> Result<PreparedChat, TemplateError>
ChatFormatter::prepare_chat_format(body, &default_kwargs, add_generation_prompt, add_special_tokens, ChatPrepareOptions) -> Result<PreparedChat, TemplateError>
ChatFormatter::encode_chat_request(&body, &default_kwargs, &dyn TextTokenizer) -> Result<Vec<i32>, TemplateError>
ChatFormatter::encode_chat_request_with(&body, &default_kwargs, &dyn TextTokenizer, ChatPrepareOptions) -> Result<Vec<i32>, TemplateError>
ChatFormatter::validate_chat_input(&body, ChatPrepareOptions) -> Result<Vec<Value>, TemplateError>
ValidatedChat::with_tools(body, ChatPrepareOptions) -> Result<(ValidatedChat, Vec<Value>), TemplateError>
ValidatedTokenizeChat::new(body, ChatPrepareOptions) -> Result<ValidatedTokenizeChat, TemplateError>
ChatFormatter::allows_compat_fallback() -> bool
ChatFormatter::supports_openai_lowering() -> bool
ChatFormatter::render_prompt(&dyn OAIChatLikeRequest) -> Result<RenderedPrompt, TemplateError>
ChatFormatter::render_request(serde_json::Value, &default_kwargs) -> Result<(RenderedPrompt, String), TemplateError>
ChatFormatter::deepseek_v4(v41, tokenizer_json) -> Result<ChatFormatter, String>
ChatFormatter::encode_request(serde_json::Value, &default_kwargs) -> Option<Result<Vec<u32>, TemplateError>>  // DeepSeek-V4, V4.1
ChatFormatter::resolve_thinking(&mut kwargs, tools_enabled, named_tool_choice) -> Option<bool>
ChatFormatter::stop_strs() -> Option<OneOrMany<String>>
requested_effort(&body) -> Option<&Value>
requested_thinking(&body) -> Option<bool>
extract_images(&messages) -> Result<Vec<String>, String>
extract_videos(&messages) -> Result<Vec<String>, String>
```

`prepare_chat` prepares a text request with the selected formatter and deployment
defaults. Pass the result to `PreparedChat::encode` on the host's tokenizer
worker, or call `encode_chat_request` to render and encode synchronously.
Encoding preserves segment and assistant continuation boundaries and reuses
IDs produced by a native recipe. A host receiving
`TemplateError::NeedsRenderFallback` can pass the original request to its
existing handler. A standalone host without a Python fallback (such as the Rust
server) can pass `ChatPrepareOptions { allow_unverified_schema_regex: true }` to
`prepare_chat_with` / `prepare_chat_format` / `validate_chat_input` so
structural Draft 2020-12 tool schema validation still runs on every tool while
regex-bearing schemas continue locally without deferring to Python; the server
then uses `prepare_chat_compat` only when a template genuinely declines strict
rendering.

A string-format Jinja template receives text parts joined with spaces. An
OpenAI-format template receives the parts array. Checkpoint templates preserve
literal whitespace. The legacy conversation path encodes the whole prompt with
the tokenizer's normal special tokens. The ordinary Jinja path encodes a final
assistant continuation separately and removes one leading BOS from that suffix.

Generic Jinja preparation checks whether a template directly displays a bare
container (such as `{{ messages[0] }}`, a loop variable over `messages`, or a
container default kwarg) where MiniJinja's display syntax differs from Python's
`str(...)`, and returns `NeedsRenderFallback` in that case.

For text chats containing SGLang extended roles (`root`, `latest_reminder`) or
`developer` message-level `tools`, the shared processor preserves those fields
on the raw request path. Templates that fall back to typed compatibility
rendering (`prepare_chat_compat`) remain subject to `dynamo-protocols`' typed
message schema (which lacks `root`, `latest_reminder`, and `developer`-level
`tools`). Host-specific HTTP integration details for the Rust server live in
[`rust/sglang-server/README.md`](../sglang-server/README.md).

Tool-parameter schema validation runs locally in two passes using `jsonschema`
(Draft 2020-12). First, every tool's `parameters` schema is structurally
validated so an invalid schema on any tool always returns a 400 error. Second,
when `ChatPrepareOptions::allow_unverified_schema_regex` is `false` (the
default), any schema using JSON Schema regex keywords (`pattern` or
`patternProperties` in actual schema positions, ignoring ordinary property names
under `properties` or literals under `default`/`enum`/`const`/`examples`)
returns `NeedsRenderFallback` so a host with a Python worker can defer to
CPython's `re` semantics. Rendering and sampling receive the original pattern
spelling.

Host capability queries (`allows_compat_fallback`, `supports_openai_lowering`)
and `prompt_starts_in_reasoning` keep model-specific and parser-specific rules
inside `sglang-processor` rather than matching `ChatFormatter` variants in hosts.

`select_chat_formatter` resolves the legacy conversation template first.
Otherwise it accounts for the deployment's tool parser (including
`kimi_k3` and the DeepSeek recipes), model architecture and checkpoint files.
A request's template kwargs take priority over reasoning-derived values, then
server defaults. The chat and formatted `/v1/tokenize` endpoints each use their
own input validation and generation-prompt options.

| Model | Formatter |
|---|---|
| Beam (Beam-1.0) | `models/beam.rs` on the checkpoint's Jinja template, picked by the template |
| DeepSeek V4, V4.1 | `models/deepseek_v4.rs` on deepseek-recipe |
| GLM-5.3, GLM-5.3-Flash | `models/glm53.rs` on the checkpoint's Jinja template, picked by the template |
| Kimi K2.5 | `models/kimi_k25.rs` on the checkpoint's Jinja template, picked by `model_type` / architecture (`is_kimi_k25`) |
| Kimi K3, Kimi K3.1 | `models/kimi_k3.rs` on Dynamo's K3 formatter |
| MiniMax-M3, MiniMax-M3.1-Flash | `models/minimax_m3.rs` on the checkpoint's Jinja template, picked by `model_type` (`minimax_m3_vl`), or by the template without a `config.json` |
| Qwen3.8 (Max, 27B, Flash-Next) | `models/qwen38.rs` on the checkpoint's Jinja template, picked by the template |
| Step-3.5-Flash, Step-3.7-Flash, Step-5-Preview | `models/step3p5.rs` on the checkpoint's Jinja template, picked by the template |
| DeepSeek V3.2, Inkling and other native-only Dynamo formatters | Existing typed server renderer. The shared raw request entry point declines until Python-generated prompt and ID fixtures establish exact encoding. |
| Qwen3.5-9B (text chat) and other checkpoint Jinja templates | Shared Jinja context. The pinned Qwen3.5 fixture covers thinking, request effort over server defaults, late system rejection and assistant text-part continuation. |
| Built-in conversation templates | Legacy renderer with the configured stop strings and tokenizer BOS behavior. |

`load_chat_formatter` (`loader.rs`) and `select_chat_formatter` (`selection.rs`)
follow Python's `template_manager.py` and `chat_encoding.py` order: a built-in
`--chat-template` name first; with no `--chat-template`, a legacy template
inferred from the model path, then checkpoint template files discovered in
priority order (root `chat_template.jinja`, `additional_chat_templates/*.jinja`,
then the embedded `tokenizer_config.json` template, falling back to
`chat_template.json`/`*.jinja` when none of those exist, read verbatim without
unescaping literal `\n` or trimming whitespace); with a
`--chat-template` file (`.jinja` or JSON), that file. On a missing template, the
error string is returned so the host can report it per request.

`render_prompt` is pass-through to `OAIPromptFormatter::render_prompt` for
native formatters. It keeps Dynamo's segments so Kimi K3 can encode with
`encode_segments`. Jinja templates render to one string, since SGLang tokenizes
the rendered prompt whole: a control-token spelling in request text encodes as
that control token, Harmony templates included.
`render_request` takes the SGLang request body across generic Jinja, legacy, and
model-specific formatters (declining requests that need token-level truncation,
which go through `prepare_chat` / `encode_chat_request`), because Python reads
fields `OAIChatLikeRequest` lacks (`task`, `continue_final_message`,
`reasoning`, message-level `tools`, extended roles) and builds its template
context directly from the request. It returns the continuation prefix separately, since
SGLang tokenizes it on its own. `default_kwargs` are the server's
`--default-chat-template-kwargs`, which apply after the request's own values.
On a DeepSeek formatter, `render_prompt` rebuilds the body from the trait; on
Kimi K3 it keeps Dynamo's request semantics, which typed hosts rely on.
DeepSeek prompts are segmented at their special tokens, and `encode_request`
encodes them with the checkpoint's `tokenizer.json`, plain text without the
added vocabulary, as SGLang's recipe path does; `deepseek_v4` lets a host that
fetches model files itself, such as sgl-router, build the formatter with that
file. `requested_effort` and
`requested_thinking` (`reasoning.rs`) port `protocol.py`'s `reasoning` handling
once, for the renderer and DeepSeek-V4 and V4.1 alike. The SGLang additions hook in as follows:

| Code | Mirrors | Hook |
|---|---|---|
| `thinking.rs` | `parser/template_detection.py` | Reads the Jinja template's thinking toggle and its default; `resolve_thinking` writes that default into the kwargs before rendering. |
| `legacy/` | `parser/conversation.py` | Replaces Dynamo: a native port of `Conversation.get_prompt()`, the built-in templates, and model-path inference. |
| `models/beam.rs` | `entrypoints/openai/serving_chat.py`, `parser/beam.py`, `parser/response_template.py`, `parser/template_detection.py` (`_is_beam`), `function_call/beam_detector.py` | Picked by the template (`<|channel|>` + `<rfl:parameter`). Validates `tool_choice`, `reasoning_effort`, and `chat_template_kwargs`, preserves Beam-1.0 messages (including `root` and `latest_reminder` roles, name-only tool results, and parsed tool arguments), and renders with Dynamo's Jinja formatter. Media, `-0` in tool arguments or schemas, tool arguments nested beyond serde_json's recursion limit, and `bos_token`/`eos_token`/`unk_token` kwargs are left to the engine. |
| `models/deepseek_v4.rs` | `entrypoints/openai/serving_deepseek_recipe.py`, `parser/deepseek_recipe_renderer.py` | Replaces the OAI formatter. It applies SGLang's request semantics (thinking, request and default effort, the env effort, V4.1 numeric budgets, the final assistant turn, `task`, the handler's tool dumps) around deepseek-recipe's Chat Completions conversion and V4 / V4.1 encodings. Media is left to the engine. |
| `models/pydantic_dump.rs` | `protocol.py`, `serving_chat.py` (`_validate_request`) | Shared message, tool-call and tool dumps plus Draft 2020-12 tool-parameter schema normalization and validation (`validated_tools`) used across generic Jinja and model-specific renderers. |
| `models/template_context.rs` | `serving_chat.py` (`_apply_jinja_template`) | Shared Jinja context helpers (`prepare_model_jinja_args`, `reject_request_chat_template`, `preserve_messages`, `preserve_jinja_context`) that hand generic Jinja and model-specific templates the messages, tools, and special tokens SGLang prepared without Dynamo rewrites. |
| `models/mod.rs` (`ModelReasoningHooks`) | `serving_chat.py` (`is_gpt_oss`, `is_gigachat4`) | Model-specific generic-Jinja hooks: `gpt_oss` rejects `chat_template_kwargs.reasoning_effort == "none"` on chat requests; `gigachat4` preserves `tool` message text parts and canonicalizes tool result order to match `tool_calls`. |
| `models/hunyuan.rs` | `parser/hunyuan_reasoning.py` | The Hunyuan parser and matching template normalize effort into `high`, `low` or `no_think`. An unsupported effort is rejected in this configuration. |
| `models/nemotron.rs` | `parser/template_detection.py` | With the Nemotron 3 effort template, low effort supplies `low_effort=true` when the template kwarg was omitted. |
| `models/glm53.rs` | `serving_chat.py` (`_process_messages`, `_apply_jinja_template`), `template_detection.py` | Picked by the template (`_is_glm53`). Builds the template context SGLang builds (message and tool dumps, parsed tool arguments, kwargs over the effort, server defaults), then renders it with Dynamo's Jinja formatter, text parts concatenated as the template does. Request-supplied `chat_template` returns 400; media, a server-default `chat_template` kwarg, `-0` and U+001C..U+001F in assistant content are left to the engine. |
| `models/kimi_k25.rs` | the Kimi K2.5 checkpoint's tool encoder | Adds `tools_ts_str` (TypeScript tool declarations) to the kwargs before the Jinja render. |
| `models/kimi_k3.rs` | `serving_chat.py` (`_prepare_kimi_k3_messages`, `_encode_messages`), the checkpoint's `encoding_k3.py` | Replaces the OAI formatter's request handling. It prepares the messages, tools, thinking effort, `tool_choice` and `response_format` as SGLang does, then calls Dynamo's `KimiK3Formatter`. K3 applies tokenizer truncation before appending the assistant continuation. Its checkpoint splits long text at character boundaries and preserves special-token permissions. Request-supplied `chat_template` returns 400; server-default `chat_template` and serialized tool arguments whose raw JSON can change in Dynamo (including nested values, numeric spellings and invalid JSON) yield `NeedsRenderFallback`. The router sends the original messages. The native Rust server reports a rendering error for these shapes. A Python worker can use its checkpoint encoder. |
| `models/minimax_m3.rs` | `serving_chat.py` (`_validate_minimax_m3_request`, `_normalize_minimax_m3_request`, `_canonicalize_tool_message_order`, `_apply_jinja_template`), `template_detection.py` | Picked by `model_type == "minimax_m3_vl"` (`is_minimax_m3`), or by the template (`_is_minimax_m3`) without a `config.json`, for M3 and M3.1. Rejects what SGLang's M3 contract rejects (the `thinking` type, a `reasoning_effort` outside low/medium/high/xhigh/max, a `root` message not first, unanswered or unmatched tool calls, request-supplied `chat_template`), maps `thinking` onto `thinking_mode` and settles the effort before and after the server defaults, sorts tool results into tool-call order, and renders with Dynamo's Jinja formatter, tool-argument floats printed as Python prints them. Media, `tool_reference` parts in tool results or alone in a turn, numbers in messages or tool schemas that `serde_json` prints unlike Python (including `-0`), tool arguments nested beyond `serde_json`'s recursion limit, and a server-default `chat_template` kwarg are left to the engine. |
| `models/qwen38.rs` | `serving_chat.py` (`_process_messages`, `_apply_jinja_template`), `jinja_template_utils.py` | Picked by the template. Builds the template context SGLang builds (message, tool and tool-call dumps, content as the template's content format takes it, kwargs over the effort, server defaults), then renders it with Dynamo's Jinja formatter. A later system turn fails as the template makes it fail, where Dynamo would demote it. Request-supplied `chat_template` returns 400; media, a server-default `chat_template` kwarg, and text or numbers that Python's `trim` or `json.dumps` treat unlike Dynamo's are left to the engine. |
| `models/step3p5.rs` | `serving_chat.py` (`_validate_request`, `_process_messages`, `_apply_jinja_template`), `protocol.py` (`ReasoningEffortType`), `jinja_template_utils.py` | Picked by the template (its `tool_response` turn, `<im_patch>` and Qwen3-Coder tool-call tags), for Step-3.5-Flash, Step-3.7-Flash and Step-5-Preview. Rejects what SGLang rejects before rendering (empty messages, a `tool_choice` naming no tool, invalid or non-object tool arguments, an effort outside the tiers and [0, 0.99], kwargs `apply_chat_template` takes itself, the request's own `chat_template`), reads a numeric-string effort as the float pydantic makes it, builds the template context SGLang builds (message, tool and tool-call dumps, content as the template's content format takes it, kwargs over the effort, server defaults) and renders it with Dynamo's Jinja formatter, which prints argument scalars and floats as Python does. Media, `-0` in tool arguments or schemas, tool arguments nested beyond serde_json's recursion limit, a server-default `chat_template` kwarg, and `bos_token`, `eos_token` or `unk_token` kwargs (Dynamo's own win over them) are left to the engine. |

`extract_images` and `extract_videos` (`media.rs`) list a chat's image
(`image_url` / `input_image`) and video (`video_url`) sources in message then
part order, any role, as Python's `process_content_for_template_format` collects
`image_data` and `video_data`, so a host can hand them to `mm` in the order the
rendered placeholders appear.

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
`shared-jinja` and `legacy-bos` include offline tokenizers and full expected IDs.
Pinned Qwen3.5-9B and Kimi K3 cases additionally exercise real checkpoint
tokenizers. Short inputs record every ID. Long inputs record the count and a
SHA-256 over little-endian u32 IDs. A recipe case whose decoded token view
differs from the rendered text labels its prompt with `prompt_source: "decoded_ids"`.
To reproduce the required CPU checks:

```sh
rust/sglang-processor/tests/scripts/cache_chat_tokenizers.sh
rust/sglang-processor/tests/scripts/cache_deepseek_files.sh
SGLANG_TEST_REQUIRE_TOKENIZERS=1 cargo test --locked --manifest-path rust/Cargo.toml -p sglang-processor --all-features --test parity --test selection_parity
```

`tests/fixtures/selection_parity.json` (generated by
`tests/scripts/generate_selection_parity.py`, verified by
`tests/selection_parity.rs`) records Python prompts and token
IDs for checkpoint template discovery layouts and `tool_call_parser` overrides
(`deepseekv4` and `kimi_k3`). The named cases in `shared-jinja.json` also
require ordinary fast paths to succeed and specific unsupported cases to decline.

For changes to a supported formatter, generate a regression from the Python
endpoint that owns the behavior. Exercise both its successful input and its
rejection or fallback through the affected callers. When the selection rules,
prompt IDs, stop strings or reasoning output change, update the model table
and describe what an existing deployment will observe in the same change.

MiniMax cases can additionally carry `chat_template` to exercise a server-side
template override with the same checkpoint tokenizer.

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
values by their schemas. Kimi-K3's `auto` tool-call structural tag is in `openai/kimi_k3_tag.rs`;
`tests/fixtures/openai_parity/kimi-k3.json` checks it byte for byte.

On GLM45 and Qwen3, the first applicable tool opener or thinking terminator
determines where reasoning ends, including when the markers arrive in separate
chunks. On Kimi K3, the Rust and Python streaming parsers discard a truncated
channel marker at end of stream, matching unary parsing. Complete tool blocks
retain their existing passthrough.

Pass-through for parsing:
- Other reasoning parsers go through
  `ReasoningParserType::get_reasoning_parser_from_name` and
  `parse_reasoning_streaming_incremental`.
- Other tool parsers go through `apply_tool_calling_jail`. Decoded output is
  wrapped as OpenAI stream chunks only to feed the parser, then unwrapped into
  `ChatEvent`.

SGLang additions:
- **Parser names** from SGLang are mapped onto Dynamo's before construction,
  mirroring `parser/reasoning_parser.py` and
  `function_call/function_call_parser.py`.
- **Special tokens after a tool call** (qwen25 and glm47 terminators) are
  dropped.
- **`parallel_tool_calls=false`** keeps only the first call.
- **`tool_constraint`** turns `tool_choice` into the parser's structural tag,
  or a `json_schema` array of calls for `required` and named choices.

## openai

```rust
lower_completion(body, &headers, &settings, tokenizer) -> Result<(GenerateRequest, CompletionResponder), Unsupported>
lower_chat(body, &headers, &settings, &chat_model, render, tokenizer) -> Result<(GenerateRequest, ChatResponder), Unsupported>
lower_chat_value(body, &headers, &settings, &chat_model, render, tokenizer) -> Result<(GenerateRequest, ChatResponder), Unsupported>
responder.unary(items) / responder.stream_data(item) -> OpenAI JSON or SSE events
// item is Result<GenerateResponse, GenerateStreamError>; unary accepts a Vec of items
responder.stream_end() // after the transport receives [DONE]
```

SGLang-only: Python's OpenAI layer (`entrypoints/openai/`) over the engine's
`/generate`, for hosts that send generation there. Lowering returns the shared `sglang_api_types::api::v1::GenerateRequest`,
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
as SGLang returns it without a parser. A forced call or strict tools under a
tool-call parser or a chat encoding spec, and tool schemas with definitions
nested below their root, are `Unsupported`.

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
let (formatter, error) = select_chat_formatter(&ChatFormatterOptions { tokenizer_path, model_path, ..Default::default() });
let formatter = formatter.ok_or(error)?;
let prepared = formatter.prepare_chat(&body, &default_chat_template_kwargs)?;
let ids = prepared.encode(&tokenizer)?;
// Use the same ids for cache-aware selection and the generation request.
```

```sh
cargo test --manifest-path rust/Cargo.toml -p sglang-processor --locked
```
