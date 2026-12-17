//! OpenAI Chat Completions endpoint and chat-template preparation.

use std::collections::BTreeMap;
use std::convert::Infallible;
use std::sync::Arc;

use axum::{
    Json, Router,
    body::Bytes,
    extract::State,
    http::{HeaderMap, StatusCode},
    response::{IntoResponse, Response, sse::Event},
    routing::post,
};
use futures::StreamExt;
use serde::Deserialize;
use serde_json::Value;
use sglang_processor::dynamo_parsers::tool_calling::jail::Annotated;
use sglang_processor::dynamo_parsers::{ToolChoice as DynamoToolChoice, ToolDefinition};
use sglang_processor::dynamo_protocols::types::{
    ChatChoice, ChatChoiceLogprobs, ChatChoiceStream, ChatCompletionMessageContent,
    ChatCompletionMessageToolCall, ChatCompletionMessageToolCallChunk,
    ChatCompletionResponseMessage, ChatCompletionTokenLogprob, ChatCompletionToolChoiceOption,
    CreateChatCompletionRequest, CreateChatCompletionResponse, CreateChatCompletionStreamResponse,
    FinishReason as OpenAIFinishReason, FunctionCall, FunctionCallStream, FunctionType,
    ResponseFormat, Role, ServiceTier as ChatServiceTier, Stop, TopLogprobs,
};
use sglang_processor::openai::ChatModel;
use sglang_processor::{
    DeepSeekDelta, DeepSeekFinish, DeepSeekOutputOptions, DeepSeekOutputParser, DeepSeekStopMatch,
    ReasoningOptions, ReasoningStreamSplitter, ValidatedChat, dynamo_tool_choice,
    parse_chat_input_ids, prompt_starts_in_reasoning, split_reasoning, tool_call_id,
    tool_call_stream,
};

use super::super::auth::DeclaredRoute;
use super::completions::completion_usage;
use super::lowered;
use super::pd_routing::{HintRoute, PDRoutingFields};
use super::template::{RenderedChat, render_chat, render_validated_chat};
use super::tools::{apply_tool_constraint, chat_delta, chat_finish_reason, parse_chat_tool_calls};
use super::{
    AppState, ChatFormatter, ChatTemplateKwargs, batch_n_error, collect_output,
    contains_audio_or_file, contains_media, error_payload, indexed_decode_stream, model_error,
    n_error, openai_error, submit_generation, unix_seconds_u32,
};
use crate::api_server::core::{CoreEvent, CoreOutput, OpenAiRequest};
use crate::api_server::handlers::CoreCall;
use crate::message::config::{DefaultSamplingParams, ServerArgs};
use crate::message::finish_reason::{FinishKind, FinishReason, Matched};
use crate::message::ids::Rid;
use crate::message::multimodal::MmItem;
use crate::message::request::{GenerateRequest, MmData, max_batch_reqs_per_http_req};
use crate::message::response::ChunkExtras;
use crate::message::sampling::SamplingParams;
use crate::message::types::{OneOrMany, TokenIds};
use crate::utils::response::sse_response;

pub(super) fn routes() -> Router<Arc<AppState>> {
    Router::new().declared_route("/v1/chat/completions", post(chat_completions))
}

fn resolve_chat_reasoning_state_for_model(
    chat_model: &ChatModel,
    server_args: &ServerArgs,
    body: &Value,
    rendered_prompt: &str,
    sampling: &mut SamplingParams,
) -> Option<bool> {
    let reasoning_parser = server_args.reasoning_parser.as_deref();
    if chat_model.keeps_special_tokens(reasoning_parser) {
        sampling.skip_special_tokens = false;
    }
    chat_model
        .request_thinking(
            reasoning_parser,
            body,
            &server_args.default_chat_template_kwargs,
        )
        .or_else(|| prompt_starts_in_reasoning(reasoning_parser, rendered_prompt).then_some(true))
}

/// Resolve initial reasoning state and special-token retention for a rendered chat prompt.
pub(crate) fn resolve_chat_reasoning_state(
    formatter: Option<&ChatFormatter>,
    server_args: &ServerArgs,
    body: &Value,
    rendered_prompt: &str,
    sampling: &mut SamplingParams,
) -> Option<bool> {
    let chat_model = served_chat_model(formatter, server_args);
    resolve_chat_reasoning_state_for_model(
        &chat_model,
        server_args,
        body,
        rendered_prompt,
        sampling,
    )
}
fn parse_ignore_eos(raw: &Value) -> Result<bool, String> {
    match raw.get("ignore_eos") {
        Some(value) => {
            sglang_processor::pydantic_bool(value).map_err(|error| format!("ignore_eos: {error}"))
        }
        None => Ok(false),
    }
}

#[derive(Deserialize)]
pub(super) struct ChatRequest {
    #[serde(flatten)]
    pub(super) request: CreateChatCompletionRequest,
    /// The renderer reads it off the raw body; typed here so a malformed one
    /// is a 400, as Python's request model makes it.
    #[allow(dead_code)]
    chat_template_kwargs: Option<ChatTemplateKwargs>,
    /// Python's `skip_special_tokens` request extension; absent keeps the
    /// sampling default (drop them).
    skip_special_tokens: Option<bool>,
    /// Python's `ignore_stop_in_reasoning` request extension; default false.
    ignore_stop_in_reasoning: Option<bool>,
    #[serde(flatten)]
    routing: PDRoutingFields,
}

/// A chat request with its raw JSON, which SGLang's renderers read for fields
/// the typed request drops (`continue_final_message`, `task`, ...).
struct ChatBody {
    request: ChatRequest,
    history: ChatHistory,
    input_ids: Option<TokenIds>,
    ignore_eos: bool,
}

enum ChatHistory {
    Typed(Value),
    // The typed request accompanying this history contains only generation fields.
    Validated(ValidatedChat),
}

impl ChatHistory {
    /// Messages whose SGLang-valid shapes fall outside Dynamo's typed schema
    /// (such as `latest_reminder`, `root` for SGLang/MiniMax-M3 validation
    /// parity, non-system message-level `tools`, non-assistant `partial`,
    /// optional non-user `content`/`tool_call_id`/`name`, assistant
    /// `thinking`/`reasoning` or `tool_reference` content parts, and flexible
    /// `tool_calls` shapes such as object or omitted `arguments` / omitted
    /// `id`) validate and render through `ValidatedChat` so lowered and
    /// non-lowered chat agree.
    fn needs_raw_history(messages: &Value) -> bool {
        messages.as_array().is_some_and(|items| {
            items.iter().any(|message| {
                let Some(role) = message["role"].as_str() else {
                    return false;
                };
                if role.eq_ignore_ascii_case("root") || role.eq_ignore_ascii_case("latest_reminder")
                {
                    return true;
                }
                let is_system = role.eq_ignore_ascii_case("system");
                let is_developer = role.eq_ignore_ascii_case("developer");
                let is_assistant = role.eq_ignore_ascii_case("assistant");
                let is_tool = role.eq_ignore_ascii_case("tool");
                let is_function = role.eq_ignore_ascii_case("function");

                if !is_system && message.get("tools").is_some_and(|tools| !tools.is_null()) {
                    return true;
                }
                if !is_assistant
                    && message
                        .get("partial")
                        .is_some_and(|partial| !partial.is_null())
                {
                    return true;
                }
                if (is_system || is_developer || is_tool)
                    && message.get("content").is_none_or(Value::is_null)
                {
                    return true;
                }
                if (is_tool && message.get("tool_call_id").is_none_or(Value::is_null))
                    || (is_function && message.get("name").is_none_or(Value::is_null))
                {
                    return true;
                }
                if message
                    .get("content")
                    .and_then(Value::as_array)
                    .is_some_and(|parts| {
                        parts.iter().any(|part| match part["type"].as_str() {
                            Some("tool_reference") => true,
                            Some("thinking" | "reasoning") => is_assistant,
                            _ => false,
                        })
                    })
                {
                    return true;
                }
                message
                    .get("tool_calls")
                    .and_then(Value::as_array)
                    .is_some_and(|calls| {
                        calls.iter().any(|call| {
                            call.get("id").is_none_or(Value::is_null)
                                || call.get("function").is_some_and(|function| {
                                    function
                                        .get("arguments")
                                        .is_none_or(|args| args.is_null() || args.is_object())
                                })
                        })
                    })
            })
        })
    }

    fn body(&self) -> &Value {
        match self {
            Self::Typed(raw) => raw,
            Self::Validated(chat) => chat.body(),
        }
    }
}

struct ParsedChatBody {
    raw: Value,
    ignore_eos: bool,
    input_ids: Option<Vec<i64>>,
}

impl ParsedChatBody {
    fn from_raw(raw: Value) -> serde_json::Result<Self> {
        let ignore_eos = parse_ignore_eos(&raw).map_err(serde::de::Error::custom)?;
        let input_ids =
            parse_chat_input_ids(&raw["input_ids"]).map_err(serde::de::Error::custom)?;
        if input_ids.as_ref().is_some_and(Vec::is_empty) {
            return Err(serde::de::Error::custom("input_ids cannot be empty"));
        }
        Ok(Self {
            raw,
            ignore_eos,
            input_ids,
        })
    }
}

impl<'de> Deserialize<'de> for ParsedChatBody {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        Self::from_raw(Value::deserialize(deserializer)?).map_err(serde::de::Error::custom)
    }
}

pub(crate) struct BorrowedValue<'a>(pub(crate) &'a Value);

impl<'de> serde::de::IntoDeserializer<'de, serde_json::Error> for BorrowedValue<'de> {
    type Deserializer = &'de Value;

    fn into_deserializer(self) -> Self::Deserializer {
        self.0
    }
}

fn normalized_typed_role(role: &str) -> Option<&'static str> {
    let canonical = if role.eq_ignore_ascii_case("system") {
        "system"
    } else if role.eq_ignore_ascii_case("assistant") {
        "assistant"
    } else if role.eq_ignore_ascii_case("tool") {
        "tool"
    } else if role.eq_ignore_ascii_case("function") {
        "function"
    } else if role.eq_ignore_ascii_case("developer") {
        "developer"
    } else if role.eq_ignore_ascii_case("root") {
        "root"
    } else {
        return None;
    };
    (canonical != role).then_some(canonical)
}

fn deserialize_chat_fields<'a>(
    fields: &'a serde_json::Map<String, Value>,
    skip_effort: bool,
    messages_override: Option<&'a Value>,
    tools_override: Option<&'a Value>,
) -> serde_json::Result<ChatRequest> {
    let entries = fields
        .iter()
        .filter(move |(key, _)| match key.as_str() {
            "reasoning_effort" => !skip_effort,
            "messages" => messages_override.is_none(),
            "tools" => tools_override.is_none(),
            "input_ids" => false,
            _ => true,
        })
        .map(|(key, value)| (key.as_str(), BorrowedValue(value)))
        .chain(messages_override.map(|messages| ("messages", BorrowedValue(messages))))
        .chain(tools_override.map(|tools| ("tools", BorrowedValue(tools))));
    ChatRequest::deserialize(serde::de::value::MapDeserializer::new(entries))
}

fn deserialize_validated_chat_request(
    raw: &Value,
    empty_messages: &Value,
    tools: &Value,
) -> serde_json::Result<ChatRequest> {
    let fields = raw.as_object().expect("validated chat request");
    deserialize_chat_fields(fields, false, Some(empty_messages), Some(tools)).or_else(|error| {
        if fields
            .get("reasoning_effort")
            .is_some_and(|value| !value.is_null())
        {
            ChatFormatter::validate_chat_effort(raw).map_err(serde::de::Error::custom)?;
            deserialize_chat_fields(fields, true, Some(empty_messages), Some(tools))
        } else {
            Err(error)
        }
    })
}

impl ChatBody {
    fn from_raw(raw: Value, defaults: &super::ChatTemplateKwargs) -> serde_json::Result<Self> {
        Self::from_parsed(ParsedChatBody::from_raw(raw)?, defaults)
    }

    fn from_parsed(
        ParsedChatBody {
            raw,
            ignore_eos,
            input_ids,
        }: ParsedChatBody,
        defaults: &super::ChatTemplateKwargs,
    ) -> serde_json::Result<Self> {
        if input_ids.is_none() && !ChatHistory::needs_raw_history(&raw["messages"]) {
            ChatFormatter::validate_metadata_flags(&raw).map_err(serde::de::Error::custom)?;
            return Ok(Self {
                request: ChatRequest::from_fields(&raw)?,
                history: ChatHistory::Typed(raw),
                input_ids,
                ignore_eos,
            });
        }
        let (history, tools) =
            ValidatedChat::with_tools(raw, defaults, super::template::STANDALONE_PREPARE_OPTIONS)
                .map_err(serde::de::Error::custom)?;
        let tools = Value::Array(tools);
        let empty_messages = Value::Array(Vec::new());
        let request = deserialize_validated_chat_request(history.body(), &empty_messages, &tools)?;
        Ok(Self {
            request,
            history: ChatHistory::Validated(history),
            input_ids,
            ignore_eos,
        })
    }
}

impl ChatRequest {
    pub(super) fn from_fields(raw: &Value) -> serde_json::Result<Self> {
        Self::deserialize(raw).or_else(|error| {
            let Some(fields) = raw.as_object() else {
                return Err(error);
            };
            // Dynamo does not coerce SGLang's effort or case-insensitive roles.
            // Only normalize when its ordinary parse fails and one is present.
            let has_effort = fields
                .get("reasoning_effort")
                .is_some_and(|value| !value.is_null());
            let has_mixed_case_role = fields
                .get("messages")
                .and_then(Value::as_array)
                .is_some_and(|messages| {
                    messages.iter().any(|message| {
                        message["role"]
                            .as_str()
                            .and_then(normalized_typed_role)
                            .is_some()
                    })
                });
            if !has_effort && !has_mixed_case_role {
                return Err(error);
            }
            if has_effort {
                ChatFormatter::validate_chat_effort(raw).map_err(serde::de::Error::custom)?;
            }
            if !has_mixed_case_role {
                return deserialize_chat_fields(fields, true, None, None);
            }
            let mut messages = fields["messages"].clone();
            for message in messages.as_array_mut().into_iter().flatten() {
                if let Some(lower) = message["role"].as_str().and_then(normalized_typed_role) {
                    message["role"] = lower.into();
                }
            }
            deserialize_chat_fields(fields, has_effort, Some(&messages), None)
        })
    }
}

async fn chat_completions(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    let fallback = match lowered::chat(&state, &headers, &body).await {
        Ok(response) => return response,
        Err(fallback) => fallback,
    };
    // The lowerer validates `n`; fallback must preserve null and large-number
    // errors before Dynamo's narrower request type can erase or reject them.
    if let Some(message) = n_error(&body) {
        return openai_error(StatusCode::BAD_REQUEST, message, false);
    }
    let defaults = &state.server_args.default_chat_template_kwargs;
    let (parsed, render_declined) = match fallback {
        lowered::Fallback::Parsed {
            raw,
            render_declined,
        } => (
            ChatBody::from_raw(raw, defaults).map_err(|error| {
                format!("Failed to deserialize the JSON body into the target type: {error}")
            }),
            render_declined,
        ),
        lowered::Fallback::Bytes => (
            Json::<ParsedChatBody>::from_bytes(&body)
                .map_err(|error| error.body_text())
                .and_then(|Json(parsed)| {
                    ChatBody::from_parsed(parsed, defaults).map_err(|error| {
                        format!("Failed to deserialize the JSON body into the target type: {error}")
                    })
                }),
            false,
        ),
    };
    let ChatBody {
        request:
            ChatRequest {
                request,
                skip_special_tokens,
                ignore_stop_in_reasoning,
                routing,
                ..
            },
        history,
        input_ids,
        ignore_eos,
    } = match parsed {
        Ok(body) => body,
        Err(message) => return openai_error(StatusCode::BAD_REQUEST, message, false),
    };
    let raw = history.body();
    if input_ids.is_some()
        && let Err(error) = ChatFormatter::validate_pretokenized_chat(
            state.chat_formatter.as_ref(),
            raw,
            state.server_args.model_config.model_type.as_deref(),
            &state.server_args.default_chat_template_kwargs,
        )
    {
        return openai_error(StatusCode::BAD_REQUEST, error.to_string(), false);
    }
    let tool_choice = dynamo_tool_choice(&request.tool_choice);
    let tools =
        sglang_processor::chat_tool_definitions(request.tools.as_deref(), &request.messages);
    let messages = &raw["messages"];
    let messages_empty = messages.as_array().is_none_or(Vec::is_empty);
    // Python logs the request once its request model and `_validate_request`
    // accept it, so only the checks this server shares with them (`n` above,
    // messages, media for a text-only model, tool definitions, tool choice)
    // come first; a request this server goes on to refuse, or to serve where
    // Python would refuse it, is logged.
    if state.core.logs_openai_requests()
        && !messages_empty
        && (state.server_args.model_is_multimodal() || !contains_media(messages))
        && tools.as_ref().is_ok_and(|tools| {
            sglang_processor::tool_constraint(None, &tool_choice, tools, None).is_ok()
        })
    {
        state
            .core
            .log_openai_request(OpenAiRequest::ChatCompletion, &body, &headers);
    }
    if let Some(message) = model_error(&request.model, &state.core.served_model_name().await) {
        return openai_error(StatusCode::BAD_REQUEST, message, false);
    }
    if messages_empty {
        return openai_error(StatusCode::BAD_REQUEST, "messages cannot be empty", false);
    }
    let multimodal = state.server_args.model_config.is_multimodal;
    let (images, videos) = match if input_ids.is_some() {
        if !multimodal && contains_media(messages) {
            Err("image, audio, video, and file message content is not supported".into())
        } else {
            // _process_messages takes the validated IDs without collecting media.
            Ok((Vec::new(), Vec::new()))
        }
    } else {
        chat_media(messages, multimodal)
    } {
        Ok(media) => media,
        Err(message) => return openai_error(StatusCode::BAD_REQUEST, message, false),
    };
    let batch_cap = max_batch_reqs_per_http_req();
    let batch_n = u64::from(request.n.unwrap_or(1));
    if let Some(message) = batch_n_error(batch_n, batch_cap) {
        return openai_error(StatusCode::BAD_REQUEST, message, false);
    }
    if request.modalities.as_ref().is_some_and(|modalities| {
        serde_json::to_value(modalities).is_ok_and(|value| value.to_string().contains("\"audio\""))
    }) || request.audio.is_some()
        || request.prediction.is_some()
        || request.web_search_options.is_some()
        || request.mm_processor_kwargs.is_some()
    {
        return openai_error(
            StatusCode::BAD_REQUEST,
            "audio, prediction, web search, and multimodal inputs are not supported",
            false,
        );
    }
    #[allow(deprecated)]
    if request.function_call.is_some() || request.functions.is_some() {
        return openai_error(
            StatusCode::BAD_REQUEST,
            "deprecated function_call/functions are not supported; use tools and tool_choice",
            false,
        );
    }

    let tools = match tools {
        Ok(tools) => tools,
        Err(error) => return openai_error(StatusCode::BAD_REQUEST, error.to_string(), false),
    };
    let tools_enabled = !tools.is_empty() && tool_choice != DynamoToolChoice::None;
    let parser = tools_enabled
        .then(|| state.server_args.tool_call_parser.clone())
        .flatten();
    if tools_enabled && parser.is_none() {
        return openai_error(
            StatusCode::BAD_REQUEST,
            "tool calls require --tool-call-parser",
            false,
        );
    }
    // Python gates the split on `request.separate_reasoning` (default true);
    // the Dynamo request type has no such field, so the text parsers always
    // split when the server was launched with `--reasoning-parser`. recipe
    // reads the flag off the raw request.
    let reasoning_parser = state.server_args.reasoning_parser.clone();
    let tools = (!tools.is_empty()).then_some(tools);
    let tools_slice = tools.as_deref().unwrap_or_default();

    // Python's chat-layer facts for the served template.
    let chat_model = served_chat_model(state.chat_formatter.as_ref(), &state.server_args);
    // `ReasoningParser`: a continued assistant turn's text is its previous content.
    let previous_content = sglang_processor::continues_final_message(raw)
        .unwrap_or(false)
        .then(|| raw["messages"].as_array()?.last())
        .flatten()
        // Roles are compared lowercased, as Pydantic normalizes them.
        .filter(|message| {
            message["role"]
                .as_str()
                .is_some_and(|role| role.eq_ignore_ascii_case("assistant"))
        })
        .and_then(|message| message["content"].as_str())
        .map(str::to_owned);
    // recipe parses DeepSeek output from its token ids, in place of both parsers.
    let deepseek = match chat_model.deepseek_output(
        reasoning_parser.as_deref(),
        state.server_args.tool_call_parser.as_deref(),
    ) {
        Ok(None) => None,
        Ok(Some(output)) => match output.for_request(
            raw,
            &state.server_args.default_chat_template_kwargs,
            reasoning_parser.is_some(),
            parser.is_some(),
        ) {
            Ok(options) => Some(options),
            Err(message) => return openai_error(StatusCode::BAD_REQUEST, message, false),
        },
        // `load_chat_support` serves no chat under such a configuration.
        Err(error) => {
            return openai_error(StatusCode::INTERNAL_SERVER_ERROR, error.to_string(), false);
        }
    };
    let mut request = request;
    let formatter = state.chat_formatter.as_ref();
    // Python `serving_chat.py`: only merge legacy template `conv.stop_str`
    // when rendering messages (not top-level `input_ids`) and `!ignore_eos`.
    if input_ids.is_none()
        && !ignore_eos
        && let Some(formatter) = formatter
    {
        merge_template_stops(&mut request, formatter);
    }
    let rendered = if input_ids.is_some() {
        None
    } else {
        let Some(formatter) = formatter else {
            return openai_error(
                StatusCode::BAD_REQUEST,
                "this model has no usable chat template",
                false,
            );
        };
        let defaults = &state.server_args.default_chat_template_kwargs;
        let prepared = match &history {
            ChatHistory::Typed(body) => {
                render_chat(formatter, body, &request, defaults, render_declined)
            }
            ChatHistory::Validated(chat) => {
                render_validated_chat(formatter, chat, defaults, render_declined)
            }
        };
        match prepared {
            Ok(prompt) => Some(prompt),
            Err(error) => {
                return openai_error(
                    StatusCode::BAD_REQUEST,
                    format!("chat template render failed: {error}"),
                    false,
                );
            }
        }
    };

    let mut sampling = match chat_sampling(
        &request,
        SamplingDefaults::CHAT,
        parser.as_deref(),
        &tool_choice,
        tools_slice,
        request.parallel_tool_calls,
        &state.server_args,
    ) {
        Ok(sampling) => sampling,
        Err(message) => {
            return openai_error(StatusCode::BAD_REQUEST, message, false);
        }
    };
    if ignore_eos {
        sampling.ignore_eos = true;
    }
    if let Some(skip_special_tokens) = skip_special_tokens {
        sampling.skip_special_tokens = skip_special_tokens;
    }
    if let Some(ignore_stop_in_reasoning) = ignore_stop_in_reasoning {
        sampling.ignore_stop_in_reasoning = ignore_stop_in_reasoning;
    }

    // Only Qwen4's inline reasoning detector scans the combined final turn
    // (`prompt + continuation`). Gemma 4 only pre-opens reasoning on non-continued
    // prompts, and suffix-only parsers (`minimax-m3`, `deepseek-v4`) inspect the
    // template-rendered prompt before the continued assistant text so literal
    // markers in `continuation` never flip `require_reasoning` and mid-thought
    // continuations keep `require_reasoning = true`.
    let is_qwen4_reasoning = reasoning_parser
        .as_deref()
        .is_some_and(|name| name.eq_ignore_ascii_case("qwen4"));
    let is_gemma4_reasoning = reasoning_parser
        .as_deref()
        .is_some_and(|name| name.eq_ignore_ascii_case("gemma4"));
    let rendered_prompt: std::borrow::Cow<'_, str> = match rendered.as_ref() {
        Some(rendered) if rendered.continuation.is_empty() => rendered.prompt.as_str().into(),
        Some(rendered) if is_qwen4_reasoning => {
            format!("{}{}", rendered.prompt.as_str(), rendered.continuation).into()
        }
        Some(_) if is_gemma4_reasoning => "".into(),
        Some(rendered) => rendered.prompt.as_str().into(),
        None => "".into(),
    };
    let mut force_reasoning = resolve_chat_reasoning_state_for_model(
        &chat_model,
        &state.server_args,
        history.body(),
        &rendered_prompt,
        &mut sampling,
    );
    if let (Some(parser), Some(rendered)) = (reasoning_parser.as_deref(), rendered.as_ref())
        && !rendered.continuation.is_empty()
        && !is_qwen4_reasoning
        && force_reasoning == Some(true)
        && !sglang_processor::continuation_in_reasoning(parser, &rendered.continuation, true)
    {
        force_reasoning = Some(false);
    }

    let stream = request.stream.unwrap_or(false);
    let prompt_count = 1;
    let choices_per_prompt = request.n.unwrap_or(1) as usize;
    let mut routing = match routing.normalize(prompt_count, choices_per_prompt) {
        Ok(routing) => routing,
        Err(error) => return openai_error(StatusCode::BAD_REQUEST, error.to_string(), false),
    };
    if let Err(error) = routing.apply_header_rank(
        HintRoute::ChatCompletions,
        &headers,
        state.server_args.enable_request_header_overrides,
    ) {
        return openai_error(StatusCode::BAD_REQUEST, error, false);
    }
    // Chat normalizes one prompt, so each bootstrap column has one entry.
    let bootstrap_host = &routing.bootstrap.bootstrap_hosts[0];
    let bootstrap_port = routing.bootstrap.bootstrap_ports[0];
    let bootstrap_room = routing.bootstrap.bootstrap_rooms[0];
    let want_logprobs = request.logprobs.unwrap_or(false);
    let parallel_tool_calls = request.parallel_tool_calls.unwrap_or(true);
    let stream_tool_choice = request.tool_choice.clone();
    let uses_tool_call_structural_tag = sampling.structural_tag.is_some();
    let service_tier = request.service_tier;
    let response_id = format!("chatcmpl-{}", uuid::Uuid::new_v4().simple());
    let created = unix_seconds_u32();
    let model = request.model;
    let include_usage = request
        .stream_options
        .is_some_and(|options| options.include_usage)
        || state.server_args.stream_response_default_include_usage;
    let prompt_stub_tokens = chat_model.unreported_prompt_tokens() as u32;
    let require_reasoning = force_reasoning == Some(true);
    let continuation_open = match (reasoning_parser.as_deref(), previous_content.as_deref()) {
        (Some(parser), Some(prev)) => Some(sglang_processor::continuation_in_reasoning(
            parser,
            prev,
            require_reasoning,
        )),
        _ => None,
    };
    let initial_reasoning_state =
        continuation_open.map(|open| if open { "open" } else { "closed" }.to_owned());
    // Dynamo-backed parsers ignore `previous_content`; reflect an explicit
    // unclosed opener in the assistant continuation on the parser's initial
    // state without flipping `require_reasoning`.
    let parser_force_reasoning = match (force_reasoning, continuation_open) {
        (None | Some(false), Some(true)) => Some(true),
        _ => force_reasoning,
    };
    let reasoning_options = ReasoningOptions {
        force_reasoning: parser_force_reasoning,
        previous_content,
        ..Default::default()
    };
    let rendered_messages = rendered.is_some();
    let mut prompt = rendered.map(Box::new);
    let mut input_ids = input_ids;
    // Validate `n` against the batch limit before allocating or tokenizing,
    // including for multimodal requests that keep `prompt` rather than `input_ids`.
    if let Err(error) = crate::message::request::check_prompt_copies(
        input_ids.as_ref().map_or(0, Vec::len),
        size_of::<i64>(),
        &[],
        choices_per_prompt,
    ) {
        return openai_error(StatusCode::BAD_REQUEST, error.to_string(), false);
    }
    // All choices use the same text prompt. Reuse its encoding just as the
    // router does when it supplies input_ids. Media stays on the MM path.
    if choices_per_prompt > 1
        && images.is_empty()
        && videos.is_empty()
        && let Some(shared) = prompt.take()
    {
        match state.core.tokenize_chat(*shared).await {
            Ok(ids) => input_ids = Some(ids),
            Err(error) => return openai_error(error.http_status(), error.to_string(), false),
        }
        if let Some(ids) = &input_ids
            && let Err(error) = crate::message::request::check_prompt_copies(
                ids.len(),
                size_of::<i64>(),
                &[],
                choices_per_prompt,
            )
        {
            return openai_error(StatusCode::BAD_REQUEST, error.to_string(), false);
        }
    }
    let mut submitted = Vec::with_capacity(choices_per_prompt);
    for index in 0..choices_per_prompt {
        let rid = Rid::from_client(&format!("{response_id}-{index}"));
        let (choice_prompt, choice_ids) = if index + 1 == choices_per_prompt {
            (prompt.take(), input_ids.take())
        } else {
            (prompt.clone(), input_ids.clone())
        };
        let native = GenerateRequest {
            rid: rid.clone(),
            chat_prompt: choice_prompt,
            input_ids: choice_ids,
            sampling_params: sampling.for_sample(index),
            stream,
            return_logprob: want_logprobs,
            logprob_start_len: -1,
            top_logprobs_num: request.top_logprobs.unwrap_or(0) as i64,
            return_text_in_logprobs: want_logprobs.then_some(true),
            bootstrap_host: bootstrap_host.clone(),
            bootstrap_port,
            bootstrap_room,
            routed_dp_rank: routing.routed_dp_rank,
            disagg_prefill_dp_rank: routing.disagg_prefill_dp_rank,
            // Python's thinking mode: the grammar starts after the reasoning,
            // which the scheduler also counts.
            require_reasoning,
            initial_reasoning_state: initial_reasoning_state.clone(),
            mm: (rendered_messages && (!images.is_empty() || !videos.is_empty())).then(|| {
                Box::new(MmData {
                    image_data: images.clone(),
                    video_data: videos.clone(),
                    ..Default::default()
                })
            }),
            ..Default::default()
        };
        let call = match submit_generation(&state, &headers, native, stream).await {
            Ok(call) => call,
            Err(response) => return response,
        };
        submitted.push((index, call));
    }

    let parsing = match deepseek {
        Some(options) => OutputParsing::DeepSeek(options),
        None => OutputParsing::Text {
            reasoning_parser,
            reasoning_options,
            tool_parser: parser,
            tools,
        },
    };
    if stream {
        let event_stream = chat_event_stream(
            submitted,
            response_id,
            model,
            created,
            want_logprobs,
            include_usage,
            parsing,
            prompt_stub_tokens,
            stream_tool_choice,
            uses_tool_call_structural_tag,
            parallel_tool_calls,
            service_tier,
            state.server_args.enable_cache_report,
        )
        .map(|data| Ok::<_, Infallible>(Event::default().data(data)));
        sse_response(event_stream)
    } else {
        unary_chat(
            submitted,
            response_id,
            model,
            created,
            want_logprobs,
            parsing,
            prompt_stub_tokens,
            parallel_tool_calls,
            service_tier,
            state.server_args.enable_cache_report,
        )
        .await
    }
}

/// The chat's images and videos for the multimodal pipeline, each in the
/// order Python's `process_content_for_template_format` collects them, or why
/// the request is refused: only a multimodal model takes media, and no audio
/// or file parts.
fn chat_media(messages: &Value, is_multimodal: bool) -> Result<(Vec<MmItem>, Vec<MmItem>), String> {
    if !contains_media(messages) {
        return Ok((Vec::new(), Vec::new()));
    }
    if !is_multimodal {
        return Err("image, audio, video, and file message content is not supported".into());
    }
    if contains_audio_or_file(messages) {
        return Err("audio and file message content is not supported".into());
    }
    let source = |urls: Vec<String>| urls.into_iter().map(MmItem::Source).collect();
    let images = sglang_processor::extract_images(messages)?;
    let videos = sglang_processor::extract_videos(messages)?;
    Ok((source(images), source(videos)))
}

/// Merge the template's stops into `request` and render its prompt from the
/// raw `body` (whose `chat_template_kwargs` the renderer reads); the
/// Anthropic and Responses chat-shaped frontends share this step.
pub(crate) fn prepare_chat_prompt(
    formatter: &ChatFormatter,
    body: &Value,
    request: &mut CreateChatCompletionRequest,
    defaults: &super::ChatTemplateKwargs,
) -> Result<RenderedChat, String> {
    // Template stops first, then the request's own — Python
    // `_apply_conversation_template` (`conv.stop_str` + `request.stop`). A
    // token-id stop cannot be merged into the string list (Python has no such
    // field), so it is kept alone.
    merge_template_stops(request, formatter);
    render_chat(formatter, body, request, defaults, false)
        .map_err(|error| format!("chat template render failed: {error}"))
}

/// Full sampling resolution for an OpenAI request, mirroring the Python
/// handler: endpoint defaults → tool-choice validation + constraint → clamp.
/// The tool-choice checks run regardless of whether a parser is configured
/// (see `apply_tool_constraint`).
pub(crate) fn chat_sampling(
    request: &CreateChatCompletionRequest,
    defaults: SamplingDefaults,
    parser: Option<&str>,
    tool_choice: &DynamoToolChoice,
    tools: &[ToolDefinition],
    parallel_tool_calls: Option<bool>,
    server_args: &ServerArgs,
) -> Result<SamplingParams, String> {
    let mut sampling = chat_sampling_params(
        request,
        &defaults.with_model_defaults(&server_args.model_config.default_sampling_params),
    )?;
    apply_tool_constraint(
        &mut sampling,
        parser,
        tool_choice,
        tools,
        parallel_tool_calls,
    )?;
    sampling
        .normalize(
            server_args.skip_tokenizer_init,
            server_args.model_config.vocab_size,
        )
        .map_err(|error| error.to_string())?;
    Ok(sampling)
}

/// Merge the formatter's template stops into the request's `stop`.
///
/// Python `_apply_conversation_template`: `stop = copy.copy(conv.stop_str or [])
/// + request.stop` (a string request stop appends as one entry). Without this,
/// generation with a legacy/builtin template would run past the template's own
/// delimiters (e.g. chatml's `<|im_end|>`) whenever they are not model EOS ids.
fn merge_template_stops(request: &mut CreateChatCompletionRequest, formatter: &ChatFormatter) {
    let Some(template_stops) = formatter.stop_strs() else {
        return;
    };
    let mut stops = match template_stops {
        sglang_processor::OneOrMany::One(one) => vec![one],
        sglang_processor::OneOrMany::Many(many) => many,
    };
    if let Some(request_stop) = &request.stop {
        let Some(request_stops) = request_stop.strings() else {
            return;
        };
        stops.extend(request_stops);
    }
    request.stop = Some(Stop::StringArray(stops));
}

/// Where an omitted `temperature` / `top_p` gets its value. Mirrors Python's
/// `to_sampling_params` priority: user value > model generation_config (when
/// `--sampling-defaults model`) > OpenAI terminal default
/// (`_DEFAULT_SAMPLING_PARAMS`: chat uses 1.0/1.0).
pub(crate) struct SamplingDefaults {
    /// Model defaults; `None` when the model config doesn't set them or when
    /// `--sampling-defaults openai` (the Python dump is then empty).
    temperature: Option<f64>,
    top_p: Option<f64>,
    /// OpenAI terminal defaults for chat completions.
    fallback_temperature: f64,
    fallback_top_p: f64,
}

impl SamplingDefaults {
    /// `protocol.py` chat `_DEFAULT_SAMPLING_PARAMS`: temperature 1.0, top_p 1.0.
    pub(crate) const CHAT: SamplingDefaults = SamplingDefaults {
        temperature: None,
        top_p: None,
        fallback_temperature: 1.0,
        fallback_top_p: 1.0,
    };
    /// Python's `ResponsesRequest._DEFAULT_SAMPLING_PARAMS`: 0.7 / 1.0.
    pub(crate) const RESPONSES: SamplingDefaults = SamplingDefaults {
        temperature: None,
        top_p: None,
        fallback_temperature: 0.7,
        fallback_top_p: 1.0,
    };
    /// The resolved model defaults (empty in `--sampling-defaults openai`
    /// mode), which slot between the user's values and the OpenAI terminals.
    pub(super) fn with_model_defaults(mut self, model: &DefaultSamplingParams) -> SamplingDefaults {
        self.temperature = model.temperature;
        self.top_p = model.top_p;
        self
    }
}

#[allow(deprecated)]
pub(super) fn chat_sampling_params(
    request: &CreateChatCompletionRequest,
    defaults: &SamplingDefaults,
) -> Result<SamplingParams, String> {
    let mut stop = None;
    let mut stop_token_ids = None;
    match request.stop.as_ref() {
        Some(Stop::String(value)) => stop = Some(OneOrMany::One(value.clone())),
        Some(Stop::StringArray(values)) => stop = Some(OneOrMany::Many(values.clone())),
        Some(Stop::TokenIdArray(values)) => {
            stop_token_ids = Some(values.iter().map(|&id| id as i64).collect())
        }
        None => {}
    }
    let mut logit_bias = BTreeMap::new();
    if let Some(values) = request.logit_bias.as_ref() {
        for (token, bias) in values {
            let bias = bias
                .as_f64()
                .ok_or_else(|| format!("logit_bias[{token:?}] must be a number"))?;
            logit_bias.insert(token.clone(), bias);
        }
    }
    let json_schema = match request.response_format.as_ref() {
        Some(ResponseFormat::JsonSchema { json_schema }) => Some(json_schema.schema.to_string()),
        Some(ResponseFormat::JsonObject) => Some(r#"{"type":"object"}"#.into()),
        _ => None,
    };

    Ok(SamplingParams {
        max_new_tokens: request
            .max_completion_tokens
            .or(request.max_tokens)
            .map(i64::from),
        stop,
        stop_token_ids,
        temperature: request
            .temperature
            .map(f64::from)
            .or(defaults.temperature)
            .unwrap_or(defaults.fallback_temperature),
        top_p: request
            .top_p
            .map(f64::from)
            .or(defaults.top_p)
            .unwrap_or(defaults.fallback_top_p),
        frequency_penalty: request.frequency_penalty.unwrap_or(0.0) as f64,
        presence_penalty: request.presence_penalty.unwrap_or(0.0) as f64,
        n: 1,
        logit_bias: (!logit_bias.is_empty()).then_some(logit_bias),
        sampling_seed: request.seed,
        json_schema,
        ..Default::default()
    })
}

/// How a choice's output is parsed.
pub(crate) enum OutputParsing {
    /// `--reasoning-parser`, and `--tool-call-parser` over the request's tools,
    /// over the output text.
    Text {
        reasoning_parser: Option<String>,
        reasoning_options: ReasoningOptions,
        tool_parser: Option<String>,
        tools: Option<Vec<ToolDefinition>>,
    },
    /// recipe over the output token ids, in place of both parsers.
    DeepSeek(DeepSeekOutputOptions),
}

#[allow(clippy::too_many_arguments)]
pub(super) async fn unary_chat(
    submitted: Vec<(usize, CoreCall)>,
    response_id: String,
    model: String,
    created: u32,
    want_logprobs: bool,
    parsing: OutputParsing,
    prompt_stub_tokens: u32,
    parallel_tool_calls: bool,
    service_tier: Option<ChatServiceTier>,
    cache_report: bool,
) -> Response {
    match unary_chat_response(
        submitted,
        response_id,
        model,
        created,
        want_logprobs,
        parsing,
        prompt_stub_tokens,
        parallel_tool_calls,
        service_tier,
        cache_report,
    )
    .await
    {
        Ok(response) => Json(response).into_response(),
        Err((status, message)) => openai_error(status, message, false),
    }
}

/// The unary chat completion as a value, for the frontends that re-shape it
/// (Anthropic) as well as the OpenAI route.
#[allow(clippy::too_many_arguments)]
pub(crate) async fn unary_chat_response(
    submitted: Vec<(usize, CoreCall)>,
    response_id: String,
    model: String,
    created: u32,
    want_logprobs: bool,
    parsing: OutputParsing,
    prompt_stub_tokens: u32,
    parallel_tool_calls: bool,
    service_tier: Option<ChatServiceTier>,
    cache_report: bool,
) -> Result<CreateChatCompletionResponse, (StatusCode, String)> {
    let mut choices = Vec::with_capacity(submitted.len());
    let mut prompt_tokens = 0;
    let mut cached_tokens = 0;
    let mut completion_tokens = 0u64;
    let mut reasoning_tokens = 0u64;

    for (index, call) in submitted {
        let output = collect_output(call).await?;

        if prompt_tokens == 0 {
            prompt_tokens = output.prompt_tokens.saturating_sub(prompt_stub_tokens);
        }
        // Python reports the first choice's cached tokens.
        if index == 0 {
            cached_tokens = output.cached_tokens;
        }
        completion_tokens = completion_tokens.saturating_add(output.completion_tokens);
        reasoning_tokens = reasoning_tokens.saturating_add(output.reasoning_tokens);
        let logprobs = want_logprobs.then(|| chat_logprobs(output.extras.as_deref()));
        let finish_reason = chat_finish_reason(&output);
        let (reasoning_text, content, tool_calls, finish_reason) = match &parsing {
            OutputParsing::DeepSeek(options) => {
                let delta = options.parser().finish(
                    &output.token_ids,
                    deepseek_finish(output.finish_reason.as_ref()),
                );
                let calls: Vec<_> = delta
                    .whole_tool_calls()
                    .into_iter()
                    .map(|call| ChatCompletionMessageToolCall {
                        id: tool_call_id(),
                        r#type: FunctionType::Function,
                        function: FunctionCall {
                            name: call.name,
                            arguments: call.arguments,
                        },
                        custom: None,
                    })
                    .collect();
                // `parse_chat_response`: calls turn only a stop into `tool_calls`.
                let finish_reason = match !calls.is_empty() && stopped(&output) {
                    true => Some(OpenAIFinishReason::ToolCalls),
                    false => finish_reason,
                };
                let calls = (!calls.is_empty()).then_some(calls);
                (delta.reasoning, delta.content, calls, finish_reason)
            }
            OutputParsing::Text {
                reasoning_parser,
                reasoning_options,
                tool_parser,
                tools,
            } => {
                // Split reasoning markers out of the content first (Python splits
                // before tool-call parsing too), then parse tool calls on the clean
                // normal text.
                let (reasoning_text, text) = split_reasoning(
                    reasoning_parser.as_deref(),
                    reasoning_options,
                    &output.text,
                    output.stop_trimmed_token_ids(),
                );
                let (content, tool_calls) = parse_chat_tool_calls(
                    text,
                    tool_parser.as_deref(),
                    tools.as_deref(),
                    parallel_tool_calls,
                )
                .await;
                let finish_reason = match tool_calls {
                    Some(_) => Some(OpenAIFinishReason::ToolCalls),
                    None => finish_reason,
                };
                (reasoning_text, content, tool_calls, finish_reason)
            }
        };
        #[allow(deprecated)]
        let message = ChatCompletionResponseMessage {
            content: (!content.is_empty()).then_some(ChatCompletionMessageContent::Text(content)),
            refusal: None,
            tool_calls,
            role: Role::Assistant,
            function_call: None,
            audio: None,
            // Python: `reasoning_text if reasoning_text else None`.
            reasoning_content: (!reasoning_text.is_empty()).then_some(reasoning_text),
        };
        choices.push(ChatChoice {
            token_ids: None,
            index: u32::try_from(index).unwrap_or(u32::MAX),
            message,
            finish_reason,
            logprobs,
        });
    }

    Ok(CreateChatCompletionResponse {
        id: response_id,
        choices,
        created,
        model,
        service_tier,
        system_fingerprint: None,
        object: "chat.completion".into(),
        usage: Some(completion_usage(
            prompt_tokens,
            u32::try_from(completion_tokens).unwrap_or(u32::MAX),
            reasoning_tokens,
            cache_report.then_some(cached_tokens),
        )),
    })
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn chat_event_stream(
    submitted: Vec<(usize, CoreCall)>,
    response_id: String,
    model: String,
    created: u32,
    want_logprobs: bool,
    include_usage: bool,
    parsing: OutputParsing,
    prompt_stub_tokens: u32,
    tool_choice: Option<ChatCompletionToolChoiceOption>,
    uses_tool_call_structural_tag: bool,
    parallel_tool_calls: bool,
    service_tier: Option<ChatServiceTier>,
    cache_report: bool,
) -> impl futures::Stream<Item = String> {
    let count = submitted.len();
    let (reasoning_parser, reasoning_options, parser, tools, deepseek) = match parsing {
        OutputParsing::Text {
            reasoning_parser,
            reasoning_options,
            tool_parser,
            tools,
        } => (
            reasoning_parser,
            reasoning_options,
            tool_parser,
            tools,
            None,
        ),
        OutputParsing::DeepSeek(options) => {
            (None, ReasoningOptions::default(), None, None, Some(options))
        }
    };
    let recipe_parses = deepseek.is_some();
    let raw = async_stream::stream! {
        let count = submitted.len();
        let mut streams = Vec::with_capacity(count);
        let mut prompt_tokens = 0u32;
        let mut cached_tokens = 0u32;
        let mut completion_tokens = 0u64;
        let mut reasoning_tokens_by_choice = vec![0u64; count];
        // One stateful reasoning splitter per choice (Python keeps a
        // `reasoning_parser_dict` per index).
        let mut reasoning_splitters: Vec<ReasoningStreamSplitter> =
            if reasoning_parser.is_some() {
                (0..count)
                    .map(|_| ReasoningStreamSplitter::new(reasoning_parser.as_deref(), reasoning_options.clone()))
                    .collect()
            } else {
                vec![]
            };
        let reasoning_enabled = !reasoning_splitters.is_empty();
        let mut deepseek_parsers: Vec<DeepSeekOutputParser> = deepseek
            .map(|options| (0..count).map(|_| options.parser()).collect())
            .unwrap_or_default();

        for (index, call) in submitted {
            streams.push(indexed_decode_stream(index, call));
            yield Annotated {
                data: Some(CreateChatCompletionStreamResponse {
                    id: response_id.clone(),
                    choices: vec![ChatChoiceStream {
                        token_ids: None,
                        index: u32::try_from(index).unwrap_or(u32::MAX),
                        delta: chat_delta(None, Some(Role::Assistant), None, None),
                        finish_reason: None,
                        logprobs: None,
                    }],
                    created,
                    model: model.clone(),
                    service_tier: service_tier.clone(),
                    system_fingerprint: None,
                    object: "chat.completion.chunk".into(),
                    usage: None,
                }),
                id: None,
                event: None,
                comment: None,
                error: None,
            };
        }

        let mut events = futures::stream::select_all(streams);
        while let Some((index, event)) = events.next().await {
            let output = match event {
                CoreEvent::Delta(output) | CoreEvent::Finished(output) => output,
                CoreEvent::Failed(error) => {
                    yield Annotated {
                        data: None,
                        id: None,
                        event: None,
                        comment: None,
                        error: Some(error_payload(error.http_status(), error.to_string()).to_string()),
                    };
                    continue;
                }
            };
            if prompt_tokens == 0 {
                prompt_tokens = output.prompt_tokens.saturating_sub(prompt_stub_tokens);
            }
            // Python reports the first choice's latest cached tokens.
            if index == 0 {
                cached_tokens = output.cached_tokens;
            }
            completion_tokens = completion_tokens.saturating_add(output.completion_tokens);
            reasoning_tokens_by_choice[index] = output.reasoning_tokens;
            let mut finish_reason = chat_finish_reason(&output);
            let mut emitted = Vec::with_capacity(2);
            if let Some(parser) = deepseek_parsers.get_mut(index) {
                let finish = finish_reason.map(|_| deepseek_finish(output.finish_reason.as_ref()));
                let delta = parser.step(&output.token_ids, finish);
                let logprobs = want_logprobs.then(|| chat_logprobs(output.extras.as_deref()));
                emitted = deepseek_choices(index, delta, logprobs);
                if parser.has_tool_calls() && stopped(&output) {
                    finish_reason = Some(OpenAIFinishReason::ToolCalls);
                }
            } else if reasoning_enabled {
                // Split the step's text into (reasoning, normal) deltas when
                // `--reasoning-parser` is set. Mirrors Python's per-step emission:
                // reasoning chunk first (logprobs ride it), then the content chunk.
                let (reasoning_text, normal_text) =
                    reasoning_splitters[index].split(&output.text, output.stop_trimmed_token_ids());
                let mut remaining_logprobs =
                    want_logprobs.then(|| chat_logprobs(output.extras.as_deref()));
                if !reasoning_text.is_empty() {
                    emitted.push(ChatChoiceStream {
                        token_ids: None,
                        index: u32::try_from(index).unwrap_or(u32::MAX),
                        delta: chat_delta(None, None, None, Some(reasoning_text)),
                        finish_reason: None,
                        logprobs: remaining_logprobs.clone(),
                    });
                    remaining_logprobs = None;
                }
                if !normal_text.is_empty() {
                    emitted.push(ChatChoiceStream {
                        token_ids: None,
                        index: u32::try_from(index).unwrap_or(u32::MAX),
                        delta: chat_delta(Some(normal_text), None, None, None),
                        finish_reason: None,
                        logprobs: remaining_logprobs,
                    });
                }
            } else {
                emitted.push(ChatChoiceStream {
                    token_ids: None,
                    index: u32::try_from(index).unwrap_or(u32::MAX),
                    delta: chat_delta(
                        (!output.text.is_empty()).then_some(output.text),
                        None,
                        None,
                        None,
                    ),
                    finish_reason: None,
                    logprobs: want_logprobs.then(|| chat_logprobs(output.extras.as_deref())),
                });
            };
            // Flush the choice's buffered reasoning tail before its terminal
            // frame (Python `parse_stream_end`, which skips aborts — abort
            // frames already became error chunks above). Both columns flush:
            // some parsers buffer the answer text until EOF.
            if reasoning_enabled && finish_reason.is_some() {
                let (reasoning_tail, normal_tail) = reasoning_splitters[index].finish();
                if !reasoning_tail.is_empty() {
                    emitted.push(ChatChoiceStream {
                        token_ids: None,
                        index: u32::try_from(index).unwrap_or(u32::MAX),
                        delta: chat_delta(None, None, None, Some(reasoning_tail)),
                        finish_reason: None,
                        logprobs: None,
                    });
                }
                if !normal_tail.is_empty() {
                    emitted.push(ChatChoiceStream {
                        token_ids: None,
                        index: u32::try_from(index).unwrap_or(u32::MAX),
                        delta: chat_delta(Some(normal_tail), None, None, None),
                        finish_reason: None,
                        logprobs: None,
                    });
                }
            }
            // The finish reason rides the last emitted chunk (the wire format
            // the equivalence tests pin); a step whose text was entirely
            // buffered inside a text parser still gets a frame. recipe emits
            // nothing for a step it holds, as Python does.
            match emitted.last_mut() {
                Some(last) => last.finish_reason = finish_reason,
                None if recipe_parses && finish_reason.is_none() => {}
                None => emitted.push(ChatChoiceStream {
                    token_ids: None,
                    index: u32::try_from(index).unwrap_or(u32::MAX),
                    delta: chat_delta(None, None, None, None),
                    finish_reason,
                    logprobs: None,
                }),
            }
            for choice in emitted {
                yield Annotated {
                    data: Some(CreateChatCompletionStreamResponse {
                        id: response_id.clone(),
                        choices: vec![choice],
                        created,
                        model: model.clone(),
                        service_tier: service_tier.clone(),
                        system_fingerprint: None,
                        object: "chat.completion.chunk".into(),
                        usage: None,
                    }),
                    id: None,
                    event: None,
                    comment: None,
                    error: None,
                };
            }
        }

        if include_usage {
            yield Annotated {
                data: Some(CreateChatCompletionStreamResponse {
                    id: response_id,
                    choices: vec![],
                    created,
                    model,
                    service_tier,
                    system_fingerprint: None,
                    object: "chat.completion.chunk".into(),
                    usage: Some(completion_usage(
                        prompt_tokens,
                        u32::try_from(completion_tokens).unwrap_or(u32::MAX),
                        reasoning_tokens_by_choice
                            .iter()
                            .copied()
                            .fold(0u64, u64::saturating_add),
                        cache_report.then_some(cached_tokens),
                    )),
                }),
                id: None,
                event: None,
                comment: None,
                error: None,
            };
        }
    };

    let parsed: std::pin::Pin<
        Box<dyn futures::Stream<Item = Annotated<CreateChatCompletionStreamResponse>> + Send>,
    > = if let Some(parser) = parser.filter(|_| !recipe_parses) {
        tool_call_stream(
            &parser,
            tool_choice,
            tools,
            uses_tool_call_structural_tag,
            raw,
        )
    } else {
        Box::pin(raw)
    };

    async_stream::stream! {
        // Each choice's first tool call, whose deltas (a name and argument
        // fragments, for some parsers) alone pass without parallel tool calls.
        let mut first_tool_call: Vec<Option<u32>> = vec![None; count];
        futures::pin_mut!(parsed);
        while let Some(mut item) = parsed.next().await {
            if let Some(response) = item.data.as_mut() {
                // recipe's calls pass whole, as Python's recipe path passes them.
                if !parallel_tool_calls && !recipe_parses {
                    for choice in &mut response.choices {
                        let index = choice.index as usize;
                        if let Some(calls) = choice.delta.tool_calls.as_mut() {
                            let seen = first_tool_call.get(index).copied().flatten();
                            let first = seen.or(calls.first().map(|call| call.index));
                            calls.retain(|call| Some(call.index) == first);
                            if let (Some(first), Some(slot)) = (first, first_tool_call.get_mut(index))
                                && !calls.is_empty()
                            {
                                *slot = Some(first);
                            }
                            if calls.is_empty() {
                                choice.delta.tool_calls = None;
                            }
                        }
                    }
                }
                yield serialize_chat_stream_response(response);
            } else if let Some(error) = item.error {
                yield error;
            }
        }
        yield "[DONE]".to_string();
    }
}

/// `token_output_sse_chunks`: a reasoning chunk, a content chunk, then one
/// chunk per tool-call piece. The step's logprobs ride on the reasoning or
/// content chunk, else on a chunk of their own.
fn deepseek_choices(
    index: usize,
    delta: DeepSeekDelta,
    mut logprobs: Option<ChatChoiceLogprobs>,
) -> Vec<ChatChoiceStream> {
    let index = u32::try_from(index).unwrap_or(u32::MAX);
    let mut choices = Vec::new();
    let mut choice = |delta, logprobs| {
        choices.push(ChatChoiceStream {
            token_ids: None,
            index,
            delta,
            finish_reason: None,
            logprobs,
        })
    };
    if !delta.reasoning.is_empty() {
        choice(
            chat_delta(None, None, None, Some(delta.reasoning)),
            logprobs.take(),
        );
    }
    if !delta.content.is_empty() {
        choice(
            chat_delta(Some(delta.content), None, None, None),
            logprobs.take(),
        );
    }
    for call in delta.tool_calls {
        // The first piece of a call names it; later pieces extend its arguments.
        let call = ChatCompletionMessageToolCallChunk {
            index: u32::try_from(call.index).unwrap_or(u32::MAX),
            id: call.name.is_some().then(tool_call_id),
            r#type: Some(FunctionType::Function),
            function: Some(FunctionCallStream {
                name: call.name,
                arguments: Some(call.arguments),
            }),
            custom: None,
        };
        choice(chat_delta(None, None, Some(vec![call]), None), None);
    }
    if logprobs.is_some() {
        choice(chat_delta(None, None, None, None), logprobs);
    }
    choices
}

/// The scheduler's finish reason as recipe's parser takes it; a type other than
/// `stop` and `length` ends the parse without a backend finish.
fn deepseek_finish(reason: Option<&FinishReason>) -> DeepSeekFinish<'_> {
    match reason {
        Some(FinishReason::Known(FinishKind::Stop(stop))) => {
            DeepSeekFinish::Stop(match &stop.matched {
                Some(Matched::Token(id)) => Some(DeepSeekStopMatch::Token(*id)),
                Some(Matched::Str(s)) => Some(DeepSeekStopMatch::Text(s)),
                _ => None,
            })
        }
        Some(FinishReason::Known(FinishKind::Length { .. })) => DeepSeekFinish::Length,
        _ => DeepSeekFinish::Abort,
    }
}

/// Whether the scheduler stopped the choice, as `finish_reason["type"] == "stop"`;
/// an abort, which [`chat_finish_reason`] also reports as a stop, did not.
fn stopped(output: &CoreOutput) -> bool {
    matches!(
        output.finish_reason,
        Some(FinishReason::Known(FinishKind::Stop(_)))
    )
}

fn serialize_chat_stream_response(response: &CreateChatCompletionStreamResponse) -> String {
    let mut response = serde_json::to_value(response).expect("OpenAI response must serialize");
    if let Some(delta) = response
        .pointer_mut("/choices/0/delta")
        .and_then(serde_json::Value::as_object_mut)
    {
        delta
            .entry("reasoning_content")
            .or_insert(serde_json::Value::Null);
    }
    response.to_string()
}

#[allow(deprecated)]
pub(super) fn chat_logprobs(extras: Option<&ChunkExtras>) -> ChatChoiceLogprobs {
    let mut content = Vec::new();
    let Some(extras) = extras else {
        return ChatChoiceLogprobs {
            content: Some(content),
            refusal: None,
        };
    };
    let mut top_offset = 0usize;
    for (position, (&logprob, &token_id)) in
        extras.out_lp_val.iter().zip(&extras.out_lp_idx).enumerate()
    {
        let token = extras
            .out_lp_txt
            .get(position)
            .cloned()
            .unwrap_or_else(|| format!("token_id:{token_id}"));
        let top_len = extras.out_top_lens.get(position).copied().unwrap_or(0) as usize;
        let top_logprobs = extras.out_top_val[top_offset..]
            .iter()
            .zip(&extras.out_top_idx[top_offset..])
            .take(top_len)
            .enumerate()
            .map(|(offset, (&logprob, &id))| {
                let text = extras
                    .out_top_txt
                    .get(top_offset + offset)
                    .cloned()
                    .unwrap_or_else(|| format!("token_id:{id}"));
                TopLogprobs {
                    bytes: Some(text.as_bytes().to_vec()),
                    token: text,
                    logprob,
                    token_id: None,
                }
            })
            .collect();
        top_offset = top_offset.saturating_add(top_len);
        content.push(ChatCompletionTokenLogprob {
            bytes: Some(token.as_bytes().to_vec()),
            token,
            logprob,
            token_id: u32::try_from(token_id).ok(),
            top_logprobs,
        });
    }
    ChatChoiceLogprobs {
        content: Some(content),
        refusal: None,
    }
}

/// Python's chat-layer facts for the served template and checkpoint.
pub(super) fn served_chat_model(
    formatter: Option<&super::ChatFormatter>,
    server_args: &ServerArgs,
) -> ChatModel {
    ChatModel {
        model_type: server_args.model_config.model_type.clone(),
        ..formatter.map(ChatModel::for_formatter).unwrap_or_default()
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::super::ChatFormatter;
    use super::super::test_utils::{
        GEMMA4_MARKED, GEMMA4_STRIPPED, answering_app_state_with, answering_app_state_with_item,
        answering_app_state_with_request, body_json, chat_submitted, chunk, gemma4_marker_state,
        gemma4_tool_reply_state, post_json, sse_frames, with_cached_tokens,
    };
    use super::{
        OutputParsing, SamplingDefaults, chat_event_stream, chat_logprobs, chat_media,
        chat_sampling_params, merge_template_stops, unary_chat,
    };
    use crate::message::config::{DefaultSamplingParams, ServerArgs};
    use crate::message::request::{Request, RequestKind};
    use crate::message::response::{ChunkEvent, ChunkExtras, ResponseItem};
    use axum::http::StatusCode;
    use futures::StreamExt;
    use sglang_processor::dynamo_protocols::types::{CreateChatCompletionRequest, Stop};
    use sglang_processor::dynamo_tokenizers::Tokenizer;
    use sglang_processor::openai::ChatModel;
    use sglang_processor::{DeepSeekOutputOptions, ReasoningOptions};

    fn request() -> CreateChatCompletionRequest {
        serde_json::from_value(serde_json::json!({
            "model": "test",
            "messages": [{"role": "user", "content": "hi"}]
        }))
        .unwrap()
    }

    /// Images and videos each ride along in Python's order; audio or file
    /// parts, or any media for a text-only model, are refused.
    #[test]
    fn chat_media_follow_python_and_refuse_other_media() {
        let image = |url: &str| serde_json::json!({"type": "image_url", "image_url": {"url": url}});
        let video = |url: &str| serde_json::json!({"type": "video_url", "video_url": {"url": url}});
        let messages = serde_json::json!([
            {"role": "user", "content": [image("a"), video("v1"), {"type": "text", "text": "x"}]},
            {"role": "user", "content": "plain"},
            {"role": "user", "content": [video("v2"), image("b")]},
        ]);
        let urls = |items: Vec<crate::MmItem>| -> Vec<String> {
            items
                .into_iter()
                .map(|item| item.source().unwrap().to_owned())
                .collect()
        };
        let (images, videos) = chat_media(&messages, true).unwrap();
        assert_eq!(
            (urls(images), urls(videos)),
            (
                vec!["a".to_owned(), "b".into()],
                vec!["v1".to_owned(), "v2".into()]
            )
        );
        let err = chat_media(&messages, false).unwrap_err();
        assert!(
            err.contains("image, audio, video, and file message content is not supported"),
            "{err}"
        );
        for unsupported_part in [
            serde_json::json!({"type": "audio_url", "audio_url": {"url": "s"}}),
            serde_json::json!({"type": "input_audio", "input_audio": {"data": "AA==", "format": "wav"}}),
            serde_json::json!({"type": "file", "file": {"file_id": "file-123"}}),
        ] {
            let unsupported = serde_json::json!([{"role": "user", "content": [unsupported_part]}]);
            let err = chat_media(&unsupported, true).unwrap_err();
            assert!(
                err.contains("audio and file message content is not supported"),
                "{unsupported}: {err}"
            );
        }
        // Non-media JSON objects carrying `"file"` / `"audio_url"` keys are not misclassified as media.
        let non_media = serde_json::json!([
            {
                "role": "assistant",
                "content": null,
                "tool_calls": [{
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "read", "arguments": {"file": "report.pdf", "audio_url": "ignored"}}
                }]
            },
            {
                "role": "user",
                "content": [{"type": "text", "text": "plain", "file": "notes.txt"}]
            }
        ]);
        for multimodal in [false, true] {
            let (images, videos) = chat_media(&non_media, multimodal).unwrap();
            assert!(images.is_empty() && videos.is_empty());
        }
        let text = serde_json::json!([{"role": "user", "content": "plain"}]);
        let (images, videos) = chat_media(&text, false).unwrap();
        assert!(images.is_empty() && videos.is_empty());
        for (part, expected) in [
            (
                serde_json::json!({"type": "image_url", "image_url": null, "uuid": "cached"}),
                "image content part has no image_url url",
            ),
            (
                serde_json::json!({"type": "video_url", "video_url": {}}),
                "video content part has no video_url url",
            ),
        ] {
            let no_url = serde_json::json!([{"role": "user", "content": [part]}]);
            let err = chat_media(&no_url, true).unwrap_err();
            assert!(err.contains(expected), "{no_url}: {err}");
        }
    }

    /// Python `to_sampling_params` priority: user value > model generation
    /// config (`--sampling-defaults model`) > OpenAI terminal default.
    #[test]
    fn sampling_defaults_follow_python_priority_chain() {
        let model = DefaultSamplingParams {
            temperature: Some(0.6),
            top_p: Some(0.9),
            ..Default::default()
        };
        // Omitted → model defaults, not the 1.0 OpenAI terminals.
        let sampling = chat_sampling_params(
            &request(),
            &SamplingDefaults::CHAT.with_model_defaults(&model),
        )
        .unwrap();
        assert_eq!(sampling.temperature, 0.6);
        assert_eq!(sampling.top_p, 0.9);
        // Explicit request values win. `Option<f32>` loses precision in f64 —
        // compare with tolerance.
        let mut request = request();
        request.temperature = Some(0.2);
        request.top_p = Some(0.5);
        let sampling = chat_sampling_params(
            &request,
            &SamplingDefaults::CHAT.with_model_defaults(&model),
        )
        .unwrap();
        assert!((sampling.temperature - 0.2).abs() < 1e-6);
        assert!((sampling.top_p - 0.5).abs() < 1e-6);
    }

    /// `--sampling-defaults openai` resolves an empty model-config slice, so the
    /// conversion falls back to the OpenAI terminal defaults.
    #[test]
    fn sampling_defaults_fall_back_to_openai_terminals_in_openai_mode() {
        let openai_mode = DefaultSamplingParams::default();
        let sampling = chat_sampling_params(
            &request(),
            &SamplingDefaults::CHAT.with_model_defaults(&openai_mode),
        )
        .unwrap();
        assert_eq!(sampling.temperature, 1.0);
        assert_eq!(sampling.top_p, 1.0);
    }

    /// Python `_apply_conversation_template`: template `stop_str` first, then
    /// the request's own stops.
    #[test]
    fn template_stops_merge_before_request_stops() {
        let formatter =
            sglang_processor::load_chat_formatter(None, None, None, Some("chatml")).unwrap();
        assert_eq!(
            formatter.stop_strs(),
            Some(sglang_processor::OneOrMany::Many(vec![
                "<|endoftext|>".into(),
                "<|im_end|>".into()
            ]))
        );
        // No request stop → the template's delimiters alone.
        let mut req = request();
        merge_template_stops(&mut req, &formatter);
        assert_eq!(
            req.stop,
            Some(Stop::StringArray(vec![
                "<|endoftext|>".into(),
                "<|im_end|>".into()
            ]))
        );
        // A string request stop appends as one entry.
        let mut req = request();
        req.stop = Some(Stop::String("<stop>".into()));
        merge_template_stops(&mut req, &formatter);
        assert_eq!(
            req.stop,
            Some(Stop::StringArray(vec![
                "<|endoftext|>".into(),
                "<|im_end|>".into(),
                "<stop>".into()
            ]))
        );
        // A list request stop extends the list.
        let mut req = request();
        req.stop = Some(Stop::StringArray(vec!["a".into(), "b".into()]));
        merge_template_stops(&mut req, &formatter);
        assert_eq!(
            req.stop,
            Some(Stop::StringArray(vec![
                "<|endoftext|>".into(),
                "<|im_end|>".into(),
                "a".into(),
                "b".into()
            ]))
        );
        // Token-id stops cannot be merged (Python has no such field) — kept alone.
        let mut req = request();
        req.stop = Some(Stop::TokenIdArray(vec![2, 3]));
        merge_template_stops(&mut req, &formatter);
        assert_eq!(req.stop, Some(Stop::TokenIdArray(vec![2, 3])));
    }

    /// A formatter without template stops (Python's jinja path keeps only the
    /// request's stops) leaves the request unchanged.
    #[test]
    fn formatter_without_stops_leaves_request_stops_alone() {
        let mut req = request();
        req.stop = Some(Stop::String("x".into()));
        merge_template_stops(&mut req, &ChatFormatter::KimiK3);
        assert_eq!(req.stop, Some(Stop::String("x".into())));
    }

    /// A request with no `max_tokens`/`max_completion_tokens` stays unbounded —
    /// no terminal default is imposed.
    #[test]
    fn chat_without_a_token_limit_stays_unbounded() {
        let request: CreateChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "model": "test",
            "messages": [{"role": "user", "content": "hello"}]
        }))
        .unwrap();
        assert_eq!(
            chat_sampling_params(&request, &SamplingDefaults::CHAT)
                .unwrap()
                .max_new_tokens,
            None
        );
    }

    /// Python's `effective_max_tokens`: `max_completion_tokens` wins whenever
    /// it is set, an explicit zero included.
    #[test]
    fn max_completion_tokens_takes_precedence_including_zero() {
        for (max_completion_tokens, max_tokens, expected) in [
            (Some(0), Some(5), Some(0)),
            (Some(0), None, Some(0)),
            (None, Some(0), Some(0)),
            (Some(7), Some(5), Some(7)),
            (Some(7), Some(0), Some(7)),
            (None, Some(5), Some(5)),
        ] {
            let mut request = request();
            request.max_completion_tokens = max_completion_tokens;
            #[allow(deprecated)]
            {
                request.max_tokens = max_tokens;
            }
            let sampling = chat_sampling_params(&request, &SamplingDefaults::CHAT).unwrap();
            assert_eq!(
                sampling.max_new_tokens, expected,
                "max_completion_tokens={max_completion_tokens:?} max_tokens={max_tokens:?}"
            );
        }
    }

    /// A scheduler honoring the output limit: that many tokens, then a `length` finish.
    fn honor_output_limit(request: &Request) -> ResponseItem {
        let RequestKind::Generate(generation) = &request.kind else {
            unreachable!("chat submits generations");
        };
        let tokens = generation.sampling_params.max_new_tokens.unwrap() as usize;
        ResponseItem::Done(ChunkEvent {
            rid: request.rid.as_str().into(),
            text: "x".repeat(tokens),
            token_ids: vec![1; tokens],
            prompt_tokens: 5,
            completion_tokens: tokens as u64,
            finish_reason: Some(
                serde_json::from_value(serde_json::json!({"type": "length", "length": tokens}))
                    .unwrap(),
            ),
            ..Default::default()
        })
    }

    /// An explicit zero output limit, which `max_completion_tokens` sets over
    /// `max_tokens`, is served as Python serves it: every choice empty with a
    /// `length` finish and no completion tokens, unary and streamed.
    #[tokio::test]
    async fn zero_output_limit_is_served() {
        for reasoning_parser in [None, Some("deepseek-r1")] {
            let args = ServerArgs {
                served_model_name: "model".into(),
                reasoning_parser: reasoning_parser.map(str::to_owned),
                ..Default::default()
            };
            let formatter =
                sglang_processor::load_chat_formatter(None, None, None, Some("chatml")).unwrap();
            let state = answering_app_state_with_request(
                Arc::new(args),
                formatter,
                None,
                honor_output_limit,
            );
            let app = super::super::routes().with_state(state);
            for (limits, text) in [
                (serde_json::json!({"max_completion_tokens": 0}), ""),
                (serde_json::json!({"max_tokens": 0}), ""),
                (
                    serde_json::json!({"max_tokens": 5, "max_completion_tokens": 0}),
                    "",
                ),
                (
                    serde_json::json!({"max_tokens": 0, "max_completion_tokens": 2}),
                    "xx",
                ),
            ] {
                let mut body = serde_json::json!({
                    "model": "model",
                    "messages": [{"role": "user", "content": "hi"}],
                    "n": 2,
                });
                for (key, value) in limits.as_object().unwrap() {
                    body[key] = value.clone();
                }
                let tokens = 2 * text.len();
                // Reasoning or content, as the parser splits it.
                let output = |delta: &serde_json::Value| {
                    ["reasoning_content", "content"]
                        .iter()
                        .filter_map(|field| delta[field].as_str())
                        .collect::<String>()
                };

                let response = post_json(app.clone(), "/v1/chat/completions", body.clone()).await;
                assert_eq!(response.status(), StatusCode::OK, "{body}");
                let value = body_json(response).await;
                let choices = value["choices"].as_array().unwrap();
                assert_eq!(choices.len(), 2, "{value}");
                for choice in choices {
                    assert_eq!(output(&choice["message"]), text, "{value}");
                    assert_eq!(choice["finish_reason"], "length", "{value}");
                }
                assert_eq!(value["usage"]["completion_tokens"], tokens, "{value}");

                body["stream"] = true.into();
                body["stream_options"] = serde_json::json!({"include_usage": true});
                let response = post_json(app.clone(), "/v1/chat/completions", body.clone()).await;
                assert_eq!(response.status(), StatusCode::OK, "{body}");
                let frames = sse_frames(response).await;
                for index in 0..2 {
                    let deltas: Vec<&serde_json::Value> = frames
                        .iter()
                        .flat_map(|frame| frame["choices"].as_array().unwrap())
                        .filter(|choice| choice["index"] == index)
                        .collect();
                    let streamed: String = deltas.iter().map(|c| output(&c["delta"])).collect();
                    assert_eq!(streamed, text, "{frames:?}");
                    let finishes: Vec<&serde_json::Value> = deltas
                        .iter()
                        .map(|choice| &choice["finish_reason"])
                        .filter(|finish| !finish.is_null())
                        .collect();
                    assert_eq!(finishes, ["length"], "{frames:?}");
                }
                let usage = &frames.last().unwrap()["usage"];
                assert_eq!(usage["completion_tokens"], tokens, "{frames:?}");
            }
        }
    }

    #[test]
    fn chat_logprobs_use_dynamo_wire_types() {
        let extras = ChunkExtras {
            out_lp_val: vec![-0.25],
            out_lp_idx: vec![7],
            out_lp_txt: vec!["x".into()],
            out_top_val: vec![-0.25, -1.0],
            out_top_idx: vec![7, 8],
            out_top_lens: vec![2],
            out_top_txt: vec!["x".into(), "y".into()],
            ..Default::default()
        };
        let logprobs = chat_logprobs(Some(&extras));
        let token = &logprobs.content.unwrap()[0];
        assert_eq!(token.token, "x");
        assert_eq!(token.token_id, Some(7));
        assert_eq!(token.top_logprobs.len(), 2);
        assert_eq!(token.top_logprobs[1].token, "y");
    }

    #[tokio::test]
    async fn unary_chat_fans_in_choices_and_usage() {
        let (choice0, tx0) = chat_submitted(0, "r0");
        let (choice1, tx1) = chat_submitted(1, "r1");
        tx0.send(with_cached_tokens(chunk("r0", "Paris", true), 3))
            .await
            .unwrap();
        tx1.send(with_cached_tokens(chunk("r1", "Paris", true), 4))
            .await
            .unwrap();

        let response = unary_chat(
            vec![choice0, choice1],
            "chatcmpl-test".into(),
            "model".into(),
            1,
            false,
            text_parsing(None),
            3, // Kimi K3's generation stub
            true,
            None,
            true,
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK);
        let body = axum::body::to_bytes(response.into_body(), 64 * 1024)
            .await
            .unwrap();
        let value: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(value["choices"][0]["message"]["role"], "assistant");
        assert_eq!(value["choices"][0]["message"]["content"], "Paris");
        assert_eq!(value["choices"][1]["index"], 1);
        assert_eq!(
            value["usage"]["prompt_tokens"], 2,
            "the stub is not reported"
        );
        assert_eq!(value["usage"]["completion_tokens"], 2);
        assert_eq!(
            value["usage"]["completion_tokens_details"]["reasoning_tokens"],
            0
        );
        // `--enable-cache-report`: the first choice's cached tokens.
        assert_eq!(value["usage"]["prompt_tokens_details"]["cached_tokens"], 3);
    }

    /// The first choice's message for `body`, against a core answering `text`.
    /// Parsing by `reasoning_parser` alone, without tools.
    fn text_parsing(reasoning_parser: Option<&str>) -> OutputParsing {
        OutputParsing::Text {
            reasoning_parser: reasoning_parser.map(str::to_owned),
            reasoning_options: ReasoningOptions::default(),
            tool_parser: None,
            tools: None,
        }
    }

    async fn chat_message(
        reasoning_parser: &str,
        formatter: ChatFormatter,
        text: &'static str,
        body: serde_json::Value,
    ) -> serde_json::Value {
        let args = ServerArgs {
            served_model_name: "model".into(),
            reasoning_parser: Some(reasoning_parser.into()),
            ..Default::default()
        };
        let state = answering_app_state_with(Arc::new(args), formatter, None, text);
        let app = super::routes().with_state(state);
        let response = post_json(app, "/v1/chat/completions", body).await;
        body_json(response).await["choices"][0]["message"].clone()
    }

    /// Dropping Gemma 4's channel markers makes reasoning indistinguishable from content.
    #[tokio::test]
    async fn gemma4_chat_keeps_reasoning_markers() {
        for (model_type, parser, stream, expected_content) in [
            ("gemma4", Some("gemma4"), false, "The answer is 4."),
            ("gemma4", Some("gemma4"), true, "The answer is 4."),
            ("gemma4_unified", None, false, GEMMA4_MARKED),
            ("llama", None, false, GEMMA4_STRIPPED),
        ] {
            let state = gemma4_marker_state(model_type, parser, move |generate| {
                assert_eq!(generate.chat_prompt.is_some(), parser.is_some());
            });
            let response = post_json(
                super::routes().with_state(state),
                "/v1/chat/completions",
                serde_json::json!({
                    "model": "model", "stream": stream, "skip_special_tokens": true,
                    "messages": [{"role": "user", "content": "What is 2 + 2?"}],
                }),
            )
            .await;
            assert_eq!(response.status(), StatusCode::OK);
            if stream {
                let bytes = axum::body::to_bytes(response.into_body(), 65536)
                    .await
                    .unwrap();
                let frames: Vec<serde_json::Value> = std::str::from_utf8(&bytes)
                    .unwrap()
                    .lines()
                    .filter_map(|line| line.strip_prefix("data: "))
                    .filter(|data| *data != "[DONE]")
                    .map(|data| serde_json::from_str(data).unwrap())
                    .collect();
                let field = |name: &str| -> String {
                    frames
                        .iter()
                        .filter_map(|frame| frame["choices"][0]["delta"][name].as_str())
                        .collect()
                };
                assert_eq!(field("reasoning_content"), "Check the calculation.");
                assert_eq!(field("content"), expected_content);
            } else {
                let body = body_json(response).await;
                let message = &body["choices"][0]["message"];
                assert_eq!(message["content"], expected_content, "{model_type}: {body}");
                if parser.is_some() {
                    assert_eq!(message["reasoning_content"], "Check the calculation.");
                }
            }
        }
    }

    /// gRPC Responses renders and submits on its own, so it must keep Gemma 4's
    /// markers as the chat route does for its reasoning parser to split them.
    #[tokio::test]
    async fn gemma4_grpc_responses_keeps_reasoning_markers() {
        use crate::api_server::responses::Responses;
        use sglang_api_types::api::v1 as api;

        for (model_type, reasoning, answer) in [
            ("gemma4", Some("Check the calculation."), "The answer is 4."),
            ("llama", None, GEMMA4_STRIPPED),
        ] {
            let state = gemma4_marker_state(model_type, Some("gemma4"), |_| {});
            let adapter = Responses {
                core: &state.core,
                chat_formatter: state.chat_formatter.as_ref(),
                server_args: &state.server_args,
            };
            let request = api::OpenAiResponsesRequest {
                model: Some("model".into()),
                input: Some(r#""What is 2 + 2?""#.into()),
                ..Default::default()
            };
            let response = adapter.create(&request).await.unwrap();
            let output = response["output"].as_array().unwrap();
            let text_of = |kind: &str| {
                output
                    .iter()
                    .find(|item| item["type"] == kind)
                    .map(|item| item["content"][0]["text"].as_str().unwrap().to_owned())
            };
            assert_eq!(
                text_of("reasoning").as_deref(),
                reasoning,
                "{model_type}: {response}"
            );
            assert_eq!(
                text_of("message").as_deref(),
                Some(answer),
                "{model_type}: {response}"
            );
        }
    }

    /// gRPC Responses submits on its own, so after a `function_call_output`
    /// that leaves the thought channel open its grammar must wait for the
    /// channel to close, as on the chat route.
    #[tokio::test]
    async fn gemma4_grpc_responses_waits_for_reasoning_after_tool_output() {
        use crate::api_server::responses::Responses;
        use sglang_api_types::api::v1 as api;

        for thinking in [true, false] {
            let (state, submitted) = gemma4_tool_reply_state("Check the result.<channel|>Done.");
            let adapter = Responses {
                core: &state.core,
                chat_formatter: state.chat_formatter.as_ref(),
                server_args: &state.server_args,
            };
            let request = api::OpenAiResponsesRequest {
                model: Some("model".into()),
                input: Some(
                    serde_json::json!([
                        {"role": "user", "content": "Check my booking."},
                        {"type": "function_call", "call_id": "call_1", "name": "lookup", "arguments": "{}"},
                        {"type": "function_call_output", "call_id": "call_1", "output": "Confirmed."},
                    ])
                    .to_string(),
                ),
                chat_template_kwargs: Some(
                    serde_json::json!({"enable_thinking": thinking}).to_string(),
                ),
                ..Default::default()
            };
            adapter.create(&request).await.unwrap();
            assert_eq!(
                *submitted.lock().unwrap(),
                [thinking],
                "thinking={thinking}"
            );
        }
    }

    /// The DeepSeek-V4.1 checkpoint the processor's `openai_parity` fixture
    /// pins, from the HF cache CI fills; `None` skips the test elsewhere.
    fn deepseek_v41() -> Option<(ChatFormatter, Tokenizer)> {
        let fixture: serde_json::Value = serde_json::from_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../sglang-processor/tests/fixtures/openai_parity/deepseek-v4.1-flash.json"
        )))
        .unwrap();
        let path = sglang_processor::resolve_model_file(
            fixture["model"].as_str().unwrap(),
            fixture["revision"].as_str(),
            "tokenizer.json",
        );
        let Some(path) = path else {
            assert!(
                std::env::var_os("CI").is_none(),
                "CI caches the tokenizer: tests/scripts/cache_deepseek_files.sh"
            );
            return None;
        };
        let json = std::fs::read_to_string(&path).unwrap();
        let formatter = ChatFormatter::deepseek_v4(true, Some(&json)).unwrap();
        Some((formatter, Tokenizer::from_file(&path).unwrap()))
    }

    /// The engine's last chunk for `rid`: `text`'s ids, ended by `finish`.
    fn ids_chunk(
        rid: &str,
        tokenizer: &Tokenizer,
        text: &str,
        finish: serde_json::Value,
    ) -> ResponseItem {
        let ids = tokenizer.encode(text).unwrap().token_ids().to_vec();
        ResponseItem::Done(ChunkEvent {
            rid: rid.into(),
            text: text.into(),
            completion_tokens: ids.len() as u64,
            token_ids: ids.into_iter().map(i64::from).collect(),
            prompt_tokens: 5,
            finish_reason: Some(serde_json::from_value(finish).unwrap()),
            ..Default::default()
        })
    }

    /// recipe's parse of `body`'s output, under the V4.1 parsers.
    fn deepseek_options(
        formatter: &ChatFormatter,
        body: serde_json::Value,
    ) -> DeepSeekOutputOptions {
        let model = ChatModel::for_formatter(formatter);
        let output = model.deepseek.expect("the tokenizer is attached");
        output
            .for_request(&body, &Default::default(), true, true)
            .unwrap()
    }

    const DSML_CALL: &str = "<｜DSML｜ calls>\n<｜DSML｜ invoke name=\"get_weather\">\n\
        <｜DSML｜ parameter name=\"city\" string=\"true\">Paris</｜DSML｜ parameter>\n\
        </｜DSML｜ invoke>\n</｜DSML｜ calls>";

    /// A continuation that already closed its think block generates content.
    #[tokio::test]
    async fn continuation_after_think_end_is_content() {
        let Some((formatter, tokenizer)) = deepseek_v41() else {
            return;
        };
        let body = serde_json::json!({
            "model": "model",
            "messages": [
                {"role": "user", "content": "What is 17*23?"},
                {"role": "assistant", "content": "17*23</think>The answer is"}
            ],
            "continue_final_message": true,
            "chat_template_kwargs": {"thinking": true}
        });
        let args = ServerArgs {
            served_model_name: "model".into(),
            reasoning_parser: Some("deepseek-v41".into()),
            ..Default::default()
        };
        let stop = serde_json::json!({"type": "stop"});
        let state = answering_app_state_with_item(Arc::new(args), formatter, None, move |rid| {
            ids_chunk(rid, &tokenizer, " 391.", stop.clone())
        });
        let app = super::super::routes().with_state(state);
        let response = body_json(post_json(app, "/v1/chat/completions", body).await).await;
        let message = &response["choices"][0]["message"];
        assert_eq!(message["content"], " 391.");
        assert!(message["reasoning_content"].is_null());
    }

    /// A call `max_tokens` cuts stays a `length` finish, as Python reports it.
    #[tokio::test]
    async fn deepseek_call_cut_by_length_is_not_a_tool_calls_finish() {
        let Some((formatter, tokenizer)) = deepseek_v41() else {
            return;
        };
        let body = serde_json::json!({"messages": [{"role": "user", "content": "Weather?"}]});
        let (choice, tx) = chat_submitted(0, "r0");
        let cut = &DSML_CALL[..DSML_CALL.find("Paris").unwrap()];
        let length = serde_json::json!({"type": "length", "length": 16});
        tx.send(ids_chunk("r0", &tokenizer, cut, length))
            .await
            .unwrap();
        let parsing = OutputParsing::DeepSeek(deepseek_options(&formatter, body));
        let response = unary_chat(
            vec![choice],
            "id".into(),
            "model".into(),
            1,
            false,
            parsing,
            0,
            true,
            None,
            false,
        )
        .await;
        let value = body_json(response).await;
        assert_eq!(value["choices"][0]["finish_reason"], "length");
        let call = &value["choices"][0]["message"]["tool_calls"][0];
        assert_eq!(call["function"]["name"], "get_weather");
    }

    /// A streamed call is named once, its id on that first piece, and every
    /// frame carries a delta or the finish.
    #[tokio::test]
    async fn deepseek_stream_names_a_call_once() {
        let Some((formatter, tokenizer)) = deepseek_v41() else {
            return;
        };
        let body = serde_json::json!({"messages": [{"role": "user", "content": "Weather?"}]});
        let (choice, tx) = chat_submitted(0, "r0");
        let ids = tokenizer.encode(DSML_CALL).unwrap().token_ids().to_vec();
        // One frame per token, then the finish.
        tokio::spawn(async move {
            for id in ids {
                let frame = ChunkEvent {
                    rid: "r0".into(),
                    token_ids: vec![i64::from(id)],
                    completion_tokens: 1,
                    ..Default::default()
                };
                tx.send(ResponseItem::Frame(frame)).await.unwrap();
            }
            let stop = serde_json::json!({"type": "stop"});
            tx.send(ids_chunk("r0", &tokenizer, "", stop))
                .await
                .unwrap();
        });
        let parsing = OutputParsing::DeepSeek(deepseek_options(&formatter, body));
        let stream = chat_event_stream(
            vec![choice],
            "id".into(),
            "model".into(),
            1,
            false,
            false,
            parsing,
            0,
            None,
            false,
            false,
            None,
            false,
        );
        let frames: Vec<serde_json::Value> = stream
            .filter_map(|frame| async move { serde_json::from_str(&frame).ok() })
            .collect()
            .await;
        let choices: Vec<&serde_json::Value> = frames.iter().map(|f| &f["choices"][0]).collect();
        let pieces: Vec<&serde_json::Value> = choices
            .iter()
            .filter_map(|c| c["delta"]["tool_calls"].get(0))
            .collect();
        assert_eq!(pieces[0]["function"]["name"], "get_weather");
        assert!(pieces[0]["id"].is_string());
        for piece in &pieces[1..] {
            assert_eq!(piece["index"], 0);
            assert!(piece.get("id").is_none_or(|id| id.is_null()));
        }
        assert_eq!(choices.last().unwrap()["finish_reason"], "tool_calls");
        let carries_something = |choice: &&serde_json::Value| {
            let delta = &choice["delta"];
            ["role", "content", "reasoning_content", "tool_calls"]
                .iter()
                .any(|field| !delta[field].is_null())
                || !choice["finish_reason"].is_null()
        };
        assert!(choices.iter().all(carries_something));
    }

    /// Kimi K3 with thinking off generates content, though its detector defaults to reasoning.
    #[tokio::test]
    async fn kimi_k3_thinking_off_is_content() {
        let messages = serde_json::json!([{"role": "user", "content": "Hi"}]);
        for body in [
            serde_json::json!({"model": "model", "messages": messages, "chat_template_kwargs": {"thinking": false}}),
            serde_json::json!({"model": "model", "messages": messages, "reasoning_effort": "none"}),
        ] {
            let message = chat_message("kimi_k3", ChatFormatter::KimiK3, "Hello!", body).await;
            assert_eq!(message["content"], "Hello!");
            assert!(message["reasoning_content"].is_null());
        }
    }

    #[tokio::test]
    async fn unary_chat_separates_reasoning_content_with_parser_configured() {
        let (choice, tx) = chat_submitted(0, "r0");
        tx.send(chunk(
            "r0",
            "<think>because Paris is famous</think>Paris",
            true,
        ))
        .await
        .unwrap();

        let response = unary_chat(
            vec![choice],
            "chatcmpl-test".into(),
            "model".into(),
            1,
            false,
            text_parsing(Some("deepseek-r1")),
            0,
            true,
            None,
            false,
        )
        .await;
        assert_eq!(response.status(), StatusCode::OK);
        let body = axum::body::to_bytes(response.into_body(), 64 * 1024)
            .await
            .unwrap();
        let value: serde_json::Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(
            value["choices"][0]["message"]["reasoning_content"],
            "because Paris is famous"
        );
        assert_eq!(value["choices"][0]["message"]["content"], "Paris");
        assert!(value["choices"][0]["message"]["reasoning_content"].is_string());
    }

    #[tokio::test]
    async fn streaming_chat_separates_reasoning_into_own_deltas() {
        let (choice, tx) = chat_submitted(0, "r0");
        // Force mode starts in reasoning, so the opener is stripped and the first
        // reasoning fragment streams immediately.
        tx.send(chunk("r0", "<think>be", false)).await.unwrap();
        tx.send(chunk("r0", "cause</think>Par", false))
            .await
            .unwrap();
        tx.send(chunk("r0", "is", true)).await.unwrap();

        let stream = chat_event_stream(
            vec![choice],
            "chatcmpl-test".into(),
            "model".into(),
            1,
            false,
            true,
            text_parsing(Some("deepseek-r1")),
            0,
            None,
            false,
            true,
            None,
            false,
        );
        futures::pin_mut!(stream);
        let frames: Vec<String> = stream.collect().await;
        let role: serde_json::Value = serde_json::from_str(&frames[0]).unwrap();
        let first_reasoning: serde_json::Value = serde_json::from_str(&frames[1]).unwrap();
        let second_reasoning: serde_json::Value = serde_json::from_str(&frames[2]).unwrap();
        let content: serde_json::Value = serde_json::from_str(&frames[3]).unwrap();
        let terminal: serde_json::Value = serde_json::from_str(&frames[4]).unwrap();
        assert_eq!(role["choices"][0]["delta"]["role"], "assistant");
        assert_eq!(
            first_reasoning["choices"][0]["delta"]["reasoning_content"],
            "be"
        );
        assert!(first_reasoning["choices"][0]["delta"]["content"].is_null());
        assert_eq!(
            second_reasoning["choices"][0]["delta"]["reasoning_content"],
            "cause"
        );
        assert_eq!(content["choices"][0]["delta"]["content"], "Par");
        assert!(content["choices"][0]["delta"]["reasoning_content"].is_null());
        assert_eq!(terminal["choices"][0]["delta"]["content"], "is");
        assert_eq!(terminal["choices"][0]["finish_reason"], "stop");
        assert_eq!(frames.len(), 7);
    }

    /// A Gemma 4 template can open the reasoning channel after a tool reply.
    /// The generated tokens then start with reasoning, without an opening marker.
    #[tokio::test]
    async fn gemma4_stream_separates_reasoning_after_tool_reply() {
        let tools = serde_json::json!([{
            "type": "function",
            "function": {"name": "lookup", "parameters": {"type": "object", "properties": {}}},
        }]);
        let call = r#"[{"name": "lookup", "parameters": {}}]"#;
        // (thinking, skip_special_tokens, tool_choice, generated, reasoning, content, tool)
        for (thinking, skip, tool_choice, generated, reasoning, content, tool) in [
            (
                true,
                None,
                None,
                "Check the result.<channel|>Done.",
                "Check the result.",
                "Done.",
                None,
            ),
            (
                true,
                Some(false),
                None,
                "Check the result.<channel|>Done.",
                "Check the result.",
                "Done.",
                None,
            ),
            (false, None, None, "Done.", "", "Done.", None),
            (
                true,
                None,
                Some("required"),
                &*format!("Check the result.<channel|>{call}"),
                "Check the result.",
                "",
                Some("lookup"),
            ),
        ] {
            let (state, submitted) = gemma4_tool_reply_state(generated);
            let mut body = serde_json::json!({
                "model": "model", "stream": true,
                "chat_template_kwargs": {"enable_thinking": thinking},
                "messages": [
                    {"role": "user", "content": "Check my booking."},
                    {"role": "assistant", "tool_calls": [{
                        "id": "call_1", "type": "function",
                        "function": {"name": "lookup", "arguments": "{}"},
                    }]},
                    {"role": "tool", "tool_call_id": "call_1", "content": "Confirmed."},
                ],
            });
            if let Some(skip) = skip {
                body["skip_special_tokens"] = skip.into();
            }
            if let Some(tool_choice) = tool_choice {
                body["tools"] = tools.clone();
                body["tool_choice"] = tool_choice.into();
            }
            let response = post_json(
                super::routes().with_state(state),
                "/v1/chat/completions",
                body,
            )
            .await;
            assert_eq!(response.status(), StatusCode::OK);
            let bytes = axum::body::to_bytes(response.into_body(), 65536)
                .await
                .unwrap();
            let deltas: Vec<serde_json::Value> = std::str::from_utf8(&bytes)
                .unwrap()
                .lines()
                .filter_map(|line| line.strip_prefix("data: "))
                .filter(|data| *data != "[DONE]")
                .map(|data| serde_json::from_str(data).unwrap())
                .collect();
            let field = |name: &str| -> String {
                deltas
                    .iter()
                    .filter_map(|frame| frame["choices"][0]["delta"][name].as_str())
                    .collect()
            };
            let case = format!("thinking={thinking} skip={skip:?} tool_choice={tool_choice:?}");
            assert_eq!(field("reasoning_content"), reasoning, "{case}");
            assert_eq!(field("content"), content, "{case}");
            let tool_name = deltas.iter().find_map(|frame| {
                frame["choices"][0]["delta"]["tool_calls"][0]["function"]["name"].as_str()
            });
            assert_eq!(tool_name, tool, "{case}");
            // The grammar waits for the channel to close, as Python's thinking mode.
            assert_eq!(*submitted.lock().unwrap(), [thinking], "{case}");
        }
    }

    #[tokio::test]
    async fn streaming_chat_emits_role_deltas_usage_and_done() {
        for cache_report in [false, true] {
            let (choice, tx) = chat_submitted(0, "r0");
            tx.send(chunk("r0", "Par", false)).await.unwrap();
            tx.send(chunk("r0", "is", true)).await.unwrap();

            let stream = chat_event_stream(
                vec![choice],
                "chatcmpl-test".into(),
                "model".into(),
                1,
                false,
                true,
                text_parsing(None),
                0,
                None,
                false,
                true,
                None,
                cache_report,
            );
            futures::pin_mut!(stream);
            let frames: Vec<String> = stream.collect().await;
            assert_eq!(frames.len(), 5);
            let role: serde_json::Value = serde_json::from_str(&frames[0]).unwrap();
            let delta: serde_json::Value = serde_json::from_str(&frames[1]).unwrap();
            let terminal: serde_json::Value = serde_json::from_str(&frames[2]).unwrap();
            let usage: serde_json::Value = serde_json::from_str(&frames[3]).unwrap();
            assert_eq!(role["choices"][0]["delta"]["role"], "assistant");
            assert!(role["choices"][0]["delta"]["reasoning_content"].is_null());
            assert_eq!(delta["choices"][0]["delta"]["content"], "Par");
            assert!(delta["choices"][0]["delta"]["reasoning_content"].is_null());
            assert_eq!(terminal["choices"][0]["delta"]["content"], "is");
            assert!(terminal["choices"][0]["delta"]["reasoning_content"].is_null());
            assert_eq!(terminal["choices"][0]["finish_reason"], "stop");
            assert_eq!(usage["usage"]["completion_tokens"], 2);
            assert_eq!(frames[4], "[DONE]");
            // Python reports a zero cache hit rather than omitting it.
            let details = &usage["usage"]["prompt_tokens_details"];
            match cache_report {
                true => assert_eq!(details["cached_tokens"], 0, "{usage}"),
                false => assert!(details.is_null(), "{usage}"),
            }
        }
    }

    // A named dynamic tool must pass request validation and reach both wire formats.
    #[tokio::test]
    async fn system_message_tools_reach_http_responses() {
        use super::super::test_utils::{body_json, post_json};
        use crate::api_server::handlers::{CoreConfig, CoreHandle, CoreMetadata};
        use crate::message::config::ServerArgs;
        use crate::message::request::RequestKind;
        use crate::tokenizer_manager::wiring::TmEvent;
        use std::sync::Arc;

        for stream in [false, true] {
            let args = Arc::new(ServerArgs {
                served_model_name: "model".into(),
                tool_call_parser: Some("kimi_k3".into()),
                ..Default::default()
            });
            let (intake_tx, intake_rx) = flume::unbounded();
            let core = CoreHandle::new(
                intake_tx,
                flume::unbounded().0,
                CoreConfig {
                    response_capacity: 8,
                    response_activity: Default::default(),
                    thread_panics: Default::default(),
                    startup_ready: true,
                    is_disaggregation: false,
                    mm_limits: Default::default(),
                    multimodal: false,
                    peer_endpoints: Vec::new(),
                    metadata: CoreMetadata::from(args.as_ref()),
                    metrics: None,
                    request_log: None,
                    generate_validator: None,
                    abort_hook: None,
                },
            );
            let state = Arc::new(super::super::AppState {
                core,
                generation_policy: crate::message::request::GenerationPolicy::from(args.as_ref()),
                server_args: args,
                chat_formatter: Some(super::super::ChatFormatter::KimiK3),
                generate_hook: None,
                generate_body_hook: None,
                openai_chat: None,
            });
            let responder = tokio::spawn(async move {
                let TmEvent::Intake { request, admission } = intake_rx.recv_async().await.unwrap()
                else {
                    panic!("expected generation intake");
                };
                assert!(admission.try_accept());
                let RequestKind::Generate(generate) = &request.kind else {
                    panic!("expected generation");
                };
                let prompt = generate.chat_prompt.as_ref().unwrap();
                assert!(prompt.prompt.as_str().contains("lookup"));
                assert!(!generate.sampling_params.skip_special_tokens);
                assert!(
                    generate
                        .sampling_params
                        .structural_tag
                        .as_ref()
                        .unwrap()
                        .contains("lookup")
                );
                request.sink.try_send(chunk(request.rid.as_str(),
                    "<|open|>tools<|sep|><|open|>call tool=\"lookup\" index=\"1\"<|sep|><|close|>call<|sep|><|close|>tools<|sep|><|close|>message<|sep|><|end_of_msg|>", true)).unwrap();
            });
            let response = post_json(super::super::routes().with_state(state), "/v1/chat/completions", serde_json::json!({
                "model":"model", "stream":stream,
                "messages":[{"role":"system","tools":[{"type":"function","function":{"name":"lookup","parameters":{"type":"object","properties":{}}}}]},
                            {"role":"user","content":"Call lookup"}],
                "tool_choice":{"type":"function","function":{"name":"lookup"}},
                "chat_template_kwargs":{"thinking":false}
            })).await;
            assert_eq!(response.status(), StatusCode::OK);
            if stream {
                let bytes = axum::body::to_bytes(response.into_body(), 65536)
                    .await
                    .unwrap();
                let text = std::str::from_utf8(&bytes).unwrap();
                let frames: Vec<serde_json::Value> = text
                    .lines()
                    .filter_map(|line| {
                        line.strip_prefix("data: ")
                            .filter(|data| *data != "[DONE]")
                            .map(|data| serde_json::from_str(data).unwrap())
                    })
                    .collect();
                assert!(
                    frames.iter().any(
                        |frame| frame["choices"][0]["delta"]["tool_calls"][0]["function"]["name"]
                            == "lookup"
                    ),
                    "{text}"
                );
                assert!(
                    frames
                        .iter()
                        .any(|frame| frame["choices"][0]["finish_reason"] == "tool_calls"),
                    "{text}"
                );
            } else {
                let body = body_json(response).await;
                assert_eq!(
                    body["choices"][0]["message"]["tool_calls"][0]["function"]["name"], "lookup",
                    "{body}"
                );
                assert_eq!(body["choices"][0]["finish_reason"], "tool_calls");
            }
            responder.await.unwrap();
        }
    }

    #[test]
    fn starts_in_reasoning_and_continuation_boundaries() {
        // Kimi K3 resolves reasoning from request kwargs (`ThinkConfig::KimiK3`)
        // and disables `skip_special_tokens`.
        let kimi_args = ServerArgs {
            reasoning_parser: Some("kimi_k3".to_owned()),
            ..ServerArgs::default()
        };
        let mut kimi_sampling = crate::message::sampling::SamplingParams::default();
        assert_eq!(
            super::resolve_chat_reasoning_state(
                Some(&ChatFormatter::KimiK3),
                &kimi_args,
                &serde_json::json!({}),
                "",
                &mut kimi_sampling,
            ),
            Some(true)
        );
        assert!(!kimi_sampling.skip_special_tokens);
        assert_eq!(
            super::resolve_chat_reasoning_state(
                Some(&ChatFormatter::KimiK3),
                &kimi_args,
                &serde_json::json!({"chat_template_kwargs": {"thinking": false}}),
                "",
                &mut kimi_sampling,
            ),
            Some(false)
        );

        // Dynamo-backed parsers without `ThinkConfig` resolve start-state from
        // the rendered prompt suffix via `prompt_starts_in_reasoning`.
        for (parser, open_prompt, closed_prompt) in [
            (
                "gemma4",
                "<|turn>model\n<|channel>thought\n",
                "<|turn>model\n",
            ),
            (
                "minimax-m3",
                "]~b]ai\n<mm:think>\n",
                "]~b]ai\n<mm:think></mm:think>\n",
            ),
            ("deepseek-v4", "<|Assistant|><think>\n", "<|Assistant|>"),
        ] {
            let parser_args = ServerArgs {
                reasoning_parser: Some(parser.to_owned()),
                ..ServerArgs::default()
            };
            let mut sampling = crate::message::sampling::SamplingParams::default();
            assert_eq!(
                super::resolve_chat_reasoning_state(
                    None,
                    &parser_args,
                    &serde_json::json!({}),
                    open_prompt,
                    &mut sampling,
                ),
                Some(true),
                "{parser} open prompt"
            );
            assert_eq!(
                super::resolve_chat_reasoning_state(
                    None,
                    &parser_args,
                    &serde_json::json!({}),
                    closed_prompt,
                    &mut sampling,
                ),
                None,
                "{parser} closed prompt"
            );
        }

        assert!(!sglang_processor::continuation_in_reasoning(
            "qwen3",
            "<think>done</think>Answer:",
            true
        ));
        assert!(sglang_processor::continuation_in_reasoning(
            "qwen3",
            "<think>a</think>b<think>c",
            false
        ));
    }

    #[tokio::test]
    async fn caller_input_ids_reach_generation_without_template_rendering() {
        use crate::message::request::RequestKind;
        use crate::tokenizer_manager::wiring::TmEvent;

        let args = super::super::test_utils::server_args();
        let (core, intake_rx) = super::super::test_utils::intake_core_handle(&args);
        let responder = tokio::spawn(async move {
            for _ in 0..8 {
                let TmEvent::Intake { request, admission } = intake_rx.recv_async().await.unwrap()
                else {
                    panic!("expected generation intake");
                };
                assert!(admission.try_accept());
                let RequestKind::Generate(generate) = &request.kind else {
                    panic!("expected generation");
                };
                assert_eq!(generate.input_ids.as_deref(), Some([2, 3].as_slice()));
                assert!(generate.chat_prompt.is_none());
                assert_eq!(generate.sampling_params.stop_strs, ["end"]);
                request
                    .sink
                    .try_send(chunk(request.rid.as_str(), "ok", true))
                    .unwrap();
            }
        });
        // No formatter is required for a supplied prompt.
        let without_lowering = super::super::test_utils::app_state(core.clone());
        let mut with_lowering = super::super::test_utils::app_state(core);
        let state = Arc::get_mut(&mut with_lowering).unwrap();
        let formatter = super::super::test_utils::checkpoint_formatter(
            &serde_json::json!({"model_type":"llama"}),
            "{{ messages[0].content }}",
        );
        let tokenizer = sglang_processor::DynamoTokenizer::load(
            concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../sglang-processor/tests/fixtures/tiny-chat"
            ),
            None,
        )
        .unwrap();
        state.openai_chat = Some(super::super::OpenAiChat::new(
            &state.server_args,
            &formatter,
            Arc::new(tokenizer),
        ));
        state.chat_formatter = Some(formatter);
        for (role, ids, state) in [
            ("user", serde_json::json!([2, 3]), without_lowering.clone()),
            ("root", serde_json::json!([2, 3]), without_lowering),
            ("user", serde_json::json!([2, 3]), with_lowering.clone()),
            (
                "latest_reminder",
                serde_json::json!(["2", 3]),
                with_lowering,
            ),
        ] {
            let app = super::super::routes().with_state(state);
            let body = serde_json::json!({
                "model": "model", "messages": [{"role":role,"content":"red"}],
                "input_ids": ids, "n": 2, "stop": ["end"]
            });
            let response = post_json(app, "/v1/chat/completions", body.clone()).await;
            assert_eq!(response.status(), StatusCode::OK, "{body}");
            assert_eq!(
                body_json(response).await["choices"]
                    .as_array()
                    .unwrap()
                    .len(),
                2
            );
        }
        responder.await.unwrap();
    }

    #[test]
    fn chat_request_from_fields_normalizes_effort_and_mixed_case_roles() {
        use super::ChatRequest;

        // SGLang effort-only fallback (no mixed-case roles).
        let effort_only = serde_json::json!({
            "model": "model",
            "messages": [{"role": "user", "content": "hi"}],
            "reasoning_effort": "0.5",
        });
        let parsed = ChatRequest::from_fields(&effort_only).unwrap();
        assert_eq!(parsed.request.model, "model");
        assert_eq!(parsed.request.messages.len(), 1);

        // Mixed-case roles (including `root`) combined with SGLang effort.
        let combined = serde_json::json!({
            "model": "model",
            "messages": [
                {"role": "ROOT", "content": "top priority"},
                {"role": "SYSTEM", "content": "be brief"},
                {"role": "user", "content": "hi"},
                {"role": "Assistant", "content": "ok"},
            ],
            "reasoning_effort": "off",
        });
        let parsed = ChatRequest::from_fields(&combined).unwrap();
        assert_eq!(parsed.request.messages.len(), 4);

        // Invalid SGLang effort returns a concrete validation error.
        let bad_effort = serde_json::json!({
            "model": "model",
            "messages": [{"role": "user", "content": "hi"}],
            "reasoning_effort": "bogus",
        });
        let err = ChatRequest::from_fields(&bad_effort)
            .err()
            .unwrap()
            .to_string();
        assert!(err.contains("invalid reasoning effort: \"bogus\""), "{err}");

        // Non-object JSON and unrelated field errors return the original serde
        // error cleanly without panicking or rewriting fields.
        let non_object = serde_json::json!([]);
        let err = ChatRequest::from_fields(&non_object)
            .err()
            .unwrap()
            .to_string();
        assert!(err.contains("invalid type: sequence"), "{err}");

        let bad_max_tokens = serde_json::json!({
            "model": "model",
            "messages": [{"role": "user", "content": "hi"}],
            "max_tokens": -1,
        });
        let err = ChatRequest::from_fields(&bad_max_tokens)
            .err()
            .unwrap()
            .to_string();
        assert!(err.contains("expected u32"), "{err}");
    }

    type ChatReasoningCase = (
        &'static str,
        serde_json::Value,
        Option<&'static str>,
        bool,
        &'static str,
        Option<&'static str>,
        &'static str,
    );
    type ChatReasoningExpected = (&'static str, Option<&'static str>, bool, &'static str);

    async fn read_chat_reasoning_output(
        response: axum::response::Response,
        stream: bool,
        label: &str,
    ) -> (Option<String>, String) {
        if !stream {
            let body = body_json(response).await;
            let message = &body["choices"][0]["message"];
            let reasoning = message["reasoning_content"].as_str().map(str::to_owned);
            let content = message["content"].as_str().unwrap_or_default().to_owned();
            return (reasoning, content);
        }
        let frames = super::super::test_utils::sse_frames(response).await;
        assert!(!frames.is_empty(), "expected SSE frames for {label}");
        let mut reasoning = String::new();
        let mut content = String::new();
        for frame in frames {
            let Some(delta) = frame["choices"]
                .as_array()
                .and_then(|choices| choices.first())
                .and_then(|choice| choice.get("delta"))
            else {
                continue;
            };
            if let Some(chunk) = delta["reasoning_content"].as_str() {
                reasoning.push_str(chunk);
            }
            if let Some(chunk) = delta["content"].as_str() {
                content.push_str(chunk);
            }
        }
        ((!reasoning.is_empty()).then_some(reasoning), content)
    }

    async fn assert_chat_reasoning_cases(
        parser: &'static str,
        config: serde_json::Value,
        template: &str,
        expected_skip_special: Option<bool>,
        cases: Vec<ChatReasoningCase>,
    ) {
        use std::collections::VecDeque;
        use std::sync::Mutex;

        use super::super::test_utils::checkpoint_formatter_with_reasoning;

        for stream in [false, true] {
            let mut args = (*super::super::test_utils::server_args()).clone();
            args.reasoning_parser = Some(parser.into());
            let formatter = checkpoint_formatter_with_reasoning(&config, template, Some(parser));
            let queue: Arc<Mutex<VecDeque<ChatReasoningExpected>>> = Arc::new(Mutex::new(
                cases
                    .iter()
                    .map(|(name, _, cont, require, reply, _, _)| (*name, *cont, *require, *reply))
                    .collect(),
            ));
            let inspect = queue.clone();
            let state = answering_app_state_with_request(
                Arc::new(args),
                formatter,
                None,
                move |request| {
                    let (name, expected_cont, expected_require, reply) =
                        inspect.lock().unwrap().pop_front().unwrap();
                    let RequestKind::Generate(generate) = &request.kind else {
                        panic!("expected generation for {name}");
                    };
                    if let Some(expected_cont) = expected_cont {
                        let prompt = generate
                            .chat_prompt
                            .as_ref()
                            .expect("chat prompt must be rendered");
                        assert_eq!(prompt.continuation, expected_cont, "{name} stream={stream}");
                        if name == "open_think_in_continuation" {
                            assert!(
                                !prompt.prompt.as_str().contains("<think>"),
                                "prompt itself must not open <think> when testing rendered.continuation"
                            );
                        }
                    }
                    assert_eq!(
                        generate.require_reasoning, expected_require,
                        "{name} stream={stream}"
                    );
                    if let Some(expected_skip) = expected_skip_special {
                        assert_eq!(
                            generate.sampling_params.skip_special_tokens, expected_skip,
                            "{parser} special-token retention ({name} stream={stream})"
                        );
                    }
                    chunk(request.rid.as_str(), reply, true)
                },
            );
            let app = super::super::routes().with_state(state);
            for (name, payload, _, _, _, expected_reasoning, expected_content) in &cases {
                let mut body = payload.clone();
                if stream {
                    body["stream"] = true.into();
                }
                let response = post_json(app.clone(), "/v1/chat/completions", body).await;
                assert_eq!(response.status(), StatusCode::OK, "{name} stream={stream}");
                let (reasoning, content) = read_chat_reasoning_output(response, stream, name).await;
                assert_eq!(
                    reasoning.as_deref(),
                    *expected_reasoning,
                    "{name} stream={stream}"
                );
                assert_eq!(content, *expected_content, "{name} stream={stream}");
            }
            assert!(queue.lock().unwrap().is_empty());
        }
    }

    #[tokio::test]
    async fn chat_completions_resolves_qwen4_inline_reasoning_state() {
        assert_chat_reasoning_cases(
            "qwen4",
            serde_json::json!({"model_type": "qwen3"}),
            super::super::test_utils::QWEN4_THINK_TEMPLATE,
            Some(false),
            vec![
                (
                    "open_think_in_prompt",
                    serde_json::json!({"model": "model", "messages": [{"role": "user", "content": "hi"}]}),
                    Some(""),
                    true,
                    "Check.</think>Done.",
                    Some("Check."),
                    "Done.",
                ),
                (
                    "open_think_in_continuation",
                    serde_json::json!({
                        "model": "model",
                        "messages": [
                            {"role": "user", "content": "hi"},
                            {"role": "assistant", "content": "<think>\nI was"},
                        ],
                        "continue_final_message": true,
                        "chat_template_kwargs": {"enable_thinking": false, "close_think": false},
                        "skip_special_tokens": true,
                    }),
                    Some("<think>\nI was"),
                    true,
                    "More thinking.</think>Done.",
                    Some("More thinking."),
                    "Done.",
                ),
                (
                    "closed_think_in_continuation",
                    serde_json::json!({
                        "model": "model",
                        "messages": [
                            {"role": "user", "content": "hi"},
                            {"role": "assistant", "content": "Already thought.</think>\nAnswer: "},
                        ],
                        "continue_final_message": true,
                    }),
                    Some("Already thought.</think>\nAnswer: "),
                    false,
                    "42.",
                    None,
                    "42.",
                ),
                (
                    "closed_think_in_prompt",
                    serde_json::json!({
                        "model": "model",
                        "messages": [{"role": "user", "content": "hi"}],
                        "chat_template_kwargs": {"enable_thinking": false},
                    }),
                    Some(""),
                    false,
                    "Done.",
                    None,
                    "Done.",
                ),
            ],
        )
        .await;
    }

    #[tokio::test]
    async fn chat_completions_resolves_minimax_m3_reasoning_state() {
        assert_chat_reasoning_cases(
            "minimax-m3",
            serde_json::json!({"model_type": "minimax_m2"}),
            super::super::test_utils::MINIMAX_M3_THINK_TEMPLATE,
            None,
            vec![
                (
                    "open_mm_think",
                    serde_json::json!({"model": "model", "messages": [{"role": "user", "content": "hi"}]}),
                    None,
                    true,
                    "Check.</mm:think>Done.",
                    Some("Check."),
                    "Done.",
                ),
                (
                    "thinking_disabled",
                    serde_json::json!({
                        "model": "model",
                        "messages": [{"role": "user", "content": "hi"}],
                        "chat_template_kwargs": {"enable_thinking": false},
                    }),
                    None,
                    false,
                    "Done.",
                    None,
                    "Done.",
                ),
            ],
        )
        .await;
    }

    #[test]
    fn resolve_chat_reasoning_state_for_model_reads_server_args_and_keeps_qwen4_specials() {
        use super::super::test_utils::checkpoint_formatter_with_reasoning;
        use super::{
            resolve_chat_reasoning_state, resolve_chat_reasoning_state_for_model, served_chat_model,
        };

        let server_args = ServerArgs {
            reasoning_parser: Some("qwen4".into()),
            ..Default::default()
        };
        let formatter = checkpoint_formatter_with_reasoning(
            &serde_json::json!({"model_type": "qwen3"}),
            "{% for m in messages %}<|im_start|>{{ m.role }}\n{{ m.content }}<|im_end|>\n{% endfor %}",
            Some("qwen4"),
        );
        let chat_model = served_chat_model(Some(&formatter), &server_args);
        let body = serde_json::json!({"messages": [{"role": "user", "content": "hi"}]});

        let mut sampling = crate::message::sampling::SamplingParams::default();
        assert_eq!(
            resolve_chat_reasoning_state_for_model(
                &chat_model,
                &server_args,
                &body,
                "<|im_start|>assistant\n<think>\n",
                &mut sampling,
            ),
            Some(true),
        );
        assert!(!sampling.skip_special_tokens);

        let mut closed_sampling = crate::message::sampling::SamplingParams::default();
        assert_eq!(
            resolve_chat_reasoning_state(
                Some(&formatter),
                &server_args,
                &body,
                "<|im_start|>assistant\n<think>done</think>\n",
                &mut closed_sampling,
            ),
            None,
        );
        assert!(!closed_sampling.skip_special_tokens);
    }

    #[tokio::test]
    async fn continuation_reasoning_guards_gemma4_and_preserves_minimax_m3_open_state() {
        use crate::tokenizer_manager::wiring::TmEvent;

        for stream in [false, true] {
            // Gemma 4 continuation whose literal assistant content ends with the
            // thought marker must NOT flip `require_reasoning` to true, while the
            // explicit unclosed opener in `previous_content` leaves the initial
            // reasoning state open (matching `serving_chat._resolve_initial_reasoning_state`).
            let mut gemma_args = (*super::super::test_utils::server_args()).clone();
            gemma_args.reasoning_parser = Some("gemma4".into());
            let (core, intake_rx) = super::super::test_utils::intake_core_handle(&gemma_args);
            let mut state = super::super::test_utils::app_state(core);
            {
                let state = Arc::get_mut(&mut state).unwrap();
                state.server_args = Arc::new(gemma_args);
                state.chat_formatter = Some(super::super::test_utils::checkpoint_formatter(
                    &serde_json::json!({"model_type": "gemma4"}),
                    "{% for m in messages %}<|turn>{{ m.role }}\n{{ m.content }}<|turn>\n{% endfor %}<|turn>model\n",
                ));
            }
            let responder = tokio::spawn(async move {
                for (expected_state, parts) in [
                    ("open", vec!["more<chan", "nel|>Done."]),
                    ("closed", vec!["Ans", "wer."]),
                ] {
                    let TmEvent::Intake { request, admission } =
                        intake_rx.recv_async().await.unwrap()
                    else {
                        panic!("expected intake");
                    };
                    assert!(admission.try_accept());
                    let RequestKind::Generate(generate) = &request.kind else {
                        panic!("expected generate");
                    };
                    assert!(!generate.require_reasoning);
                    assert_eq!(
                        generate.initial_reasoning_state.as_deref(),
                        Some(expected_state)
                    );
                    if stream {
                        for (idx, part) in parts.iter().enumerate() {
                            let done = idx + 1 == parts.len();
                            request
                                .sink
                                .try_send(chunk(request.rid.as_str(), part, done))
                                .unwrap();
                        }
                    } else {
                        let full = parts.concat();
                        request
                            .sink
                            .try_send(chunk(request.rid.as_str(), &full, true))
                            .unwrap();
                    }
                }
            });
            let router = super::super::routes().with_state(state);
            let response = post_json(
                router.clone(),
                "/v1/chat/completions",
                serde_json::json!({
                    "model": "model",
                    "stream": stream,
                    "messages": [
                        {"role": "user", "content": "hi"},
                        {"role": "assistant", "content": "prefix <|channel>thought\n"},
                    ],
                    "continue_final_message": true,
                }),
            )
            .await;
            assert_eq!(
                response.status(),
                StatusCode::OK,
                "gemma4 open stream={stream}"
            );
            let (reasoning, content) =
                read_chat_reasoning_output(response, stream, "gemma4_open").await;
            assert_eq!(
                reasoning.as_deref(),
                Some("more"),
                "gemma4 open stream={stream}"
            );
            assert_eq!(content, "Done.", "gemma4 open stream={stream}");

            let response = post_json(
                router,
                "/v1/chat/completions",
                serde_json::json!({
                    "model": "model",
                    "stream": stream,
                    "messages": [
                        {"role": "user", "content": "hi"},
                        {"role": "assistant", "content": "prefix <|channel>thought\ndone<channel|>Final: "},
                    ],
                    "continue_final_message": true,
                }),
            )
            .await;
            assert_eq!(
                response.status(),
                StatusCode::OK,
                "gemma4 closed stream={stream}"
            );
            let (reasoning, content) =
                read_chat_reasoning_output(response, stream, "gemma4_closed").await;
            assert_eq!(reasoning, None, "gemma4 closed stream={stream}");
            assert_eq!(content, "Answer.", "gemma4 closed stream={stream}");
            responder.await.unwrap();

            // MiniMax-M3 mid-thought continuation keeps `require_reasoning = true`
            // and `initial_reasoning_state = Some("open")`, whereas a closed-thought
            // continuation flips to `require_reasoning = false`, `Some("closed")`,
            // and routes generated answer tokens into `content`.
            let mut mm_args = (*super::super::test_utils::server_args()).clone();
            mm_args.reasoning_parser = Some("minimax-m3".into());
            let (core, intake_rx) = super::super::test_utils::intake_core_handle(&mm_args);
            let mut state = super::super::test_utils::app_state(core);
            {
                let state = Arc::get_mut(&mut state).unwrap();
                state.server_args = Arc::new(mm_args);
                state.chat_formatter = Some(super::super::test_utils::checkpoint_formatter(
                    &serde_json::json!({"model_type": "minimax_m2"}),
                    super::super::test_utils::MINIMAX_M3_THINK_TEMPLATE,
                ));
            }
            let responder = tokio::spawn(async move {
                for (expected_require, expected_state, parts) in [
                    (true, "open", vec!["more</mm:", "think>Done."]),
                    (false, "closed", vec!["4", "2"]),
                ] {
                    let TmEvent::Intake { request, admission } =
                        intake_rx.recv_async().await.unwrap()
                    else {
                        panic!("expected intake");
                    };
                    assert!(admission.try_accept());
                    let RequestKind::Generate(generate) = &request.kind else {
                        panic!("expected generate");
                    };
                    assert_eq!(generate.require_reasoning, expected_require);
                    assert_eq!(
                        generate.initial_reasoning_state.as_deref(),
                        Some(expected_state)
                    );
                    if stream {
                        for (idx, part) in parts.iter().enumerate() {
                            let done = idx + 1 == parts.len();
                            request
                                .sink
                                .try_send(chunk(request.rid.as_str(), part, done))
                                .unwrap();
                        }
                    } else {
                        let full = parts.concat();
                        request
                            .sink
                            .try_send(chunk(request.rid.as_str(), &full, true))
                            .unwrap();
                    }
                }
            });
            let router = super::super::routes().with_state(state);
            let response = post_json(
                router.clone(),
                "/v1/chat/completions",
                serde_json::json!({
                    "model": "model",
                    "stream": stream,
                    "messages": [
                        {"role": "user", "content": "hi"},
                        {"role": "assistant", "content": "still thinking"},
                    ],
                    "continue_final_message": true,
                }),
            )
            .await;
            assert_eq!(
                response.status(),
                StatusCode::OK,
                "minimax open stream={stream}"
            );
            let (reasoning, content) =
                read_chat_reasoning_output(response, stream, "minimax_open").await;
            assert_eq!(
                reasoning.as_deref(),
                Some("more"),
                "minimax open stream={stream}"
            );
            assert_eq!(content, "Done.", "minimax open stream={stream}");

            let response = post_json(
                router,
                "/v1/chat/completions",
                serde_json::json!({
                    "model": "model",
                    "stream": stream,
                    "messages": [
                        {"role": "user", "content": "hi"},
                        {"role": "assistant", "content": "done</mm:think>\nAnswer: "},
                    ],
                    "continue_final_message": true,
                }),
            )
            .await;
            assert_eq!(
                response.status(),
                StatusCode::OK,
                "minimax closed stream={stream}"
            );
            let (reasoning, content) =
                read_chat_reasoning_output(response, stream, "minimax_closed").await;
            assert_eq!(reasoning, None, "minimax closed stream={stream}");
            assert_eq!(content, "42", "minimax closed stream={stream}");
            responder.await.unwrap();

            // DeepSeek-V4 closed-thought continuation on a Jinja prompt ending with
            // `<think>` also resolves to closed and keeps generated answer tokens in `content`.
            let mut ds_args = (*super::super::test_utils::server_args()).clone();
            ds_args.reasoning_parser = Some("deepseek-v4".into());
            let (core, intake_rx) = super::super::test_utils::intake_core_handle(&ds_args);
            let mut state = super::super::test_utils::app_state(core);
            {
                let state = Arc::get_mut(&mut state).unwrap();
                state.server_args = Arc::new(ds_args);
                state.chat_formatter = Some(super::super::test_utils::checkpoint_formatter(
                    &serde_json::json!({"model_type": "llama"}),
                    "{% for m in messages %}<|{{ m.role }}|>{{ m.content }}{% endfor %}<|Assistant|><think>\n",
                ));
            }
            let responder = tokio::spawn(async move {
                let TmEvent::Intake { request, admission } = intake_rx.recv_async().await.unwrap()
                else {
                    panic!("expected intake");
                };
                assert!(admission.try_accept());
                let RequestKind::Generate(generate) = &request.kind else {
                    panic!("expected generate");
                };
                assert!(!generate.require_reasoning);
                assert_eq!(generate.initial_reasoning_state.as_deref(), Some("closed"));
                request
                    .sink
                    .try_send(chunk(request.rid.as_str(), "42", true))
                    .unwrap();
            });
            let response = post_json(
                super::super::routes().with_state(state),
                "/v1/chat/completions",
                serde_json::json!({
                    "model": "model",
                    "stream": stream,
                    "messages": [
                        {"role": "user", "content": "hi"},
                        {"role": "assistant", "content": "done</think>\nAnswer: "},
                    ],
                    "continue_final_message": true,
                }),
            )
            .await;
            assert_eq!(
                response.status(),
                StatusCode::OK,
                "deepseek closed stream={stream}"
            );
            let (reasoning, content) =
                read_chat_reasoning_output(response, stream, "deepseek_closed").await;
            assert_eq!(reasoning, None, "deepseek closed stream={stream}");
            assert_eq!(content, "42", "deepseek closed stream={stream}");
            responder.await.unwrap();
        }
    }

    #[tokio::test]
    async fn disabled_thinking_with_unclosed_continuation_and_supplied_input_ids_split_cleanly() {
        use crate::tokenizer_manager::wiring::TmEvent;

        struct DisabledContCase {
            label: &'static str,
            parser: &'static str,
            formatter: sglang_processor::ChatFormatter,
            payload: serde_json::Value,
            reply_parts: [&'static str; 2],
        }

        let cases = [
            // `(None, Some(true))` in `parser_force_reasoning`: MiniMax-M3 with
            // `enable_thinking: false` and explicit unclosed `<mm:think>` continuation.
            DisabledContCase {
                label: "minimax_m3_disabled_open_cont",
                parser: "minimax-m3",
                formatter: super::super::test_utils::checkpoint_formatter(
                    &serde_json::json!({"model_type": "minimax_m2"}),
                    super::super::test_utils::MINIMAX_M3_THINK_TEMPLATE,
                ),
                payload: serde_json::json!({
                    "model": "model",
                    "messages": [
                        {"role": "user", "content": "hi"},
                        {"role": "assistant", "content": "<mm:think>still"},
                    ],
                    "continue_final_message": true,
                    "chat_template_kwargs": {"enable_thinking": false},
                }),
                reply_parts: ["more</mm:", "think>Done."],
            },
            // `(Some(false), Some(true))` in `parser_force_reasoning`: Kimi-K3 with
            // `thinking: false` and explicit unclosed `<|open|>think<|sep|>` continuation.
            DisabledContCase {
                label: "kimi_k3_disabled_open_cont",
                parser: "kimi_k3",
                formatter: sglang_processor::ChatFormatter::KimiK3,
                payload: serde_json::json!({
                    "model": "model",
                    "messages": [
                        {"role": "user", "content": "hi"},
                        {"role": "assistant", "content": "<|open|>think<|sep|>still"},
                    ],
                    "continue_final_message": true,
                    "chat_template_kwargs": {"thinking": false},
                }),
                reply_parts: ["more<|close|>think", "<|sep|>Done."],
            },
        ];

        for case in cases {
            for stream in [false, true] {
                let mut args = (*super::super::test_utils::server_args()).clone();
                args.reasoning_parser = Some(case.parser.into());
                let (core, intake_rx) = super::super::test_utils::intake_core_handle(&args);
                let mut state = super::super::test_utils::app_state(core);
                {
                    let state = Arc::get_mut(&mut state).unwrap();
                    state.server_args = Arc::new(args);
                    state.chat_formatter = Some(case.formatter.clone());
                }
                let parts = case.reply_parts;
                let label = case.label;
                let responder = tokio::spawn(async move {
                    let TmEvent::Intake { request, admission } =
                        intake_rx.recv_async().await.unwrap()
                    else {
                        panic!("expected intake for {label}");
                    };
                    assert!(admission.try_accept());
                    let RequestKind::Generate(generate) = &request.kind else {
                        panic!("expected generate for {label}");
                    };
                    assert!(
                        !generate.require_reasoning,
                        "{label} stream={stream}: disabled thinking must not set require_reasoning"
                    );
                    assert_eq!(
                        generate.initial_reasoning_state.as_deref(),
                        Some("open"),
                        "{label} stream={stream}"
                    );
                    if stream {
                        for (idx, part) in parts.iter().enumerate() {
                            request
                                .sink
                                .try_send(chunk(request.rid.as_str(), part, idx + 1 == parts.len()))
                                .unwrap();
                        }
                    } else {
                        let full = parts.concat();
                        request
                            .sink
                            .try_send(chunk(request.rid.as_str(), &full, true))
                            .unwrap();
                    }
                });
                let mut body = case.payload.clone();
                body["stream"] = stream.into();
                let response = post_json(
                    super::super::routes().with_state(state),
                    "/v1/chat/completions",
                    body,
                )
                .await;
                assert_eq!(response.status(), StatusCode::OK, "{label} stream={stream}");
                let (reasoning, content) =
                    read_chat_reasoning_output(response, stream, label).await;
                assert_eq!(
                    reasoning.as_deref(),
                    Some("more"),
                    "{label} stream={stream}"
                );
                assert_eq!(content, "Done.", "{label} stream={stream}");
                responder.await.unwrap();
            }
        }

        // Supplied `input_ids` with a request-driven reasoning parser (`kimi_k3`)
        // resolves `require_reasoning` and special-token retention from both request
        // kwargs and server-level `default_chat_template_kwargs`.
        for (
            label,
            default_thinking,
            request_thinking,
            expected_require,
            reply,
            expected_reasoning,
            expected_content,
        ) in [
            (
                "request_thinking_true",
                None,
                Some(true),
                true,
                "Plan<|close|>think<|sep|>Answer.",
                Some("Plan"),
                "Answer.",
            ),
            (
                "request_thinking_false",
                None,
                Some(false),
                false,
                "Plain.",
                None,
                "Plain.",
            ),
            (
                "default_thinking_false",
                Some(false),
                None,
                false,
                "Plain.",
                None,
                "Plain.",
            ),
            (
                "default_omitted_keeps_kimi_thinking_true",
                None,
                None,
                true,
                "Plan<|close|>think<|sep|>Answer.",
                Some("Plan"),
                "Answer.",
            ),
        ] {
            let mut args = (*super::super::test_utils::server_args()).clone();
            args.reasoning_parser = Some("kimi_k3".into());
            if let Some(default_val) = default_thinking {
                args.default_chat_template_kwargs
                    .insert("thinking".into(), serde_json::json!(default_val));
            }
            let (core, intake_rx) = super::super::test_utils::intake_core_handle(&args);
            let mut state = super::super::test_utils::app_state(core);
            {
                let state = Arc::get_mut(&mut state).unwrap();
                state.server_args = Arc::new(args);
                state.chat_formatter = Some(sglang_processor::ChatFormatter::KimiK3);
            }
            let responder = tokio::spawn(async move {
                let TmEvent::Intake { request, admission } = intake_rx.recv_async().await.unwrap()
                else {
                    panic!("expected intake");
                };
                assert!(admission.try_accept());
                let RequestKind::Generate(generate) = &request.kind else {
                    panic!("expected generate");
                };
                assert_eq!(generate.input_ids.as_deref(), Some(&[2, 3][..]));
                assert!(generate.chat_prompt.is_none());
                assert_eq!(generate.require_reasoning, expected_require, "{label}");
                assert!(!generate.sampling_params.skip_special_tokens, "{label}");
                request
                    .sink
                    .try_send(chunk(request.rid.as_str(), reply, true))
                    .unwrap();
            });
            let mut body = serde_json::json!({
                "model": "model",
                "messages": [{"role": "user", "content": "hi"}],
                "input_ids": [2, 3],
            });
            if let Some(req_val) = request_thinking {
                body["chat_template_kwargs"] = serde_json::json!({"thinking": req_val});
            }
            let response = post_json(
                super::super::routes().with_state(state),
                "/v1/chat/completions",
                body,
            )
            .await;
            assert_eq!(response.status(), StatusCode::OK, "{label}");
            let (reasoning, content) = read_chat_reasoning_output(response, false, label).await;
            assert_eq!(reasoning.as_deref(), expected_reasoning, "{label}");
            assert_eq!(content, expected_content, "{label}");
            responder.await.unwrap();
        }
    }
}
