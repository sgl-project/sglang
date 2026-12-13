//! OpenAI Chat Completions endpoint and chat-template preparation.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::convert::Infallible;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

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
    BeamGrammarStart, BeamReasoningOptions, BeamStopSettlementConfig, BeamToolContext,
    DeepSeekDelta, DeepSeekFinish, DeepSeekOutputOptions, DeepSeekOutputParser, DeepSeekStopMatch,
    GEMMA4_REASONING_START, ReasoningOptions, ReasoningStreamSplitter, dynamo_tool_choice,
    is_gemma4_reasoning_parser, split_reasoning_with_answer_opened, tool_call_id,
    tool_call_stream_with_beam_context, tool_definition_values,
};

use super::super::auth::DeclaredRoute;
use super::completions::completion_usage;
use super::lowered;
use super::pd_routing::{HintRoute, PDRoutingFields};
use super::template::{RenderedChat, render_chat};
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
use crate::message::types::OneOrMany;
use crate::utils::response::sse_response;

pub(super) fn routes() -> Router<Arc<AppState>> {
    Router::new().declared_route("/v1/chat/completions", post(chat_completions))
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
    /// Python's `separate_reasoning` request extension (default true).
    separate_reasoning: Option<bool>,
    regex: Option<String>,
    ebnf: Option<String>,
    structural_tag: Option<String>,
    no_stop_trim: Option<bool>,
    stop_token_ids: Option<Vec<i64>>,
    #[serde(flatten)]
    routing: PDRoutingFields,
}

/// A chat request with its raw JSON, which SGLang's renderers read for fields
/// the typed request drops (`continue_final_message`, `task`, ...).
pub(super) struct ChatBody {
    pub(super) request: ChatRequest,
    pub(super) raw: Value,
}

impl<'de> Deserialize<'de> for ChatBody {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let raw = Value::deserialize(deserializer)?;
        let adapted = super::template::prepare_body_for_dynamo(&raw);
        let request =
            ChatRequest::deserialize(adapted.as_ref()).map_err(serde::de::Error::custom)?;
        Ok(Self { request, raw })
    }
}

fn parse_chat_tool_definition(
    tool: &Value,
    validate_schema: &mut dyn FnMut(&Value) -> bool,
) -> Result<ToolDefinition, String> {
    let Some(func) = tool.get("function").and_then(Value::as_object) else {
        return Err("invalid tool definition".into());
    };
    if !tool.get("type").is_none_or(Value::is_string)
        || !func
            .get("description")
            .is_none_or(|d| d.is_string() || d.is_null())
        || tool
            .get("defer_loading")
            .is_some_and(|d| !d.is_null() && sglang_processor::parse_pydantic_bool(d).is_none())
        || func
            .get("defer_loading")
            .is_some_and(|d| !d.is_null() && sglang_processor::parse_pydantic_bool(d).is_none())
    {
        return Err("invalid tool definition".into());
    }
    let Some(name) = func.get("name").and_then(Value::as_str) else {
        return Err("invalid tool definition".into());
    };
    let parameters = func
        .get("parameters")
        .filter(|p| !p.is_null())
        .cloned()
        .map(|mut p| {
            sglang_processor::prepare_tool_schema(&mut p);
            p
        });
    if parameters.as_ref().is_some_and(|p| !validate_schema(p)) {
        return Err("invalid tool parameters schema".into());
    }
    let strict = match func.get("strict") {
        None | Some(Value::Null) => None,
        Some(val) => match sglang_processor::parse_pydantic_bool(val) {
            Some(b) => Some(b),
            None => return Err("invalid tool strict flag".into()),
        },
    };
    Ok(ToolDefinition {
        name: name.to_owned(),
        parameters,
        strict,
    })
}

fn collect_effective_chat_tools(
    raw: &Value,
    mut validate_schema: impl FnMut(&Value) -> bool,
) -> Result<Vec<ToolDefinition>, String> {
    let mut tools = Vec::new();
    match raw.get("tools") {
        None | Some(Value::Null) => {}
        Some(Value::Array(items)) => {
            for tool in items {
                tools.push(parse_chat_tool_definition(tool, &mut validate_schema)?);
            }
        }
        Some(_) => return Err("tools must be a list".into()),
    }
    let mut has_message_tools = false;
    if let Some(raw_messages) = raw.get("messages").and_then(Value::as_array) {
        for message in raw_messages {
            let role = message["role"].as_str().unwrap_or_default();
            let is_host = role.eq_ignore_ascii_case("root")
                || role.eq_ignore_ascii_case("system")
                || role.eq_ignore_ascii_case("developer");
            if !is_host {
                continue;
            }
            let msg_tools = match message.get("tools") {
                None | Some(Value::Null) => continue,
                Some(Value::Array(items)) => items,
                Some(_) => return Err("message tools must be a list".into()),
            };
            if msg_tools.is_empty() {
                continue;
            }
            has_message_tools = true;
            for tool in msg_tools {
                tools.push(parse_chat_tool_definition(tool, &mut validate_schema)?);
            }
        }
    }
    if has_message_tools {
        let unique: HashSet<&str> = tools.iter().map(|t| t.name.as_str()).collect();
        if unique.len() != tools.len() {
            return Err("Tool names must be unique across request and message tools.".into());
        }
    }
    Ok(tools)
}

async fn collect_effective_chat_tools_async(
    state: &Arc<AppState>,
    raw: &Value,
) -> Result<Vec<ToolDefinition>, (StatusCode, String)> {
    let mut cold_schemas = Vec::new();
    let tools = collect_effective_chat_tools(raw, |p| match state.check_tool_schema_cached(p) {
        Some(valid) => valid,
        None => {
            cold_schemas.push(p.clone());
            true
        }
    })
    .map_err(|message| (StatusCode::BAD_REQUEST, message))?;
    if cold_schemas.is_empty() {
        return Ok(tools);
    }
    let state = state.clone();
    let verdict = tokio::task::spawn_blocking(move || -> Result<bool, String> {
        for schema in &cold_schemas {
            if !state.validate_tool_schema_blocking(schema)? {
                return Ok(false);
            }
        }
        Ok(true)
    })
    .await
    .map_err(|err| {
        tracing::error!(error = %err, "tool schema validation task failed");
        (
            StatusCode::INTERNAL_SERVER_ERROR,
            "Internal server error during tool schema validation".into(),
        )
    })?;
    match verdict {
        Ok(true) => Ok(tools),
        Ok(false) => Err((
            StatusCode::BAD_REQUEST,
            "invalid tool parameters schema".into(),
        )),
        Err(err) => {
            tracing::error!(error = %err, "tool schema validation failed");
            Err((
                StatusCode::INTERNAL_SERVER_ERROR,
                "Internal server error during tool schema validation".into(),
            ))
        }
    }
}

#[derive(Default)]
struct BeamChatSetup {
    grammar_start: Option<BeamGrammarStart>,
    constrained: bool,
    clear_require_reasoning: bool,
    json_keys: HashMap<String, HashSet<String>>,
    settlement: Option<Box<BeamStopSettlementConfig>>,
}

struct BeamGrammarContext<'a> {
    state: &'a AppState,
    is_beam_reasoning: bool,
    is_beam_tools: bool,
    tools_enabled: bool,
    tools: &'a [ToolDefinition],
    tool_choice: &'a DynamoToolChoice,
    thinking: bool,
    parallel_tool_calls: bool,
    rendered_prefix: Option<&'a str>,
}

fn apply_beam_chat_grammar(
    ctx: &BeamGrammarContext<'_>,
    sampling: &mut SamplingParams,
    parser: &mut Option<String>,
) -> Result<BeamChatSetup, String> {
    if !(ctx.is_beam_reasoning || ctx.is_beam_tools) {
        return Ok(BeamChatSetup::default());
    }
    if ctx.is_beam_reasoning || (ctx.is_beam_tools && ctx.tools_enabled) {
        sampling.spaces_between_special_tokens = false;
    }
    let beam_tools: Vec<(&str, Option<&Value>, bool)> = if ctx.tools_enabled && ctx.is_beam_tools {
        ctx.tools
            .iter()
            .map(|t| {
                (
                    t.name.as_str(),
                    t.parameters.as_ref(),
                    t.strict.unwrap_or(false),
                )
            })
            .collect()
    } else {
        Vec::new()
    };
    let beam_choice = match ctx.tool_choice {
        DynamoToolChoice::Auto => sglang_processor::BeamToolChoice::Auto,
        DynamoToolChoice::None => sglang_processor::BeamToolChoice::None,
        DynamoToolChoice::Required => sglang_processor::BeamToolChoice::Required,
        DynamoToolChoice::Named(name) => sglang_processor::BeamToolChoice::Named(name.clone()),
    };
    let has_other_constraint = [
        sampling.regex.as_deref(),
        sampling.ebnf.as_deref(),
        sampling.structural_tag.as_deref(),
    ]
    .into_iter()
    .any(|v| v.is_some_and(|s| !s.is_empty()));
    let plan = sglang_processor::plan_beam_grammar(&sglang_processor::BeamGrammarInput {
        is_beam_reasoning: ctx.is_beam_reasoning,
        is_beam_tools: ctx.is_beam_tools,
        thinking: ctx.thinking,
        prompt_prefix: ctx.rendered_prefix.unwrap_or_default(),
        tools: &beam_tools,
        tool_choice: &beam_choice,
        parallel_tool_calls: ctx.parallel_tool_calls,
        enable_turn_grammar: ctx.state.server_args.grammar_backend.as_deref() == Some("xgrammar")
            && ctx.state.server_args.enable_response_template_turn_grammar,
        existing_json_schema: sampling.json_schema.as_deref(),
        has_other_constraint,
        thinking_closers: ctx.state.beam_thinking_closers(),
    })
    .map_err(|error| error.to_string())?;
    if plan.clear_json_schema {
        sampling.json_schema = None;
    }
    if let Some(schema) = plan.json_schema {
        sampling.json_schema = Some(schema);
    }
    if let Some(tag) = plan.structural_tag {
        sampling.structural_tag = Some(tag);
    }
    if plan.reasoning_in_grammar {
        sampling.custom_params.get_or_insert_default().insert(
            sglang_processor::REASONING_IN_GRAMMAR_KEY.into(),
            crate::message::sampling::CustomParamValue::Bool(true),
        );
    }
    if plan.json_call_array {
        *parser = Some(sglang_processor::BEAM_JSON_ARRAY_PARSER.into());
    } else if plan.skip_tool_extraction {
        *parser = None;
    }
    let call_token_id = ctx
        .is_beam_tools
        .then(|| {
            ctx.state
                .openai_chat
                .as_ref()
                .and_then(|chat| chat.token_id(sglang_processor::BEAM_TOOL_CLOSE_TOKEN))
        })
        .flatten();
    let settlement = BeamStopSettlementConfig {
        tool_grammar: plan.tool_grammar,
        grammar_start: plan.grammar_start,
        no_stop_trim: sampling.no_stop_trim,
        call_token_id,
        caller_stop_token_ids: sampling.stop_token_ids.clone().unwrap_or_default(),
        prompt_prefix: ctx.rendered_prefix.unwrap_or_default().to_owned(),
        thinking_closers: ctx.state.beam_thinking_closers(),
    };
    let json_keys = if plan.constrained && ctx.is_beam_tools {
        sglang_processor::beam_json_param_keys(&tool_definition_values(Some(ctx.tools)))
    } else {
        HashMap::new()
    };
    Ok(BeamChatSetup {
        grammar_start: plan.grammar_start,
        constrained: plan.constrained,
        clear_require_reasoning: plan.clear_require_reasoning,
        json_keys,
        settlement: settlement.active().then(|| Box::new(settlement)),
    })
}

async fn chat_completions(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    body: Bytes,
) -> Response {
    if let Some(response) = lowered::chat(&state, &headers, &body).await {
        return response;
    }
    // The lowerer validates `n`; fallback must preserve null and large-number
    // errors before Dynamo's narrower request type can erase or reject them.
    if let Some(message) = n_error(&body) {
        return openai_error(StatusCode::BAD_REQUEST, message, false);
    }
    let ChatBody {
        request:
            ChatRequest {
                request,
                skip_special_tokens,
                separate_reasoning,
                regex,
                ebnf,
                structural_tag,
                no_stop_trim,
                stop_token_ids,
                routing,
                ..
            },
        raw,
    } = match Json::from_bytes(&body) {
        Ok(Json(body)) => body,
        Err(rejection) => {
            return openai_error(StatusCode::BAD_REQUEST, rejection.body_text(), false);
        }
    };
    let tool_choice = dynamo_tool_choice(&request.tool_choice);
    let is_beam_tools = state.server_args.tool_call_parser.as_deref() == Some("beam");
    let tools = collect_effective_chat_tools_async(&state, &raw).await;
    // Python logs the request once its request model and `_validate_request`
    // accept it, so only the checks this server shares with them (`n` above,
    // messages, media for a text-only model, tool definitions, tool choice)
    // come first; a request this server goes on to refuse, or to serve where
    // Python would refuse it, is logged.
    if state.core.logs_openai_requests()
        && !request.messages.is_empty()
        && (state.server_args.model_is_multimodal() || !has_media_part(&raw["messages"]))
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
    if request.messages.is_empty() {
        return openai_error(StatusCode::BAD_REQUEST, "messages cannot be empty", false);
    }
    let (images, videos) = match chat_media(
        &request.messages,
        state.server_args.model_config.is_multimodal,
    ) {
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
        Err((status, message)) => return openai_error(status, message, false),
    };
    let tools_enabled = !tools.is_empty() && tool_choice != DynamoToolChoice::None;
    let sampling_parser = (tools_enabled && !is_beam_tools)
        .then(|| state.server_args.tool_call_parser.clone())
        .flatten();
    let mut parser = tools_enabled
        .then(|| state.server_args.tool_call_parser.clone())
        .flatten();
    if tools_enabled && !is_beam_tools && parser.is_none() {
        return openai_error(
            StatusCode::BAD_REQUEST,
            "tool calls require --tool-call-parser",
            false,
        );
    }
    let grammar_reasoning_parser = state.server_args.reasoning_parser.clone();
    let output_reasoning_parser = grammar_reasoning_parser
        .clone()
        .filter(|_| separate_reasoning.unwrap_or(true));
    let tools = (!tools.is_empty()).then_some(tools);
    let tools_slice = tools.as_deref().unwrap_or_default();

    // Python's chat-layer facts for the served template, and whether the
    // reply starts in reasoning, as Python decides it from the request.
    let chat_model = served_chat_model(state.chat_formatter.as_ref(), &state.server_args);
    let force_reasoning = chat_model.request_thinking(
        grammar_reasoning_parser.as_deref(),
        &raw,
        &state.server_args.default_chat_template_kwargs,
    );
    // `ReasoningParser`: a continued assistant turn's text is its previous content.
    let previous_content = sglang_processor::continues_final_message(&raw)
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
        grammar_reasoning_parser.as_deref(),
        state.server_args.tool_call_parser.as_deref(),
    ) {
        Ok(None) => None,
        Ok(Some(output)) => match output.for_request(
            &raw,
            &state.server_args.default_chat_template_kwargs,
            grammar_reasoning_parser.is_some(),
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
    let (request, rendered) = match prepare_chat_request(&state, raw, request).await {
        Ok(prepared) => prepared,
        Err(response) => return response,
    };

    let mut sampling = match chat_sampling(
        &request,
        SamplingDefaults::CHAT,
        sampling_parser.as_deref(),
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
    if let Some(skip_special_tokens) = skip_special_tokens {
        sampling.skip_special_tokens = skip_special_tokens;
    }
    let mut needs_sampling_reverify = false;
    if let Some(regex) = regex.filter(|s| !s.is_empty()) {
        sampling.regex = Some(regex);
        needs_sampling_reverify = true;
    }
    if let Some(ebnf) = ebnf.filter(|s| !s.is_empty()) {
        sampling.ebnf = Some(ebnf);
        needs_sampling_reverify = true;
    }
    if let Some(tag) = structural_tag.filter(|s| !s.is_empty()) {
        sampling.structural_tag = Some(tag);
        needs_sampling_reverify = true;
    }
    if let Some(no_stop_trim) = no_stop_trim {
        sampling.no_stop_trim = no_stop_trim;
    }
    if let Some(ids) = stop_token_ids {
        sampling.stop_token_ids.get_or_insert_default().extend(ids);
        needs_sampling_reverify = true;
    }
    if needs_sampling_reverify
        && let Err(error) = sampling.normalize(
            state.server_args.skip_tokenizer_init,
            state.server_args.model_config.vocab_size,
        )
    {
        return openai_error(StatusCode::BAD_REQUEST, error.to_string(), false);
    }

    if chat_model.keeps_special_tokens(grammar_reasoning_parser.as_deref())
        || (is_beam_tools && tools_enabled)
    {
        sampling.skip_special_tokens = false;
    }

    let is_beam_reasoning = grammar_reasoning_parser.as_deref() == Some("beam");
    let rendered_prefix = (is_beam_reasoning || is_beam_tools)
        .then(|| format!("{}{}", rendered.prompt.as_str(), rendered.continuation));
    let beam_setup = match apply_beam_chat_grammar(
        &BeamGrammarContext {
            state: &state,
            is_beam_reasoning,
            is_beam_tools,
            tools_enabled,
            tools: tools_slice,
            tool_choice: &tool_choice,
            thinking: force_reasoning == Some(true),
            parallel_tool_calls: request.parallel_tool_calls.unwrap_or(true),
            rendered_prefix: rendered_prefix.as_deref(),
        },
        &mut sampling,
        &mut parser,
    ) {
        Ok(setup) => setup,
        Err(message) => return openai_error(StatusCode::BAD_REQUEST, message, false),
    };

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
    let continuous_usage_stats = request
        .stream_options
        .is_some_and(|options| options.continuous_usage_stats);
    let mut submitted = Vec::with_capacity(choices_per_prompt);

    let prompt_stub_tokens = chat_model.unreported_prompt_tokens() as u32;
    let gemma4_reasoning_prefilled = rendered.continuation.is_empty()
        && prompt_opens_gemma4_reasoning(
            grammar_reasoning_parser.as_deref(),
            rendered.prompt.as_str(),
        );
    let reasoning_options = ReasoningOptions {
        force_reasoning: gemma4_reasoning_prefilled
            .then_some(true)
            .or(force_reasoning),
        previous_content,
        rendered_prefix,
        beam: BeamReasoningOptions {
            constrained: beam_setup.constrained,
            json_keys: beam_setup.json_keys,
            grammar_start: beam_setup.grammar_start,
            thinking_closers: state.beam_thinking_closers(),
        },
        ..Default::default()
    };
    let mut prompt = Some(Box::new(rendered));
    for index in 0..choices_per_prompt {
        let rid = Rid::from_client(&format!("{response_id}-{index}"));
        let choice_prompt = if index + 1 == choices_per_prompt {
            prompt.take().expect("last chat choice owns the prompt")
        } else {
            prompt
                .as_ref()
                .expect("chat prompt exists until the last choice")
                .clone()
        };
        let native = GenerateRequest {
            rid: rid.clone(),
            chat_prompt: Some(choice_prompt),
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
            require_reasoning: reasoning_options.force_reasoning == Some(true)
                && !beam_setup.clear_require_reasoning,
            mm: (!images.is_empty() || !videos.is_empty()).then(|| {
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

    let is_beam_route = is_beam_reasoning
        || is_beam_tools
        || parser.as_deref() == Some(sglang_processor::BEAM_JSON_ARRAY_PARSER);
    let parsing = match deepseek {
        Some(options) => OutputParsing::DeepSeek(options),
        None => OutputParsing::Text {
            reasoning_parser: output_reasoning_parser,
            reasoning_options,
            tool_parser: parser,
            tools,
            beam_settlement: beam_setup.settlement,
        },
    };
    if stream {
        let event_stream = chat_event_stream_with_options(
            submitted,
            parsing,
            ChatStreamOptions {
                response_id,
                model,
                created,
                want_logprobs,
                include_usage,
                continuous_usage_stats,
                prompt_stub_tokens,
                tool_choice: stream_tool_choice,
                uses_tool_call_structural_tag,
                parallel_tool_calls,
                service_tier,
                cache_report: state.server_args.enable_cache_report,
                is_beam_route,
                emit_abort_finish_reason: true,
            },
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
fn chat_media<T: serde::Serialize>(
    messages: &T,
    is_multimodal: bool,
) -> Result<(Vec<MmItem>, Vec<MmItem>), String> {
    let messages = serde_json::to_value(messages).unwrap_or_default();
    if !contains_media(&messages) {
        return Ok((Vec::new(), Vec::new()));
    }
    if !is_multimodal {
        return Err("image, audio, video, and file message content is not supported".into());
    }
    if contains_audio_or_file(&messages) {
        return Err("audio and file message content is not supported".into());
    }
    let source = |urls: Vec<String>| urls.into_iter().map(MmItem::Source).collect();
    let images = sglang_processor::extract_images(&messages)?;
    let videos = sglang_processor::extract_videos(&messages)?;
    Ok((source(images), source(videos)))
}

/// Render the chat template for an OpenAI request, mapping a missing
/// formatter or a render failure to the standard 400.
pub(super) async fn prepare_chat_request(
    state: &AppState,
    body: Value,
    mut request: CreateChatCompletionRequest,
) -> Result<(CreateChatCompletionRequest, RenderedChat), Response> {
    let Some(formatter) = state.chat_formatter.as_ref() else {
        return Err(openai_error(
            StatusCode::BAD_REQUEST,
            "this model has no usable chat template",
            false,
        ));
    };
    let mut rendered = prepare_chat_prompt(
        formatter,
        body,
        &mut request,
        &state.server_args.default_chat_template_kwargs,
    )
    .map_err(|message| openai_error(StatusCode::BAD_REQUEST, message, false))?;
    sglang_processor::apply_continuation_opener(
        state.server_args.reasoning_parser.as_deref(),
        rendered.prompt.as_str(),
        &mut rendered.continuation,
    );
    Ok((request, rendered))
}

/// Merge the template's stops into `request` and render its prompt from the
/// raw `body` (whose `chat_template_kwargs` the renderer reads); the
/// chat-shaped frontends (OpenAI, Anthropic) share this step.
pub(crate) fn prepare_chat_prompt(
    formatter: &ChatFormatter,
    body: Value,
    request: &mut CreateChatCompletionRequest,
    defaults: &super::ChatTemplateKwargs,
) -> Result<RenderedChat, String> {
    // Template stops first, then the request's own — Python
    // `_apply_conversation_template` (`conv.stop_str` + `request.stop`). A
    // token-id stop cannot be merged into the string list (Python has no such
    // field), so it is kept alone.
    merge_template_stops(request, formatter);
    render_chat(formatter, body, request, defaults)
        .map_err(|error| format!("chat template render failed: {error}"))
}

/// Python `_validate_media_content`'s test for a text-only model: a message
/// content part of a media type, counting `input_audio`, which Python's
/// request model turns into an `audio_url` part.
fn has_media_part(messages: &Value) -> bool {
    messages.as_array().is_some_and(|messages| {
        messages.iter().any(|message| {
            message["content"].as_array().is_some_and(|parts| {
                parts.iter().any(|part| {
                    matches!(
                        part["type"].as_str(),
                        Some("image_url" | "video_url" | "audio_url" | "input_audio")
                    )
                })
            })
        })
    })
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
        beam_settlement: Option<Box<BeamStopSettlementConfig>>,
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
                beam_settlement,
            } => {
                let settled;
                let raw_text = if let Some(settlement) = beam_settlement.as_ref() {
                    let mut text = output.text.clone();
                    let tool_vals = tool_definition_values(tools.as_deref());
                    sglang_processor::settle_beam_stop(
                        settlement,
                        &mut text,
                        &output.text,
                        output
                            .finish_reason
                            .as_ref()
                            .and_then(FinishReason::kind_name),
                        matched_stop_token_id(&output),
                        &tool_vals,
                    );
                    settled = text;
                    settled.as_str()
                } else {
                    output.text.as_str()
                };
                // Split reasoning markers out of the content first (Python splits
                // before tool-call parsing too), then parse tool calls on the clean
                // normal text.
                let (reasoning_text, text, answer_opened) = split_reasoning_with_answer_opened(
                    reasoning_parser.as_deref(),
                    reasoning_options,
                    raw_text,
                    output.stop_trimmed_token_ids(),
                );
                let beam_ctx = BeamToolContext {
                    constrained: reasoning_options.beam.constrained,
                    prefix: reasoning_options
                        .rendered_prefix
                        .as_deref()
                        .unwrap_or_default(),
                    answer_opened: None,
                    thinking_closers: reasoning_options.beam.thinking_closers,
                };
                let (content, tool_calls) = parse_chat_tool_calls(
                    text,
                    tool_parser.as_deref().filter(|_| !answer_opened),
                    tools.as_deref(),
                    parallel_tool_calls,
                    &beam_ctx,
                )
                .await;
                let finish_reason = match (&tool_calls, stopped(&output)) {
                    (Some(_), true) => Some(OpenAIFinishReason::ToolCalls),
                    _ => finish_reason,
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

struct ChatStreamOptions {
    response_id: String,
    model: String,
    created: u32,
    want_logprobs: bool,
    include_usage: bool,
    continuous_usage_stats: bool,
    prompt_stub_tokens: u32,
    tool_choice: Option<ChatCompletionToolChoiceOption>,
    uses_tool_call_structural_tag: bool,
    parallel_tool_calls: bool,
    service_tier: Option<ChatServiceTier>,
    cache_report: bool,
    is_beam_route: bool,
    emit_abort_finish_reason: bool,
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
    chat_event_stream_with_options(
        submitted,
        parsing,
        ChatStreamOptions {
            response_id,
            model,
            created,
            want_logprobs,
            include_usage,
            continuous_usage_stats: false,
            prompt_stub_tokens,
            tool_choice,
            uses_tool_call_structural_tag,
            parallel_tool_calls,
            service_tier,
            cache_report,
            is_beam_route: false,
            emit_abort_finish_reason: false,
        },
    )
}

fn chat_event_stream_with_options(
    submitted: Vec<(usize, CoreCall)>,
    parsing: OutputParsing,
    options: ChatStreamOptions,
) -> impl futures::Stream<Item = String> {
    let ChatStreamOptions {
        response_id,
        model,
        created,
        want_logprobs,
        include_usage,
        continuous_usage_stats,
        prompt_stub_tokens,
        tool_choice,
        uses_tool_call_structural_tag,
        parallel_tool_calls,
        service_tier,
        cache_report,
        is_beam_route,
        emit_abort_finish_reason,
    } = options;
    let count = submitted.len();
    let (reasoning_parser, reasoning_options, parser, tools, beam_settlement, deepseek) =
        match parsing {
            OutputParsing::Text {
                reasoning_parser,
                reasoning_options,
                tool_parser,
                tools,
                beam_settlement,
            } => (
                reasoning_parser,
                reasoning_options,
                tool_parser,
                tools,
                beam_settlement,
                None,
            ),
            OutputParsing::DeepSeek(options) => (
                None,
                ReasoningOptions::default(),
                None,
                None,
                None,
                Some(options),
            ),
        };
    let recipe_parses = deepseek.is_some();
    let is_beam_stream = !recipe_parses
        && (is_beam_route
            || reasoning_parser.as_deref() == Some("beam")
            || matches!(
                parser.as_deref(),
                Some("beam") | Some(sglang_processor::BEAM_JSON_ARRAY_PARSER)
            ));
    let beam_wire = is_beam_stream && emit_abort_finish_reason;
    let has_tool_parser = parser.is_some() && !recipe_parses;
    let has_beam_tool_parser = !recipe_parses
        && matches!(
            parser.as_deref(),
            Some("beam") | Some(sglang_processor::BEAM_JSON_ARRAY_PARSER)
        );
    let beam_constrained = reasoning_options.beam.constrained;
    let beam_thinking_closers = reasoning_options.beam.thinking_closers;
    let beam_prefix = reasoning_options
        .rendered_prefix
        .clone()
        .unwrap_or_default();
    let settlement_tools = beam_settlement
        .as_ref()
        .map(|_| tool_definition_values(tools.as_deref()))
        .unwrap_or_default();
    let needs_answer_opened = reasoning_parser.as_deref() == Some("beam")
        && parser.is_some()
        && !recipe_parses
        && (beam_constrained
            || reasoning_options.beam.grammar_start == Some(BeamGrammarStart::AtAnswer));
    let answer_opened = needs_answer_opened.then(|| {
        Arc::new(
            (0..count)
                .map(|_| AtomicBool::new(false))
                .collect::<Vec<_>>(),
        )
    });
    let answer_opened_tx = answer_opened.clone();
    let raw = async_stream::stream! {
        let count = submitted.len();
        let mut streams = Vec::with_capacity(count);
        let mut prompt_tokens = 0u32;
        let mut cached_tokens = 0u32;
        let mut completion_tokens_by_choice = vec![0u64; count];
        let mut reasoning_tokens_by_choice = vec![0u64; count];
        let mut raw_outputs = beam_settlement
            .as_ref()
            .filter(|s| s.needs_full_output())
            .map(|_| vec![String::new(); count])
            .unwrap_or_default();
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
            let mut output = match event {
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
            if let Some(settlement) = beam_settlement.as_ref() {
                if settlement.needs_full_output() {
                    raw_outputs[index].push_str(&output.text);
                }
                if let Some(finish_type) =
                    output.finish_reason.as_ref().and_then(FinishReason::kind_name)
                {
                    let matched_id = matched_stop_token_id(&output);
                    let raw_full = raw_outputs.get(index).map(String::as_str).unwrap_or("");
                    sglang_processor::settle_beam_stop(
                        settlement,
                        &mut output.text,
                        raw_full,
                        Some(finish_type),
                        matched_id,
                        &settlement_tools,
                    );
                }
            }
            if prompt_tokens == 0 {
                prompt_tokens = output.prompt_tokens.saturating_sub(prompt_stub_tokens);
            }
            // Python reports the first choice's latest cached tokens.
            if index == 0 {
                cached_tokens = output.cached_tokens;
            }
            completion_tokens_by_choice[index] =
                completion_tokens_by_choice[index].saturating_add(output.completion_tokens);
            reasoning_tokens_by_choice[index] = output.reasoning_tokens;
            let is_beam_abort = is_beam_stream
                && output
                    .finish_reason
                    .as_ref()
                    .and_then(FinishReason::kind_name)
                    == Some("abort");
            let step_usage = (is_beam_stream && continuous_usage_stats).then(|| {
                completion_usage(
                    prompt_tokens,
                    u32::try_from(completion_tokens_by_choice[index]).unwrap_or(u32::MAX),
                    reasoning_tokens_by_choice[index],
                    cache_report.then_some(output.cached_tokens),
                )
            });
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
                if let Some(flags) = answer_opened_tx.as_ref()
                    && reasoning_splitters[index].answer_opened()
                {
                    flags[index].store(true, Ordering::Release);
                }
                let mut remaining_logprobs = step_logprobs(&output, want_logprobs, is_beam_stream);
                if !reasoning_text.is_empty() {
                    emitted.push(ChatChoiceStream {
                        index: u32::try_from(index).unwrap_or(u32::MAX),
                        delta: chat_delta(None, None, None, Some(reasoning_text)),
                        finish_reason: None,
                        logprobs: remaining_logprobs.take(),
                    });
                }
                if !normal_text.is_empty() {
                    emitted.push(ChatChoiceStream {
                        index: u32::try_from(index).unwrap_or(u32::MAX),
                        delta: chat_delta(Some(normal_text), None, None, None),
                        finish_reason: None,
                        logprobs: remaining_logprobs.take(),
                    });
                }
                if is_beam_stream && let Some(logprobs) = remaining_logprobs {
                    emitted.push(ChatChoiceStream {
                        index: u32::try_from(index).unwrap_or(u32::MAX),
                        delta: chat_delta(None, None, None, None),
                        finish_reason: None,
                        logprobs: Some(logprobs),
                    });
                }
            } else {
                let logprobs = step_logprobs(&output, want_logprobs, is_beam_stream);
                if !is_beam_stream || !output.text.is_empty() || logprobs.is_some() {
                    emitted.push(ChatChoiceStream {
                        index: u32::try_from(index).unwrap_or(u32::MAX),
                        delta: chat_delta(
                            (!output.text.is_empty()).then_some(output.text),
                            None,
                            None,
                            None,
                        ),
                        finish_reason: None,
                        logprobs,
                    });
                }
            };
            // Flush the choice's buffered reasoning tail before its terminal
            // frame (Python `parse_stream_end`, which skips aborts — abort
            // frames already became error chunks above). Both columns flush:
            // some parsers buffer the answer text until EOF.
            if reasoning_enabled && finish_reason.is_some() && !is_beam_abort {
                let (reasoning_tail, normal_tail) = reasoning_splitters[index].finish();
                if let Some(flags) = answer_opened_tx.as_ref()
                    && reasoning_splitters[index].answer_opened()
                {
                    flags[index].store(true, Ordering::Release);
                }
                if !reasoning_tail.is_empty() {
                    emitted.push(ChatChoiceStream {
                        index: u32::try_from(index).unwrap_or(u32::MAX),
                        delta: chat_delta(None, None, None, Some(reasoning_tail)),
                        finish_reason: None,
                        logprobs: None,
                    });
                }
                if !normal_tail.is_empty() {
                    emitted.push(ChatChoiceStream {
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
            if is_beam_stream && !has_tool_parser && finish_reason.is_some() {
                emitted.push(ChatChoiceStream {
                    index: u32::try_from(index).unwrap_or(u32::MAX),
                    delta: chat_delta(None, None, None, None),
                    finish_reason,
                    logprobs: None,
                });
            } else {
                match emitted.last_mut() {
                    Some(last) => last.finish_reason = finish_reason,
                    None if (recipe_parses || is_beam_stream) && finish_reason.is_none() => {}
                    None => emitted.push(ChatChoiceStream {
                        index: u32::try_from(index).unwrap_or(u32::MAX),
                        delta: chat_delta(None, None, None, None),
                        finish_reason,
                        logprobs: None,
                    }),
                }
            }
            let emitted_len = emitted.len();
            for (pos, choice) in emitted.into_iter().enumerate() {
                let has_payload = choice.delta.content.is_some()
                    || choice.delta.reasoning_content.is_some()
                    || choice.delta.tool_calls.is_some()
                    || choice.logprobs.is_some();
                let may_flush_tool_content = has_beam_tool_parser && choice.finish_reason.is_some();
                let usage = (has_payload || may_flush_tool_content)
                    .then(|| step_usage.clone())
                    .flatten();
                let abort_event = (is_beam_abort && pos + 1 == emitted_len)
                    .then(|| sglang_processor::ABORT_FINISH_EVENT.to_owned());
                yield Annotated {
                    data: Some(CreateChatCompletionStreamResponse {
                        id: response_id.clone(),
                        choices: vec![choice],
                        created,
                        model: model.clone(),
                        service_tier: service_tier.clone(),
                        system_fingerprint: None,
                        object: "chat.completion.chunk".into(),
                        usage,
                    }),
                    id: None,
                    event: abort_event,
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
                        u32::try_from(
                            completion_tokens_by_choice
                                .iter()
                                .copied()
                                .fold(0u64, u64::saturating_add),
                        )
                        .unwrap_or(u32::MAX),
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
        let beam_ctx = BeamToolContext {
            constrained: beam_constrained,
            prefix: &beam_prefix,
            answer_opened,
            thinking_closers: beam_thinking_closers,
        };
        tool_call_stream_with_beam_context(
            &parser,
            tool_choice,
            tools,
            uses_tool_call_structural_tag,
            &beam_ctx,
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
                let is_abort =
                    item.event.as_deref() == Some(sglang_processor::ABORT_FINISH_EVENT);
                let null_usage =
                    item.event.as_deref() == Some(sglang_processor::BEAM_NULL_USAGE_EVENT);
                yield serialize_chat_stream_response(response, beam_wire, is_abort, null_usage);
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
        Some(FinishReason::Known(FinishKind::Stop { matched })) => {
            DeepSeekFinish::Stop(match matched {
                Some(Matched::Token(id)) => Some(DeepSeekStopMatch::Token(*id)),
                Some(Matched::Str(stop)) => Some(DeepSeekStopMatch::Text(stop)),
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
        Some(FinishReason::Known(FinishKind::Stop { .. }))
    )
}

fn matched_stop_token_id(output: &CoreOutput) -> Option<i64> {
    match output.finish_reason.as_ref() {
        Some(FinishReason::Known(FinishKind::Stop {
            matched: Some(Matched::Token(id)),
        })) => Some(*id),
        _ => None,
    }
}

fn step_logprobs(
    output: &CoreOutput,
    want_logprobs: bool,
    is_beam_stream: bool,
) -> Option<ChatChoiceLogprobs> {
    if !want_logprobs {
        return None;
    }
    if is_beam_stream
        && output
            .extras
            .as_deref()
            .is_none_or(|extras| extras.out_lp_val.is_empty())
    {
        return None;
    }
    Some(chat_logprobs(output.extras.as_deref()))
}

fn serialize_chat_stream_response(
    response: &CreateChatCompletionStreamResponse,
    beam_wire: bool,
    is_abort: bool,
    null_usage: bool,
) -> String {
    let mut response = serde_json::to_value(response).expect("OpenAI response must serialize");
    if let Some(delta) = response
        .pointer_mut("/choices/0/delta")
        .and_then(serde_json::Value::as_object_mut)
    {
        delta
            .entry("reasoning_content")
            .or_insert(serde_json::Value::Null);
    }
    if beam_wire {
        if let Some(usage) = response
            .get_mut("usage")
            .and_then(serde_json::Value::as_object_mut)
        {
            let reasoning = usage
                .get("completion_tokens_details")
                .and_then(|d| d.get("reasoning_tokens"))
                .cloned()
                .unwrap_or_else(|| serde_json::Value::from(0));
            usage.insert("reasoning_tokens".into(), reasoning);
            usage
                .entry("prompt_tokens_details")
                .or_insert(serde_json::Value::Null);
        } else if null_usage && let Some(root) = response.as_object_mut() {
            root.insert("usage".into(), serde_json::Value::Null);
        }
        if is_abort
            && let Some(choices) = response
                .get_mut("choices")
                .and_then(serde_json::Value::as_array_mut)
        {
            for choice in choices {
                if let Some(choice) = choice.as_object_mut()
                    && choice.get("finish_reason").is_some_and(|v| !v.is_null())
                {
                    choice.insert(
                        "finish_reason".into(),
                        serde_json::Value::String("abort".into()),
                    );
                }
            }
        }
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
pub(crate) fn served_chat_model(
    formatter: Option<&super::ChatFormatter>,
    server_args: &ServerArgs,
) -> ChatModel {
    ChatModel {
        model_type: server_args.model_config.model_type.clone(),
        ..formatter.map(ChatModel::for_formatter).unwrap_or_default()
    }
}

/// V4, GLM-5.3 and Qwen3.8 prefill `<think>` (Qwen3.8 with a newline) when
/// thinking, and a Gemma 4 template can open the thought channel after a tool
/// reply, so the generated stream has no opening marker.
pub(crate) fn starts_in_reasoning(reasoning_parser: Option<&str>, prompt: &str) -> bool {
    prompt_opens_gemma4_reasoning(reasoning_parser, prompt)
        || (matches!(
            reasoning_parser,
            Some("deepseek-v4" | "deepseek_v4" | "deepseekv4" | "glm45" | "qwen3")
        ) && prompt.trim_end_matches('\n').ends_with("<think>"))
}

/// The chat route decides `<think>` from the request, as Python does, but
/// Gemma 4's open channel only shows in the rendered prompt.
pub(crate) fn prompt_opens_gemma4_reasoning(reasoning_parser: Option<&str>, prompt: &str) -> bool {
    reasoning_parser.is_some_and(is_gemma4_reasoning_parser)
        && prompt.ends_with(GEMMA4_REASONING_START)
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
        assert!(chat_media(&messages, false).is_err());
        let audio = serde_json::json!([{"role": "user", "content": [
            {"type": "audio_url", "audio_url": {"url": "s"}}
        ]}]);
        assert!(chat_media(&audio, true).is_err());
        let text = serde_json::json!([{"role": "user", "content": "plain"}]);
        let (images, videos) = chat_media(&text, false).unwrap();
        assert!(images.is_empty() && videos.is_empty());
        for part in [
            serde_json::json!({"type": "image_url", "image_url": null, "uuid": "cached"}),
            serde_json::json!({"type": "video_url", "video_url": {}}),
        ] {
            let no_url = serde_json::json!([{"role": "user", "content": [part]}]);
            assert!(chat_media(&no_url, true).is_err(), "{no_url}");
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
            beam_settlement: None,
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
                beam_thinking_closers: state.beam_thinking_closers(),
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
                beam_thinking_closers: state.beam_thinking_closers(),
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
                openai_chat: None,
                schema_validator: None,
                beam_thinking_closers: Default::default(),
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
}
