//! `/v1/chat/completions`, as `serving_chat.py` serves it. The host renders
//! the prompt; this builds everything around it.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use serde::Deserialize;
use serde_json::{Map, Value, json};
use sglang_api_types::api::v1::{
    GenerateMetaInfo, GenerateRequest, GenerateResponse, GenerateStreamError, ImagesConfig,
    Int64List, LogprobEntry, NullableTopLogprobs, SamplingParams, SamplingParamsOrList, TokenIds,
    TokenIdsOrList, WatermarkRequestConfig, sampling_params_or_list, string_or_list,
    token_ids_or_list,
};

use super::kimi_k3_wire::{self, ChatWire, KimiK3Wire};
use super::request::{
    OneOrList, ResponseFormat, StreamOptions, custom_labels, default_model, format_json_schema,
    lax_bool, lora_path, one, usage_flags, yes,
};
use super::wire::{
    Reply, StreamState, abort_event, abort_status, cached_per_prompt, client_abort_reply,
    finish_fields, logprob_slice, logprobs_length, now, unary_reply, unary_response,
};
use super::{OPENAI_MAX_N, OpenAiHeaders, OpenAiSettings, OpenAiTokenizer, Unsupported};
use crate::think::{ReasoningDefault, ReasoningOptions, ThinkConfig, ThinkDetector, think_config};

use crate::tool_call::{ToolCallItem, ToolDetector, tool_call_id, tool_detector};
mod tools;

use tools::{ConstraintContext, RequestTools, TagParser, ToolChoice};

#[cfg(feature = "render")]
mod deepseek;
/// Without `render` there is no recipe: requests whose output it would parse
/// fall back.
#[cfg(not(feature = "render"))]
mod deepseek {
    use serde_json::Value;
    use sglang_api_types::api::v1::{GenerateMetaInfo, GenerateResponse};

    use super::{ChatModel, OpenAiSettings, ToolCallItem, Unsupported};

    pub(super) enum DeepSeekParsing {}

    pub(super) fn parsing(
        model: &ChatModel,
        settings: &OpenAiSettings,
        _request: &Value,
        _has_tools: bool,
    ) -> Result<Option<DeepSeekParsing>, Unsupported> {
        match model.recipe_parses_output(
            settings.reasoning_parser.as_deref(),
            settings.tool_call_parser.as_deref(),
        )? {
            true => Err(Unsupported("reasoning_parser")),
            false => Ok(None),
        }
    }

    impl DeepSeekParsing {
        pub(super) fn unary(&self, _: &GenerateResponse) -> (String, String, Vec<ToolCallItem>) {
            match *self {}
        }

        pub(super) fn stream(
            &mut self,
            _: u64,
            _: &GenerateResponse,
            _: &GenerateMetaInfo,
            _: Option<&str>,
            _: bool,
        ) -> ((String, String, Vec<ToolCallItem>), bool) {
            match *self {}
        }
    }
}

/// Facts about the served model that Python's chat layer reads.
#[derive(Debug, Clone, Default, Deserialize)]
pub struct ChatModel {
    /// The checkpoint's HF `model_type`, independent of the chosen template.
    pub model_type: Option<String>,
    /// `get_model().context_length`.
    pub context_length: Option<u64>,
    /// `model_config.get_default_sampling_params()` under `--sampling-defaults model`.
    pub generation_config: Map<String, Value>,
    /// The chat template always reasons: `template_detection` resolves its
    /// reasoning config to `special_case="always"`.
    #[serde(default)]
    pub always_thinks: bool,
    /// The kwarg that turns the chat template's reasoning on and off, with its
    /// default: `template_detection`'s `toggle_param` and `default_enabled`.
    #[serde(default)]
    pub reasoning_toggle: Option<ReasoningToggle>,
    /// `chat_encoding_spec`, the encoder SGLang renders the model with; the
    /// OpenAI layer special-cases `"kimi_k3"`, and recipe parses `"dsv4"` and
    /// `"dsv41"` output.
    #[serde(default)]
    pub chat_encoding_spec: Option<String>,
    /// The served DeepSeek-V4 / V4.1 checkpoint, whose output recipe parses
    /// with its tokenizer.
    #[cfg(feature = "render")]
    #[serde(skip)]
    pub deepseek: Option<crate::DeepSeekOutput>,
}

/// Why recipe cannot parse a DeepSeek model's output under the server's parsers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum DeepSeekOutputError {
    /// Python rejects this at startup.
    #[error("a DeepSeek reasoning or tool-call parser is mixed with another model's parser")]
    MixedParsers,
    #[error("DeepSeek output parsing needs the checkpoint's tokenizer.json")]
    NoTokenizer,
}

impl From<DeepSeekOutputError> for Unsupported {
    fn from(error: DeepSeekOutputError) -> Self {
        match error {
            DeepSeekOutputError::MixedParsers => Unsupported("reasoning_parser"),
            DeepSeekOutputError::NoTokenizer => Unsupported("no_tokenizer"),
        }
    }
}

impl ChatModel {
    /// What `template_detection` and `chat_encoding_spec` resolve for
    /// `formatter`; the host fills in the rest.
    #[cfg(feature = "render")]
    pub fn for_formatter(formatter: &crate::ChatFormatter) -> Self {
        use crate::{ChatFormatter, DeepSeekOutput};
        let deepseek = |v41, tokenizer: &Option<Arc<crate::DeepSeekTokenizer>>| {
            tokenizer
                .clone()
                .map(|tokenizer| DeepSeekOutput::new(v41, tokenizer))
        };
        let (chat_encoding_spec, deepseek) = match formatter {
            ChatFormatter::KimiK3 => (Some("kimi_k3"), None),
            ChatFormatter::DeepSeekV4(tokenizer) => (Some("dsv4"), deepseek(false, tokenizer)),
            ChatFormatter::DeepSeekV41(tokenizer) => (Some("dsv41"), deepseek(true, tokenizer)),
            _ => (None, None),
        };
        Self {
            always_thinks: formatter.always_thinks(),
            reasoning_toggle: formatter.reasoning_toggle().map(|(param, enabled)| {
                ReasoningToggle {
                    toggle_param: param.to_owned(),
                    default_enabled: enabled,
                }
            }),
            chat_encoding_spec: chat_encoding_spec.map(str::to_owned),
            deepseek,
            ..Self::default()
        }
    }

    /// `ADAPTER_OUTPUT_PARSERS`: whether recipe parses the output in place of
    /// the server's parsers, once one of the model's DeepSeek parsers is set.
    fn recipe_parses_output(
        &self,
        reasoning_parser: Option<&str>,
        tool_call_parser: Option<&str>,
    ) -> Result<bool, DeepSeekOutputError> {
        let (reasoning, tool) = match self.chat_encoding_spec.as_deref() {
            Some("dsv4") => ("deepseek-v4", "deepseekv4"),
            Some("dsv41") => ("deepseek-v41", "deepseekv41"),
            _ => return Ok(false),
        };
        if reasoning_parser != Some(reasoning) && tool_call_parser != Some(tool) {
            return Ok(false);
        }
        match reasoning_parser.is_none_or(|name| name == reasoning)
            && tool_call_parser.is_none_or(|name| name == tool)
        {
            true => Ok(true),
            false => Err(DeepSeekOutputError::MixedParsers),
        }
    }

    /// The checkpoint whose output recipe parses under the server's parsers
    /// (`DeepSeekRecipeChatEncodingAdapter.output`).
    #[cfg(feature = "render")]
    pub fn deepseek_output(
        &self,
        reasoning_parser: Option<&str>,
        tool_call_parser: Option<&str>,
    ) -> Result<Option<&crate::DeepSeekOutput>, DeepSeekOutputError> {
        match self.recipe_parses_output(reasoning_parser, tool_call_parser)? {
            true => self
                .deepseek
                .as_ref()
                .map(Some)
                .ok_or(DeepSeekOutputError::NoTokenizer),
            false => Ok(None),
        }
    }

    fn is_kimi_k3(&self) -> bool {
        self.chat_encoding_spec.as_deref() == Some("kimi_k3")
    }

    /// The encoding adapter's `renders_response_format`: K3's states the
    /// request's `response_format` in the prompt.
    fn renders_response_format(&self) -> bool {
        self.is_kimi_k3()
    }

    /// Match Python chat's detokenization for models whose parsers need special tokens.
    pub fn keeps_special_tokens(&self, reasoning_parser: Option<&str>) -> bool {
        matches!(
            self.model_type.as_deref(),
            Some("gemma4" | "gemma4_unified")
        ) || self.is_kimi_k3()
            || reasoning_parser == Some("kimi_k3")
    }

    /// `_reported_prompt_tokens`: the prompt tokens left out of `usage`.
    pub fn unreported_prompt_tokens(&self) -> u64 {
        if self.is_kimi_k3() {
            KIMI_K3_GENERATION_STUB_TOKENS
        } else {
            0
        }
    }

    /// `_get_reasoning_from_request` over the merged template kwargs: whether the
    /// reply starts in reasoning. `None` for no parser or one the port does not cover.
    fn thinking(
        &self,
        reasoning_parser: Option<&str>,
        kwargs: &Map<String, Value>,
    ) -> Option<bool> {
        let name = reasoning_parser?;
        let default = match think_config(name) {
            Some(config) => config.reasoning_default(),
            // `DeepSeekV4Detector.reasoning_default`, which Python reads when recipe parses.
            None if self.recipe_parses_output(Some(name), None) == Ok(true) => {
                ReasoningDefault::off_unless("thinking")
            }
            None => return None,
        };
        Some(match &self.reasoning_toggle {
            Some(toggle) => toggle.enabled(kwargs),
            // Without a detected template config, the parser's own default.
            None => self.always_thinks || default.enabled(kwargs),
        })
    }

    /// [`Self::thinking`] for a raw chat `body` under the server's `defaults`,
    /// its kwargs filled as `_process_messages` fills them.
    #[cfg(feature = "render")]
    pub fn request_thinking(
        &self,
        reasoning_parser: Option<&str>,
        body: &Value,
        defaults: &HashMap<String, Value>,
    ) -> Option<bool> {
        let kwargs = template_kwargs(
            body["chat_template_kwargs"]
                .as_object()
                .cloned()
                .unwrap_or_default(),
            crate::requested_thinking(body).map(Value::from),
            defaults,
        );
        self.thinking(reasoning_parser, &kwargs)
    }
}

/// `_process_messages`' template kwargs: the request's, then the thinking toggle
/// its effort implies, then the server's `defaults`; the effort moves onto the request.
fn template_kwargs<'a>(
    mut kwargs: Map<String, Value>,
    thinking: Option<Value>,
    defaults: impl IntoIterator<Item = (&'a String, &'a Value)>,
) -> Map<String, Value> {
    if let Some(thinking) = thinking {
        kwargs.entry("thinking").or_insert(thinking.clone());
        kwargs.entry("enable_thinking").or_insert(thinking);
    }
    kwargs.remove("reasoning_effort");
    for (key, value) in defaults {
        kwargs.entry(key.clone()).or_insert_with(|| value.clone());
    }
    kwargs
}

/// A chat template's reasoning toggle (`ReasoningToggleConfig`).
#[derive(Debug, Clone, Deserialize)]
pub struct ReasoningToggle {
    pub toggle_param: String,
    pub default_enabled: bool,
}

impl ReasoningToggle {
    /// `_get_reasoning_from_request` for this config.
    fn enabled(&self, kwargs: &Map<String, Value>) -> bool {
        let value = kwargs.get(&self.toggle_param);
        match self.default_enabled {
            true => value != Some(&Value::Bool(false)),
            false => value == Some(&Value::Bool(true)),
        }
    }
}

/// `KimiK3Detector.eot_token`, which K3 requests with tools also stop on.
const KIMI_K3_TOOLS_CLOSE: &str = "<|close|>tools<|sep|>";

/// `_KIMI_K3_GENERATION_STUB_TOKENS`: K3's assistant generation stub is model
/// input, but not reported as prompt tokens.
const KIMI_K3_GENERATION_STUB_TOKENS: u64 = 3;

/// `ChatCompletionRequest` with Pydantic's defaults, for the fields that reach
/// `GenerateReqInput` or the response. A body this rejects goes to the engine.
#[derive(Deserialize)]
struct ChatRequest {
    messages: Vec<Value>,
    #[serde(default = "default_model")]
    model: String,
    #[serde(default)]
    frequency_penalty: f64,
    logit_bias: Option<HashMap<String, f64>>,
    #[serde(default)]
    logprobs: bool,
    top_logprobs: Option<i64>,
    max_tokens: Option<i64>,
    max_completion_tokens: Option<i64>,
    #[serde(default = "one")]
    n: i64,
    #[serde(default)]
    presence_penalty: f64,
    response_format: Option<ResponseFormat>,
    seed: Option<i64>,
    stop: Option<OneOrList<String>>,
    #[serde(default)]
    stream: bool,
    stream_options: Option<StreamOptions>,
    temperature: Option<f64>,
    top_p: Option<f64>,
    #[allow(dead_code)]
    user: Option<String>,
    top_k: Option<i64>,
    min_p: Option<f64>,
    #[serde(default)]
    min_tokens: i64,
    regex: Option<String>,
    ebnf: Option<String>,
    repetition_penalty: Option<f64>,
    stop_token_ids: Option<Int64List>,
    stop_regex: Option<OneOrList<String>>,
    #[serde(default)]
    no_stop_trim: bool,
    #[serde(default)]
    ignore_eos: bool,
    #[serde(default)]
    continue_final_message: bool,
    #[serde(default = "yes")]
    skip_special_tokens: bool,
    lora_path: Option<OneOrList<Option<String>>>,
    session_id: Option<String>,
    #[serde(default = "yes")]
    separate_reasoning: bool,
    #[serde(default = "yes")]
    stream_reasoning: bool,
    chat_template_kwargs: Option<Map<String, Value>>,
    #[serde(default = "yes", deserialize_with = "lax_bool")]
    parallel_tool_calls: bool,
    custom_logit_processor: Option<OneOrList<Option<String>>>,
    custom_params: Option<Map<String, Value>>,
    watermark: Option<WatermarkRequestConfig>,
    images_config: Option<ImagesConfig>,
    rid: Option<OneOrList<String>>,
    extra_key: Option<OneOrList<String>>,
    cache_salt: Option<OneOrList<String>>,
    priority: Option<i64>,
    bootstrap_host: Option<OneOrList<String>>,
    bootstrap_port: Option<OneOrList<Option<i64>>>,
    bootstrap_room: Option<OneOrList<i64>>,
    routed_dp_rank: Option<i64>,
    disagg_prefill_dp_rank: Option<i64>,
}

impl ChatRequest {
    /// `effective_max_tokens`: `max_completion_tokens` when set, an explicit
    /// zero included, else `max_tokens`.
    fn effective_max_tokens(&self) -> Option<i64> {
        self.max_completion_tokens.or(self.max_tokens)
    }
}

/// Fields that change behavior this module does not reproduce yet.
const UNSUPPORTED_FIELDS: &[&str] = &[
    "input_ids",
    "return_hidden_states",
    "return_routed_experts",
    "return_cached_tokens_details",
    "return_spec_tokens_details",
    "return_prompt_token_ids",
    "return_token_ids",
    "return_meta_info",
    "return_input_ids_in_sglext",
    "return_output_ids_in_sglext",
    "return_sampling_mask",
    "return_flat_raw_output_top_logprobs",
    "return_flat_raw_sampling_mask",
    "sampling_logprobs_mode",
    "video_config",
    "max_dynamic_patch",
    "min_dynamic_patch",
    "use_audio_in_video",
];

const TASKS: &[&str] = &[
    "action",
    "query",
    "authority",
    "domain",
    "title",
    "read_url",
];

const EFFORT_TIERS: &[&str] = &["none", "minimal", "low", "medium", "high", "xhigh", "max"];

/// `ChatCompletionMessageGenericParam` roles, matched case-insensitively.
const GENERIC_ROLES: &[&str] = &[
    "system",
    "assistant",
    "tool",
    "function",
    "developer",
    "latest_reminder",
];

/// Lower a chat body into a `/generate` body, as
/// `OpenAIServingChat._convert_to_internal_request` does. `render` returns the
/// prompt's token ids for the body as sent, or `None` when it cannot.
pub fn lower_chat(
    body: &[u8],
    headers: &OpenAiHeaders<'_>,
    settings: &OpenAiSettings,
    model: &ChatModel,
    render: impl FnOnce(&Value) -> Option<Vec<u32>>,
    tokenizer: Option<Arc<dyn OpenAiTokenizer>>,
) -> Result<(GenerateRequest, ChatResponder), Unsupported> {
    let original: Value =
        serde_json::from_slice(body).map_err(|_| Unsupported("unparsed_request"))?;
    let Value::Object(mut raw) = original.clone() else {
        return Err(Unsupported("unparsed_request"));
    };
    if UNSUPPORTED_FIELDS
        .iter()
        .any(|field| raw.get(*field).is_some_and(|v| v != false))
        || raw
            .get("messages")
            .and_then(Value::as_array)
            .is_some_and(|m| {
                m.iter()
                    .any(|m| has_tools_or_media(m) || has_reasoning_alias(m))
            })
    {
        return Err(Unsupported("unsupported_chat_feature"));
    }
    let labels = custom_labels(headers, settings)?;
    if settings.return_input_ids || settings.return_output_ids || headers.sglext_ids {
        return Err(Unsupported("sglext_output"));
    }
    let reasoning_parser = settings.reasoning_parser.as_deref();
    let tool_call_parser = settings.tool_call_parser.as_deref();
    let tools = RequestTools::parse(&raw)?;
    // A forced call or a strict tool under a tool parser or a chat encoding
    // spec is served only with a structural tag this layer builds (K3's);
    // otherwise it depends on the engine's own grammars. Without either, a
    // forced call takes `get_json_schema_constraint`'s schema below.
    if let Some(tools) = &tools
        && (tools.strict() || tools.choice.forces_call())
        && tool_call_parser.and_then(TagParser::named).is_none()
        && (tool_call_parser.is_some() || model.chat_encoding_spec.is_some())
    {
        return Err(Unsupported("tool_choice"));
    }
    // `SGLANG_TOOL_STRICT_LEVEL`: above `OFF` Python constrains `auto` over any
    // tools (`FUNCTION`) and holds every tool strict (`PARAMETER`), which the
    // grammars here do not model. A forced call, lowered only by this layer's
    // own tag, also needs the engine to report the level; `auto`, lowered
    // before the level was reported, assumes the default.
    if let (Some(_), Some(tools)) = (tool_call_parser, &tools)
        && tools.callable()
        && !match settings.tool_strict_level {
            Some(level) => level == 0,
            None => tools.choice == ToolChoice::Auto,
        }
    {
        return Err(Unsupported("tool_strict_level"));
    }
    // `tool_choice: "none"` keeps the tools out of parsing and the prompt's
    // tool framing (`_process_messages` skips both for it).
    let parses_tools = tools.as_ref().is_some_and(RequestTools::callable);
    // recipe parses DeepSeek output from its token ids in place of both parsers.
    let deepseek = deepseek::parsing(model, settings, &original, parses_tools)?;
    let parser = match reasoning_parser {
        Some(name) if deepseek.is_none() => {
            Some(think_config(name).ok_or(Unsupported("reasoning_parser"))?)
        }
        _ => None,
    };
    // `_process_messages`: glm47 constrains a request with tools, `"none"`
    // included, by a grammar flagged `ebnf_full_assistant`, which `/generate`
    // does not accept.
    if settings.tool_call_parser.as_deref() == Some("glm47")
        && raw
            .get("tools")
            .and_then(Value::as_array)
            .is_some_and(|tools| !tools.is_empty())
    {
        return Err(Unsupported("tool_grammar"));
    }
    // The tool parser and its tags read the schemas `_validate_request`
    // hoists; `render` hoists its own from `original`.
    let tool_definitions = tools.as_ref().map(RequestTools::definitions);
    let tool_parsing = match (tool_call_parser, parses_tools, tool_definitions) {
        (Some(parser), true, Some(definitions)) if deepseek.is_none() => {
            tool_detector(parser, definitions).ok_or(Unsupported("tool_parser"))?;
            Some((parser.to_owned(), definitions.to_vec()))
        }
        _ => None,
    };
    // Fields the typed request below does not read, typed as Pydantic types them.
    let task = raw.get("task").filter(|t| !t.is_null());
    if task.is_some_and(|t| !TASKS.iter().any(|task| t == task))
        || raw
            .get("session_params")
            .is_some_and(|p| !p.is_object() && !p.is_null())
    {
        return Err(Unsupported("invalid_request"));
    }
    let thinking_kwarg = normalize_reasoning_inputs(&mut raw)?;
    if raw
        .get("reasoning_effort")
        .is_some_and(|e| !valid_effort(e))
    {
        return Err(Unsupported("invalid_request"));
    }
    // The K3 wire's `internal_content` needs token provenance this layer does
    // not keep.
    if model.is_kimi_k3()
        && raw.get("stream") == Some(&Value::Bool(true))
        && raw
            .get("stream_options")
            .and_then(|options| options.get("include_internal_content"))
            .is_some_and(|wants| !wants.is_null() && wants != false)
    {
        return Err(Unsupported("internal_content"));
    }
    let mut request: ChatRequest =
        serde_json::from_value(Value::Object(raw)).map_err(|_| Unsupported("unparsed_request"))?;
    validate(&request, settings, model)?;
    if request.logprobs && tokenizer.is_none() {
        return Err(Unsupported("no_tokenizer"));
    }
    let prompt_ids = render(&original).ok_or(Unsupported("render"))?;

    let kwargs = template_kwargs(
        request.chat_template_kwargs.take().unwrap_or_default(),
        thinking_kwarg,
        settings.default_chat_template_kwargs.iter().flatten(),
    );
    let thinking = model.thinking(reasoning_parser, &kwargs).unwrap_or(false);
    if model.keeps_special_tokens(reasoning_parser) {
        request.skip_special_tokens = false;
    }
    // `_process_messages`: tool output keeps the parser's special tokens.
    if parses_tools {
        request.skip_special_tokens = false;
    }
    // K3 also stops on its tool parser's `eot_token`.
    let tool_call_stop = match &tool_parsing {
        Some((parser, _)) if model.is_kimi_k3() => match parser.as_str() {
            "kimi_k3" => Some(KIMI_K3_TOOLS_CLOSE),
            _ => return Err(Unsupported("tool_parser")),
        },
        _ => None,
    };
    let previous_content = match request.messages.last() {
        Some(last)
            // Roles are compared lowercased, as Pydantic normalizes them.
            if request.continue_final_message
                && last["role"]
                    .as_str()
                    .is_some_and(|r| r.eq_ignore_ascii_case("assistant")) =>
        {
            // Python's reasoning parser raises on null content.
            if last["content"].is_null() && parser.is_some() && request.separate_reasoning {
                return Err(Unsupported("invalid_request"));
            }
            Some(last["content"].as_str().unwrap_or_default().to_owned())
        }
        _ => None,
    };

    // `_process_messages` builds the tool-call constraint before
    // `to_sampling_params` merges it with the request's own.
    let think_tokens = parser
        .map(|config| config.think_tokens())
        .unwrap_or_default();
    let think_tokens: Vec<&str> = think_tokens.into_iter().filter(|t| !t.is_empty()).collect();
    let tool_call = match &tools {
        Some(tools) => tools.constraint(&ConstraintContext {
            tool_parser: tool_call_parser,
            parallel_tool_calls: request.parallel_tool_calls,
            think_tokens: &think_tokens,
            kimi_k3_encoding: model.is_kimi_k3(),
        })?,
        None => None,
    };
    if let Some(tool_call) = &tool_call {
        request.response_format = request.response_format.take().filter(|format| {
            !tool_call.drops_response_format(format, model.renders_response_format())
        });
    }

    let mut lowered = generate_body(
        &request, &kwargs, model, prompt_ids, thinking, headers, settings,
    )?;
    lowered.custom_labels = labels;
    let Some(sampling_params_or_list::Value::One(sampling)) = lowered
        .sampling_params
        .as_mut()
        .and_then(|p| p.value.as_mut())
    else {
        unreachable!("one sampling configuration")
    };
    if let Some(tool_call) = &tool_call {
        tool_call.apply(sampling)?;
    }
    if let Some(stop) = tool_call_stop {
        let mut stops = match sampling.stop.take().and_then(|s| s.value) {
            Some(string_or_list::Value::Many(stops)) => stops.items,
            Some(string_or_list::Value::One(stop)) => vec![stop],
            None => Vec::new(),
        };
        if !stops.iter().any(|s| s == stop) {
            stops.push(stop.to_owned());
        }
        sampling.stop = Some(OneOrList::List(stops).into());
    }
    let (include_usage, continuous_usage_stats) =
        usage_flags(request.stream_options.as_ref(), settings);
    let wire = ChatWire::new(model.is_kimi_k3());
    // The K3 wires report usage only at each choice's end and in the summary.
    let continuous_usage_stats = continuous_usage_stats && !wire.is_kimi_k3_stream();
    let reasoning = parser
        .filter(|_| request.separate_reasoning)
        .map(|config| ReasoningConfig {
            think: config,
            options: ReasoningOptions {
                force_reasoning: Some(thinking),
                stream_reasoning: request.stream_reasoning,
                previous_content,
                force_nonempty_content: kwargs.get("force_nonempty_content")
                    == Some(&Value::Bool(true)),
            },
        });
    let responder = ChatResponder {
        model: request.model,
        unreported_prompt_tokens: model.unreported_prompt_tokens(),
        n: request.n as usize,
        logprobs: request.logprobs,
        parsing: match deepseek {
            Some(deepseek) => OutputParsing::DeepSeek(deepseek),
            None => OutputParsing::Text {
                reasoning,
                tools: tool_parsing,
            },
        },
        include_usage,
        continuous_usage_stats,
        settings: settings.clone(),
        tokenizer,
        created: now(),
        stream: StreamState::default(),
        roles_sent: HashSet::new(),
        detectors: HashMap::new(),
        finish_reasons: Vec::new(),
        tool_detectors: HashMap::new(),
        has_tool_calls: HashSet::new(),
        wire,
        interruption: None,
    };
    Ok((lowered, responder))
}

const SCHEMA_TYPES: &[&str] = &[
    "string", "number", "integer", "boolean", "object", "array", "null",
];

/// A schema `normalize_json_schema_types` leaves as is and `check_schema`
/// accepts, judged on the keywords tool schemas use.
fn schema_is_standard(schema: &Value) -> bool {
    let Value::Object(map) = schema else {
        return schema.is_boolean();
    };
    let schemas = |v: &Value| {
        v.as_object()
            .is_some_and(|m| m.values().all(schema_is_standard))
    };
    let schema_list = |v: &Value| {
        v.as_array()
            .is_some_and(|l| !l.is_empty() && l.iter().all(schema_is_standard))
    };
    let unique_strings = |v: &Value, allowed: Option<&[&str]>| {
        v.as_array().is_some_and(|l| {
            let set: std::collections::HashSet<_> = l.iter().filter_map(Value::as_str).collect();
            set.len() == l.len() && allowed.is_none_or(|a| set.iter().all(|t| a.contains(t)))
        })
    };
    map.iter().all(|(key, value)| match key.as_str() {
        "type" => match value {
            Value::String(t) => SCHEMA_TYPES.contains(&t.as_str()),
            types => {
                !types.as_array().is_some_and(Vec::is_empty)
                    && unique_strings(types, Some(SCHEMA_TYPES))
            }
        },
        "properties" | "$defs" | "definitions" => schemas(value),
        "items" | "additionalProperties" | "not" | "contains" | "contentSchema" => {
            schema_is_standard(value)
        }
        "anyOf" | "oneOf" | "allOf" | "prefixItems" => schema_list(value),
        "required" => unique_strings(value, None),
        "enum" | "examples" => value.is_array(),
        "description" | "title" | "format" | "$ref" | "$comment" | "$schema" | "$id"
        | "$anchor" | "$dynamicRef" | "$dynamicAnchor" | "contentEncoding" | "contentMediaType" => {
            value.is_string()
        }
        "minimum" | "maximum" | "exclusiveMinimum" | "exclusiveMaximum" => value.is_number(),
        "multipleOf" => value.as_f64().is_some_and(|m| m > 0.0),
        "minLength" | "maxLength" | "minItems" | "maxItems" | "minProperties" | "maxProperties"
        | "minContains" | "maxContains" => value.is_u64(),
        "uniqueItems" | "readOnly" | "writeOnly" | "deprecated" => value.is_boolean(),
        "dependentRequired" => value
            .as_object()
            .is_some_and(|m| m.values().all(|names| unique_strings(names, None))),
        // Python `re` and Rust `regex` accept different patterns; normalization
        // also walks the remaining keywords, which tool schemas rarely use.
        "pattern"
        | "patternProperties"
        | "dependentSchemas"
        | "dependencies"
        | "if"
        | "then"
        | "else"
        | "propertyNames"
        | "unevaluatedItems"
        | "unevaluatedProperties" => false,
        // Metaschema keywords, which `check_schema` constrains and tool
        // schemas have no use for.
        "$vocabulary" | "$recursiveAnchor" | "$recursiveRef" => false,
        _ => true,
    })
}

fn truthy(value: &Value) -> bool {
    !matches!(value, Value::Null | Value::Bool(false))
        && value.as_array().is_none_or(|items| !items.is_empty())
}

fn has_tools_or_media(message: &Value) -> bool {
    let media = |part: &Value| {
        matches!(
            part["type"].as_str(),
            Some("image_url" | "video_url" | "audio_url" | "input_audio")
        )
    };
    message.get("tools").is_some_and(truthy)
        || message["content"]
            .as_array()
            .is_some_and(|parts| parts.iter().any(media))
}

/// An assistant `reasoning` string, which `ChatCompletionMessageGenericParam`
/// reads as `reasoning_content` when that is unset. The renderers read only
/// `reasoning_content`.
pub fn has_reasoning_alias(message: &Value) -> bool {
    message["role"]
        .as_str()
        .is_some_and(|role| role.eq_ignore_ascii_case("assistant"))
        && message["reasoning"].is_string()
        && message["reasoning_content"].is_null()
}

fn valid_effort(effort: &Value) -> bool {
    match effort {
        Value::String(tier) => EFFORT_TIERS.contains(&tier.as_str()),
        Value::Number(n) => n.as_f64().is_some_and(|f| (0.0..=0.99).contains(&f)),
        _ => false,
    }
}

/// `ChatCompletionRequest.normalize_reasoning_inputs`: lift `reasoning` into
/// `reasoning_effort` and return the `thinking` it implies.
fn normalize_reasoning_inputs(raw: &mut Map<String, Value>) -> Result<Option<Value>, Unsupported> {
    let mut thinking = None;
    if let Some(Value::Object(reasoning)) = raw.get("reasoning").cloned() {
        let effort = match reasoning.get("effort").filter(|e| !e.is_null()) {
            Some(effort) => effort.clone(),
            None => reasoning
                .get("reasoning_effort")
                .cloned()
                .unwrap_or(Value::Null),
        };
        match &effort {
            Value::String(tier) if EFFORT_TIERS.contains(&tier.as_str()) => {
                raw.insert("reasoning_effort".into(), effort.clone());
            }
            Value::Number(n) => {
                raw.insert("reasoning_effort".into(), json!(n.as_f64()));
            }
            Value::Null => {}
            _ => return Err(Unsupported("invalid_request")),
        }
        let enabled = match reasoning.get("enabled").filter(|e| !e.is_null()) {
            Some(enabled) => Some(enabled),
            None => reasoning.get("enable"),
        };
        let enabled = match enabled {
            Some(Value::String(s)) => {
                ["1", "true", "yes", "y", "on"].contains(&s.trim().to_lowercase().as_str())
            }
            Some(Value::Bool(b)) => *b,
            Some(Value::Null) | None => false,
            Some(_) => return Err(Unsupported("invalid_request")),
        };
        if enabled {
            thinking = Some(Value::Bool(true));
        }
    }
    if let Some(effort) = raw.get("reasoning_effort").filter(|e| !e.is_null()) {
        if effort.is_boolean() {
            return Err(Unsupported("invalid_request"));
        }
        thinking = Some(Value::Bool(effort != "none"));
    }
    Ok(thinking)
}

/// `OpenAIServingChat._validate_request`, for the checks requests here can fail.
fn validate(
    request: &ChatRequest,
    settings: &OpenAiSettings,
    model: &ChatModel,
) -> Result<(), Unsupported> {
    let invalid = Err(Unsupported("invalid_request"));
    if request.messages.is_empty() || !(1..=OPENAI_MAX_N).contains(&request.n) {
        return invalid;
    }
    // Python's request model also refuses these below zero.
    let limits = [
        request.max_tokens,
        request.max_completion_tokens,
        request.top_logprobs,
    ];
    if limits.into_iter().flatten().any(|limit| limit < 0) {
        return invalid;
    }
    if !request.messages.iter().all(valid_message) {
        return invalid;
    }
    if request
        .chat_template_kwargs
        .as_ref()
        .is_some_and(|k| k.contains_key("chat_template"))
    {
        return invalid;
    }
    // Python checks the limit by truthiness, so a zero one passes.
    if let Some(max_output) = request.effective_max_tokens().filter(|&n| n != 0) {
        let Some(context) = settings.context_length.or(model.context_length) else {
            return Err(Unsupported("context_length_unknown"));
        };
        if max_output > context as i64 && !settings.allow_auto_truncate {
            return invalid;
        }
    }
    format_json_schema(request.response_format.as_ref(), false)?;
    Ok(())
}

/// Whether Pydantic accepts `message` as a `ChatCompletionMessageParam` with
/// text-only content. The renderer drops content parts it does not know, so
/// any other message goes to the engine, which validates it as Python does.
fn valid_message(message: &Value) -> bool {
    let Some(message) = message.as_object() else {
        return false;
    };
    let role = message.get("role").and_then(Value::as_str);
    let text_content = |content: &Value| match content {
        Value::String(_) => true,
        Value::Array(parts) => parts.iter().all(text_part),
        _ => false,
    };
    match role {
        // `ChatCompletionMessageUserParam`: the role is case-sensitive and content is required.
        Some("user") => message.get("content").is_some_and(text_content),
        Some(role) if GENERIC_ROLES.contains(&role.to_lowercase().as_str()) => {
            optional(message, "content", text_content)
                && optional(message, "name", Value::is_string)
                && optional(message, "tool_call_id", Value::is_string)
                && optional(message, "reasoning_content", Value::is_string)
                && optional(message, "phase", |p| {
                    p == "commentary" || p == "final_answer"
                })
                && optional(message, "tool_calls", |calls| {
                    calls
                        .as_array()
                        .is_some_and(|calls| calls.iter().all(valid_tool_call))
                })
                // Non-empty tools never get here.
                && optional(message, "tools", |tools| {
                    tools.as_array().is_some_and(Vec::is_empty)
                })
        }
        _ => false,
    }
}

/// A text or `tool_reference` content part.
fn text_part(part: &Value) -> bool {
    match part["type"].as_str() {
        Some("text") => part["text"].is_string(),
        Some("tool_reference") => part["name"].is_string(),
        _ => false,
    }
}

/// `ToolCall`: `type` defaults to `"function"` but is not nullable.
fn valid_tool_call(call: &Value) -> bool {
    let Some(call) = call.as_object() else {
        return false;
    };
    optional(call, "id", Value::is_string)
        && optional(call, "index", |i| i.is_i64() || i.is_u64())
        && call.get("type").is_none_or(|t| t == "function")
        && call
            .get("function")
            .and_then(Value::as_object)
            .is_some_and(|function| {
                optional(function, "name", Value::is_string)
                    && optional(function, "arguments", |a| a.is_string() || a.is_object())
            })
}

/// An `Optional[...]` field: absent, null, or `valid`.
fn optional(object: &Map<String, Value>, key: &str, valid: impl Fn(&Value) -> bool) -> bool {
    object
        .get(key)
        .is_none_or(|value| value.is_null() || valid(value))
}

fn generate_body(
    request: &ChatRequest,
    kwargs: &Map<String, Value>,
    model: &ChatModel,
    prompt_ids: Vec<u32>,
    thinking: bool,
    headers: &OpenAiHeaders<'_>,
    settings: &OpenAiSettings,
) -> Result<GenerateRequest, Unsupported> {
    let model_defaults = settings.sampling_defaults.as_deref().unwrap_or("model") == "model";
    let param = |value: Option<f64>, name: &str, default: f64| -> Result<f64, Unsupported> {
        match value {
            Some(value) => Ok(value),
            None => match model
                .generation_config
                .get(name)
                .filter(|v| model_defaults && !v.is_null())
            {
                Some(value) => value
                    .as_f64()
                    .ok_or(Unsupported("invalid_sampling_default")),
                None => Ok(default),
            },
        }
    };
    let top_k = match request.top_k {
        Some(value) => value,
        None => match model
            .generation_config
            .get("top_k")
            .filter(|v| model_defaults && !v.is_null())
        {
            Some(value) => value
                .as_i64()
                .ok_or(Unsupported("invalid_sampling_default"))?,
            None => -1,
        },
    };
    let sampling = SamplingParams {
        temperature: Some(param(request.temperature, "temperature", 1.0)?),
        max_new_tokens: request.effective_max_tokens(),
        min_new_tokens: Some(request.min_tokens),
        stop: request.stop.clone().map(Into::into),
        stop_token_ids: request.stop_token_ids.clone(),
        stop_regex: request.stop_regex.clone().map(Into::into),
        top_p: Some(param(request.top_p, "top_p", 1.0)?),
        top_k: Some(top_k),
        min_p: Some(param(request.min_p, "min_p", 0.0)?),
        presence_penalty: Some(request.presence_penalty),
        frequency_penalty: Some(request.frequency_penalty),
        repetition_penalty: Some(param(
            request.repetition_penalty,
            "repetition_penalty",
            1.0,
        )?),
        regex: request.regex.clone(),
        json_schema: format_json_schema(request.response_format.as_ref(), model.is_kimi_k3())?,
        ebnf: request.ebnf.clone(),
        n: Some(request.n),
        no_stop_trim: Some(request.no_stop_trim),
        ignore_eos: Some(request.ignore_eos),
        skip_special_tokens: Some(request.skip_special_tokens),
        logit_bias: request.logit_bias.clone().unwrap_or_default(),
        custom_params: request
            .custom_params
            .as_ref()
            .map(|v| serde_json::to_string(v).expect("JSON object")),
        sampling_seed: request.seed,
        watermark: request.watermark.clone(),
        spaces_between_special_tokens: Some(
            kwargs
                .get("spaces_between_special_tokens")
                .map(|v| v.as_bool().ok_or(Unsupported("invalid_request")))
                .transpose()?
                .unwrap_or(true),
        ),
        ..Default::default()
    };
    Ok(GenerateRequest {
        sampling_params: Some(SamplingParamsOrList {
            value: Some(sampling_params_or_list::Value::One(sampling)),
        }),
        return_logprob: Some(OneOrList::One(request.logprobs).into()),
        top_logprobs_num: Some(OneOrList::One(request.top_logprobs.unwrap_or(0)).into()),
        stream: Some(request.stream),
        return_text_in_logprobs: Some(true),
        lora_path: lora_path(
            &request.model,
            &request.lora_path,
            settings.served_model_name.as_deref(),
        ),
        bootstrap_host: request.bootstrap_host.clone().map(Into::into),
        bootstrap_port: request.bootstrap_port.clone().map(Into::into),
        bootstrap_room: request.bootstrap_room.clone().map(Into::into),
        routed_dp_rank: request.routed_dp_rank,
        disagg_prefill_dp_rank: request.disagg_prefill_dp_rank,
        rid: request.rid.clone().map(Into::into),
        session_id: request.session_id.clone(),
        extra_key: request.extra_key.clone().map(Into::into),
        cache_salt: request.cache_salt.clone().map(Into::into),
        priority: request.priority,
        routing_key: headers.routing_key.map(str::to_owned),
        custom_logit_processor: request.custom_logit_processor.clone().map(Into::into),
        images_config: request.images_config.clone(),
        input_ids: Some(TokenIdsOrList {
            value: Some(token_ids_or_list::Value::One(TokenIds {
                ids: prompt_ids.into_iter().map(i64::from).collect(),
            })),
        }),
        require_reasoning: Some(thinking),
        ..Default::default()
    })
}

struct ReasoningConfig {
    think: ThinkConfig,
    options: ReasoningOptions,
}

/// How the responder parses the output.
enum OutputParsing {
    /// The reasoning parser, and the tool parser with the request's tools,
    /// over the output text.
    Text {
        reasoning: Option<ReasoningConfig>,
        tools: Option<(String, Vec<Value>)>,
    },
    /// recipe over the output token ids, in place of both parsers.
    DeepSeek(deepseek::DeepSeekParsing),
}

impl OutputParsing {
    /// The reasoning config and the tool parser with its tools; none when
    /// recipe parses.
    fn text_parsers(&self) -> (Option<&ReasoningConfig>, Option<&(String, Vec<Value>)>) {
        match self {
            OutputParsing::Text { reasoning, tools } => (reasoning.as_ref(), tools.as_ref()),
            OutputParsing::DeepSeek(_) => (None, None),
        }
    }
}

/// Builds the OpenAI chat response from the engine's `/generate` output.
pub struct ChatResponder {
    model: String,
    /// Prompt tokens `_reported_prompt_tokens` leaves out of usage.
    unreported_prompt_tokens: u64,
    n: usize,
    logprobs: bool,
    parsing: OutputParsing,
    include_usage: bool,
    continuous_usage_stats: bool,
    settings: OpenAiSettings,
    tokenizer: Option<Arc<dyn OpenAiTokenizer>>,
    /// The stream's `created`, which every chunk repeats.
    created: u64,
    stream: StreamState,
    roles_sent: HashSet<u64>,
    detectors: HashMap<u64, ThinkDetector>,
    tool_detectors: HashMap<u64, Box<dyn ToolDetector>>,
    has_tool_calls: HashSet<u64>,
    finish_reasons: Vec<(u64, String, Value)>,
    /// The response shape: OpenAI's, or one of the K3 chat encoding's.
    wire: ChatWire,
    /// How a K3 stream that cannot finish ends its open choices.
    interruption: Option<Interruption>,
}

/// Why a K3 stream ends its open choices as `server_interrupted` rather than
/// with an error event (`errors_end_choices`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Interruption {
    /// An abort with a status code; the usage summary still follows.
    Abort,
    /// An engine error mid-stream; nothing follows the end frames.
    Error,
}

impl ChatResponder {
    /// A K3 stream that sgl-router converts for the Messages API, which
    /// `serving_chat` serves with `_KIMI_MESSAGES_WIRE` when the
    /// `x-sgl-messages-stream` header is set: the role frame carries the prompt
    /// usage, and cached tokens are always reported.
    pub fn use_kimi_messages_stream(&mut self) {
        self.wire = std::mem::replace(&mut self.wire, ChatWire::OpenAi).for_messages_stream();
        if self.wire.is_messages_stream() {
            self.continuous_usage_stats = false;
            self.settings.enable_cache_report = true;
        }
    }

    /// `_handle_non_streaming_request` over a `/generate` response.
    pub fn unary(self, mut ret: Vec<GenerateResponse>) -> Option<Reply> {
        for item in &mut ret {
            if let Some(meta) = &mut item.meta_info {
                self.report_prompt_tokens(meta);
            }
        }
        let mut choices = Vec::with_capacity(ret.len());
        for (index, item) in ret.iter().enumerate() {
            let default_meta = GenerateMetaInfo::default();
            let meta = item.meta_info.as_ref().unwrap_or(&default_meta);
            let logprobs = self.logprobs.then(|| {
                json!({"content": self.token_logprobs(meta.output_token_logprobs.as_ref().map_or(&[], |p| &p.entries), &meta.output_top_logprobs)})
            });
            let (reasoning, text, calls) = self.parse_output(item);
            let (mut finish_type, mut matched_stop) = finish_fields(meta.finish_reason.as_ref());
            let mut tool_calls = Value::Null;
            if !calls.is_empty() {
                let calls = calls
                    .iter()
                    .enumerate()
                    .map(|(i, call)| self.tool_call(i as i64, call));
                tool_calls = calls.collect();
                if finish_type.as_deref() == Some("stop") {
                    finish_type = Some("tool_calls".into());
                    matched_stop = Value::Null;
                }
            }
            let mut message = json!({
                "role": "assistant",
                "content": text,
                "reasoning_content": (!reasoning.is_empty()).then_some(reasoning),
            });
            // `ChatMessage._serialize` omits absent tool calls.
            if !tool_calls.is_null() {
                message["tool_calls"] = tool_calls;
            }
            if self.wire.kimi_k3().is_some() {
                finish_type = finish_type.map(|f| kimi_k3_wire::finish_reason(&f).to_owned());
            }
            choices.push(json!({
                "index": index,
                "message": message,
                "logprobs": logprobs,
                "finish_reason": finish_type,
                "matched_stop": matched_stop,
            }));
        }
        let cache_report = self.settings.enable_cache_report;
        let ChatWire::KimiK3(mut wire) = self.wire else {
            return unary_reply(
                &ret,
                self.n,
                cache_report,
                "chat.completion",
                &self.model,
                choices,
            );
        };
        let mut response = unary_response(
            &ret,
            self.n,
            cache_report,
            "chat.completion",
            &self.model,
            choices,
        )?;
        let rid = response["id"].as_str().unwrap_or_default().to_owned();
        let created = response["created"].as_u64().unwrap_or_default();
        response["id"] = json!(wire.response_id(created, &rid));
        kimi_k3_wire::finalize_usage(&mut response["usage"], cached_per_prompt(&ret, self.n));
        Some(Reply {
            status: 200,
            body: response.to_string(),
        })
    }

    /// An error reply in the shape of this response's wire (`error_body`), for
    /// the host's own errors after lowering as for the engine's.
    pub fn error_reply(&self, reply: Reply) -> Reply {
        self.wire.error_reply(reply)
    }

    /// `response_id`: the K3 wire's own, once a frame set it, else the rid.
    fn response_id(&self) -> &str {
        self.wire
            .kimi_k3()
            .and_then(KimiK3Wire::id)
            .unwrap_or(&self.stream.last_id)
    }

    /// One choice's whole output as `(reasoning, content, tool calls)`; the
    /// text parsers' calls as `_process_tool_calls` parses them.
    fn parse_output(&self, item: &GenerateResponse) -> (String, String, Vec<ToolCallItem>) {
        if let OutputParsing::DeepSeek(deepseek) = &self.parsing {
            return deepseek.unary(item);
        }
        let (reasoning_config, tools) = self.parsing.text_parsers();
        let mut text = item.text.clone();
        let mut reasoning = String::new();
        if let Some(config) = reasoning_config {
            (reasoning, text) = ThinkDetector::new(config.think, &config.options).parse(&text);
        }
        let mut calls = Vec::new();
        if let Some((parser, tools)) = tools
            && let Some(detector) = tool_detector(parser, tools)
            && detector.has_tool_call(&text)
        {
            (text, calls) = detector.parse_non_stream(&text);
        }
        (reasoning, text, calls)
    }

    /// One decoded `/generate` stream item, as `_generate_chat_stream` handles
    /// it. `Err` replaces the whole stream, before anything was sent.
    pub fn stream_data(
        &mut self,
        data: Result<GenerateResponse, GenerateStreamError>,
    ) -> Result<Vec<String>, Reply> {
        if self.stream.done {
            return Ok(Vec::new());
        }
        let started = self.stream.started;
        let mut events = match data {
            Ok(content) => {
                // `check_abort`: before a K3 stream starts, a client error is
                // the reply, as the `HTTPException` handler shapes it.
                if self.wire.is_kimi_k3_stream()
                    && !started
                    && let Some(reply) = client_abort_reply(
                        content
                            .meta_info
                            .as_ref()
                            .and_then(|m| m.finish_reason.as_ref()),
                    )
                {
                    return Err(self.wire.error_reply(reply));
                }
                self.stream.started = true;
                self.stream_frame(&content)
            }
            // `errors_end_choices`: a K3 stream that fails mid-response ends
            // its open choices instead of sending an error event.
            Err(_) if self.wire.kimi_k3().is_some() && started => {
                self.interruption = Some(Interruption::Error);
                self.stream.stopped = true;
                Vec::new()
            }
            Err(error) => self
                .stream
                .error(error)
                .map_err(|reply| self.error_reply(reply))?,
        };
        if self.stream.ending() {
            events.extend(self.stream_end());
        }
        Ok(events)
    }

    /// Whether the stream has ended; later `/generate` frames are ignored.
    pub fn done(&self) -> bool {
        self.stream.done
    }

    /// One `/generate` frame.
    fn stream_frame(&mut self, content: &GenerateResponse) -> Vec<String> {
        let index = u64::from(content.index.unwrap_or(0));
        let mut meta = content.meta_info.clone().unwrap_or_default();
        self.report_prompt_tokens(&mut meta);
        self.stream.record(index, &meta);
        if let Some(wire) = self.wire.kimi_k3_mut() {
            wire.response_id(self.created, &meta.id);
        }
        let (finish_type, matched_stop) = finish_fields(meta.finish_reason.as_ref());

        let mut logprobs = None;
        if self.logprobs {
            let prev = self.stream.logprob_counts.get(&index).copied().unwrap_or(0);
            let total = logprobs_length(&meta, prev, self.settings.incremental_streaming_output);
            if prev < total {
                let incremental = self.settings.incremental_streaming_output;
                let output = meta
                    .output_token_logprobs
                    .as_ref()
                    .map_or(&[][..], |p| p.entries.as_slice());
                let content = self.token_logprobs(
                    logprob_slice(output, prev, total, incremental),
                    logprob_slice(&meta.output_top_logprobs, prev, total, incremental),
                );
                logprobs = Some(json!({"content": content}));
            }
            self.stream.logprob_counts.insert(index, total);
        }

        let mut events = Vec::new();
        if let Some(finish_type) = &finish_type {
            // `errors_end_choices`: a K3 abort with a status code (a client
            // error before the stream started is already the reply) ends the
            // open choices.
            if self.wire.kimi_k3().is_some() && abort_status(meta.finish_reason.as_ref()).is_some()
            {
                self.finish_reasons
                    .push((index, "abort".into(), Value::Null));
                self.interruption = Some(Interruption::Abort);
                self.stream.stopped = true;
                return Vec::new();
            }
            if let Some(event) = abort_event(meta.finish_reason.as_ref()) {
                self.stream.stopped = true;
                return vec![event];
            }
            self.finish_reasons
                .push((index, finish_type.clone(), matched_stop));
        }
        if self.roles_sent.insert(index) {
            events.push(self.chunk(
                index,
                self.delta(json!({"role": "assistant", "content": ""})),
                None,
                self.wire.is_messages_stream().then(|| {
                    super::wire::usage(
                        meta.prompt_tokens.into(),
                        0,
                        0,
                        Some(meta.cached_tokens.into()),
                    )
                }),
            ));
        }

        if let OutputParsing::DeepSeek(deepseek) = &mut self.parsing {
            let incremental = self.settings.incremental_streaming_output;
            let (delta, called) =
                deepseek.stream(index, content, &meta, finish_type.as_deref(), incremental);
            if called {
                self.has_tool_calls.insert(index);
            }
            events.extend(self.token_output_chunks(index, delta, logprobs));
            return events;
        }
        let (reasoning_config, tools) = self.parsing.text_parsers();
        // `_generate_stream_content`.
        let text = content.text.as_str();
        let mut delta = match self.settings.incremental_streaming_output {
            true => text.to_owned(),
            false => {
                let offset = self
                    .stream
                    .text_offsets
                    .insert(index, text.chars().count())
                    .unwrap_or(0);
                text.chars().skip(offset).collect()
            }
        };
        let mut remaining_logprobs = logprobs;
        if let Some(config) = reasoning_config {
            let detector = self
                .detectors
                .entry(index)
                .or_insert_with(|| ThinkDetector::new(config.think, &config.options));
            let (mut reasoning, mut normal) = detector.push(&delta);
            let finishing = finish_type.as_deref().is_some_and(|t| t != "abort");
            if finishing {
                let (end_reasoning, end_normal) = detector.finish();
                reasoning.push_str(&end_reasoning);
                normal.push_str(&end_normal);
            }
            let in_reasoning = detector.in_reasoning();
            delta = normal;
            if !reasoning.is_empty() {
                let usage = self.chunk_usage(index);
                events.push(self.chunk(
                    index,
                    json!({"reasoning_content": reasoning}),
                    remaining_logprobs.take(),
                    usage,
                ));
            }
            if let Some(wire) = self.wire.kimi_k3_mut()
                && wire.ends_reasoning(index, &reasoning, in_reasoning, finishing)
            {
                events.push(self.chunk(index, json!({"reasoning_content": ""}), None, None));
            }
        }
        if let Some(tools) = tools {
            // `_process_tool_call_stream`, whose chunks are Pydantic models.
            let flush = finish_type.as_deref().is_some_and(|t| t != "abort");
            let detector = self.tool_detectors.entry(index).or_insert_with(|| {
                tool_detector(&tools.0, &tools.1).expect("checked when lowering")
            });
            let (normal, calls) = detector.parse_stream(&delta, flush);
            let usage = self.chunk_usage(index).unwrap_or(Value::Null);
            if !normal.is_empty() {
                let mut chunk =
                    self.chunk_json(index, self.tool_delta(normal.into(), None), None, None);
                chunk["usage"] = usage.clone();
                events.push(format!("data: {chunk}\n\n"));
            }
            for call in calls {
                self.has_tool_calls.insert(index);
                for tool_call in self.stream_tool_calls(&call) {
                    let calls = json!([tool_call]);
                    let mut chunk = self.chunk_json(
                        index,
                        self.tool_delta(Value::Null, Some(calls)),
                        None,
                        None,
                    );
                    chunk["usage"] = usage.clone();
                    events.push(format!("data: {chunk}\n\n"));
                }
            }
        } else if !delta.is_empty() {
            let usage = self.chunk_usage(index);
            events.push(self.chunk(
                index,
                self.delta(json!({"content": delta})),
                remaining_logprobs.take(),
                usage,
            ));
        }
        let has_parser =
            self.settings.reasoning_parser.is_some() || self.settings.tool_call_parser.is_some();
        if remaining_logprobs.is_some() && has_parser {
            let usage = self.chunk_usage(index);
            events.push(self.chunk(index, self.delta(json!({})), remaining_logprobs, usage));
        }
        events
    }

    /// The `ToolCall` deltas one streamed call item sends. Python streams an id
    /// and name only for a non-empty name; on the K3 wires a continuation delta
    /// carries only the index and the arguments (`STREAM_DELTA_CONTEXT`), and
    /// `KimiK3WireResponse` opens a named call with `arguments: ""`
    /// (`split_tool_call_opening`).
    fn stream_tool_calls(&self, call: &ToolCallItem) -> Vec<Value> {
        let named = !call.name.is_empty();
        let arguments = |arguments: &str| json!({"index": call.tool_index, "function": {"arguments": arguments}});
        if !named && self.wire.is_kimi_k3_stream() {
            return vec![arguments(&call.parameters)];
        }
        if self.wire.kimi_k3().is_none() {
            let mut tool_call = self.tool_call(call.tool_index, call);
            if !named {
                tool_call["id"] = Value::Null;
                tool_call["function"]["name"] = Value::Null;
            }
            return vec![tool_call];
        }
        let opening = ToolCallItem {
            parameters: String::new(),
            ..call.clone()
        };
        let mut deltas = vec![self.tool_call(call.tool_index, &opening)];
        if !call.parameters.is_empty() {
            deltas.push(arguments(&call.parameters));
        }
        deltas
    }

    /// `token_output_sse_chunks`: a reasoning chunk, a content chunk, then one
    /// chunk per tool-call piece. The step's logprobs ride on the reasoning or
    /// content chunk, else on a chunk of their own.
    fn token_output_chunks(
        &self,
        index: u64,
        (reasoning, content, pieces): (String, String, Vec<ToolCallItem>),
        mut logprobs: Option<Value>,
    ) -> Vec<String> {
        let usage = self.chunk_usage(index);
        let mut events = Vec::new();
        if !reasoning.is_empty() {
            let delta = json!({"reasoning_content": reasoning});
            events.push(self.chunk(index, delta, logprobs.take(), usage.clone()));
        }
        if !content.is_empty() {
            let delta = self.delta(json!({"content": content}));
            events.push(self.chunk(index, delta, logprobs.take(), usage.clone()));
        }
        for piece in pieces {
            // The first piece of a call names it; later pieces extend its arguments.
            let named = !piece.name.is_empty();
            let tool_call = json!({
                "id": named.then(tool_call_id),
                "index": piece.tool_index,
                "type": "function",
                "function": {
                    "name": named.then_some(piece.name),
                    "arguments": piece.parameters,
                },
            });
            let delta = self.tool_delta(Value::Null, Some(json!([tool_call])));
            let mut chunk = self.chunk_json(index, delta, None, None);
            chunk["usage"] = usage.clone().unwrap_or(Value::Null);
            events.push(format!("data: {chunk}\n\n"));
        }
        if logprobs.is_some() {
            events.push(self.chunk(index, self.delta(json!({})), logprobs, usage));
        }
        events
    }

    pub fn stream_end(&mut self) -> Vec<String> {
        if self.stream.done {
            return Vec::new();
        }
        self.stream.done = true;
        let mut events = Vec::new();
        if !self.stream.failed && self.stream.started {
            if self.interruption.is_some() {
                // `end_frames(close_open_choices=True)`: a choice that has not
                // finished ends as an abort.
                for index in 0..self.n as u64 {
                    if !self.finish_reasons.iter().any(|(i, ..)| *i == index) {
                        self.finish_reasons
                            .push((index, "abort".into(), Value::Null));
                    }
                }
            }
            for (index, finish_type, matched_stop) in std::mem::take(&mut self.finish_reasons) {
                let mut chunk = self.chunk_json(index, self.delta(json!({})), None, None);
                // A call the stream left open does not finish as `tool_calls`.
                let tool_calls = self.has_tool_calls.contains(&index)
                    && !self
                        .tool_detectors
                        .get(&index)
                        .is_some_and(|detector| detector.has_incomplete_call());
                let finish_reason = match finish_type.as_str() {
                    "stop" if tool_calls => "tool_calls",
                    _ if self.wire.kimi_k3().is_some() => kimi_k3_wire::finish_reason(&finish_type),
                    _ => &finish_type,
                };
                chunk["choices"][0]["finish_reason"] = json!(finish_reason);
                chunk["choices"][0]["matched_stop"] = matched_stop;
                if self.wire.kimi_k3().is_some() {
                    // `choice_usage`: each choice's end frame carries its usage.
                    let (mut usage, cached) = self.stream.reported_choice_usage(index);
                    kimi_k3_wire::finalize_usage(&mut usage, cached);
                    chunk["choices"][0]["usage"] = usage;
                }
                events.push(format!("data: {chunk}\n\n"));
            }
            // A stream that failed mid-response sends no usage summary.
            if self.include_usage && self.interruption != Some(Interruption::Error) {
                let mut usage = self
                    .stream
                    .total_usage(self.n, self.settings.enable_cache_report);
                if self.wire.kimi_k3().is_some() {
                    kimi_k3_wire::finalize_usage(&mut usage, self.stream.cached_per_prompt(self.n));
                }
                let chunk = json!({
                    "id": self.response_id(),
                    "object": "chat.completion.chunk",
                    "created": self.created,
                    "model": self.model,
                    "choices": [],
                    "usage": usage,
                });
                events.push(format!("data: {chunk}\n\n"));
            }
        }
        events.push("data: [DONE]\n\n".into());
        events
    }

    /// `_reported_prompt_tokens` and `_reported_cached_tokens`.
    fn report_prompt_tokens(&self, meta: &mut GenerateMetaInfo) {
        meta.prompt_tokens =
            u64::from(meta.prompt_tokens).saturating_sub(self.unreported_prompt_tokens) as u32;
        if self.unreported_prompt_tokens > 0 {
            // A full-prompt cache hit also covers the prompt tokens left out above.
            meta.cached_tokens = meta.cached_tokens.min(meta.prompt_tokens);
        }
    }

    /// A `ToolCall` as Pydantic dumps it, with `_process_tool_call_id`'s id: a
    /// uuid for every parser served here, Kimi-K3's included.
    fn tool_call(&self, index: i64, call: &ToolCallItem) -> Value {
        json!({
            "id": tool_call_id(),
            "index": index,
            "type": "function",
            "function": {"name": call.name, "arguments": call.parameters},
        })
    }

    /// `build_sse_content`: msgspec drops a null `usage`, never a null choice field.
    fn chunk(
        &self,
        index: u64,
        delta: Value,
        logprobs: Option<Value>,
        usage: Option<Value>,
    ) -> String {
        format!(
            "data: {}\n\n",
            self.chunk_json(index, delta, logprobs, usage)
        )
    }

    /// `ChatCompletionResponseStreamChoice._serialize` omits absent tool calls.
    fn tool_delta(&self, content: Value, calls: Option<Value>) -> Value {
        let mut delta = self.delta(json!({"role": null, "content": content}));
        if let Some(calls) = calls {
            delta["tool_calls"] = calls;
        }
        delta
    }

    /// A `DeltaMessage`, whose unset `reasoning_content` OpenAI's wire sends as
    /// null; `chunk_json` drops it with the other null fields on the K3 wires.
    fn delta(&self, mut delta: Value) -> Value {
        if delta.get("reasoning_content").is_none() {
            delta["reasoning_content"] = Value::Null;
        }
        delta
    }

    fn chunk_json(
        &self,
        index: u64,
        delta: Value,
        logprobs: Option<Value>,
        usage: Option<Value>,
    ) -> Value {
        // The K3 wires' deltas leave out null fields (`omit_null_delta`).
        let delta = match delta {
            Value::Object(fields) if self.wire.is_kimi_k3_stream() => {
                Value::Object(fields.into_iter().filter(|(_, v)| !v.is_null()).collect())
            }
            delta => delta,
        };
        let mut chunk = json!({
            "id": self.response_id(),
            "object": "chat.completion.chunk",
            "created": self.created,
            "model": self.model,
            "choices": [{
                "index": index,
                "delta": delta,
                "logprobs": logprobs,
                "finish_reason": null,
                "matched_stop": null,
            }],
        });
        if let Some(usage) = usage {
            chunk["usage"] = usage;
        }
        chunk
    }

    fn chunk_usage(&self, index: u64) -> Option<Value> {
        self.continuous_usage_stats.then(|| {
            self.stream
                .choice_usage(index, self.settings.enable_cache_report)
        })
    }

    /// `_build_token_logprobs_from_raw`.
    fn token_logprobs(&self, output: &[LogprobEntry], top: &[NullableTopLogprobs]) -> Vec<Value> {
        let mut out = Vec::new();
        for (i, triple) in output.iter().enumerate() {
            let text = triple.text.as_deref().unwrap_or_default();
            let top_logprobs: Vec<Value> = top.get(i).and_then(|row| row.row.as_ref()).map(|row| &row.entries)
                .into_iter()
                .flatten()
                .map(|t| {
                    let text = t.text.as_deref().unwrap_or_default();
                    json!({"token": text, "bytes": self.token_bytes(t.token_id, text), "logprob": t.logprob})
                })
                .collect();
            out.push(json!({
                "token": text,
                "bytes": self.token_bytes(triple.token_id, text),
                "logprob": triple.logprob,
                "top_logprobs": top_logprobs,
            }));
        }
        out
    }

    fn token_bytes(&self, id: i64, text: &str) -> Vec<u8> {
        u32::try_from(id)
            .ok()
            .and_then(|id| self.tokenizer.as_ref()?.byte_level_bytes(id))
            .unwrap_or_else(|| text.as_bytes().to_vec())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `parallel_tool_calls` is read as pydantic's lax `bool`: a false word
    /// or 0 limits K3's tags to one call as `false` does, a true one keeps
    /// them parallel, and a value pydantic refuses, `null` included, goes to
    /// the engine for its 400.
    #[test]
    fn parallel_tool_calls_is_a_lax_bool() {
        let k3 = ChatModel {
            chat_encoding_spec: Some("kimi_k3".into()),
            ..ChatModel::default()
        };
        let settings = OpenAiSettings {
            reasoning_parser: Some("kimi_k3".into()),
            tool_call_parser: Some("kimi_k3".into()),
            tool_strict_level: Some(0),
            ..OpenAiSettings::default()
        };
        let lower = |choice: &str, parallel: Option<Value>| {
            let mut body = json!({
                "model": "m",
                "messages": [{"role": "user", "content": "weather?"}],
                "tools": [{"type": "function", "function": {"name": "get_weather"}}],
                "tool_choice": choice,
            });
            if let Some(parallel) = parallel {
                body["parallel_tool_calls"] = parallel;
            }
            let (generate, _) = lower_chat(
                &serde_json::to_vec(&body).unwrap(),
                &OpenAiHeaders::default(),
                &settings,
                &k3,
                |_: &Value| Some(vec![1]),
                None,
            )?;
            let sampling = serde_json::to_value(&generate).unwrap()["sampling_params"].clone();
            Ok(
                serde_json::from_str::<Value>(sampling["structural_tag"].as_str().unwrap())
                    .unwrap(),
            )
        };
        // The auto tag stops after its first call, then admits the message close.
        let auto_serial = |tag: Value| tag["format"]["type"] == "sequence";
        // The forced tag's tools section holds the one call itself.
        let forced_serial = |tag: Value| tag["format"]["elements"][1]["content"]["type"] == "tag";
        for (parallel, serial) in [
            (None, false),
            (Some(json!(true)), false),
            (Some(json!("true")), false),
            (Some(json!("YES")), false),
            (Some(json!(1)), false),
            (Some(json!(false)), true),
            (Some(json!("false")), true),
            (Some(json!("0")), true),
            (Some(json!("Off")), true),
            (Some(json!(0)), true),
            (Some(json!(0.0)), true),
        ] {
            assert_eq!(
                auto_serial(lower("auto", parallel.clone()).unwrap()),
                serial,
                "{parallel:?}"
            );
            assert_eq!(
                forced_serial(lower("required", parallel.clone()).unwrap()),
                serial,
                "{parallel:?}"
            );
        }
        for parallel in [
            json!(null),
            json!("maybe"),
            json!(2),
            json!([false]),
            json!({}),
        ] {
            assert_eq!(
                lower("auto", Some(parallel.clone())).err(),
                Some(Unsupported("unparsed_request")),
                "{parallel}"
            );
        }
    }

    /// Without a tool parser, a forced call's JSON schema allows one call for a
    /// lax false `parallel_tool_calls` (`maxItems: 1`) and any number for a
    /// true one.
    #[test]
    fn parallel_tool_calls_bounds_the_forced_call_schema() {
        let lower = |parallel: Value| {
            let body = json!({
                "model": "m",
                "messages": [{"role": "user", "content": "weather?"}],
                "tools": [{"type": "function", "function": {"name": "get_weather"}}],
                "tool_choice": "required",
                "parallel_tool_calls": parallel,
            });
            let (generate, _) = lower_chat(
                &serde_json::to_vec(&body).unwrap(),
                &OpenAiHeaders::default(),
                &OpenAiSettings::default(),
                &ChatModel::default(),
                |_: &Value| Some(vec![1]),
                None,
            )
            .unwrap();
            let sampling = serde_json::to_value(&generate).unwrap()["sampling_params"].clone();
            serde_json::from_str::<Value>(sampling["json_schema"].as_str().unwrap()).unwrap()
        };
        for (parallel, max_items) in [
            (json!(true), Value::Null),
            (json!("yes"), Value::Null),
            (json!(false), json!(1)),
            (json!("false"), json!(1)),
            (json!(0), json!(1)),
        ] {
            assert_eq!(lower(parallel.clone())["maxItems"], max_items, "{parallel}");
        }
    }

    /// Under K3's tool parser a strict tool lowers, `strict` read as
    /// pydantic's lax `bool`, and `auto` over it takes the full tag, which
    /// holds the arguments to their schema, without the think tokens the
    /// reasoning parser owns. A value pydantic refuses goes to the engine, and
    /// so does a strict tool under another tool parser.
    #[test]
    fn strict_kimi_k3_tools_lower() {
        let k3 = ChatModel {
            chat_encoding_spec: Some("kimi_k3".into()),
            ..ChatModel::default()
        };
        let settings = OpenAiSettings {
            reasoning_parser: Some("kimi_k3".into()),
            tool_call_parser: Some("kimi_k3".into()),
            tool_strict_level: Some(0),
            ..OpenAiSettings::default()
        };
        let lower = |strict: Value, settings: &OpenAiSettings| {
            let body = json!({
                "model": "m",
                "messages": [{"role": "user", "content": "weather?"}],
                "tools": [{"type": "function", "function": {"name": "get_weather", "strict": strict,
                    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}],
            });
            let (generate, _) = lower_chat(
                &serde_json::to_vec(&body).unwrap(),
                &OpenAiHeaders::default(),
                settings,
                &k3,
                |_: &Value| Some(vec![1]),
                None,
            )?;
            let sampling = serde_json::to_value(&generate).unwrap()["sampling_params"].clone();
            Ok(
                serde_json::from_str::<Value>(sampling["structural_tag"].as_str().unwrap())
                    .unwrap(),
            )
        };
        // The schema's string argument, as Qwen XML.
        let holds_schema =
            |tag: &Value| crate::py::python_json(tag, true).contains(r#""style": "qwen_xml""#);
        for strict in [json!(true), json!("true"), json!(1), json!("YES")] {
            let tag = lower(strict.clone(), &settings).unwrap();
            assert!(holds_schema(&tag), "{strict}");
            assert_eq!(
                tag["format"]["excludes"],
                json!(["<|open|>call"]),
                "{strict}"
            );
        }
        for strict in [json!(false), json!("false"), json!(0), json!(null)] {
            assert!(
                !holds_schema(&lower(strict.clone(), &settings).unwrap()),
                "{strict}"
            );
        }
        for strict in [json!("maybe"), json!(2), json!([true])] {
            assert_eq!(
                lower(strict.clone(), &settings).err(),
                Some(Unsupported("tool_definition")),
                "{strict}"
            );
        }
        let hermes = OpenAiSettings {
            tool_call_parser: Some("hermes".into()),
            ..settings.clone()
        };
        assert_eq!(
            lower(json!(true), &hermes).err(),
            Some(Unsupported("tool_choice"))
        );
    }

    /// Kimi K3 starts in reasoning unless the merged kwargs turn `thinking` off;
    /// a parser the port does not cover keeps its own default.
    #[test]
    fn chat_model_decides_reasoning_as_python() {
        let k3 = ChatModel {
            chat_encoding_spec: Some("kimi_k3".into()),
            ..ChatModel::default()
        };
        assert_eq!(k3.thinking(Some("kimi_k3"), &Map::new()), Some(true));
        assert_eq!(k3.thinking(Some("deepseek-r1"), &Map::new()), None);
        assert_eq!(k3.thinking(None, &Map::new()), None);
        #[cfg(feature = "render")]
        {
            let body = json!({"messages": [], "reasoning_effort": "none"});
            let defaults = HashMap::new();
            assert_eq!(
                k3.request_thinking(Some("kimi_k3"), &body, &defaults),
                Some(false)
            );
        }

        // An undetected template falls back to the parser's `reasoning_default`.
        let custom = ChatModel::default();
        assert_eq!(custom.thinking(Some("qwen3"), &Map::new()), Some(true));
        let off = Map::from_iter([("enable_thinking".to_owned(), Value::Bool(false))]);
        assert_eq!(custom.thinking(Some("qwen3"), &off), Some(false));
        let dsv4 = ChatModel {
            chat_encoding_spec: Some("dsv4".into()),
            ..ChatModel::default()
        };
        assert_eq!(dsv4.thinking(Some("deepseek-v4"), &Map::new()), Some(false));
    }

    /// The reason `messages` is not lowered, with a renderer that accepts anything.
    fn unsupported(messages: Value) -> Option<&'static str> {
        let body = serde_json::to_vec(&json!({"model": "m", "messages": messages})).unwrap();
        let render = |_: &Value| Some(vec![1]);
        let settings = OpenAiSettings::default();
        lower_chat(
            &body,
            &OpenAiHeaders::default(),
            &settings,
            &ChatModel::default(),
            render,
            None,
        )
        .err()
        .map(|reason| reason.0)
    }

    #[test]
    fn messages_python_rejects_go_to_the_engine() {
        for messages in [
            json!([{"role": "user", "content": [{"type": "text", "text": "hi"}, {"type": "file", "file": {"file_id": "f"}}]}]),
            json!([{"role": "user"}]),
            json!([{"role": "user", "content": null}]),
            json!([{"role": "USER", "content": "hi"}]),
            json!([{"role": "bot", "content": "hi"}]),
            json!([{"role": "user", "content": [{"type": "input_text", "text": "hi"}]}]),
            json!([{"role": "assistant", "content": [{"type": "thinking", "thinking": "t"}]}]),
            json!([{"role": "user", "content": [{"type": "tool_reference"}]}]),
            json!([{"role": "user", "content": [{"type": "text"}]}]),
            json!([{"role": "user", "content": 1}]),
            json!(["hi"]),
            json!([{"role": "assistant", "content": "a", "name": 1}]),
            json!([{"role": "assistant", "content": "a", "phase": "draft"}]),
            json!([{"role": "system", "content": "a", "tools": false}]),
            json!([{"role": "assistant", "content": null, "tool_calls": [{"function": null}]}]),
            json!([{"role": "assistant", "content": null, "tool_calls": [{"type": null, "function": {}}]}]),
            json!([{"role": "assistant", "content": null, "tool_calls": [{"function": {"arguments": 1}}]}]),
        ] {
            assert_eq!(
                unsupported(messages.clone()),
                Some("invalid_request"),
                "{messages}"
            );
        }
    }

    #[test]
    fn reasoning_alias_goes_to_the_engine() {
        let message = |fields: Value| {
            let mut message = json!({"role": "Assistant", "content": "a"});
            message
                .as_object_mut()
                .unwrap()
                .extend(fields.as_object().unwrap().clone());
            json!([{"role": "user", "content": "hi"}, message, {"role": "user", "content": "next"}])
        };
        for alias in [
            json!({"reasoning": "r"}),
            json!({"reasoning": "", "reasoning_content": null}),
        ] {
            assert_eq!(
                unsupported(message(alias.clone())),
                Some("unsupported_chat_feature"),
                "{alias}"
            );
        }
        for kept in [
            json!({"reasoning_content": "r"}),
            json!({"reasoning": "ignored", "reasoning_content": "r"}),
            json!({"reasoning": null}),
            json!({"reasoning": {"effort": "high"}}),
        ] {
            assert_eq!(unsupported(message(kept.clone())), None, "{kept}");
        }
    }

    #[test]
    fn text_messages_are_lowered() {
        let messages = json!([
            {"role": "System", "content": "be brief", "tools": []},
            {"role": "user", "content": [{"type": "text", "text": "hi"}, {"type": "tool_reference", "name": "f"}], "name": 1},
            {"role": "Assistant", "content": [{"type": "text", "text": "a"}]},
            {"role": "assistant", "content": null, "phase": null, "tool_calls": [
                {"id": "c", "index": 0, "type": "function", "function": {"name": "f", "arguments": {}}}
            ]},
            {"role": "tool", "content": "42", "tool_call_id": "c"},
        ]);
        assert_eq!(unsupported(messages), None);
    }

    /// `body`'s fields over a one-message chat, lowered under a 4-token context
    /// with a renderer that accepts anything, or why it is not.
    fn lower(body: Value, settings: &OpenAiSettings) -> Result<GenerateRequest, &'static str> {
        let mut request = json!({"model": "m", "messages": [{"role": "user", "content": "hi"}]});
        for (key, value) in body.as_object().unwrap() {
            request[key] = value.clone();
        }
        let model = ChatModel {
            context_length: Some(4),
            ..ChatModel::default()
        };
        lower_chat(
            &serde_json::to_vec(&request).unwrap(),
            &OpenAiHeaders::default(),
            settings,
            &model,
            |_: &Value| Some(vec![1]),
            None,
        )
        .map(|(lowered, _)| lowered)
        .map_err(|reason| reason.0)
    }

    fn max_new_tokens(lowered: &GenerateRequest) -> Option<i64> {
        match lowered
            .sampling_params
            .as_ref()
            .and_then(|p| p.value.as_ref())
        {
            Some(sampling_params_or_list::Value::One(sampling)) => sampling.max_new_tokens,
            _ => unreachable!("one sampling configuration"),
        }
    }

    /// An `n` outside Python's `[1, OPENAI_MAX_N]` goes to the engine, whose
    /// request model refuses it.
    #[test]
    fn n_outside_python_bounds_goes_to_the_engine() {
        let settings = OpenAiSettings::default();
        assert!(lower(json!({"n": 128}), &settings).is_ok());
        for n in [0, 129, i64::MAX] {
            assert_eq!(
                lower(json!({"n": n}), &settings).err(),
                Some("invalid_request"),
                "n={n}"
            );
        }
    }

    /// Python's request model refuses a negative output limit or `top_logprobs`,
    /// whichever limit takes precedence, so such a request goes to the engine.
    #[test]
    fn negative_limits_go_to_the_engine() {
        let settings = OpenAiSettings::default();
        assert!(lower(json!({"top_logprobs": 0}), &settings).is_ok());
        for limits in [
            json!({"top_logprobs": -1}),
            json!({"logprobs": true, "top_logprobs": -1}),
            json!({"max_tokens": -1}),
            json!({"max_completion_tokens": -1}),
            json!({"max_tokens": -1, "max_completion_tokens": 0}),
            json!({"max_tokens": -5, "max_completion_tokens": 3}),
        ] {
            assert_eq!(
                lower(limits.clone(), &settings).err(),
                Some("invalid_request"),
                "{limits}"
            );
        }
    }

    /// Python's `effective_max_tokens`: `max_completion_tokens` wins whenever it
    /// is set, an explicit zero included, in the context check as in the request.
    #[test]
    fn max_completion_tokens_takes_precedence_including_zero() {
        let settings = OpenAiSettings::default();
        let cases = [
            json!({"max_completion_tokens": 0, "max_tokens": 3}),
            json!({"max_completion_tokens": 0, "max_tokens": 5}),
            json!({"max_completion_tokens": 0}),
            json!({"max_tokens": 0}),
            json!({"max_completion_tokens": 4, "max_tokens": 5}),
            json!({"max_tokens": 4}),
            json!({}),
            json!({"max_completion_tokens": 5, "max_tokens": 0}),
        ];
        let lowered: Vec<_> = cases
            .iter()
            .map(|limits| lower(limits.clone(), &settings).map(|lowered| max_new_tokens(&lowered)))
            .collect();
        let invalid = Err("invalid_request");
        let expected = [
            Ok(Some(0)),
            Ok(Some(0)),
            Ok(Some(0)),
            Ok(Some(0)),
            Ok(Some(4)),
            Ok(Some(4)),
            Ok(None),
            invalid,
        ];
        assert_eq!(lowered, expected, "{cases:?}");
        // Past the context only under auto-truncation.
        let truncating = OpenAiSettings {
            allow_auto_truncate: true,
            ..OpenAiSettings::default()
        };
        let lowered = lower(json!({"max_completion_tokens": 5}), &truncating).unwrap();
        assert_eq!(max_new_tokens(&lowered), Some(5));
    }

    #[test]
    fn stream_chunks_repeat_the_stream_created() {
        let body = json!({
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
            "stream": true,
            "stream_options": {"include_usage": true},
        });
        let settings = OpenAiSettings::default();
        let (_, mut responder) = lower_chat(
            &serde_json::to_vec(&body).unwrap(),
            &OpenAiHeaders::default(),
            &settings,
            &ChatModel::default(),
            |_: &Value| Some(vec![1]),
            None,
        )
        .unwrap();
        // A `created` far in the past stands in for the clock ticking mid-stream:
        // a chunk that re-reads the clock would report a different second.
        responder.created = 1;
        let meta = |finish: Value| json!({"id": "r", "finish_reason": finish, "prompt_tokens": 1, "completion_tokens": 1});
        let mut events = Vec::new();
        for frame in [
            json!({"text": "a", "output_ids": [2], "meta_info": meta(Value::Null)}),
            json!({"text": "a", "output_ids": [2], "meta_info": meta(json!({"type": "stop"}))}),
        ] {
            events.extend(
                responder
                    .stream_data(Ok(serde_json::from_value(frame).unwrap()))
                    .unwrap(),
            );
        }
        events.extend(responder.stream_end());
        let created: Vec<Value> = events
            .iter()
            .filter_map(|event| serde_json::from_str::<Value>(event.strip_prefix("data: ")?).ok())
            .map(|chunk| chunk["created"].clone())
            .collect();
        assert!(created.len() > 1, "{events:?}");
        assert!(created.iter().all(|c| *c == json!(1)), "{created:?}");
    }

    /// A K3 cache hit reaching the generation stub left out of `prompt_tokens`
    /// is capped at `prompt_tokens`; one ending before the stub, and other
    /// models, keep the engine's count. Unary, final-usage and continuous-usage
    /// replies agree.
    #[test]
    fn kimi_k3_cached_tokens_exclude_the_generation_stub() {
        let k3 = ChatModel {
            chat_encoding_spec: Some("kimi_k3".into()),
            ..ChatModel::default()
        };
        let other = ChatModel::default();
        // (model, engine prompt, engine cached, reported prompt, reported cached)
        let cases = [
            (&k3, 2075, 2073, 2072, 2072),
            (&k3, 2075, 2000, 2072, 2000),
            (&other, 2075, 2073, 2075, 2073),
        ];
        let stream_options = [
            None,
            Some(json!({"include_usage": true})),
            Some(json!({"continuous_usage_stats": true})),
        ];
        for (model, prompt, cached, want_prompt, want_cached) in cases {
            for options in &stream_options {
                let usage = one_frame_usage(model, options.as_ref(), prompt, cached);
                assert_eq!(
                    usage["prompt_tokens"],
                    json!(want_prompt),
                    "{options:?} {usage}"
                );
                assert_eq!(
                    usage["prompt_tokens_details"]["cached_tokens"],
                    json!(want_cached),
                    "{options:?} {usage}"
                );
            }
        }
    }

    /// A K3 request with ordinary and deferred tools whose `tool_choice` forces
    /// a call gets the forced-call tag and tools-close stop, and its output's
    /// calls are parsed as under `auto`.
    #[test]
    fn forced_tool_choice_lowers_and_parses_kimi_k3_calls() {
        let k3 = ChatModel {
            chat_encoding_spec: Some("kimi_k3".into()),
            ..ChatModel::default()
        };
        let settings = OpenAiSettings {
            reasoning_parser: Some("kimi_k3".into()),
            tool_call_parser: Some("kimi_k3".into()),
            tool_strict_level: Some(0),
            ..OpenAiSettings::default()
        };
        let tools = json!([
            {"type": "function", "function": {"name": "get_weather", "parameters": {
                "type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}},
            {"type": "function", "function": {"name": "get_time"}},
            {"type": "function", "defer_loading": true, "function": {
                "name": "DeferredToolPlaceholder", "parameters": {"type": "object", "properties": {}}}},
        ]);
        let output = "I need the weather.<|close|>think<|sep|><|open|>tools<|sep|>\
            <|open|>call tool=\"get_weather\" index=\"1\"<|sep|>\
            <|open|>argument key=\"city\" type=\"string\"<|sep|>Paris<|close|>argument<|sep|>\
            <|close|>call<|sep|>";
        for (choice, callable) in [
            (
                json!("required"),
                vec!["get_weather", "get_time", "DeferredToolPlaceholder"],
            ),
            (
                json!({"type": "function", "function": {"name": "get_weather"}}),
                vec!["get_weather"],
            ),
        ] {
            let body = json!({
                "model": "m",
                "messages": [{"role": "user", "content": "weather?"}],
                "tools": tools,
                "tool_choice": choice,
            });
            let lower = |settings: &OpenAiSettings| {
                lower_chat(
                    &serde_json::to_vec(&body).unwrap(),
                    &OpenAiHeaders::default(),
                    settings,
                    &k3,
                    |_: &Value| Some(vec![1]),
                    None,
                )
            };
            let (generate, responder) = lower(&settings).unwrap();
            let sampling = serde_json::to_value(&generate).unwrap()["sampling_params"].clone();
            let tag: Value =
                serde_json::from_str(sampling["structural_tag"].as_str().unwrap()).unwrap();
            let calls = &tag["format"]["elements"][1]["content"]["tags"];
            let names: Vec<&str> = calls
                .as_array()
                .unwrap()
                .iter()
                .map(|call| call["begin"].as_str().unwrap())
                .map(|begin| begin.split('"').nth(1).unwrap())
                .collect();
            assert_eq!(names, callable, "{choice}");
            assert_eq!(sampling["stop"], json!([KIMI_K3_TOOLS_CLOSE]), "{choice}");

            let frame: GenerateResponse = serde_json::from_value(json!({
                "text": output,
                "output_ids": [2],
                "meta_info": {
                    "id": "r",
                    "finish_reason": {"type": "stop", "matched": KIMI_K3_TOOLS_CLOSE},
                    "prompt_tokens": 1,
                    "completion_tokens": 1,
                },
            }))
            .unwrap();
            let reply = responder.unary(vec![frame]).expect("unary reply");
            let choice_out = &serde_json::from_str::<Value>(&reply.body).unwrap()["choices"][0];
            assert_eq!(choice_out["finish_reason"], "tool_calls", "{choice}");
            let message = &choice_out["message"];
            assert_eq!(message["reasoning_content"], "I need the weather.");
            assert_eq!(message["tool_calls"][0]["function"]["name"], "get_weather");
            assert_eq!(
                message["tool_calls"][0]["function"]["arguments"],
                "{\"city\": \"Paris\"}"
            );

            // Unreported or above `OFF`, the engine's forced grammar may hold
            // every tool strict, which this tag does not.
            for level in [None, Some(1), Some(2)] {
                let strict = OpenAiSettings {
                    tool_strict_level: level,
                    ..settings.clone()
                };
                assert_eq!(
                    lower(&strict).err(),
                    Some(Unsupported("tool_strict_level")),
                    "{choice} {level:?}"
                );
            }
        }
    }

    /// A qwen3_coder request whose `tool_choice` forces a call gets xgrammar's
    /// `qwen_3_coder` tag, its think excludes left to the reasoning parser, and
    /// its output's calls are parsed as under `auto`. A tool parser without a
    /// tag here still sends a forced choice to the engine.
    #[test]
    fn forced_tool_choice_lowers_and_parses_qwen3_coder_calls() {
        let settings = OpenAiSettings {
            reasoning_parser: Some("qwen3".into()),
            tool_call_parser: Some("qwen3_coder".into()),
            tool_strict_level: Some(0),
            ..OpenAiSettings::default()
        };
        let tools = json!([
            {"type": "function", "function": {"name": "get_weather", "parameters": {
                "type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}},
            {"type": "function", "function": {"name": "get_time"}},
        ]);
        let output = "Checking.</think>\n\n<tool_call>\n<function=get_weather>\n\
            <parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>";
        for (choice, callable) in [
            (json!("required"), vec!["get_weather", "get_time"]),
            (
                json!({"type": "function", "function": {"name": "get_weather"}}),
                vec!["get_weather"],
            ),
        ] {
            let body = json!({
                "model": "m",
                "messages": [{"role": "user", "content": "weather?"}],
                "tools": tools,
                "tool_choice": choice,
            });
            let lower = |settings: &OpenAiSettings| {
                lower_chat(
                    &serde_json::to_vec(&body).unwrap(),
                    &OpenAiHeaders::default(),
                    settings,
                    &ChatModel::default(),
                    |_: &Value| Some(vec![1]),
                    None,
                )
            };
            let (generate, responder) = lower(&settings).unwrap();
            let sampling = serde_json::to_value(&generate).unwrap()["sampling_params"].clone();
            let tag: Value =
                serde_json::from_str(sampling["structural_tag"].as_str().unwrap()).unwrap();
            let format = &tag["format"];
            let calls = match format["type"].as_str() {
                Some("triggered_tags") => {
                    assert_eq!(format["excludes"], json!([]), "{choice}");
                    format["tags"].as_array().unwrap().clone()
                }
                _ => vec![format.clone()],
            };
            let names: Vec<&str> = calls
                .iter()
                .map(|call| call["begin"].as_str().unwrap())
                .map(|begin| begin.trim_start_matches("<tool_call>\n<function="))
                .map(|name| name.trim_end_matches(">\n"))
                .collect();
            assert_eq!(names, callable, "{choice}");

            let frame: GenerateResponse = serde_json::from_value(json!({
                "text": output,
                "output_ids": [2],
                "meta_info": {
                    "id": "r",
                    "finish_reason": {"type": "stop"},
                    "prompt_tokens": 1,
                    "completion_tokens": 1,
                },
            }))
            .unwrap();
            let reply = responder.unary(vec![frame]).expect("unary reply");
            let choice_out = &serde_json::from_str::<Value>(&reply.body).unwrap()["choices"][0];
            assert_eq!(choice_out["finish_reason"], "tool_calls", "{choice}");
            let message = &choice_out["message"];
            assert_eq!(message["reasoning_content"], "Checking.");
            assert_eq!(message["tool_calls"][0]["function"]["name"], "get_weather");
            assert_eq!(
                message["tool_calls"][0]["function"]["arguments"],
                "{\"city\": \"Paris\"}"
            );

            let hermes = OpenAiSettings {
                tool_call_parser: Some("hermes".into()),
                ..settings.clone()
            };
            assert_eq!(lower(&hermes).err(), Some(Unsupported("tool_choice")));
        }
    }

    /// A reported `SGLANG_TOOL_STRICT_LEVEL` above `OFF` leaves a request
    /// whose tools a tool parser constrains to the engine, `tool_choice:
    /// "none"` aside. An unreported level still lowers `auto`, which assumes
    /// the default.
    #[test]
    fn a_strict_level_above_off_leaves_tool_requests_to_the_engine() {
        let k3 = ChatModel {
            chat_encoding_spec: Some("kimi_k3".into()),
            ..ChatModel::default()
        };
        let lower = |choice: &str, parser: Option<&str>, level: Option<i64>| {
            let body = json!({
                "model": "m",
                "messages": [{"role": "user", "content": "time?"}],
                "tools": [{"type": "function", "function": {"name": "get_time"}}],
                "tool_choice": choice,
            });
            let settings = OpenAiSettings {
                tool_call_parser: parser.map(Into::into),
                tool_strict_level: level,
                ..OpenAiSettings::default()
            };
            lower_chat(
                &serde_json::to_vec(&body).unwrap(),
                &OpenAiHeaders::default(),
                &settings,
                &k3,
                |_: &Value| Some(vec![1]),
                None,
            )
            .map(|_| ())
        };
        for level in [None, Some(0)] {
            assert_eq!(lower("auto", Some("kimi_k3"), level), Ok(()), "{level:?}");
        }
        for level in [Some(1), Some(2)] {
            assert_eq!(
                lower("auto", Some("kimi_k3"), level),
                Err(Unsupported("tool_strict_level")),
                "{level:?}"
            );
            assert_eq!(lower("none", Some("kimi_k3"), level), Ok(()), "{level:?}");
            // Without a tool parser the tools only reach the prompt.
            assert_eq!(lower("auto", None, level), Ok(()), "{level:?}");
        }
    }

    /// A K3 request with ordinary and deferred tools and `tool_choice: "none"`
    /// gets the nonempty-response tag, no tools-close stop, and its output as
    /// content. Another constraint or tool parser leaves it untagged.
    #[test]
    fn none_tool_choice_constrains_kimi_k3_to_a_response() {
        let k3 = ChatModel {
            chat_encoding_spec: Some("kimi_k3".into()),
            ..ChatModel::default()
        };
        let settings = OpenAiSettings {
            reasoning_parser: Some("kimi_k3".into()),
            tool_call_parser: Some("kimi_k3".into()),
            ..OpenAiSettings::default()
        };
        let body = json!({
            "model": "m",
            "messages": [{"role": "user", "content": "hello"}],
            "tools": [
                {"type": "function", "function": {"name": "get_time"}},
                {"type": "function", "defer_loading": true, "function": {
                    "name": "DeferredToolPlaceholder", "parameters": {"type": "object", "properties": {}}}},
            ],
            "tool_choice": "none",
        });
        let lower = |body: &Value, settings: &OpenAiSettings| {
            lower_chat(
                &serde_json::to_vec(body).unwrap(),
                &OpenAiHeaders::default(),
                settings,
                &k3,
                |_: &Value| Some(vec![1]),
                None,
            )
        };
        let (generate, responder) = lower(&body, &settings).unwrap();
        let sampling = serde_json::to_value(&generate).unwrap()["sampling_params"].clone();
        let tag: Value =
            serde_json::from_str(sampling["structural_tag"].as_str().unwrap()).unwrap();
        let response = &tag["format"]["elements"][0]["elements"];
        assert_eq!(response[0]["begin"], "<|open|>response<|sep|>");
        assert_eq!(response[1]["begin"], "");
        assert!(
            sampling.get("stop").is_none_or(Value::is_null),
            "{sampling}"
        );

        let output = "Greet back.<|close|>think<|sep|>\
            <|open|>response<|sep|>Hello!<|close|>response<|sep|><|close|>message<|sep|>";
        let frame: GenerateResponse = serde_json::from_value(json!({
            "text": output,
            "output_ids": [2],
            "meta_info": {
                "id": "r",
                "finish_reason": {"type": "stop"},
                "prompt_tokens": 1,
                "completion_tokens": 1,
            },
        }))
        .unwrap();
        let reply = responder.unary(vec![frame]).expect("unary reply");
        let choice = &serde_json::from_str::<Value>(&reply.body).unwrap()["choices"][0];
        assert_eq!(choice["message"]["reasoning_content"], "Greet back.");
        assert_eq!(choice["message"]["content"], "Hello!");
        assert_eq!(choice["message"]["tool_calls"], Value::Null);

        // `to_sampling_params` only warns: another constraint wins, unserved.
        let mut constrained = body.clone();
        constrained["regex"] = json!("[a-z]+");
        let (generate, _) = lower(&constrained, &settings).unwrap();
        let sampling = serde_json::to_value(&generate).unwrap()["sampling_params"].clone();
        assert!(sampling.get("structural_tag").is_none_or(Value::is_null));

        let qwen = OpenAiSettings {
            tool_call_parser: Some("qwen3_coder".into()),
            ..settings.clone()
        };
        let (generate, _) = lower(&body, &qwen).unwrap();
        let sampling = serde_json::to_value(&generate).unwrap()["sampling_params"].clone();
        assert!(sampling.get("structural_tag").is_none_or(Value::is_null));
    }

    /// A K3 stream asking for `internal_content` goes to the engine, which
    /// keeps the token provenance it needs; other models ignore the option.
    #[test]
    fn kimi_k3_internal_content_goes_to_the_engine() {
        let k3 = ChatModel {
            chat_encoding_spec: Some("kimi_k3".into()),
            ..ChatModel::default()
        };
        let lower = |model: &ChatModel| {
            let body = json!({
                "model": "m",
                "messages": [{"role": "user", "content": "hi"}],
                "stream": true,
                "stream_options": {"include_internal_content": true},
            });
            lower_chat(
                &serde_json::to_vec(&body).unwrap(),
                &OpenAiHeaders::default(),
                &OpenAiSettings::default(),
                model,
                |_: &Value| Some(vec![1]),
                None,
            )
            .err()
            .map(|reason| reason.0)
        };
        assert_eq!(lower(&k3), Some("internal_content"));
        assert_eq!(lower(&ChatModel::default()), None);
    }

    /// A K3 stream sgl-router converts for the Messages API takes
    /// `_KIMI_MESSAGES_WIRE`: OpenAI's ids and finish reasons, deltas without
    /// null fields, the prompt usage on the role frame, continuation tool-call
    /// deltas with only the index and arguments, and a client abort before the
    /// stream starts as the K3 error reply.
    #[test]
    fn kimi_k3_messages_stream_takes_the_messages_wire() {
        let k3 = ChatModel {
            chat_encoding_spec: Some("kimi_k3".into()),
            ..ChatModel::default()
        };
        let settings = OpenAiSettings {
            tool_call_parser: Some("kimi_k3".into()),
            tool_strict_level: Some(0),
            ..OpenAiSettings::default()
        };
        let responder = || {
            let body = json!({
                "model": "m",
                "messages": [{"role": "user", "content": "time?"}],
                "tools": [{"type": "function", "function": {"name": "get_time"}}],
                "stream": true,
            });
            let (_, mut responder) = lower_chat(
                &serde_json::to_vec(&body).unwrap(),
                &OpenAiHeaders::default(),
                &settings,
                &k3,
                |_: &Value| Some(vec![1]),
                None,
            )
            .unwrap();
            responder.use_kimi_messages_stream();
            responder
        };
        let frame = |text: &str, finish_reason: Value| -> GenerateResponse {
            serde_json::from_value(json!({
                "text": text,
                "output_ids": [2],
                "meta_info": {
                    "id": "r",
                    "finish_reason": finish_reason,
                    "prompt_tokens": 5,
                    "completion_tokens": 1,
                    "cached_tokens": 2,
                },
            }))
            .unwrap()
        };
        let chunks = |events: Vec<String>| -> Vec<Value> {
            events
                .iter()
                .filter_map(|e| serde_json::from_str(e.strip_prefix("data: ")?.trim()).ok())
                .collect()
        };

        let mut stream = responder();
        let mut events = stream
            .stream_data(Ok(frame(
                "<|open|>tools<|sep|><|open|>call tool=\"get_time\" index=\"1\"<|sep|>",
                Value::Null,
            )))
            .unwrap();
        events.extend(
            stream
                .stream_data(Ok(frame(
                    "<|close|>call<|sep|>",
                    json!({"type": "abort", "message": "Cancelled."}),
                )))
                .unwrap(),
        );
        events.extend(stream.stream_end());
        let chunks = chunks(events);
        assert!(chunks.iter().all(|c| c["id"] == "r"), "{chunks:?}");
        let role = &chunks[0];
        assert_eq!(
            role["choices"][0]["delta"],
            json!({"role": "assistant", "content": ""})
        );
        // K3's generation stub is left out of the reported prompt tokens.
        assert_eq!(role["usage"]["prompt_tokens"], 2);
        assert_eq!(role["usage"]["prompt_tokens_details"]["cached_tokens"], 2);
        let calls: Vec<&Value> = chunks
            .iter()
            .filter_map(|c| c["choices"][0]["delta"].get("tool_calls"))
            .collect();
        assert_eq!(calls[0][0]["function"]["name"], "get_time");
        assert_eq!(calls[0][0]["function"]["arguments"], "{");
        for call in &calls[1..] {
            let keys: Vec<&String> = call[0].as_object().unwrap().keys().collect();
            assert_eq!(keys, ["function", "index"], "{call}");
        }
        for chunk in &chunks {
            let delta = &chunk["choices"][0]["delta"];
            assert!(
                delta
                    .as_object()
                    .is_none_or(|d| d.values().all(|v| !v.is_null()))
            );
        }
        assert!(
            chunks
                .iter()
                .any(|c| c["choices"][0]["finish_reason"] == "abort")
        );

        let mut aborted = responder();
        let reply = aborted
            .stream_data(Ok(frame(
                "",
                json!({"type": "abort", "message": "Rejected.", "status_code": 429}),
            )))
            .unwrap_err();
        assert_eq!(reply.status, 429);
        let body: Value = serde_json::from_str(&reply.body).unwrap();
        assert_eq!(body["error"]["message"], "Rejected.");
    }

    /// The usage of a one-frame chat reply with cache reporting on: unary
    /// without `stream_options`, streamed with them. A K3 stream has no
    /// continuous usage; its first usage is on the choice's end frame.
    fn one_frame_usage(
        model: &ChatModel,
        stream_options: Option<&Value>,
        prompt_tokens: u32,
        cached_tokens: u32,
    ) -> Value {
        let mut body = json!({"model": "m", "messages": [{"role": "user", "content": "hi"}]});
        if let Some(options) = stream_options {
            body["stream"] = json!(true);
            body["stream_options"] = options.clone();
        }
        let settings = OpenAiSettings {
            enable_cache_report: true,
            ..OpenAiSettings::default()
        };
        let (_, mut responder) = lower_chat(
            &serde_json::to_vec(&body).unwrap(),
            &OpenAiHeaders::default(),
            &settings,
            model,
            |_: &Value| Some(vec![1]),
            None,
        )
        .unwrap();
        let frame: GenerateResponse = serde_json::from_value(json!({
            "text": "a",
            "output_ids": [2],
            "meta_info": {
                "id": "r",
                "finish_reason": {"type": "stop"},
                "prompt_tokens": prompt_tokens,
                "completion_tokens": 1,
                "cached_tokens": cached_tokens,
            },
        }))
        .unwrap();
        if stream_options.is_none() {
            let reply = responder.unary(vec![frame]).expect("unary reply");
            return serde_json::from_str::<Value>(&reply.body).unwrap()["usage"].clone();
        }
        let mut events = responder.stream_data(Ok(frame)).unwrap();
        events.extend(responder.stream_end());
        events
            .iter()
            .filter_map(|event| serde_json::from_str::<Value>(event.strip_prefix("data: ")?).ok())
            .find_map(|chunk| {
                let choice_usage = chunk["choices"].get(0).and_then(|c| c.get("usage"));
                choice_usage
                    .or_else(|| chunk.get("usage"))
                    .filter(|u| !u.is_null())
                    .cloned()
            })
            .expect("usage chunk")
    }
}
