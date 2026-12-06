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

use super::kimi_k3_tag::{
    ForcedChoice, auto_tool_call_tag, forced_tool_call_tag, none_tool_call_tag,
};
use super::kimi_k3_wire::{self, KimiK3Wire};
use super::request::{
    OneOrList, ResponseFormat, StreamOptions, custom_labels, default_model, format_json_schema,
    lax_bool, lora_path, one, usage_flags, yes,
};
use super::wire::{
    Reply, StreamState, abort_event, cached_per_prompt, error_reply, finish_fields, logprob_slice,
    logprobs_length, now, status_abort, unary_reply, unary_response,
};
use super::{OpenAiHeaders, OpenAiSettings, OpenAiTokenizer, Unsupported};
use crate::py::{pydantic_bool, python_json};
use crate::think::{ReasoningDefault, ReasoningOptions, ThinkConfig, ThinkDetector, think_config};
use crate::tool_call::{ToolCallItem, ToolDetector, tool_call_id, tool_detector};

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
            .is_some_and(|m| m.iter().any(has_tools_or_media))
    {
        return Err(Unsupported("unsupported_chat_feature"));
    }
    let labels = custom_labels(headers, settings)?;
    if settings.return_input_ids || settings.return_output_ids || headers.sglext_ids {
        return Err(Unsupported("sglext_output"));
    }
    let reasoning_parser = settings.reasoning_parser.as_deref();
    let tool_call_parser = settings.tool_call_parser.as_deref();
    // Only K3's tool parser has its forced-call structural tag here.
    let tools = request_tools(&raw, tool_call_parser == Some("kimi_k3"))?;
    // `SGLANG_TOOL_STRICT_LEVEL`: above `OFF` Python constrains `auto` over any
    // tools (`FUNCTION`) and holds every tool strict (`PARAMETER`), which the
    // grammars here do not model. A forced call, lowered only by this layer's
    // own tag, also needs the engine to report the level; `auto`, lowered
    // before the level was reported, assumes the default.
    if let (Some(_), Some(choice)) = (tool_call_parser, &tools)
        && *choice != ToolChoice::None
        && !match settings.tool_strict_level {
            Some(level) => level == 0,
            None => *choice == ToolChoice::Auto,
        }
    {
        return Err(Unsupported("tool_strict_level"));
    }
    // `tool_choice: "none"` keeps the tools out of parsing and the prompt's
    // tool framing (`_process_messages` skips both for it).
    let parses_tools = tools
        .as_ref()
        .is_some_and(|choice| *choice != ToolChoice::None);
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
    let tool_definitions = raw.get("tools").and_then(Value::as_array).cloned();
    let tool_parsing = match (tool_call_parser, parses_tools, &tool_definitions) {
        (Some(parser), true, Some(definitions)) if deepseek.is_none() => {
            tool_detector(parser, definitions).ok_or(Unsupported("tool_parser"))?;
            Some((parser.to_owned(), definitions.clone()))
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

    let mut lowered = generate_body(
        &request, &kwargs, model, prompt_ids, thinking, headers, settings,
    )?;
    lowered.custom_labels = labels;
    // `get_structure_constraint`: K3's tool parser constrains tool calls by its
    // structural tag, unless the request is already constrained; Python tests
    // the constraints by truthiness, so empty strings are unset.
    let Some(sampling_params_or_list::Value::One(sampling)) = lowered
        .sampling_params
        .as_mut()
        .and_then(|p| p.value.as_mut())
    else {
        unreachable!("one sampling configuration")
    };
    let constrained = [&sampling.regex, &sampling.ebnf, &sampling.json_schema]
        .iter()
        .any(|value| value.as_deref().is_some_and(|v| !v.is_empty()));
    let forced = tools.as_ref().and_then(ToolChoice::forced);
    if let (Some(forced), Some((tool_parser, _)), Some(definitions)) =
        (forced, &tool_parsing, &tool_definitions)
        && tool_parser == "kimi_k3"
    {
        // `to_sampling_params` refuses a forced call under another output
        // constraint, except a JSON `response_format` a renderer states in the
        // prompt, which it drops; the engine's layer serves both.
        if constrained {
            return Err(Unsupported("tool_choice"));
        }
        let tag = forced_tool_call_tag(definitions, forced, request.parallel_tool_calls)
            .ok_or(Unsupported("invalid_request"))?;
        sampling.structural_tag = Some(python_json(&tag, true));
    } else if let (Some((tool_parser, _)), Some(definitions)) = (&tool_parsing, &tool_definitions)
        && tool_parser == "kimi_k3"
        && !constrained
    {
        // `strip_structural_tag_excludes`: the reasoning parser owns the think tokens.
        let strip = parser
            .map(|config| config.think_tokens())
            .unwrap_or_default();
        let strip: Vec<&str> = strip.into_iter().filter(|t| !t.is_empty()).collect();
        if let Some(tag) = auto_tool_call_tag(definitions, request.parallel_tool_calls, &strip)? {
            sampling.structural_tag = Some(python_json(&tag, true));
        }
    } else if tools == Some(ToolChoice::None)
        && tool_call_parser == Some("kimi_k3")
        && model.is_kimi_k3()
        && !constrained
    {
        // `_process_messages`: the K3 prompt still lists the tools, so the
        // output is held to a nonempty response with no tools section.
        sampling.structural_tag = Some(python_json(&none_tool_call_tag(), true));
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
    // The K3 wire reports usage only at each choice's end and in the summary.
    let continuous_usage_stats = continuous_usage_stats && !model.is_kimi_k3();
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
        kimi_k3_wire: model.is_kimi_k3().then(KimiK3Wire::default),
        interruption: None,
    };
    Ok((lowered, responder))
}

/// A request's `tool_choice`, among the values the lowered path serves.
#[derive(Debug, Clone, PartialEq, Eq)]
enum ToolChoice {
    Auto,
    None,
    Required,
    /// `{"type": "function", "function": {"name": ...}}`.
    Named(String),
}

impl ToolChoice {
    /// The choice as Pydantic reads it; `None` for a value it types otherwise
    /// or rejects, which the engine's OpenAI layer answers.
    fn parse(raw: &Map<String, Value>) -> Option<Self> {
        match raw.get("tool_choice") {
            None | Some(Value::Null) => Some(Self::Auto),
            Some(Value::String(choice)) => match choice.as_str() {
                "auto" => Some(Self::Auto),
                "none" => Some(Self::None),
                "required" => Some(Self::Required),
                _ => None,
            },
            Some(Value::Object(choice)) if choice.get("type").is_none_or(|t| t == "function") => {
                let name = choice.get("function")?.get("name")?.as_str()?;
                Some(Self::Named(name.to_owned()))
            }
            Some(_) => None,
        }
    }

    /// `"required"` or a named tool: the output must call a tool.
    fn forced(&self) -> Option<ForcedChoice<'_>> {
        match self {
            Self::Required => Some(ForcedChoice::Required),
            Self::Named(name) => Some(ForcedChoice::Named(name)),
            Self::Auto | Self::None => None,
        }
    }
}

/// The `tool_choice` of a request that declares tools, or `None` without any.
/// `ToolChoice::None` turns the tools off for parsing and the prompt, but K3
/// still constrains its output.
///
/// `auto` over non-strict tools adds no constraint beyond the tool parser's.
/// A choice that forces a call is served only with `forced_tag`, for a tool
/// parser whose structural tag for it this layer builds; for the others it
/// depends on the engine's own grammars.
fn request_tools(
    raw: &Map<String, Value>,
    forced_tag: bool,
) -> Result<Option<ToolChoice>, Unsupported> {
    let choice = ToolChoice::parse(raw)
        .filter(|choice| forced_tag || choice.forced().is_none())
        .ok_or(Unsupported("tool_choice"))?;
    let tools = match raw.get("tools") {
        // `_validate_request`: a forced choice needs a tool to call.
        None | Some(Value::Null) if choice.forced().is_some() => {
            return Err(Unsupported("invalid_request"));
        }
        None | Some(Value::Null) => return Ok(None),
        Some(Value::Array(tools)) => tools,
        Some(_) => return Err(Unsupported("invalid_request")),
    };
    let mut names = Vec::with_capacity(tools.len());
    for tool in tools {
        let function = &tool["function"];
        let well_formed = tool.get("type").is_none_or(Value::is_string)
            // A deferred tool lowers: every renderer dumps the flag as
            // `Tool._propagate_defer_loading` leaves it, and the templates that
            // read it (GLM-5.3's) hide the tool as Python's do. A value pydantic
            // would refuse goes to the engine for its 400.
            && is_pydantic_flag(tool.get("defer_loading"))
            && is_pydantic_flag(function.get("defer_loading"))
            && function.get("strict").is_none_or(|s| s == false)
            && function
                .get("description")
                .is_none_or(|d| d.is_string() || d.is_null())
            && (function["parameters"].is_null() || schema_is_standard(&function["parameters"]));
        let (true, Some(name)) = (well_formed, function["name"].as_str()) else {
            return Err(Unsupported("tool_definition"));
        };
        names.push(name);
    }
    // `_validate_request`: a forced choice needs a tool to call, and a named
    // one a tool of its name.
    match choice.forced() {
        Some(_) if tools.is_empty() => return Err(Unsupported("invalid_request")),
        Some(ForcedChoice::Named(name)) if !names.contains(&name) => {
            return Err(Unsupported("invalid_request"));
        }
        _ => {}
    }
    Ok((!tools.is_empty()).then_some(choice))
}

const SCHEMA_TYPES: &[&str] = &[
    "string", "number", "integer", "boolean", "object", "array", "null",
];

/// Whether `value` is an unset `Optional[bool]` or one pydantic's lax `bool`
/// accepts.
fn is_pydantic_flag(value: Option<&Value>) -> bool {
    value.is_none_or(|value| value.is_null() || pydantic_bool(value).is_ok())
}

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
    let strings = |v: &Value| v.as_array().is_some_and(|l| l.iter().all(Value::is_string));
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
        "dependentRequired" => value.as_object().is_some_and(|m| m.values().all(strings)),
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
    if request.messages.is_empty() || request.n < 1 {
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
    let max_output = request
        .max_completion_tokens
        .filter(|&n| n != 0)
        .or(request.max_tokens);
    if let Some(max_output) = max_output.filter(|&n| n != 0) {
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
        max_new_tokens: request
            .max_completion_tokens
            .filter(|&n| n != 0)
            .or(request.max_tokens),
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
    /// The Kimi-K3 response shape a `kimi_k3` chat encoding answers in;
    /// `None` keeps OpenAI's.
    kimi_k3_wire: Option<KimiK3Wire>,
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
            if self.kimi_k3_wire.is_some() {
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
        let Some(mut wire) = self.kimi_k3_wire else {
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
        match self.kimi_k3_wire {
            Some(_) => kimi_k3_wire::error_reply(reply),
            None => reply,
        }
    }

    /// `response_id`: the K3 wire's own, once a frame set it, else the rid.
    fn response_id(&self) -> &str {
        self.kimi_k3_wire
            .as_ref()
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
                self.stream.started = true;
                self.stream_frame(&content, started)?
            }
            // `errors_end_choices`: a K3 stream that fails mid-response ends
            // its open choices instead of sending an error event.
            Err(_) if self.kimi_k3_wire.is_some() && started => {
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

    /// One `/generate` frame; `started` is whether an earlier frame started the
    /// stream. `Err` is a K3 client error before the stream starts.
    fn stream_frame(
        &mut self,
        content: &GenerateResponse,
        started: bool,
    ) -> Result<Vec<String>, Reply> {
        let index = u64::from(content.index.unwrap_or(0));
        let mut meta = content.meta_info.clone().unwrap_or_default();
        self.report_prompt_tokens(&mut meta);
        self.stream.record(index, &meta);
        if let Some(wire) = &mut self.kimi_k3_wire {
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
            if self.kimi_k3_wire.is_some()
                && let Some((code, message)) = status_abort(meta.finish_reason.as_ref())
            {
                // `check_abort`: before the stream starts, a client error is
                // the reply, as the `HTTPException` handler shapes it.
                if !started && code < 500 {
                    let reply = error_reply(message, &code.to_string(), code);
                    return Err(kimi_k3_wire::error_reply(reply));
                }
                self.finish_reasons
                    .push((index, "abort".into(), Value::Null));
                self.interruption = Some(Interruption::Abort);
                self.stream.stopped = true;
                return Ok(Vec::new());
            }
            if let Some(event) = abort_event(meta.finish_reason.as_ref()) {
                self.stream.stopped = true;
                return Ok(vec![event]);
            }
            self.finish_reasons
                .push((index, finish_type.clone(), matched_stop));
        }
        if self.roles_sent.insert(index) {
            events.push(self.chunk(
                index,
                json!({"reasoning_content": null, "role": "assistant", "content": ""}),
                None,
                None,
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
            return Ok(events);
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
            if let Some(wire) = &mut self.kimi_k3_wire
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
            // `ChatCompletionResponseStreamChoice._serialize` omits absent tool calls.
            let delta = |content: Value, tool_calls: Option<Value>| {
                let mut delta =
                    json!({"role": null, "content": content, "reasoning_content": null});
                if let Some(tool_calls) = tool_calls {
                    delta["tool_calls"] = tool_calls;
                }
                delta
            };
            if !normal.is_empty() {
                let mut chunk = self.chunk_json(index, delta(normal.into(), None), None, None);
                chunk["usage"] = usage.clone();
                events.push(format!("data: {chunk}\n\n"));
            }
            for call in calls {
                self.has_tool_calls.insert(index);
                for tool_call in self.stream_tool_calls(&call) {
                    let calls = json!([tool_call]);
                    let mut chunk =
                        self.chunk_json(index, delta(Value::Null, Some(calls)), None, None);
                    chunk["usage"] = usage.clone();
                    events.push(format!("data: {chunk}\n\n"));
                }
            }
        } else if !delta.is_empty() {
            let usage = self.chunk_usage(index);
            events.push(self.chunk(
                index,
                json!({"reasoning_content": null, "content": delta}),
                remaining_logprobs.take(),
                usage,
            ));
        }
        let has_parser =
            self.settings.reasoning_parser.is_some() || self.settings.tool_call_parser.is_some();
        if remaining_logprobs.is_some() && has_parser {
            let usage = self.chunk_usage(index);
            events.push(self.chunk(
                index,
                json!({"reasoning_content": null}),
                remaining_logprobs,
                usage,
            ));
        }
        Ok(events)
    }

    /// The `ToolCall` deltas one streamed call item sends. Python streams an id
    /// and name only for a non-empty name; the K3 wire opens that call with
    /// `arguments: ""` (`split_tool_call_opening`), and its continuation deltas
    /// carry only the index and the arguments.
    fn stream_tool_calls(&self, call: &ToolCallItem) -> Vec<Value> {
        let named = !call.name.is_empty();
        if self.kimi_k3_wire.is_none() {
            let mut tool_call = self.tool_call(call.tool_index, call);
            if !named {
                tool_call["id"] = Value::Null;
                tool_call["function"]["name"] = Value::Null;
            }
            return vec![tool_call];
        }
        let arguments = |arguments: &str| json!({"index": call.tool_index, "function": {"arguments": arguments}});
        let mut deltas = Vec::new();
        if named {
            let opening = ToolCallItem {
                parameters: String::new(),
                ..call.clone()
            };
            deltas.push(self.tool_call(call.tool_index, &opening));
        }
        if !named || !call.parameters.is_empty() {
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
            let delta = json!({"reasoning_content": null, "content": content});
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
            let delta = json!({
                "role": null,
                "content": null,
                "reasoning_content": null,
                "tool_calls": [tool_call],
            });
            let mut chunk = self.chunk_json(index, delta, None, None);
            chunk["usage"] = usage.clone().unwrap_or(Value::Null);
            events.push(format!("data: {chunk}\n\n"));
        }
        if logprobs.is_some() {
            events.push(self.chunk(index, json!({"reasoning_content": null}), logprobs, usage));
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
                let mut chunk =
                    self.chunk_json(index, json!({"reasoning_content": null}), None, None);
                // A call the stream left open does not finish as `tool_calls`.
                let tool_calls = self.has_tool_calls.contains(&index)
                    && !self
                        .tool_detectors
                        .get(&index)
                        .is_some_and(|detector| detector.has_incomplete_call());
                let finish_reason = match finish_type.as_str() {
                    "stop" if tool_calls => "tool_calls",
                    _ if self.kimi_k3_wire.is_some() => kimi_k3_wire::finish_reason(&finish_type),
                    _ => &finish_type,
                };
                chunk["choices"][0]["finish_reason"] = json!(finish_reason);
                chunk["choices"][0]["matched_stop"] = matched_stop;
                if self.kimi_k3_wire.is_some() {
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
                if self.kimi_k3_wire.is_some() {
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

    fn chunk_json(
        &self,
        index: u64,
        delta: Value,
        logprobs: Option<Value>,
        usage: Option<Value>,
    ) -> Value {
        // The K3 wire's deltas leave out null fields (`omit_null_delta`).
        let delta = match (delta, &self.kimi_k3_wire) {
            (Value::Object(fields), Some(_)) => {
                Value::Object(fields.into_iter().filter(|(_, v)| !v.is_null()).collect())
            }
            (delta, _) => delta,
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

    /// Claude Code's deferred tools (`defer_loading: true`, on the tool as the
    /// Anthropic conversion puts it or on the function) lower with the rest,
    /// so a request that declares one still takes the token path; a flag
    /// pydantic refuses goes to the engine.
    #[test]
    fn deferred_tools_lower() {
        let with = |tool: Value| {
            let raw = json!({"tools": [
                {"type": "function", "function": {"name": "Read", "parameters": {"type": "object"}}},
                tool,
            ]});
            request_tools(raw.as_object().unwrap(), true)
        };
        let placeholder = |defer: Value| {
            json!({"type": "function", "defer_loading": defer, "function": {
                "name": "DeferredToolPlaceholder",
                "description": "Reserved placeholder that keeps deferred tool loading active; never call this tool.",
                "parameters": {"type": "object", "properties": {}}}})
        };
        let auto = Ok(Some(ToolChoice::Auto));
        for defer in [
            json!(true),
            json!(false),
            json!(null),
            json!(1),
            json!("no"),
        ] {
            assert_eq!(with(placeholder(defer.clone())), auto, "{defer}");
        }
        let on_function = json!({"type": "function", "function": {
            "name": "DeferredToolPlaceholder", "defer_loading": true, "parameters": {"type": "object"}}});
        assert_eq!(with(on_function), auto);
        for defer in [json!(2), json!("maybe"), json!([true]), json!({})] {
            assert_eq!(
                with(placeholder(defer.clone())),
                Err(Unsupported("tool_definition")),
                "{defer}"
            );
        }
    }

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
    /// calls are parsed as under `auto`. Another tool parser has no such tag.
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

            let qwen = OpenAiSettings {
                tool_call_parser: Some("qwen3_coder".into()),
                ..settings.clone()
            };
            assert_eq!(lower(&qwen).err(), Some(Unsupported("tool_choice")));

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
