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

use super::request::{
    OneOrList, ResponseFormat, StreamOptions, custom_labels, default_model, format_json_schema,
    lora_path, one, usage_flags, yes,
};
use super::tag::kimi_k3::auto_tool_call_tag;
use super::wire::{
    Reply, StreamState, abort_event, client_abort_reply, finish_fields, logprob_slice,
    logprobs_length, now, unary_reply,
};
use super::{OPENAI_MAX_N, OpenAiHeaders, OpenAiSettings, OpenAiTokenizer, Unsupported};
use crate::output::{
    OutputPipeline, OutputPipelineConfig, OutputStream, ToolCallItem, ToolChoiceMode,
    ToolConstraint, ToolSpec, tool_call_id,
};
use crate::py::python_json;
use crate::think::{
    ReasoningDefault, ReasoningOptions, openai_think_config, request_thinking_config,
};
use crate::tool_call::supports_openai_tool_parser;
mod tools;

use tools::{Parsers, RequestTools};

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
            ChatFormatter::KimiK3 | ChatFormatter::KimiK31 => (Some("kimi_k3"), None),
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
        let is_reasoning = |name: &str| name.eq_ignore_ascii_case(reasoning);
        if !reasoning_parser.is_some_and(is_reasoning) && tool_call_parser != Some(tool) {
            return Ok(false);
        }
        match reasoning_parser.is_none_or(is_reasoning)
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
        self.model_type.as_deref().is_some_and(|model_type| {
            ["gemma4", "gemma4_text", "gemma4_unified"]
                .iter()
                .any(|name| model_type.eq_ignore_ascii_case(name))
        }) || self.is_kimi_k3()
            || reasoning_parser.is_some_and(|name| {
                ["kimi_k3", "beam", "qwen4", "muse", "xing4_0", "inkling"]
                    .iter()
                    .any(|parser| name.eq_ignore_ascii_case(parser))
            })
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
        // `serving_chat.py::_get_reasoning_from_request`: `iquest_q1` runs
        // `IQuestQ1ReasoningDetector.thinking_enabled` before reading `reasoning_config`.
        if name.eq_ignore_ascii_case("iquest_q1") {
            let thinking = kwargs.get("thinking").filter(|v| !v.is_null());
            let enable_thinking = kwargs.get("enable_thinking").filter(|v| !v.is_null());
            return Some(match (thinking, enable_thinking) {
                (None, None) => true,
                _ => {
                    thinking.is_some_and(crate::py::py_truthy)
                        || enable_thinking.is_some_and(crate::py::py_truthy)
                }
            });
        }
        let default = match request_thinking_config(name) {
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
    ignore_stop_in_reasoning: bool,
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

/// Boolean flags whose default `false` needs no extra handling, but any other
/// value changes behavior this module does not reproduce yet.
const UNSUPPORTED_FIELDS: &[&str] = &[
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
    "use_audio_in_video",
];

/// Non-boolean fields whose presence (any non-null value, including `false`)
/// must decline to the full chat handler.
const UNSUPPORTED_NON_BOOL_FIELDS: &[&str] = &[
    "input_ids",
    "sampling_logprobs_mode",
    "video_config",
    "max_dynamic_patch",
    "min_dynamic_patch",
    "web_search_options",
];

const TASKS: &[&str] = &[
    "action",
    "query",
    "authority",
    "domain",
    "title",
    "read_url",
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
    lower_chat_value(&original, headers, settings, model, render, tokenizer)
}

/// Lower an already parsed request so a host can reuse it on decline.
pub fn lower_chat_value(
    original: &Value,
    headers: &OpenAiHeaders<'_>,
    settings: &OpenAiSettings,
    model: &ChatModel,
    render: impl FnOnce(&Value) -> Option<Vec<u32>>,
    tokenizer: Option<Arc<dyn OpenAiTokenizer>>,
) -> Result<(GenerateRequest, ChatResponder), Unsupported> {
    let Value::Object(raw) = original else {
        return Err(Unsupported("unparsed_request"));
    };
    if UNSUPPORTED_FIELDS
        .iter()
        .any(|field| raw.get(*field).is_some_and(|v| v != false))
        || UNSUPPORTED_NON_BOOL_FIELDS
            .iter()
            .any(|field| raw.get(*field).is_some_and(|v| !v.is_null()))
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
    let tools = RequestTools::parse(raw)?;
    let parsers = Parsers {
        tool_call: tool_call_parser,
        reasoning: reasoning_parser,
        chat_encoding_spec: model.chat_encoding_spec.as_deref(),
    };
    if let Some(tools) = &tools {
        tools.check_parsers(&parsers)?;
    }
    // recipe parses DeepSeek output from its token ids in place of both parsers.
    let deepseek = deepseek::parsing(model, settings, original, tools.is_some())?;
    let parser = match reasoning_parser {
        Some(name) if deepseek.is_none() => {
            Some(openai_think_config(name).ok_or(Unsupported("reasoning_parser"))?)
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
    let tool_definitions = raw.get("tools").and_then(Value::as_array);
    let parallel_tool_calls = raw.get("parallel_tool_calls") != Some(&Value::Bool(false));
    let tool_parsing = match (tool_call_parser, &tools, tool_definitions) {
        (Some(parser), Some(_), Some(definitions)) if deepseek.is_none() => {
            if !supports_openai_tool_parser(parser) {
                return Err(Unsupported("tool_parser"));
            }
            if !parallel_tool_calls && crate::tool_call::v2::supports_openai_tool_parser(parser) {
                return Err(Unsupported("parallel_tool_calls"));
            }
            Some((parser, definitions.as_slice()))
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
    let thinking_kwarg = normalize_reasoning_inputs(original)?;
    let mut request =
        ChatRequest::deserialize(original).map_err(|_| Unsupported("unparsed_request"))?;
    // `map_deepseek_prefix_completion`: a final assistant message carrying
    // `prefix: true` spells `continue_final_message`, which `render` and the
    // engine both read, so the typed flag must agree.
    if !request.continue_final_message
        && let Some(last) = request.messages.last()
    {
        request.continue_final_message = last["prefix"] == Value::Bool(true)
            && last["role"]
                .as_str()
                .is_some_and(|role| role.eq_ignore_ascii_case("assistant"));
    }
    validate(&request, settings, model)?;
    if request.logprobs && tokenizer.is_none() {
        return Err(Unsupported("no_tokenizer"));
    }
    // `serving_chat.py::_continued_tool_call`: Qwen prefill recovery injects
    // the continued `<tool_call>` opening before parsing.
    if request.continue_final_message
        && tools.as_ref().is_some_and(RequestTools::is_auto)
        && tool_call_parser == Some("qwen")
    {
        return Err(Unsupported("continue_final_message"));
    }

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
    if tools.is_some() {
        request.skip_special_tokens = false;
    }
    // K3 also stops on its tool parser's `eot_token`.
    let tool_call_stop = match tool_parsing {
        Some((parser, _)) if model.is_kimi_k3() => match parser {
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
            if last["content"].is_array() && parser.is_some() {
                return Err(Unsupported("continue_final_message"));
            }
            Some(last["content"].as_str().unwrap_or_default().to_owned())
        }
        _ => None,
    };

    let mut lowered = generate_body(&request, &kwargs, model, thinking, headers, settings)?;
    if request.ignore_stop_in_reasoning
        && let (Some(config), Some(prev)) = (parser, previous_content.as_deref())
    {
        lowered.initial_reasoning_state = Some(
            if config.continuation_in_reasoning(prev, thinking) {
                "open"
            } else {
                "closed"
            }
            .to_owned(),
        );
    }
    lowered.custom_labels = labels;
    let Some(sampling_params_or_list::Value::One(sampling)) = lowered
        .sampling_params
        .as_mut()
        .and_then(|p| p.value.as_mut())
    else {
        unreachable!("one sampling configuration")
    };
    if reasoning_parser.is_some_and(|name| name.eq_ignore_ascii_case("beam")) {
        if request.continue_final_message {
            return Err(Unsupported("continue_final_message"));
        }
        if sampling.structural_tag.is_none()
            && sampling
                .json_schema
                .as_deref()
                .is_some_and(|s| !s.is_empty())
        {
            return Err(Unsupported("response_format"));
        }
        sampling.spaces_between_special_tokens = Some(false);
    }
    // Python composes `OrFormat(json_schema, tool_calls)` for `tool_choice="auto"`
    // (and Kimi-K3's response-wrapped answer tag for `tool_choice="none"` with
    // tools) when a JSON `response_format` and tool-call parser are active. This
    // intentionally falls back conservatively for any parser/backend so the
    // processor never drops tools or diverges from Python's structural_tag path.
    let kimi_k3_none_tools = model.is_kimi_k3()
        && tool_call_parser == Some("kimi_k3")
        && reasoning_parser.is_some_and(|name| name.eq_ignore_ascii_case("kimi_k3"))
        && tools.is_none()
        && tool_definitions.as_ref().is_some_and(|t| !t.is_empty());
    if tool_call_parser.is_some()
        && (tools.as_ref().is_some_and(RequestTools::is_auto) || kimi_k3_none_tools)
        && sampling
            .json_schema
            .as_deref()
            .is_some_and(|s| !s.is_empty())
    {
        return Err(Unsupported("tools_with_json_schema"));
    }
    // `get_structure_constraint`: K3's tool parser constrains `auto` calls by
    // its structural tag, unless the request is already constrained; Python
    // tests the constraints by truthiness, so empty strings are unset.
    if let Some((tool_parser, definitions)) = tool_parsing
        && tool_parser == "kimi_k3"
        && [&sampling.regex, &sampling.ebnf, &sampling.json_schema]
            .iter()
            .all(|value| value.as_deref().is_none_or(str::is_empty))
    {
        // `strip_structural_tag_excludes`: the reasoning parser owns the think tokens.
        let strip = parser
            .map(|config| config.think_tokens())
            .unwrap_or_default();
        let strip: Vec<&str> = strip.into_iter().filter(|t| !t.is_empty()).collect();
        if let Some(tag) = auto_tool_call_tag(definitions, parallel_tool_calls, &strip)? {
            sampling.structural_tag = Some(python_json(&tag, true));
        }
    }
    if let Some(tools) = &tools {
        let constrained = [
            &sampling.regex,
            &sampling.ebnf,
            &sampling.structural_tag,
            &sampling.json_schema,
        ]
        .iter()
        .any(|value| value.as_deref().is_some_and(|value| !value.is_empty()));
        match tools.constraint(&parsers, parallel_tool_calls, constrained)? {
            Some(ToolConstraint::JsonSchema(schema)) => {
                sampling.json_schema = Some(schema);
            }
            Some(ToolConstraint::StructuralTag(tag)) => {
                sampling.structural_tag = Some(tag);
            }
            None => {}
        }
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
    // Finish fallible protocol checks before doing any prompt work.
    let ids = render(original).ok_or(Unsupported("render"))?;
    lowered.input_ids = Some(TokenIdsOrList {
        value: Some(token_ids_or_list::Value::One(TokenIds {
            ids: ids.into_iter().map(i64::from).collect(),
        })),
    });
    let (include_usage, continuous_usage_stats) =
        usage_flags(request.stream_options.as_ref(), settings);
    let parsing = match deepseek {
        Some(deepseek) => OutputParsing::DeepSeek(deepseek),
        None => {
            let active_reasoning = parser
                .filter(|_| request.separate_reasoning)
                .and_then(|_| reasoning_parser.map(str::to_owned));
            if active_reasoning.is_none() && tool_parsing.is_none() {
                OutputParsing::Plain
            } else {
                let is_kimi_k3_tools = tool_parsing.is_some_and(|(parser, _)| parser == "kimi_k3");
                let (tool_parser, tools) = match tool_parsing {
                    Some((parser, defs)) => (
                        Some(parser.to_owned()),
                        defs.iter()
                            .filter_map(ToolSpec::from_openai_value)
                            .collect(),
                    ),
                    None => (None, Vec::new()),
                };
                let pipeline = OutputPipeline::new(OutputPipelineConfig {
                    reasoning_parser: active_reasoning,
                    reasoning_options: ReasoningOptions {
                        force_reasoning: Some(thinking),
                        stream_reasoning: request.stream_reasoning,
                        previous_content,
                        force_nonempty_content: kwargs.get("force_nonempty_content")
                            == Some(&Value::Bool(true)),
                    },
                    tool_parser,
                    tools,
                    tool_choice: ToolChoiceMode::Auto,
                    uses_structural_tag: false,
                    // Python does not post-hoc truncate native parsers; V2 parsers
                    // with `parallel_tool_calls=false` already declined above.
                    parallel_tool_calls: true,
                })
                .expect("parsers validated when lowering");
                OutputParsing::Text {
                    pipeline: Box::new(pipeline),
                    is_kimi_k3_tools,
                }
            }
        }
    };
    let history_tool_calls = request
        .messages
        .iter()
        .filter(|m| {
            m["role"]
                .as_str()
                .is_some_and(|r| r.eq_ignore_ascii_case("assistant"))
        })
        .filter_map(|m| m["tool_calls"].as_array())
        .map(|calls| calls.len() as i64)
        .sum();
    let responder = ChatResponder {
        model: request.model,
        unreported_prompt_tokens: model.unreported_prompt_tokens(),
        history_tool_calls,
        n: request.n as usize,
        logprobs: request.logprobs,
        parsing,
        include_usage,
        continuous_usage_stats,
        kimi_messages_stream: false,
        settings: settings.clone(),
        tokenizer,
        created: now(),
        stream: StreamState::default(),
        roles_sent: HashSet::new(),
        output_streams: HashMap::new(),
        finish_reasons: Vec::new(),
        has_tool_calls: HashSet::new(),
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
        part["type"]
            .as_str()
            .is_some_and(|kind| kind != "file" && crate::chat_protocol::is_media_part_type(kind))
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

/// `ChatCompletionRequest.normalize_reasoning_inputs`: validates the request's
/// effort and derives the thinking toggle from `thinking`, effort, or the
/// untyped `reasoning` dict (`enabled`/`enable` truthiness).
fn normalize_reasoning_inputs(raw: &Value) -> Result<Option<Value>, Unsupported> {
    crate::reasoning::normalized_request_effort(raw).map_err(|_| Unsupported("invalid_request"))?;
    Ok(crate::reasoning::requested_thinking(raw).map(Value::Bool))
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
    if !request.messages.iter().all(|message| {
        crate::chat_protocol::valid_message(
            message,
            crate::chat_protocol::text_or_assistant_thinking_part,
        )
    }) {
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

fn generate_body(
    request: &ChatRequest,
    kwargs: &Map<String, Value>,
    model: &ChatModel,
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
        ignore_stop_in_reasoning: request.ignore_stop_in_reasoning.then_some(true),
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
        require_reasoning: Some(thinking),
        ..Default::default()
    })
}

/// How the responder parses the output.
enum OutputParsing {
    /// Pass-through text with neither reasoning nor tool-call parser active.
    Plain,
    /// Synchronous reasoning + tool-call pipeline over output text.
    Text {
        pipeline: Box<OutputPipeline>,
        is_kimi_k3_tools: bool,
    },
    /// recipe over the output token ids, in place of both parsers.
    DeepSeek(deepseek::DeepSeekParsing),
}

/// Builds the OpenAI chat response from the engine's `/generate` output.
pub struct ChatResponder {
    model: String,
    /// Prompt tokens `_reported_prompt_tokens` leaves out of usage.
    unreported_prompt_tokens: u64,
    /// `_get_history_tool_calls_cnt`, which numbers K3 tool-call ids.
    history_tool_calls: i64,
    n: usize,
    logprobs: bool,
    parsing: OutputParsing,
    include_usage: bool,
    continuous_usage_stats: bool,
    kimi_messages_stream: bool,
    settings: OpenAiSettings,
    tokenizer: Option<Arc<dyn OpenAiTokenizer>>,
    /// The stream's `created`, which every chunk repeats.
    created: u64,
    stream: StreamState,
    roles_sent: HashSet<u64>,
    output_streams: HashMap<u64, OutputStream>,
    has_tool_calls: HashSet<u64>,
    finish_reasons: Vec<(u64, String, Value)>,
}

impl ChatResponder {
    pub fn use_kimi_messages_stream(&mut self) {
        self.kimi_messages_stream = true;
        self.continuous_usage_stats = false;
        self.settings.enable_cache_report = true;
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
            choices.push(json!({
                "index": index,
                "message": message,
                "logprobs": logprobs,
                "finish_reason": finish_type,
                "matched_stop": matched_stop,
            }));
        }
        unary_reply(
            &ret,
            self.n,
            self.settings.enable_cache_report,
            "chat.completion",
            &self.model,
            choices,
        )
    }

    /// One choice's whole output as `(reasoning, content, tool calls)`; the
    /// text parsers' calls as `_process_tool_calls` parses them.
    fn parse_output(&self, item: &GenerateResponse) -> (String, String, Vec<ToolCallItem>) {
        match &self.parsing {
            OutputParsing::Plain => (String::new(), item.text.clone(), Vec::new()),
            OutputParsing::DeepSeek(deepseek) => deepseek.unary(item),
            OutputParsing::Text { pipeline, .. } => {
                let parsed = pipeline.parse_unary(&item.text);
                (parsed.reasoning, parsed.content, parsed.tool_calls)
            }
        }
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
        let mut events = match data {
            Ok(mut content) => {
                if self.kimi_messages_stream
                    && !self.stream.started
                    && let Some(reply) = client_abort_reply(
                        content
                            .meta_info
                            .as_ref()
                            .and_then(|m| m.finish_reason.as_ref()),
                    )
                {
                    return Err(reply);
                }
                self.stream.started = true;
                if let Some(meta) = &mut content.meta_info {
                    self.report_prompt_tokens(meta);
                }
                self.stream_frame(&content)
            }
            Err(error) => self.stream.error(error)?,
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

    fn stream_frame(&mut self, content: &GenerateResponse) -> Vec<String> {
        let index = u64::from(content.index.unwrap_or(0));
        let default_meta = GenerateMetaInfo::default();
        let meta = content.meta_info.as_ref().unwrap_or(&default_meta);
        self.stream.record(index, meta);
        let (finish_type, matched_stop) = finish_fields(meta.finish_reason.as_ref());

        let mut logprobs = None;
        if self.logprobs {
            let prev = self.stream.logprob_counts.get(&index).copied().unwrap_or(0);
            let total = logprobs_length(meta, prev, self.settings.incremental_streaming_output);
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
                self.delta_without_reasoning(json!({"role": "assistant", "content": ""})),
                None,
                self.kimi_messages_stream.then(|| {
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
                deepseek.stream(index, content, meta, finish_type.as_deref(), incremental);
            if called {
                self.has_tool_calls.insert(index);
            }
            events.extend(self.token_output_chunks(index, delta, logprobs));
            return events;
        }
        // `_generate_stream_content`.
        let text = content.text.as_str();
        let delta: &str = if self.settings.incremental_streaming_output {
            text
        } else {
            let offset = self
                .stream
                .text_offsets
                .insert(index, text.chars().count())
                .unwrap_or(0);
            text.char_indices()
                .nth(offset)
                .map_or("", |(byte_idx, _)| &text[byte_idx..])
        };
        let mut remaining_logprobs = logprobs;
        match &self.parsing {
            OutputParsing::Plain => {
                if !delta.is_empty() {
                    let usage = self.chunk_usage(index);
                    events.push(self.chunk(
                        index,
                        self.delta_without_reasoning(json!({"content": delta})),
                        remaining_logprobs.take(),
                        usage,
                    ));
                }
            }
            OutputParsing::Text { pipeline, .. } => {
                let flush = finish_type.as_deref().is_some_and(|t| t != "abort");
                let has_tool_parser = pipeline.has_tool_parser();
                let stream = self
                    .output_streams
                    .entry(index)
                    .or_insert_with(|| pipeline.stream());
                let output = if flush {
                    stream.push_final(delta)
                } else {
                    stream.push(delta)
                };
                if stream.has_tool_calls() {
                    self.has_tool_calls.insert(index);
                }
                if !output.reasoning.is_empty() {
                    let usage = self.chunk_usage(index);
                    events.push(self.chunk(
                        index,
                        json!({"reasoning_content": output.reasoning}),
                        remaining_logprobs.take(),
                        usage,
                    ));
                }
                if has_tool_parser {
                    // `_process_tool_call_stream`, whose chunks are Pydantic models.
                    let usage = self.chunk_usage(index).unwrap_or(Value::Null);
                    for segment in output.segments {
                        if !segment.content.is_empty() {
                            let mut chunk = self.chunk_json(
                                index,
                                self.tool_delta(segment.content.into(), None),
                                None,
                                None,
                            );
                            chunk["usage"] = usage.clone();
                            events.push(format!("data: {chunk}\n\n"));
                        }
                        for call in segment.tool_calls {
                            let mut tool_call = self.tool_call(call.tool_index, &call);
                            // Python streams an id and name only for a non-empty name.
                            if call.name.is_empty() {
                                tool_call["id"] = Value::Null;
                                tool_call["function"]["name"] = Value::Null;
                            }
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
                } else {
                    for segment in output.segments {
                        if !segment.content.is_empty() {
                            let usage = self.chunk_usage(index);
                            events.push(self.chunk(
                                index,
                                self.delta_without_reasoning(json!({"content": segment.content})),
                                remaining_logprobs.take(),
                                usage,
                            ));
                        }
                    }
                }
            }
            OutputParsing::DeepSeek(_) => unreachable!("DeepSeek handled above"),
        }
        let has_parser =
            self.settings.reasoning_parser.is_some() || self.settings.tool_call_parser.is_some();
        if remaining_logprobs.is_some() && has_parser {
            let usage = self.chunk_usage(index);
            events.push(self.chunk(
                index,
                self.delta_without_reasoning(json!({})),
                remaining_logprobs,
                usage,
            ));
        }
        events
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
            let delta = self.delta_without_reasoning(json!({"content": content}));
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
            events.push(self.chunk(
                index,
                self.delta_without_reasoning(json!({})),
                logprobs,
                usage,
            ));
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
            for (index, finish_type, matched_stop) in std::mem::take(&mut self.finish_reasons) {
                let mut chunk =
                    self.chunk_json(index, self.delta_without_reasoning(json!({})), None, None);
                let tool_calls = self.has_tool_calls.contains(&index);
                chunk["choices"][0]["finish_reason"] = if finish_type == "stop" && tool_calls {
                    "tool_calls".into()
                } else {
                    finish_type.into()
                };
                chunk["choices"][0]["matched_stop"] = matched_stop;
                events.push(format!("data: {chunk}\n\n"));
            }
            if self.include_usage {
                let chunk = json!({
                    "id": self.stream.last_id,
                    "object": "chat.completion.chunk",
                    "created": self.created,
                    "model": self.model,
                    "choices": [],
                    "usage": self.stream.total_usage(self.n, self.settings.enable_cache_report),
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

    /// A `ToolCall` as Pydantic dumps it, with `_process_tool_call_id`'s id.
    fn tool_call(&self, index: i64, call: &ToolCallItem) -> Value {
        let id = match &self.parsing {
            OutputParsing::Text {
                is_kimi_k3_tools: true,
                ..
            } => format!(
                "{}:{}",
                call.name,
                self.history_tool_calls + call.tool_index
            ),
            _ => call.id.clone().unwrap_or_else(tool_call_id),
        };
        json!({
            "id": id,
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

    fn tool_delta(&self, content: Value, calls: Option<Value>) -> Value {
        let mut delta = self.delta_without_reasoning(json!({"role": null, "content": content}));
        if let Some(calls) = calls {
            delta["tool_calls"] = calls;
        }
        delta
    }

    fn delta_without_reasoning(&self, mut delta: Value) -> Value {
        if !self.kimi_messages_stream {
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
        let mut chunk = json!({
            "id": self.stream.last_id,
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

    /// Kimi K3 starts in reasoning unless the merged kwargs turn `thinking` off;
    /// a parser the port does not cover keeps its own default.
    #[test]
    fn chat_model_decides_reasoning_as_python() {
        let k3 = ChatModel {
            chat_encoding_spec: Some("kimi_k3".into()),
            ..ChatModel::default()
        };
        assert_eq!(k3.thinking(Some("kimi_k3"), &Map::new()), Some(true));
        for excluded in [
            None,
            Some("gemma4"),
            Some("qwen4"),
            Some("minimax-m3"),
            Some("not-a-parser"),
        ] {
            assert_eq!(k3.thinking(excluded, &Map::new()), None, "{excluded:?}");
        }
        #[cfg(feature = "render")]
        {
            let body = json!({"messages": [], "reasoning_effort": "none"});
            assert_eq!(
                k3.request_thinking(Some("kimi_k3"), &body, &HashMap::new()),
                Some(false)
            );
        }

        // An undetected template falls back to the parser's `reasoning_default`;
        // `iquest_q1` runs `IQuestQ1ReasoningDetector.thinking_enabled` even over a template toggle.
        let custom = ChatModel::default();
        let off = Map::from_iter([("enable_thinking".into(), Value::Bool(false))]);
        let think_off = Map::from_iter([("thinking".into(), Value::Bool(false))]);
        let mixed = Map::from_iter([
            ("thinking".into(), Value::Bool(true)),
            ("enable_thinking".into(), Value::Bool(false)),
        ]);
        let nulls = Map::from_iter([
            ("thinking".into(), Value::Null),
            ("enable_thinking".into(), Value::Null),
        ]);
        let falsy = Map::from_iter([
            ("thinking".into(), json!(0)),
            ("enable_thinking".into(), json!("")),
        ]);
        let truthy_num = Map::from_iter([
            ("thinking".into(), json!(1)),
            ("enable_thinking".into(), Value::Bool(false)),
        ]);
        for (parser, kwargs, expected) in [
            ("qwen3", &Map::new(), Some(true)),
            ("kimi_k2", &Map::new(), Some(true)),
            ("nemotron_3", &Map::new(), Some(true)),
            ("deepseek-r1", &Map::new(), Some(true)),
            ("kimi", &Map::new(), Some(true)),
            ("deepseek-v3", &Map::new(), Some(false)),
            ("flint", &Map::new(), Some(false)),
            ("qwen3", &off, Some(false)),
            ("nemotron_3", &off, Some(false)),
            ("kimi_k2", &think_off, Some(false)),
            ("iquest_q1", &Map::new(), Some(true)),
            ("iquest_q1", &nulls, Some(true)),
            ("iquest_q1", &off, Some(false)),
            ("iquest_q1", &think_off, Some(false)),
            ("iquest_q1", &mixed, Some(true)),
            ("iquest_q1", &falsy, Some(false)),
            ("iquest_q1", &truthy_num, Some(true)),
        ] {
            assert_eq!(custom.thinking(Some(parser), kwargs), expected, "{parser}");
        }
        // `/generate` lowering remains gated on `openai_think_config`, declining other parsers.
        let body = json!({"model": "m", "messages": [{"role": "user", "content": "hi"}]});
        for parser in ["kimi_k2", "nemotron_3", "deepseek-r1", "iquest_q1"] {
            let settings = OpenAiSettings {
                reasoning_parser: Some(parser.into()),
                ..OpenAiSettings::default()
            };
            let err = lower_chat_value(
                &body,
                &OpenAiHeaders::default(),
                &settings,
                &custom,
                |_| Some(vec![1]),
                None,
            )
            .err()
            .map(|reason| reason.0);
            assert_eq!(err, Some("reasoning_parser"), "{parser}");
        }
        let off_toggle = ChatModel {
            reasoning_toggle: Some(ReasoningToggle {
                toggle_param: "enable_thinking".into(),
                default_enabled: false,
            }),
            ..ChatModel::default()
        };
        assert_eq!(
            off_toggle.thinking(Some("iquest_q1"), &Map::new()),
            Some(true)
        );
        assert_eq!(off_toggle.thinking(Some("iquest_q1"), &mixed), Some(true));
        assert_eq!(off_toggle.thinking(Some("iquest_q1"), &off), Some(false));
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
    fn assistant_thinking_parts_are_validated_by_role_and_payload() {
        assert_eq!(
            unsupported(json!([{"role": "assistant", "content": [
                {"type": "thinking", "thinking": "t"},
                {"type": "reasoning", "text": "r", "thinking": null},
                {"type": "text", "text": "a"},
            ]}])),
            None
        );
        for messages in [
            json!([{"role": "user", "content": [{"type": "thinking", "thinking": "t"}]}]),
            json!([{"role": "assistant", "content": [{"type": "thinking", "thinking": "t", "text": "both"}]}]),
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

    /// The DeepSeek `prefix: true` spelling reaches the typed
    /// `continue_final_message`, so beam's continuation refusal catches both
    /// spellings and the reasoning parser sees the continued content.
    #[test]
    fn prefix_spells_continue_final_message() {
        let messages = |prefix: bool| {
            let mut last = json!({"role": "assistant", "content": "Hel"});
            if prefix {
                last["prefix"] = json!(true);
            }
            json!([{"role": "user", "content": "hi"}, last])
        };
        for parser in ["beam", "BEAM"] {
            let settings = OpenAiSettings {
                reasoning_parser: Some(parser.into()),
                ..OpenAiSettings::default()
            };
            for body in [
                json!({"messages": messages(true)}),
                json!({"messages": messages(false), "continue_final_message": true}),
            ] {
                assert_eq!(
                    lower(body.clone(), &settings).err(),
                    Some("continue_final_message"),
                    "{parser}: {body}"
                );
            }
            assert_eq!(
                lower(
                    json!({"response_format": {"type": "json_schema", "json_schema": {"name": "r", "schema": {"type": "object"}}}}),
                    &settings
                )
                .err(),
                Some("response_format"),
                "{parser}"
            );
            assert_eq!(
                lower(json!({"messages": messages(false)}), &settings)
                    .unwrap()
                    .require_reasoning,
                Some(true),
                "{parser}"
            );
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

    #[test]
    fn auto_tools_with_json_response_format_falls_back_to_python() {
        let body = json!({
            "model": "m",
            "messages": [{"role": "user", "content": "list /tmp"}],
            "tools": [{
                "type": "function",
                "function": {
                    "name": "list_files",
                    "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}
                }
            }],
            "tool_choice": "auto",
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "files",
                    "schema": {"type": "object", "properties": {"count": {"type": "integer"}}}
                }
            }
        });
        let settings = OpenAiSettings {
            tool_call_parser: Some("kimi_k3".into()),
            ..OpenAiSettings::default()
        };
        let model = ChatModel {
            chat_encoding_spec: Some("kimi_k3".into()),
            ..ChatModel::default()
        };
        let err = lower_chat(
            &serde_json::to_vec(&body).unwrap(),
            &OpenAiHeaders::default(),
            &settings,
            &model,
            |_: &Value| Some(vec![1]),
            None,
        )
        .err()
        .expect("expected fallback to Python for auto tools + json_schema");
        assert_eq!(err.0, "tools_with_json_schema");
    }

    #[test]
    fn kimi_k3_none_tools_with_json_response_format_falls_back_to_python() {
        let body = json!({
            "model": "m",
            "messages": [{"role": "user", "content": "list /tmp"}],
            "tools": [{
                "type": "function",
                "function": {
                    "name": "list_files",
                    "parameters": {"type": "object", "properties": {"path": {"type": "string"}}}
                }
            }],
            "tool_choice": "none",
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "files",
                    "schema": {"type": "object", "properties": {"count": {"type": "integer"}}}
                }
            }
        });
        let model = ChatModel {
            chat_encoding_spec: Some("kimi_k3".into()),
            ..ChatModel::default()
        };
        for parser in ["kimi_k3", "KIMI_K3"] {
            let settings = OpenAiSettings {
                tool_call_parser: Some("kimi_k3".into()),
                reasoning_parser: Some(parser.into()),
                ..OpenAiSettings::default()
            };
            let err = lower_chat(
                &serde_json::to_vec(&body).unwrap(),
                &OpenAiHeaders::default(),
                &settings,
                &model,
                |_: &Value| Some(vec![1]),
                None,
            )
            .err()
            .expect("expected fallback to Python for kimi_k3 none tools + json_schema");
            assert_eq!(err.0, "tools_with_json_schema", "{parser}");
        }
        // Without --reasoning-parser kimi_k3, Python keeps bare json_schema too.
        let no_rp = OpenAiSettings {
            tool_call_parser: Some("kimi_k3".into()),
            ..OpenAiSettings::default()
        };
        assert!(
            lower_chat(
                &serde_json::to_vec(&body).unwrap(),
                &OpenAiHeaders::default(),
                &no_rp,
                &model,
                |_: &Value| Some(vec![1]),
                None,
            )
            .is_ok()
        );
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

    /// The usage of a one-frame chat reply with cache reporting on: unary
    /// without `stream_options`, streamed with them.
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
            .find_map(|chunk| chunk.get("usage").filter(|u| !u.is_null()).cloned())
            .expect("usage chunk")
    }

    #[test]
    fn continuation_keeps_grammar_gate_separate_from_initial_reasoning_state() {
        let settings = OpenAiSettings {
            reasoning_parser: Some("qwen3".into()),
            ..Default::default()
        };
        let model = ChatModel::default();
        // enable_thinking=false + literal <think> in continued prefix must NOT flip
        // require_reasoning (grammar gate) to true, whether or not ignore_stop_in_reasoning is set.
        for ignore_stop in [false, true] {
            let body = json!({
                "model": "m",
                "messages": [
                    {"role": "user", "content": "hi"},
                    {"role": "assistant", "content": "literal <think>"}
                ],
                "continue_final_message": true,
                "chat_template_kwargs": {"enable_thinking": false},
                "regex": "[0-9]+",
                "ignore_stop_in_reasoning": ignore_stop,
            });
            let (lowered, _) = lower_chat(
                &serde_json::to_vec(&body).unwrap(),
                &OpenAiHeaders::default(),
                &settings,
                &model,
                |_: &Value| Some(vec![1]),
                None,
            )
            .unwrap();
            assert_eq!(lowered.require_reasoning, Some(false));
            assert_eq!(
                lowered.initial_reasoning_state.as_deref(),
                ignore_stop.then_some("open")
            );
        }
        // enable_thinking=true + closed continuation keeps require_reasoning=true (grammar gate)
        // and sets initial_reasoning_state="closed" when ignore_stop_in_reasoning=true.
        let closed_body = json!({
            "model": "m",
            "messages": [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "<think>done</think>Answer:"}
            ],
            "continue_final_message": true,
            "chat_template_kwargs": {"enable_thinking": true},
            "ignore_stop_in_reasoning": true,
        });
        let (lowered, _) = lower_chat(
            &serde_json::to_vec(&closed_body).unwrap(),
            &OpenAiHeaders::default(),
            &settings,
            &model,
            |_: &Value| Some(vec![1]),
            None,
        )
        .unwrap();
        assert_eq!(lowered.require_reasoning, Some(true));
        assert_eq!(lowered.initial_reasoning_state.as_deref(), Some("closed"));
    }

    #[test]
    fn lower_chat_value_defers_render_until_protocol_checks_pass() {
        let beam_settings = OpenAiSettings {
            reasoning_parser: Some("beam".into()),
            ..Default::default()
        };
        let beam_cont = json!({
            "model": "m",
            "messages": [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "Hel"},
            ],
            "continue_final_message": true,
        });
        assert_eq!(
            lower_chat_value(
                &beam_cont,
                &OpenAiHeaders::default(),
                &beam_settings,
                &ChatModel::default(),
                |_: &Value| panic!("render must not run when lowering declines early"),
                None,
            )
            .err(),
            Some(Unsupported("continue_final_message"))
        );
    }

    #[test]
    fn lower_chat_v2_tool_parsers_handle_qwen_and_hermes() {
        let tools = json!([{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object", "properties": {"city": {"type": "string"}}}}}]);
        let body =
            json!({"model": "m", "messages": [{"role": "user", "content": "hi"}], "tools": tools});
        let frame = |text: &str, finish: Option<&str>| -> GenerateResponse {
            serde_json::from_value(json!({
                "text": text, "output_ids": [2],
                "meta_info": {"id": "r", "finish_reason": finish.map(|t| json!({"type": t})), "prompt_tokens": 5, "completion_tokens": 3},
            }))
            .unwrap()
        };
        let lower = |req: &Value, parser: &str| {
            let settings = OpenAiSettings {
                tool_call_parser: Some(parser.into()),
                incremental_streaming_output: true,
                ..Default::default()
            };
            lower_chat(
                &serde_json::to_vec(req).unwrap(),
                &OpenAiHeaders::default(),
                &settings,
                &ChatModel::default(),
                |_: &Value| Some(vec![1]),
                None,
            )
        };

        // Single multi-segment frame exercises pre-call prose, tool call, and post-call prose in order.
        let mut sbody = body.clone();
        sbody["stream"] = json!(true);
        let (_, mut resp) = lower(&sbody, "qwen").unwrap();
        let mut events = resp
            .stream_data(Ok(frame(
                "before <tool_call>\n{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Paris\"}} after",
                Some("stop"),
            )))
            .unwrap();
        events.extend(resp.stream_end());
        let parsed: Vec<Value> = events
            .iter()
            .filter_map(|e| {
                e.strip_prefix("data: ")
                    .and_then(|s| s.strip_suffix("\n\n"))
            })
            .filter(|s| *s != "[DONE]")
            .map(|s| serde_json::from_str(s).unwrap())
            .collect();
        let mut seq = Vec::new();
        for chunk in &parsed {
            let delta = &chunk["choices"][0]["delta"];
            let content = delta
                .get("content")
                .and_then(Value::as_str)
                .filter(|s| !s.is_empty());
            let calls = delta.get("tool_calls").and_then(Value::as_array);
            assert!(
                !(content.is_some() && calls.is_some()),
                "mixed delta: {delta}"
            );
            if let Some(c) = content {
                seq.push(("content", json!(c)));
            }
            if let Some(tc) = calls {
                assert!(
                    delta["content"].is_null(),
                    "call chunk must have null content: {delta}"
                );
                seq.push((
                    "call",
                    json!([
                        tc[0]["index"],
                        tc[0]["function"]["name"],
                        tc[0]["function"]["arguments"]
                    ]),
                ));
            }
        }
        assert_eq!(
            seq,
            vec![
                ("content", json!("before ")),
                ("call", json!([0, "get_weather", r#"{"city":"Paris"}"#])),
                ("content", json!(" after")),
            ]
        );
        assert_eq!(
            parsed
                .iter()
                .rev()
                .find_map(|c| c["choices"][0]["finish_reason"].as_str()),
            Some("tool_calls")
        );

        // Unary Hermes parses calls and strips orphan closing tags via the same V2 path as streaming.
        let (_, hermes_resp) = lower(&body, "hermes").unwrap();
        let out = hermes_resp.unary(vec![frame("<tool_call>{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Paris\"}}</tool_call>", Some("stop"))]).unwrap();
        let json: Value = serde_json::from_str(&out.body).unwrap();
        assert_eq!(json["choices"][0]["finish_reason"], "tool_calls");
        assert_eq!(json["choices"][0]["message"]["content"], "");
        assert_eq!(
            json["choices"][0]["message"]["tool_calls"][0]["function"]["name"],
            "get_weather"
        );
        assert_eq!(
            json["choices"][0]["message"]["tool_calls"][0]["function"]["arguments"],
            r#"{"city":"Paris"}"#
        );
        let (_, orphan_resp) = lower(&body, "hermes").unwrap();
        let orphan_out = orphan_resp
            .unary(vec![frame("before</tool_call>after", Some("stop"))])
            .unwrap();
        let orphan_json: Value = serde_json::from_str(&orphan_out.body).unwrap();
        assert_eq!(orphan_json["choices"][0]["finish_reason"], "stop");
        assert_eq!(
            orphan_json["choices"][0]["message"]["content"],
            "beforeafter"
        );
        assert!(
            orphan_json["choices"][0]["message"]
                .get("tool_calls")
                .is_none()
        );

        // `parallel_tool_calls: false` declines V2 auto parsing so the host enforces its cap.
        let mut non_parallel = body.clone();
        non_parallel["parallel_tool_calls"] = json!(false);
        for parser in ["qwen", "hermes"] {
            assert_eq!(
                lower(&non_parallel, parser).err(),
                Some(Unsupported("parallel_tool_calls")),
                "{parser}"
            );
            let mut none_choice = non_parallel.clone();
            none_choice["tool_choice"] = json!("none");
            assert!(
                lower(&none_choice, parser).is_ok(),
                "{parser} tool_choice=none"
            );
        }

        for cont in [
            json!({"model": "m", "messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "<tool_call>\n"}], "tools": tools, "continue_final_message": true}),
            json!({"model": "m", "messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "<tool_call>\n", "prefix": true}], "tools": tools}),
        ] {
            assert_eq!(
                lower(&cont, "qwen").err(),
                Some(Unsupported("continue_final_message"))
            );
            assert!(lower(&cont, "hermes").is_ok());
            let mut none_choice = cont.clone();
            none_choice["tool_choice"] = json!("none");
            assert!(lower(&none_choice, "qwen").is_ok());
        }
        assert_eq!(
            lower(&body, "gemma4").err(),
            Some(Unsupported("tool_parser"))
        );
    }
}
