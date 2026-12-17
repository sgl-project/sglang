//! DeepSeek-V4 and V4.1 prompts through deepseek-recipe, as SGLang's
//! `serving_deepseek_recipe.py` and `parser/deepseek_recipe_renderer.py` build them.

use std::collections::HashMap;
use std::ops::Range;
use std::sync::Arc;

use deepseek_recipe::openai::ChatCompletionRequest;
use deepseek_recipe::request::{ConversationRequest, ConversionOptions, ProtocolRequest};
use deepseek_recipe_core::multimodal::ImageSource;
use deepseek_recipe_core::special_tokens::SpecialTokensMap;
use deepseek_recipe_encoding::PromptEncoding;
use deepseek_recipe_encoding::v4::dsv4::DeepseekV4Encoding;
use deepseek_recipe_encoding::v4::dsv41::DeepseekV41Encoding;
use dynamo_renderer::{RenderedPrompt, RenderedSegment};
use serde_json::{Map, Value, json};
use tokenizers::{AddedVocabulary, Tokenizer};

use super::pydantic_dump::{
    continues_final_message, validate_tool_declaration, validated_tool_dump_compact,
};
use crate::py::python_json_compact;
use crate::reasoning::{normalized_request_effort, requested_thinking};
use crate::render::template::ChatInput;

/// The checkpoint tokenizer's image token; recipe's bundled tokenizer spells it `<｜image｜>`.
const IMAGE_TOKEN: &str = "<｜deepseek_image｜>";
const ASSISTANT_TOKEN: &str = "<｜Assistant｜>";
const THINK_START_TOKEN: &str = "<think>";
const THINK_END_TOKEN: &str = "</think>";
/// `deepseek_recipe_renderer.TASK_TOKENS`.
const TASK_TOKENS: [(&str, &str); 6] = [
    ("action", "<｜action｜>"),
    ("query", "<｜query｜>"),
    ("authority", "<｜authority｜>"),
    ("domain", "<｜domain｜>"),
    ("title", "<｜title｜>"),
    ("read_url", "<｜read_url｜>"),
];
/// `action` follows the generation header; the other tasks replace it.
const TASKS_AFTER_HEADER: [&str; 1] = ["action"];
/// V4.1 renders an integer budget as this line; recipe's "high" tier is budget 75.
const BUDGET_TIER: &str = "high";
const BUDGET_TIER_LINE: &str = "Reasoning Effort: 75";

/// The checkpoint tokenizer, encoding a rendered prompt as SGLang does: special
/// segments with the added vocabulary, plain text without it (recipe's
/// `PromptTokenizer`), and a task's continuation prefix with it (`encode_text`).
pub struct DeepSeekTokenizer {
    full: Arc<Tokenizer>,
    plain: Tokenizer,
}

impl DeepSeekTokenizer {
    /// From the checkpoint's `tokenizer.json` text.
    pub fn from_json(tokenizer_json: &str) -> Result<Self, String> {
        let full = Tokenizer::from_bytes(tokenizer_json.as_bytes())
            .map_err(|error| format!("invalid tokenizer.json: {error}"))?;
        let mut plain = full.clone();
        plain.with_added_vocabulary(AddedVocabulary::new());
        Ok(Self {
            full: Arc::new(full),
            plain,
        })
    }

    /// Match Python `DeepSeekRecipe.from_hf_tokenizer`: verify the checkpoint
    /// tokenizer defines DeepSeek-V4's required special tokens in its added
    /// vocabulary so incompatible overrides do not silently encode them as UNK.
    pub(crate) fn validate_recipe_tokens(&self) -> Result<(), String> {
        let added = self.full.get_added_vocabulary().get_vocab();
        for token in [
            "<｜begin▁of▁sentence｜>",
            "<｜User｜>",
            ASSISTANT_TOKEN,
            THINK_START_TOKEN,
            THINK_END_TOKEN,
        ] {
            if !added.contains_key(token) {
                return Err(format!(
                    "special token \"{token}\" is not in the added vocabulary"
                ));
            }
        }
        Ok(())
    }

    /// The tokenizer with its added vocabulary, which output parsing decodes with.
    #[cfg(feature = "openai")]
    pub(crate) fn full(&self) -> &Arc<Tokenizer> {
        &self.full
    }

    pub(crate) fn encode(&self, prompt: &RenderedPrompt) -> Result<Vec<u32>, String> {
        let segments = prompt
            .encode_segments()
            .ok_or("a DeepSeek prompt is segmented")?;
        let mut ids = Vec::new();
        for segment in segments {
            let tokenizer = if segment.allow_special {
                &*self.full
            } else {
                &self.plain
            };
            let encoding = tokenizer
                .encode_fast(segment.text, false)
                .map_err(|error| error.to_string())?;
            ids.extend_from_slice(encoding.get_ids());
        }
        Ok(ids)
    }
}

impl std::fmt::Debug for DeepSeekTokenizer {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("DeepSeekTokenizer")
    }
}

/// Render an SGLang chat request body for DeepSeek-V4 (`v41` false) or V4.1,
/// with its image sources in placeholder order.
pub(crate) fn render(
    v41: bool,
    input: ChatInput,
    request: &Value,
    defaults: &HashMap<String, Value>,
) -> Result<(RenderedPrompt, Vec<String>), String> {
    if let Some(message) =
        super::template_context::request_chat_template_error(request, Some(defaults))
    {
        return Err(message.into());
    }
    let thinking = thinking(request, defaults);
    let (effort, budget) = effort(v41, request, defaults)?;
    let task = task(request)?;
    let mut continue_final = continues_final_message(request)?;

    let mut messages = match &request["messages"] {
        Value::Array(messages) => messages.clone(),
        _ => return Err("messages must be an array".into()),
    };
    messages.iter_mut().for_each(normalize_message);
    // SGLang's trailing-assistant rule, as `_handle_last_assistant_message`; the
    // turn's tool calls are discarded.
    let mut task_prefix = None;
    if let Some(last) = messages.last().filter(|last| last["role"] == "assistant")
        && let Some(content) = last["content"].as_str().map(str::to_owned)
    {
        if !continue_final {
            validate_message_tools(last, input)?;
            *messages.last_mut().unwrap() = json!({"role": "user", "content": content});
        } else if task.is_some() {
            validate_message_tools(last, input)?;
            // A task renders its own tail, so the prefix follows it.
            messages.pop();
            task_prefix = Some(content);
            continue_final = false;
        } else if let Some(last) = messages.last_mut().and_then(Value::as_object_mut) {
            last.remove("tool_calls");
        }
    }

    let has_message_tools = messages.iter().any(|m| {
        matches!(m["role"].as_str(), Some("system" | "developer"))
            && m["tools"].as_array().is_some_and(|tools| !tools.is_empty())
    });
    let mut body = Map::new();
    body.insert("messages".into(), messages.into());
    if let Some(response_format) = request.get("response_format").filter(|f| !f.is_null()) {
        body.insert("response_format".into(), response_format.clone());
    }
    if let Some(tools) = handler_tools(request, input)? {
        body.insert("tools".into(), tools.into());
    }
    if (body.contains_key("tools") || has_message_tools)
        && let Some(choice) = request.get("tool_choice").filter(|c| !c.is_null())
    {
        body.insert("tool_choice".into(), choice.clone());
    }
    pre_normalize(&mut body, thinking, continue_final, input)?;
    body.insert("model".into(), model_name(v41).into());
    if budget.is_some() {
        body.insert("reasoning_effort".into(), BUDGET_TIER.into());
    } else if let Some(effort) = effort {
        body.insert("reasoning_effort".into(), effort.into());
    }

    let converted = convert(body)?;
    let rendered = if v41 {
        DeepseekV41Encoding::new()
            .with_special_tokens(special_tokens())
            .render_conversation(&converted.conversation)
    } else {
        DeepseekV4Encoding::new()
            .with_special_tokens(special_tokens())
            .render_conversation(&converted.conversation)
    };
    // `deepseek_recipe_renderer.py`: `source.url or source.data_url`.
    let images = (rendered.image_sources.into_iter())
        .map(|source| match source {
            ImageSource::Url { url, .. } => Ok(url),
            ImageSource::DataUrl { data_url, .. } => Ok(data_url),
            ImageSource::Bytes { .. } => Err("image bytes are not a chat image source"),
        })
        .collect::<Result<_, _>>()?;
    let mut segments = segments(&rendered.prompt, &rendered.special_ranges);
    if let Some(budget) = budget.filter(|_| thinking) {
        replace_effort_budget(&mut segments, budget)?;
    }
    if let Some(task) = task {
        attach_task(&mut segments, task, thinking)?;
    }
    if let Some(prefix) = task_prefix.filter(|prefix| !prefix.is_empty()) {
        // `encode_text`: the checkpoint tokenizer with its special tokens.
        segments.push(RenderedSegment::new(prefix, true));
    }
    Ok((RenderedPrompt::segmented(segments), images))
}

/// `DeepSeekRecipe.parse_start`: where output parsing begins after the prompt
/// `render` builds for these settings, `None` when the output is answer only.
/// `continued` is the final assistant message the prompt continues.
#[cfg(feature = "openai")]
pub(crate) fn parse_start(
    v41: bool,
    thinking: bool,
    task: Option<&str>,
    continued: Option<&Value>,
) -> Result<Option<deepseek_recipe::stream::ThinkingInitialStage>, String> {
    use deepseek_recipe::stream::ThinkingInitialStage;

    if !thinking || task.is_some_and(|task| !TASKS_AFTER_HEADER.contains(&task)) {
        return Ok(None);
    }
    let Some(continued) = continued else {
        return Ok(Some(ThinkingInitialStage::ReasoningStart));
    };
    if task.is_some() {
        // The continued prefix follows the task token.
        return Ok(Some(ThinkingInitialStage::ContentContinuation));
    }
    let mut body = Map::new();
    body.insert(
        "messages".into(),
        json!([{"role": "user", "content": ""}, continued]),
    );
    pre_normalize(&mut body, true, true, ChatInput::Chat)?;
    body.insert("model".into(), model_name(v41).into());
    Ok(convert(body)?.parsing_options.thinking_initial_stage)
}

/// `_trailing_assistant_turn` under `continue_final_message`: the final
/// assistant message with text content that the prompt continues, without its
/// tool calls.
#[cfg(feature = "openai")]
pub(crate) fn continued_message(request: &Value) -> Result<Option<Value>, String> {
    if !continues_final_message(request)? {
        return Ok(None);
    }
    let Some(mut last) = request["messages"]
        .as_array()
        .and_then(|messages| messages.last())
        .filter(|last| last.is_object())
        .cloned()
    else {
        return Ok(None);
    };
    normalize_message(&mut last);
    if last["role"] != "assistant" || !last["content"].is_string() {
        return Ok(None);
    }
    if let Some(last) = last.as_object_mut() {
        last.remove("tool_calls");
    }
    Ok(Some(last))
}

/// A message as `_process_messages` renders it: Pydantic lowercases the role,
/// and a null content is "".
fn normalize_message(message: &mut Value) {
    if let Some(role) = message["role"].as_str() {
        message["role"] = role.to_lowercase().into();
    }
    if message.get("content").is_none_or(Value::is_null) {
        message["content"] = "".into();
    }
}

/// The request's `task`, when it names one.
pub(crate) fn task(request: &Value) -> Result<Option<&str>, String> {
    match request.get("task") {
        None | Some(Value::Null) => Ok(None),
        Some(task) => task
            .as_str()
            .map(Some)
            .ok_or("task must be a string".into()),
    }
}

fn model_name(v41: bool) -> &'static str {
    if v41 {
        "DeepSeek-V4.1-Flash"
    } else {
        "DeepSeek-V4-Pro"
    }
}

pub(crate) fn special_tokens() -> SpecialTokensMap {
    SpecialTokensMap {
        image: IMAGE_TOKEN.into(),
        ..SpecialTokensMap::default()
    }
}

/// recipe's conversion of a pre-normalized Chat Completions body.
fn convert(body: Map<String, Value>) -> Result<ConversationRequest, String> {
    let request: ChatCompletionRequest = serde_json::from_value(Value::Object(body))
        .map_err(|error| format!("invalid request body: {error}"))?;
    request
        .convert(ConversionOptions::default().with_special_tokens(special_tokens()))
        .map_err(|error| error.to_string())
}

/// `serving_chat.py`: kwargs `thinking` wins, then what `reasoning` and the
/// effort imply, then the server's default kwargs and `SGLANG_DEFAULT_THINKING`.
pub(crate) fn thinking(request: &Value, defaults: &HashMap<String, Value>) -> bool {
    if let Some(thinking) = request["chat_template_kwargs"].get("thinking") {
        return minijinja::Value::from_serialize(thinking).is_true();
    }
    if let Some(thinking) = requested_thinking(request) {
        return thinking;
    }
    if let Some(thinking) = defaults.get("thinking") {
        return minijinja::Value::from_serialize(thinking).is_true();
    }
    std::env::var("SGLANG_DEFAULT_THINKING")
        .is_ok_and(|v| ["true", "1", "yes", "y"].contains(&v.to_lowercase().as_str()))
}

/// The named effort recipe renders, or V4.1's integer budget. Kwargs effort
/// replaces the request effort and the server's default kwargs fill in
/// (`serving_chat.py`); unset or `"none"` falls back to the env default
/// (`serving_deepseek_recipe._encode`).
fn effort(
    v41: bool,
    request: &Value,
    defaults: &HashMap<String, Value>,
) -> Result<(Option<String>, Option<u32>), String> {
    let kwargs_effort = Some(&request["chat_template_kwargs"]["reasoning_effort"])
        .filter(|effort| !effort.is_null())
        .map(numeric_effort);
    let request_effort = normalized_request_effort(request)?;
    let requested = kwargs_effort
        .or(request_effort)
        .or_else(|| {
            defaults
                .get("reasoning_effort")
                .filter(|effort| !effort.is_null())
                .map(numeric_effort)
        })
        .filter(|effort| effort != "none")
        .or_else(|| env_effort(v41));
    match requested {
        None => Ok((None, None)),
        Some(Value::String(effort)) => Ok((Some(effort), None)),
        Some(effort) if !v41 => Err(format!(
            "DeepSeek-V4 reasoning_effort must be a named tier, got {effort}"
        )),
        Some(effort) => parse_effort_budget(&effort).map(|budget| (None, Some(budget))),
    }
}

/// `SGLANG_DSV4_REASONING_EFFORT` / `SGLANG_DSV41_REASONING_EFFORT`.
fn env_effort(v41: bool) -> Option<Value> {
    let name = if v41 {
        "SGLANG_DSV41_REASONING_EFFORT"
    } else {
        "SGLANG_DSV4_REASONING_EFFORT"
    };
    let raw = std::env::var(name).ok()?;
    let raw = raw.trim();
    (!raw.is_empty()).then(|| numeric_effort(&raw.into()))
}

/// `serving_deepseek_recipe._numeric_effort`: a numeric string effort ("30",
/// "0.3") as the number it spells.
fn numeric_effort(effort: &Value) -> Value {
    let Some(text) = effort.as_str().map(str::trim) else {
        return effort.clone();
    };
    let digits = |part: &str| !part.is_empty() && part.bytes().all(|b| b.is_ascii_digit());
    match text.split_once('.') {
        None if digits(text) => text
            .parse::<u64>()
            .map_or_else(|_| effort.clone(), |n| json!(n)),
        Some((whole, fraction)) if digits(whole) && digits(fraction) => text
            .parse::<f64>()
            .map_or_else(|_| effort.clone(), |n| json!(n)),
        _ => effort.clone(),
    }
}

/// `deepseek_recipe_renderer.parse_effort_budget`.
fn parse_effort_budget(effort: &Value) -> Result<u32, String> {
    if let Value::Number(number) = effort {
        if let Some(value) = number.as_u64().filter(|_| !number.is_f64())
            && (1..=100).contains(&value)
        {
            return Ok(value as u32);
        }
        if let Some(value) = number.as_f64().filter(|_| number.is_f64())
            && (0.0..=0.99).contains(&value)
        {
            // Python's `round` breaks ties to even.
            return Ok(((value * 100.0).round_ties_even() as u32).max(1));
        }
    }
    Err(format!(
        "reasoning_effort={effort} is outside the integer budget [1, 100] and the float range [0, 0.99]"
    ))
}

/// Validate and filter top-level tools (`protocol.py::Tool` and `serving_chat.py`).
fn handler_tools(request: &Value, input: ChatInput) -> Result<Option<Vec<Value>>, String> {
    let tools = match &request["tools"] {
        Value::Null => return Ok(None),
        Value::Array(tools) if tools.is_empty() => return Ok(None),
        Value::Array(tools) => tools,
        other => return Err(format!("tools must be an array, got {other}")),
    };
    let filtered = dump_and_filter_tools(tools, request.get("tool_choice"), true, input)?;
    Ok((!filtered.is_empty()).then_some(filtered))
}

fn validate_message_tools(message: &Value, input: ChatInput) -> Result<(), String> {
    match message.get("tools") {
        Some(Value::Array(tools)) => {
            dump_and_filter_tools(tools, None, false, input)?;
            Ok(())
        }
        Some(Value::Null) | None => Ok(()),
        Some(other) => Err(format!("message tools must be an array, got {other}")),
    }
}

fn dump_and_filter_tools(
    tools: &[Value],
    choice: Option<&Value>,
    keep: bool,
    input: ChatInput,
) -> Result<Vec<Value>, String> {
    let disable_tools = choice.and_then(Value::as_str) == Some("none");
    let named_choice = choice
        .filter(|c| c.is_object())
        .map(|c| &c["function"]["name"]);
    let retain = keep && !disable_tools;
    let mut kept = if retain {
        Vec::with_capacity(tools.len())
    } else {
        Vec::new()
    };
    for tool in tools {
        // Validate every declared tool as `protocol.py::Tool` does before filtering.
        if !retain || named_choice.is_some_and(|name| tool["function"]["name"] != *name) {
            validate_tool_declaration(tool)?;
        } else {
            kept.push(validated_tool_dump_compact(tool, input)?);
        }
    }
    Ok(kept)
}

/// `deepseek_recipe_renderer.pre_normalize`: translate SGLang's request for
/// recipe's Chat Completions adapter.
fn pre_normalize(
    body: &mut Map<String, Value>,
    thinking: bool,
    continue_final: bool,
    input: ChatInput,
) -> Result<(), String> {
    body.insert(
        "thinking".into(),
        json!({"type": if thinking { "enabled" } else { "disabled" }}),
    );
    // The host enforces structural_tag with its grammar.
    if body
        .get("response_format")
        .is_some_and(|format| format["type"] == "structural_tag")
    {
        body.remove("response_format");
    }
    let choice = body.get("tool_choice").cloned();
    let disable_tools = choice.as_ref().and_then(Value::as_str) == Some("none");
    if !body.contains_key("tools") || disable_tools {
        body.remove("tools");
        body.remove("tool_choice");
    } else {
        match choice.as_ref() {
            Some(Value::String(choice)) if choice == "required" => {
                // SGLang enforces the choice with its grammar, which expects the
                // model to open the calls block itself.
                body.insert("tool_choice".into(), "auto".into());
            }
            Some(Value::Object(_)) => _ = body.insert("tool_choice".into(), "auto".into()),
            _ => {}
        }
    }
    let Some(Value::Array(messages)) = body.get_mut("messages") else {
        return Err("messages must be an array".into());
    };
    for message in messages.iter_mut() {
        if message["role"] == "developer" {
            message["role"] = "system".into();
        }
        let is_system = message["role"] == "system";
        let is_user = message["role"] == "user";
        if let Some(obj) = message.as_object_mut() {
            let tools = match obj.remove("tools") {
                Some(Value::Array(tools)) if !is_user => {
                    dump_and_filter_tools(&tools, choice.as_ref(), is_system, input)?
                }
                Some(Value::Null) | None => Vec::new(),
                Some(other) if !is_user => {
                    return Err(format!("message tools must be an array, got {other}"));
                }
                Some(_) => Vec::new(),
            };
            if !tools.is_empty() {
                obj.insert("tools".into(), Value::Array(tools));
            }
        }
        let calls = message
            .get_mut("tool_calls")
            .and_then(Value::as_array_mut)
            .into_iter()
            .flatten();
        for function in calls.filter_map(|call| call.get_mut("function")?.as_object_mut()) {
            if let Some(arguments) = function.get_mut("arguments")
                && !arguments.is_string()
                && !arguments.is_null()
            {
                *arguments = python_json_compact(arguments).into();
            }
        }
    }
    if continue_final
        && let Some(last) = messages
            .last_mut()
            .filter(|last| last["role"] == "assistant")
    {
        last["prefix"] = true.into();
    }
    Ok(())
}

/// The prompt split at its special tokens; plain text never parses control tokens.
fn segments(prompt: &str, special_ranges: &[Range<usize>]) -> Vec<RenderedSegment> {
    let mut segments = Vec::with_capacity(special_ranges.len() * 2 + 1);
    let mut start = 0;
    for range in special_ranges {
        if range.start > start {
            segments.push(RenderedSegment::new(&prompt[start..range.start], false));
        }
        segments.push(RenderedSegment::new(&prompt[range.clone()], true));
        start = range.end;
    }
    if start < prompt.len() {
        segments.push(RenderedSegment::new(&prompt[start..], false));
    }
    segments
}

/// `RecipeEncoder._replace_effort_budget`: the first effort line takes the budget.
fn replace_effort_budget(segments: &mut [RenderedSegment], budget: u32) -> Result<(), String> {
    let segment = segments
        .iter_mut()
        .find(|segment| !segment.allow_special && segment.text.contains(BUDGET_TIER_LINE))
        .ok_or("deepseek-recipe rendered no reasoning effort line")?;
    segment.text =
        segment
            .text
            .replacen(BUDGET_TIER_LINE, &format!("Reasoning Effort: {budget}"), 1);
    Ok(())
}

/// `RecipeEncoder._attach_task`: a quick instruction task on the last user turn.
fn attach_task(
    segments: &mut Vec<RenderedSegment>,
    task: &str,
    thinking: bool,
) -> Result<(), String> {
    let marker = if thinking {
        THINK_START_TOKEN
    } else {
        THINK_END_TOKEN
    };
    let header = segments.len() >= 2
        && segments[segments.len() - 2].allow_special
        && segments[segments.len() - 2].text == ASSISTANT_TOKEN
        && segments[segments.len() - 1].allow_special
        && segments[segments.len() - 1].text == marker;
    if !header {
        return Err("task requires the conversation to end with a user message".into());
    }
    let token = TASK_TOKENS
        .iter()
        .find(|(name, _)| *name == task)
        .map(|(_, token)| *token)
        .ok_or_else(|| format!("unknown task {task:?}"))?;
    if !TASKS_AFTER_HEADER.contains(&task) {
        segments.truncate(segments.len() - 2);
    }
    segments.push(RenderedSegment::new(token, true));
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{ChatFormatter, ChatPrepareOptions, ValidatedTokenizeChat};

    #[test]
    fn tokenize_kwargs_reasoning_effort_overrides_request_effort_like_chat() {
        let minimal_tokenizer = json!({
            "added_tokens": [],
            "pre_tokenizer": {"type": "Whitespace"},
            "model": {"type": "WordLevel", "unk_token": "[UNK]", "vocab": {"[UNK]": 0, "Hi": 1}},
        })
        .to_string();
        let defaults = HashMap::new();
        for v41 in [false, true] {
            let formatter = ChatFormatter::deepseek_v4(v41, Some(&minimal_tokenizer)).unwrap();
            let kwargs_wins = json!({
                "messages": [{"role": "user", "content": "Hi"}],
                "reasoning_effort": "low",
                "chat_template_kwargs": {"reasoning_effort": "high"},
            });
            let only_high = json!({
                "messages": [{"role": "user", "content": "Hi"}],
                "reasoning_effort": "high",
            });
            let only_low = json!({
                "messages": [{"role": "user", "content": "Hi"}],
                "reasoning_effort": "low",
            });

            let chat_text = formatter
                .prepare_chat(&kwargs_wins, &defaults)
                .unwrap()
                .into_text();
            let high_text = formatter
                .prepare_chat(&only_high, &defaults)
                .unwrap()
                .into_text();
            let low_text = formatter
                .prepare_chat(&only_low, &defaults)
                .unwrap()
                .into_text();
            assert_ne!(
                high_text, low_text,
                "v41={v41}: high and low prompts must differ"
            );
            assert_eq!(chat_text, high_text, "v41={v41}: chat kwargs must win");

            let tok =
                ValidatedTokenizeChat::new(kwargs_wins, &defaults, ChatPrepareOptions::default())
                    .unwrap();
            let tok_text = tok
                .prepare(&formatter, &defaults, false)
                .unwrap()
                .into_text();
            assert_eq!(
                tok_text, high_text,
                "v41={v41}: tokenize kwargs reasoning_effort must override request reasoning_effort"
            );
        }
    }

    #[test]
    fn handler_tools_validate_before_tool_choice_filtering() {
        let invalid_none = json!({
            "messages": [{"role": "user", "content": "Hi"}],
            "tools": [{"type": "function", "function": {"name": "foo", "strict": "maybe"}}],
            "tool_choice": "none"
        });
        let err = handler_tools(&invalid_none, ChatInput::Chat).unwrap_err();
        assert!(
            err.contains("expected a boolean"),
            "unexpected error: {err}"
        );

        let invalid_named = json!({
            "messages": [{"role": "user", "content": "Hi"}],
            "tools": [
                {"type": "function", "function": {"name": "bar"}},
                {"type": "function", "function": {"name": "foo", "strict": "maybe"}}
            ],
            "tool_choice": {"type": "function", "function": {"name": "bar"}}
        });
        let err = handler_tools(&invalid_named, ChatInput::Chat).unwrap_err();
        assert!(
            err.contains("expected a boolean"),
            "unexpected error: {err}"
        );

        let non_array = json!({"messages": [], "tools": "bad"});
        let err = handler_tools(&non_array, ChatInput::Chat).unwrap_err();
        assert!(
            err.contains("tools must be an array"),
            "unexpected error: {err}"
        );

        // Invalid `type` (null/non-string) and `description` (non-string) fail even when filtered out.
        for bad_tool in [
            json!({"type": null, "function": {"name": "foo"}}),
            json!({"type": 123, "function": {"name": "foo"}}),
            json!({"type": "function", "function": {"name": "foo", "description": 42}}),
        ] {
            let req = json!({
                "messages": [{"role": "user", "content": "Hi"}],
                "tools": [bad_tool],
                "tool_choice": "none"
            });
            let err = handler_tools(&req, ChatInput::Chat).unwrap_err();
            assert!(
                err.contains("invalid tool definition"),
                "unexpected error: {err}"
            );
        }
    }

    #[test]
    fn non_system_message_tools_validated_and_stripped_including_trailing_assistant() {
        // User messages ignore invalid/non-array `tools` and strip them cleanly (`!is_user`).
        for bad_user_tools in [
            json!("ignored"),
            json!([{"type": "function", "function": {"name": "foo", "strict": "maybe"}}]),
        ] {
            let mut user_body = json!({
                "messages": [{"role": "user", "content": "Hi", "tools": bad_user_tools}]
            });
            pre_normalize(
                user_body.as_object_mut().unwrap(),
                false,
                false,
                ChatInput::Chat,
            )
            .unwrap();
            assert!(user_body["messages"][0].get("tools").is_none());
        }

        let mut bad_assistant = json!({
            "messages": [{"role": "assistant", "content": "ok", "tools": "bad"}]
        });
        let err = pre_normalize(
            bad_assistant.as_object_mut().unwrap(),
            false,
            false,
            ChatInput::Chat,
        )
        .unwrap_err();
        assert!(
            err.contains("message tools must be an array"),
            "unexpected error: {err}"
        );

        // Non-system generic message tool arrays still validate each tool element before stripping.
        let mut bad_assistant_elem = json!({
            "messages": [
                {"role": "user", "content": "Hi"},
                {"role": "assistant", "content": "ok", "tools": [{"type": "function", "function": {"name": "foo", "strict": "maybe"}}]},
                {"role": "user", "content": "next"}
            ]
        });
        let err = pre_normalize(
            bad_assistant_elem.as_object_mut().unwrap(),
            false,
            false,
            ChatInput::Chat,
        )
        .unwrap_err();
        assert!(
            err.contains("expected a boolean"),
            "unexpected error: {err}"
        );

        // Non-system, non-user messages with valid `tools` pass validation and have `tools` stripped (`keep = is_system`).
        let valid_tool = json!([{"type": "function", "function": {"name": "hidden_tool"}}]);
        let defaults = HashMap::new();
        for (label, body, msg_idx) in [
            (
                "assistant",
                json!({
                    "messages": [
                        {"role": "user", "content": "Hi"},
                        {"role": "assistant", "content": "ok", "tools": valid_tool},
                        {"role": "user", "content": "next"}
                    ]
                }),
                1usize,
            ),
            (
                "tool",
                json!({
                    "messages": [
                        {"role": "user", "content": "Hi"},
                        {
                            "role": "assistant",
                            "tool_calls": [{
                                "id": "call_1",
                                "type": "function",
                                "function": {"name": "ping", "arguments": "{}"}
                            }]
                        },
                        {"role": "tool", "tool_call_id": "call_1", "content": "ok", "tools": valid_tool},
                        {"role": "user", "content": "next"}
                    ]
                }),
                2usize,
            ),
        ] {
            let mut normalized = body.clone();
            pre_normalize(
                normalized.as_object_mut().unwrap(),
                false,
                false,
                ChatInput::Chat,
            )
            .unwrap();
            assert!(
                normalized["messages"][msg_idx].get("tools").is_none(),
                "role={label} should strip valid message tools"
            );
            for v41 in [false, true] {
                let prompt = render(v41, ChatInput::Chat, &body, &defaults)
                    .unwrap()
                    .0
                    .into_text();
                assert!(
                    !prompt.contains("hidden_tool"),
                    "role={label} v41={v41} should not render stripped message tools: {prompt}"
                );
            }
        }

        // Trailing assistant rewrite to user AND `continue_final && task.is_some()` pop
        // must both validate trailing assistant `tools` before dropping them.
        for (bad_trailing, expected) in [
            (
                json!({"messages": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "ok", "tools": "bad"}]}),
                "message tools must be an array",
            ),
            (
                json!({"messages": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "ok", "tools": [{"type": null, "function": {"name": "foo"}}]}]}),
                "invalid tool definition",
            ),
            (
                json!({
                    "messages": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "ok", "tools": "bad"}],
                    "continue_final_message": true,
                    "task": "action",
                }),
                "message tools must be an array",
            ),
            (
                json!({
                    "messages": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "ok", "tools": [{"type": null, "function": {"name": "foo"}}]}],
                    "continue_final_message": true,
                    "task": "action",
                }),
                "invalid tool definition",
            ),
        ] {
            for v41 in [false, true] {
                let err = render(v41, ChatInput::Chat, &bad_trailing, &defaults).unwrap_err();
                assert!(err.contains(expected), "expected {expected:?}, got {err}");
            }
        }
    }

    #[test]
    fn render_message_tools_none_and_named_parity() {
        let defaults = HashMap::new();
        let req_none = json!({
            "model": "m",
            "messages": [
                {
                    "role": "system",
                    "content": "SYS",
                    "tools": [
                        {"type": "function", "function": {"name": "foo", "parameters": {"type": "object", "properties": {}}}},
                        {"type": "function", "function": {"name": "bar", "description": "second tool", "strict": true}}
                    ]
                },
                {"role": "user", "content": "Hi"}
            ],
            "tool_choice": "none"
        });
        let (p4, _) = render(false, ChatInput::Chat, &req_none, &defaults).unwrap();
        assert_eq!(
            p4.as_str(),
            "<｜begin▁of▁sentence｜>SYS<｜User｜>Hi<｜Assistant｜></think>"
        );
        let (p41, _) = render(true, ChatInput::Chat, &req_none, &defaults).unwrap();
        assert_eq!(
            p41.as_str(),
            "<｜begin▁of▁sentence｜><｜System｜>SYS<｜User｜>Hi<｜Assistant｜></think>"
        );

        for role in ["system", "developer"] {
            let req_named = json!({
                "model": "m",
                "messages": [
                    {
                        "role": role,
                        "content": "SYS",
                        "tools": [
                            {"type": "function", "function": {"name": "foo", "parameters": {"type": "object", "properties": {}}}},
                            {"type": "function", "function": {"name": "bar", "description": "second tool", "strict": true}}
                        ]
                    },
                    {"role": "user", "content": "Hi"}
                ],
                "tool_choice": {"type": "function", "function": {"name": "bar"}}
            });
            let v4_err = render(false, ChatInput::Chat, &req_named, &defaults).unwrap_err();
            assert!(
                v4_err.contains("cannot render tools declared in messages"),
                "unexpected V4 error: {v4_err}"
            );

            let (p41_named, _) = render(true, ChatInput::Chat, &req_named, &defaults).unwrap();
            assert!(p41_named.as_str().contains("\"name\": \"bar\""));
            assert!(
                p41_named
                    .as_str()
                    .contains("\"additionalProperties\": false")
            );
            assert!(!p41_named.as_str().contains("\"name\": \"foo\""));
        }

        let req_invalid_none = json!({
            "model": "m",
            "messages": [
                {
                    "role": "developer",
                    "content": "Dev",
                    "tools": [{"type": "function", "function": {"name": "foo", "strict": "maybe"}}]
                },
                {"role": "user", "content": "Hi"}
            ],
            "tool_choice": "none"
        });
        for v41 in [false, true] {
            let err = render(v41, ChatInput::Chat, &req_invalid_none, &defaults).unwrap_err();
            assert!(
                err.contains("expected a boolean"),
                "unexpected error: {err}"
            );
        }

        let req_invalid_named = json!({
            "model": "m",
            "messages": [
                {
                    "role": "system",
                    "content": "SYS",
                    "tools": [
                        {"type": "function", "function": {"name": "bar"}},
                        {"type": "function", "function": {"name": "foo", "strict": "maybe"}}
                    ]
                },
                {"role": "user", "content": "Hi"}
            ],
            "tool_choice": {"type": "function", "function": {"name": "bar"}}
        });
        for v41 in [false, true] {
            let err = render(v41, ChatInput::Chat, &req_invalid_named, &defaults).unwrap_err();
            assert!(
                err.contains("expected a boolean"),
                "unexpected error: {err}"
            );
        }

        // Combined top-level + message tools with named `tool_choice` targeting either side.
        let combined_pick_msg = json!({
            "model": "m",
            "messages": [
                {
                    "role": "system",
                    "content": "SYS",
                    "tools": [{"type": "function", "function": {"name": "msg_tool", "parameters": {"type": "object"}}}]
                },
                {"role": "user", "content": "Hi"}
            ],
            "tools": [{"type": "function", "function": {"name": "top_tool", "parameters": {"type": "object"}}}],
            "tool_choice": {"type": "function", "function": {"name": "msg_tool"}}
        });
        let v4_msg_err = render(false, ChatInput::Chat, &combined_pick_msg, &defaults).unwrap_err();
        assert!(
            v4_msg_err.contains("cannot render tools declared in messages"),
            "unexpected V4 error: {v4_msg_err}"
        );
        let (p41_msg, _) = render(true, ChatInput::Chat, &combined_pick_msg, &defaults).unwrap();
        assert!(p41_msg.as_str().contains("\"name\": \"msg_tool\""));
        assert!(!p41_msg.as_str().contains("\"name\": \"top_tool\""));

        let combined_pick_top = json!({
            "model": "m",
            "messages": [
                {
                    "role": "system",
                    "content": "SYS",
                    "tools": [{"type": "function", "function": {"name": "msg_tool", "parameters": {"type": "object"}}}]
                },
                {"role": "user", "content": "Hi"}
            ],
            "tools": [{"type": "function", "function": {"name": "top_tool", "parameters": {"type": "object"}}}],
            "tool_choice": {"type": "function", "function": {"name": "top_tool"}}
        });
        for v41 in [false, true] {
            let (prompt, _) = render(v41, ChatInput::Chat, &combined_pick_top, &defaults).unwrap();
            assert!(
                prompt.as_str().contains("\"name\": \"top_tool\""),
                "v41={v41}: {}",
                prompt.as_str()
            );
            assert!(
                !prompt.as_str().contains("\"name\": \"msg_tool\""),
                "v41={v41}: {}",
                prompt.as_str()
            );
        }
    }
}
