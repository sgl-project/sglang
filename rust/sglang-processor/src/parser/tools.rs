//! The tool schemas shared by output parsing and constrained generation.

use std::collections::{HashMap, HashSet};
use std::pin::Pin;
use std::sync::{Arc, Mutex, PoisonError};

use dynamo_parsers::parsers::get_tool_parser_map;
use dynamo_parsers::tool_calling::jail::{Annotated, apply_tool_calling_jail};
use dynamo_parsers::{
    CalledFunction, StructuralTagBuilder, StructuralTagSchemaMode, ToolCallFormatBuildContext,
    ToolCallResponse, ToolCallType, ToolChoice, ToolDefinition, TriggeredTagsConfig,
    try_tool_call_parse_aggregate_finalize,
};
use dynamo_protocols::types::{
    ChatCompletionMessageContent, ChatCompletionMessageToolCallChunk, ChatCompletionRequestMessage,
    ChatCompletionTool, ChatCompletionToolChoiceOption, CreateChatCompletionStreamResponse,
    FinishReason, FunctionCallStream, FunctionObject, FunctionType,
};
use futures::{Stream, StreamExt};
use serde_json::Value;

use super::ChatToolCallDelta;
use crate::ProcessorError;
use crate::beam_format::{
    BeamStopSettlementConfig, beam_json_param_keys, beam_supports_tool_call_structural_tag,
    beam_tool_choice_structural_tag_opt, beam_turn_structural_tag, settle_beam_stop,
};
use crate::py::python_json;
use crate::tool_call::{
    ToolDetector, beam_open_tool_call_closer as open_beam_call_closer, tool_call_id, tool_detector,
    tool_detector_constrained,
};

/// Collect top-level and dynamic system-message tools without moving their
/// declarations in the prompt. Dynamic tools accept wrapped OpenAI declarations
/// or bare function schemas, as Dynamo's Kimi formatter does.
pub fn chat_tool_definitions(
    tools: Option<&[ChatCompletionTool]>,
    messages: &[ChatCompletionRequestMessage],
) -> Result<Vec<ToolDefinition>, ProcessorError> {
    let mut definitions: Vec<_> = tools
        .into_iter()
        .flatten()
        .map(|tool| definition(tool.function.clone()))
        .collect();
    for message in messages {
        let ChatCompletionRequestMessage::System(system) = message else {
            continue;
        };
        for tool in system.tools.iter().flatten() {
            let function = if tool.get("type").is_some() || tool.get("function").is_some() {
                serde_json::from_value::<ChatCompletionTool>(tool.clone()).map(|tool| tool.function)
            } else {
                serde_json::from_value::<FunctionObject>(tool.clone())
            }
            .map_err(|error| {
                ProcessorError::InvalidRequest(format!("invalid system-message tool: {error}"))
            })?;
            definitions.push(definition(function));
        }
    }
    Ok(definitions)
}

fn definition(function: FunctionObject) -> ToolDefinition {
    ToolDefinition {
        name: function.name,
        parameters: function.parameters,
        strict: function.strict,
    }
}

/// Map SGLang tool-parser aliases onto Dynamo's tool-parser names.
pub fn dynamo_tool_parser_name(parser: &str) -> &str {
    match parser {
        "llama3" => "llama3_json",
        "qwen" => "qwen25",
        "glm" => "glm47",
        other => other,
    }
}

/// The sampling constraint a `tool_choice` turns into.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ToolConstraint {
    StructuralTag(String),
    JsonSchema(String),
}

/// Map the OpenAI `tool_choice` onto Dynamo's; a missing choice is `auto`.
pub fn dynamo_tool_choice(choice: &Option<ChatCompletionToolChoiceOption>) -> ToolChoice {
    match choice {
        Some(ChatCompletionToolChoiceOption::None) => ToolChoice::None,
        Some(ChatCompletionToolChoiceOption::Required) => ToolChoice::Required,
        Some(ChatCompletionToolChoiceOption::Named(choice)) => {
            ToolChoice::Named(choice.function.name.clone())
        }
        Some(ChatCompletionToolChoiceOption::Auto) | None => ToolChoice::Auto,
    }
}

/// Validate `tool_choice` against `tools`, then build its constraint when a
/// tool `parser` is configured: the parser's structural tag if it has one,
/// else a JSON-schema array of `{name, parameters}` for `required`/named.
pub fn tool_constraint(
    parser: Option<&str>,
    tool_choice: &ToolChoice,
    tools: &[ToolDefinition],
    parallel_tool_calls: Option<bool>,
) -> Result<Option<ToolConstraint>, ProcessorError> {
    if *tool_choice == ToolChoice::None {
        return Ok(None);
    }
    if *tool_choice == ToolChoice::Required && tools.is_empty() {
        return Err("tool_choice is \"required\" but tools is empty".into());
    }
    if let ToolChoice::Named(name) = tool_choice
        && !tools.iter().any(|tool| &tool.name == name)
    {
        return Err(format!("tool named \"{name}\" in tool_choice is not present in tools").into());
    }

    let Some(parser) = parser else {
        return Ok(None);
    };
    if parser == "beam" {
        let all_tools: Vec<(&str, Option<&Value>, bool)> = tools
            .iter()
            .map(|t| {
                (
                    t.name.as_str(),
                    t.parameters.as_ref(),
                    t.strict.unwrap_or(false),
                )
            })
            .collect();
        match tool_choice {
            ToolChoice::Required => {
                if all_tools.is_empty() {
                    return Ok(None);
                }
                let parallel = parallel_tool_calls != Some(false);
                if let Some(tag) = beam_tool_choice_structural_tag_opt(&all_tools, parallel, false)?
                {
                    return Ok(Some(ToolConstraint::StructuralTag(tag)));
                }
                // Explicit `strict: true` tool cannot use XML: fall through to generic `json_schema`.
            }
            ToolChoice::Named(name) => {
                // `beam_detector.py:39-42`: named calls fall back if ANY declared tool cannot use native format.
                if beam_supports_tool_call_structural_tag(&all_tools)? {
                    let selected: Vec<(&str, Option<&Value>, bool)> = all_tools
                        .into_iter()
                        .filter(|&(tool_name, _, _)| tool_name == name)
                        .collect();
                    if selected.is_empty() {
                        return Ok(None);
                    }
                    if let Some(tag) = beam_tool_choice_structural_tag_opt(&selected, false, false)?
                    {
                        return Ok(Some(ToolConstraint::StructuralTag(tag)));
                    }
                }
                // Fall through to generic `json_schema`.
            }
            ToolChoice::Auto => {
                let strict_requested = tools.iter().any(|t| t.strict == Some(true));
                let parallel = parallel_tool_calls != Some(false);
                if !all_tools.is_empty() && (strict_requested || !parallel) {
                    let tag = beam_turn_structural_tag(&all_tools, parallel, false)?;
                    return Ok(Some(ToolConstraint::StructuralTag(tag)));
                }
                return Ok(None);
            }
            ToolChoice::None => return Ok(None),
        }
    }
    let parser_name = dynamo_tool_parser_name(parser);
    if parser != "beam" {
        let config = get_tool_parser_map().get(parser_name).ok_or_else(|| {
            format!("tool-call parser `{parser_name}` is not supported by Dynamo")
        })?;
        let builder = config.structural_tag_builder.clone().or_else(|| {
            (parser_name == "llama3_json"
                && *tool_choice == ToolChoice::Auto
                && tools.iter().any(|tool| tool.strict.unwrap_or(false)))
            .then(|| {
                StructuralTagBuilder::TriggeredTags(TriggeredTagsConfig {
                    begin_template: r#"<|python_tag|>{"name":"{name}", "arguments":"#.to_string(),
                    end_template: "}".to_string(),
                    triggers: vec!["<|python_tag|>".to_string()],
                    content_style: Default::default(),
                    tool_call_ban_tokens: Vec::new(),
                    reasoning_end: None,
                })
            })
        });
        if let Some(builder) = builder
            && let Some(tag) = builder
                .build_tool_call_format(&ToolCallFormatBuildContext {
                    tool_choice,
                    tools,
                    parallel_tool_calls,
                    schema_mode: StructuralTagSchemaMode::Auto,
                    starts_in_reasoning: false,
                })
                .map_err(|error| ProcessorError::InvalidRequest(error.to_string()))?
        {
            return Ok(Some(ToolConstraint::StructuralTag(tag.to_string())));
        }
    }

    let selected: Vec<_> = match tool_choice {
        ToolChoice::Required => tools.iter().collect(),
        ToolChoice::Named(name) => tools.iter().filter(|tool| tool.name == *name).collect(),
        _ => return Ok(None),
    };
    let schemas = selected
        .into_iter()
        .map(|tool| {
            serde_json::json!({
                "properties": {
                    "name": {"type": "string", "enum": [tool.name]},
                    "parameters": tool.parameters.clone().unwrap_or_else(|| {
                        serde_json::json!({"type": "object", "properties": {}})
                    }),
                },
                "required": ["name", "parameters"],
            })
        })
        .collect::<Vec<_>>();
    let items = if schemas.len() == 1 {
        schemas.into_iter().next().expect("one schema")
    } else {
        serde_json::json!({"type": "object", "anyOf": schemas})
    };
    let mut schema = serde_json::json!({"type": "array", "minItems": 1, "items": items});
    if parallel_tool_calls == Some(false) {
        schema["maxItems"] = serde_json::json!(1);
    }
    Ok(Some(ToolConstraint::JsonSchema(schema.to_string())))
}

/// Special tokens a parser leaves as content after a call; they are dropped.
pub(super) fn post_tool_terminal_markers(parser: Option<&str>) -> &'static [&'static str] {
    match parser.map(dynamo_tool_parser_name) {
        Some("qwen25") => &["<|im_end|>"],
        Some("glm47") => &["<|user|>", "<|endoftext|>", "<|observation|>"],
        _ => &[],
    }
}

type ChunkStream =
    Pin<Box<dyn Stream<Item = Annotated<CreateChatCompletionStreamResponse>> + Send>>;

/// The tools as the request lists them, which SGLang's detectors read.
fn tool_values(tools: Option<&[ToolDefinition]>) -> Vec<Value> {
    tools
        .into_iter()
        .flatten()
        .map(|tool| {
            serde_json::json!({
                "type": "function",
                "function": {"name": tool.name, "parameters": tool.parameters, "strict": tool.strict},
            })
        })
        .collect()
}

/// Non-string JSON-typed parameter keys per tool for constrained Beam requests
/// (`parser/chat_parsing/response_parser.py:ResponseParser._json_keys`).
pub fn beam_json_param_keys_from_defs(
    tools: Option<&[ToolDefinition]>,
) -> HashMap<String, HashSet<String>> {
    beam_json_param_keys(&tool_values(tools))
}

/// Closer to append when a constrained Beam call is left open on a stop token
/// (`parser/response_template.py:ResponseTemplateToolDetector.open_call_closer`).
pub fn beam_open_tool_call_closer(
    text: &str,
    tools: Option<&[ToolDefinition]>,
    constrained: bool,
) -> Option<&'static str> {
    open_beam_call_closer(text, &tool_values(tools), constrained)
}

/// Apply Beam stop-token settlement using typed `ToolDefinition`s
/// (`entrypoints/openai/serving_chat.py:_settle_response_template_stop`).
pub fn settle_beam_stop_with_defs(
    config: &BeamStopSettlementConfig,
    text: &mut String,
    full_raw_output: &str,
    finish_type: Option<&str>,
    matched_stop_token_id: Option<i64>,
    tools: Option<&[ToolDefinition]>,
) {
    let vals = tool_values(tools);
    settle_beam_stop(
        config,
        text,
        full_raw_output,
        finish_type,
        matched_stop_token_id,
        &vals,
    );
}

/// Parse a generic forced-tool JSON array `[{"name": ..., "parameters": ...}]`
/// when `required`/named falls back from native structural tags to `json_schema`
/// (`entrypoints/openai/serving_chat.py:_process_tool_calls`).
pub fn parse_json_array_tool_calls(text: &str) -> Option<Vec<ToolCallResponse>> {
    let trimmed = text.trim();
    let Value::Array(items) = serde_json::from_str::<Value>(trimmed).ok()? else {
        return None;
    };
    let mut calls = Vec::with_capacity(items.len());
    for item in items {
        let obj = item.as_object()?;
        let name = obj.get("name")?.as_str()?.to_owned();
        let params = obj
            .get("parameters")
            .or_else(|| obj.get("arguments"))
            .cloned()
            .unwrap_or_else(|| Value::Object(Default::default()));
        let arguments = match params {
            Value::String(s) => s,
            other => python_json(&other, false),
        };
        calls.push(ToolCallResponse {
            id: tool_call_id(),
            tp: ToolCallType::Function,
            function: CalledFunction { name, arguments },
        });
    }
    (!calls.is_empty()).then_some(calls)
}

/// Parse tool calls out of OpenAI stream chunks: SGLang's port for the names
/// `models/` lists, else Dynamo's jail.
pub fn tool_call_stream<S>(
    parser: &str,
    tool_choice: Option<ChatCompletionToolChoiceOption>,
    tools: Option<Vec<ToolDefinition>>,
    uses_tool_call_structural_tag: bool,
    stream: S,
) -> ChunkStream
where
    S: Stream<Item = Annotated<CreateChatCompletionStreamResponse>> + Send + 'static,
{
    tool_call_stream_with_skip(
        parser,
        tool_choice,
        tools,
        uses_tool_call_structural_tag,
        Arc::new(Mutex::new(HashSet::new())),
        stream,
    )
}

/// Like [`tool_call_stream`], but choices whose index is in `skip_choices` bypass
/// tool parsing (used when a constrained Beam answer channel already opened).
pub fn tool_call_stream_with_skip<S>(
    parser: &str,
    tool_choice: Option<ChatCompletionToolChoiceOption>,
    tools: Option<Vec<ToolDefinition>>,
    uses_tool_call_structural_tag: bool,
    skip_choices: Arc<Mutex<HashSet<u32>>>,
    stream: S,
) -> ChunkStream
where
    S: Stream<Item = Annotated<CreateChatCompletionStreamResponse>> + Send + 'static,
{
    let is_forced = matches!(
        tool_choice,
        Some(ChatCompletionToolChoiceOption::Required | ChatCompletionToolChoiceOption::Named(_))
    );
    if parser == "beam" && is_forced && !uses_tool_call_structural_tag {
        return Box::pin(async_stream::stream! {
            let mut buffers: HashMap<u32, String> = HashMap::new();
            futures::pin_mut!(stream);
            while let Some(mut item) = stream.next().await {
                for choice in item.data.iter_mut().flat_map(|chunk| chunk.choices.iter_mut()) {
                    if let Some(ChatCompletionMessageContent::Text(text)) = choice.delta.content.take() {
                        buffers.entry(choice.index).or_default().push_str(&text);
                    }
                    if choice.finish_reason.is_some() {
                        let raw = buffers.remove(&choice.index).unwrap_or_default();
                        if let Some(calls) = parse_json_array_tool_calls(&raw) {
                            let chunks = calls.into_iter().enumerate().map(|(i, call)| {
                                ChatCompletionMessageToolCallChunk {
                                    index: i as u32,
                                    id: Some(call.id),
                                    r#type: Some(FunctionType::Function),
                                    function: Some(FunctionCallStream {
                                        name: Some(call.function.name),
                                        arguments: Some(call.function.arguments),
                                    }),
                                    custom: None,
                                }
                            });
                            choice.delta.tool_calls = Some(chunks.collect());
                            if choice.finish_reason == Some(FinishReason::Stop) {
                                choice.finish_reason = Some(FinishReason::ToolCalls);
                            }
                        } else if !raw.is_empty() {
                            choice.delta.content = Some(ChatCompletionMessageContent::Text(raw));
                        }
                    }
                }
                yield item;
            }
        });
    }
    let tool_values = tool_values(tools.as_deref());
    let Some(_) = tool_detector(parser, &tool_values) else {
        let parser = dynamo_tool_parser_name(parser).to_owned();
        return Box::pin(apply_tool_calling_jail(
            Some(parser),
            tool_choice,
            tools,
            uses_tool_call_structural_tag,
            stream,
        ));
    };
    let parser = parser.to_owned();
    Box::pin(async_stream::stream! {
        let mut detectors: HashMap<u32, Box<dyn ToolDetector>> = HashMap::new();
        let mut called = HashSet::new();
        futures::pin_mut!(stream);
        while let Some(mut item) = stream.next().await {
            for choice in item.data.iter_mut().flat_map(|chunk| chunk.choices.iter_mut()) {
                let skip = skip_choices
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .contains(&choice.index);
                if skip {
                    continue;
                }
                let detector = detectors
                    .entry(choice.index)
                    .or_insert_with(|| {
                        tool_detector_constrained(&parser, &tool_values, uses_tool_call_structural_tag)
                            .expect("checked")
                    });
                let text = match choice.delta.content.take() {
                    Some(ChatCompletionMessageContent::Text(text)) => text,
                    _ => String::new(),
                };
                let (normal, calls) = detector.parse_stream(&text, choice.finish_reason.is_some());
                choice.delta.content =
                    (!normal.is_empty()).then_some(ChatCompletionMessageContent::Text(normal));
                if !calls.is_empty() {
                    called.insert(choice.index);
                    // Python streams an id and name only for a non-empty name.
                    let calls = calls.into_iter().map(|call| {
                        let named = !call.name.is_empty();
                        ChatCompletionMessageToolCallChunk {
                            index: call.tool_index as u32,
                            id: named.then(tool_call_id),
                            r#type: Some(FunctionType::Function),
                            function: Some(FunctionCallStream {
                                name: named.then_some(call.name),
                                arguments: Some(call.parameters),
                            }),
                            custom: None,
                        }
                    });
                    choice.delta.tool_calls = Some(calls.collect());
                }
                if choice.finish_reason == Some(FinishReason::Stop)
                    && called.contains(&choice.index)
                    && !detector.has_incomplete_calls()
                {
                    choice.finish_reason = Some(FinishReason::ToolCalls);
                }
            }
            yield item;
        }
    })
}

/// Parse a whole output's tool calls into `(calls, normal_text)`: SGLang's
/// port for the names `models/` lists, else Dynamo's.
pub async fn parse_tool_calls(
    parser: &str,
    text: &str,
    tools: Option<&[ToolDefinition]>,
) -> Result<(Vec<ToolCallResponse>, Option<String>), String> {
    parse_tool_calls_constrained(parser, text, tools, false).await
}

/// Parse a whole output's tool calls with constrained-grammar shielding when `constrained`
/// (`parser/response_template.py:ResponseTemplateToolDetector.detect_and_parse`).
pub async fn parse_tool_calls_constrained(
    parser: &str,
    text: &str,
    tools: Option<&[ToolDefinition]>,
    constrained: bool,
) -> Result<(Vec<ToolCallResponse>, Option<String>), String> {
    let Some(detector) = tool_detector_constrained(parser, &tool_values(tools), constrained) else {
        let parser = dynamo_tool_parser_name(parser);
        return try_tool_call_parse_aggregate_finalize(text, Some(parser), tools)
            .await
            .map_err(|error| error.to_string());
    };
    if !detector.has_tool_call(text) {
        return Ok((Vec::new(), Some(text.to_owned())));
    }
    let (normal, calls) = detector.parse_non_stream(text);
    let calls = calls.into_iter().map(|call| ToolCallResponse {
        id: tool_call_id(),
        tp: ToolCallType::Function,
        function: CalledFunction {
            name: call.name,
            arguments: call.parameters,
        },
    });
    Ok((calls.collect(), Some(normal)))
}

pub(super) fn tool_call_delta(call: ChatCompletionMessageToolCallChunk) -> ChatToolCallDelta {
    ChatToolCallDelta {
        index: call.index,
        id: call.id,
        name: call
            .function
            .as_ref()
            .and_then(|function| function.name.clone()),
        arguments: call.function.and_then(|function| function.arguments),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tool(name: &str, strict: bool) -> ToolDefinition {
        ToolDefinition {
            name: name.into(),
            parameters: Some(serde_json::json!({
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"]
            })),
            strict: Some(strict),
        }
    }

    fn json_schema(constraint: Option<ToolConstraint>) -> serde_json::Value {
        match constraint {
            Some(ToolConstraint::JsonSchema(schema)) => serde_json::from_str(&schema).unwrap(),
            other => panic!("expected a JSON schema, got {other:?}"),
        }
    }

    #[test]
    fn tool_parser_aliases() {
        assert_eq!(dynamo_tool_parser_name("llama3"), "llama3_json");
        assert_eq!(dynamo_tool_parser_name("qwen"), "qwen25");
        assert_eq!(dynamo_tool_parser_name("glm"), "glm47");
        assert_eq!(dynamo_tool_parser_name("deepseekv4"), "deepseekv4");
    }

    #[test]
    fn required_and_named_choices_build_a_call_array_schema() {
        let tools = [tool("get_weather", false), tool("get_time", false)];
        let schema = json_schema(
            tool_constraint(Some("llama3"), &ToolChoice::Required, &tools, Some(false)).unwrap(),
        );
        assert_eq!(
            (schema["type"].as_str(), schema["minItems"].as_u64()),
            (Some("array"), Some(1))
        );
        assert_eq!(schema["maxItems"], 1);
        assert_eq!(schema["items"]["anyOf"].as_array().unwrap().len(), 2);

        let named = ToolChoice::Named("get_time".into());
        let schema = json_schema(tool_constraint(Some("llama3"), &named, &tools, None).unwrap());
        assert_eq!(schema["items"]["properties"]["name"]["enum"][0], "get_time");
        assert!(schema["items"].get("anyOf").is_none());
        assert!(schema.get("maxItems").is_none());
    }

    #[test]
    fn strict_auto_llama_tool_uses_triggered_tags() {
        let tools = [tool("get_weather", true)];
        let Some(ToolConstraint::StructuralTag(tag)) =
            tool_constraint(Some("llama3"), &ToolChoice::Auto, &tools, None).unwrap()
        else {
            panic!("expected a structural tag");
        };
        let tag: serde_json::Value = serde_json::from_str(&tag).unwrap();
        assert_eq!(tag["type"], "structural_tag");
        assert_eq!(tag["format"]["type"], "triggered_tags");
        assert_eq!(tag["format"]["at_least_one"], false);
        assert_eq!(
            tag["format"]["tags"][0]["content"]["json_schema"]["required"][0],
            "city"
        );
    }

    #[test]
    fn unconstrained_and_invalid_choices() {
        let tools = [tool("get_weather", false)];
        assert_eq!(
            tool_constraint(Some("llama3"), &ToolChoice::Auto, &tools, None),
            Ok(None)
        );
        assert_eq!(
            tool_constraint(Some("llama3"), &ToolChoice::None, &[], None),
            Ok(None)
        );
        assert_eq!(
            tool_constraint(None, &ToolChoice::Auto, &tools, None),
            Ok(None)
        );
        // Validation runs even without a parser.
        let error = |parser, choice, tools| {
            tool_constraint(parser, choice, tools, None)
                .unwrap_err()
                .to_string()
        };
        assert!(error(None, &ToolChoice::Required, &[]).contains("required"));
        let missing = ToolChoice::Named("missing".into());
        assert!(error(None, &missing, &tools).contains("missing"));
        assert!(error(Some("not-a-parser"), &ToolChoice::Auto, &tools).contains("not supported"));
    }

    #[test]
    fn openai_tool_choices_map_to_dynamo() {
        assert_eq!(dynamo_tool_choice(&None), ToolChoice::Auto);
        let wire = |value| serde_json::from_value(serde_json::json!(value)).unwrap();
        assert_eq!(dynamo_tool_choice(&Some(wire("none"))), ToolChoice::None);
        assert_eq!(
            dynamo_tool_choice(&Some(wire("required"))),
            ToolChoice::Required
        );
        let named = serde_json::from_value(serde_json::json!(
            {"type": "function", "function": {"name": "get_weather"}}
        ))
        .unwrap();
        assert_eq!(
            dynamo_tool_choice(&Some(named)),
            ToolChoice::Named("get_weather".into())
        );
    }

    #[test]
    fn beam_strict_and_named_all_tools_capability_checks() {
        let ok_tool = tool("ok", true);
        let unrepresentable = ToolDefinition {
            name: "bad".into(),
            parameters: Some(serde_json::json!({
                "type": "object",
                "properties": {"x": {"type": "string"}},
                "additionalProperties": {"type": "string"}
            })),
            strict: Some(true),
        };
        // Named choice falls back to JSON schema when ANY declared tool cannot use native XML.
        let tools = [ok_tool.clone(), unrepresentable.clone()];
        let named = ToolChoice::Named("ok".into());
        let schema = json_schema(tool_constraint(Some("beam"), &named, &tools, None).unwrap());
        assert_eq!(schema["items"]["properties"]["name"]["enum"][0], "ok");

        // Required with unrepresentable strict tool falls back to JSON schema.
        let schema = json_schema(
            tool_constraint(Some("beam"), &ToolChoice::Required, &tools, Some(false)).unwrap(),
        );
        assert_eq!(schema["maxItems"], 1);

        // Auto with unrepresentable strict tool errors (HTTP 400).
        assert!(tool_constraint(Some("beam"), &ToolChoice::Auto, &tools, None).is_err());

        // Auto with representable strict tool or parallel_tool_calls=false produces a structural tag.
        assert!(matches!(
            tool_constraint(
                Some("beam"),
                &ToolChoice::Auto,
                std::slice::from_ref(&ok_tool),
                None
            )
            .unwrap(),
            Some(ToolConstraint::StructuralTag(_))
        ));
        let non_strict = [tool("ok", false)];
        assert!(matches!(
            tool_constraint(
                Some("beam"),
                &ToolChoice::Auto,
                &non_strict,
                Some(false)
            )
            .unwrap(),
            Some(ToolConstraint::StructuralTag(tag)) if !tag.contains("\"type\": \"star\"")
        ));

        // JSON array fallback parser extracts name and Python-formatted arguments.
        let parsed =
            parse_json_array_tool_calls(r#"[{"name":"ok","parameters":{"city":"Paris"}}]"#)
                .expect("parsed array");
        assert_eq!(parsed.len(), 1);
        assert_eq!(parsed[0].function.name, "ok");
        assert_eq!(parsed[0].function.arguments, "{\"city\": \"Paris\"}");
    }
}
