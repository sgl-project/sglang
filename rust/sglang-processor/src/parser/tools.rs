//! The tool schemas shared by output parsing and constrained generation
//! (`entrypoints/openai/serving_chat.py:_check_for_unstreamed_tool_args`).

use std::collections::{HashMap, HashSet, VecDeque};
use std::pin::Pin;
use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use dynamo_parsers::parsers::get_tool_parser_map;
use dynamo_parsers::tool_calling::jail::{Annotated, apply_tool_calling_jail};
use dynamo_parsers::{
    CalledFunction, StructuralTagBuilder, StructuralTagSchemaMode, ToolCallFormatBuildContext,
    ToolCallResponse, ToolCallType, ToolChoice, ToolDefinition, TriggeredTagsConfig,
    try_tool_call_parse_aggregate_finalize,
};
use dynamo_protocols::types::{
    ChatChoiceStream, ChatCompletionMessageContent, ChatCompletionMessageToolCallChunk,
    ChatCompletionRequestMessage, ChatCompletionTool, ChatCompletionToolChoiceOption,
    CreateChatCompletionStreamResponse, FinishReason, FunctionCallStream, FunctionObject,
    FunctionType,
};
use futures::{Stream, StreamExt};
use serde_json::Value;

use super::ChatToolCallDelta;
use crate::ProcessorError;
use crate::beam_format::BEAM_JSON_ARRAY_PARSER;
use crate::tool_call::{ToolCallItem, ToolDetector, tool_call_id, tool_detector_with_prefix};

/// Internal `Annotated.event` marker for a graceful scheduler abort so the
/// streaming tool parser skips finalization and keeps the abort finish reason.
pub const ABORT_FINISH_EVENT: &str = "sglang_abort_finish";

/// Internal `Annotated.event` marker for Beam tool-stream chunks whose absent
/// `usage` serializes as `"usage": null` (matching Pydantic `ChatCompletionStreamResponse`).
pub const BEAM_NULL_USAGE_EVENT: &str = "sglang_beam_null_usage";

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
    let parameters = function.parameters.map(|mut parameters| {
        crate::schema_types::prepare_tool_schema(&mut parameters);
        parameters
    });
    ToolDefinition {
        name: function.name,
        parameters,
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
    let parser = dynamo_tool_parser_name(parser);
    let config = get_tool_parser_map()
        .get(parser)
        .ok_or_else(|| format!("tool-call parser `{parser}` is not supported by Dynamo"))?;
    let builder = config.structural_tag_builder.clone().or_else(|| {
        (parser == "llama3_json"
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

/// Beam parser context carried from grammar planning and reasoning splitting
/// into tool-call parsing.
#[derive(Debug, Clone, Default)]
pub struct BeamToolContext<'a> {
    pub constrained: bool,
    pub prefix: &'a str,
    pub answer_opened: Option<Arc<Vec<AtomicBool>>>,
    pub thinking_closers: crate::BeamThinkingClosers,
}

/// Convert `ToolDefinition` slices into OpenAI tool JSON objects for SGLang
/// detectors and Beam stop settlement.
pub fn tool_definition_values(tools: Option<&[ToolDefinition]>) -> Vec<Value> {
    tools
        .into_iter()
        .flatten()
        .map(|tool| {
            serde_json::json!({
                "type": "function",
                "function": {
                    "name": tool.name,
                    "parameters": tool.parameters,
                    "strict": tool.strict,
                },
            })
        })
        .collect()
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
    tool_call_stream_with_beam_context(
        parser,
        tool_choice,
        tools,
        uses_tool_call_structural_tag,
        &BeamToolContext::default(),
        stream,
    )
}

struct SplitChoice {
    choice_idx: usize,
    is_beam: bool,
    logprobs_standalone: bool,
    step_chunks: Vec<ChatCompletionMessageToolCallChunk>,
    reconciled_chunks: Vec<ChatCompletionMessageToolCallChunk>,
}

fn choice_has_payload(choice: &ChatChoiceStream) -> bool {
    choice.delta.content.is_some()
        || choice.delta.reasoning_content.is_some()
        || choice.delta.tool_calls.is_some()
        || choice.logprobs.is_some()
}

fn choice_is_empty_nonterminal(choice: &ChatChoiceStream) -> bool {
    choice.finish_reason.is_none()
        && choice.logprobs.is_none()
        && choice.delta.role.is_none()
        && choice.delta.content.is_none()
        && choice.delta.reasoning_content.is_none()
        && choice.delta.refusal.is_none()
        && choice.delta.tool_calls.as_ref().is_none_or(Vec::is_empty)
}

fn tool_call_chunk(call: ToolCallItem) -> ChatCompletionMessageToolCallChunk {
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
}

fn expand_beam_choice(
    mut choice: ChatChoiceStream,
    split: SplitChoice,
    push: &mut impl FnMut(ChatChoiceStream, bool, bool),
) {
    let finish_reason = choice.finish_reason.take();
    let content = choice.delta.content.take();
    let mut reasoning_content = choice.delta.reasoning_content.take();
    let mut refusal = choice.delta.refusal.take();
    let mut logprobs = choice.logprobs.take();
    let blank = |base: &ChatChoiceStream| {
        let mut next = base.clone();
        next.delta.content = None;
        next.delta.reasoning_content = None;
        next.delta.refusal = None;
        next.delta.tool_calls = None;
        next.finish_reason = None;
        next.logprobs = None;
        next
    };
    if let Some(reasoning) = reasoning_content.take() {
        let mut frame = blank(&choice);
        frame.delta.reasoning_content = Some(reasoning);
        frame.delta.refusal = refusal.take();
        frame.logprobs = logprobs.take();
        push(frame, false, false);
    }
    if let Some(content) = content {
        let mut frame = blank(&choice);
        frame.delta.content = Some(content);
        frame.delta.refusal = refusal.take();
        if !split.logprobs_standalone {
            frame.logprobs = logprobs.take();
        }
        push(frame, false, split.logprobs_standalone);
    }
    for call_chunk in split.step_chunks {
        let mut frame = blank(&choice);
        frame.delta.refusal = refusal.take();
        frame.delta.tool_calls = Some(vec![call_chunk]);
        push(frame, false, true);
    }
    for call_chunk in split.reconciled_chunks {
        let mut frame = blank(&choice);
        frame.delta.refusal = refusal.take();
        frame.delta.tool_calls = Some(vec![call_chunk]);
        push(frame, true, true);
    }
    if let Some(logprobs) = logprobs {
        let mut frame = blank(&choice);
        frame.delta.refusal = refusal.take();
        frame.logprobs = Some(logprobs);
        push(frame, false, false);
    }
    if let Some(finish_reason) = finish_reason {
        let mut frame = blank(&choice);
        frame.delta.refusal = refusal.take();
        frame.finish_reason = Some(finish_reason);
        push(frame, true, false);
    }
}

fn expand_tool_call_frames(
    mut response: CreateChatCompletionStreamResponse,
    mut splits: VecDeque<SplitChoice>,
) -> Vec<(CreateChatCompletionStreamResponse, bool)> {
    let has_beam = splits.iter().any(|split| split.is_beam);
    let choices = std::mem::take(&mut response.choices);
    let usage = response.usage.take();
    let mut frames: Vec<(CreateChatCompletionStreamResponse, bool, bool)> =
        Vec::with_capacity(choices.len() + splits.len());
    let mut push = |choice, omit_usage, null_usage_if_none| {
        let mut frame = response.clone();
        frame.choices = vec![choice];
        frames.push((frame, omit_usage, null_usage_if_none));
    };
    for (choice_idx, mut choice) in choices.into_iter().enumerate() {
        let Some(split) = splits
            .front()
            .is_some_and(|split| split.choice_idx == choice_idx)
            .then(|| splits.pop_front().expect("checked"))
        else {
            if !(has_beam && choice_is_empty_nonterminal(&choice)) {
                push(choice, false, false);
            }
            continue;
        };
        if split.is_beam {
            expand_beam_choice(choice, split, &mut push);
            continue;
        }
        let mut chunks = split.step_chunks;
        chunks.extend(split.reconciled_chunks);
        let mut emit_lead = |call_chunk, choice: &mut ChatChoiceStream| {
            let mut lead = choice.clone();
            lead.delta.content = choice.delta.content.take();
            lead.delta.reasoning_content = choice.delta.reasoning_content.take();
            lead.delta.refusal = choice.delta.refusal.take();
            lead.delta.tool_calls = Some(vec![call_chunk]);
            lead.finish_reason = None;
            lead.logprobs = choice.logprobs.take();
            push(lead, false, false);
        };
        if choice.finish_reason.is_some() {
            for call_chunk in chunks {
                emit_lead(call_chunk, &mut choice);
            }
            choice.delta.tool_calls = None;
            push(choice, false, false);
        } else {
            let last = chunks.pop().expect("non-empty");
            for call_chunk in chunks {
                emit_lead(call_chunk, &mut choice);
            }
            choice.delta.tool_calls = Some(vec![last]);
            push(choice, false, false);
        }
    }
    if let Some(usage) = usage {
        if has_beam {
            for (frame, omit, _) in &mut frames {
                if !*omit {
                    frame.usage = Some(usage.clone());
                }
            }
        } else if let Some((frame, _, _)) = frames.iter_mut().rev().find(|(_, omit, _)| !*omit) {
            frame.usage = Some(usage);
        }
    }
    frames
        .into_iter()
        .map(|(frame, _, null_usage_if_none)| {
            let null_usage = has_beam && null_usage_if_none && frame.usage.is_none();
            (frame, null_usage)
        })
        .collect()
}

/// Like [`tool_call_stream`], carrying Beam's constrained/prefix state and
/// per-choice `answer_opened` flags from the reasoning splitter.
pub fn tool_call_stream_with_beam_context<S>(
    parser: &str,
    tool_choice: Option<ChatCompletionToolChoiceOption>,
    tools: Option<Vec<ToolDefinition>>,
    uses_tool_call_structural_tag: bool,
    beam: &BeamToolContext<'_>,
    stream: S,
) -> ChunkStream
where
    S: Stream<Item = Annotated<CreateChatCompletionStreamResponse>> + Send + 'static,
{
    let tool_values = tool_definition_values(tools.as_deref());
    let constrained = beam.constrained;
    let thinking_closers = beam.thinking_closers;
    let Some(_) = tool_detector_with_prefix(
        parser,
        &tool_values,
        constrained,
        beam.prefix,
        thinking_closers,
    ) else {
        let parser = dynamo_tool_parser_name(parser).to_owned();
        return Box::pin(apply_tool_calling_jail(
            Some(parser),
            tool_choice,
            tools,
            uses_tool_call_structural_tag,
            stream,
        ));
    };
    let is_beam = parser == "beam" || parser == BEAM_JSON_ARRAY_PARSER;
    let parser = parser.to_owned();
    let prefix = beam.prefix.to_owned();
    let answer_opened = beam.answer_opened.clone();
    Box::pin(async_stream::stream! {
        let mut detectors: HashMap<u32, Box<dyn ToolDetector>> = HashMap::new();
        let mut called = HashSet::new();
        futures::pin_mut!(stream);
        while let Some(mut item) = stream.next().await {
            let is_abort = is_beam && item.event.as_deref() == Some(ABORT_FINISH_EVENT);
            let Some(mut response) = item.data.take() else {
                yield item;
                continue;
            };
            let mut splits = VecDeque::new();
            let mut tool_stream_frame = false;
            for (choice_idx, choice) in response.choices.iter_mut().enumerate() {
                if answer_opened
                    .as_deref()
                    .and_then(|flags| flags.get(choice.index as usize))
                    .is_some_and(|flag| flag.load(Ordering::Acquire))
                {
                    if is_beam
                        && choice.finish_reason.is_some()
                        && choice_has_payload(choice)
                    {
                        splits.push_back(SplitChoice {
                            choice_idx,
                            is_beam: true,
                            logprobs_standalone: false,
                            step_chunks: Vec::new(),
                            reconciled_chunks: Vec::new(),
                        });
                    }
                    continue;
                }
                let detector = detectors
                    .entry(choice.index)
                    .or_insert_with(|| {
                        tool_detector_with_prefix(
                            &parser,
                            &tool_values,
                            constrained,
                            &prefix,
                            thinking_closers,
                        )
                        .expect("checked")
                    });
                let text = match choice.delta.content.take() {
                    Some(ChatCompletionMessageContent::Text(text)) => text,
                    _ => String::new(),
                };
                let is_terminal = choice.finish_reason.is_some();
                let (normal, calls) = detector.parse_stream(&text, is_terminal && !is_abort);
                let reconciled = if is_terminal {
                    detector.reconcile_unstreamed()
                } else {
                    Vec::new()
                };
                choice.delta.content =
                    (!normal.is_empty()).then_some(ChatCompletionMessageContent::Text(normal));
                let step_chunks: Vec<_> = calls.into_iter().map(tool_call_chunk).collect();
                let reconciled_chunks: Vec<_> =
                    reconciled.into_iter().map(tool_call_chunk).collect();
                let total_chunks = step_chunks.len() + reconciled_chunks.len();
                if total_chunks > 0 {
                    called.insert(choice.index);
                }
                if !is_abort
                    && choice.finish_reason == Some(FinishReason::Stop)
                    && called.contains(&choice.index)
                    && !detector.has_incomplete_calls()
                {
                    choice.finish_reason = Some(FinishReason::ToolCalls);
                }
                let needs_split = if is_beam {
                    if total_chunks > 0 {
                        total_chunks > 1
                            || choice.delta.content.is_some()
                            || choice.logprobs.is_some()
                            || is_terminal
                            || !reconciled_chunks.is_empty()
                    } else {
                        (choice.delta.content.is_some()
                            && (is_terminal || choice.logprobs.is_some()))
                            || (is_terminal
                                && (choice.delta.reasoning_content.is_some()
                                    || choice.logprobs.is_some()))
                    }
                } else {
                    total_chunks > 1 || (is_terminal && total_chunks > 0)
                };
                if needs_split {
                    splits.push_back(SplitChoice {
                        choice_idx,
                        is_beam,
                        logprobs_standalone: is_beam,
                        step_chunks,
                        reconciled_chunks,
                    });
                } else if total_chunks > 0 {
                    let mut single = step_chunks;
                    single.extend(reconciled_chunks);
                    choice.delta.tool_calls = Some(single);
                    tool_stream_frame = true;
                } else if choice.delta.content.is_some() {
                    tool_stream_frame = true;
                }
            }
            if splits.is_empty() {
                if is_beam && !response.choices.is_empty() {
                    response.choices.retain(|c| !choice_is_empty_nonterminal(c));
                    if response.choices.is_empty() {
                        continue;
                    }
                    if response.choices.iter().all(|c| !choice_has_payload(c)) {
                        response.usage = None;
                    } else if tool_stream_frame && response.usage.is_none() && item.event.is_none()
                    {
                        item.event = Some(BEAM_NULL_USAGE_EVENT.to_owned());
                    }
                }
                item.data = Some(response);
                yield item;
            } else {
                let mut frames = expand_tool_call_frames(response, splits);
                let last = frames.pop();
                for (frame, null_usage) in frames {
                    yield Annotated {
                        data: Some(frame),
                        id: None,
                        event: null_usage.then(|| BEAM_NULL_USAGE_EVENT.to_owned()),
                        comment: None,
                        error: None,
                    };
                }
                if let Some((frame, null_usage)) = last {
                    if null_usage && item.event.is_none() {
                        item.event = Some(BEAM_NULL_USAGE_EVENT.to_owned());
                    }
                    item.data = Some(frame);
                    yield item;
                }
            }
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
    parse_tool_calls_with_beam_context(parser, text, tools, &BeamToolContext::default()).await
}

/// Like [`parse_tool_calls`], carrying Beam's constrained/prefix state.
pub async fn parse_tool_calls_with_beam_context(
    parser: &str,
    text: &str,
    tools: Option<&[ToolDefinition]>,
    beam: &BeamToolContext<'_>,
) -> Result<(Vec<ToolCallResponse>, Option<String>), String> {
    let Some(detector) = tool_detector_with_prefix(
        parser,
        &tool_definition_values(tools),
        beam.constrained,
        beam.prefix,
        beam.thinking_closers,
    ) else {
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
}
