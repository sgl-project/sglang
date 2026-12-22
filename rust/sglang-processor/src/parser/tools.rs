//! The tool schemas shared by output parsing and constrained generation.

use std::collections::{HashMap, HashSet};
use std::pin::Pin;

use dynamo_parsers::parsers::get_tool_parser_map;
use dynamo_parsers::tool_calling::jail::{Annotated, apply_tool_calling_jail};
use dynamo_parsers::{
    CalledFunction, StructuralTagBuilder, StructuralTagSchemaMode, ToolCallFormatBuildContext,
    ToolCallResponse, ToolCallType, ToolChoice, ToolDefinition, TriggeredTagsConfig,
    try_tool_call_parse_aggregate_finalize,
};
use dynamo_parsers_v2::tool_calling::traits::Result as ParseResult;
use dynamo_parsers_v2::{self as v2, Tool, ToolParseResult, ToolParser, UnifiedParserExt};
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
use crate::tool_call::{ToolDetector, tool_call_id, tool_detector};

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
        "minimax-m2" => "minimax_m2",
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

/// The tools as the request lists them, which SGLang's detectors read.
fn tool_values(tools: Option<&[ToolDefinition]>) -> Vec<Value> {
    tools
        .into_iter()
        .flatten()
        .map(|tool| {
            serde_json::json!({
                "type": "function",
                "function": {"name": tool.name, "parameters": tool.parameters},
            })
        })
        .collect()
}

// V2's tool-only API takes decoded text, after the independent reasoning split.
// Harmony needs V1's channel handoff. The Python ports keep their own wire format.
fn v2_family(parser: &str) -> Option<&'static str> {
    match dynamo_tool_parser_name(parser) {
        "glm47" => Some("glm47"),
        "deepseek_v4" | "deepseek-v4" | "deepseekv4" => Some("deepseek_v4"),
        "minimax_m2" => Some("minimax_m2"),
        "minimax_m3" | "minimax-m3" | "minimax_m3_nom" | "minimax-m3-nom" => Some("minimax_m3"),
        "gemma4" | "gemma-4" => Some("gemma4"),
        "kimi_k2" => Some("kimi_k2"),
        _ => None,
    }
}

// V2's M3 tool parser also consumes <mm:think>. Only the reasoning splitter
// owns those delimiters, so start the same scanner in response mode.
struct MiniMaxM3(Box<dyn v2::UnifiedParser>);

impl ToolParser for MiniMaxM3 {
    fn create(tools: &[Tool]) -> ParseResult<Box<dyn ToolParser>> {
        let mut parser = v2::create_unified_parser_for_family("minimax_m3", tools)?;
        parser.initialize_request(v2::UnifiedParserInit {
            starting_state: v2::UnifiedParserStartingState::Response,
            ..Default::default()
        })?;
        Ok(Box::new(Self(parser)))
    }

    fn push(&mut self, chunk: &str) -> ParseResult<ToolParseResult> {
        Ok(ToolParseResult::from_deltas(self.0.push(chunk)?))
    }

    fn finish(&mut self) -> ParseResult<ToolParseResult> {
        Ok(ToolParseResult::from_deltas(self.0.finish()?.events))
    }
}

struct ToolStream {
    parser: Box<dyn ToolParser>,
    pending: Option<(usize, FunctionCallStream)>,
    emitted: u32,
}

impl ToolStream {
    fn push(
        &mut self,
        family: &str,
        mut choice: ChatChoiceStream,
        out: &mut Vec<ChatChoiceStream>,
    ) {
        let text = match choice.delta.content.take() {
            Some(ChatCompletionMessageContent::Text(text)) => text,
            _ => String::new(),
        };
        let finish = choice.finish_reason.take();
        let start = out.len();
        let mut normal = String::new();
        // Every supported closing marker ends in '>'. Advance up to each possible
        // boundary so V2 cannot coalesce text before and after a call.
        for part in text
            .split_inclusive('>')
            .map(Some)
            .chain(finish.map(|_| None))
        {
            let result = match part {
                Some(part) => self.parser.push(part),
                None => self.parser.finish(),
            }
            .unwrap_or_else(|error| {
                tracing::warn!(%error, "tool call parsing failed");
                ToolParseResult::default()
            });
            if normal.is_empty() {
                normal = result.normal_text;
            } else {
                normal.push_str(&result.normal_text);
            }
            for delta in result.calls {
                let index = delta.tool_index;
                // These scanners advance monotonically. A new index abandons the previous call.
                if self.pending.as_ref().is_some_and(|(i, _)| *i != index) {
                    self.pending = None;
                }
                let (_, function) = self
                    .pending
                    .get_or_insert_with(|| (index, FunctionCallStream::default()));
                if delta.name.is_some() {
                    function.name = delta.name;
                }
                if let Some(args) = &mut function.arguments {
                    args.push_str(&delta.arguments);
                } else {
                    function.arguments = Some(delta.arguments);
                }
                if !delta.complete {
                    continue;
                }
                if !normal.is_empty() {
                    choice.delta.content = Some(ChatCompletionMessageContent::Text(
                        std::mem::take(&mut normal),
                    ));
                    out.push(choice.clone());
                    choice.logprobs = None;
                }
                let id = self
                    .parser
                    .tool_call_id(index)
                    .map(str::to_owned)
                    .unwrap_or_else(|| match family {
                        "glm47" => uuid::Uuid::new_v4().to_string(),
                        "deepseek_v4" => tool_call_id(),
                        _ => format!("call-{}", uuid::Uuid::new_v4()),
                    });
                // Abandoned provisional calls reserve a V2 index but never reach the wire.
                let call = ChatCompletionMessageToolCallChunk {
                    index: self.emitted,
                    id: Some(id),
                    r#type: Some(FunctionType::Function),
                    function: self.pending.take().map(|(_, call)| call),
                    custom: None,
                };
                let mut frame = choice.clone();
                frame.delta.content = Some(ChatCompletionMessageContent::Text(String::new()));
                frame.delta.tool_calls = Some(vec![call]);
                out.push(frame);
                choice.logprobs = None;
                self.emitted += 1;
            }
        }
        // GLM may flush held prose with a standalone marker. Restore the frame
        // boundary so the processor can filter the marker without losing prose.
        if self.emitted != 0
            && normal.len() > text.len()
            && post_tool_terminal_markers(Some(family)).contains(&text.trim())
            && let Some(prefix) = normal.strip_suffix(&text)
        {
            choice.delta.content = Some(ChatCompletionMessageContent::Text(prefix.to_owned()));
            out.push(choice.clone());
            choice.logprobs = None;
            normal = text;
        }
        if !normal.is_empty()
            || choice.delta.role.is_some()
            || choice.delta.reasoning_content.is_some()
            || choice.logprobs.is_some()
            || (finish.is_some() && out.len() == start)
        {
            choice.delta.content =
                (!normal.is_empty()).then_some(ChatCompletionMessageContent::Text(normal));
            out.push(choice);
        }
        if let Some(reason) = finish {
            out.last_mut().expect("terminal frame").finish_reason = Some(match reason {
                FinishReason::Stop if self.emitted != 0 => FinishReason::ToolCalls,
                other => other,
            });
        }
    }
}

/// Parse tool calls out of OpenAI stream chunks, keeping state per choice.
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
    // The jail enforces named choices and parses guided JSON arrays.
    let family = v2_family(parser).filter(|_| {
        matches!(
            tool_choice,
            None | Some(ChatCompletionToolChoiceOption::Auto)
        )
    });
    if let Some(family) = family {
        let schemas = tools
            .into_iter()
            .flatten()
            .map(|tool| Tool {
                name: tool.name,
                description: None,
                parameters: tool.parameters.unwrap_or_default(),
                strict: tool.strict,
            })
            .collect::<Vec<_>>();
        let mut choices = HashMap::new();
        return Box::pin(stream.flat_map(move |mut item| {
            let Some(response) = item.data.as_mut().filter(|r| !r.choices.is_empty()) else {
                return futures::stream::iter(vec![item]);
            };
            let mut push = |choice: ChatChoiceStream, emitted: &mut Vec<ChatChoiceStream>| {
                let state = choices.entry(choice.index).or_insert_with(|| ToolStream {
                    parser: if family == "minimax_m3" {
                        MiniMaxM3::create(&schemas)
                    } else {
                        v2::create_tool_parser_for_family(family, &schemas)
                    }
                    .expect("registered text parser"),
                    pending: None,
                    emitted: 0,
                });
                state.push(family, choice, emitted);
            };
            if response.choices.len() == 1 {
                let choice = response.choices.pop().unwrap();
                push(choice, &mut response.choices);
                if response.choices.len() == 1
                    || (response.choices.is_empty() && response.usage.is_some())
                {
                    return futures::stream::iter(vec![item]);
                }
                if response.choices.is_empty() {
                    return futures::stream::iter(Vec::new());
                }
            } else {
                for choice in std::mem::take(&mut response.choices) {
                    push(choice, &mut response.choices);
                }
            }
            let mut emitted = std::mem::take(&mut response.choices);
            // Keep content, calls and following prose on separate wire frames.
            let mut frames = Vec::with_capacity(emitted.len());
            let last = emitted.pop();
            for choice in emitted {
                let mut frame = item.clone();
                let response = frame.data.as_mut().expect("choice response");
                response.choices.push(choice);
                response.usage = None;
                frames.push(frame);
            }
            if let Some(choice) = last {
                item.data
                    .as_mut()
                    .expect("choice response")
                    .choices
                    .push(choice);
                frames.push(item);
            } else if item.data.as_ref().is_some_and(|r| r.usage.is_some()) {
                frames.push(item);
            }
            futures::stream::iter(frames)
        }));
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

    let mut detectors: HashMap<u32, Box<dyn ToolDetector>> = HashMap::new();
    let mut called = HashSet::new();
    Box::pin(stream.map(move |mut item| {
        for choice in item
            .data
            .iter_mut()
            .flat_map(|chunk| chunk.choices.iter_mut())
        {
            let detector = detectors
                .entry(choice.index)
                .or_insert_with(|| tool_detector(&parser, &tool_values).expect("checked"));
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
            if choice.finish_reason == Some(FinishReason::Stop) && called.contains(&choice.index) {
                choice.finish_reason = Some(FinishReason::ToolCalls);
            }
        }
        item
    }))
}

/// Parse a whole output's tool calls into `(calls, normal_text)`.
pub async fn parse_tool_calls(
    parser: &str,
    text: &str,
    tools: Option<&[ToolDefinition]>,
) -> Result<(Vec<ToolCallResponse>, Option<String>), String> {
    // V1 aggregate recovery keeps only the prefix before a call, whereas V2's
    // parse_complete also returns trailing prose and extra MiniMax blocks.
    let Some(detector) = tool_detector(parser, &tool_values(tools)) else {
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
    fn minimax_m2_cli_name_streams_split_tool_calls() {
        use crate::parser::{annotated_choices, chat_delta};

        let parser = "minimax-m2";
        let tools = vec![tool("get_weather", false)];
        tool_constraint(Some(parser), &ToolChoice::Auto, &tools, None).unwrap();
        assert_eq!(v2_family(parser), Some("minimax_m2"));

        let input = futures::stream::iter([
            r#"<minimax:tool_call><invoke name="get_weather"><parameter name="city">Pa"#,
            "ris</parameter></invoke></minimax:tool_call>",
        ])
        .map(|text| {
            annotated_choices(vec![ChatChoiceStream {
                index: 0,
                delta: chat_delta(Some(text.into()), None, None),
                finish_reason: None,
                logprobs: None,
                token_ids: None,
            }])
        });
        let mut output = tool_call_stream(parser, None, Some(tools), false, input);
        let frame = futures::executor::block_on(output.next()).unwrap();
        let choice = &frame.data.unwrap().choices[0];
        let calls = choice.delta.tool_calls.as_ref().unwrap();
        assert_eq!(calls.len(), 1);
        let function = calls[0].function.as_ref().unwrap();
        assert_eq!(function.name.as_deref(), Some("get_weather"));
        assert_eq!(function.arguments.as_deref(), Some(r#"{"city":"Paris"}"#));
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
