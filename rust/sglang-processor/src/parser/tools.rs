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
        "inkling2" => "inkling",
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
    // Inkling2Detector shares Inkling's wire format but opts out of non-strict auto tags.
    if parser == "inkling2"
        && *tool_choice == ToolChoice::Auto
        && !tools.iter().any(|tool| tool.strict.unwrap_or(false))
    {
        return Ok(None);
    }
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

// Split a mixed delta without repeating the role, logprobs or terminal metadata.
fn take_delta(
    template: &Annotated<CreateChatCompletionStreamResponse>,
    previous: &[ChatChoiceStream],
    choice: &mut ChatChoiceStream,
) -> Annotated<CreateChatCompletionStreamResponse> {
    let mut frame = template.clone();
    let data = frame.data.as_mut().unwrap();
    data.usage = None;
    data.choices.extend_from_slice(previous);
    data.choices.push(ChatChoiceStream {
        index: choice.index,
        token_ids: choice.token_ids.take(),
        logprobs: choice.logprobs.take(),
        delta: std::mem::replace(&mut choice.delta, super::chat_delta(None, None, None, None)),
        finish_reason: None,
    });
    frame
}

// Dynamo reads `;` between Llama objects only while they share a buffer. Once
// it emits the first object, the next one needs its own opening marker.
#[derive(Default)]
struct LlamaFraming {
    active: bool,
    depth: usize,
    quoted: bool,
    escaped: bool,
    after_call: bool,
}

impl LlamaFraming {
    fn frame(&mut self, text: &mut String) -> Option<String> {
        const OPEN: &str = "<|python_tag|>";
        let mut pos = 0;
        while pos < text.len() {
            if !self.active {
                pos += text[pos..].find(OPEN)? + OPEN.len();
                self.active = true;
                continue;
            }
            let byte = text.as_bytes()[pos];
            if self.quoted {
                if self.escaped {
                    self.escaped = false;
                } else if byte == b'\\' {
                    self.escaped = true;
                } else if byte == b'"' {
                    self.quoted = false;
                }
            } else if self.after_call {
                if byte == b';' {
                    text.replace_range(pos..=pos, OPEN);
                    pos += OPEN.len();
                    self.after_call = false;
                    continue;
                }
                if !byte.is_ascii_whitespace() {
                    self.active = false;
                    self.after_call = false;
                    if pos > 0 {
                        return Some(text.split_off(pos));
                    }
                    continue;
                }
            } else {
                match byte {
                    b'"' => self.quoted = true,
                    b'{' | b'[' => self.depth += 1,
                    b'}' | b']' if self.depth > 0 => {
                        self.depth -= 1;
                        self.after_call = self.depth == 0;
                    }
                    _ => {}
                }
            }
            pos += 1;
        }
        None
    }
}

fn frame_llama(stream: ChunkStream) -> ChunkStream {
    Box::pin(async_stream::stream! {
        let mut states = HashMap::<u32, LlamaFraming>::new();
        let mut stream = stream;
        while let Some(mut item) = stream.next().await {
            if let Some(data) = item.data.as_mut() {
                let mut choices = std::mem::take(&mut data.choices);
                let mut sent = 0;
                for index in 0..choices.len() {
                    let (previous, rest) = choices.split_at_mut(index);
                    let choice = &mut rest[0];
                    let state = states.entry(choice.index).or_default();
                    while let Some(ChatCompletionMessageContent::Text(text)) = &mut choice.delta.content {
                        let Some(tail) = state.frame(text) else { break };
                        yield take_delta(&item, &previous[sent..], choice);
                        sent = index;
                        choice.delta.content = Some(ChatCompletionMessageContent::Text(tail));
                    }
                }
                choices.drain(..sent);
                item.data.as_mut().unwrap().choices = choices;
            }
            yield item;
        }
    })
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
    let tool_values = tool_values(tools.as_deref());
    let Some(_) = tool_detector(parser, &tool_values) else {
        let parser = dynamo_tool_parser_name(parser).to_owned();
        let stream: ChunkStream = Box::pin(stream);
        let stream = if parser == "llama3_json" {
            frame_llama(stream)
        } else {
            stream
        };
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
            let Some(response) = item.data.as_mut() else {
                yield item;
                continue;
            };
            let mut choices = std::mem::take(&mut response.choices);
            let mut sent = 0;
            for index in 0..choices.len() {
                let (previous, rest) = choices.split_at_mut(index);
                let choice = &mut rest[0];
                let detector = detectors
                    .entry(choice.index)
                    .or_insert_with(|| tool_detector(&parser, &tool_values).expect("checked"));
                let text = match choice.delta.content.take() {
                    Some(ChatCompletionMessageContent::Text(text)) => text,
                    _ => String::new(),
                };
                let mut segments = detector
                    .parse_stream(&text, choice.finish_reason.is_some())
                    .into_iter()
                    .peekable();
                while let Some((normal, calls)) = segments.next() {
                    choice.delta.content = (!normal.is_empty())
                        .then_some(ChatCompletionMessageContent::Text(normal));
                    if !calls.is_empty() {
                        if choice.delta.content.is_some() {
                            yield take_delta(&item, &previous[sent..], choice);
                            sent = index;
                        }
                        called.insert(choice.index);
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
                    if segments.peek().is_some() {
                        yield take_delta(&item, &previous[sent..], choice);
                        sent = index;
                    }
                }
                if choice.finish_reason == Some(FinishReason::Stop) && called.contains(&choice.index) {
                    choice.finish_reason = Some(FinishReason::ToolCalls);
                }
            }
            choices.drain(..sent);
            item.data.as_mut().unwrap().choices = choices;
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
        assert_eq!(dynamo_tool_parser_name("inkling2"), "inkling");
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
    fn inkling2_auto_only_constrains_strict_tools() {
        let auto = |parser, strict| {
            tool_constraint(
                Some(parser),
                &ToolChoice::Auto,
                &[tool("weather", strict)],
                None,
            )
            .unwrap()
        };
        assert_eq!(auto("inkling2", false), None);
        assert!(matches!(
            auto("inkling2", true),
            Some(ToolConstraint::StructuralTag(_))
        ));
        assert!(matches!(
            auto("inkling", false),
            Some(ToolConstraint::StructuralTag(_))
        ));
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
