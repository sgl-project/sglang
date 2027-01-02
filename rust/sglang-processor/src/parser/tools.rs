//! The tool schemas shared by output parsing and constrained generation.

use std::collections::{HashMap, HashSet};
use std::pin::Pin;
use std::sync::Arc;

use dynamo_parsers::parsers::get_tool_parser_map;
use dynamo_parsers::tool_calling::jail::{Annotated, apply_tool_calling_jail};
use dynamo_parsers::{
    CalledFunction, StructuralTagBuilder, StructuralTagSchemaMode, ToolCallFormatBuildContext,
    ToolCallResponse, ToolCallType, ToolChoice, ToolDefinition, TriggeredTagsConfig,
    try_tool_call_parse_aggregate_finalize,
};
use dynamo_parsers_v2::{Tool, ToolParseResult};
use dynamo_protocols::types::{
    ChatChoiceStream, ChatCompletionMessageContent, ChatCompletionMessageToolCallChunk,
    ChatCompletionRequestMessage, ChatCompletionStreamResponseDelta, ChatCompletionTool,
    ChatCompletionToolChoiceOption, CreateChatCompletionStreamResponse, FinishReason,
    FunctionCallStream, FunctionObject, FunctionType, Role,
};
use futures::{Stream, StreamExt};
use serde_json::Value;

use crate::ProcessorError;
use crate::output::{ToolConstraint, tool_call_array_schema, tool_call_item_schema};
use crate::tool_call::v2::{
    V2CallStream, V2Parser, dynamo_tool_parser_name, filters_undeclared_tools,
    post_tool_terminal_markers, v2_family,
};
use crate::tool_call::{
    ToolDetector, native_tool_detector, supports_native_tool_parser, tool_call_id,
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
            let parameters = tool
                .parameters
                .clone()
                .unwrap_or_else(|| serde_json::json!({"type": "object", "properties": {}}));
            tool_call_item_schema(&tool.name, parameters)
        })
        .collect::<Vec<_>>();
    let items = if schemas.len() == 1 {
        schemas.into_iter().next().expect("one schema")
    } else {
        serde_json::json!({"type": "object", "anyOf": schemas})
    };
    let schema = tool_call_array_schema(items, parallel_tool_calls);
    Ok(Some(ToolConstraint::JsonSchema(schema.to_string())))
}

type ChunkStream =
    Pin<Box<dyn Stream<Item = Annotated<CreateChatCompletionStreamResponse>> + Send>>;

/// The tools as the request lists them, which SGLang's detectors read.
fn tool_values(tools: Option<&[ToolDefinition]>) -> Arc<[Value]> {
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

/// The request's choice and the wire format selected by tool_constraint.
#[derive(Default)]
pub struct ToolCallOptions {
    pub choice: Option<ChatCompletionToolChoiceOption>,
    pub uses_structural_tag: bool,
}

impl ToolCallOptions {
    fn guided(&self) -> bool {
        !self.uses_structural_tag
            && matches!(
                self.choice,
                Some(
                    ChatCompletionToolChoiceOption::Required
                        | ChatCompletionToolChoiceOption::Named(_)
                )
            )
    }

    /// Unless the prompt opened reasoning, the grammar is active at token zero.
    /// In particular, MiniMax's implicit <think> must not swallow the JSON array.
    /// Without a tool parser, `tool_constraint` built no grammar for a forced
    /// choice, so the output is unconstrained and the split must stay on.
    pub fn reasoning_parser<T>(
        &self,
        name: Option<T>,
        tool_parser: Option<&str>,
        force_reasoning: Option<bool>,
    ) -> Option<T> {
        name.filter(|_| tool_parser.is_none() || !self.guided() || force_reasoning == Some(true))
    }

    fn family(&self, parser: &str) -> Option<&'static str> {
        // Guided decoding uses the same JSON envelopes for every family.
        if self.guided() {
            Some("hermes")
        } else {
            v2_family(parser)
        }
    }

    fn accepts(&self, family: &str, name: &str, tools: &[Tool]) -> bool {
        if let Some(ChatCompletionToolChoiceOption::Named(choice)) = &self.choice {
            return name == choice.function.name;
        }
        // Drop undeclared calls before numbering.
        if (filters_undeclared_tools(family) && !tools.is_empty())
            || matches!(self.choice, Some(ChatCompletionToolChoiceOption::Required))
        {
            return tools.iter().any(|tool| tool.name == name);
        }
        true
    }
}

fn v2_tools(tools: impl Iterator<Item = ToolDefinition>) -> Vec<Tool> {
    tools
        .map(|tool| Tool {
            name: tool.name,
            description: None,
            parameters: tool.parameters.unwrap_or_default(),
            strict: tool.strict,
        })
        .collect()
}

struct ToolStream {
    scanner: V2CallStream,
}

impl ToolStream {
    fn push(
        &mut self,
        family: &str,
        markers: &'static [&'static str],
        options: &ToolCallOptions,
        tools: &[Tool],
        mut choice: ChatChoiceStream,
        out: &mut Vec<ChatChoiceStream>,
    ) {
        let text = match choice.delta.content.take() {
            Some(ChatCompletionMessageContent::Text(text)) => text,
            _ => String::new(),
        };
        let finish = choice.finish_reason.take();
        let start = out.len();
        // The first frame owns the input chunk's metadata, even when a call splits it.
        let mut emit = |content, calls| {
            let mut delta = std::mem::replace(&mut choice.delta, chat_delta(None, None, None));
            delta.content = Some(ChatCompletionMessageContent::Text(content));
            delta.tool_calls = calls;
            out.push(ChatChoiceStream {
                index: choice.index,
                delta,
                logprobs: choice.logprobs.take(),
                token_ids: choice.token_ids.take(),
                finish_reason: None,
            });
        };
        let normal = self.scanner.push(
            &text,
            finish.is_some(),
            markers,
            |name| options.accepts(family, name, tools),
            |prose, call| {
                if !prose.is_empty() {
                    emit(prose, None);
                }
                let chunk = ChatCompletionMessageToolCallChunk {
                    index: call.index,
                    id: Some(call.id.unwrap_or_else(tool_call_id)),
                    r#type: Some(FunctionType::Function),
                    function: Some(FunctionCallStream {
                        name: Some(call.name),
                        arguments: Some(call.arguments),
                    }),
                    custom: None,
                };
                emit(String::new(), Some(vec![chunk]));
            },
        );
        if !normal.is_empty()
            || choice.delta.role.is_some()
            || choice.delta.reasoning_content.is_some()
            || choice.delta.refusal.is_some()
            || choice.logprobs.is_some()
            || choice.token_ids.is_some()
            || (finish.is_some() && out.len() == start)
        {
            choice.delta.content =
                (!normal.is_empty()).then_some(ChatCompletionMessageContent::Text(normal));
            out.push(choice);
        }
        if let Some(reason) = finish {
            out.last_mut().expect("terminal frame").finish_reason = Some(match reason {
                FinishReason::Stop if self.scanner.emitted() != 0 => FinishReason::ToolCalls,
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
    if matches!(tool_choice, Some(ChatCompletionToolChoiceOption::None)) {
        return Box::pin(stream);
    }
    let options = ToolCallOptions {
        choice: tool_choice,
        uses_structural_tag: uses_tool_call_structural_tag,
    };
    if let Some(family) = options.family(parser) {
        let markers = post_tool_terminal_markers(Some(parser));
        let schemas = v2_tools(tools.into_iter().flatten());
        let mut choices = HashMap::new();
        return Box::pin(stream.flat_map(move |mut item| {
            let Some(response) = item.data.as_mut().filter(|r| !r.choices.is_empty()) else {
                return futures::stream::iter(vec![item]);
            };
            let mut push = |choice: ChatChoiceStream, emitted: &mut Vec<ChatChoiceStream>| {
                let state = choices.entry(choice.index).or_insert_with(|| ToolStream {
                    scanner: V2CallStream::new(family, &schemas, options.guided())
                        .expect("registered text parser"),
                });
                state.push(family, markers, &options, &schemas, choice, emitted);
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
    if !supports_native_tool_parser(parser) {
        let parser = dynamo_tool_parser_name(parser).to_owned();
        return Box::pin(apply_tool_calling_jail(
            Some(parser),
            options.choice,
            tools,
            uses_tool_call_structural_tag,
            stream,
        ));
    }
    let tool_values = if parser == "kimi_k3" {
        Arc::from([])
    } else {
        tool_values(tools.as_deref())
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
                .or_insert_with(|| native_tool_detector(&parser, &tool_values).expect("checked"));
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
    ToolCallOptions::default()
        .parse_tool_calls(parser, text, tools)
        .await
}

impl ToolCallOptions {
    /// Parse a complete output using the same constraint and scanner as streaming.
    pub async fn parse_tool_calls(
        &self,
        parser: &str,
        text: &str,
        tools: Option<&[ToolDefinition]>,
    ) -> Result<(Vec<ToolCallResponse>, Option<String>), String> {
        if matches!(self.choice, Some(ChatCompletionToolChoiceOption::None)) {
            return Ok((Vec::new(), Some(text.to_owned())));
        }
        if let Some(family) = self.family(parser) {
            let schemas = v2_tools(tools.into_iter().flatten().cloned());
            let markers = post_tool_terminal_markers(Some(parser));
            let mut parser =
                V2Parser::new(family, &schemas, self.guided()).map_err(|e| e.to_string())?;
            let events = parser
                .parse(Some(text), markers)
                .map_err(|e| e.to_string())?;
            let tail = parser.parse(None, markers).map_err(|e| e.to_string())?;
            let result =
                ToolParseResult::from_deltas(events.chain(tail).collect()).coalesce_calls();
            let calls = result
                .calls
                .into_iter()
                .filter_map(|call| {
                    let name = call.name?;
                    self.accepts(family, &name, &schemas)
                        .then(|| ToolCallResponse {
                            id: parser.id(call.tool_index),
                            tp: ToolCallType::Function,
                            function: CalledFunction {
                                name,
                                arguments: call.arguments,
                            },
                        })
                })
                .collect();
            return Ok((calls, Some(result.normal_text)));
        }
        if !supports_native_tool_parser(parser) {
            let parser = dynamo_tool_parser_name(parser);
            return try_tool_call_parse_aggregate_finalize(text, Some(parser), tools)
                .await
                .map_err(|error| error.to_string());
        }
        let values = if parser == "kimi_k3" {
            Arc::from([])
        } else {
            tool_values(tools)
        };
        let detector = native_tool_detector(parser, &values).expect("checked");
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
}

#[allow(deprecated)]
fn chat_delta(
    content: Option<String>,
    role: Option<Role>,
    reasoning_content: Option<String>,
) -> ChatCompletionStreamResponseDelta {
    ChatCompletionStreamResponseDelta {
        content: content.map(ChatCompletionMessageContent::Text),
        function_call: None,
        tool_calls: None,
        role,
        refusal: None,
        reasoning_content,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn annotated_choices(
        choices: Vec<ChatChoiceStream>,
    ) -> Annotated<CreateChatCompletionStreamResponse> {
        Annotated {
            data: Some(CreateChatCompletionStreamResponse {
                id: String::new(),
                choices,
                created: 0,
                model: String::new(),
                service_tier: None,
                system_fingerprint: None,
                object: String::new(),
                usage: None,
            }),
            id: None,
            event: None,
            comment: None,
            error: None,
        }
    }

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
    fn guided_reasoning_gate_needs_a_tool_parser() {
        let guided = ToolCallOptions {
            choice: Some(ChatCompletionToolChoiceOption::Required),
            uses_structural_tag: false,
        };
        assert_eq!(
            guided.reasoning_parser(Some("minimax"), None, None),
            Some("minimax")
        );
        assert_eq!(
            guided.reasoning_parser(Some("minimax"), Some("minimax-m2"), None),
            None
        );
        assert_eq!(
            guided.reasoning_parser(Some("minimax"), Some("minimax-m2"), Some(true)),
            Some("minimax")
        );
        assert_eq!(
            ToolCallOptions::default().reasoning_parser(Some("minimax"), Some("minimax-m2"), None),
            Some("minimax")
        );
    }

    #[test]
    fn tool_parser_aliases() {
        assert_eq!(dynamo_tool_parser_name("llama3"), "llama3_json");
        assert_eq!(dynamo_tool_parser_name("qwen"), "qwen25");
        assert_eq!(dynamo_tool_parser_name("glm"), "glm47");
        assert_eq!(dynamo_tool_parser_name("inkling2"), "inkling");
        assert_eq!(dynamo_tool_parser_name("deepseekv4"), "deepseekv4");
    }

    fn stream_chunks(
        parser: &str,
        choice: Option<ChatCompletionToolChoiceOption>,
        tools: Vec<ToolDefinition>,
        uses_structural_tag: bool,
        chunks: &[&str],
    ) -> Vec<ChatChoiceStream> {
        let input = chunks
            .iter()
            .enumerate()
            .map(|(i, text)| {
                annotated_choices(vec![ChatChoiceStream {
                    index: 0,
                    delta: chat_delta(Some((*text).into()), None, None),
                    finish_reason: (i + 1 == chunks.len()).then_some(FinishReason::Stop),
                    logprobs: None,
                    token_ids: None,
                }])
            })
            .collect::<Vec<_>>();
        let stream = tool_call_stream(
            parser,
            choice,
            Some(tools),
            uses_structural_tag,
            futures::stream::iter(input),
        );
        futures::executor::block_on(
            stream
                .map(|item| item.data.unwrap().choices.remove(0))
                .collect(),
        )
    }

    fn stream_weather(parser: &str, chunks: &[&str]) -> Vec<ChatChoiceStream> {
        stream_chunks(
            parser,
            None,
            vec![tool("get_weather", false)],
            false,
            chunks,
        )
    }

    #[test]
    fn forced_tools_use_the_sampled_format_in_both_modes() {
        use serde_json::json;
        let tools = [tool("weather", false)];
        let array = r#"[{"name":"weather","parameters":{"city":"Paris"}}]"#;
        let native = "<tool_call>weather\n<arg_key>city</arg_key>\n<arg_value>Paris</arg_value>\n</tool_call>";
        let named = json!({"type":"function","function":{"name":"weather"}});
        for (parser, text) in [("minimax-m2", array), ("glm47", native)] {
            for choice in [json!("required"), named.clone()] {
                let choice: Option<ChatCompletionToolChoiceOption> =
                    Some(serde_json::from_value(choice).unwrap());
                let options = ToolCallOptions {
                    choice: choice.clone(),
                    uses_structural_tag: parser == "glm47",
                };
                let (calls, normal) = futures::executor::block_on(options.parse_tool_calls(
                    parser,
                    text,
                    Some(&tools),
                ))
                .unwrap();
                assert_eq!(normal.unwrap_or_default(), "");
                let call = &calls[0].function;
                assert_eq!(
                    (calls.len(), call.name.as_str(), call.arguments.as_str()),
                    (1, "weather", r#"{"city":"Paris"}"#)
                );
                let (a, b) = text.split_at(text.len() / 2);
                let frames = stream_chunks(
                    parser,
                    choice,
                    tools.to_vec(),
                    options.uses_structural_tag,
                    &[a, b],
                );
                assert_eq!(
                    (frames.len(), frames[0].finish_reason),
                    (1, Some(FinishReason::ToolCalls))
                );
                let delta = &frames[0].delta.tool_calls.as_ref().unwrap()[0];
                let function = delta.function.as_ref().unwrap();
                assert!(delta.id.is_some());
                assert_eq!(
                    (function.name.as_ref(), function.arguments.as_ref()),
                    (Some(&call.name), Some(&call.arguments))
                );
            }
        }
    }

    #[test]
    fn recovered_qwen_call_keeps_prose_in_order_and_drops_the_terminal_marker() {
        let call = "<tool_call>\n{\"name\":\"get_weather\",\"arguments\":{}}";
        let frames = stream_weather("qwen", &[&format!("Before {call} After")]);
        assert_eq!(frames.len(), 3);
        let text = |s: &str| Some(ChatCompletionMessageContent::Text(s.into()));
        assert_eq!(frames[0].delta.content, text("Before "));
        assert!(frames[1].delta.tool_calls.is_some());
        assert_eq!(frames[2].delta.content, text(" After"));

        let text = format!("{call}<|im_end|>");
        let frames = stream_weather("qwen", &[&text]);
        assert_eq!(frames.len(), 1);
        assert!(frames[0].delta.tool_calls.is_some());
        let (_, normal) =
            futures::executor::block_on(parse_tool_calls("qwen", &text, None)).unwrap();
        assert_eq!(normal.as_deref(), Some(""));
    }

    #[test]
    fn qwen_post_call_marker_preserves_held_text_and_finish() {
        let call = r#"<tool_call>{"name":"get_weather","arguments":{}}</tool_call>"#;
        for (tail, expected) in [("<|im_end|>", "<"), ("foo>", "<foo>")] {
            let frames = stream_weather("qwen", &[call, "after<", tail]);
            let text = |s: &str| Some(ChatCompletionMessageContent::Text(s.into()));
            assert_eq!(frames.len(), 3);
            assert!(frames[0].delta.tool_calls.is_some());
            assert_eq!(frames[1].delta.content, text("after"));
            assert_eq!(frames[2].delta.content, text(expected));
            assert_eq!(frames[2].finish_reason, Some(FinishReason::ToolCalls));
        }
    }

    #[test]
    fn undeclared_hermes_calls_do_not_take_a_wire_index() {
        let unknown = r#"<tool_call>{"name":"other","arguments":{}}</tool_call>"#;
        let known = r#"<tool_call>{"name":"get_weather","arguments":{}}</tool_call>"#;
        for parser in ["qwen", "qwen25", "hermes"] {
            let tools = [tool("get_weather", false)];
            let (calls, normal) =
                futures::executor::block_on(parse_tool_calls(parser, unknown, Some(&tools)))
                    .unwrap();
            assert!(calls.is_empty());
            assert_eq!(normal.as_deref(), Some(""));
            let frames = stream_weather(parser, &[unknown, known]);
            assert_eq!(frames.len(), 1);
            let calls = frames[0].delta.tool_calls.as_ref().unwrap();
            assert_eq!(calls[0].index, 0);
            assert_eq!(
                calls[0].function.as_ref().unwrap().name.as_deref(),
                Some("get_weather")
            );
        }
    }

    #[test]
    fn minimax_m2_cli_name_streams_split_tool_calls() {
        let parser = "minimax-m2";
        let tools = [tool("get_weather", false)];
        tool_constraint(Some(parser), &ToolChoice::Auto, &tools, None).unwrap();
        assert_eq!(v2_family(parser), Some("minimax_m2"));

        let frames = stream_weather(
            parser,
            &[
                r#"<minimax:tool_call><invoke name="get_weather"><parameter name="city">Pa"#,
                "ris</parameter></invoke></minimax:tool_call>",
            ],
        );
        let choice = &frames[0];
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
