//! Request-scoped OpenAI chat output interpretation.
//!
//! The processor owns parser selection and mutable reasoning/tool state. Its
//! input is decoded engine output; its output is typed chat semantics.
//! Submission, cancellation, and scheduler transport remain host
//! responsibilities. HTTP and future gRPC adapters consume these semantic
//! events without reimplementing parser behavior.

use std::pin::Pin;

use dynamo_parsers::ToolDefinition;
use dynamo_parsers::tool_calling::jail::Annotated;
use dynamo_protocols::types::{
    ChatChoiceLogprobs, ChatChoiceStream, ChatCompletionMessageContent,
    ChatCompletionStreamResponseDelta, ChatCompletionToolChoiceOption,
    CreateChatCompletionStreamResponse, FinishReason, Role,
};
use futures::{Stream, StreamExt, stream};
use serde::Serialize;
use serde::de::DeserializeOwned;

use crate::ProcessorError;
use crate::think::ReasoningOptions;

mod reasoning;
mod tools;

pub use self::reasoning::{
    GEMMA4_REASONING_START, ReasoningStreamSplitter, split_reasoning, validate_reasoning_parser,
};
pub use self::tools::{
    ToolCallOptions, ToolConstraint, chat_tool_definitions, dynamo_tool_choice,
    dynamo_tool_parser_name, parse_tool_calls, tool_call_stream, tool_constraint,
};
use self::tools::{post_tool_terminal_markers, tool_call_delta};

/// Engine-neutral terminal reason understood by chat response processing.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChatFinishReason {
    Stop,
    Length,
    ContentFilter,
    ToolCalls,
}

/// One decoded engine update after host-specific egress conversion.
pub struct DecodedChatEvent {
    pub choice: usize,
    pub text: String,
    pub token_ids: Vec<i32>,
    pub finish_reason: Option<ChatFinishReason>,
    pub logprobs: Option<ChatChoiceLogprobs>,
    pub prompt_tokens: u32,
    pub completion_tokens: u64,
}

/// One semantic tool-call delta, independent of HTTP or gRPC framing.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChatToolCallDelta {
    pub index: u32,
    pub id: Option<String>,
    pub name: Option<String>,
    pub arguments: Option<String>,
}

/// Semantic chat output. Protocol adapters add response metadata and wire
/// framing without knowing how reasoning or tool syntax was parsed.
#[derive(Debug, Clone)]
pub enum ChatEvent {
    Role {
        choice: usize,
    },
    Delta {
        choice: usize,
        content: Option<String>,
        reasoning_content: Option<String>,
        tool_calls: Option<Vec<ChatToolCallDelta>>,
        finish_reason: Option<ChatFinishReason>,
        logprobs: Option<ChatChoiceLogprobs>,
    },
    Usage {
        prompt_tokens: u32,
        completion_tokens: u64,
    },
}

/// Request-scoped chat response processor.
///
/// Parser names, tool definitions, structural-tag decisions, and mutable
/// per-choice state are private so protocol adapters cannot accidentally
/// reimplement the semantic contract.
pub struct ChatResponseProcessor {
    tool_parser: Option<String>,
    tools: Option<Vec<ToolDefinition>>,
    tool_options: ToolCallOptions,
    parallel_tool_calls: bool,
    reasoning_parser: Option<String>,
    reasoning_options: ReasoningOptions,
    choice_count: usize,
}

impl ChatResponseProcessor {
    pub fn new(
        tool_parser: Option<String>,
        reasoning_parser: Option<String>,
        tools: Option<Vec<ToolDefinition>>,
        tool_choice: Option<ChatCompletionToolChoiceOption>,
        uses_tool_call_structural_tag: bool,
        parallel_tool_calls: bool,
        choice_count: usize,
    ) -> Self {
        Self {
            tool_parser,
            tools,
            tool_options: ToolCallOptions {
                choice: tool_choice,
                uses_structural_tag: uses_tool_call_structural_tag,
            },
            parallel_tool_calls,
            reasoning_parser,
            reasoning_options: ReasoningOptions::default(),
            choice_count,
        }
    }

    pub fn with_reasoning_state(mut self, reasoning_state: Option<bool>) -> Self {
        self.reasoning_options.force_reasoning = reasoning_state;
        self
    }

    /// Interpret decoded output and emit semantic chat events.
    ///
    /// OpenAI-shaped values are used only as a private adapter to Dynamo's
    /// streaming tool parsers. They are removed before events leave this
    /// crate, so response identity, model metadata, usage policy, and wire
    /// framing remain outside this semantic processor.
    ///
    /// Host errors in `input` pass through unchanged; errors raised here are
    /// converted from [`ProcessorError`].
    pub fn process_stream<S, E>(
        self,
        input: S,
    ) -> Pin<Box<dyn Stream<Item = Result<ChatEvent, E>> + Send>>
    where
        S: Stream<Item = Result<DecodedChatEvent, E>> + Send + 'static,
        E: Serialize + DeserializeOwned + From<ProcessorError> + Send + 'static,
    {
        let count = self.choice_count;
        if let Err(error) = validate_reasoning_parser(self.reasoning_parser.as_deref()) {
            return Box::pin(stream::iter([Err(E::from(error))]));
        }
        let reasoning = self.tool_options.reasoning_parser(
            self.reasoning_parser.as_deref(),
            self.tool_parser.as_deref(),
            self.reasoning_options.force_reasoning,
        );
        let mut splitters: Vec<_> = match (0..count)
            .map(|_| ReasoningStreamSplitter::new(reasoning, self.reasoning_options.clone()))
            .collect::<Result<Vec<_>, _>>()
        {
            Ok(splitters) => splitters,
            Err(error) => return Box::pin(stream::iter([Err(E::from(error))])),
        };
        let mut prompt_tokens = 0u32;
        let mut completion_tokens = 0u64;
        let mut role_emitted = vec![false; count];
        // The final sentinel emits usage even for an empty input stream.
        let raw = input
            .map(Some)
            .chain(stream::iter([None]))
            .map(move |item| {
                let error_chunk = |error: E| Annotated {
                    data: None,
                    id: None,
                    event: None,
                    comment: None,
                    error: serde_json::to_string(&error).ok(),
                };
                let decoded = match item {
                    Some(Ok(decoded)) => decoded,
                    Some(Err(error)) => return (None, error_chunk(error)),
                    None => return (None, annotated_usage(prompt_tokens, completion_tokens)),
                };

                if prompt_tokens == 0 {
                    prompt_tokens = decoded.prompt_tokens;
                }
                completion_tokens = completion_tokens.saturating_add(decoded.completion_tokens);

                if decoded.choice >= count {
                    return (
                        None,
                        error_chunk(E::from(ProcessorError::Internal(format!(
                            "output choice {} is out of range",
                            decoded.choice
                        )))),
                    );
                }

                let frame = |role, content, reasoning, logprobs| ChatChoiceStream {
                    token_ids: None,
                    index: decoded.choice as u32,
                    delta: chat_delta(content, role, reasoning),
                    finish_reason: None,
                    logprobs,
                };
                let role = (!role_emitted[decoded.choice]).then(|| {
                    role_emitted[decoded.choice] = true;
                    annotated_choices(vec![frame(Some(Role::Assistant), None, None, None)])
                });

                let splitter = &mut splitters[decoded.choice];
                let mut logprobs = decoded.logprobs;
                let mut emitted = Vec::with_capacity(3);
                let mut emit =
                    |(reasoning, normal): (String, String),
                     probs: &mut Option<ChatChoiceLogprobs>| {
                        if !reasoning.is_empty() {
                            emitted.push(frame(None, None, Some(reasoning), probs.take()));
                        }
                        if !normal.is_empty() {
                            emitted.push(frame(None, Some(normal), None, probs.take()));
                        }
                    };
                emit(
                    splitter.split(&decoded.text, &decoded.token_ids),
                    &mut logprobs,
                );
                if decoded.finish_reason.is_some() {
                    emit(splitter.finish(), &mut None);
                }
                if emitted.is_empty() {
                    emitted.push(frame(None, None, None, logprobs));
                }
                emitted
                    .last_mut()
                    .expect("at least one frame")
                    .finish_reason = decoded.finish_reason.map(to_dynamo_finish_reason);
                (role, annotated_choices(emitted))
            })
            .flat_map(|(role, chunk)| stream::iter(role.into_iter().chain([chunk])));

        let post_tool_terminal_markers = post_tool_terminal_markers(self.tool_parser.as_deref());
        let parsed: Pin<
            Box<dyn Stream<Item = Annotated<CreateChatCompletionStreamResponse>> + Send>,
        > = if let Some(parser) = self.tool_parser {
            tool_call_stream(
                &parser,
                self.tool_options.choice,
                self.tools,
                self.tool_options.uses_structural_tag,
                raw,
            )
        } else {
            Box::pin(raw)
        };
        let parallel_tool_calls = self.parallel_tool_calls;

        // With parallel calls disabled, keep every fragment of each choice's first call.
        let mut first_tool_call: Vec<Option<u32>> = vec![None; count];
        Box::pin(parsed.flat_map(move |mut item| {
            let mut events = Vec::new();
            if let Some(response) = item.data.take() {
                if response.choices.is_empty()
                    && let Some(usage) = response.usage
                {
                    events.push(Ok(ChatEvent::Usage {
                        prompt_tokens: usage.prompt_tokens,
                        completion_tokens: u64::from(usage.completion_tokens),
                    }));
                    return stream::iter(events);
                }
                for choice in response.choices {
                    let index = choice.index as usize;
                    let first = first_tool_call.get(index).copied().flatten();
                    let had_tool_calls = first.is_some();
                    let mut tool_calls = choice
                        .delta
                        .tool_calls
                        .map(|calls| calls.into_iter().map(tool_call_delta).collect::<Vec<_>>());
                    if !parallel_tool_calls && let Some(calls) = tool_calls.as_mut() {
                        let first = first.or(calls.first().map(|call| call.index));
                        calls.retain(|call| Some(call.index) == first);
                        if calls.is_empty() {
                            tool_calls = None;
                        }
                    }
                    if let Some(call) = tool_calls.as_ref().and_then(|calls| calls.first())
                        && let Some(seen) = first_tool_call.get_mut(index)
                    {
                        seen.get_or_insert(call.index);
                    }
                    let mut content = match choice.delta.content {
                        Some(ChatCompletionMessageContent::Text(text)) => Some(text),
                        _ => None,
                    };
                    if had_tool_calls
                        && content
                            .as_ref()
                            .is_some_and(|text| post_tool_terminal_markers.contains(&text.trim()))
                    {
                        content = None;
                    }
                    if choice.delta.role.is_some()
                        && content.is_none()
                        && choice.delta.reasoning_content.is_none()
                        && tool_calls.is_none()
                        && choice.finish_reason.is_none()
                    {
                        events.push(Ok(ChatEvent::Role { choice: index }));
                        continue;
                    }
                    events.push(Ok(ChatEvent::Delta {
                        choice: index,
                        content,
                        reasoning_content: choice.delta.reasoning_content,
                        tool_calls,
                        finish_reason: choice.finish_reason.map(from_dynamo_finish_reason),
                        logprobs: choice.logprobs,
                    }));
                }
            } else if let Some(error) = item.error {
                let error = serde_json::from_str(&error)
                    .unwrap_or_else(|_| E::from(ProcessorError::Internal(error)));
                events.push(Err(error));
            }
            stream::iter(events)
        }))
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

fn annotated_usage(
    prompt_tokens: u32,
    completion_tokens: u64,
) -> Annotated<CreateChatCompletionStreamResponse> {
    let completion_tokens = u32::try_from(completion_tokens).unwrap_or(u32::MAX);
    let mut chunk = annotated_choices(Vec::new());
    chunk.data.as_mut().expect("response").usage = Some(dynamo_protocols::types::CompletionUsage {
        prompt_tokens,
        completion_tokens,
        total_tokens: prompt_tokens.saturating_add(completion_tokens),
        prompt_tokens_details: None,
        completion_tokens_details: None,
    });
    chunk
}

fn to_dynamo_finish_reason(reason: ChatFinishReason) -> FinishReason {
    match reason {
        ChatFinishReason::Stop => FinishReason::Stop,
        ChatFinishReason::Length => FinishReason::Length,
        ChatFinishReason::ContentFilter => FinishReason::ContentFilter,
        ChatFinishReason::ToolCalls => FinishReason::ToolCalls,
    }
}

fn from_dynamo_finish_reason(reason: FinishReason) -> ChatFinishReason {
    match reason {
        FinishReason::Stop => ChatFinishReason::Stop,
        FinishReason::Length => ChatFinishReason::Length,
        FinishReason::ContentFilter => ChatFinishReason::ContentFilter,
        FinishReason::ToolCalls | FinishReason::FunctionCall => ChatFinishReason::ToolCalls,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn processor(
        tool_parser: Option<&str>,
        reasoning_parser: Option<&str>,
        choices: usize,
    ) -> ChatResponseProcessor {
        ChatResponseProcessor::new(
            tool_parser.map(str::to_owned),
            reasoning_parser.map(str::to_owned),
            None,
            Some(ChatCompletionToolChoiceOption::Auto),
            false,
            true,
            choices,
        )
    }

    fn chunk(choice: usize, text: &str, done: bool) -> Result<DecodedChatEvent, ProcessorError> {
        Ok(DecodedChatEvent {
            choice,
            text: text.into(),
            token_ids: vec![],
            finish_reason: done.then_some(ChatFinishReason::Stop),
            logprobs: None,
            prompt_tokens: 5,
            completion_tokens: 1,
        })
    }

    #[test]
    fn forced_tools_use_the_sampled_format_in_both_modes() {
        use serde_json::json;
        let tools = [ToolDefinition {
            name: "weather".into(),
            parameters: Some(json!({"type":"object","properties":{"city":{"type":"string"}}})),
            strict: None,
        }];
        let array = r#"[{"name":"weather","parameters":{"city":"Paris"}}]"#;
        let native = "<tool_call>weather\n<arg_key>city</arg_key>\n<arg_value>Paris</arg_value>\n</tool_call>";
        let named = json!({"type":"function","function":{"name":"weather"}});
        for (parser, reasoning, text) in [
            ("minimax-m2", Some("minimax"), array),
            ("glm47", None, native),
        ] {
            for choice in [json!("required"), named.clone()] {
                let choice = Some(serde_json::from_value(choice).unwrap());
                let options = ToolCallOptions {
                    choice,
                    uses_structural_tag: parser == "glm47",
                };
                let parse = options.parse_tool_calls(parser, text, Some(&tools));
                let (calls, normal) = futures::executor::block_on(parse).unwrap();
                assert_eq!(normal.unwrap_or_default(), "");
                assert_eq!(calls.len(), 1);
                let call = &calls[0].function;
                assert_eq!(call.name, "weather");
                assert_eq!(call.arguments, r#"{"city":"Paris"}"#);

                let processor = ChatResponseProcessor::new(
                    Some(parser.into()),
                    reasoning.map(String::from),
                    Some(tools.to_vec()),
                    options.choice,
                    options.uses_structural_tag,
                    true,
                    1,
                );
                let (a, b) = text.split_at(text.len() / 2);
                let input = stream::iter([chunk(0, a, false), chunk(0, b, true)]);
                let events = futures::executor::block_on(
                    processor.process_stream(input).collect::<Vec<_>>(),
                );
                let [
                    Ok(ChatEvent::Role { .. }),
                    Ok(ChatEvent::Delta {
                        tool_calls: Some(deltas),
                        reasoning_content: None,
                        finish_reason: Some(ChatFinishReason::ToolCalls),
                        ..
                    }),
                    Ok(ChatEvent::Usage { .. }),
                ] = &events[..]
                else {
                    panic!("unexpected {parser} stream: {events:?}");
                };
                assert_eq!(deltas.len(), 1);
                assert!(deltas[0].id.is_some());
                assert_eq!(deltas[0].name.as_ref(), Some(&call.name));
                assert_eq!(deltas[0].arguments.as_ref(), Some(&call.arguments));
            }
        }
    }

    #[test]
    fn streaming_processor_emits_semantics_without_wire_metadata() {
        let events = futures::executor::block_on(
            processor(None, Some("deepseek-r1"), 1)
                .process_stream(stream::iter(vec![
                    chunk(0, "<think>be", false),
                    chunk(0, "cause</think>Paris", true),
                ]))
                .collect::<Vec<_>>(),
        );
        let reasoning = events
            .iter()
            .filter_map(|event| match event {
                Ok(ChatEvent::Delta {
                    reasoning_content: Some(text),
                    ..
                }) => Some(text.as_str()),
                _ => None,
            })
            .collect::<String>();
        assert_eq!(reasoning, "because");
        assert!(events.iter().any(|event| matches!(
            event,
            Ok(ChatEvent::Delta {
                content: Some(text), ..
            }) if text == "Paris"
        )));
        assert!(matches!(
            events.last(),
            Some(Ok(ChatEvent::Usage {
                prompt_tokens: 5,
                completion_tokens: 2
            }))
        ));
    }

    #[test]
    // Without a tool parser, tool_constraint builds no grammar for a forced
    // choice, so the reasoning split must stay on.
    fn forced_choice_without_a_tool_parser_keeps_the_reasoning_split() {
        let mut chat = processor(None, Some("deepseek-r1"), 1);
        chat.tool_options.choice = Some(ChatCompletionToolChoiceOption::Required);
        chat.tools = Some(vec![ToolDefinition {
            name: "get_weather".into(),
            parameters: None,
            strict: None,
        }]);
        let events = futures::executor::block_on(
            chat.process_stream(stream::iter(vec![
                chunk(0, "<think>be", false),
                chunk(0, "cause</think>Paris", true),
            ]))
            .collect::<Vec<_>>(),
        );
        let (mut reasoning, mut content) = (String::new(), String::new());
        for event in &events {
            if let Ok(ChatEvent::Delta {
                content: c,
                reasoning_content: r,
                ..
            }) = event
            {
                reasoning.push_str(r.as_deref().unwrap_or(""));
                content.push_str(c.as_deref().unwrap_or(""));
            }
        }
        assert_eq!(reasoning, "because", "{events:?}");
        assert_eq!(content, "Paris");
    }

    #[test]
    fn each_choice_has_isolated_reasoning_state() {
        let events = futures::executor::block_on(
            processor(None, Some("deepseek-r1"), 2)
                .process_stream(stream::iter(vec![
                    chunk(0, "<think>zero", false),
                    chunk(1, "<think>one", false),
                    chunk(0, "</think>A", true),
                    chunk(1, "</think>B", true),
                ]))
                .collect::<Vec<_>>(),
        );
        let deltas = events.iter().filter_map(|event| match event {
            Ok(ChatEvent::Delta {
                choice,
                content: Some(content),
                ..
            }) => Some((*choice, content.as_str())),
            _ => None,
        });
        assert_eq!(deltas.collect::<Vec<_>>(), vec![(0, "A"), (1, "B")]);
        let roles = events.iter().filter_map(|event| match event {
            Ok(ChatEvent::Role { choice }) => Some(*choice),
            _ => None,
        });
        assert_eq!(roles.collect::<Vec<_>>(), vec![0, 1]);
    }

    /// Without parallel tool calls, the first call keeps every fragment a
    /// detector streams it in (Qwen3-Coder: the name, then arguments).
    #[test]
    fn single_tool_call_keeps_its_argument_fragments() {
        let tools = vec![ToolDefinition {
            name: "f".into(),
            parameters: Some(serde_json::json!({
                "type": "object",
                "properties": {"x": {"type": "integer"}},
            })),
            strict: None,
        }];
        let call = |x: u8| {
            format!(
                "<tool_call>\n<function=f>\n<parameter=x>\n{x}\n</parameter>\n</function>\n</tool_call>"
            )
        };
        let events = futures::executor::block_on(
            ChatResponseProcessor::new(
                Some("qwen3_coder".into()),
                None,
                Some(tools),
                Some(ChatCompletionToolChoiceOption::Auto),
                false,
                false,
                1,
            )
            .process_stream(stream::iter(vec![chunk(
                0,
                &format!("{}\n{}", call(42), call(7)),
                true,
            )]))
            .collect::<Vec<_>>(),
        );
        let calls: Vec<ChatToolCallDelta> = events
            .iter()
            .filter_map(|event| match event {
                Ok(ChatEvent::Delta {
                    tool_calls: Some(calls),
                    ..
                }) => Some(calls.clone()),
                _ => None,
            })
            .flatten()
            .collect();
        assert!(calls.iter().all(|call| call.index == 0), "{calls:?}");
        assert_eq!(calls[0].name.as_deref(), Some("f"));
        let arguments: String = calls
            .iter()
            .filter_map(|call| call.arguments.as_deref())
            .collect();
        assert_eq!(arguments, r#"{"x": 42}"#);
    }

    #[test]
    fn prompt_injected_reasoning_starts_without_opening_marker() {
        let events = futures::executor::block_on(
            ChatResponseProcessor::new(
                None,
                Some("glm45".into()),
                None,
                Some(ChatCompletionToolChoiceOption::Auto),
                false,
                true,
                1,
            )
            .with_reasoning_state(Some(true))
            .process_stream(stream::iter(vec![chunk(
                0,
                "reasoning</think>answer",
                true,
            )]))
            .collect::<Vec<_>>(),
        );

        let reasoning = events
            .iter()
            .filter_map(|event| match event {
                Ok(ChatEvent::Delta {
                    reasoning_content: Some(text),
                    ..
                }) => Some(text.as_str()),
                _ => None,
            })
            .collect::<String>();
        let content = events
            .iter()
            .filter_map(|event| match event {
                Ok(ChatEvent::Delta {
                    content: Some(text),
                    ..
                }) => Some(text.as_str()),
                _ => None,
            })
            .collect::<String>();
        assert_eq!(reasoning, "reasoning");
        assert_eq!(content, "answer");
    }

    #[test]
    fn unknown_reasoning_state_preserves_parser_default() {
        let events = futures::executor::block_on(
            processor(None, Some("deepseek-r1"), 1)
                .process_stream(stream::iter(vec![chunk(
                    0,
                    "reasoning</think>answer",
                    true,
                )]))
                .collect::<Vec<_>>(),
        );

        let reasoning = events
            .iter()
            .filter_map(|event| match event {
                Ok(ChatEvent::Delta {
                    reasoning_content: Some(text),
                    ..
                }) => Some(text.as_str()),
                _ => None,
            })
            .collect::<String>();
        let content = events
            .iter()
            .filter_map(|event| match event {
                Ok(ChatEvent::Delta {
                    content: Some(text),
                    ..
                }) => Some(text.as_str()),
                _ => None,
            })
            .collect::<String>();
        assert_eq!(reasoning, "reasoning");
        assert_eq!(content, "answer");
    }

    #[test]
    fn qwen_tool_calls_drop_post_call_special_tokens() {
        let events = futures::executor::block_on(
            processor(Some("qwen"), None, 1)
                .process_stream(stream::iter(vec![chunk(
                    0,
                    "Let me check.\n<tool_call>\n{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Paris\"}}\n</tool_call><|im_end|>",
                    true,
                )]))
                .collect::<Vec<_>>(),
        );

        let content = events
            .iter()
            .filter_map(|event| match event {
                Ok(ChatEvent::Delta {
                    content: Some(text),
                    ..
                }) => Some(text.as_str()),
                _ => None,
            })
            .collect::<String>();
        assert!(content.contains("Let me check."));
        assert!(!content.contains("<|im_end|>"));
        assert!(events.iter().any(|event| matches!(
            event,
            Ok(ChatEvent::Delta {
                tool_calls: Some(calls),
                ..
            }) if calls.iter().any(|call| call.name.as_deref() == Some("get_weather"))
        )));
    }

    #[test]
    fn split_terminal_markers_preserve_pending_prose() {
        let mut guided = processor(Some("glm47"), None, 1);
        guided.tool_options.choice = Some(ChatCompletionToolChoiceOption::Required);
        guided.tools = Some(vec![ToolDefinition {
            name: "get_weather".into(),
            parameters: None,
            strict: None,
        }]);
        let native = r#"<tool_call>{"name":"get_weather","arguments":{}}</tool_call>"#;
        let array = r#"[{"name":"get_weather","parameters":{}}]"#;
        for (chat, call, marker) in [
            (processor(Some("qwen"), None, 1), native, "<|im_end|>"),
            (guided, array, "<|user|>"),
        ] {
            let input = stream::iter([
                chunk(0, call, false),
                chunk(0, "after<", false),
                chunk(0, marker, true),
            ]);
            let events =
                futures::executor::block_on(chat.process_stream(input).collect::<Vec<_>>());
            let content = events
                .into_iter()
                .filter_map(|event| match event.unwrap() {
                    ChatEvent::Delta { content, .. } => content,
                    _ => None,
                })
                .collect::<String>();
            assert_eq!(content, "after<", "{marker}");
        }
    }

    #[test]
    fn glm_tool_calls_drop_post_call_special_tokens() {
        let events = futures::executor::block_on(
            processor(Some("glm"), None, 1)
                .process_stream(stream::iter(vec![
                    chunk(
                        0,
                        "<tool_call>get_weather\n<arg_key>city</arg_key>\n<arg_value>Paris</arg_value>\n</tool_call>",
                        false,
                    ),
                    chunk(0, "Follow-up text", false),
                    chunk(0, "<|user|>", true),
                ]))
                .collect::<Vec<_>>(),
        );

        let content = events
            .iter()
            .filter_map(|event| match event {
                Ok(ChatEvent::Delta {
                    content: Some(text),
                    ..
                }) => Some(text.as_str()),
                _ => None,
            })
            .collect::<String>();
        assert_eq!(content, "Follow-up text");
        assert!(events.iter().any(|event| matches!(
            event,
            Ok(ChatEvent::Delta {
                tool_calls: Some(calls),
                ..
            }) if calls.iter().any(|call| call.name.as_deref() == Some("get_weather"))
        )));
    }

    #[test]
    fn process_stream_rejects_unsupported_reasoning_parser_unconditionally() {
        for (label, chat) in [
            ("zero_choices", processor(None, Some("not-a-parser"), 0)),
            (
                "guided_required",
                ChatResponseProcessor::new(
                    Some("llama3".into()),
                    Some("not-a-parser".into()),
                    None,
                    Some(ChatCompletionToolChoiceOption::Required),
                    false,
                    true,
                    1,
                ),
            ),
        ] {
            let events: Vec<Result<ChatEvent, ProcessorError>> = futures::executor::block_on(
                chat.process_stream(stream::iter(Vec::new())).collect(),
            );
            assert_eq!(events.len(), 1, "{label}: {events:?}");
            let Err(ProcessorError::InvalidRequest(msg)) = &events[0] else {
                panic!("{label}: expected InvalidRequest, got {:?}", events[0]);
            };
            assert!(
                msg.contains("Unsupported reasoning parser") && msg.contains("not-a-parser"),
                "{label}: {msg}"
            );
        }
    }
}
