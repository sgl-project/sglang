//! Synchronous, wire-agnostic output parsing (`OutputPipeline` / `OutputStream`)
//! and shared sampling-constraint types (`ToolConstraint`).
//!
//! Combines SGLang's native reasoning detectors (`think/`) with native and
//! synchronous `dynamo-parsers-v2` tool-call parsers (`tool_call/`), without
//! depending on wire protocol crates (`sglang-api-types`, `dynamo-protocols`,
//! `dynamo-parsers` V1, or `futures`).

use std::borrow::Cow;
use std::collections::HashSet;
use std::sync::{Arc, Mutex, PoisonError};

use dynamo_parsers_v2::Tool;
use serde_json::{Value, json};

use crate::ProcessorError;
pub use crate::think::{
    GEMMA4_REASONING_START, ReasoningOptions, continuation_in_reasoning, prompt_starts_in_reasoning,
};
use crate::think::{ThinkConfig, ThinkDetector, think_config};
pub use crate::tool_call::v2::dynamo_tool_parser_name;
use crate::tool_call::v2::{
    V2CallStream, filters_undeclared_tools, post_tool_terminal_markers, v2_family,
};
pub use crate::tool_call::{ToolCallItem, tool_call_id};
use crate::tool_call::{ToolDetector, native_tool_detector, supports_native_tool_parser};

/// The sampling constraint a `tool_choice` turns into.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ToolConstraint {
    StructuralTag(String),
    JsonSchema(String),
}

/// JSON Schema for one `{name, parameters}` forced tool-call array item.
#[cfg(any(feature = "parser", feature = "openai"))]
pub(crate) fn tool_call_item_schema(name: &str, parameters: Value) -> Value {
    json!({
        "properties": {
            "name": {"type": "string", "enum": [name]},
            "parameters": parameters,
        },
        "required": ["name", "parameters"],
    })
}

/// JSON Schema wrapping forced tool-call items in a non-empty array, capping
/// `maxItems` to 1 when `parallel_tool_calls == Some(false)`.
#[cfg(any(feature = "parser", feature = "openai"))]
pub(crate) fn tool_call_array_schema(items: Value, parallel_tool_calls: Option<bool>) -> Value {
    let mut schema = json!({"type": "array", "minItems": 1, "items": items});
    if parallel_tool_calls == Some(false) {
        schema["maxItems"] = json!(1);
    }
    schema
}

/// Wire-agnostic `tool_choice` mode for output parsing and tool-name filtering.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub enum ToolChoiceMode {
    #[default]
    Auto,
    None,
    Required,
    Named(String),
}

/// Wire-agnostic tool declaration for schema-typed argument parsing and
/// undeclared-tool filtering.
#[derive(Debug, Clone, PartialEq)]
pub struct ToolSpec {
    pub name: String,
    pub parameters: Option<Value>,
    pub strict: Option<bool>,
}

impl ToolSpec {
    #[cfg(feature = "openai")]
    pub(crate) fn from_openai_value(tool: &Value) -> Option<Self> {
        let function = tool.get("function")?;
        let name = function.get("name")?.as_str()?.to_owned();
        let parameters = function.get("parameters").cloned();
        let strict = function.get("strict").and_then(Value::as_bool);
        Some(Self {
            name,
            parameters,
            strict,
        })
    }

    fn into_v2_tool(self) -> Tool {
        Tool {
            name: self.name,
            description: None,
            parameters: self.parameters.unwrap_or(Value::Null),
            strict: self.strict,
        }
    }

    fn into_openai_value(self) -> Value {
        json!({
            "type": "function",
            "function": {
                "name": self.name,
                "parameters": self.parameters,
            },
        })
    }
}

/// Configuration for [`OutputPipeline`].
#[derive(Debug, Clone)]
pub struct OutputPipelineConfig {
    pub reasoning_parser: Option<String>,
    pub reasoning_options: ReasoningOptions,
    pub tool_parser: Option<String>,
    pub tools: Vec<ToolSpec>,
    pub tool_choice: ToolChoiceMode,
    pub uses_structural_tag: bool,
    pub parallel_tool_calls: bool,
}

impl Default for OutputPipelineConfig {
    fn default() -> Self {
        Self {
            reasoning_parser: None,
            reasoning_options: ReasoningOptions::default(),
            tool_parser: None,
            tools: Vec::new(),
            tool_choice: ToolChoiceMode::Auto,
            uses_structural_tag: false,
            parallel_tool_calls: true,
        }
    }
}

/// One ordered `(content, tool_calls)` segment emitted within a stream step.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct OutputSegment {
    pub content: String,
    pub tool_calls: Vec<ToolCallItem>,
}

/// Result of parsing a complete generation synchronously.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ParsedOutput {
    pub reasoning: String,
    pub content: String,
    pub tool_calls: Vec<ToolCallItem>,
}

/// Result of one streaming step (`push`, `push_final`, or `finish`).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct OutputDelta {
    pub reasoning: String,
    pub segments: Vec<OutputSegment>,
}

/// Whether `name` is handled synchronously by [`OutputPipeline`]'s native
/// reasoning detectors (all 32 detectors in `think/`).
pub fn supports_reasoning_parser(name: &str) -> bool {
    think_config(name).is_some()
}

/// Whether `name` is handled synchronously by [`OutputPipeline`]'s native or
/// `dynamo-parsers-v2` tool-call parsers.
pub fn supports_tool_parser(name: &str, guided: bool) -> bool {
    guided || supports_native_tool_parser(name) || v2_family(name).is_some()
}

#[derive(Clone)]
enum ToolNameFilter {
    Any,
    Named(Arc<str>),
    Declared(Arc<HashSet<String>>),
}

impl ToolNameFilter {
    fn new(family: &str, choice: ToolChoiceMode, tools: &[Tool]) -> Self {
        match choice {
            ToolChoiceMode::Named(expected) => Self::Named(Arc::from(expected)),
            ToolChoiceMode::Required => {
                Self::Declared(Arc::new(tools.iter().map(|t| t.name.clone()).collect()))
            }
            ToolChoiceMode::Auto | ToolChoiceMode::None => {
                if filters_undeclared_tools(family) && !tools.is_empty() {
                    Self::Declared(Arc::new(tools.iter().map(|t| t.name.clone()).collect()))
                } else {
                    Self::Any
                }
            }
        }
    }

    fn accepts(&self, name: &str) -> bool {
        if name.is_empty() {
            return false;
        }
        match self {
            Self::Any => true,
            Self::Named(expected) => name == expected.as_ref(),
            Self::Declared(names) => names.contains(name),
        }
    }
}

#[derive(Clone)]
enum ToolPipeline {
    Native {
        parser: String,
        tool_values: Arc<[Value]>,
    },
    V2 {
        family: &'static str,
        markers: &'static [&'static str],
        tools: Arc<[Tool]>,
        filter: ToolNameFilter,
        guided: bool,
    },
}

impl ToolPipeline {
    fn new(
        parser: String,
        tools: Vec<ToolSpec>,
        choice: ToolChoiceMode,
        guided: bool,
    ) -> Result<Self, ProcessorError> {
        // Guided forced choices always emit a JSON array of `{name, parameters}`,
        // parsed by V2's unified Hermes guided-JSON scanner regardless of parser family.
        let family = if guided {
            Some("hermes")
        } else {
            v2_family(&parser)
        };
        if let Some(family) = family {
            let markers = post_tool_terminal_markers(Some(&parser));
            let v2_tools: Arc<[Tool]> = tools.into_iter().map(ToolSpec::into_v2_tool).collect();
            let filter = ToolNameFilter::new(family, choice, &v2_tools);
            return Ok(Self::V2 {
                family,
                markers,
                tools: v2_tools,
                filter,
                guided,
            });
        }
        if supports_native_tool_parser(&parser) {
            let tool_values: Arc<[Value]> = if parser == "kimi_k3" {
                Arc::from([])
            } else {
                tools.into_iter().map(ToolSpec::into_openai_value).collect()
            };
            return Ok(Self::Native {
                parser,
                tool_values,
            });
        }
        Err(ProcessorError::InvalidRequest(format!(
            "Unsupported synchronous tool-call parser: {parser}"
        )))
    }

    fn parse_unary(&self, text: Cow<'_, str>) -> (String, Vec<ToolCallItem>) {
        match self {
            Self::Native {
                parser,
                tool_values,
            } => {
                let detector =
                    native_tool_detector(parser, tool_values).expect("validated tool parser");
                if !detector.has_tool_call(&text) {
                    return (text.into_owned(), Vec::new());
                }
                detector.parse_non_stream(&text)
            }
            Self::V2 {
                family,
                markers,
                tools,
                filter,
                guided,
            } => {
                // Fast-path plain prose for unguided Hermes/Qwen, while still
                // routing orphan closing tags into V2 so unary matches streaming.
                if !guided
                    && *family == "hermes"
                    && !text.contains("<tool_call>")
                    && !text.contains("</tool_call>")
                {
                    return (text.into_owned(), Vec::new());
                }
                let mut stream =
                    V2CallStream::new(family, tools, *guided).expect("registered v2 family");
                let mut normal = String::new();
                let mut calls = Vec::new();
                let trailing = stream.parse_unary(
                    &text,
                    markers,
                    |name| filter.accepts(name),
                    |prose, call| {
                        if normal.is_empty() {
                            normal = prose;
                        } else {
                            normal.push_str(&prose);
                        }
                        calls.push(ToolCallItem {
                            tool_index: i64::from(call.index),
                            id: call.id,
                            name: call.name,
                            parameters: call.arguments,
                        });
                    },
                );
                if normal.is_empty() {
                    normal = trailing;
                } else {
                    normal.push_str(&trailing);
                }
                (normal, calls)
            }
        }
    }

    fn stream(&self) -> ToolStreamState {
        match self {
            Self::Native {
                parser,
                tool_values,
            } => ToolStreamState::Native(
                native_tool_detector(parser, tool_values).expect("validated tool parser"),
            ),
            Self::V2 {
                family,
                markers,
                tools,
                filter,
                guided,
            } => ToolStreamState::V2 {
                markers,
                filter: filter.clone(),
                stream: Mutex::new(
                    V2CallStream::new(family, tools, *guided).expect("registered v2 family"),
                ),
            },
        }
    }
}

enum ToolStreamState {
    Native(Box<dyn ToolDetector>),
    V2 {
        markers: &'static [&'static str],
        filter: ToolNameFilter,
        // `V2CallStream` is `Send` but not `Sync`; hosts keep streams in `Sync`
        // responders and always reach this via `&mut self` (`get_mut`), so it never locks.
        stream: Mutex<V2CallStream>,
    },
}

impl ToolStreamState {
    fn push(&mut self, text: &str, flush: bool) -> Vec<OutputSegment> {
        match self {
            Self::Native(detector) => {
                let (content, tool_calls) = detector.parse_stream(text, flush);
                if content.is_empty() && tool_calls.is_empty() {
                    Vec::new()
                } else {
                    vec![OutputSegment {
                        content,
                        tool_calls,
                    }]
                }
            }
            Self::V2 {
                markers,
                filter,
                stream,
            } => {
                let stream = stream.get_mut().unwrap_or_else(PoisonError::into_inner);
                let mut segments = Vec::new();
                let trailing = stream.push(
                    text,
                    flush,
                    markers,
                    |name| filter.accepts(name),
                    |prose, call| {
                        segments.push(OutputSegment {
                            content: prose,
                            tool_calls: vec![ToolCallItem {
                                tool_index: i64::from(call.index),
                                id: call.id,
                                name: call.name,
                                parameters: call.arguments,
                            }],
                        });
                    },
                );
                if !trailing.is_empty() {
                    segments.push(OutputSegment {
                        content: trailing,
                        tool_calls: Vec::new(),
                    });
                }
                segments
            }
        }
    }
}

/// Request-scoped synchronous output parser shared across unary and streaming
/// choices.
#[derive(Clone)]
pub struct OutputPipeline {
    think: Option<(ThinkConfig, ReasoningOptions)>,
    tools: Option<ToolPipeline>,
    parallel_tool_calls: bool,
}

impl OutputPipeline {
    /// Construct a synchronous pipeline. Fails closed with
    /// [`ProcessorError::InvalidRequest`] if `reasoning_parser` or an active
    /// `tool_parser` is not supported synchronously.
    pub fn new(config: OutputPipelineConfig) -> Result<Self, ProcessorError> {
        let raw_think = match config.reasoning_parser.as_deref() {
            Some(name) => Some(think_config(name).ok_or_else(|| {
                ProcessorError::InvalidRequest(format!("Unsupported reasoning parser: {name}"))
            })?),
            None => None,
        };
        let active_tool_parser = config
            .tool_parser
            .filter(|_| config.tool_choice != ToolChoiceMode::None);
        let guided = !config.uses_structural_tag
            && matches!(
                config.tool_choice,
                ToolChoiceMode::Required | ToolChoiceMode::Named(_)
            );
        // Unless the prompt opened reasoning, a guided JSON-schema grammar is
        // active at token zero and must not be swallowed by an implicit `<think>`.
        let think = raw_think
            .filter(|_| {
                active_tool_parser.is_none()
                    || !guided
                    || config.reasoning_options.force_reasoning == Some(true)
            })
            .map(|cfg| (cfg, config.reasoning_options));
        let tools = active_tool_parser
            .map(|parser| ToolPipeline::new(parser, config.tools, config.tool_choice, guided))
            .transpose()?;
        Ok(Self {
            think,
            tools,
            parallel_tool_calls: config.parallel_tool_calls,
        })
    }

    pub fn has_tool_parser(&self) -> bool {
        self.tools.is_some()
    }

    /// Parse a finished generation synchronously into reasoning, content, and
    /// tool calls.
    pub fn parse_unary(&self, text: &str) -> ParsedOutput {
        let (reasoning, normal): (String, Cow<'_, str>) = match &self.think {
            Some((config, options)) => {
                let (r, n) = ThinkDetector::new(*config, options).parse(text);
                (r, Cow::Owned(n))
            }
            None => (String::new(), Cow::Borrowed(text)),
        };
        let (content, mut tool_calls) = match &self.tools {
            Some(tools) => tools.parse_unary(normal),
            None => (normal.into_owned(), Vec::new()),
        };
        if !self.parallel_tool_calls && tool_calls.len() > 1 {
            tool_calls.truncate(1);
        }
        ParsedOutput {
            reasoning,
            content,
            tool_calls,
        }
    }

    /// Create a stateful per-choice streaming parser.
    pub fn stream(&self) -> OutputStream {
        OutputStream {
            think: self
                .think
                .as_ref()
                .map(|(config, options)| ThinkDetector::new(*config, options)),
            tools: self.tools.as_ref().map(ToolPipeline::stream),
            parallel_tool_calls: self.parallel_tool_calls,
            first_tool_index: None,
        }
    }
}

/// Stateful per-choice synchronous output stream.
pub struct OutputStream {
    think: Option<ThinkDetector>,
    tools: Option<ToolStreamState>,
    parallel_tool_calls: bool,
    first_tool_index: Option<i64>,
}

impl OutputStream {
    /// Push one non-terminal decoded text chunk.
    pub fn push(&mut self, text: &str) -> OutputDelta {
        self.step(text, false)
    }

    /// Push a terminal text chunk and flush all buffered reasoning and tool
    /// state in one step.
    pub fn push_final(&mut self, text: &str) -> OutputDelta {
        self.step(text, true)
    }

    /// Flush all remaining buffered reasoning and tool state at stream end.
    pub fn finish(&mut self) -> OutputDelta {
        self.step("", true)
    }

    /// Whether any accepted tool call has been emitted on this stream.
    pub fn has_tool_calls(&self) -> bool {
        self.first_tool_index.is_some()
    }

    fn step(&mut self, text: &str, flush: bool) -> OutputDelta {
        let (reasoning, normal): (String, Cow<'_, str>) = match &mut self.think {
            Some(detector) => {
                let (mut r, mut n) = if text.is_empty() {
                    (String::new(), String::new())
                } else {
                    detector.push(text)
                };
                if flush {
                    let (er, en) = detector.finish();
                    if r.is_empty() {
                        r = er;
                    } else {
                        r.push_str(&er);
                    }
                    if n.is_empty() {
                        n = en;
                    } else {
                        n.push_str(&en);
                    }
                }
                (r, Cow::Owned(n))
            }
            None => (String::new(), Cow::Borrowed(text)),
        };
        let segments = match &mut self.tools {
            Some(tools) => {
                if normal.is_empty() && !flush {
                    Vec::new()
                } else {
                    let mut raw = tools.push(&normal, flush);
                    self.filter_segments(&mut raw);
                    raw
                }
            }
            None => {
                if normal.is_empty() {
                    Vec::new()
                } else {
                    vec![OutputSegment {
                        content: normal.into_owned(),
                        tool_calls: Vec::new(),
                    }]
                }
            }
        };
        OutputDelta {
            reasoning,
            segments,
        }
    }

    fn filter_segments(&mut self, segments: &mut Vec<OutputSegment>) {
        for segment in segments.iter_mut() {
            if !self.parallel_tool_calls && !segment.tool_calls.is_empty() {
                let first = self
                    .first_tool_index
                    .or_else(|| segment.tool_calls.first().map(|call| call.tool_index));
                segment
                    .tool_calls
                    .retain(|call| Some(call.tool_index) == first);
            }
            if let Some(call) = segment.tool_calls.first() {
                self.first_tool_index.get_or_insert(call.tool_index);
            }
        }
        segments.retain(|seg| !seg.content.is_empty() || !seg.tool_calls.is_empty());
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn weather_tool() -> ToolSpec {
        ToolSpec {
            name: "get_weather".into(),
            parameters: Some(json!({
                "type": "object",
                "properties": {"city": {"type": "string"}, "days": {"type": "integer"}},
            })),
            strict: None,
        }
    }

    fn collect_stream(pipeline: &OutputPipeline, chunks: &[&str]) -> (ParsedOutput, bool) {
        let mut stream = pipeline.stream();
        let (mut reasoning, mut content) = (String::new(), String::new());
        let mut tool_calls = Vec::new();
        for (i, chunk) in chunks.iter().enumerate() {
            let delta = if i + 1 == chunks.len() {
                stream.push_final(chunk)
            } else {
                stream.push(chunk)
            };
            reasoning.push_str(&delta.reasoning);
            for seg in delta.segments {
                content.push_str(&seg.content);
                tool_calls.extend(seg.tool_calls);
            }
        }
        (
            ParsedOutput {
                reasoning,
                content,
                tool_calls,
            },
            stream.has_tool_calls(),
        )
    }

    #[test]
    fn unary_and_streaming_parity_across_reasoning_tools_and_orphans() {
        let tools = vec![weather_tool()];
        for (reasoning_parser, tool_parser, raw, want_reasoning, want_content, want_calls) in [
            (
                Some("qwen3"),
                Some("qwen"),
                "<think>plan</think>Let me check.\n<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\", \"days\": 3}}\n</tool_call><|im_end|>",
                "plan",
                "Let me check.\n",
                vec![r#"{"city": "Paris", "days": 3}"#],
            ),
            (
                None,
                Some("hermes"),
                "before</tool_call>after",
                "",
                "beforeafter",
                vec![],
            ),
            (
                None,
                Some("glm47"),
                "a > b <div><tool_call>get_weather\n<arg_key>city</arg_key>\n<arg_value>Paris</arg_value>\n<arg_key>days</arg_key>\n<arg_value>3</arg_value>\n</tool_call> mid > <tool_call>get_weather\n<arg_key>city</arg_key>\n<arg_value>Rome</arg_value>\n</tool_call></div>",
                "",
                "a > b <div> mid > </div>",
                vec![r#"{"city":"Paris","days":3}"#, r#"{"city":"Rome"}"#],
            ),
            (
                None,
                Some("glm47"),
                "a > </tool_call> c > d",
                "",
                "a >  c > d",
                vec![],
            ),
            (
                None,
                Some("deepseek_v4"),
                "x > y <\u{ff5c}DSML\u{ff5c}tool_calls><\u{ff5c}DSML\u{ff5c}invoke name=\"get_weather\"><\u{ff5c}DSML\u{ff5c}parameter name=\"city\" string=\"true\">Paris</\u{ff5c}DSML\u{ff5c}parameter></\u{ff5c}DSML\u{ff5c}invoke><\u{ff5c}DSML\u{ff5c}invoke name=\"get_weather\"><\u{ff5c}DSML\u{ff5c}parameter name=\"city\" string=\"true\">Rome</\u{ff5c}DSML\u{ff5c}parameter></\u{ff5c}DSML\u{ff5c}invoke></\u{ff5c}DSML\u{ff5c}tool_calls> z > w",
                "",
                "x > y  z > w",
                vec![r#"{"city":"Paris"}"#, r#"{"city":"Rome"}"#],
            ),
            (
                None,
                Some("deepseek_v4"),
                "x > y </\u{ff5c}DSML\u{ff5c}tool_calls> z",
                "",
                "x > y  z",
                vec![],
            ),
            (
                None,
                Some("minimax-m2"),
                "a > b <minimax:tool_call><invoke name=\"get_weather\"><parameter name=\"city\">Paris</parameter><parameter name=\"days\">3</parameter></invoke><invoke name=\"get_weather\"><parameter name=\"city\">Rome</parameter></invoke></minimax:tool_call> c > d",
                "",
                "a > b  c > d",
                vec![r#"{"city":"Paris","days":3}"#, r#"{"city":"Rome"}"#],
            ),
            (
                None,
                Some("minimax-m2"),
                "a > b </minimax:tool_call> c",
                "",
                "a > b  c",
                vec![],
            ),
            (
                None,
                Some("gemma4"),
                "a > b <|tool_call>call:get_weather{city:<|\"|>Paris<|\"|>,days:3}<tool_call|> mid > <|tool_call>call:get_weather{city:<|\"|>Rome<|\"|>}<tool_call|> c > d",
                "",
                "a > b  mid >  c > d",
                vec![r#"{"city":"Paris","days":3}"#, r#"{"city":"Rome"}"#],
            ),
            (
                None,
                Some("gemma4"),
                "a > b <tool_call|> c",
                "",
                "a > b  c",
                vec![],
            ),
            (
                None,
                Some("kimi_k2"),
                "a > b <|tool_calls_section_begin|><|tool_call_begin|>functions.get_weather:0<|tool_call_argument_begin|>{\"city\":\"Paris\"}<|tool_call_end|><|tool_call_begin|>functions.get_weather:1<|tool_call_argument_begin|>{\"city\":\"Rome\"}<|tool_call_end|><|tool_calls_section_end|> c > d",
                "",
                "a > b  c > d",
                vec![r#"{"city":"Paris"}"#, r#"{"city":"Rome"}"#],
            ),
            (
                None,
                Some("kimi_k2"),
                "a > b <|tool_calls_section_end|> c",
                "",
                "a > b  c",
                vec![],
            ),
        ] {
            let pipeline = OutputPipeline::new(OutputPipelineConfig {
                reasoning_parser: reasoning_parser.map(str::to_owned),
                tool_parser: tool_parser.map(str::to_owned),
                tools: tools.clone(),
                ..Default::default()
            })
            .unwrap();
            let unary = pipeline.parse_unary(raw);
            let split = raw.ceil_char_boundary(raw.len() / 2);
            let (streamed, has_calls) = collect_stream(&pipeline, &[&raw[..split], &raw[split..]]);
            let got_args: Vec<&str> = unary
                .tool_calls
                .iter()
                .map(|c| c.parameters.as_str())
                .collect();
            assert_eq!(
                (
                    unary.reasoning.as_str(),
                    unary.content.as_str(),
                    got_args.as_slice(),
                ),
                (want_reasoning, want_content, want_calls.as_slice()),
                "{tool_parser:?}"
            );
            assert_eq!(streamed, unary, "{tool_parser:?} stream vs unary");
            assert_eq!(has_calls, !want_calls.is_empty(), "{tool_parser:?}");
        }
    }

    #[test]
    fn post_tool_terminal_markers_drop_without_losing_held_prose() {
        let tools = vec![weather_tool()];
        let make = |parser: &str, choice: ToolChoiceMode| {
            OutputPipeline::new(OutputPipelineConfig {
                tool_parser: Some(parser.into()),
                tools: tools.clone(),
                tool_choice: choice,
                ..Default::default()
            })
            .unwrap()
        };
        let (glm_out, glm_called) = collect_stream(
            &make("glm", ToolChoiceMode::Auto),
            &[
                "<tool_call>get_weather\n<arg_key>city</arg_key>\n<arg_value>Paris</arg_value>\n</tool_call>",
                "Follow-up text",
                "<|user|>",
            ],
        );
        assert!(glm_called);
        assert_eq!(glm_out.content, "Follow-up text");

        for (pipeline, call, marker) in [
            (
                make("qwen", ToolChoiceMode::Auto),
                r#"<tool_call>{"name":"get_weather","arguments":{}}</tool_call>"#,
                "<|im_end|>",
            ),
            (
                make("glm47", ToolChoiceMode::Required),
                r#"[{"name":"get_weather","parameters":{}}]"#,
                "<|user|>",
            ),
        ] {
            let (out, called) = collect_stream(&pipeline, &[call, "after<", marker]);
            assert!(called, "{marker}");
            assert_eq!(out.content, "after<", "{marker}");
        }
    }

    #[test]
    fn finish_flushes_buffered_reasoning_into_tool_parser_and_preserves_segment_order() {
        // `stream_reasoning: false` + `force_nonempty_content: true` buffers all
        // unclosed reasoning until EOF, then flushes it as normal text which must
        // still pass through the tool parser.
        let pipeline = OutputPipeline::new(OutputPipelineConfig {
            reasoning_parser: Some("deepseek-r1".into()),
            reasoning_options: ReasoningOptions {
                stream_reasoning: false,
                force_nonempty_content: true,
                ..Default::default()
            },
            tool_parser: Some("qwen".into()),
            tools: vec![weather_tool()],
            ..Default::default()
        })
        .unwrap();
        let raw = "Before <tool_call>\n{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Paris\"}} After";
        let mut stream = pipeline.stream();
        let pushed = stream.push(raw);
        assert!(pushed.reasoning.is_empty() && pushed.segments.is_empty());
        let flushed = stream.finish();
        assert_eq!(flushed.reasoning, "");
        assert_eq!(flushed.segments.len(), 2, "{flushed:?}");
        assert_eq!(flushed.segments[0].content, "Before ");
        assert_eq!(flushed.segments[0].tool_calls[0].name, "get_weather");
        assert_eq!(flushed.segments[1].content, " After");
        assert!(flushed.segments[1].tool_calls.is_empty());
        assert!(stream.has_tool_calls());

        let unary = pipeline.parse_unary(raw);
        assert_eq!(
            (
                unary.reasoning.as_str(),
                unary.content.as_str(),
                unary.tool_calls[0].name.as_str()
            ),
            ("", "Before  After", "get_weather")
        );
    }

    #[test]
    fn parallel_tool_calls_false_keeps_first_call_fragments_and_drops_second() {
        let tools = vec![ToolSpec {
            name: "f".into(),
            parameters: Some(json!({"type": "object", "properties": {"x": {"type": "integer"}}})),
            strict: None,
        }];
        let call = |x: u8| {
            format!(
                "<tool_call>\n<function=f>\n<parameter=x>\n{x}\n</parameter>\n</function>\n</tool_call>"
            )
        };
        let raw = format!("{}\n{}", call(42), call(7));
        let pipeline = OutputPipeline::new(OutputPipelineConfig {
            tool_parser: Some("qwen3_coder".into()),
            tools,
            parallel_tool_calls: false,
            ..Default::default()
        })
        .unwrap();

        let unary = pipeline.parse_unary(&raw);
        assert_eq!(unary.tool_calls.len(), 1);
        assert_eq!(
            (
                unary.tool_calls[0].name.as_str(),
                unary.tool_calls[0].parameters.as_str()
            ),
            ("f", r#"{"x": 42}"#)
        );

        let (streamed, has_calls) = collect_stream(&pipeline, &[&raw]);
        assert!(has_calls);
        assert!(streamed.tool_calls.iter().all(|c| c.tool_index == 0));
        assert_eq!(streamed.tool_calls[0].name, "f");
        let args: String = streamed
            .tool_calls
            .iter()
            .map(|c| c.parameters.as_str())
            .collect();
        assert_eq!(args, r#"{"x": 42}"#);
    }

    #[test]
    fn undeclared_filtering_and_guided_reasoning_gate() {
        let pipeline = OutputPipeline::new(OutputPipelineConfig {
            tool_parser: Some("qwen".into()),
            tools: vec![weather_tool()],
            ..Default::default()
        })
        .unwrap();
        let raw = "before <tool_call>{\"name\":\"undeclared\",\"arguments\":{}}</tool_call>\
                   <tool_call>{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Paris\"}}</tool_call><|im_end|>";
        let unary = pipeline.parse_unary(raw);
        assert_eq!(unary.content, "before ");
        assert_eq!(unary.tool_calls.len(), 1);
        assert_eq!(
            (
                unary.tool_calls[0].tool_index,
                unary.tool_calls[0].name.as_str()
            ),
            (0, "get_weather")
        );
        assert_eq!(collect_stream(&pipeline, &[raw]).0, unary);

        // Guided forced choice disables implicit reasoning unless force_reasoning == Some(true).
        let guided = OutputPipeline::new(OutputPipelineConfig {
            reasoning_parser: Some("minimax".into()),
            tool_parser: Some("minimax-m2".into()),
            tools: vec![weather_tool()],
            tool_choice: ToolChoiceMode::Required,
            uses_structural_tag: false,
            ..Default::default()
        })
        .unwrap();
        assert!(guided.think.is_none());
        let parsed =
            guided.parse_unary(r#"[{"name":"get_weather","parameters":{"city":"Paris"}}]"#);
        assert_eq!(
            (
                parsed.reasoning.as_str(),
                parsed.tool_calls[0].name.as_str()
            ),
            ("", "get_weather")
        );

        // Reasoning stays active under forced choice when no tool parser is
        // configured, or when `force_reasoning == Some(true)` opens reasoning.
        for (tool_parser, force_reasoning) in [(None, None), (Some("minimax-m2"), Some(true))] {
            let active = OutputPipeline::new(OutputPipelineConfig {
                reasoning_parser: Some("qwen3".into()),
                reasoning_options: ReasoningOptions {
                    force_reasoning,
                    ..Default::default()
                },
                tool_parser: tool_parser.map(str::to_owned),
                tools: vec![weather_tool()],
                tool_choice: ToolChoiceMode::Required,
                uses_structural_tag: false,
                ..Default::default()
            })
            .unwrap();
            let parsed = active.parse_unary("<think>p</think>a");
            assert_eq!(
                (parsed.reasoning.as_str(), parsed.content.as_str()),
                ("p", "a"),
                "tool_parser={tool_parser:?} force_reasoning={force_reasoning:?}"
            );
        }
    }

    #[test]
    fn unsupported_and_v1_only_parsers_fail_closed() {
        let assert_invalid = |res: Result<OutputPipeline, ProcessorError>, expected: &str| {
            let Err(ProcessorError::InvalidRequest(msg)) = res else {
                panic!("expected InvalidRequest containing {expected:?}");
            };
            assert!(msg.contains(expected), "{msg}");
        };
        for bad_reasoning in ["gpt-oss", "not-a-parser"] {
            assert!(!supports_reasoning_parser(bad_reasoning));
            assert_invalid(
                OutputPipeline::new(OutputPipelineConfig {
                    reasoning_parser: Some(bad_reasoning.into()),
                    ..Default::default()
                }),
                bad_reasoning,
            );
        }
        // Invalid reasoning parser is rejected even when guided tool_choice would disable reasoning.
        assert_invalid(
            OutputPipeline::new(OutputPipelineConfig {
                reasoning_parser: Some("not-a-parser".into()),
                tool_parser: Some("llama3".into()),
                tool_choice: ToolChoiceMode::Required,
                uses_structural_tag: false,
                ..Default::default()
            }),
            "not-a-parser",
        );
        assert!(!supports_tool_parser("llama3", false));
        assert!(supports_tool_parser("llama3", true));
        assert_invalid(
            OutputPipeline::new(OutputPipelineConfig {
                tool_parser: Some("llama3".into()),
                ..Default::default()
            }),
            "llama3",
        );
        // tool_choice == None disables tool parsing even for V1-only parsers.
        assert!(
            !OutputPipeline::new(OutputPipelineConfig {
                tool_parser: Some("llama3".into()),
                tool_choice: ToolChoiceMode::None,
                ..Default::default()
            })
            .unwrap()
            .has_tool_parser()
        );
    }
}
