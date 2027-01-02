//! Synchronous `dynamo-parsers-v2` tool-call parsing shared by `output`,
//! `parser` (`sglang-server`), and `openai` (`sgl-router` / `/generate`).

use dynamo_parsers_v2::tool_calling::traits::Result as ParseResult;
use dynamo_parsers_v2::{
    self as v2, Tool, ToolParseResult, ToolParser, UnifiedParserEvent as Event, UnifiedParserExt,
};

/// Map SGLang tool-parser aliases onto Dynamo's tool-parser names.
pub fn dynamo_tool_parser_name(parser: &str) -> &str {
    match parser {
        "llama3" => "llama3_json",
        "qwen" => "qwen25",
        "glm" => "glm47",
        "minimax-m2" => "minimax_m2",
        "inkling2" => "inkling",
        other => other,
    }
}

/// Special tokens a parser leaves as content after a call; they are dropped.
pub(crate) fn post_tool_terminal_markers(parser: Option<&str>) -> &'static [&'static str] {
    match parser.map(dynamo_tool_parser_name) {
        Some("qwen25") => &["<|im_end|>"],
        Some("glm47") => &["<|user|>", "<|endoftext|>", "<|observation|>"],
        _ => &[],
    }
}

/// Families whose V2 scanners recognize undeclared tool names that SGLang drops
/// before numbering calls when `tools` is non-empty.
pub(crate) fn filters_undeclared_tools(family: &str) -> bool {
    matches!(family, "glm47" | "hermes")
}

// V2's tool-only API takes decoded text, after the independent reasoning split.
// Harmony needs V1's channel handoff. The Python ports keep their own wire format.
pub(crate) fn v2_family(parser: &str) -> Option<&'static str> {
    match dynamo_tool_parser_name(parser) {
        "glm47" => Some("glm47"),
        "qwen25" | "hermes" => Some("hermes"),
        "deepseek_v4" | "deepseek-v4" | "deepseekv4" => Some("deepseek_v4"),
        "minimax_m2" => Some("minimax_m2"),
        "minimax_m3" | "minimax-m3" | "minimax_m3_nom" | "minimax-m3-nom" => Some("minimax_m3"),
        "gemma4" | "gemma-4" => Some("gemma4"),
        "kimi_k2" => Some("kimi_k2"),
        _ => None,
    }
}

/// Exact Python `FunctionCallParser.ToolCallParserEnum` names qualified for
/// synchronous `dynamo-parsers-v2` parsing on the `openai` `/generate` path.
///
/// Reuses the same `dynamo-parsers-v2` `"hermes"` scanner as `sglang-server`
/// for `qwen` and `hermes`; other V2 families remain fail-closed to Python on
/// `/generate` lowering until upstream `dynamo-parsers-v2` matches SGLang's
/// Python detectors (e.g., `glm47` `ebnf_full_assistant`, `minimax-m2`/`m3`,
/// `gemma4`, `kimi_k2`, and `deepseekv4`/`v41` recipe parsing).
#[cfg(feature = "openai")]
pub(crate) fn supports_openai_tool_parser(parser: &str) -> bool {
    matches!(parser, "qwen" | "hermes")
}

pub(crate) enum V2Parser {
    Native(Box<dyn ToolParser>),
    Unified(Box<dyn v2::UnifiedParser>, Option<String>),
}

impl V2Parser {
    pub(crate) fn new(family: &str, tools: &[Tool], guided: bool) -> ParseResult<Self> {
        // M3 also consumes <mm:think>. Start in response mode after our reasoning split.
        if matches!(family, "minimax_m3" | "hermes") {
            let mut parser = v2::create_unified_parser_for_family(family, tools)?;
            parser.initialize_request(v2::UnifiedParserInit {
                starting_state: v2::UnifiedParserStartingState::Response,
                // Even a named choice is an array of {name, parameters} in SGLang.
                // V2's named_tool mode would instead expect a bare arguments object.
                tool_output_mode: if guided {
                    v2::UnifiedToolOutputMode::GuidedJson { named_tool: None }
                } else {
                    v2::UnifiedToolOutputMode::Native
                },
                invalid_guided_payload: v2::InvalidGuidedPayloadPolicy::RecoverAsText,
                ..Default::default()
            })?;
            Ok(Self::Unified(parser, None))
        } else {
            v2::create_tool_parser_for_family(family, tools).map(Self::Native)
        }
    }

    pub(crate) fn parse(
        &mut self,
        part: Option<&str>,
        markers: &[&str],
    ) -> ParseResult<impl Iterator<Item = Event> + use<>> {
        let (native, events) = match self {
            Self::Native(parser) => {
                let result = match part {
                    Some(text) => parser.push(text)?,
                    None => parser.finish()?,
                };
                (result, Vec::new())
            }
            Self::Unified(parser, separator) => {
                let mut events = match part {
                    Some(text) => parser.push(text)?,
                    None => parser.finish()?.events,
                };
                // A newline between adjacent envelopes separates calls. Keep it
                // if the next event is prose or EOF, even across chunk boundaries.
                for event in &mut events {
                    match event {
                        Event::ToolCall(call) => {
                            *separator = call.complete.then(String::new);
                        }
                        Event::Text(text) => {
                            if let Some(prefix) = separator {
                                if markers.contains(&text.trim()) {
                                    text.clear();
                                    *separator = None;
                                } else if text.trim().is_empty() {
                                    prefix.push_str(text);
                                    text.clear();
                                } else {
                                    text.insert_str(0, prefix);
                                    *separator = None;
                                }
                            }
                        }
                        _ => {}
                    }
                }
                if part.is_none()
                    && let Some(tail) = separator.take()
                    && !tail.is_empty()
                {
                    events.push(Event::Text(tail));
                }
                (ToolParseResult::default(), events)
            }
        };
        let prefix = (!native.normal_text.is_empty()).then_some(Event::Text(native.normal_text));
        Ok(prefix
            .into_iter()
            .chain(native.calls.into_iter().map(Event::ToolCall))
            .chain(events))
    }

    fn raw_id(&self, index: usize) -> Option<String> {
        let id = match self {
            Self::Native(parser) => parser.tool_call_id(index),
            Self::Unified(parser, _) => parser.tool_call_id(index),
        };
        id.map(str::to_owned)
    }

    #[cfg(feature = "parser")]
    pub(crate) fn id(&self, index: usize) -> String {
        self.raw_id(index).unwrap_or_else(super::tool_call_id)
    }
}

/// One completed tool call emitted by [`V2CallStream::push`].
pub(crate) struct V2ToolCall {
    pub index: u32,
    pub id: Option<String>,
    pub name: String,
    pub arguments: String,
}

/// Incremental scanner over [`V2Parser`] shared by `output` and `parser`.
pub(crate) struct V2CallStream {
    parser: V2Parser,
    pending: Option<(usize, Option<String>, String)>,
    emitted: u32,
}

impl V2CallStream {
    pub(crate) fn new(family: &str, tools: &[Tool], guided: bool) -> ParseResult<Self> {
        Ok(Self {
            parser: V2Parser::new(family, tools, guided)?,
            pending: None,
            emitted: 0,
        })
    }

    #[cfg(feature = "parser")]
    pub(crate) fn emitted(&self) -> u32 {
        self.emitted
    }

    /// Feed `text` (and finalize when `flush`), invoking `emit_call` with any
    /// preceding prose and each accepted completed call, and returning trailing
    /// prose after the last call.
    pub(crate) fn push(
        &mut self,
        text: &str,
        flush: bool,
        markers: &[&str],
        accept: impl FnMut(&str) -> bool,
        emit_call: impl FnMut(String, V2ToolCall),
    ) -> String {
        // Only native parsers flatten text around calls. Split at possible closing
        // markers there so streamed prose stays ordered around calls, while
        // unified parsers already return ordered events.
        let split_native = matches!(self.parser, V2Parser::Native(_));
        self.push_inner(text, flush, split_native, markers, accept, emit_call)
    }

    /// Parse a complete unary response without splitting native parsers on `'>'`,
    /// since unary output concatenates all prose into a single string.
    pub(crate) fn parse_unary(
        &mut self,
        text: &str,
        markers: &[&str],
        accept: impl FnMut(&str) -> bool,
        emit_call: impl FnMut(String, V2ToolCall),
    ) -> String {
        self.push_inner(text, true, false, markers, accept, emit_call)
    }

    fn push_inner(
        &mut self,
        text: &str,
        flush: bool,
        split_native: bool,
        markers: &[&str],
        mut accept: impl FnMut(&str) -> bool,
        mut emit_call: impl FnMut(String, V2ToolCall),
    ) -> String {
        let mut normal = String::new();
        if split_native {
            for part in text.split_inclusive('>') {
                self.feed_part(
                    Some(part),
                    markers,
                    &mut normal,
                    &mut accept,
                    &mut emit_call,
                );
            }
        } else if !text.is_empty() {
            self.feed_part(
                Some(text),
                markers,
                &mut normal,
                &mut accept,
                &mut emit_call,
            );
        }
        if flush {
            self.feed_part(None, markers, &mut normal, &mut accept, &mut emit_call);
        }
        // A standalone marker can flush held prose. Drop only the marker chunk.
        if self.emitted != 0
            && markers.contains(&text.trim())
            && let Some(prefix) = normal.strip_suffix(text)
        {
            normal.truncate(prefix.len());
        }
        normal
    }

    fn feed_part(
        &mut self,
        part: Option<&str>,
        markers: &[&str],
        normal: &mut String,
        accept: &mut impl FnMut(&str) -> bool,
        emit_call: &mut impl FnMut(String, V2ToolCall),
    ) {
        // A recovered Hermes call and its trailing prose can arrive in one push.
        let Ok(events) = self
            .parser
            .parse(part, markers)
            .inspect_err(|error| tracing::warn!(%error, "tool call parsing failed"))
        else {
            return;
        };
        for event in events {
            let delta = match event {
                Event::Text(text) | Event::Reasoning(text) => {
                    if normal.is_empty() {
                        *normal = text;
                    } else {
                        normal.push_str(&text);
                    }
                    continue;
                }
                Event::ToolCall(call) => call,
                Event::ToolCallAbandoned { tool_index } => {
                    if self
                        .pending
                        .as_ref()
                        .is_some_and(|(i, _, _)| *i == tool_index)
                    {
                        self.pending = None;
                    }
                    continue;
                }
                Event::MessageStart(_) | Event::MessageEnd => continue,
            };
            let index = delta.tool_index;
            // These scanners advance monotonically. A new index abandons the previous call.
            if self.pending.as_ref().is_some_and(|(i, _, _)| *i != index) {
                self.pending = None;
            }
            let (_, name, arguments) = self
                .pending
                .get_or_insert_with(|| (index, None, String::new()));
            if delta.name.is_some() {
                *name = delta.name;
            }
            if arguments.is_empty() {
                *arguments = delta.arguments;
            } else {
                arguments.push_str(&delta.arguments);
            }
            if !delta.complete {
                continue;
            }
            let (_, name, arguments) = self.pending.take().unwrap();
            let Some(name) = name.filter(|name| accept(name)) else {
                continue;
            };
            // Abandoned provisional calls reserve a V2 index but never reach the wire.
            let call = V2ToolCall {
                index: self.emitted,
                id: self.parser.raw_id(index),
                name,
                arguments,
            };
            emit_call(std::mem::take(normal), call);
            self.emitted += 1;
        }
    }
}
