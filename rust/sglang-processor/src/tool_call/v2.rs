//! Synchronous `dynamo-parsers-v2` tool-call parsing shared by `parser`
//! (`sglang-server`) and `openai` (`sgl-router` / `/generate` lowering).

#[cfg(feature = "openai")]
use std::sync::{Mutex, PoisonError};

use dynamo_parsers_v2::tool_calling::traits::Result as ParseResult;
use dynamo_parsers_v2::{
    self as v2, Tool, ToolParseResult, ToolParser, UnifiedParserEvent as Event, UnifiedParserExt,
};
#[cfg(feature = "openai")]
use serde_json::Value;

#[cfg(feature = "openai")]
use super::{Parsed, ToolCallItem, ToolDetector};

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
#[cfg(feature = "parser")]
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
/// (`parser/tools.rs`) for `qwen` and `hermes`; known upstream `0.11.10`
/// behavioral diffs vs Python `Qwen25Detector` / `HermesDetector` (matching
/// `sglang-server` until resolved in `ai-dynamo/frontend-crates`):
/// - `<tool_call>` matches with or without a trailing `\n` on `qwen`
/// - raw JSON `arguments` spacing and unary whitespace/post-call prose are kept
/// - streaming buffers each tool call until `delta.complete`
///
/// Disqualified families remain fail-closed to Python until upstream
/// `dynamo-parsers-v2` matches SGLang's Python detectors:
/// - `glm47`: `ebnf_full_assistant` grammar unsupported on `/generate`
/// - `glm`: Python `Glm4MoeDetector` differs from V2 `glm47`
/// - `minimax-m2`: V2 bare `<invoke>` prose backoff and value `.trim()`
/// - `minimax-m3`: `parses_without_tools`
/// - `gemma4`: V2 `Marker::BareInvoke` drops prose on `call:name{...}`, wipes
///   bare unquoted strings to `{}`, and drops prose after literal `<|tool_call>`
/// - `kimi_k2`: V2 drops bare-counter IDs, emits non-JSON args as calls, and
///   suppresses trailing prose via `BareRecoveryLatch`
/// - `deepseekv4` / `deepseekv41`: token-ID recipe parsing (`deepseek_output`)
#[cfg(feature = "openai")]
#[derive(Clone, Copy)]
enum OpenAiV2Parser {
    Qwen,
    Hermes,
}

#[cfg(feature = "openai")]
impl OpenAiV2Parser {
    fn from_name(parser: &str) -> Option<Self> {
        match parser {
            "qwen" => Some(Self::Qwen),
            "hermes" => Some(Self::Hermes),
            _ => None,
        }
    }

    fn as_str(self) -> &'static str {
        match self {
            Self::Qwen => "qwen",
            Self::Hermes => "hermes",
        }
    }

    fn family(self) -> &'static str {
        match self {
            Self::Qwen | Self::Hermes => "hermes",
        }
    }

    fn bot_token(self) -> &'static str {
        // Matches `dynamo-parsers-v2` `"hermes"` across both unary and streaming.
        match self {
            Self::Qwen | Self::Hermes => "<tool_call>",
        }
    }

    fn eot_token(self) -> &'static str {
        match self {
            Self::Qwen | Self::Hermes => "</tool_call>",
        }
    }
}

#[cfg(feature = "openai")]
pub(crate) fn supports_openai_tool_parser(parser: &str) -> bool {
    OpenAiV2Parser::from_name(parser).is_some()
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

    #[cfg(feature = "parser")]
    pub(crate) fn id(&self, index: usize) -> String {
        let id = match self {
            Self::Native(parser) => parser.tool_call_id(index),
            Self::Unified(parser, _) => parser.tool_call_id(index),
        };
        id.map(str::to_owned).unwrap_or_else(super::tool_call_id)
    }
}

/// One completed tool call emitted by [`V2CallStream::push`].
pub(crate) struct V2ToolCall {
    pub index: u32,
    #[cfg(feature = "parser")]
    pub id: String,
    pub name: String,
    pub arguments: String,
}

/// Incremental scanner over [`V2Parser`] shared by `parser` and `openai`.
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
        mut accept: impl FnMut(&str) -> bool,
        mut emit_call: impl FnMut(String, V2ToolCall),
    ) -> String {
        let mut normal = String::new();
        // Only native parsers flatten text around calls. Split at possible closing
        // markers there, but let unified parsers return their ordered events.
        let native = matches!(self.parser, V2Parser::Native(_));
        for part in text
            .split_inclusive(|c| native && c == '>')
            .map(Some)
            .chain(flush.then_some(None))
        {
            // A recovered Hermes call and its trailing prose can arrive in one push.
            let Ok(events) = self
                .parser
                .parse(part, markers)
                .inspect_err(|error| tracing::warn!(%error, "tool call parsing failed"))
            else {
                continue;
            };
            for event in events {
                let delta = match event {
                    Event::Text(text) | Event::Reasoning(text) => {
                        if normal.is_empty() {
                            normal = text;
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
                    #[cfg(feature = "parser")]
                    id: self.parser.id(index),
                    name,
                    arguments,
                };
                emit_call(std::mem::take(&mut normal), call);
                self.emitted += 1;
            }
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
}

#[cfg(feature = "openai")]
fn v2_tools_from_values(tools: &[Value]) -> Vec<Tool> {
    tools
        .iter()
        .filter_map(|tool| {
            let function = tool.get("function")?;
            let name = function.get("name")?.as_str()?.to_owned();
            let parameters = function.get("parameters").cloned().unwrap_or(Value::Null);
            let strict = function.get("strict").and_then(Value::as_bool);
            Some(Tool {
                name,
                description: None,
                parameters,
                strict,
            })
        })
        .collect()
}

/// Build a [`ToolDetector`] backed by synchronous `dynamo-parsers-v2` for a
/// qualified Python `--tool-call-parser` name.
#[cfg(feature = "openai")]
pub(crate) fn v2_tool_detector(parser: &str, tools: &[Value]) -> Option<Box<dyn ToolDetector>> {
    let kind = OpenAiV2Parser::from_name(parser)?;
    Some(Box::new(V2ToolDetector {
        kind,
        markers: post_tool_terminal_markers(Some(kind.as_str())),
        tools: v2_tools_from_values(tools),
        stream: Mutex::new(None),
    }))
}

#[cfg(feature = "openai")]
struct V2ToolDetector {
    kind: OpenAiV2Parser,
    markers: &'static [&'static str],
    tools: Vec<Tool>,
    // Lazily constructed on streaming so unary parsing does not allocate twice.
    // Hosts keep responders in `Sync` state; reached only via `get_mut`, so it never contends.
    stream: Mutex<Option<V2CallStream>>,
}

#[cfg(feature = "openai")]
fn accepts_call(family: &str, tools: &[Tool], name: &str) -> bool {
    if name.is_empty() {
        return false;
    }
    if filters_undeclared_tools(family) && !tools.is_empty() {
        tools.iter().any(|tool| tool.name == name)
    } else {
        true
    }
}

#[cfg(feature = "openai")]
impl ToolDetector for V2ToolDetector {
    fn has_tool_call(&self, text: &str) -> bool {
        text.contains(self.kind.bot_token()) || text.contains(self.kind.eot_token())
    }

    fn parse_non_stream(&self, text: &str) -> Parsed {
        if !self.has_tool_call(text) {
            return (text.to_owned(), Vec::new());
        }
        let family = self.kind.family();
        let mut stream = match V2CallStream::new(family, &self.tools, false) {
            Ok(stream) => stream,
            Err(error) => {
                tracing::warn!(%error, family, "v2 tool parser construction failed");
                return (text.to_owned(), Vec::new());
            }
        };
        let mut normal = String::new();
        let mut calls = Vec::new();
        let trailing = stream.push(
            text,
            true,
            self.markers,
            |name| accepts_call(family, &self.tools, name),
            |prose, call| {
                normal.push_str(&prose);
                calls.push(ToolCallItem {
                    tool_index: i64::from(call.index),
                    name: call.name,
                    parameters: call.arguments,
                });
            },
        );
        normal.push_str(&trailing);
        (normal, calls)
    }

    fn parse_stream(&mut self, text: &str, flush: bool) -> Parsed {
        let mut normal = String::new();
        let mut calls = Vec::new();
        for (segment_normal, segment_calls) in self.parse_stream_segments(text, flush) {
            normal.push_str(&segment_normal);
            calls.extend(segment_calls);
        }
        (normal, calls)
    }

    fn parse_stream_segments(&mut self, text: &str, flush: bool) -> Vec<Parsed> {
        let family = self.kind.family();
        let slot = self
            .stream
            .get_mut()
            .unwrap_or_else(PoisonError::into_inner);
        if slot.is_none() {
            match V2CallStream::new(family, &self.tools, false) {
                Ok(stream) => *slot = Some(stream),
                Err(error) => {
                    tracing::warn!(%error, family, "v2 tool parser construction failed");
                    return (!text.is_empty())
                        .then(|| (text.to_owned(), Vec::new()))
                        .into_iter()
                        .collect();
                }
            }
        }
        let stream = slot.as_mut().expect("initialized above");
        let mut segments = Vec::new();
        let trailing = stream.push(
            text,
            flush,
            self.markers,
            |name| accepts_call(family, &self.tools, name),
            |prose, call| {
                segments.push((
                    prose,
                    vec![ToolCallItem {
                        tool_index: i64::from(call.index),
                        name: call.name,
                        parameters: call.arguments,
                    }],
                ));
            },
        );
        if !trailing.is_empty() {
            segments.push((trailing, Vec::new()));
        }
        segments
    }
}

#[cfg(all(test, feature = "openai"))]
mod tests {
    use super::*;
    use serde_json::json;

    fn weather_tools() -> Vec<Value> {
        vec![json!({
            "type": "function",
            "function": {
                "name": "get_weather",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}, "days": {"type": "integer"}}
                }
            }
        })]
    }

    #[test]
    fn v2_tool_detector_qwen_and_hermes_dispatch_and_parse() {
        let tools = weather_tools();
        for (parser, raw, want_normal, want_args) in [
            (
                "qwen",
                "Let me check.\n<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\", \"days\": 3}}\n</tool_call><|im_end|>",
                "Let me check.\n",
                r#"{"city": "Paris", "days": 3}"#,
            ),
            (
                "qwen",
                "<tool_call>{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}</tool_call>",
                "",
                r#"{"city": "Paris"}"#,
            ),
            (
                "hermes",
                "<tool_call>{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Tokyo\"}}</tool_call>",
                "",
                r#"{"city": "Tokyo"}"#,
            ),
        ] {
            let detector = v2_tool_detector(parser, &tools).expect(parser);
            assert!(detector.has_tool_call(raw), "{parser}: {raw}");
            let (normal, calls) = detector.parse_non_stream(raw);
            assert_eq!(normal, want_normal, "{parser}");
            assert_eq!(calls.len(), 1, "{parser}");
            assert_eq!(
                (
                    calls[0].tool_index,
                    calls[0].name.as_str(),
                    calls[0].parameters.as_str()
                ),
                (0, "get_weather", want_args)
            );

            let mut streamed = v2_tool_detector(parser, &tools).expect(parser);
            let split = raw.ceil_char_boundary(raw.len() / 2);
            let (n0, c0) = streamed.parse_stream(&raw[..split], false);
            let (n1, c1) = streamed.parse_stream(&raw[split..], true);
            assert_eq!(format!("{n0}{n1}"), want_normal, "{parser} stream");
            assert_eq!([c0, c1].concat(), calls, "{parser} stream calls");
        }
        let qwen = v2_tool_detector("qwen", &tools).unwrap();
        assert!(!qwen.has_tool_call("Plain prose."));
        assert_eq!(
            qwen.parse_non_stream("Plain prose."),
            ("Plain prose.".into(), Vec::new())
        );
        // Orphan closing tags match `has_tool_call` so unary strips them just like streaming.
        for parser in ["qwen", "hermes"] {
            let orphan = "before</tool_call>after";
            let mut detector = v2_tool_detector(parser, &tools).expect(parser);
            assert!(detector.has_tool_call(orphan), "{parser}");
            assert_eq!(
                detector.parse_non_stream(orphan),
                ("beforeafter".into(), Vec::new()),
                "{parser} unary orphan"
            );
            let stream_segs = detector.parse_stream_segments(orphan, true);
            assert_eq!(
                stream_segs,
                vec![("beforeafter".into(), Vec::new())],
                "{parser} stream orphan"
            );
        }
        // Dynamo aliases and disqualified v2 families stay fail-closed.
        for rejected in ["qwen25", "gemma4"] {
            assert!(v2_tool_detector(rejected, &tools).is_none(), "{rejected}");
        }
    }

    #[test]
    fn v2_tool_detector_segments_and_undeclared_filtering() {
        let tools = weather_tools();
        let mut stream = v2_tool_detector("qwen", &tools).unwrap();
        let segs = stream.parse_stream_segments(
            "Before <tool_call>\n{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Paris\"}} After",
            true,
        );
        assert_eq!(segs.len(), 2, "{segs:?}");
        assert_eq!(segs[0].0, "Before ");
        assert_eq!(segs[0].1.len(), 1);
        assert_eq!(
            (segs[0].1[0].tool_index, segs[0].1[0].name.as_str()),
            (0, "get_weather")
        );
        assert_eq!(segs[1], (" After".into(), Vec::new()));

        // Undeclared calls are filtered before dense numbering on both unary and streaming paths.
        let unknown = "<tool_call>\n{\"name\":\"undeclared\",\"arguments\":{}}\n</tool_call>";
        let known = "<tool_call>\n{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Paris\"}}\n</tool_call>";
        let raw = format!("before {unknown}{known}<|im_end|>");
        let (u_normal, u_calls) = v2_tool_detector("qwen", &tools)
            .unwrap()
            .parse_non_stream(&raw);
        assert_eq!(u_normal, "before ");
        assert_eq!(u_calls.len(), 1);
        assert_eq!(
            (u_calls[0].tool_index, u_calls[0].name.as_str()),
            (0, "get_weather")
        );

        let mut filtered = v2_tool_detector("qwen", &tools).unwrap();
        let s_segs = filtered.parse_stream_segments(&raw, true);
        let s_normal: String = s_segs.iter().map(|(n, _)| n.as_str()).collect();
        let s_calls: Vec<_> = s_segs.into_iter().flat_map(|(_, c)| c).collect();
        assert_eq!(s_normal, "before ");
        assert_eq!(s_calls, u_calls);
    }
}
