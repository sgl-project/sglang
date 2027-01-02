//! Output-parsing guard for `OrFormat(json_answer, tool_calls)` turns
//! (`FunctionCallParser._starts_as_json_answer` and `_KimiAnswerFramingTrimmer`
//! in `function_call/function_call_parser.py`).

use crate::kimi_k3_format::{
    MESSAGE_CLOSE, RESPONSE_CLOSE, RESPONSE_OPEN, TOOLS_OPEN, partial_suffix_len,
    strip_partial_marker_suffix,
};
use crate::py::py_space;
use crate::tool_call::{Parsed, ToolDetector};

const JSON_PRIMITIVE_CHARS: &[u8] = b"0123456789-+eE.truefalsn";

/// Configuration for the answer-or-tools output guard on a single request.
#[derive(Debug, Clone, Copy)]
pub(super) struct AnswerOrToolsGuard {
    pub(super) kimi_k3: bool,
    pub(super) strip_answer_framing: bool,
}

impl AnswerOrToolsGuard {
    /// `FunctionCallParser._starts_as_json_answer`: decide from opening chars
    /// whether this turn is the JSON answer (`Some(true)`), tool calls
    /// (`Some(false)`), or still undecided (`None`).
    fn starts_as_json_answer(self, text: &str) -> Option<bool> {
        let head = text.trim_start_matches(py_space);
        if head.is_empty() {
            return None;
        }
        if self.kimi_k3 {
            if let Some(after_open) = head.strip_prefix(RESPONSE_OPEN) {
                let body = after_open.trim_start_matches(py_space);
                if body.is_empty() {
                    return None;
                }
                if body.starts_with(RESPONSE_CLOSE) {
                    return Some(false);
                }
                if RESPONSE_CLOSE.starts_with(body) {
                    return None;
                }
                return Some(true);
            }
            if RESPONSE_OPEN.starts_with(head) {
                return None;
            }
            if head.starts_with(TOOLS_OPEN) || head.starts_with(RESPONSE_CLOSE) {
                return Some(false);
            }
            if TOOLS_OPEN.starts_with(head) || RESPONSE_CLOSE.starts_with(head) {
                return None;
            }
        }
        Some(is_json_value_start(head))
    }

    /// `FunctionCallParser.strip_answer_outer_markers`.
    fn strip_answer_outer_markers(self, text: &str) -> String {
        if self.strip_answer_framing && self.kimi_k3 {
            let trimmed = strip_response_open(text);
            return KimiAnswerFramingTrimmer::default().feed(trimmed, true);
        }
        text.to_owned()
    }

    /// `serving_chat.py::_process_tool_calls` for an `answer_or_tools` turn:
    /// skip tool parsing on the JSON-answer branch and strip outer framing when
    /// no tool call was detected.
    pub(super) fn parse_non_stream(self, detector: &dyn ToolDetector, text: &str) -> Parsed {
        if self.starts_as_json_answer(text) != Some(true) && detector.has_tool_call(text) {
            return detector.parse_non_stream(text);
        }
        (self.strip_answer_outer_markers(text), Vec::new())
    }
}

fn is_json_value_start(text: &str) -> bool {
    text.chars()
        .next()
        .is_some_and(|ch| matches!(ch, '{' | '[' | '"' | '-' | '0'..='9' | 't' | 'f' | 'n'))
}

fn strip_response_open(text: &str) -> &str {
    let head = text.trim_start_matches(py_space);
    head.strip_prefix(RESPONSE_OPEN).unwrap_or(text)
}

#[derive(Default)]
enum TrimmerMode {
    #[default]
    LeadingWs,
    Structured,
    String,
    Primitive,
    AfterJson,
}

/// `_KimiAnswerFramingTrimmer`: strips Kimi-K3 closing response/message framing
/// strictly after the root JSON answer value ends, leaving marker text inside
/// JSON strings intact.
#[derive(Default)]
struct KimiAnswerFramingTrimmer {
    mode: TrimmerMode,
    depth: usize,
    in_string: bool,
    escape: bool,
    tail_buf: String,
}

impl KimiAnswerFramingTrimmer {
    fn emit_after_json(&mut self, tail: &str, finished: bool) -> String {
        let mut buf = std::mem::take(&mut self.tail_buf);
        buf.push_str(tail);
        let buf = buf.replace(RESPONSE_CLOSE, "").replace(MESSAGE_CLOSE, "");
        if finished {
            return strip_partial_marker_suffix(&buf).to_owned();
        }
        let holdback = partial_suffix_len(&buf, &[RESPONSE_CLOSE, MESSAGE_CLOSE]);
        if holdback > 0 {
            let split = buf.len() - holdback;
            self.tail_buf.push_str(&buf[split..]);
            return buf[..split].to_owned();
        }
        buf
    }

    fn feed(&mut self, text: &str, finished: bool) -> String {
        if matches!(self.mode, TrimmerMode::AfterJson) {
            return self.emit_after_json(text, finished);
        }
        for (idx, ch) in text.char_indices() {
            match self.mode {
                TrimmerMode::LeadingWs => {
                    if matches!(ch, ' ' | '\t' | '\r' | '\n') {
                        continue;
                    }
                    if matches!(ch, '{' | '[') {
                        self.mode = TrimmerMode::Structured;
                        self.depth = 1;
                    } else if ch == '"' {
                        self.mode = TrimmerMode::String;
                    } else if ch.is_ascii() && JSON_PRIMITIVE_CHARS.contains(&(ch as u8)) {
                        self.mode = TrimmerMode::Primitive;
                    } else {
                        self.mode = TrimmerMode::AfterJson;
                        let mut out = text[..idx].to_owned();
                        out.push_str(&self.emit_after_json(&text[idx..], finished));
                        return out;
                    }
                }
                TrimmerMode::Structured => {
                    if self.in_string {
                        if self.escape {
                            self.escape = false;
                        } else if ch == '\\' {
                            self.escape = true;
                        } else if ch == '"' {
                            self.in_string = false;
                        }
                    } else if ch == '"' {
                        self.in_string = true;
                    } else if matches!(ch, '{' | '[') {
                        self.depth += 1;
                    } else if matches!(ch, '}' | ']') {
                        self.depth -= 1;
                        if self.depth == 0 {
                            self.mode = TrimmerMode::AfterJson;
                            let end = idx + ch.len_utf8();
                            let mut out = text[..end].to_owned();
                            out.push_str(&self.emit_after_json(&text[end..], finished));
                            return out;
                        }
                    }
                }
                TrimmerMode::String => {
                    if self.escape {
                        self.escape = false;
                    } else if ch == '\\' {
                        self.escape = true;
                    } else if ch == '"' {
                        self.mode = TrimmerMode::AfterJson;
                        let end = idx + ch.len_utf8();
                        let mut out = text[..end].to_owned();
                        out.push_str(&self.emit_after_json(&text[end..], finished));
                        return out;
                    }
                }
                TrimmerMode::Primitive => {
                    if !ch.is_ascii() || !JSON_PRIMITIVE_CHARS.contains(&(ch as u8)) {
                        self.mode = TrimmerMode::AfterJson;
                        let mut out = text[..idx].to_owned();
                        out.push_str(&self.emit_after_json(&text[idx..], finished));
                        return out;
                    }
                }
                TrimmerMode::AfterJson => unreachable!(),
            }
        }
        text.to_owned()
    }
}

enum BranchState {
    Undecided,
    Answer,
    Tools,
}

/// Streaming wrapper around a `ToolDetector` for `answer_or_tools` turns.
pub(super) struct AnswerOrToolsDetector {
    inner: Box<dyn ToolDetector>,
    guard: AnswerOrToolsGuard,
    state: BranchState,
    buf: String,
    trimmer: Option<KimiAnswerFramingTrimmer>,
}

impl AnswerOrToolsDetector {
    pub(super) fn new(inner: Box<dyn ToolDetector>, guard: AnswerOrToolsGuard) -> Self {
        Self {
            inner,
            guard,
            state: BranchState::Undecided,
            buf: String::new(),
            trimmer: None,
        }
    }

    fn emit_answer_chunk(&mut self, text: &str, finished: bool) -> String {
        if !self.guard.strip_answer_framing || !self.guard.kimi_k3 {
            return text.to_owned();
        }
        self.trimmer
            .get_or_insert_with(KimiAnswerFramingTrimmer::default)
            .feed(text, finished)
    }
}

impl ToolDetector for AnswerOrToolsDetector {
    fn has_tool_call(&self, text: &str) -> bool {
        self.guard.starts_as_json_answer(text) != Some(true) && self.inner.has_tool_call(text)
    }

    fn parse_non_stream(&self, text: &str) -> Parsed {
        self.guard.parse_non_stream(&*self.inner, text)
    }

    fn parse_stream(&mut self, text: &str, flush: bool) -> Parsed {
        match self.state {
            BranchState::Answer => (self.emit_answer_chunk(text, flush), Vec::new()),
            BranchState::Undecided => {
                self.buf.push_str(text);
                match self.guard.starts_as_json_answer(&self.buf) {
                    None => {
                        if flush {
                            let flushed = std::mem::take(&mut self.buf);
                            self.state = BranchState::Answer;
                            (self.guard.strip_answer_outer_markers(&flushed), Vec::new())
                        } else {
                            (String::new(), Vec::new())
                        }
                    }
                    Some(true) => {
                        let buffered = std::mem::take(&mut self.buf);
                        self.state = BranchState::Answer;
                        let body = if self.guard.strip_answer_framing && self.guard.kimi_k3 {
                            strip_response_open(&buffered)
                        } else {
                            &buffered
                        };
                        (self.emit_answer_chunk(body, flush), Vec::new())
                    }
                    Some(false) => {
                        let buffered = std::mem::take(&mut self.buf);
                        self.state = BranchState::Tools;
                        self.inner.parse_stream(&buffered, flush)
                    }
                }
            }
            BranchState::Tools => self.inner.parse_stream(text, flush),
        }
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;
    use crate::tool_call::tool_detector;

    fn kimi_guard(strip_answer_framing: bool) -> AnswerOrToolsGuard {
        AnswerOrToolsGuard {
            kimi_k3: true,
            strip_answer_framing,
        }
    }

    /// Without `--reasoning-parser kimi_k3`, the guard strips outer response
    /// and message framing strictly after the root JSON value (structured,
    /// string, or primitive, including escapes, UTF-8, partial suffixes, and
    /// undecided flushes) while keeping literal XTML markers inside JSON strings.
    #[test]
    fn kimi_answer_trimmer_preserves_embedded_markers_across_stream_chunks() {
        let tools = vec![json!({
            "type": "function",
            "function": {"name": "ping", "parameters": {"type": "object"}}
        })];
        let guard = kimi_guard(true);
        let cases: &[(&[&str], &str)] = &[
            (
                &[
                    "<|open|>res",
                    "ponse<|sep|>  ",
                    r#"{"note":"<|open|>tools<|sep|>"#,
                    r#"<|close|>response<|sep|>"}<|close|>res"#,
                    "ponse<|sep|><|close|>mes",
                    "sage<|sep|>",
                ],
                r#"  {"note":"<|open|>tools<|sep|><|close|>response<|sep|>"}"#,
            ),
            (
                &[
                    "<|open|>response<|sep|>\"hi \\\"",
                    "\\\\\"<|close|>response",
                ],
                r#""hi \"\\""#,
            ),
            (
                &[
                    "<|open|>response<|sep|>42",
                    "test\u{00e9}<|close|>response<|sep|><|close|>",
                ],
                "42test\u{00e9}",
            ),
            (&["<|open|>res", "ponse<|sep|>  "], "  "),
        ];
        for &(chunks, expected) in cases {
            let full = chunks.concat();
            assert_eq!(guard.strip_answer_outer_markers(&full), expected, "{full}");
            let mut detector =
                AnswerOrToolsDetector::new(tool_detector("kimi_k3", &tools).unwrap(), guard);
            let mut out = String::new();
            for (i, chunk) in chunks.iter().enumerate() {
                let (normal, calls) = detector.parse_stream(chunk, i + 1 == chunks.len());
                assert!(calls.is_empty(), "{calls:?}");
                out.push_str(&normal);
            }
            assert_eq!(out, expected, "{chunks:?}");
        }
        // With `strip_answer_framing: false`, streaming leaves already-stripped
        // JSON answers untouched while still suppressing embedded tool markers.
        let mut raw_detector = AnswerOrToolsDetector::new(
            tool_detector("kimi_k3", &tools).unwrap(),
            kimi_guard(false),
        );
        let (a, c1) = raw_detector.parse_stream(r#"{"note":"<|open|>tools"#, false);
        let (b, c2) = raw_detector.parse_stream(r#"<|sep|>"}"#, true);
        assert!(c1.is_empty() && c2.is_empty());
        assert_eq!(a + &b, r#"{"note":"<|open|>tools<|sep|>"}"#);
    }

    /// An empty response block followed by a tools block routes to the tool
    /// detector even when split across undecided chunks.
    #[test]
    fn kimi_undecided_prefix_routes_empty_response_to_tool_detector() {
        let tools = vec![json!({
            "type": "function",
            "function": {"name": "ping", "parameters": {"type": "object"}}
        })];
        let inner = tool_detector("kimi_k3", &tools).unwrap();
        let mut detector = AnswerOrToolsDetector::new(inner, kimi_guard(true));
        let chunks = [
            "<|open|>response<|sep|>  ",
            "<|close|>res",
            "ponse<|sep|><|open|>tools<|sep|>",
            "<|open|>call tool=\"ping\" index=\"1\"<|sep|><|close|>call<|sep|><|close|>tools<|sep|>",
        ];
        let mut normal = String::new();
        let mut calls = Vec::new();
        for (i, chunk) in chunks.iter().enumerate() {
            let (chunk_normal, chunk_calls) = detector.parse_stream(chunk, i + 1 == chunks.len());
            normal.push_str(&chunk_normal);
            calls.extend(chunk_calls);
        }
        assert_eq!(normal, "  ");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "ping");
    }
}
