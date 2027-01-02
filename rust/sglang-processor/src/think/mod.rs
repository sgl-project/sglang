//! SGLang's `BaseReasoningFormatDetector` (`parser/reasoning_parser.py`),
//! for the parser names `models/` ports. Free of Dynamo, so the `openai`
//! layer uses it without the `parser` feature.

mod models;

use std::collections::{HashMap, HashSet};

#[cfg(feature = "openai")]
use serde_json::{Map, Value};

pub use self::models::prompt_starts_in_reasoning;
pub(crate) use self::models::think_config;
use self::models::{BeamThinkDetector, KimiK3Detector};
use crate::beam_format;
use crate::beam_format::{BeamGrammarStart, BeamThinkingClosers};
use crate::kimi_k3_format;

pub const GEMMA4_REASONING_START: &str = "<|channel>thought\n";

#[derive(Debug, Clone, Default)]
pub struct BeamReasoningOptions {
    pub constrained: bool,
    /// JSON-typed tool parameter keys per tool when constrained (`parser/chat_parsing/response_parser.py:ResponseParser._json_keys`).
    pub json_keys: HashMap<String, HashSet<String>>,
    pub grammar_start: Option<BeamGrammarStart>,
    pub thinking_closers: BeamThinkingClosers,
}

/// The request settings Python passes its reasoning parser. Dynamo-backed
/// names only honour `force_reasoning`; `None` keeps the parser's default.
#[derive(Debug, Clone)]
pub struct ReasoningOptions {
    pub force_reasoning: Option<bool>,
    pub stream_reasoning: bool,
    /// The final assistant message continued under `continue_final_message`.
    pub previous_content: Option<String>,
    /// The rendered prompt text (including any continuation) for prefix-aware
    /// detectors (`parser/reasoning_parser.py`).
    pub rendered_prefix: Option<String>,
    pub force_nonempty_content: bool,
    pub beam: BeamReasoningOptions,
}

impl Default for ReasoningOptions {
    fn default() -> Self {
        Self {
            force_reasoning: None,
            stream_reasoning: true,
            previous_content: None,
            rendered_prefix: None,
            force_nonempty_content: false,
            beam: BeamReasoningOptions::default(),
        }
    }
}

/// The detector one `--reasoning-parser` name selects.
#[derive(Debug, Clone, Copy)]
pub(crate) enum ThinkConfig {
    /// `BaseReasoningFormatDetector` over these tokens.
    Tags(TagConfig),
    /// `KimiK3Detector`, which overrides the base splitting.
    KimiK3,
    Beam,
}

impl ThinkConfig {
    /// The detector's `reasoning_default`.
    #[cfg(feature = "openai")]
    pub(crate) fn reasoning_default(&self) -> ReasoningDefault {
        match self {
            ThinkConfig::Tags(tags) => tags.reasoning_default,
            ThinkConfig::KimiK3 => ReasoningDefault::on_unless("thinking"),
            ThinkConfig::Beam => ReasoningDefault::always(),
        }
    }

    /// The detector's `think_start_token` and `think_end_token`.
    pub(crate) fn think_tokens(&self) -> [&'static str; 2] {
        match self {
            ThinkConfig::Tags(tags) => [tags.start, tags.end],
            ThinkConfig::KimiK3 => [kimi_k3_format::THINK_OPEN, kimi_k3_format::THINK_CLOSE],
            ThinkConfig::Beam => [beam_format::THINK_OPEN, beam_format::THINK_END],
        }
    }

    /// Whether a continued assistant prefix leaves generation inside reasoning.
    pub(crate) fn continuation_in_reasoning(
        &self,
        previous_content: &str,
        default_in_reasoning: bool,
    ) -> bool {
        let [start, end] = self.think_tokens();
        markers_leave_reasoning_open(start, end, previous_content, default_in_reasoning)
    }
}

/// Whether `previous_content` leaves generation inside reasoning for `reasoning_parser`.
pub fn continuation_in_reasoning(
    reasoning_parser: &str,
    previous_content: &str,
    default_in_reasoning: bool,
) -> bool {
    if reasoning_parser.eq_ignore_ascii_case("qwen4") {
        return default_in_reasoning && !previous_content.contains("</think>");
    }
    if let Some(config) = think_config(reasoning_parser) {
        return config.continuation_in_reasoning(previous_content, default_in_reasoning);
    }
    let Some([start, end]) = models::dynamo_think_tokens(reasoning_parser) else {
        return default_in_reasoning;
    };
    markers_leave_reasoning_open(start, end, previous_content, default_in_reasoning)
}

pub(crate) fn markers_leave_reasoning_open(
    start: &str,
    end: &str,
    previous_content: &str,
    default_in_reasoning: bool,
) -> bool {
    let last_start = (!start.is_empty())
        .then(|| previous_content.rfind(start))
        .flatten();
    let last_end = (!end.is_empty())
        .then(|| previous_content.rfind(end))
        .flatten();
    match (last_start, last_end) {
        (Some(s), Some(e)) => s > e,
        (Some(_), None) => true,
        (None, Some(_)) => false,
        (None, None) => default_in_reasoning,
    }
}

/// Streaming and one-shot reasoning splitting for one choice.
#[derive(Debug, Clone)]
pub(crate) enum ThinkDetector {
    Tags(TagDetector),
    KimiK3(KimiK3Detector),
    Beam(BeamThinkDetector),
}

impl ThinkDetector {
    pub(crate) fn new(config: ThinkConfig, options: &ReasoningOptions) -> Self {
        match config {
            ThinkConfig::Tags(tags) => Self::Tags(TagDetector::new(tags, options)),
            ThinkConfig::KimiK3 => Self::KimiK3(KimiK3Detector::new(options)),
            ThinkConfig::Beam => Self::Beam(BeamThinkDetector::new(options)),
        }
    }

    /// `detect_and_parse`: `(reasoning_text, normal_text)` of a whole output.
    pub(crate) fn parse(&mut self, text: &str) -> (String, String) {
        match self {
            Self::Tags(detector) => detector.parse(text),
            Self::KimiK3(detector) => detector.parse(text),
            Self::Beam(detector) => detector.parse(text),
        }
    }

    /// `parse_streaming_increment`: the `(reasoning, normal)` delta of one chunk.
    pub(crate) fn push(&mut self, text: &str) -> (String, String) {
        match self {
            Self::Tags(detector) => detector.push(text),
            Self::KimiK3(detector) => detector.push(text),
            Self::Beam(detector) => detector.push(text),
        }
    }

    /// `finish`: flush what the stream still holds when it ends.
    pub(crate) fn finish(&mut self) -> (String, String) {
        match self {
            Self::Tags(detector) => detector.finish(),
            Self::KimiK3(detector) => detector.finish(),
            Self::Beam(detector) => detector.finish(),
        }
    }

    #[cfg(feature = "openai")]
    pub(crate) fn answer_opened(&self) -> bool {
        match self {
            Self::Beam(detector) => detector.answer_opened(),
            Self::Tags(_) | Self::KimiK3(_) => false,
        }
    }
}

/// The tokens one `--reasoning-parser` configures the base detector with.
#[derive(Debug, Clone, Copy)]
pub(crate) struct TagConfig {
    pub start: &'static str,
    pub end: &'static str,
    pub tool_start: Option<&'static str>,
    pub tool_start_at_line_start: bool,
    // Read only by the OpenAI layer.
    #[cfg_attr(not(feature = "openai"), allow(dead_code))]
    pub reasoning_default: ReasoningDefault,
}

/// A detector's `reasoning_default`: default `on`, toggled by `kwarg` when set,
/// or unconditional when `kwarg` is `None`.
#[derive(Debug, Clone, Copy)]
#[cfg_attr(not(feature = "openai"), allow(dead_code))]
pub(crate) struct ReasoningDefault {
    pub kwarg: Option<&'static str>,
    pub on: bool,
}

impl ReasoningDefault {
    pub(crate) const fn on_unless(kwarg: &'static str) -> Self {
        Self {
            kwarg: Some(kwarg),
            on: true,
        }
    }

    #[cfg(feature = "openai")]
    pub(crate) const fn off_unless(kwarg: &'static str) -> Self {
        Self {
            kwarg: Some(kwarg),
            on: false,
        }
    }

    #[cfg(feature = "openai")]
    pub(crate) const fn always() -> Self {
        Self {
            kwarg: None,
            on: true,
        }
    }

    /// `_get_reasoning_from_request` for a template without a reasoning config.
    #[cfg(feature = "openai")]
    pub(crate) fn enabled(&self, kwargs: &Map<String, Value>) -> bool {
        match self.kwarg.and_then(|kwarg| kwargs.get(kwarg)) {
            Some(Value::Bool(enabled)) => *enabled,
            _ => self.on,
        }
    }
}

/// Streaming and one-shot `<think>` splitting, as SGLang's base detector does it.
#[derive(Debug, Clone)]
pub(crate) struct TagDetector {
    start: &'static str,
    end: &'static str,
    tool_start: Option<&'static str>,
    tool_start_at_line_start: bool,
    in_reasoning: bool,
    stream_reasoning: bool,
    force_nonempty_content: bool,
    previous_content: String,
    buffer: String,
    streamed_reasoning_tail: String,
    tool_start_tail: String,
    stripped_think_start: bool,
    accumulated_reasoning: String,
}

impl TagDetector {
    pub(crate) fn new(config: TagConfig, options: &ReasoningOptions) -> Self {
        let previous_content = options.previous_content.clone().unwrap_or_default();
        let in_reasoning = markers_leave_reasoning_open(
            config.start,
            config.end,
            &previous_content,
            options.force_reasoning.unwrap_or(false),
        );
        Self {
            start: config.start,
            end: config.end,
            tool_start: config.tool_start,
            tool_start_at_line_start: config.tool_start_at_line_start,
            in_reasoning,
            stream_reasoning: options.stream_reasoning,
            force_nonempty_content: options.force_nonempty_content,
            previous_content,
            buffer: String::new(),
            streamed_reasoning_tail: String::new(),
            tool_start_tail: String::new(),
            stripped_think_start: false,
            accumulated_reasoning: String::new(),
        }
    }

    /// `detect_and_parse`: `(reasoning_text, normal_text)` of a whole output.
    pub(crate) fn parse(&mut self, text: &str) -> (String, String) {
        let split = self.parse_impl(text);
        self.nonempty_content(split)
    }

    fn parse_impl(&mut self, text: &str) -> (String, String) {
        let in_reasoning = self.in_reasoning
            || text
                .split_once(self.start)
                .is_some_and(|(prefix, _)| self.find_tool_start(prefix, "").is_none());
        if !in_reasoning {
            return (String::new(), text.to_owned());
        }
        let mut processed = text;
        while let Some(rest) = processed.strip_prefix(self.start) {
            processed = rest;
        }
        let end = processed.split_once(self.end);
        // BaseReasoningFormatDetector.detect_and_parse stops at the first marker.
        if self.in_reasoning || !self.previous_content.contains(self.end) {
            if let Some(idx) = self.find_tool_start(processed, "")
                && end.is_none_or(|(reasoning, _)| idx < reasoning.len())
            {
                return (processed[..idx].to_owned(), processed[idx..].to_owned());
            }
            if end.is_none() {
                return (
                    self.strip_partial_tool_start(processed, "").to_owned(),
                    String::new(),
                );
            }
        }
        match end {
            Some((reasoning, normal)) => (reasoning.to_owned(), normal.to_owned()),
            None => (String::new(), processed.to_owned()),
        }
    }

    /// `parse_streaming_increment`: the `(reasoning, normal)` delta of one chunk.
    pub(crate) fn push(&mut self, text: &str) -> (String, String) {
        let split = self.push_impl(text);
        if self.force_nonempty_content {
            if self.in_reasoning {
                self.accumulated_reasoning.push_str(&split.0);
            } else {
                self.accumulated_reasoning.clear();
            }
        }
        split
    }

    fn push_impl(&mut self, text: &str) -> (String, String) {
        // The template may open reasoning without a generated <think>. Once
        // a tool starts, a later <think> is part of its arguments.
        if !self.stripped_think_start
            && let Some(token) = self.tool_start
        {
            // A reasoning end can flush part of the marker before it is complete.
            let tail = &mut self.tool_start_tail;
            tail.push_str(text);
            if let Some((prefix, _)) = tail.split_once(token)
                && !prefix.contains(self.start)
            {
                self.stripped_think_start = true;
                self.tool_start_tail = String::new();
            } else if let Some((i, ch)) = tail.char_indices().rev().nth(token.len() - 1) {
                tail.drain(..i + ch.len_utf8());
            }
        }
        self.buffer.push_str(text);
        let mut current = self.buffer.clone();
        let partial = [Some(self.start), Some(self.end), self.tool_start]
            .into_iter()
            .flatten()
            .any(|token| token.starts_with(current.as_str()) && token != current);
        if partial {
            return Default::default();
        }
        if !self.stripped_think_start && current.contains(self.start) {
            current = current.replacen(self.start, "", 1);
            self.buffer = current.clone();
            self.stripped_think_start = true;
            self.in_reasoning = true;
        }
        if self.in_reasoning {
            let end = current.find(self.end);
            if let Some(idx) = self.find_tool_start(&current, &self.streamed_reasoning_tail)
                && end.is_none_or(|end| idx < end)
            {
                self.buffer.clear();
                self.in_reasoning = false;
                return (current[..idx].to_owned(), current[idx..].to_owned());
            }
            if let Some(idx) = end {
                self.buffer.clear();
                self.in_reasoning = false;
                return (
                    current[..idx].to_owned(),
                    current[idx + self.end.len()..].to_owned(),
                );
            }
            if !self.stream_reasoning {
                return Default::default();
            }
            let mut holdback_tokens = vec![self.end];
            holdback_tokens.extend(self.tool_start);
            if !self.stripped_think_start {
                holdback_tokens.push(self.start);
            }
            let holdback = holdback_tokens
                .into_iter()
                .map(|token| ends_with_partial_token(&current, token))
                .max()
                .unwrap_or(0);
            let (reasoning, held) = current.split_at(current.len() - holdback);
            self.buffer = held.to_owned();
            if let Some(last) = reasoning.chars().last() {
                self.streamed_reasoning_tail = last.to_string();
            }
            return (reasoning.to_owned(), String::new());
        }
        self.buffer.clear();
        (String::new(), current)
    }

    /// `finish`: flush what the stream still holds when it ends.
    pub(crate) fn finish(&mut self) -> (String, String) {
        if !self.in_reasoning {
            return (String::new(), std::mem::take(&mut self.buffer));
        }
        let buffer = std::mem::take(&mut self.buffer);
        let buffer = buffer
            .strip_prefix(self.start)
            .unwrap_or(&buffer)
            .to_owned();
        let tail = self.streamed_reasoning_tail.clone();
        let buffer = self.strip_partial_tool_start(&buffer, &tail).to_owned();
        if self.force_nonempty_content {
            let normal = std::mem::take(&mut self.accumulated_reasoning) + &buffer;
            return (String::new(), normal);
        }
        (buffer, String::new())
    }

    fn nonempty_content(&self, (reasoning, normal): (String, String)) -> (String, String) {
        match self.force_nonempty_content && normal.is_empty() {
            true => (normal, reasoning),
            false => (reasoning, normal),
        }
    }

    /// The first tool-start token that interrupts reasoning; `preceded_by` is
    /// the character before `text`.
    fn find_tool_start(&self, text: &str, preceded_by: &str) -> Option<usize> {
        let token = self.tool_start?;
        let mut from = 0;
        while let Some(found) = text[from..].find(token) {
            let idx = from + found;
            let prev = text[..idx].chars().last().map(String::from);
            let prev = prev.as_deref().unwrap_or(preceded_by);
            if !self.tool_start_at_line_start || prev.is_empty() || prev == "\n" {
                return Some(idx);
            }
            from = idx + token.chars().next().map_or(1, char::len_utf8);
        }
        None
    }

    /// Drop a trailing partial tool-start token that begins a line.
    fn strip_partial_tool_start<'a>(&self, text: &'a str, preceded_by: &str) -> &'a str {
        let Some(token) = self.tool_start.filter(|_| self.tool_start_at_line_start) else {
            return text;
        };
        let n = ends_with_partial_token(text, token);
        if n == 0 {
            return text;
        }
        let start = text.len() - n;
        let prev = text[..start].chars().last().map(String::from);
        match prev.as_deref().unwrap_or(preceded_by) {
            "" | "\n" => &text[..start],
            _ => text,
        }
    }
}

/// Byte length of the longest suffix of `buffer` that is a strict prefix of `token`.
fn ends_with_partial_token(buffer: &str, token: &str) -> usize {
    let max = buffer
        .chars()
        .count()
        .min(token.chars().count().saturating_sub(1));
    let starts: Vec<usize> = buffer.char_indices().map(|(i, _)| i).collect();
    (1..=max)
        .rev()
        .map(|n| starts[starts.len() - n])
        .find(|&start| token.starts_with(&buffer[start..]))
        .map_or(0, |start| buffer.len() - start)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stream_detector<'a>(
        config: ThinkConfig,
        options: &ReasoningOptions,
        chunks: impl IntoIterator<Item = &'a str>,
    ) -> (String, String) {
        let mut detector = ThinkDetector::new(config, options);
        let (mut reasoning, mut normal) = (String::new(), String::new());
        for chunk in chunks {
            let (r, n) = detector.push(chunk);
            reasoning.push_str(&r);
            normal.push_str(&n);
        }
        let (r, n) = detector.finish();
        reasoning.push_str(&r);
        normal.push_str(&n);
        (reasoning, normal)
    }

    fn one_char_chunks(text: &str) -> Vec<&str> {
        let mut bounds: Vec<usize> = text.char_indices().map(|(i, _)| i).collect();
        bounds.push(text.len());
        bounds.windows(2).map(|w| &text[w[0]..w[1]]).collect()
    }

    #[test]
    fn continuation_in_reasoning_tracks_dynamo_backed_parser_markers() {
        assert!(continuation_in_reasoning("minimax-m3", "still", true));
        assert!(!continuation_in_reasoning(
            "minimax-m3",
            "done</mm:think>\nAnswer: ",
            true
        ));
        assert!(continuation_in_reasoning(
            "MINIMAX-M3",
            "done</mm:think><mm:think>again",
            false
        ));
        assert!(!continuation_in_reasoning("minimax-m3", "plain", false));

        assert!(continuation_in_reasoning(
            "DeepSeek-V4",
            "<think>reopened",
            false
        ));
        assert!(!continuation_in_reasoning(
            "deepseek-v41",
            "done</think>ok",
            true
        ));

        assert!(continuation_in_reasoning(
            "gemma4",
            "<|channel>thought\nstep 1",
            false
        ));
        assert!(!continuation_in_reasoning(
            "gemma4",
            "<|channel>thought\nstep 1<channel|>answer",
            true
        ));

        // Qwen4 closes reasoning on `</think>` in previous_content, never reopens on `<think>`.
        assert!(!continuation_in_reasoning("qwen4", "<think>literal", false));
        assert!(continuation_in_reasoning("qwen4", "still", true));
        assert!(!continuation_in_reasoning(
            "qwen4",
            "done</think>answer",
            true
        ));
        assert!(!continuation_in_reasoning(
            "QWEN4",
            "done</think>answer",
            true
        ));
    }

    #[test]
    fn think_end_before_tool_call_splits_at_think_end() {
        let config = think_config("glm45").unwrap();
        let forced = ReasoningOptions {
            force_reasoning: Some(true),
            stream_reasoning: true,
            ..Default::default()
        };
        let sample = "<think>plan αβγ</think><tool_call>fn()</tool_call>";
        let expected = (
            "plan αβγ".to_owned(),
            "<tool_call>fn()</tool_call>".to_owned(),
        );
        assert_eq!(ThinkDetector::new(config, &forced).parse(sample), expected);
        assert_eq!(stream_detector(config, &forced, [sample]), expected);
        assert_eq!(
            stream_detector(config, &forced, one_char_chunks(sample)),
            expected
        );
    }

    #[test]
    fn tool_argument_keeps_literal_think() {
        let balanced = "x<think>y</think>z";
        for (thinking, prefix, value, reasoning, visible) in [
            (false, "", balanced, "", ""),
            (false, "answer", balanced, "", "answer"),
            (false, "answer", "x<think>y", "", "answer"),
            (true, "plan", "x<think>y", "plan", ""),
            (true, "plan</think>", balanced, "plan", ""),
            (true, "<think>plan</think>", balanced, "plan", ""),
        ] {
            let call = format!(
                "<tool_call>write<arg_key>text</arg_key><arg_value>{value}</arg_value></tool_call>"
            );
            let text = format!("{prefix}{call}");
            let expected = (reasoning.to_owned(), format!("{visible}{call}"));
            let options = ReasoningOptions {
                force_reasoning: Some(thinking),
                ..Default::default()
            };
            let (left, right) = text.split_at(prefix.len() + 3);
            for name in ["glm45", "qwen3"] {
                let config = think_config(name).unwrap();
                assert_eq!(ThinkDetector::new(config, &options).parse(&text), expected);
                for chunks in [
                    vec![text.as_str()],
                    vec![left, right],
                    one_char_chunks(&text),
                ] {
                    assert_eq!(stream_detector(config, &options, chunks), expected);
                }
            }
        }
    }

    #[test]
    fn kimi_k3_finish_preserves_delayed_think_close_in_tools_passthrough() {
        let config = think_config("kimi_k3").unwrap();
        let forced = ReasoningOptions {
            force_reasoning: Some(true),
            stream_reasoning: true,
            ..Default::default()
        };

        // Inside tools passthrough, finish() flushes a held partial `<|close|>think` intact.
        let in_tools = "<|close|>response<|sep|>ans<|open|>tools<|sep|>raw<|close|>think";
        assert_eq!(
            stream_detector(config, &forced, one_char_chunks(in_tools)),
            (
                String::new(),
                "ans<|open|>tools<|sep|>raw<|close|>think".to_owned()
            )
        );
    }
}
