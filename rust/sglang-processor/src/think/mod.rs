//! SGLang's `BaseReasoningFormatDetector` (`parser/reasoning_parser.py`),
//! for the parser names `models/` ports. Free of Dynamo, so the `openai`
//! layer uses it without the `parser` feature.

mod models;

#[cfg(feature = "openai")]
use serde_json::{Map, Value};

pub use self::models::prompt_starts_in_reasoning;
pub(crate) use self::models::think_config;
use self::models::{
    BeamThinkDetector, KimiK3Detector, MiniMaxM3Detector, MuseDetector, Qwen4Detector,
    Step5Detector,
};
#[cfg(feature = "openai")]
pub(crate) use self::models::{openai_think_config, request_thinking_config};
use crate::beam_format;
use crate::kimi_k3_format;

pub const GEMMA4_REASONING_START: &str = "<|channel>thought\n";

/// The request settings Python passes its reasoning parser. Dynamo-backed
/// names only honour `force_reasoning`; `None` keeps the parser's default.
#[derive(Debug, Clone)]
pub struct ReasoningOptions {
    pub force_reasoning: Option<bool>,
    pub stream_reasoning: bool,
    /// The final assistant message continued under `continue_final_message`.
    pub previous_content: Option<String>,
    pub force_nonempty_content: bool,
}

impl Default for ReasoningOptions {
    fn default() -> Self {
        Self {
            force_reasoning: None,
            stream_reasoning: true,
            previous_content: None,
            force_nonempty_content: false,
        }
    }
}

/// The detector one `--reasoning-parser` name selects.
#[derive(Debug, Clone, Copy)]
pub(crate) enum ThinkConfig {
    /// `BaseReasoningFormatDetector` / `_ThinkToolCallDetector` over these tokens.
    Tags(TagConfig),
    /// `KimiK3Detector`, which overrides the base splitting.
    KimiK3,
    Beam,
    MiniMaxM3,
    Muse,
    Qwen4,
    Step5,
}

impl ThinkConfig {
    /// The detector's `reasoning_default`.
    #[cfg(feature = "openai")]
    pub(crate) fn reasoning_default(&self) -> ReasoningDefault {
        match self {
            ThinkConfig::Tags(tags) => tags.reasoning_default,
            ThinkConfig::KimiK3 => ReasoningDefault::on_unless("thinking"),
            ThinkConfig::Beam | ThinkConfig::MiniMaxM3 | ThinkConfig::Muse | ThinkConfig::Step5 => {
                ReasoningDefault::always()
            }
            ThinkConfig::Qwen4 => ReasoningDefault::on_unless("enable_thinking"),
        }
    }

    /// The detector's `think_start_token` and `think_end_token`.
    pub(crate) fn think_tokens(&self) -> [&'static str; 2] {
        match self {
            ThinkConfig::Tags(tags) => [tags.start, tags.end],
            ThinkConfig::KimiK3 => [kimi_k3_format::THINK_OPEN, kimi_k3_format::THINK_CLOSE],
            ThinkConfig::Beam => [beam_format::THINK_OPEN, beam_format::THINK_END],
            ThinkConfig::MiniMaxM3 => models::MINIMAX_M3_TOKENS,
            ThinkConfig::Muse => models::MUSE_TOKENS,
            ThinkConfig::Qwen4 => models::QWEN4_TOKENS,
            ThinkConfig::Step5 => models::STEP5_TOKENS,
        }
    }

    /// Whether a continued assistant prefix leaves generation inside reasoning.
    pub(crate) fn continuation_in_reasoning(
        &self,
        previous_content: &str,
        default_in_reasoning: bool,
    ) -> bool {
        match self {
            ThinkConfig::Qwen4 => default_in_reasoning && !previous_content.contains("</think>"),
            ThinkConfig::Step5 => {
                let [start, end] = self.think_tokens();
                markers_leave_reasoning_open(start, end, previous_content, true)
                    && !previous_content.contains(models::STEP5_TOOL_START)
            }
            ThinkConfig::Tags(tags) => {
                let default = match tags.force {
                    ForceMode::AlwaysTrue => true,
                    ForceMode::AlwaysFalse => false,
                    ForceMode::Optional | ForceMode::DefaultTrue => default_in_reasoning,
                };
                markers_leave_reasoning_open(tags.start, tags.end, previous_content, default)
            }
            _ => {
                let [start, end] = self.think_tokens();
                markers_leave_reasoning_open(start, end, previous_content, default_in_reasoning)
            }
        }
    }
}

/// Whether `previous_content` leaves generation inside reasoning for `reasoning_parser`.
pub fn continuation_in_reasoning(
    reasoning_parser: &str,
    previous_content: &str,
    default_in_reasoning: bool,
) -> bool {
    let Some(config) = think_config(reasoning_parser) else {
        return default_in_reasoning;
    };
    config.continuation_in_reasoning(previous_content, default_in_reasoning)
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
    MiniMaxM3(MiniMaxM3Detector),
    Muse(MuseDetector),
    Qwen4(Qwen4Detector),
    Step5(Step5Detector),
}

impl ThinkDetector {
    pub(crate) fn new(config: ThinkConfig, options: &ReasoningOptions) -> Self {
        match config {
            ThinkConfig::Tags(tags) => Self::Tags(TagDetector::new(tags, options)),
            ThinkConfig::KimiK3 => Self::KimiK3(KimiK3Detector::new(options)),
            ThinkConfig::Beam => Self::Beam(BeamThinkDetector::new(options)),
            ThinkConfig::MiniMaxM3 => Self::MiniMaxM3(MiniMaxM3Detector::new(options)),
            ThinkConfig::Muse => Self::Muse(MuseDetector::new(options)),
            ThinkConfig::Qwen4 => Self::Qwen4(Qwen4Detector::new(options)),
            ThinkConfig::Step5 => Self::Step5(Step5Detector::new(options)),
        }
    }

    /// `detect_and_parse`: `(reasoning_text, normal_text)` of a whole output.
    pub(crate) fn parse(&mut self, text: &str) -> (String, String) {
        match self {
            Self::Tags(detector) => detector.parse(text),
            Self::KimiK3(detector) => detector.parse(text),
            Self::Beam(detector) => detector.parse(text),
            Self::MiniMaxM3(detector) => detector.parse(text),
            Self::Muse(detector) => detector.parse(text),
            Self::Qwen4(detector) => detector.parse(text),
            Self::Step5(detector) => detector.parse(text),
        }
    }

    /// `parse_streaming_increment`: the `(reasoning, normal)` delta of one chunk.
    pub(crate) fn push(&mut self, text: &str) -> (String, String) {
        match self {
            Self::Tags(detector) => detector.push(text),
            Self::KimiK3(detector) => detector.push(text),
            Self::Beam(detector) => detector.push(text),
            Self::MiniMaxM3(detector) => detector.push(text),
            Self::Muse(detector) => detector.push(text),
            Self::Qwen4(detector) => detector.push(text),
            Self::Step5(detector) => detector.push(text),
        }
    }

    /// `finish`: flush what the stream still holds when it ends.
    pub(crate) fn finish(&mut self) -> (String, String) {
        match self {
            Self::Tags(detector) => detector.finish(),
            Self::KimiK3(detector) => detector.finish(),
            Self::Beam(detector) => detector.finish(),
            Self::MiniMaxM3(detector) => detector.finish(),
            Self::Muse(detector) => detector.finish(),
            Self::Qwen4(detector) => detector.finish(),
            Self::Step5(detector) => detector.finish(),
        }
    }
}

/// How `force_reasoning` is resolved from `ReasoningOptions::force_reasoning`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ForceMode {
    /// Honors `options.force_reasoning`, defaulting to `false`.
    Optional,
    /// Honors `options.force_reasoning`, defaulting to `true`.
    DefaultTrue,
    /// Always starts in reasoning (ignoring `options.force_reasoning`).
    AlwaysTrue,
    /// Never starts in reasoning by default (ignoring `options.force_reasoning`).
    AlwaysFalse,
}

/// The tokens one `--reasoning-parser` configures the base detector with.
#[derive(Debug, Clone, Copy)]
pub(crate) struct TagConfig {
    /// `think_start_token` (used for `previous_content` and one-shot presence check).
    pub start: &'static str,
    /// `think_start_token + think_start_self_label` (stripped/held in streaming).
    pub start_text: &'static str,
    pub end: &'static str,
    pub tool_start: Option<&'static str>,
    pub tool_start_at_line_start: bool,
    /// `_ThinkToolCallDetector`: once a tool call opens before `<think>`, a
    /// later `<think>` stays inside the call arguments.
    pub tool_call_ends_thinking: bool,
    pub force: ForceMode,
    pub default_force_nonempty_content: bool,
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

#[cfg_attr(not(feature = "openai"), allow(dead_code))]
impl ReasoningDefault {
    pub(crate) const fn on_unless(kwarg: &'static str) -> Self {
        Self {
            kwarg: Some(kwarg),
            on: true,
        }
    }

    pub(crate) const fn off_unless(kwarg: &'static str) -> Self {
        Self {
            kwarg: Some(kwarg),
            on: false,
        }
    }

    pub(crate) const fn always() -> Self {
        Self {
            kwarg: None,
            on: true,
        }
    }

    pub(crate) const fn never() -> Self {
        Self {
            kwarg: None,
            on: false,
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
    start_text: &'static str,
    end: &'static str,
    tool_start: Option<&'static str>,
    tool_start_at_line_start: bool,
    tool_call_ends_thinking: bool,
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
        let initial_force = match config.force {
            ForceMode::Optional => options.force_reasoning.unwrap_or(false),
            ForceMode::DefaultTrue => options.force_reasoning.unwrap_or(true),
            ForceMode::AlwaysTrue => true,
            ForceMode::AlwaysFalse => false,
        };
        let previous_content = options.previous_content.clone().unwrap_or_default();
        let in_reasoning = markers_leave_reasoning_open(
            config.start,
            config.end,
            &previous_content,
            initial_force,
        );
        Self {
            start: config.start,
            start_text: config.start_text,
            end: config.end,
            tool_start: config.tool_start,
            tool_start_at_line_start: config.tool_start_at_line_start,
            tool_call_ends_thinking: config.tool_call_ends_thinking,
            in_reasoning,
            stream_reasoning: options.stream_reasoning,
            force_nonempty_content: config.default_force_nonempty_content
                || options.force_nonempty_content,
            previous_content,
            buffer: String::new(),
            streamed_reasoning_tail: String::new(),
            tool_start_tail: String::new(),
            stripped_think_start: false,
            accumulated_reasoning: String::new(),
        }
    }

    fn in_reasoning(&self) -> bool {
        self.in_reasoning
    }

    fn set_in_reasoning(&mut self, in_reasoning: bool) {
        self.in_reasoning = in_reasoning;
    }

    fn buffer(&self) -> &str {
        &self.buffer
    }

    fn mark_stripped_think_start(&mut self) {
        self.stripped_think_start = true;
    }

    /// `detect_and_parse`: `(reasoning_text, normal_text)` of a whole output.
    pub(crate) fn parse(&mut self, text: &str) -> (String, String) {
        let split = self.parse_impl(text);
        self.nonempty_content(split)
    }

    fn parse_impl(&mut self, text: &str) -> (String, String) {
        if self.tool_call_ends_thinking
            && !self.in_reasoning
            && let Some(opener) = text.find(self.start)
            && opener > 0
            && self.find_tool_start(text, "").is_some_and(|t| t < opener)
        {
            return (String::new(), text.to_owned());
        }
        let in_reasoning = self.in_reasoning || text.contains(self.start);
        if !in_reasoning {
            return (String::new(), text.to_owned());
        }
        let mut processed = text;
        while let Some(rest) = processed.strip_prefix(self.start_text) {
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
        if self.tool_call_ends_thinking
            && !self.stripped_think_start
            && let Some(token) = self.tool_start
        {
            // A reasoning end can flush part of the marker before it is complete.
            let mut pending = std::mem::take(&mut self.tool_start_tail);
            pending.push_str(text);
            let tool = self.find_tool_start(&pending, "");
            if let Some(tool) = tool
                && !pending[..tool].contains(self.start)
            {
                self.stripped_think_start = true;
            } else {
                if let Some((i, ch)) = pending
                    .char_indices()
                    .rev()
                    .nth(token.chars().count().saturating_sub(1))
                {
                    pending.drain(..i + ch.len_utf8());
                }
                self.tool_start_tail = pending;
            }
        }
        self.buffer.push_str(text);
        let mut current = self.buffer.clone();
        let partial = [Some(self.start_text), Some(self.end), self.tool_start]
            .into_iter()
            .flatten()
            .any(|token| token.starts_with(current.as_str()) && token != current);
        if partial {
            return Default::default();
        }
        if !self.stripped_think_start && current.contains(self.start_text) {
            current = current.replacen(self.start_text, "", 1);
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
                holdback_tokens.push(self.start_text);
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
            .strip_prefix(self.start_text)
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

        // Forced-on and forced-off parsers ignore default_in_reasoning unless markers decide it.
        assert!(continuation_in_reasoning("step5", "still", false));
        assert!(continuation_in_reasoning("deepseek-r1", "still", false));
        assert!(!continuation_in_reasoning("kimi", "plain", true));
        assert!(continuation_in_reasoning("kimi", "◁think▷still", false));

        // Step5 also closes reasoning whenever previous_content contains `<tool_call>`.
        assert!(!continuation_in_reasoning(
            "step5",
            "plan<tool_call>fn()",
            true
        ));
        assert!(!continuation_in_reasoning(
            "step5",
            "<tool_call>fn()<think>reopened",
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
