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
    Tags(&'static TagConfig),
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

    /// Whether `ChatModel::thinking` resolves this parser's initial reasoning
    /// state directly without prompt-suffix or custom request inspection.
    #[cfg(feature = "openai")]
    pub(crate) fn supports_request_thinking(&self) -> bool {
        match self {
            ThinkConfig::Beam | ThinkConfig::KimiK3 | ThinkConfig::Step5 => true,
            ThinkConfig::MiniMaxM3 | ThinkConfig::Muse | ThinkConfig::Qwen4 => false,
            ThinkConfig::Tags(tags) => tags.request_thinking,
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
    #[cfg_attr(not(feature = "openai"), allow(dead_code))]
    pub request_thinking: bool,
}

impl TagConfig {
    const fn max_tag_len(&self) -> usize {
        let mut max = self.start_text.len();
        if self.end.len() > max {
            max = self.end.len();
        }
        if let Some(tool) = self.tool_start
            && tool.len() > max
        {
            max = tool.len();
        }
        max
    }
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
    config: &'static TagConfig,
    in_reasoning: bool,
    stream_reasoning: bool,
    force_nonempty_content: bool,
    previous_had_end: bool,
    buffer: String,
    scanned_upto: usize,
    last_streamed_char: Option<char>,
    tool_start_tail: String,
    stripped_think_start: bool,
    accumulated_reasoning: String,
}

impl TagDetector {
    pub(crate) fn new(config: &'static TagConfig, options: &ReasoningOptions) -> Self {
        let initial_force = match config.force {
            ForceMode::Optional => options.force_reasoning.unwrap_or(false),
            ForceMode::DefaultTrue => options.force_reasoning.unwrap_or(true),
            ForceMode::AlwaysTrue => true,
            ForceMode::AlwaysFalse => false,
        };
        let previous_content = options.previous_content.as_deref().unwrap_or_default();
        let in_reasoning =
            markers_leave_reasoning_open(config.start, config.end, previous_content, initial_force);
        Self {
            config,
            in_reasoning,
            stream_reasoning: options.stream_reasoning,
            force_nonempty_content: config.default_force_nonempty_content
                || options.force_nonempty_content,
            previous_had_end: previous_content.contains(config.end),
            buffer: String::new(),
            scanned_upto: 0,
            last_streamed_char: None,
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
        self.scanned_upto = 0;
    }

    fn buffer(&self) -> &str {
        &self.buffer
    }

    fn stripped_think_start(&self) -> bool {
        self.stripped_think_start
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
        if self.config.tool_call_ends_thinking
            && !self.in_reasoning
            && let Some(opener) = text.find(self.config.start)
            && opener > 0
            && self.find_tool_start(text, None).is_some_and(|t| t < opener)
        {
            return (String::new(), text.to_owned());
        }
        let in_reasoning = self.in_reasoning || text.contains(self.config.start);
        if !in_reasoning {
            return (String::new(), text.to_owned());
        }
        let mut processed = text;
        while let Some(rest) = processed.strip_prefix(self.config.start_text) {
            processed = rest;
        }
        let end = processed.split_once(self.config.end);
        // BaseReasoningFormatDetector.detect_and_parse stops at the first marker.
        if self.in_reasoning || !self.previous_had_end {
            if let Some(idx) = self.find_tool_start(processed, None)
                && end.is_none_or(|(reasoning, _)| idx < reasoning.len())
            {
                return (processed[..idx].to_owned(), processed[idx..].to_owned());
            }
            if end.is_none() {
                return (
                    self.strip_partial_tool_start(processed, None).to_owned(),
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
            } else if !self.accumulated_reasoning.is_empty() {
                self.accumulated_reasoning = String::new();
            }
        }
        split
    }

    fn is_partial_tag(&self, text: &str) -> bool {
        text.len() < self.config.max_tag_len()
            && [
                Some(self.config.start_text),
                Some(self.config.end),
                self.config.tool_start,
            ]
            .into_iter()
            .flatten()
            .any(|token| token.starts_with(text) && token.len() > text.len())
    }

    fn push_impl(&mut self, text: &str) -> (String, String) {
        if !self.in_reasoning
            && self.stripped_think_start
            && self.buffer.is_empty()
            && !self.is_partial_tag(text)
        {
            return (String::new(), text.to_owned());
        }
        // The template may open reasoning without a generated <think>. Once
        // a tool starts, a later <think> is part of its arguments.
        if self.config.tool_call_ends_thinking
            && !self.stripped_think_start
            && let Some(token) = self.config.tool_start
        {
            // A reasoning end can flush part of the marker before it is complete.
            let mut pending = std::mem::take(&mut self.tool_start_tail);
            pending.push_str(text);
            let tool = self.find_tool_start(&pending, None);
            if let Some(tool) = tool
                && !pending[..tool].contains(self.config.start)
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
        if self.is_partial_tag(&self.buffer) {
            return Default::default();
        }
        debug_assert!(self.scanned_upto <= self.buffer.len());
        let max_tag_len = self.config.max_tag_len();
        let mut scan_from = self.buffer.floor_char_boundary(
            self.scanned_upto
                .saturating_sub(max_tag_len.saturating_sub(1)),
        );
        if !self.stripped_think_start
            && let Some(rel) = self.buffer[scan_from..].find(self.config.start_text)
        {
            let idx = scan_from + rel;
            self.buffer.drain(idx..idx + self.config.start_text.len());
            self.stripped_think_start = true;
            self.in_reasoning = true;
            self.tool_start_tail = String::new();
            self.scanned_upto = 0;
            scan_from = 0;
        }
        if self.in_reasoning {
            let end = self.buffer[scan_from..]
                .find(self.config.end)
                .map(|rel| scan_from + rel);
            let preceded_by = self.buffer[..scan_from]
                .chars()
                .next_back()
                .or(self.last_streamed_char);
            let tool = self
                .find_tool_start(&self.buffer[scan_from..], preceded_by)
                .map(|rel| scan_from + rel);
            if let Some(idx) = tool
                && end.is_none_or(|end| idx < end)
            {
                self.in_reasoning = false;
                self.scanned_upto = 0;
                return split_buffer(std::mem::take(&mut self.buffer), idx, 0);
            }
            if let Some(idx) = end {
                self.in_reasoning = false;
                self.scanned_upto = 0;
                return split_buffer(std::mem::take(&mut self.buffer), idx, self.config.end.len());
            }
            if !self.stream_reasoning {
                self.scanned_upto = self.buffer.len();
                return Default::default();
            }
            let holdback = beam_format::longest_literal_prefix_hold(
                &self.buffer,
                &[
                    self.config.end,
                    self.config.tool_start.unwrap_or(""),
                    if self.stripped_think_start {
                        ""
                    } else {
                        self.config.start_text
                    },
                ],
            );
            self.scanned_upto = 0;
            if holdback == self.buffer.len() {
                return Default::default();
            }
            let mut current = std::mem::take(&mut self.buffer);
            if holdback > 0 {
                let split = current.len() - holdback;
                self.buffer.push_str(&current[split..]);
                current.truncate(split);
            }
            if let Some(last) = current.chars().next_back() {
                self.last_streamed_char = Some(last);
            }
            return (current, String::new());
        }
        self.scanned_upto = 0;
        (String::new(), std::mem::take(&mut self.buffer))
    }

    /// `finish`: flush what the stream still holds when it ends.
    pub(crate) fn finish(&mut self) -> (String, String) {
        self.scanned_upto = 0;
        let mut buffer = std::mem::take(&mut self.buffer);
        if !self.in_reasoning {
            return (String::new(), buffer);
        }
        if buffer.starts_with(self.config.start_text) {
            buffer.drain(..self.config.start_text.len());
        }
        let keep = self
            .strip_partial_tool_start(&buffer, self.last_streamed_char)
            .len();
        buffer.truncate(keep);
        if self.force_nonempty_content {
            let mut normal = std::mem::take(&mut self.accumulated_reasoning);
            normal.push_str(&buffer);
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
    /// the character immediately before `text`.
    fn find_tool_start(&self, text: &str, preceded_by: Option<char>) -> Option<usize> {
        let token = self.config.tool_start?;
        let mut from = 0;
        while let Some(found) = text[from..].find(token) {
            let idx = from + found;
            let prev = text[..idx].chars().next_back().or(preceded_by);
            if !self.config.tool_start_at_line_start || prev.is_none() || prev == Some('\n') {
                return Some(idx);
            }
            from = idx + token.chars().next().map_or(1, char::len_utf8);
        }
        None
    }

    /// Drop a trailing partial tool-start token that begins a line.
    fn strip_partial_tool_start<'a>(&self, text: &'a str, preceded_by: Option<char>) -> &'a str {
        let Some(token) = self
            .config
            .tool_start
            .filter(|_| self.config.tool_start_at_line_start)
        else {
            return text;
        };
        let n = beam_format::longest_literal_prefix_hold(text, &[token]);
        if n == 0 {
            return text;
        }
        let start = text.len() - n;
        let prev = text[..start].chars().next_back().or(preceded_by);
        match prev {
            None | Some('\n') => &text[..start],
            _ => text,
        }
    }
}

fn split_buffer(mut buf: String, idx: usize, skip: usize) -> (String, String) {
    if idx == 0 {
        if skip > 0 {
            buf.drain(..skip);
        }
        return (String::new(), buf);
    }
    let normal = buf[idx + skip..].to_owned();
    buf.truncate(idx);
    (buf, normal)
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

    /// Incremental rescanning under `stream_reasoning = false` preserves exact
    /// splitting across multi-byte UTF-8 boundaries, split tags, and spliced `<think>`.
    #[test]
    fn unstreamed_rescan_preserves_multibyte_and_split_tag_boundaries() {
        let unstreamed = ReasoningOptions {
            force_reasoning: Some(true),
            stream_reasoning: false,
            ..Default::default()
        };
        let cases: &[(&str, &[&str], (&str, &str))] = &[
            (
                "kimi",
                &["◁think▷0123456789αβγ◁/th", "ink▷done"],
                ("0123456789αβγ", "done"),
            ),
            (
                "glm45",
                &["0123456789αβγ</thi<think", ">nk>after"],
                ("0123456789αβγ", "after"),
            ),
            (
                "glm45",
                &["0123456789αβγ<tool_", "call>fn()</tool_call>"],
                ("0123456789αβγ", "<tool_call>fn()</tool_call>"),
            ),
            (
                "qwen4",
                &["0123456789αβγ</th", "ink>ans"],
                ("0123456789αβγ", "ans"),
            ),
        ];
        for &(parser, chunks, (want_r, want_n)) in cases {
            let config = think_config(parser).unwrap();
            let expected = (want_r.to_owned(), want_n.to_owned());
            let joined = chunks.concat();
            assert_eq!(
                stream_detector(config, &unstreamed, chunks.iter().copied()),
                expected,
                "{parser}: {chunks:?}"
            );
            assert_eq!(
                stream_detector(config, &unstreamed, one_char_chunks(&joined)),
                expected,
                "{parser} one-char: {joined:?}"
            );
        }
        // Verify line-start `tool_start` checks the char immediately before `scan_from`.
        const LINE_TOOL: TagConfig = TagConfig {
            start: "<think>",
            start_text: "<think>",
            end: "</think>",
            tool_start: Some("<tool_call>"),
            tool_start_at_line_start: true,
            tool_call_ends_thinking: false,
            force: ForceMode::AlwaysTrue,
            default_force_nonempty_content: false,
            reasoning_default: ReasoningDefault::always(),
            request_thinking: false,
        };
        let mut detector = TagDetector::new(&LINE_TOOL, &unstreamed);
        assert_eq!(
            detector.push("0123456789\n<tool_call"),
            ("".into(), "".into())
        );
        assert_eq!(
            detector.push(">fn()"),
            ("0123456789\n".into(), "<tool_call>fn()".into())
        );
        let mut mid_line = TagDetector::new(&LINE_TOOL, &unstreamed);
        assert_eq!(
            mid_line.push("0123456789x<tool_call"),
            ("".into(), "".into())
        );
        assert_eq!(mid_line.push(">fn()"), ("".into(), "".into()));
        assert_eq!(
            mid_line.finish(),
            ("0123456789x<tool_call>fn()".into(), "".into())
        );
    }
}
