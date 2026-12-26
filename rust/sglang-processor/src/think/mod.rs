//! SGLang's `BaseReasoningFormatDetector` (`parser/reasoning_parser.py`),
//! for the parser names `models/` ports. Free of Dynamo, so the `openai`
//! layer uses it without the `parser` feature.

mod models;

#[cfg(feature = "openai")]
use serde_json::{Map, Value};

pub use self::models::prompt_starts_in_reasoning;
pub(crate) use self::models::think_config;
use self::models::{BeamThinkDetector, KimiK3Detector};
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
        let in_reasoning = self.in_reasoning || text.contains(self.start);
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

    struct SplitMix64(u64);

    impl SplitMix64 {
        fn next_u64(&mut self) -> u64 {
            self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = self.0;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        }
    }

    fn char_boundaries(text: &str) -> Vec<usize> {
        let mut bounds: Vec<usize> = text.char_indices().map(|(i, _)| i).collect();
        bounds.push(text.len());
        bounds
    }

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
        let bounds = char_boundaries(text);
        bounds.windows(2).map(|w| &text[w[0]..w[1]]).collect()
    }

    fn prng_chunks(text: &str, seed: u64) -> Vec<&str> {
        let bounds = char_boundaries(text);
        let mut rng = SplitMix64(seed);
        let mut chunks = Vec::new();
        let mut idx = 0usize;
        while idx + 1 < bounds.len() {
            if rng.next_u64().is_multiple_of(5) {
                chunks.push("");
            }
            let remaining = bounds.len() - 1 - idx;
            let step = (rng.next_u64() as usize % remaining.min(4)) + 1;
            chunks.push(&text[bounds[idx]..bounds[idx + step]]);
            idx += step;
        }
        if rng.next_u64().is_multiple_of(3) {
            chunks.push("");
        }
        chunks
    }

    #[test]
    fn chunk_split_property_across_tag_and_kimi_detectors() {
        let tag_corpus = [
            "",
            "<think>",
            "</think>",
            "<tool_call>",
            "<think>αβγ🙂</think>café✓",
            "<think>αβγ🙂δ🚀</think>café✓",
            "<think>plan</think><tool_call>fn()</tool_call>",
            "plan</think><tool_call>fn()</tool_call>",
            "<think>αβγ🙂δ🚀<tool_call>fn</think>café",
            "<think>αβγ🙂δ🚀<tool_call>fn(\"αβγ\")</tool_call></think>tail",
            "αβγ🙂<tool_call>fn()</tool_call>",
            "mention <tool_call> inline</think>ans",
            "reason\n<tool_call>call</think>",
            "<think>naïve…<tool_call>{\"x\":\"αβγ\"}</think>tail",
            "cut mid utf8 🧠</thi",
            "cut mid tool 🚀<tool_",
        ];
        let kimi_corpus = [
            "",
            "<|open|>think<|sep|>αβγ🙂<|close|>think<|sep|><|open|>response<|sep|>café✓<|close|>response<|sep|><|close|>message<|sep|>",
            "<|open|>think<|sep|>plan<|close|>think<|sep|><|open|>tools<|sep|><|open|>call tool=\"f\"<|sep|>raw<|close|>tools<|sep|>",
            "<|open|>think<|sep|>r<|close|>think<|sep|><|open|>response<|sep|>a<|close|>think",
            "<|open|>think<|sep|>r<|close|>think<|sep|><|open|>response<|sep|>a<|close|>tools",
            "<|open|>think<|sep|>naïve<|close|>think",
            "<|open|>think<|sep|>still going <|close|>tools",
            "<|open|>think<|sep|><|open|>think<|sep|>hello",
            "<|open|>think<|sep|>cut <",
            "<|open|>think<|sep|>cut <|close|>",
            "<|open|>think<|sep|>a<|open|>response<|sep|>b<|close|>response<|sep|><|close|>message<|sep|>",
            "<|open|>think<|sep|>a<|open|>tools<|sep|>raw<|close|>",
        ];

        let corpora: [(&str, &[&str]); 3] = [
            ("glm45", &tag_corpus),
            ("qwen3", &tag_corpus),
            ("kimi_k3", &kimi_corpus),
        ];

        for (parser, corpus) in corpora {
            let config = think_config(parser).unwrap();
            for &sample in corpus {
                let chars = one_char_chunks(sample);
                let mut with_empties = vec![""];
                for c in &chars {
                    with_empties.push(c);
                    with_empties.push("");
                }

                for force in [false, true] {
                    for stream in [false, true] {
                        let options = ReasoningOptions {
                            force_reasoning: Some(force),
                            stream_reasoning: stream,
                            ..Default::default()
                        };
                        let unary = ThinkDetector::new(config, &options).parse(sample);

                        // 1-char splits (including multi-byte UTF-8) and interspersed empty chunks.
                        assert_eq!(
                            stream_detector(config, &options, chars.iter().copied()),
                            unary,
                            "{parser} 1-char force={force} stream={stream} sample={sample:?}"
                        );
                        assert_eq!(
                            stream_detector(config, &options, with_empties.iter().copied()),
                            unary,
                            "{parser} empty-chunks force={force} stream={stream} sample={sample:?}"
                        );

                        // Seeded PRNG chunk partitions.
                        for seed in 1..=12 {
                            let chunks = prng_chunks(sample, seed);
                            assert_eq!(
                                stream_detector(config, &options, chunks),
                                unary,
                                "{parser} seed={seed} force={force} stream={stream} sample={sample:?}"
                            );
                        }
                    }
                }

                // Premature EOF prefix sweep + force_nonempty_content panic-freedom.
                let bounds = char_boundaries(sample);
                for &end in &bounds {
                    let prefix = &sample[..end];
                    let p_chars = one_char_chunks(prefix);
                    for force in [false, true] {
                        for stream in [false, true] {
                            let options = ReasoningOptions {
                                force_reasoning: Some(force),
                                stream_reasoning: stream,
                                ..Default::default()
                            };
                            let unary = ThinkDetector::new(config, &options).parse(prefix);
                            let streamed =
                                stream_detector(config, &options, p_chars.iter().copied());
                            // After `<|close|>response<|sep|>` closes the response channel, unary
                            // `strip_response_wrappers` discards trailing partial `<|close|>message`
                            // prefixes while streaming `finish()` only strips `PARTIAL_MARKER_SUFFIXES`
                            // (matching Python `KimiK3Detector`).
                            let post_response_partial = parser == "kimi_k3"
                                && prefix.contains(crate::kimi_k3_format::RESPONSE_CLOSE)
                                && prefix.len() < sample.len();
                            if !post_response_partial {
                                assert_eq!(
                                    streamed, unary,
                                    "{parser} eof@{end} force={force} stream={stream} sample={sample:?}"
                                );
                            }

                            // force_nonempty_content=true must never panic and must preserve
                            // single-shot output when stream_reasoning=false (except when
                            // `</think>` closes with empty trailing text, where streaming
                            // already emitted reasoning before seeing EOF, matching Python).
                            let nonempty_opts = ReasoningOptions {
                                force_reasoning: Some(force),
                                stream_reasoning: stream,
                                force_nonempty_content: true,
                                ..Default::default()
                            };
                            let streamed_ne =
                                stream_detector(config, &nonempty_opts, p_chars.iter().copied());
                            if !stream && !post_response_partial && !prefix.ends_with("</think>") {
                                let unary_ne =
                                    ThinkDetector::new(config, &nonempty_opts).parse(prefix);
                                assert_eq!(
                                    streamed_ne, unary_ne,
                                    "{parser} nonempty eof@{end} force={force} sample={sample:?}"
                                );
                            }
                        }
                    }
                }
            }
        }

        // 1-byte splits across ASCII markers and partial suffixes.
        for (parser, ascii_sample) in [
            ("glm45", "<think>plan<tool_call>fn</think>ok"),
            ("qwen3", "plan</think>answer"),
            (
                "kimi_k3",
                "<|open|>think<|sep|>plan<|close|>think<|sep|><|open|>response<|sep|>ok<|close|>response<|sep|><|close|>message<|sep|>",
            ),
        ] {
            let config = think_config(parser).unwrap();
            let one_byte: Vec<&str> = (0..ascii_sample.len())
                .map(|i| &ascii_sample[i..i + 1])
                .collect();
            for force in [false, true] {
                for stream in [false, true] {
                    let options = ReasoningOptions {
                        force_reasoning: Some(force),
                        stream_reasoning: stream,
                        ..Default::default()
                    };
                    let unary = ThinkDetector::new(config, &options).parse(ascii_sample);
                    assert_eq!(
                        stream_detector(config, &options, one_byte.iter().copied()),
                        unary,
                        "{parser} 1-byte force={force} stream={stream}"
                    );
                }
            }
        }
    }

    #[test]
    fn continuation_in_reasoning_tracks_dynamo_backed_parser_markers() {
        // MiniMax-M3: open-thought stays open, closed-thought closes, reopened reopens.
        assert!(continuation_in_reasoning(
            "minimax-m3",
            "still thinking",
            true
        ));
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

        // DeepSeek-V4 / V4.1: <think> / </think>.
        for parser in ["deepseek-v4", "deepseek-v41", "DeepSeek-V4"] {
            assert!(
                continuation_in_reasoning(parser, "still thinking", true),
                "{parser}"
            );
            assert!(
                !continuation_in_reasoning(parser, "done</think>\nAnswer: ", true),
                "{parser}"
            );
            assert!(
                continuation_in_reasoning(parser, "<think>reopened", false),
                "{parser}"
            );
        }

        // Gemma 4: <|channel>thought\n / <channel|>.
        assert!(!continuation_in_reasoning("gemma4", "plain", false));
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

        // Qwen4 uses combined prompt+continuation inline detection; default passes through.
        assert!(!continuation_in_reasoning(
            "qwen4",
            "<think>literal text",
            false
        ));
        assert!(continuation_in_reasoning("qwen4", "still", true));
    }

    #[test]
    fn think_end_before_tool_call_splits_at_think_end() {
        let forced = ReasoningOptions {
            force_reasoning: Some(true),
            stream_reasoning: true,
            ..Default::default()
        };
        for parser in ["glm45", "qwen3"] {
            let config = think_config(parser).unwrap();
            for sample in [
                "plan</think><tool_call>fn()</tool_call>",
                "<think>plan</think><tool_call>fn()</tool_call>",
            ] {
                let expected = ("plan".to_owned(), "<tool_call>fn()</tool_call>".to_owned());
                assert_eq!(
                    ThinkDetector::new(config, &forced).parse(sample),
                    expected,
                    "unary {parser} {sample:?}"
                );
                assert_eq!(
                    stream_detector(config, &forced, [sample]),
                    expected,
                    "single-chunk {parser} {sample:?}"
                );
                assert_eq!(
                    stream_detector(config, &forced, one_char_chunks(sample)),
                    expected,
                    "1-char {parser} {sample:?}"
                );
            }
        }
    }

    #[test]
    fn kimi_k3_finish_handles_delayed_think_close_in_and_out_of_tools_passthrough() {
        let config = think_config("kimi_k3").unwrap();
        let forced = ReasoningOptions {
            force_reasoning: Some(true),
            stream_reasoning: true,
            ..Default::default()
        };

        // Inside tools passthrough, finish() flushes a held partial `<|close|>think` intact.
        let in_tools = "<|close|>response<|sep|>ans<|open|>tools<|sep|>raw<|close|>think";
        let expected_in_tools = (
            String::new(),
            "ans<|open|>tools<|sep|>raw<|close|>think".to_owned(),
        );
        assert_eq!(
            stream_detector(config, &forced, [in_tools]),
            expected_in_tools
        );
        assert_eq!(
            stream_detector(config, &forced, one_char_chunks(in_tools)),
            expected_in_tools
        );

        // Outside tools passthrough, finish() strips the incomplete `<|close|>think` suffix.
        let outside_tools = "<|close|>response<|sep|>ans<|close|>think";
        let expected_outside = (String::new(), "ans".to_owned());
        assert_eq!(
            stream_detector(config, &forced, [outside_tools]),
            expected_outside
        );
        assert_eq!(
            stream_detector(config, &forced, one_char_chunks(outside_tools)),
            expected_outside
        );
    }
}
