//! Reasoning-content splitting for `--reasoning-parser`.

mod muse;

use std::sync::{Mutex, PoisonError};

use dynamo_parsers::reasoning::{
    ReasoningParser as _, ReasoningParserType, ReasoningParserWrapper,
};

use crate::think::{ReasoningOptions, ThinkDetector, think_config};

pub use crate::think::GEMMA4_REASONING_START;

/// Whether a `--reasoning-parser` name selects Dynamo's Gemma 4 parser.
pub fn is_gemma4_reasoning_parser(name: &str) -> bool {
    name.eq_ignore_ascii_case("gemma4")
}

/// Build the parser a Python `--reasoning-parser` name selects. Names Dynamo
/// does not know fall back to its non-forced basic parser.
fn build_reasoning_parser(server_name: &str) -> ReasoningParserWrapper {
    let lower = server_name.to_ascii_lowercase();
    let name = match lower.as_str() {
        "deepseek-r1" | "step3p5" => "deepseek_r1",
        "kimi_k2" => "kimi_k25",
        "gpt-oss" => "gpt_oss",
        "minimax-append-think" => "minimax_append_think",
        "nemotron_3" => "nemotron3",
        "interns1" => "qwen3",
        // Python forces reasoning for these; R1 is the same `<think>` parser, forced.
        "qwen3-thinking" | "minimax" => "deepseek_r1",
        _ => lower.as_str(),
    };
    ReasoningParserType::get_reasoning_parser_from_name(name)
}

enum Backend {
    Sglang(ThinkDetector),
    Muse(muse::Muse),
    // Hosts keep splitters in `Sync` state; reached only via `get_mut`, so it never locks.
    Dynamo(Mutex<ReasoningParserWrapper>),
}

impl Backend {
    fn new(name: &str, options: &ReasoningOptions) -> Self {
        if let Some(config) = think_config(name) {
            return Self::Sglang(ThinkDetector::new(config, options));
        }
        if name.eq_ignore_ascii_case("muse") {
            return Self::Muse(muse::Muse::new(options));
        }
        let mut parser = build_reasoning_parser(name);
        match (name, options.force_reasoning) {
            (name, Some(true)) if is_gemma4_reasoning_parser(name) => {
                // Dynamo's Gemma 4 parser does not implement set_in_reasoning.
                // Feed the already-rendered opener to seed its streaming state.
                parser.parse_reasoning_streaming_incremental(GEMMA4_REASONING_START, &[]);
            }
            (_, Some(force_reasoning)) => parser.set_in_reasoning(force_reasoning),
            _ => {}
        }
        Self::Dynamo(Mutex::new(parser))
    }
}

fn u32_ids<T: Copy + TryInto<u32>>(ids: &[T]) -> Vec<u32> {
    ids.iter().filter_map(|&id| id.try_into().ok()).collect()
}

/// Split a finished generation into `(reasoning_text, normal_text)`. Without
/// a parser the text is all normal.
pub fn split_reasoning<T: Copy + TryInto<u32>>(
    name: Option<&str>,
    options: &ReasoningOptions,
    text: &str,
    token_ids: &[T],
) -> (String, String) {
    let Some(name) = name else {
        return (String::new(), text.to_owned());
    };
    match Backend::new(name, options) {
        Backend::Sglang(mut detector) => detector.parse(text),
        Backend::Muse(mut parser) => parser.consume(text, true),
        Backend::Dynamo(parser) => {
            let mut parser = parser.into_inner().unwrap_or_else(PoisonError::into_inner);
            // The one-shot parse ignores the seeded streaming state, so a forced
            // Gemma 4 split sees the rendered opener as the stream does.
            let text = match options.force_reasoning {
                Some(true) if is_gemma4_reasoning_parser(name) => {
                    std::borrow::Cow::Owned(format!("{GEMMA4_REASONING_START}{text}"))
                }
                _ => std::borrow::Cow::Borrowed(text),
            };
            let split = parser.detect_and_parse_reasoning(&text, &u32_ids(token_ids));
            (split.reasoning_text, split.normal_text)
        }
    }
}

/// Stateful reasoning split for one streamed choice, built on the first frame.
pub struct ReasoningStreamSplitter {
    name: Option<String>,
    pub(super) options: ReasoningOptions,
    backend: Option<Backend>,
}

impl ReasoningStreamSplitter {
    pub fn new(name: Option<&str>, options: ReasoningOptions) -> Self {
        Self {
            name: name.map(str::to_owned),
            options,
            backend: None,
        }
    }

    /// Split one frame's text into `(reasoning_text, normal_text)` deltas.
    pub fn split<T: Copy + TryInto<u32>>(
        &mut self,
        text: &str,
        token_ids: &[T],
    ) -> (String, String) {
        let Some(name) = self.name.as_deref() else {
            return (String::new(), text.to_owned());
        };
        let options = &self.options;
        match self
            .backend
            .get_or_insert_with(|| Backend::new(name, options))
        {
            Backend::Sglang(detector) => detector.push(text),
            Backend::Muse(parser) => parser.consume(text, false),
            Backend::Dynamo(parser) => {
                let parser = parser.get_mut().unwrap_or_else(PoisonError::into_inner);
                let split = parser.parse_reasoning_streaming_incremental(text, &u32_ids(token_ids));
                (split.reasoning_text, split.normal_text)
            }
        }
    }

    /// Flush the buffered tail at stream end; it can sit in either column.
    pub fn finish(&mut self) -> (String, String) {
        match self.backend.as_mut() {
            None => (String::new(), String::new()),
            Some(Backend::Sglang(detector)) => detector.finish(),
            Some(Backend::Muse(parser)) => parser.consume("", true),
            Some(Backend::Dynamo(parser)) => {
                let parser = parser.get_mut().unwrap_or_else(PoisonError::into_inner);
                let tail = parser.finish_reasoning_stream();
                (tail.reasoning_text, tail.normal_text)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const NO_IDS: &[u32] = &[];

    #[test]
    fn reasoning_parser_aliases_keep_python_semantics() {
        let split = build_reasoning_parser("deepseek-r1")
            .detect_and_parse_reasoning("think hard</think>Paris", &[]);
        assert_eq!(
            (split.reasoning_text.as_str(), split.normal_text.as_str()),
            ("think hard", "Paris")
        );
        let split = build_reasoning_parser("kimi_k2")
            .detect_and_parse_reasoning("reasons<|tool_calls_section_begin|>calls", &[]);
        assert_eq!(split.reasoning_text, "reasons");
        let split =
            build_reasoning_parser("qwen3-thinking").detect_and_parse_reasoning("plain", &[]);
        assert_eq!(split.reasoning_text, "plain");
        let split = build_reasoning_parser("DEEPSEEK-R1")
            .detect_and_parse_reasoning("think</think>ok", &[]);
        assert_eq!(
            (split.reasoning_text.as_str(), split.normal_text.as_str()),
            ("think", "ok")
        );
        let name = Some("minimax-append-think");
        let options = ReasoningOptions::default();
        assert_eq!(
            split_reasoning(name, &options, "plan</think>ok", NO_IDS),
            (String::new(), "<think>plan</think>ok".into())
        );
        let mut stream = ReasoningStreamSplitter::new(name, options);
        assert_eq!(
            stream.split("plan", NO_IDS),
            (String::new(), "<think>plan".into())
        );
        assert_eq!(
            stream.split("</think>ok", NO_IDS),
            (String::new(), "</think>ok".into())
        );
        assert!(is_gemma4_reasoning_parser("gemma4"));
        assert!(is_gemma4_reasoning_parser("GEMMA4"));
        assert!(!is_gemma4_reasoning_parser("gemma-4"));
        assert!(!is_gemma4_reasoning_parser("Gemma-4"));
        assert!(!is_gemma4_reasoning_parser("qwen3"));
    }

    #[test]
    fn unary_split_passes_text_through_without_a_parser() {
        let text = "<think>kept as text</think>";
        assert_eq!(
            split_reasoning(None, &ReasoningOptions::default(), text, &[1i64]),
            (String::new(), text.into())
        );
    }

    #[test]
    fn streaming_split_keeps_markers_out_of_both_columns() {
        let mut splitter =
            ReasoningStreamSplitter::new(Some("deepseek-r1"), ReasoningOptions::default());
        let mut columns = (String::new(), String::new());
        for chunk in ["<think>rea", "son</think>an", "swer"] {
            let (reasoning, normal) = splitter.split(chunk, NO_IDS);
            columns.0 += &reasoning;
            columns.1 += &normal;
        }
        let (reasoning, normal) = splitter.finish();
        assert_eq!(
            (columns.0 + &reasoning, columns.1 + &normal),
            ("reason".into(), "answer".into())
        );
        let mut plain = ReasoningStreamSplitter::new(None, ReasoningOptions::default());
        assert_eq!(plain.split("plain", NO_IDS), ("".into(), "plain".into()));
        assert_eq!(plain.finish(), ("".into(), "".into()));
    }

    #[test]
    fn forced_gemma4_unary_split_matches_streaming() {
        // After a tool reply the prompt opens the thought channel, so the output
        // starts inside it, with or without the closing marker.
        let forced = ReasoningOptions {
            force_reasoning: Some(true),
            ..Default::default()
        };
        for parser_name in ["gemma4", "GEMMA4"] {
            for (text, expected) in [
                (
                    "Let me check the booking status and",
                    ("Let me check the booking status and", ""),
                ),
                (
                    "Check the result.<channel|>Done.",
                    ("Check the result.", "Done."),
                ),
            ] {
                let unary = split_reasoning(Some(parser_name), &forced, text, NO_IDS);
                let mut splitter = ReasoningStreamSplitter::new(Some(parser_name), forced.clone());
                let (reasoning, normal) = splitter.split(text, NO_IDS);
                let (tail_reasoning, tail_normal) = splitter.finish();
                let streamed = (reasoning + &tail_reasoning, normal + &tail_normal);
                let expected = (expected.0.to_owned(), expected.1.to_owned());
                assert_eq!(unary, expected, "unary ({parser_name}): {text}");
                assert_eq!(streamed, expected, "streamed ({parser_name}): {text}");
            }
        }
        // Non-DetectorMap alias `"gemma-4"` must not inject or seed `<|channel>thought\n`.
        let unclosed_text = "Let me check the booking status and";
        let unclosed_expected = (String::new(), unclosed_text.to_owned());
        assert_eq!(
            split_reasoning(Some("gemma-4"), &forced, unclosed_text, NO_IDS),
            unclosed_expected
        );
        let mut alias_splitter = ReasoningStreamSplitter::new(Some("gemma-4"), forced.clone());
        let (r, n) = alias_splitter.split(unclosed_text, NO_IDS);
        let (tr, tn) = alias_splitter.finish();
        assert_eq!((r + &tr, n + &tn), unclosed_expected);

        let mut alias_closed = ReasoningStreamSplitter::new(Some("gemma-4"), forced.clone());
        let (r, n) = alias_closed.split("Check.<channel|>Done.", NO_IDS);
        let (tr, tn) = alias_closed.finish();
        assert_eq!((r + &tr, n + &tn), (String::new(), "Check.Done.".into()));
        // Without the forced state the channel must open in the output.
        assert_eq!(
            split_reasoning(
                Some("gemma4"),
                &ReasoningOptions::default(),
                "Done.",
                NO_IDS
            ),
            (String::new(), "Done.".into())
        );
    }

    #[test]
    fn minimax_m3_tail_lands_in_the_right_column() {
        // M3 holds an ambiguous prefix until a boundary or the end.
        let mut splitter =
            ReasoningStreamSplitter::new(Some("minimax_m3"), ReasoningOptions::default());
        assert_eq!(
            splitter.split("The answer is", NO_IDS),
            ("".into(), "".into())
        );
        assert_eq!(splitter.split(" 42", NO_IDS), ("".into(), "".into()));
        assert_eq!(splitter.finish(), ("".into(), "The answer is 42".into()));

        let mut splitter =
            ReasoningStreamSplitter::new(Some("minimax_m3"), ReasoningOptions::default());
        assert_eq!(
            splitter.split("<mm:think>think", NO_IDS),
            ("think".into(), "".into())
        );
        assert_eq!(
            splitter.split(" hard</mm:think>", NO_IDS),
            (" hard".into(), "".into())
        );
        assert_eq!(splitter.finish(), ("".into(), "".into()));
    }
}
