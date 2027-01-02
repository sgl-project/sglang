//! Reasoning-content splitting for `--reasoning-parser`.

use std::sync::{Mutex, PoisonError};

use dynamo_parsers::reasoning::{
    ReasoningParser as _, ReasoningParserType, ReasoningParserWrapper,
};

use crate::ProcessorError;
use crate::think::{ReasoningOptions, ThinkConfig, ThinkDetector, think_config};

pub use crate::think::GEMMA4_REASONING_START;

/// Fail-closed allowlist of verified Dynamo-backed parsers for canonical Python
/// `DetectorMap` names not natively implemented in `crate::think`.
fn dynamo_reasoning_parser_type(name: &str) -> Option<ReasoningParserType> {
    match name.to_ascii_lowercase().as_str() {
        "gpt-oss" => Some(ReasoningParserType::GptOss),
        "inkling" => Some(ReasoningParserType::Inkling),
        "minimax-append-think" => Some(ReasoningParserType::MiniMaxAppendThink),
        "mistral" => Some(ReasoningParserType::Mistral),
        _ => None,
    }
}

enum ParserKind {
    Sglang(ThinkConfig),
    Dynamo(ReasoningParserType),
}

fn resolve_parser(name: &str) -> Result<ParserKind, ProcessorError> {
    if let Some(config) = think_config(name) {
        return Ok(ParserKind::Sglang(config));
    }
    if let Some(parser_type) = dynamo_reasoning_parser_type(name) {
        return Ok(ParserKind::Dynamo(parser_type));
    }
    Err(ProcessorError::InvalidRequest(format!(
        "Unsupported reasoning parser: {name}"
    )))
}

/// Validate a `--reasoning-parser` name before generation starts. `None` is
/// valid; unknown or unsupported names return [`ProcessorError::InvalidRequest`].
pub fn validate_reasoning_parser(name: Option<&str>) -> Result<(), ProcessorError> {
    if let Some(name) = name {
        resolve_parser(name)?;
    }
    Ok(())
}

enum Backend {
    Sglang(ThinkDetector),
    // Hosts keep splitters in `Sync` state; reached only via `get_mut`, so it never locks.
    Dynamo(Mutex<ReasoningParserWrapper>),
}

impl Backend {
    fn new(name: &str, options: &ReasoningOptions) -> Result<Self, ProcessorError> {
        match resolve_parser(name)? {
            ParserKind::Sglang(config) => Ok(Self::Sglang(ThinkDetector::new(config, options))),
            ParserKind::Dynamo(parser_type) => {
                let mut parser = parser_type.get_reasoning_parser();
                if let Some(force_reasoning) = options.force_reasoning {
                    parser.set_in_reasoning(force_reasoning);
                }
                Ok(Self::Dynamo(Mutex::new(parser)))
            }
        }
    }
}

fn u32_ids<T: Copy + TryInto<u32>>(ids: &[T]) -> Vec<u32> {
    ids.iter().filter_map(|&id| id.try_into().ok()).collect()
}

/// Split a finished generation into `(reasoning_text, normal_text)`. Without
/// a parser the text is all normal. Unknown or unsupported parser names return
/// [`ProcessorError::InvalidRequest`].
pub fn split_reasoning<T: Copy + TryInto<u32>>(
    name: Option<&str>,
    options: &ReasoningOptions,
    text: &str,
    token_ids: &[T],
) -> Result<(String, String), ProcessorError> {
    let Some(name) = name else {
        return Ok((String::new(), text.to_owned()));
    };
    match Backend::new(name, options)? {
        Backend::Sglang(mut detector) => Ok(detector.parse(text)),
        Backend::Dynamo(parser) => {
            let mut parser = parser.into_inner().unwrap_or_else(PoisonError::into_inner);
            let split = parser.detect_and_parse_reasoning(text, &u32_ids(token_ids));
            Ok((split.reasoning_text, split.normal_text))
        }
    }
}

/// Stateful reasoning split for one streamed choice.
pub struct ReasoningStreamSplitter {
    backend: Option<Backend>,
}

impl ReasoningStreamSplitter {
    pub fn new(name: Option<&str>, options: ReasoningOptions) -> Result<Self, ProcessorError> {
        let backend = name.map(|name| Backend::new(name, &options)).transpose()?;
        Ok(Self { backend })
    }

    /// Split one frame's text into `(reasoning_text, normal_text)` deltas.
    pub fn split<T: Copy + TryInto<u32>>(
        &mut self,
        text: &str,
        token_ids: &[T],
    ) -> (String, String) {
        match self.backend.as_mut() {
            None => (String::new(), text.to_owned()),
            Some(Backend::Sglang(detector)) => detector.push(text),
            Some(Backend::Dynamo(parser)) => {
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
        let options = ReasoningOptions::default();
        let unforced = ReasoningOptions {
            force_reasoning: Some(false),
            ..Default::default()
        };
        for (parser, opts, input, expected) in [
            ("DEEPSEEK-R1", &options, "think</think>ok", ("think", "ok")),
            ("iquest_q1", &options, "plan</think>ans", ("plan", "ans")),
            (
                "iquest_q1",
                &unforced,
                "plan</think>ans",
                ("", "plan</think>ans"),
            ),
            (
                "ernie55",
                &options,
                "<ernie:think>plan<ernie:tool_call>fn()",
                ("plan", "<ernie:tool_call>fn()"),
            ),
            ("ergo", &options, "<ctrl1>plan<ctrl2>ans", ("plan", "ans")),
        ] {
            assert_eq!(
                split_reasoning(Some(parser), opts, input, NO_IDS).unwrap(),
                (expected.0.into(), expected.1.into()),
                "{parser}: {input}"
            );
        }
        let name = Some("minimax-append-think");
        assert_eq!(
            split_reasoning(name, &options, "plan</think>ok", NO_IDS).unwrap(),
            (String::new(), "<think>plan</think>ok".into())
        );
        let mut stream = ReasoningStreamSplitter::new(name, options).unwrap();
        assert_eq!(
            stream.split("plan", NO_IDS),
            (String::new(), "<think>plan".into())
        );
        assert_eq!(
            stream.split("</think>ok", NO_IDS),
            (String::new(), "</think>ok".into())
        );
    }

    /// Unknown names, invented non-DetectorMap aliases, and unsupported Python
    /// subclasses must fail closed with `InvalidRequest`, never fall back to `<think>`.
    #[test]
    fn unknown_and_unsupported_parsers_fail_closed() {
        let options = ReasoningOptions::default();
        assert!(validate_reasoning_parser(None).is_ok());
        assert!(validate_reasoning_parser(Some("deepseek-r1")).is_ok());
        assert!(validate_reasoning_parser(Some("gpt-oss")).is_ok());
        let assert_rejected = |err: ProcessorError, rejected: &str| {
            let ProcessorError::InvalidRequest(msg) = err else {
                panic!("expected InvalidRequest for {rejected}, got {err:?}");
            };
            assert!(
                msg.contains("Unsupported reasoning parser") && msg.contains(rejected),
                "unexpected message for {rejected}: {msg}"
            );
        };
        for rejected in [
            "not-a-parser",
            "gemma-4",
            "minimax_m3",
            "deepseek_v4",
            "kimi-k3",
            "apertus2509",
            "cohere_command4",
            "gigachat4",
            "granite_thinking_parser",
            "hunyuan",
            "k2_horizon",
            "response_template",
        ] {
            assert_rejected(
                validate_reasoning_parser(Some(rejected)).unwrap_err(),
                rejected,
            );
            assert_rejected(
                split_reasoning(Some(rejected), &options, "<think>x</think>y", NO_IDS).unwrap_err(),
                rejected,
            );
            assert_rejected(
                ReasoningStreamSplitter::new(Some(rejected), options.clone())
                    .err()
                    .unwrap_or_else(|| panic!("splitter accepted {rejected}")),
                rejected,
            );
        }
    }

    #[test]
    fn unary_split_passes_text_through_without_a_parser() {
        let text = "<think>kept as text</think>";
        assert_eq!(
            split_reasoning(None, &ReasoningOptions::default(), text, &[1i64]).unwrap(),
            (String::new(), text.into())
        );
    }

    #[test]
    fn streaming_split_keeps_markers_out_of_both_columns() {
        let mut splitter =
            ReasoningStreamSplitter::new(Some("deepseek-r1"), ReasoningOptions::default()).unwrap();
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
        let mut plain = ReasoningStreamSplitter::new(None, ReasoningOptions::default()).unwrap();
        assert_eq!(plain.split("plain", NO_IDS), ("".into(), "plain".into()));
        assert_eq!(plain.finish(), ("".into(), "".into()));
    }
}
