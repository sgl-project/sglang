//! Qwen4 (`Qwen4ReasoningDetector` in `parser/reasoning_parser.py`): the prompt
//! controls whether output starts in reasoning; only `</think>` ends it, and
//! only an echoed leading `<think>` at the very start of output is stripped.

use crate::think::{ReasoningOptions, ends_with_partial_token};

pub(super) const THINK_OPEN: &str = "<think>";
pub(super) const THINK_END: &str = "</think>";

#[derive(Debug, Clone)]
pub(crate) struct Qwen4Detector {
    in_reasoning: bool,
    at_output_start: bool,
    stream_reasoning: bool,
    force_nonempty_content: bool,
    buffer: String,
    accumulated_reasoning: String,
}

impl Qwen4Detector {
    pub(crate) fn new(options: &ReasoningOptions) -> Self {
        let previous = options.previous_content.as_deref().unwrap_or_default();
        let force = options.force_reasoning.unwrap_or(false);
        Self {
            in_reasoning: force && !previous.contains(THINK_END),
            at_output_start: previous.is_empty(),
            stream_reasoning: options.stream_reasoning,
            force_nonempty_content: options.force_nonempty_content,
            buffer: String::new(),
            accumulated_reasoning: String::new(),
        }
    }

    pub(crate) fn parse(&mut self, text: &str) -> (String, String) {
        let (reasoning, normal) = if !self.in_reasoning {
            (String::new(), text.to_owned())
        } else {
            let text = if self.at_output_start {
                text.strip_prefix(THINK_OPEN).unwrap_or(text)
            } else {
                text
            };
            match text.split_once(THINK_END) {
                Some((r, n)) => (r.to_owned(), n.to_owned()),
                None => (text.to_owned(), String::new()),
            }
        };
        if self.force_nonempty_content && normal.is_empty() {
            (normal, reasoning)
        } else {
            (reasoning, normal)
        }
    }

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
        if !self.in_reasoning {
            return (String::new(), text.to_owned());
        }
        let mut current = std::mem::take(&mut self.buffer);
        current.push_str(text);
        if self.at_output_start {
            if THINK_OPEN.starts_with(current.as_str()) && current != THINK_OPEN {
                self.buffer = current;
                return Default::default();
            }
            if let Some(rest) = current.strip_prefix(THINK_OPEN) {
                current = rest.to_owned();
            }
            self.at_output_start = false;
        }
        if let Some((reasoning, normal)) = current.split_once(THINK_END) {
            self.in_reasoning = false;
            return (reasoning.to_owned(), normal.to_owned());
        }
        if !self.stream_reasoning {
            self.buffer = current;
            return Default::default();
        }
        let holdback = ends_with_partial_token(&current, THINK_END);
        let split = current.len() - holdback;
        self.buffer = current[split..].to_owned();
        (current[..split].to_owned(), String::new())
    }

    pub(crate) fn finish(&mut self) -> (String, String) {
        let buffer = std::mem::take(&mut self.buffer);
        if !self.in_reasoning {
            return (String::new(), buffer);
        }
        // `Qwen4ReasoningDetector._strip_leading_think_start` is a no-op.
        if self.force_nonempty_content {
            let normal = std::mem::take(&mut self.accumulated_reasoning) + &buffer;
            return (String::new(), normal);
        }
        (buffer, String::new())
    }
}
