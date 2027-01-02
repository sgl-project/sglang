//! Qwen4 (`Qwen4ReasoningDetector` in `parser/reasoning_parser.py`): the prompt
//! controls whether output starts in reasoning; only `</think>` ends it, and
//! only an echoed leading `<think>` at the very start of output is stripped.

use crate::beam_format::longest_literal_prefix_hold;
use crate::think::{ReasoningOptions, split_buffer};

pub(super) const THINK_OPEN: &str = "<think>";
pub(super) const THINK_END: &str = "</think>";

#[derive(Debug, Clone)]
pub(crate) struct Qwen4Detector {
    in_reasoning: bool,
    at_output_start: bool,
    stream_reasoning: bool,
    force_nonempty_content: bool,
    buffer: String,
    scanned_upto: usize,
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
            scanned_upto: 0,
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
            } else if !self.accumulated_reasoning.is_empty() {
                self.accumulated_reasoning = String::new();
            }
        }
        split
    }

    fn push_impl(&mut self, text: &str) -> (String, String) {
        if !self.in_reasoning {
            return (String::new(), text.to_owned());
        }
        self.buffer.push_str(text);
        if self.at_output_start {
            if THINK_OPEN.starts_with(self.buffer.as_str()) && self.buffer != THINK_OPEN {
                return Default::default();
            }
            if self.buffer.starts_with(THINK_OPEN) {
                self.buffer.drain(..THINK_OPEN.len());
                self.scanned_upto = 0;
            }
            self.at_output_start = false;
        }
        debug_assert!(self.scanned_upto <= self.buffer.len());
        let scan_from = self
            .buffer
            .floor_char_boundary(self.scanned_upto.saturating_sub(THINK_END.len() - 1));
        if let Some(rel) = self.buffer[scan_from..].find(THINK_END) {
            let idx = scan_from + rel;
            self.in_reasoning = false;
            self.scanned_upto = 0;
            return split_buffer(std::mem::take(&mut self.buffer), idx, THINK_END.len());
        }
        if !self.stream_reasoning {
            self.scanned_upto = self.buffer.len();
            return Default::default();
        }
        let holdback = longest_literal_prefix_hold(&self.buffer, &[THINK_END]);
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
        (current, String::new())
    }

    pub(crate) fn finish(&mut self) -> (String, String) {
        self.scanned_upto = 0;
        let buffer = std::mem::take(&mut self.buffer);
        if !self.in_reasoning {
            return (String::new(), buffer);
        }
        // `Qwen4ReasoningDetector._strip_leading_think_start` is a no-op.
        if self.force_nonempty_content {
            let mut normal = std::mem::take(&mut self.accumulated_reasoning);
            normal.push_str(&buffer);
            return (String::new(), normal);
        }
        (buffer, String::new())
    }
}
