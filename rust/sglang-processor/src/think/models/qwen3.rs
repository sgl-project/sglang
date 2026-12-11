//! Qwen3 through Qwen3.8 (`Qwen3Detector` in `parser/reasoning_parser.py`):
//! a `<tool_call>` anywhere also ends the reasoning.

use crate::think::{ReasoningDefault, TagConfig};

pub(super) const THINK: TagConfig = TagConfig {
    start: "<think>",
    end: "</think>",
    tool_start: Some("<tool_call>"),
    reasoning_default: ReasoningDefault::on_unless("enable_thinking"),
    tool_start_at_line_start: false,
};

/// Qwen3 through Qwen3.8 prefill `<think>` (with optional trailing newline)
/// when reasoning is enabled.
pub(super) fn prompt_starts_in_reasoning(prompt: &str) -> bool {
    prompt.trim_end().ends_with(THINK.start)
}
