//! GLM-4.5 through GLM-5.3 (`Glm45Detector` in `parser/reasoning_parser.py`):
//! a `<tool_call>` anywhere also ends the reasoning.

use crate::think::{ReasoningDefault, TagConfig};

pub(super) const THINK: TagConfig = TagConfig {
    start: "<think>",
    end: "</think>",
    tool_start: Some("<tool_call>"),
    reasoning_default: ReasoningDefault::on_unless("enable_thinking"),
    tool_start_at_line_start: false,
};

/// GLM-4.5 through GLM-5.3 prefill `<think>` when reasoning is enabled, so the
/// generated stream starts inside reasoning with no opening marker.
pub(super) fn prompt_starts_in_reasoning(prompt: &str) -> bool {
    prompt.trim_end().ends_with(THINK.start)
}
