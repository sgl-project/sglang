//! GLM-4.5 through GLM-5.3 (`Glm45Detector` in `parser/reasoning_parser.py`):
//! a `<tool_call>` anywhere also ends the reasoning.

use crate::think::{ReasoningDefault, TagConfig};

pub(super) const THINK: TagConfig = TagConfig {
    start: "<think>",
    end: "</think>",
    tool_start: Some("<tool_call>"),
    reasoning_default: ReasoningDefault::on_unless("enable_thinking"),
    tool_start_at_line_start: false,
    preserve_tool_literals: true,
};

/// Streamed GLM calls keep literal think tags, even across a split tool marker.
#[test]
fn streamed_tool_keeps_literal_think() {
    use crate::think::{ReasoningOptions, TagDetector};

    let balanced = "x<think>y</think>z";
    for (prefix, value) in [
        ("", balanced),
        ("plan", "x<think>y"),
        ("plan</think>", balanced),
        ("<think>plan</think>", balanced),
    ] {
        let call = format!(
            "<tool_call>write<arg_key>text</arg_key><arg_value>{value}</arg_value></tool_call>"
        );
        let text = format!("{prefix}{call}");
        let (left, right) = text.split_at(prefix.len() + 3);
        let chars = text
            .char_indices()
            .map(|(i, c)| &text[i..i + c.len_utf8()])
            .collect();
        let options = ReasoningOptions {
            force_reasoning: Some(!prefix.is_empty()),
            ..Default::default()
        };
        for chunks in [vec![text.as_str()], vec![left, right], chars] {
            let mut detector = TagDetector::new(THINK, &options);
            let mut steps: Vec<_> = chunks.into_iter().map(|s| detector.push(s)).collect();
            steps.push(detector.finish());
            let reasoning: String = steps.iter().map(|(r, _)| r.as_str()).collect();
            let normal: String = steps.iter().map(|(_, n)| n.as_str()).collect();
            assert_eq!(reasoning, if prefix.is_empty() { "" } else { "plan" });
            assert_eq!(normal, call);
        }
    }
}
