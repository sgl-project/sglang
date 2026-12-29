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

#[test]
fn tool_argument_keeps_literal_think() {
    use crate::think::{ReasoningOptions, TagDetector};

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
        let chars: Vec<_> = text
            .char_indices()
            .map(|(i, c)| &text[i..i + c.len_utf8()])
            .collect();
        for config in [THINK, super::qwen3::THINK] {
            assert_eq!(TagDetector::new(config, &options).parse(&text), expected);
            for chunks in [&[text.as_str()][..], &[left, right], chars.as_slice()] {
                let mut detector = TagDetector::new(config, &options);
                let mut steps: Vec<_> = chunks.iter().map(|s| detector.push(s)).collect();
                steps.push(detector.finish());
                let reasoning = steps.iter().map(|(r, _)| r.as_str()).collect();
                let normal = steps.iter().map(|(_, n)| n.as_str()).collect();
                assert_eq!((reasoning, normal), expected);
            }
        }
    }
}
