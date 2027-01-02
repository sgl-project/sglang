//! Step5 (`Step5Detector` in `parser/reasoning_parser.py`): always starts in
//! reasoning unless closed in `previous_content`, `<tool_call>` ends reasoning,
//! and streaming never reopens reasoning once closed.

use crate::think::{ForceMode, ReasoningDefault, ReasoningOptions, TagConfig, TagDetector};

pub(super) const THINK_OPEN: &str = "<think>";
pub(super) const THINK_END: &str = "</think>";
pub(super) const TOOL_START: &str = "<tool_call>";

const TAG_CONFIG: TagConfig = TagConfig {
    start: THINK_OPEN,
    start_text: THINK_OPEN,
    end: THINK_END,
    tool_start: Some(TOOL_START),
    tool_start_at_line_start: false,
    tool_call_ends_thinking: false,
    force: ForceMode::AlwaysTrue,
    default_force_nonempty_content: false,
    reasoning_default: ReasoningDefault::always(),
    request_thinking: true,
};

#[derive(Debug, Clone)]
pub(crate) struct Step5Detector {
    base: TagDetector,
}

impl Step5Detector {
    pub(crate) fn new(options: &ReasoningOptions) -> Self {
        let mut base = TagDetector::new(&TAG_CONFIG, options);
        if options
            .previous_content
            .as_deref()
            .is_some_and(|prev| prev.contains(TOOL_START))
        {
            base.set_in_reasoning(false);
        }
        Self { base }
    }

    pub(crate) fn parse(&mut self, text: &str) -> (String, String) {
        self.base.parse(text)
    }

    pub(crate) fn push(&mut self, text: &str) -> (String, String) {
        if !self.base.in_reasoning() {
            return (String::new(), text.to_owned());
        }
        if !self.base.stripped_think_start() {
            let buf = self.base.buffer();
            let matches_open = match THINK_OPEN.strip_prefix(buf) {
                Some(rest) => text.starts_with(rest) || rest.starts_with(text),
                None => buf.starts_with(THINK_OPEN),
            };
            if !matches_open {
                self.base.mark_stripped_think_start();
            }
        }
        self.base.push(text)
    }

    pub(crate) fn finish(&mut self) -> (String, String) {
        self.base.finish()
    }
}
