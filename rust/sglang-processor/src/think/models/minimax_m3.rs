//! MiniMax-M3 (`MiniMaxM3Detector` in `parser/reasoning_parser.py`):
//! `<mm:think>...</mm:think>`, dropping a stray leading `</mm:think>` when
//! not inside reasoning.

use crate::py::py_lstrip;
use crate::think::{ForceMode, ReasoningDefault, ReasoningOptions, TagConfig, TagDetector};

pub(super) const THINK_OPEN: &str = "<mm:think>";
pub(super) const THINK_END: &str = "</mm:think>";

const TAG_CONFIG: TagConfig = TagConfig {
    start: THINK_OPEN,
    start_text: THINK_OPEN,
    end: THINK_END,
    tool_start: None,
    tool_start_at_line_start: false,
    tool_call_ends_thinking: false,
    force: ForceMode::Optional,
    default_force_nonempty_content: false,
    reasoning_default: ReasoningDefault::always(),
    request_thinking: false,
};

#[derive(Debug, Clone)]
pub(crate) struct MiniMaxM3Detector {
    base: TagDetector,
    lead_buffer: String,
    checked_leading_close: bool,
}

impl MiniMaxM3Detector {
    pub(crate) fn new(options: &ReasoningOptions) -> Self {
        Self {
            base: TagDetector::new(&TAG_CONFIG, options),
            lead_buffer: String::new(),
            checked_leading_close: false,
        }
    }

    pub(crate) fn parse(&mut self, text: &str) -> (String, String) {
        let stripped = py_lstrip(text);
        let text = if !self.base.in_reasoning()
            && let Some(rest) = stripped.strip_prefix(THINK_END)
        {
            rest
        } else {
            text
        };
        self.base.parse(text)
    }

    pub(crate) fn push(&mut self, text: &str) -> (String, String) {
        let owned;
        let chunk = if !self.checked_leading_close && !self.base.in_reasoning() {
            let stripped = py_lstrip(text);
            if stripped.is_empty() {
                self.lead_buffer.push_str(text);
                return Default::default();
            }
            self.checked_leading_close = true;
            if let Some(rest) = stripped.strip_prefix(THINK_END) {
                self.lead_buffer = String::new();
                if rest.is_empty() {
                    return Default::default();
                }
                rest
            } else if self.lead_buffer.is_empty() {
                text
            } else {
                owned = std::mem::take(&mut self.lead_buffer) + text;
                owned.as_str()
            }
        } else {
            text
        };
        self.base.push(chunk)
    }

    pub(crate) fn finish(&mut self) -> (String, String) {
        self.base.finish()
    }
}
