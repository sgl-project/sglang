//! SGLang's tool-call detectors ported from Python (`function_call/`) plus
//! shared synchronous `dynamo-parsers-v2` adapters for `output`, `parser`,
//! and `openai`.

mod models;
pub(crate) mod v2;

pub(crate) use self::models::{
    supports_tool_parser as supports_native_tool_parser, tool_detector as native_tool_detector,
};

/// Whether `tool_parser` is qualified for `/generate` lowering on `openai`.
#[cfg(feature = "openai")]
pub(crate) fn supports_openai_tool_parser(tool_parser: &str) -> bool {
    models::supports_tool_parser(tool_parser) || v2::supports_openai_tool_parser(tool_parser)
}

/// One parsed tool call or streaming tool-call delta piece (`ToolCallItem`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ToolCallItem {
    pub tool_index: i64,
    /// Parser-provided call id when the wire format carries one (e.g.,
    /// Kimi-K2); `None` lets the host assign its own id.
    pub id: Option<String>,
    pub name: String,
    pub parameters: String,
}

/// `(normal_text, calls)`: `StreamingParseResult`.
pub(crate) type Parsed = (String, Vec<ToolCallItem>);

/// SGLang's `BaseFormatDetector`, as `FunctionCallParser` drives it.
pub(crate) trait ToolDetector: Send + Sync {
    fn has_tool_call(&self, text: &str) -> bool;
    /// `FunctionCallParser.parse_non_stream`.
    fn parse_non_stream(&self, text: &str) -> Parsed;
    /// `parse_stream_chunk`, plus `parse_stream_end` when `flush`.
    fn parse_stream(&mut self, text: &str, flush: bool) -> Parsed;
}

/// Python's `call_` id: 24 hex digits of a UUID4.
pub fn tool_call_id() -> String {
    format!("call_{}", &uuid::Uuid::new_v4().simple().to_string()[..24])
}
