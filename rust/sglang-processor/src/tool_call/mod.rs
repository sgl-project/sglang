//! SGLang's tool-call detectors ported from Python (`function_call/`) plus
//! shared synchronous `dynamo-parsers-v2` adapters for `parser` and `openai`.

mod models;
pub(crate) mod v2;

#[cfg(feature = "openai")]
use serde_json::Value;

#[cfg(feature = "parser")]
pub(crate) use self::models::tool_detector as native_tool_detector;

/// Whether [`tool_detector`] handles `tool_parser` on the `openai` path.
#[cfg(feature = "openai")]
pub(crate) fn supports_tool_parser(tool_parser: &str) -> bool {
    models::supports_tool_parser(tool_parser) || v2::supports_openai_tool_parser(tool_parser)
}

/// Select the SGLang native port or a qualified `dynamo-parsers-v2` detector.
#[cfg(feature = "openai")]
pub(crate) fn tool_detector(tool_parser: &str, tools: &[Value]) -> Option<Box<dyn ToolDetector>> {
    models::tool_detector(tool_parser, tools).or_else(|| v2::v2_tool_detector(tool_parser, tools))
}

/// One parsed call: `ToolCallItem`.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct ToolCallItem {
    pub tool_index: i64,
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
    /// Ordered `(normal, calls)` segments for one stream chunk when prose can
    /// surround tool calls within the same chunk.
    #[cfg(feature = "openai")]
    fn parse_stream_segments(&mut self, text: &str, flush: bool) -> Vec<Parsed> {
        vec![self.parse_stream(text, flush)]
    }
}

/// Python's `call_` id: 24 hex digits of a UUID4.
pub fn tool_call_id() -> String {
    format!("call_{}", &uuid::Uuid::new_v4().simple().to_string()[..24])
}
