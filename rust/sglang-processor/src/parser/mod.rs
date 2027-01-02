//! Compatibility wrappers over Dynamo's V1 reasoning and tool parsers.
//!
//! Synchronous native and V2 output parsing lives in [`crate::output`]. This
//! module retains the V1 async tool-calling jail, V1-only reasoning parsers,
//! and `dynamo-parsers` tool-constraint helpers still used by `sglang-server`.

mod reasoning;
mod tools;

pub use self::reasoning::{ReasoningStreamSplitter, split_reasoning, validate_reasoning_parser};
pub use self::tools::{
    ToolCallOptions, chat_tool_definitions, dynamo_tool_choice, parse_tool_calls, tool_call_stream,
    tool_constraint,
};
