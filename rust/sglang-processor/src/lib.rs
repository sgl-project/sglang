//! Shared SGLang wrappers over Dynamo's frontend crates.
//!
//! The library resolves model files, loads and applies chat templates,
//! tokenizes rendered prompts, and parses generated output into chat events using
//! `dynamo-renderer`, `dynamo-tokenizers`, and Dynamo's parsers. Hosts own
//! request types, sampling, validation, transport, and runtime.

#[cfg(feature = "output")]
mod beam_format;
#[cfg(any(feature = "render", feature = "openai"))]
mod chat_protocol;
#[cfg(all(feature = "render", feature = "openai"))]
mod deepseek_output;
mod error;
#[cfg(feature = "output")]
mod kimi_k3_format;
#[cfg(feature = "mm")]
mod mm;
mod model_files;
#[cfg(feature = "openai")]
pub mod openai;
#[cfg(feature = "output")]
pub mod output;
#[cfg(feature = "parser")]
mod parser;
#[cfg(any(feature = "output", feature = "render"))]
#[cfg_attr(not(feature = "output"), allow(dead_code))]
mod py;
#[cfg(any(feature = "render", feature = "openai"))]
#[path = "render/reasoning.rs"]
mod reasoning;
#[cfg(feature = "render")]
mod render;
#[cfg(feature = "output")]
mod think;
#[cfg(feature = "tokenizer")]
mod tokenizer;
#[cfg(feature = "output")]
mod tool_call;

#[cfg(any(feature = "render", feature = "openai"))]
pub use chat_protocol::{MEDIA_PART_TYPES, has_media_parts, is_media_part_type};
#[cfg(feature = "render")]
pub use chat_protocol::{normalize_tokenize_chat_options, parse_chat_input_ids, pydantic_bool};
#[cfg(all(feature = "render", feature = "openai"))]
pub use deepseek_output::{
    DeepSeekDelta, DeepSeekFinish, DeepSeekOutput, DeepSeekOutputOptions, DeepSeekOutputParser,
    DeepSeekStopMatch, DeepSeekToolCall, DeepSeekToolCallDelta,
};
pub use error::ProcessorError;
#[cfg(feature = "mm")]
pub use mm::{
    MmDecoded, MmOutput, MmOutputItem, MmProcessor, MmVideo, VideoConfig, VideoHints,
    VideoSampling, frame_indices,
};
pub use model_files::{resolve_model_file, resolve_tokenizer_file};
#[cfg(feature = "output")]
pub use output::{
    GEMMA4_REASONING_START, OutputDelta, OutputPipeline, OutputPipelineConfig, OutputSegment,
    OutputStream, ParsedOutput, ReasoningOptions, ToolCallItem, ToolChoiceMode, ToolConstraint,
    ToolSpec, continuation_in_reasoning, dynamo_tool_parser_name, prompt_starts_in_reasoning,
    tool_call_id,
};
#[cfg(feature = "parser")]
pub use parser::{
    ReasoningStreamSplitter, ToolCallOptions, chat_tool_definitions, dynamo_tool_choice,
    parse_tool_calls, split_reasoning, tool_call_stream, tool_constraint,
    validate_reasoning_parser,
};
#[cfg(all(feature = "render", feature = "tokenizer"))]
pub use render::kimi_k3_chunks;
#[cfg(feature = "render")]
pub use render::{
    ChatFormatter, ChatFormatterOptions, ChatForwardingScope, ChatPrepareOptions,
    DeepSeekTokenizer, EncodedPrompt, MediaKind, MediaPlaceholders, MediaPrompt, MediaRef,
    OneOrMany, PreparedChat, TemplateArgs, TemplateError, ThinkingTemplates, ValidatedChat,
    ValidatedTokenizeChat, continues_final_message, extract_images, extract_videos,
    has_image_parts, load_chat_formatter, requested_effort, requested_thinking,
    select_chat_formatter,
};
#[cfg(feature = "tokenizer")]
pub use tokenizer::{DynamoTokenizer, TextTokenizer, TokenizerBackend, load_tokenizer};

// Dynamo crates whose types appear in this crate's public API. Hosts use these
// re-exports so their Dynamo versions always match the processor's.
#[cfg(feature = "mm")]
pub use dynamo_multimodal;
#[cfg(feature = "parser")]
pub use dynamo_parsers;
#[cfg(any(feature = "parser", feature = "render"))]
pub use dynamo_protocols;
#[cfg(feature = "render")]
pub use dynamo_renderer;
#[cfg(feature = "tokenizer")]
pub use dynamo_tokenizers;
