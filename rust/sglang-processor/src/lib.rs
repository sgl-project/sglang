//! Shared SGLang wrappers over Dynamo's frontend crates.
//!
//! The library resolves model files, loads and applies chat templates,
//! tokenizes rendered prompts, and parses generated output into chat events using
//! `dynamo-renderer`, `dynamo-tokenizers`, and Dynamo's parsers. Hosts own
//! request types, sampling, validation, transport, and runtime.

#[cfg(any(feature = "parser", feature = "openai"))]
mod beam_format;
#[cfg(any(feature = "render", feature = "openai"))]
mod chat_protocol;
#[cfg(all(feature = "render", feature = "openai"))]
mod deepseek_output;
mod error;
#[cfg(any(feature = "parser", feature = "openai"))]
mod kimi_k3_format;
#[cfg(feature = "mm")]
mod mm;
mod model_files;
#[cfg(feature = "openai")]
pub mod openai;
#[cfg(feature = "parser")]
mod parser;
#[cfg(any(feature = "parser", feature = "openai", feature = "render"))]
#[cfg_attr(not(any(feature = "parser", feature = "openai")), allow(dead_code))]
mod py;
#[cfg(any(feature = "render", feature = "openai"))]
#[path = "render/reasoning.rs"]
mod reasoning;
#[cfg(feature = "render")]
mod render;
#[cfg(any(feature = "parser", feature = "openai", feature = "render"))]
#[path = "render/models/schema_types.rs"]
pub(crate) mod schema_types;
#[cfg(any(feature = "parser", feature = "openai"))]
mod think;
#[cfg(feature = "tokenizer")]
mod tokenizer;
#[cfg(any(feature = "parser", feature = "openai"))]
mod tool_call;

#[cfg(all(feature = "tokenizer", any(feature = "parser", feature = "openai")))]
pub use beam_format::preserved_stop_token_ids;
#[cfg(any(feature = "parser", feature = "openai"))]
pub use beam_format::{
    BEAM_JSON_ARRAY_PARSER, BEAM_TOOL_CLOSE_TOKEN, BeamGrammarStart, BeamStopSettlementConfig,
    BeamTemplateInfo, BeamThinkingClosers, apply_continuation_opener, beam_json_param_keys,
    settle_beam_stop, validate_beam_response_template, validate_beam_response_template_json,
};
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
#[cfg(feature = "openai")]
pub use openai::beam_tag::{
    BeamGrammarInput, BeamGrammarPlan, BeamToolChoice, REASONING_IN_GRAMMAR_KEY, plan_beam_grammar,
};
#[cfg(feature = "parser")]
pub use parser::{
    ChatEvent, ChatFinishReason, ChatResponseProcessor, ChatToolCallDelta, DecodedChatEvent,
    GEMMA4_REASONING_START, ReasoningStreamSplitter, ToolCallOptions, ToolConstraint,
    chat_tool_definitions, dynamo_tool_choice, dynamo_tool_parser_name, is_gemma4_reasoning_parser,
    parse_tool_calls, parse_tool_calls_with_beam_closers, split_reasoning, tool_call_stream,
    tool_constraint,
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
#[cfg(any(feature = "parser", feature = "openai", feature = "render"))]
pub use schema_types::{
    is_valid_tool_schema, prepare_tool_schema, schema_is_server_fast_path, schema_is_standard,
};
#[cfg(any(feature = "parser", feature = "openai"))]
pub use think::{
    BeamReasoningOptions, ReasoningOptions, continuation_in_reasoning, prompt_starts_in_reasoning,
};
#[cfg(feature = "tokenizer")]
pub use tokenizer::{DynamoTokenizer, TextTokenizer, TokenizerBackend, load_tokenizer};
#[cfg(any(feature = "parser", feature = "openai"))]
pub use tool_call::tool_call_id;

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
