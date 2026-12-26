//! Model-specific SGLang behaviour around Dynamo's formatters.

mod beam;
mod deepseek_v4;
mod glm53;
mod kimi_k25;
mod kimi_k3;
mod minimax_m3;
mod pydantic_dump;
mod qwen38;
mod schema_types;
mod step3p5;
mod template_context;

pub(super) use self::beam::{is_beam, render as render_beam};
pub use self::deepseek_v4::DeepSeekTokenizer;
pub(super) use self::deepseek_v4::render as render_deepseek_v4;
pub(crate) use self::deepseek_v4::thinking as deepseek_v4_thinking;
#[cfg(feature = "openai")]
pub(crate) use self::deepseek_v4::{
    continued_message as deepseek_v4_continued_message, parse_start as deepseek_v4_parse_start,
    special_tokens as deepseek_v4_special_tokens, task as deepseek_v4_task,
};
pub(super) use self::glm53::{
    IMAGE_PLACEHOLDER as GLM53_IMAGE_TOKEN, is_glm53, normalize_tool_content,
    render as render_glm53, supports_images as glm53_supports_images,
};
pub(super) use self::kimi_k3::render as render_kimi_k3;
pub(super) use self::kimi_k25::{deep_sort, encode_tools_to_typescript};
pub(super) use self::minimax_m3::{
    IMAGE_PLACEHOLDER as MINIMAX_M3_IMAGE_TOKEN, is_minimax_m3, prints_arguments_as_xml,
    render as render_minimax_m3,
};
pub use self::pydantic_dump::continues_final_message;
pub(crate) use self::pydantic_dump::pydantic_bool;
pub(super) use self::pydantic_dump::{function_dump, split_continuation};
pub(super) use self::qwen38::{
    DEVELOPER_ERROR as QWEN38_DEVELOPER_ERROR, is_qwen38, render as render_qwen38,
    takes_content_parts,
};
pub(super) use self::step3p5::{is_step3p5, render as render_step3p5};
pub(super) use self::template_context::preserve_messages;
