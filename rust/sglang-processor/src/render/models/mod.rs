//! Model-specific SGLang behaviour around Dynamo's formatters.

mod beam;
mod deepseek_v4;
mod glm53;
pub(super) mod hunyuan;
mod kimi_k25;
mod kimi_k3;
pub(super) mod minimax_m3;
pub(super) mod nemotron;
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
pub(super) use self::glm53::{is_glm53, render as render_glm53};
#[cfg(feature = "tokenizer")]
pub(crate) use self::kimi_k3::kimi_k3_chunks;
pub(super) use self::kimi_k3::{
    render as render_kimi_k3, validate_request as validate_kimi_request,
};
pub(super) use self::kimi_k25::{deep_sort, encode_tools_to_typescript};
pub(super) use self::minimax_m3::{
    IMAGE_PLACEHOLDER as MINIMAX_M3_IMAGE_TOKEN, is_minimax_m3, prints_arguments_as_xml,
    render as render_minimax_m3, validate_request as validate_minimax_m3,
};
pub use self::pydantic_dump::continues_final_message;
#[cfg(feature = "openai")]
pub(crate) use self::pydantic_dump::pydantic_bool;
pub(super) use self::pydantic_dump::{
    engine_message, normalize_tools, parse_tool_arguments, split_jinja_continuation,
    tool_model_dump, validate_tokenize_tools, validate_tools_only, validated_tools,
};
pub(super) use self::qwen38::{
    DEVELOPER_ERROR as QWEN38_DEVELOPER_ERROR, is_qwen38, render as render_qwen38,
    takes_content_parts,
};
pub(super) use self::schema_types::normalize_json_schema_types;
pub(super) use self::step3p5::{is_step3p5, render as render_step3p5};
pub(super) use self::template_context::{
    PreservedRefRequest, TokenizationKwargMode, preserve_jinja_context, preserve_messages,
    prints_unlike_python, validate_jinja_kwargs,
};

/// Model-specific effort and request-normalization hooks invoked by generic
/// template preparation without embedding model rules in `template.rs`.
#[derive(Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct ModelReasoningHooks {
    hunyuan_effort: bool,
    pub(super) minimax_m3: bool,
    gpt_oss: bool,
    gigachat4: bool,
}

impl ModelReasoningHooks {
    pub(super) fn from_model_type(model_type: Option<&str>) -> Self {
        let is = |expected: &str| model_type.is_some_and(|t| t.eq_ignore_ascii_case(expected));
        Self {
            hunyuan_effort: false,
            minimax_m3: is("minimax_m3_vl"),
            gpt_oss: is("gpt_oss"),
            gigachat4: is("gigachat4"),
        }
    }

    pub(super) fn merge_model_type(mut self, model_type: Option<&str>) -> Self {
        let extra = Self::from_model_type(model_type);
        self.minimax_m3 |= extra.minimax_m3;
        self.gpt_oss |= extra.gpt_oss;
        self.gigachat4 |= extra.gigachat4;
        self
    }

    /// Enable template-specific reasoning-parser rules (e.g. Hunyuan effort
    /// normalization when `--reasoning-parser hunyuan` pairs with a matching
    /// checkpoint template).
    pub(super) fn configure_template_parser(&mut self, parser: Option<&str>, effort: ModelEffort) {
        self.hunyuan_effort =
            parser.is_some_and(hunyuan::is_parser) && effort == ModelEffort::Hunyuan;
    }

    /// Whether `chat_template_kwargs.reasoning_effort` moves onto the request
    /// effort before merging server defaults (`serving_chat._convert_to_internal_request`).
    pub(super) fn moves_kwargs_effort_to_request(self) -> bool {
        !self.hunyuan_effort
    }
    /// Whether supplied-`input_ids` validation must also check model-specific
    /// effort rules via `template_reasoning_args`.
    pub(super) fn needs_effort_validation(self) -> bool {
        self.hunyuan_effort || self.gpt_oss
    }

    /// `serving_chat._process_messages`: GigaChat4 sorts text-only tool-result
    /// runs by `tool_calls` order before rendering.
    pub(super) fn canonicalize_messages(
        self,
        messages: Vec<serde_json::Value>,
    ) -> Vec<serde_json::Value> {
        if self.gigachat4 {
            minimax_m3::canonical_tool_order(messages)
        } else {
            messages
        }
    }

    /// `serving_chat._process_messages`: GigaChat4 preserves tool-result text
    /// parts lists instead of flattening them via `normalize_tool_content`.
    pub(super) fn flattens_tool_content(self) -> bool {
        !self.gigachat4
    }

    pub(super) fn validate_chat_request(self, body: &serde_json::Value) -> Result<(), String> {
        if self.minimax_m3 {
            validate_minimax_m3(body)?;
        }
        Ok(())
    }

    /// `serving_chat._convert_to_internal_request`: Harmony forbids
    /// `chat_template_kwargs.reasoning_effort == "none"` on chat requests.
    pub(super) fn validate_kwargs_effort(
        self,
        kwargs_effort: Option<&serde_json::Value>,
    ) -> Result<(), String> {
        if self.gpt_oss && kwargs_effort.and_then(serde_json::Value::as_str) == Some("none") {
            return Err("Harmony does not support reasoning effort none".into());
        }
        Ok(())
    }

    pub(super) fn before_defaults(
        self,
        kwargs: &mut std::collections::HashMap<String, serde_json::Value>,
        effort: &mut Option<serde_json::Value>,
        body: &serde_json::Value,
    ) {
        if self.minimax_m3 {
            minimax_m3::normalize(kwargs, effort, &body["thinking"]);
        }
    }

    pub(super) fn apply_hunyuan_effort(
        self,
        kwargs: &mut std::collections::HashMap<String, serde_json::Value>,
        effort: &mut Option<serde_json::Value>,
    ) -> Result<(), String> {
        if self.hunyuan_effort {
            hunyuan::apply(effort, kwargs)?;
        }
        Ok(())
    }

    pub(super) fn after_defaults(
        self,
        kwargs: &mut std::collections::HashMap<String, serde_json::Value>,
        effort: &mut Option<serde_json::Value>,
        body: &serde_json::Value,
    ) -> Result<(), String> {
        if self.minimax_m3 {
            minimax_m3::normalize(kwargs, effort, &body["thinking"]);
        }
        self.apply_hunyuan_effort(kwargs, effort)
    }
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) enum ModelEffort {
    Hunyuan,
    Nemotron,
    #[default]
    Default,
}

impl ModelEffort {
    pub(super) fn detect(source: &str) -> Self {
        super::thinking::detect_reasoning_mode(source).effort
    }

    /// Whether `parser` uses a model-specific effort toggle instead of generic
    /// checkpoint toggle rules, and whether `checkpoint` enables reasoning by
    /// default for that parser.
    pub(super) fn legacy_effort_toggle(
        parser: &str,
        checkpoint: Option<&str>,
    ) -> Option<(bool, &'static [&'static str])> {
        hunyuan::legacy_effort_toggle(parser, checkpoint)
    }

    /// Whether this template's reasoning mode rule stops `REASONING_MODE_RULES`
    /// without producing a generic thinking toggle (e.g. Hunyuan effort).
    pub(super) fn suppresses_legacy_toggle(self) -> bool {
        matches!(self, Self::Hunyuan)
    }

    pub(super) fn apply(
        self,
        effort: Option<&serde_json::Value>,
        kwargs: &mut std::collections::HashMap<String, serde_json::Value>,
    ) {
        if self == Self::Nemotron {
            nemotron::apply(effort, kwargs);
        }
    }
}
