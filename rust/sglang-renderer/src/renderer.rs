use std::collections::HashMap;

use serde_json::Value;
use sglang_processor::dynamo_protocols::types::CreateChatCompletionRequest;
use sglang_processor::openai::ChatModel;
use sglang_processor::{
    ChatFormatter, ChatFormatterOptions, ChatPrepareOptions, DynamoTokenizer, OneOrMany,
    PreparedChat, TemplateError, TokenizerBackend, continuation_in_reasoning,
    continues_final_message, extract_images, prompt_starts_in_reasoning, pydantic_bool,
    resolve_model_file, select_chat_formatter,
};

use crate::error::RenderError;
use crate::protocol::{
    RenderResponse, ResolvedImageMetadata, expand_image_placeholders,
    extract_and_rewrite_image_metadata, order_images_by_sources,
};
use crate::vision::{DEFAULT_DEEPSEEK_V41_IMAGE_TOKEN_ID, VisionConfig};

const DEEPSEEK_IMAGE_TOKEN: &str = "<｜deepseek_image｜>";
const KIMI_K3_TOOLS_CLOSE: &str = "<|close|>tools<|sep|>";

#[derive(Debug, Clone)]
pub struct RendererConfig {
    pub model_path: String,
    pub tokenizer_path: Option<String>,
    pub revision: Option<String>,
    pub chat_template: Option<String>,
    pub hf_chat_template_name: Option<String>,
    pub reasoning_parser: Option<String>,
    pub tool_call_parser: Option<String>,
    pub default_chat_template_kwargs: HashMap<String, Value>,
    pub tokenizer_backend: TokenizerBackend,
}

impl RendererConfig {
    pub fn for_model_path(model_path: impl Into<String>) -> Self {
        Self {
            model_path: model_path.into(),
            tokenizer_path: None,
            revision: None,
            chat_template: None,
            hf_chat_template_name: None,
            reasoning_parser: None,
            tool_call_parser: None,
            default_chat_template_kwargs: HashMap::new(),
            tokenizer_backend: TokenizerBackend::HuggingFace,
        }
    }
}

pub struct ChatRenderer {
    formatter: ChatFormatter,
    tokenizer: DynamoTokenizer,
    chat_model: ChatModel,
    vision: VisionConfig,
    image_token_id: Option<u32>,
    default_kwargs: HashMap<String, Value>,
    reasoning_parser: Option<String>,
    tool_call_parser: Option<String>,
}

impl ChatRenderer {
    pub fn load(config: &RendererConfig) -> Result<Self, RenderError> {
        let tokenizer_source = config
            .tokenizer_path
            .as_deref()
            .filter(|p| !p.is_empty())
            .unwrap_or(config.model_path.as_str());
        let revision = config.revision.as_deref();

        let config_json = load_optional_json(&config.model_path, revision, "config.json")?;
        let preprocessor_json =
            load_optional_json(&config.model_path, revision, "preprocessor_config.json")?;
        let vision =
            VisionConfig::from_model_files(config_json.as_ref(), preprocessor_json.as_ref())?;

        let tokenizer = DynamoTokenizer::load_with_backend(
            tokenizer_source,
            revision,
            config.tokenizer_backend,
        )
        .map_err(RenderError::Config)?;

        let (formatter, selection_error) = select_chat_formatter(&ChatFormatterOptions {
            tokenizer_path: tokenizer_source.to_owned(),
            model_path: config.model_path.clone(),
            revision: config.revision.clone(),
            chat_template: config.chat_template.clone(),
            tool_call_parser: config.tool_call_parser.clone(),
            reasoning_parser: config.reasoning_parser.clone(),
            hf_chat_template_name: config.hf_chat_template_name.clone(),
        });
        let mut formatter = formatter.ok_or_else(|| {
            RenderError::Config(
                selection_error.unwrap_or_else(|| "no usable chat template found".into()),
            )
        })?;
        if matches!(
            formatter,
            ChatFormatter::DeepSeekV4(None) | ChatFormatter::DeepSeekV41(None)
        ) {
            return Err(RenderError::Config(
                "DeepSeek-V4/V4.1 requires the checkpoint's tokenizer.json".into(),
            ));
        }
        if config.tokenizer_backend == TokenizerBackend::Fastokens
            && let Err(err) = formatter.enable_deepseek_fastokens()
        {
            tracing::warn!(%err, "fastokens unavailable for DeepSeek plain segments; using Hugging Face");
        }

        let mut chat_model = ChatModel::for_formatter(&formatter);
        chat_model.model_type = config_json
            .as_ref()
            .and_then(|cfg| cfg.get("model_type"))
            .and_then(Value::as_str)
            .map(str::to_owned);

        let reasoning_parser = config
            .reasoning_parser
            .clone()
            .or_else(|| infer_reasoning_parser(&formatter).map(str::to_owned));
        let image_token_id = resolve_image_token_id(&vision, &formatter, &tokenizer);

        Ok(Self {
            formatter,
            tokenizer,
            chat_model,
            vision,
            image_token_id,
            default_kwargs: config.default_chat_template_kwargs.clone(),
            reasoning_parser,
            tool_call_parser: config.tool_call_parser.clone(),
        })
    }

    pub fn image_token_id(&self) -> Option<u32> {
        self.image_token_id
    }

    pub fn render(&self, mut request: Value) -> Result<RenderResponse, RenderError> {
        if !request.is_object() {
            return Err(RenderError::BadRequest(
                "request body must be a JSON object".into(),
            ));
        }

        let request_stops = parse_stop_strings(&request)?;
        let stop_token_ids = parse_stop_token_ids(&request)?;
        let ignore_eos = parse_ignore_eos(&request)?;
        let resolved_images = extract_and_rewrite_image_metadata(&mut request, &self.vision)?;

        let rendered = self.render_and_encode(&request, &resolved_images)?;
        let (input_ids, mm_items) = if rendered.ordered_images.is_empty() {
            (rendered.raw_ids, Vec::new())
        } else {
            let image_token_id = self.image_token_id.ok_or_else(|| {
                RenderError::BadRequest(
                    "image_metadata parts supplied, but model has no configured image_token_id"
                        .into(),
                )
            })?;
            expand_image_placeholders(&rendered.raw_ids, image_token_id, &rendered.ordered_images)?
        };

        let stop = self.merge_stop_strings(&request, request_stops, ignore_eos);
        let (require_reasoning, initial_reasoning_state) =
            self.resolve_reasoning(&request, &rendered.rendered_prompt, &rendered.continuation);

        Ok(RenderResponse {
            input_ids,
            mm_items,
            stop,
            stop_token_ids,
            require_reasoning,
            initial_reasoning_state,
        })
    }

    fn render_and_encode(
        &self,
        request: &Value,
        resolved_images: &[ResolvedImageMetadata],
    ) -> Result<EncodedRender, RenderError> {
        let prepare_options = ChatPrepareOptions {
            allow_unverified_schema_regex: true,
        };

        match &self.formatter {
            ChatFormatter::DeepSeekV4(_) | ChatFormatter::DeepSeekV41(_) => {
                let encoded = self
                    .formatter
                    .encode_multimodal_request_with(request, &self.default_kwargs, prepare_options)
                    .ok_or_else(|| {
                        RenderError::Internal("DeepSeek formatter missing tokenizer".into())
                    })?
                    .map_err(map_template_error)?;
                let ordered_images = order_images_by_sources(&encoded.images, resolved_images)?;
                Ok(EncodedRender {
                    raw_ids: encoded.ids,
                    rendered_prompt: encoded.text,
                    continuation: String::new(),
                    ordered_images,
                })
            }
            ChatFormatter::Glm53 {
                has_image_placeholder: true,
                ..
            }
            | ChatFormatter::MiniMaxM3 {
                content_parts: Some(true),
                ..
            } if !resolved_images.is_empty() => {
                let media_prompt = self
                    .formatter
                    .render_request_with_media_with(request, &self.default_kwargs, prepare_options)
                    .map_err(map_template_error)?;
                let sources: Vec<String> = media_prompt
                    .media
                    .iter()
                    .map(|item| item.source.clone())
                    .collect();
                let ordered_images = order_images_by_sources(&sources, resolved_images)?;
                let prepared = PreparedChat::new(media_prompt.prompt, media_prompt.prefix);
                let raw_ids = encode_prepared(&prepared, &self.tokenizer)?;
                Ok(EncodedRender {
                    raw_ids,
                    rendered_prompt: prepared.prompt.into_text(),
                    continuation: prepared.continuation,
                    ordered_images,
                })
            }
            _ => {
                let prepared = self.prepare_generic_chat(request, prepare_options)?;
                let raw_ids = encode_prepared(&prepared, &self.tokenizer)?;
                let ordered_images = if resolved_images.is_empty() {
                    Vec::new()
                } else {
                    let sources =
                        extract_images(&request["messages"]).map_err(RenderError::BadRequest)?;
                    order_images_by_sources(&sources, resolved_images)?
                };
                Ok(EncodedRender {
                    raw_ids,
                    rendered_prompt: prepared.prompt.into_text(),
                    continuation: prepared.continuation,
                    ordered_images,
                })
            }
        }
    }

    fn prepare_generic_chat(
        &self,
        request: &Value,
        options: ChatPrepareOptions,
    ) -> Result<PreparedChat, RenderError> {
        match self
            .formatter
            .prepare_chat_with(request, &self.default_kwargs, options)
        {
            Ok(prepared) => Ok(prepared),
            Err(TemplateError::NeedsRenderFallback { .. })
                if self.formatter.allows_compat_fallback() =>
            {
                let typed: CreateChatCompletionRequest = serde_json::from_value(request.clone())
                    .map_err(|err| {
                        RenderError::BadRequest(format!("invalid chat completion request: {err}"))
                    })?;
                self.formatter
                    .prepare_chat_compat(&typed, request, &self.default_kwargs)
                    .map_err(map_template_error)
            }
            Err(err) => Err(map_template_error(err)),
        }
    }

    fn merge_stop_strings(
        &self,
        request: &Value,
        request_stops: Vec<String>,
        ignore_eos: bool,
    ) -> Vec<String> {
        let mut stops = Vec::new();
        if !ignore_eos && let Some(template_stops) = self.formatter.stop_strs() {
            match template_stops {
                OneOrMany::One(stop) => push_unique(&mut stops, stop),
                OneOrMany::Many(many) => {
                    for stop in many {
                        push_unique(&mut stops, stop);
                    }
                }
            }
        }
        if matches!(
            self.formatter,
            ChatFormatter::KimiK3 | ChatFormatter::KimiK31
        ) && self.tool_call_parser.as_deref() == Some("kimi_k3")
            && has_active_tools(request)
        {
            push_unique(&mut stops, KIMI_K3_TOOLS_CLOSE.to_owned());
        }
        for stop in request_stops {
            push_unique(&mut stops, stop);
        }
        stops
    }

    fn resolve_reasoning(
        &self,
        request: &Value,
        rendered_prompt: &str,
        continuation: &str,
    ) -> (bool, Option<String>) {
        let reasoning_parser = self.reasoning_parser.as_deref();
        let is_qwen4 = reasoning_parser.is_some_and(|name| name.eq_ignore_ascii_case("qwen4"));
        let previous_content = if !continuation.is_empty() {
            Some(continuation.to_owned())
        } else {
            continues_final_message(request)
                .unwrap_or(false)
                .then(|| request["messages"].as_array()?.last())
                .flatten()
                .filter(|msg| {
                    msg["role"]
                        .as_str()
                        .is_some_and(|role| role.eq_ignore_ascii_case("assistant"))
                })
                .map(|msg| msg["content"].as_str().unwrap_or_default().to_owned())
        };
        let prompt_for_reasoning: std::borrow::Cow<'_, str> =
            if is_qwen4 && !continuation.is_empty() {
                format!("{rendered_prompt}{continuation}").into()
            } else {
                rendered_prompt.into()
            };

        let mut force_reasoning = self
            .chat_model
            .request_thinking(reasoning_parser, request, &self.default_kwargs)
            .or_else(|| {
                prompt_starts_in_reasoning(reasoning_parser, &prompt_for_reasoning).then_some(true)
            });

        // DeepSeek's recipe renderer evaluates truthy non-bool `thinking` kwargs and
        // `SGLANG_DEFAULT_THINKING`; reflect an emitted `<think>` suffix on fresh turns.
        if previous_content.is_none()
            && force_reasoning != Some(true)
            && prompt_starts_in_reasoning(reasoning_parser, &prompt_for_reasoning)
        {
            force_reasoning = Some(true);
        }

        if let (Some(parser), Some(prev)) = (reasoning_parser, previous_content.as_deref())
            && !prev.is_empty()
            && !is_qwen4
            && force_reasoning == Some(true)
            && !continuation_in_reasoning(parser, prev, true)
        {
            force_reasoning = Some(false);
        }

        let require_reasoning = force_reasoning == Some(true);
        let initial_reasoning_state = match (reasoning_parser, previous_content.as_deref()) {
            (Some(parser), Some(prev)) => {
                let open = continuation_in_reasoning(parser, prev, require_reasoning);
                Some(if open { "open" } else { "closed" }.to_owned())
            }
            _ => None,
        };

        (require_reasoning, initial_reasoning_state)
    }
}

struct EncodedRender {
    raw_ids: Vec<u32>,
    rendered_prompt: String,
    continuation: String,
    ordered_images: Vec<ResolvedImageMetadata>,
}

fn encode_prepared(
    prepared: &PreparedChat,
    tokenizer: &DynamoTokenizer,
) -> Result<Vec<u32>, RenderError> {
    let ids = prepared
        .encode(tokenizer)
        .map_err(|err| RenderError::Internal(err.to_string()))?;
    ids.into_iter()
        .map(|id| {
            u32::try_from(id).map_err(|_| RenderError::Internal(format!("negative token id {id}")))
        })
        .collect()
}

fn load_optional_json(
    model_path: &str,
    revision: Option<&str>,
    filename: &str,
) -> Result<Option<Value>, RenderError> {
    let Some(path) = resolve_model_file(model_path, revision, filename) else {
        return Ok(None);
    };
    let raw = std::fs::read_to_string(&path)
        .map_err(|err| RenderError::Config(format!("failed to read `{path}`: {err}")))?;
    let parsed = serde_json::from_str(&raw)
        .map_err(|err| RenderError::Config(format!("failed to parse `{path}`: {err}")))?;
    Ok(Some(parsed))
}

fn infer_reasoning_parser(formatter: &ChatFormatter) -> Option<&'static str> {
    match formatter {
        ChatFormatter::DeepSeekV41(_) => Some("deepseek-v41"),
        ChatFormatter::DeepSeekV4(_) => Some("deepseek-v4"),
        ChatFormatter::KimiK3 | ChatFormatter::KimiK31 => Some("kimi_k3"),
        ChatFormatter::Glm53 { .. } => Some("glm45"),
        ChatFormatter::MiniMaxM3 { .. } => Some("minimax-m3"),
        ChatFormatter::Qwen38 { .. } => Some("qwen3"),
        ChatFormatter::Step3p5 { .. } => Some("step3p5"),
        ChatFormatter::Beam { .. } => Some("beam"),
        _ => None,
    }
}

fn resolve_image_token_id(
    vision: &VisionConfig,
    formatter: &ChatFormatter,
    tokenizer: &DynamoTokenizer,
) -> Option<u32> {
    if let Some(id) = vision.image_token_id {
        return Some(id);
    }
    let lookup = |token: &str| tokenizer.tokenizer().token_to_id(token).ok().flatten();
    if matches!(
        formatter,
        ChatFormatter::DeepSeekV4(_) | ChatFormatter::DeepSeekV41(_)
    ) {
        return lookup(DEEPSEEK_IMAGE_TOKEN).or(Some(DEFAULT_DEEPSEEK_V41_IMAGE_TOKEN_ID));
    }
    if let Some(placeholder) = formatter.media_placeholders().image
        && let Some(id) = lookup(placeholder)
    {
        return Some(id);
    }
    ["<|image_pad|>", "<image>", DEEPSEEK_IMAGE_TOKEN]
        .into_iter()
        .find_map(lookup)
}

fn parse_stop_strings(request: &Value) -> Result<Vec<String>, RenderError> {
    match request.get("stop") {
        None | Some(Value::Null) => Ok(Vec::new()),
        Some(Value::String(stop)) => Ok(vec![stop.clone()]),
        Some(Value::Array(items)) => items
            .iter()
            .enumerate()
            .map(|(i, item)| {
                item.as_str()
                    .map(str::to_owned)
                    .ok_or_else(|| RenderError::BadRequest(format!("stop[{i}] must be a string")))
            })
            .collect(),
        Some(_) => Err(RenderError::BadRequest(
            "stop must be a string or an array of strings".into(),
        )),
    }
}

fn parse_stop_token_ids(request: &Value) -> Result<Vec<u32>, RenderError> {
    match request.get("stop_token_ids") {
        None | Some(Value::Null) => Ok(Vec::new()),
        Some(Value::Array(items)) => items
            .iter()
            .enumerate()
            .map(|(i, item)| {
                item.as_u64()
                    .and_then(|v| u32::try_from(v).ok())
                    .ok_or_else(|| {
                        RenderError::BadRequest(format!(
                            "stop_token_ids[{i}] must be a non-negative integer"
                        ))
                    })
            })
            .collect(),
        Some(_) => Err(RenderError::BadRequest(
            "stop_token_ids must be an array of non-negative integers".into(),
        )),
    }
}

fn parse_ignore_eos(request: &Value) -> Result<bool, RenderError> {
    match request.get("ignore_eos") {
        None | Some(Value::Null) => Ok(false),
        Some(value) => pydantic_bool(value)
            .map_err(|err| RenderError::BadRequest(format!("ignore_eos: {err}"))),
    }
}

fn has_active_tools(request: &Value) -> bool {
    request
        .get("tools")
        .and_then(Value::as_array)
        .is_some_and(|tools| !tools.is_empty())
        && request.get("tool_choice").and_then(Value::as_str) != Some("none")
}

fn push_unique(target: &mut Vec<String>, item: String) {
    if !target.iter().any(|existing| existing == &item) {
        target.push(item);
    }
}

fn map_template_error(error: TemplateError) -> RenderError {
    match error {
        TemplateError::Tokenize(err) => RenderError::Internal(err.to_string()),
        other => RenderError::BadRequest(other.to_string()),
    }
}
