//! Chat formatter selection from a model's template files and identity.

use std::sync::Arc;

use dynamo_renderer::deepseek::v32::DeepSeekV32Formatter;
use dynamo_renderer::{PromptFormatter, kimi_k3_formatter_for, native_formatter_for};

use super::legacy::infer_legacy_template_from_model_path;
use super::loader::{DeveloperErrors, LoadChatFormatterOptions, load_chat_formatter_with_options};
use super::{ChatFormatter, TemplateError, ThinkingTemplates};
use crate::model_files::{
    CheckpointChatTemplates, discover_checkpoint_chat_templates, resolve_model_file,
};

/// Model and template sources used to select a chat formatter.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ChatFormatterOptions {
    pub tokenizer_path: String,
    pub model_path: String,
    pub revision: Option<String>,
    pub chat_template: Option<String>,
    pub tool_call_parser: Option<String>,
    pub reasoning_parser: Option<String>,
    pub hf_chat_template_name: Option<String>,
}

#[derive(Debug, Default)]
struct ModelIdentity {
    model_type: Option<String>,
    version: Option<String>,
    architectures: Vec<String>,
}

/// Select the model's chat formatter. Loading errors are returned as a message
/// so hosts can defer them until a chat request needs the template.
pub fn select_chat_formatter(
    config: &ChatFormatterOptions,
) -> (Option<ChatFormatter>, Option<String>) {
    if config.tokenizer_path.is_empty() {
        return (None, None);
    }
    let tokenizer_config_file = resolve_model_file(
        &config.tokenizer_path,
        config.revision.as_deref(),
        "tokenizer_config.json",
    );
    let model_source = if config.model_path.is_empty() {
        config.tokenizer_path.as_str()
    } else {
        config.model_path.as_str()
    };
    let model_config_file =
        resolve_model_file(model_source, config.revision.as_deref(), "config.json");
    let identity = model_config_file
        .as_deref()
        .map(load_model_identity)
        .unwrap_or_default();
    let model_type_lower = identity.model_type.as_deref().map(str::to_ascii_lowercase);
    let display_name_lower = model_source.to_ascii_lowercase();
    // Python's `load_chat_template` guesses a legacy template from the model
    // path before it reads the checkpoint's own template.
    let legacy_model = !config.model_path.is_empty()
        && infer_legacy_template_from_model_path(
            &config.model_path,
            identity.model_type.as_deref(),
            identity.version.as_deref(),
        )
        .is_some();
    let (files, fallback_file) = if config.chat_template.is_none() && !legacy_model {
        discover_checkpoint_chat_templates(&config.tokenizer_path, config.revision.as_deref())
    } else {
        (CheckpointChatTemplates::None, None)
    };
    let downgrade_to_hf =
        config.tool_call_parser.as_deref() == Some("kimi_k3") && !identity.is_kimi_k3();
    let loaded = load_chat_formatter_with_options(&LoadChatFormatterOptions {
        config_file: tokenizer_config_file.as_deref(),
        model_path: (!config.model_path.is_empty()).then_some(config.model_path.as_str()),
        model_type: identity.model_type.as_deref(),
        model_version: identity.version.as_deref(),
        chat_template_arg: config.chat_template.as_deref(),
        checkpoint_files: &files,
        fallback_file: fallback_file.as_deref(),
        hf_chat_template_name: config.hf_chat_template_name.as_deref(),
        preserve_model_context: !downgrade_to_hf,
    });
    // An explicit `--hf-chat-template-name` miss must fail loudly rather than
    // being swallowed by native encoder or parser overrides, while unrelated
    // Jinja compilation failures still allow native encoders to take over.
    if config
        .hf_chat_template_name
        .as_deref()
        .is_some_and(|name| !name.is_empty())
        && let Err(error @ TemplateError::NamedTemplate { .. }) = &loaded
    {
        return (
            None,
            Some(format!("this model has no usable chat template: {error}")),
        );
    }
    let parser = config.reasoning_parser.as_deref();
    let response_template = parser.is_some_and(|p| {
        p.eq_ignore_ascii_case("beam") || p.eq_ignore_ascii_case("response_template")
    });
    if !matches!(loaded, Ok((ChatFormatter::Legacy(_), _)))
        && (config.chat_template.is_none() || loaded.is_ok())
    {
        // `chat_encoding.resolve_chat_encoding_spec` gives the configured parser precedence.
        match config.tool_call_parser.as_deref() {
            Some("deepseekv41") => return deepseek_formatter(config, true, true),
            Some("deepseekv4") => return deepseek_formatter(config, false, true),
            Some("deepseekv32") => return (Some(deepseek_v32_compat(response_template)), None),
            Some("kimi_k3") => {
                // Python's `KimiK3ChatEncodingAdapter` calls `tokenizer.apply_chat_template`.
                // On a non-Kimi checkpoint that ships its own HF Jinja template, Dynamo's
                // hardcoded Kimi K3 formatter would emit Kimi wire tags instead of that
                // checkpoint's template; downgrade to the checkpoint's HuggingFace
                // compatibility formatter for direct Rust server fallback.
                if !identity.is_kimi_k3()
                    && let Ok((mut loaded @ ChatFormatter::HuggingFace { .. }, _)) = loaded
                {
                    if let ChatFormatter::HuggingFace {
                        response_template_parser,
                        ..
                    } = &mut loaded
                    {
                        *response_template_parser = response_template;
                    }
                    return (Some(loaded), None);
                }
                return (
                    Some(ChatFormatter::kimi_k3_for(
                        identity.model_type.as_deref(),
                        model_source,
                    )),
                    None,
                );
            }
            _ => {}
        }
        // A router configured with a tokenizer file and a model ID can lack
        // config.json. Use Dynamo's checkpoint name detection in that case.
        if identity.model_type.is_none() && identity.architectures.is_empty() && loaded.is_err() {
            let name = display_name_lower.rsplit('/').next().unwrap_or_default();
            if dynamo_renderer::deepseek_formatter_for(&None, name).is_some() {
                let version = name
                    .strip_prefix("deepseek")
                    .unwrap_or_default()
                    .trim_start_matches(['-', '_', '.']);
                if version.starts_with("v4.1") || version.starts_with("v41") {
                    return deepseek_formatter(config, true, false);
                }
                if version.split(['-', '_', '.']).next() == Some("v4") {
                    return deepseek_formatter(config, false, false);
                }
            }
        }
        if identity.is_deepseek_v41() || identity.is_deepseek_v4() {
            return deepseek_formatter(config, identity.is_deepseek_v41(), false);
        }
        let is_kimi_k3 = identity.is_kimi_k3()
            || (identity.model_type.is_none()
                && identity.architectures.is_empty()
                && kimi_k3_formatter_for(&model_type_lower, &display_name_lower, true).is_some());
        if is_kimi_k3 {
            return (
                Some(ChatFormatter::kimi_k3_for(
                    identity.model_type.as_deref(),
                    model_source,
                )),
                None,
            );
        }
        if identity.is_inkling()
            && let Some(formatter) =
                native_formatter_for(&Some("inkling_mm_model".to_owned()), &display_name_lower)
        {
            return (
                Some(ChatFormatter::HuggingFace {
                    formatter,
                    thinking: ThinkingTemplates::always(),
                    developer_errors: DeveloperErrors::default(),
                    jinja: None,
                    compat_flatten_text_parts: false,
                    compat_flatten_tool_content: false,
                    response_template_parser: response_template,
                    model_hooks: super::models::ModelReasoningHooks::default(),
                }),
                None,
            );
        }
    }
    // Python's `resolve_chat_encoding_spec`: a model's own encoder only when it
    // ships no template.
    if matches!(
        loaded,
        Err(TemplateError::Missing | TemplateError::MissingConfig)
    ) && config.chat_template.is_none()
        && let Some(formatter) = native_fallback(
            &identity,
            &model_type_lower,
            &display_name_lower,
            response_template,
        )
    {
        return (Some(formatter), None);
    }
    match loaded {
        Ok((mut formatter, template_source)) => {
            match &mut formatter {
                ChatFormatter::HuggingFace {
                    jinja,
                    response_template_parser,
                    ..
                } => {
                    if let Some(jinja) = jinja {
                        jinja.configure_reasoning_parser(parser);
                    }
                    *response_template_parser = response_template;
                }
                ChatFormatter::Beam {
                    response_template_parser: flag,
                    ..
                }
                | ChatFormatter::Glm53 {
                    response_template_parser: flag,
                    ..
                }
                | ChatFormatter::Qwen38 {
                    response_template_parser: flag,
                    ..
                }
                | ChatFormatter::Step3p5 {
                    response_template_parser: flag,
                    ..
                }
                | ChatFormatter::MiniMaxM3 {
                    response_template_parser: flag,
                    ..
                } => {
                    *flag = response_template;
                }
                ChatFormatter::Legacy(legacy) => {
                    legacy.model_hooks = super::models::ModelReasoningHooks::from_model_type(
                        model_type_lower.as_deref(),
                    );
                    if let Some(parser) = parser {
                        let parser_lower = parser.to_ascii_lowercase();
                        match legacy_checkpoint_template(config, tokenizer_config_file.as_deref()) {
                            Ok(checkpoint) => {
                                legacy.configure_reasoning(&parser_lower, checkpoint.as_deref());
                            }
                            Err(error) => {
                                tracing::warn!(
                                    error = %error,
                                    "failed to inspect checkpoint template for legacy reasoning prefix; failing closed"
                                );
                                legacy.configure_reasoning_on_checkpoint_error(&parser_lower);
                            }
                        }
                    }
                }
                _ => {}
            }
            if identity.is_kimi_k25()
                && let ChatFormatter::HuggingFace {
                    formatter: inner,
                    thinking,
                    ..
                } = formatter
            {
                formatter = ChatFormatter::KimiK25 {
                    formatter: inner,
                    thinking,
                    response_template_parser: response_template,
                };
            }
            tracing::info!(
                config = ?tokenizer_config_file.as_deref().unwrap_or("<built-in / inferred>"),
                template = ?template_source,
                "loaded OpenAI chat template"
            );
            (Some(formatter), None)
        }
        Err(error) => (
            None,
            Some(format!("this model has no usable chat template: {error}")),
        ),
    }
}

/// Python still detects thinking features on the tokenizer's template when a
/// built-in conversation template is selected for rendering.
fn legacy_checkpoint_template(
    config: &ChatFormatterOptions,
    tokenizer_config: Option<&str>,
) -> Result<Option<String>, TemplateError> {
    let mut parsed = match tokenizer_config {
        Some(path) => {
            let text = std::fs::read_to_string(path).map_err(|source| TemplateError::Read {
                kind: "tokenizer_config.json",
                path: std::path::PathBuf::from(path),
                source,
            })?;
            serde_json::from_str::<serde_json::Value>(&text).map_err(|source| {
                TemplateError::Parse {
                    kind: "tokenizer_config.json",
                    path: std::path::PathBuf::from(path),
                    source,
                }
            })?
        }
        None => serde_json::json!({}),
    };
    let (files, fallback) =
        discover_checkpoint_chat_templates(&config.tokenizer_path, config.revision.as_deref());
    super::loader::resolve_checkpoint_chat_template(
        &mut parsed,
        &files,
        fallback.as_deref(),
        config.hf_chat_template_name.as_deref(),
    )?;
    Ok(parsed["chat_template"].as_str().map(str::to_owned))
}
/// Resolve the checkpoint's fast `tokenizer.json` for DeepSeek-V4 / V4.1.
/// Uses `resolve_model_file(..., "tokenizer.json")` first so directories, HF
/// repo IDs, and checkpoint metadata files (`config.json`,
/// `tokenizer_config.json`, etc.) resolve sibling `tokenizer.json`, falling back
/// to reading `tokenizer_path` directly only for standalone non-metadata `.json`
/// tokenizer files.
fn resolve_deepseek_tokenizer(config: &ChatFormatterOptions) -> Result<Option<String>, String> {
    let Some(path) = resolve_model_file(
        &config.tokenizer_path,
        config.revision.as_deref(),
        "tokenizer.json",
    )
    .or_else(|| {
        let source = std::path::Path::new(&config.tokenizer_path);
        let is_metadata_json = source
            .file_name()
            .and_then(|name| name.to_str())
            .is_some_and(|name| {
                matches!(
                    name,
                    "config.json"
                        | "tokenizer_config.json"
                        | "chat_template.json"
                        | "generation_config.json"
                        | "special_tokens_map.json"
                        | "preprocessor_config.json"
                )
            });
        (source.is_file()
            && source.extension().is_some_and(|ext| ext == "json")
            && !is_metadata_json)
            .then(|| config.tokenizer_path.clone())
    }) else {
        return Ok(None);
    };
    std::fs::read_to_string(&path)
        .map(Some)
        .map_err(|error| format!("failed to read `{path}`: {error}"))
}

fn deepseek_formatter(
    config: &ChatFormatterOptions,
    v41: bool,
    require_recipe_tokens: bool,
) -> (Option<ChatFormatter>, Option<String>) {
    let tokenizer = match resolve_deepseek_tokenizer(config) {
        Ok(tokenizer) => tokenizer,
        Err(error) => return (None, Some(error)),
    };
    if require_recipe_tokens && tokenizer.is_none() {
        return (
            None,
            Some("deepseek-recipe needs the checkpoint's fast tokenizer (tokenizer.json)".into()),
        );
    }
    match ChatFormatter::deepseek_v4(v41, tokenizer.as_deref()) {
        Ok(formatter) => {
            if let ChatFormatter::DeepSeekV4(Some(ref tok))
            | ChatFormatter::DeepSeekV41(Some(ref tok)) = formatter
                && let Err(error) = tok.validate_recipe_tokens()
            {
                return (None, Some(error));
            }
            (Some(formatter), None)
        }
        Err(error) => (None, Some(error)),
    }
}

fn deepseek_v32_compat(response_template: bool) -> ChatFormatter {
    ChatFormatter::HuggingFace {
        formatter: PromptFormatter::OAI(Arc::new(DeepSeekV32Formatter::new_chat())),
        thinking: ThinkingTemplates::native(false, false),
        developer_errors: DeveloperErrors::default(),
        jinja: None,
        compat_flatten_text_parts: false,
        compat_flatten_tool_content: false,
        response_template_parser: response_template,
        model_hooks: super::models::ModelReasoningHooks::default(),
    }
}

fn native_fallback(
    identity: &ModelIdentity,
    model_type_lower: &Option<String>,
    display_name_lower: &str,
    response_template: bool,
) -> Option<ChatFormatter> {
    if identity.is_deepseek_v32() {
        return Some(deepseek_v32_compat(response_template));
    }
    Some(ChatFormatter::HuggingFace {
        formatter: native_formatter_for(model_type_lower, display_name_lower)?,
        // The remaining display-name fallback formatters are constructed with
        // their thinking mode enabled.
        thinking: ThinkingTemplates::native(true, false),
        developer_errors: DeveloperErrors::default(),
        jinja: None,
        compat_flatten_text_parts: false,
        compat_flatten_tool_content: false,
        response_template_parser: response_template,
        model_hooks: super::models::ModelReasoningHooks::from_model_type(
            model_type_lower.as_deref(),
        ),
    })
}

impl ModelIdentity {
    /// `chat_encoding.is_deepseek_v41_arch`; V4.1 may keep the V4 architecture name.
    fn is_deepseek_v41(&self) -> bool {
        self.model_type.as_deref() == Some("deepseek_v41")
            || self
                .architectures
                .first()
                .is_some_and(|architecture| architecture.contains("DeepseekV41"))
    }

    /// `chat_encoding.resolve_chat_encoding_spec`: `"DeepseekV4" in arch`.
    fn is_deepseek_v4(&self) -> bool {
        self.model_type.as_deref() == Some("deepseek_v4")
            || self
                .architectures
                .first()
                .is_some_and(|architecture| architecture.contains("DeepseekV4"))
    }

    /// `chat_encoding.resolve_chat_encoding_spec`: exact `INKLING2_ARCHS`
    /// membership and `"InklingForConditionalGeneration" in arch`.
    fn is_inkling(&self) -> bool {
        self.model_type
            .as_deref()
            .is_some_and(|t| t.eq_ignore_ascii_case("inkling_mm_model"))
            || self.architectures.first().is_some_and(|architecture| {
                matches!(
                    architecture.as_str(),
                    "Inkling2ForConditionalGeneration" | "Inkling2LoopForConditionalGeneration"
                ) || architecture.contains("InklingForConditionalGeneration")
            })
    }

    fn is_kimi_k3(&self) -> bool {
        matches!(self.model_type.as_deref(), Some("kimi_k3" | "kimi_k31"))
            || self
                .architectures
                .first()
                .is_some_and(|architecture| architecture.contains("KimiK3"))
    }

    fn is_deepseek_v32(&self) -> bool {
        matches!(
            self.model_type.as_deref(),
            Some("deepseek_v32" | "deepseek_v3_2")
        ) || self
            .architectures
            .first()
            .is_some_and(|architecture| architecture.contains("DeepseekV3"))
    }

    fn is_kimi_k25(&self) -> bool {
        self.model_type.as_deref() == Some("kimi_k25")
            || self
                .architectures
                .iter()
                .any(|architecture| architecture == "KimiK25ForConditionalGeneration")
    }
}

fn load_model_identity(config_file: &str) -> ModelIdentity {
    let Ok(config) = std::fs::read_to_string(config_file) else {
        return ModelIdentity::default();
    };
    let Ok(config) = serde_json::from_str::<serde_json::Value>(&config) else {
        return ModelIdentity::default();
    };
    let model_type = config
        .get("model_type")
        .and_then(serde_json::Value::as_str)
        .map(str::to_owned);
    let version = config.get("version").and_then(|value| match value {
        serde_json::Value::String(text) => Some(text.clone()),
        serde_json::Value::Number(num) => Some(num.to_string()),
        _ => None,
    });
    let architectures = config
        .get("architectures")
        .and_then(serde_json::Value::as_array)
        .map(|architectures| {
            architectures
                .iter()
                .filter_map(serde_json::Value::as_str)
                .map(str::to_owned)
                .collect()
        })
        .unwrap_or_default();
    ModelIdentity {
        model_type,
        version,
        architectures,
    }
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;
    use std::collections::HashMap;
    use std::path::PathBuf;
    use std::sync::OnceLock;
    use std::sync::atomic::{AtomicU64, Ordering};

    use dynamo_protocols::types::CreateChatCompletionRequest;
    use serde_json::json;
    use tracing::field::{Field, Visit};
    use tracing::span::{Attributes, Id, Record};
    use tracing::{Event, Metadata, Subscriber};

    use super::{ChatFormatterOptions, select_chat_formatter};
    use crate::{ChatFormatter, OneOrMany, TemplateError};

    struct TempDir(PathBuf);

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    static NEXT_TEMP_DIR: AtomicU64 = AtomicU64::new(0);

    fn temp_checkpoint_dir(label: &str) -> PathBuf {
        let sequence = NEXT_TEMP_DIR.fetch_add(1, Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!(
            "sglang-selection-{label}-{}-{sequence}",
            std::process::id()
        ));
        std::fs::create_dir_all(&path).unwrap();
        path
    }

    fn request() -> CreateChatCompletionRequest {
        serde_json::from_value(serde_json::json!({
            "model": "test",
            "messages": [
                {"role": "system", "content": "Be concise."},
                {"role": "user", "content": "Hello"}
            ]
        }))
        .unwrap()
    }

    thread_local! {
        static CAPTURED_TEMPLATES: RefCell<Option<Vec<String>>> = const { RefCell::new(None) };
    }

    struct TemplateLogCapture;

    struct TemplateFieldVisitor {
        message: Option<String>,
        template: Option<String>,
    }

    impl Visit for TemplateFieldVisitor {
        fn record_debug(&mut self, field: &Field, value: &dyn std::fmt::Debug) {
            if field.name() == "message" {
                self.message = Some(format!("{value:?}"));
            } else if field.name() == "template" {
                self.template = Some(format!("{value:?}"));
            }
        }
    }

    impl Subscriber for TemplateLogCapture {
        fn enabled(&self, _metadata: &Metadata<'_>) -> bool {
            true
        }

        fn new_span(&self, _span: &Attributes<'_>) -> Id {
            Id::from_u64(1)
        }

        fn record(&self, _span: &Id, _values: &Record<'_>) {}

        fn record_follows_from(&self, _span: &Id, _follows: &Id) {}

        fn event(&self, event: &Event<'_>) {
            CAPTURED_TEMPLATES.with(|slot| {
                let mut slot = slot.borrow_mut();
                let Some(templates) = slot.as_mut() else {
                    return;
                };
                let mut visitor = TemplateFieldVisitor {
                    message: None,
                    template: None,
                };
                event.record(&mut visitor);
                if visitor.message.as_deref() == Some("loaded OpenAI chat template")
                    && let Some(template) = visitor.template
                {
                    templates.push(template);
                }
            });
        }

        fn enter(&self, _span: &Id) {}

        fn exit(&self, _span: &Id) {}
    }

    fn select_with_logged_template(
        options: &ChatFormatterOptions,
    ) -> (Option<super::ChatFormatter>, Option<String>, Option<String>) {
        // Keep one live dispatcher registered alongside the thread-scoped
        // `with_default` dispatcher so `tracing-core` stays in multi-dispatcher
        // mode and concurrent threads without a subscriber cannot cache
        // `Interest::never()` on newly registered callsites.
        static MULTI_DISPATCH_ANCHOR: OnceLock<tracing::Dispatch> = OnceLock::new();
        let _anchor =
            MULTI_DISPATCH_ANCHOR.get_or_init(|| tracing::Dispatch::new(TemplateLogCapture));
        struct ResetCapture;
        impl Drop for ResetCapture {
            fn drop(&mut self) {
                CAPTURED_TEMPLATES.with(|slot| *slot.borrow_mut() = None);
            }
        }
        CAPTURED_TEMPLATES.with(|slot| *slot.borrow_mut() = Some(Vec::new()));
        let _reset = ResetCapture;
        let (formatter, error) = tracing::subscriber::with_default(TemplateLogCapture, || {
            select_chat_formatter(options)
        });
        let logged = CAPTURED_TEMPLATES.with(|slot| slot.borrow_mut().as_mut()?.pop());
        (formatter, error, logged)
    }

    #[test]
    fn tool_parser_override_and_legacy_precedence() {
        let dir = temp_checkpoint_dir("tiny-chat-override");
        std::fs::write(dir.join("config.json"), r#"{"model_type":"custom"}"#).unwrap();
        std::fs::write(
            dir.join("tokenizer_config.json"),
            r#"{"chat_template":"{% for m in messages %}{{ m.role }}:{{ m.content }}{% endfor %}"}"#,
        )
        .unwrap();
        let mut options = ChatFormatterOptions {
            tokenizer_path: dir.to_string_lossy().into_owned(),
            ..Default::default()
        };
        assert!(matches!(
            select_chat_formatter(&options).0,
            Some(ChatFormatter::HuggingFace { jinja: Some(_), .. })
        ));

        // On a non-Kimi checkpoint with its own HF Jinja template, `kimi_k3`
        // declines strict rendering instead of emitting Kimi wire tags.
        options.tool_call_parser = Some("kimi_k3".into());
        let kimi_on_jinja = select_chat_formatter(&options).0.unwrap();
        assert!(matches!(
            kimi_on_jinja,
            ChatFormatter::HuggingFace { jinja: None, .. }
        ));
        let request = serde_json::json!({"messages": [{"role": "user", "content": "red"}]});
        assert!(matches!(
            kimi_on_jinja.prepare_chat(&request, &Default::default()),
            Err(TemplateError::NeedsRenderFallback { ref message })
                if message.contains("this formatter's requests")
        ));

        // On a template-less checkpoint, `kimi_k3` selects the native Kimi K3 formatter.
        let kimi_dir = temp_checkpoint_dir("kimi");
        std::fs::write(kimi_dir.join("config.json"), r#"{"model_type":"custom"}"#).unwrap();
        std::fs::write(kimi_dir.join("tokenizer_config.json"), "{}").unwrap();
        let kimi_options = ChatFormatterOptions {
            tokenizer_path: kimi_dir.to_string_lossy().into_owned(),
            tool_call_parser: Some("kimi_k3".into()),
            ..Default::default()
        };
        assert!(matches!(
            select_chat_formatter(&kimi_options).0,
            Some(ChatFormatter::KimiK3)
        ));
        std::fs::remove_dir_all(&kimi_dir).unwrap();

        options.tool_call_parser = Some("deepseekv32".into());
        let formatter = select_chat_formatter(&options).0.unwrap();
        assert!(matches!(
            formatter,
            ChatFormatter::HuggingFace { jinja: None, .. }
        ));
        let ds_v32_prompt = formatter.render(&self::request()).unwrap();
        assert_ne!(
            ds_v32_prompt, "system:Be concise.user:Hello",
            "deepseekv32 override must render native V3.2 format instead of checkpoint Jinja"
        );
        assert!(
            ds_v32_prompt.contains("Be concise.") && ds_v32_prompt.contains("Hello"),
            "unexpected deepseekv32 prompt: {ds_v32_prompt:?}"
        );
        assert!(matches!(
            formatter.prepare_chat(&request, &Default::default()),
            Err(TemplateError::NeedsRenderFallback { ref message })
                if message.contains("this formatter's requests")
        ));

        options.chat_template = Some("llama-2".into());
        assert!(matches!(
            select_chat_formatter(&options).0,
            Some(ChatFormatter::Legacy(_))
        ));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn compat_downgrade_preserves_model_tool_flattening_flag() {
        let openai_template = "{% for m in messages %}{% if m.role == 'tool' %}\
            {% if m.content is string %}STR:{{ m.content }}\
            {% else %}PARTS:{% for p in m.content %}[{{ p.text }}]{% endfor %}{% endif %}\
            {% endif %}{% endfor %}";
        let render_tool_turn = |model_type: &str| {
            let dir = temp_checkpoint_dir(&format!("compat-tool-{model_type}"));
            std::fs::write(
                dir.join("config.json"),
                serde_json::json!({"model_type": model_type}).to_string(),
            )
            .unwrap();
            std::fs::write(
                dir.join("tokenizer_config.json"),
                serde_json::json!({"chat_template": openai_template}).to_string(),
            )
            .unwrap();
            let formatter = select_chat_formatter(&ChatFormatterOptions {
                tokenizer_path: dir.to_string_lossy().into_owned(),
                tool_call_parser: Some("kimi_k3".into()),
                ..Default::default()
            })
            .0
            .unwrap();
            std::fs::remove_dir_all(&dir).unwrap();
            assert!(
                matches!(formatter, ChatFormatter::HuggingFace { jinja: None, .. }),
                "expected downgraded HuggingFace compat formatter for {model_type}"
            );
            let body = serde_json::json!({
                "model": "m",
                "messages": [
                    {"role": "user", "content": "hi"},
                    {
                        "role": "tool",
                        "tool_call_id": "call_1",
                        "content": [
                            {"type": "text", "text": "A"},
                            {"type": "text", "text": "B"}
                        ]
                    }
                ]
            });
            let typed: CreateChatCompletionRequest = serde_json::from_value(body.clone()).unwrap();
            let args = crate::TemplateArgs::new(&body, &HashMap::new());
            formatter
                .render_template(&typed, &args)
                .unwrap()
                .0
                .into_text()
        };
        assert_eq!(render_tool_turn("gigachat4"), "PARTS:[A][B]");
        assert_eq!(render_tool_turn("custom"), "STR:A B");
    }

    #[test]
    fn inkling2_loop_selects_native_huggingface() {
        let dir = temp_checkpoint_dir("inkling");
        std::fs::write(
            dir.join("config.json"),
            r#"{"architectures":["Inkling2LoopForConditionalGeneration"]}"#,
        )
        .unwrap();
        std::fs::write(
            dir.join("tokenizer_config.json"),
            r#"{"chat_template":"{% for m in messages %}{{ m.content }}{% endfor %}"}"#,
        )
        .unwrap();
        let inkling = select_chat_formatter(&ChatFormatterOptions {
            tokenizer_path: dir.to_string_lossy().into_owned(),
            ..Default::default()
        })
        .0
        .unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
        assert!(matches!(
            inkling,
            ChatFormatter::HuggingFace { jinja: None, .. }
        ));
        let inkling_prompt = inkling.render(&request()).unwrap();
        assert_ne!(
            inkling_prompt, "Be concise.Hello",
            "Inkling2Loop must render its native formatter instead of checkpoint Jinja"
        );
        assert!(
            inkling_prompt.contains("Be concise.") && inkling_prompt.contains("Hello"),
            "unexpected inkling prompt: {inkling_prompt:?}"
        );
        assert!(matches!(
            inkling.prepare_chat(
                &serde_json::json!({"messages": [{"role": "user", "content": "hi"}]}),
                &Default::default(),
            ),
            Err(TemplateError::NeedsRenderFallback { ref message })
                if message.contains("this formatter's requests")
        ));
    }

    #[test]
    fn response_template_parser_flag_is_case_insensitive() {
        let parser_dir = temp_checkpoint_dir("response-template-parser");
        std::fs::write(parser_dir.join("config.json"), r#"{"model_type":"custom"}"#).unwrap();
        std::fs::write(
            parser_dir.join("tokenizer_config.json"),
            r#"{"chat_template":"{% for m in messages %}{{ m.role }}:{{ m.content }}{% endfor %}"}"#,
        )
        .unwrap();
        let body = serde_json::json!({
            "model": "m",
            "messages": [
                {"role": "user", "content": "Hi"},
                {"role": "assistant", "content": "Hel"},
            ],
            "continue_final_message": true,
        });
        let typed: CreateChatCompletionRequest = serde_json::from_value(body.clone()).unwrap();
        let none = HashMap::new();
        for parser in ["BEAM", "Response_Template"] {
            let formatter = select_chat_formatter(&ChatFormatterOptions {
                tokenizer_path: parser_dir.to_string_lossy().into_owned(),
                reasoning_parser: Some(parser.into()),
                ..Default::default()
            })
            .0
            .unwrap();
            assert!(
                matches!(formatter, ChatFormatter::HuggingFace { jinja: Some(_), .. }),
                "expected Jinja formatter for {parser}"
            );
            let args = crate::TemplateArgs::new(&body, &none);
            match formatter.render_template(&typed, &args) {
                Err(TemplateError::NeedsRenderFallback { ref message })
                    if message.contains("response template's assistant continuation prefix") => {}
                other => panic!("{parser}: expected continuation fallback, got {other:?}"),
            }
        }
        // Without a response-template parser, the same continuation renders cleanly.
        let plain = select_chat_formatter(&ChatFormatterOptions {
            tokenizer_path: parser_dir.to_string_lossy().into_owned(),
            ..Default::default()
        })
        .0
        .unwrap();
        let (prompt, cont) = plain
            .render_template(&typed, &crate::TemplateArgs::new(&body, &none))
            .unwrap();
        assert_eq!((prompt.into_text(), cont), ("user:Hi".into(), "Hel".into()));
        std::fs::remove_dir_all(&parser_dir).unwrap();
    }

    #[test]
    fn kimi_k31_model_type_selects_k31_variant() {
        for (config_json, is_k31) in [
            (serde_json::json!({"model_type": "kimi_k3"}), false),
            (serde_json::json!({"model_type": "kimi_k31"}), true),
            (
                serde_json::json!({
                    "model_type": "kimi_k31",
                    "architectures": ["KimiK3ForConditionalGeneration"]
                }),
                true,
            ),
        ] {
            let dir = temp_checkpoint_dir("kimi-type");
            std::fs::write(dir.join("config.json"), config_json.to_string()).unwrap();
            std::fs::write(dir.join("tokenizer_config.json"), "{}").unwrap();
            let selected = select_chat_formatter(&ChatFormatterOptions {
                tokenizer_path: dir.to_string_lossy().into_owned(),
                ..Default::default()
            })
            .0
            .unwrap();
            assert_eq!(
                matches!(selected, ChatFormatter::KimiK31),
                is_k31,
                "{config_json}"
            );
            let override_selected = select_chat_formatter(&ChatFormatterOptions {
                tokenizer_path: dir.to_string_lossy().into_owned(),
                tool_call_parser: Some("kimi_k3".into()),
                ..Default::default()
            })
            .0
            .unwrap();
            assert_eq!(
                matches!(override_selected, ChatFormatter::KimiK31),
                is_k31,
                "{config_json} override"
            );
            std::fs::remove_dir_all(&dir).unwrap();
        }

        // Without config.json, display name fallback distinguishes K3.1 from K3.
        assert!(matches!(
            ChatFormatter::kimi_k3_for(None, "moonshotai/Kimi-K3.1"),
            ChatFormatter::KimiK31
        ));
        assert!(matches!(
            ChatFormatter::kimi_k3_for(Some("kimi_k3"), "moonshotai/Kimi-K3.1"),
            ChatFormatter::KimiK3
        ));
        let dir = temp_checkpoint_dir("kimi-no-config");
        std::fs::write(dir.join("tokenizer_config.json"), "{}").unwrap();
        let selected = select_chat_formatter(&ChatFormatterOptions {
            tokenizer_path: dir.to_string_lossy().into_owned(),
            model_path: "moonshotai/Kimi-K3.1".into(),
            ..Default::default()
        })
        .0
        .unwrap();
        assert!(matches!(selected, ChatFormatter::KimiK31));
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn built_in_chatml_preserves_stop_strings() {
        let (formatter, error) = select_chat_formatter(&ChatFormatterOptions {
            tokenizer_path: ".".into(),
            chat_template: Some("chatml".into()),
            ..Default::default()
        });
        assert!(error.is_none());
        let Some(OneOrMany::Many(stops)) = formatter.unwrap().stop_strs() else {
            panic!("chatml declares multiple stop strings");
        };
        assert_eq!(stops, ["<|endoftext|>", "<|im_end|>"]);
    }

    /// `select_chat_formatter` reads `config.json["version"]` as either a string
    /// or number to distinguish `minicpmv-4.5` from `minicpmv` when the path itself
    /// carries no model name.
    #[test]
    fn minicpmv_4_5_selected_from_config_json_version() {
        let no_defaults = HashMap::new();
        let plain_body = json!({
            "model": "opaque",
            "messages": [{"role": "user", "content": "hi"}],
        });
        let thinking_body = json!({
            "model": "opaque",
            "messages": [{"role": "user", "content": "hi"}],
            "chat_template_kwargs": {"enable_thinking": true},
        });

        for (label, config_json, is_v45) in [
            (
                "str-45",
                r#"{"model_type":"minicpmv","version":"4.5"}"#,
                true,
            ),
            ("num-45", r#"{"model_type":"minicpmv","version":4.5}"#, true),
            (
                "str-40",
                r#"{"model_type":"minicpmv","version":"4.0"}"#,
                false,
            ),
        ] {
            let dir = TempDir(std::env::temp_dir().join(format!(
                "sglang-config-version-{label}-{}",
                std::process::id()
            )));
            std::fs::create_dir_all(&dir.0).unwrap();
            std::fs::write(dir.0.join("config.json"), config_json).unwrap();
            std::fs::write(dir.0.join("chat_template.jinja"), "HF {{ messages }}").unwrap();
            let path = dir.0.to_str().unwrap().to_owned();

            let (formatter, error) = select_chat_formatter(&ChatFormatterOptions {
                tokenizer_path: path.clone(),
                model_path: path,
                ..Default::default()
            });
            assert!(error.is_none(), "{label}: {error:?}");
            let formatter = formatter.unwrap();
            assert!(formatter.adds_special_tokens_on_encode(), "{label}");

            let (prompt, continuation) = formatter
                .render_request(plain_body.clone(), &no_defaults)
                .unwrap();
            assert_eq!(continuation, "", "{label}");
            if is_v45 {
                assert_eq!(
                    prompt.as_str(),
                    "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n",
                    "{label}"
                );
                match formatter.render_request(thinking_body.clone(), &no_defaults) {
                    Err(TemplateError::NeedsRenderFallback { ref message })
                        if message.contains("legacy reasoning prefix") => {}
                    other => panic!("{label}: expected legacy reasoning fallback, got {other:?}"),
                }
            } else {
                assert_eq!(
                    prompt.as_str(),
                    "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n\
                     <|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n",
                    "{label}"
                );
                assert_eq!(
                    formatter
                        .render_request(thinking_body.clone(), &no_defaults)
                        .unwrap()
                        .0
                        .as_str(),
                    prompt.as_str(),
                    "{label}"
                );
            }
        }
    }

    /// Layout 1: root `chat_template.jinja` alone acts as a single unnamed string
    /// and ignores `hf_chat_template_name`, never falling back to an embedded dict.
    #[test]
    fn layout_1_root_jinja_alone_ignores_template_name_and_logs_path() {
        let dir = temp_checkpoint_dir("layout1");
        let root_jinja = dir.join("chat_template.jinja");
        std::fs::write(&root_jinja, "ROOT {{ messages[0].content }}").unwrap();
        std::fs::write(
            dir.join("tokenizer_config.json"),
            serde_json::json!({
                "chat_template": {
                    "default": "EMBEDDED_DEFAULT {{ messages[0].content }}",
                    "tool_use": "EMBEDDED_TOOL {{ messages[0].content }}"
                }
            })
            .to_string(),
        )
        .unwrap();

        for name in [None, Some(""), Some("tool_use"), Some("missing")] {
            let (formatter, error, logged) = select_with_logged_template(&ChatFormatterOptions {
                tokenizer_path: dir.to_str().unwrap().into(),
                hf_chat_template_name: name.map(str::to_owned),
                ..Default::default()
            });
            assert!(error.is_none(), "{name:?}: {error:?}");
            assert_eq!(
                formatter.unwrap().render(&request()).unwrap(),
                "ROOT Be concise.",
                "{name:?}"
            );
            assert_eq!(
                logged.as_deref(),
                Some(format!("{:?}", Some(root_jinja.to_string_lossy().as_ref())).as_str()),
                "{name:?}"
            );
        }

        std::fs::remove_dir_all(dir).unwrap();
    }

    /// Layout 2: `additional_chat_templates/*.jinja` replaces the embedded dict so
    /// shadowed names are never exposed, and missing-name errors list only file names.
    #[test]
    fn layout_2_additional_templates_replace_embedded_dict_and_log_selected_path() {
        let dir = temp_checkpoint_dir("layout2");
        let additional = dir.join("additional_chat_templates");
        std::fs::create_dir(&additional).unwrap();
        let alpha_path = additional.join("alpha.jinja");
        let tool_path = additional.join("tool_use.jinja");
        std::fs::write(&alpha_path, "ALPHA {{ messages[0].content }}").unwrap();
        std::fs::write(&tool_path, "TOOL {{ messages[0].content }}").unwrap();
        std::fs::write(
            dir.join("tokenizer_config.json"),
            serde_json::json!({
                "chat_template": {
                    "legacy_only": "EMBEDDED {{ messages[0].content }}"
                }
            })
            .to_string(),
        )
        .unwrap();

        for unset in [None, Some("")] {
            let (formatter, error, logged) = select_with_logged_template(&ChatFormatterOptions {
                tokenizer_path: dir.to_str().unwrap().into(),
                hf_chat_template_name: unset.map(str::to_owned),
                ..Default::default()
            });
            assert!(error.is_none(), "{unset:?}: {error:?}");
            assert_eq!(
                formatter.unwrap().render(&request()).unwrap(),
                "ALPHA Be concise."
            );
            assert_eq!(
                logged.as_deref(),
                Some(format!("{:?}", Some(alpha_path.to_string_lossy().as_ref())).as_str())
            );
        }

        let (formatter, error, logged) = select_with_logged_template(&ChatFormatterOptions {
            tokenizer_path: dir.to_str().unwrap().into(),
            hf_chat_template_name: Some("tool_use".into()),
            ..Default::default()
        });
        assert!(error.is_none(), "{error:?}");
        assert_eq!(
            formatter.unwrap().render(&request()).unwrap(),
            "TOOL Be concise."
        );
        assert_eq!(
            logged.as_deref(),
            Some(format!("{:?}", Some(tool_path.to_string_lossy().as_ref())).as_str())
        );

        let (formatter, error) = select_chat_formatter(&ChatFormatterOptions {
            tokenizer_path: dir.to_str().unwrap().into(),
            hf_chat_template_name: Some("legacy_only".into()),
            ..Default::default()
        });
        assert!(formatter.is_none());
        let error = error.expect("shadowed embedded template name must fail loudly");
        assert!(
            error.contains("Specified template 'legacy_only' not found"),
            "{error}"
        );
        assert!(
            error.contains(r#"Available templates: ["alpha", "tool_use"]"#),
            "{error}"
        );

        std::fs::remove_dir_all(dir).unwrap();
    }

    /// Layout 3: `additional_chat_templates/default.jinja` overwrites root
    /// `chat_template.jinja` without creating duplicate `"default"` entries.
    #[test]
    fn layout_3_additional_default_overwrites_root_without_duplicates() {
        let dir = temp_checkpoint_dir("layout3");
        std::fs::write(
            dir.join("chat_template.jinja"),
            "ROOT {{ messages[0].content }}",
        )
        .unwrap();
        let additional = dir.join("additional_chat_templates");
        std::fs::create_dir(&additional).unwrap();
        let override_default = additional.join("default.jinja");
        std::fs::write(&override_default, "OVERRIDE {{ messages[0].content }}").unwrap();
        std::fs::write(dir.join("tokenizer_config.json"), "{}").unwrap();

        // Lone `"default"` entry (even after overriding root) is a single unnamed string.
        let (formatter, error, logged) = select_with_logged_template(&ChatFormatterOptions {
            tokenizer_path: dir.to_str().unwrap().into(),
            hf_chat_template_name: Some("ignored_when_single".into()),
            ..Default::default()
        });
        assert!(error.is_none(), "{error:?}");
        assert_eq!(
            formatter.unwrap().render(&request()).unwrap(),
            "OVERRIDE Be concise."
        );
        assert_eq!(
            logged.as_deref(),
            Some(format!("{:?}", Some(override_default.to_string_lossy().as_ref())).as_str())
        );

        // Adding a non-default template switches to a named map without duplicating `"default"`.
        let tool_path = additional.join("tool_use.jinja");
        std::fs::write(&tool_path, "TOOL {{ messages[0].content }}").unwrap();

        for name in [None, Some(""), Some("default")] {
            let (formatter, error) = select_chat_formatter(&ChatFormatterOptions {
                tokenizer_path: dir.to_str().unwrap().into(),
                hf_chat_template_name: name.map(str::to_owned),
                ..Default::default()
            });
            assert!(error.is_none(), "{name:?}: {error:?}");
            assert_eq!(
                formatter.unwrap().render(&request()).unwrap(),
                "OVERRIDE Be concise.",
                "{name:?}"
            );
        }

        let (formatter, error) = select_chat_formatter(&ChatFormatterOptions {
            tokenizer_path: dir.to_str().unwrap().into(),
            hf_chat_template_name: Some("missing".into()),
            ..Default::default()
        });
        assert!(formatter.is_none());
        let error = error.expect("missing template name must fail loudly");
        assert!(
            error.contains("Specified template 'missing' not found"),
            "{error}"
        );
        assert!(
            error.contains(r#"Available templates: ["default", "tool_use"]"#),
            "{error}"
        );

        std::fs::remove_dir_all(dir).unwrap();
    }

    #[test]
    fn fallback_chat_template_json_and_missing_tokenizer_config_synthesis() {
        // Fallback `chat_template.json` when `tokenizer_config.json` has no `chat_template`.
        let dir = temp_checkpoint_dir("fallback-json");
        let chat_template_json = dir.join("chat_template.json");
        std::fs::write(
            dir.join("tokenizer_config.json"),
            r#"{"chat_template": null}"#,
        )
        .unwrap();
        std::fs::write(
            &chat_template_json,
            serde_json::json!({
                "chat_template": {
                    "default": "JSON_DEFAULT {{ messages[0].content }}",
                    "tool_use": "JSON_TOOL {{ messages[0].content }}"
                }
            })
            .to_string(),
        )
        .unwrap();

        for unset in [None, Some("")] {
            let (formatter, error, logged) = select_with_logged_template(&ChatFormatterOptions {
                tokenizer_path: dir.to_str().unwrap().into(),
                hf_chat_template_name: unset.map(str::to_owned),
                ..Default::default()
            });
            assert!(error.is_none(), "{unset:?}: {error:?}");
            assert_eq!(
                formatter.unwrap().render(&request()).unwrap(),
                "JSON_DEFAULT Be concise."
            );
            assert_eq!(
                logged.as_deref(),
                Some(format!("{:?}", Some(chat_template_json.to_string_lossy().as_ref())).as_str())
            );
        }

        let (formatter, error) = select_chat_formatter(&ChatFormatterOptions {
            tokenizer_path: dir.to_str().unwrap().into(),
            hf_chat_template_name: Some("tool_use".into()),
            ..Default::default()
        });
        assert!(error.is_none(), "{error:?}");
        assert_eq!(
            formatter.unwrap().render(&request()).unwrap(),
            "JSON_TOOL Be concise."
        );

        // When `tokenizer_config.json` defines `chat_template`, `chat_template.json` is skipped.
        std::fs::write(
            dir.join("tokenizer_config.json"),
            r#"{"chat_template": "CONFIG {{ messages[0].content }}"}"#,
        )
        .unwrap();
        let (formatter, error, logged) = select_with_logged_template(&ChatFormatterOptions {
            tokenizer_path: dir.to_str().unwrap().into(),
            ..Default::default()
        });
        assert!(error.is_none(), "{error:?}");
        assert_eq!(
            formatter.unwrap().render(&request()).unwrap(),
            "CONFIG Be concise."
        );
        assert_eq!(logged.as_deref(), Some("None"));
        std::fs::remove_dir_all(dir).unwrap();

        // Missing `tokenizer_config.json` synthesizes `{}` when any template file is present.
        let no_cfg = temp_checkpoint_dir("no-tokenizer-config");
        std::fs::write(
            no_cfg.join("chat_template.json"),
            r#"{"chat_template": "SYNTH_JSON {{ messages[0].content }}"}"#,
        )
        .unwrap();
        let (formatter, error) = select_chat_formatter(&ChatFormatterOptions {
            tokenizer_path: no_cfg.to_str().unwrap().into(),
            ..Default::default()
        });
        assert!(error.is_none(), "{error:?}");
        assert_eq!(
            formatter.unwrap().render(&request()).unwrap(),
            "SYNTH_JSON Be concise."
        );

        std::fs::write(
            no_cfg.join("chat_template.jinja"),
            "SYNTH_JINJA {{ messages[0].content }}",
        )
        .unwrap();
        let (formatter, error) = select_chat_formatter(&ChatFormatterOptions {
            tokenizer_path: no_cfg.to_str().unwrap().into(),
            ..Default::default()
        });
        assert!(error.is_none(), "{error:?}");
        assert_eq!(
            formatter.unwrap().render(&request()).unwrap(),
            "SYNTH_JINJA Be concise."
        );

        let additional = no_cfg.join("additional_chat_templates");
        std::fs::create_dir(&additional).unwrap();
        std::fs::write(
            additional.join("tool_use.jinja"),
            "SYNTH_TOOL {{ messages[0].content }}",
        )
        .unwrap();
        let (formatter, error) = select_chat_formatter(&ChatFormatterOptions {
            tokenizer_path: no_cfg.to_str().unwrap().into(),
            hf_chat_template_name: Some("tool_use".into()),
            ..Default::default()
        });
        assert!(error.is_none(), "{error:?}");
        assert_eq!(
            formatter.unwrap().render(&request()).unwrap(),
            "SYNTH_TOOL Be concise."
        );

        // Explicit `--chat-template` `.jinja` works even when the checkpoint dir is empty.
        let empty_dir = temp_checkpoint_dir("empty-dir");
        let explicit_jinja = empty_dir.join("explicit.jinja");
        std::fs::write(&explicit_jinja, "EXPLICIT {{ messages[0].content }}").unwrap();
        let (formatter, error, logged) = select_with_logged_template(&ChatFormatterOptions {
            tokenizer_path: empty_dir.to_str().unwrap().into(),
            chat_template: Some(explicit_jinja.to_string_lossy().into_owned()),
            ..Default::default()
        });
        assert!(error.is_none(), "{error:?}");
        assert_eq!(
            formatter.unwrap().render(&request()).unwrap(),
            "EXPLICIT Be concise."
        );
        assert_eq!(
            logged.as_deref(),
            Some(format!("{:?}", Some(explicit_jinja.to_string_lossy().as_ref())).as_str())
        );

        // Truly empty directory without `tokenizer_config.json` fails explicitly.
        std::fs::remove_file(&explicit_jinja).unwrap();
        let (formatter, error) = select_chat_formatter(&ChatFormatterOptions {
            tokenizer_path: empty_dir.to_str().unwrap().into(),
            ..Default::default()
        });
        assert!(formatter.is_none());
        let error = error.expect("empty directory without tokenizer_config.json must fail");
        assert!(
            error.contains("tokenizer_config.json is required"),
            "{error}"
        );

        std::fs::remove_dir_all(no_cfg).unwrap();
        std::fs::remove_dir_all(empty_dir).unwrap();
    }

    fn write_wordlevel_tokenizer(path: &std::path::Path, include_deepseek_tokens: bool) {
        let mut vocab = serde_json::Map::new();
        vocab.insert("[UNK]".into(), json!(0));
        vocab.insert("hi".into(), json!(1));
        vocab.insert("Reasoning".into(), json!(2));
        vocab.insert("Effort:".into(), json!(3));
        vocab.insert("50".into(), json!(4));
        vocab.insert("75".into(), json!(5));
        let mut added_tokens = Vec::new();
        if include_deepseek_tokens {
            for (idx, token) in [
                "<｜begin▁of▁sentence｜>",
                "<｜User｜>",
                "<｜Assistant｜>",
                "<think>",
                "</think>",
            ]
            .into_iter()
            .enumerate()
            {
                let id = 10 + idx as u64;
                vocab.insert(token.into(), json!(id));
                added_tokens.push(json!({
                    "id": id,
                    "content": token,
                    "single_word": false,
                    "lstrip": false,
                    "rstrip": false,
                    "normalized": false,
                    "special": true,
                }));
            }
        }
        let tokenizer = json!({
            "added_tokens": added_tokens,
            "pre_tokenizer": {"type": "Whitespace"},
            "model": {"type": "WordLevel", "unk_token": "[UNK]", "vocab": vocab},
        });
        std::fs::write(path, tokenizer.to_string()).unwrap();
    }

    #[test]
    fn deepseek_v41_parser_override_and_sibling_tokenizer_resolution() {
        let dir = TempDir(temp_checkpoint_dir("dsv41-sibling"));
        std::fs::write(dir.0.join("config.json"), r#"{"model_type":"custom"}"#).unwrap();
        std::fs::write(
            dir.0.join("tokenizer_config.json"),
            r#"{"chat_template":"HF {{ messages[0].content }}"}"#,
        )
        .unwrap();
        write_wordlevel_tokenizer(&dir.0.join("tokenizer.json"), true);

        let budget_request = json!({
            "messages": [{"role": "user", "content": "hi"}],
            "reasoning_effort": 0.5,
        });
        let no_defaults = HashMap::new();

        for (label, path) in [
            ("dir", dir.0.clone()),
            ("tokenizer_config.json", dir.0.join("tokenizer_config.json")),
            ("config.json", dir.0.join("config.json")),
        ] {
            let (formatter, error) = select_chat_formatter(&ChatFormatterOptions {
                tokenizer_path: path.to_string_lossy().into_owned(),
                tool_call_parser: Some("deepseekv41".into()),
                ..Default::default()
            });
            assert!(error.is_none(), "{label}: {error:?}");
            let formatter = formatter.expect("deepseekv41 override must select DeepSeekV41");
            assert!(
                matches!(formatter, ChatFormatter::DeepSeekV41(Some(_))),
                "{label}"
            );
            let encoded = formatter
                .encode_request(budget_request.clone(), &no_defaults)
                .expect("DeepSeekV41 with tokenizer must encode requests");
            assert!(
                encoded.is_ok(),
                "{label}: V4.1 must accept float budget: {encoded:?}"
            );
        }

        // Contrast with `deepseekv4`: accepts the same checkpoint, rejects V4.1 float budget.
        let (v4, err) = select_chat_formatter(&ChatFormatterOptions {
            tokenizer_path: dir.0.to_string_lossy().into_owned(),
            tool_call_parser: Some("deepseekv4".into()),
            ..Default::default()
        });
        assert!(err.is_none(), "{err:?}");
        let v4 = v4.expect("deepseekv4 override must select DeepSeekV4");
        assert!(matches!(v4, ChatFormatter::DeepSeekV4(Some(_))));
        match v4.encode_request(budget_request, &no_defaults).unwrap() {
            Err(TemplateError::Renderer { message }) => assert!(
                message.contains("DeepSeek-V4 reasoning_effort must be a named tier"),
                "{message}"
            ),
            other => panic!("expected V4 named-tier error, got {other:?}"),
        }
    }

    #[test]
    fn deepseek_parser_override_rejects_missing_fast_tokenizer() {
        let dir = TempDir(temp_checkpoint_dir("dsv4-no-tok"));
        std::fs::write(dir.0.join("config.json"), r#"{"model_type":"custom"}"#).unwrap();
        std::fs::write(
            dir.0.join("tokenizer_config.json"),
            r#"{"chat_template":"HF {{ messages[0].content }}"}"#,
        )
        .unwrap();

        let tiktoken_dir = TempDir(temp_checkpoint_dir("dsv4-tiktoken-only"));
        std::fs::write(
            tiktoken_dir.0.join("config.json"),
            r#"{"model_type":"custom"}"#,
        )
        .unwrap();
        std::fs::write(
            tiktoken_dir.0.join("tokenizer_config.json"),
            r#"{"tokenizer_class":"KimiTikTokenTokenizer"}"#,
        )
        .unwrap();
        std::fs::write(tiktoken_dir.0.join("tiktoken.model"), "AA== 0\n").unwrap();

        for parser in ["deepseekv4", "deepseekv41"] {
            for (label, path) in [
                ("dir", dir.0.clone()),
                ("config.json", dir.0.join("config.json")),
                ("tokenizer_config.json", dir.0.join("tokenizer_config.json")),
                ("tiktoken_only", tiktoken_dir.0.clone()),
            ] {
                let (formatter, error) = select_chat_formatter(&ChatFormatterOptions {
                    tokenizer_path: path.to_string_lossy().into_owned(),
                    tool_call_parser: Some(parser.into()),
                    ..Default::default()
                });
                assert!(formatter.is_none(), "{parser}/{label}");
                let error = error.expect("missing tokenizer.json must fail loudly");
                assert!(
                    error.contains(
                        "deepseek-recipe needs the checkpoint's fast tokenizer (tokenizer.json)"
                    ),
                    "{parser}/{label}: {error}"
                );
            }
        }
    }

    #[test]
    fn config_selected_deepseek_validates_loaded_tokenizer_tokens() {
        for (label, model_type) in [("v4", "deepseek_v4"), ("v41", "deepseek_v41")] {
            let dir = TempDir(temp_checkpoint_dir(&format!("config-ds-{label}")));
            std::fs::write(
                dir.0.join("config.json"),
                json!({"model_type": model_type}).to_string(),
            )
            .unwrap();

            // Without tokenizer.json, config-selected DeepSeek still builds text-only formatter.
            let (offline, err) = select_chat_formatter(&ChatFormatterOptions {
                tokenizer_path: dir.0.to_string_lossy().into_owned(),
                ..Default::default()
            });
            assert!(err.is_none(), "{label}: {err:?}");
            assert!(
                matches!(
                    offline,
                    Some(ChatFormatter::DeepSeekV4(None) | ChatFormatter::DeepSeekV41(None))
                ),
                "{label}"
            );

            // With a loaded tokenizer.json missing recipe tokens, selection must fail loudly.
            write_wordlevel_tokenizer(&dir.0.join("tokenizer.json"), false);
            let (bad, err) = select_chat_formatter(&ChatFormatterOptions {
                tokenizer_path: dir.0.to_string_lossy().into_owned(),
                ..Default::default()
            });
            assert!(bad.is_none(), "{label}");
            let err = err.expect("incompatible tokenizer must fail validation");
            assert!(
                err.contains("not in the added vocabulary"),
                "{label}: {err}"
            );
        }
    }

    #[test]
    fn inkling2_mtp_does_not_match_inkling_native_formatter() {
        let dir = TempDir(temp_checkpoint_dir("inkling2-mtp"));
        std::fs::write(
            dir.0.join("config.json"),
            r#"{"architectures":["Inkling2ForConditionalGenerationMTP"]}"#,
        )
        .unwrap();
        std::fs::write(
            dir.0.join("tokenizer_config.json"),
            r#"{"chat_template":"CUSTOM {{ messages[0].content }}"}"#,
        )
        .unwrap();

        let (formatter, error) = select_chat_formatter(&ChatFormatterOptions {
            tokenizer_path: dir.0.to_string_lossy().into_owned(),
            ..Default::default()
        });
        assert!(error.is_none(), "{error:?}");
        assert_eq!(
            formatter.unwrap().render(&request()).unwrap(),
            "CUSTOM Be concise."
        );
    }

    #[test]
    fn kimi_k3_and_deepseek_v32_inspect_first_architecture_only() {
        // Kimi-K3 only matches architectures[0] (chat_encoding.py:42-43,49).
        let kimi_dir = TempDir(temp_checkpoint_dir("kimi-second-arch"));
        std::fs::write(
            kimi_dir.0.join("config.json"),
            r#"{"architectures":["LlamaForCausalLM","KimiK3ForConditionalGeneration"]}"#,
        )
        .unwrap();
        std::fs::write(
            kimi_dir.0.join("tokenizer_config.json"),
            r#"{"chat_template":"CUSTOM {{ messages[0].content }}"}"#,
        )
        .unwrap();
        let (formatter, error) = select_chat_formatter(&ChatFormatterOptions {
            tokenizer_path: kimi_dir.0.to_string_lossy().into_owned(),
            ..Default::default()
        });
        assert!(error.is_none(), "{error:?}");
        let formatter = formatter.unwrap();
        assert!(
            !matches!(formatter, ChatFormatter::KimiK3),
            "secondary KimiK3 architecture must not trigger KimiK3 selection"
        );
        assert_eq!(formatter.render(&request()).unwrap(), "CUSTOM Be concise.");

        // DeepSeek-V3.2 fallback only matches architectures[0] (chat_encoding.py:42-43,70).
        let ds_dir = TempDir(temp_checkpoint_dir("dsv32-second-arch"));
        std::fs::write(
            ds_dir.0.join("config.json"),
            r#"{"architectures":["LlamaForCausalLM","DeepseekV3ForCausalLM"]}"#,
        )
        .unwrap();
        std::fs::write(ds_dir.0.join("tokenizer_config.json"), "{}").unwrap();
        let (formatter, error) = select_chat_formatter(&ChatFormatterOptions {
            tokenizer_path: ds_dir.0.to_string_lossy().into_owned(),
            ..Default::default()
        });
        assert!(
            formatter.is_none(),
            "secondary DeepseekV3 architecture must not trigger DeepSeek-V3.2 fallback"
        );
        let error = error.expect("template-less non-DeepSeek checkpoint must fail");
        assert!(
            error.contains("this model has no usable chat template"),
            "{error}"
        );
    }

    #[test]
    fn selection_precedence_guards_hf_name_missing_override_and_jinja_vs_legacy() {
        // Branch 1: an explicit non-empty `hf_chat_template_name` miss fails loudly
        // even when `tool_call_parser` or native `config.json` identity is present.
        let named_dir = TempDir(temp_checkpoint_dir("precedence-hf-name"));
        std::fs::write(
            named_dir.0.join("config.json"),
            r#"{"model_type":"kimi_k3"}"#,
        )
        .unwrap();
        std::fs::write(named_dir.0.join("tokenizer_config.json"), "{}").unwrap();
        let extra = named_dir.0.join("additional_chat_templates");
        std::fs::create_dir(&extra).unwrap();
        std::fs::write(extra.join("tool_use.jinja"), "{{ messages[0].content }}").unwrap();

        for parser in [None, Some("kimi_k3")] {
            let (formatter, error) = select_chat_formatter(&ChatFormatterOptions {
                tokenizer_path: named_dir.0.to_string_lossy().into_owned(),
                tool_call_parser: parser.map(str::to_owned),
                hf_chat_template_name: Some("missing".into()),
                ..Default::default()
            });
            assert!(formatter.is_none(), "{parser:?}");
            let error = error.expect("missing hf_chat_template_name must fail loudly");
            assert!(
                error.contains("Specified template 'missing' not found"),
                "{parser:?}: {error}"
            );
        }

        // Empty `hf_chat_template_name` behaves identically to `None` (does not abort
        // native/parser override when the checkpoint's Jinja template fails to compile).
        let broken_jinja_dir = TempDir(temp_checkpoint_dir("precedence-empty-hf-name"));
        std::fs::write(
            broken_jinja_dir.0.join("config.json"),
            r#"{"model_type":"custom"}"#,
        )
        .unwrap();
        std::fs::write(
            broken_jinja_dir.0.join("tokenizer_config.json"),
            r#"{"chat_template":"{% if unclosed %}"}"#,
        )
        .unwrap();
        for name in [None, Some("")] {
            let (formatter, error) = select_chat_formatter(&ChatFormatterOptions {
                tokenizer_path: broken_jinja_dir.0.to_string_lossy().into_owned(),
                tool_call_parser: Some("kimi_k3".into()),
                hf_chat_template_name: name.map(str::to_owned),
                ..Default::default()
            });
            assert!(error.is_none(), "{name:?}: {error:?}");
            assert!(matches!(formatter, Some(ChatFormatter::KimiK3)), "{name:?}");
        }

        // Branch 2: a broken explicit `--chat-template` path fails loudly instead of
        // falling through to `tool_call_parser` or native `config.json` selection.
        let missing_template = named_dir.0.join("does-not-exist.jinja");
        for parser in [None, Some("kimi_k3"), Some("deepseekv32")] {
            let (formatter, error) = select_chat_formatter(&ChatFormatterOptions {
                tokenizer_path: named_dir.0.to_string_lossy().into_owned(),
                chat_template: Some(missing_template.to_string_lossy().into_owned()),
                tool_call_parser: parser.map(str::to_owned),
                ..Default::default()
            });
            assert!(formatter.is_none(), "{parser:?}");
            let error = error.expect("missing --chat-template must fail loudly");
            assert!(
                error.contains("does-not-exist.jinja")
                    && error.contains("is not a built-in name or a valid file path"),
                "{parser:?}: {error}"
            );
        }

        // Branch 3: a valid `.jinja` `--chat-template` preserves `tool_call_parser`
        // and native selection, whereas a legacy JSON `--chat-template` or inferred
        // legacy model stays `ChatFormatter::Legacy`.
        let valid_dir = TempDir(temp_checkpoint_dir("precedence-jinja-vs-legacy"));
        std::fs::write(
            valid_dir.0.join("config.json"),
            r#"{"model_type":"custom"}"#,
        )
        .unwrap();
        std::fs::write(valid_dir.0.join("tokenizer_config.json"), "{}").unwrap();
        write_wordlevel_tokenizer(&valid_dir.0.join("tokenizer.json"), true);
        let override_jinja = valid_dir.0.join("override.jinja");
        std::fs::write(&override_jinja, "OVERRIDE {{ messages[0].content }}").unwrap();
        let (formatter, error) = select_chat_formatter(&ChatFormatterOptions {
            tokenizer_path: valid_dir.0.to_string_lossy().into_owned(),
            chat_template: Some(override_jinja.to_string_lossy().into_owned()),
            tool_call_parser: Some("deepseekv41".into()),
            ..Default::default()
        });
        assert!(error.is_none(), "{error:?}");
        assert!(matches!(
            formatter,
            Some(ChatFormatter::DeepSeekV41(Some(_)))
        ));

        let legacy_json = valid_dir.0.join("legacy.json");
        std::fs::write(
            &legacy_json,
            json!({
                "name": "custom-legacy",
                "system": "System",
                "user": "User",
                "assistant": "Assistant",
                "sep": "\n",
                "sep_style": "ADD_COLON_SINGLE",
                "stop_str": null,
            })
            .to_string(),
        )
        .unwrap();
        let (formatter, error) = select_chat_formatter(&ChatFormatterOptions {
            tokenizer_path: valid_dir.0.to_string_lossy().into_owned(),
            chat_template: Some(legacy_json.to_string_lossy().into_owned()),
            tool_call_parser: Some("deepseekv41".into()),
            ..Default::default()
        });
        assert!(error.is_none(), "{error:?}");
        assert!(matches!(formatter, Some(ChatFormatter::Legacy(_))));

        let inferred_dir = TempDir(temp_checkpoint_dir("precedence-inferred-legacy"));
        std::fs::write(
            inferred_dir.0.join("config.json"),
            r#"{"model_type":"minicpmv","version":"4.5"}"#,
        )
        .unwrap();
        std::fs::write(inferred_dir.0.join("tokenizer_config.json"), "{}").unwrap();
        let inferred_path = inferred_dir.0.to_string_lossy().into_owned();
        let (formatter, error) = select_chat_formatter(&ChatFormatterOptions {
            tokenizer_path: inferred_path.clone(),
            model_path: inferred_path,
            tool_call_parser: Some("kimi_k3".into()),
            ..Default::default()
        });
        assert!(error.is_none(), "{error:?}");
        assert!(matches!(formatter, Some(ChatFormatter::Legacy(_))));
    }

    #[test]
    fn embedded_named_and_single_tokenizer_config_templates() {
        for (label, chat_template) in [
            (
                "embedded-map",
                json!({
                    "default": "BLUE {{ messages[0].content }}",
                    "tool_use": "RED {{ messages[0].content }}",
                }),
            ),
            (
                "embedded-array",
                json!([
                    {"name": "default", "template": "BLUE {{ messages[0].content }}"},
                    {"name": "tool_use", "template": "RED {{ messages[0].content }}"},
                ]),
            ),
        ] {
            let dir = TempDir(temp_checkpoint_dir(label));
            std::fs::write(
                dir.0.join("tokenizer_config.json"),
                json!({"chat_template": chat_template}).to_string(),
            )
            .unwrap();
            let dir_src = dir.0.to_str().unwrap();

            let (formatter, error) = select_chat_formatter(&ChatFormatterOptions {
                tokenizer_path: dir_src.into(),
                hf_chat_template_name: Some("tool_use".into()),
                ..Default::default()
            });
            assert!(error.is_none(), "{label}: {error:?}");
            assert_eq!(
                formatter.unwrap().render(&request()).unwrap(),
                "RED Be concise.",
                "{label}"
            );

            let (missing, err) = select_chat_formatter(&ChatFormatterOptions {
                tokenizer_path: dir_src.into(),
                hf_chat_template_name: Some("missing".into()),
                ..Default::default()
            });
            assert!(missing.is_none(), "{label}");
            assert!(
                err.as_deref()
                    .is_some_and(|e| e.contains("Specified template 'missing' not found")),
                "{label}: {err:?}"
            );
        }

        // Single unnamed `Value::String` template is preserved even when a name is requested.
        let single_dir = TempDir(temp_checkpoint_dir("single-unnamed"));
        std::fs::write(
            single_dir.0.join("tokenizer_config.json"),
            r#"{"chat_template":"BLUE {{ messages[0].content }}"}"#,
        )
        .unwrap();
        let (formatter, error) = select_chat_formatter(&ChatFormatterOptions {
            tokenizer_path: single_dir.0.to_str().unwrap().into(),
            hf_chat_template_name: Some("tool_use".into()),
            ..Default::default()
        });
        assert!(error.is_none(), "{error:?}");
        assert_eq!(
            formatter.unwrap().render(&request()).unwrap(),
            "BLUE Be concise."
        );
    }

    #[test]
    fn downgraded_glm53_ignores_spoofed_message_context_kwarg() {
        let fixture: serde_json::Value =
            serde_json::from_str(include_str!("../../tests/fixtures/parity/glm-5.3.json")).unwrap();
        let dir = TempDir(temp_checkpoint_dir("downgraded-glm53"));
        std::fs::write(
            dir.0.join("tokenizer_config.json"),
            json!({"chat_template": fixture["chat_template"]}).to_string(),
        )
        .unwrap();
        let (formatter, error) = select_chat_formatter(&ChatFormatterOptions {
            tokenizer_path: dir.0.to_str().unwrap().into(),
            tool_call_parser: Some("kimi_k3".into()),
            ..Default::default()
        });
        assert!(error.is_none(), "{error:?}");
        let formatter = formatter.unwrap();
        assert!(matches!(formatter, ChatFormatter::HuggingFace { .. }));
        let body = json!({
            "model": "m",
            "messages": [{"role": "user", "content": "keep-me"}],
            "chat_template_kwargs": {"__sglang_glm53_messages": []},
        });
        let typed: dynamo_protocols::types::CreateChatCompletionRequest =
            serde_json::from_value(body.clone()).unwrap();
        let args = crate::TemplateArgs::new(&body, &std::collections::HashMap::new());
        let (prompt, _) = formatter.render_template(&typed, &args).unwrap();
        assert!(prompt.as_str().contains("keep-me"), "{}", prompt.as_str());
    }

    #[test]
    fn non_empty_hf_template_name_with_broken_jinja_still_selects_native_override() {
        let dir = TempDir(temp_checkpoint_dir("hf-name-broken-jinja"));
        std::fs::write(dir.0.join("config.json"), r#"{"model_type":"kimi_k3"}"#).unwrap();
        std::fs::write(
            dir.0.join("tokenizer_config.json"),
            r#"{"chat_template":"{% if unclosed"}"#,
        )
        .unwrap();

        let (formatter, error) = select_chat_formatter(&ChatFormatterOptions {
            tokenizer_path: dir.0.to_str().unwrap().into(),
            hf_chat_template_name: Some("tool_use".into()),
            ..Default::default()
        });
        assert!(error.is_none(), "{error:?}");
        assert!(matches!(formatter, Some(ChatFormatter::KimiK3)));
    }

    #[test]
    fn unreadable_deepseek_tokenizer_fails_loudly_instead_of_degrading() {
        let dir = TempDir(temp_checkpoint_dir("dsv4-bad-utf8"));
        std::fs::write(dir.0.join("config.json"), r#"{"model_type":"deepseek_v4"}"#).unwrap();
        // Invalid UTF-8 bytes make `fs::read_to_string` fail deterministically.
        std::fs::write(dir.0.join("tokenizer.json"), [0xff, 0xfe, 0xfd]).unwrap();

        for parser in [None, Some("deepseekv4")] {
            let (formatter, error) = select_chat_formatter(&ChatFormatterOptions {
                tokenizer_path: dir.0.to_str().unwrap().into(),
                tool_call_parser: parser.map(str::to_owned),
                ..Default::default()
            });
            assert!(formatter.is_none(), "parser={parser:?}");
            let error = error.expect("read failure must surface loudly");
            assert!(
                error.contains("failed to read"),
                "parser={parser:?}: {error}"
            );
        }
    }

    #[test]
    fn downgraded_kimi_k3_preserves_developer_errors_and_thinking_policy() {
        let dir = TempDir(temp_checkpoint_dir("downgrade-preserves-probes"));
        std::fs::write(
            dir.0.join("config.json"),
            r#"{"model_type":"minimax_m3_vl"}"#,
        )
        .unwrap();
        std::fs::write(
            dir.0.join("tokenizer_config.json"),
            json!({
                "chat_template": "{% for m in messages %}{% if m.role == 'developer' %}{{ raise_exception('no dev') }}{% endif %}{{ m.content }}{% endfor %}{% if enable_thinking | default(true) %}<think>{% endif %}"
            })
            .to_string(),
        )
        .unwrap();

        let (formatter, error) = select_chat_formatter(&ChatFormatterOptions {
            tokenizer_path: dir.0.to_str().unwrap().into(),
            tool_call_parser: Some("kimi_k3".into()),
            ..Default::default()
        });
        assert!(error.is_none(), "{error:?}");
        let formatter = formatter.unwrap();
        assert!(matches!(formatter, ChatFormatter::HuggingFace { .. }));
        assert_eq!(
            formatter.reasoning_toggle(),
            Some(("enable_thinking", true))
        );
        let body = json!({
            "model": "m",
            "messages": [
                {"role": "developer", "content": "policy"},
                {"role": "user", "content": "hi"}
            ]
        });
        let typed: dynamo_protocols::types::CreateChatCompletionRequest =
            serde_json::from_value(body.clone()).unwrap();
        let args = crate::TemplateArgs::new(&body, &std::collections::HashMap::new());
        let err = formatter
            .render_template(&typed, &args)
            .expect_err("downgraded formatter must preserve DeveloperErrors::probe instead of folding developer into system");
        assert!(err.to_string().contains("no dev"), "{err}");
        // Downgraded `minimax_m3_vl` also preserves `ModelReasoningHooks` validation.
        let bad_thinking = json!({
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
            "thinking": {"type": "bogus"},
        });
        let typed_bad: dynamo_protocols::types::CreateChatCompletionRequest =
            serde_json::from_value(bad_thinking.clone()).unwrap();
        let bad_args = crate::TemplateArgs::new(&bad_thinking, &std::collections::HashMap::new());
        assert!(
            matches!(
                formatter.render_template(&typed_bad, &bad_args),
                Err(TemplateError::Renderer { ref message }) if message.contains("thinking")
            ),
            "downgraded minimax_m3_vl must enforce ModelReasoningHooks"
        );
    }

    #[test]
    fn legacy_checkpoint_template_error_fails_closed_for_default_off_parser() {
        let dir = TempDir(temp_checkpoint_dir("legacy-corrupt-ckpt"));
        // Corrupt tokenizer_config.json triggers a parse failure in `legacy_checkpoint_template`.
        std::fs::write(dir.0.join("tokenizer_config.json"), "{not-valid-json").unwrap();
        let (formatter, error) = select_chat_formatter(&ChatFormatterOptions {
            tokenizer_path: dir.0.to_str().unwrap().into(),
            chat_template: Some("chatml".into()),
            reasoning_parser: Some("gemma4".into()),
            ..Default::default()
        });
        assert!(error.is_none(), "{error:?}");
        let formatter = formatter.unwrap();
        let body = json!({"messages": [{"role": "user", "content": "hi"}]});
        // `gemma4` defaults off when no checkpoint exists, so failing closed must decline instead.
        assert!(matches!(
            formatter.render_request(body, &HashMap::new()),
            Err(TemplateError::NeedsRenderFallback { ref message })
                if message.contains("legacy reasoning prefix")
        ));
    }

    #[test]
    fn legacy_checkpoint_template_error_fails_closed_for_hunyuan_parser() {
        let dir = TempDir(temp_checkpoint_dir("legacy-corrupt-ckpt-hunyuan"));
        std::fs::write(dir.0.join("tokenizer_config.json"), "{not-valid-json").unwrap();
        let (formatter, error) = select_chat_formatter(&ChatFormatterOptions {
            tokenizer_path: dir.0.to_str().unwrap().into(),
            chat_template: Some("llama-2".into()),
            reasoning_parser: Some("HUNYUAN".into()),
            ..Default::default()
        });
        assert!(error.is_none(), "{error:?}");
        let formatter = formatter.unwrap();
        // Corrupt checkpoint must fail closed to `Always`, declining both unset effort
        // and explicit `reasoning_effort: "none"`.
        for body in [
            json!({"messages": [{"role": "user", "content": "hi"}]}),
            json!({
                "messages": [{"role": "user", "content": "hi"}],
                "reasoning_effort": "none",
            }),
        ] {
            assert!(matches!(
                formatter.prepare_chat(&body, &HashMap::new()),
                Err(TemplateError::NeedsRenderFallback { ref message })
                    if message.contains("legacy reasoning prefix")
            ));
        }
    }

    #[test]
    fn downgraded_gpt_oss_preserves_model_reasoning_hooks() {
        let dir = TempDir(temp_checkpoint_dir("downgraded-gpt-oss-hooks"));
        std::fs::write(dir.0.join("config.json"), r#"{"model_type":"gpt_oss"}"#).unwrap();
        std::fs::write(
            dir.0.join("tokenizer_config.json"),
            r#"{"chat_template":"{{ messages[0].content }}"}"#,
        )
        .unwrap();
        let (formatter, error) = select_chat_formatter(&ChatFormatterOptions {
            tokenizer_path: dir.0.to_str().unwrap().into(),
            tool_call_parser: Some("kimi_k3".into()),
            ..Default::default()
        });
        assert!(error.is_none(), "{error:?}");
        let formatter = formatter.unwrap();
        assert!(matches!(formatter, ChatFormatter::HuggingFace { .. }));
        let body = json!({
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
            "chat_template_kwargs": {"reasoning_effort": "none"},
        });
        let typed: CreateChatCompletionRequest = serde_json::from_value(body.clone()).unwrap();
        let args = crate::render::TemplateArgs::new(&body, &HashMap::new());
        assert!(matches!(
            formatter.render_template(&typed, &args),
            Err(TemplateError::Renderer { ref message }) if message.contains("Harmony")
        ));
    }

    #[test]
    fn downgrade_to_huggingface_preserves_response_template_parser() {
        let dir = TempDir(temp_checkpoint_dir("downgrade-rt-parser"));
        std::fs::write(dir.0.join("config.json"), r#"{"model_type":"custom"}"#).unwrap();
        std::fs::write(
            dir.0.join("tokenizer_config.json"),
            r#"{"chat_template":"{% for m in messages %}{{ m.role }}:{{ m.content }}{% endfor %}"}"#,
        )
        .unwrap();
        let body = json!({
            "model": "test",
            "messages": [
                {"role": "user", "content": "Hi"},
                {"role": "assistant", "content": "Partial"},
            ],
            "continue_final_message": true,
        });
        let req: CreateChatCompletionRequest = serde_json::from_value(body.clone()).unwrap();
        let args = crate::render::TemplateArgs::new(&body, &HashMap::new());

        for parser in ["response_template", "BEAM"] {
            let (formatter, error) = select_chat_formatter(&ChatFormatterOptions {
                tokenizer_path: dir.0.to_string_lossy().into_owned(),
                tool_call_parser: Some("kimi_k3".into()),
                reasoning_parser: Some(parser.into()),
                ..Default::default()
            });
            assert!(error.is_none(), "{parser}: {error:?}");
            let formatter = formatter.unwrap();
            assert!(
                matches!(formatter, ChatFormatter::HuggingFace { jinja: None, .. }),
                "{parser}: expected downgraded HuggingFace compat formatter"
            );
            assert!(
                matches!(
                    formatter.render_template(&req, &args),
                    Err(TemplateError::NeedsRenderFallback { ref message })
                        if message.contains("response template's assistant continuation prefix")
                ),
                "{parser}: downgraded compat formatter must preserve response_template_parser"
            );
        }

        let plain_compat = select_chat_formatter(&ChatFormatterOptions {
            tokenizer_path: dir.0.to_string_lossy().into_owned(),
            tool_call_parser: Some("kimi_k3".into()),
            ..Default::default()
        })
        .0
        .unwrap();
        assert_eq!(
            plain_compat.render_template(&req, &args).unwrap().1,
            "Partial"
        );
    }

    #[test]
    fn deepseek_v4_model_name_fallback_without_config_json() {
        let root = TempDir(temp_checkpoint_dir("dsv4-name-fallback"));
        for (model_name, expected_v41) in [
            ("DeepSeek-V4.1-Flash", Some(true)),
            ("DeepSeek_v4.1", Some(true)),
            ("DeepSeek-V4-Flash", Some(false)),
            ("DeepSeek-V40", None),
            ("DeepSeek-V3", None),
        ] {
            let dir = root.0.join(model_name);
            std::fs::create_dir_all(&dir).unwrap();
            let path = dir.to_str().unwrap().to_owned();
            let (formatter, error) = select_chat_formatter(&ChatFormatterOptions {
                tokenizer_path: path.clone(),
                model_path: path,
                ..Default::default()
            });
            match expected_v41 {
                Some(true) => {
                    assert!(error.is_none(), "{model_name}: {error:?}");
                    assert!(
                        matches!(formatter, Some(ChatFormatter::DeepSeekV41(None))),
                        "{model_name}: expected DeepSeekV41(None)"
                    );
                }
                Some(false) => {
                    assert!(error.is_none(), "{model_name}: {error:?}");
                    assert!(
                        matches!(formatter, Some(ChatFormatter::DeepSeekV4(None))),
                        "{model_name}: expected DeepSeekV4(None)"
                    );
                }
                None => {
                    assert!(
                        !matches!(
                            formatter,
                            Some(ChatFormatter::DeepSeekV4(_) | ChatFormatter::DeepSeekV41(_))
                        ),
                        "{model_name}: must not select DeepSeek-V4/V4.1"
                    );
                }
            }
        }
    }

    #[test]
    fn resolve_deepseek_tokenizer_handles_standalone_json_and_metadata_denylist() {
        let dir = TempDir(temp_checkpoint_dir("dsv4-tok-resolve"));
        let custom_path = dir.0.join("custom_tok.json");
        std::fs::write(&custom_path, r#"{"custom":true}"#).unwrap();
        assert_eq!(
            super::resolve_deepseek_tokenizer(&ChatFormatterOptions {
                tokenizer_path: custom_path.to_str().unwrap().into(),
                ..Default::default()
            })
            .unwrap()
            .as_deref(),
            Some(r#"{"custom":true}"#)
        );

        let metadata_files = [
            "config.json",
            "tokenizer_config.json",
            "chat_template.json",
            "generation_config.json",
            "special_tokens_map.json",
            "preprocessor_config.json",
        ];
        for file in metadata_files {
            let path = dir.0.join(file);
            std::fs::write(&path, r#"{"meta":true}"#).unwrap();
            assert_eq!(
                super::resolve_deepseek_tokenizer(&ChatFormatterOptions {
                    tokenizer_path: path.to_str().unwrap().into(),
                    ..Default::default()
                })
                .unwrap(),
                None,
                "{file} must not be treated as a standalone tokenizer.json"
            );
        }

        // Once sibling `tokenizer.json` exists, pointing at `config.json` resolves the sibling.
        std::fs::write(dir.0.join("tokenizer.json"), r#"{"sibling":true}"#).unwrap();
        assert_eq!(
            super::resolve_deepseek_tokenizer(&ChatFormatterOptions {
                tokenizer_path: dir.0.join("config.json").to_str().unwrap().into(),
                ..Default::default()
            })
            .unwrap()
            .as_deref(),
            Some(r#"{"sibling":true}"#)
        );
    }
}
