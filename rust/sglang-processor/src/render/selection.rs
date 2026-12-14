//! Chat formatter selection from a model's template files and identity.

use std::sync::Arc;

use dynamo_renderer::deepseek::v32::DeepSeekV32Formatter;
use dynamo_renderer::{PromptFormatter, kimi_k3_formatter_for, native_formatter_for};

use super::legacy::infer_legacy_template_from_model_path;
use super::loader::{DeveloperErrors, load_chat_formatter_with_files};
use super::{ChatFormatter, TemplateError, ThinkingTemplates};
use crate::model_files::{
    checkpoint_chat_templates, resolve_chat_template_file, resolve_model_file,
    resolve_tokenizer_file,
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
}

#[derive(Debug, Default)]
struct ModelIdentity {
    model_type: Option<String>,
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
    let legacy_model = {
        !config.model_path.is_empty()
            && infer_legacy_template_from_model_path(
                &config.model_path,
                identity.model_type.as_deref(),
            )
            .is_some()
    };
    let files = if config.chat_template.is_none() && !legacy_model {
        checkpoint_chat_templates(&config.tokenizer_path, config.revision.as_deref())
    } else {
        Vec::new()
    };
    let fallback_file = if files.is_empty() && config.chat_template.is_none() && !legacy_model {
        resolve_chat_template_file(&config.tokenizer_path, config.revision.as_deref())
            .map(std::path::PathBuf::from)
    } else {
        None
    };
    let loaded = load_chat_formatter_with_files(
        tokenizer_config_file.as_deref(),
        (!config.model_path.is_empty()).then_some(config.model_path.as_str()),
        identity.model_type.as_deref(),
        config.chat_template.as_deref(),
        &files,
        fallback_file.as_deref(),
    );
    if !matches!(loaded, Ok(ChatFormatter::Legacy(_)))
        && (config.chat_template.is_none() || loaded.is_ok())
    {
        // resolve_chat_encoding_spec gives the configured parser precedence.
        let parser = config.tool_call_parser.as_deref();
        match parser {
            Some("deepseekv41") => return deepseek_formatter(config, true, true),
            Some("deepseekv4") => return deepseek_formatter(config, false, true),
            Some("deepseekv32") => return (Some(deepseek_v32_compat()), None),
            Some("kimi_k3") => {
                // Python's `KimiK3ChatEncodingAdapter` calls `tokenizer.apply_chat_template`.
                // On a non-Kimi checkpoint that ships its own HF Jinja template, Dynamo's
                // hardcoded Kimi K3 formatter would emit Kimi wire tags instead of that
                // checkpoint's template; decline strict rendering while preserving the
                // checkpoint's compatibility formatter for direct Rust server fallback.
                if !identity.is_kimi_k3()
                    && let Ok(loaded) = loaded
                {
                    let compat = match loaded {
                        ChatFormatter::HuggingFace {
                            formatter,
                            thinking,
                            developer_errors,
                            jinja,
                            compat_content_parts,
                            compat_flatten_tool_content,
                        } => Some((
                            formatter,
                            thinking,
                            developer_errors,
                            jinja
                                .as_ref()
                                .and_then(|j| j.content_parts_for(false))
                                .or(compat_content_parts),
                            jinja.as_ref().map_or(compat_flatten_tool_content, |j| {
                                j.effective_hooks().flattens_tool_content()
                            }),
                        )),
                        ChatFormatter::Beam { formatter, .. } => Some((
                            formatter,
                            ThinkingTemplates::always(),
                            DeveloperErrors::default(),
                            None,
                            true,
                        )),
                        ChatFormatter::Glm53(formatter, _, content_parts) => Some((
                            formatter,
                            ThinkingTemplates::always(),
                            DeveloperErrors::default(),
                            content_parts,
                            true,
                        )),
                        ChatFormatter::Qwen38 {
                            formatter,
                            thinking,
                            content_parts,
                            ..
                        } => Some((
                            formatter,
                            thinking,
                            DeveloperErrors::default(),
                            Some(content_parts),
                            true,
                        )),
                        ChatFormatter::Step3p5 {
                            formatter,
                            thinking,
                            content_parts,
                            ..
                        } => Some((
                            formatter,
                            thinking,
                            DeveloperErrors::default(),
                            content_parts,
                            true,
                        )),
                        ChatFormatter::KimiK25 {
                            formatter,
                            thinking,
                            ..
                        } => Some((formatter, thinking, DeveloperErrors::default(), None, true)),
                        ChatFormatter::MiniMaxM3 {
                            formatter,
                            content_parts,
                            ..
                        } => Some((
                            formatter,
                            ThinkingTemplates::default(),
                            DeveloperErrors::default(),
                            content_parts,
                            true,
                        )),
                        _ => None,
                    };
                    if let Some((
                        formatter,
                        thinking,
                        developer_errors,
                        compat_content_parts,
                        compat_flatten_tool_content,
                    )) = compat
                    {
                        return (
                            Some(ChatFormatter::HuggingFace {
                                formatter,
                                thinking,
                                developer_errors,
                                jinja: None,
                                compat_content_parts,
                                compat_flatten_tool_content,
                            }),
                            None,
                        );
                    }
                }
                let formatter = if model_type_lower.as_deref() == Some("kimi_k31") {
                    ChatFormatter::KimiK31
                } else {
                    ChatFormatter::KimiK3
                };
                return (Some(formatter), None);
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
            let formatter = if model_type_lower.as_deref() == Some("kimi_k31") {
                ChatFormatter::KimiK31
            } else {
                ChatFormatter::KimiK3
            };
            return (Some(formatter), None);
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
                    compat_content_parts: None,
                    compat_flatten_tool_content: false,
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
        && let Some(formatter) = native_fallback(&identity, &model_type_lower, &display_name_lower)
    {
        return (Some(formatter), None);
    }
    match loaded {
        Ok(mut formatter) => {
            let parser = config.reasoning_parser.as_deref();
            let response_template = parser.is_some_and(|p| {
                p.eq_ignore_ascii_case("beam") || p.eq_ignore_ascii_case("response_template")
            });
            match &mut formatter {
                ChatFormatter::HuggingFace {
                    jinja: Some(jinja), ..
                } => {
                    jinja.configure_reasoning_parser(parser);
                    jinja.response_template_parser = response_template;
                }
                ChatFormatter::Beam {
                    response_template_parser: flag,
                    ..
                }
                | ChatFormatter::Glm53(_, flag, _)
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
                        let checkpoint =
                            legacy_checkpoint_template(config, tokenizer_config_file.as_deref());
                        legacy.configure_reasoning(
                            &parser.to_ascii_lowercase(),
                            checkpoint.as_deref(),
                        );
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
                template = ?config.chat_template.as_deref(),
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
) -> Option<String> {
    let files = checkpoint_chat_templates(&config.tokenizer_path, config.revision.as_deref());
    if let Some((_, path)) = files.first() {
        return std::fs::read_to_string(path).ok();
    }
    if let Some(path) = tokenizer_config
        && let Ok(text) = std::fs::read_to_string(path)
        && let Ok(mut parsed) = serde_json::from_str::<serde_json::Value>(&text)
    {
        ChatFormatter::select_checkpoint_chat_template(&mut parsed);
        if let Some(template) = parsed["chat_template"].as_str() {
            return Some(template.to_owned());
        }
    }
    let fallback = resolve_chat_template_file(&config.tokenizer_path, config.revision.as_deref())?;
    let text = std::fs::read_to_string(&fallback).ok()?;
    if fallback.ends_with(".json") {
        let mut parsed = serde_json::from_str::<serde_json::Value>(&text).ok()?;
        if let Some(template) = parsed.as_str() {
            return Some(template.to_owned());
        }
        ChatFormatter::select_checkpoint_chat_template(&mut parsed);
        parsed["chat_template"].as_str().map(str::to_owned)
    } else {
        Some(text)
    }
}

fn deepseek_formatter(
    config: &ChatFormatterOptions,
    v41: bool,
    require_recipe_tokens: bool,
) -> (Option<ChatFormatter>, Option<String>) {
    // Standalone router tokenizer files need not be named tokenizer.json.
    let source = std::path::Path::new(&config.tokenizer_path);
    let tokenizer = if source.is_file() && source.extension().is_some_and(|ext| ext == "json") {
        std::fs::read_to_string(source).ok()
    } else {
        resolve_tokenizer_file(&config.tokenizer_path, config.revision.as_deref())
            .and_then(|file| std::fs::read_to_string(file).ok())
    };
    match ChatFormatter::deepseek_v4(v41, tokenizer.as_deref()) {
        Ok(formatter) => {
            if require_recipe_tokens
                && let ChatFormatter::DeepSeekV4(Some(ref tok))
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

fn deepseek_v32_compat() -> ChatFormatter {
    ChatFormatter::HuggingFace {
        formatter: PromptFormatter::OAI(Arc::new(DeepSeekV32Formatter::new_chat())),
        thinking: ThinkingTemplates::native(false, false),
        developer_errors: DeveloperErrors::default(),
        jinja: None,
        compat_content_parts: None,
        compat_flatten_tool_content: false,
    }
}

fn native_fallback(
    identity: &ModelIdentity,
    model_type_lower: &Option<String>,
    display_name_lower: &str,
) -> Option<ChatFormatter> {
    if identity.is_deepseek_v32() {
        return Some(deepseek_v32_compat());
    }
    Some(ChatFormatter::HuggingFace {
        formatter: native_formatter_for(model_type_lower, display_name_lower)?,
        // The remaining display-name fallback formatters are constructed with
        // their thinking mode enabled.
        thinking: ThinkingTemplates::native(true, false),
        developer_errors: DeveloperErrors::default(),
        jinja: None,
        compat_content_parts: None,
        compat_flatten_tool_content: false,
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

    /// `chat_encoding.resolve_chat_encoding_spec`: Inkling / Inkling2.
    fn is_inkling(&self) -> bool {
        self.model_type
            .as_deref()
            .is_some_and(|t| t.eq_ignore_ascii_case("inkling_mm_model"))
            || self.architectures.first().is_some_and(|architecture| {
                architecture.contains("InklingForConditionalGeneration")
                    || architecture.contains("Inkling2ForConditionalGeneration")
                    || architecture.contains("Inkling2LoopForConditionalGeneration")
            })
    }

    fn is_kimi_k3(&self) -> bool {
        matches!(self.model_type.as_deref(), Some("kimi_k3" | "kimi_k31"))
            || self
                .architectures
                .iter()
                .any(|architecture| architecture.contains("KimiK3"))
    }

    fn is_deepseek_v32(&self) -> bool {
        matches!(
            self.model_type.as_deref(),
            Some("deepseek_v32" | "deepseek_v3_2")
        ) || self
            .architectures
            .iter()
            .any(|architecture| architecture.contains("DeepseekV3"))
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
        architectures,
    }
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use super::{ChatFormatterOptions, select_chat_formatter};
    use crate::{ChatFormatter, OneOrMany, TemplateError};

    fn temp_checkpoint_dir(tag: &str) -> PathBuf {
        static NEXT: AtomicUsize = AtomicUsize::new(0);
        let seq = NEXT.fetch_add(1, Ordering::Relaxed);
        let dir = std::env::temp_dir().join(format!(
            "sglang-processor-selection-{tag}-{}-{seq}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).unwrap();
        dir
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
            Err(TemplateError::NeedsRenderFallback { .. })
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
        assert!(matches!(
            formatter.prepare_chat(&request, &Default::default()),
            Err(TemplateError::NeedsRenderFallback { .. })
        ));

        options.chat_template = Some("llama-2".into());
        assert!(matches!(
            select_chat_formatter(&options).0,
            Some(ChatFormatter::Legacy(_))
        ));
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

    #[test]
    fn compat_downgrade_preserves_model_tool_flattening_flag() {
        let openai_template =
            "{% for m in messages %}{% for p in m.content %}{{ p.text }}{% endfor %}{% endfor %}";
        let flag_for = |model_type: &str| {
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
            let ChatFormatter::HuggingFace {
                jinja: None,
                compat_flatten_tool_content,
                ..
            } = formatter
            else {
                panic!("expected downgraded HuggingFace compat formatter for {model_type}");
            };
            compat_flatten_tool_content
        };
        assert!(!flag_for("gigachat4"));
        assert!(flag_for("custom"));
    }

    #[test]
    fn inkling2_loop_and_case_insensitive_response_template_parser() {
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
        assert!(matches!(
            inkling.prepare_chat(
                &serde_json::json!({"messages": [{"role": "user", "content": "hi"}]}),
                &Default::default(),
            ),
            Err(TemplateError::NeedsRenderFallback { .. })
        ));

        let parser_dir = temp_checkpoint_dir("response-template-parser");
        std::fs::write(parser_dir.join("config.json"), r#"{"model_type":"custom"}"#).unwrap();
        std::fs::write(
            parser_dir.join("tokenizer_config.json"),
            r#"{"chat_template":"{% for m in messages %}{{ m.role }}:{{ m.content }}{% endfor %}"}"#,
        )
        .unwrap();
        for parser in ["BEAM", "Response_Template"] {
            let formatter = select_chat_formatter(&ChatFormatterOptions {
                tokenizer_path: parser_dir.to_string_lossy().into_owned(),
                reasoning_parser: Some(parser.into()),
                ..Default::default()
            })
            .0
            .unwrap();
            let ChatFormatter::HuggingFace {
                jinja: Some(jinja), ..
            } = formatter
            else {
                panic!("expected Jinja formatter for {parser}");
            };
            assert!(jinja.response_template_parser, "{parser}");
        }
        std::fs::remove_dir_all(&parser_dir).unwrap();
    }
}
