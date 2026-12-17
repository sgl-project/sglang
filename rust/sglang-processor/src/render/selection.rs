//! Chat formatter selection from a model's template files and identity.

use std::sync::Arc;

use dynamo_renderer::deepseek::v32::DeepSeekV32Formatter;
use dynamo_renderer::{PromptFormatter, kimi_k3_formatter_for, native_formatter_for};

use super::legacy::infer_legacy_template_from_model_path;
use super::loader::{DeveloperErrors, LoadChatFormatterOptions, load_chat_formatter_with_options};
use super::{ChatFormatter, TemplateError, ThinkingTemplates};
use crate::model_files::{resolve_chat_template_file, resolve_model_file, resolve_tokenizer_file};

/// Model and template sources used to select a chat formatter.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct ChatFormatterOptions {
    pub tokenizer_path: String,
    pub model_path: String,
    pub revision: Option<String>,
    pub chat_template: Option<String>,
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
    if config.chat_template.is_none() {
        if identity.is_deepseek_v41() || identity.is_deepseek_v4() {
            // Prompt ids need the checkpoint tokenizer; without it only text renders.
            let tokenizer =
                resolve_tokenizer_file(&config.tokenizer_path, config.revision.as_deref())
                    .and_then(|file| std::fs::read_to_string(file).ok());
            return match ChatFormatter::deepseek_v4(
                identity.is_deepseek_v41(),
                tokenizer.as_deref(),
            ) {
                Ok(formatter) => (Some(formatter), None),
                Err(error) => (None, Some(error)),
            };
        }
        if kimi_k3_formatter_for(&model_type_lower, &display_name_lower, true).is_some() {
            return (Some(ChatFormatter::KimiK3), None);
        }
        if model_type_lower.as_deref() == Some("inkling_mm_model")
            && let Some(formatter) = native_formatter_for(&model_type_lower, &display_name_lower)
        {
            return (
                Some(ChatFormatter::HuggingFace {
                    formatter,
                    thinking: ThinkingTemplates::always(),
                    developer_errors: DeveloperErrors::default(),
                }),
                None,
            );
        }
    }
    // Python's `load_chat_template` guesses a legacy template from the model
    // path before it reads the checkpoint's own template.
    let legacy_model = || {
        !config.model_path.is_empty()
            && infer_legacy_template_from_model_path(
                &config.model_path,
                identity.model_type.as_deref(),
                identity.version.as_deref(),
            )
            .is_some()
    };
    let discovered_template = (config.chat_template.is_none() && !legacy_model())
        .then(|| resolve_chat_template_file(&config.tokenizer_path, config.revision.as_deref()))
        .flatten();
    let template_source = config
        .chat_template
        .as_deref()
        .or(discovered_template.as_deref());
    let loaded = load_chat_formatter_with_options(&LoadChatFormatterOptions {
        config_file: tokenizer_config_file.as_deref(),
        model_path: (!config.model_path.is_empty()).then_some(config.model_path.as_str()),
        model_type: identity.model_type.as_deref(),
        model_version: identity.version.as_deref(),
        chat_template_arg: template_source,
    });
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

fn native_fallback(
    identity: &ModelIdentity,
    model_type_lower: &Option<String>,
    display_name_lower: &str,
) -> Option<ChatFormatter> {
    if identity.is_deepseek_v32() {
        return Some(ChatFormatter::HuggingFace {
            formatter: PromptFormatter::OAI(Arc::new(DeepSeekV32Formatter::new_chat())),
            thinking: ThinkingTemplates::native(false, false),
            developer_errors: DeveloperErrors::default(),
        });
    }
    Some(ChatFormatter::HuggingFace {
        formatter: native_formatter_for(model_type_lower, display_name_lower)?,
        // The remaining display-name fallback formatters are constructed with
        // their thinking mode enabled.
        thinking: ThinkingTemplates::native(true, false),
        developer_errors: DeveloperErrors::default(),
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

    fn is_deepseek_v4(&self) -> bool {
        self.model_type.as_deref() == Some("deepseek_v4")
            || self
                .architectures
                .iter()
                .any(|architecture| architecture.starts_with("DeepseekV4"))
    }

    fn is_deepseek_v32(&self) -> bool {
        matches!(
            self.model_type.as_deref(),
            Some("deepseek_v32" | "deepseek_v3_2")
        ) || self
            .architectures
            .iter()
            .any(|architecture| architecture == "DeepseekV32ForCausalLM")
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
        serde_json::Value::Number(number) => Some(number.to_string()),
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
    use std::collections::HashMap;
    use std::path::PathBuf;

    use serde_json::json;

    use super::{ChatFormatterOptions, select_chat_formatter};
    use crate::{OneOrMany, TemplateError};

    struct TempDir(PathBuf);

    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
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
}
