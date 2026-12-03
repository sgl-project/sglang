use std::collections::HashMap;
use std::fmt;
use std::fs;
use std::io::ErrorKind;
use std::path::Path;
use std::sync::Arc;

use serde_json::{Map, Value};
use sglang_processor::{
    ChatFormatter, ChatFormatterOptions, DynamoTokenizer, resolve_model_file, select_chat_formatter,
};

/// Deployment settings shared with the worker, plus the HTTP request size limit.
pub struct RenderConfig {
    pub model_dir: String,
    pub model_name: String,
    pub revision: Option<String>,
    pub chat_template: Option<String>,
    pub tool_call_parser: Option<String>,
    pub reasoning_parser: Option<String>,
    pub hf_chat_template_name: Option<String>,
    pub multimodal: bool,
    pub default_chat_template_kwargs: HashMap<String, Value>,
    pub max_body_bytes: usize,
}

#[derive(Debug)]
pub struct StartupError(&'static str);

impl fmt::Display for StartupError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.0)
    }
}

impl std::error::Error for StartupError {}

pub struct RenderService {
    model_name: String,
    max_body_bytes: usize,
    runtime: Result<Arc<RenderRuntime>, String>,
}

pub(crate) struct RenderRuntime {
    pub(crate) formatter: ChatFormatter,
    pub(crate) tokenizer: DynamoTokenizer,
    pub(crate) defaults: HashMap<String, Value>,
}

impl RenderService {
    /// Invalid settings prevent startup. Unsupported deployments keep serving health checks.
    pub fn new(config: RenderConfig) -> Result<Self, StartupError> {
        if config.model_name.trim().is_empty() {
            return Err(StartupError(
                "model-name must contain a non-whitespace character",
            ));
        }
        if config.max_body_bytes == 0 {
            return Err(StartupError("max-body-bytes must be positive"));
        }
        if config
            .default_chat_template_kwargs
            .contains_key("chat_template")
        {
            return Err(StartupError(
                "default-chat-template-kwargs cannot set chat_template",
            ));
        }
        let model_name = config.model_name.clone();
        let max_body_bytes = config.max_body_bytes;
        let runtime = config.load().map(Arc::new);
        if let Err(reason) = &runtime {
            tracing::warn!(%model_name, %reason, "declining all render requests for this deployment");
        }
        Ok(Self {
            model_name,
            max_body_bytes,
            runtime,
        })
    }

    pub(crate) fn model_name(&self) -> &str {
        &self.model_name
    }

    pub(crate) fn max_body_bytes(&self) -> usize {
        self.max_body_bytes
    }

    pub(crate) fn runtime(&self) -> Result<Arc<RenderRuntime>, &str> {
        self.runtime.as_ref().cloned().map_err(String::as_str)
    }
}

impl RenderConfig {
    fn checkpoint_file(&self, name: &str) -> Option<String> {
        resolve_model_file(&self.model_dir, self.revision.as_deref(), name)
    }

    fn read_model_config(&self) -> Result<Map<String, Value>, String> {
        self.checkpoint_file("config.json")
            .and_then(|path| fs::read(path).ok())
            .and_then(|bytes| serde_json::from_slice(&bytes).ok())
            .ok_or_else(|| "missing config.json".into())
    }

    fn read_optional_checkpoint_object(&self, name: &str) -> Result<Map<String, Value>, String> {
        let Some(path) = self.checkpoint_file(name) else {
            // The resolver skips non-files, including broken entries in cached snapshots.
            if let Some(config) = self.checkpoint_file("config.json") {
                match fs::symlink_metadata(Path::new(&config).with_file_name(name)) {
                    Err(e) if e.kind() == ErrorKind::NotFound => {}
                    Err(e) => return Err(format!("cannot inspect {name}: {e}")),
                    Ok(_) => return Err(format!("{name} is not a readable file")),
                }
            }
            return Ok(Map::new());
        };
        let bytes = fs::read(path).map_err(|e| format!("cannot read {name}: {e}"))?;
        serde_json::from_slice(&bytes).map_err(|e| format!("invalid {name}: {e}"))
    }

    fn load(self) -> Result<RenderRuntime, String> {
        let chat_template = trimmed(self.chat_template.as_deref()).map(str::to_owned);
        let tool_call_parser =
            trimmed(self.tool_call_parser.as_deref()).map(str::to_ascii_lowercase);
        let reasoning_parser =
            trimmed(self.reasoning_parser.as_deref()).map(str::to_ascii_lowercase);
        if trimmed(self.hf_chat_template_name.as_deref()).is_some() {
            return Err("named HF chat templates are unsupported".into());
        }
        for (name, parser) in [
            ("tool-call-parser", tool_call_parser.as_deref()),
            ("reasoning-parser", reasoning_parser.as_deref()),
        ] {
            if parser == Some("auto") {
                return Err(format!("automatic {name} selection is unsupported"));
            }
        }
        let model = self.read_model_config()?;
        check_model_encoding(&model)?;
        let tokenizer_config = self.read_optional_checkpoint_object("tokenizer_config.json")?;
        // serving_chat.py::_probe_prompt_text_round_trip declines lossy tokenizers.
        if self.checkpoint_file("tekken.json").is_some()
            || tokenizer_config
                .get("tokenizer_class")
                .and_then(Value::as_str)
                .is_some_and(|name| name.to_ascii_lowercase().contains("mistralcommon"))
        {
            return Err("checkpoint uses a lossy prompt text round trip".into());
        }
        let is_multimodal =
            self.multimodal || self.detect_multimodal_checkpoint(&model, &tokenizer_config);
        if is_multimodal {
            // Transformers fast tokenizers rebuild post_processor from these flags at load time.
            if ["add_bos_token", "add_eos_token"]
                .iter()
                .any(|key| tokenizer_config.get(*key).and_then(Value::as_bool) == Some(true))
            {
                return Err("multimodal worker adds special tokens".into());
            }
            // template_manager.py::_resolve_hf_chat_template prefers the multimodal processor's template.
            if chat_template.is_none() {
                self.check_multimodal_template(&tokenizer_config)?;
            }
        }
        let (formatter, error) = select_chat_formatter(&ChatFormatterOptions {
            tokenizer_path: self.model_dir.clone(),
            model_path: self.model_dir.clone(),
            revision: self.revision.clone(),
            chat_template,
            tool_call_parser,
            reasoning_parser,
        });
        if let Some(error) = error {
            return Err(error);
        }
        let formatter = formatter.ok_or("no chat formatter available")?;
        let tokenizer = DynamoTokenizer::load(&self.model_dir, self.revision.as_deref())?;
        // serving_chat.py::_can_reuse_text_only_prompt_ids also gates text-only chats on MM workers.
        if is_multimodal && !formatter.can_reuse_multimodal_text_ids(&tokenizer) {
            return Err("multimodal worker cannot reuse text-only prompt IDs".into());
        }
        Ok(RenderRuntime {
            formatter,
            tokenizer,
            defaults: self.default_chat_template_kwargs,
        })
    }

    fn check_multimodal_template(
        &self,
        tokenizer_config: &Map<String, Value>,
    ) -> Result<(), String> {
        let processor_config = self.read_optional_checkpoint_object("processor_config.json")?;
        if processor_config
            .get("chat_template")
            .is_some_and(|v| !v.is_null())
        {
            return Err("multimodal processor supplies a chat template".into());
        }
        if self.checkpoint_file("chat_template.json").is_some()
            && tokenizer_config
                .get("chat_template")
                .is_some_and(|v| !v.is_null())
        {
            return Err("multimodal checkpoint has competing chat templates".into());
        }
        if let Some(template) = self.checkpoint_file("chat_template.jinja") {
            let dir = Path::new(&template).with_file_name("additional_chat_templates");
            let inspect_error = |e| format!("cannot inspect additional_chat_templates: {e}");
            match fs::symlink_metadata(&dir) {
                Err(e) if e.kind() == ErrorKind::NotFound => return Ok(()),
                Err(e) => return Err(inspect_error(e)),
                Ok(_) => {}
            }
            for entry in fs::read_dir(dir).map_err(inspect_error)? {
                let path = entry.map_err(inspect_error)?.path();
                if path.extension().is_some_and(|ext| ext == "jinja")
                    && fs::metadata(path).map_err(inspect_error)?.is_file()
                {
                    return Err("multimodal checkpoint has additional chat templates".into());
                }
            }
        }
        Ok(())
    }

    fn detect_multimodal_checkpoint(
        &self,
        model: &Map<String, Value>,
        tokenizer_config: &Map<String, Value>,
    ) -> bool {
        [
            "vision_config",
            "audio_config",
            "image_token_id",
            "video_token_id",
            "audio_token_id",
            "vision_tower",
            "mm_vision_tower",
            "text_config",
            "llm_config",
            "language_config",
            "thinker_config",
        ]
        .iter()
        .any(|key| model.get(*key).is_some_and(|v| !v.is_null()))
            || model
                .get("vision_n_layers")
                .and_then(Value::as_u64)
                .is_some_and(|n| n > 0)
            || architectures(model).any(|arch| arch.ends_with("ForConditionalGeneration"))
            || tokenizer_config
                .get("processor_class")
                .and_then(Value::as_str)
                .is_some_and(|class| !class.is_empty())
            || [model, tokenizer_config].iter().any(|config| {
                config
                    .get("auto_map")
                    .and_then(Value::as_object)
                    .is_some_and(|map| map.contains_key("AutoProcessor"))
            })
            || self.checkpoint_file("processor_config.json").is_some()
            || self.checkpoint_file("preprocessor_config.json").is_some()
    }
}

fn trimmed(value: Option<&str>) -> Option<&str> {
    value.map(str::trim).filter(|s| !s.is_empty())
}

fn architectures(model: &Map<String, Value>) -> impl Iterator<Item = &str> {
    model
        .get("architectures")
        .and_then(Value::as_array)
        .into_iter()
        .flatten()
        .filter_map(Value::as_str)
}

fn check_model_encoding(model: &Map<String, Value>) -> Result<(), String> {
    let model_type = model
        .get("model_type")
        .and_then(Value::as_str)
        .unwrap_or_default();
    // serving_chat.py::_can_reuse_text_only_prompt_ids excludes Moss-VL, and OCR uses ChatDocSplitter.
    if architectures(model).any(|arch| {
        matches!(
            arch,
            "MossVLForConditionalGeneration"
                | "UnlimitedOCRForCausalLM"
                | "UnlimitedOCRV2ForCausalLM"
        )
    }) {
        return Err("Moss-VL and UnlimitedOCR checkpoints require worker processing".into());
    }
    // chat_encoding.py::resolve_chat_encoding_spec selects Ernie's dedicated encoder.
    if model_type.eq_ignore_ascii_case("ernie5_5_moe")
        || architectures(model).any(|arch| arch.to_ascii_lowercase().contains("ernie5_5"))
    {
        return Err("Ernie5_5 chat encoding requires worker processing".into());
    }
    // chat_encoding.py::resolve_chat_encoding_spec selects Inkling's dedicated encoder.
    if model_type.to_ascii_lowercase().contains("inkling")
        || architectures(model).any(|arch| arch.to_ascii_lowercase().contains("inkling"))
    {
        return Err("Inkling chat encoding requires worker processing".into());
    }
    Ok(())
}
