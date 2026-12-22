use std::collections::HashMap;
use std::fmt;
use std::fs;
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use serde_json::{Map, Value};
use sglang_processor::{
    ChatFormatter, ChatFormatterOptions, DynamoTokenizer, resolve_model_file, select_chat_formatter,
};

/// Mirrors `python/sglang/srt/function_call/parser_names.py::TOOL_CALL_PARSER_NAMES`.
const KNOWN_TOOL_CALL_PARSERS: &[&str] = &[
    "apertus2509",
    "beam",
    "cohere_command4",
    "deepseekv3",
    "deepseekv31",
    "deepseekv32",
    "deepseekv4",
    "deepseekv41",
    "dots",
    "ergo",
    "ernie55",
    "flint",
    "gemma4",
    "gigachat3",
    "gigachat35",
    "gigachat4",
    "glm",
    "glm47",
    "gpt-oss",
    "granite_toolcall_parser",
    "hermes",
    "hunyuan",
    "inkling",
    "inkling2",
    "interns1",
    "iquest_q1",
    "k2_horizon",
    "kimi_k2",
    "kimi_k3",
    "lfm2",
    "ling3",
    "llama3",
    "mimo",
    "minicpm5",
    "minimax-m2",
    "minimax-m3",
    "mistral",
    "muse",
    "nanbeige",
    "poolside_v1",
    "pythonic",
    "qwen",
    "qwen3_coder",
    "qwen4",
    "response_template",
    "spark25",
    "step3",
    "step3p5",
    "step5",
    "trinity",
    "xing4_0",
    "zyphra_xml",
];

/// Mirrors `python/sglang/srt/parser/reasoning_parser_names.py::REASONING_PARSER_NAMES`.
const KNOWN_REASONING_PARSERS: &[&str] = &[
    "apertus2509",
    "beam",
    "cohere_command4",
    "deepseek-r1",
    "deepseek-v3",
    "deepseek-v4",
    "deepseek-v41",
    "dots",
    "ergo",
    "ernie55",
    "flint",
    "gemma4",
    "gigachat35",
    "gigachat4",
    "glm45",
    "gpt-oss",
    "granite_thinking_parser",
    "hunyuan",
    "inkling",
    "interns1",
    "iquest_q1",
    "k2_horizon",
    "kimi",
    "kimi_k2",
    "kimi_k3",
    "ling3",
    "mimo",
    "minimax",
    "minimax-append-think",
    "minimax-m3",
    "mistral",
    "muse",
    "nanbeige",
    "nemotron_3",
    "poolside_v1",
    "qwen3",
    "qwen3-thinking",
    "qwen4",
    "response_template",
    "step3",
    "step3p5",
    "step5",
    "xing4_0",
];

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
    pub(crate) model_name: String,
    pub(crate) max_body_bytes: usize,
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

    pub(crate) fn runtime(&self) -> Result<Arc<RenderRuntime>, String> {
        self.runtime.clone()
    }
}

impl RenderConfig {
    fn checkpoint_file(&self, name: &str) -> Option<String> {
        resolve_model_file(&self.model_dir, self.revision.as_deref(), name)
    }

    fn read_checkpoint_object(
        &self,
        name: &str,
        required: bool,
        checkpoint_dir: Option<&Path>,
    ) -> Result<(Option<PathBuf>, Map<String, Value>), String> {
        let Some(path) = self.checkpoint_file(name) else {
            // The resolver skips non-files, including directories or broken entries.
            let candidate = checkpoint_dir.map(|dir| dir.join(name)).or_else(|| {
                Path::new(&self.model_dir)
                    .is_dir()
                    .then(|| Path::new(&self.model_dir).join(name))
            });
            if let Some(candidate) = candidate {
                match fs::symlink_metadata(&candidate) {
                    Err(e) if e.kind() == ErrorKind::NotFound => {}
                    Err(e) => return Err(format!("cannot inspect {name}: {e}")),
                    Ok(_) => return Err(format!("{name} is not a readable file")),
                }
            }
            if required {
                return Err(format!("missing {name}"));
            }
            return Ok((None, Map::new()));
        };
        let bytes = fs::read(&path).map_err(|e| format!("cannot read {name}: {e}"))?;
        let map = serde_json::from_slice(&bytes).map_err(|e| format!("invalid {name}: {e}"))?;
        Ok((Some(PathBuf::from(path)), map))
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
        for (name, parser, known) in [
            (
                "tool-call-parser",
                tool_call_parser.as_deref(),
                KNOWN_TOOL_CALL_PARSERS,
            ),
            (
                "reasoning-parser",
                reasoning_parser.as_deref(),
                KNOWN_REASONING_PARSERS,
            ),
        ] {
            if let Some(parser) = parser {
                if parser == "auto" {
                    return Err(format!("automatic {name} selection is unsupported"));
                }
                if !known.contains(&parser) {
                    return Err(format!("unsupported {name}: {parser}"));
                }
            }
        }
        // serving_chat.py::uses_qwen4_thinking_kwargs activates Qwen4 request normalization.
        if reasoning_parser.as_deref() == Some("qwen4") {
            return Err("Qwen4 reasoning parser requires worker processing".into());
        }
        // Workers inspect rendered prompt text (not precomputed IDs) to seed initial
        // reasoning state for Gemma 4 and MiniMax-M3.
        if matches!(reasoning_parser.as_deref(), Some("gemma4" | "minimax-m3")) {
            return Err(
                "Gemma4 and MiniMax-M3 reasoning parsers require worker-rendered prompts".into(),
            );
        }
        let (config_path, model) = self.read_checkpoint_object("config.json", true, None)?;
        let checkpoint_dir = config_path.as_deref().and_then(Path::parent);
        check_model_encoding(&model, chat_template.is_some())?;
        let (_, tokenizer_config) =
            self.read_checkpoint_object("tokenizer_config.json", false, checkpoint_dir)?;
        // serving_chat.py::_prompt_text_round_trip_is_lossy declines MistralCommon and Qwen4Tokenizer.
        if self.checkpoint_file("tekken.json").is_some()
            || tokenizer_config
                .get("tokenizer_class")
                .and_then(Value::as_str)
                .is_some_and(|name| {
                    name.to_ascii_lowercase().contains("mistralcommon")
                        || name.starts_with("Qwen4Tokenizer")
                })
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
                self.check_multimodal_template(&tokenizer_config, checkpoint_dir)?;
            }
        }
        let (formatter, error) = select_chat_formatter(&ChatFormatterOptions {
            tokenizer_path: self.model_dir.clone(),
            model_path: self.model_dir.clone(),
            revision: self.revision.clone(),
            chat_template,
            hf_chat_template_name: None,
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
        if !supports_parity_render(&formatter) {
            return Err("the parity renderer declines this formatter's requests".into());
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
        checkpoint_dir: Option<&Path>,
    ) -> Result<(), String> {
        let (_, processor_config) =
            self.read_checkpoint_object("processor_config.json", false, checkpoint_dir)?;
        if processor_config
            .get("chat_template")
            .is_some_and(|v| !v.is_null())
        {
            return Err("multimodal processor supplies a chat template".into());
        }
        if self.checkpoint_file("chat_template.json").is_some()
            && (tokenizer_config
                .get("chat_template")
                .is_some_and(|v| !v.is_null())
                || self.checkpoint_file("chat_template.jinja").is_some())
        {
            return Err("multimodal checkpoint has competing chat templates".into());
        }
        if let Some(checkpoint_dir) = checkpoint_dir {
            let dir = checkpoint_dir.join("additional_chat_templates");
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
            "sound_config",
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

/// Mirrors `template_detection.py::is_qwen4_checkpoint`.
fn is_qwen4_checkpoint(model: &Map<String, Value>) -> bool {
    let text_config = model
        .get("text_config")
        .and_then(Value::as_object)
        .unwrap_or(model);
    [
        model.get("model_type"),
        text_config.get("model_type"),
        text_config.get("source_model_type"),
    ]
    .into_iter()
    .flatten()
    .filter_map(Value::as_str)
    .any(|value| matches!(value, "qwen4" | "qwen4_moe"))
}

fn check_model_encoding(
    model: &Map<String, Value>,
    has_explicit_template: bool,
) -> Result<(), String> {
    let model_type = model
        .get("model_type")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let archs: Vec<&str> = architectures(model).collect();
    // serving_chat.py::_can_reuse_text_only_prompt_ids excludes Moss-VL, and OCR uses ChatDocSplitter.
    if archs.iter().any(|arch| {
        matches!(
            *arch,
            "MossVLForConditionalGeneration"
                | "UnlimitedOCRForCausalLM"
                | "UnlimitedOCRV2ForCausalLM"
        )
    }) {
        return Err("Moss-VL and UnlimitedOCR checkpoints require worker processing".into());
    }
    // chat_encoding.py::resolve_chat_encoding_spec selects Ergo's dedicated encoder.
    if archs.iter().any(|arch| arch.contains("ErgoForCausalLM")) {
        return Err("Ergo chat encoding requires worker processing".into());
    }
    // serving_chat.py::uses_qwen4_thinking_kwargs + control-token encoding require worker processing.
    if is_qwen4_checkpoint(model) {
        return Err("Qwen4 checkpoints require worker processing".into());
    }
    if !has_explicit_template {
        // python_chat_template.py::resolve_python_chat_template replaces Jinja with NEMOTRON_PARSE.
        if archs == ["RadioMBartPrefixForCausalLM"] && model_type == "nemotron_parse" {
            return Err("nemotron_parse uses a worker-only chat template".into());
        }
        // muse_spark_hook.py::muse_spark_chat_template_default promotes chat_template.jinja as --chat-template.
        if archs.first() == Some(&"MuseSparkForConditionalGeneration") {
            return Err("MuseSpark default chat template requires worker processing".into());
        }
    }
    // chat_encoding.py::resolve_chat_encoding_spec selects Ernie's dedicated encoder.
    if model_type.eq_ignore_ascii_case("ernie5_5_moe")
        || archs
            .iter()
            .any(|arch| arch.to_ascii_lowercase().contains("ernie5_5"))
    {
        return Err("Ernie5_5 chat encoding requires worker processing".into());
    }
    // chat_encoding.py::resolve_chat_encoding_spec selects Inkling's dedicated encoder.
    if model_type.to_ascii_lowercase().contains("inkling")
        || archs
            .iter()
            .any(|arch| arch.to_ascii_lowercase().contains("inkling"))
    {
        return Err("Inkling chat encoding requires worker processing".into());
    }
    Ok(())
}

fn supports_parity_render(formatter: &ChatFormatter) -> bool {
    match formatter {
        ChatFormatter::HuggingFace { jinja: Some(_), .. }
        | ChatFormatter::Beam { .. }
        | ChatFormatter::DeepSeekV4(Some(_))
        | ChatFormatter::DeepSeekV41(Some(_))
        | ChatFormatter::Glm53 { .. }
        | ChatFormatter::KimiK3
        | ChatFormatter::KimiK31
        | ChatFormatter::Legacy(_)
        | ChatFormatter::MiniMaxM3 { .. }
        | ChatFormatter::Qwen38 { .. }
        | ChatFormatter::Step3p5 { .. } => true,
        ChatFormatter::HuggingFace { jinja: None, .. }
        | ChatFormatter::KimiK25 { .. }
        | ChatFormatter::DeepSeekV4(None)
        | ChatFormatter::DeepSeekV41(None) => false,
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeSet;
    use std::fs;
    use std::path::Path;

    use super::{KNOWN_REASONING_PARSERS, KNOWN_TOOL_CALL_PARSERS};

    fn parse_python_string_list(path: &Path, var_name: &str) -> BTreeSet<String> {
        let source =
            fs::read_to_string(path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
        let marker = format!("{var_name} = [");
        let after = source
            .split_once(&marker)
            .unwrap_or_else(|| panic!("missing `{marker}` in {}", path.display()))
            .1;
        let body = after
            .split_once(']')
            .unwrap_or_else(|| panic!("unterminated list `{var_name}` in {}", path.display()))
            .0;
        let mut names = BTreeSet::new();
        for raw_line in body.lines() {
            let line = raw_line.split('#').next().unwrap_or("").trim();
            if line.is_empty() {
                continue;
            }
            let item = line.trim_end_matches(',').trim();
            let unquoted = item
                .strip_prefix('"')
                .and_then(|s| s.strip_suffix('"'))
                .or_else(|| item.strip_prefix('\'').and_then(|s| s.strip_suffix('\'')))
                .unwrap_or_else(|| panic!("unexpected list entry `{item}` in {}", path.display()));
            names.insert(unquoted.to_owned());
        }
        names
    }

    #[test]
    fn parser_allowlists_match_python_sources() {
        let repo_root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .canonicalize()
            .expect("resolve repo root");
        let py_tools = parse_python_string_list(
            &repo_root.join("python/sglang/srt/function_call/parser_names.py"),
            "TOOL_CALL_PARSER_NAMES",
        );
        let rs_tools: BTreeSet<String> = KNOWN_TOOL_CALL_PARSERS
            .iter()
            .map(|s| (*s).to_owned())
            .collect();
        assert_eq!(
            rs_tools, py_tools,
            "KNOWN_TOOL_CALL_PARSERS drifted from python/sglang/srt/function_call/parser_names.py"
        );

        let py_reasoning = parse_python_string_list(
            &repo_root.join("python/sglang/srt/parser/reasoning_parser_names.py"),
            "REASONING_PARSER_NAMES",
        );
        let rs_reasoning: BTreeSet<String> = KNOWN_REASONING_PARSERS
            .iter()
            .map(|s| (*s).to_owned())
            .collect();
        assert_eq!(
            rs_reasoning, py_reasoning,
            "KNOWN_REASONING_PARSERS drifted from python/sglang/srt/parser/reasoning_parser_names.py"
        );
    }
}
