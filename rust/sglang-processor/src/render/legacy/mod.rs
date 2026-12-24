//! Native port of Python's `conversation.py` legacy chat templates.

use std::borrow::Cow;
use std::collections::HashMap;
use std::path::Path;

use dynamo_protocols::types::{
    ChatCompletionRequestAssistantMessageContent, ChatCompletionRequestAssistantMessageContentPart,
    ChatCompletionRequestMessage, ChatCompletionRequestSystemMessageContent,
    ChatCompletionRequestSystemMessageContentPart, ChatCompletionRequestUserMessageContent,
    ChatCompletionRequestUserMessageContentPart,
};
use dynamo_renderer::OAIChatLikeRequest;
use serde_json::Value;

use super::models::ModelEffort;
use super::thinking::{DetectedReasoningMode, ThinkingPolicy, detect_legacy_reasoning_mode};
use super::{OneOrMany, TemplateError, requested_thinking};

mod builtins;

pub(super) use self::builtins::builtin_template;

const SUPPORTED_STYLES: &[&str] = &[
    "ADD_COLON_SINGLE",
    "ADD_COLON_TWO",
    "ADD_COLON_SPACE_SINGLE",
    "NO_COLON_SINGLE",
    "NO_COLON_TWO",
    "ADD_NEW_LINE_SINGLE",
    "LLAMA2",
    "LLAMA3",
    "LLAMA4",
    "CHATGLM",
    "CHATML",
    "CHATINTERN",
    "DOLLY",
    "RWKV",
    "PHOENIX",
    "ROBIN",
    "FALCON_CHAT",
    "CHATGLM3",
    "DEEPSEEK_CHAT",
    "METAMATH",
    "DeepSeekVL2",
    "QWEN2_VL_EMBED",
    "QWEN2_AUDIO",
    "GEMMA3",
    "MPT",
    "PADDLE_OCR",
    "UNLIMITED_OCR",
];

/// A legacy conversation template, mirroring Python's `Conversation` fields.
#[derive(Debug, Clone)]
pub(super) struct LegacySpec {
    /// Python `Conversation.name` — drives the CHATGLM round-offset quirk.
    pub(super) name: String,
    pub(super) system_template: String,
    pub(super) system_message: String,
    /// `(user_role, assistant_role)` — Python `Conversation.roles`.
    pub(super) roles: (String, String),
    pub(super) style: String,
    pub(super) sep: String,
    /// `None` = Python's `Conversation.sep2` default. Styles that alternate
    /// seps (`seps[i % 2]`) need it set; Python crashes on `None` there and we
    /// error deliberately.
    pub(super) sep2: Option<String>,
    /// Python `Conversation.stop_str` (`str | list[str] | None`).
    pub(super) stop_str: Option<OneOrMany<String>>,
    pub(super) image_token: String,
    pub(super) audio_token: String,
    /// Whether `Conversation.enable_thinking_suffix` appends a thinking suffix
    /// after the assistant opening when `enable_thinking` or reasoning is active.
    pub(super) has_enable_thinking_suffix: bool,
}

impl Default for LegacySpec {
    fn default() -> Self {
        Self {
            name: String::new(),
            system_template: String::new(),
            system_message: String::new(),
            roles: (String::new(), String::new()),
            style: String::new(),
            sep: String::new(),
            sep2: None,
            stop_str: None,
            image_token: "<image>".into(),
            audio_token: "<audio>".into(),
            has_enable_thinking_suffix: false,
        }
    }
}

/// Native port of Python `generate_chat_conv` + `Conversation.get_prompt()`:
/// fold system messages into the system prompt, keep user/assistant messages in
/// order, optionally append the assistant opening, then render per `sep_style`.
#[derive(Clone)]
pub struct LegacyFormatter {
    pub(super) spec: LegacySpec,
    reasoning: PrefixPolicy,
    has_reasoning_parser: bool,
    pub(super) model_hooks: super::models::ModelReasoningHooks,
}

/// The serving layer can append a reasoning opener after the conversation is
/// rendered. Checkpoint detection overrides detector defaults in Python.
#[derive(Clone, Copy, Default)]
enum PrefixPolicy {
    #[default]
    Never,
    Always,
    Toggle {
        key: &'static str,
        default_enabled: bool,
    },
    Effort,
    Hunyuan {
        default_enabled: bool,
    },
    MiniMax,
}

impl PrefixPolicy {
    fn for_parser(parser: &str, detected: Option<DetectedReasoningMode>) -> Self {
        Self::for_parser_result(parser, Ok(detected))
    }

    fn for_parser_result(
        parser: &str,
        detected: Result<Option<DetectedReasoningMode>, ()>,
    ) -> Self {
        // `reasoning_parser.py`: these detectors think internally and never
        // require the opener from `_apply_conversation_template`.
        match parser {
            "deepseek-v3" | "deepseek-v4" | "deepseek-v41" | "dots" | "ergo" | "ernie55"
            | "flint" | "gigachat4" | "glm45" | "interns1" | "iquest_q1" | "ling3" | "mimo"
            | "minimax" | "nanbeige" | "poolside_v1" | "qwen3" | "qwen3-thinking" | "qwen4"
            | "xing4_0" => {
                return Self::Never;
            }
            "minimax-m3" => return Self::MiniMax,
            _ if super::models::hunyuan::is_parser(parser) => {
                let Ok(detected) = detected else {
                    return Self::Always;
                };
                return Self::Hunyuan {
                    default_enabled: detected
                        .is_some_and(|mode| mode.effort == ModelEffort::Hunyuan),
                };
            }
            _ => {}
        }
        let Ok(detected) = detected else {
            return Self::Always;
        };
        if let Some(mode) = detected {
            match mode.policy {
                ThinkingPolicy::Always => return Self::Always,
                ThinkingPolicy::ReasoningEffort => return Self::Effort,
                ThinkingPolicy::TemplateToggle {
                    key,
                    default_enabled,
                } => {
                    return Self::Toggle {
                        key,
                        default_enabled,
                    };
                }
                ThinkingPolicy::Unknown if mode.effort == ModelEffort::Hunyuan => {
                    return Self::Never;
                }
                _ => {}
            }
        }
        // `_get_reasoning_from_request` falls back to the detector's own
        // reasoning_default.
        match parser {
            "kimi_k2" | "kimi_k3" => Self::Toggle {
                key: "thinking",
                default_enabled: true,
            },
            "nemotron_3" | "granite_thinking_parser" => Self::Toggle {
                key: "enable_thinking",
                default_enabled: true,
            },
            "gemma4" | "response_template" => Self::Toggle {
                key: "enable_thinking",
                default_enabled: false,
            },
            "mistral" => Self::Effort,
            _ => Self::Always,
        }
    }
}

impl LegacyFormatter {
    pub(super) fn with_model_type(spec: LegacySpec, model_type: Option<&str>) -> Self {
        Self {
            spec,
            reasoning: PrefixPolicy::Never,
            has_reasoning_parser: false,
            model_hooks: super::models::ModelReasoningHooks::from_model_type(model_type),
        }
    }

    #[cfg(test)]
    pub(super) fn new(spec: LegacySpec) -> Self {
        Self::with_model_type(spec, None)
    }

    pub(super) fn configure_reasoning(&mut self, parser: &str, checkpoint: Option<&str>) {
        let detected = checkpoint.map(detect_legacy_reasoning_mode);
        self.reasoning = PrefixPolicy::for_parser(parser, detected);
        self.has_reasoning_parser = true;
        self.model_hooks.configure_template_parser(
            Some(parser),
            detected.map_or(ModelEffort::Default, |mode| mode.effort),
        );
    }

    pub(super) fn configure_reasoning_on_checkpoint_error(&mut self, parser: &str) {
        self.reasoning = PrefixPolicy::for_parser_result(parser, Err(()));
        self.has_reasoning_parser = true;
    }

    pub(super) fn may_append_reasoning_prefix(
        &self,
        kwargs: &HashMap<String, Value>,
        effort: Option<&Value>,
    ) -> bool {
        if self.spec.has_enable_thinking_suffix
            && (self.has_reasoning_parser
                || kwargs
                    .get("enable_thinking")
                    .is_some_and(|value| !value.is_null()))
        {
            return true;
        }
        match self.reasoning {
            PrefixPolicy::Never => false,
            PrefixPolicy::Always => true,
            PrefixPolicy::Toggle {
                key,
                default_enabled: true,
            } => kwargs.get(key) != Some(&Value::Bool(false)),
            PrefixPolicy::Toggle {
                key,
                default_enabled: false,
            } => kwargs.get(key) == Some(&Value::Bool(true)),
            PrefixPolicy::Effort => effort.is_some_and(|value| value != "none"),
            PrefixPolicy::Hunyuan { default_enabled } => effort.map_or(default_enabled, |value| {
                !matches!(value.as_str(), Some("none" | "no_think"))
            }),
            PrefixPolicy::MiniMax => kwargs
                .get("thinking_mode")
                .is_some_and(|value| value == "enabled"),
        }
    }

    pub(super) fn render(&self, request: &dyn OAIChatLikeRequest) -> Result<String, TemplateError> {
        let enable_thinking = request
            .chat_template_args()
            .and_then(|args| args.get("enable_thinking"));
        self.render_with_continuation(request, false, enable_thinking)
    }

    pub(super) fn render_raw_with_continuation(
        &self,
        body: &Value,
        default_kwargs: &std::collections::HashMap<String, Value>,
        continuing: bool,
        add_generation_prompt: bool,
    ) -> Result<String, TemplateError> {
        let mut system_message = self.spec.system_message.clone();
        let mut messages: Vec<(String, String)> = Vec::new();
        let raw_messages = body["messages"]
            .as_array()
            .ok_or_else(|| TemplateError::Renderer {
                message: "messages must be an array".into(),
            })?;
        let mut last_is_assistant = false;
        for message in raw_messages {
            let role = message["role"]
                .as_str()
                .unwrap_or_default()
                .to_ascii_lowercase();
            last_is_assistant = role == "assistant";
            match role.as_str() {
                "system" => {
                    // `conversation.py::generate_chat_conv`: `content: None` leaves
                    // `conv.system_message` unchanged rather than raising.
                    if !message["content"].is_null() {
                        system_message = extract_raw_single_text(&message["content"], "system")?;
                    }
                }
                "user" => {
                    let content = match &message["content"] {
                        Value::String(text) => text.clone(),
                        Value::Array(parts) => {
                            let mut text = String::new();
                            for part in parts {
                                match part["type"].as_str() {
                                    Some("text") => {
                                        let chunk = part["text"].as_str().ok_or(
                                            TemplateError::NonTextContent { role: "user" },
                                        )?;
                                        text.push_str(chunk);
                                    }
                                    _ => {
                                        return Err(TemplateError::MediaContent { role: "user" });
                                    }
                                }
                            }
                            text
                        }
                        _ => return Err(TemplateError::NonTextContent { role: "user" }),
                    };
                    messages.push((self.spec.roles.0.clone(), content));
                }
                "assistant" => {
                    let content = if message.get("content").is_none_or(Value::is_null) {
                        String::new()
                    } else {
                        extract_raw_single_text(&message["content"], "assistant")?
                    };
                    messages.push((self.spec.roles.1.clone(), content));
                }
                "developer" => return Err(TemplateError::UnsupportedRole { role: "developer" }),
                "tool" => return Err(TemplateError::UnsupportedRole { role: "tool" }),
                "function" => return Err(TemplateError::UnsupportedRole { role: "function" }),
                _ => {
                    return Err(TemplateError::Renderer {
                        message: format!("unsupported legacy role: {role}"),
                    });
                }
            }
        }
        let continuing = continuing && last_is_assistant;
        // Python precedence (`protocol.py::normalize_reasoning_inputs` +
        // `serving_chat.py::_apply_request_defaults`): explicit kwargs (including
        // null), then request-derived thinking, then server defaults.
        let enable_thinking = body["chat_template_kwargs"]
            .get("enable_thinking")
            .map(Cow::Borrowed)
            .or_else(|| requested_thinking(body).map(|value| Cow::Owned(Value::Bool(value))))
            .or_else(|| default_kwargs.get("enable_thinking").map(Cow::Borrowed));
        self.finalize_prompt(
            &system_message,
            &mut messages,
            continuing,
            add_generation_prompt,
            enable_thinking.as_deref(),
        )
    }

    fn finalize_prompt(
        &self,
        system_message: &str,
        messages: &mut Vec<(String, String)>,
        continuing: bool,
        add_generation_prompt: bool,
        enable_thinking: Option<&Value>,
    ) -> Result<String, TemplateError> {
        self.check_enable_thinking_suffix(continuing, enable_thinking)?;
        if !continuing && add_generation_prompt {
            messages.push((self.spec.roles.1.clone(), String::new()));
        }
        let mut prompt = self.render_prompt(system_message, messages)?;
        if continuing {
            self.strip_continuation_suffix(&mut prompt);
        }
        Ok(prompt)
    }

    fn check_enable_thinking_suffix(
        &self,
        continuing: bool,
        enable_thinking: Option<&Value>,
    ) -> Result<(), TemplateError> {
        if !continuing
            && self.spec.has_enable_thinking_suffix
            && enable_thinking.is_some_and(|value| !value.is_null())
        {
            return Err(TemplateError::NeedsRenderFallback {
                message: "the Python legacy reasoning prefix".into(),
            });
        }
        Ok(())
    }

    fn strip_continuation_suffix(&self, prompt: &mut String) {
        // `_apply_conversation_template` strips stops, then separators.
        let stops = match &self.spec.stop_str {
            Some(OneOrMany::One(stop)) => std::slice::from_ref(stop),
            Some(OneOrMany::Many(stops)) => stops.as_slice(),
            None => &[],
        };
        for suffix in stops.iter().map(String::as_str).chain(
            [Some(self.spec.sep.as_str()), self.spec.sep2.as_deref()]
                .into_iter()
                .flatten(),
        ) {
            if let Some(rest) = prompt.strip_suffix(suffix) {
                prompt.truncate(rest.len());
            }
        }
    }

    pub(super) fn render_with_continuation(
        &self,
        request: &dyn OAIChatLikeRequest,
        continuing: bool,
        enable_thinking: Option<&Value>,
    ) -> Result<String, TemplateError> {
        let mut system_message = self.spec.system_message.clone();
        let mut messages: Vec<(String, String)> = Vec::new();
        let typed_messages = request
            .typed_messages()
            .ok_or_else(|| TemplateError::Renderer {
                message: "legacy chat templates require typed messages".into(),
            })?;
        for message in typed_messages {
            match message {
                ChatCompletionRequestMessage::System(message) => {
                    system_message = extract_system_text(&message.content)?;
                }
                ChatCompletionRequestMessage::User(message) => {
                    let content = match &message.content {
                        ChatCompletionRequestUserMessageContent::Text(text) => text.clone(),
                        ChatCompletionRequestUserMessageContent::Array(parts) => {
                            let mut text = String::new();
                            for part in parts {
                                match part {
                                    ChatCompletionRequestUserMessageContentPart::Text(part) => {
                                        text.push_str(&part.text);
                                    }
                                    // Python would splice media tokens in here;
                                    // the OpenAI adapter rejects media content
                                    // upstream, so this is unreachable — error
                                    // rather than silently drop.
                                    _ => {
                                        return Err(TemplateError::MediaContent { role: "user" });
                                    }
                                }
                            }
                            text
                        }
                    };
                    messages.push((self.spec.roles.0.clone(), content));
                }
                ChatCompletionRequestMessage::Assistant(message) => {
                    let content = message
                        .content
                        .as_ref()
                        .map(extract_assistant_text)
                        .transpose()?
                        .unwrap_or_default();
                    messages.push((self.spec.roles.1.clone(), content));
                }
                other => {
                    return Err(TemplateError::UnsupportedRole {
                        role: match other {
                            ChatCompletionRequestMessage::Developer(_) => "developer",
                            ChatCompletionRequestMessage::Tool(_) => "tool",
                            ChatCompletionRequestMessage::Function(_) => "function",
                            _ => unreachable!(),
                        },
                    });
                }
            }
        }
        let continuing = continuing
            && matches!(
                typed_messages.last(),
                Some(ChatCompletionRequestMessage::Assistant(_))
            );
        self.finalize_prompt(
            &system_message,
            &mut messages,
            continuing,
            request.should_add_generation_prompt(),
            enable_thinking,
        )
    }

    fn render_prompt(
        &self,
        system_message: &str,
        messages: &[(String, String)],
    ) -> Result<String, TemplateError> {
        let spec = &self.spec;
        // Python: `self.system_template.format(system_message=self.system_message)`.
        let system_prompt = spec
            .system_template
            .replace("{system_message}", system_message);
        let user_role = &spec.roles.0;
        let assistant_role = &spec.roles.1;
        let mut ret = String::new();

        match spec.style.as_str() {
            "ADD_COLON_SINGLE" => {
                ret.push_str(&system_prompt);
                ret.push_str(&spec.sep);
                for (role, content) in messages {
                    if content.is_empty() {
                        ret.push_str(&format!("{role}:"));
                    } else {
                        ret.push_str(&format!("{role}: {content}{}", spec.sep));
                    }
                }
            }
            "ADD_COLON_TWO" => {
                let sep2 = sep2(spec, "ADD_COLON_TWO")?;
                ret.push_str(&system_prompt);
                ret.push_str(&spec.sep);
                for (i, (role, content)) in messages.iter().enumerate() {
                    if content.is_empty() {
                        ret.push_str(&format!("{role}:"));
                    } else {
                        ret.push_str(&format!("{role}: {content}{}", sep_even_odd(spec, sep2, i)));
                    }
                }
            }
            "ADD_COLON_SPACE_SINGLE" => {
                ret.push_str(&system_prompt);
                ret.push_str(&spec.sep);
                for (role, content) in messages {
                    if content.is_empty() {
                        ret.push_str(&format!("{role}: "));
                    } else {
                        ret.push_str(&format!("{role}: {content}{}", spec.sep));
                    }
                }
            }
            "ADD_NEW_LINE_SINGLE" => {
                if !system_message.is_empty() && !system_prompt.is_empty() {
                    ret.push_str(&system_prompt);
                    ret.push_str(&spec.sep);
                }
                for (role, content) in messages {
                    if content.is_empty() {
                        ret.push_str(&format!("{role}\n"));
                    } else {
                        ret.push_str(&format!("{role}\n{content}{}", spec.sep));
                    }
                }
            }
            "QWEN2_VL_EMBED" => {
                if !system_prompt.is_empty() {
                    ret.push_str(&system_prompt);
                    ret.push_str(&spec.sep);
                }
                for (role, content) in messages {
                    if content.is_empty() {
                        ret.push_str(&format!("{role}\n"));
                    } else {
                        ret.push_str(&format!("{role}\n{content}{}", spec.sep));
                    }
                }
                match &spec.stop_str {
                    Some(OneOrMany::One(stop)) => ret.push_str(stop),
                    // Python `ret += self.stop_str` raises TypeError for
                    // `None` / list; error deliberately instead.
                    _ => {
                        return Err(TemplateError::InvalidStopString {
                            style: "QWEN2_VL_EMBED".into(),
                        });
                    }
                }
            }
            "NO_COLON_SINGLE" => {
                ret.push_str(&system_prompt);
                for (role, content) in messages {
                    if content.is_empty() {
                        ret.push_str(role);
                    } else {
                        ret.push_str(&format!("{role}{content}{}", spec.sep));
                    }
                }
            }
            "NO_COLON_TWO" => {
                let sep2 = sep2(spec, "NO_COLON_TWO")?;
                ret.push_str(&system_prompt);
                for (i, (role, content)) in messages.iter().enumerate() {
                    if content.is_empty() {
                        ret.push_str(role);
                    } else {
                        ret.push_str(&format!("{role}{content}{}", sep_even_odd(spec, sep2, i)));
                    }
                }
            }
            "RWKV" => {
                ret.push_str(&system_prompt);
                for (role, content) in messages {
                    if content.is_empty() {
                        ret.push_str(&format!("{role}:"));
                    } else {
                        ret.push_str(&format!(
                            "{role}: {}",
                            content.replace("\r\n", "\n").replace("\n\n", "\n")
                        ));
                        ret.push_str("\n\n");
                    }
                }
            }
            "LLAMA4" => {
                if !system_message.is_empty() {
                    ret.push_str(&system_prompt);
                }
                for (role, content) in messages {
                    if content.is_empty() {
                        ret.push_str(&format!("<|header_start|>{role}<|header_end|>\n\n"));
                    } else {
                        ret.push_str(&format!(
                            "<|header_start|>{role}<|header_end|>\n\n{}<|eot|>",
                            content.trim()
                        ));
                    }
                }
            }
            "LLAMA3" => {
                if !system_message.is_empty() {
                    ret.push_str(&system_prompt);
                }
                for (role, content) in messages {
                    if content.is_empty() {
                        ret.push_str(&format!("<|start_header_id|>{role}<|end_header_id|>\n\n"));
                    } else {
                        ret.push_str(&format!(
                            "<|start_header_id|>{role}<|end_header_id|>\n\n{}<|eot_id|>",
                            content.trim()
                        ));
                    }
                }
            }
            "LLAMA2" => {
                let sep2 = sep2(spec, "LLAMA2")?;
                if system_message.is_empty() {
                    ret.push_str("[INST] ");
                } else {
                    ret.push_str(&system_prompt);
                }
                for (i, (_, content)) in messages.iter().enumerate() {
                    // Python: `tag = self.roles[i % 2]` — parity, not the
                    // stored role, and the first message has no tag.
                    let tag = if i % 2 == 0 {
                        user_role
                    } else {
                        assistant_role
                    };
                    if content.is_empty() {
                        ret.push_str(tag);
                    } else if i == 0 {
                        ret.push_str(&format!("{content} "));
                    } else {
                        ret.push_str(&format!("{tag} {content}{}", sep_even_odd(spec, sep2, i)));
                    }
                }
            }
            "CHATGLM" => {
                // Python: `round_add_n = 1 if self.name == "chatglm2" else 0`.
                let round_add_n = if spec.name == "chatglm2" { 1 } else { 0 };
                if !system_prompt.is_empty() {
                    ret.push_str(&system_prompt);
                    ret.push_str(&spec.sep);
                }
                for (i, (role, content)) in messages.iter().enumerate() {
                    if i % 2 == 0 {
                        ret.push_str(&format!("[Round {}]{}", i / 2 + round_add_n, spec.sep));
                    }
                    if content.is_empty() {
                        ret.push_str(&format!("{role}："));
                    } else {
                        ret.push_str(&format!("{role}：{content}{}", spec.sep));
                    }
                }
            }
            "CHATML" => {
                if !system_prompt.is_empty() {
                    ret.push_str(&system_prompt);
                    ret.push_str(&spec.sep);
                    ret.push('\n');
                }
                for (role, content) in messages {
                    if content.is_empty() {
                        ret.push_str(&format!("{role}\n"));
                    } else {
                        ret.push_str(&format!("{role}\n{content}{}\n", spec.sep));
                    }
                }
            }
            "CHATGLM3" => {
                if !system_message.is_empty() {
                    ret.push_str(&system_prompt);
                }
                for (role, content) in messages {
                    if content.is_empty() {
                        ret.push_str(role);
                    } else {
                        ret.push_str(&format!("{role}\n{content}"));
                    }
                }
            }
            "CHATINTERN" => {
                let sep2 = sep2(spec, "CHATINTERN")?;
                ret.push_str(&system_prompt);
                for (i, (role, content)) in messages.iter().enumerate() {
                    if i % 2 == 0 {
                        ret.push_str("<s>");
                    }
                    if content.is_empty() {
                        ret.push_str(&format!("{role}:"));
                    } else {
                        ret.push_str(&format!(
                            "{role}:{content}{}\n",
                            sep_even_odd(spec, sep2, i)
                        ));
                    }
                }
            }
            "DOLLY" => {
                let sep2 = sep2(spec, "DOLLY")?;
                ret.push_str(&system_prompt);
                for (i, (role, content)) in messages.iter().enumerate() {
                    if content.is_empty() {
                        ret.push_str(&format!("{role}:\n"));
                    } else {
                        ret.push_str(&format!(
                            "{role}:\n{content}{}",
                            sep_even_odd(spec, sep2, i)
                        ));
                        if i % 2 == 1 {
                            ret.push_str("\n\n");
                        }
                    }
                }
            }
            "PHOENIX" => {
                ret.push_str(&system_prompt);
                for (role, content) in messages {
                    if content.is_empty() {
                        ret.push_str(&format!("{role}: <s>"));
                    } else {
                        ret.push_str(&format!("{role}: <s>{content}</s>"));
                    }
                }
            }
            "ROBIN" => {
                ret.push_str(&system_prompt);
                ret.push_str(&spec.sep);
                for (role, content) in messages {
                    if content.is_empty() {
                        ret.push_str(&format!("{role}:\n"));
                    } else {
                        ret.push_str(&format!("{role}:\n{content}{}", spec.sep));
                    }
                }
            }
            "FALCON_CHAT" => {
                if !system_message.is_empty() {
                    ret.push_str(&system_prompt);
                    ret.push_str(&spec.sep);
                }
                for (role, content) in messages {
                    if content.is_empty() {
                        ret.push_str(&format!("{role}:"));
                    } else {
                        ret.push_str(&format!("{role}: {content}{}", spec.sep));
                    }
                }
            }
            "METAMATH" => {
                let sep2 = sep2(spec, "METAMATH")?;
                if !system_prompt.is_empty() {
                    ret.push_str(&system_prompt);
                    ret.push_str(&spec.sep);
                }
                for (i, (role, content)) in messages.iter().enumerate() {
                    // Python: sep2 prefixes odd messages; sep ends even ones.
                    if content.is_empty() {
                        if i % 2 == 0 {
                            ret.push_str(&format!("{role}:\n"));
                        } else {
                            ret.push_str(&format!("{role}: {sep2}"));
                        }
                    } else if i % 2 == 0 {
                        ret.push_str(&format!("{role}:\n{content}{}", spec.sep));
                    } else {
                        ret.push_str(&format!("{role}: {sep2}{content}"));
                    }
                }
            }
            "DEEPSEEK_CHAT" => {
                let sep2 = sep2(spec, "DEEPSEEK_CHAT")?;
                ret.push_str(&system_prompt);
                for (i, (role, content)) in messages.iter().enumerate() {
                    if content.is_empty() {
                        ret.push_str(&format!("{role}:"));
                    } else {
                        ret.push_str(&format!("{role}: {content}{}", sep_even_odd(spec, sep2, i)));
                    }
                }
            }
            "DeepSeekVL2" => {
                let sep2 = sep2(spec, "DeepSeekVL2")?;
                if !system_prompt.is_empty() {
                    ret.push_str(&system_prompt);
                    ret.push_str(&spec.sep);
                }
                for (i, (role, content)) in messages.iter().enumerate() {
                    if content.is_empty() {
                        ret.push_str(&format!("{role}:"));
                    } else {
                        ret.push_str(&format!("{role}: {content}{}", sep_even_odd(spec, sep2, i)));
                    }
                }
            }
            "GEMMA3" => {
                ret.push_str(&system_prompt);
                for (i, (role, content)) in messages.iter().enumerate() {
                    if content.is_empty() {
                        ret.push_str(role);
                    } else if i == 0 {
                        ret.push_str(&format!("{content}{}", spec.sep));
                    } else {
                        ret.push_str(&format!("{role}{content}{}", spec.sep));
                    }
                }
            }
            "MPT" => {
                ret.push_str(&system_prompt);
                ret.push_str(&spec.sep);
                for (role, content) in messages {
                    if content.is_empty() {
                        ret.push_str(role);
                    } else {
                        ret.push_str(&format!("{role}{content}{}", spec.sep));
                    }
                }
            }
            "QWEN2_AUDIO" => {
                if !system_prompt.is_empty() {
                    ret.push_str(&system_prompt);
                    ret.push_str(&spec.sep);
                }
                let mut counter = 1usize;
                for (role, content) in messages {
                    if content.is_empty() {
                        ret.push_str(&format!("{role}\n"));
                    } else {
                        let mut message = content.clone();
                        while message.contains(&spec.audio_token) {
                            // Python: `audio_token.format(idx=counter)`. A
                            // token without `{idx}` makes the replace a no-op
                            // and Python's loop infinite; bail out instead of
                            // hanging the server.
                            let indexed = spec.audio_token.replace("{idx}", &counter.to_string());
                            if indexed == spec.audio_token {
                                break;
                            }
                            message = message.replacen(&spec.audio_token, &indexed, 1);
                            counter += 1;
                        }
                        ret.push_str(&format!("{role}\n{message}{}", spec.sep));
                    }
                }
            }
            "PADDLE_OCR" => {
                ret.push_str(&system_prompt);
                for (role, content) in messages {
                    if content.is_empty() {
                        ret.push_str(&format!("{role}: "));
                    } else if role == user_role {
                        ret.push_str(&format!("{role}: "));
                        if content.contains(&spec.image_token) {
                            ret.push_str(
                                &content
                                    .replace(&format!("{}\n", spec.image_token), &spec.image_token),
                            );
                        } else {
                            ret.push_str(content);
                        }
                        ret.push('\n');
                    } else {
                        ret.push_str(&format!("{role}: {content}{}", spec.sep));
                    }
                }
            }
            "UNLIMITED_OCR" => {
                let sep2 = sep2(spec, "UNLIMITED_OCR")?;
                if !system_prompt.is_empty() {
                    ret.push_str(&system_prompt);
                    ret.push_str(&spec.sep);
                }
                for (i, (role, content)) in messages.iter().enumerate() {
                    if content.is_empty() {
                        ret.push_str(role);
                    } else {
                        ret.push_str(&format!("{role}{content}{}", sep_even_odd(spec, sep2, i)));
                    }
                }
            }
            other => {
                return Err(TemplateError::InvalidStyle {
                    style: other.to_owned(),
                });
            }
        }
        Ok(ret)
    }
}

/// Python `seps = [self.sep, self.sep2]` indexed by message parity.
fn sep_even_odd<'a>(spec: &'a LegacySpec, sep2: &'a str, index: usize) -> &'a str {
    if index.is_multiple_of(2) {
        &spec.sep
    } else {
        sep2
    }
}

fn sep2<'a>(spec: &'a LegacySpec, style: &str) -> Result<&'a str, TemplateError> {
    spec.sep2
        .as_deref()
        .ok_or_else(|| TemplateError::MissingSep2 {
            style: style.to_owned(),
        })
}

fn extract_raw_single_text(content: &Value, role: &'static str) -> Result<String, TemplateError> {
    match content {
        Value::String(text) => Ok(text.clone()),
        Value::Array(parts) => {
            let mut texts = parts
                .iter()
                .filter_map(|part| (part["type"] == "text").then(|| part["text"].as_str())?);
            match (texts.next(), texts.next()) {
                (Some(text), None) if parts.len() == 1 => Ok(text.to_owned()),
                _ => Err(TemplateError::NonTextContent { role }),
            }
        }
        _ => Err(TemplateError::NonTextContent { role }),
    }
}

/// Python `generate_chat_conv` system extraction: a plain string, or an array
/// with exactly one `text` part.
fn extract_system_text(
    content: &ChatCompletionRequestSystemMessageContent,
) -> Result<String, TemplateError> {
    match content {
        ChatCompletionRequestSystemMessageContent::Text(text) => Ok(text.clone()),
        ChatCompletionRequestSystemMessageContent::Array(parts) => {
            let mut texts = parts.iter().map(|part| match part {
                ChatCompletionRequestSystemMessageContentPart::Text(part) => part.text.as_str(),
            });
            match (texts.next(), texts.next()) {
                (Some(text), None) => Ok(text.to_owned()),
                _ => Err(TemplateError::NonTextContent { role: "system" }),
            }
        }
    }
}

/// Python `generate_chat_conv` assistant extraction: a plain string, or an
/// array with exactly one `text` part (`refusal` parts are rejected).
fn extract_assistant_text(
    content: &ChatCompletionRequestAssistantMessageContent,
) -> Result<String, TemplateError> {
    match content {
        ChatCompletionRequestAssistantMessageContent::Text(text) => Ok(text.clone()),
        ChatCompletionRequestAssistantMessageContent::Array(parts) => {
            let mut texts = parts.iter().filter_map(|part| match part {
                ChatCompletionRequestAssistantMessageContentPart::Text(part) => {
                    Some(part.text.as_str())
                }
                ChatCompletionRequestAssistantMessageContentPart::Refusal(_) => None,
            });
            match (texts.next(), texts.next()) {
                (Some(text), None) => Ok(text.to_owned()),
                _ => Err(TemplateError::NonTextContent { role: "assistant" }),
            }
        }
    }
}

/// Port of Python `get_conv_template_by_model_path` (conversation.py
/// `matching_function_registry`, run in registration order): infer a legacy
/// built-in template from the model path, optionally consulting the model's
/// `config.json` `model_type`. `None` when nothing matches — the HF template
/// is the fallback then, as in Python.
pub(super) fn infer_legacy_template_from_model_path(
    model_path: &str,
    model_type: Option<&str>,
    model_version: Option<&str>,
) -> Option<LegacySpec> {
    let lower = model_path.to_lowercase();
    // Regexes without regex: every Python pattern here is a plain substring or
    // a `prefix.*suffix` pair, both on a lowercased path.
    let contains = |needle: &str| lower.contains(needle);
    let precedes = |prefix: &str, suffix: &str| {
        lower
            .find(prefix)
            .is_some_and(|start| lower[start + prefix.len()..].contains(suffix))
    };

    if lower
        .split(|c: char| !c.is_alphanumeric())
        .any(|word| word == "points")
    {
        return builtin_template("points-v15-chat");
    }
    if precedes("moss", "vl") {
        return builtin_template("moss-vl");
    }
    if contains("internvl") {
        return builtin_template("internvl-2-5");
    }
    if contains("janus") {
        return builtin_template("janus-pro");
    }
    if contains("vicuna") || contains("llava-v1.5") || contains("llava-next-video-7b") {
        return builtin_template("vicuna_v1.1");
    }
    if precedes("deepseek", "vl2") {
        return builtin_template("deepseek-vl2");
    }
    if contains("llava-v1.6-34b")
        || contains("llava-v1.6-yi-34b")
        || contains("llava-next-video-34b")
        || contains("llava-onevision-qwen2")
    {
        return builtin_template("chatml-llava");
    }
    // MiniCPM: 4.6+ uses its own template and must not fall back to the
    // legacy conv template (`conversation.py::match_minicpm`).
    if matches!(model_type, Some("minicpmv4_6" | "minicpmv4_7"))
        || contains("minicpm-v-4.6")
        || contains("minicpm-v-4_6")
        || contains("minicpm-o-4.6")
        || contains("minicpm-o-4_6")
        || contains("minicpm-v-4.7")
        || contains("minicpm-v-4_7")
        || contains("minicpm-o-4.7")
        || contains("minicpm-o-4_7")
    {
        return None;
    }
    if (model_type == Some("minicpmv") && model_version == Some("4.5"))
        || contains("minicpm-v-4.5")
        || contains("minicpm-v-4_5")
    {
        return builtin_template("minicpmv-4.5");
    }
    if contains("minicpm-v") {
        return builtin_template("minicpmv");
    }
    if contains("minicpm-o") {
        return builtin_template("minicpmo");
    }
    if contains("phi-4-multimodal") {
        return builtin_template("phi-4-mm");
    }
    if contains("deepseek-ocr") {
        return builtin_template("deepseek-ocr");
    }
    if contains("unlimited") {
        return builtin_template("unlimited-ocr");
    }
    if contains("paddleocr") {
        return builtin_template("paddle-ocr");
    }
    if contains("whisper") {
        return builtin_template("whisper");
    }

    // Python `MODEL_TYPE_TO_TEMPLATE`; minicpmv4_6 is deliberately absent.
    let name = match model_type? {
        "moss_vl" => "moss-vl",
        "internvl_chat" => "internvl-2-5",
        "multi_modality" => "janus-pro",
        "deepseek_vl_v2" => "deepseek-vl2",
        "minicpmv" => "minicpmv",
        "minicpmo" => "minicpmo",
        "phi4mm" => "phi-4-mm",
        "deepseek-ocr" => "deepseek-ocr",
        "unlimited-ocr" => "unlimited-ocr",
        "paddleocr_vl" => "paddle-ocr",
        _ => return None,
    };
    builtin_template(name)
}

/// Port of Python `_load_json_chat_template`: fields mirror `Conversation`
/// exactly (missing `sep2`/`image_token`/`audio_token` stay at Python defaults).
pub(super) fn parse_legacy_template(
    value: &Value,
    path: &Path,
) -> Result<LegacySpec, TemplateError> {
    let object = value
        .as_object()
        .ok_or_else(|| TemplateError::LegacyNotObject {
            path: path.to_path_buf(),
        })?;

    let required_string = |name: &str| -> Result<String, TemplateError> {
        object
            .get(name)
            .and_then(Value::as_str)
            .map(ToOwned::to_owned)
            .ok_or_else(|| TemplateError::LegacyMissingField {
                path: path.to_path_buf(),
                field: name.to_string(),
            })
    };

    let style = required_string("sep_style")?;
    if !SUPPORTED_STYLES.contains(&style.as_str()) {
        return Err(TemplateError::UnknownStyle {
            path: path.to_path_buf(),
            style,
        });
    }

    // Python `Conversation.stop_str: str | list[str] | None` — the key is
    // required (`template["stop_str"]` raises KeyError when missing), but an
    // explicit `null` value means `None`.
    let stop_str = match object.get("stop_str") {
        Some(Value::String(value)) => Some(OneOrMany::One(value.clone())),
        Some(Value::Array(values)) => {
            let strings = values
                .iter()
                .map(Value::as_str)
                .collect::<Option<Vec<_>>>()
                .ok_or_else(|| TemplateError::LegacyMissingField {
                    path: path.to_path_buf(),
                    field: "stop_str".to_string(),
                })?;
            Some(OneOrMany::Many(
                strings.into_iter().map(str::to_owned).collect(),
            ))
        }
        Some(Value::Null) => None,
        Some(_) => {
            return Err(TemplateError::LegacyMissingField {
                path: path.to_path_buf(),
                field: "stop_str".to_string(),
            });
        }
        None => {
            return Err(TemplateError::LegacyMissingField {
                path: path.to_path_buf(),
                field: "stop_str".to_string(),
            });
        }
    };

    Ok(LegacySpec {
        name: required_string("name")?,
        // Python: `system_template=template["system"] + "\n{system_message}"`.
        system_template: format!("{}\n{{system_message}}", required_string("system")?),
        system_message: object
            .get("system_message")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string(),
        roles: (required_string("user")?, required_string("assistant")?),
        style,
        sep: object
            .get("sep")
            .and_then(Value::as_str)
            .unwrap_or("\n")
            .to_string(),
        sep2: None,
        stop_str,
        ..Default::default()
    })
}

#[cfg(test)]
mod tests {
    use dynamo_protocols::types::{
        ChatCompletionRequestMessage, ChatCompletionRequestMessageContentPartText,
        ChatCompletionRequestSystemMessage, ChatCompletionRequestSystemMessageContent,
        ChatCompletionRequestUserMessage, ChatCompletionRequestUserMessageContent,
        ChatCompletionRequestUserMessageContentPart, CreateChatCompletionRequest,
    };

    use super::super::{ChatFormatter, OneOrMany, TemplateError, load_chat_formatter};
    use super::{
        LegacyFormatter, LegacySpec, builtin_template, infer_legacy_template_from_model_path,
    };

    fn spec(style: &str) -> LegacySpec {
        LegacySpec {
            name: "test".into(),
            system_template: "{system_message}".into(),
            system_message: "sys".into(),
            roles: ("USER".into(), "ASSISTANT".into()),
            style: style.into(),
            sep: "|sep|".into(),
            sep2: Some("|sep2|".into()),
            stop_str: Some(OneOrMany::One("<stop>".into())),
            ..Default::default()
        }
    }

    fn render(style: &str) -> String {
        let request: CreateChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "model": "test",
            "messages": [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "content": "World"}
            ]
        }))
        .unwrap();
        LegacyFormatter::new(spec(style)).render(&request).unwrap()
    }

    /// Every separator style renders exactly like Python's `Conversation.get_prompt()`.
    /// Messages: system "sys", user "Hello", assistant "World", then the
    /// unconditional assistant opening.
    #[test]
    fn all_separator_styles_render_like_python() {
        let cases = [
            (
                "ADD_COLON_SINGLE",
                "sys|sep|USER: Hello|sep|ASSISTANT: World|sep|ASSISTANT:",
            ),
            (
                "ADD_COLON_TWO",
                "sys|sep|USER: Hello|sep|ASSISTANT: World|sep2|ASSISTANT:",
            ),
            (
                "ADD_COLON_SPACE_SINGLE",
                "sys|sep|USER: Hello|sep|ASSISTANT: World|sep|ASSISTANT: ",
            ),
            (
                "ADD_NEW_LINE_SINGLE",
                "sys|sep|USER\nHello|sep|ASSISTANT\nWorld|sep|ASSISTANT\n",
            ),
            (
                "QWEN2_VL_EMBED",
                "sys|sep|USER\nHello|sep|ASSISTANT\nWorld|sep|ASSISTANT\n<stop>",
            ),
            (
                "NO_COLON_SINGLE",
                "sysUSERHello|sep|ASSISTANTWorld|sep|ASSISTANT",
            ),
            (
                "NO_COLON_TWO",
                "sysUSERHello|sep|ASSISTANTWorld|sep2|ASSISTANT",
            ),
            ("RWKV", "sysUSER: Hello\n\nASSISTANT: World\n\nASSISTANT:"),
            (
                "LLAMA4",
                "sys<|header_start|>USER<|header_end|>\n\nHello<|eot|><|header_start|>ASSISTANT<|header_end|>\n\nWorld<|eot|><|header_start|>ASSISTANT<|header_end|>\n\n",
            ),
            (
                "LLAMA3",
                "sys<|start_header_id|>USER<|end_header_id|>\n\nHello<|eot_id|><|start_header_id|>ASSISTANT<|end_header_id|>\n\nWorld<|eot_id|><|start_header_id|>ASSISTANT<|end_header_id|>\n\n",
            ),
            ("LLAMA2", "sysHello ASSISTANT World|sep2|USER"),
            (
                "CHATGLM",
                "sys|sep|[Round 0]|sep|USER：Hello|sep|ASSISTANT：World|sep|[Round 1]|sep|ASSISTANT：",
            ),
            (
                "CHATML",
                "sys|sep|\nUSER\nHello|sep|\nASSISTANT\nWorld|sep|\nASSISTANT\n",
            ),
            ("CHATGLM3", "sysUSER\nHelloASSISTANT\nWorldASSISTANT"),
            (
                "CHATINTERN",
                "sys<s>USER:Hello|sep|\nASSISTANT:World|sep2|\n<s>ASSISTANT:",
            ),
            (
                "DOLLY",
                "sysUSER:\nHello|sep|ASSISTANT:\nWorld|sep2|\n\nASSISTANT:\n",
            ),
            (
                "PHOENIX",
                "sysUSER: <s>Hello</s>ASSISTANT: <s>World</s>ASSISTANT: <s>",
            ),
            (
                "ROBIN",
                "sys|sep|USER:\nHello|sep|ASSISTANT:\nWorld|sep|ASSISTANT:\n",
            ),
            (
                "FALCON_CHAT",
                "sys|sep|USER: Hello|sep|ASSISTANT: World|sep|ASSISTANT:",
            ),
            (
                "METAMATH",
                "sys|sep|USER:\nHello|sep|ASSISTANT: |sep2|WorldASSISTANT:\n",
            ),
            (
                "DEEPSEEK_CHAT",
                "sysUSER: Hello|sep|ASSISTANT: World|sep2|ASSISTANT:",
            ),
            (
                "DeepSeekVL2",
                "sys|sep|USER: Hello|sep|ASSISTANT: World|sep2|ASSISTANT:",
            ),
            ("GEMMA3", "sysHello|sep|ASSISTANTWorld|sep|ASSISTANT"),
            ("MPT", "sys|sep|USERHello|sep|ASSISTANTWorld|sep|ASSISTANT"),
            (
                "QWEN2_AUDIO",
                "sys|sep|USER\nHello|sep|ASSISTANT\nWorld|sep|ASSISTANT\n",
            ),
            (
                "PADDLE_OCR",
                "sysUSER: Hello\nASSISTANT: World|sep|ASSISTANT: ",
            ),
            (
                "UNLIMITED_OCR",
                "sys|sep|USERHello|sep|ASSISTANTWorld|sep2|ASSISTANT",
            ),
        ];
        for (style, expected) in cases {
            assert_eq!(render(style), expected, "style {style}");
        }
    }

    /// LLAMA2's no-system path starts with `[INST] ` and tags messages by
    /// index parity — the opening at an even index takes the user tag.
    #[test]
    fn llama2_without_system_starts_with_inst() {
        let request: CreateChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "model": "test",
            "messages": [
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "content": "World"}
            ]
        }))
        .unwrap();
        let mut spec = spec("LLAMA2");
        spec.system_message = String::new();
        let rendered = LegacyFormatter::new(spec).render(&request).unwrap();
        assert_eq!(rendered, "[INST] Hello ASSISTANT World|sep2|USER");
    }

    /// FALCON_CHAT without a system message starts with the first user message.
    #[test]
    fn falcon_chat_without_system_starts_with_user() {
        let mut spec = spec("FALCON_CHAT");
        spec.system_message = String::new();
        let request: CreateChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "model": "test",
            "messages": [
                {"role": "user", "content": "Hello"},
                {"role": "assistant", "content": "World"}
            ]
        }))
        .unwrap();
        let rendered = LegacyFormatter::new(spec).render(&request).unwrap();
        assert_eq!(rendered, "USER: Hello|sep|ASSISTANT: World|sep|ASSISTANT:");
    }

    /// QWEN2_AUDIO indexes each audio-token occurrence (Python
    /// `audio_token.format(idx=counter)`).
    #[test]
    fn qwen2_audio_indexes_audio_tokens() {
        let mut spec = spec("QWEN2_AUDIO");
        spec.audio_token = "Audio {idx}: <|audio_bos|><|AUDIO|><|audio_eos|>\n".into();
        let request: CreateChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "model": "test",
            "messages": [{
                "role": "user",
                "content": "x Audio {idx}: <|audio_bos|><|AUDIO|><|audio_eos|>\n y Audio {idx}: <|audio_bos|><|AUDIO|><|audio_eos|>\n"
            }]
        }))
        .unwrap();
        let rendered = LegacyFormatter::new(spec).render(&request).unwrap();
        assert_eq!(
            rendered,
            "sys|sep|USER\nx Audio 1: <|audio_bos|><|AUDIO|><|audio_eos|>\n y Audio 2: <|audio_bos|><|AUDIO|><|audio_eos|>\n|sep|ASSISTANT\n"
        );
    }

    /// PADDLE_OCR drops the newline after an image token in user messages.
    #[test]
    fn paddle_ocr_normalizes_image_token_newline() {
        let mut spec = spec("PADDLE_OCR");
        spec.image_token = "<|IMAGE_START|><|IMAGE_PLACEHOLDER|><|IMAGE_END|>".into();
        let request: CreateChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "model": "test",
            "messages": [{
                "role": "user",
                "content": "<|IMAGE_START|><|IMAGE_PLACEHOLDER|><|IMAGE_END|>\nWhat is this?"
            }]
        }))
        .unwrap();
        let rendered = LegacyFormatter::new(spec).render(&request).unwrap();
        assert_eq!(
            rendered,
            "sysUSER: <|IMAGE_START|><|IMAGE_PLACEHOLDER|><|IMAGE_END|>What is this?\nASSISTANT: "
        );
    }

    /// stop_str preserves Python's `str | list[str] | None` typing.
    #[test]
    fn stop_str_keeps_python_type_semantics() {
        let request = serde_json::from_value::<CreateChatCompletionRequest>(serde_json::json!({
            "model": "test",
            "messages": [{"role": "user", "content": "hi"}]
        }))
        .unwrap();
        // QWEN2_VL_EMBED requires a single string stop (Python raises TypeError
        // on a list / None) — error deliberately.
        let mut spec = spec("QWEN2_VL_EMBED");
        spec.stop_str = Some(OneOrMany::Many(vec!["a".into(), "b".into()]));
        let error = LegacyFormatter::new(spec).render(&request).unwrap_err();
        assert!(error.to_string().contains("stop_str"));
        // The built-in gme-qwen2-vl registers a single-string stop.
        let spec = builtin_template("gme-qwen2-vl").unwrap();
        assert!(matches!(spec.stop_str, Some(OneOrMany::One(_))));
        // gemma-it registers a list.
        let spec = builtin_template("gemma-it").unwrap();
        assert!(matches!(spec.stop_str, Some(OneOrMany::Many(_))));
        // An explicit `"stop_str": null` in a legacy JSON file maps to `None`
        // (Python accepts a present null), while a missing key stays an error.
        let base = std::env::temp_dir().join(format!(
            "sglang-openai-template-stopnull-{}-test.json",
            std::process::id()
        ));
        std::fs::write(
            &base,
            r#"{
                "name": "test",
                "system": "System",
                "user": "USER",
                "assistant": "ASSISTANT",
                "sep_style": "ADD_COLON_SINGLE",
                "stop_str": null
            }"#,
        )
        .unwrap();
        let formatter = load_chat_formatter(
            Some(base.to_str().unwrap()),
            None,
            None,
            Some(base.to_str().unwrap()),
        )
        .unwrap();
        let ChatFormatter::Legacy(formatter) = &formatter else {
            panic!("expected a legacy formatter");
        };
        assert!(formatter.spec.stop_str.is_none());
        let _ = std::fs::remove_file(base);
    }

    /// Content extraction matches `generate_chat_conv`: system/assistant arrays
    /// must be a single text part; user arrays concatenate text parts; tool
    /// roles are rejected.
    #[test]
    fn content_extraction_matches_python() {
        let formatter = LegacyFormatter::new(spec("CHATML"));
        // User array content concatenates text parts.
        let request = serde_json::from_value::<CreateChatCompletionRequest>(serde_json::json!({
            "model": "test",
            "messages": [{
                "role": "user",
                "content": [{"type": "text", "text": "Hello "}, {"type": "text", "text": "world"}]
            }]
        }))
        .unwrap();
        let rendered = formatter.render(&request).unwrap();
        assert!(rendered.contains("USER\nHello world|sep|"));

        // System array with exactly one text part is fine.
        let request = serde_json::from_value::<CreateChatCompletionRequest>(serde_json::json!({
            "model": "test",
            "messages": [
                {"role": "system", "content": [{"type": "text", "text": "Be brief."}]},
                {"role": "user", "content": "hi"}
            ]
        }))
        .unwrap();
        let rendered = formatter.render(&request).unwrap();
        assert!(!rendered.starts_with("sys|sep|")); // overridden by "Be brief."
        assert!(rendered.contains("Be brief."));

        // System array with two parts is rejected.
        let request = serde_json::from_value::<CreateChatCompletionRequest>(serde_json::json!({
            "model": "test",
            "messages": [
                {"role": "system", "content": [{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]},
                {"role": "user", "content": "hi"}
            ]
        }))
        .unwrap();
        let error = formatter.render(&request).unwrap_err();
        assert!(error.to_string().contains("system message"));

        // Tool messages are rejected like Python's "Unknown role".
        let request = serde_json::from_value::<CreateChatCompletionRequest>(serde_json::json!({
            "model": "test",
            "messages": [
                {"role": "user", "content": "hi"},
                {"role": "tool", "tool_call_id": "c1", "content": "42"}
            ]
        }))
        .unwrap();
        let error = formatter.render(&request).unwrap_err();
        assert!(error.to_string().contains("tool"));
    }

    /// The typed message structs are usable directly (no serde path needed).
    #[test]
    fn typed_messages_render_identically() {
        let request = CreateChatCompletionRequest {
            messages: vec![
                ChatCompletionRequestMessage::System(ChatCompletionRequestSystemMessage {
                    content: ChatCompletionRequestSystemMessageContent::Text("sys".into()),
                    name: None,
                    tools: None,
                }),
                ChatCompletionRequestMessage::User(ChatCompletionRequestUserMessage {
                    content: ChatCompletionRequestUserMessageContent::Array(vec![
                        ChatCompletionRequestUserMessageContentPart::Text(
                            ChatCompletionRequestMessageContentPartText {
                                text: "Hello".into(),
                                prompt_cache_breakpoint: None,
                            },
                        ),
                    ]),
                    name: None,
                }),
            ],
            ..Default::default()
        };
        let rendered = LegacyFormatter::new(spec("ADD_COLON_SINGLE"))
            .render(&request)
            .unwrap();
        assert_eq!(rendered, "sys|sep|USER: Hello|sep|ASSISTANT:");
    }

    /// Every name the model-path matchers can produce must exist in the
    /// built-in table (parity guard for `MODEL_TYPE_TO_TEMPLATE`).
    #[test]
    fn inferred_template_names_resolve_to_builtins() {
        for model_path in [
            "points-7b-chat",
            "moss-vl",
            "moss2-vl",
            "internvl-2.5",
            "janus-pro",
            "vicuna-7b",
            "llava-v1.5-7b",
            "deepseek-vl2-small",
            "llava-v1.6-34b",
            "minicpm-v-2.6",
            "minicpm-o-4.5",
            "phi-4-multimodal",
            "deepseek-ocr",
            "unlimited-ocr",
            "paddleocr-vl",
            "whisper",
        ] {
            let spec = infer_legacy_template_from_model_path(model_path, None, None)
                .unwrap_or_else(|| panic!("no inference for {model_path}"));
            let _ = spec;
        }
    }

    /// MiniCPM 4.6+ must NOT fall back to the legacy template; with no config
    /// and nothing else to try, that surfaces as the missing-config error.
    #[test]
    fn minicpm_4_6_skips_legacy_inference() {
        for model_path in ["minicpm-v-4.6", "minicpm-v-4.7", "minicpm-o-4_7"] {
            assert!(
                infer_legacy_template_from_model_path(model_path, None, None).is_none(),
                "{model_path}"
            );
        }
        assert!(
            infer_legacy_template_from_model_path("minicpm-v", Some("minicpmv4_7"), None).is_none()
        );
        let v45 = infer_legacy_template_from_model_path("MiniCPM-V-4_5", None, None).unwrap();
        assert_eq!(v45.name, "minicpmv-4.5");
        assert!(v45.has_enable_thinking_suffix);
        let v45_by_version =
            infer_legacy_template_from_model_path("/models/custom", Some("minicpmv"), Some("4.5"))
                .unwrap();
        assert_eq!(v45_by_version.name, "minicpmv-4.5");
        assert!(v45_by_version.has_enable_thinking_suffix);
        let v40_by_version =
            infer_legacy_template_from_model_path("/models/custom", Some("minicpmv"), Some("4.0"))
                .unwrap();
        assert_eq!(v40_by_version.name, "minicpmv");
        assert!(!v40_by_version.has_enable_thinking_suffix);
        assert!(matches!(
            load_chat_formatter(None, Some("minicpm-v-4.6"), None, None),
            Err(TemplateError::MissingConfig)
        ));
    }

    /// `minicpmv-4.5` declines on both `render_request` and `render_template` whenever
    /// Python's `enable_thinking` precedence yields a non-null value, and preserves
    /// explicit `chat_template_kwargs.enable_thinking: null` over effort and defaults.
    #[test]
    fn minicpm_4_5_enable_thinking_declines_on_both_render_paths() {
        let formatter = load_chat_formatter(None, None, None, Some("minicpmv-4.5")).unwrap();
        let no_defaults = std::collections::HashMap::new();
        let enable_defaults = std::collections::HashMap::from([(
            "enable_thinking".to_owned(),
            serde_json::json!(true),
        )]);
        let render_both =
            |body: serde_json::Value,
             defaults: &std::collections::HashMap<String, serde_json::Value>| {
                let raw = formatter.render_request(body.clone(), defaults);
                let typed: CreateChatCompletionRequest =
                    serde_json::from_value(body.clone()).unwrap();
                let args = crate::render::TemplateArgs::new(&body, defaults);
                let template = formatter.render_template(&typed, &args);
                (raw, template)
            };
        let assert_declines =
            |case: &str,
             body: serde_json::Value,
             defaults: &std::collections::HashMap<String, serde_json::Value>| {
                let (raw, template) = render_both(body, defaults);
                for (path, result) in [("render_request", raw), ("render_template", template)] {
                    match result {
                        Err(TemplateError::NeedsRenderFallback { ref message })
                            if message.contains("legacy reasoning prefix") => {}
                        other => panic!(
                            "{case} ({path}): expected legacy reasoning fallback, got {other:?}"
                        ),
                    }
                }
            };

        let decline_cases = [
            (
                "chat_template_kwargs.enable_thinking=true",
                serde_json::json!({
                    "model": "test",
                    "messages": [{"role": "user", "content": "hi"}],
                    "chat_template_kwargs": {"enable_thinking": true},
                }),
                &no_defaults,
            ),
            (
                "chat_template_kwargs.enable_thinking=false",
                serde_json::json!({
                    "model": "test",
                    "messages": [{"role": "user", "content": "hi"}],
                    "chat_template_kwargs": {"enable_thinking": false},
                }),
                &no_defaults,
            ),
            (
                "reasoning_effort=high",
                serde_json::json!({
                    "model": "test",
                    "messages": [{"role": "user", "content": "hi"}],
                    "reasoning_effort": "high",
                }),
                &no_defaults,
            ),
            (
                "reasoning_effort=none",
                serde_json::json!({
                    "model": "test",
                    "messages": [{"role": "user", "content": "hi"}],
                    "reasoning_effort": "none",
                }),
                &no_defaults,
            ),
            (
                "reasoning.enabled=true",
                serde_json::json!({
                    "model": "test",
                    "messages": [{"role": "user", "content": "hi"}],
                    "reasoning": {"enabled": true},
                }),
                &no_defaults,
            ),
            (
                "thinking.type=enabled",
                serde_json::json!({
                    "model": "test",
                    "messages": [{"role": "user", "content": "hi"}],
                    "thinking": {"type": "enabled"},
                }),
                &no_defaults,
            ),
            (
                "thinking.type=disabled",
                serde_json::json!({
                    "model": "test",
                    "messages": [{"role": "user", "content": "hi"}],
                    "thinking": {"type": "disabled"},
                }),
                &no_defaults,
            ),
            (
                "default_kwargs.enable_thinking=true",
                serde_json::json!({
                    "model": "test",
                    "messages": [{"role": "user", "content": "hi"}],
                }),
                &enable_defaults,
            ),
        ];
        for (case, body, defaults) in decline_cases {
            assert_declines(case, body, defaults);
        }

        // Explicit null in chat_template_kwargs blocks requested_thinking and defaults.
        let expected_prompt = "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n";
        for (case, body, defaults) in [
            (
                "explicit null overrides effort and defaults",
                serde_json::json!({
                    "model": "test",
                    "messages": [{"role": "user", "content": "hi"}],
                    "reasoning_effort": "high",
                    "chat_template_kwargs": {"enable_thinking": null},
                }),
                &enable_defaults,
            ),
            (
                "reasoning.enabled=false leaves enable_thinking unset",
                serde_json::json!({
                    "model": "test",
                    "messages": [{"role": "user", "content": "hi"}],
                    "reasoning": {"enabled": false},
                }),
                &no_defaults,
            ),
        ] {
            let (raw, template) = render_both(body, defaults);
            assert_eq!(raw.unwrap().0.as_str(), expected_prompt, "{case} (raw)");
            assert_eq!(
                template.unwrap().0.as_str(),
                expected_prompt,
                "{case} (template)"
            );
        }

        // Continuing a trailing assistant turn skips the thinking suffix, whereas
        // `continue_final_message: true` with a trailing user turn still declines.
        let continuing = serde_json::json!({
            "model": "test",
            "messages": [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "Hel"},
            ],
            "continue_final_message": true,
            "reasoning_effort": "high",
        });
        let (raw, template) = render_both(continuing, &no_defaults);
        let expected_cont = "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\nHel";
        assert_eq!(
            raw.unwrap(),
            (
                dynamo_renderer::RenderedPrompt::text(expected_cont.into()),
                String::new()
            )
        );
        assert_eq!(
            template.unwrap(),
            (
                dynamo_renderer::RenderedPrompt::text(expected_cont.into()),
                String::new()
            )
        );
        assert_declines(
            "continue_final_message=true on trailing user turn",
            serde_json::json!({
                "model": "test",
                "messages": [{"role": "user", "content": "hi"}],
                "continue_final_message": true,
                "reasoning_effort": "high",
            }),
            &no_defaults,
        );

        // Null server default leaves enable_thinking unset on both paths.
        let null_defaults = std::collections::HashMap::from([(
            "enable_thinking".to_owned(),
            serde_json::Value::Null,
        )]);
        let (raw_null, template_null) = render_both(
            serde_json::json!({
                "model": "test",
                "messages": [{"role": "user", "content": "hi"}],
            }),
            &null_defaults,
        );
        assert_eq!(raw_null.unwrap().0.as_str(), expected_prompt);
        assert_eq!(template_null.unwrap().0.as_str(), expected_prompt);

        // `ChatFormatter::render_prompt` forwards `chat_template_args().get("enable_thinking")`.
        let typed: CreateChatCompletionRequest = serde_json::from_value(serde_json::json!({
            "model": "test",
            "messages": [{"role": "user", "content": "hi"}],
        }))
        .unwrap();
        let prompt_enabled = crate::render::TemplateArgsRequest {
            request: &typed,
            args: enable_defaults.clone(),
            messages: None,
            tools: None,
            add_generation_prompt: None,
        };
        match formatter.render_prompt(&prompt_enabled) {
            Err(TemplateError::NeedsRenderFallback { ref message })
                if message.contains("legacy reasoning prefix") => {}
            other => panic!("render_prompt(enable_thinking=true): got {other:?}"),
        }
        let prompt_null = crate::render::TemplateArgsRequest {
            request: &typed,
            args: null_defaults,
            messages: None,
            tools: None,
            add_generation_prompt: None,
        };
        assert_eq!(
            formatter.render_prompt(&prompt_null).unwrap().as_str(),
            expected_prompt
        );

        // Legacy adds special tokens on encode; HF Jinja and native formatters do not.
        assert!(formatter.adds_special_tokens_on_encode());
        let hf_formatter = ChatFormatter::from_tokenizer_config(&serde_json::json!({
            "chat_template": "{% for m in messages %}{{ m.content }}{% endfor %}"
        }))
        .unwrap();
        assert!(!hf_formatter.adds_special_tokens_on_encode());
        assert!(!ChatFormatter::KimiK3.adds_special_tokens_on_encode());
    }

    #[test]
    fn raw_render_request_role_content_and_continuation_matrix() {
        let formatter = load_chat_formatter(None, None, None, Some("chatml")).unwrap();
        let no_defaults = std::collections::HashMap::new();

        // Non-array messages -> Renderer error.
        match formatter.render_request(serde_json::json!({"messages": "bad"}), &no_defaults) {
            Err(TemplateError::Renderer { ref message })
                if message.contains("messages must be an array") => {}
            other => panic!("non-array messages: got {other:?}"),
        }

        // Valid raw content forms: system null (keeps default) / 1-text part, user multi-part
        // concat, assistant omitted / null / 1-text part, and uppercase "Assistant" + prefix.
        let (prompt, prefix) = formatter
            .render_request(
                serde_json::json!({
                    "messages": [
                        {"role": "system", "content": [{"type": "text", "text": "sys"}]},
                        {"role": "system", "content": null},
                        {"role": "user", "content": [{"type": "text", "text": "A"}, {"type": "text", "text": "B"}]},
                        {"role": "assistant"},
                        {"role": "assistant", "content": null},
                        {"role": "Assistant", "content": [{"type": "text", "text": "Hel"}], "prefix": true},
                    ]
                }),
                &no_defaults,
            )
            .unwrap();
        assert_eq!(prefix, "");
        // `"Assistant"` + `prefix: true` activates continuation (no extra assistant turn).
        assert_eq!(
            prompt.as_str(),
            "<|im_start|>system\nsys<|im_end|>\n\
             <|im_start|>user\nAB<|im_end|>\n\
             <|im_start|>assistant\n\
             <|im_start|>assistant\n\
             <|im_start|>assistant\nHel<|im_end|>\n"
        );
        // On a template whose `sep` matches the rendered ending (`minicpmv-4.5`),
        // uppercase `"Assistant"` + `prefix: true` also strips the trailing separator.
        let minicpm = load_chat_formatter(None, None, None, Some("minicpmv-4.5")).unwrap();
        let (minicpm_prompt, _) = minicpm
            .render_request(
                serde_json::json!({
                    "messages": [
                        {"role": "user", "content": "hi"},
                        {"role": "Assistant", "content": "Hel", "prefix": true},
                    ]
                }),
                &no_defaults,
            )
            .unwrap();
        assert_eq!(
            minicpm_prompt.as_str(),
            "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\nHel"
        );

        // System/assistant non-single-text errors.
        for (label, role, bad_content) in [
            ("system empty array", "system", serde_json::json!([])),
            (
                "system two text parts",
                "system",
                serde_json::json!([{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]),
            ),
            ("system non-text scalar", "system", serde_json::json!(42)),
            (
                "assistant text + refusal",
                "assistant",
                serde_json::json!([
                    {"type": "text", "text": "a"},
                    {"type": "refusal", "refusal": "no"}
                ]),
            ),
            (
                "assistant two text parts",
                "assistant",
                serde_json::json!([{"type": "text", "text": "a"}, {"type": "text", "text": "b"}]),
            ),
            (
                "assistant integer content",
                "assistant",
                serde_json::json!(7),
            ),
            ("user null content", "user", serde_json::Value::Null),
        ] {
            let body = serde_json::json!({
                "messages": [{"role": role, "content": bad_content}]
            });
            match formatter.render_request(body, &no_defaults) {
                Err(TemplateError::NonTextContent { role: got }) if got == role => {}
                other => panic!("{label}: expected NonTextContent({role}), got {other:?}"),
            }
        }

        // User media part -> MediaContent.
        let media_body = serde_json::json!({
            "messages": [{
                "role": "user",
                "content": [{"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}]
            }]
        });
        assert!(matches!(
            formatter.render_request(media_body, &no_defaults),
            Err(TemplateError::MediaContent { role: "user" })
        ));

        // Unsupported legacy roles.
        for unsupported in ["developer", "tool", "function"] {
            let body = serde_json::json!({
                "messages": [{"role": unsupported, "content": "x"}]
            });
            match formatter.render_request(body, &no_defaults) {
                Err(TemplateError::UnsupportedRole { role }) if role == unsupported => {}
                other => panic!("role {unsupported}: got {other:?}"),
            }
        }

        // Unknown role -> Renderer error.
        match formatter.render_request(
            serde_json::json!({"messages": [{"role": "custom", "content": "x"}]}),
            &no_defaults,
        ) {
            Err(TemplateError::Renderer { ref message })
                if message.contains("unsupported legacy role: custom") => {}
            other => panic!("unknown role: got {other:?}"),
        }

        // Invalid continue_final_message type -> Renderer error.
        match formatter.render_request(
            serde_json::json!({
                "messages": [{"role": "user", "content": "hi"}],
                "continue_final_message": "maybe",
            }),
            &no_defaults,
        ) {
            Err(TemplateError::Renderer { ref message })
                if message.contains("expected a boolean") => {}
            other => panic!("invalid continue_final_message: got {other:?}"),
        }
    }

    #[test]
    fn raw_user_text_part_rejects_missing_or_non_string_text() {
        let formatter = load_chat_formatter(None, None, None, Some("chatml")).unwrap();
        let no_defaults = std::collections::HashMap::new();
        for bad_part in [
            serde_json::json!({"type": "text"}),
            serde_json::json!({"type": "text", "text": null}),
            serde_json::json!({"type": "text", "text": 123}),
        ] {
            let body = serde_json::json!({
                "messages": [{"role": "user", "content": [bad_part]}]
            });
            assert!(
                matches!(
                    formatter.render_request(body, &no_defaults),
                    Err(TemplateError::NonTextContent { role: "user" })
                ),
                "bad part must fail with NonTextContent"
            );
        }
    }

    #[test]
    fn prefix_policy_matches_python_detectors_for_ergo_response_template_and_hunyuan() {
        use serde_json::Value;
        use std::collections::HashMap;

        let legacy_with = |parser: &str, checkpoint: Option<&str>| {
            let mut formatter = LegacyFormatter::new(builtin_template("chatml").unwrap());
            formatter.configure_reasoning(parser, checkpoint);
            formatter
        };
        let empty = HashMap::new();
        let enable_true = HashMap::from([("enable_thinking".to_owned(), Value::Bool(true))]);
        let enable_false = HashMap::from([("enable_thinking".to_owned(), Value::Bool(false))]);
        let thinking_false = HashMap::from([("thinking".to_owned(), Value::Bool(false))]);
        let minimax_enabled =
            HashMap::from([("thinking_mode".to_owned(), Value::String("enabled".into()))]);

        // `ergo` thinks internally -> Never appends a legacy prefix even with checkpoint toggles.
        let ergo = legacy_with("ergo", Some("{{ enable_thinking | default(true) }}"));
        assert!(!ergo.may_append_reasoning_prefix(&empty, None));
        assert!(!ergo.may_append_reasoning_prefix(&enable_true, None));

        // `response_template` defaults to explicit `enable_thinking` (false unless true),
        // while a checkpoint template toggle still overrides the detector default.
        let rt_plain = legacy_with("response_template", None);
        assert!(!rt_plain.may_append_reasoning_prefix(&empty, None));
        assert!(!rt_plain.may_append_reasoning_prefix(&enable_false, None));
        assert!(rt_plain.may_append_reasoning_prefix(&enable_true, None));

        let rt_ckpt = legacy_with(
            "response_template",
            Some("{{ enable_thinking | default(true) }}"),
        );
        assert!(rt_ckpt.may_append_reasoning_prefix(&empty, None));
        assert!(!rt_ckpt.may_append_reasoning_prefix(&enable_false, None));

        // Rule 7 (`is_qwen4_template`) overrides default-off parsers like `gemma4`.
        let qwen4_ckpt =
            "Reasoning effort is set to high {{ preserve_thinking }} <function=f><parameter=x>";
        let gemma_qwen4 = legacy_with("gemma4", Some(qwen4_ckpt));
        assert!(gemma_qwen4.may_append_reasoning_prefix(&empty, None));
        assert!(!gemma_qwen4.may_append_reasoning_prefix(&enable_false, None));

        // `hunyuan` uses effort/no_think rules rather than checkpoint `enable_thinking`
        // toggles: disabled by default without a Hunyuan checkpoint template, enabled by
        // default with one, and toggled by `reasoning_effort` (`none`/`no_think` disable).
        let hunyuan_toggle_false =
            legacy_with("hunyuan", Some("{{ enable_thinking | default(false) }}"));
        assert!(!hunyuan_toggle_false.may_append_reasoning_prefix(&empty, None));
        assert!(!hunyuan_toggle_false.may_append_reasoning_prefix(&enable_false, None));
        assert!(
            hunyuan_toggle_false
                .may_append_reasoning_prefix(&empty, Some(&Value::String("high".into())))
        );
        assert!(
            !hunyuan_toggle_false
                .may_append_reasoning_prefix(&empty, Some(&Value::String("no_think".into())))
        );
        let hunyuan_plain = legacy_with("hunyuan", None);
        assert!(!hunyuan_plain.may_append_reasoning_prefix(&empty, None));
        assert!(
            hunyuan_plain.may_append_reasoning_prefix(&empty, Some(&Value::String("low".into())))
        );
        let hunyuan_ckpt = legacy_with(
            "hunyuan",
            Some("{% set reasoning_mode_token = 'no_think' %}{{ reasoning_effort }}"),
        );
        assert!(hunyuan_ckpt.may_append_reasoning_prefix(&empty, None));
        assert!(
            !hunyuan_ckpt.may_append_reasoning_prefix(&empty, Some(&Value::String("none".into())))
        );
        assert!(
            !hunyuan_ckpt
                .may_append_reasoning_prefix(&empty, Some(&Value::String("no_think".into())))
        );

        // Sanity-check representative existing policies.
        let qwen3 = legacy_with("qwen3", Some("{{ enable_thinking | default(true) }}"));
        assert!(!qwen3.may_append_reasoning_prefix(&enable_true, None));

        let kimi = legacy_with("kimi_k2", None);
        assert!(kimi.may_append_reasoning_prefix(&empty, None));
        assert!(!kimi.may_append_reasoning_prefix(&thinking_false, None));

        let nemotron = legacy_with("nemotron_3", None);
        assert!(nemotron.may_append_reasoning_prefix(&empty, None));
        assert!(!nemotron.may_append_reasoning_prefix(&enable_false, None));

        let gemma4 = legacy_with("gemma4", None);
        assert!(!gemma4.may_append_reasoning_prefix(&empty, None));
        assert!(gemma4.may_append_reasoning_prefix(&enable_true, None));

        let mistral = legacy_with("mistral", None);
        assert!(!mistral.may_append_reasoning_prefix(&empty, None));
        assert!(!mistral.may_append_reasoning_prefix(&empty, Some(&Value::String("none".into()))));
        assert!(mistral.may_append_reasoning_prefix(&empty, Some(&Value::String("high".into()))));

        let m3 = legacy_with("minimax-m3", Some("{{ enable_thinking | default(false) }}"));
        assert!(!m3.may_append_reasoning_prefix(&empty, None));
        assert!(m3.may_append_reasoning_prefix(&minimax_enabled, None));

        let r1 = legacy_with("deepseek-r1", None);
        assert!(r1.may_append_reasoning_prefix(&empty, None));

        // Checkpoint `ReasoningEffort` (`[THINK]{{ reasoning_effort }}`) overrides `kimi_k2` toggle.
        let kimi_effort = legacy_with("kimi_k2", Some("[THINK]{{ reasoning_effort }}"));
        assert!(!kimi_effort.may_append_reasoning_prefix(&empty, None));
        assert!(
            !kimi_effort.may_append_reasoning_prefix(&empty, Some(&Value::String("none".into())))
        );
        assert!(
            kimi_effort.may_append_reasoning_prefix(&empty, Some(&Value::String("high".into())))
        );

        // Malformed checkpoint template referencing `enable_thinking` fails closed to `Always`
        // even for a default-off parser (`gemma4`).
        let gemma_malformed = legacy_with(
            "gemma4",
            Some("{% generation extra %}{{ enable_thinking }}{% endgeneration %}"),
        );
        assert!(gemma_malformed.may_append_reasoning_prefix(&empty, None));
        assert!(gemma_malformed.may_append_reasoning_prefix(&enable_false, None));

        // `minicpmv-4.5` with `has_enable_thinking_suffix && has_reasoning_parser` always declines
        // even when paired with an internal-thinking (`qwen3`) or default-off (`gemma4`) parser.
        for parser in ["qwen3", "gemma4"] {
            let mut minicpm = LegacyFormatter::new(builtin_template("minicpmv-4.5").unwrap());
            minicpm.configure_reasoning(parser, None);
            assert!(
                minicpm.may_append_reasoning_prefix(&empty, None),
                "minicpmv-4.5 + {parser}"
            );
            let wrapped = ChatFormatter::Legacy(Box::new(minicpm));
            match wrapped.render_request(
                serde_json::json!({"messages": [{"role": "user", "content": "hi"}]}),
                &empty,
            ) {
                Err(TemplateError::NeedsRenderFallback { ref message })
                    if message.contains("legacy reasoning prefix") => {}
                other => panic!("minicpmv-4.5 + {parser}: expected fallback, got {other:?}"),
            }
        }

        // Legacy `!continuing_assistant` bypass on both `render_request` and `render_template`:
        // `chatml` + `deepseek-r1` succeeds on trailing assistant continuation, declines on trailing user.
        let mut r1_legacy = LegacyFormatter::new(builtin_template("chatml").unwrap());
        r1_legacy.configure_reasoning("deepseek-r1", None);
        let r1_fmt = ChatFormatter::Legacy(Box::new(r1_legacy));

        let trailing_asst = serde_json::json!({
            "model": "m",
            "messages": [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "Hel"},
            ],
            "continue_final_message": true,
        });
        let typed_asst: CreateChatCompletionRequest =
            serde_json::from_value(trailing_asst.clone()).unwrap();
        let expected_cont = "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n\
                             <|im_start|>user\nhi<|im_end|>\n\
                             <|im_start|>assistant\nHel<|im_end|>\n";
        assert_eq!(
            r1_fmt
                .render_request(trailing_asst.clone(), &empty)
                .unwrap()
                .0
                .as_str(),
            expected_cont
        );
        assert_eq!(
            r1_fmt
                .render_template(
                    &typed_asst,
                    &crate::render::TemplateArgs::new(&trailing_asst, &empty),
                )
                .unwrap()
                .0
                .as_str(),
            expected_cont
        );

        let trailing_user = serde_json::json!({
            "model": "m",
            "messages": [{"role": "user", "content": "hi"}],
            "continue_final_message": true,
        });
        let typed_user: CreateChatCompletionRequest =
            serde_json::from_value(trailing_user.clone()).unwrap();
        match r1_fmt.render_request(trailing_user.clone(), &empty) {
            Err(TemplateError::NeedsRenderFallback { ref message })
                if message.contains("legacy reasoning prefix") => {}
            other => panic!("r1 trailing user render_request: {other:?}"),
        }
        match r1_fmt.render_template(
            &typed_user,
            &crate::render::TemplateArgs::new(&trailing_user, &empty),
        ) {
            Err(TemplateError::NeedsRenderFallback { ref message })
                if message.contains("legacy reasoning prefix") => {}
            other => panic!("r1 trailing user render_template: {other:?}"),
        }
    }
}
