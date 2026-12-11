//! Thinking-mode defaults read from a Jinja chat template.

use std::collections::HashMap;

use minijinja::machinery::{Token, tokenize};
use serde_json::Value;

mod default_filters;
use self::default_filters::DefaultFilters;
pub(super) use self::default_filters::{
    PreprocessedJinja, for_each_call_expr, for_each_expr_child, for_each_stmt_body,
    for_each_stmt_expr, preprocess_hf_jinja,
};

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) enum ThinkingPolicy {
    #[default]
    Unknown,
    Always,
    TemplateToggle {
        key: &'static str,
        default_enabled: bool,
    },
    NativeToggle {
        default_enabled: bool,
        named_tool_disables: bool,
    },
    ReasoningEffort,
}

impl ThinkingPolicy {
    pub(super) fn apply(
        self,
        args: &mut Option<HashMap<String, Value>>,
        named_tool_choice: bool,
    ) -> Option<bool> {
        match self {
            Self::Unknown => None,
            Self::Always => Some(true),
            Self::TemplateToggle {
                key,
                default_enabled,
            } => {
                let enabled = args
                    .as_ref()
                    .and_then(|args| args.get(key))
                    .and_then(Value::as_bool)
                    .unwrap_or(default_enabled);
                args.get_or_insert_default()
                    .insert(key.to_owned(), Value::Bool(enabled));
                Some(enabled)
            }
            Self::NativeToggle {
                default_enabled,
                named_tool_disables,
            } => {
                let enabled = if named_tool_disables && named_tool_choice {
                    false
                } else {
                    dynamo_renderer::thinking_bool_from_args(args.as_ref())
                        .unwrap_or(default_enabled)
                };
                args.get_or_insert_default()
                    .insert("thinking".to_owned(), Value::Bool(enabled));
                Some(enabled)
            }
            Self::ReasoningEffort => Some(
                args.as_ref()
                    .and_then(|args| args.get("reasoning_effort"))
                    .is_some_and(|effort| effort.as_str() != Some("none")),
            ),
        }
    }
}

#[derive(Debug, Clone, Copy, Default)]
pub struct ThinkingTemplates {
    default: ThinkingPolicy,
    tool_use: Option<ThinkingPolicy>,
}

impl ThinkingTemplates {
    pub(crate) fn native(default_enabled: bool, named_tool_disables: bool) -> Self {
        let policy = ThinkingPolicy::NativeToggle {
            default_enabled,
            named_tool_disables,
        };
        Self {
            default: policy,
            tool_use: Some(policy),
        }
    }

    pub(crate) fn always() -> Self {
        Self {
            default: ThinkingPolicy::Always,
            tool_use: Some(ThinkingPolicy::Always),
        }
    }

    /// The policy a request without tools renders under.
    pub(super) fn default_policy(self) -> ThinkingPolicy {
        self.default
    }

    pub(super) fn for_request(self, tools_enabled: bool) -> ThinkingPolicy {
        if tools_enabled {
            self.tool_use.unwrap_or(self.default)
        } else {
            self.default
        }
    }

    pub(super) fn from_config(config: &Value) -> Self {
        let Some(template) = config.get("chat_template") else {
            return Self::default();
        };
        if let Some(template) = template.as_str() {
            let policy = detect_thinking_policy(template);
            return Self {
                default: policy,
                tool_use: Some(policy),
            };
        }
        let mut policies = Self::default();
        for templates in template.as_array().into_iter().flatten() {
            let Some(templates) = templates.as_object() else {
                continue;
            };
            for (name, template) in templates {
                let Some(template) = template.as_str() else {
                    continue;
                };
                match name.as_str() {
                    "default" => policies.default = detect_thinking_policy(template),
                    "tool_use" => {
                        policies.tool_use = Some(detect_thinking_policy(template));
                    }
                    _ => {}
                }
            }
        }
        policies
    }
}

/// Combined result of Python `parser/template_detection.py::REASONING_MODE_RULES`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct DetectedReasoningMode {
    pub policy: ThinkingPolicy,
    pub effort: super::models::ModelEffort,
}

/// Template rules checked before Hunyuan and before ordinary thinking toggles
/// (`REASONING_MODE_RULES` items 1..=5).
pub(super) fn fixed_checkpoint_policy(source: &str) -> Option<ThinkingPolicy> {
    if always_thinks(source) || super::models::is_glm53(source) {
        Some(ThinkingPolicy::Always)
    } else if source.contains("reasoning_effort") && source.contains("[THINK]") {
        Some(ThinkingPolicy::ReasoningEffort)
    } else {
        None
    }
}

fn always_thinks(template: &str) -> bool {
    ["<ifm|think>", "<ifm|think_fast>", "reasoning_effort"]
        .iter()
        .all(|marker| template.contains(marker))
        || template.contains("<|channel|>")
        || (!template.contains("thinking")
            && template.contains(r"<|im_start|>assistant\n<think>\n"))
}

/// `template_detection.py::_is_qwen4`: Qwen4's tokenizer-compat Jinja template.
fn is_qwen4_template(template: &str) -> bool {
    template.contains("Reasoning effort is set to ")
        && template.contains("preserve_thinking")
        && template.contains("<function=")
        && template.contains("<parameter=")
}

/// Evaluate `parser/template_detection.py::REASONING_MODE_RULES` in exact rule
/// order so thinking-toggle detection and model-effort detection stay in sync.
pub(super) fn detect_reasoning_mode(template: &str) -> DetectedReasoningMode {
    if let Some(policy) = fixed_checkpoint_policy(template) {
        return DetectedReasoningMode {
            policy,
            effort: super::models::ModelEffort::Default,
        };
    }
    if super::models::hunyuan::matches_template(template) {
        return DetectedReasoningMode {
            policy: ThinkingPolicy::Unknown,
            effort: super::models::ModelEffort::Hunyuan,
        };
    }
    if is_qwen4_template(template) {
        return DetectedReasoningMode {
            policy: ThinkingPolicy::TemplateToggle {
                key: "enable_thinking",
                default_enabled: true,
            },
            effort: super::models::ModelEffort::Default,
        };
    }

    let filters = DefaultFilters::parse(template).unwrap_or_default();
    if filters.has("enable_thinking", false) {
        return DetectedReasoningMode {
            policy: ThinkingPolicy::TemplateToggle {
                key: "enable_thinking",
                default_enabled: false,
            },
            effort: super::models::ModelEffort::Default,
        };
    }
    if super::models::nemotron::matches_template(template) {
        return DetectedReasoningMode {
            policy: ThinkingPolicy::TemplateToggle {
                key: "enable_thinking",
                default_enabled: true,
            },
            effort: super::models::ModelEffort::Nemotron,
        };
    }
    let tokens = jinja_code_tokens(template);
    if detect_toggle_default_true(tokens.as_deref(), &filters, "enable_thinking") {
        return DetectedReasoningMode {
            policy: ThinkingPolicy::TemplateToggle {
                key: "enable_thinking",
                default_enabled: true,
            },
            effort: super::models::ModelEffort::Default,
        };
    }
    if filters.has("thinking", false) {
        return DetectedReasoningMode {
            policy: ThinkingPolicy::TemplateToggle {
                key: "thinking",
                default_enabled: false,
            },
            effort: super::models::ModelEffort::Default,
        };
    }
    if detect_toggle_default_true(tokens.as_deref(), &filters, "thinking") {
        return DetectedReasoningMode {
            policy: ThinkingPolicy::TemplateToggle {
                key: "thinking",
                default_enabled: true,
            },
            effort: super::models::ModelEffort::Default,
        };
    }
    DetectedReasoningMode::default()
}

pub(super) fn detect_thinking_policy(template: &str) -> ThinkingPolicy {
    detect_reasoning_mode(template).policy
}

/// `template_detection.py::REASONING_MODE_RULES`: raw checkpoint toggle rules
/// used by the legacy conversation path when inspecting the checkpoint's Jinja
/// template, complementing `detect_reasoning_mode`.
pub(super) fn legacy_template_toggle(template: &str) -> ThinkingPolicy {
    use std::sync::LazyLock;

    if is_qwen4_template(template) {
        return ThinkingPolicy::TemplateToggle {
            key: "enable_thinking",
            default_enabled: true,
        };
    }

    fn default_true_patterns(key: &str) -> regex::RegexSet {
        regex::RegexSet::new([
            format!(r"set\s+{key}\s*=\s*{key}\s+if\s+{key}\s+is\s+defined\s+else\s+(?:true|True)"),
            format!(r"{key}\s+is\s+defined\s+and\s+(?:{key}\s+is\s+false|not\s+{key})"),
            format!(r"{key}\s+is\s+not\s+defined\s+or\s+{key}"),
            format!(r"namespace\([^)]*{key}\s*=\s*true"),
        ])
        .unwrap()
    }

    static ENABLE_ON: LazyLock<regex::RegexSet> =
        LazyLock::new(|| default_true_patterns("enable_thinking"));
    static THINKING_ON: LazyLock<regex::RegexSet> =
        LazyLock::new(|| default_true_patterns("thinking"));
    let filters = DefaultFilters::parse(template);
    let has_filter = |key, enabled| filters.as_ref().is_some_and(|f| f.has(key, enabled));
    for (key, on_patterns) in [
        ("enable_thinking", &*ENABLE_ON),
        ("thinking", &*THINKING_ON),
    ] {
        if has_filter(key, false) {
            return ThinkingPolicy::TemplateToggle {
                key,
                default_enabled: false,
            };
        }
        if (key == "enable_thinking"
            && template.contains("low_effort")
            && template.contains("truncate_history_thinking"))
            || on_patterns.is_match(template)
            || has_filter(key, true)
        {
            return ThinkingPolicy::TemplateToggle {
                key,
                default_enabled: true,
            };
        }
    }
    // Preserve the fallback only for unsupported syntax where a request
    // variable may actually be the target of a default filter.
    static REQUEST_VARIABLE: LazyLock<regex::Regex> =
        LazyLock::new(|| regex::Regex::new(r"\b(?:enable_thinking|thinking)\b").unwrap());
    if filters.is_none() && REQUEST_VARIABLE.is_match(template) {
        return ThinkingPolicy::Always;
    }
    ThinkingPolicy::Unknown
}

fn jinja_code_tokens(template: &str) -> Option<Vec<String>> {
    let mut tokens = Vec::new();
    for token in tokenize(template, false, Default::default(), Default::default()) {
        let (token, _) = token.ok()?;
        let value = match token {
            Token::Ident(value) => value.to_owned(),
            Token::Pipe => "|".to_owned(),
            Token::Assign => "=".to_owned(),
            Token::Comma => ",".to_owned(),
            Token::ParenOpen => "(".to_owned(),
            Token::ParenClose => ")".to_owned(),
            Token::Dot => ".".to_owned(),
            Token::BlockStart | Token::VariableStart => ";".to_owned(),
            Token::BlockEnd | Token::VariableEnd => ";".to_owned(),
            Token::TemplateData(_) | Token::Str(_) | Token::String(_) => continue,
            _ => continue,
        };
        tokens.push(value);
    }
    Some(tokens)
}

fn detect_toggle_default_true(
    tokens: Option<&[String]>,
    filters: &DefaultFilters,
    key: &str,
) -> bool {
    if filters.has(key, true) {
        return true;
    }
    let Some(tokens) = tokens else {
        return false;
    };
    contains_tokens_ci(
        tokens,
        &[
            "set", key, "=", key, "if", key, "is", "defined", "else", "true",
        ],
    ) || contains_tokens_ci(tokens, &[key, "is", "defined", "and", key, "is", "false"])
        || contains_tokens(tokens, &[key, "is", "defined", "and", "not", key])
        || contains_tokens(tokens, &[key, "is", "not", "defined", "or", key])
        || contains_after_ci(tokens, &["namespace", "("], &[key, "=", "true"], Some(")"))
}

fn contains_tokens(tokens: &[String], expected: &[&str]) -> bool {
    tokens.windows(expected.len()).any(|window| {
        window
            .iter()
            .map(String::as_str)
            .eq(expected.iter().copied())
    })
}

fn contains_tokens_ci(tokens: &[String], expected: &[&str]) -> bool {
    tokens.windows(expected.len()).any(|window| {
        window
            .iter()
            .zip(expected.iter())
            .all(|(tok, exp)| tok.eq_ignore_ascii_case(exp))
    })
}

fn contains_after_ci(
    tokens: &[String],
    prefix: &[&str],
    suffix: &[&str],
    stop: Option<&str>,
) -> bool {
    for start in 0..tokens.len().saturating_sub(prefix.len()).saturating_add(1) {
        if !tokens[start..]
            .iter()
            .take(prefix.len())
            .map(String::as_str)
            .eq(prefix.iter().copied())
        {
            continue;
        }
        let remainder = &tokens[start + prefix.len()..];
        let end = stop
            .and_then(|stop| remainder.iter().position(|token| token == stop))
            .unwrap_or(remainder.len());
        if contains_tokens_ci(&remainder[..end], suffix) {
            return true;
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::{ThinkingPolicy, detect_thinking_policy};

    #[test]
    fn thinking_toggle_detection_matches_template_defaults() {
        assert_eq!(
            detect_thinking_policy(
                "{% if not enable_thinking is defined %}{% set enable_thinking = true %}{% endif %}"
            ),
            ThinkingPolicy::TemplateToggle {
                key: "enable_thinking",
                default_enabled: true,
            }
        );
        assert_eq!(
            detect_thinking_policy(
                "{% if not thinking is defined %}{% set thinking = false %}{% endif %}"
            ),
            ThinkingPolicy::TemplateToggle {
                key: "thinking",
                default_enabled: false,
            }
        );
        // Python's `_get_guarded_toggle_default` matches `is not defined`,
        // `not ... is defined`, and `is undefined` with true/false/True/False.
        for (template, key, default_enabled) in [
            (
                "{%- if enable_thinking is not defined -%}{%- set enable_thinking = false -%}{%- endif -%}",
                "enable_thinking",
                false,
            ),
            (
                "{%- if enable_thinking is not defined -%}{%- set enable_thinking = true -%}{%- endif -%}",
                "enable_thinking",
                true,
            ),
            (
                "{%- if not enable_thinking is defined -%}{%- set enable_thinking = False -%}{%- endif -%}",
                "enable_thinking",
                false,
            ),
            (
                "{%- if enable_thinking is undefined -%}{%- set enable_thinking = True -%}{%- endif -%}",
                "enable_thinking",
                true,
            ),
            (
                "{%- if thinking is not defined -%}{%- set thinking = false -%}{%- endif -%}",
                "thinking",
                false,
            ),
            (
                "{%- if thinking is undefined -%}{%- set thinking = true -%}{%- endif -%}",
                "thinking",
                true,
            ),
        ] {
            assert_eq!(
                detect_thinking_policy(template),
                ThinkingPolicy::TemplateToggle {
                    key,
                    default_enabled,
                },
                "{template}"
            );
        }
        // Competing writes, missing assignments, comments, raw blocks, and strings are rejected.
        let guarded = "{%- if enable_thinking is not defined -%}{%- set enable_thinking = false -%}{%- endif -%}";
        for template in [
            "{% if enable_thinking is not defined %}text{% endif %}".to_owned(),
            format!("{guarded}{{% set enable_thinking = true %}}"),
            format!("{{# {guarded} #}}"),
            format!("{{% raw %}}{guarded}{{% endraw %}}"),
            format!("{{{{ '{guarded}' }}}}"),
            "{{ messages }}".to_owned(),
        ] {
            assert_eq!(
                detect_thinking_policy(&template),
                ThinkingPolicy::Unknown,
                "{template}"
            );
        }
    }

    #[test]
    fn thinking_default_filters_match_python_semantics() {
        let cases = [
            ("{{ enable_thinking | d(true) }}", true),
            ("{{ enable_thinking|default(false) }}", false),
            ("{{ enable_thinking | default(true, false) }}", true),
            ("{{ enable_thinking | default(false, true) }}", false),
            (
                "{{ enable_thinking | default(false, boolean=true) }}",
                false,
            ),
            (
                "{% if enable_thinking | default(false) %}x{% endif %}",
                false,
            ),
        ];
        for (template, default_enabled) in cases {
            assert_eq!(
                detect_thinking_policy(template),
                ThinkingPolicy::TemplateToggle {
                    key: "enable_thinking",
                    default_enabled,
                },
                "{template}"
            );
        }
    }

    #[test]
    fn thinking_detection_ignores_non_executable_toggle_text() {
        for template in [
            "{# {{ enable_thinking | default(false) }} #}{{ enable_thinking | default(true) }}",
            "{% raw %}{{ enable_thinking | default(false) }}{% endraw %}{{ enable_thinking | default(true) }}",
            "{{ 'enable_thinking | default(false)' }}{{ enable_thinking | default(true) }}",
            "{{ [enable_thinking] | default(false) }}{{ enable_thinking | default(true) }}",
            "{{ flags[enable_thinking] | default(false) }}{{ enable_thinking | default(true) }}",
            "{{ flags[enable_thinking:] | default(false) }}{{ enable_thinking | default(true) }}",
            "{{ enable_thinking | default('false', false) }}{{ enable_thinking | default(true) }}",
        ] {
            assert_eq!(
                detect_thinking_policy(template),
                ThinkingPolicy::TemplateToggle {
                    key: "enable_thinking",
                    default_enabled: true,
                },
                "{template}"
            );
        }
        assert_eq!(
            detect_thinking_policy("{{ enable_thinking | default(true, true) }}"),
            ThinkingPolicy::Unknown
        );
        assert_eq!(
            detect_thinking_policy("{% if enable_thinking %}think{% endif %}"),
            ThinkingPolicy::Unknown
        );
    }

    /// Only the escaped `\n` of a Jinja string literal forces reasoning, as
    /// Python's `force_reasoning_pattern` regex has it.
    #[test]
    fn forced_think_matches_only_the_escaped_newline() {
        assert_eq!(
            detect_thinking_policy(r"{{ '<|im_start|>assistant\n<think>\n' }}"),
            ThinkingPolicy::Always
        );
        assert_eq!(
            detect_thinking_policy("<|im_start|>assistant\n<think>\n"),
            ThinkingPolicy::Unknown
        );
    }

    #[test]
    fn channel_templates_are_always_on() {
        assert_eq!(
            detect_thinking_policy("<|start|>assistant<|channel|>analysis<|message|>"),
            ThinkingPolicy::Always
        );
    }

    #[test]
    fn detect_reasoning_mode_follows_python_rule_order() {
        use super::{DetectedReasoningMode, detect_reasoning_mode};
        use crate::render::models::ModelEffort;

        // Rule 2/4 (GLM-5.3) wins before Hunyuan even if both markers appear.
        assert_eq!(
            detect_reasoning_mode(
                "{# [gMASK]<sop> Reasoning Effort: <tool_call> <arg_key> <arg_value> \
                 reasoning_effort reasoning_mode_token no_think #}"
            ),
            DetectedReasoningMode {
                policy: ThinkingPolicy::Always,
                effort: ModelEffort::Default,
            }
        );

        // Rule 6 (Hunyuan) wins before generic enable_thinking toggle.
        assert_eq!(
            detect_reasoning_mode(
                "{% set reasoning_mode_token = 'no_think' %}{{ reasoning_effort }}\
                 {{ enable_thinking | default(false) }}"
            ),
            DetectedReasoningMode {
                policy: ThinkingPolicy::Unknown,
                effort: ModelEffort::Hunyuan,
            }
        );

        // Rule 7 (Qwen4) wins before explicit enable_thinking default false.
        assert_eq!(
            detect_reasoning_mode(
                "Reasoning effort is set to high {{ preserve_thinking }} <function=f><parameter=x>\
                 {% if enable_thinking is not defined %}{% set enable_thinking = false %}{% endif %}"
            ),
            DetectedReasoningMode {
                policy: ThinkingPolicy::TemplateToggle {
                    key: "enable_thinking",
                    default_enabled: true,
                },
                effort: ModelEffort::Default,
            }
        );

        // Rule 8 (explicit enable_thinking default false) wins before Rule 9 (Nemotron),
        // including `if enable_thinking is not defined` via AST guarded default detection.
        for guard in [
            "{% if not enable_thinking is defined %}{% set enable_thinking = false %}{% endif %}",
            "{% if enable_thinking is not defined %}{% set enable_thinking = false %}{% endif %}",
            "{% if enable_thinking is undefined %}{% set enable_thinking = False %}{% endif %}",
        ] {
            assert_eq!(
                detect_reasoning_mode(&format!(
                    "{{% set truncate_history_thinking = true %}}{{{{ low_effort }}}}{guard}"
                )),
                DetectedReasoningMode {
                    policy: ThinkingPolicy::TemplateToggle {
                        key: "enable_thinking",
                        default_enabled: false,
                    },
                    effort: ModelEffort::Default,
                },
                "{guard}"
            );
        }

        // Competing writes disqualify Rule 8, so Rule 9 (Nemotron) applies.
        assert_eq!(
            detect_reasoning_mode(
                "{% set truncate_history_thinking = true %}{{ low_effort }}\
                 {% if enable_thinking is not defined %}{% set enable_thinking = false %}{% endif %}\
                 {% set enable_thinking = true %}"
            ),
            DetectedReasoningMode {
                policy: ThinkingPolicy::TemplateToggle {
                    key: "enable_thinking",
                    default_enabled: true,
                },
                effort: ModelEffort::Nemotron,
            }
        );

        // Rule 9 (Nemotron) sets enable_thinking default true + Nemotron effort.
        assert_eq!(
            detect_reasoning_mode("{% set truncate_history_thinking = true %}{{ low_effort }}"),
            DetectedReasoningMode {
                policy: ThinkingPolicy::TemplateToggle {
                    key: "enable_thinking",
                    default_enabled: true,
                },
                effort: ModelEffort::Nemotron,
            }
        );
    }

    #[test]
    fn legacy_template_toggle_respects_default_filter_operands_and_blocks() {
        use super::legacy_template_toggle;

        let toggle_false = ThinkingPolicy::TemplateToggle {
            key: "enable_thinking",
            default_enabled: false,
        };
        assert_eq!(
            legacy_template_toggle("{{ enable_thinking | default(false) }}"),
            toggle_false
        );
        assert_eq!(
            legacy_template_toggle(
                "{% generation %}{{ enable_thinking | default(false) }}{% endgeneration %}"
            ),
            toggle_false
        );
        // Non-bare operands, literal `{% generation %}` inside a string, or
        // unsupported `{% do ... %}` statements do not match `| default(false)`.
        for template in [
            "{{ [enable_thinking] | default(false) }}",
            "{{ flags[enable_thinking] | default(false) }}",
            r#"{{ enable_thinking | default(true, "{% generation %}") }}"#,
            "{% do items.append('x') %}{{ enable_thinking | default(false) }}",
        ] {
            assert_eq!(
                legacy_template_toggle(template),
                ThinkingPolicy::Unknown,
                "{template}"
            );
        }
    }
}
