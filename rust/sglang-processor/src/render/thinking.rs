//! Thinking-mode defaults read from a Jinja chat template.

use std::collections::HashMap;

use serde_json::Value;

mod default_filters;
use self::default_filters::DefaultFilters;
pub(super) use self::default_filters::{PreprocessedJinja, preprocess_hf_jinja};
use super::models::ModelEffort;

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
}

impl ThinkingTemplates {
    pub(crate) fn native(default_enabled: bool, named_tool_disables: bool) -> Self {
        Self {
            default: ThinkingPolicy::NativeToggle {
                default_enabled,
                named_tool_disables,
            },
        }
    }

    pub(crate) fn always() -> Self {
        Self {
            default: ThinkingPolicy::Always,
        }
    }

    /// The policy a request renders under.
    pub(super) fn default_policy(self) -> ThinkingPolicy {
        self.default
    }

    pub(super) fn from_config(config: &Value) -> Self {
        let Some(template) = config.get("chat_template").and_then(Value::as_str) else {
            return Self::default();
        };
        Self {
            default: detect_reasoning_mode(template).policy,
        }
    }
}

/// Template rules checked before Hunyuan and ordinary thinking toggles
/// (`template_detection.py::REASONING_MODE_RULES` items 1..=5).
fn fixed_checkpoint_policy(source: &str) -> Option<ThinkingPolicy> {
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
        // `force_reasoning_pattern` matches the escaped `\n` a Jinja string
        // literal spells, not a newline in the template's own text.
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

/// Templates whose effort/kwargs normalization is owned by Python-side rules
/// that generic `JinjaTemplate` does not yet replicate; decline to fallback.
pub(super) fn needs_unported_jinja_normalizer(template: &str) -> bool {
    is_qwen4_template(template)
        || (template.contains("reasoning_effort") && template.contains("[THINK]"))
}

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(super) struct DetectedReasoningMode {
    pub(super) policy: ThinkingPolicy,
    pub(super) effort: ModelEffort,
}

/// Evaluate `parser/template_detection.py::REASONING_MODE_RULES` in exact rule order.
pub(super) fn detect_reasoning_mode(template: &str) -> DetectedReasoningMode {
    detect_reasoning_mode_inner(template, false)
}

/// Evaluate `REASONING_MODE_RULES` for a legacy conversation checkpoint template
/// in a single pass, including the malformed-AST fail-closed fallback.
pub(super) fn detect_legacy_reasoning_mode(template: &str) -> DetectedReasoningMode {
    detect_reasoning_mode_inner(template, true)
}

fn detect_reasoning_mode_inner(template: &str, legacy_fallback: bool) -> DetectedReasoningMode {
    if let Some(policy) = fixed_checkpoint_policy(template) {
        return DetectedReasoningMode {
            policy,
            effort: ModelEffort::Default,
        };
    }
    if super::models::hunyuan::matches_template(template) {
        return DetectedReasoningMode {
            policy: ThinkingPolicy::Unknown,
            effort: ModelEffort::Hunyuan,
        };
    }
    let filters = DefaultFilters::parse(template);
    if let Some(detected) = detect_toggle_policy(template, filters.as_ref()) {
        return detected;
    }
    // Preserve the fallback only for unsupported syntax where a request
    // variable may actually be the target of a default filter.
    if legacy_fallback
        && filters.is_none()
        && (contains_word(template, "enable_thinking") || contains_word(template, "thinking"))
    {
        return DetectedReasoningMode {
            policy: ThinkingPolicy::Always,
            effort: ModelEffort::Default,
        };
    }
    DetectedReasoningMode::default()
}

/// Shared HF (`detect_reasoning_mode`) and legacy (`detect_legacy_reasoning_mode`)
/// toggle detection (`template_detection.py::REASONING_MODE_RULES` items 7..=12).
fn detect_toggle_policy(
    template: &str,
    filters: Option<&DefaultFilters>,
) -> Option<DetectedReasoningMode> {
    let toggle =
        |key: &'static str, default_enabled: bool, effort: ModelEffort| DetectedReasoningMode {
            policy: ThinkingPolicy::TemplateToggle {
                key,
                default_enabled,
            },
            effort,
        };
    if is_qwen4_template(template) {
        return Some(toggle("enable_thinking", true, ModelEffort::Default));
    }
    if filters.is_some_and(|f| f.has("enable_thinking", false)) {
        return Some(toggle("enable_thinking", false, ModelEffort::Default));
    }
    if super::models::nemotron::matches_template(template) {
        return Some(toggle("enable_thinking", true, ModelEffort::Nemotron));
    }
    if has_raw_toggle_default_true(template, "enable_thinking")
        || filters.is_some_and(|f| f.has("enable_thinking", true))
    {
        return Some(toggle("enable_thinking", true, ModelEffort::Default));
    }
    if filters.is_some_and(|f| f.has("thinking", false)) {
        return Some(toggle("thinking", false, ModelEffort::Default));
    }
    if has_raw_toggle_default_true(template, "thinking")
        || filters.is_some_and(|f| f.has("thinking", true))
    {
        return Some(toggle("thinking", true, ModelEffort::Default));
    }
    None
}

fn contains_word(haystack: &str, word: &str) -> bool {
    let is_word_char = |c: char| c.is_alphanumeric() || c == '_';
    haystack.match_indices(word).any(|(idx, _)| {
        let before_ok = haystack[..idx]
            .chars()
            .next_back()
            .is_none_or(|c| !is_word_char(c));
        let after_ok = haystack[idx + word.len()..]
            .chars()
            .next()
            .is_none_or(|c| !is_word_char(c));
        before_ok && after_ok
    })
}
fn skip_ws(s: &str) -> &str {
    s.trim_start_matches(char::is_whitespace)
}

fn strip_ws1(s: &str) -> Option<&str> {
    let rest = skip_ws(s);
    (rest.len() < s.len()).then_some(rest)
}

fn strip_word_ws1<'a>(s: &'a str, word: &str) -> Option<&'a str> {
    strip_ws1(s.strip_prefix(word)?)
}

fn strip_words_ws1<'a>(mut s: &'a str, words: &[&str]) -> Option<&'a str> {
    for word in words {
        s = strip_word_ws1(s, word)?;
    }
    Some(s)
}

fn starts_with_quoted_hybrid(s: &str) -> bool {
    s.strip_prefix(['\'', '"'])
        .and_then(|s| s.strip_prefix("hybrid"))
        .is_some_and(|s| s.starts_with(['\'', '"']))
}

/// Case-sensitive raw-text regex rules matching `template_detection.py`'s
/// `enable_thinking_default_true` and `thinking_default_true` rules.
fn has_raw_toggle_default_true(template: &str, key: &str) -> bool {
    let allow_hybrid = key == "enable_thinking";

    // `set\s+{key}\s*=\s*{key}\s+if\s+{key}\s+is\s+defined\s+else\s+(?:true|True|['"]hybrid['"])`
    template.match_indices("set").any(|(idx, _)| {
        strip_word_ws1(&template[idx..], "set")
            .and_then(|s| s.strip_prefix(key).map(skip_ws))
            .and_then(|s| s.strip_prefix('=').map(skip_ws))
            .and_then(|s| strip_words_ws1(s, &[key, "if", key, "is", "defined", "else"]))
            .is_some_and(|s| {
                s.starts_with("true")
                    || s.starts_with("True")
                    || (allow_hybrid && starts_with_quoted_hybrid(s))
            })
    })
        // `{key}\s+is\s+defined\s+and\s+(?:{key}\s+is\s+false|not\s+{key})`
        // `{key}\s+is\s+not\s+defined\s+or\s+{key}`
        || template.match_indices(key).any(|(idx, _)| {
            let Some(after_is) = strip_words_ws1(&template[idx..], &[key, "is"]) else {
                return false;
            };
            strip_words_ws1(after_is, &["defined", "and"]).is_some_and(|s| {
                strip_words_ws1(s, &[key, "is"]).is_some_and(|s| s.starts_with("false"))
                    || strip_word_ws1(s, "not").is_some_and(|s| s.starts_with(key))
            }) || strip_words_ws1(after_is, &["not", "defined", "or"])
                .is_some_and(|s| s.starts_with(key))
        })
        // `namespace\([^)]*{key}\s*=\s*true`
        || template.match_indices("namespace(").any(|(idx, _)| {
            let after = &template[idx + "namespace(".len()..];
            let inside = after.split(')').next().unwrap_or(after);
            inside.match_indices(key).any(|(k_idx, _)| {
                skip_ws(&inside[k_idx + key.len()..])
                    .strip_prefix('=')
                    .map(skip_ws)
                    .is_some_and(|s| s.starts_with("true"))
            })
        })
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::{ThinkingPolicy, detect_legacy_reasoning_mode, detect_reasoning_mode};

    #[test]
    fn thinking_toggle_detection_matches_template_defaults() {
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
            (
                "{%- set enable_thinking = false -%}\
                 {%- if enable_thinking is not defined -%}{%- set enable_thinking = true -%}{%- endif -%}\
                 {%- if thinking is not defined -%}{%- set thinking = false -%}{%- endif -%}",
                "thinking",
                false,
            ),
        ] {
            assert_eq!(
                detect_reasoning_mode(template).policy,
                ThinkingPolicy::TemplateToggle {
                    key,
                    default_enabled,
                },
                "{template}"
            );
        }
        // Guarded top-level defaults shadow conflicting `| default(...)` filters.
        for (template, key, default_enabled) in [
            (
                "{% if enable_thinking is not defined %}{% set enable_thinking = true %}{% endif %}{{ enable_thinking | default(false) }}",
                "enable_thinking",
                true,
            ),
            (
                "{% if enable_thinking is not defined %}{% set enable_thinking = false %}{% endif %}{{ enable_thinking | default(true) }}",
                "enable_thinking",
                false,
            ),
            (
                "{% if thinking is not defined %}{% set thinking = true %}{% endif %}{{ thinking | default(false) }}",
                "thinking",
                true,
            ),
        ] {
            assert_eq!(
                detect_reasoning_mode(template).policy,
                ThinkingPolicy::TemplateToggle {
                    key,
                    default_enabled,
                },
                "guarded precedence: {template}"
            );
        }

        // Competing writes (including SetBlock, WithBlock, and tuple unpacking) reject
        // `enable_thinking` while keeping AST parsing valid so `thinking` still resolves.
        let guarded = "{%- if enable_thinking is not defined -%}{%- set enable_thinking = false -%}{%- endif -%}";
        let fallback_thinking = "{{ thinking | default(true) }}";
        for template in [
            format!("{guarded}{{% set enable_thinking %}}x{{% endset %}}{fallback_thinking}"),
            format!(
                "{guarded}{{% with enable_thinking = true %}}{{% endwith %}}{fallback_thinking}"
            ),
            format!("{guarded}{{% set enable_thinking, other = true, false %}}{fallback_thinking}"),
            format!(
                "{guarded}{{% for enable_thinking, other in pairs %}}{{% endfor %}}{fallback_thinking}"
            ),
        ] {
            assert_eq!(
                detect_reasoning_mode(&template).policy,
                ThinkingPolicy::TemplateToggle {
                    key: "thinking",
                    default_enabled: true,
                },
                "competing write rejected without failing AST parse: {template}"
            );
        }

        // Competing writes, malformed/nested/else guards, non-bool constants, comments,
        // raw blocks, and strings are rejected.
        for template in [
            "{% if enable_thinking is not defined %}text{% endif %}".to_owned(),
            "{% if enable_thinking is not defined %}{% set enable_thinking = false %}{% else %}x{% endif %}".to_owned(),
            "{% if enable_thinking is not defined %}{% set enable_thinking = false %}{% elif other %}x{% endif %}".to_owned(),
            "{% if true %}{% if enable_thinking is not defined %}{% set enable_thinking = false %}{% endif %}{% endif %}".to_owned(),
            "{% generation %}{% if enable_thinking is not defined %}{% set enable_thinking = false %}{% endif %}{% endgeneration %}".to_owned(),
            "{% if enable_thinking is defined %}{% set enable_thinking = false %}{% endif %}".to_owned(),
            "{% if not enable_thinking is undefined %}{% set enable_thinking = false %}{% endif %}".to_owned(),
            "{% if enable_thinking is not defined %}{% set enable_thinking = 'yes' %}{% endif %}".to_owned(),
            "{% if enable_thinking is not defined %}{% set enable_thinking = 1 %}{% endif %}".to_owned(),
            format!("{guarded}{{% set enable_thinking = true %}}"),
            format!("{guarded}{{% for enable_thinking in xs %}}{{% endfor %}}"),
            format!("{{# {guarded} #}}"),
            format!("{{% raw %}}{guarded}{{% endraw %}}"),
            format!("{{{{ '{guarded}' }}}}"),
            "{{ messages }}".to_owned(),
        ] {
            assert_eq!(
                detect_reasoning_mode(&template).policy,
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
            ("{{ enable_thinking | default(true, boolean=false) }}", true),
            // Positional `boolean` beats kwarg `boolean`; duplicate kwargs use last-wins.
            (
                "{{ enable_thinking | default(true, false, boolean=true) }}",
                true,
            ),
            (
                "{{ enable_thinking | default(true, boolean=true, boolean=false) }}",
                true,
            ),
            (
                "{% if enable_thinking | default(false) %}x{% endif %}",
                false,
            ),
        ];
        for (template, default_enabled) in cases {
            assert_eq!(
                detect_reasoning_mode(template).policy,
                ThinkingPolicy::TemplateToggle {
                    key: "enable_thinking",
                    default_enabled,
                },
                "{template}"
            );
        }
        // Splat and dynamic `boolean` arguments are skipped cleanly without shadowing valid filters.
        for template in [
            "{{ enable_thinking | default(*args) }}{{ enable_thinking | default(true) }}",
            "{{ enable_thinking | default(false, *args) }}{{ enable_thinking | default(true) }}",
            "{{ enable_thinking | default(false, **kw) }}{{ enable_thinking | default(true) }}",
            "{{ enable_thinking | default(false, flag) }}{{ enable_thinking | default(true) }}",
            "{{ enable_thinking | default(false, boolean=flag) }}{{ enable_thinking | default(true) }}",
        ] {
            assert_eq!(
                detect_reasoning_mode(template).policy,
                ThinkingPolicy::TemplateToggle {
                    key: "enable_thinking",
                    default_enabled: true,
                },
                "ignored filter arg: {template}"
            );
        }
        assert_eq!(
            detect_reasoning_mode(
                "{{ enable_thinking | default(true, boolean=false, boolean=true) }}"
            )
            .policy,
            ThinkingPolicy::Unknown
        );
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
                detect_reasoning_mode(template).policy,
                ThinkingPolicy::TemplateToggle {
                    key: "enable_thinking",
                    default_enabled: true,
                },
                "{template}"
            );
        }
        for template in [
            "{{ enable_thinking | default(true, true) }}",
            "{{ enable_thinking | default(true, boolean=true) }}",
            "{% if enable_thinking %}think{% endif %}",
        ] {
            assert_eq!(
                detect_reasoning_mode(template).policy,
                ThinkingPolicy::Unknown,
                "{template}"
            );
        }
    }

    /// Only the escaped `\n` of a Jinja string literal forces reasoning, as
    /// Python's `force_reasoning_pattern` regex has it.
    #[test]
    fn forced_think_matches_only_the_escaped_newline() {
        assert_eq!(
            detect_reasoning_mode(r"{{ '<|im_start|>assistant\n<think>\n' }}").policy,
            ThinkingPolicy::Always
        );
        assert_eq!(
            detect_reasoning_mode("<|im_start|>assistant\n<think>\n").policy,
            ThinkingPolicy::Unknown
        );
    }

    #[test]
    fn channel_templates_are_always_on() {
        assert_eq!(
            detect_reasoning_mode("<|start|>assistant<|channel|>analysis<|message|>").policy,
            ThinkingPolicy::Always
        );
    }

    #[test]
    fn toggle_regex_is_case_sensitive_and_supports_hybrid() {
        for (template, key) in [
            (
                "{% set enable_thinking = enable_thinking if enable_thinking is defined else true %}",
                "enable_thinking",
            ),
            (
                "{% set enable_thinking = enable_thinking if enable_thinking is defined else True %}",
                "enable_thinking",
            ),
            (
                "{% set enable_thinking = enable_thinking if enable_thinking is defined else 'hybrid' %}",
                "enable_thinking",
            ),
            (
                r#"{% set enable_thinking = enable_thinking if enable_thinking is defined else "hybrid" %}"#,
                "enable_thinking",
            ),
            (
                "{% if enable_thinking is defined and enable_thinking is false %}{% endif %}",
                "enable_thinking",
            ),
            (
                "{% if enable_thinking is defined and not enable_thinking %}{% endif %}",
                "enable_thinking",
            ),
            (
                "{% if enable_thinking is not defined or enable_thinking %}{% endif %}",
                "enable_thinking",
            ),
            (
                "{% set ns = namespace(enable_thinking=true) %}",
                "enable_thinking",
            ),
            (
                "{% set thinking = thinking if thinking is defined else true %}",
                "thinking",
            ),
            (
                "{% set thinking = thinking if thinking is defined else True %}",
                "thinking",
            ),
            (
                "{% if thinking is defined and thinking is false %}{% endif %}",
                "thinking",
            ),
            (
                "{% if thinking is defined and not thinking %}{% endif %}",
                "thinking",
            ),
            (
                "{% if thinking is not defined or thinking %}{% endif %}",
                "thinking",
            ),
            ("{% set ns = namespace(thinking=true) %}", "thinking"),
        ] {
            let expected = ThinkingPolicy::TemplateToggle {
                key,
                default_enabled: true,
            };
            assert_eq!(
                detect_reasoning_mode(template).policy,
                expected,
                "hf: {template}"
            );
            assert_eq!(
                detect_legacy_reasoning_mode(template).policy,
                expected,
                "legacy: {template}"
            );
        }

        // Case-mismatched spellings, `thinking` with `'hybrid'`, and closed
        // `namespace(...)` boundaries must not match.
        for template in [
            "{% set enable_thinking = enable_thinking if enable_thinking is defined else TRUE %}",
            "{% set enable_thinking = enable_thinking if enable_thinking is defined else tRuE %}",
            "{% set enable_thinking = enable_thinking if enable_thinking is defined else 'HYBRID' %}",
            "{% set thinking = thinking if thinking is defined else 'hybrid' %}",
            r#"{% set thinking = thinking if thinking is defined else "hybrid" %}"#,
            "{% if enable_thinking is defined and enable_thinking is False %}{% endif %}",
            "{% if enable_thinking is defined and enable_thinking is FALSE %}{% endif %}",
            "{% if enable_thinking is NOT defined or enable_thinking %}{% endif %}",
            "{% set ns = namespace(enable_thinking=TRUE) %}",
            "{% set ns = namespace(enable_thinking=True) %}",
            "{% set ns = namespace(x=1) %}{% set enable_thinking = true %}",
        ] {
            assert_eq!(
                detect_reasoning_mode(template).policy,
                ThinkingPolicy::Unknown,
                "hf rejected: {template}"
            );
        }
    }

    #[test]
    fn template_toggle_detection_handles_qwen4_and_preprocessed_tags() {
        use super::{DetectedReasoningMode, ModelEffort};
        let toggle_false = ThinkingPolicy::TemplateToggle {
            key: "enable_thinking",
            default_enabled: false,
        };
        let qwen4 = "Reasoning effort is set to high {{ preserve_thinking }} <function=f><parameter=x>\
            {% if enable_thinking is not defined %}{% set enable_thinking = false %}{% endif %}";
        assert_eq!(
            detect_reasoning_mode(qwen4),
            DetectedReasoningMode {
                policy: ThinkingPolicy::TemplateToggle {
                    key: "enable_thinking",
                    default_enabled: true,
                },
                effort: ModelEffort::Default,
            }
        );

        for template in [
            "{{ enable_thinking | default(false) }}",
            "{% generation %}{{ enable_thinking | default(false) }}{% endgeneration %}",
            "{%- generation -%}{{ enable_thinking | default(false) }}{%- endgeneration -%}",
            "{% for m in messages %}{% if m.role == 'x' %}{% break %}{% endif %}{% endfor %}{{ enable_thinking | default(false) }}",
            "{% for m in messages %}{% if m.role == 'x' %}{% continue %}{% endif %}{% endfor %}{{ enable_thinking | default(false) }}",
            "{% for m in messages %}{%- break -%}{%- continue -%}{% endfor %}{{ enable_thinking | default(false) }}",
        ] {
            assert_eq!(
                detect_reasoning_mode(template).policy,
                toggle_false,
                "{template}"
            );
            assert_eq!(
                detect_legacy_reasoning_mode(template).policy,
                toggle_false,
                "{template}"
            );
        }

        // `{% do %}` aborts AST parsing cleanly while raw default-true rules still apply.
        assert_eq!(
            detect_reasoning_mode(
                "{% do items.append('x') %}{% set enable_thinking = enable_thinking if enable_thinking is defined else true %}"
            )
            .policy,
            ThinkingPolicy::TemplateToggle {
                key: "enable_thinking",
                default_enabled: true,
            }
        );

        // Truthy string `boolean` mode collapses the toggle, and unsupported `{% do ... %}`
        // aborts AST parsing cleanly.
        for template in [
            r#"{{ enable_thinking | default(true, "{% generation %}") }}"#,
            "{% do items.append('x') %}{{ enable_thinking | default(false) }}",
        ] {
            assert_eq!(
                detect_reasoning_mode(template).policy,
                ThinkingPolicy::Unknown,
                "hf: {template}"
            );
        }

        // Array chat_template configs carry named templates (`default`, `tool_use`),
        // selected at load time via `from_tokenizer_config_with_options`.
        let array_cfg = json!({
            "chat_template": [
                {"name": "default", "template": "{{ enable_thinking | default(false) }}"},
                {"name": "tool_use", "template": "{{ enable_thinking | default(true) }}"}
            ]
        });
        let default_formatter =
            crate::render::ChatFormatter::from_tokenizer_config(&array_cfg).unwrap();
        let mut no_tools_kwargs = None;
        assert_eq!(
            default_formatter.resolve_thinking(&mut no_tools_kwargs, false, false),
            Some(false)
        );
        assert_eq!(
            no_tools_kwargs
                .as_ref()
                .and_then(|k| k.get("enable_thinking")),
            Some(&json!(false))
        );
        let tool_formatter = crate::render::ChatFormatter::from_tokenizer_config_with_options(
            &array_cfg,
            None,
            Some("tool_use"),
        )
        .unwrap();
        let mut with_tools_kwargs = None;
        assert_eq!(
            tool_formatter.resolve_thinking(&mut with_tools_kwargs, true, false),
            Some(true)
        );
        assert_eq!(
            with_tools_kwargs
                .as_ref()
                .and_then(|k| k.get("enable_thinking")),
            Some(&json!(true))
        );
    }

    #[test]
    fn hunyuan_reasoning_effort_short_circuits_before_toggle_rules() {
        use super::{DetectedReasoningMode, ModelEffort};

        let hunyuan = "{{ reasoning_effort }}{{ reasoning_mode_token }}no_think";
        assert_eq!(
            detect_reasoning_mode(hunyuan),
            DetectedReasoningMode {
                policy: ThinkingPolicy::Unknown,
                effort: ModelEffort::Hunyuan,
            }
        );
        // Rule 6 precedes toggle rules (qwen4, default(false), default(true)).
        for template in [
            format!("{hunyuan}{{{{ enable_thinking | default(false) }}}}"),
            format!("{hunyuan}{{{{ enable_thinking | default(true) }}}}"),
            format!(
                "{hunyuan} Reasoning effort is set to high preserve_thinking <function=f><parameter=x>"
            ),
            format!("{hunyuan} low_effort truncate_history_thinking"),
        ] {
            assert_eq!(
                detect_reasoning_mode(&template),
                DetectedReasoningMode {
                    policy: ThinkingPolicy::Unknown,
                    effort: ModelEffort::Hunyuan,
                },
                "{template}"
            );
        }
        // Rule 5 (mistral) precedes Rule 6 (hunyuan).
        assert_eq!(
            detect_reasoning_mode(&format!("[THINK]{hunyuan}")),
            DetectedReasoningMode {
                policy: ThinkingPolicy::ReasoningEffort,
                effort: ModelEffort::Default,
            }
        );
        // Missing any of the three markers falls through to toggle detection.
        assert_eq!(
            detect_reasoning_mode(
                "{{ reasoning_effort }}{{ reasoning_mode_token }}{{ enable_thinking | default(true) }}"
            ),
            DetectedReasoningMode {
                policy: ThinkingPolicy::TemplateToggle {
                    key: "enable_thinking",
                    default_enabled: true,
                },
                effort: ModelEffort::Default,
            }
        );
    }

    #[test]
    fn nemotron_3_super_low_effort_matches_between_rules_8_and_10() {
        use super::{DetectedReasoningMode, ModelEffort};

        let nemotron = "{{ low_effort }}{{ truncate_history_thinking }}";
        let nemotron_mode = DetectedReasoningMode {
            policy: ThinkingPolicy::TemplateToggle {
                key: "enable_thinking",
                default_enabled: true,
            },
            effort: ModelEffort::Nemotron,
        };
        let enable_false = DetectedReasoningMode {
            policy: ThinkingPolicy::TemplateToggle {
                key: "enable_thinking",
                default_enabled: false,
            },
            effort: ModelEffort::Default,
        };
        assert_eq!(detect_reasoning_mode(nemotron), nemotron_mode);
        // Rule 8 (`explicit_enable_thinking_default_false`) precedes Rule 9,
        // including AST-detected guarded defaults.
        for guard in [
            "{{ enable_thinking | default(false) }}",
            "{% if not enable_thinking is defined %}{% set enable_thinking = false %}{% endif %}",
            "{% if enable_thinking is not defined %}{% set enable_thinking = false %}{% endif %}",
            "{% if enable_thinking is undefined %}{% set enable_thinking = False %}{% endif %}",
        ] {
            assert_eq!(
                detect_reasoning_mode(&format!("{nemotron}{guard}")),
                enable_false,
                "{guard}"
            );
        }
        // Competing writes disqualify Rule 8, so Rule 9 (Nemotron) applies.
        assert_eq!(
            detect_reasoning_mode(&format!(
                "{nemotron}{{% if enable_thinking is not defined %}}{{% set enable_thinking = false %}}{{% endif %}}{{% set enable_thinking = true %}}"
            )),
            nemotron_mode
        );
        // Rule 9 precedes Rule 11 (`explicit_thinking_default_false`).
        assert_eq!(
            detect_reasoning_mode(&format!("{nemotron}{{{{ thinking | default(false) }}}}")),
            nemotron_mode
        );
        // Missing either marker does not match Rule 9.
        assert_eq!(
            detect_reasoning_mode("{{ low_effort }}").policy,
            ThinkingPolicy::Unknown
        );
        assert_eq!(
            detect_reasoning_mode("{{ truncate_history_thinking }}").policy,
            ThinkingPolicy::Unknown
        );
    }

    #[test]
    fn generation_and_with_blocks_require_matching_nesting() {
        let toggle_false = ThinkingPolicy::TemplateToggle {
            key: "enable_thinking",
            default_enabled: false,
        };
        for template in [
            "{% with x = 1 %}{% generation %}{{ enable_thinking | default(false) }}{% endgeneration %}{% endwith %}",
            "{% generation %}{% with x = 1 %}{{ enable_thinking | default(false) }}{% endwith %}{% endgeneration %}",
            "{% raw %}{% generation %}{% endwith %}{% endraw %}{{ enable_thinking | default(false) }}",
        ] {
            assert_eq!(
                detect_reasoning_mode(template).policy,
                toggle_false,
                "{template}"
            );
        }
        for template in [
            "{% generation %}{{ enable_thinking | default(false) }}{% endwith %}",
            "{% with x = 1 %}{{ enable_thinking | default(false) }}{% endgeneration %}",
            "{% with x = 1 %}{% generation %}{{ enable_thinking | default(false) }}{% endwith %}{% endgeneration %}",
            "{% generation %}{% with x = 1 %}{{ enable_thinking | default(false) }}{% endgeneration %}{% endwith %}",
            "{% generation %}{{ enable_thinking | default(false) }}",
            "{% endgeneration %}{{ enable_thinking | default(false) }}",
        ] {
            assert_eq!(
                detect_reasoning_mode(template).policy,
                ThinkingPolicy::Unknown,
                "{template}"
            );
        }
    }

    #[test]
    fn fixed_checkpoint_policies_match_k2_v3_mistral_glm53_and_force_suppression() {
        assert_eq!(
            detect_reasoning_mode("<ifm|think><ifm|think_fast>{{ reasoning_effort }}").policy,
            ThinkingPolicy::Always
        );
        assert_eq!(
            detect_reasoning_mode("<ifm|think>{{ reasoning_effort }}").policy,
            ThinkingPolicy::Unknown
        );

        assert_eq!(
            detect_reasoning_mode("[THINK]{{ reasoning_effort }}").policy,
            ThinkingPolicy::ReasoningEffort
        );
        assert_eq!(
            detect_reasoning_mode("{{ reasoning_effort }}").policy,
            ThinkingPolicy::Unknown
        );

        let glm53 = "[gMASK]<sop>Reasoning Effort:<tool_call><arg_key><arg_value>";
        assert_eq!(detect_reasoning_mode(glm53).policy, ThinkingPolicy::Always);
        // `is_glm53` is suppressed when `enable_thinking` is present, falling through to toggles.
        assert_eq!(
            detect_reasoning_mode(&format!(
                "{glm53}{{{{ enable_thinking | default(false) }}}}"
            ))
            .policy,
            ThinkingPolicy::TemplateToggle {
                key: "enable_thinking",
                default_enabled: false,
            }
        );

        // `force_reasoning_pattern` is suppressed when `thinking` or `enable_thinking` appears.
        for suppressed in [
            r"{{ '<|im_start|>assistant\n<think>\n' }}{% if thinking %}x{% endif %}",
            r"{{ '<|im_start|>assistant\n<think>\n' }}{% if enable_thinking %}x{% endif %}",
        ] {
            assert_eq!(
                detect_reasoning_mode(suppressed).policy,
                ThinkingPolicy::Unknown,
                "{suppressed}"
            );
        }
    }

    #[test]
    fn ast_rejects_malformed_jinja_and_uppercase_boolean_identifiers() {
        for template in [
            "{% if true %}{{ enable_thinking | default(false) }}",
            "{{ enable_thinking | default(false)",
            "{% generation extra %}{{ enable_thinking | default(false) }}{% endgeneration %}",
            "{% break extra %}{{ enable_thinking | default(false) }}",
            "{% continue extra %}{{ enable_thinking | default(false) }}",
            "{{ enable_thinking | default(TRUE) }}",
            "{{ enable_thinking | default(FALSE) }}",
            "{% if enable_thinking is not defined %}{% set enable_thinking = TRUE %}{% endif %}",
            "{% if enable_thinking is not defined %}{% set enable_thinking = FALSE %}{% endif %}",
        ] {
            assert_eq!(
                detect_reasoning_mode(template).policy,
                ThinkingPolicy::Unknown,
                "{template}"
            );
        }
    }

    #[test]
    fn non_ascii_utf8_preserves_tag_slicing_and_raw_regex_detection() {
        let prefix = "alpha\u{00e9} \u{2014} \u{03a9} \u{25c1}think\u{25b7} \u{1f680} ";
        assert_eq!(
            detect_reasoning_mode(&format!(
                "{prefix}{{% generation %}}{prefix}{{{{ enable_thinking | default(false) }}}}{{% endgeneration %}}"
            ))
            .policy,
            ThinkingPolicy::TemplateToggle {
                key: "enable_thinking",
                default_enabled: false,
            }
        );
        assert_eq!(
            detect_reasoning_mode(&format!(
                "{prefix}{{% for m in messages %}}{{% continue %}}{{% endfor %}}{{{{ enable_thinking | default(true) }}}}"
            ))
            .policy,
            ThinkingPolicy::TemplateToggle {
                key: "enable_thinking",
                default_enabled: true,
            }
        );
        assert_eq!(
            detect_reasoning_mode(&format!(
                r#"{prefix}{{% set enable_thinking = enable_thinking if enable_thinking is defined else "hybrid" %}}"#
            ))
            .policy,
            ThinkingPolicy::TemplateToggle {
                key: "enable_thinking",
                default_enabled: true,
            }
        );
    }

    #[test]
    fn legacy_template_toggle_distinguishes_do_tags_from_malformed_block_tags() {
        let legacy_policy = |template| detect_legacy_reasoning_mode(template).policy;

        // `{% do %}` returns `PreprocessedJinja::DoTag` (matching Python's omitted `do`
        // extension) without tripping the malformed-AST fail-closed fallback.
        assert_eq!(
            legacy_policy("{% do items.append('x') %}{{ enable_thinking }}"),
            ThinkingPolicy::Unknown
        );

        // Malformed rewritten block tags (`generation`, `break`, `continue`) and
        // unclosed `generation` blocks must return `None` -> fail closed (`Always`)
        // when `enable_thinking` or `thinking` appears as a whole word.
        for malformed in [
            "{% generation extra %}{{ enable_thinking }}{% endgeneration %}",
            "{% break extra %}{{ enable_thinking }}",
            "{% continue extra %}{{ thinking }}",
            "{% generation %}{{ enable_thinking }}",
            "{% if unclosed %}{{ thinking }}",
        ] {
            assert_eq!(
                legacy_policy(malformed),
                ThinkingPolicy::Always,
                "{malformed}"
            );
        }

        // Substring matches (`enable_thinking_flag`, `rethinking`) do not count as whole words.
        assert_eq!(
            legacy_policy(
                "{% generation extra %}{{ enable_thinking_flag }} rethinking{% endgeneration %}"
            ),
            ThinkingPolicy::Unknown
        );

        // Valid templates return their parsed toggle policies.
        assert_eq!(
            legacy_policy("{{ enable_thinking | default(false) }}"),
            ThinkingPolicy::TemplateToggle {
                key: "enable_thinking",
                default_enabled: false,
            }
        );
        assert_eq!(
            legacy_policy("{{ thinking | default(true) }}"),
            ThinkingPolicy::TemplateToggle {
                key: "thinking",
                default_enabled: true,
            }
        );
    }
}
