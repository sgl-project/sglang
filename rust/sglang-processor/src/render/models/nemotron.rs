//! Nemotron 3's `effort_kwarg` in `parser/template_detection.py`.

use std::collections::HashMap;

use serde_json::Value;

pub(in crate::render) fn matches_template(source: &str) -> bool {
    source.contains("low_effort") && source.contains("truncate_history_thinking")
}

pub(super) fn apply(effort: Option<&Value>, kwargs: &mut HashMap<String, Value>) {
    if effort.and_then(Value::as_str) == Some("low") {
        kwargs
            .entry("low_effort".into())
            .or_insert(Value::Bool(true));
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use serde_json::json;

    use super::{apply, matches_template};
    use crate::render::{ChatFormatter, ChatPrepareOptions, ValidatedTokenizeChat};

    #[test]
    fn template_detection_and_low_effort_injection() {
        assert!(matches_template(
            "{% set truncate_history_thinking = true %}{{ low_effort }}"
        ));
        assert!(!matches_template("{{ low_effort }}"));
        assert!(!matches_template("{{ truncate_history_thinking }}"));

        let mut kwargs = HashMap::new();
        apply(Some(&json!("low")), &mut kwargs);
        assert_eq!(kwargs.get("low_effort"), Some(&json!(true)));

        // Preserves explicit low_effort=false and low_effort=null (`setdefault` semantics).
        let mut kwargs = HashMap::from([("low_effort".to_owned(), json!(false))]);
        apply(Some(&json!("low")), &mut kwargs);
        assert_eq!(kwargs.get("low_effort"), Some(&json!(false)));

        let mut kwargs = HashMap::from([("low_effort".to_owned(), json!(null))]);
        apply(Some(&json!("low")), &mut kwargs);
        assert_eq!(kwargs.get("low_effort"), Some(&json!(null)));

        // Other efforts leave low_effort unset.
        for effort in [
            None,
            Some(json!("none")),
            Some(json!("minimal")),
            Some(json!("medium")),
            Some(json!("high")),
            Some(json!("max")),
        ] {
            let mut kwargs = HashMap::new();
            apply(effort.as_ref(), &mut kwargs);
            assert!(
                !kwargs.contains_key("low_effort"),
                "unexpected low_effort for {effort:?}"
            );
        }
    }

    #[test]
    fn nemotron_jinja_and_tokenize_paths_set_low_effort_only_on_low() {
        let fmt = ChatFormatter::from_tokenizer_config(&json!({
            "chat_template": "{% set truncate_history_thinking = true %}{{ low_effort | default(false) | tojson }}"
        }))
        .unwrap();
        let defaults = HashMap::new();

        let low =
            json!({"messages": [{"role": "user", "content": "red"}], "reasoning_effort": "low"});
        assert_eq!(
            fmt.prepare_chat(&low, &defaults).unwrap().into_text(),
            "true"
        );
        assert_eq!(
            ValidatedTokenizeChat::new(low.clone(), &defaults, ChatPrepareOptions::default())
                .unwrap()
                .prepare(&fmt, &defaults, false)
                .unwrap()
                .into_text(),
            "true"
        );
        assert_eq!(
            fmt.prepare_chat_format(&low, &defaults, true, false, ChatPrepareOptions::default())
                .unwrap()
                .into_text(),
            "true"
        );

        let typed: dynamo_protocols::types::CreateChatCompletionRequest =
            serde_json::from_value(json!({
                "model": "m",
                "messages": [{"role": "user", "content": "red"}],
                "reasoning_effort": "low"
            }))
            .unwrap();
        assert_eq!(
            fmt.prepare_chat_compat(&typed, &low, &defaults)
                .unwrap()
                .into_text(),
            "true"
        );

        let high_over_default =
            json!({"messages": [{"role": "user", "content": "red"}], "reasoning_effort": "high"});
        let low_default = HashMap::from([("reasoning_effort".to_owned(), json!("low"))]);
        assert_eq!(
            fmt.prepare_chat(&high_over_default, &low_default)
                .unwrap()
                .into_text(),
            "false"
        );

        // `chat_template_kwargs.reasoning_effort` overrides top-level `reasoning_effort`.
        let kwargs_low_over_high = json!({
            "messages": [{"role": "user", "content": "red"}],
            "reasoning_effort": "high",
            "chat_template_kwargs": {"reasoning_effort": "low"},
        });
        assert_eq!(
            fmt.prepare_chat(&kwargs_low_over_high, &defaults)
                .unwrap()
                .into_text(),
            "true"
        );

        // Explicit `low_effort: null` is preserved (`setdefault`) instead of overwritten with `true`.
        let null_check_fmt = ChatFormatter::from_tokenizer_config(&json!({
            "chat_template": "{% set truncate_history_thinking = true %}{% if low_effort is defined %}{{ low_effort | tojson }}{% else %}unset{% endif %}"
        }))
        .unwrap();
        let explicit_null = json!({
            "messages": [{"role": "user", "content": "red"}],
            "reasoning_effort": "low",
            "chat_template_kwargs": {"low_effort": null},
        });
        assert_eq!(
            null_check_fmt
                .prepare_chat(&explicit_null, &defaults)
                .unwrap()
                .into_text(),
            "null"
        );
    }
}
