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
    fn nemotron_template_detection_and_low_effort_injection() {
        assert!(matches_template(
            "{% set truncate_history_thinking = true %}{{ low_effort }}"
        ));
        assert!(!matches_template("{{ low_effort }}"));

        let mut kwargs = HashMap::new();
        apply(Some(&json!("low")), &mut kwargs);
        assert_eq!(kwargs.get("low_effort"), Some(&json!(true)));
        let mut high_kwargs = HashMap::new();
        apply(Some(&json!("high")), &mut high_kwargs);
        assert!(high_kwargs.is_empty());

        let fmt = ChatFormatter::from_tokenizer_config(&json!({
            "chat_template": "{% set truncate_history_thinking = true %}{% if low_effort is defined %}{{ low_effort | tojson }}{% else %}unset{% endif %}"
        }))
        .unwrap();
        let empty = HashMap::new();
        let low = json!({"model": "m", "messages": [{"role": "user", "content": "red"}], "reasoning_effort": "low"});
        assert_eq!(fmt.prepare_chat(&low, &empty).unwrap().into_text(), "true");
        assert_eq!(
            ValidatedTokenizeChat::new(low.clone(), &empty, ChatPrepareOptions::default())
                .unwrap()
                .prepare(&fmt, &empty, false)
                .unwrap()
                .into_text(),
            "true"
        );
        let typed: dynamo_protocols::types::CreateChatCompletionRequest =
            serde_json::from_value(low.clone()).unwrap();
        assert_eq!(
            fmt.prepare_chat_compat(&typed, &low, &empty)
                .unwrap()
                .into_text(),
            "true"
        );
        // Request high overrides low default; kwargs low overrides request high; explicit null is preserved.
        assert_eq!(
            fmt.prepare_chat(
                &json!({"messages": [{"role": "user", "content": "red"}], "reasoning_effort": "high"}),
                &HashMap::from([("reasoning_effort".into(), json!("low"))]),
            )
            .unwrap()
            .into_text(),
            "unset"
        );
        assert_eq!(
            fmt.prepare_chat(
                &json!({"messages": [{"role": "user", "content": "red"}], "reasoning_effort": "high", "chat_template_kwargs": {"reasoning_effort": "low"}}),
                &empty,
            )
            .unwrap()
            .into_text(),
            "true"
        );
        assert_eq!(
            fmt.prepare_chat(
                &json!({"messages": [{"role": "user", "content": "red"}], "reasoning_effort": "low", "chat_template_kwargs": {"low_effort": null}}),
                &empty,
            )
            .unwrap()
            .into_text(),
            "null"
        );
    }
}
