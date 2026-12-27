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

    use crate::render::ChatFormatter;

    #[test]
    fn nemotron_compat_injects_low_effort_and_preserves_explicit_null() {
        let fmt = ChatFormatter::from_tokenizer_config(&json!({
            "chat_template": "{% set truncate_history_thinking = true %}{% if low_effort is defined %}{{ low_effort | tojson }}{% else %}unset{% endif %}"
        }))
        .unwrap();
        let empty = HashMap::new();
        let low = json!({"model": "m", "messages": [{"role": "user", "content": "red"}], "reasoning_effort": "low"});
        let typed: dynamo_protocols::types::CreateChatCompletionRequest =
            serde_json::from_value(low.clone()).unwrap();
        assert_eq!(
            fmt.prepare_chat_compat(&typed, &low, &empty)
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
