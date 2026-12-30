//! Hunyuan's effort normalization in `parser/hunyuan_reasoning.py`.

use std::collections::HashMap;

use serde_json::Value;

use super::super::RenderError;

pub(super) fn is_parser(parser: &str) -> bool {
    parser.eq_ignore_ascii_case("hunyuan")
}

pub(in crate::render) fn matches_template(source: &str) -> bool {
    ["reasoning_effort", "reasoning_mode_token", "no_think"]
        .iter()
        .all(|marker| source.contains(marker))
}

pub(super) fn apply(
    effort: &mut Option<Value>,
    kwargs: &mut HashMap<String, Value>,
) -> Result<(), RenderError> {
    let kwargs_effort = kwargs.remove("reasoning_effort");
    let effective = effort
        .as_ref()
        .filter(|value| !value.is_null())
        .or_else(|| kwargs_effort.as_ref().filter(|value| !value.is_null()));
    let normalized = match (effective, effective.and_then(Value::as_str)) {
        (None, _) if kwargs.get("enable_thinking") == Some(&Value::Bool(false)) => "no_think",
        (None, _) | (_, Some("medium" | "high" | "xhigh" | "max")) => "high",
        (_, Some("none" | "no_think")) => "no_think",
        // Hy3 maps `minimal`/`low` -> `"low"` while Hy4.1-flash maps them -> `"high"`.
        // Decline to Python instead of statically analyzing template ASTs to distinguish them.
        (_, Some("minimal" | "low")) => {
            return Err(RenderError::Declined("Hunyuan low/minimal effort".into()));
        }
        _ => {
            return Err(RenderError::Failed(
                "Hunyuan reasoning_effort must be one of none, minimal, low, medium, high, xhigh, or max"
                    .into(),
            ));
        }
    };
    *effort = Some(normalized.into());
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use serde_json::json;

    use crate::render::{ChatFormatter, TemplateError};

    #[test]
    fn hunyuan_effort_precedence_null_defaults_and_pretokenized_validation() {
        let mut fmt = ChatFormatter::from_tokenizer_config(&json!({
            "chat_template": "{% set reasoning_mode_token = 'no_think' %}{{ reasoning_effort }}"
        }))
        .unwrap();
        if let ChatFormatter::HuggingFace { model_hooks, .. } = &mut fmt {
            model_hooks.configure_template_parser(Some("hunyuan"));
        }
        let empty = HashMap::new();
        let defaults = HashMap::from([("reasoning_effort".into(), json!("none"))]);
        let high_defaults = HashMap::from([("reasoning_effort".into(), json!("high"))]);

        let req = |extra: serde_json::Value| {
            let mut body = json!({"messages": [{"role": "user", "content": "red"}]});
            body.as_object_mut()
                .unwrap()
                .extend(extra.as_object().unwrap().clone());
            body
        };
        for (body, defs, want) in [
            (
                req(json!({"chat_template_kwargs": {"enable_thinking": false}})),
                &empty,
                "no_think",
            ),
            (
                req(json!({"chat_template_kwargs": {"enable_thinking": 0}})),
                &empty,
                "high",
            ),
            (
                req(
                    json!({"reasoning_effort": "medium", "chat_template_kwargs": {"reasoning_effort": "ultra"}}),
                ),
                &empty,
                "high",
            ),
            (
                req(json!({"chat_template_kwargs": {"reasoning_effort": null}})),
                &defaults,
                "high",
            ),
            (
                req(
                    json!({"reasoning_effort": "none", "chat_template_kwargs": {"reasoning_effort": null}}),
                ),
                &high_defaults,
                "no_think",
            ),
        ] {
            assert_eq!(
                fmt.prepare_chat(&body, defs).unwrap().into_text(),
                want,
                "{body}"
            );
        }

        // Pretokenized validation accepts valid `low` (render-only decline) and rejects `ultra`.
        ChatFormatter::validate_pretokenized_chat(
            Some(&fmt),
            &req(json!({"reasoning_effort": "low", "input_ids": [1, 2]})),
            None,
            &empty,
        )
        .unwrap();
        assert!(matches!(
            ChatFormatter::validate_pretokenized_chat(
                Some(&fmt),
                &req(json!({"reasoning_effort": "ultra", "input_ids": [1, 2]})),
                None,
                &empty,
            ),
            Err(TemplateError::Renderer { message }) if message.contains("Hunyuan reasoning_effort")
        ));
    }
}
