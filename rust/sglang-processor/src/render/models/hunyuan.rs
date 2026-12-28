//! Hunyuan's effort normalization in `parser/hunyuan_reasoning.py`.

use std::collections::HashMap;

use serde_json::Value;

use super::super::RenderError;

pub(in crate::render) fn is_parser(parser: &str) -> bool {
    parser.eq_ignore_ascii_case("hunyuan")
}

pub(in crate::render) fn matches_template(source: &str) -> bool {
    ["reasoning_effort", "reasoning_mode_token", "no_think"]
        .iter()
        .all(|marker| source.contains(marker))
}

pub(in crate::render) fn apply(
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
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicUsize, Ordering};

    use serde_json::json;

    use crate::render::{
        ChatFormatter, ChatFormatterOptions, TemplateError, select_chat_formatter,
    };

    struct TempCheckpoint(PathBuf);

    impl TempCheckpoint {
        fn new(chat_template: &str) -> Self {
            static NEXT: AtomicUsize = AtomicUsize::new(0);
            let seq = NEXT.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir()
                .join(format!("sglang-hunyuan-test-{}-{seq}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            std::fs::write(dir.join("config.json"), "{}").unwrap();
            std::fs::write(
                dir.join("tokenizer_config.json"),
                json!({"chat_template": chat_template}).to_string(),
            )
            .unwrap();
            Self(dir)
        }

        fn formatter(&self, parser: Option<&str>) -> ChatFormatter {
            select_chat_formatter(&ChatFormatterOptions {
                tokenizer_path: self.0.to_string_lossy().into_owned(),
                reasoning_parser: parser.map(str::to_owned),
                ..Default::default()
            })
            .0
            .unwrap()
        }
    }

    impl Drop for TempCheckpoint {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn hunyuan_effort_precedence_null_defaults_and_pretokenized_validation() {
        let dir = TempCheckpoint::new(
            "{% set reasoning_mode_token = 'no_think' %}{{ reasoning_effort }}",
        );
        let fmt = dir.formatter(Some("hunyuan"));
        let empty = HashMap::new();
        let defaults = HashMap::from([("reasoning_effort".into(), json!("none"))]);

        // `enable_thinking: false` maps to `"no_think"` while falsy `0` stays `"high"`,
        // top-level effort beats kwargs, and `kwargs.reasoning_effort: null` blocks defaults.
        for (body, defs, want) in [
            (
                json!({"messages": [{"role": "user", "content": "red"}], "chat_template_kwargs": {"enable_thinking": false}}),
                &empty,
                "no_think",
            ),
            (
                json!({"messages": [{"role": "user", "content": "red"}], "chat_template_kwargs": {"enable_thinking": 0}}),
                &empty,
                "high",
            ),
            (
                json!({"messages": [{"role": "user", "content": "red"}], "reasoning_effort": "medium", "chat_template_kwargs": {"reasoning_effort": "ultra"}}),
                &empty,
                "high",
            ),
            (
                json!({"messages": [{"role": "user", "content": "red"}], "chat_template_kwargs": {"reasoning_effort": null}}),
                &defaults,
                "high",
            ),
            (
                json!({"messages": [{"role": "user", "content": "red"}], "reasoning_effort": "none", "chat_template_kwargs": {"reasoning_effort": null}}),
                &defaults,
                "no_think",
            ),
        ] {
            assert_eq!(
                fmt.prepare_chat(&body, defs).unwrap().into_text(),
                want,
                "{body}"
            );
        }

        // Pretokenized validation enforces Hunyuan effort errors.
        assert!(matches!(
            ChatFormatter::validate_pretokenized_chat(
                Some(&fmt),
                &json!({"messages": [{"role": "user", "content": "red"}], "reasoning_effort": "ultra", "input_ids": [1, 2]}),
                None,
                &empty,
            ),
            Err(TemplateError::Renderer { message }) if message.contains("Hunyuan reasoning_effort")
        ));
    }
}
