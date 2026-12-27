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

    use super::apply;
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
    fn hunyuan_effort_edge_cases_null_defaults_and_gpt_oss_precedence() {
        use super::super::super::RenderError;

        // `enable_thinking: false` maps to `"no_think"` while falsy `0` stays `"high"`,
        // explicit `"no_think"` is accepted, and non-tier values (`"off"`, floats, bools) fail.
        for (input, enable_thinking, expected) in [
            (None, Some(json!(false)), "no_think"),
            (None, Some(json!(0)), "high"),
            (Some(json!("no_think")), None, "no_think"),
        ] {
            let mut effort = input;
            let mut kwargs = enable_thinking
                .map(|v| HashMap::from([("enable_thinking".to_owned(), v)]))
                .unwrap_or_default();
            apply(&mut effort, &mut kwargs).unwrap();
            assert_eq!(effort, Some(json!(expected)));
        }
        for invalid in [json!("off"), json!(0.5), json!(true)] {
            let mut effort = Some(invalid);
            assert!(matches!(
                apply(&mut effort, &mut HashMap::new()),
                Err(RenderError::Failed(ref msg)) if msg.contains("Hunyuan reasoning_effort")
            ));
        }

        let tpl = "{% set reasoning_mode_token = 'no_think' %}{{ reasoning_effort }}";
        let dir = TempCheckpoint::new(tpl);
        let fmt = dir.formatter(Some("HuNyUaN"));
        let empty = HashMap::new();

        // Top-level effort beats invalid kwargs effort; `kwargs.reasoning_effort: null` blocks defaults.
        assert_eq!(
            fmt.prepare_chat(
                &json!({"messages": [{"role": "user", "content": "red"}], "reasoning_effort": "medium", "chat_template_kwargs": {"reasoning_effort": "ultra"}}),
                &empty,
            )
            .unwrap()
            .into_text(),
            "high"
        );
        let defaults = HashMap::from([("reasoning_effort".into(), json!("none"))]);
        for (body, want) in [
            (
                json!({"model": "m", "messages": [{"role": "user", "content": "red"}], "chat_template_kwargs": {"reasoning_effort": null}}),
                "high",
            ),
            (
                json!({"model": "m", "messages": [{"role": "user", "content": "red"}], "reasoning_effort": "none", "chat_template_kwargs": {"reasoning_effort": null}}),
                "no_think",
            ),
            (
                json!({"model": "m", "messages": [{"role": "user", "content": "red"}]}),
                "no_think",
            ),
        ] {
            assert_eq!(
                fmt.prepare_chat(&body, &defaults).unwrap().into_text(),
                want
            );
            let typed: dynamo_protocols::types::CreateChatCompletionRequest =
                serde_json::from_value(body.clone()).unwrap();
            assert_eq!(
                fmt.render_template(&typed, &crate::render::TemplateArgs::new(&body, &defaults))
                    .unwrap()
                    .0
                    .into_text(),
                want
            );
        }

        // Pretokenized validation rejects invalid effort; `gpt_oss` + `hunyuan` skips Harmony none-check.
        assert!(matches!(
            ChatFormatter::validate_pretokenized_chat(
                Some(&fmt),
                &json!({"messages": [{"role": "user", "content": "red"}], "reasoning_effort": "ultra", "input_ids": [1, 2]}),
                None,
                &empty,
            ),
            Err(TemplateError::Renderer { message }) if message.contains("Hunyuan reasoning_effort")
        ));

        let gpt_oss_dir = TempCheckpoint::new(tpl);
        std::fs::write(
            gpt_oss_dir.0.join("config.json"),
            json!({"model_type": "gpt_oss"}).to_string(),
        )
        .unwrap();
        assert_eq!(
            gpt_oss_dir
                .formatter(Some("hunyuan"))
                .prepare_chat(
                    &json!({"messages": [{"role": "user", "content": "red"}], "chat_template_kwargs": {"reasoning_effort": "none"}}),
                    &empty
                )
                .unwrap()
                .into_text(),
            "no_think"
        );
    }
}
