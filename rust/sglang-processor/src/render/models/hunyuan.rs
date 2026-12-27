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
        ChatFormatter, ChatFormatterOptions, ChatPrepareOptions, TemplateError,
        ValidatedTokenizeChat, select_chat_formatter,
    };

    struct TempCheckpoint(PathBuf);

    impl TempCheckpoint {
        fn new(chat_template: &str, legacy: bool) -> Self {
            static NEXT: AtomicUsize = AtomicUsize::new(0);
            let seq = NEXT.fetch_add(1, Ordering::Relaxed);
            let dir = std::env::temp_dir()
                .join(format!("sglang-hunyuan-test-{}-{seq}", std::process::id()));
            let _ = std::fs::remove_dir_all(&dir);
            std::fs::create_dir_all(&dir).unwrap();
            let config = if legacy {
                json!({"model_type": "llama", "architectures": ["LlamaForCausalLM"]})
            } else {
                json!({})
            };
            std::fs::write(dir.join("config.json"), config.to_string()).unwrap();
            std::fs::write(
                dir.join("tokenizer_config.json"),
                json!({"chat_template": chat_template}).to_string(),
            )
            .unwrap();
            Self(dir)
        }

        fn formatter(&self, parser: Option<&str>, chat_template: Option<&str>) -> ChatFormatter {
            select_chat_formatter(&ChatFormatterOptions {
                tokenizer_path: self.0.to_string_lossy().into_owned(),
                chat_template: chat_template.map(str::to_owned),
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
    fn maps_efforts_enable_thinking_declines_low_and_rejects_invalid_values() {
        use super::super::super::RenderError;

        for (input, enable_thinking, expected) in [
            (None, None, "high"),
            (Some(json!(null)), None, "high"),
            (None, Some(json!(false)), "no_think"),
            (None, Some(json!(0)), "high"),
            (Some(json!("none")), None, "no_think"),
            (Some(json!("no_think")), None, "no_think"),
            (Some(json!("medium")), None, "high"),
            (Some(json!("max")), None, "high"),
        ] {
            let mut effort = input;
            let mut kwargs = enable_thinking
                .map(|v| HashMap::from([("enable_thinking".to_owned(), v)]))
                .unwrap_or_default();
            apply(&mut effort, &mut kwargs).unwrap();
            assert_eq!(effort, Some(json!(expected)));
            assert!(!kwargs.contains_key("reasoning_effort"));
        }

        for low in [json!("minimal"), json!("low")] {
            let mut effort = Some(low.clone());
            assert!(matches!(
                apply(&mut effort, &mut HashMap::new()),
                Err(RenderError::Declined(ref msg)) if msg == "Hunyuan low/minimal effort"
            ));
        }

        for invalid in [json!("ultra"), json!("off"), json!(0.5), json!(true)] {
            let mut effort = Some(invalid.clone());
            assert!(matches!(
                apply(&mut effort, &mut HashMap::new()),
                Err(RenderError::Failed(ref msg)) if msg.contains("Hunyuan reasoning_effort")
            ));
        }
    }

    #[test]
    fn hunyuan_jinja_tokenize_pretokenized_and_legacy_paths() {
        let tpl = "{% set reasoning_mode_token = 'no_think' %}{{ reasoning_effort }}";
        let dir = TempCheckpoint::new(tpl, false);
        let fmt = dir.formatter(Some("HuNyUaN"), None);
        let empty = HashMap::new();

        // Request effort beats kwargs; minimal/low decline cleanly; high/none/disabled render natively.
        let low_req = json!({"messages": [{"role": "user", "content": "red"}], "reasoning_effort": "minimal", "chat_template_kwargs": {"reasoning_effort": "ultra"}});
        assert!(matches!(
            fmt.prepare_chat(&low_req, &empty),
            Err(TemplateError::NeedsRenderFallback { ref message }) if message == "Hunyuan low/minimal effort"
        ));
        assert!(matches!(
            ValidatedTokenizeChat::new(low_req, &empty, ChatPrepareOptions::default())
                .unwrap()
                .prepare(&fmt, &empty, false),
            Err(TemplateError::NeedsRenderFallback { ref message }) if message == "Hunyuan low/minimal effort"
        ));
        let high_req = json!({"messages": [{"role": "user", "content": "red"}], "reasoning_effort": "medium", "chat_template_kwargs": {"reasoning_effort": "ultra"}});
        assert_eq!(
            fmt.prepare_chat(&high_req, &empty).unwrap().into_text(),
            "high"
        );
        assert_eq!(
            ValidatedTokenizeChat::new(high_req, &empty, ChatPrepareOptions::default())
                .unwrap()
                .prepare(&fmt, &empty, false)
                .unwrap()
                .into_text(),
            "high"
        );
        assert_eq!(
            fmt.prepare_chat(
                &json!({"messages": [{"role": "user", "content": "red"}], "thinking": {"type": "disabled"}}),
                &empty
            )
            .unwrap()
            .into_text(),
            "no_think"
        );

        // Explicit `kwargs.reasoning_effort: null` blocks server defaults across chat and render_template.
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

        // Invalid effort fails across chat, tokenize, and pretokenized validation; gpt_oss + hunyuan skips Harmony none-check.
        let mut invalid =
            json!({"messages": [{"role": "user", "content": "red"}], "reasoning_effort": "ultra"});
        assert!(matches!(
            fmt.prepare_chat(&invalid, &empty),
            Err(TemplateError::Renderer { message }) if message.contains("Hunyuan reasoning_effort")
        ));
        invalid["input_ids"] = json!([1, 2]);
        assert!(matches!(
            ChatFormatter::validate_pretokenized_chat(Some(&fmt), &invalid, None, &empty),
            Err(TemplateError::Renderer { message }) if message.contains("Hunyuan reasoning_effort")
        ));

        let gpt_oss_dir = TempCheckpoint::new(tpl, false);
        std::fs::write(
            gpt_oss_dir.0.join("config.json"),
            json!({"model_type": "gpt_oss"}).to_string(),
        )
        .unwrap();
        assert_eq!(
            gpt_oss_dir
                .formatter(Some("hunyuan"), None)
                .prepare_chat(
                    &json!({"messages": [{"role": "user", "content": "red"}], "chat_template_kwargs": {"reasoning_effort": "none"}}),
                    &empty
                )
                .unwrap()
                .into_text(),
            "no_think"
        );

        // Legacy template with any reasoning parser declines cleanly to Python.
        let legacy_dir = TempCheckpoint::new(tpl, true);
        let hunyuan_legacy = legacy_dir.formatter(Some("HUNYUAN"), Some("llama-2"));
        assert!(matches!(
            hunyuan_legacy.prepare_chat(&json!({"messages": [{"role": "user", "content": "red"}]}), &empty),
            Err(TemplateError::NeedsRenderFallback { message }) if message.contains("legacy reasoning prefix")
        ));
    }
}
