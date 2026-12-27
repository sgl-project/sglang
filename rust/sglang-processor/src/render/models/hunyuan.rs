//! Hunyuan's effort normalization in `parser/hunyuan_reasoning.py`.

use std::collections::HashMap;

use serde_json::Value;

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
    supports_low_effort: bool,
) -> Result<(), String> {
    let kwargs_effort = kwargs.remove("reasoning_effort");
    let effective = effort
        .as_ref()
        .filter(|value| !value.is_null())
        .or_else(|| kwargs_effort.as_ref().filter(|value| !value.is_null()));
    let normalized = match (effective, effective.and_then(Value::as_str)) {
        (None, _) if kwargs.get("enable_thinking") == Some(&Value::Bool(false)) => "no_think",
        (None, _) | (_, Some("medium" | "high" | "xhigh" | "max")) => "high",
        (_, Some("none" | "no_think")) => "no_think",
        (_, Some("minimal" | "low")) => {
            if supports_low_effort {
                "low"
            } else {
                "high"
            }
        }
        _ => {
            return Err(
                "Hunyuan reasoning_effort must be one of none, minimal, low, medium, high, xhigh, or max"
                    .into(),
            );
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
    fn maps_efforts_enable_thinking_and_rejects_invalid_values() {
        for (input, enable_thinking, supports_low_effort, expected) in [
            (None, None, true, "high"),
            (Some(json!(null)), None, true, "high"),
            (None, Some(json!(false)), true, "no_think"),
            (None, Some(json!(0)), true, "high"),
            (Some(json!("none")), None, true, "no_think"),
            (Some(json!("no_think")), None, true, "no_think"),
            (Some(json!("minimal")), None, true, "low"),
            (Some(json!("low")), None, true, "low"),
            (Some(json!("minimal")), None, false, "high"),
            (Some(json!("low")), None, false, "high"),
            (Some(json!("medium")), None, true, "high"),
            (Some(json!("max")), None, true, "high"),
        ] {
            let mut effort = input;
            let mut kwargs = enable_thinking
                .map(|v| HashMap::from([("enable_thinking".to_owned(), v)]))
                .unwrap_or_default();
            apply(&mut effort, &mut kwargs, supports_low_effort).unwrap();
            assert_eq!(effort, Some(json!(expected)));
            assert!(!kwargs.contains_key("reasoning_effort"));
        }

        for invalid in [json!("ultra"), json!("off"), json!(0.5), json!(true)] {
            let mut effort = Some(invalid.clone());
            let err = apply(&mut effort, &mut HashMap::new(), true).unwrap_err();
            assert!(err.contains("Hunyuan reasoning_effort"), "{invalid}: {err}");
        }
    }

    #[test]
    fn hunyuan_jinja_tokenize_pretokenized_and_legacy_paths() {
        let tpl = "{% set reasoning_mode_token = 'no_think' %}{{ reasoning_effort }}";
        let dir = TempCheckpoint::new(tpl, false);
        let fmt = dir.formatter(Some("HuNyUaN"), None);
        let empty = HashMap::new();

        // Request effort beats kwargs; enable_thinking=false and thinking.type=disabled map to no_think.
        let req = json!({"messages": [{"role": "user", "content": "red"}], "reasoning_effort": "minimal", "chat_template_kwargs": {"reasoning_effort": "ultra"}});
        assert_eq!(fmt.prepare_chat(&req, &empty).unwrap().into_text(), "low");
        assert_eq!(
            ValidatedTokenizeChat::new(req.clone(), &empty, ChatPrepareOptions::default())
                .unwrap()
                .prepare(&fmt, &empty, false)
                .unwrap()
                .into_text(),
            "low"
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
        let defaults = HashMap::from([("reasoning_effort".into(), json!("low"))]);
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
                "low",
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

        // Legacy checkpoint toggle: Hunyuan checkpoint + hunyuan parser declines by default,
        // renders on `none`/`enable_thinking=false`, rejects invalid; non-hunyuan parser suppresses.
        let legacy_dir = TempCheckpoint::new(
            "{% set reasoning_mode_token = 'no_think' %}{{ reasoning_effort }}{{ enable_thinking | default(false) }}",
            true,
        );
        let hunyuan_legacy = legacy_dir.formatter(Some("HUNYUAN"), Some("llama-2"));
        let plain = json!({"messages": [{"role": "user", "content": "red"}]});
        assert!(matches!(
            hunyuan_legacy.prepare_chat(&plain, &empty),
            Err(TemplateError::NeedsRenderFallback { message }) if message.contains("legacy reasoning prefix")
        ));
        assert_eq!(
            hunyuan_legacy
                .prepare_chat(
                    &json!({"messages": [{"role": "user", "content": "red"}], "reasoning_effort": "none"}),
                    &empty
                )
                .unwrap()
                .into_text(),
            "[INST] red [/INST]"
        );
        assert!(matches!(
            hunyuan_legacy.prepare_chat(&json!({"messages": [{"role": "user", "content": "red"}], "reasoning_effort": "ultra"}), &empty),
            Err(TemplateError::Renderer { message }) if message.contains("Hunyuan reasoning_effort")
        ));
        assert_eq!(
            legacy_dir
                .formatter(Some("kimi_k2"), Some("llama-2"))
                .prepare_chat(&plain, &empty)
                .unwrap()
                .into_text(),
            "[INST] red [/INST]"
        );
        // Non-Hunyuan checkpoint + hunyuan parser is off by default without Hunyuan validation.
        let plain_legacy = TempCheckpoint::new("{{ messages[0].content }}", true)
            .formatter(Some("hunyuan"), Some("llama-2"));
        assert_eq!(
            plain_legacy
                .prepare_chat(&plain, &empty)
                .unwrap()
                .into_text(),
            "[INST] red [/INST]"
        );
    }
}
