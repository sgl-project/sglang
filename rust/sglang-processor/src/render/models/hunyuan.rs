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
        (_, Some("minimal" | "low")) => "low",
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
    fn maps_all_supported_efforts_and_rejects_invalid_values() {
        for (input, expected) in [
            (None, "high"),
            (Some(json!(null)), "high"),
            (Some(json!("none")), "no_think"),
            (Some(json!("no_think")), "no_think"),
            (Some(json!("minimal")), "low"),
            (Some(json!("low")), "low"),
            (Some(json!("medium")), "high"),
            (Some(json!("high")), "high"),
            (Some(json!("xhigh")), "high"),
            (Some(json!("max")), "high"),
        ] {
            let mut effort = input;
            let mut kwargs = HashMap::new();
            apply(&mut effort, &mut kwargs).unwrap();
            assert_eq!(effort, Some(json!(expected)));
            assert!(!kwargs.contains_key("reasoning_effort"));
        }

        for invalid in [json!("ultra"), json!("off"), json!(0.5), json!(true)] {
            let mut effort = Some(invalid.clone());
            let mut kwargs = HashMap::new();
            let err = apply(&mut effort, &mut kwargs).unwrap_err();
            assert!(
                err.contains("Hunyuan reasoning_effort"),
                "{invalid}: unexpected error: {err}"
            );
        }
    }

    #[test]
    fn enable_thinking_false_without_effort_uses_no_think() {
        let mut effort = None;
        let mut kwargs = HashMap::from([("enable_thinking".to_owned(), json!(false))]);
        apply(&mut effort, &mut kwargs).unwrap();
        assert_eq!(effort, Some(json!("no_think")));

        // An explicit effort still takes precedence over enable_thinking=false.
        let mut effort = Some(json!("low"));
        let mut kwargs = HashMap::from([("enable_thinking".to_owned(), json!(false))]);
        apply(&mut effort, &mut kwargs).unwrap();
        assert_eq!(effort, Some(json!("low")));

        // Request effort takes precedence over kwargs.reasoning_effort.
        let mut effort = Some(json!("minimal"));
        let mut kwargs = HashMap::from([("reasoning_effort".to_owned(), json!("ultra"))]);
        apply(&mut effort, &mut kwargs).unwrap();
        assert_eq!(effort, Some(json!("low")));
        assert!(!kwargs.contains_key("reasoning_effort"));

        // Kwargs effort alone is normalized (and invalid kwargs effort rejected).
        let mut effort = None;
        let mut kwargs = HashMap::from([("reasoning_effort".to_owned(), json!("low"))]);
        apply(&mut effort, &mut kwargs).unwrap();
        assert_eq!(effort, Some(json!("low")));
        assert!(!kwargs.contains_key("reasoning_effort"));

        let mut effort = None;
        let mut kwargs = HashMap::from([("reasoning_effort".to_owned(), json!("ultra"))]);
        let err = apply(&mut effort, &mut kwargs).unwrap_err();
        assert!(
            err.contains("Hunyuan reasoning_effort"),
            "unexpected error: {err}"
        );

        // Only exact `enable_thinking == false` disables thinking; falsy `0` defaults to high.
        let mut effort = None;
        let mut kwargs = HashMap::from([("enable_thinking".to_owned(), json!(0))]);
        apply(&mut effort, &mut kwargs).unwrap();
        assert_eq!(effort, Some(json!("high")));
    }

    #[test]
    fn jinja_chat_tokenize_and_pretokenized_validation_honor_case_insensitive_parser() {
        let dir = TempCheckpoint::new(
            "{% set reasoning_mode_token = 'no_think' %}{{ reasoning_effort }}",
            false,
        );
        let fmt = dir.formatter(Some("HuNyUaN"), None);
        let defaults = HashMap::new();

        // Request effort wins over chat_template_kwargs.reasoning_effort on both chat and tokenize.
        let req = json!({
            "messages": [{"role": "user", "content": "red"}],
            "reasoning_effort": "minimal",
            "chat_template_kwargs": {"reasoning_effort": "ultra"},
        });
        assert_eq!(
            fmt.prepare_chat(&req, &defaults).unwrap().into_text(),
            "low"
        );
        let tok_chat =
            ValidatedTokenizeChat::new(req.clone(), &defaults, ChatPrepareOptions::default())
                .unwrap();
        assert_eq!(
            tok_chat
                .prepare(&fmt, &defaults, false)
                .unwrap()
                .into_text(),
            "low"
        );
        assert_eq!(
            fmt.prepare_chat_format(&req, &defaults, true, false, ChatPrepareOptions::default())
                .unwrap()
                .into_text(),
            "low"
        );

        // `enable_thinking: false` and `thinking: {"type": "disabled"}` map to `"no_think"`,
        // while falsy integer `enable_thinking: 0` falls through to `"high"`.
        let disabled = json!({
            "messages": [{"role": "user", "content": "red"}],
            "chat_template_kwargs": {"enable_thinking": false},
        });
        assert_eq!(
            fmt.prepare_chat(&disabled, &defaults).unwrap().into_text(),
            "no_think"
        );
        let thinking_disabled = json!({
            "messages": [{"role": "user", "content": "red"}],
            "thinking": {"type": "disabled"},
        });
        assert_eq!(
            fmt.prepare_chat(&thinking_disabled, &defaults)
                .unwrap()
                .into_text(),
            "no_think"
        );
        let falsy_zero = json!({
            "messages": [{"role": "user", "content": "red"}],
            "chat_template_kwargs": {"enable_thinking": 0},
        });
        assert_eq!(
            fmt.prepare_chat(&falsy_zero, &defaults)
                .unwrap()
                .into_text(),
            "high"
        );

        // `chat_template_kwargs.reasoning_effort` alone overrides server defaults and validates values.
        let high_defaults = HashMap::from([("reasoning_effort".to_owned(), json!("high"))]);
        let kwargs_low = json!({
            "messages": [{"role": "user", "content": "red"}],
            "chat_template_kwargs": {"reasoning_effort": "low"},
        });
        assert_eq!(
            fmt.prepare_chat(&kwargs_low, &high_defaults)
                .unwrap()
                .into_text(),
            "low"
        );
        let kwargs_invalid = json!({
            "messages": [{"role": "user", "content": "red"}],
            "chat_template_kwargs": {"reasoning_effort": "ultra"},
        });
        assert!(matches!(
            fmt.prepare_chat(&kwargs_invalid, &defaults),
            Err(TemplateError::Renderer { message }) if message.contains("Hunyuan reasoning_effort")
        ));
        let tok_kwargs_invalid =
            ValidatedTokenizeChat::new(kwargs_invalid, &defaults, ChatPrepareOptions::default())
                .unwrap();
        assert!(matches!(
            tok_kwargs_invalid.prepare(&fmt, &defaults, false),
            Err(TemplateError::Renderer { message }) if message.contains("Hunyuan reasoning_effort")
        ));

        // Invalid effort is rejected on chat, tokenize, and pretokenized input_ids.
        let invalid = json!({
            "messages": [{"role": "user", "content": "red"}],
            "reasoning_effort": "ultra",
        });
        assert!(matches!(
            fmt.prepare_chat(&invalid, &defaults),
            Err(TemplateError::Renderer { message }) if message.contains("Hunyuan reasoning_effort")
        ));
        let tok_invalid =
            ValidatedTokenizeChat::new(invalid.clone(), &defaults, ChatPrepareOptions::default())
                .unwrap();
        assert!(matches!(
            tok_invalid.prepare(&fmt, &defaults, false),
            Err(TemplateError::Renderer { message }) if message.contains("Hunyuan reasoning_effort")
        ));
        let mut pretokenized = invalid;
        pretokenized["input_ids"] = json!([1, 2]);
        assert!(matches!(
            ChatFormatter::validate_pretokenized_chat(
                Some(&fmt),
                &pretokenized,
                None,
                &defaults,
            ),
            Err(TemplateError::Renderer { message }) if message.contains("Hunyuan reasoning_effort")
        ));

        // Hunyuan skips Harmony's `chat_template_kwargs.reasoning_effort == "none"` check
        // even when `model_type == "gpt_oss"` (matching `serving_chat.py`).
        let gpt_oss_dir = TempCheckpoint::new(
            "{% set reasoning_mode_token = 'no_think' %}{{ reasoning_effort }}",
            false,
        );
        std::fs::write(
            gpt_oss_dir.0.join("config.json"),
            json!({"model_type": "gpt_oss"}).to_string(),
        )
        .unwrap();
        let gpt_oss_hunyuan = gpt_oss_dir.formatter(Some("hunyuan"), None);
        let kwargs_none = json!({
            "messages": [{"role": "user", "content": "red"}],
            "chat_template_kwargs": {"reasoning_effort": "none"},
        });
        assert_eq!(
            gpt_oss_hunyuan
                .prepare_chat(&kwargs_none, &defaults)
                .unwrap()
                .into_text(),
            "no_think"
        );
    }

    #[test]
    fn legacy_toggle_respects_hunyuan_checkpoint_and_suppression() {
        let dir = TempCheckpoint::new(
            "{% set reasoning_mode_token = 'no_think' %}{{ reasoning_effort }}\
             {{ enable_thinking | default(false) }}",
            true,
        );
        let defaults = HashMap::new();
        let req_default = json!({"messages": [{"role": "user", "content": "red"}]});
        let req_none = json!({
            "messages": [{"role": "user", "content": "red"}],
            "reasoning_effort": "none",
        });
        let req_invalid = json!({
            "messages": [{"role": "user", "content": "red"}],
            "reasoning_effort": "ultra",
        });

        // Hunyuan checkpoint + hunyuan parser: enabled by default, disabled on "none", rejects "ultra".
        let hunyuan_legacy = dir.formatter(Some("HUNYUAN"), Some("llama-2"));
        assert!(matches!(
            hunyuan_legacy.prepare_chat(&req_default, &defaults),
            Err(TemplateError::NeedsRenderFallback { message })
                if message.contains("legacy reasoning prefix")
        ));
        assert_eq!(
            hunyuan_legacy
                .prepare_chat(&req_none, &defaults)
                .unwrap()
                .into_text(),
            "[INST] red [/INST]"
        );
        assert!(matches!(
            hunyuan_legacy.prepare_chat(&req_invalid, &defaults),
            Err(TemplateError::Renderer { message }) if message.contains("Hunyuan reasoning_effort")
        ));
        let req_disable_thinking = json!({
            "messages": [{"role": "user", "content": "red"}],
            "chat_template_kwargs": {"enable_thinking": false},
        });
        assert_eq!(
            hunyuan_legacy
                .prepare_chat(&req_disable_thinking, &defaults)
                .unwrap()
                .into_text(),
            "[INST] red [/INST]"
        );

        // Hunyuan checkpoint + non-hunyuan parser suppresses the generic legacy toggle.
        let kimi_legacy = dir.formatter(Some("kimi_k2"), Some("llama-2"));
        let res = kimi_legacy
            .prepare_chat(&req_default, &defaults)
            .map(crate::render::PreparedChat::into_text);
        assert_eq!(res.ok().as_deref(), Some("[INST] red [/INST]"));

        // Non-Hunyuan checkpoint + hunyuan parser: off by default, accepts "none" without prefix,
        // and does not run Hunyuan effort validation (non-"none" effort declines for legacy prefix).
        let plain_dir = TempCheckpoint::new("{{ messages[0].content }}", true);
        let plain_hunyuan = plain_dir.formatter(Some("hunyuan"), Some("llama-2"));
        assert_eq!(
            plain_hunyuan
                .prepare_chat(&req_default, &defaults)
                .unwrap()
                .into_text(),
            "[INST] red [/INST]"
        );
        assert_eq!(
            plain_hunyuan
                .prepare_chat(&req_none, &defaults)
                .unwrap()
                .into_text(),
            "[INST] red [/INST]"
        );
        assert!(matches!(
            plain_hunyuan.prepare_chat(&req_invalid, &defaults),
            Err(TemplateError::NeedsRenderFallback { message })
                if message.contains("legacy reasoning prefix")
        ));
    }

    #[test]
    fn render_template_preserves_explicit_null_kwargs_effort_over_server_defaults() {
        let dir = TempCheckpoint::new(
            "{% set reasoning_mode_token = 'no_think' %}{{ reasoning_effort }}",
            false,
        );
        let fmt = dir.formatter(Some("hunyuan"), None);
        let defaults = HashMap::from([("reasoning_effort".into(), json!("low"))]);

        // Explicit `chat_template_kwargs.reasoning_effort: null` must block server
        // `defaults["reasoning_effort"]` on both `prepare_chat` and `TemplateArgs::new` + `render_template`.
        let null_kwarg = json!({
            "model": "m",
            "messages": [{"role": "user", "content": "red"}],
            "chat_template_kwargs": {"reasoning_effort": null},
        });
        let expected = fmt
            .prepare_chat(&null_kwarg, &defaults)
            .unwrap()
            .into_text();
        assert_eq!(expected, "high");
        let typed: dynamo_protocols::types::CreateChatCompletionRequest =
            serde_json::from_value(null_kwarg.clone()).unwrap();
        let via_render_template = fmt
            .render_template(
                &typed,
                &crate::render::TemplateArgs::new(&null_kwarg, &defaults),
            )
            .unwrap()
            .0
            .into_text();
        assert_eq!(via_render_template, expected);

        // When top-level `reasoning_effort` is set alongside `kwargs.reasoning_effort: null`,
        // top-level wins instead of server `defaults`.
        let top_with_null_kwarg = json!({
            "model": "m",
            "messages": [{"role": "user", "content": "red"}],
            "reasoning_effort": "none",
            "chat_template_kwargs": {"reasoning_effort": null},
        });
        let expected_none = fmt
            .prepare_chat(&top_with_null_kwarg, &defaults)
            .unwrap()
            .into_text();
        assert_eq!(expected_none, "no_think");
        let typed_none: dynamo_protocols::types::CreateChatCompletionRequest =
            serde_json::from_value(top_with_null_kwarg.clone()).unwrap();
        let via_render_template_none = fmt
            .render_template(
                &typed_none,
                &crate::render::TemplateArgs::new(&top_with_null_kwarg, &defaults),
            )
            .unwrap()
            .0
            .into_text();
        assert_eq!(via_render_template_none, expected_none);

        // When neither request nor kwargs specify effort, server `defaults` backfill on both paths.
        let unset = json!({
            "model": "m",
            "messages": [{"role": "user", "content": "red"}],
        });
        let expected_default = fmt.prepare_chat(&unset, &defaults).unwrap().into_text();
        assert_eq!(expected_default, "low");
        let typed_unset: dynamo_protocols::types::CreateChatCompletionRequest =
            serde_json::from_value(unset.clone()).unwrap();
        let via_render_template_default = fmt
            .render_template(
                &typed_unset,
                &crate::render::TemplateArgs::new(&unset, &defaults),
            )
            .unwrap()
            .0
            .into_text();
        assert_eq!(via_render_template_default, expected_default);
    }
}
