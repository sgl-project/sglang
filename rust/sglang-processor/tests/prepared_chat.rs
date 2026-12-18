//! The native preparation boundary uses the original renderer and tokenizer once.
#![cfg(all(feature = "render", feature = "tokenizer"))]
use std::sync::atomic::{AtomicUsize, Ordering};

use serde_json::json;
use sglang_processor::dynamo_renderer::RenderedPrompt;
use sglang_processor::dynamo_tokenizers::EncodeSegment;
use sglang_processor::{
    ChatFormatter, ChatPrepareOptions, DynamoTokenizer, PreparedChat, ProcessorError,
    TemplateError, TextTokenizer, ValidatedChat, ValidatedTokenizeChat,
};

#[path = "fixtures/host_parity.rs"]
mod host_parity;

#[derive(Default)]
struct CountingTokenizer(AtomicUsize);

impl TextTokenizer for CountingTokenizer {
    fn encode(&self, text: &str, special: bool) -> Result<Vec<i32>, ProcessorError> {
        self.0.fetch_add(1, Ordering::Relaxed);
        assert!(special);
        assert_eq!(text, "suffix");
        Ok(vec![1, 42])
    }

    fn bos_token_id(&self) -> Option<i32> {
        Some(1)
    }

    fn encode_segments(
        &self,
        segments: &[EncodeSegment<'_>],
        special: bool,
    ) -> Result<Vec<i32>, ProcessorError> {
        self.0.fetch_add(1, Ordering::Relaxed);
        assert!(!special);
        assert!(!segments.is_empty());
        Ok(vec![17])
    }
}

#[test]
fn encodes_each_prompt_once_and_reuses_recipe_ids() {
    let tokenizer = CountingTokenizer::default();
    let req = json!({"messages":[{"role":"user","content":"red"}]});
    assert_eq!(
        ChatFormatter::KimiK3
            .encode_chat_request(&req, &Default::default(), &tokenizer)
            .unwrap(),
        [17]
    );
    assert_eq!(tokenizer.0.load(Ordering::Relaxed), 1);
    let continued = PreparedChat::new(RenderedPrompt::text("prompt".into()), "suffix".into());
    assert_eq!(continued.encode(&tokenizer).unwrap(), [17, 42]);
    assert_eq!(tokenizer.0.load(Ordering::Relaxed), 3);

    let native = ChatFormatter::deepseek_v4(
        false,
        Some(include_str!("fixtures/tiny-chat/tokenizer.json")),
    )
    .unwrap();
    let ids = native
        .encode_request(req.clone(), &Default::default())
        .unwrap()
        .unwrap();
    let prepared = native.prepare_chat(&req, &Default::default()).unwrap();
    assert!(!prepared.prompt.as_str().is_empty());
    assert_eq!(
        prepared.encode(&tokenizer).unwrap(),
        ids.into_iter().map(|id| id as i32).collect::<Vec<_>>()
    );
    assert_eq!(tokenizer.0.load(Ordering::Relaxed), 3);
}

#[test]
fn strict_kimi_decline_never_tokenizes_an_approximation() {
    let tokenizer = CountingTokenizer::default();
    let req = json!({"messages":[{"role":"user","content":"red"}],"chat_template_kwargs":{"padding":"max_length","max_length":8}});
    assert!(matches!(
        ChatFormatter::KimiK3.encode_chat_request(&req, &Default::default(), &tokenizer),
        Err(TemplateError::NeedsRenderFallback { message })
            if message.contains("Kimi K3 tokenizer arguments")
    ));
    assert_eq!(tokenizer.0.load(Ordering::Relaxed), 0);
}

#[test]
fn template_load_errors_and_request_fallbacks_remain_distinct() {
    match ChatFormatter::from_tokenizer_config(&json!({"chat_template":"{% if messages %}"})) {
        Err(TemplateError::Renderer { message }) => {
            assert!(
                message.contains("syntax error") || message.contains("unexpected end of input"),
                "expected concrete Jinja syntax error, got: {message}"
            );
        }
        Err(other) => panic!("expected Renderer syntax error, got {other:?}"),
        Ok(_) => panic!("expected Renderer syntax error, got Ok"),
    }
    // Server default chat_template overrides and request fallbacks decline before
    // invoking the tokenizer.
    let formatter = ChatFormatter::from_tokenizer_config(&json!({
        "chat_template":"{{ messages | length }}"
    }))
    .unwrap();
    let tokenizer = CountingTokenizer::default();
    let mut defaults = std::collections::HashMap::new();
    defaults.insert("chat_template".to_string(), json!("X"));
    let request = json!({"messages":[{"role":"user","content":[{"type":"text","text":"red"}]}]});
    assert!(matches!(
        formatter.encode_chat_request(&request, &defaults, &tokenizer),
        Err(TemplateError::NeedsRenderFallback { message }) if message.contains("chat_template")
    ));
    assert_eq!(tokenizer.0.load(Ordering::Relaxed), 0);
}

#[test]
fn validated_chat_and_tokenize_chat_round_trip() {
    let formatter = ChatFormatter::from_tokenizer_config(&json!({
        "chat_template": "{% for m in messages %}{{ m.role }}:{{ m.content }}|{% endfor %}"
    }))
    .unwrap();
    let empty = std::collections::HashMap::new();
    let invalid_user = json!({"messages":[{"role":"USER","content":"red"}]});
    assert!(matches!(
        ValidatedChat::new(invalid_user, &empty, ChatPrepareOptions::default()),
        Err(TemplateError::Renderer { message }) if message.contains("invalid chat message at index 0")
    ));

    let req =
        json!({"messages":[{"role":"SYSTEM","content":"red"},{"role":"user","content":"blue"}]});
    let validated = ValidatedChat::new(req.clone(), &empty, ChatPrepareOptions::default()).unwrap();
    assert_eq!(validated.body(), &req);
    let prepared = validated.prepare(&formatter, &empty).unwrap();
    assert_eq!(prepared.into_text(), "system:red|user:blue|");

    let tok_chat = ValidatedTokenizeChat::new(req, &empty, ChatPrepareOptions::default()).unwrap();
    let prepared = tok_chat.prepare(&formatter, &empty, false).unwrap();
    assert_eq!(prepared.into_text(), "system:red|user:blue|");

    // Matching `defaults["chat_template"]` passes `ValidatedChat`,
    // `ValidatedTokenizeChat`, `validate_pretokenized_chat`, and `prepare_chat_compat`,
    // while an untrusted request `chat_template` is rejected with 400 on every path.
    let matching_defaults =
        std::collections::HashMap::from([("chat_template".into(), json!("SERVER_TPL"))]);
    let with_default_tpl = json!({
        "model": "m",
        "messages": [{"role": "user", "content": "red"}],
        "chat_template_kwargs": {"chat_template": "SERVER_TPL"},
    });
    let typed: sglang_processor::dynamo_protocols::types::CreateChatCompletionRequest =
        serde_json::from_value(with_default_tpl.clone()).unwrap();
    assert!(matches!(
        ValidatedChat::new(with_default_tpl.clone(), &empty, ChatPrepareOptions::default()),
        Err(TemplateError::Renderer { ref message })
            if message == "Request-supplied chat_template is not allowed."
    ));
    assert!(matches!(
        formatter.prepare_chat_compat(&typed, &with_default_tpl, &empty),
        Err(TemplateError::Renderer { ref message })
            if message == "Request-supplied chat_template is not allowed."
    ));
    assert!(matches!(
        ChatFormatter::validate_pretokenized_chat(Some(&formatter), &with_default_tpl, None, &empty),
        Err(TemplateError::Renderer { ref message })
            if message == "Request-supplied chat_template is not allowed."
    ));
    ValidatedChat::new(
        with_default_tpl.clone(),
        &matching_defaults,
        ChatPrepareOptions::default(),
    )
    .unwrap();
    ValidatedTokenizeChat::new(
        with_default_tpl.clone(),
        &matching_defaults,
        ChatPrepareOptions::default(),
    )
    .unwrap();
    ChatFormatter::validate_pretokenized_chat(
        Some(&formatter),
        &with_default_tpl,
        None,
        &matching_defaults,
    )
    .unwrap();
    formatter
        .prepare_chat_compat(&typed, &with_default_tpl, &matching_defaults)
        .unwrap();
}

#[test]
fn jinja_template_declines_tokenization_kwargs_and_non_lossy_models_strip_them() {
    let generic = ChatFormatter::from_tokenizer_config(&json!({
        "chat_template": "{{ messages[0].content }}:{{ max_length | default('unset') }}"
    }))
    .unwrap();
    for key in [
        "truncation",
        "max_length",
        "padding",
        "return_tensors",
        "tokenizer_kwargs",
    ] {
        let req = json!({
            "messages": [{"role": "user", "content": "hi"}],
            "chat_template_kwargs": {key: true}
        });
        assert!(
            matches!(
                generic.prepare_chat(&req, &Default::default()),
                Err(TemplateError::NeedsRenderFallback { message }) if message.contains(key)
            ),
            "chat must decline {key}"
        );
        let tok =
            ValidatedTokenizeChat::new(req, &Default::default(), ChatPrepareOptions::default())
                .unwrap();
        assert!(
            matches!(
                tok.prepare(&generic, &Default::default(), false),
                Err(TemplateError::NeedsRenderFallback { message }) if message.contains(key)
            ),
            "tokenize must decline {key}"
        );
    }

    // Known non-lossy model templates consume tokenization kwargs without exposing them to Jinja.
    let glm53 = ChatFormatter::from_tokenizer_config(&json!({
        "chat_template": "{# [gMASK]<sop> Reasoning Effort: <tool_call> <arg_key> <arg_value> #}{{ messages[0].content }}:{{ max_length | default('unset') }}"
    }))
    .unwrap();
    let req = json!({
        "messages": [{"role": "user", "content": "hi"}],
        "chat_template_kwargs": {"max_length": 4, "padding": true}
    });
    assert_eq!(
        glm53
            .prepare_chat(&req, &Default::default())
            .unwrap()
            .into_text(),
        "hi:unset"
    );
}

#[test]
fn validated_tokenize_prepare_compat_enforces_legacy_model_hooks() {
    let legacy_m3 =
        sglang_processor::load_chat_formatter(None, None, Some("minimax_m3_vl"), Some("chatml"))
            .unwrap();
    let defaults = std::collections::HashMap::new();
    let bad = json!({
        "model": "m",
        "messages": [{"role": "user", "content": "hi"}],
        "thinking": {"type": "bogus"},
    });
    let typed: sglang_processor::dynamo_protocols::types::CreateChatCompletionRequest =
        serde_json::from_value(bad.clone()).unwrap();

    // `prepare_chat_compat` rejects invalid MiniMax-M3 `thinking.type`.
    assert!(matches!(
        legacy_m3.prepare_chat_compat(&typed, &bad, &defaults),
        Err(TemplateError::Renderer { ref message })
            if message.contains("thinking.type must be 'adaptive', 'enabled' or 'disabled'")
    ));

    // `ValidatedTokenizeChat::prepare_compat` must enforce the same model hooks.
    let tok = ValidatedTokenizeChat::new(bad, &defaults, ChatPrepareOptions::default()).unwrap();
    assert!(matches!(
        tok.prepare_compat(&legacy_m3, &typed, &defaults, false),
        Err(TemplateError::Renderer { ref message })
            if message.contains("thinking.type must be 'adaptive', 'enabled' or 'disabled'")
    ));
}

#[test]
fn prepare_and_encode_with_options_and_validated_chat_with_tools() {
    let formatter = ChatFormatter::from_tokenizer_config(&json!({
        "chat_template": "{% for m in messages %}{{ m.role }}:{{ m.content }}|{% endfor %}{% if tools %}{{ tools[0].function.name }}{% endif %}"
    }))
    .unwrap();
    let defaults = std::collections::HashMap::new();
    let regex_req = json!({
        "messages": [{"role": "user", "content": "red"}],
        "tools": [{
            "type": "function",
            "function": {
                "name": "match_id",
                "parameters": {
                    "type": "OBJECT",
                    "properties": {"id": {"type": "string", "pattern": "^[a-z]+$"}}
                }
            }
        }],
    });
    let allow_regex = ChatPrepareOptions {
        allow_unverified_schema_regex: true,
    };

    // Default options decline regex schemas on `prepare_chat_with` and `encode_chat_request_with`.
    let tokenizer = CountingTokenizer::default();
    assert!(matches!(
        formatter.prepare_chat_with(&regex_req, &defaults, ChatPrepareOptions::default()),
        Err(TemplateError::NeedsRenderFallback { ref message })
            if message == "Tool 0 tool schema regex requires Python validation"
    ));
    assert!(matches!(
        formatter.encode_chat_request_with(
            &regex_req,
            &defaults,
            &tokenizer,
            ChatPrepareOptions::default()
        ),
        Err(TemplateError::NeedsRenderFallback { ref message })
            if message == "Tool 0 tool schema regex requires Python validation"
    ));
    assert_eq!(tokenizer.0.load(Ordering::Relaxed), 0);

    // Allowing unverified regexes succeeds on both `prepare_chat_with` and `encode_chat_request_with`.
    let prepared = formatter
        .prepare_chat_with(&regex_req, &defaults, allow_regex)
        .unwrap();
    assert_eq!(prepared.into_text(), "user:red|match_id");
    let ids = formatter
        .encode_chat_request_with(&regex_req, &defaults, &tokenizer, allow_regex)
        .unwrap();
    assert_eq!(ids, [17]);
    assert_eq!(tokenizer.0.load(Ordering::Relaxed), 1);

    // `ValidatedChat::with_tools` validates and returns normalized effective tool dumps.
    let (validated, tools) =
        ValidatedChat::with_tools(regex_req.clone(), &defaults, allow_regex).unwrap();
    assert_eq!(validated.body(), &regex_req);
    assert_eq!(tools.len(), 1);
    assert_eq!(tools[0]["function"]["name"], "match_id");
    assert_eq!(tools[0]["function"]["parameters"]["type"], "object");
    assert_eq!(
        validated
            .prepare(&formatter, &defaults)
            .unwrap()
            .into_text(),
        "user:red|match_id"
    );
}

#[test]
fn validate_pretokenized_chat_enforces_model_and_effort_rules() {
    let defaults = std::collections::HashMap::new();

    // Kimi-K3 rejects non-system message tools and invalid `thinking.type`.
    let bad_kimi_tools = json!({
        "messages": [
            {"role": "assistant", "content": "", "tools": [{"type": "function", "function": {"name": "ping"}}]},
            {"role": "user", "content": "hi"},
        ]
    });
    assert!(matches!(
        ChatFormatter::validate_pretokenized_chat(
            Some(&ChatFormatter::KimiK3),
            &bad_kimi_tools,
            None,
            &defaults,
        ),
        Err(TemplateError::Renderer { ref message })
            if message.contains("only a system or developer message can declare tools")
    ));

    let bad_kimi_thinking = json!({
        "messages": [{"role": "user", "content": "hi"}],
        "thinking": {"type": "bogus"},
    });
    assert!(matches!(
        ChatFormatter::validate_pretokenized_chat(
            Some(&ChatFormatter::KimiK3),
            &bad_kimi_thinking,
            None,
            &defaults,
        ),
        Err(TemplateError::Renderer { ref message }) if message.contains("invalid thinking")
    ));

    // MiniMax-M3 rejects invalid `thinking.type` even with `formatter = None` when `model_type` matches.
    assert!(matches!(
        ChatFormatter::validate_pretokenized_chat(
            None,
            &bad_kimi_thinking,
            Some("minimax_m3_vl"),
            &defaults,
        ),
        Err(TemplateError::Renderer { ref message })
            if message.contains("thinking.type must be 'adaptive', 'enabled' or 'disabled'")
    ));

    // Harmony (`gpt_oss`) rejects `chat_template_kwargs.reasoning_effort == "none"`,
    // while allowing top-level `"none"` and non-`"none"` kwargs effort.
    let gpt_oss = ChatFormatter::from_tokenizer_config_with_type(
        &json!({"chat_template": "{{ reasoning_effort }}"}),
        Some("gpt_oss"),
    )
    .unwrap();
    let kwargs_none = json!({
        "messages": [{"role": "user", "content": "hi"}],
        "chat_template_kwargs": {"reasoning_effort": "none"},
    });
    assert!(matches!(
        ChatFormatter::validate_pretokenized_chat(Some(&gpt_oss), &kwargs_none, None, &defaults),
        Err(TemplateError::Renderer { ref message })
            if message == "Harmony does not support reasoning effort none"
    ));
    assert!(matches!(
        ChatFormatter::validate_pretokenized_chat(None, &kwargs_none, Some("gpt_oss"), &defaults),
        Err(TemplateError::Renderer { ref message })
            if message == "Harmony does not support reasoning effort none"
    ));

    let top_level_none = json!({
        "messages": [{"role": "user", "content": "hi"}],
        "reasoning_effort": "none",
    });
    ChatFormatter::validate_pretokenized_chat(Some(&gpt_oss), &top_level_none, None, &defaults)
        .unwrap();

    // Generic models allow `chat_template_kwargs.reasoning_effort == "none"`.
    let generic = ChatFormatter::from_tokenizer_config(&json!({
        "chat_template": "{{ messages[0].content }}"
    }))
    .unwrap();
    ChatFormatter::validate_pretokenized_chat(
        Some(&generic),
        &kwargs_none,
        Some("llama"),
        &defaults,
    )
    .unwrap();
}

#[test]
fn host_parity_fixture_ids_match_prepared_chat_encode() {
    let fixture = host_parity::fixture("shared-jinja");
    let tiny = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/tiny-chat");
    let tokenizer_path = host_parity::tokenizer_file(&fixture, tiny).unwrap();
    let tokenizer = DynamoTokenizer::load(tokenizer_path.to_str().unwrap(), None).unwrap();
    let mut config = fixture["config"].clone();
    config["chat_template"] = fixture["chat_template"].clone();
    let formatter = ChatFormatter::from_tokenizer_config(&config).unwrap();
    let defaults = std::collections::HashMap::new();

    for name in ["checkpoint_verbatim", "text_parts_continuation"] {
        let case = host_parity::case(&fixture, name);
        let prepared = formatter.prepare_chat(&case["request"], &defaults).unwrap();
        let ids: Vec<u32> = prepared
            .encode(&tokenizer)
            .unwrap()
            .into_iter()
            .map(|id| id as u32)
            .collect();
        host_parity::assert_ids(&ids, case);
    }

    let explicit = host_parity::case(&fixture, "explicit_special_tokens");
    let prepared = formatter
        .prepare_chat_format(
            &explicit["request"],
            &defaults,
            false,
            true,
            Default::default(),
        )
        .unwrap();
    let ids: Vec<u32> = prepared
        .encode(&tokenizer)
        .unwrap()
        .into_iter()
        .map(|id| id as u32)
        .collect();
    host_parity::assert_ids(&ids, explicit);
}
