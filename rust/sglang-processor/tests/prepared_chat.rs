//! The native preparation boundary uses the original renderer and tokenizer once.
#![cfg(all(feature = "render", feature = "tokenizer"))]
use std::sync::Mutex;

use serde_json::json;
use sglang_processor::dynamo_renderer::RenderedPrompt;
use sglang_processor::dynamo_tokenizers::EncodeSegment;
use sglang_processor::{
    ChatFormatter, ChatFormatterOptions, ChatPrepareOptions, DynamoTokenizer, PreparedChat,
    ProcessorError, TemplateError, TextTokenizer, TokenizerBackend, ValidatedChat,
    ValidatedTokenizeChat, select_chat_formatter,
};

#[path = "fixtures/host_parity.rs"]
mod host_parity;

type SegmentCall = (Vec<(String, bool)>, bool);

#[derive(Default)]
struct RecordingTokenizer {
    encode_calls: Mutex<Vec<(String, bool)>>,
    segment_calls: Mutex<Vec<SegmentCall>>,
}

impl RecordingTokenizer {
    fn total_calls(&self) -> usize {
        self.encode_calls.lock().unwrap().len() + self.segment_calls.lock().unwrap().len()
    }
}

impl TextTokenizer for RecordingTokenizer {
    fn encode(&self, text: &str, special: bool) -> Result<Vec<i32>, ProcessorError> {
        self.encode_calls
            .lock()
            .unwrap()
            .push((text.to_owned(), special));
        Ok(if special { vec![1, 42] } else { vec![42] })
    }

    fn bos_token_id(&self) -> Option<i32> {
        Some(1)
    }

    fn encode_segments(
        &self,
        segments: &[EncodeSegment<'_>],
        special: bool,
    ) -> Result<Vec<i32>, ProcessorError> {
        assert!(!segments.is_empty());
        self.segment_calls.lock().unwrap().push((
            segments
                .iter()
                .map(|seg| (seg.text.to_owned(), seg.allow_special))
                .collect(),
            special,
        ));
        Ok(if special { vec![1, 17] } else { vec![17] })
    }
}

#[test]
fn encodes_each_prompt_once_and_reuses_recipe_ids() {
    let tokenizer = RecordingTokenizer::default();
    let req = json!({"messages":[{"role":"user","content":"red"}]});
    assert_eq!(
        ChatFormatter::KimiK3
            .encode_chat_request(&req, &Default::default(), &tokenizer)
            .unwrap(),
        [17]
    );
    assert_eq!(tokenizer.total_calls(), 1);
    let continued = PreparedChat::new(RenderedPrompt::text("prompt".into()), "suffix".into());
    assert_eq!(continued.encode(&tokenizer).unwrap(), [17, 42]);
    assert_eq!(tokenizer.total_calls(), 3);
    assert_eq!(
        *tokenizer.encode_calls.lock().unwrap(),
        vec![("suffix".to_owned(), true)]
    );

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
    assert_eq!(tokenizer.total_calls(), 3);
}

#[test]
fn strict_kimi_decline_never_tokenizes_an_approximation() {
    let tokenizer = RecordingTokenizer::default();
    let req = json!({"messages":[{"role":"user","content":"red"}],"chat_template_kwargs":{"padding":"max_length","max_length":8}});
    assert!(matches!(
        ChatFormatter::KimiK3.encode_chat_request(&req, &Default::default(), &tokenizer),
        Err(TemplateError::NeedsRenderFallback { message })
            if message.contains("Kimi K3 tokenizer arguments")
    ));
    assert_eq!(tokenizer.total_calls(), 0);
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
    let tokenizer = RecordingTokenizer::default();
    let mut defaults = std::collections::HashMap::new();
    defaults.insert("chat_template".to_string(), json!("X"));
    let request = json!({"messages":[{"role":"user","content":[{"type":"text","text":"red"}]}]});
    assert!(matches!(
        formatter.encode_chat_request(&request, &defaults, &tokenizer),
        Err(TemplateError::NeedsRenderFallback { message }) if message.contains("chat_template")
    ));
    assert_eq!(tokenizer.total_calls(), 0);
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
    // On a Jinja formatter, `defaults["chat_template"]` cannot be applied by the
    // compiled checkpoint formatter, so `prepare_chat_compat` declines rather than
    // silently rendering the wrong template; Legacy formatters do not use Jinja
    // `chat_template` kwargs and still accept matching server defaults.
    assert!(matches!(
        formatter.prepare_chat_compat(&typed, &with_default_tpl, &matching_defaults),
        Err(TemplateError::NeedsRenderFallback { ref message })
            if message == "chat_template_kwargs.chat_template"
    ));
    let legacy = sglang_processor::load_chat_formatter(None, None, None, Some("chatml")).unwrap();
    legacy
        .prepare_chat_compat(&typed, &with_default_tpl, &matching_defaults)
        .unwrap();

    // `prepare_chat_compat` enforces `validate_jinja_kwargs` and rejects invalid
    // tool definitions instead of silently dropping them.
    let bad_kwarg = json!({
        "model": "m",
        "messages": [{"role": "user", "content": "red"}],
        "chat_template_kwargs": {"messages": []},
    });
    assert!(matches!(
        formatter.prepare_chat_compat(&typed, &bad_kwarg, &empty),
        Err(TemplateError::Renderer { ref message }) if message == "chat_template_kwargs.messages"
    ));
    let bad_tool = json!({
        "model": "m",
        "messages": [{"role": "user", "content": "red"}],
        "tools": [{"type": null, "function": {"name": "f"}}],
    });
    assert!(matches!(
        formatter.prepare_chat_compat(&typed, &bad_tool, &empty),
        Err(TemplateError::Renderer { ref message }) if message.contains("invalid tool definition")
    ));

    // Native encoders (`KimiK3`, `KimiK31`, `DeepSeekV4`, `DeepSeekV41`) disallow compat fallback.
    for native in [
        ChatFormatter::KimiK3,
        ChatFormatter::KimiK31,
        ChatFormatter::deepseek_v4(false, None).unwrap(),
        ChatFormatter::deepseek_v4(true, None).unwrap(),
    ] {
        assert!(!native.allows_compat_fallback());
        assert!(matches!(
            native.prepare_chat_compat(&typed, &with_default_tpl, &matching_defaults),
            Err(TemplateError::NeedsRenderFallback { ref message })
                if message.contains("compatibility rendering")
        ));
    }

    // Kimi-K3 enforces request validation during rendering, not only on pretokenized chat.
    let bad_kimi_thinking = json!({
        "messages": [{"role": "user", "content": "hi"}],
        "thinking": {"type": "invalid"},
    });
    assert!(matches!(
        ChatFormatter::KimiK3.prepare_chat(&bad_kimi_thinking, &empty),
        Err(TemplateError::Renderer { ref message }) if message.contains("invalid thinking")
    ));
    let bad_kimi_system_tools = json!({
        "messages": [
            {
                "role": "system",
                "content": "be helpful",
                "tools": [{"type": "function", "function": {"name": "f"}}]
            },
            {"role": "user", "content": "hi"},
        ],
    });
    assert!(matches!(
        ChatFormatter::KimiK3.prepare_chat(&bad_kimi_system_tools, &empty),
        Err(TemplateError::Renderer { ref message }) if message.contains("must have no content")
    ));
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
    let tokenizer = RecordingTokenizer::default();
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
    assert_eq!(tokenizer.total_calls(), 0);

    // Allowing unverified regexes succeeds on both `prepare_chat_with` and `encode_chat_request_with`.
    let prepared = formatter
        .prepare_chat_with(&regex_req, &defaults, allow_regex)
        .unwrap();
    assert_eq!(prepared.into_text(), "user:red|match_id");
    let ids = formatter
        .encode_chat_request_with(&regex_req, &defaults, &tokenizer, allow_regex)
        .unwrap();
    assert_eq!(ids, [17]);
    assert_eq!(tokenizer.total_calls(), 1);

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

#[test]
fn deepseek_and_downgraded_hf_prepare_and_explicit_format_boundaries() {
    let defaults = std::collections::HashMap::new();
    let text_req = json!({"model": "m", "messages": [{"role": "user", "content": "red"}]});
    let mm_req = json!({
        "model": "m",
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": "describe"},
                {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}
            ]
        }]
    });

    // `DeepSeekV41(Some)` declines multimodal `/v1/tokenize` when `is_multimodal == true`,
    // rejects images when `is_multimodal == false`, and rejects explicit `add_generation_prompt`.
    let ds_with_tok = ChatFormatter::deepseek_v4(
        true,
        Some(include_str!("fixtures/tiny-chat/tokenizer.json")),
    )
    .unwrap();
    let mm_tok_true =
        ValidatedTokenizeChat::new(mm_req.clone(), &defaults, ChatPrepareOptions::default())
            .unwrap();
    match mm_tok_true.prepare(&ds_with_tok, &defaults, true) {
        Err(TemplateError::NeedsRenderFallback { ref message })
            if message.contains("multimodal DeepSeek tokenization") => {}
        other => panic!("mm_tok_true.prepare(is_multimodal=true): got {other:?}"),
    }
    let mm_tok_false =
        ValidatedTokenizeChat::new(mm_req, &defaults, ChatPrepareOptions::default()).unwrap();
    match mm_tok_false.prepare(&ds_with_tok, &defaults, false) {
        Err(TemplateError::Renderer { ref message })
            if message.contains("image input is not supported") => {}
        other => panic!("mm_tok_false.prepare(is_multimodal=false): got {other:?}"),
    }
    assert!(matches!(
        ds_with_tok.prepare_chat_format(&text_req, &defaults, false, false, Default::default()),
        Err(TemplateError::Renderer { ref message })
            if message.contains("add_generation_prompt is supported only with a Jinja")
    ));

    // `DeepSeekV4(None)` declines `prepare_chat` because it lacks the checkpoint tokenizer.
    let ds_no_tok = ChatFormatter::deepseek_v4(false, None).unwrap();
    assert!(matches!(
        ds_no_tok.prepare_chat(&text_req, &defaults),
        Err(TemplateError::NeedsRenderFallback { ref message })
            if message.contains("DeepSeek prompts without the checkpoint tokenizer")
    ));

    // Downgraded `HuggingFace { jinja: None }` declines `prepare_chat_format` and succeeds on compat.
    let tiny = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/tiny-chat");
    let downgraded = select_chat_formatter(&ChatFormatterOptions {
        tokenizer_path: tiny.into(),
        tool_call_parser: Some("kimi_k3".into()),
        ..Default::default()
    })
    .0
    .unwrap();
    assert!(matches!(
        downgraded.prepare_chat_format(&text_req, &defaults, false, false, Default::default()),
        Err(TemplateError::NeedsRenderFallback { ref message })
            if message.contains("explicit formatting")
    ));
    let typed: sglang_processor::dynamo_protocols::types::CreateChatCompletionRequest =
        serde_json::from_value(text_req.clone()).unwrap();
    let compat = downgraded
        .prepare_chat_format_compat(&typed, &text_req, &defaults, false, false)
        .unwrap();
    assert!(compat.prompt.as_str().contains("red"));
}

#[test]
fn prepared_chat_encode_handles_special_tokens_kimi_chunking_legacy_mm_and_fastokens() {
    let defaults = std::collections::HashMap::new();
    let hf = ChatFormatter::from_tokenizer_config(&json!({
        "chat_template": "{{ messages[0].content }}"
    }))
    .unwrap();

    // 1. `add_special_tokens == true` + non-empty continuation encodes prompt and suffix
    // with `special = true`, stripping the duplicate leading BOS from the suffix.
    let mut with_specials = hf
        .prepare_chat_format(
            &json!({"messages": [{"role": "user", "content": "prompt"}]}),
            &defaults,
            false,
            true,
            Default::default(),
        )
        .unwrap();
    with_specials.continuation = "suffix".into();
    let tok = RecordingTokenizer::default();
    assert_eq!(with_specials.encode(&tok).unwrap(), vec![1, 42, 42]);
    assert_eq!(
        *tok.encode_calls.lock().unwrap(),
        vec![("prompt".to_owned(), true), ("suffix".to_owned(), true)]
    );
    assert!(tok.segment_calls.lock().unwrap().is_empty());

    // 2. Offline `PromptChunking::KimiK3` + non-empty continuation uses `encode_segments`
    // for both prompt (`special = false`) and continuation (`special = true`, BOS stripped).
    let kimi_cont = ChatFormatter::KimiK3
        .prepare_chat(
            &json!({
                "messages": [
                    {"role": "user", "content": "Hi"},
                    {"role": "assistant", "content": "Hel"},
                ],
                "continue_final_message": true,
            }),
            &defaults,
        )
        .unwrap();
    assert_eq!(kimi_cont.continuation, "Hel");
    let kimi_tok = RecordingTokenizer::default();
    assert_eq!(kimi_cont.encode(&kimi_tok).unwrap(), vec![17, 17]);
    assert!(kimi_tok.encode_calls.lock().unwrap().is_empty());
    let seg_calls = kimi_tok.segment_calls.lock().unwrap();
    assert_eq!(seg_calls.len(), 2);
    assert!(!seg_calls[0].1);
    assert!(seg_calls[1].1);
    assert_eq!(seg_calls[1].0, vec![("Hel".to_owned(), true)]);

    // 3. `ValidatedTokenizeChat` on `Legacy` sets `add_special_tokens = !is_multimodal`.
    let legacy = sglang_processor::load_chat_formatter(None, None, None, Some("chatml")).unwrap();
    let req = json!({"messages": [{"role": "user", "content": "hi"}]});
    let tok_text =
        ValidatedTokenizeChat::new(req.clone(), &defaults, ChatPrepareOptions::default()).unwrap();
    let legacy_text = tok_text.prepare(&legacy, &defaults, false).unwrap();
    let rec_text = RecordingTokenizer::default();
    assert_eq!(legacy_text.encode(&rec_text).unwrap(), vec![1, 42]);
    assert_eq!(rec_text.encode_calls.lock().unwrap().len(), 1);
    assert!(rec_text.segment_calls.lock().unwrap().is_empty());

    let tok_mm = ValidatedTokenizeChat::new(req, &defaults, ChatPrepareOptions::default()).unwrap();
    let legacy_mm = tok_mm.prepare(&legacy, &defaults, true).unwrap();
    let rec_mm = RecordingTokenizer::default();
    assert_eq!(legacy_mm.encode(&rec_mm).unwrap(), vec![17]);
    assert!(rec_mm.encode_calls.lock().unwrap().is_empty());
    assert_eq!(rec_mm.segment_calls.lock().unwrap().len(), 1);

    // 4. `ValidatedTokenizeChat::new` checks regex schemas inside `messages[0]["tools"]`
    // and respects `allow_unverified_schema_regex: true`.
    let msg_regex_req = json!({
        "messages": [
            {
                "role": "system",
                "content": "sys",
                "tools": [{
                    "type": "function",
                    "function": {
                        "name": "msg_tool",
                        "parameters": {"type": "string", "pattern": "^[0-9]+$"}
                    }
                }]
            },
            {"role": "user", "content": "hi"},
        ]
    });
    assert!(matches!(
        ValidatedTokenizeChat::new(
            msg_regex_req.clone(),
            &defaults,
            ChatPrepareOptions::default()
        ),
        Err(TemplateError::NeedsRenderFallback { ref message })
            if message == "Tool 0 tool schema regex requires Python validation"
    ));
    let allowed = ValidatedTokenizeChat::new(
        msg_regex_req,
        &defaults,
        ChatPrepareOptions {
            allow_unverified_schema_regex: true,
        },
    )
    .unwrap();
    assert_eq!(
        allowed.prepare(&hf, &defaults, false).unwrap().into_text(),
        "sys"
    );

    // 5. `Fastokens` backend encodes `PreparedChat` identically to `HuggingFace` on `tiny-chat`.
    let fixture = host_parity::fixture("shared-jinja");
    let tiny = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/tiny-chat");
    let tokenizer_path = host_parity::tokenizer_file(&fixture, tiny).unwrap();
    let hf_tok = DynamoTokenizer::load(tokenizer_path.to_str().unwrap(), None).unwrap();
    let fast_tok = DynamoTokenizer::load_with_backend(
        tokenizer_path.to_str().unwrap(),
        None,
        TokenizerBackend::Fastokens,
    )
    .unwrap();
    let mut config = fixture["config"].clone();
    config["chat_template"] = fixture["chat_template"].clone();
    let shared_fmt = ChatFormatter::from_tokenizer_config(&config).unwrap();
    let case = host_parity::case(&fixture, "text_parts_continuation");
    let prepared = shared_fmt
        .prepare_chat(&case["request"], &defaults)
        .unwrap();
    assert_eq!(
        prepared.encode(&fast_tok).unwrap(),
        prepared.encode(&hf_tok).unwrap()
    );
}

#[test]
fn kimi_k3_offline_truncation_and_continuation_with_local_tokenizer() {
    let dir = std::env::temp_dir().join(format!("sglang-kimi-trunc-tok-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&dir);
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::write(
        dir.join("tokenizer.json"),
        json!({
            "version": "1.0",
            "added_tokens": [],
            "pre_tokenizer": {"type": "Whitespace"},
            "model": {
                "type": "WordLevel",
                "unk_token": "[UNK]",
                "vocab": {"[UNK]": 0, "red": 1, "blue": 2, "green": 3, "yellow": 4}
            }
        })
        .to_string(),
    )
    .unwrap();
    let tokenizer = DynamoTokenizer::load(dir.to_str().unwrap(), None).unwrap();
    std::fs::remove_dir_all(&dir).unwrap();
    let defaults = std::collections::HashMap::new();

    let base_req = json!({
        "messages": [
            {"role": "user", "content": "red blue green yellow"},
            {"role": "assistant", "content": "green"},
        ],
        "continue_final_message": true,
    });
    let full_prepared = ChatFormatter::KimiK3
        .prepare_chat(&base_req, &defaults)
        .unwrap();
    assert_eq!(full_prepared.continuation, "green");

    let prompt_only = PreparedChat::new(full_prepared.prompt.clone(), String::new());
    let prompt_ids = prompt_only.encode(&tokenizer).unwrap();
    assert!(
        prompt_ids.len() > 3,
        "expected >3 prompt tokens, got {prompt_ids:?}"
    );
    let full_ids = full_prepared.encode(&tokenizer).unwrap();
    let cont_ids = &full_ids[prompt_ids.len()..];
    assert_eq!(cont_ids, &[3]);

    let mut trunc_req = base_req;
    trunc_req["chat_template_kwargs"] = json!({"truncation": true, "max_length": 3});
    let trunc_prepared = ChatFormatter::KimiK3
        .prepare_chat(&trunc_req, &defaults)
        .unwrap();
    let trunc_ids = trunc_prepared.encode(&tokenizer).unwrap();
    let mut expected = prompt_ids[..3].to_vec();
    expected.extend_from_slice(cont_ids);
    assert_eq!(trunc_ids, expected);
}
