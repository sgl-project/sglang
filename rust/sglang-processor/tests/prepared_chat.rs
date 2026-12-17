//! The native preparation boundary uses the original renderer and tokenizer once.
#![cfg(all(feature = "render", feature = "tokenizer"))]
use std::sync::atomic::{AtomicUsize, Ordering};

use serde_json::json;
use sglang_processor::dynamo_renderer::RenderedPrompt;
use sglang_processor::dynamo_tokenizers::EncodeSegment;
use sglang_processor::{
    ChatFormatter, ChatPrepareOptions, PreparedChat, ProcessorError, TemplateError, TextTokenizer,
    ValidatedChat, ValidatedTokenizeChat,
};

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
    let invalid_user = json!({"messages":[{"role":"USER","content":"red"}]});
    assert!(matches!(
        ValidatedChat::new(invalid_user, ChatPrepareOptions::default()),
        Err(TemplateError::Renderer { message }) if message.contains("invalid chat message at index 0")
    ));

    let req =
        json!({"messages":[{"role":"SYSTEM","content":"red"},{"role":"user","content":"blue"}]});
    let validated = ValidatedChat::new(req.clone(), ChatPrepareOptions::default()).unwrap();
    assert_eq!(validated.body(), &req);
    let prepared = validated.prepare(&formatter, &Default::default()).unwrap();
    assert_eq!(prepared.into_text(), "system:red|user:blue|");

    let tok_chat = ValidatedTokenizeChat::new(req, ChatPrepareOptions::default()).unwrap();
    let prepared = tok_chat
        .prepare(&formatter, &Default::default(), false)
        .unwrap();
    assert_eq!(prepared.into_text(), "system:red|user:blue|");
}

#[test]
fn assistant_thinking_parts_fold_into_reasoning_content() {
    let string_fmt = ChatFormatter::from_tokenizer_config(&json!({
        "chat_template": "{% for m in messages %}{{ m.role }}:{% if m.reasoning_content is defined %}[{{ m.reasoning_content }}]{% else %}UNSET{% endif %}:{{ m.content }}|{% endfor %}"
    }))
    .unwrap();
    let req = json!({"messages":[
        {"role":"user","content":"hi"},
        {"role":"assistant","content":[
            {"type":"thinking","thinking":"step1 "},
            {"type":"reasoning","text":"step2"},
            {"type":"text","text":"answer"}
        ]},
        {"role":"user","content":"next"}
    ]});
    let text = string_fmt
        .prepare_chat(&req, &Default::default())
        .unwrap()
        .into_text();
    assert_eq!(
        text,
        "user:UNSET:hi|assistant:[step1 step2]:answer|user:UNSET:next|"
    );

    // An empty thinking part still defines `reasoning_content` as `""` (Python `bool([""])`).
    let empty_thinking = json!({"messages":[
        {"role":"user","content":"hi"},
        {"role":"assistant","content":[
            {"type":"thinking","thinking":""},
            {"type":"text","text":"answer"}
        ]},
        {"role":"user","content":"next"}
    ]});
    let text = string_fmt
        .prepare_chat(&empty_thinking, &Default::default())
        .unwrap()
        .into_text();
    assert_eq!(text, "user:UNSET:hi|assistant:[]:answer|user:UNSET:next|");

    // Non-assistant thinking/reasoning parts are rejected with 400.
    let bad = json!({"messages":[{"role":"user","content":[{"type":"thinking","thinking":"x"}]}]});
    assert!(matches!(
        string_fmt.prepare_chat(&bad, &Default::default()),
        Err(TemplateError::Renderer { message }) if message.contains("invalid chat message at index 0")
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
        let tok = ValidatedTokenizeChat::new(req, ChatPrepareOptions::default()).unwrap();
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
    let tok = ValidatedTokenizeChat::new(bad, ChatPrepareOptions::default()).unwrap();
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
    let (validated, tools) = ValidatedChat::with_tools(regex_req.clone(), allow_regex).unwrap();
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
    assert_eq!(validated.into_body(), regex_req);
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
fn render_request_and_encode_request_preserve_tool_schema_and_choice_validation() {
    let jinja = ChatFormatter::from_tokenizer_config(&json!({
        "chat_template": "{{ messages[0].content }}"
    }))
    .unwrap();
    let dsv4 = ChatFormatter::deepseek_v4(
        false,
        Some(include_str!("fixtures/tiny-chat/tokenizer.json")),
    )
    .unwrap();
    let defaults = std::collections::HashMap::new();

    let bad_schema = json!({
        "messages": [{"role": "user", "content": "red"}],
        "tools": [{
            "type": "function",
            "function": {"name": "search", "parameters": {"type": "object", "properties": ["bad"]}}
        }]
    });
    let regex_schema = json!({
        "messages": [{"role": "user", "content": "red"}],
        "tools": [{
            "type": "function",
            "function": {
                "name": "match_id",
                "parameters": {"type": "object", "properties": {"id": {"type": "string", "pattern": "^a+$"}}}
            }
        }]
    });
    let missing_choice = json!({
        "messages": [{"role": "user", "content": "red"}],
        "tools": [{"type": "function", "function": {"name": "ping"}}],
        "tool_choice": {"type": "function", "function": {"name": "missing"}},
    });

    assert!(matches!(
        jinja.render_request(bad_schema.clone(), &defaults),
        Err(TemplateError::Renderer { ref message })
            if message.contains("Tool 0 function has invalid 'parameters' schema:")
    ));
    assert!(matches!(
        jinja.render_request(regex_schema.clone(), &defaults),
        Err(TemplateError::NeedsRenderFallback { ref message })
            if message == "Tool 0 tool schema regex requires Python validation"
    ));
    assert!(matches!(
        jinja.render_request(missing_choice.clone(), &defaults),
        Err(TemplateError::Renderer { ref message })
            if message == "Tool 'missing' not found in tools list."
    ));

    assert!(matches!(
        dsv4.encode_request(bad_schema, &defaults),
        Some(Err(TemplateError::Renderer { ref message }))
            if message.contains("Tool 0 function has invalid 'parameters' schema:")
    ));
    assert!(matches!(
        dsv4.encode_request(regex_schema, &defaults),
        Some(Err(TemplateError::NeedsRenderFallback { ref message }))
            if message == "Tool 0 tool schema regex requires Python validation"
    ));
    assert!(matches!(
        dsv4.encode_request(missing_choice, &defaults),
        Some(Err(TemplateError::Renderer { ref message }))
            if message == "Tool 'missing' not found in tools list."
    ));
}
