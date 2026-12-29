//! Host preparation boundaries: recipe ID reuse, compat fallback, explicit
//! `/v1/tokenize` format modes, pretokenized validation, and legacy encoding.
#![cfg(all(feature = "render", feature = "tokenizer"))]
use std::collections::HashMap;
use std::sync::Mutex;

use serde_json::json;
use sglang_processor::dynamo_protocols::types::CreateChatCompletionRequest;
use sglang_processor::dynamo_tokenizers::EncodeSegment;
use sglang_processor::{
    ChatFormatter, ChatFormatterOptions, ChatPrepareOptions, ProcessorError, TemplateError,
    TextTokenizer, ValidatedChat, ValidatedTokenizeChat, select_chat_formatter,
};

#[derive(Default)]
struct RecordingTokenizer {
    encode_calls: Mutex<usize>,
    segment_calls: Mutex<usize>,
}

impl RecordingTokenizer {
    fn total_calls(&self) -> usize {
        *self.encode_calls.lock().unwrap() + *self.segment_calls.lock().unwrap()
    }
}

impl TextTokenizer for RecordingTokenizer {
    fn encode(&self, _text: &str, special: bool) -> Result<Vec<i32>, ProcessorError> {
        *self.encode_calls.lock().unwrap() += 1;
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
        *self.segment_calls.lock().unwrap() += 1;
        Ok(if special { vec![1, 17] } else { vec![17] })
    }
}

#[test]
fn deepseek_recipe_ids_and_multimodal_boundaries() {
    let empty = HashMap::new();
    let req = json!({"model": "m", "messages": [{"role": "user", "content": "red"}]});
    let tokenizer = RecordingTokenizer::default();
    let native = ChatFormatter::deepseek_v4(
        false,
        Some(include_str!("fixtures/tiny-chat/tokenizer.json")),
    )
    .unwrap();
    let ids = native.encode_request(req.clone(), &empty).unwrap().unwrap();
    let prepared = native.prepare_chat(&req, &empty).unwrap();
    assert!(!prepared.prompt.as_str().is_empty());
    assert_eq!(
        prepared.encode(&tokenizer).unwrap(),
        ids.into_iter().map(|id| id as i32).collect::<Vec<_>>()
    );
    assert_eq!(tokenizer.total_calls(), 0);

    assert!(matches!(
        ChatFormatter::deepseek_v4(false, None)
            .unwrap()
            .prepare_chat(&req, &empty),
        Err(TemplateError::NeedsRenderFallback { ref message })
            if message.contains("DeepSeek prompts without the checkpoint tokenizer")
    ));
    let with_ids = json!({"model": "m", "messages": [{"role": "user", "content": "red"}], "input_ids": [1, 2]});
    let (with_ids, _) =
        ValidatedChat::with_tools(with_ids, &empty, ChatPrepareOptions::default()).unwrap();
    assert!(matches!(
        native.encode_multimodal_request(&with_ids, &empty),
        Some(Err(TemplateError::NeedsRenderFallback { ref message })) if message.contains("input_ids")
    ));

    let mm_req = json!({"model": "m", "messages": [{"role": "user", "content": [{"type": "text", "text": "d"}, {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}]}]});
    let v41 = ChatFormatter::deepseek_v4(
        true,
        Some(include_str!("fixtures/tiny-chat/tokenizer.json")),
    )
    .unwrap();
    let validated =
        ValidatedTokenizeChat::new(mm_req, &empty, ChatPrepareOptions::default()).unwrap();
    assert!(matches!(
        validated.prepare(&v41, &empty, true),
        Err(TemplateError::NeedsRenderFallback { ref message })
            if message.contains("multimodal DeepSeek tokenization")
    ));
    assert!(matches!(
        validated.prepare(&v41, &empty, false),
        Err(TemplateError::Renderer { ref message }) if message.contains("image input is not supported")
    ));
}

#[test]
fn compat_fallback_and_explicit_format_boundaries() {
    let empty = HashMap::new();
    let req = json!({"model": "m", "messages": [{"role": "user", "content": "red"}]});
    let typed: CreateChatCompletionRequest = serde_json::from_value(req.clone()).unwrap();

    for native in [
        ChatFormatter::KimiK3,
        ChatFormatter::KimiK31,
        ChatFormatter::deepseek_v4(false, None).unwrap(),
        ChatFormatter::deepseek_v4(true, None).unwrap(),
    ] {
        assert!(!native.allows_compat_fallback());
        assert!(matches!(
            native.prepare_chat_compat(&typed, &req, &empty),
            Err(TemplateError::NeedsRenderFallback { ref message })
                if message.contains("compatibility rendering")
        ));
        assert!(matches!(
            native.prepare_chat_format(&req, &empty, false, false, Default::default()),
            Err(TemplateError::Renderer { ref message })
                if message.contains("add_generation_prompt is supported only with a Jinja")
        ));
    }

    let tiny = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures/tiny-chat");
    let downgraded = select_chat_formatter(&ChatFormatterOptions {
        tokenizer_path: tiny.into(),
        tool_call_parser: Some("kimi_k3".into()),
        ..Default::default()
    })
    .0
    .unwrap();
    for result in [
        downgraded.prepare_chat_format(&req, &empty, false, false, Default::default()),
        downgraded.prepare_chat_format_compat(&typed, &req, &empty, false, false),
        downgraded
            .validate_chat_format(&req, &empty, false, Default::default())
            .map(|()| unreachable!()),
    ] {
        assert!(matches!(
            result,
            Err(TemplateError::Renderer { ref message })
                if message == "add_generation_prompt is supported only with a Jinja chat template."
        ));
    }

    let unported = ChatFormatter::from_tokenizer_config(&json!({
        "chat_template": "[THINK]{{ reasoning_effort | default('') }}{{ messages[0].content }}{% if add_generation_prompt %}<A>{% endif %}"
    }))
    .unwrap();
    // `validate_chat_format` accepts valid compat-Jinja templates (including boolean effort coercion)
    // and rejects invalid top-level `reasoning_effort` even when shadowed by `thinking.effort`.
    let bool_effort = json!({"model": "m", "messages": [{"role": "user", "content": "red"}], "reasoning_effort": false});
    unported
        .validate_chat_format(&bool_effort, &empty, false, Default::default())
        .unwrap();
    let shadowed_bad_effort = json!({
        "model": "m",
        "messages": [{"role": "user", "content": "red"}],
        "reasoning_effort": "bogus",
        "thinking": {"effort": "high"},
    });
    for result in [
        unported
            .validate_chat_format(&shadowed_bad_effort, &empty, false, Default::default())
            .map(|()| unreachable!()),
        unported.prepare_chat_format(
            &shadowed_bad_effort,
            &empty,
            false,
            false,
            Default::default(),
        ),
        unported.prepare_chat_format_compat(&typed, &shadowed_bad_effort, &empty, false, false),
    ] {
        assert!(matches!(
            result,
            Err(TemplateError::Renderer { ref message }) if message.contains("invalid reasoning effort")
        ));
    }
    assert!(matches!(
        unported.prepare_chat_format(&req, &empty, false, false, Default::default()),
        Err(TemplateError::NeedsRenderFallback { ref message }) if message.contains("explicit formatting")
    ));
    let tok = RecordingTokenizer::default();
    let no_gen = unported
        .prepare_chat_format_compat(&typed, &bool_effort, &empty, false, true)
        .unwrap();
    assert_eq!(no_gen.encode(&tok).unwrap(), vec![1, 17]);
    assert_eq!(no_gen.into_text(), "[THINK]0.0red");
    let with_gen = unported
        .prepare_chat_format_compat(&typed, &req, &empty, true, false)
        .unwrap();
    assert_eq!(with_gen.encode(&tok).unwrap(), vec![17]);
    assert_eq!(with_gen.into_text(), "[THINK]red<A>");
    assert!(matches!(
        unported.prepare_chat_compat(
            &typed,
            &json!({"model": "m", "messages": [{"role": "user", "content": "red"}], "chat_template_kwargs": {"messages": []}}),
            &empty,
        ),
        Err(TemplateError::Renderer { ref message }) if message == "chat_template_kwargs.messages"
    ));
}

#[test]
fn pretokenized_validation_tokenize_effort_and_legacy_multimodal() {
    let empty = HashMap::new();
    let bad_thinking =
        json!({"messages": [{"role": "user", "content": "hi"}], "thinking": {"type": "bogus"}});
    assert!(matches!(
        ChatFormatter::validate_pretokenized_chat(
            Some(&ChatFormatter::KimiK3),
            &json!({"messages": [{"role": "user", "content": "hi", "tools": "bad"}]}),
            None,
            &empty,
        ),
        Err(TemplateError::Renderer { ref message })
            if message.contains("only a system or developer message can declare tools")
    ));
    let legacy_for_kimi =
        sglang_processor::load_chat_formatter(None, None, None, Some("chatml")).unwrap();
    for (fmt, mt) in [
        (Some(&ChatFormatter::KimiK3), None),
        (Some(&ChatFormatter::KimiK31), None),
        (None, Some("kimi_k3")),
        (Some(&legacy_for_kimi), Some("kimi_k3")),
    ] {
        assert!(matches!(
            ChatFormatter::validate_pretokenized_chat(fmt, &bad_thinking, mt, &empty),
            Err(TemplateError::Renderer { ref message }) if message.contains("invalid thinking")
        ));
    }
    assert!(matches!(
        ChatFormatter::validate_pretokenized_chat(None, &bad_thinking, Some("minimax_m3_vl"), &empty),
        Err(TemplateError::Renderer { ref message }) if message.contains("thinking.type")
    ));
    let gpt_oss = ChatFormatter::from_tokenizer_config_with_type(
        &json!({"chat_template": "{{ reasoning_effort }}"}),
        Some("gpt_oss"),
    )
    .unwrap();
    let kwargs_none = json!({"messages": [{"role": "user", "content": "hi"}], "chat_template_kwargs": {"reasoning_effort": "none"}});
    for (fmt, mt) in [(Some(&gpt_oss), None), (None, Some("gpt_oss"))] {
        assert!(matches!(
            ChatFormatter::validate_pretokenized_chat(fmt, &kwargs_none, mt, &empty),
            Err(TemplateError::Renderer { ref message })
                if message == "Harmony does not support reasoning effort none"
        ));
    }
    ChatFormatter::validate_pretokenized_chat(
        Some(&gpt_oss),
        &json!({"messages": [{"role": "user", "content": "hi"}], "reasoning_effort": "none"}),
        None,
        &empty,
    )
    .unwrap();
    let generic = ChatFormatter::from_tokenizer_config(
        &json!({"chat_template": "{{ messages[0].content }}"}),
    )
    .unwrap();
    ChatFormatter::validate_pretokenized_chat(Some(&generic), &kwargs_none, Some("llama"), &empty)
        .unwrap();

    // `ValidatedTokenizeChat::new` normalizes boolean `reasoning_effort` directly.
    let false_effort = ValidatedTokenizeChat::new(
        json!({"messages": [{"role": "user", "content": "hi"}], "reasoning_effort": false}),
        &empty,
        ChatPrepareOptions::default(),
    )
    .unwrap();
    assert_eq!(false_effort.body()["reasoning_effort"], json!(0.0));

    // Legacy `ValidatedTokenizeChat` toggles `add_special_tokens` on `is_multimodal`.
    let legacy = sglang_processor::load_chat_formatter(None, None, None, Some("chatml")).unwrap();
    let legacy_chat = ValidatedTokenizeChat::new(
        json!({"messages": [{"role": "user", "content": "hi"}]}),
        &empty,
        ChatPrepareOptions::default(),
    )
    .unwrap();
    let rec_text = RecordingTokenizer::default();
    assert_eq!(
        legacy_chat
            .prepare(&legacy, &empty, false)
            .unwrap()
            .encode(&rec_text)
            .unwrap(),
        vec![1, 17]
    );
    let rec_mm = RecordingTokenizer::default();
    assert_eq!(
        legacy_chat
            .prepare(&legacy, &empty, true)
            .unwrap()
            .encode(&rec_mm)
            .unwrap(),
        vec![17]
    );
}

#[test]
fn kimi_k3_tool_call_id_allows_repeated_tool_results() {
    let empty = HashMap::new();
    for id in ["call_1", ""] {
        let req = json!({
            "messages": [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "", "tool_calls": [
                    {"id": id, "type": "function", "function": {"name": "ping", "arguments": "{}"}}
                ]},
                {"role": "tool", "tool_call_id": id, "content": "first"},
                {"role": "tool", "tool_call_id": id, "content": "retry"}
            ]
        });
        let text = ChatFormatter::KimiK3
            .prepare_chat(&req, &empty)
            .unwrap()
            .into_text();
        assert!(
            text.contains("tool=\"ping\"") && text.contains("first") && text.contains("retry"),
            "{text}"
        );
    }
    // Partial-match tool run and empty `name: ""` fail as Renderer (400), not Declined.
    for invalid in [
        json!({
            "messages": [
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "", "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "ping", "arguments": "{}"}}
                ]},
                {"role": "tool", "tool_call_id": "unknown", "content": "a"},
                {"role": "tool", "tool_call_id": "c1", "content": "b"}
            ]
        }),
        json!({"messages": [{"role": "user", "content": "hi"}, {"role": "tool", "name": "", "content": "x"}]}),
    ] {
        assert!(matches!(
            ChatFormatter::KimiK3.prepare_chat(&invalid, &empty),
            Err(TemplateError::Renderer { ref message })
                if message.contains("Kimi K3 tool messages need a tool/name")
        ));
    }
}
