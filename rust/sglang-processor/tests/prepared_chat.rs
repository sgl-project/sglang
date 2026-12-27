//! The native preparation boundary uses the original renderer and tokenizer once.
#![cfg(all(feature = "render", feature = "tokenizer"))]
use std::collections::HashMap;
use std::sync::Mutex;

use serde_json::json;
use sglang_processor::dynamo_protocols::types::CreateChatCompletionRequest;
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
fn encodes_once_reuses_recipe_ids_and_keeps_errors_and_fallbacks_distinct() {
    let tokenizer = RecordingTokenizer::default();
    let empty = HashMap::new();
    let req = json!({"messages":[{"role":"user","content":"red"}]});
    assert_eq!(
        ChatFormatter::KimiK3
            .encode_chat_request(&req, &empty, &tokenizer)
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
    let ids = native.encode_request(req.clone(), &empty).unwrap().unwrap();
    let prepared = native.prepare_chat(&req, &empty).unwrap();
    assert!(!prepared.prompt.as_str().is_empty());
    assert_eq!(
        prepared.encode(&tokenizer).unwrap(),
        ids.into_iter().map(|id| id as i32).collect::<Vec<_>>()
    );
    assert_eq!(tokenizer.total_calls(), 3);

    // Strict Kimi decline and server-default chat_template decline never invoke the tokenizer.
    let quiet = RecordingTokenizer::default();
    let kimi_tok_kw = json!({"messages":[{"role":"user","content":"red"}],"chat_template_kwargs":{"padding":"max_length","max_length":8}});
    assert!(matches!(
        ChatFormatter::KimiK3.encode_chat_request(&kimi_tok_kw, &empty, &quiet),
        Err(TemplateError::NeedsRenderFallback { message }) if message.contains("Kimi K3 tokenizer arguments")
    ));
    let generic =
        ChatFormatter::from_tokenizer_config(&json!({"chat_template":"{{ messages | length }}"}))
            .unwrap();
    let tpl_default = HashMap::from([("chat_template".to_string(), json!("X"))]);
    assert!(matches!(
        generic.encode_chat_request(&req, &tpl_default, &quiet),
        Err(TemplateError::NeedsRenderFallback { message }) if message.contains("chat_template")
    ));
    assert_eq!(quiet.total_calls(), 0);

    // Template syntax errors report Renderer, not fallback.
    assert!(matches!(
        ChatFormatter::from_tokenizer_config(&json!({"chat_template":"{% if messages %}"})),
        Err(TemplateError::Renderer { ref message })
            if message.contains("syntax error") || message.contains("unexpected end of input")
    ));
}

#[test]
fn validated_chat_tokenize_chat_and_compat_boundaries() {
    let formatter = ChatFormatter::from_tokenizer_config(&json!({
        "chat_template": "{% for m in messages %}{{ m.role }}:{{ m.content }}|{% endfor %}"
    }))
    .unwrap();
    let empty = HashMap::new();
    assert!(matches!(
        ValidatedChat::new(
            json!({"messages":[{"role":"USER","content":"red"}]}),
            &empty,
            ChatPrepareOptions::default(),
        ),
        Err(TemplateError::Renderer { message }) if message.contains("invalid chat message at index 0")
    ));

    let req =
        json!({"messages":[{"role":"SYSTEM","content":"red"},{"role":"user","content":"blue"}]});
    let validated = ValidatedChat::new(req.clone(), &empty, ChatPrepareOptions::default()).unwrap();
    assert_eq!(validated.body(), &req);
    assert_eq!(
        validated.prepare(&formatter, &empty).unwrap().into_text(),
        "system:red|user:blue|"
    );
    let tok_chat = ValidatedTokenizeChat::new(req, &empty, ChatPrepareOptions::default()).unwrap();
    assert_eq!(
        tok_chat
            .prepare(&formatter, &empty, false)
            .unwrap()
            .into_text(),
        "system:red|user:blue|"
    );

    // Matching server default `chat_template` passes validation; untrusted request value fails 400.
    let matching = HashMap::from([("chat_template".into(), json!("SERVER_TPL"))]);
    let with_tpl = json!({
        "model": "m",
        "messages": [{"role": "user", "content": "red"}],
        "chat_template_kwargs": {"chat_template": "SERVER_TPL"},
    });
    let typed: CreateChatCompletionRequest = serde_json::from_value(with_tpl.clone()).unwrap();
    for res in [
        ValidatedChat::new(with_tpl.clone(), &empty, ChatPrepareOptions::default()).map(|_| ()),
        formatter
            .prepare_chat_compat(&typed, &with_tpl, &empty)
            .map(|_| ()),
        ChatFormatter::validate_pretokenized_chat(Some(&formatter), &with_tpl, None, &empty),
    ] {
        assert!(matches!(
            res,
            Err(TemplateError::Renderer { ref message })
                if message == "Request-supplied chat_template is not allowed."
        ));
    }
    ValidatedChat::new(with_tpl.clone(), &matching, ChatPrepareOptions::default()).unwrap();
    ValidatedTokenizeChat::new(with_tpl.clone(), &matching, ChatPrepareOptions::default()).unwrap();
    ChatFormatter::validate_pretokenized_chat(Some(&formatter), &with_tpl, None, &matching)
        .unwrap();
    assert!(matches!(
        formatter.prepare_chat_compat(&typed, &with_tpl, &matching),
        Err(TemplateError::NeedsRenderFallback { ref message })
            if message == "chat_template_kwargs.chat_template"
    ));
    let legacy = sglang_processor::load_chat_formatter(None, None, None, Some("chatml")).unwrap();
    legacy
        .prepare_chat_compat(&typed, &with_tpl, &matching)
        .unwrap();

    // `prepare_chat_compat` validates kwargs, tools, and legacy model hooks; native disallows compat.
    assert!(matches!(
        formatter.prepare_chat_compat(
            &typed,
            &json!({"model": "m", "messages": [{"role": "user", "content": "red"}], "chat_template_kwargs": {"messages": []}}),
            &empty,
        ),
        Err(TemplateError::Renderer { ref message }) if message == "chat_template_kwargs.messages"
    ));
    assert!(matches!(
        formatter.prepare_chat_compat(
            &typed,
            &json!({"model": "m", "messages": [{"role": "user", "content": "red"}], "tools": [{"type": null, "function": {"name": "f"}}]}),
            &empty,
        ),
        Err(TemplateError::Renderer { ref message }) if message.contains("invalid tool definition")
    ));
    for native in [
        ChatFormatter::KimiK3,
        ChatFormatter::KimiK31,
        ChatFormatter::deepseek_v4(false, None).unwrap(),
        ChatFormatter::deepseek_v4(true, None).unwrap(),
    ] {
        assert!(!native.allows_compat_fallback());
        assert!(matches!(
            native.prepare_chat_compat(&typed, &with_tpl, &matching),
            Err(TemplateError::NeedsRenderFallback { ref message })
                if message.contains("compatibility rendering")
        ));
    }

    // Kimi-K3 enforces request validation during rendering, not only on pretokenized chat.
    assert!(matches!(
        ChatFormatter::KimiK3.prepare_chat(
            &json!({"messages": [{"role": "user", "content": "hi"}], "thinking": {"type": "invalid"}}),
            &empty,
        ),
        Err(TemplateError::Renderer { ref message }) if message.contains("invalid thinking")
    ));
    assert!(matches!(
        ChatFormatter::KimiK3.prepare_chat(
            &json!({"messages": [{"role": "system", "content": "be helpful", "tools": [{"type": "function", "function": {"name": "f"}}]}, {"role": "user", "content": "hi"}]}),
            &empty,
        ),
        Err(TemplateError::Renderer { ref message }) if message.contains("must have no content")
    ));

    let legacy_m3 =
        sglang_processor::load_chat_formatter(None, None, Some("minimax_m3_vl"), Some("chatml"))
            .unwrap();
    let bad_m3 = json!({"model": "m", "messages": [{"role": "user", "content": "hi"}], "thinking": {"type": "bogus"}});
    let typed_m3: CreateChatCompletionRequest = serde_json::from_value(bad_m3.clone()).unwrap();
    assert!(matches!(
        legacy_m3.prepare_chat_compat(&typed_m3, &bad_m3, &empty),
        Err(TemplateError::Renderer { ref message }) if message.contains("thinking.type")
    ));
    let tok_m3 = ValidatedTokenizeChat::new(bad_m3, &empty, ChatPrepareOptions::default()).unwrap();
    assert!(matches!(
        tok_m3.prepare_compat(&legacy_m3, &typed_m3, &empty, false),
        Err(TemplateError::Renderer { ref message }) if message.contains("thinking.type")
    ));
}

#[test]
fn tokenization_kwargs_regex_options_and_pretokenized_validation() {
    let empty = HashMap::new();
    let generic = ChatFormatter::from_tokenizer_config(&json!({
        "chat_template": "{% for m in messages %}{{ m.role }}:{{ m.content }}|{% endfor %}{% if tools %}{{ tools[0].function.name }}{% endif %}{{ max_length | default('') }}"
    }))
    .unwrap();
    for key in [
        "truncation",
        "max_length",
        "padding",
        "return_tensors",
        "tokenizer_kwargs",
    ] {
        let req = json!({"messages": [{"role": "user", "content": "hi"}], "chat_template_kwargs": {key: true}});
        assert!(matches!(
            generic.prepare_chat(&req, &empty),
            Err(TemplateError::NeedsRenderFallback { message }) if message.contains(key)
        ));
        let tok = ValidatedTokenizeChat::new(req, &empty, ChatPrepareOptions::default()).unwrap();
        assert!(matches!(
            tok.prepare(&generic, &empty, false),
            Err(TemplateError::NeedsRenderFallback { message }) if message.contains(key)
        ));
    }
    let glm53 = ChatFormatter::from_tokenizer_config(&json!({
        "chat_template": "{# [gMASK]<sop> Reasoning Effort: <tool_call> <arg_key> <arg_value> #}{{ messages[0].content }}:{{ max_length | default('unset') }}"
    }))
    .unwrap();
    assert_eq!(
        glm53
            .prepare_chat(
                &json!({"messages": [{"role": "user", "content": "hi"}], "chat_template_kwargs": {"max_length": 4, "padding": true}}),
                &empty,
            )
            .unwrap()
            .into_text(),
        "hi:unset"
    );

    // Portable regex passes by default; Python-only lookahead declines unless allowed.
    let portable_req = json!({
        "messages": [{"role": "user", "content": "red"}],
        "tools": [{"type": "function", "function": {"name": "match_id", "parameters": {"type": "OBJECT", "properties": {"id": {"type": "string", "pattern": "^[a-z]+$"}}}}}],
    });
    assert_eq!(
        generic
            .prepare_chat(&portable_req, &empty)
            .unwrap()
            .into_text(),
        "user:red|match_id"
    );

    let py_regex_req = json!({
        "messages": [{"role": "user", "content": "red"}],
        "tools": [{"type": "function", "function": {"name": "match_id", "parameters": {"type": "OBJECT", "properties": {"id": {"type": "string", "pattern": "^(?=AB)AB"}}}}}],
    });
    let allow_regex = ChatPrepareOptions {
        allow_unverified_schema_regex: true,
    };
    let tokenizer = RecordingTokenizer::default();
    assert!(matches!(
        generic.prepare_chat_with(&py_regex_req, &empty, ChatPrepareOptions::default()),
        Err(TemplateError::NeedsRenderFallback { ref message })
            if message == "Tool 0 tool schema regex requires Python validation"
    ));
    assert!(matches!(
        generic.encode_chat_request_with(&py_regex_req, &empty, &tokenizer, ChatPrepareOptions::default()),
        Err(TemplateError::NeedsRenderFallback { ref message })
            if message == "Tool 0 tool schema regex requires Python validation"
    ));
    assert_eq!(tokenizer.total_calls(), 0);
    assert_eq!(
        generic
            .encode_chat_request_with(&py_regex_req, &empty, &tokenizer, allow_regex)
            .unwrap(),
        [17]
    );
    let (validated, tools) =
        ValidatedChat::with_tools(py_regex_req.clone(), &empty, allow_regex).unwrap();
    assert_eq!(tools[0]["function"]["parameters"]["type"], "object");
    assert_eq!(
        validated.prepare(&generic, &empty).unwrap().into_text(),
        "user:red|match_id"
    );

    // `ValidatedTokenizeChat::new` checks Python-only regexes inside `messages[0]["tools"]`.
    let msg_regex = json!({
        "messages": [
            {"role": "system", "content": "sys", "tools": [{"type": "function", "function": {"name": "t", "parameters": {"type": "string", "pattern": "^(?=12)12"}}}]},
            {"role": "user", "content": "hi"},
        ]
    });
    assert!(matches!(
        ValidatedTokenizeChat::new(msg_regex.clone(), &empty, ChatPrepareOptions::default()),
        Err(TemplateError::NeedsRenderFallback { ref message })
            if message == "Tool 0 tool schema regex requires Python validation"
    ));
    assert!(
        ValidatedTokenizeChat::new(msg_regex, &empty, allow_regex)
            .unwrap()
            .prepare(&generic, &empty, false)
            .is_ok()
    );

    // `validate_pretokenized_chat` enforces Kimi, MiniMax-M3, and Harmony (`gpt_oss`) rules.
    assert!(matches!(
        ChatFormatter::validate_pretokenized_chat(
            Some(&ChatFormatter::KimiK3),
            &json!({"messages": [{"role": "assistant", "content": "", "tools": [{"type": "function", "function": {"name": "ping"}}]}, {"role": "user", "content": "hi"}]}),
            None,
            &empty,
        ),
        Err(TemplateError::Renderer { ref message })
            if message.contains("only a system or developer message can declare tools")
    ));
    let bad_thinking =
        json!({"messages": [{"role": "user", "content": "hi"}], "thinking": {"type": "bogus"}});
    assert!(matches!(
        ChatFormatter::validate_pretokenized_chat(Some(&ChatFormatter::KimiK3), &bad_thinking, None, &empty),
        Err(TemplateError::Renderer { ref message }) if message.contains("invalid thinking")
    ));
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
    ChatFormatter::validate_pretokenized_chat(Some(&generic), &kwargs_none, Some("llama"), &empty)
        .unwrap();
}

#[test]
fn host_parity_deepseek_explicit_format_and_encode_modes() {
    let empty = HashMap::new();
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

    for name in ["checkpoint_verbatim", "text_parts_continuation"] {
        let case = host_parity::case(&fixture, name);
        let prepared = shared_fmt.prepare_chat(&case["request"], &empty).unwrap();
        let hf_ids = prepared.encode(&hf_tok).unwrap();
        assert_eq!(prepared.encode(&fast_tok).unwrap(), hf_ids);
        let u32_ids: Vec<u32> = hf_ids.into_iter().map(|id| id as u32).collect();
        host_parity::assert_ids(&u32_ids, case);
    }
    let explicit = host_parity::case(&fixture, "explicit_special_tokens");
    let ids: Vec<u32> = shared_fmt
        .prepare_chat_format(
            &explicit["request"],
            &empty,
            false,
            true,
            Default::default(),
        )
        .unwrap()
        .encode(&hf_tok)
        .unwrap()
        .into_iter()
        .map(|id| id as u32)
        .collect();
    host_parity::assert_ids(&ids, explicit);

    // DeepSeek and downgraded HF explicit formatting / multimodal boundaries.
    let text_req = json!({"model": "m", "messages": [{"role": "user", "content": "red"}]});
    let mm_req = json!({"model": "m", "messages": [{"role": "user", "content": [{"type": "text", "text": "d"}, {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}]}]});
    let ds_tok = ChatFormatter::deepseek_v4(
        true,
        Some(include_str!("fixtures/tiny-chat/tokenizer.json")),
    )
    .unwrap();
    assert!(matches!(
        ValidatedTokenizeChat::new(mm_req.clone(), &empty, ChatPrepareOptions::default())
            .unwrap()
            .prepare(&ds_tok, &empty, true),
        Err(TemplateError::NeedsRenderFallback { ref message })
            if message.contains("multimodal DeepSeek tokenization")
    ));
    assert!(matches!(
        ValidatedTokenizeChat::new(mm_req, &empty, ChatPrepareOptions::default())
            .unwrap()
            .prepare(&ds_tok, &empty, false),
        Err(TemplateError::Renderer { ref message })
            if message.contains("image input is not supported")
    ));
    assert!(matches!(
        ds_tok.prepare_chat_format(&text_req, &empty, false, false, Default::default()),
        Err(TemplateError::Renderer { ref message })
            if message.contains("add_generation_prompt is supported only with a Jinja")
    ));
    assert!(matches!(
        ChatFormatter::deepseek_v4(false, None)
            .unwrap()
            .prepare_chat(&text_req, &empty),
        Err(TemplateError::NeedsRenderFallback { ref message })
            if message.contains("DeepSeek prompts without the checkpoint tokenizer")
    ));
    // `chat_encoding_spec != None` formatters (`kimi_k3` downgrade, `deepseekv32`, etc.)
    // reject explicit `add_generation_prompt` with 400 on both strict and compat entry points.
    let downgraded = select_chat_formatter(&ChatFormatterOptions {
        tokenizer_path: tiny.into(),
        tool_call_parser: Some("kimi_k3".into()),
        ..Default::default()
    })
    .0
    .unwrap();
    let typed: CreateChatCompletionRequest = serde_json::from_value(text_req.clone()).unwrap();
    for result in [
        downgraded.prepare_chat_format(&text_req, &empty, false, false, Default::default()),
        downgraded.prepare_chat_format_compat(&typed, &text_req, &empty, false, false),
    ] {
        assert!(matches!(
            result,
            Err(TemplateError::Renderer { ref message })
                if message == "add_generation_prompt is supported only with a Jinja chat template."
        ));
    }

    // Unported HF Jinja templates (`CompatJinja`) decline `prepare_chat_format` and render
    // through `prepare_chat_format_compat`.
    let unported_jinja = ChatFormatter::from_tokenizer_config(&json!({
        "chat_template": "[THINK]{{ reasoning_effort | default('') }}:{{ messages[0].content }}"
    }))
    .unwrap();
    assert!(matches!(
        unported_jinja.prepare_chat_format(&text_req, &empty, false, false, Default::default()),
        Err(TemplateError::NeedsRenderFallback { ref message })
            if message.contains("explicit formatting")
    ));
    assert_eq!(
        unported_jinja
            .prepare_chat_format_compat(&typed, &text_req, &empty, false, false)
            .unwrap()
            .prompt
            .as_str(),
        "[THINK]:red"
    );

    // `PreparedChat::encode`: special-tokens BOS strip, KimiK3 segment chunking, legacy MM flag.
    let hf = ChatFormatter::from_tokenizer_config(
        &json!({"chat_template": "{{ messages[0].content }}"}),
    )
    .unwrap();
    let mut with_specials = hf
        .prepare_chat_format(
            &json!({"messages": [{"role": "user", "content": "prompt"}]}),
            &empty,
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

    let kimi_cont = ChatFormatter::KimiK3
        .prepare_chat(
            &json!({"messages": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hel"}], "continue_final_message": true}),
            &empty,
        )
        .unwrap();
    let kimi_tok = RecordingTokenizer::default();
    assert_eq!(kimi_cont.encode(&kimi_tok).unwrap(), vec![17, 17]);
    let seg_calls = kimi_tok.segment_calls.lock().unwrap();
    assert_eq!(seg_calls.len(), 2);
    assert!(!seg_calls[0].1 && seg_calls[1].1);

    let legacy = sglang_processor::load_chat_formatter(None, None, None, Some("chatml")).unwrap();
    let legacy_req = json!({"messages": [{"role": "user", "content": "hi"}]});
    let rec_text = RecordingTokenizer::default();
    assert_eq!(
        ValidatedTokenizeChat::new(legacy_req.clone(), &empty, ChatPrepareOptions::default())
            .unwrap()
            .prepare(&legacy, &empty, false)
            .unwrap()
            .encode(&rec_text)
            .unwrap(),
        vec![1, 42]
    );
    let rec_mm = RecordingTokenizer::default();
    assert_eq!(
        ValidatedTokenizeChat::new(legacy_req, &empty, ChatPrepareOptions::default())
            .unwrap()
            .prepare(&legacy, &empty, true)
            .unwrap()
            .encode(&rec_mm)
            .unwrap(),
        vec![17]
    );

    // Cross-tool regex policy: a definite invalid regex in a later tool rejects with 400
    // ahead of any Python-only decline regardless of `allow_unverified_schema_regex`.
    let cross_tool_bad_regex = json!({
        "messages": [{"role": "user", "content": "hi"}],
        "tools": [
            {"type": "function", "function": {"name": "t0", "parameters": {"type": "string", "pattern": "^(?=a)a"}}},
            {"type": "function", "function": {"name": "t1", "parameters": {"type": "string", "pattern": "[unclosed"}}},
        ]
    });
    for allow_unverified_schema_regex in [false, true] {
        let opts = ChatPrepareOptions {
            allow_unverified_schema_regex,
        };
        assert!(matches!(
            ValidatedTokenizeChat::new(cross_tool_bad_regex.clone(), &empty, opts),
            Err(TemplateError::Renderer { ref message })
                if message == "Tool 1 function has invalid 'parameters' schema: '[unclosed' is not a 'regex'"
        ));
        assert!(matches!(
            ValidatedChat::with_tools(cross_tool_bad_regex.clone(), &empty, opts),
            Err(TemplateError::Renderer { ref message })
                if message == "Tool 1 function has invalid 'parameters' schema: '[unclosed' is not a 'regex'"
        ));
    }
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
