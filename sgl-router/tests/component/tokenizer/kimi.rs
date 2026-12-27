// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

use base64::{engine::general_purpose::STANDARD, Engine};
use dynamo_tokenizers::{traits::Encoder as _, FastTikTokenTokenizer};
use serde_json::{json, Value};
use sgl_router::config::{TokenizerBackend, TokenizerConfig};
use sgl_router::tokenizer::{adapter, chat_formatter::ChatFormatter, stats::EncodeBackend};
use sha2::{Digest, Sha256};

#[path = "../../fixtures/kimi_k3.rs"]
mod fixture;

#[test]
fn kimi_tokens_match_sglang() {
    for backend in [TokenizerBackend::Hf, TokenizerBackend::Fast] {
        kimi_tokens_match_sglang_on(backend);
    }
}

/// A vocabulary with one merge across an apostrophe (`q'`), so the pretoken fastokens
/// ends before `'ſ` changes the ids the way `I'` does in the real vocabulary.
fn long_s_vocab() -> tempfile::TempDir {
    let dir = tempfile::tempdir().unwrap();
    let vocab: String = (0..=255u8)
        .map(|byte| vec![byte])
        .chain([b"q'".to_vec()])
        .enumerate()
        .map(|(rank, token)| format!("{} {rank}\n", STANDARD.encode(token)))
        .collect();
    std::fs::write(dir.path().join("tiktoken.model"), vocab).unwrap();
    std::fs::write(
        dir.path().join("config.json"),
        r#"{"model_type":"kimi_k3"}"#,
    )
    .unwrap();
    std::fs::write(
        dir.path().join("tokenizer_config.json"),
        r#"{"added_tokens_decoder":{"257":{"content":"[BOS]","special":true},"258":{"content":"[EOS]","special":true}}}"#,
    )
    .unwrap();
    dir
}

/// tiktoken folds `'ſ` (U+017F) into the `(?i:'s)` contraction; fastokens alone does
/// not, so the `fast` backend must encode that input on tiktoken-rs.
#[test]
fn fast_backend_matches_tiktoken_on_long_s() {
    let dir = long_s_vocab();
    let path = dir.path().join("tiktoken.model");
    let path = path.to_str().unwrap();
    let reference = adapter::load(path).unwrap();
    let cfg = TokenizerConfig {
        backend: TokenizerBackend::Fast,
        l1_cache_mb: 0,
    };
    let (fast, _) = adapter::load_with(path, cfg).unwrap();
    let text = " q'\u{17f} and q's";
    let expected = adapter::encode(&reference, text).unwrap();
    assert_eq!(adapter::encode(&fast, text).unwrap(), expected);
    // Why the guard exists. When this stops holding, fastokens agrees with tiktoken
    // on the contraction and the tiktoken-rs fallback can go.
    let bare = FastTikTokenTokenizer::from_file_auto(path).unwrap();
    assert_ne!(bare.encode(text).unwrap().token_ids(), expected.as_slice());
}

fn kimi_tokens_match_sglang_on(backend: TokenizerBackend) {
    let fixture = fixture::tokenizer();
    let path = fixture.path().join("tiktoken.model");
    let path = path.to_str().unwrap();
    let cfg = TokenizerConfig {
        backend,
        l1_cache_mb: 0,
    };
    let (tokenizer, stats) = adapter::load_with(path, cfg).unwrap();
    // `fast` must really encode on fastokens here, not fall back to tiktoken-rs.
    let expected = match backend {
        TokenizerBackend::Hf => EncodeBackend::Tiktoken,
        TokenizerBackend::Fast => EncodeBackend::FastTiktoken,
    };
    assert_eq!(stats.backend(), expected, "{backend:?}");
    let formatter = ChatFormatter::load("served-alias", path).unwrap().unwrap();
    let cases: Vec<Value> =
        serde_json::from_str(include_str!("../../fixtures/kimi_k3/prompts.json")).unwrap();
    for case in cases {
        let mut request = case["request"].clone();
        if let Some(repeat) = case["repeat"].as_u64() {
            request["messages"][0]["content"] = request["messages"][0]["content"]
                .as_str()
                .unwrap()
                .repeat(repeat as usize)
                .into();
        }
        let result = formatter.encode(&tokenizer, &request);
        if let Some(error) = case["error"].as_str() {
            let err = result.expect_err(&format!(
                "{}: Python rejected request: {error}",
                case["name"]
            ));
            let expected = error.trim_end_matches('.');
            let actual = format!("{err:#}");
            assert!(
                actual.contains(expected),
                "{}: expected error containing {expected:?}, got {actual}",
                case["name"]
            );
            continue;
        }
        let ids = result.unwrap_or_else(|error| panic!("{}: {error}", case["name"]));
        let mut hash = Sha256::new();
        for id in &ids {
            hash.update(id.to_le_bytes());
        }
        assert_eq!(json!(ids.len()), case["token_count"], "{}", case["name"]);
        assert_eq!(
            format!("{:x}", hash.finalize()),
            case["sha256"],
            "{}",
            case["name"]
        );
    }
    // Explicit `thinking_effort: null` renders cleanly via `emit_default_thinking_effort: false`.
    let request = json!({"messages":[{"role":"user","content":"hi"}], "chat_template_kwargs":{"thinking_effort":null}});
    let prompt = formatter.render(&request).unwrap();
    assert!(!prompt.contains("thinking_effort="), "{prompt}");
    assert!(!formatter.encode(&tokenizer, &request).unwrap().is_empty());
    // SGLang's `_validate_request` rejects a required tool_choice without tools.
    let request = json!({"messages":[{"role":"user","content":"hi"}], "tool_choice":"required"});
    let err = formatter.encode(&tokenizer, &request).unwrap_err();
    assert!(
        format!("{err:#}").contains("Tools cannot be empty if tool choice is set to required."),
        "{err:#}"
    );
    // Media renders on the engine; the router never forwards ids for it.
    let image = json!({"type":"image_url","image_url":{"url":"https://example.com/a.png"}});
    let request = json!({"messages":[{"role":"user","content":[image]}]});
    let err = formatter.encode(&tokenizer, &request).unwrap_err();
    assert!(format!("{err:#}").contains("media"), "{err:#}");
}

#[test]
fn kimi_k31_router_formatter_routes_k31_effort_semantics() {
    let fixture = fixture::tokenizer();
    std::fs::write(
        fixture.path().join("config.json"),
        r#"{"model_type":"kimi_k31"}"#,
    )
    .unwrap();
    let path = fixture.path().join("tiktoken.model");
    let path = path.to_str().unwrap();
    let tokenizer = adapter::load(path).unwrap();
    let formatter = ChatFormatter::load("served-alias", path).unwrap().unwrap();

    // Kimi-K3.1 encodes supported efforts through `ProcessorFormatter::KimiK31`.
    let low_req = json!({
        "messages": [{"role": "user", "content": "hi"}],
        "reasoning_effort": "low"
    });
    let rendered_low = formatter.render(&low_req).unwrap();
    assert!(
        rendered_low.contains("thinking_effort=low"),
        "expected K3.1 low effort prompt: {rendered_low}"
    );
    let ids = formatter.encode(&tokenizer, &low_req).unwrap();
    let decoded = adapter::decode_complete(&tokenizer, &ids, false).unwrap();
    assert!(
        decoded.contains("thinking_effort=low"),
        "encoded ids must preserve thinking_effort=low: {decoded}"
    );

    // Unlike Kimi-K3 (which maps "medium" to "high"), Kimi-K3.1 preserves "medium"
    // and declines it cleanly (`NeedsRenderFallback`, not a 400 `Renderer` error)
    // until Dynamo supports it.
    let medium_req = json!({
        "messages": [{"role": "user", "content": "hi"}],
        "reasoning_effort": "medium"
    });
    let err = formatter.encode(&tokenizer, &medium_req).unwrap_err();
    assert!(
        matches!(
            err.downcast_ref::<sglang_processor::TemplateError>(),
            Some(sglang_processor::TemplateError::NeedsRenderFallback { ref message })
                if message.contains("Kimi K3 formatter:") && message.contains("medium")
        ),
        "expected NeedsRenderFallback for K3.1 medium effort, got: {err:#}"
    );

    // Invalid explicit `thinking_effort` is rejected as a hard `Renderer` error (400),
    // distinct from the `NeedsRenderFallback` decline above.
    let invalid_req = json!({
        "messages": [{"role": "user", "content": "hi"}],
        "chat_template_kwargs": {"thinking_effort": "bogus"}
    });
    let invalid_err = formatter.encode(&tokenizer, &invalid_req).unwrap_err();
    assert!(
        matches!(
            invalid_err.downcast_ref::<sglang_processor::TemplateError>(),
            Some(sglang_processor::TemplateError::Renderer { ref message })
                if message.contains("invalid chat_template_kwargs.thinking_effort")
        ),
        "expected Renderer error for invalid thinking_effort, got: {invalid_err:#}"
    );

    // Without config.json, display-name fallback must still select K3.1.
    std::fs::remove_file(fixture.path().join("config.json")).unwrap();
    let no_config = ChatFormatter::load("moonshotai/Kimi-K3.1", path)
        .unwrap()
        .unwrap();
    let err = no_config.encode(&tokenizer, &medium_req).unwrap_err();
    assert!(
        matches!(
            err.downcast_ref::<sglang_processor::TemplateError>(),
            Some(sglang_processor::TemplateError::NeedsRenderFallback { ref message })
                if message.contains("Kimi K3 formatter:") && message.contains("medium")
        ),
        "expected NeedsRenderFallback via K3.1 display-name fallback, got: {err:#}"
    );
}
