//! The native preparation boundary uses the original renderer and tokenizer once.
#![cfg(all(feature = "render", feature = "tokenizer"))]
use serde_json::json;
use sglang_processor::dynamo_renderer::RenderedPrompt;
use sglang_processor::dynamo_tokenizers::EncodeSegment;
use sglang_processor::{ChatFormatter, PreparedChat, ProcessorError, TemplateError, TextTokenizer};
use std::sync::atomic::{AtomicUsize, Ordering};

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
        Err(TemplateError::NeedsRenderFallback { .. })
    ));
    assert_eq!(tokenizer.0.load(Ordering::Relaxed), 0);
}

#[test]
fn template_load_errors_and_request_fallbacks_remain_distinct() {
    assert!(matches!(
        ChatFormatter::from_tokenizer_config(&json!({"chat_template":"{% if messages %}"})),
        Err(TemplateError::Renderer { .. })
    ));
    // Bare container interpolation differs between MiniJinja and Python Jinja2.
    // Decline before invoking the tokenizer.
    let formatter = ChatFormatter::from_tokenizer_config(&json!({
        "chat_template":"{{ messages[0] }}"
    }))
    .unwrap();
    let tokenizer = CountingTokenizer::default();
    let request = json!({"messages":[{"role":"user","content":"red"}]});
    assert!(matches!(
        formatter.encode_chat_request(&request, &Default::default(), &tokenizer),
        Err(TemplateError::NeedsRenderFallback { .. })
    ));
    assert_eq!(tokenizer.0.load(Ordering::Relaxed), 0);
}
