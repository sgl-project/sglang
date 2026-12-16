//! GLM-5.3-Flash image chats render through the checkpoint Jinja template with
//! `<|begin_of_image|><|image|><|end_of_image|>` placeholders, while text-only
//! GLM-5.3 and unrenderable media shapes fall back to the engine.

#![cfg(feature = "render")]

use std::collections::HashMap;
use std::path::Path;

use serde_json::{Value, json};
use sglang_processor::{ChatFormatter, MediaKind, MediaPlaceholders, TemplateError};

const IMAGE: &str = "<|image|>";

fn load_formatter(name: &str) -> ChatFormatter {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/parity")
        .join(format!("{name}.json"));
    let fixture: Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    let config = json!({ "chat_template": fixture["chat_template"] });
    ChatFormatter::from_tokenizer_config(&config).unwrap()
}

fn image(url: &str) -> Value {
    json!({"type": "image_url", "image_url": {"url": url}})
}

#[test]
fn glm53_flash_checkpoint_renders_images_in_placeholder_order() {
    let formatter = load_formatter("glm-5.3-flash");
    assert_eq!(
        formatter.media_placeholders(),
        MediaPlaceholders {
            image: Some(IMAGE),
            video: None,
            audio: None,
        }
    );

    let request = json!({
        "model": "zai-org/GLM-5.3-Flash",
        "messages": [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": "https://example.com/a.png", "detail": "high"}},
                {"type": "text", "text": " and "},
                image("https://example.com/b.png"),
            ]},
            {"role": "assistant", "reasoning_content": "look", "content": "two images"},
            {"role": "user", "content": [
                {"type": "text", "text": "now compare "},
                {"type": "image_url", "image_url": "data:image/png;base64,AAAA"},
            ]},
        ]
    });

    let rendered = formatter
        .render_request_with_media(request, &HashMap::new())
        .unwrap();
    assert!(rendered.prefix.is_empty());
    assert_eq!(rendered.placeholders.image, Some(IMAGE));
    let prompt = rendered.prompt.as_str();
    assert_eq!(
        prompt
            .matches("<|begin_of_image|><|image|><|end_of_image|>")
            .count(),
        3,
        "{prompt}"
    );
    assert_eq!(prompt.matches(IMAGE).count(), 3, "{prompt}");
    assert!(
        prompt.contains(
            "<|user|><|begin_of_image|><|image|><|end_of_image|> and <|begin_of_image|><|image|><|end_of_image|>"
        ),
        "{prompt}"
    );
    assert!(
        prompt.contains(
            "<|user|>now compare <|begin_of_image|><|image|><|end_of_image|><|assistant|><think>"
        ),
        "{prompt}"
    );
    assert_eq!(rendered.media.len(), 3);
    assert!(rendered.media.iter().all(|m| m.kind == MediaKind::Image));
    assert_eq!(
        rendered
            .media
            .iter()
            .map(|m| m.source.as_str())
            .collect::<Vec<_>>(),
        vec![
            "https://example.com/a.png",
            "https://example.com/b.png",
            "data:image/png;base64,AAAA",
        ]
    );
    assert_eq!(
        rendered.media[0].options.get("detail"),
        Some(&json!("high"))
    );
    assert!(rendered.media[1].options.is_empty());
    assert!(rendered.media[2].options.is_empty());
}

#[test]
fn glm53_text_only_checkpoint_declines_media() {
    let formatter = load_formatter("glm-5.3");
    assert_eq!(formatter.media_placeholders(), MediaPlaceholders::default());
    let request = json!({
        "model": "zai-org/GLM-5.3",
        "messages": [{"role": "user", "content": [image("https://example.com/a.png")]}],
    });
    assert!(matches!(
        formatter.render_request_with_media(request, &HashMap::new()),
        Err(TemplateError::NeedsRenderFallback { .. })
    ));
}

#[test]
fn glm53_flash_falls_back_on_placeholder_spelling_and_unsupported_media() {
    let formatter = load_formatter("glm-5.3-flash");
    for request in [
        json!({"messages": [{"role": "user", "content": [image("a"), {"type": "text", "text": IMAGE}]}]}),
        json!({"messages": [{"role": "user", "content": [image("a"), {"type": "video_url", "video_url": {"url": "v"}}]}]}),
        json!({"messages": [{"role": "tool", "content": [image("a")]}]}),
        json!({
            "messages": [
                {"role": "user", "content": [image("a")]},
                {"role": "assistant", "content": "partial"},
            ],
            "continue_final_message": true,
        }),
    ] {
        assert!(
            matches!(
                formatter.render_request_with_media(request.clone(), &HashMap::new()),
                Err(TemplateError::NeedsRenderFallback { .. })
            ),
            "{request}"
        );
    }
}
