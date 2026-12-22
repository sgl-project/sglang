//! Kimi K3 / K3.1 multimodal chat rendering tests against the official
//! Hugging Face `moonshotai/Kimi-K3.1-Pro` (`encoding_k3.py`) contract.

#![cfg(feature = "render")]

use std::collections::HashMap;

use serde_json::json;
use sglang_processor::{ChatFormatter, MediaKind, TemplateError};

const IMAGE_SLOT: &str = "<|media_pad|>";

#[test]
fn media_placeholders_declares_kimi_media_pad() {
    let formatter = ChatFormatter::KimiK3;
    let placeholders = formatter.media_placeholders();
    assert_eq!(placeholders.image, Some(IMAGE_SLOT));
    assert_eq!(placeholders.video, None);
    assert_eq!(placeholders.audio, None);
}

#[test]
fn renders_single_and_multi_image_chats_with_control_segments() {
    let formatter = ChatFormatter::KimiK3;
    let request = json!({
        "model": "moonshotai/Kimi-K3.1-Pro",
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Compare "},
                    {"type": "text", "text": "these: "},
                    {"type": "image_url", "image_url": {"url": "https://example.com/a.png", "detail": "high"}},
                    {"type": "input_text", "text": " and "},
                    {"type": "input_image", "image_url": "https://example.com/b.jpg", "detail": "low"},
                    {"type": "image", "image": "data:image/png;base64,AAAA"},
                ]
            }
        ]
    });

    let rendered = formatter
        .render_request_with_media(request, &HashMap::new())
        .expect("image chat should render");

    assert!(rendered.prefix.is_empty());
    assert_eq!(rendered.placeholders.image, Some(IMAGE_SLOT));
    assert_eq!(rendered.media.len(), 3);
    assert_eq!(rendered.media[0].kind, MediaKind::Image);
    assert_eq!(rendered.media[0].source, "https://example.com/a.png");
    assert_eq!(
        rendered.media[0].options.get("detail"),
        Some(&json!("high"))
    );
    assert_eq!(rendered.media[1].source, "https://example.com/b.jpg");
    assert_eq!(rendered.media[1].options.get("detail"), Some(&json!("low")));
    assert_eq!(rendered.media[2].source, "data:image/png;base64,AAAA");

    let segments = rendered
        .prompt
        .segments()
        .expect("Kimi K3 prompt must preserve special-token segments");
    let control_slots = segments
        .iter()
        .filter(|seg| seg.allow_special && seg.text == IMAGE_SLOT)
        .count();
    assert_eq!(control_slots, 3);

    // Consecutive text parts ("Compare " and "these: ") stay separate segments
    // so BPE tokenization matches HF `encoding_k3.py` per-segment encoding.
    assert!(
        segments
            .iter()
            .any(|seg| !seg.allow_special && seg.text == "Compare ")
    );
    assert!(
        segments
            .iter()
            .any(|seg| !seg.allow_special && seg.text == "these: ")
    );
}

#[test]
fn literal_media_pad_in_user_text_stays_ordinary_text() {
    let formatter = ChatFormatter::KimiK3;
    let request = json!({
        "model": "moonshotai/Kimi-K3.1-Pro",
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Literal <|media_pad|> and <|kimi_image_placeholder|>"},
                    {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}},
                ]
            }
        ]
    });

    let rendered = formatter
        .render_request_with_media(request, &HashMap::new())
        .expect("literal placeholder in text must not collide with control slot");
    assert_eq!(rendered.media.len(), 1);

    let segments = rendered.prompt.segments().unwrap();
    let control_slots = segments
        .iter()
        .filter(|seg| seg.allow_special && seg.text == IMAGE_SLOT)
        .count();
    assert_eq!(control_slots, 1);

    // User text containing `<|media_pad|>` is encoded with `allow_special = false`
    // and `<|kimi_image_placeholder|>` is neutralized.
    assert!(segments.iter().any(|seg| {
        !seg.allow_special
            && seg.text.contains("<|media_pad|>")
            && seg.text.contains("<| kimi_image_placeholder |>")
    }));
}

#[test]
fn text_only_render_request_still_declines_images() {
    let formatter = ChatFormatter::KimiK3;
    let request = json!({
        "model": "moonshotai/Kimi-K3.1-Pro",
        "messages": [{
            "role": "user",
            "content": [
                {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}
            ]
        }]
    });
    assert!(matches!(
        formatter.render_request(request, &HashMap::new()),
        Err(TemplateError::NeedsRenderFallback { .. })
    ));
}

#[test]
fn declines_video_audio_and_continue_final_message_with_images() {
    let formatter = ChatFormatter::KimiK3;

    let video_req = json!({
        "model": "moonshotai/Kimi-K3.1-Pro",
        "messages": [{
            "role": "user",
            "content": [{"type": "video_url", "video_url": {"url": "https://example.com/v.mp4"}}]
        }]
    });
    assert!(matches!(
        formatter.render_request_with_media(video_req, &HashMap::new()),
        Err(TemplateError::NeedsRenderFallback { .. })
    ));

    let continue_req = json!({
        "model": "moonshotai/Kimi-K3.1-Pro",
        "continue_final_message": true,
        "messages": [
            {
                "role": "user",
                "content": [{"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}]
            },
            {
                "role": "assistant",
                "content": "partial"
            }
        ]
    });
    assert!(matches!(
        formatter.render_request_with_media(continue_req, &HashMap::new()),
        Err(TemplateError::NeedsRenderFallback { .. })
    ));
}

#[test]
fn rejects_image_part_without_url() {
    let formatter = ChatFormatter::KimiK3;
    let missing_url = json!({
        "model": "moonshotai/Kimi-K3.1-Pro",
        "messages": [{
            "role": "user",
            "content": [{"type": "image_url", "image_url": {"detail": "high"}}]
        }]
    });
    assert!(matches!(
        formatter.render_request_with_media(missing_url, &HashMap::new()),
        Err(TemplateError::Renderer { .. })
    ));
}

#[test]
fn maps_minimal_reasoning_effort_and_declines_ambiguous_medium_for_media() {
    let formatter = ChatFormatter::KimiK3;
    let minimal = json!({
        "model": "moonshotai/Kimi-K3.1-Pro",
        "reasoning_effort": "minimal",
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": "x"},
                {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}
            ]
        }]
    });
    let rendered = formatter
        .render_request_with_media(minimal, &HashMap::new())
        .expect("minimal effort should map to low");
    assert!(rendered.prompt.as_str().contains("`thinking_effort=low`"));

    let medium = json!({
        "model": "moonshotai/Kimi-K3.1-Pro",
        "reasoning_effort": "medium",
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": "x"},
                {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}
            ]
        }]
    });
    assert!(matches!(
        formatter.render_request_with_media(medium, &HashMap::new()),
        Err(TemplateError::NeedsRenderFallback { .. })
    ));
}

#[test]
fn preserves_split_text_parts_without_merging_into_placeholder() {
    let formatter = ChatFormatter::KimiK3;
    let split_placeholder = json!({
        "model": "moonshotai/Kimi-K3.1-Pro",
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": "<|kimi_image_"},
                {"type": "text", "text": "placeholder|>"}
            ]
        }]
    });
    let (prompt, _) = formatter
        .render_request(split_placeholder, &HashMap::new())
        .expect("split text parts should render");
    let segments = prompt.segments().unwrap();
    assert!(
        segments
            .iter()
            .any(|seg| !seg.allow_special && seg.text == "<|kimi_image_")
    );
    assert!(
        segments
            .iter()
            .any(|seg| !seg.allow_special && seg.text == "placeholder|>")
    );
}
