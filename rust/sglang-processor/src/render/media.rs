//! Media rendering types and helpers for chat prompts.

use dynamo_renderer::RenderedPrompt;
use serde_json::{Map, Value};

/// Modality of a media item referenced by a placeholder in [`MediaPrompt`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MediaKind {
    Image,
    Video,
    Audio,
}

/// One media item referenced by a placeholder in [`MediaPrompt::prompt`].
#[derive(Debug, Clone, PartialEq)]
pub struct MediaRef {
    pub kind: MediaKind,
    /// URL, `data:` URL, file path, or bare base64 as carried by the request.
    pub source: String,
    /// Request-level options alongside the source (for example `detail` or
    /// `max_long_side_pixel`).
    pub options: Map<String, Value>,
}

impl MediaRef {
    /// Parse an OpenAI `image_url` field (`{"url": ..., ...}` or a flat URL
    /// string) into an image [`MediaRef`].
    pub(crate) fn from_image_url(value: &Value) -> Option<Self> {
        match value {
            Value::String(url) => Some(Self {
                kind: MediaKind::Image,
                source: url.clone(),
                options: Map::new(),
            }),
            Value::Object(map) => {
                let source = map.get("url")?.as_str()?.to_owned();
                let options = map
                    .iter()
                    .filter(|(key, _)| key.as_str() != "url")
                    .map(|(key, value)| (key.clone(), value.clone()))
                    .collect();
                Some(Self {
                    kind: MediaKind::Image,
                    source,
                    options,
                })
            }
            _ => None,
        }
    }
}

/// Placeholder tokens a formatter emits for each supported modality.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct MediaPlaceholders {
    pub image: Option<&'static str>,
    pub video: Option<&'static str>,
    pub audio: Option<&'static str>,
}

/// A chat prompt rendered with media placeholders, together with the media
/// items those placeholders refer to, in placeholder order.
#[derive(Debug)]
pub struct MediaPrompt {
    pub prompt: RenderedPrompt,
    pub prefix: String,
    pub media: Vec<MediaRef>,
    pub placeholders: MediaPlaceholders,
}

/// The source (URL, `data:` URL, file path or bare base64) of every image part
/// of `messages`, in message order then part order, any role. Mirrors
/// `parser/jinja_template_utils.py::process_content_for_template_format` (the
/// "openai" content format), which builds `image_data` from the same walk and
/// fails on an image part without a URL.
pub fn extract_images(messages: &Value) -> Result<Vec<String>, String> {
    image_parts(messages)
        .map(|part| {
            image_url(part)
                .map(str::to_owned)
                .ok_or_else(|| "image content part has no image_url url".to_owned())
        })
        .collect()
}

/// The source of every `video_url` part of `messages`, in message order then
/// part order, as `process_content_for_template_format` builds `video_data`;
/// a part without a URL fails, as there.
pub fn extract_videos(messages: &Value) -> Result<Vec<String>, String> {
    let parts = (messages.as_array().into_iter().flatten())
        .filter_map(|message| message.get("content")?.as_array())
        .flatten()
        .filter(|part| part["type"] == "video_url");
    parts
        .map(|part| {
            (part["video_url"]["url"].as_str())
                .map(str::to_owned)
                .ok_or_else(|| "video content part has no video_url url".to_owned())
        })
        .collect()
}

/// Whether any message in `messages` contains an `image_url` or `input_image` content part.
pub fn has_image_parts(messages: &Value) -> bool {
    image_parts(messages).next().is_some()
}

fn image_parts(messages: &Value) -> impl Iterator<Item = &Value> {
    (messages.as_array().into_iter().flatten())
        .filter_map(|message| message.get("content")?.as_array())
        .flatten()
        .filter(|part| matches!(part["type"].as_str(), Some("image_url" | "input_image")))
}
/// `image_url` is an object with `url`, or (the flat form) the URL itself.
fn image_url(part: &Value) -> Option<&str> {
    match &part["image_url"] {
        Value::String(url) => Some(url),
        object => object["url"].as_str(),
    }
}

/// The media fields in Python's ChatCompletionMessageContentPart. These
/// checks apply even when supplied token IDs bypass media preprocessing.
pub(super) fn valid_content_part(part: &Value, is_assistant: bool) -> bool {
    use crate::chat_protocol::{optional, pydantic_int, text_or_assistant_thinking_part};

    const PATCH_INT_FIELDS: [&str; 3] = [
        "max_dynamic_patch",
        "min_dynamic_patch",
        "max_long_side_pixel",
    ];
    let Some(fields) = part.as_object() else {
        return false;
    };
    let integer = |value: &Value| pydantic_int(value).is_some();
    let valid_image = |image: &Value| {
        image.is_string()
            || image.as_object().is_some_and(|fields| {
                image["url"].is_string()
                    && optional(fields, "detail", |detail| {
                        matches!(detail.as_str(), Some("auto" | "default" | "low" | "high"))
                    })
                    && PATCH_INT_FIELDS
                        .iter()
                        .all(|key| optional(fields, key, integer))
                    && optional(fields, "content_hash", |digest| {
                        digest
                            .as_str()
                            .and_then(|digest| digest.strip_prefix("sha256:"))
                            .is_some_and(|hex| {
                                hex.len() == 64 && hex.bytes().all(|b| b.is_ascii_hexdigit())
                            })
                    })
            })
    };
    match part["type"].as_str() {
        Some("image_url") => {
            valid_image(&part["image_url"])
                && optional(fields, "modalities", |m| {
                    matches!(m.as_str(), Some("image" | "multi-images" | "video"))
                })
        }
        Some("video_url") => part["video_url"].as_object().is_some_and(|video| {
            part["video_url"]["url"].is_string()
                && optional(video, "fps", positive_fps)
                && ["max_frames", "max_tokens_per_frame", "max_image_tokens"]
                    .iter()
                    .all(|key| optional(video, key, |v| pydantic_int(v).is_some_and(|n| n > 0)))
                && PATCH_INT_FIELDS
                    .iter()
                    .all(|key| optional(video, key, integer))
        }),
        Some("audio_url") => part["audio_url"]["url"].is_string(),
        Some("input_audio") => {
            part["input_audio"]["data"].is_string()
                && matches!(part["input_audio"]["format"].as_str(), Some("wav" | "mp3"))
        }
        _ => text_or_assistant_thinking_part(part, is_assistant),
    }
}

fn positive_fps(value: &Value) -> bool {
    crate::chat_protocol::pydantic_float(value).is_some_and(|fps| fps > 0.0 && fps.is_finite())
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn collects_images_in_message_then_part_order_for_any_role() {
        let messages = json!([
            {"role": "system", "content": [{"type": "image_url", "image_url": {"url": "a"}}]},
            {"role": "user", "content": "text only"},
            {"role": "user", "content": [
                {"type": "text", "text": "hi"},
                {"type": "input_image", "image_url": "b"},
                {"type": "video_url", "video_url": {"url": "c"}},
                {"type": "image_url", "image_url": {"url": "d", "detail": "high"}},
            ]},
            {"role": "tool", "content": [{"type": "image_url", "image_url": {"url": "e"}}]},
        ]);
        assert_eq!(extract_images(&messages).unwrap(), ["a", "b", "d", "e"]);
        assert!(
            extract_images(&json!([{"role": "user", "content": "x"}]))
                .unwrap()
                .is_empty()
        );
    }

    /// An image part without a URL (say, only a `uuid`) fails the request, as
    /// in Python, rather than leaving its placeholder without an image.
    #[test]
    fn refuses_image_part_without_url() {
        for part in [
            json!({"type": "image_url", "image_url": null, "uuid": "cached"}),
            json!({"type": "image_url", "image_url": {"detail": "high"}}),
            json!({"type": "input_image"}),
        ] {
            let messages = json!([{"role": "user", "content": [part]}]);
            assert!(extract_images(&messages).is_err(), "{messages}");
        }
    }

    #[test]
    fn has_image_parts_matches_only_image_part_types() {
        for messages in [
            json!([{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "a"}}]}]),
            json!([{"role": "system", "content": [{"type": "input_image", "image_url": "b"}]}]),
            json!([
                {"role": "user", "content": "hi"},
                {"role": "tool", "content": [{"type": "text", "text": "x"}, {"type": "image_url"}]},
            ]),
        ] {
            assert!(has_image_parts(&messages), "{messages}");
        }
        for messages in [
            json!("not-an-array"),
            json!([]),
            json!([{"role": "user", "content": "plain text"}]),
            json!([{"role": "user", "content": [
                {"type": "text", "text": "hi"},
                {"type": "video_url", "video_url": {"url": "v"}},
                {"type": "audio_url", "audio_url": {"url": "a"}},
                {"type": "input_audio", "input_audio": {"data": "AA==", "format": "wav"}},
                {"type": "file", "file": {"file_id": "f"}},
            ]}]),
        ] {
            assert!(!has_image_parts(&messages), "{messages}");
        }
    }

    #[test]
    fn valid_content_part_matches_protocol() {
        let valid_hash = format!("sha256:{}", "a".repeat(64));
        let valid_parts = [
            json!({"type": "text", "text": "hello"}),
            json!({"type": "tool_reference", "name": "search"}),
            json!({"type": "image_url", "image_url": "https://example.com/a.png"}),
            json!({
                "type": "image_url",
                "image_url": {
                    "url": "https://example.com/a.png",
                    "detail": "default",
                    "max_dynamic_patch": 6,
                    "min_dynamic_patch": "1",
                    "max_long_side_pixel": 1024,
                    "content_hash": valid_hash,
                },
                "modalities": "multi-images",
            }),
            json!({
                "type": "video_url",
                "video_url": {
                    "url": "https://example.com/v.mp4",
                    "fps": "2.5",
                    "max_frames": 16,
                    "max_tokens_per_frame": 256,
                    "max_image_tokens": 4096,
                    "max_dynamic_patch": 4,
                    "min_dynamic_patch": 1,
                    "max_long_side_pixel": 720,
                },
            }),
            json!({"type": "audio_url", "audio_url": {"url": "https://example.com/a.wav"}}),
            json!({"type": "input_audio", "input_audio": {"data": "UklGRg==", "format": "wav"}}),
            json!({"type": "input_audio", "input_audio": {"data": "SUQz", "format": "mp3"}}),
        ];
        for part in valid_parts {
            assert!(
                valid_content_part(&part, false),
                "expected valid part: {part}"
            );
        }
        for part in [
            json!({"type": "thinking", "thinking": "plan"}),
            json!({"type": "reasoning", "text": "step", "thinking": null}),
        ] {
            assert!(
                valid_content_part(&part, true),
                "expected assistant thinking part: {part}"
            );
            assert!(
                !valid_content_part(&part, false),
                "non-assistant must reject thinking part: {part}"
            );
        }

        let invalid_parts = [
            json!("not-an-object"),
            json!({"type": "text", "text": 123}),
            json!({"type": "tool_reference"}),
            json!({"type": "image_url", "image_url": {}}),
            json!({"type": "image_url", "image_url": {"url": "a", "detail": "ultra"}}),
            json!({"type": "image_url", "image_url": {"url": "a", "max_long_side_pixel": 1.5}}),
            json!({"type": "image_url", "image_url": {"url": "a", "content_hash": "sha256:short"}}),
            json!({"type": "image_url", "image_url": {"url": "a", "content_hash": format!("sha256:{}", "z".repeat(64))}}),
            json!({"type": "image_url", "image_url": {"url": "a"}, "modalities": "audio"}),
            json!({"type": "video_url", "video_url": "https://example.com/v.mp4"}),
            json!({"type": "video_url", "video_url": {"url": "v", "fps": 0}}),
            json!({"type": "video_url", "video_url": {"url": "v", "fps": -1.5}}),
            json!({"type": "video_url", "video_url": {"url": "v", "fps": "inf"}}),
            json!({"type": "video_url", "video_url": {"url": "v", "max_frames": 0}}),
            json!({"type": "video_url", "video_url": {"url": "v", "max_tokens_per_frame": -1}}),
            json!({"type": "video_url", "video_url": {"url": "v", "max_image_tokens": 0}}),
            json!({"type": "video_url", "video_url": {"url": "v", "max_dynamic_patch": "bad"}}),
            json!({"type": "audio_url", "audio_url": {}}),
            json!({"type": "input_audio", "input_audio": {"data": "AA==", "format": "ogg"}}),
            json!({"type": "input_audio", "input_audio": {"format": "wav"}}),
            json!({"type": "thinking", "thinking": "t", "text": "both"}),
            json!({"type": "reasoning"}),
            json!({"type": "unknown"}),
        ];
        for part in invalid_parts {
            assert!(
                !valid_content_part(&part, true),
                "expected invalid part: {part}"
            );
        }
    }
}
