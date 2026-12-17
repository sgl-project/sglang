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

pub(crate) use crate::chat_protocol::is_media_part_type;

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
}
