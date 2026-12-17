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
    /// Stable identity key for cache/affinity routing combining `source` with
    /// normalized per-item preprocessing `options` (sorted canonically by key).
    ///
    /// Mirrors `media_preprocess_kwargs` in
    /// `python/sglang/srt/multimodal/cache/identity.py`: drops `null` values,
    /// empty objects, and default `"detail": "auto"` (or `""`), and
    /// canonicalizes equivalent integral representations (`560`, `560.0`,
    /// `"560"` for known integer option fields). When no non-default options
    /// remain, returns `source` unchanged.
    pub fn identity_key(&self) -> String {
        if self.options.is_empty() {
            return self.source.clone();
        }
        let sorted: std::collections::BTreeMap<&str, Value> = self
            .options
            .iter()
            .filter_map(|(k, v)| {
                let key = k.as_str();
                if v.is_null() || v.as_object().is_some_and(Map::is_empty) {
                    return None;
                }
                if key == "detail" && matches!(v.as_str(), Some("auto" | "")) {
                    return None;
                }
                let normalized = normalize_option_value(key, v);
                Some((key, normalized))
            })
            .collect();
        if sorted.is_empty() {
            return self.source.clone();
        }
        let opts = serde_json::to_string(&sorted).unwrap_or_default();
        format!("{}\0{opts}", self.source)
    }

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
    let parts = (messages.as_array().into_iter().flatten())
        .filter_map(|message| message.get("content")?.as_array())
        .flatten()
        .filter(|part| matches!(part["type"].as_str(), Some("image_url" | "input_image")));
    parts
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

/// `image_url` is an object with `url`, or (the flat form) the URL itself.
fn image_url(part: &Value) -> Option<&str> {
    match &part["image_url"] {
        Value::String(url) => Some(url),
        object => object["url"].as_str(),
    }
}

fn normalize_option_value(key: &str, value: &Value) -> Value {
    match value {
        Value::Number(n) => {
            if n.is_u64() || n.is_i64() {
                return value.clone();
            }
            if let Some(f) = n.as_f64()
                && f.is_finite()
                && f.fract() == 0.0
                && f >= 0.0
                && f <= (u64::MAX as f64)
            {
                return Value::from(f as u64);
            }
            value.clone()
        }
        Value::String(s)
            if matches!(key, "max_long_side_pixel" | "max_dynamic_patch")
                && s.trim().parse::<u64>().is_ok() =>
        {
            Value::from(s.trim().parse::<u64>().unwrap())
        }
        _ => value.clone(),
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
    fn identity_key_incorporates_canonical_options() {
        let plain = MediaRef::from_image_url(&json!({"url": "https://ex/a.png"})).unwrap();
        assert_eq!(plain.identity_key(), "https://ex/a.png");

        let opt560 = MediaRef::from_image_url(&json!({
            "url": "https://ex/a.png",
            "max_long_side_pixel": 560,
            "detail": "high"
        }))
        .unwrap();
        let opt560_reordered = MediaRef::from_image_url(&json!({
            "detail": "high",
            "max_long_side_pixel": 560,
            "url": "https://ex/a.png"
        }))
        .unwrap();
        let opt1120 = MediaRef::from_image_url(&json!({
            "url": "https://ex/a.png",
            "max_long_side_pixel": 1120,
            "detail": "high"
        }))
        .unwrap();

        assert_eq!(opt560.identity_key(), opt560_reordered.identity_key());
        assert_ne!(opt560.identity_key(), opt1120.identity_key());
        assert_ne!(plain.identity_key(), opt560.identity_key());

        let with_defaults = MediaRef::from_image_url(&json!({
            "url": "https://ex/a.png",
            "detail": "auto",
            "max_dynamic_patch": null,
            "extra": {}
        }))
        .unwrap();
        assert_eq!(with_defaults.identity_key(), plain.identity_key());

        let opt560_float = MediaRef::from_image_url(&json!({
            "url": "https://ex/a.png",
            "max_long_side_pixel": 560.0,
            "detail": "high"
        }))
        .unwrap();
        let opt560_str = MediaRef::from_image_url(&json!({
            "url": "https://ex/a.png",
            "max_long_side_pixel": "560",
            "detail": "high"
        }))
        .unwrap();
        assert_eq!(opt560.identity_key(), opt560_float.identity_key());
        assert_eq!(opt560.identity_key(), opt560_str.identity_key());
    }
}
