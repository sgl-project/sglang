//! The images a chat request carries, in the order SGLang's Python path collects them.

use serde_json::Value;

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

/// Whether an image-aware caller needs the recipe's placeholder positions.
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
pub(super) fn valid_content_part(part: &Value) -> bool {
    use crate::chat_protocol::{optional, pydantic_int, text_part};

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
                    && [
                        "max_dynamic_patch",
                        "min_dynamic_patch",
                        "max_long_side_pixel",
                    ]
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
                && [
                    "max_dynamic_patch",
                    "min_dynamic_patch",
                    "max_long_side_pixel",
                ]
                .iter()
                .all(|key| optional(video, key, integer))
        }),
        Some("audio_url") => part["audio_url"]["url"].is_string(),
        Some("input_audio") => {
            part["input_audio"]["data"].is_string()
                && matches!(part["input_audio"]["format"].as_str(), Some("wav" | "mp3"))
        }
        _ => text_part(part),
    }
}

fn positive_fps(value: &Value) -> bool {
    let number = match value {
        Value::Number(value) => value.as_f64(),
        Value::Bool(value) => Some(f64::from(u8::from(*value))),
        Value::String(value) => crate::chat_protocol::parse_ascii_float(value.trim()),
        _ => None,
    };
    number.is_some_and(|fps| fps > 0.0 && fps.is_finite())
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
}
