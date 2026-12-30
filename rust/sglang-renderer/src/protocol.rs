use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

use crate::error::RenderError;
use crate::vision::{ImageGrid, VisionConfig, resolve_image_grid};

/// Synthetic URL prefix used when rewriting `image_metadata` parts into
/// standard `image_url` parts for `sglang-processor`.
pub const SYNTHETIC_IMAGE_URL_PREFIX: &str = "https://sglang-renderer.invalid/image/";

#[derive(Debug, Clone, Deserialize)]
pub struct ImageMetadataInput {
    #[serde(default)]
    pub width: u32,
    #[serde(default)]
    pub height: u32,
    pub content_hash: String,
    #[serde(default)]
    pub grid_h: Option<u32>,
    #[serde(default)]
    pub grid_w: Option<u32>,
    #[serde(default)]
    pub vit_h: Option<u32>,
    #[serde(default)]
    pub vit_w: Option<u32>,
}

/// Resolved multimodal span in `input_ids`; `offset_start` and `offset_end` are
/// inclusive indices matching Python `MultimodalDataItem.offsets`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MmItem {
    pub modality: String,
    pub offset_start: usize,
    pub offset_end: usize,
    pub num_tokens: usize,
    pub content_hash: String,
    pub grid_h: u32,
    pub grid_w: u32,
    pub vit_h: u32,
    pub vit_w: u32,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RenderResponse {
    pub input_ids: Vec<u32>,
    pub mm_items: Vec<MmItem>,
    pub stop: Vec<String>,
    pub stop_token_ids: Vec<u32>,
    pub require_reasoning: bool,
    pub initial_reasoning_state: Option<String>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct HealthResponse {
    pub status: &'static str,
}

#[derive(Debug, Serialize)]
pub struct ErrorResponse {
    pub error: ErrorBody,
}

#[derive(Debug, Serialize)]
pub struct ErrorBody {
    pub message: String,
    #[serde(rename = "type")]
    pub kind: &'static str,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ResolvedImageMetadata {
    pub content_hash: String,
    pub grid: ImageGrid,
}

/// Walk `messages` in request order, resolving every `image_metadata` content
/// part and rewriting it in place to a synthetic `image_url` part whose URL
/// encodes its index in the returned vector.
pub fn extract_and_rewrite_image_metadata(
    request: &mut Value,
    vision: &VisionConfig,
) -> Result<Vec<ResolvedImageMetadata>, RenderError> {
    let Some(messages) = request.get_mut("messages").and_then(Value::as_array_mut) else {
        return Ok(Vec::new());
    };
    let mut resolved = Vec::new();
    for (msg_idx, message) in messages.iter_mut().enumerate() {
        let Some(parts) = message.get_mut("content").and_then(Value::as_array_mut) else {
            continue;
        };
        for (part_idx, part) in parts.iter_mut().enumerate() {
            let Some(kind) = part.get("type").and_then(Value::as_str) else {
                continue;
            };
            match kind {
                "image_metadata" => {
                    let raw_meta = part.get("image_metadata").ok_or_else(|| {
                        RenderError::BadRequest(format!(
                            "messages[{msg_idx}].content[{part_idx}] missing image_metadata object"
                        ))
                    })?;
                    let meta: ImageMetadataInput =
                        serde_json::from_value(raw_meta.clone()).map_err(|err| {
                            RenderError::BadRequest(format!(
                                "invalid image_metadata at messages[{msg_idx}].content[{part_idx}]: {err}"
                            ))
                        })?;
                    let grid = resolve_image_grid(&meta, vision)?;
                    let idx = resolved.len();
                    resolved.push(ResolvedImageMetadata {
                        content_hash: meta.content_hash,
                        grid,
                    });
                    *part = json!({
                        "type": "image_url",
                        "image_url": {
                            "url": format!("{SYNTHETIC_IMAGE_URL_PREFIX}{idx}"),
                        }
                    });
                }
                "image_url" | "input_image" => {
                    return Err(RenderError::BadRequest(format!(
                        "messages[{msg_idx}].content[{part_idx}] uses '{kind}'; CPU renderer requires 'image_metadata' parts"
                    )));
                }
                _ => {}
            }
        }
    }
    Ok(resolved)
}

/// Map synthetic URLs returned by a formatter back to their resolved metadata
/// in the exact placeholder order emitted into the prompt.
pub fn order_images_by_sources(
    sources: &[String],
    resolved: &[ResolvedImageMetadata],
) -> Result<Vec<ResolvedImageMetadata>, RenderError> {
    sources
        .iter()
        .map(|source| {
            let index = source
                .strip_prefix(SYNTHETIC_IMAGE_URL_PREFIX)
                .and_then(|s| s.parse::<usize>().ok())
                .ok_or_else(|| {
                    RenderError::Internal(format!(
                        "unexpected image source from renderer: {source}"
                    ))
                })?;
            resolved.get(index).cloned().ok_or_else(|| {
                RenderError::Internal(format!(
                    "image index {index} out of bounds for {} images",
                    resolved.len()
                ))
            })
        })
        .collect()
}

/// Expand each `image_token_id` placeholder in `raw_ids` into `num_tokens`
/// copies and record inclusive `[offset_start, offset_end]` metadata spans.
pub fn expand_image_placeholders(
    raw_ids: &[u32],
    image_token_id: u32,
    images: &[ResolvedImageMetadata],
) -> Result<(Vec<u32>, Vec<MmItem>), RenderError> {
    let extra_tokens: usize = images
        .iter()
        .map(|img| img.grid.num_tokens.saturating_sub(1))
        .sum();
    let mut expanded = Vec::with_capacity(raw_ids.len() + extra_tokens);
    let mut mm_items = Vec::with_capacity(images.len());
    let mut image_iter = images.iter();

    for &token in raw_ids {
        if token != image_token_id {
            expanded.push(token);
            continue;
        }
        let image = image_iter.next().ok_or_else(|| {
            RenderError::BadRequest(format!(
                "prompt contains more image placeholders than provided images ({})",
                images.len()
            ))
        })?;
        let num_tokens = image.grid.num_tokens;
        let offset_start = expanded.len();
        expanded.extend(std::iter::repeat_n(image_token_id, num_tokens));
        let offset_end = offset_start + num_tokens - 1;
        mm_items.push(MmItem {
            modality: "image".to_owned(),
            offset_start,
            offset_end,
            num_tokens,
            content_hash: image.content_hash.clone(),
            grid_h: image.grid.grid_h,
            grid_w: image.grid.grid_w,
            vit_h: image.grid.vit_h,
            vit_w: image.grid.vit_w,
        });
    }

    let remaining = image_iter.count();
    if remaining != 0 {
        return Err(RenderError::BadRequest(format!(
            "prompt has {} image placeholders but {} image_metadata parts were provided",
            images.len() - remaining,
            images.len()
        )));
    }
    Ok((expanded, mm_items))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn expand_image_placeholders_produces_exact_inclusive_offsets() {
        let img0 = ResolvedImageMetadata {
            content_hash: "hash0".into(),
            grid: ImageGrid {
                vit_h: 6,
                vit_w: 6,
                grid_h: 2,
                grid_w: 2,
                num_tokens: 8,
            },
        };
        let img1 = ResolvedImageMetadata {
            content_hash: "hash1".into(),
            grid: ImageGrid {
                vit_h: 9,
                vit_w: 12,
                grid_h: 3,
                grid_w: 4,
                num_tokens: 17,
            },
        };
        let image_token_id = 129_264;
        let raw_ids = vec![0, 10, image_token_id, 20, 21, image_token_id, 30];
        let (expanded, items) =
            expand_image_placeholders(&raw_ids, image_token_id, &[img0, img1]).unwrap();

        assert_eq!(expanded.len(), 5 + 8 + 17);
        assert_eq!(items.len(), 2);

        assert_eq!(items[0].modality, "image");
        assert_eq!(items[0].offset_start, 2);
        assert_eq!(items[0].offset_end, 9);
        assert_eq!(items[0].num_tokens, 8);
        assert_eq!(items[0].content_hash, "hash0");
        assert!(
            expanded[items[0].offset_start..=items[0].offset_end]
                .iter()
                .all(|&id| id == image_token_id)
        );
        assert_eq!(expanded[1], 10);
        assert_eq!(expanded[10], 20);
        assert_eq!(expanded[11], 21);

        assert_eq!(items[1].offset_start, 12);
        assert_eq!(items[1].offset_end, 28);
        assert_eq!(items[1].num_tokens, 17);
        assert_eq!(items[1].content_hash, "hash1");
        assert!(
            expanded[items[1].offset_start..=items[1].offset_end]
                .iter()
                .all(|&id| id == image_token_id)
        );
        assert_eq!(expanded[29], 30);
    }

    #[test]
    fn expand_image_placeholders_rejects_count_mismatch() {
        let img = ResolvedImageMetadata {
            content_hash: "h".into(),
            grid: ImageGrid {
                vit_h: 3,
                vit_w: 3,
                grid_h: 1,
                grid_w: 1,
                num_tokens: 4,
            },
        };
        assert!(expand_image_placeholders(&[1, 99, 99], 99, std::slice::from_ref(&img)).is_err());
        assert!(expand_image_placeholders(&[1, 2], 99, std::slice::from_ref(&img)).is_err());
    }
}
