// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! Image header metadata parsing and model-agnostic visual token estimation.
//!
//! Used by `mm_prefetch` to record post-EXIF `(width, height)` and `sha256`
//! while raw image bytes are already in memory, and by chat preparation to
//! estimate visual tokens for bucket/context routing and load accounting
//! without coupling to any specific VLM's processor code.

use base64::Engine as _;
use serde_json::Value;
use sha2::{Digest, Sha256};

use super::PrefetchedMedia;

/// Default spatial stride (`patch_size * merge_size`, e.g. `14 * 2 = 28`)
/// shared across mainstream ViT+spatial-merge VLMs (MiniMax-M3, GLM-4V/5.3,
/// Qwen2/3-VL).
const DEFAULT_VISION_STRIDE: usize = 28;
const MIN_IMAGE_TOKENS: usize = 16;
const MAX_IMAGE_TOKENS: usize = 4096;
/// Conservative fallback when an image's dimensions are unavailable (e.g. an
/// un-prefetched HTTP URL or an image whose orientation relies on XMP).
pub const UNKNOWN_IMAGE_TOKENS: usize = 1024;

/// Parsed image header dimensions (post-EXIF transpose) and content digest.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ImageMetadata {
    pub width: u32,
    pub height: u32,
    pub sha256: [u8; 32],
}

impl ImageMetadata {
    /// Format `sha256` as 64 lowercase hex characters.
    pub fn sha256_hex(&self) -> String {
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let mut out = String::with_capacity(64);
        for &b in &self.sha256 {
            out.push(HEX[(b >> 4) as usize] as char);
            out.push(HEX[(b & 0x0f) as usize] as char);
        }
        out
    }
}

/// Reliability of a visual-token estimate.
///
/// `Exact` comes from a model-matched processor rule; `Heuristic` is a
/// model-agnostic approximation that steers routing and load accounting
/// without hard-rejecting valid requests.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TokenEstimate {
    Exact(usize),
    Heuristic(usize),
}

impl TokenEstimate {
    pub fn tokens(self) -> usize {
        match self {
            Self::Exact(n) | Self::Heuristic(n) => n,
        }
    }

    pub fn is_heuristic(self) -> bool {
        matches!(self, Self::Heuristic(_))
    }
}

impl Default for TokenEstimate {
    fn default() -> Self {
        Self::Exact(0)
    }
}

/// Summary of image references and estimated visual tokens in a chat request.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RequestImageTokenEstimate {
    pub image_count: usize,
    pub estimate: TokenEstimate,
    /// Total byte length of `image_url` URL strings scanned from the parsed
    /// request body, or `None` if the body was not parsed. Used to strip inline
    /// Base64 image data from body-length text token estimates when
    /// tokenization is unavailable.
    pub image_url_bytes: Option<usize>,
}

impl RequestImageTokenEstimate {
    pub fn estimated_tokens(&self) -> usize {
        self.estimate.tokens()
    }
}

/// Parse post-EXIF `(width, height)` and compute `sha256` from raw image bytes.
///
/// Returns `None` if the image header is unrecognized, malformed, or carries
/// XMP metadata (which Pillow's `getexif()` also inspects for orientation).
pub fn parse_image_metadata(bytes: &[u8]) -> Option<ImageMetadata> {
    let (width, height) = parse_image_dimensions(bytes)?;
    let digest: [u8; 32] = Sha256::digest(bytes).into();
    Some(ImageMetadata {
        width,
        height,
        sha256: digest,
    })
}

/// Estimate the visual token count for a single image from its `(width, height)`.
///
/// Model-agnostic approximation: `ceil(W / 28) * ceil(H / 28)` clamped to
/// `[16, 4096]`, falling back to [`UNKNOWN_IMAGE_TOKENS`] when dimensions are
/// unknown.
pub fn estimate_image_tokens(dims: Option<(u32, u32)>) -> usize {
    match dims {
        Some((w, h)) if w > 0 && h > 0 => {
            let gw = (w as usize).div_ceil(DEFAULT_VISION_STRIDE);
            let gh = (h as usize).div_ceil(DEFAULT_VISION_STRIDE);
            gw.saturating_mul(gh)
                .clamp(MIN_IMAGE_TOKENS, MAX_IMAGE_TOKENS)
        }
        _ => UNKNOWN_IMAGE_TOKENS,
    }
}

/// Apply optional per-image resize hints from the `image_url` JSON object
/// (currently `max_long_side_pixel`) as a heuristic pre-scaling step.
///
/// Model-specific exact resize rules (grid alignment, min short side, server
/// pixel budgets) belong in a future `sglang-processor` vision profile rather
/// than the generic router layer.
fn apply_resize_hints(
    (w, h): (u32, u32),
    options: Option<&serde_json::Map<String, Value>>,
) -> (u32, u32) {
    let Some(limit) = options
        .and_then(|map| map.get("max_long_side_pixel"))
        .and_then(Value::as_u64)
        .and_then(|v| u32::try_from(v).ok())
        .filter(|&v| v > 0)
    else {
        return (w, h);
    };
    let long_side = w.max(h);
    if long_side <= limit {
        return (w, h);
    }
    let scale = f64::from(limit) / f64::from(long_side);
    let sw = ((f64::from(w) * scale).round() as u32).max(1);
    let sh = ((f64::from(h) * scale).round() as u32).max(1);
    (sw, sh)
}

/// Estimate visual tokens for a single image from its model-agnostic
/// `(width, height)` metadata and per-image request options.
pub fn estimate_image_tokens_with_options(
    dims: Option<(u32, u32)>,
    options: Option<&serde_json::Map<String, Value>>,
) -> TokenEstimate {
    let adjusted = dims.map(|d| apply_resize_hints(d, options));
    TokenEstimate::Heuristic(estimate_image_tokens(adjusted))
}

/// Estimate total visual tokens across all `image_url` parts in `value`.
///
/// Prefers cached `(width, height)` from `prefetched` (O(1), zero base64
/// decoding); for inline `data:` URLs not present in `prefetched`, decodes
/// and inspects the image header.
pub fn estimate_request_image_tokens(
    value: &Value,
    prefetched: Option<&PrefetchedMedia>,
) -> RequestImageTokenEstimate {
    let Some(messages) = value.get("messages").and_then(Value::as_array) else {
        return RequestImageTokenEstimate::default();
    };
    let mut image_count = 0usize;
    let mut total_tokens = 0usize;
    let mut any_heuristic = false;
    let mut url_bytes = 0usize;
    for message in messages {
        let Some(parts) = message.get("content").and_then(Value::as_array) else {
            continue;
        };
        for part in parts {
            if part.get("type").and_then(Value::as_str) != Some("image_url") {
                continue;
            }
            let (url, options) = match part.get("image_url") {
                Some(Value::String(s)) => (Some(s.as_str()), None),
                Some(Value::Object(map)) => (map.get("url").and_then(Value::as_str), Some(map)),
                _ => (None, None),
            };
            if let Some(u) = url {
                url_bytes = url_bytes.saturating_add(u.len());
            }
            let dims = url.and_then(|u| {
                prefetched
                    .and_then(|p| p.metadata_for(u))
                    .map(|m| (m.width, m.height))
                    .or_else(|| parse_data_url_dimensions(u))
            });
            let est = estimate_image_tokens_with_options(dims, options);
            image_count += 1;
            total_tokens = total_tokens.saturating_add(est.tokens());
            any_heuristic |= est.is_heuristic();
        }
    }
    let estimate = if image_count > 0 && any_heuristic {
        TokenEstimate::Heuristic(total_tokens)
    } else {
        TokenEstimate::Exact(total_tokens)
    };
    RequestImageTokenEstimate {
        image_count,
        estimate,
        image_url_bytes: Some(url_bytes),
    }
}

/// Decode a `data:...;base64,...` image URL and parse its post-EXIF `(width, height)`.
pub fn parse_data_url_dimensions(url: &str) -> Option<(u32, u32)> {
    let rest = url.strip_prefix("data:")?;
    let (meta, payload) = rest.split_once(',')?;
    if !meta
        .split(';')
        .any(|tok| tok.eq_ignore_ascii_case("base64"))
    {
        return None;
    }
    let decoded = if payload.bytes().any(|b| b.is_ascii_whitespace()) {
        let clean: Vec<u8> = payload
            .bytes()
            .filter(|b| !b.is_ascii_whitespace())
            .collect();
        base64::engine::general_purpose::STANDARD
            .decode(&clean)
            .ok()?
    } else {
        base64::engine::general_purpose::STANDARD
            .decode(payload)
            .ok()?
    };
    parse_image_dimensions(&decoded)
}

/// Parse post-EXIF `(width, height)` from PNG, JPEG, WebP, GIF, or BMP headers.
///
/// Returns `None` if the format is unrecognized, malformed, or carries XMP
/// metadata (whose `tiff:Orientation` Pillow also honors).
pub fn parse_image_dimensions(bytes: &[u8]) -> Option<(u32, u32)> {
    let (w, h) = if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        parse_png(bytes)?
    } else if bytes.starts_with(&[0xff, 0xd8]) {
        parse_jpeg(bytes)?
    } else if bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
        parse_webp(bytes)?
    } else if bytes.starts_with(b"GIF87a") || bytes.starts_with(b"GIF89a") {
        parse_gif(bytes)?
    } else if bytes.starts_with(b"BM") {
        parse_bmp(bytes)?
    } else {
        return None;
    };
    (w > 0 && h > 0).then_some((w, h))
}

fn apply_exif_orientation(w: u32, h: u32, orientation: Option<u16>) -> (u32, u32) {
    match orientation {
        Some(5..=8) => (h, w),
        _ => (w, h),
    }
}

fn parse_png(bytes: &[u8]) -> Option<(u32, u32)> {
    if bytes.len() < 24 || &bytes[12..16] != b"IHDR" {
        return None;
    }
    let width = u32::from_be_bytes(bytes[16..20].try_into().ok()?);
    let height = u32::from_be_bytes(bytes[20..24].try_into().ok()?);

    let mut pos = 8usize;
    let mut orientation = None;
    while pos + 12 <= bytes.len() {
        let chunk_len = u32::from_be_bytes(bytes[pos..pos + 4].try_into().ok()?) as usize;
        let chunk_type = &bytes[pos + 4..pos + 8];
        let data_start = pos + 8;
        let data_end = data_start.checked_add(chunk_len)?;
        let next_pos = data_end.checked_add(4)?;
        if next_pos > bytes.len() {
            break;
        }
        if chunk_type == b"eXIf" {
            let chunk = &bytes[data_start..data_end];
            let tiff = chunk.strip_prefix(b"Exif\0\0").unwrap_or(chunk);
            orientation = parse_tiff_orientation(tiff);
            if orientation.is_none() && parse_tiff_header_valid(tiff).is_none() {
                return None;
            }
        } else if matches!(chunk_type, b"iTXt" | b"tEXt" | b"zTXt")
            && bytes[data_start..data_end].starts_with(b"XML:com.adobe.xmp\0")
        {
            return None;
        } else if chunk_type == b"IEND" {
            break;
        }
        pos = next_pos;
    }
    Some(apply_exif_orientation(width, height, orientation))
}

fn parse_gif(bytes: &[u8]) -> Option<(u32, u32)> {
    if bytes.len() < 10 {
        return None;
    }
    let width = u16::from_le_bytes(bytes[6..8].try_into().ok()?) as u32;
    let height = u16::from_le_bytes(bytes[8..10].try_into().ok()?) as u32;
    Some((width, height))
}

fn parse_bmp(bytes: &[u8]) -> Option<(u32, u32)> {
    if bytes.len() < 26 {
        return None;
    }
    let dib_size = u32::from_le_bytes(bytes[14..18].try_into().ok()?);
    if dib_size < 40 {
        return None;
    }
    let width = i32::from_le_bytes(bytes[18..22].try_into().ok()?);
    let height = i32::from_le_bytes(bytes[22..26].try_into().ok()?);
    if width <= 0 || height == 0 {
        return None;
    }
    Some((width as u32, height.unsigned_abs()))
}

fn parse_webp(bytes: &[u8]) -> Option<(u32, u32)> {
    if bytes.len() < 25 {
        return None;
    }
    match &bytes[12..16] {
        b"VP8 " => {
            if bytes.len() < 30 || bytes[23..26] != [0x9d, 0x01, 0x2a] {
                return None;
            }
            let w = (u16::from_le_bytes(bytes[26..28].try_into().ok()?) & 0x3fff) as u32;
            let h = (u16::from_le_bytes(bytes[28..30].try_into().ok()?) & 0x3fff) as u32;
            Some((w, h))
        }
        b"VP8L" => {
            if bytes[20] != 0x2f {
                return None;
            }
            let bits = u32::from_le_bytes(bytes[21..25].try_into().ok()?);
            let w = (bits & 0x3fff) + 1;
            let h = ((bits >> 14) & 0x3fff) + 1;
            Some((w, h))
        }
        b"VP8X" => {
            if bytes.len() < 30 {
                return None;
            }
            let w = u32::from_le_bytes([bytes[24], bytes[25], bytes[26], 0]) + 1;
            let h = u32::from_le_bytes([bytes[27], bytes[28], bytes[29], 0]) + 1;
            if (bytes[20] & 0x04) != 0 {
                return None;
            }
            if (bytes[20] & 0x08) == 0 {
                return Some((w, h));
            }
            let mut pos = 12usize;
            let mut exif_orientation: Option<Option<u16>> = None;
            while pos + 8 <= bytes.len() {
                let fourcc = &bytes[pos..pos + 4];
                let chunk_len =
                    u32::from_le_bytes(bytes[pos + 4..pos + 8].try_into().ok()?) as usize;
                let data_start = pos + 8;
                let data_end = data_start.checked_add(chunk_len)?;
                if data_end > bytes.len() {
                    return None;
                }
                if fourcc == b"XMP " {
                    return None;
                }
                if fourcc == b"EXIF" {
                    let chunk = &bytes[data_start..data_end];
                    let tiff = chunk.strip_prefix(b"Exif\0\0").unwrap_or(chunk);
                    let orient = parse_tiff_orientation(tiff);
                    if orient.is_none() && parse_tiff_header_valid(tiff).is_none() {
                        return None;
                    }
                    exif_orientation = Some(orient);
                }
                pos = data_end.checked_add(chunk_len & 1)?;
            }
            Some(apply_exif_orientation(w, h, exif_orientation?))
        }
        _ => None,
    }
}

fn parse_jpeg(bytes: &[u8]) -> Option<(u32, u32)> {
    let mut pos = 2usize;
    let mut exif_orientation: Option<u16> = None;
    let mut dims: Option<(u32, u32)> = None;

    while pos + 1 < bytes.len() {
        while pos < bytes.len() && bytes[pos] == 0xff {
            pos += 1;
        }
        if pos >= bytes.len() {
            break;
        }
        let marker = bytes[pos];
        pos += 1;

        if marker == 0x00 || marker == 0x01 || (0xd0..=0xd9).contains(&marker) {
            if marker == 0xd9 {
                break;
            }
            continue;
        }
        if marker == 0xda {
            break;
        }
        if pos + 2 > bytes.len() {
            break;
        }
        let seg_len = u16::from_be_bytes([bytes[pos], bytes[pos + 1]]) as usize;
        if seg_len < 2 || pos + seg_len > bytes.len() {
            break;
        }
        let seg = &bytes[pos + 2..pos + seg_len];

        if marker == 0xe1 {
            if seg.starts_with(b"http://ns.adobe.com/xap/1.0/\0")
                || seg.starts_with(b"http://ns.adobe.com/xmp/extension/\0")
            {
                return None;
            }
            if exif_orientation.is_none() {
                exif_orientation = seg
                    .strip_prefix(b"Exif\0\0")
                    .and_then(parse_tiff_orientation);
            }
        } else if is_jpeg_sof_marker(marker) && seg.len() >= 5 {
            let height = u16::from_be_bytes([seg[1], seg[2]]) as u32;
            let width = u16::from_be_bytes([seg[3], seg[4]]) as u32;
            dims = Some((width, height));
        }

        pos += seg_len;
    }

    let (w, h) = dims?;
    Some(apply_exif_orientation(w, h, exif_orientation))
}

fn is_jpeg_sof_marker(marker: u8) -> bool {
    matches!(
        marker,
        0xc0..=0xc3 | 0xc5..=0xc7 | 0xc9..=0xcb | 0xcd..=0xcf
    )
}

fn parse_tiff_header_valid(tiff: &[u8]) -> Option<()> {
    if tiff.len() < 8 {
        return None;
    }
    let le = match &tiff[0..2] {
        b"II" => true,
        b"MM" => false,
        _ => return None,
    };
    let magic = if le {
        u16::from_le_bytes([tiff[2], tiff[3]])
    } else {
        u16::from_be_bytes([tiff[2], tiff[3]])
    };
    (magic == 42).then_some(())
}

fn parse_tiff_orientation(tiff: &[u8]) -> Option<u16> {
    parse_tiff_header_valid(tiff)?;
    let le = &tiff[0..2] == b"II";
    let read_u16 = |off: usize| -> Option<u16> {
        let b: [u8; 2] = tiff.get(off..off + 2)?.try_into().ok()?;
        Some(if le {
            u16::from_le_bytes(b)
        } else {
            u16::from_be_bytes(b)
        })
    };
    let read_u32 = |off: usize| -> Option<u32> {
        let b: [u8; 4] = tiff.get(off..off + 4)?.try_into().ok()?;
        Some(if le {
            u32::from_le_bytes(b)
        } else {
            u32::from_be_bytes(b)
        })
    };
    let ifd0 = read_u32(4)? as usize;
    let count = read_u16(ifd0)? as usize;
    for i in 0..count {
        let entry = ifd0.checked_add(2)?.checked_add(i.checked_mul(12)?)?;
        if read_u16(entry)? == 0x0112 && read_u16(entry + 2)? == 3 {
            return read_u16(entry + 8);
        }
    }
    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn make_png(w: u32, h: u32) -> Vec<u8> {
        let mut out = Vec::with_capacity(24);
        out.extend_from_slice(b"\x89PNG\r\n\x1a\n");
        out.extend_from_slice(&13u32.to_be_bytes());
        out.extend_from_slice(b"IHDR");
        out.extend_from_slice(&w.to_be_bytes());
        out.extend_from_slice(&h.to_be_bytes());
        out
    }

    #[test]
    fn estimates_tokens_from_dimensions_and_clamps() {
        assert_eq!(estimate_image_tokens(Some((560, 280))), 200);
        assert_eq!(estimate_image_tokens(Some((1120, 560))), 800);
        assert_eq!(estimate_image_tokens(Some((10, 10))), MIN_IMAGE_TOKENS);
        assert_eq!(estimate_image_tokens(Some((4096, 4096))), MAX_IMAGE_TOKENS);
        assert_eq!(estimate_image_tokens(None), UNKNOWN_IMAGE_TOKENS);
    }

    #[test]
    fn estimates_request_images_from_data_url_and_unknown_http() {
        let b64 = base64::engine::general_purpose::STANDARD.encode(make_png(560, 280));
        let req = json!({
            "model": "m",
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "image_url", "image_url": {"url": format!("data:image/png;base64,{b64}")}},
                    {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}},
                    {"type": "text", "text": "describe"}
                ]
            }]
        });
        let est = estimate_request_image_tokens(&req, None);
        assert_eq!(est.image_count, 2);
        assert_eq!(est.estimated_tokens(), 200 + UNKNOWN_IMAGE_TOKENS);
        assert!(est.estimate.is_heuristic());
    }

    fn make_png_with_chunk(w: u32, h: u32, chunk_type: &[u8; 4], chunk_data: &[u8]) -> Vec<u8> {
        let mut out = Vec::new();
        out.extend_from_slice(b"\x89PNG\r\n\x1a\n");
        out.extend_from_slice(&13u32.to_be_bytes());
        out.extend_from_slice(b"IHDR");
        out.extend_from_slice(&w.to_be_bytes());
        out.extend_from_slice(&h.to_be_bytes());
        out.extend_from_slice(&[8, 2, 0, 0, 0]);
        out.extend_from_slice(&0u32.to_be_bytes());
        out.extend_from_slice(&(chunk_data.len() as u32).to_be_bytes());
        out.extend_from_slice(chunk_type);
        out.extend_from_slice(chunk_data);
        out.extend_from_slice(&0u32.to_be_bytes());
        out.extend_from_slice(&0u32.to_be_bytes());
        out.extend_from_slice(b"IEND");
        out.extend_from_slice(&0u32.to_be_bytes());
        out
    }

    fn make_tiff_orientation(orientation: u16) -> Vec<u8> {
        let mut tiff = Vec::new();
        tiff.extend_from_slice(b"II");
        tiff.extend_from_slice(&42u16.to_le_bytes());
        tiff.extend_from_slice(&8u32.to_le_bytes());
        tiff.extend_from_slice(&1u16.to_le_bytes()); // 1 IFD entry
        tiff.extend_from_slice(&0x0112u16.to_le_bytes()); // Orientation tag
        tiff.extend_from_slice(&3u16.to_le_bytes()); // SHORT
        tiff.extend_from_slice(&1u32.to_le_bytes()); // count = 1
        tiff.extend_from_slice(&orientation.to_le_bytes());
        tiff.extend_from_slice(&0u16.to_le_bytes());
        tiff.extend_from_slice(&0u32.to_le_bytes());
        tiff
    }

    fn make_jpeg(w: u16, h: u16, app1: Option<&[u8]>) -> Vec<u8> {
        let mut out = vec![0xFF, 0xD8];
        if let Some(payload) = app1 {
            out.extend_from_slice(&[0xFF, 0xE1]);
            out.extend_from_slice(&((payload.len() + 2) as u16).to_be_bytes());
            out.extend_from_slice(payload);
        }
        // SOF0
        out.extend_from_slice(&[0xFF, 0xC0, 0x00, 0x0B, 8]);
        out.extend_from_slice(&h.to_be_bytes());
        out.extend_from_slice(&w.to_be_bytes());
        out.extend_from_slice(&[1, 1, 0x11, 0]);
        out.extend_from_slice(&[0xFF, 0xD9]);
        out
    }

    fn make_webp_vp8(w: u16, h: u16) -> Vec<u8> {
        let mut chunk = vec![0u8; 10];
        chunk[3..6].copy_from_slice(&[0x9D, 0x01, 0x2A]);
        chunk[6..8].copy_from_slice(&(w & 0x3FFF).to_le_bytes());
        chunk[8..10].copy_from_slice(&(h & 0x3FFF).to_le_bytes());
        let mut out = Vec::new();
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&((4 + 8 + chunk.len()) as u32).to_le_bytes());
        out.extend_from_slice(b"WEBP");
        out.extend_from_slice(b"VP8 ");
        out.extend_from_slice(&(chunk.len() as u32).to_le_bytes());
        out.extend_from_slice(&chunk);
        out
    }

    fn make_webp_vp8l(w: u32, h: u32) -> Vec<u8> {
        let bits = (w - 1) | ((h - 1) << 14);
        let mut chunk = vec![0x2F];
        chunk.extend_from_slice(&bits.to_le_bytes());
        let mut out = Vec::new();
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&((4 + 8 + chunk.len() + 1) as u32).to_le_bytes());
        out.extend_from_slice(b"WEBP");
        out.extend_from_slice(b"VP8L");
        out.extend_from_slice(&(chunk.len() as u32).to_le_bytes());
        out.extend_from_slice(&chunk);
        out.push(0); // even padding
        out
    }

    fn make_webp_vp8x(
        w: u32,
        h: u32,
        flags: u8,
        extra_chunk: Option<(&[u8; 4], &[u8])>,
    ) -> Vec<u8> {
        let mut vp8x = vec![flags, 0, 0, 0];
        let wm1 = (w - 1).to_le_bytes();
        let hm1 = (h - 1).to_le_bytes();
        vp8x.extend_from_slice(&wm1[..3]);
        vp8x.extend_from_slice(&hm1[..3]);
        let mut body = Vec::new();
        body.extend_from_slice(b"WEBP");
        body.extend_from_slice(b"VP8X");
        body.extend_from_slice(&(vp8x.len() as u32).to_le_bytes());
        body.extend_from_slice(&vp8x);
        if let Some((tag, data)) = extra_chunk {
            body.extend_from_slice(tag);
            body.extend_from_slice(&(data.len() as u32).to_le_bytes());
            body.extend_from_slice(data);
            if data.len() % 2 == 1 {
                body.push(0);
            }
        }
        let mut out = Vec::new();
        out.extend_from_slice(b"RIFF");
        out.extend_from_slice(&(body.len() as u32).to_le_bytes());
        out.extend_from_slice(&body);
        out
    }

    fn make_gif(w: u16, h: u16) -> Vec<u8> {
        let mut out = b"GIF89a".to_vec();
        out.extend_from_slice(&w.to_le_bytes());
        out.extend_from_slice(&h.to_le_bytes());
        out
    }

    fn make_bmp(w: i32, h: i32) -> Vec<u8> {
        let mut out = vec![0u8; 26];
        out[0..2].copy_from_slice(b"BM");
        out[14..18].copy_from_slice(&40u32.to_le_bytes());
        out[18..22].copy_from_slice(&w.to_le_bytes());
        out[22..26].copy_from_slice(&h.to_le_bytes());
        out
    }

    #[test]
    fn parses_metadata_and_sha256_hex() {
        let png = make_png(640, 480);
        let meta = parse_image_metadata(&png).expect("valid png");
        assert_eq!((meta.width, meta.height), (640, 480));
        assert_eq!(meta.sha256_hex().len(), 64);
    }

    #[test]
    fn parses_all_formats_exif_rotation_and_xmp_bailout() {
        // PNG EXIF Orientation=6 swaps dimensions; PNG XMP bails out.
        let png_rot = make_png_with_chunk(560, 280, b"eXIf", &make_tiff_orientation(6));
        assert_eq!(parse_image_dimensions(&png_rot), Some((280, 560)));
        let png_xmp = make_png_with_chunk(560, 280, b"iTXt", b"XML:com.adobe.xmp\0<x/>");
        assert_eq!(parse_image_dimensions(&png_xmp), None);

        // JPEG plain, EXIF Orientation=6, and Adobe XMP bailout.
        assert_eq!(
            parse_image_dimensions(&make_jpeg(560, 280, None)),
            Some((560, 280))
        );
        let mut exif_app1 = b"Exif\0\0".to_vec();
        exif_app1.extend_from_slice(&make_tiff_orientation(6));
        assert_eq!(
            parse_image_dimensions(&make_jpeg(560, 280, Some(&exif_app1))),
            Some((280, 560))
        );
        let xmp_app1 = b"http://ns.adobe.com/xap/1.0/\0<x:xmpmeta/>";
        assert_eq!(
            parse_image_dimensions(&make_jpeg(560, 280, Some(xmp_app1))),
            None
        );

        // WebP VP8, VP8L, VP8X+EXIF Orientation=6, and VP8X+XMP bailout.
        assert_eq!(
            parse_image_dimensions(&make_webp_vp8(560, 280)),
            Some((560, 280))
        );
        assert_eq!(
            parse_image_dimensions(&make_webp_vp8l(560, 280)),
            Some((560, 280))
        );
        let webp_rot = make_webp_vp8x(560, 280, 0x08, Some((b"EXIF", &make_tiff_orientation(6))));
        assert_eq!(parse_image_dimensions(&webp_rot), Some((280, 560)));
        let webp_xmp = make_webp_vp8x(560, 280, 0x04, Some((b"XMP ", b"<x/>")));
        assert_eq!(parse_image_dimensions(&webp_xmp), None);

        // GIF and BMP (including top-down negative height).
        assert_eq!(
            parse_image_dimensions(&make_gif(320, 240)),
            Some((320, 240))
        );
        assert_eq!(
            parse_image_dimensions(&make_bmp(640, -480)),
            Some((640, 480))
        );
    }

    #[test]
    fn respects_max_long_side_pixel_in_request_estimate() {
        let b64 = base64::engine::general_purpose::STANDARD.encode(make_png(2240, 1120));
        let req = json!({
            "model": "m",
            "messages": [{
                "role": "user",
                "content": [{
                    "type": "image_url",
                    "image_url": {
                        "url": format!("data:image/png;base64,{b64}"),
                        "max_long_side_pixel": 560
                    }
                }]
            }]
        });
        let est = estimate_request_image_tokens(&req, None);
        assert_eq!(est.image_count, 1);
        // 2240x1120 scaled to long side 560 -> 560x280 -> 20 * 10 = 200 tokens.
        assert_eq!(est.estimated_tokens(), 200);
        assert!(est.estimate.is_heuristic());
        assert!(est.image_url_bytes.unwrap() > 0);
    }
}
