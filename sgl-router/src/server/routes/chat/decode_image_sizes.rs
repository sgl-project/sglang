// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! Metadata-only image size rewriting for PD decode legs.
//!
//! When a PD decode worker advertises `supports_pd_decode_image_sizes: true` in
//! `/server_info`, the router replaces each inline `data:` image URL in the
//! decode leg's request body with a lightweight
//! `sglang-image-size://<width>x<height>#sha256=<hex>` URI. Prefill still
//! receives the full image bytes, while decode avoids image network transfer,
//! base64 serialization, and pixel decoding.

use base64::Engine as _;
use bytes::Bytes;
use serde_json::Value;
use sha2::{Digest, Sha256};

const IMAGE_SIZE_URI_SCHEME: &str = "sglang-image-size://";

/// Rewrite inline `data:` `image_url` entries in `body` to lightweight
/// `sglang-image-size://<w>x<h>#sha256=<hex>` URIs for a PD decode worker.
///
/// Returns `None` (leaving `body` untouched) whenever the request has no inline
/// images, contains non-image media (`video_url` / `audio_url` / `input_audio`),
/// contains any non-`data:` `image_url` (e.g. un-prefetched HTTP URL), or any
/// image header cannot be parsed.
pub(super) fn rewrite_decode_body_image_sizes(body: &Bytes) -> Option<Bytes> {
    if !contains_subslice(body, b"image_url") || !contains_subslice(body, b"data:") {
        return None;
    }
    crate::off_worker::run_for_body(body.len(), || rewrite_decode_body_inner(body))
}

fn rewrite_decode_body_inner(body: &[u8]) -> Option<Bytes> {
    let mut value: Value = serde_json::from_slice(body).ok()?;
    let messages = value.get_mut("messages")?.as_array_mut()?;
    let mut rewritten = 0usize;

    for message in messages.iter_mut() {
        let Some(parts) = message.get_mut("content").and_then(Value::as_array_mut) else {
            continue;
        };
        for part in parts.iter_mut() {
            match part.get("type").and_then(Value::as_str) {
                Some("video_url" | "audio_url" | "input_audio") => return None,
                Some("image_url") => {}
                _ => continue,
            }
            let image_url = part.get_mut("image_url")?;
            let url_slot = match image_url {
                Value::String(s) => s,
                Value::Object(map) => match map.get_mut("url")? {
                    Value::String(s) => s,
                    _ => return None,
                },
                _ => return None,
            };
            let uri = data_url_to_image_size_uri(url_slot)?;
            *url_slot = uri;
            rewritten += 1;
        }
    }

    if rewritten == 0 {
        return None;
    }
    serde_json::to_vec(&value).ok().map(Bytes::from)
}

fn data_url_to_image_size_uri(url: &str) -> Option<String> {
    let rest = url.strip_prefix("data:")?;
    let (meta, payload) = rest.split_once(',')?;
    if !meta
        .split(';')
        .any(|tok| tok.eq_ignore_ascii_case("base64"))
    {
        return None;
    }
    // Strip ASCII whitespace that some clients insert into base64 payloads.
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
    let (width, height) = parse_image_dimensions(&decoded)?;
    let digest = Sha256::digest(&decoded);
    Some(format!(
        "{IMAGE_SIZE_URI_SCHEME}{width}x{height}#sha256={}",
        hex_lower(&digest)
    ))
}

fn hex_lower(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0f) as usize] as char);
    }
    out
}

fn contains_subslice(haystack: &[u8], needle: &[u8]) -> bool {
    if needle.is_empty() || needle.len() > haystack.len() {
        return needle.is_empty();
    }
    haystack.windows(needle.len()).any(|w| w == needle)
}

/// Parse post-EXIF `(width, height)` from PNG, JPEG, WebP, GIF, or BMP headers.
pub(crate) fn parse_image_dimensions(bytes: &[u8]) -> Option<(u32, u32)> {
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

fn parse_png(bytes: &[u8]) -> Option<(u32, u32)> {
    if bytes.len() < 24 || &bytes[12..16] != b"IHDR" {
        return None;
    }
    let width = u32::from_be_bytes(bytes[16..20].try_into().ok()?);
    let height = u32::from_be_bytes(bytes[20..24].try_into().ok()?);
    Some((width, height))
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
    if bytes.len() < 30 {
        return None;
    }
    match &bytes[12..16] {
        b"VP8 " => {
            if bytes[23..26] != [0x9d, 0x01, 0x2a] {
                return None;
            }
            let w = (u16::from_le_bytes(bytes[26..28].try_into().ok()?) & 0x3fff) as u32;
            let h = (u16::from_le_bytes(bytes[28..30].try_into().ok()?) & 0x3fff) as u32;
            Some((w, h))
        }
        b"VP8L" => {
            if bytes[20] != 0x2f || bytes.len() < 25 {
                return None;
            }
            let bits = u32::from_le_bytes(bytes[21..25].try_into().ok()?);
            let w = (bits & 0x3fff) + 1;
            let h = ((bits >> 14) & 0x3fff) + 1;
            Some((w, h))
        }
        b"VP8X" => {
            let w = u32::from_le_bytes([bytes[24], bytes[25], bytes[26], 0]) + 1;
            let h = u32::from_le_bytes([bytes[27], bytes[28], bytes[29], 0]) + 1;
            Some((w, h))
        }
        _ => None,
    }
}

fn parse_jpeg(bytes: &[u8]) -> Option<(u32, u32)> {
    let mut pos = 2usize;
    let mut exif_orientation: Option<u16> = None;
    let mut dims: Option<(u32, u32)> = None;

    while pos + 1 < bytes.len() {
        // Skip fill bytes (0xFF padding before marker).
        while pos < bytes.len() && bytes[pos] == 0xff {
            pos += 1;
        }
        if pos >= bytes.len() {
            break;
        }
        let marker = bytes[pos];
        pos += 1;

        // Standalone markers with no length field.
        if marker == 0x00 || marker == 0x01 || (0xd0..=0xd9).contains(&marker) {
            if marker == 0xd9 {
                break;
            }
            continue;
        }
        // Start of Scan: image data follows, headers are done.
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

        if marker == 0xe1 && exif_orientation.is_none() {
            exif_orientation = parse_exif_orientation(seg);
        } else if is_jpeg_sof_marker(marker) && seg.len() >= 5 {
            let height = u16::from_be_bytes([seg[1], seg[2]]) as u32;
            let width = u16::from_be_bytes([seg[3], seg[4]]) as u32;
            dims = Some((width, height));
            // If we already saw EXIF (it precedes SOF in JFIF/Exif), we're done.
            if exif_orientation.is_some() {
                break;
            }
        }

        pos += seg_len;
    }

    let (w, h) = dims?;
    // EXIF orientations 5, 6, 7, 8 transpose width and height (90° / 270° rotation).
    match exif_orientation {
        Some(5..=8) => Some((h, w)),
        _ => Some((w, h)),
    }
}

fn is_jpeg_sof_marker(marker: u8) -> bool {
    matches!(
        marker,
        0xc0..=0xc3 | 0xc5..=0xc7 | 0xc9..=0xcb | 0xcd..=0xcf
    )
}

/// Extract TIFF IFD0 tag `0x0112` (Orientation) from a JPEG APP1 Exif segment.
fn parse_exif_orientation(seg: &[u8]) -> Option<u16> {
    let tiff = seg.strip_prefix(b"Exif\0\0")?;
    if tiff.len() < 8 {
        return None;
    }
    let le = match &tiff[0..2] {
        b"II" => true,
        b"MM" => false,
        _ => return None,
    };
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
    if read_u16(2)? != 42 {
        return None;
    }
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

    fn make_png_header(w: u32, h: u32) -> Vec<u8> {
        let mut out = Vec::with_capacity(24);
        out.extend_from_slice(b"\x89PNG\r\n\x1a\n");
        out.extend_from_slice(&13u32.to_be_bytes());
        out.extend_from_slice(b"IHDR");
        out.extend_from_slice(&w.to_be_bytes());
        out.extend_from_slice(&h.to_be_bytes());
        out
    }

    fn make_jpeg_header(w: u16, h: u16, exif_orientation: Option<u16>) -> Vec<u8> {
        let mut out = vec![0xff, 0xd8];
        if let Some(orient) = exif_orientation {
            let mut app1 = Vec::new();
            app1.extend_from_slice(b"Exif\0\0");
            // Little-endian TIFF header + IFD0 with 1 entry (0x0112 SHORT 1 = orient).
            app1.extend_from_slice(b"II");
            app1.extend_from_slice(&42u16.to_le_bytes());
            app1.extend_from_slice(&8u32.to_le_bytes());
            app1.extend_from_slice(&1u16.to_le_bytes());
            app1.extend_from_slice(&0x0112u16.to_le_bytes());
            app1.extend_from_slice(&3u16.to_le_bytes());
            app1.extend_from_slice(&1u32.to_le_bytes());
            app1.extend_from_slice(&orient.to_le_bytes());
            app1.extend_from_slice(&0u16.to_le_bytes());
            out.extend_from_slice(&[0xff, 0xe1]);
            out.extend_from_slice(&((app1.len() + 2) as u16).to_be_bytes());
            out.extend_from_slice(&app1);
        }
        // SOF0 segment: precision(1) + height(2) + width(2) + components(1)
        out.extend_from_slice(&[0xff, 0xc0, 0x00, 0x08, 0x08]);
        out.extend_from_slice(&h.to_be_bytes());
        out.extend_from_slice(&w.to_be_bytes());
        out.push(0x03);
        out.extend_from_slice(&[0xff, 0xd9]);
        out
    }

    #[test]
    fn parses_png_gif_webp_bmp_and_jpeg_with_exif_rotation() {
        assert_eq!(
            parse_image_dimensions(&make_png_header(1920, 1080)),
            Some((1920, 1080))
        );

        let mut gif = b"GIF89a".to_vec();
        gif.extend_from_slice(&320u16.to_le_bytes());
        gif.extend_from_slice(&240u16.to_le_bytes());
        assert_eq!(parse_image_dimensions(&gif), Some((320, 240)));

        let mut webp_x = vec![0u8; 30];
        webp_x[0..4].copy_from_slice(b"RIFF");
        webp_x[8..12].copy_from_slice(b"WEBP");
        webp_x[12..16].copy_from_slice(b"VP8X");
        // 800x600 stored as (w-1), (h-1) in 24-bit LE.
        webp_x[24..27].copy_from_slice(&799u32.to_le_bytes()[0..3]);
        webp_x[27..30].copy_from_slice(&599u32.to_le_bytes()[0..3]);
        assert_eq!(parse_image_dimensions(&webp_x), Some((800, 600)));

        assert_eq!(
            parse_image_dimensions(&make_jpeg_header(1000, 500, None)),
            Some((1000, 500))
        );
        assert_eq!(
            parse_image_dimensions(&make_jpeg_header(1000, 500, Some(6))),
            Some((500, 1000))
        );
    }

    #[test]
    fn rewrites_data_url_images_and_preserves_per_image_options() {
        let png = make_png_header(640, 480);
        let b64 = base64::engine::general_purpose::STANDARD.encode(&png);
        let body = Bytes::from(
            serde_json::to_vec(&json!({
                "model": "m",
                "messages": [{
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {
                                "url": format!("data:image/png;base64,{b64}"),
                                "detail": "high",
                                "max_long_side_pixel": 1024
                            }
                        },
                        {"type": "text", "text": "describe"}
                    ]
                }],
                "input_ids": [1, 2, 3],
                "bootstrap_host": "10.0.0.1",
                "bootstrap_room": 7
            }))
            .unwrap(),
        );

        let rewritten = rewrite_decode_body_image_sizes(&body).expect("should rewrite");
        let parsed: Value = serde_json::from_slice(&rewritten).unwrap();
        let iu = &parsed["messages"][0]["content"][0]["image_url"];
        let url = iu["url"].as_str().unwrap();
        assert!(
            url.starts_with("sglang-image-size://640x480#sha256="),
            "{url}"
        );
        assert_eq!(url.len(), "sglang-image-size://640x480#sha256=".len() + 64);
        assert_eq!(iu["detail"], "high");
        assert_eq!(iu["max_long_side_pixel"], 1024);
        assert_eq!(parsed["input_ids"], json!([1, 2, 3]));
        assert_eq!(parsed["bootstrap_room"], 7);
    }

    #[test]
    fn skips_when_mixed_http_url_or_video_present() {
        let png = make_png_header(100, 100);
        let b64 = base64::engine::general_purpose::STANDARD.encode(&png);
        let mixed = Bytes::from(
            serde_json::to_vec(&json!({
                "model": "m",
                "messages": [{
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": format!("data:image/png;base64,{b64}")}},
                        {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}
                    ]
                }]
            }))
            .unwrap(),
        );
        assert!(rewrite_decode_body_image_sizes(&mixed).is_none());

        let with_video = Bytes::from(
            serde_json::to_vec(&json!({
                "model": "m",
                "messages": [{
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": format!("data:image/png;base64,{b64}")}},
                        {"type": "video_url", "video_url": {"url": "https://example.com/v.mp4"}}
                    ]
                }]
            }))
            .unwrap(),
        );
        assert!(rewrite_decode_body_image_sizes(&with_video).is_none());
    }
}
