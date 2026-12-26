// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

use base64::prelude::{Engine as _, BASE64_STANDARD};
use serde_json::Value;

/// Metadata produced by both legs of a buffered request to both PD workers.
#[derive(Clone, Copy, Default)]
pub(super) struct PrefillMetadata {
    pub(super) input_logprobs: bool,
    pub(super) routed_experts_start: Option<i64>,
    pub(super) layout: Layout,
}

/// Where a response keeps its token counts and its routed-experts tensor, as JSON pointers.
#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) struct Layout {
    counts: &'static str,
    routes: &'static str,
}

impl Layout {
    /// A native `/generate` response, one object or one per sample.
    pub(super) const NATIVE: Layout = Layout {
        counts: "/meta_info",
        routes: "/meta_info",
    };
    /// An OpenAI response forwarded as sent, `sglext` absent when empty.
    pub(super) const OPENAI: Layout = Layout {
        counts: "/usage",
        routes: "/sglext",
    };
    /// A chat response with `return_meta_info`: the engine copies the raw
    /// `meta_info` into each choice and leaves `sglext` without the tensor.
    pub(super) const OPENAI_META_INFO: Layout = Layout {
        counts: "/choices/0/meta_info",
        routes: "/choices/0/meta_info",
    };
}

impl Default for Layout {
    fn default() -> Self {
        Self::NATIVE
    }
}

impl PrefillMetadata {
    pub(super) fn requested(self) -> bool {
        self.input_logprobs || self.routed_experts_start.is_some()
    }

    pub(super) fn merge(self, prefill_body: &[u8], decode_body: &[u8]) -> Option<Vec<u8>> {
        let prefill: Value = serde_json::from_slice(prefill_body).ok()?;
        let mut decode: Value = serde_json::from_slice(decode_body).ok()?;
        let mut changed = false;
        if self.input_logprobs {
            match (&prefill, &mut decode) {
                (Value::Array(p), Value::Array(d)) if p.len() == d.len() => {
                    for (prefill, decode) in p.iter().zip(d) {
                        changed |= merge_input_logprobs(prefill, decode);
                    }
                }
                (Value::Object(_), Value::Object(_)) => {
                    changed |= merge_input_logprobs(&prefill, &mut decode);
                }
                _ => {}
            }
        }
        if let Some(start) = self.routed_experts_start {
            let layout = self.layout;
            match (&prefill, &mut decode) {
                (Value::Array(p), Value::Array(d))
                    if p.len() == d.len() && layout == Layout::NATIVE =>
                {
                    for (prefill, decode) in p.iter().zip(d) {
                        changed |= merge_experts(prefill, decode, start, layout).is_some();
                    }
                }
                (Value::Object(_), Value::Object(_)) if layout == Layout::OPENAI_META_INFO => {
                    if let (Some(p_choices), Some(d_choices)) = (
                        prefill.get("choices").and_then(Value::as_array),
                        decode.get_mut("choices").and_then(Value::as_array_mut),
                    ) {
                        if p_choices.len() == d_choices.len() {
                            for (p_choice, d_choice) in p_choices.iter().zip(d_choices) {
                                changed |= merge_experts(p_choice, d_choice, start, Layout::NATIVE)
                                    .is_some();
                            }
                        }
                    }
                }
                (Value::Object(_), Value::Object(_)) => {
                    changed |= merge_experts(&prefill, &mut decode, start, layout).is_some();
                }
                _ => {}
            }
        }
        if changed {
            serde_json::to_vec(&decode).ok()
        } else {
            None
        }
    }
}

fn merge_input_logprobs(prefill: &Value, decode: &mut Value) -> bool {
    const PATHS: [&str; 3] = [
        "/meta_info/input_token_logprobs",
        "/meta_info/input_top_logprobs",
        "/meta_info/input_token_ids_logprobs",
    ];
    let mut changed = false;
    for path in PATHS {
        if let (Some(p), Some(d)) = (
            prefill.pointer(path).and_then(Value::as_array),
            decode.pointer_mut(path).and_then(Value::as_array_mut),
        ) {
            if !p.is_empty() {
                d.splice(0..0, p.iter().cloned());
                changed = true;
            }
        }
    }
    changed
}

fn merge_experts(prefill: &Value, decode: &mut Value, start: i64, layout: Layout) -> Option<()> {
    let counts = decode.pointer(layout.counts)?;
    let prompt_tokens = counts.get("prompt_tokens")?.as_u64()?;
    // -1 is the engine's sentinel for the last prompt row only.
    let start = match start {
        -1 => prompt_tokens.saturating_sub(1),
        start => u64::try_from(start).ok()?,
    };
    let prompt_rows = usize::try_from(prompt_tokens.checked_sub(start)?).ok()?;
    let completion_tokens = counts.get("completion_tokens")?.as_u64()?;
    let encoded = prefill
        .pointer(layout.routes)?
        .get("routed_experts")?
        .as_str()?;
    let merged = if prompt_rows == 0 {
        // An empty interval is still an encoded tensor on a plain worker.
        if completion_tokens <= 1 && encoded.is_empty() {
            String::new()
        } else {
            return None;
        }
    } else {
        let mut prompt = BASE64_STANDARD.decode(encoded).ok()?;
        let row_bytes = prompt.len() / prompt_rows;
        if row_bytes == 0
            || !row_bytes.is_multiple_of(size_of::<i32>())
            || !prompt.len().is_multiple_of(prompt_rows)
        {
            return None;
        }
        match completion_tokens {
            // PD prefill always computes its first output token. A plain worker's
            // capture ends at seqlen - 1, omitting the final prompt row with no output.
            0 => prompt.truncate(prompt.len() - row_bytes),
            1 => {}
            count => {
                let generated_rows = usize::try_from(count - 1).ok()?;
                let suffix_bytes = generated_rows.checked_mul(row_bytes)?;
                let decode_routes = BASE64_STANDARD
                    .decode(
                        decode
                            .pointer(layout.routes)?
                            .get("routed_experts")?
                            .as_str()?,
                    )
                    .ok()?;
                // Older workers also read back prompt slots on decode. Only prefill owns those rows.
                let offset = decode_routes.len().checked_sub(suffix_bytes)?;
                if offset != 0 && offset != prompt.len() {
                    return None;
                }
                prompt.extend_from_slice(&decode_routes[offset..]);
            }
        }
        BASE64_STANDARD.encode(prompt)
    };
    let routes = match decode.pointer_mut(layout.routes) {
        Some(routes) => routes,
        // The engine omits an empty `sglext`, so a 1-token decode has no object to fill.
        None if layout == Layout::OPENAI => decode
            .as_object_mut()?
            .entry("sglext")
            .or_insert_with(|| Value::Object(Default::default())),
        None => return None,
    };
    routes
        .as_object_mut()?
        .insert("routed_experts".into(), merged.into());
    Some(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn leaves_decode_metadata_intact_if_rows_cannot_be_paired() {
        let flags = PrefillMetadata {
            routed_experts_start: Some(0),
            ..Default::default()
        };
        let p = json!({"meta_info": {"routed_experts": BASE64_STANDARD.encode([1_u8; 8])}});
        let d = json!({"meta_info": {"prompt_tokens": 2, "completion_tokens": 2,
                                      "routed_experts": BASE64_STANDARD.encode([8_u8; 8])}});
        let merge = |p: Value, d: Value| {
            flags.merge(
                &serde_json::to_vec(&p).unwrap(),
                &serde_json::to_vec(&d).unwrap(),
            )
        };
        // Four-byte rows: decode supplied two rows, while only one or three are valid.
        assert!(merge(p.clone(), d.clone()).is_none());
        assert!(merge(json!([p.clone()]), json!([d.clone(), d.clone()])).is_none());
        assert!(merge(json!({"meta_info": {"routed_experts": "?"}}), d.clone()).is_none());
        assert!(merge(json!({}), d).is_none());
    }

    /// An OpenAI response keeps the counts under `usage` and the tensor under
    /// `sglext`, which the engine omits when decode holds no rows.
    #[test]
    fn fills_the_openai_sglext_from_prefill() {
        let flags = PrefillMetadata {
            routed_experts_start: Some(0),
            layout: Layout::OPENAI,
            ..Default::default()
        };
        let merge = |p: Value, d: Value| {
            let merged = flags.merge(
                &serde_json::to_vec(&p).unwrap(),
                &serde_json::to_vec(&d).unwrap(),
            )?;
            serde_json::from_slice::<Value>(&merged).ok()
        };
        let p = json!({"sglext": {"routed_experts": BASE64_STANDARD.encode([1_u8; 8])}});
        let one_token = json!({"usage": {"prompt_tokens": 2, "completion_tokens": 1}});
        let merged = merge(p.clone(), one_token).unwrap();
        assert_eq!(
            merged["sglext"]["routed_experts"],
            p["sglext"]["routed_experts"]
        );
        let two_tokens = json!({"usage": {"prompt_tokens": 2, "completion_tokens": 2},
                                "sglext": {"routed_experts": BASE64_STANDARD.encode([8_u8; 4])}});
        let merged = merge(p.clone(), two_tokens).unwrap();
        assert_eq!(
            merged["sglext"]["routed_experts"],
            BASE64_STANDARD.encode([1, 1, 1, 1, 1, 1, 1, 1, 8, 8, 8, 8])
        );
        // A native pair is never read with the OpenAI layout.
        let native = json!({"meta_info": {"prompt_tokens": 2, "completion_tokens": 1}});
        assert!(merge(json!({"meta_info": p["sglext"].clone()}), native).is_none());
    }

    /// With `return_meta_info` the tensor and the raw counts sit in the choice,
    /// so an adapter that under-reports `usage.prompt_tokens` still pairs.
    #[test]
    fn merges_into_the_choice_meta_info() {
        let flags = PrefillMetadata {
            routed_experts_start: Some(0),
            layout: Layout::OPENAI_META_INFO,
            ..Default::default()
        };
        let merge = |p: Value, d: Value| {
            let merged = flags.merge(
                &serde_json::to_vec(&p).unwrap(),
                &serde_json::to_vec(&d).unwrap(),
            )?;
            serde_json::from_slice::<Value>(&merged).ok()
        };
        let p = json!({"choices": [{"meta_info": {"routed_experts": BASE64_STANDARD.encode([1_u8; 8])}}],
                       "usage": {"prompt_tokens": 1, "completion_tokens": 1}});
        let d = json!({"choices": [{"meta_info": {"prompt_tokens": 2, "completion_tokens": 2,
                                                  "routed_experts": BASE64_STANDARD.encode([8_u8; 4])}}],
                       "usage": {"prompt_tokens": 1, "completion_tokens": 2}});
        let merged = merge(p.clone(), d).unwrap();
        assert_eq!(
            merged["choices"][0]["meta_info"]["routed_experts"],
            BASE64_STANDARD.encode([1, 1, 1, 1, 1, 1, 1, 1, 8, 8, 8, 8])
        );
        assert!(merged.get("sglext").is_none());
        // Without a choice there is nothing to fill, unlike an omitted `sglext`.
        let bare = json!({"usage": {"prompt_tokens": 2, "completion_tokens": 1}});
        assert!(merge(p, bare).is_none());
    }

    /// `-1` keeps the last prompt row, as on the engine, whichever rows decode read back.
    #[test]
    fn resolves_the_last_prompt_row_sentinel() {
        let merge = |start: i64, d: Value| {
            let flags = PrefillMetadata {
                routed_experts_start: Some(start),
                ..Default::default()
            };
            let p = json!({"meta_info": {"routed_experts": BASE64_STANDARD.encode([7_u8; 4])}});
            let merged = flags.merge(
                &serde_json::to_vec(&p).unwrap(),
                &serde_json::to_vec(&d).unwrap(),
            )?;
            serde_json::from_slice::<Value>(&merged).ok()
        };
        for decode_routes in [vec![9_u8, 9, 9, 9, 8, 8, 8, 8], vec![8_u8; 4]] {
            let d = json!({"meta_info": {"prompt_tokens": 3, "completion_tokens": 2,
                                         "routed_experts": BASE64_STANDARD.encode(&decode_routes)}});
            assert_eq!(
                merge(-1, d.clone()).unwrap()["meta_info"]["routed_experts"],
                BASE64_STANDARD.encode([7, 7, 7, 7, 8, 8, 8, 8])
            );
            assert!(merge(-2, d).is_none());
        }
    }

    #[test]
    fn merges_input_logprobs_for_parallel_fanout_arrays() {
        let flags = PrefillMetadata {
            input_logprobs: true,
            ..Default::default()
        };
        let p = json!([
            {
                "meta_info": {
                    "input_token_logprobs": [[null, 1, null], [-0.5, 2, null]],
                    "input_top_logprobs": [null, [[-0.5, 2, null], [-1.2, 3, null]]],
                    "input_token_ids_logprobs": [null, [[-0.5, 2, null]]]
                }
            },
            {
                "meta_info": {
                    "input_token_logprobs": [[null, 1, null], [-0.5, 2, null]],
                    "input_top_logprobs": [null, [[-0.5, 2, null], [-1.2, 3, null]]],
                    "input_token_ids_logprobs": [null, [[-0.5, 2, null]]]
                }
            },
        ]);
        let d = json!([
            {
                "meta_info": {
                    "input_token_logprobs": [],
                    "input_top_logprobs": [],
                    "input_token_ids_logprobs": []
                }
            },
            {
                "meta_info": {
                    "input_token_logprobs": [],
                    "input_top_logprobs": [],
                    "input_token_ids_logprobs": []
                }
            },
        ]);
        let merged = flags
            .merge(
                &serde_json::to_vec(&p).unwrap(),
                &serde_json::to_vec(&d).unwrap(),
            )
            .unwrap();
        let merged: Value = serde_json::from_slice(&merged).unwrap();
        assert_eq!(merged, p);
    }

    #[test]
    fn merges_routed_experts_across_all_openai_meta_info_choices() {
        let flags = PrefillMetadata {
            routed_experts_start: Some(0),
            layout: Layout::OPENAI_META_INFO,
            ..Default::default()
        };
        let p = json!({
            "choices": [
                {"meta_info": {"routed_experts": BASE64_STANDARD.encode([1_u8; 8])}},
                {"meta_info": {"routed_experts": BASE64_STANDARD.encode([2_u8; 8])}}
            ],
            "usage": {"prompt_tokens": 2, "completion_tokens": 2}
        });
        let d = json!({
            "choices": [
                {"meta_info": {"prompt_tokens": 2, "completion_tokens": 2,
                               "routed_experts": BASE64_STANDARD.encode([8_u8; 4])}},
                {"meta_info": {"prompt_tokens": 2, "completion_tokens": 2,
                               "routed_experts": BASE64_STANDARD.encode([9_u8; 4])}}
            ],
            "usage": {"prompt_tokens": 2, "completion_tokens": 4}
        });
        let merged = flags
            .merge(
                &serde_json::to_vec(&p).unwrap(),
                &serde_json::to_vec(&d).unwrap(),
            )
            .unwrap();
        let merged: Value = serde_json::from_slice(&merged).unwrap();
        assert_eq!(
            merged["choices"][0]["meta_info"]["routed_experts"],
            BASE64_STANDARD.encode([1, 1, 1, 1, 1, 1, 1, 1, 8, 8, 8, 8])
        );
        assert_eq!(
            merged["choices"][1]["meta_info"]["routed_experts"],
            BASE64_STANDARD.encode([2, 2, 2, 2, 2, 2, 2, 2, 9, 9, 9, 9])
        );
    }
}
