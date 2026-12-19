// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! Shared normalization helpers for per-item multimodal request options.

use serde_json::Value;

/// Parse a JSON value as a non-negative integer following Pydantic's
/// `Optional[int]` coercion rules:
/// - non-negative JSON integers (`560`)
/// - exact non-negative integral JSON floats (`560.0`)
/// - decimal integer strings with optional surrounding whitespace, optional
///   `_` digit separators, and optional `.0+` fractional zeros (`"560"`,
///   `"560.00"`, `"5_60"`)
///
/// Rejects fractional values (`560.5`, `"560.5"`), scientific notation strings
/// (`"5.6e2"`), negative numbers, and booleans.
pub(crate) fn unsigned_integer(value: &Value) -> Option<u64> {
    match value {
        Value::Number(n) => {
            if let Some(u) = n.as_u64() {
                return Some(u);
            }
            let f = n.as_f64()?;
            if f.is_finite() && f >= 0.0 && f.fract() == 0.0 && f <= (u64::MAX as f64) {
                let u = f as u64;
                if (u as f64) == f {
                    return Some(u);
                }
            }
            None
        }
        Value::String(s) => parse_decimal_u64(s),
        _ => None,
    }
}

fn parse_decimal_u64(raw: &str) -> Option<u64> {
    let s = raw.trim();
    if s.is_empty() {
        return None;
    }
    let s = s.strip_prefix('+').unwrap_or(s);
    let (int_part, frac_part) = match s.split_once('.') {
        Some((i, f)) => (i, Some(f)),
        None => (s, None),
    };
    if let Some(frac) = frac_part
        && (frac.is_empty() || !frac.bytes().all(|b| b == b'0'))
    {
        return None;
    }
    if int_part.is_empty()
        || int_part.starts_with('_')
        || int_part.ends_with('_')
        || int_part.contains("__")
        || !int_part.bytes().all(|b| b.is_ascii_digit() || b == b'_')
    {
        return None;
    }
    let digits: String = int_part.chars().filter(|&c| c != '_').collect();
    if digits.is_empty() {
        return None;
    }
    digits.parse::<u64>().ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn normalizes_pydantic_unsigned_integers() {
        for raw in [
            json!(560),
            json!(560.0),
            json!("560"),
            json!(" 560 "),
            json!("+560"),
            json!("560.00"),
            json!("5_60"),
        ] {
            assert_eq!(unsigned_integer(&raw), Some(560), "input: {raw}");
        }
        for invalid in [
            json!(-560),
            json!(560.5),
            json!("560.5"),
            json!("5.6e2"),
            json!("560."),
            json!("_560"),
            json!("5__60"),
            json!("abc"),
            json!(true),
            json!(null),
        ] {
            assert_eq!(unsigned_integer(&invalid), None, "input: {invalid}");
        }
    }
}
