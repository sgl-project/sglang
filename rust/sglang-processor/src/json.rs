//! Lightweight JSON helpers shared across rendering and OpenAI lowering.

/// Return `true` if `json` contains a JSON integer literal outside the 64-bit
/// signed/unsigned range (`[-2^63, 2^64 - 1]`), which `serde_json` without
/// `arbitrary_precision` decodes as `f64` or rejects as out of range.
///
/// String contents are skipped, and numbers with a decimal point (`.`) or
/// exponent (`e`/`E`) are treated as floats and return `false`.
pub fn has_bigint_literal(json: &str) -> bool {
    let bytes = json.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'"' => {
                i += 1;
                while i < bytes.len() {
                    match bytes[i] {
                        b'\\' => i += 2,
                        b'"' => {
                            i += 1;
                            break;
                        }
                        _ => i += 1,
                    }
                }
            }
            b'-' | b'0'..=b'9' => {
                let start = i;
                if bytes[i] == b'-' {
                    i += 1;
                }
                let digits_start = i;
                while i < bytes.len() && bytes[i].is_ascii_digit() {
                    i += 1;
                }
                let digits_end = i;
                let mut is_float = false;
                if i < bytes.len() && bytes[i] == b'.' {
                    is_float = true;
                    i += 1;
                    while i < bytes.len() && bytes[i].is_ascii_digit() {
                        i += 1;
                    }
                }
                if i < bytes.len() && matches!(bytes[i], b'e' | b'E') {
                    is_float = true;
                    i += 1;
                    if i < bytes.len() && matches!(bytes[i], b'+' | b'-') {
                        i += 1;
                    }
                    while i < bytes.len() && bytes[i].is_ascii_digit() {
                        i += 1;
                    }
                }
                if !is_float && digits_end - digits_start >= 19 {
                    let token = &json[start..digits_end];
                    let fits_64 = if bytes[start] == b'-' {
                        token.parse::<i64>().is_ok()
                    } else {
                        token.parse::<u64>().is_ok()
                    };
                    if !fits_64 {
                        return true;
                    }
                }
            }
            _ => i += 1,
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::has_bigint_literal;

    #[test]
    fn detects_only_unquoted_integers_outside_64_bit_range() {
        for safe in [
            r#"{"n": 0}"#,
            r#"{"n": -0}"#,
            r#"{"n": 9223372036854775807}"#,
            r#"{"n": -9223372036854775808}"#,
            r#"{"n": 18446744073709551615}"#,
            r#"{"n": 12345678901234567890}"#,
            r#"{"f": 1e20}"#,
            r#"{"f": 1.0e20}"#,
            r#"{"f": 18446744073709551616.0}"#,
            r#"{"f": 1e400}"#,
            r#"{"f": -1e309}"#,
            r#"{"s": "18446744073709551616"}"#,
            r#"{"s": "escaped \"123456789012345678901234567890\" quote"}"#,
            r#"{"s": "unterminated \"#,
        ] {
            assert!(!has_bigint_literal(safe), "expected false for {safe}");
        }

        let huge_400 = format!(r#"{{"n": {}}}"#, "9".repeat(400));
        for bigint in [
            r#"{"n": 18446744073709551616}"#,
            r#"{"n": -9223372036854775809}"#,
            r#"{"n": 100000000000000000000}"#,
            r#"{"n": 123456789012345678901234567890}"#,
            r#"{"s": "trailing backslash \\", "n": 18446744073709551616}"#,
            r#"{"a": [1, {"b": -18446744073709551616}]}"#,
            huge_400.as_str(),
        ] {
            assert!(has_bigint_literal(bigint), "expected true for {bigint}");
        }
    }
}
