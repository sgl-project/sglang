//! The effort and thinking toggle SGLang's `ChatCompletionRequest` derives from
//! `thinking`, `reasoning`, and `reasoning_effort` (`protocol.py`), shared with hosts.

use serde_json::Value;

use crate::chat_protocol::parse_ascii_float;

/// `protocol.ReasoningEffortTier`.
pub(crate) const EFFORT_TIERS: [&str; 8] = [
    "none", "minimal", "low", "medium", "high", "xhigh", "ultra", "max",
];

/// The request's effort: `thinking.effort`, then `reasoning.effort`,
/// then `reasoning.reasoning_effort`, then the top-level `reasoning_effort`
/// (`normalize_reasoning_inputs`).
pub fn requested_effort(request: &Value) -> Option<&Value> {
    let reasoning = &request["reasoning"];
    [
        &request["thinking"]["effort"],
        &reasoning["effort"],
        &reasoning["reasoning_effort"],
        &request["reasoning_effort"],
    ]
    .into_iter()
    .find(|effort| !effort.is_null())
}

/// `protocol.py::_parse_effort` and `ReasoningEffortType`. Only the request
/// fields are coerced here; template kwargs retain their original types.
pub(crate) fn normalized_request_effort(request: &Value) -> Result<Option<Value>, String> {
    let reasoning = &request["reasoning"];
    let nested = |value: &Value| {
        (!value.is_null())
            .then(|| parse_effort(value, true))
            .transpose()
    };
    let from_reasoning = nested(if reasoning["effort"].is_null() {
        &reasoning["reasoning_effort"]
    } else {
        &reasoning["effort"]
    })?;
    let from_thinking = nested(&request["thinking"]["effort"])?;
    let effort = match from_thinking.or(from_reasoning) {
        Some(effort) => effort,
        None if request["reasoning_effort"].is_null() => return Ok(None),
        None => parse_effort(&request["reasoning_effort"], false)?,
    };
    validate_effort(effort).map(Some)
}

/// TokenizeRequest applies the lax float union before building a ChatCompletionRequest.
#[cfg(feature = "render")]
pub(crate) fn tokenize_effort(value: &Value) -> Result<Value, String> {
    if let Some(boolean) = value.as_bool() {
        validate_effort(Effort::Number(u8::from(boolean).into()))
    } else {
        validate_effort(parse_effort(value, false)?)
    }
}

fn validate_effort(effort: Effort) -> Result<Value, String> {
    match effort {
        Effort::Tier(tier) => Ok(tier.into()),
        Effort::Number(number) if (0.0..=0.99).contains(&number) => Ok(number.into()),
        Effort::Number(number) => Err(format!(
            "reasoning effort must be in [0, 0.99], got {number}"
        )),
    }
}

enum Effort {
    Tier(String),
    Number(f64),
}

fn parse_effort(value: &Value, nested: bool) -> Result<Effort, String> {
    let number = match value {
        // `protocol.py::_alias_off_effort`: Qwen4's documented alias for `"none"`.
        Value::String(tier) if tier == "off" => return Ok(Effort::Tier("none".into())),
        Value::String(tier) if EFFORT_TIERS.contains(&tier.as_str()) => {
            return Ok(Effort::Tier(tier.clone()));
        }
        Value::String(number) if nested && !number.is_ascii() => {
            parse_ascii_float(&ascii_decimal_digits(number.trim()))
        }
        Value::String(number) => parse_ascii_float(number.trim()),
        Value::Number(number) => number.as_f64(),
        _ => None,
    };
    number
        .map(Effort::Number)
        .ok_or_else(|| format!("invalid reasoning effort: {value}"))
}

/// Python float() translates Unicode decimal digits before parsing. Each
/// consecutive Nd run contains one or more sets of ten digits in value order.
fn ascii_decimal_digits(text: &str) -> String {
    use unicode_general_category::{GeneralCategory::DecimalNumber, get_general_category};

    text.chars()
        .map(|character| {
            if character.is_ascii() || get_general_category(character) != DecimalNumber {
                return character;
            }
            let codepoint = u32::from(character);
            let preceding = (0..codepoint)
                .rev()
                .map_while(char::from_u32)
                .take_while(|c| get_general_category(*c) == DecimalNumber)
                .count();
            char::from(b'0' + (preceding % 10) as u8)
        })
        .collect()
}

/// The thinking toggle implied by `thinking`, effort, or `reasoning.enabled`
/// (a bare `thinking` object defaults to `Some(true)`).
pub fn requested_thinking(request: &Value) -> Option<bool> {
    let thinking = &request["thinking"];
    if !thinking["type"].is_null() {
        return Some(thinking["type"] != "disabled");
    }
    if let Some(effort) = requested_effort(request) {
        return Some(effort != "none" && effort != "off");
    }
    if thinking.is_object() {
        return Some(true);
    }
    let reasoning = &request["reasoning"];
    let enabled = match reasoning
        .get("enabled")
        .filter(|v| !v.is_null())
        .or_else(|| reasoning.get("enable"))?
    {
        Value::String(enabled) => {
            ["1", "true", "yes", "y", "on"].contains(&enabled.trim().to_lowercase().as_str())
        }
        other => crate::py::py_truthy(other),
    };
    enabled.then_some(true)
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn off_effort_aliases_none_and_disables_thinking() {
        for body in [
            json!({"reasoning_effort": "off"}),
            json!({"reasoning": {"effort": "off"}}),
            json!({"thinking": {"effort": "off"}}),
        ] {
            assert_eq!(normalized_request_effort(&body), Ok(Some(json!("none"))));
            assert_eq!(requested_thinking(&body), Some(false));
        }
        #[cfg(feature = "render")]
        assert_eq!(tokenize_effort(&json!("off")), Ok(json!("none")));
    }

    #[test]
    fn ascii_decimal_digits_translates_unicode_nd_and_keeps_other_chars() {
        assert_eq!(ascii_decimal_digits("٠.٥"), "0.5");
        assert_eq!(ascii_decimal_digits("०.२५"), "0.25");
        assert_eq!(ascii_decimal_digits("０.７５"), "0.75");
        // Multi-decade contiguous Nd run (Mathematical Sans-Serif Digits, offset >= 20)
        // exercises `preceding % 10`.
        assert_eq!(ascii_decimal_digits("\u{1d7e2}.\u{1d7e7}"), "0.5");
        // Non-Nd Unicode numbers (vulgar fraction, superscript) stay untouched.
        assert_eq!(ascii_decimal_digits("½"), "½");
        assert_eq!(ascii_decimal_digits("²"), "²");
        assert_eq!(ascii_decimal_digits("0.5_0"), "0.5_0");

        // Nested fields use Python `float()`, so Unicode Nd digits parse; top-level
        // `reasoning_effort` uses Pydantic's ASCII float parser and rejects them.
        assert_eq!(
            normalized_request_effort(&json!({"reasoning": {"effort": " ٠.٥ "}})),
            Ok(Some(json!(0.5)))
        );
        assert_eq!(
            normalized_request_effort(&json!({"reasoning": {"effort": "\u{1d7e2}.\u{1d7e7}"}})),
            Ok(Some(json!(0.5)))
        );
        assert_eq!(
            normalized_request_effort(&json!({"thinking": {"effort": "०.२५"}})),
            Ok(Some(json!(0.25)))
        );
        assert_eq!(
            normalized_request_effort(&json!({"reasoning": {"reasoning_effort": "０.７５"}})),
            Ok(Some(json!(0.75)))
        );
        let non_nd = normalized_request_effort(&json!({"reasoning": {"effort": "½"}})).unwrap_err();
        assert!(non_nd.contains("invalid reasoning effort"), "{non_nd}");
        let top_level_nd =
            normalized_request_effort(&json!({"reasoning_effort": "٠.٥"})).unwrap_err();
        assert!(
            top_level_nd.contains("invalid reasoning effort"),
            "{top_level_nd}"
        );
    }

    #[test]
    fn effort_normalization_validates_precedence_bounds_and_concrete_errors() {
        for tier in EFFORT_TIERS {
            assert_eq!(
                normalized_request_effort(&json!({"reasoning_effort": tier})),
                Ok(Some(json!(tier))),
                "{tier}"
            );
        }
        assert_eq!(
            normalized_request_effort(&json!({"reasoning_effort": 0})),
            Ok(Some(json!(0.0)))
        );
        assert_eq!(
            normalized_request_effort(&json!({"reasoning_effort": 0.99})),
            Ok(Some(json!(0.99)))
        );
        assert_eq!(
            normalized_request_effort(&json!({"reasoning_effort": " 0_0.5_0 "})),
            Ok(Some(json!(0.5)))
        );
        assert_eq!(normalized_request_effort(&json!({})), Ok(None));

        // Precedence: thinking.effort > reasoning.effort > reasoning.reasoning_effort > reasoning_effort.
        assert_eq!(
            normalized_request_effort(&json!({
                "thinking": {"effort": "low"},
                "reasoning": {"effort": "high", "reasoning_effort": "max"},
                "reasoning_effort": "medium",
            })),
            Ok(Some(json!("low")))
        );
        assert_eq!(
            normalized_request_effort(&json!({
                "reasoning": {"effort": null, "reasoning_effort": "minimal"},
                "reasoning_effort": "medium",
            })),
            Ok(Some(json!("minimal")))
        );
        // An unparsable reasoning.effort fails before thinking.effort overwrites it.
        let bad_reasoning = normalized_request_effort(&json!({
            "reasoning": {"effort": "bogus"},
            "thinking": {"effort": "high"},
        }))
        .unwrap_err();
        assert!(
            bad_reasoning.contains("invalid reasoning effort"),
            "{bad_reasoning}"
        );

        for out_of_range in [
            json!(-0.01),
            json!(0.991),
            json!(1.0),
            json!(5),
            json!("-0.1"),
            json!("1.0"),
            json!("nan"),
            json!("inf"),
            json!("-inf"),
        ] {
            let err =
                normalized_request_effort(&json!({"reasoning_effort": out_of_range})).unwrap_err();
            assert!(
                err.contains("reasoning effort must be in [0, 0.99]"),
                "{out_of_range}: {err}"
            );
        }

        for malformed in [
            json!("bogus"),
            json!(true),
            json!(false),
            json!([]),
            json!({}),
            json!("_0.5"),
            json!("0._5"),
        ] {
            let err =
                normalized_request_effort(&json!({"reasoning_effort": malformed})).unwrap_err();
            assert!(
                err.contains("invalid reasoning effort"),
                "{malformed}: {err}"
            );
        }

        #[cfg(feature = "render")]
        {
            assert_eq!(tokenize_effort(&json!(false)), Ok(json!(0.0)));
            assert_eq!(tokenize_effort(&json!("0.5")), Ok(json!(0.5)));
            let bool_true = tokenize_effort(&json!(true)).unwrap_err();
            assert!(
                bool_true.contains("reasoning effort must be in [0, 0.99], got 1"),
                "{bool_true}"
            );
            let out = tokenize_effort(&json!(1.2)).unwrap_err();
            assert!(
                out.contains("reasoning effort must be in [0, 0.99], got 1.2"),
                "{out}"
            );
            let bad = tokenize_effort(&json!("bogus")).unwrap_err();
            assert!(bad.contains("invalid reasoning effort"), "{bad}");
        }
    }
}
