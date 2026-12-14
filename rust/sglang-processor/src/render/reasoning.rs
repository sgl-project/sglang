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
        Value::Bool(enabled) => *enabled,
        Value::Number(enabled) => enabled.as_f64().is_some_and(|value| value != 0.0),
        Value::Array(enabled) => !enabled.is_empty(),
        Value::Object(enabled) => !enabled.is_empty(),
        Value::Null => false,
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
}
