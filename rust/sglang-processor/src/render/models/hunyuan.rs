//! Hunyuan's effort normalization in `parser/hunyuan_reasoning.py`.

use std::collections::HashMap;

use serde_json::Value;

const DISABLE_EFFORT_VALUES: &[&str] = &["none", "no_think"];

pub(in crate::render) fn is_parser(parser: &str) -> bool {
    parser.eq_ignore_ascii_case("hunyuan")
}

pub(in crate::render) fn matches_template(source: &str) -> bool {
    ["reasoning_effort", "reasoning_mode_token", "no_think"]
        .iter()
        .all(|marker| source.contains(marker))
}

/// Legacy conversation prefix policy for `--reasoning-parser hunyuan`:
/// enabled by default only when the checkpoint template also matches Hunyuan.
pub(in crate::render) fn legacy_effort_toggle(
    parser: &str,
    checkpoint: Option<&str>,
) -> Option<(bool, &'static [&'static str])> {
    if !is_parser(parser) {
        return None;
    }
    let default_enabled = checkpoint
        .is_some_and(|source| super::ModelEffort::detect(source) == super::ModelEffort::Hunyuan);
    Some((default_enabled, DISABLE_EFFORT_VALUES))
}

pub(in crate::render) fn apply(
    effort: Option<&Value>,
    kwargs: &mut HashMap<String, Value>,
) -> Result<(), String> {
    let effort = effort.filter(|value| !value.is_null()).or_else(|| {
        kwargs
            .get("reasoning_effort")
            .filter(|value| !value.is_null())
    });
    let normalized = match (effort, effort.and_then(Value::as_str)) {
        (None, _) if kwargs.get("enable_thinking") == Some(&Value::Bool(false)) => "no_think",
        (None, _) | (_, Some("medium" | "high" | "xhigh" | "max")) => "high",
        (_, Some("none" | "no_think")) => "no_think",
        (_, Some("minimal" | "low")) => "low",
        _ => return Err("Hunyuan reasoning_effort must be one of none, minimal, low, medium, high, xhigh, or max".into()),
    };
    kwargs.insert("reasoning_effort".into(), normalized.into());
    Ok(())
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;

    use serde_json::json;

    use super::apply;

    #[test]
    fn enable_thinking_false_without_effort_uses_no_think() {
        let mut kwargs = HashMap::from([("enable_thinking".to_owned(), json!(false))]);
        apply(None, &mut kwargs).unwrap();
        assert_eq!(kwargs.get("reasoning_effort"), Some(&json!("no_think")));

        // An explicit effort still takes precedence over enable_thinking=false.
        let mut kwargs = HashMap::from([("enable_thinking".to_owned(), json!(false))]);
        apply(Some(&json!("low")), &mut kwargs).unwrap();
        assert_eq!(kwargs.get("reasoning_effort"), Some(&json!("low")));
    }
}
