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
    let effort = effort
        .or_else(|| kwargs.get("reasoning_effort"))
        .filter(|value| !value.is_null());
    let normalized = match (effort, effort.and_then(Value::as_str)) {
        (None, _) | (_, Some("medium" | "high" | "xhigh" | "max")) => "high",
        (_, Some("none" | "no_think")) => "no_think",
        (_, Some("minimal" | "low")) => "low",
        _ => return Err("Hunyuan reasoning_effort must be one of none, minimal, low, medium, high, xhigh, or max".into()),
    };
    kwargs.insert("reasoning_effort".into(), normalized.into());
    Ok(())
}
