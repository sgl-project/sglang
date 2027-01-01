//! Nemotron 3's `effort_kwarg` in `parser/template_detection.py`.

use std::collections::HashMap;

use serde_json::Value;

pub(in crate::render) fn matches_template(source: &str) -> bool {
    source.contains("low_effort") && source.contains("truncate_history_thinking")
}

pub(super) fn apply(effort: Option<&Value>, kwargs: &mut HashMap<String, Value>) {
    if effort.and_then(Value::as_str) == Some("low") {
        kwargs
            .entry("low_effort".into())
            .or_insert(Value::Bool(true));
    }
}
