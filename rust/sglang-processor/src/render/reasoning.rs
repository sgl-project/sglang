//! The effort and thinking toggle SGLang's `ChatCompletionRequest` derives from
//! `thinking`, `reasoning`, and `reasoning_effort` (`protocol.py`), shared with hosts.

use std::sync::LazyLock;

use serde_json::Value;

/// `protocol.ReasoningEffortTier`.
pub(crate) const EFFORT_TIERS: [&str; 8] = [
    "none", "minimal", "low", "medium", "high", "xhigh", "ultra", "max",
];

/// The request's effort: `thinking.effort`, then `reasoning.effort`,
/// then `reasoning.reasoning_effort`, then the top-level `reasoning_effort`.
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
    .map(alias_off_effort)
}

/// `_alias_off_effort`: `"off"` names the `"none"` tier.
pub(crate) fn alias_off_effort(effort: &Value) -> &Value {
    static NONE: LazyLock<Value> = LazyLock::new(|| Value::from("none"));
    if effort == "off" { &NONE } else { effort }
}

/// The thinking toggle implied by `thinking`, effort, or `reasoning.enabled`
/// (a bare `thinking` object defaults to `Some(true)`).
pub fn requested_thinking(request: &Value) -> Option<bool> {
    if let Some(kind) = request["thinking"].get("type").filter(|v| !v.is_null()) {
        return Some(kind != "disabled");
    }
    if let Some(effort) = requested_effort(request) {
        return Some(effort != "none");
    }
    if request["thinking"].is_object() {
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
        enabled => minijinja::Value::from_serialize(enabled).is_true(),
    };
    enabled.then_some(true)
}
