//! The effort and thinking toggle SGLang's `ChatCompletionRequest` derives from
//! `reasoning` and `reasoning_effort` (`protocol.py`), shared with hosts.

use serde_json::Value;

/// `protocol.ReasoningEffortTier`.
pub(crate) const EFFORT_TIERS: [&str; 8] = [
    "none", "minimal", "low", "medium", "high", "xhigh", "ultra", "max",
];

/// The request's effort: `thinking.effort`, then `reasoning.effort`, then
/// `reasoning.reasoning_effort`, then the top-level `reasoning_effort` (`protocol.py:1165`).
pub fn requested_effort(request: &Value) -> Option<&Value> {
    let thinking = &request["thinking"];
    let reasoning = &request["reasoning"];
    [
        &thinking["effort"],
        &reasoning["effort"],
        &reasoning["reasoning_effort"],
        &request["reasoning_effort"],
    ]
    .into_iter()
    .find(|effort| !effort.is_null())
}

/// The thinking toggle the request implies (`protocol.py:1155-1185`):
/// `thinking.type` wins, then effort (`!= "none"`), then an object `thinking`,
/// then a truthy `reasoning.enabled`/`enable`.
pub fn requested_thinking(request: &Value) -> Option<bool> {
    let thinking_cfg = &request["thinking"];
    if let Some(kind) = thinking_cfg.get("type").filter(|v| !v.is_null()) {
        return Some(kind != "disabled");
    }
    if let Some(effort) = requested_effort(request) {
        return Some(effort != "none");
    }
    if thinking_cfg.is_object() {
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
