//! xgrammar's `qwen_3_coder` model structural tag (`get_qwen_3_5_structural_tag`),
//! as `BaseFormatDetector.get_structural_tag` asks `get_model_structural_tag`
//! for it under SGLang's `qwen3_coder` tool parser: for a forced call, or for
//! `auto` over strict tools. The tag has no reasoning prefix: `serving_chat`
//! asks for one only without a reasoning parser, where `_get_reasoning_from_request`
//! is false, or on the Qwen4 checkpoints this port does not model.

use serde_json::Value;

use super::{
    Calls, Function, function_parameters, json_schema, structural_tag, tag, triggered_tags,
};
use crate::openai::Unsupported;

/// A call's opening up to its function name, which also triggers a call.
const CALL_OPEN: &str = "<tool_call>\n<function=";
const CALL_CLOSE: &str = "\n</function>\n</tool_call>";
/// What free text excludes, unless a reasoning parser owns these tokens.
const THINK_TOKENS: [&str; 2] = ["<think>", "</think>"];

/// `None` when the tag adds no constraint: `auto` without strict tools.
///
/// # Errors
/// A named choice that matches more than one tool, which xgrammar's
/// `normalize_tool_choice` raises on, and the parameters
/// [`function_parameters`] does not reproduce.
pub(in crate::openai) fn qwen3_coder_tool_tag(
    calls: Calls<'_>,
    functions: &[Function<'_>],
    parallel_tool_calls: bool,
) -> Result<Option<Value>, Unsupported> {
    let any_calls = |at_least_one: bool| -> Result<Value, Unsupported> {
        let tags = functions.iter().map(call).collect::<Result<_, _>>()?;
        Ok(triggered_tags(
            &[CALL_OPEN],
            tags,
            at_least_one,
            !parallel_tool_calls,
            &THINK_TOKENS,
        ))
    };
    let format = match calls {
        Calls::Required => any_calls(true)?,
        Calls::Named(name) => {
            let named: Vec<_> = functions
                .iter()
                .filter(|(declared, _, _)| *declared == name)
                .collect();
            let [function] = named[..] else {
                return Err(Unsupported("tool_definition"));
            };
            call(function)?
        }
        Calls::Auto if functions.iter().any(|(_, _, strict)| *strict == Some(true)) => {
            any_calls(false)?
        }
        Calls::Auto => return Ok(None),
    };
    Ok(Some(structural_tag(format)))
}

fn call(&(name, parameters, strict): &Function<'_>) -> Result<Value, Unsupported> {
    let begin = format!("{CALL_OPEN}{name}>\n");
    Ok(tag(
        &begin,
        json_schema(function_parameters(parameters, strict)?, "qwen_xml"),
        CALL_CLOSE,
    ))
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;
    use crate::py::python_json;

    fn city() -> Value {
        json!({"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]})
    }

    fn tag_text(calls: Calls<'_>, functions: &[Function<'_>], parallel: bool) -> Option<String> {
        qwen3_coder_tool_tag(calls, functions, parallel)
            .unwrap()
            .map(|tag| python_json(&tag, true))
    }

    /// `json.dumps(get_model_structural_tag("qwen_3_coder", tools, tool_choice,
    /// reasoning=False, parallel_tool_calls=...).model_dump(by_alias=True))`
    /// under xgrammar 0.2.9, for the same tools.
    #[test]
    fn tags_match_xgrammar() {
        let city = city();
        let time = json!({"type": "object", "properties": {"tz": {"type": "string"}}});
        let functions = [
            ("get_weather", &city, None),
            ("get_time", &time, Some(false)),
            ("ping", &Value::Null, None),
        ];
        let get_weather = r#"{"type": "tag", "begin": "<tool_call>\n<function=get_weather>\n", "content": {"type": "json_schema", "json_schema": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}, "style": "qwen_xml", "any_order": false, "max_whitespace_cnt": null, "excludes": []}, "end": "\n</function>\n</tool_call>"}"#;
        let get_time = r#"{"type": "tag", "begin": "<tool_call>\n<function=get_time>\n", "content": {"type": "json_schema", "json_schema": true, "style": "qwen_xml", "any_order": false, "max_whitespace_cnt": null, "excludes": []}, "end": "\n</function>\n</tool_call>"}"#;
        let ping = r#"{"type": "tag", "begin": "<tool_call>\n<function=ping>\n", "content": {"type": "json_schema", "json_schema": true, "style": "qwen_xml", "any_order": false, "max_whitespace_cnt": null, "excludes": []}, "end": "\n</function>\n</tool_call>"}"#;
        let triggered = |at_least_one: bool, stop_after_first: bool| {
            format!(
                r#"{{"type": "structural_tag", "format": {{"type": "triggered_tags", "triggers": ["<tool_call>\n<function="], "tags": [{get_weather}, {get_time}, {ping}], "at_least_one": {at_least_one}, "stop_after_first": {stop_after_first}, "excludes": ["<think>", "</think>"]}}}}"#
            )
        };
        assert_eq!(
            tag_text(Calls::Named("get_weather"), &functions, false),
            Some(format!(
                r#"{{"type": "structural_tag", "format": {get_weather}}}"#
            ))
        );
        assert_eq!(
            tag_text(Calls::Required, &functions, true),
            Some(triggered(true, false))
        );
        assert_eq!(
            tag_text(Calls::Required, &functions, false),
            Some(triggered(true, true))
        );
        let mut strict = functions;
        strict[0].2 = Some(true);
        let strict_auto = tag_text(Calls::Auto, &strict, true).unwrap();
        assert_eq!(strict_auto, triggered(false, false));
    }

    #[test]
    fn auto_without_strict_tools_adds_nothing() {
        let city = city();
        let functions = [("a", &city, None), ("b", &city, Some(false))];
        assert_eq!(tag_text(Calls::Auto, &functions, true), None);
    }

    /// xgrammar raises on a named choice that matches several tools, and
    /// SGLang then constrains the call by the JSON-array schema instead.
    #[test]
    fn what_python_does_not_tag_is_refused() {
        let city = city();
        let refused = |calls: Calls<'_>, functions: &[Function<'_>]| {
            qwen3_coder_tool_tag(calls, functions, true).err()
        };
        assert_eq!(
            refused(Calls::Named("a"), &[("a", &city, None), ("a", &city, None)]),
            Some(Unsupported("tool_definition"))
        );
        let root_ref = json!({"type": "object", "properties": {
            "a": {"$ref": "#/properties/b"}, "b": {"type": "string"}}});
        assert_eq!(
            refused(Calls::Required, &[("a", &root_ref, None)]),
            Some(Unsupported("tool_definition"))
        );
        // Without the schema, its refs never reach the tag.
        assert_eq!(
            refused(Calls::Required, &[("a", &root_ref, Some(false))]),
            None
        );
    }
}
