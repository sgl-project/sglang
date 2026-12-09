//! The `qwen_3_coder` structural tag of xgrammar's builtin
//! `get_qwen_3_5_structural_tag` (xgrammar 0.2.9), as
//! `BaseFormatDetector.get_structural_tag` asks for it under `"required"`, a
//! named tool, or `"auto"` over a strict tool. The lowered path never passes
//! `thinking_mode`, so `reasoning` is off; every other option is xgrammar's
//! default.
//!
//! Where xgrammar raises, Python constrains a forced call by its JSON-array
//! schema instead, so the request is `Unsupported` and goes to the engine.

use serde_json::Value;

use super::Unsupported;
use super::request::function_strict;
use super::structural_tag::{
    TagChoice, any_text, json_schema, structural_tag, tag, triggered_tags,
};
use crate::py::reads_unlike_python;
use crate::schema_defs::localize_root_refs;

const UNBUILT: Unsupported = Unsupported("tool_definition");

/// A call's opening up to its function name; also the tool-call trigger.
const CALL_OPEN: &str = "<tool_call>\n<function=";
const CALL_CLOSE: &str = "\n</function>\n</tool_call>";
const THINK_EXCLUDES: &[&str] = &["<think>", "</think>"];

/// `get_model_structural_tag(model="qwen_3_coder", ...)` over `tools` as
/// `Tool.model_dump` dumps them.
pub(super) fn tool_choice_tag(
    tools: &[Value],
    choice: TagChoice,
    parallel_tool_calls: bool,
) -> Result<Value, Unsupported> {
    let tools = tools.iter().map(localized).collect::<Result<Vec<_>, _>>()?;
    let functions = tools
        .iter()
        .map(function_definition)
        .collect::<Result<Vec<_>, _>>()?;
    let format = match choice {
        TagChoice::Named(name) => {
            // `normalize_tool_choice`: a forced name resolves to exactly one tool.
            let named: Vec<_> = functions.iter().filter(|f| f["name"] == name).collect();
            let [function] = named[..] else {
                return Err(UNBUILT);
            };
            call_tag(function)?
        }
        TagChoice::Auto if functions.is_empty() => any_text(THINK_EXCLUDES),
        TagChoice::Required if functions.is_empty() => return Err(UNBUILT),
        TagChoice::Auto | TagChoice::Required => triggered_tags(
            &[CALL_OPEN],
            functions
                .into_iter()
                .map(call_tag)
                .collect::<Result<_, _>>()?,
            choice == TagChoice::Required,
            !parallel_tool_calls,
            THINK_EXCLUDES,
        ),
    };
    Ok(structural_tag(format))
}

/// `BaseFormatDetector.get_structural_tag`: each tool's object `parameters`
/// with their root-structure refs localized against themselves, so the
/// `$defs` the XML-styled tag compiles as JSON resolve on their own.
fn localized(tool: &Value) -> Result<Value, Unsupported> {
    let mut tool = tool.clone();
    if let Some(parameters) = tool
        .get_mut("function")
        .and_then(|function| function.get_mut("parameters"))
        .filter(|parameters| parameters.is_object())
    {
        *parameters = localize_root_refs(parameters, parameters).map_err(|_| UNBUILT)?;
    }
    Ok(tool)
}

/// The tool's `function`, where xgrammar's `ToolParam` reads the dump as a
/// `FunctionToolParam`. Another `type`, or `parameters` that is not an
/// object, reads as a builtin tool, which the tag drops or xgrammar refuses.
fn function_definition(tool: &Value) -> Result<&Value, Unsupported> {
    let function = &tool["function"];
    let is_function = tool.get("type").is_none_or(|kind| kind == "function")
        && (function["parameters"].is_null() || function["parameters"].is_object());
    is_function.then_some(function).ok_or(UNBUILT)
}

/// One call's `TagFormat`, its arguments in the `qwen_xml` style held to
/// `_get_function_parameters`: any arguments for a tool without a schema or
/// with `strict: false`.
fn call_tag(function: &Value) -> Result<Value, Unsupported> {
    let schema = match &function["parameters"] {
        _ if function_strict(function) == Some(false) => Value::Bool(true),
        Value::Null => Value::Bool(true),
        // The tag carries the schema as Python dumps what it read.
        schema if reads_unlike_python(schema) => return Err(UNBUILT),
        schema => schema.clone(),
    };
    let name = function["name"].as_str().ok_or(UNBUILT)?;
    Ok(tag(
        &format!("{CALL_OPEN}{name}>\n"),
        json_schema(schema, "qwen_xml"),
        CALL_CLOSE,
    ))
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;
    use crate::py::python_json;

    fn tools() -> Value {
        json!([
            {"type": "function", "function": {"name": "get_weather", "description": "Weather.",
                "parameters": {"type": "object", "properties": {"city": {"type": "string"}},
                    "required": ["city"]}}},
            {"type": "function", "function": {"name": "get_time", "strict": false,
                "parameters": {"type": "object", "properties": {"tz": {"type": "string"}}}}},
            {"function": {"name": "ping"}},
        ])
    }

    fn dump(choice: TagChoice, parallel_tool_calls: bool) -> String {
        let tag = tool_choice_tag(tools().as_array().unwrap(), choice, parallel_tool_calls);
        python_json(&tag.unwrap(), true)
    }

    /// `BaseFormatDetector.get_structural_tag` localizes a ref into the
    /// parameters' own structure before the tag compiles them.
    #[test]
    fn root_structure_refs_are_localized() {
        let tools = json!([{"type": "function", "function": {"name": "f", "parameters": {
            "type": "object",
            "properties": {"a": {"type": "string"}, "b": {"$ref": "#/properties/a"}}}}}]);
        let tag = tool_choice_tag(tools.as_array().unwrap(), TagChoice::Named("f"), true).unwrap();
        let schema = &tag["format"]["content"]["json_schema"];
        assert_eq!(
            schema["properties"]["b"],
            json!({"$ref": "#/$defs/root_ref_0"})
        );
        assert_eq!(schema["$defs"], json!({"root_ref_0": {"type": "string"}}));
    }

    /// `json.dumps(get_model_structural_tag("qwen_3_coder", ...).model_dump(by_alias=True))`
    /// of the same tools under xgrammar 0.2.9, `reasoning=False`.
    #[test]
    fn tags_match_xgrammar() {
        let get_weather = r#"{"type": "tag", "begin": "<tool_call>\n<function=get_weather>\n", "content": {"type": "json_schema", "json_schema": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}, "style": "qwen_xml", "any_order": false, "max_whitespace_cnt": null, "excludes": []}, "end": "\n</function>\n</tool_call>"}"#;
        let get_time = r#"{"type": "tag", "begin": "<tool_call>\n<function=get_time>\n", "content": {"type": "json_schema", "json_schema": true, "style": "qwen_xml", "any_order": false, "max_whitespace_cnt": null, "excludes": []}, "end": "\n</function>\n</tool_call>"}"#;
        let ping = r#"{"type": "tag", "begin": "<tool_call>\n<function=ping>\n", "content": {"type": "json_schema", "json_schema": true, "style": "qwen_xml", "any_order": false, "max_whitespace_cnt": null, "excludes": []}, "end": "\n</function>\n</tool_call>"}"#;
        assert_eq!(
            dump(TagChoice::Named("get_weather"), true),
            format!(r#"{{"type": "structural_tag", "format": {get_weather}}}"#)
        );
        let triggered = |at_least_one: bool, stop_after_first: bool| {
            format!(
                r#"{{"type": "structural_tag", "format": {{"type": "triggered_tags", "triggers": ["<tool_call>\n<function="], "tags": [{get_weather}, {get_time}, {ping}], "at_least_one": {at_least_one}, "stop_after_first": {stop_after_first}, "excludes": ["<think>", "</think>"]}}}}"#
            )
        };
        assert_eq!(dump(TagChoice::Required, true), triggered(true, false));
        assert_eq!(dump(TagChoice::Required, false), triggered(true, true));
        assert_eq!(dump(TagChoice::Auto, true), triggered(false, false));
    }

    /// Tools xgrammar raises on, for which SGLang constrains by JSON schema
    /// instead, and schemas whose numbers Python would print otherwise.
    #[test]
    fn tools_xgrammar_refuses_go_to_the_engine() {
        let tag = |tools: Value, choice| tool_choice_tag(tools.as_array().unwrap(), choice, true);
        let function = |parameters: Value| {
            let function = json!({"name": "f", "parameters": parameters});
            json!({"type": "function", "function": function})
        };
        for parameters in [json!(true), json!([]), json!("object")] {
            assert_eq!(
                tag(json!([function(parameters.clone())]), TagChoice::Required),
                Err(UNBUILT),
                "{parameters}"
            );
        }
        let builtin = json!({"type": "web_search", "function": {"name": "f"}});
        assert_eq!(tag(json!([builtin]), TagChoice::Auto), Err(UNBUILT));
        let twice = json!([function(json!(null)), function(json!(null))]);
        assert_eq!(tag(twice, TagChoice::Named("f")), Err(UNBUILT));
        let negative_zero = function(json!({"type": "number", "minimum": -0.0}));
        assert_eq!(
            tag(json!([negative_zero]), TagChoice::Required),
            Err(UNBUILT)
        );
        // `strict: false` drops the schema, so its numbers never reach the tag.
        let unread = json!([{"type": "function", "function": {"name": "f", "strict": "no",
            "parameters": {"type": "number", "minimum": -0.0}}}]);
        assert!(tag(unread, TagChoice::Required).is_ok());
    }
}
