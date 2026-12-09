//! xgrammar's `deepseek_v4` and `deepseek_v4_1` model structural tags
//! (`get_model_structural_tag`), as `FunctionCallParser.get_structure_constraint`
//! builds them for a forced call or strict tools under SGLang's DeepSeek
//! reasoning parser, whose think tokens leave the excludes empty. Dumped as
//! `StructuralTag.model_dump(by_alias=True)`.

use serde_json::{Value, json};

use super::Unsupported;
use super::tools::{RequestTools, ToolChoice};

/// One DeepSeek version's DSML spelling.
struct Dsml {
    calls_open: &'static str,
    calls_close: &'static str,
    invoke_open: &'static str,
    invoke_close: &'static str,
    style: &'static str,
}

const V4: Dsml = Dsml {
    calls_open: "<｜DSML｜tool_calls>",
    calls_close: "</｜DSML｜tool_calls>",
    invoke_open: "<｜DSML｜invoke name=",
    invoke_close: "</｜DSML｜invoke>\n",
    style: "deepseek_xml",
};

const V41: Dsml = Dsml {
    calls_open: "<｜DSML｜ calls>",
    calls_close: "</｜DSML｜ calls>",
    invoke_open: "<｜DSML｜ invoke name=",
    invoke_close: "</｜DSML｜ invoke>\n",
    style: "deepseek_v4_1_xml",
};

/// `None` when the tag adds no constraint: `auto` without strict tools.
///
/// # Errors
/// What this port does not reproduce: strict tools next to non-strict ones,
/// which recipe rejects for V4.1, `parameters: true`, which Python fails on,
/// and `$ref`s into the root structure, which `localize_root_refs` rewrites.
pub(super) fn deepseek_tool_tag(
    tool_parser: &str,
    tools: &RequestTools,
    parallel_tool_calls: bool,
) -> Result<Option<Value>, Unsupported> {
    let dsml = match tool_parser {
        "deepseekv4" => &V4,
        "deepseekv41" => &V41,
        _ => return Err(Unsupported("tool_parser")),
    };
    let functions: Vec<_> = tools.functions().collect();
    let strict = functions.iter().filter(|(_, _, strict)| *strict).count();
    if strict != 0 && strict != functions.len() {
        return Err(Unsupported("tool_choice"));
    }
    let calls = || -> Result<Value, Unsupported> {
        let tags = functions
            .iter()
            .map(|&(name, parameters, _)| invoke(dsml, name, parameters))
            .collect::<Result<Vec<_>, _>>()?;
        Ok(json!({
            "type": "tags_with_separator",
            "tags": tags,
            "separator": "",
            "at_least_one": true,
            "stop_after_first": !parallel_tool_calls,
        }))
    };
    let format = match &tools.choice {
        ToolChoice::Required => calls_block(dsml, calls()?),
        ToolChoice::Named(name) => {
            let &(name, parameters, _) = functions
                .iter()
                .find(|(declared, _, _)| declared == name)
                .ok_or(Unsupported("invalid_request"))?;
            calls_block(dsml, invoke(dsml, name, parameters)?)
        }
        ToolChoice::Auto if strict > 0 => json!({
            "type": "triggered_tags",
            "triggers": [dsml.calls_open],
            "tags": [{
                "type": "tag",
                "begin": format!("{}\n", dsml.calls_open),
                "content": calls()?,
                "end": dsml.calls_close,
            }],
            "at_least_one": false,
            "stop_after_first": true,
            "excludes": [],
        }),
        ToolChoice::Auto | ToolChoice::None => return Ok(None),
    };
    Ok(Some(json!({"type": "structural_tag", "format": format})))
}

/// The calls block a forced call must open, after the reply's text.
fn calls_block(dsml: &Dsml, calls: Value) -> Value {
    let open = json!({"type": "const_string", "value": format!("\n\n{}\n", dsml.calls_open)});
    let close = json!({"type": "const_string", "value": dsml.calls_close});
    json!({"type": "sequence", "elements": [open, calls, close]})
}

/// A tool without parameters takes any arguments.
fn invoke(dsml: &Dsml, name: &str, parameters: &Value) -> Result<Value, Unsupported> {
    let schema = match parameters {
        Value::Null => Value::Bool(true),
        Value::Object(_) if !has_root_structure_ref(parameters) => parameters.clone(),
        _ => return Err(Unsupported("tool_definition")),
    };
    Ok(json!({
        "type": "tag",
        "begin": format!("{}\"{name}\">\n", dsml.invoke_open),
        "content": {
            "type": "json_schema",
            "json_schema": schema,
            "style": dsml.style,
            "any_order": false,
            "max_whitespace_cnt": null,
            "excludes": [],
        },
        "end": dsml.invoke_close,
    }))
}

/// `is_root_structure_ref` anywhere in `schema`.
fn has_root_structure_ref(schema: &Value) -> bool {
    match schema {
        Value::Object(map) => {
            let root_ref = map
                .get("$ref")
                .and_then(Value::as_str)
                .is_some_and(|reference| {
                    (reference == "#" || reference.starts_with("#/"))
                        && !reference.starts_with("#/$defs/")
                        && !reference.starts_with("#/definitions/")
                });
            root_ref || map.values().any(has_root_structure_ref)
        }
        Value::Array(items) => items.iter().any(has_root_structure_ref),
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn request(tools: Value, choice: Value) -> RequestTools {
        let raw = json!({"tools": tools, "tool_choice": choice});
        RequestTools::parse(raw.as_object().unwrap())
            .unwrap()
            .unwrap()
    }

    fn tool(name: &str, parameters: Value, strict: bool) -> Value {
        json!({"type": "function", "function": {"name": name, "parameters": parameters, "strict": strict}})
    }

    fn city() -> Value {
        json!({"type": "object", "properties": {"city": {"type": "string"}},
            "required": ["city"], "additionalProperties": false})
    }

    /// `parallel_tool_calls: false` limits a required choice and strict `auto`
    /// to one call, and leaves a named choice as it is; `auto` without strict
    /// tools adds nothing. Shapes from `get_structure_constraint` in Python.
    #[test]
    fn tags_follow_the_choice_as_xgrammar_builds_them() {
        let two = json!([tool("a", city(), false), tool("b", city(), false)]);
        let tag = |tools: &Value, choice: Value, parallel| {
            deepseek_tool_tag("deepseekv41", &request(tools.clone(), choice), parallel)
                .unwrap()
                .map(|tag| tag["format"].clone())
        };
        for parallel in [true, false] {
            let required = tag(&two, json!("required"), parallel).unwrap();
            assert_eq!(required["elements"][1]["stop_after_first"], !parallel);
            assert_eq!(required["elements"][0]["value"], "\n\n<｜DSML｜ calls>\n");
            let named = tag(&two, json!({"function": {"name": "b"}}), parallel).unwrap();
            assert_eq!(
                named["elements"][1]["begin"],
                "<｜DSML｜ invoke name=\"b\">\n"
            );
        }
        let strict = json!([tool("a", city(), true)]);
        let auto = tag(&strict, json!("auto"), false).unwrap();
        assert_eq!(auto["stop_after_first"], true);
        assert_eq!(auto["tags"][0]["content"]["stop_after_first"], true);
        assert_eq!(tag(&two, json!("auto"), true), None);
    }

    #[test]
    fn v4_spells_its_dsml() {
        let tools = request(json!([tool("a", Value::Null, false)]), json!("required"));
        let format = deepseek_tool_tag("deepseekv4", &tools, true)
            .unwrap()
            .unwrap()["format"]
            .clone();
        assert_eq!(format["elements"][0]["value"], "\n\n<｜DSML｜tool_calls>\n");
        let invoke = &format["elements"][1]["tags"][0];
        assert_eq!(invoke["content"]["style"], "deepseek_xml");
        assert_eq!(invoke["content"]["json_schema"], true);
    }

    #[test]
    fn what_python_rewrites_or_rejects_is_refused() {
        let mixed = json!([tool("a", city(), true), tool("b", city(), false)]);
        let root_ref = json!({"type": "object", "properties": {"a": {"$ref": "#/properties/b"}, "b": {"type": "string"}}});
        let pool_ref = json!({"type": "object", "properties": {"a": {"$ref": "#/$defs/A"}},
            "$defs": {"A": {"type": "string"}}});
        let refused = |tools: Value| {
            deepseek_tool_tag("deepseekv41", &request(tools, json!("required")), true).err()
        };
        assert_eq!(refused(mixed), Some(Unsupported("tool_choice")));
        assert_eq!(
            refused(json!([tool("a", json!(true), false)])),
            Some(Unsupported("tool_definition"))
        );
        assert_eq!(
            refused(json!([tool("a", root_ref, false)])),
            Some(Unsupported("tool_definition"))
        );
        assert_eq!(refused(json!([tool("a", pool_ref, false)])), None);
    }
}
