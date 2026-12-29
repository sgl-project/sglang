//! xgrammar's `deepseek_v4` and `deepseek_v4_1` model structural tags
//! (`get_model_structural_tag`), as `FunctionCallParser.get_structure_constraint`
//! builds them for a forced call or strict tools under SGLang's DeepSeek
//! reasoning parser, whose think tokens leave the excludes empty.

use serde_json::Value;

use super::{
    Calls, Function, answer_whitespace_pattern, const_string, has_root_structure_ref, json_schema,
    json_schema_with_whitespace, or, regex, sequence, structural_tag, tag, tags_with_separator,
    triggered_tags,
};
use crate::openai::Unsupported;

/// One DeepSeek version's DSML spelling.
pub(in crate::openai) struct Dsml {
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

/// The DSML a DeepSeek tool parser is constrained by, under the encoding spec
/// and reasoning parser it pairs with; `None` for any other combination.
pub(in crate::openai) fn deepseek_dsml(
    tool_parser: Option<&str>,
    chat_encoding_spec: Option<&str>,
    reasoning_parser: Option<&str>,
) -> Option<&'static Dsml> {
    match (
        tool_parser?,
        chat_encoding_spec?,
        reasoning_parser?.to_ascii_lowercase().as_str(),
    ) {
        ("deepseekv4", "dsv4", "deepseek-v4") => Some(&V4),
        ("deepseekv41", "dsv41", "deepseek-v41") => Some(&V41),
        _ => None,
    }
}

/// `None` when the tag adds no constraint: `auto` without strict tools.
///
/// # Errors
/// Strict tools next to non-strict ones, which recipe rejects, and what this
/// port does not reproduce: `parameters: true`, which Python fails on, and
/// `$ref`s into the root structure, which `localize_root_refs` rewrites.
pub(in crate::openai) fn deepseek_tool_tag(
    dsml: &Dsml,
    calls: Calls<'_>,
    functions: &[Function<'_>],
    parallel_tool_calls: bool,
) -> Result<Option<Value>, Unsupported> {
    let strict = validate_strict_uniformity(functions)?;
    let format = match calls {
        Calls::Required => calls_block(dsml, dsml_calls(dsml, functions, parallel_tool_calls)?),
        Calls::Named(name) => {
            let &(name, parameters, strict) = functions
                .iter()
                .find(|(declared, _, _)| *declared == name)
                .ok_or(Unsupported("invalid_request"))?;
            calls_block(dsml, invoke(dsml, name, parameters, strict)?)
        }
        Calls::Auto if strict > 0 => {
            let open = format!("{}\n", dsml.calls_open);
            let block = tag(
                &open,
                dsml_calls(dsml, functions, parallel_tool_calls)?,
                dsml.calls_close,
            );
            triggered_tags(&[dsml.calls_open], vec![block], false, true, &[])
        }
        Calls::Auto => return Ok(None),
    };
    Ok(Some(structural_tag(format)))
}

/// `FunctionCallParser.get_answer_structure_constraint` Path B for DeepSeek-V4
/// and V4.1: `OrFormat(Sequence(ws, json_schema), Sequence(ws, dsml_open, calls, close))`.
pub(in crate::openai) fn deepseek_answer_tool_tag(
    dsml: &Dsml,
    functions: &[Function<'_>],
    parallel_tool_calls: bool,
    answer_schema: Value,
    max_whitespace_cnt: Option<i64>,
) -> Result<Option<Value>, Unsupported> {
    if functions.is_empty() {
        return Ok(None);
    }
    validate_strict_uniformity(functions)?;
    let calls = dsml_calls(dsml, functions, parallel_tool_calls)?;
    let ws = regex(&answer_whitespace_pattern(max_whitespace_cnt));
    let answer_branch = sequence(vec![
        ws.clone(),
        json_schema_with_whitespace(answer_schema, "json", max_whitespace_cnt),
    ]);
    let tool_branch = sequence(vec![
        ws,
        const_string(&format!("{}\n", dsml.calls_open)),
        calls,
        const_string(dsml.calls_close),
    ]);
    Ok(Some(structural_tag(or(vec![answer_branch, tool_branch]))))
}

fn validate_strict_uniformity(functions: &[Function<'_>]) -> Result<usize, Unsupported> {
    let strict = functions
        .iter()
        .filter(|(_, _, strict)| *strict == Some(true))
        .count();
    if strict != 0 && strict != functions.len() {
        return Err(Unsupported("invalid_request"));
    }
    Ok(strict)
}

fn dsml_calls(
    dsml: &Dsml,
    functions: &[Function<'_>],
    parallel_tool_calls: bool,
) -> Result<Value, Unsupported> {
    let tags = functions
        .iter()
        .map(|&(name, parameters, strict)| invoke(dsml, name, parameters, strict))
        .collect::<Result<_, _>>()?;
    let mut calls = tags_with_separator(tags, "", true);
    calls["stop_after_first"] = (!parallel_tool_calls).into();
    Ok(calls)
}

/// The calls block a forced call must open, after the reply's text.
fn calls_block(dsml: &Dsml, calls: Value) -> Value {
    let open = format!("\n\n{}\n", dsml.calls_open);
    sequence(vec![
        const_string(&open),
        calls,
        const_string(dsml.calls_close),
    ])
}

/// `_get_function_parameters`: a tool that is explicitly not strict, or has
/// no parameters, takes any arguments.
fn invoke(
    dsml: &Dsml,
    name: &str,
    parameters: &Value,
    strict: Option<bool>,
) -> Result<Value, Unsupported> {
    let schema = match parameters {
        _ if strict == Some(false) => Value::Bool(true),
        Value::Null => Value::Bool(true),
        Value::Object(_) if !has_root_structure_ref(parameters) => parameters.clone(),
        _ => return Err(Unsupported("tool_definition")),
    };
    let begin = format!("{}\"{name}\">\n", dsml.invoke_open);
    Ok(tag(
        &begin,
        json_schema(schema, dsml.style),
        dsml.invoke_close,
    ))
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn city() -> Value {
        json!({"type": "object", "properties": {"city": {"type": "string"}},
            "required": ["city"], "additionalProperties": false})
    }

    fn format(
        dsml: &Dsml,
        calls: Calls<'_>,
        functions: &[Function<'_>],
        parallel: bool,
    ) -> Option<Value> {
        deepseek_tool_tag(dsml, calls, functions, parallel)
            .unwrap()
            .map(|tag| tag["format"].clone())
    }

    /// `parallel_tool_calls: false` limits a required choice and strict `auto`
    /// to one call, and leaves a named choice as it is; `auto` without strict
    /// tools adds nothing. Shapes from `get_structure_constraint` in Python.
    #[test]
    fn tags_follow_the_choice_as_xgrammar_builds_them() {
        let city = city();
        let two = [("a", &city, None), ("b", &city, None)];
        for parallel in [true, false] {
            let required = format(&V41, Calls::Required, &two, parallel).unwrap();
            assert_eq!(required["elements"][1]["stop_after_first"], !parallel);
            assert_eq!(required["elements"][0]["value"], "\n\n<｜DSML｜ calls>\n");
            let named = format(&V41, Calls::Named("b"), &two, parallel).unwrap();
            assert_eq!(
                named["elements"][1]["begin"],
                "<｜DSML｜ invoke name=\"b\">\n"
            );
        }
        let auto = format(&V41, Calls::Auto, &[("a", &city, Some(true))], false).unwrap();
        assert_eq!(auto["stop_after_first"], true);
        assert_eq!(auto["tags"][0]["content"]["stop_after_first"], true);
        assert_eq!(format(&V41, Calls::Auto, &two, true), None);
    }

    /// An explicit `strict: false` frees the arguments, as xgrammar's
    /// `_get_function_parameters` does; an unset one keeps the schema.
    #[test]
    fn only_an_explicit_false_frees_the_arguments() {
        let city = city();
        let schema = |strict: Option<bool>, calls: Calls<'_>| {
            let format = format(&V41, calls, &[("a", &city, strict)], true).unwrap();
            let invoke = match format["elements"][1]["tags"].as_array() {
                Some(tags) => tags[0].clone(),
                None => format["elements"][1].clone(),
            };
            invoke["content"]["json_schema"].clone()
        };
        assert_eq!(schema(Some(false), Calls::Required), true);
        assert_eq!(schema(Some(false), Calls::Named("a")), true);
        assert_eq!(schema(None, Calls::Required), city);
    }

    #[test]
    fn v4_spells_its_dsml() {
        let format = format(&V4, Calls::Required, &[("a", &Value::Null, None)], true).unwrap();
        assert_eq!(format["elements"][0]["value"], "\n\n<｜DSML｜tool_calls>\n");
        let invoke = &format["elements"][1]["tags"][0];
        assert_eq!(invoke["content"]["style"], "deepseek_xml");
        assert_eq!(invoke["content"]["json_schema"], true);
    }

    #[test]
    fn only_matching_parsers_take_the_tag() {
        assert!(deepseek_dsml(Some("deepseekv4"), Some("dsv4"), Some("DEEPSEEK-V4")).is_some());
        assert!(deepseek_dsml(Some("deepseekv41"), Some("dsv41"), Some("deepseek-v41")).is_some());
        assert!(deepseek_dsml(Some("deepseekv41"), Some("dsv41"), Some("DEEPSEEK-V41")).is_some());
        assert!(deepseek_dsml(Some("deepseekv41"), Some("dsv4"), Some("deepseek-v41")).is_none());
        assert!(deepseek_dsml(Some("deepseekv4"), Some("dsv4"), None).is_none());
    }

    #[test]
    fn what_python_rewrites_or_rejects_is_refused() {
        let city = city();
        let root_ref = json!({"type": "object", "properties": {"a": {"$ref": "#/properties/b"}, "b": {"type": "string"}}});
        let pool_ref = json!({"type": "object", "properties": {"a": {"$ref": "#/$defs/A"}},
            "$defs": {"A": {"type": "string"}}});
        let refused = |functions: &[Function<'_>]| {
            deepseek_tool_tag(&V41, Calls::Required, functions, true).err()
        };
        assert_eq!(
            refused(&[("a", &city, Some(true)), ("b", &city, None)]),
            Some(Unsupported("invalid_request"))
        );
        assert_eq!(
            refused(&[("a", &json!(true), None)]),
            Some(Unsupported("tool_definition"))
        );
        assert_eq!(
            refused(&[("a", &root_ref, None)]),
            Some(Unsupported("tool_definition"))
        );
        assert_eq!(refused(&[("a", &pool_ref, None)]), None);
    }

    #[test]
    fn answer_tool_tag_strips_leading_newlines_and_respects_whitespace_and_strictness() {
        let city = city();
        let answer = json!({"type": "object"});
        let v4 = deepseek_answer_tool_tag(&V4, &[("a", &city, None)], true, answer.clone(), None)
            .unwrap()
            .unwrap();
        assert_eq!(
            v4["format"]["elements"][1]["elements"][1]["value"],
            "<｜DSML｜tool_calls>\n"
        );
        let v41 = deepseek_answer_tool_tag(
            &V41,
            &[("a", &city, Some(false))],
            false,
            answer.clone(),
            Some(2),
        )
        .unwrap()
        .unwrap();
        assert_eq!(
            v41["format"]["elements"][0]["elements"][0]["pattern"],
            r"[ \t\r\n]{0,2}"
        );
        assert_eq!(
            v41["format"]["elements"][0]["elements"][1]["max_whitespace_cnt"],
            2
        );
        assert_eq!(
            v41["format"]["elements"][1]["elements"][1]["value"],
            "<｜DSML｜ calls>\n"
        );
        assert_eq!(
            v41["format"]["elements"][1]["elements"][2]["stop_after_first"],
            true
        );
        assert_eq!(
            v41["format"]["elements"][1]["elements"][2]["tags"][0]["content"]["json_schema"],
            true
        );
        assert_eq!(
            deepseek_answer_tool_tag(
                &V41,
                &[("a", &city, Some(true)), ("b", &city, None)],
                true,
                answer,
                None,
            ),
            Err(Unsupported("invalid_request"))
        );
    }
}
