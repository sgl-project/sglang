//! Beam-1.0 Harmony/XML structural-tag grammars
//! (`function_call/response_template_structural_tag.py`, `parser/response_template.py`).

use std::collections::HashMap;

use serde_json::{Value, json};

use crate::ProcessorError;
use crate::beam_format::{
    BeamPrefixState, CONTENT_CLOSES, CONTENT_OPEN, THINK_CLOSES, THINK_OPEN, TOOL_CLOSES,
    TOOL_OPEN_PREFIX, TOOL_OPEN_SUFFIX, beam_any_parameters, beam_prefix_region_state_with_keys,
    st_any_text, st_const, st_const_strings, st_json_schema, st_one_of, st_optional, st_sequence,
    st_tag, strict_xml_arguments,
};
use crate::py::python_json;

pub(crate) const REASONING_IN_GRAMMAR_KEY: &str = "__sglang_reasoning_in_grammar";

fn escape_regex_literal(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for ch in text.chars() {
        if matches!(
            ch,
            '.' | '^' | '$' | '*' | '+' | '?' | '{' | '}' | '[' | ']' | '\\' | '|' | '(' | ')'
        ) {
            out.push('\\');
        }
        out.push(ch);
    }
    out
}

fn beam_thinking_tag() -> Value {
    st_tag(
        THINK_OPEN.to_owned(),
        st_sequence(vec![
            json!({"type": "regex", "pattern": "[^<]"}),
            st_any_text(Vec::new()),
        ]),
        THINK_CLOSES.iter().map(|s| (*s).to_owned()).collect(),
    )
}

fn beam_answer_text() -> Vec<Value> {
    vec![
        st_any_text(CONTENT_CLOSES.iter().map(|s| (*s).to_owned()).collect()),
        st_optional(st_const_strings(CONTENT_CLOSES)),
    ]
}

fn beam_reply_format() -> Value {
    let mut elems = vec![st_const(CONTENT_OPEN)];
    elems.extend(beam_answer_text());
    st_sequence(elems)
}

fn build_tool_arg_formats(
    tools: &[(&str, Option<&Value>, bool)],
) -> Result<Option<Vec<Value>>, ProcessorError> {
    let default_params = json!({"type": "object", "properties": {}});
    let mut arg_formats = Vec::with_capacity(tools.len());
    for &(_, parameters, strict) in tools {
        let params = parameters.unwrap_or(&default_params);
        let args = match strict_xml_arguments(params) {
            Ok(Some(fmt)) => fmt,
            Ok(None) if strict => return Ok(None),
            Ok(None) => beam_any_parameters(),
            Err(msg) if strict => return Err(ProcessorError::InvalidRequest(msg)),
            Err(_) => beam_any_parameters(),
        };
        arg_formats.push(args);
    }
    Ok(Some(arg_formats))
}

fn beam_tool_calls_elements_opt(
    tools: &[(&str, Option<&Value>, bool)],
    parallel_tool_calls: bool,
) -> Result<Option<Vec<Value>>, ProcessorError> {
    let Some(arg_formats) = build_tool_arg_formats(tools)? else {
        return Ok(None);
    };
    let mut call_formats = Vec::with_capacity(tools.len());
    for (&(name, _, _), args) in tools.iter().zip(arg_formats) {
        if name.is_empty() || name.chars().any(|c| c.is_whitespace() || c == '<') {
            return Err(ProcessorError::InvalidRequest(format!(
                "tool name {name:?} cannot be encoded in tool calls"
            )));
        }
        let pattern = format!(
            "{TOOL_OPEN_PREFIX}{}{}",
            escape_regex_literal(name),
            escape_regex_literal(TOOL_OPEN_SUFFIX),
        );
        let opener = json!({"type": "regex", "pattern": pattern});
        call_formats.push(st_sequence(vec![opener, args]));
    }
    let call = st_one_of(call_formats);
    let closers = st_const_strings(TOOL_CLOSES);
    let mut elements = vec![call.clone()];
    if parallel_tool_calls {
        elements.push(json!({
            "type": "star",
            "content": st_sequence(vec![closers.clone(), call]),
        }));
    }
    elements.push(st_optional(closers));
    Ok(Some(elements))
}

fn wrap_structural_tag(mut elements: Vec<Value>, include_thinking: bool) -> String {
    if include_thinking {
        elements.insert(0, beam_thinking_tag());
    }
    let tag = json!({
        "type": "structural_tag",
        "format": st_sequence(elements),
    });
    python_json(&tag, true)
}

pub(crate) fn beam_tool_choice_structural_tag_opt(
    tools: &[(&str, Option<&Value>, bool)],
    parallel_tool_calls: bool,
    include_thinking: bool,
) -> Result<Option<String>, ProcessorError> {
    let Some(elements) = beam_tool_calls_elements_opt(tools, parallel_tool_calls)? else {
        return Ok(None);
    };
    Ok(Some(wrap_structural_tag(elements, include_thinking)))
}

pub(crate) fn beam_turn_structural_tag(
    tools: &[(&str, Option<&Value>, bool)],
    parallel_tool_calls: bool,
    include_thinking: bool,
) -> Result<String, ProcessorError> {
    let reply = beam_reply_format();
    let elements = if tools.is_empty() {
        vec![reply]
    } else {
        let Some(call_elems) = beam_tool_calls_elements_opt(tools, parallel_tool_calls)? else {
            return Err(ProcessorError::InvalidRequest(
                "BeamDetector cannot enforce strict tools with automatic tool choice for this response template".into(),
            ));
        };
        vec![st_one_of(vec![st_sequence(call_elems), reply])]
    };
    Ok(wrap_structural_tag(elements, include_thinking))
}

pub(crate) fn beam_json_answer_structural_tag(
    schema_json: &str,
    tools: &[(&str, Option<&Value>, bool)],
    parallel_tool_calls: bool,
    include_thinking: bool,
) -> Result<Option<String>, ProcessorError> {
    let schema: Value = serde_json::from_str(schema_json)
        .map_err(|error| ProcessorError::InvalidRequest(format!("invalid json_schema: {error}")))?;
    let reply = st_sequence(vec![st_const(CONTENT_OPEN), st_json_schema(schema)]);
    let elements = if tools.is_empty() {
        vec![reply]
    } else {
        let Some(call_elems) = beam_tool_calls_elements_opt(tools, parallel_tool_calls)? else {
            return Ok(None);
        };
        vec![st_one_of(vec![st_sequence(call_elems), reply])]
    };
    Ok(Some(wrap_structural_tag(elements, include_thinking)))
}

pub(crate) fn beam_answer_rest_structural_tag_for_prefix(prefix: &str) -> Option<String> {
    let empty = HashMap::new();
    (beam_prefix_region_state_with_keys(prefix, &empty, false) == BeamPrefixState::InContent).then(
        || {
            let tag = json!({
                "type": "structural_tag",
                "format": st_sequence(beam_answer_text()),
            });
            python_json(&tag, true)
        },
    )
}
