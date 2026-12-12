//! Beam-1.0 Harmony/XML structural-tag grammars and grammar planning
//! (`function_call/response_template_structural_tag.py`, `parser/response_template.py`).

use std::collections::HashMap;

use serde_json::{Map, Value, json};

use crate::ProcessorError;
use crate::beam_format::{
    BeamGrammarStart, BeamPrefixState, CONTENT_CLOSES, CONTENT_OPEN, THINK_CLOSES, THINK_OPEN,
    TOOL_CLOSES, TOOL_OPEN_PREFIX, TOOL_OPEN_SUFFIX, beam_any_parameters,
    beam_prefix_region_state_with_keys, beam_starts_message, st_any_text, st_const,
    st_const_strings, st_json_schema, st_one_of, st_optional, st_sequence, st_tag,
    strict_xml_arguments,
};
use crate::py::python_json;

pub const REASONING_IN_GRAMMAR_KEY: &str = "__sglang_reasoning_in_grammar";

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

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum BeamToolChoice {
    Auto,
    None,
    Required,
    Named(String),
}

pub struct BeamGrammarInput<'a> {
    pub is_beam_reasoning: bool,
    pub is_beam_tools: bool,
    pub thinking: bool,
    pub prompt_prefix: &'a str,
    pub tools: &'a [(&'a str, Option<&'a Value>, bool)],
    pub tool_choice: &'a BeamToolChoice,
    pub parallel_tool_calls: bool,
    pub enable_turn_grammar: bool,
    pub existing_json_schema: Option<&'a str>,
    pub has_other_constraint: bool,
}

#[derive(Debug, Default)]
pub struct BeamGrammarPlan {
    pub structural_tag: Option<String>,
    pub json_schema: Option<String>,
    pub clear_json_schema: bool,
    pub reasoning_in_grammar: bool,
    pub clear_require_reasoning: bool,
    pub tool_grammar: bool,
    pub grammar_start: Option<BeamGrammarStart>,
    pub constrained: bool,
    pub json_call_array: bool,
    pub skip_tool_extraction: bool,
}

pub(crate) fn beam_json_call_array_schema(
    tools: &[(&str, Option<&Value>, bool)],
    parallel_tool_calls: bool,
) -> Result<String, ProcessorError> {
    let schemas: Vec<Value> = tools
        .iter()
        .map(|(name, params, _)| {
            let parameters = params
                .filter(|p| !p.is_null())
                .cloned()
                .unwrap_or_else(|| json!({"type": "object", "properties": {}}));
            json!({
                "properties": {
                    "name": {"type": "string", "enum": [name]},
                    "parameters": parameters,
                },
                "required": ["name", "parameters"],
            })
        })
        .collect();
    let items = if schemas.len() == 1 {
        schemas.into_iter().next().expect("one schema")
    } else {
        json!({"type": "object", "anyOf": schemas})
    };
    let mut schema = json!({
        "type": "array",
        "minItems": 1,
        "items": items,
    });
    if !parallel_tool_calls {
        schema["maxItems"] = json!(1);
    }
    for key in ["$defs", "definitions"] {
        let mut merged = Map::new();
        for (_, params, _) in tools {
            if let Some(defs) = params.and_then(|p| p.get(key)).and_then(Value::as_object) {
                for (def_name, def_val) in defs {
                    if let Some(existing) = merged.get(def_name) {
                        if existing != def_val {
                            return Err(ProcessorError::InvalidRequest(format!(
                                "Tool definition '{def_name}' has multiple schemas, which is not supported."
                            )));
                        }
                    } else {
                        merged.insert(def_name.clone(), def_val.clone());
                    }
                }
            }
        }
        if !merged.is_empty() {
            schema[key] = Value::Object(merged);
        }
    }
    Ok(python_json(&schema, true))
}

/// Plan Beam sampling constraints and parser state for both lowered and typed chat routes.
pub fn plan_beam_grammar(input: &BeamGrammarInput<'_>) -> Result<BeamGrammarPlan, ProcessorError> {
    let mut plan = BeamGrammarPlan::default();
    let existing_json_schema = input.existing_json_schema.filter(|s| !s.is_empty());
    let no_output_constraint = existing_json_schema.is_none() && !input.has_other_constraint;
    let has_tools = !input.tools.is_empty() && *input.tool_choice != BeamToolChoice::None;
    let explicit_non_parallel = input.is_beam_tools && has_tools && !input.parallel_tool_calls;
    let explicit_strict_tools =
        input.is_beam_tools && has_tools && input.tools.iter().any(|(_, _, strict)| *strict);
    if (explicit_non_parallel || explicit_strict_tools) && input.has_other_constraint {
        return Err(ProcessorError::InvalidRequest(
            "tool_choice cannot be combined with regex, ebnf, or structural_tag".into(),
        ));
    }

    let starts_message = beam_starts_message(input.prompt_prefix);
    let is_forced_tool = input.is_beam_tools
        && matches!(
            input.tool_choice,
            BeamToolChoice::Required | BeamToolChoice::Named(_)
        );
    let json_answer = !is_forced_tool && existing_json_schema.is_some();

    if is_forced_tool {
        if !no_output_constraint {
            return Err(ProcessorError::InvalidRequest(
                "tool_choice cannot be combined with response_format".into(),
            ));
        }
        let (selected, xml_parallel): (Vec<_>, bool) = match input.tool_choice {
            BeamToolChoice::Named(name) => (
                input
                    .tools
                    .iter()
                    .copied()
                    .filter(|(tname, _, _)| *tname == name.as_str())
                    .collect(),
                false,
            ),
            _ => (input.tools.to_vec(), input.parallel_tool_calls),
        };
        if selected.is_empty() {
            return Err(ProcessorError::InvalidRequest("invalid tool_choice".into()));
        }
        let include_thinking = input.thinking && input.is_beam_reasoning && starts_message;
        if let Some(tag) =
            beam_tool_choice_structural_tag_opt(&selected, xml_parallel, include_thinking)?
        {
            plan.structural_tag = Some(tag);
            plan.tool_grammar = true;
            plan.reasoning_in_grammar = include_thinking;
        } else {
            plan.json_schema = Some(beam_json_call_array_schema(
                &selected,
                input.parallel_tool_calls,
            )?);
            plan.json_call_array = true;
            if input.is_beam_reasoning {
                plan.grammar_start = Some(if input.thinking {
                    BeamGrammarStart::AfterReasoning
                } else {
                    BeamGrammarStart::FromStart
                });
            }
        }
    } else if input.is_beam_reasoning
        && input.thinking
        && !input.has_other_constraint
        && let Some(schema) = existing_json_schema
    {
        let beam_tools: &[(&str, Option<&Value>, bool)] = if has_tools && input.is_beam_tools {
            input.tools
        } else {
            &[]
        };
        let mut from_start = starts_message;
        let mut tag = beam_json_answer_structural_tag(
            schema,
            beam_tools,
            input.parallel_tool_calls,
            from_start,
        )?;
        if tag.is_none() && from_start {
            from_start = false;
            tag = beam_json_answer_structural_tag(
                schema,
                beam_tools,
                input.parallel_tool_calls,
                false,
            )?;
        }
        if let Some(tag) = tag {
            plan.grammar_start = Some(BeamGrammarStart::AtAnswer);
            plan.clear_json_schema = true;
            plan.structural_tag = Some(tag);
            plan.reasoning_in_grammar = from_start;
        } else {
            plan.grammar_start = Some(BeamGrammarStart::AfterReasoning);
        }
    } else if input.is_beam_reasoning
        && !input.thinking
        && !input.has_other_constraint
        && existing_json_schema.is_some()
    {
        plan.grammar_start = Some(BeamGrammarStart::FromStart);
    } else if input.is_beam_tools
        && no_output_constraint
        && (explicit_non_parallel || explicit_strict_tools || input.enable_turn_grammar)
    {
        if let Some(rest_tag) = beam_answer_rest_structural_tag_for_prefix(input.prompt_prefix) {
            plan.structural_tag = Some(rest_tag);
            plan.tool_grammar = true;
            plan.clear_require_reasoning = true;
        } else {
            let beam_tools: &[(&str, Option<&Value>, bool)] =
                if has_tools { input.tools } else { &[] };
            let include_thinking = input.thinking && input.is_beam_reasoning && starts_message;
            plan.structural_tag = Some(beam_turn_structural_tag(
                beam_tools,
                input.parallel_tool_calls,
                include_thinking,
            )?);
            plan.tool_grammar = true;
            plan.reasoning_in_grammar = include_thinking;
        }
    }

    plan.constrained = plan.tool_grammar || plan.grammar_start == Some(BeamGrammarStart::AtAnswer);
    plan.skip_tool_extraction = input.is_beam_tools
        && json_answer
        && plan.grammar_start != Some(BeamGrammarStart::AtAnswer);
    Ok(plan)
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
