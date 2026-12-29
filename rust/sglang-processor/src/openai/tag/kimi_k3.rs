//! Kimi-K3's tool-call structural tags (`function_call/kimik3_structural_tag.py`),
//! dumped as xgrammar's `StructuralTag.model_dump(by_alias=True)`.

use std::collections::HashSet;

use serde_json::{Map, Value, json};

use super::{
    Calls, Function, answer_whitespace_pattern, any_text, const_string, has_root_structure_ref,
    json_schema, json_schema_with_whitespace, optional, or, regex, sequence, star,
    strip_structural_tag_excludes, structural_tag, tag, tags_with_separator, triggered_tags,
};
use crate::kimi_k3_format::{
    ARGUMENT_CLOSE, CALL_CLOSE, CALL_OPEN, MESSAGE_CLOSE, RESPONSE_CLOSE, RESPONSE_OPEN,
    THINK_CLOSE, THINK_OPEN, TOOLS_CLOSE, TOOLS_OPEN,
};
use crate::openai::Unsupported;

const CLOSE_TOKEN: &str = "<|close|>";
const ARGUMENT_CLOSE_SUFFIX: &str = "argument<|sep|>";

const JSON_TYPES: [&str; 7] = [
    "string", "number", "integer", "boolean", "array", "object", "null",
];
/// The schema keywords `_schema_types` reads a type from, in its order.
const TYPE_KEYWORDS: [(&str, &str); 4] = [
    (
        "object",
        "additionalProperties dependentRequired dependentSchemas maxProperties minProperties \
         patternProperties properties propertyNames required",
    ),
    (
        "array",
        "contains items maxContains maxItems minContains minItems prefixItems uniqueItems",
    ),
    ("string", "format maxLength minLength pattern"),
    (
        "number",
        "exclusiveMaximum exclusiveMinimum maximum minimum multipleOf",
    ),
];

/// How deep and how long schema walks may run on one argument. Python recurses
/// until its recursion limit and then drops the tag; a schema past these bounds
/// is left to the engine, which does exactly that.
const MAX_SCHEMA_DEPTH: usize = 64;
const MAX_SCHEMA_STEPS: usize = 10_000;

/// `get_kimik3_structural_tag(..., tool_choice="none", thinking_mode=False)`:
/// forbids the tools section when tools are still listed in the prompt.
pub(in crate::openai) fn kimi_k3_none_tag() -> Value {
    structural_tag(sequence(vec![
        nonempty_response(),
        optional_message_close(),
    ]))
}

/// `get_kimik3_auto_tool_call_structural_tag` over `functions`, without the
/// `strip` tokens `strip_structural_tag_excludes` removes; `None` without tools.
pub(in crate::openai) fn kimi_k3_auto_tool_call_tag(
    functions: &[Function<'_>],
    parallel_tool_calls: bool,
    strip: &[&str],
) -> Result<Option<Value>, Unsupported> {
    if functions.is_empty() {
        return Ok(None);
    }
    let call_tags = functions
        .iter()
        .map(|&(name, parameters, _)| {
            let arguments =
                auto_arguments_format(parameters).ok_or(Unsupported("tool_definition"))?;
            Ok(tool_call_tag(name, arguments))
        })
        .collect::<Result<Vec<_>, Unsupported>>()?;
    let tools_tag = tool_calls_tag(call_tags, parallel_tool_calls);
    let mut tag = structural_tag(auto_suffix(tools_tag, parallel_tool_calls));
    strip_structural_tag_excludes(&mut tag, strip);
    Ok(Some(tag))
}

/// `get_kimik3_structural_tag` for `required`, named, and strict `auto` tool
/// choices (`thinking_mode=False`), without the `strip` tokens
/// `strip_structural_tag_excludes` removes.
pub(in crate::openai) fn kimi_k3_tool_tag(
    calls: Calls<'_>,
    functions: &[Function<'_>],
    parallel_tool_calls: bool,
    strip: &[&str],
) -> Result<Option<Value>, Unsupported> {
    let selected: Vec<Function<'_>> = match calls {
        Calls::Named(target) => functions
            .iter()
            .copied()
            .filter(|(declared, _, _)| *declared == target)
            .collect(),
        Calls::Required | Calls::Auto => functions.to_vec(),
    };
    if selected.is_empty() {
        return match calls {
            Calls::Auto => Ok(None),
            Calls::Required | Calls::Named(_) => Err(Unsupported("invalid_request")),
        };
    }
    let call_tags = selected
        .iter()
        .map(|&(name, parameters, strict)| {
            let arguments = tool_arguments_format(parameters, strict)?;
            Ok(tool_call_tag(name, arguments))
        })
        .collect::<Result<Vec<_>, Unsupported>>()?;
    let tools_tag = tool_calls_tag(call_tags, parallel_tool_calls);
    let format = match calls {
        Calls::Named(_) => sequence(vec![
            optional_response_close(),
            tools_tag,
            optional_message_close(),
        ]),
        Calls::Required => sequence(vec![
            optional(response(response_text())),
            tools_tag,
            optional_message_close(),
        ]),
        Calls::Auto => auto_suffix(tools_tag, parallel_tool_calls),
    };
    let mut tag = structural_tag(format);
    strip_structural_tag_excludes(&mut tag, strip);
    Ok(Some(tag))
}

/// `get_kimik3_answer_structural_tag` (`thinking_mode=False`, `any_whitespace=True`):
/// admits either a JSON response channel or (when `functions` is non-empty) a
/// tool-calls section.
pub(in crate::openai) fn kimi_k3_answer_tool_tag(
    functions: &[Function<'_>],
    parallel_tool_calls: bool,
    strict_arguments: bool,
    answer_schema: Value,
    max_whitespace_cnt: Option<i64>,
    strip: &[&str],
) -> Result<Value, Unsupported> {
    let ws = regex(&answer_whitespace_pattern(max_whitespace_cnt));
    let answer_format = json_schema_with_whitespace(answer_schema, "json", max_whitespace_cnt);
    let answer_branch = sequence(vec![
        response(sequence(vec![ws.clone(), answer_format])),
        optional_message_close(),
    ]);
    let format = if functions.is_empty() {
        answer_branch
    } else {
        let call_tags = functions
            .iter()
            .map(|&(name, parameters, strict)| {
                let arguments = if strict_arguments {
                    tool_arguments_format(parameters, strict)?
                } else {
                    auto_arguments_format(parameters).ok_or(Unsupported("tool_definition"))?
                };
                Ok(tool_call_tag(name, arguments))
            })
            .collect::<Result<Vec<_>, Unsupported>>()?;
        let tools_tag = tool_calls_tag(call_tags, parallel_tool_calls);
        let tools_branch = sequence(vec![
            optional(response(ws)),
            tools_tag,
            optional_message_close(),
        ]);
        or(vec![answer_branch, tools_branch])
    };
    let mut tag = structural_tag(format);
    strip_structural_tag_excludes(&mut tag, strip);
    Ok(tag)
}

fn escape_attr(value: &str) -> String {
    value.replace('&', "&amp;").replace('"', "&quot;")
}

fn xtml_type(json_type: &str) -> &'static str {
    match json_type {
        "string" => "string",
        "number" | "integer" => "number",
        "boolean" => "boolean",
        "array" => "array",
        "object" => "object",
        "null" => "null",
        _ => unreachable!("known JSON type"),
    }
}

fn response_text() -> Value {
    any_text(&["<|open|>", CLOSE_TOKEN])
}

fn response(content: Value) -> Value {
    or(vec![
        tag(RESPONSE_OPEN, content.clone(), RESPONSE_CLOSE),
        tag("", content, RESPONSE_CLOSE),
    ])
}

fn nonempty_response() -> Value {
    response(sequence(vec![
        regex(r"[^ \t\r\n<]|<[^|<]"),
        response_text(),
    ]))
}

fn optional_response_close() -> Value {
    optional(const_string(RESPONSE_CLOSE))
}

fn optional_message_close() -> Value {
    optional(const_string(MESSAGE_CLOSE))
}

fn auto_suffix(tools_tag: Value, parallel_tool_calls: bool) -> Value {
    // A retriggered second tools section would evade the single-call limit.
    let triggered = triggered_tags(
        &[TOOLS_OPEN],
        vec![tools_tag],
        false,
        !parallel_tool_calls,
        &[THINK_OPEN, THINK_CLOSE, CALL_OPEN],
    );
    if parallel_tool_calls {
        triggered
    } else {
        sequence(vec![triggered, optional_message_close()])
    }
}

/// `_tool_call_tag`.
fn tool_call_tag(name: &str, arguments: Value) -> Value {
    let name = escape_attr(name);
    tag(
        &format!("{CALL_OPEN} tool=\"{name}\" index=\""),
        sequence(vec![
            regex("[1-9][0-9]{0,3}"),
            const_string("\"<|sep|>"),
            arguments,
        ]),
        CALL_CLOSE,
    )
}

/// `_tool_calls_tag`.
fn tool_calls_tag(call_tags: Vec<Value>, parallel_tool_calls: bool) -> Value {
    let content = if parallel_tool_calls {
        tags_with_separator(call_tags, "", true)
    } else if call_tags.len() == 1 {
        call_tags.into_iter().next().expect("one tag")
    } else {
        or(call_tags)
    };
    tag(TOOLS_OPEN, content, TOOLS_CLOSE)
}

/// `_tool_arguments_format`.
fn tool_arguments_format(parameters: &Value, strict: Option<bool>) -> Result<Value, Unsupported> {
    if strict != Some(true) {
        let empty = Value::Object(Map::new());
        let root = if parameters.is_object() {
            parameters
        } else {
            &empty
        };
        return Ok(star(dynamic_argument_format(
            &Value::Bool(true),
            root,
            true,
        )?));
    }
    if parameters.is_null() {
        return Ok(const_string(""));
    }
    let Value::Object(schema) = parameters else {
        return Err(Unsupported("tool_definition"));
    };
    if has_root_structure_ref(parameters) {
        return Err(Unsupported("tool_definition"));
    }
    let mut steps = 0;
    let types = schema_types(parameters, parameters, &[], &mut steps)
        .ok_or(Unsupported("tool_definition"))?;
    if !types.contains(&"object") {
        return Err(Unsupported("tool_definition"));
    }
    strict_arguments_format(parameters, schema)
}

/// `_strict_arguments_format`.
fn strict_arguments_format(
    parameters: &Value,
    schema: &Map<String, Value>,
) -> Result<Value, Unsupported> {
    let empty_props = Value::Object(Map::new());
    let Value::Object(properties) = schema.get("properties").unwrap_or(&empty_props) else {
        return Err(Unsupported("tool_definition"));
    };
    let empty_req = Value::Array(Vec::new());
    let Value::Array(required) = schema.get("required").unwrap_or(&empty_req) else {
        return Err(Unsupported("tool_definition"));
    };
    let mut required_set = HashSet::with_capacity(required.len());
    for item in required {
        let key = item.as_str().ok_or(Unsupported("tool_definition"))?;
        if !properties.contains_key(key) {
            return Err(Unsupported("tool_definition"));
        }
        required_set.insert(key);
    }

    let mut elements = Vec::new();
    for (key, property) in properties {
        if !property.is_boolean() && !property.is_object() {
            return Err(Unsupported("tool_definition"));
        }
        let is_required = required_set.contains(key.as_str());
        let Some(argument) = known_argument_format(key, property, parameters)? else {
            if is_required {
                return Err(Unsupported("tool_definition"));
            }
            continue;
        };
        elements.push(if is_required {
            argument
        } else {
            optional(argument)
        });
    }

    match schema.get("additionalProperties") {
        None | Some(Value::Bool(true)) => {
            elements.push(star(dynamic_argument_format(
                &Value::Bool(true),
                parameters,
                false,
            )?));
        }
        Some(additional @ Value::Object(_)) => {
            elements.push(star(dynamic_argument_format(
                additional, parameters, false,
            )?));
        }
        Some(Value::Bool(false)) => {}
        Some(_) => return Err(Unsupported("tool_definition")),
    }
    if elements.is_empty() {
        return Ok(const_string(""));
    }
    Ok(sequence(elements))
}

/// `_known_argument_format`.
fn known_argument_format(
    key: &str,
    schema: &Value,
    root: &Value,
) -> Result<Option<Value>, Unsupported> {
    let escaped_key = escape_attr(key);
    let variants: Vec<Value> = argument_value_variants(schema, root, false)?
        .into_iter()
        .map(|(json_type, value_fmt)| {
            tag(
                &format!(
                    "<|open|>argument key=\"{escaped_key}\" type=\"{}\"<|sep|>",
                    xtml_type(json_type)
                ),
                value_fmt,
                ARGUMENT_CLOSE,
            )
        })
        .collect();
    Ok(match variants.len() {
        0 => None,
        1 => Some(variants.into_iter().next().expect("one variant")),
        _ => Some(or(variants)),
    })
}

/// `_dynamic_argument_format`.
fn dynamic_argument_format(
    schema: &Value,
    root: &Value,
    loose_strings: bool,
) -> Result<Value, Unsupported> {
    let variants: Vec<Value> = argument_value_variants(schema, root, loose_strings)?
        .into_iter()
        .map(|(json_type, value_fmt)| {
            sequence(vec![
                regex(r#"[^"& \t\r\n\f\v=<>]+"#),
                const_string(&format!("\" type=\"{}\"<|sep|>", xtml_type(json_type))),
                value_fmt,
            ])
        })
        .collect();
    let content = match variants.len() {
        0 => return Err(Unsupported("tool_definition")),
        1 => variants.into_iter().next().expect("one variant"),
        _ => or(variants),
    };
    Ok(tag("<|open|>argument key=\"", content, ARGUMENT_CLOSE))
}

/// `_argument_value_variants`.
fn argument_value_variants(
    schema: &Value,
    root: &Value,
    loose_strings: bool,
) -> Result<Vec<(&'static str, Value)>, Unsupported> {
    let mut steps = 0;
    let types =
        schema_types(schema, root, &[], &mut steps).ok_or(Unsupported("tool_definition"))?;
    let mut variants = Vec::with_capacity(types.len());
    for target_type in types {
        let restricted = restrict_schema_type(schema, target_type, root, &[], &mut steps)
            .ok_or(Unsupported("tool_definition"))?;
        if restricted == Value::Bool(false) {
            continue;
        }
        variants.push((
            target_type,
            value_format(restricted, target_type, loose_strings),
        ));
    }
    Ok(variants)
}

/// `_value_format`, including XGrammar's negative-integer lower-bound split.
fn value_format(mut schema: Value, target_type: &str, loose_string: bool) -> Value {
    if loose_string && target_type == "string" {
        return any_text(&[]);
    }
    if target_type == "integer"
        && let Value::Object(map) = &schema
        && !map.contains_key("maximum")
        && !map.contains_key("exclusiveMaximum")
        && !map.contains_key("multipleOf")
    {
        let json_int = |value: Option<&Value>| -> Option<i128> {
            let Value::Number(n) = value? else {
                return None;
            };
            n.as_i64()
                .map(i128::from)
                .or_else(|| n.as_u64().map(i128::from))
        };
        let lower_bound = [
            json_int(map.get("minimum")),
            json_int(map.get("exclusiveMinimum")).map(|v| v + 1),
        ]
        .into_iter()
        .flatten()
        .max();
        if lower_bound.is_some_and(|bound| bound < 0) {
            let mut negative = map.clone();
            negative.insert("maximum".into(), json!(-1));
            let mut nonnegative = map.clone();
            nonnegative.shift_remove("exclusiveMinimum");
            nonnegative.insert("minimum".into(), json!(0));
            schema = json!({"anyOf": [Value::Object(negative), Value::Object(nonnegative)]});
        }
    }
    let style = if target_type == "string" {
        "qwen_xml"
    } else {
        "json"
    };
    json_schema(schema, style)
}

/// `_with_root_definitions`.
fn with_root_definitions(schema: Value, root: &Value) -> Value {
    let Value::Object(root_map) = root else {
        return schema;
    };
    let Value::Object(mut result) = schema else {
        return schema;
    };
    for key in ["$defs", "definitions"] {
        if let Some(defs) = root_map.get(key)
            && !result.contains_key(key)
        {
            result.insert(key.into(), defs.clone());
        }
    }
    Value::Object(result)
}

/// `_matches_json_type`.
fn matches_json_type(value: &Value, target_type: &str) -> bool {
    let value_type = json_type(value);
    value_type == target_type || (target_type == "number" && value_type == "integer")
}

/// `_restrict_schema_type`; `None` on cyclic `$ref` or past the schema bounds.
fn restrict_schema_type<'a>(
    mut schema: &'a Value,
    target_type: &str,
    root: &'a Value,
    seen: &[&'a str],
    steps: &mut usize,
) -> Option<Value> {
    let mut path: Vec<&str> = seen.to_vec();
    let mut followed_ref = false;
    loop {
        *steps += 1;
        if path.len() > MAX_SCHEMA_DEPTH || *steps > MAX_SCHEMA_STEPS {
            return None;
        }
        let Value::Object(schema_map) = schema else {
            let value = if *schema == Value::Bool(true) {
                json!({"type": target_type})
            } else {
                Value::Bool(false)
            };
            return Some(if followed_ref {
                with_root_definitions(value, root)
            } else {
                value
            });
        };
        if let Some(Value::String(reference)) = schema_map.get("$ref")
            && let Some(target) = resolve_local_ref(reference, root)
        {
            if path.contains(&reference.as_str()) {
                return None;
            }
            path.push(reference.as_str());
            followed_ref = true;
            schema = target;
            continue;
        }
        break;
    }
    let Value::Object(schema_map) = schema else {
        unreachable!("loop breaks only on object schema")
    };

    let mut result = schema_map.clone();
    match result.get("type") {
        Some(Value::Array(types)) => {
            if !types.iter().any(|t| t == target_type) {
                return Some(Value::Bool(false));
            }
            result.insert("type".into(), json!(target_type));
        }
        Some(Value::String(t)) => {
            if t != target_type {
                return Some(Value::Bool(false));
            }
        }
        _ => {
            result.insert("type".into(), json!(target_type));
        }
    }

    path.push("");
    for keyword in ["anyOf", "oneOf"] {
        let Some(Value::Array(options)) = result.get(keyword).cloned() else {
            continue;
        };
        let mut restricted = Vec::new();
        for option in &options {
            if (option.is_boolean() || option.is_object())
                && schema_types(option, root, &[], steps)?.contains(&target_type)
            {
                restricted.push(restrict_schema_type(
                    option,
                    target_type,
                    root,
                    &path,
                    steps,
                )?);
            }
        }
        if restricted.is_empty() {
            return Some(Value::Bool(false));
        }
        if restricted.len() == 1
            && let Value::Object(only) = &restricted[0]
        {
            result.shift_remove(keyword);
            for (k, v) in only {
                result.insert(k.clone(), v.clone());
            }
        } else {
            result.insert(keyword.into(), Value::Array(restricted));
        }
    }

    if let Some(Value::Array(values)) = result.get("enum").cloned() {
        let filtered: Vec<Value> = values
            .into_iter()
            .filter(|value| matches_json_type(value, target_type))
            .collect();
        if filtered.is_empty() {
            return Some(Value::Bool(false));
        }
        result.insert("enum".into(), Value::Array(filtered));
    }
    if let Some(value) = result.get("const")
        && !matches_json_type(value, target_type)
    {
        return Some(Value::Bool(false));
    }
    Some(with_root_definitions(Value::Object(result), root))
}

/// `_nonempty_argument_format`: a token-based end keeps the first close
/// token out of both content formats.
fn nonempty_argument_format(key: &str, xtml_type: &str) -> Value {
    let argument = tag(
        &format!(
            "<|open|>argument key=\"{}\" type=\"{xtml_type}\"<|sep|>",
            escape_attr(key)
        ),
        sequence(vec![
            json!({"type": "exclude_token", "exclude_tokens": []}),
            json!({"type": "any_tokens", "exclude_tokens": [], "max_tokens": null}),
        ]),
        json!({"type": "token", "token": CLOSE_TOKEN}),
    );
    sequence(vec![argument, const_string(ARGUMENT_CLOSE_SUFFIX)])
}

/// `_auto_tool_arguments_format`: required arguments present and non-empty, then any text.
fn auto_arguments_format(parameters: &Value) -> Option<Value> {
    let loose = || Some(any_text(&[]));
    let Value::Object(schema) = parameters else {
        return loose();
    };
    let empty = Value::Object(Map::new());
    let properties = schema.get("properties").unwrap_or(&empty);
    let no_required = Value::Array(Vec::new());
    let required = schema.get("required").unwrap_or(&no_required);
    let (Value::Object(properties), Value::Array(required)) = (properties, required) else {
        return loose();
    };
    let mut elements = Vec::new();
    for key in required {
        let Some(key) = key.as_str() else {
            return loose();
        };
        let Some(property) = properties
            .get(key)
            .filter(|s| s.is_boolean() || s.is_object())
        else {
            return loose();
        };
        let Some(xtml_type) = single_xtml_type(property, parameters)? else {
            return loose();
        };
        elements.push(nonempty_argument_format(key, xtml_type));
    }
    if elements.is_empty() {
        let mut alternatives = Vec::new();
        for (key, property) in properties {
            if (property.is_boolean() || property.is_object())
                && let Some(xtml_type) = single_xtml_type(property, parameters)?
            {
                alternatives.push(nonempty_argument_format(key, xtml_type));
            }
        }
        match alternatives.len() {
            0 => return loose(),
            1 => elements.push(alternatives.remove(0)),
            _ => elements.push(or(alternatives)),
        }
    }
    elements.push(any_text(&[CALL_OPEN, CALL_CLOSE]));
    Some(sequence(elements))
}

/// `_single_xtml_type`; the outer `None` is past the schema bounds.
fn single_xtml_type(schema: &Value, root: &Value) -> Option<Option<&'static str>> {
    let mut steps = 0;
    Some(
        match schema_types(schema, root, &[], &mut steps)?.as_slice() {
            [only] => Some(xtml_type(only)),
            _ => None,
        },
    )
}

/// `_json_type`.
fn json_type(value: &Value) -> &'static str {
    match value {
        Value::Null => "null",
        Value::Bool(_) => "boolean",
        Value::Number(n) if !(n.is_i64() || n.is_u64()) => "number",
        Value::Number(_) => "integer",
        Value::String(_) => "string",
        Value::Array(_) => "array",
        Value::Object(_) => "object",
    }
}

/// `_resolve_local_ref`.
fn resolve_local_ref<'a>(reference: &str, root: &'a Value) -> Option<&'a Value> {
    let path = reference.strip_prefix("#/")?;
    let mut value = root;
    for part in path.split('/') {
        let key = part.replace("~1", "/").replace("~0", "~");
        value = value.as_object()?.get(&key)?;
    }
    (value.is_boolean() || value.is_object()).then_some(value)
}

/// The JSON types in `JSON_TYPES` order that are members of `set`.
fn ordered(set: impl Fn(&str) -> bool) -> Vec<&'static str> {
    JSON_TYPES.into_iter().filter(|t| set(t)).collect()
}

/// `_schema_types`; `seen` holds the `$ref`s already followed on this path.
/// `None` past `MAX_SCHEMA_DEPTH` or `MAX_SCHEMA_STEPS`.
fn schema_types(
    schema: &Value,
    root: &Value,
    seen: &[&str],
    steps: &mut usize,
) -> Option<Vec<&'static str>> {
    *steps += 1;
    if seen.len() > MAX_SCHEMA_DEPTH || *steps > MAX_SCHEMA_STEPS {
        return None;
    }
    let schema = match schema {
        Value::Bool(false) => return Some(Vec::new()),
        Value::Object(schema) => schema,
        _ => return Some(JSON_TYPES.to_vec()),
    };
    if let Some(Value::String(reference)) = schema.get("$ref")
        && !seen.contains(&reference.as_str())
        && let Some(target) = resolve_local_ref(reference, root)
    {
        let seen = [seen, &[reference.as_str()]].concat();
        return schema_types(target, root, &seen, steps);
    }
    // Nesting without `$ref`s also counts toward the depth.
    let nested = [seen, &[""]].concat();
    let mut branches = |options: &Vec<Value>| -> Option<Vec<Vec<&'static str>>> {
        options
            .iter()
            .filter(|o| o.is_boolean() || o.is_object())
            .map(|o| schema_types(o, root, &nested, steps))
            .collect()
    };
    match schema.get("type") {
        Some(Value::String(t)) => {
            return Some(match JSON_TYPES.iter().find(|j| *j == t) {
                Some(t) => vec![*t],
                None => JSON_TYPES.to_vec(),
            });
        }
        Some(Value::Array(types)) => return Some(ordered(|t| types.iter().any(|v| v == t))),
        _ => {}
    }
    for keyword in ["anyOf", "oneOf"] {
        if let Some(Value::Array(options)) = schema.get(keyword) {
            let types = branches(options)?.concat();
            return Some(ordered(|t| types.contains(&t)));
        }
    }
    if let Some(Value::Array(options)) = schema.get("allOf") {
        let widen = |types: Vec<&'static str>| -> Vec<&'static str> {
            let mut types = types;
            if types.contains(&"number") && !types.contains(&"integer") {
                types.push("integer");
            }
            types
        };
        let constrained: Vec<Vec<&'static str>> = branches(options)?
            .into_iter()
            .filter(|types| ordered(|t| types.contains(&t)) != JSON_TYPES.to_vec())
            .collect();
        if let Some((first, rest)) = constrained.split_first() {
            let mut result = widen(first.clone());
            for types in rest {
                let widened = widen(types.clone());
                result.retain(|t| widened.contains(t));
            }
            // number survives only if every branch allows it, making integer redundant.
            if result.contains(&"number") {
                result.retain(|t| *t != "integer");
            }
            return Some(ordered(|t| result.contains(&t)));
        }
    }
    if let Some(value) = schema.get("const") {
        return Some(vec![json_type(value)]);
    }
    if let Some(Value::Array(values)) = schema.get("enum") {
        let types: Vec<&str> = values.iter().map(json_type).collect();
        return Some(ordered(|t| types.contains(&t)));
    }
    Some(
        TYPE_KEYWORDS
            .iter()
            .find(|(_, keywords)| keywords.split_whitespace().any(|k| schema.contains_key(k)))
            .map_or_else(|| JSON_TYPES.to_vec(), |(json_type, _)| vec![*json_type]),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Parameters whose required argument is `hops + 1` `$ref`s from its type,
    /// or with `fanout`, `hops` levels that each refer twice to the next.
    fn ref_parameters(hops: usize, fanout: bool) -> Value {
        let mut defs: Map<String, Value> = (0..hops)
            .map(|i| {
                let next = json!({"$ref": format!("#/$defs/D{}", i + 1)});
                let def = match fanout {
                    true => json!({"anyOf": [next, next]}),
                    false => next,
                };
                (format!("D{i}"), def)
            })
            .collect();
        defs.insert(format!("D{hops}"), json!({"type": "integer"}));
        json!({
            "type": "object",
            "properties": {"x": {"$ref": "#/$defs/D0"}},
            "required": ["x"],
            "$defs": defs,
        })
    }

    /// `$ref` chains, cycles, and fan-outs past the bounds go to the engine, on
    /// a small stack, in both auto and strict schema walks.
    #[test]
    fn schema_types_are_bounded() {
        std::thread::Builder::new()
            .stack_size(256 * 1024)
            .spawn(|| {
                let auto =
                    |params: Value| kimi_k3_auto_tool_call_tag(&[("f", &params, None)], true, &[]);
                let strict = |params: Value| {
                    kimi_k3_tool_tag(Calls::Auto, &[("f", &params, Some(true))], true, &[])
                };
                assert!(matches!(
                    auto(ref_parameters(MAX_SCHEMA_DEPTH - 1, false)),
                    Ok(Some(_))
                ));
                assert!(matches!(
                    strict(ref_parameters(MAX_SCHEMA_DEPTH - 1, false)),
                    Ok(Some(_))
                ));
                let tool_def = Err(Unsupported("tool_definition"));
                assert_eq!(auto(ref_parameters(MAX_SCHEMA_DEPTH, false)), tool_def);
                assert_eq!(auto(ref_parameters(10_000, false)), tool_def);
                assert_eq!(auto(ref_parameters(30, true)), tool_def);
                assert_eq!(strict(ref_parameters(MAX_SCHEMA_DEPTH, false)), tool_def);
                assert_eq!(strict(ref_parameters(30, true)), tool_def);
                let cyclic = json!({
                    "type": "object",
                    "properties": {"x": {"$ref": "#/$defs/Loop"}},
                    "required": ["x"],
                    "$defs": {"Loop": {"$ref": "#/$defs/Loop"}},
                });
                assert_eq!(strict(cyclic), tool_def);
                let anyof_cyclic = json!({
                    "type": "object",
                    "properties": {"x": {"$ref": "#/$defs/A"}},
                    "required": ["x"],
                    "$defs": {"A": {"anyOf": [{"type": "string"}, {"$ref": "#/$defs/A"}]}},
                });
                assert_eq!(strict(anyof_cyclic), tool_def);
            })
            .unwrap()
            .join()
            .unwrap();
    }

    #[test]
    fn call_index_regex_is_bounded() {
        let params = json!({"type": "object", "properties": {}});
        let unstripped = kimi_k3_auto_tool_call_tag(&[("ping", &params, None)], true, &[])
            .unwrap()
            .unwrap();
        let serialized = unstripped.to_string();
        assert!(serialized.contains(r#""pattern":"[1-9][0-9]{0,3}""#));
        assert!(!serialized.contains(r#""pattern":"[1-9][0-9]*""#));
        assert_eq!(
            unstripped["format"]["excludes"],
            json!([THINK_OPEN, THINK_CLOSE, CALL_OPEN])
        );
        let stripped = kimi_k3_auto_tool_call_tag(
            &[("ping", &params, None)],
            true,
            &[THINK_OPEN, THINK_CLOSE],
        )
        .unwrap()
        .unwrap();
        assert_eq!(stripped["format"]["excludes"], json!([CALL_OPEN]));
    }
}
