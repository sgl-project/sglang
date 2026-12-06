//! Beam response-template markers, scanning helpers, XML parameter parsing,
//! schema coercion, and structural-tag builders (`parser/beam.py`,
//! `parser/response_template.py`, `parser/chat_parsing/response_parser.py`,
//! `function_call/response_template_structural_tag.py`).

use std::collections::{HashMap, HashSet};

use serde_json::{Map, Value, json};

use crate::ProcessorError;
use crate::py::{python_float, python_json, python_json_reencode};

pub(crate) const START_ANCHOR: &str = "<|start|>assistant";
pub(crate) const THINK_OPEN: &str = "<|channel|>analysis<|message|>";
// Checkpoint `tokenizer_config.json` `response_template` thinking closers
// (Python prefers these over `BEAM_RESPONSE_TEMPLATE`'s single closer).
pub(crate) const THINK_CLOSES: &[&str] = &[
    "<|end|><|start|>assistant",
    "<|constrain|><|start|>assistant",
    "<|start|>assistant",
];
#[cfg(feature = "openai")]
pub(crate) const THINK_END: &str = "<|end|><|start|>assistant";
pub(crate) const CONTENT_OPEN: &str = "<|channel|>final<|message|>";
pub(crate) const CONTENT_CLOSES: &[&str] = &["<|return|>", "<|end|>", "<|call|>"];
pub(crate) const TOOL_OPEN_PREFIX: &str = " to=";
pub(crate) const TOOL_OPEN_SUFFIX: &str = "<|channel|>analysis <|constrain|>xml<|message|>";
pub(crate) const TOOL_CLOSES: &[&str] = &["<|end|><|start|>assistant", "<|call|>"];
pub(crate) const PARAM_OPEN_PREFIX: &str = "<rfl:parameter name=\"";
pub(crate) const PARAM_OPEN_SUFFIX: &str = "\">\n";
pub(crate) const PARAM_CLOSE: &str = "\n</rfl:parameter>";
pub(crate) const PARAM_FOLLOW: &str = "\n<rfl:parameter name=\"";

const ANNOTATION_KEYS: &[&str] = &[
    "title",
    "description",
    "default",
    "examples",
    "deprecated",
    "$comment",
    "$schema",
    "$id",
];
const OBJECT_KEYS: &[&str] = &[
    "type",
    "properties",
    "required",
    "additionalProperties",
    "$defs",
    "definitions",
];
const TEXT_ALLOWED_KEYS: &[&str] = &["type", "nullable", "enum", "const", "anyOf", "oneOf"];
const ALL_JSON_TYPES: usize = 7;
const MAX_SCHEMA_DEPTH: usize = 32;

/// Match ` to=(?P<name>[^\s<]+)<|channel|>analysis <|constrain|>xml<|message|>`
/// at `pos`, returning `(name, end_offset)` (`parser/beam.py:BEAM_RESPONSE_TEMPLATE`).
pub(crate) fn match_tool_opener_at(text: &str, pos: usize) -> Option<(&str, usize)> {
    let rest = text.get(pos..)?.strip_prefix(TOOL_OPEN_PREFIX)?;
    let name_end = rest
        .find(|c: char| c.is_whitespace() || c == '<')
        .unwrap_or(rest.len());
    if name_end == 0 {
        return None;
    }
    let name = &rest[..name_end];
    if !rest[name_end..].starts_with(TOOL_OPEN_SUFFIX) {
        return None;
    }
    Some((
        name,
        pos + TOOL_OPEN_PREFIX.len() + name_end + TOOL_OPEN_SUFFIX.len(),
    ))
}

/// Find the earliest Beam tool-call opener in `text`, returning `(start, name, end)`
/// (`parser/beam.py:BEAM_RESPONSE_TEMPLATE`).
pub(crate) fn find_tool_opener(text: &str) -> Option<(usize, &str, usize)> {
    let mut offset = 0;
    while let Some(rel) = text[offset..].find(TOOL_OPEN_PREFIX) {
        let start = offset + rel;
        if let Some((name, end)) = match_tool_opener_at(text, start) {
            return Some((start, name, end));
        }
        offset = start + 1;
    }
    None
}

/// Byte length of the longest trailing suffix of `text` that can extend into a Beam
/// tool-call opener (`parser/chat_parsing/response_parser.py`).
pub(crate) fn partial_tool_opener_len(text: &str) -> usize {
    if let Some(idx) = text.rfind(TOOL_OPEN_PREFIX) {
        let rest = &text[idx + TOOL_OPEN_PREFIX.len()..];
        if rest.is_empty() {
            return text.len() - idx;
        }
        match rest.find(|c: char| c.is_whitespace() || c == '<') {
            None => return text.len() - idx,
            Some(name_end) if name_end > 0 && TOOL_OPEN_SUFFIX.starts_with(&rest[name_end..]) => {
                return text.len() - idx;
            }
            _ => {}
        }
    }
    longest_literal_prefix_hold(text, &[TOOL_OPEN_PREFIX])
}

/// Byte length of the longest non-empty proper prefix of any literal in `literals`
/// at the end of `text` (`parser/chat_parsing/response_parser.py`).
pub(crate) fn longest_literal_prefix_hold(text: &str, literals: &[&str]) -> usize {
    let mut best = 0;
    for &lit in literals {
        let max_len = lit.len().saturating_sub(1).min(text.len());
        for len in (best + 1..=max_len).rev() {
            if lit.is_char_boundary(len)
                && text.is_char_boundary(text.len() - len)
                && text.ends_with(&lit[..len])
            {
                best = len;
                break;
            }
        }
    }
    best
}

/// Find the earliest match among `literals`, breaking ties in slice order
/// (`parser/chat_parsing/response_parser.py`).
pub(crate) fn find_earliest_literal(text: &str, literals: &[&str]) -> Option<(usize, usize)> {
    let mut best: Option<(usize, usize)> = None;
    for &lit in literals {
        if let Some(pos) = text.find(lit)
            && best.is_none_or(|(best_pos, _)| pos < best_pos)
        {
            best = Some((pos, lit.len()));
        }
    }
    best
}

/// Byte length of a trailing partial closer in `text` that only lacks a suffix of
/// `START_ANCHOR` (`parser/response_template.py:_closer_rest`).
pub(crate) fn closer_prefix_at_eof(text: &str, closers: &[&str]) -> Option<usize> {
    for &closer in closers {
        if !closer.ends_with(START_ANCHOR) || closer == START_ANCHOR {
            continue;
        }
        let min_cut = closer.len() - START_ANCHOR.len();
        for cut in (min_cut..closer.len()).rev() {
            if closer.is_char_boundary(cut) && text.ends_with(&closer[..cut]) {
                return Some(cut);
            }
        }
    }
    None
}

/// Prepend Beam's answer opener when continuing at an assistant message start
/// (`entrypoints/openai/serving_chat.py:_append_assistant_prefix_to_prompt_ids`,
/// `parser/response_template.py:ResponseTemplateReasoningDetector.answer_opener`).
pub fn prepend_beam_continuation_opener(prompt: &str, continuation: &mut String) {
    if !continuation.is_empty() && prompt.ends_with(START_ANCHOR) {
        continuation.insert_str(0, CONTENT_OPEN);
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum JsonScan {
    Complete(usize),
    Incomplete,
    Literal,
}

/// Advance across one JSON string/object/array value in `text[start..limit]`
/// (`parser/chat_parsing/content_parsers.py:_json_advance`).
fn advance_json_value(text: &str, start: usize, limit: usize) -> JsonScan {
    let bytes = &text.as_bytes()[..limit];
    let mut i = start;
    while i < limit && matches!(bytes[i], b' ' | b'\t' | b'\n' | b'\r') {
        i += 1;
    }
    if i >= limit {
        return JsonScan::Incomplete;
    }
    if !matches!(bytes[i], b'"' | b'[' | b'{') {
        return JsonScan::Literal;
    }
    let mut depth = 0usize;
    let mut in_string = false;
    let mut escape = false;
    while i < limit {
        let b = bytes[i];
        if in_string {
            if escape {
                escape = false;
            } else if b == b'\\' {
                escape = true;
            } else if b == b'"' {
                in_string = false;
                if depth == 0 {
                    return JsonScan::Complete(i + 1);
                }
            }
        } else {
            match b {
                b'"' => in_string = true,
                b'{' | b'[' => depth += 1,
                b'}' | b']' => {
                    depth = depth.saturating_sub(1);
                    if depth == 0 {
                        return JsonScan::Complete(i + 1);
                    }
                }
                _ => {}
            }
        }
        i += 1;
    }
    JsonScan::Incomplete
}

fn find_xml_tag_end(body: &str, search_from: usize, limit: usize) -> Option<usize> {
    let slice = &body[search_from..limit];
    let close_match = slice.find(PARAM_CLOSE).map(|r| search_from + r);
    let follow_match = slice.find(PARAM_FOLLOW).map(|r| search_from + r);
    match (close_match, follow_match) {
        (Some(c), Some(f)) if f < c => Some(f + 1),
        (Some(c), _) => Some(c + PARAM_CLOSE.len()),
        (None, Some(f)) => Some(f + 1),
        (None, None) => None,
    }
}

/// Whether `end` in `body` falls inside a parameter header or JSON-typed value
/// (`parser/chat_parsing/response_parser.py:ResponseParser._inside_content`).
fn closer_inside_xml_content(body: &str, end: usize, json_keys: Option<&HashSet<String>>) -> bool {
    let mut pos = 0;
    while pos < end {
        let Some(rel) = body[pos..end].find(PARAM_OPEN_PREFIX) else {
            return false;
        };
        let open_pos = pos + rel;
        let key_start = open_pos + PARAM_OPEN_PREFIX.len();
        let Some(key_rel) = body[key_start..end].find('"') else {
            return true;
        };
        let key_end = key_start + key_rel;
        if key_end == key_start {
            pos = open_pos + 1;
            continue;
        }
        let after_quote = &body[key_end..end];
        if !after_quote.starts_with(PARAM_OPEN_SUFFIX) {
            if PARAM_OPEN_SUFFIX.starts_with(after_quote) {
                return true;
            }
            pos = open_pos + 1;
            continue;
        }
        let key = &body[key_start..key_end];
        let val_start = key_end + PARAM_OPEN_SUFFIX.len();
        let is_json = json_keys.is_some_and(|keys| keys.contains(key));
        let search_from = if is_json {
            match advance_json_value(body, val_start, end) {
                JsonScan::Incomplete => return true,
                JsonScan::Complete(json_end) => json_end,
                JsonScan::Literal => val_start,
            }
        } else {
            val_start
        };
        let Some(tag_end) = find_xml_tag_end(body, search_from, end) else {
            return false;
        };
        pos = tag_end;
    }
    false
}

/// Find the earliest Beam tool closer in `body`, skipping closers inside parameter
/// names or JSON-typed parameter values when `constrained`
/// (`parser/chat_parsing/response_parser.py:ResponseParser._inside_content`).
pub(crate) fn find_beam_tool_closer(
    body: &str,
    constrained: bool,
    json_keys: Option<&HashSet<String>>,
) -> Option<(usize, usize)> {
    if !constrained {
        return find_earliest_literal(body, TOOL_CLOSES);
    }
    let mut offset = 0;
    while let Some((rel, len)) = find_earliest_literal(&body[offset..], TOOL_CLOSES) {
        let pos = offset + rel;
        if !closer_inside_xml_content(body, pos, json_keys) {
            return Some((pos, len));
        }
        offset = pos + body[pos..].chars().next().map_or(1, char::len_utf8);
    }
    None
}

/// Non-string JSON-typed parameter keys per tool when held by Beam's structural tag
/// (`parser/chat_parsing/response_parser.py:ResponseParser._json_keys`,
/// `parser/response_template.py:_typed_tool`).
pub(crate) fn beam_json_param_keys(tools: &[Value]) -> HashMap<String, HashSet<String>> {
    let mut out = HashMap::new();
    for tool in tools {
        let func = tool.get("function").unwrap_or(tool);
        let Some(name) = func.get("name").and_then(Value::as_str) else {
            continue;
        };
        let Some(params) = func.get("parameters").filter(|v| v.is_object()) else {
            continue;
        };
        let strict = func.get("strict").and_then(Value::as_bool).unwrap_or(false);
        let held = strict || matches!(strict_xml_arguments(params, false), Ok(Some(_)));
        if !held {
            continue;
        }
        let Some(props) = params.get("properties").and_then(Value::as_object) else {
            continue;
        };
        let mut keys = HashSet::new();
        for (key, prop_schema) in props {
            let resolved = resolve_property_schema(prop_schema, params);
            let types = schema_types(&resolved);
            if !types.is_empty() && !types.iter().any(|t| t == "string") {
                keys.insert(key.clone());
            }
        }
        if !keys.is_empty() {
            out.insert(name.to_owned(), keys);
        }
    }
    out
}

/// Extract `<rfl:parameter name="key">\nvalue\n(?:</rfl:parameter>|(?=<rfl:parameter name="))`
/// pairs without regex lookahead (`parser/chat_parsing/content_parsers.py:_xml_inline`).
pub(crate) fn parse_xml_parameters(body: &str) -> Vec<(String, String)> {
    parse_xml_parameters_with_json_keys(body, None)
}

/// Extract XML parameter pairs, advancing across balanced JSON values for `json_keys`
/// (`parser/chat_parsing/content_parsers.py:_xml_tags`, `_json_tag`).
pub(crate) fn parse_xml_parameters_with_json_keys(
    body: &str,
    json_keys: Option<&HashSet<String>>,
) -> Vec<(String, String)> {
    let mut pairs = Vec::new();
    let mut pos = 0;
    while let Some(rel) = body[pos..].find(PARAM_OPEN_PREFIX) {
        let open_pos = pos + rel;
        let key_start = open_pos + PARAM_OPEN_PREFIX.len();
        let Some(key_rel) = body[key_start..].find('"') else {
            break;
        };
        let key_end = key_start + key_rel;
        if key_end == key_start || !body[key_end..].starts_with(PARAM_OPEN_SUFFIX) {
            pos = open_pos + 1;
            continue;
        }
        let key = &body[key_start..key_end];
        let val_start = key_end + PARAM_OPEN_SUFFIX.len();
        let search_from = if json_keys.is_some_and(|keys| keys.contains(key)) {
            match advance_json_value(body, val_start, body.len()) {
                JsonScan::Complete(json_end) => json_end,
                JsonScan::Incomplete | JsonScan::Literal => val_start,
            }
        } else {
            val_start
        };
        let close_match = body[search_from..]
            .find(PARAM_CLOSE)
            .map(|r| search_from + r);
        let follow_match = body[search_from..]
            .find(PARAM_FOLLOW)
            .map(|r| search_from + r);
        let (val_end, next_pos) = match (close_match, follow_match) {
            (Some(c), Some(f)) if f < c => (f, f + 1),
            (Some(c), _) => (c, c + PARAM_CLOSE.len()),
            (None, Some(f)) => (f, f + 1),
            (None, None) => {
                pos = open_pos + 1;
                continue;
            }
        };
        pairs.push((key.to_owned(), body[val_start..val_end].to_owned()));
        pos = next_pos;
    }
    pairs
}

/// Resolve a local JSON pointer (`#/...`) against `root`
/// (`function_call/kimik3_structural_tag.py:_resolve_local_ref`).
fn resolve_local_ref<'a>(pointer: &str, root: &'a Value) -> Option<&'a Value> {
    let path = pointer.strip_prefix("#/")?;
    let mut cur = root;
    for part in path.split('/') {
        let key = part.replace("~1", "/").replace("~0", "~");
        cur = cur.get(&key)?;
    }
    Some(cur)
}

fn json_value_type(value: &Value) -> &'static str {
    match value {
        Value::Null => "null",
        Value::Bool(_) => "boolean",
        Value::Number(n) if n.is_i64() || n.is_u64() => "integer",
        Value::Number(_) => "number",
        Value::String(_) => "string",
        Value::Array(_) => "array",
        Value::Object(_) => "object",
    }
}

fn infer_schema_types(schema: &Map<String, Value>) -> Vec<&'static str> {
    if let Some(c) = schema.get("const") {
        return vec![json_value_type(c)];
    }
    if let Some(Value::Array(items)) = schema.get("enum")
        && !items.is_empty()
    {
        let mut out = Vec::new();
        for item in items {
            let t = json_value_type(item);
            if !out.contains(&t) {
                out.push(t);
            }
        }
        return out;
    }
    let mut out = Vec::new();
    for key in [
        "properties",
        "required",
        "additionalProperties",
        "patternProperties",
    ] {
        if schema.contains_key(key) {
            out.push("object");
            break;
        }
    }
    for key in ["items", "prefixItems", "contains"] {
        if schema.contains_key(key) {
            out.push("array");
            break;
        }
    }
    for key in ["pattern", "format", "minLength", "maxLength"] {
        if schema.contains_key(key) {
            out.push("string");
            break;
        }
    }
    for key in [
        "minimum",
        "maximum",
        "exclusiveMinimum",
        "exclusiveMaximum",
        "multipleOf",
    ] {
        if schema.contains_key(key) {
            out.push("number");
            break;
        }
    }
    if out.len() < ALL_JSON_TYPES {
        out
    } else {
        Vec::new()
    }
}

/// Resolve `$ref`, single-entry `allOf`, `anyOf`/`oneOf`, and `nullable` on a property
/// schema (`function_call/response_template_structural_tag.py:typed_parameters`).
pub(crate) fn resolve_property_schema(schema: &Value, root: &Value) -> Value {
    let mut seen = HashSet::new();
    resolve_schema_rec(schema, root, &mut seen, 0)
}

fn resolve_schema_rec(
    schema: &Value,
    root: &Value,
    seen: &mut HashSet<String>,
    depth: usize,
) -> Value {
    let Value::Object(map) = schema else {
        return schema.clone();
    };
    if depth >= MAX_SCHEMA_DEPTH {
        return schema.clone();
    }
    let has_ref = map.contains_key("$ref");
    let has_all_of = map.contains_key("allOf");
    if has_ref ^ has_all_of {
        let rest_allowed = map.keys().all(|k| {
            k == "$ref" || k == "allOf" || k == "nullable" || ANNOTATION_KEYS.contains(&k.as_str())
        });
        if rest_allowed {
            let target = if let Some(Value::String(r)) = map.get("$ref") {
                if seen.insert(r.clone()) {
                    resolve_local_ref(r, root).cloned()
                } else {
                    None
                }
            } else if let Some(Value::Array(branches)) = map.get("allOf")
                && branches.len() == 1
            {
                Some(branches[0].clone())
            } else {
                None
            };
            if let Some(Value::Object(mut merged)) = target {
                for (k, v) in map {
                    if k != "$ref" && k != "allOf" {
                        merged.insert(k.clone(), v.clone());
                    }
                }
                return resolve_schema_rec(&Value::Object(merged), root, seen, depth + 1);
            }
        }
    }
    let mut out = map.clone();
    for kw in ["anyOf", "oneOf"] {
        if let Some(Value::Array(items)) = map.get(kw) {
            let resolved: Vec<Value> = items
                .iter()
                .map(|item| resolve_schema_rec(item, root, seen, depth + 1))
                .collect();
            out.insert(kw.to_owned(), Value::Array(resolved));
        }
    }
    if !out.contains_key("type") && !out.contains_key("anyOf") && !out.contains_key("oneOf") {
        let inferred = infer_schema_types(&out);
        if inferred.len() == 1 {
            out.insert("type".to_owned(), Value::String(inferred[0].to_owned()));
        } else if !inferred.is_empty() {
            out.insert(
                "type".to_owned(),
                Value::Array(
                    inferred
                        .into_iter()
                        .map(|t| Value::String(t.to_owned()))
                        .collect(),
                ),
            );
        }
    }
    Value::Object(out)
}

/// Extract declared JSON schema types in order (`parser/chat_parsing/response_parser.py:_schema_types`).
pub(crate) fn schema_types(schema: &Value) -> Vec<String> {
    let Value::Object(map) = schema else {
        return Vec::new();
    };
    let mut types = Vec::new();
    match map.get("type") {
        Some(Value::String(s)) => types.push(s.clone()),
        Some(Value::Array(arr)) => {
            for item in arr {
                if let Some(s) = item.as_str() {
                    types.push(s.to_owned());
                }
            }
        }
        _ => {}
    }
    for kw in ["anyOf", "oneOf"] {
        if let Some(Value::Array(branches)) = map.get(kw) {
            for branch in branches {
                types.extend(schema_types(branch));
            }
        }
    }
    if map.get("nullable") == Some(&Value::Bool(true)) && !types.iter().any(|t| t == "null") {
        types.push("null".to_owned());
    }
    types
}

fn parse_python_int(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    let (neg, digits) = if let Some(rest) = trimmed.strip_prefix('-') {
        (true, rest)
    } else if let Some(rest) = trimmed.strip_prefix('+') {
        (false, rest)
    } else {
        (false, trimmed)
    };
    if digits.is_empty() || !digits.bytes().all(|b| b.is_ascii_digit()) {
        return None;
    }
    let stripped = digits.trim_start_matches('0');
    if stripped.is_empty() {
        return Some("0".to_owned());
    }
    if neg {
        Some(format!("-{stripped}"))
    } else {
        Some(stripped.to_owned())
    }
}

fn json_matches_type(decoded: &Value, type_name: &str) -> bool {
    match decoded {
        Value::Bool(_) => type_name == "boolean",
        Value::Number(n) if n.is_i64() || n.is_u64() => {
            type_name == "integer" || type_name == "number"
        }
        Value::Number(_) => type_name == "number",
        Value::Null => type_name == "null",
        Value::Object(_) => type_name == "object",
        Value::Array(_) => type_name == "array",
        Value::String(_) => type_name == "string",
    }
}

/// Coerce a raw XML parameter string against `types` and return its Python-formatted JSON
/// encoding (`parser/chat_parsing/response_parser.py:_coerce`).
pub(crate) fn coerce_xml_value(raw: &str, types: &[String]) -> String {
    let mut active: Vec<&str> = types.iter().map(String::as_str).collect();
    if active.contains(&"string") && active.iter().any(|&t| t != "string") {
        if raw != raw.trim() {
            return python_json(&Value::String(raw.to_owned()), false);
        }
        let Ok(decoded) = serde_json::from_str::<Value>(raw) else {
            return python_json(&Value::String(raw.to_owned()), false);
        };
        active.retain(|&t| json_matches_type(&decoded, t));
    }
    for type_name in active {
        match type_name {
            "integer" => {
                if let Some(int_str) = parse_python_int(raw) {
                    return int_str;
                }
                if let Ok(num) = raw.trim().parse::<f64>()
                    && num.is_finite()
                    && num.fract() == 0.0
                {
                    if num == 0.0 {
                        return "0".to_owned();
                    }
                    return format!("{num:.0}");
                }
            }
            "number" => {
                if let Some(int_str) = parse_python_int(raw) {
                    return int_str;
                }
                if let Ok(num) = raw.trim().parse::<f64>()
                    && num.is_finite()
                {
                    if num.fract() == 0.0 && !raw.contains('.') {
                        if num == 0.0 {
                            return "0".to_owned();
                        }
                        return format!("{num:.0}");
                    }
                    return python_float(num);
                }
            }
            "boolean" => match raw.trim().to_ascii_lowercase().as_str() {
                "true" | "1" => return "true".to_owned(),
                "false" | "0" => return "false".to_owned(),
                _ => {}
            },
            "null" => match raw.trim() {
                "null" | "None" => return "null".to_owned(),
                _ => {}
            },
            "object" => {
                if raw
                    .trim_start_matches([' ', '\t', '\n', '\r'])
                    .starts_with('{')
                    && let Some(dumped) = python_json_reencode(raw)
                {
                    return dumped;
                }
            }
            "array" => {
                if raw
                    .trim_start_matches([' ', '\t', '\n', '\r'])
                    .starts_with('[')
                    && let Some(dumped) = python_json_reencode(raw)
                {
                    return dumped;
                }
            }
            _ => {}
        }
    }
    python_json(&Value::String(raw.to_owned()), false)
}

fn st_const(value: &str) -> Value {
    json!({"type": "const_string", "value": value})
}

fn st_one_of(mut elements: Vec<Value>) -> Value {
    if elements.len() == 1 {
        elements.pop().expect("single element")
    } else {
        json!({"type": "or", "elements": elements})
    }
}

fn st_const_strings(values: &[&str]) -> Value {
    st_one_of(values.iter().map(|v| st_const(v)).collect())
}

fn st_sequence(elements: Vec<Value>) -> Value {
    json!({"type": "sequence", "elements": elements})
}

fn st_optional(content: Value) -> Value {
    json!({"type": "optional", "content": content})
}

fn st_tag(begin: String, content: Value, ends: Vec<String>) -> Value {
    json!({"type": "tag", "begin": begin, "content": content, "end": ends})
}

fn beam_param_excludes() -> Vec<String> {
    vec![
        TOOL_CLOSES[0].to_owned(),
        TOOL_CLOSES[1].to_owned(),
        PARAM_FOLLOW.to_owned(),
        PARAM_CLOSE.to_owned(),
    ]
}

fn st_any_text(excludes: Vec<String>, xgrammar_dump: bool) -> Value {
    if xgrammar_dump {
        json!({
            "type": "any_text",
            "excludes": excludes,
            "max_tokens": Value::Null,
            "max_chars": Value::Null,
        })
    } else if excludes.is_empty() {
        json!({"type": "any_text"})
    } else {
        json!({"type": "any_text", "excludes": excludes})
    }
}

fn st_json_schema(schema: Value, xgrammar_dump: bool) -> Value {
    if xgrammar_dump {
        json!({
            "type": "json_schema",
            "json_schema": schema,
            "style": "json",
            "any_order": false,
            "max_whitespace_cnt": Value::Null,
        })
    } else {
        json!({"type": "json_schema", "json_schema": schema})
    }
}

fn beam_any_text(xgrammar_dump: bool) -> Value {
    st_any_text(beam_param_excludes(), xgrammar_dump)
}

fn beam_param_ends(last: bool) -> Vec<String> {
    if last {
        vec![PARAM_CLOSE.to_owned()]
    } else {
        vec![
            format!("{PARAM_CLOSE}{PARAM_OPEN_PREFIX}"),
            format!("{PARAM_CLOSE}\n{PARAM_OPEN_PREFIX}"),
            PARAM_FOLLOW.to_owned(),
        ]
    }
}

fn beam_wrap_arguments(body: Value, optional: bool) -> Value {
    let wrapped = st_sequence(vec![
        json!({"type": "regex", "pattern": "\\n?"}),
        st_const(PARAM_OPEN_PREFIX),
        body,
    ]);
    if optional {
        st_optional(wrapped)
    } else {
        wrapped
    }
}

/// Unconstrained `xml-inline` parameter list (`_XmlFraming.any_parameters`).
fn beam_any_parameters(xgrammar_dump: bool) -> Value {
    let param = |last: bool| {
        st_tag(
            String::new(),
            st_sequence(vec![
                json!({"type": "regex", "pattern": "[^\"]+"}),
                st_const(PARAM_OPEN_SUFFIX),
                beam_any_text(xgrammar_dump),
            ]),
            beam_param_ends(last),
        )
    };
    let more = json!({"type": "star", "content": param(false)});
    beam_wrap_arguments(st_sequence(vec![more, param(true)]), true)
}

fn string_choices(schema: &Value) -> Option<Vec<String>> {
    let Value::Object(map) = schema else {
        return None;
    };
    if let Some(c) = map.get("const") {
        return c.as_str().map(|s| vec![s.to_owned()]);
    }
    let Value::Array(items) = map.get("enum")? else {
        return None;
    };
    if items.is_empty() {
        return None;
    }
    items
        .iter()
        .map(|item| item.as_str().map(str::to_owned))
        .collect()
}

fn valid_xml_param_key(key: &str) -> bool {
    if key.is_empty() || key.contains('"') {
        return false;
    }
    let sample = format!("{PARAM_OPEN_PREFIX}{key}{PARAM_OPEN_SUFFIX}0{PARAM_CLOSE}");
    if TOOL_CLOSES.iter().any(|closer| sample.contains(closer)) {
        return false;
    }
    let parsed = parse_xml_parameters(&sample);
    parsed.len() == 1 && parsed[0].0 == key
}

fn strict_param_value(schema: &Value, root: &Value, xgrammar_dump: bool) -> Option<Value> {
    if schema == &Value::Bool(false) {
        return None;
    }
    let resolved = resolve_property_schema(schema, root);
    let types = schema_types(&resolved);
    if !types.is_empty() && !types.iter().any(|t| t == "string") {
        let Value::Object(mut obj) = resolved else {
            return None;
        };
        let mut json_schema = if obj.get("nullable") == Some(&Value::Bool(true)) {
            let mut wrap = Map::new();
            wrap.insert(
                "anyOf".to_owned(),
                Value::Array(vec![Value::Object(obj), json!({"type": "null"})]),
            );
            wrap
        } else {
            std::mem::take(&mut obj)
        };
        if let Value::Object(root_map) = root {
            for def_key in ["$defs", "definitions"] {
                if let Some(defs) = root_map.get(def_key) {
                    json_schema
                        .entry(def_key.to_owned())
                        .or_insert_with(|| defs.clone());
                }
            }
        }
        return Some(st_json_schema(Value::Object(json_schema), xgrammar_dump));
    }
    if resolved == Value::Bool(true) {
        return Some(beam_any_text(xgrammar_dump));
    }
    let Value::Object(map) = &resolved else {
        return None;
    };
    if map
        .keys()
        .any(|k| !ANNOTATION_KEYS.contains(&k.as_str()) && !TEXT_ALLOWED_KEYS.contains(&k.as_str()))
    {
        return None;
    }
    if map.contains_key("enum") || map.contains_key("const") {
        let choices = string_choices(&resolved)?;
        if map.contains_key("anyOf")
            || map.contains_key("oneOf")
            || types.iter().any(|t| t != "string")
        {
            return None;
        }
        let safe = choices.iter().all(|choice| {
            let sample = format!("{PARAM_OPEN_PREFIX}k{PARAM_OPEN_SUFFIX}{choice}{PARAM_CLOSE}");
            !TOOL_CLOSES.iter().any(|c| sample.contains(c))
                && parse_xml_parameters(&sample) == vec![("k".to_owned(), choice.clone())]
        });
        if !safe {
            return None;
        }
        return Some(st_one_of(choices.iter().map(|c| st_const(c)).collect()));
    }
    let any_text = beam_any_text(xgrammar_dump);
    for kw in ["anyOf", "oneOf"] {
        if let Some(Value::Array(branches)) = map.get(kw) {
            for branch in branches {
                if strict_param_value(branch, root, xgrammar_dump) != Some(any_text.clone()) {
                    return None;
                }
            }
        }
    }
    Some(any_text)
}

/// Strict `xml-inline` arguments in declared and alphabetical order
/// (`function_call/response_template_structural_tag.py:_strict_xml_arguments`).
fn strict_xml_arguments(parameters: &Value, xgrammar_dump: bool) -> Result<Option<Value>, String> {
    let Value::Object(map) = parameters else {
        return Ok(None);
    };
    if map
        .keys()
        .any(|k| !ANNOTATION_KEYS.contains(&k.as_str()) && !OBJECT_KEYS.contains(&k.as_str()))
    {
        return Ok(None);
    }
    let Some(props_val) = map.get("properties") else {
        return Ok(match map.get("additionalProperties") {
            Some(Value::Bool(false)) => Some(st_const("")),
            None | Some(Value::Bool(true)) => Some(beam_any_parameters(xgrammar_dump)),
            Some(Value::Object(m)) if m.is_empty() => Some(beam_any_parameters(xgrammar_dump)),
            _ => None,
        });
    };
    let Value::Object(properties) = props_val else {
        return Ok(None);
    };
    if matches!(map.get("additionalProperties"), Some(v) if v != &Value::Bool(false)) {
        return Ok(None);
    }
    let required: Vec<String> = match map.get("required") {
        None | Some(Value::Null) => Vec::new(),
        Some(Value::Array(items)) => {
            let mut req = Vec::with_capacity(items.len());
            for item in items {
                let Some(name) = item.as_str() else {
                    return Ok(None);
                };
                req.push(name.to_owned());
            }
            req
        }
        _ => return Ok(None),
    };
    let mut keys: Vec<String> = properties.keys().cloned().collect();
    for req in &required {
        if !properties.contains_key(req) {
            keys.push(req.clone());
        }
    }
    if keys.is_empty() {
        return Ok(Some(st_const("")));
    }
    let mut more_tags: Vec<(String, Value)> = Vec::with_capacity(keys.len());
    let mut final_tags: Vec<(String, Value)> = Vec::with_capacity(keys.len());
    for key in &keys {
        if !valid_xml_param_key(key) {
            return Err(format!(
                "parameter name {key:?} cannot be encoded in tool calls"
            ));
        }
        let val_format = match properties.get(key) {
            Some(prop_schema) => match strict_param_value(prop_schema, parameters, xgrammar_dump) {
                Some(fmt) => fmt,
                None => return Ok(None),
            },
            None => beam_any_text(xgrammar_dump),
        };
        let begin = format!("{key}{PARAM_OPEN_SUFFIX}");
        more_tags.push((
            key.clone(),
            st_tag(begin.clone(), val_format.clone(), beam_param_ends(false)),
        ));
        final_tags.push((
            key.clone(),
            st_tag(begin, val_format, beam_param_ends(true)),
        ));
    }
    let req_set: HashSet<&str> = required.iter().map(String::as_str).collect();
    let ordered = |order: &[String]| -> Value {
        let before: Vec<Value> = order
            .iter()
            .map(|k| {
                let tag = more_tags
                    .iter()
                    .find(|(name, _)| name == k)
                    .expect("key present")
                    .1
                    .clone();
                if req_set.contains(k.as_str()) {
                    tag
                } else {
                    st_optional(tag)
                }
            })
            .collect();
        let finals: Vec<Value> = order
            .iter()
            .map(|k| {
                final_tags
                    .iter()
                    .find(|(name, _)| name == k)
                    .expect("key present")
                    .1
                    .clone()
            })
            .collect();
        fn build_last(before: &[Value], finals: &[Value], start: usize, stop: usize) -> Value {
            if stop - start == 1 {
                return finals[start].clone();
            }
            let mid = (start + stop) / 2;
            let mut right = before[start..mid].to_vec();
            right.push(build_last(before, finals, mid, stop));
            st_one_of(vec![
                build_last(before, finals, start, mid),
                st_sequence(right),
            ])
        }
        let first = order
            .iter()
            .enumerate()
            .filter(|(_, k)| req_set.contains(k.as_str()))
            .map(|(i, _)| i)
            .max()
            .unwrap_or(0);
        let mut elems = before[..first].to_vec();
        elems.push(build_last(&before, &finals, first, order.len()));
        st_sequence(elems)
    };
    let mut sorted_keys = keys.clone();
    sorted_keys.sort();
    let mut orders = vec![ordered(&keys)];
    if sorted_keys != keys {
        orders.push(ordered(&sorted_keys));
    }
    Ok(Some(beam_wrap_arguments(
        st_one_of(orders),
        required.is_empty(),
    )))
}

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

/// Beam's message-start thinking tag (`_thinking_format` in
/// `function_call/response_template_structural_tag.py` with `nonempty=True`).
fn beam_thinking_tag(xgrammar_dump: bool) -> Value {
    st_tag(
        THINK_OPEN.to_owned(),
        st_sequence(vec![
            json!({"type": "regex", "pattern": "[^<]"}),
            st_any_text(Vec::new(), xgrammar_dump),
        ]),
        THINK_CLOSES.iter().map(|s| (*s).to_owned()).collect(),
    )
}

fn beam_answer_text(xgrammar_dump: bool) -> Vec<Value> {
    vec![
        st_any_text(
            CONTENT_CLOSES.iter().map(|s| (*s).to_owned()).collect(),
            xgrammar_dump,
        ),
        st_optional(st_const_strings(CONTENT_CLOSES)),
    ]
}

fn beam_reply_format(xgrammar_dump: bool) -> Value {
    let mut elems = vec![st_const(CONTENT_OPEN)];
    elems.extend(beam_answer_text(xgrammar_dump));
    st_sequence(elems)
}

fn beam_tool_calls_elements(
    tools: &[(&str, Option<&Value>, bool)],
    parallel_tool_calls: bool,
    xgrammar_dump: bool,
) -> Result<Vec<Value>, ProcessorError> {
    let default_params = json!({"type": "object", "properties": {}});
    let mut call_formats = Vec::with_capacity(tools.len());
    for &(name, parameters, strict) in tools {
        if name.is_empty() || name.chars().any(|c| c.is_whitespace() || c == '<') {
            return Err(ProcessorError::InvalidRequest(format!(
                "tool name {name:?} cannot be encoded in tool calls"
            )));
        }
        let params = parameters.unwrap_or(&default_params);
        // `BeamDetector.strict_arguments = True`: hold arguments to schema where possible.
        let args = match strict_xml_arguments(params, xgrammar_dump) {
            Ok(Some(fmt)) => fmt,
            Ok(None) => beam_any_parameters(xgrammar_dump),
            Err(msg) if strict => return Err(ProcessorError::InvalidRequest(msg)),
            Err(_) => beam_any_parameters(xgrammar_dump),
        };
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
    Ok(elements)
}

/// Build Beam's xgrammar structural tag for `required` or named `tool_choice`
/// (`function_call/beam_detector.py:BeamDetector.get_structural_tag`,
/// `function_call/response_template_structural_tag.py:tool_call_structural_tag`).
#[cfg(feature = "parser")]
pub(crate) fn tool_choice_structural_tag(
    tools: &[(&str, Option<&Value>, bool)],
    parallel_tool_calls: bool,
) -> Result<String, ProcessorError> {
    beam_tool_choice_structural_tag(tools, parallel_tool_calls, false)
}

/// Build Beam's xgrammar structural tag for `required` or named `tool_choice`,
/// prepending the message-start thinking tag when `include_thinking` is true
/// (`entrypoints/openai/serving_chat.py:_message_start_tool_call_constraint`).
pub fn beam_tool_choice_structural_tag(
    tools: &[(&str, Option<&Value>, bool)],
    parallel_tool_calls: bool,
    include_thinking: bool,
) -> Result<String, ProcessorError> {
    let mut elements = beam_tool_calls_elements(tools, parallel_tool_calls, true)?;
    if include_thinking {
        elements.insert(0, beam_thinking_tag(true));
    }
    let tag = json!({
        "type": "structural_tag",
        "format": st_sequence(elements),
    });
    Ok(python_json(&tag, true))
}

/// Build Beam's xgrammar per-turn structural tag for `auto` or `none`
/// (`function_call/beam_detector.py:BeamDetector.constrains_every_turn`).
pub fn beam_turn_structural_tag(
    tools: &[(&str, Option<&Value>, bool)],
    parallel_tool_calls: bool,
    include_thinking: bool,
) -> Result<String, ProcessorError> {
    let reply = beam_reply_format(true);
    let mut elements = if tools.is_empty() {
        vec![reply]
    } else {
        let calls = st_sequence(beam_tool_calls_elements(tools, parallel_tool_calls, true)?);
        vec![st_one_of(vec![calls, reply])]
    };
    if include_thinking {
        elements.insert(0, beam_thinking_tag(true));
    }
    let tag = json!({
        "type": "structural_tag",
        "format": st_sequence(elements),
    });
    Ok(python_json(&tag, true))
}

/// Build Beam's structural tag for the rest of a continued final-channel answer
/// (`parser/beam.py:BeamReasoningDetector.answer_rest_structural_tag`).
pub fn beam_answer_rest_structural_tag() -> String {
    let tag = json!({
        "type": "structural_tag",
        "format": st_sequence(beam_answer_text(false)),
    });
    python_json(&tag, true)
}

/// Build Beam's structural tag for `response_format` JSON schema, prepending
/// the message-start thinking tag when `include_thinking` is true
/// (`parser/beam.py:BeamReasoningDetector.json_answer_structural_tag`).
pub fn beam_json_answer_structural_tag(
    schema_json: &str,
    tools: &[(&str, Option<&Value>, bool)],
    parallel_tool_calls: bool,
    include_thinking: bool,
) -> Result<String, ProcessorError> {
    let schema: Value = serde_json::from_str(schema_json)
        .map_err(|error| ProcessorError::InvalidRequest(format!("invalid json_schema: {error}")))?;
    let reply = st_sequence(vec![st_const(CONTENT_OPEN), st_json_schema(schema, false)]);
    let mut elements = if tools.is_empty() {
        vec![reply]
    } else {
        let calls = st_sequence(beam_tool_calls_elements(tools, parallel_tool_calls, false)?);
        vec![st_one_of(vec![calls, reply])]
    };
    if include_thinking {
        elements.insert(0, beam_thinking_tag(false));
    }
    let tag = json!({
        "type": "structural_tag",
        "format": st_sequence(elements),
    });
    Ok(python_json(&tag, true))
}
