//! Beam-1.0 Harmony/XML channel format and XML parameter coercion
//! (`parser/beam.py`, `parser/response_template.py`, `function_call/beam_detector.py`).

use std::collections::HashSet;

use serde_json::{Map, Value};

use crate::py::{python_float, python_json, python_json_reencode};

pub(crate) const START_ANCHOR: &str = "<|start|>assistant";

#[cfg(feature = "tokenizer")]
const BEAM_TOOL_CLOSE_TOKEN: &str = "<|call|>";
pub(crate) const THINK_OPEN: &str = "<|channel|>analysis<|message|>";
pub(crate) const THINK_CLOSES: &[&str] = &["<|end|><|start|>assistant"];
#[cfg(feature = "openai")]
pub(crate) const THINK_END: &str = "<|end|><|start|>assistant";
pub(crate) const CONTENT_OPEN: &str = "<|channel|>final<|message|>";
pub(crate) const CONTENT_CLOSES: &[&str] = &["<|return|>", "<|end|>", "<|call|>"];
pub(crate) const TOOL_CLOSES: &[&str] = &["<|end|><|start|>assistant", "<|call|>"];

/// Apply parser-specific continuation opener for `continue_final_message`
/// (`entrypoints/openai/serving_chat.py:_append_assistant_prefix_to_prompt_ids`).
pub fn apply_continuation_opener(
    reasoning_parser: Option<&str>,
    prompt: &str,
    continuation: &mut String,
) {
    if reasoning_parser == Some("beam") {
        prepend_beam_continuation_opener(prompt, continuation);
    }
}

/// Stop token IDs that the detokenizer must preserve in decoded text for the
/// configured tool-call parser (e.g. Beam's `<|call|>` closing delimiter).
#[cfg(all(feature = "tokenizer", any(feature = "parser", feature = "openai")))]
pub fn preserved_stop_token_ids(
    tool_call_parser: Option<&str>,
    tokenizer: Option<&dyn crate::TextTokenizer>,
) -> Vec<i64> {
    if tool_call_parser == Some("beam")
        && let Some(tokenizer) = tokenizer
        && let Ok(ids) = tokenizer.encode(BEAM_TOOL_CLOSE_TOKEN, false)
        && ids.len() == 1
    {
        vec![i64::from(ids[0])]
    } else {
        Vec::new()
    }
}

const TOOL_OPEN_PREFIX: &str = " to=";
const TOOL_OPEN_SUFFIX: &str = "<|channel|>analysis <|constrain|>xml<|message|>";
const PARAM_OPEN_PREFIX: &str = "<rfl:parameter name=\"";
const PARAM_OPEN_SUFFIX: &str = "\">\n";
const PARAM_CLOSE: &str = "\n</rfl:parameter>";
const PARAM_FOLLOW: &str = "\n<rfl:parameter name=\"";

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
const JSON_TYPE_ORDER: &[&str] = &[
    "object", "array", "string", "number", "integer", "boolean", "null",
];
const MAX_SCHEMA_DEPTH: usize = 32;
const MAX_INT_STR_DIGITS: usize = 4300;

fn match_tool_opener_at(text: &str, pos: usize) -> Option<(&str, usize)> {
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

pub(crate) fn parse_xml_parameters(body: &str) -> Vec<(String, String)> {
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
        let Some((val_end, next_pos)) = find_param_value_end(body, val_start) else {
            pos = open_pos + 1;
            continue;
        };
        pairs.push((key.to_owned(), body[val_start..val_end].to_owned()));
        pos = next_pos;
    }
    pairs
}

fn find_param_value_end(body: &str, search_from: usize) -> Option<(usize, usize)> {
    let close_match = body[search_from..]
        .find(PARAM_CLOSE)
        .map(|r| search_from + r);
    let follow_match = body[search_from..]
        .find(PARAM_FOLLOW)
        .map(|r| search_from + r);
    match (close_match, follow_match) {
        (Some(c), Some(f)) if f < c => Some((f, f + 1)),
        (Some(c), _) => Some((c, c + PARAM_CLOSE.len())),
        (None, Some(f)) => Some((f, f + 1)),
        (None, None) => None,
    }
}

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

fn order_json_types(set: &HashSet<&'static str>) -> Vec<&'static str> {
    JSON_TYPE_ORDER
        .iter()
        .copied()
        .filter(|t| set.contains(t))
        .collect()
}

fn infer_explicit_type(type_val: &Value) -> Option<Vec<&'static str>> {
    match type_val {
        Value::String(s) => Some(
            JSON_TYPE_ORDER
                .iter()
                .find(|&&t| t == s.as_str())
                .map_or_else(|| JSON_TYPE_ORDER.to_vec(), |&known| vec![known]),
        ),
        Value::Array(arr) => {
            let wanted: HashSet<&str> = arr.iter().filter_map(Value::as_str).collect();
            Some(
                JSON_TYPE_ORDER
                    .iter()
                    .copied()
                    .filter(|t| wanted.contains(t))
                    .collect(),
            )
        }
        _ => None,
    }
}

fn infer_union_types(
    options: &[Value],
    root: &Value,
    seen: &mut HashSet<String>,
    depth: usize,
) -> Vec<&'static str> {
    let mut union = HashSet::new();
    for option in options {
        if option.is_object() || option.is_boolean() {
            union.extend(infer_schema_types_rec(option, root, seen, depth + 1));
        }
    }
    order_json_types(&union)
}

fn infer_all_of_types(
    options: &[Value],
    root: &Value,
    seen: &mut HashSet<String>,
    depth: usize,
) -> Option<Vec<&'static str>> {
    let mut constrained: Vec<HashSet<&'static str>> = Vec::new();
    for option in options {
        if option.is_object() || option.is_boolean() {
            let set: HashSet<&'static str> = infer_schema_types_rec(option, root, seen, depth + 1)
                .into_iter()
                .collect();
            if set.len() < JSON_TYPE_ORDER.len() {
                constrained.push(set);
            }
        }
    }
    let (first, rest) = constrained.split_first()?;
    let mut result = first.clone();
    if result.contains("number") {
        result.insert("integer");
    }
    for types in rest {
        let mut widened = types.clone();
        if widened.contains("number") {
            widened.insert("integer");
        }
        result.retain(|t| widened.contains(t));
    }
    if result.contains("number") && result.contains("integer") {
        result.remove("integer");
    }
    Some(order_json_types(&result))
}

fn infer_keyword_type(map: &Map<String, Value>) -> Option<&'static str> {
    const KEYWORD_GROUPS: &[(&[&str], &str)] = &[
        (
            &[
                "properties",
                "required",
                "additionalProperties",
                "patternProperties",
                "minProperties",
                "maxProperties",
            ],
            "object",
        ),
        (
            &[
                "items",
                "prefixItems",
                "contains",
                "minItems",
                "maxItems",
                "uniqueItems",
            ],
            "array",
        ),
        (&["pattern", "format", "minLength", "maxLength"], "string"),
        (
            &[
                "minimum",
                "maximum",
                "exclusiveMinimum",
                "exclusiveMaximum",
                "multipleOf",
            ],
            "number",
        ),
    ];
    for &(keys, ty) in KEYWORD_GROUPS {
        if keys.iter().any(|key| map.contains_key(*key)) {
            return Some(ty);
        }
    }
    None
}

fn infer_ref_types(
    r: &str,
    root: &Value,
    seen: &mut HashSet<String>,
    depth: usize,
) -> Vec<&'static str> {
    if !seen.insert(r.to_owned()) {
        return JSON_TYPE_ORDER.to_vec();
    }
    let result = match resolve_local_ref(r, root) {
        Some(target) => infer_schema_types_rec(target, root, seen, depth + 1),
        None => JSON_TYPE_ORDER.to_vec(),
    };
    seen.remove(r);
    result
}

fn infer_schema_types_rec(
    schema: &Value,
    root: &Value,
    seen: &mut HashSet<String>,
    depth: usize,
) -> Vec<&'static str> {
    if depth >= MAX_SCHEMA_DEPTH || schema == &Value::Bool(true) {
        return JSON_TYPE_ORDER.to_vec();
    }
    if schema == &Value::Bool(false) {
        return Vec::new();
    }
    let Value::Object(map) = schema else {
        return JSON_TYPE_ORDER.to_vec();
    };
    if let Some(Value::String(r)) = map.get("$ref") {
        return infer_ref_types(r, root, seen, depth);
    }
    if let Some(types) = map.get("type").and_then(infer_explicit_type) {
        return types;
    }
    for kw in ["anyOf", "oneOf"] {
        if let Some(Value::Array(options)) = map.get(kw) {
            return infer_union_types(options, root, seen, depth);
        }
    }
    if let Some(Value::Array(options)) = map.get("allOf")
        && let Some(types) = infer_all_of_types(options, root, seen, depth)
    {
        return types;
    }
    if let Some(c) = map.get("const") {
        return vec![json_value_type(c)];
    }
    if let Some(Value::Array(items)) = map.get("enum") {
        let set: HashSet<&'static str> = items.iter().map(json_value_type).collect();
        return order_json_types(&set);
    }
    match infer_keyword_type(map) {
        Some(ty) => vec![ty],
        None => JSON_TYPE_ORDER.to_vec(),
    }
}

pub(crate) fn resolve_property_schema(schema: &Value, root: &Value) -> Value {
    let mut seen = HashSet::new();
    resolve_schema_rec(schema, root, &mut seen, 0).unwrap_or_else(|| schema.clone())
}

fn merge_schema_wrapper(target: &Map<String, Value>, outer: &Map<String, Value>) -> Value {
    let mut merged = target.clone();
    for (k, v) in outer {
        if k != "$ref" && k != "allOf" {
            merged.insert(k.clone(), v.clone());
        }
    }
    Value::Object(merged)
}

fn resolve_wrapper_schema(
    schema: &Value,
    map: &Map<String, Value>,
    root: &Value,
    seen: &mut HashSet<String>,
    depth: usize,
) -> Option<Option<Value>> {
    if !(map.contains_key("$ref") ^ map.contains_key("allOf")) {
        return None;
    }
    let rest_allowed = map.keys().all(|k| {
        k == "$ref" || k == "allOf" || k == "nullable" || ANNOTATION_KEYS.contains(&k.as_str())
    });
    if !rest_allowed {
        return None;
    }
    if let Some(Value::String(r)) = map.get("$ref") {
        if !seen.insert(r.clone()) {
            return Some(None);
        }
        let resolved = match resolve_local_ref(r, root) {
            Some(Value::Object(target)) => {
                let merged = merge_schema_wrapper(target, map);
                resolve_schema_rec(&merged, root, seen, depth + 1)
            }
            _ => Some(schema.clone()),
        };
        seen.remove(r);
        return Some(resolved);
    }
    if let Some(Value::Array(branches)) = map.get("allOf")
        && branches.len() == 1
        && let Value::Object(target) = &branches[0]
    {
        let merged = merge_schema_wrapper(target, map);
        return Some(resolve_schema_rec(&merged, root, seen, depth + 1));
    }
    None
}

fn attach_inferred_type(
    out: &mut Map<String, Value>,
    root: &Value,
    seen: &mut HashSet<String>,
    depth: usize,
) {
    if out.contains_key("type") || out.contains_key("anyOf") || out.contains_key("oneOf") {
        return;
    }
    let out_val = Value::Object(out.clone());
    let inferred = infer_schema_types_rec(&out_val, root, seen, depth);
    if inferred.len() >= JSON_TYPE_ORDER.len() || inferred.is_empty() {
        return;
    }
    let value = if inferred.len() == 1 {
        Value::String(inferred[0].to_owned())
    } else {
        Value::Array(
            inferred
                .into_iter()
                .map(|t| Value::String(t.to_owned()))
                .collect(),
        )
    };
    out.insert("type".to_owned(), value);
}

fn resolve_schema_rec(
    schema: &Value,
    root: &Value,
    seen: &mut HashSet<String>,
    depth: usize,
) -> Option<Value> {
    if depth >= MAX_SCHEMA_DEPTH {
        return None;
    }
    let Value::Object(map) = schema else {
        return Some(schema.clone());
    };
    if let Some(resolved) = resolve_wrapper_schema(schema, map, root, seen, depth) {
        return resolved;
    }
    let mut out = map.clone();
    for kw in ["anyOf", "oneOf"] {
        if let Some(Value::Array(items)) = map.get(kw) {
            let mut resolved = Vec::with_capacity(items.len());
            for item in items {
                resolved.push(resolve_schema_rec(item, root, seen, depth + 1)?);
            }
            out.insert(kw.to_owned(), Value::Array(resolved));
        }
    }
    attach_inferred_type(&mut out, root, seen, depth);
    Some(Value::Object(out))
}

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

fn parse_int_str(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    let (neg, body) = match trimmed.strip_prefix('-') {
        Some(rest) => (true, rest),
        None => (false, trimmed.strip_prefix('+').unwrap_or(trimmed)),
    };
    if body.is_empty()
        || body.len() > MAX_INT_STR_DIGITS
        || !body.bytes().all(|b| b.is_ascii_digit())
    {
        return None;
    }
    let stripped = body.trim_start_matches('0');
    if stripped.is_empty() {
        Some("0".to_owned())
    } else if neg {
        Some(format!("-{stripped}"))
    } else {
        Some(stripped.to_owned())
    }
}

fn is_strict_json_int(raw: &str) -> bool {
    let digits = raw.strip_prefix('-').unwrap_or(raw);
    !digits.is_empty()
        && digits.len() <= MAX_INT_STR_DIGITS
        && digits.bytes().all(|b| b.is_ascii_digit())
        && (digits.len() == 1 || !digits.starts_with('0'))
}

fn raw_json_matches_type(raw: &str, type_name: &str) -> bool {
    if is_strict_json_int(raw) {
        return type_name == "integer" || type_name == "number";
    }
    let Ok(decoded) = serde_json::from_str::<Value>(raw) else {
        return false;
    };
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

fn raw_is_valid_json(raw: &str) -> bool {
    is_strict_json_int(raw) || serde_json::from_str::<Value>(raw).is_ok()
}

fn coerce_number(raw: &str, integer_only: bool) -> Option<String> {
    if let Some(int_str) = parse_int_str(raw) {
        return Some(int_str);
    }
    let num = raw.trim().parse::<f64>().ok()?;
    if !num.is_finite() {
        return None;
    }
    if integer_only {
        if num.fract() != 0.0 {
            return None;
        }
        return Some(if num == 0.0 {
            "0".to_owned()
        } else {
            format!("{num:.0}")
        });
    }
    if num.fract() == 0.0 && !raw.contains('.') {
        return Some(if num == 0.0 {
            "0".to_owned()
        } else {
            format!("{num:.0}")
        });
    }
    Some(python_float(num))
}

fn coerce_json_container(raw: &str, prefix: char) -> Option<String> {
    raw.trim_start_matches([' ', '\t', '\n', '\r'])
        .starts_with(prefix)
        .then(|| python_json_reencode(raw))
        .flatten()
}

fn coerce_single_type(raw: &str, type_name: &str) -> Option<String> {
    match type_name {
        "integer" => coerce_number(raw, true),
        "number" => coerce_number(raw, false),
        "boolean" => match raw.trim().to_ascii_lowercase().as_str() {
            "true" | "1" => Some("true".to_owned()),
            "false" | "0" => Some("false".to_owned()),
            _ => None,
        },
        "null" => match raw.trim() {
            "null" | "None" => Some("null".to_owned()),
            _ => None,
        },
        "object" => coerce_json_container(raw, '{'),
        "array" => coerce_json_container(raw, '['),
        _ => None,
    }
}

pub(crate) fn coerce_xml_value(raw: &str, types: &[String]) -> String {
    let mut active: Vec<&str> = types.iter().map(String::as_str).collect();
    if active.contains(&"string") && active.iter().any(|&t| t != "string") {
        if raw != raw.trim() || !raw_is_valid_json(raw) {
            return python_json(&Value::String(raw.to_owned()), false);
        }
        active.retain(|&t| raw_json_matches_type(raw, t));
    }
    for type_name in active {
        if let Some(coerced) = coerce_single_type(raw, type_name) {
            return coerced;
        }
    }
    python_json(&Value::String(raw.to_owned()), false)
}

fn prepend_beam_continuation_opener(prompt: &str, continuation: &mut String) {
    if !continuation.is_empty() && prompt.ends_with(START_ANCHOR) {
        continuation.insert_str(0, CONTENT_OPEN);
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum RawRegionState {
    Outside,
    InThinking,
    InContent,
    InToolCall { tool_name: String },
}

struct RawRegionScan {
    state: RawRegionState,
    tail: String,
}

fn advance_outside(slice: &str) -> Option<(usize, RawRegionState)> {
    let tool_match = find_tool_opener(slice);
    let earliest = [
        slice.find(THINK_OPEN).map(|p| (p, 0u8)),
        slice.find(CONTENT_OPEN).map(|p| (p, 1u8)),
        tool_match.map(|(p, _, _)| (p, 2u8)),
    ]
    .into_iter()
    .flatten()
    .min_by_key(|&(p, k)| (p, k));
    match earliest {
        Some((p, 0)) => Some((p + THINK_OPEN.len(), RawRegionState::InThinking)),
        Some((p, 1)) => Some((p + CONTENT_OPEN.len(), RawRegionState::InContent)),
        Some((_, 2)) => {
            let (_, name, end) = tool_match.expect("matched tool opener");
            Some((
                end,
                RawRegionState::InToolCall {
                    tool_name: name.to_owned(),
                },
            ))
        }
        _ => None,
    }
}

fn scan_beam_regions(prefix: &str, output: &str) -> RawRegionScan {
    let tail = beam_assistant_tail(prefix);
    let mut text = String::with_capacity(tail.len() + output.len());
    text.push_str(tail);
    text.push_str(output);
    let mut pos = 0usize;
    let mut state = RawRegionState::Outside;
    while pos < text.len() {
        let slice = &text[pos..];
        let step = match &state {
            RawRegionState::Outside => advance_outside(slice),
            RawRegionState::InThinking => find_earliest_literal(slice, THINK_CLOSES)
                .map(|(p, len)| (p + len, RawRegionState::Outside)),
            RawRegionState::InContent => find_earliest_literal(slice, CONTENT_CLOSES)
                .map(|(p, len)| (p + len, RawRegionState::Outside)),
            RawRegionState::InToolCall { .. } => find_earliest_literal(slice, TOOL_CLOSES)
                .map(|(p, len)| (p + len, RawRegionState::Outside)),
        };
        let Some((advance, next_state)) = step else {
            break;
        };
        pos += advance;
        state = next_state;
    }
    RawRegionScan {
        state,
        tail: text[pos..].to_owned(),
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum BeamPrefixState {
    Outside,
    InThinking,
    InContent,
    InToolCall { tool_name: String, body: String },
}

pub(crate) fn beam_assistant_tail(prefix: &str) -> &str {
    match prefix.rfind(START_ANCHOR) {
        Some(idx) => &prefix[idx + START_ANCHOR.len()..],
        None => prefix,
    }
}

pub(crate) fn beam_prefix_region_state(prefix: &str) -> BeamPrefixState {
    let scan = scan_beam_regions(prefix, "");
    match scan.state {
        RawRegionState::InContent => BeamPrefixState::InContent,
        RawRegionState::InThinking => BeamPrefixState::InThinking,
        RawRegionState::InToolCall { tool_name } => BeamPrefixState::InToolCall {
            tool_name,
            body: scan.tail,
        },
        RawRegionState::Outside => BeamPrefixState::Outside,
    }
}
