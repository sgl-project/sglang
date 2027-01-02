//! Beam-1.0 Harmony/XML channel format and XML parameter coercion
//! (`parser/beam.py`, `parser/response_template.py`, `function_call/beam_detector.py`,
//! `function_call/response_template_structural_tag.py`, `chat_parsing/response_parser.py`).

use std::collections::{HashMap, HashSet};

use serde_json::{Map, Value, json};

use crate::py::{MAX_INT_DIGITS, py_strip, python_float, python_json, python_json_reencode};

pub(crate) const START_ANCHOR: &str = "<|start|>assistant";

pub const BEAM_TOOL_CLOSE_TOKEN: &str = "<|call|>";
pub const BEAM_JSON_ARRAY_PARSER: &str = "__beam_json_array";
pub(crate) const THINK_OPEN: &str = "<|channel|>analysis<|message|>";
pub(crate) const THINK_CLOSES: &[&str] = &["<|end|><|start|>assistant"];
pub(crate) const BEAM_EXTENDED_THINK_CLOSES: &[&str] = &[
    "<|end|><|start|>assistant",
    "<|constrain|><|start|>assistant",
    "<|start|>assistant",
];
pub(crate) const THINK_END: &str = "<|end|><|start|>assistant";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BeamThinkingClosers {
    #[default]
    Default,
    Extended,
}

impl BeamThinkingClosers {
    pub(crate) const fn literals(self) -> &'static [&'static str] {
        match self {
            Self::Default => THINK_CLOSES,
            Self::Extended => BEAM_EXTENDED_THINK_CLOSES,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BeamTemplateInfo {
    pub thinking_closers: BeamThinkingClosers,
    pub has_tool_calls: bool,
}

impl Default for BeamTemplateInfo {
    fn default() -> Self {
        Self {
            thinking_closers: BeamThinkingClosers::Default,
            has_tool_calls: true,
        }
    }
}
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
    if reasoning_parser.is_some_and(|name| name.eq_ignore_ascii_case("beam")) {
        prepend_beam_continuation_opener(prompt, continuation);
    }
}

/// Stop token IDs the detokenizer must keep in decoded text for `tool_call_parser`.
#[cfg(all(feature = "tokenizer", any(feature = "parser", feature = "openai")))]
pub fn preserved_stop_token_ids(
    tool_call_parser: Option<&str>,
    tokenizer: Option<&dyn crate::TextTokenizer>,
) -> Vec<i64> {
    if tool_call_parser != Some("beam") {
        return Vec::new();
    }
    let Some(tokenizer) = tokenizer else {
        return Vec::new();
    };
    let mut preserved = Vec::new();
    for &literal in TOOL_CLOSES {
        if let Ok(ids) = tokenizer.encode(literal, false)
            && ids.len() == 1
        {
            let id = i64::from(ids[0]);
            if !preserved.contains(&id) {
                preserved.push(id);
            }
        }
    }
    preserved
}

pub(crate) const TOOL_OPEN_PREFIX: &str = " to=";
pub(crate) const TOOL_OPEN_SUFFIX: &str = "<|channel|>analysis <|constrain|>xml<|message|>";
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
const OBJECT_KEYS: &[&str] = &[
    "type",
    "properties",
    "required",
    "additionalProperties",
    "$defs",
    "definitions",
];
const TEXT_ALLOWED_KEYS: &[&str] = &["type", "nullable", "enum", "const", "anyOf", "oneOf"];
const STRING_REGEX_KEYS: &[&str] = &["type", "format", "pattern", "minLength", "maxLength"];
const JSON_TYPE_ORDER: &[&str] = &[
    "string", "number", "integer", "boolean", "array", "object", "null",
];
const STRING_BIT: u8 = 1 << 0;
const NUMBER_BIT: u8 = 1 << 1;
const INTEGER_BIT: u8 = 1 << 2;
const BOOLEAN_BIT: u8 = 1 << 3;
const ARRAY_BIT: u8 = 1 << 4;
const OBJECT_BIT: u8 = 1 << 5;
const NULL_BIT: u8 = 1 << 6;
const ALL_JSON_TYPES: u8 = (1 << JSON_TYPE_ORDER.len()) - 1;
const MAX_SCHEMA_DEPTH: usize = 32;
const MAX_SCHEMA_STEPS: usize = 10_000;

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

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum JsonScan {
    Complete(usize),
    Incomplete,
    Literal,
}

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
    scan_json_balanced(bytes, i)
}

fn scan_json_balanced(bytes: &[u8], mut i: usize) -> JsonScan {
    let mut depth = 0usize;
    let mut in_string = false;
    let mut escape = false;
    while i < bytes.len() {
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

fn closer_inside_xml_content(body: &str, end: usize, json_keys: Option<&HashSet<String>>) -> bool {
    let mut pos = 0;
    while pos < end {
        let Some(rel) = body[pos..end].find(PARAM_OPEN_PREFIX) else {
            return longest_literal_prefix_hold(&body[pos..end], &[PARAM_OPEN_PREFIX]) > 0;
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
        let search_from = if json_keys.is_some_and(|keys| keys.contains(key)) {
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

pub fn beam_json_param_keys(tools: &[Value]) -> HashMap<String, HashSet<String>> {
    let mut out = HashMap::new();
    for tool in tools {
        let func = tool.get("function").unwrap_or(tool);
        let Some(name) = func.get("name").and_then(Value::as_str) else {
            continue;
        };
        let Some(params) = func.get("parameters").filter(|v| v.is_object()) else {
            continue;
        };
        let strict = func
            .get("strict")
            .and_then(|v| crate::py::pydantic_bool(v).ok())
            .unwrap_or(false);
        let held = strict || matches!(strict_xml_arguments(params), Ok(Some(_)));
        if !held {
            continue;
        }
        let Some(props) = params.get("properties").and_then(Value::as_object) else {
            continue;
        };
        let keys: HashSet<String> = props
            .iter()
            .filter_map(|(key, prop_schema)| {
                let types = property_schema_types(prop_schema, params)?;
                (!types.is_empty() && !types.contains(&"string")).then(|| key.clone())
            })
            .collect();
        if !keys.is_empty() {
            out.insert(name.to_owned(), keys);
        }
    }
    out
}

pub(crate) fn parse_xml_parameters_with_json_keys<'a>(
    body: &'a str,
    json_keys: Option<&HashSet<String>>,
) -> Vec<(&'a str, &'a str)> {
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
        let Some((val_end, next_pos)) = find_param_value_end(body, search_from) else {
            pos = open_pos + 1;
            continue;
        };
        pairs.push((key, &body[val_start..val_end]));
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
    (cur.is_object() || cur.is_boolean()).then_some(cur)
}

fn type_bit(name: &str) -> Option<u8> {
    JSON_TYPE_ORDER
        .iter()
        .position(|&t| t == name)
        .map(|i| 1u8 << i)
}

fn known_json_type(name: &str) -> Option<&'static str> {
    JSON_TYPE_ORDER.iter().copied().find(|&t| t == name)
}

fn json_value_type_bit(value: &Value) -> u8 {
    match value {
        Value::Null => NULL_BIT,
        Value::Bool(_) => BOOLEAN_BIT,
        Value::Number(n) if n.is_i64() || n.is_u64() => INTEGER_BIT,
        Value::Number(_) => NUMBER_BIT,
        Value::String(_) => STRING_BIT,
        Value::Array(_) => ARRAY_BIT,
        Value::Object(_) => OBJECT_BIT,
    }
}

fn infer_explicit_type_mask(type_val: &Value) -> Option<u8> {
    match type_val {
        Value::String(s) => Some(type_bit(s).unwrap_or(ALL_JSON_TYPES)),
        Value::Array(arr) => Some(
            arr.iter()
                .filter_map(Value::as_str)
                .filter_map(type_bit)
                .fold(0u8, |acc, bit| acc | bit),
        ),
        _ => None,
    }
}

fn infer_keyword_type_bit(map: &Map<String, Value>) -> Option<u8> {
    const KEYWORD_GROUPS: &[(&[&str], u8)] = &[
        (
            &[
                "properties",
                "required",
                "additionalProperties",
                "patternProperties",
                "minProperties",
                "maxProperties",
                "dependentRequired",
                "dependentSchemas",
                "propertyNames",
            ],
            OBJECT_BIT,
        ),
        (
            &[
                "items",
                "prefixItems",
                "contains",
                "minItems",
                "maxItems",
                "uniqueItems",
                "minContains",
                "maxContains",
            ],
            ARRAY_BIT,
        ),
        (&["pattern", "format", "minLength", "maxLength"], STRING_BIT),
        (
            &[
                "minimum",
                "maximum",
                "exclusiveMinimum",
                "exclusiveMaximum",
                "multipleOf",
            ],
            NUMBER_BIT,
        ),
    ];
    for &(keys, bit) in KEYWORD_GROUPS {
        if keys.iter().any(|key| map.contains_key(*key)) {
            return Some(bit);
        }
    }
    None
}

fn infer_fallback_mask(map: &Map<String, Value>) -> u8 {
    if let Some(c) = map.get("const") {
        return json_value_type_bit(c);
    }
    if let Some(Value::Array(items)) = map.get("enum") {
        return items
            .iter()
            .fold(0u8, |acc, item| acc | json_value_type_bit(item));
    }
    infer_keyword_type_bit(map).unwrap_or(ALL_JSON_TYPES)
}

fn intersect_all_of_masks(masks: impl Iterator<Item = u8>) -> Option<u8> {
    let widen = |m: u8| {
        if m & NUMBER_BIT != 0 {
            m | INTEGER_BIT
        } else {
            m
        }
    };
    let mut result: Option<u8> = None;
    for mask in masks {
        if mask == ALL_JSON_TYPES {
            continue;
        }
        let widened = widen(mask);
        result = Some(match result {
            None => widened,
            Some(prev) => prev & widened,
        });
    }
    result.map(|m| {
        if m & NUMBER_BIT != 0 && m & INTEGER_BIT != 0 {
            m & !INTEGER_BIT
        } else {
            m
        }
    })
}

enum InferStep<'a> {
    Eval(&'a Value),
    ReleaseRef(&'a str),
    FinishUnion {
        count: usize,
    },
    FinishAllOf {
        map: &'a Map<String, Value>,
        count: usize,
    },
}

enum InferTarget<'a> {
    Map(&'a Map<String, Value>),
    Mask(u8),
    BudgetExceeded,
}

fn resolve_infer_target<'a>(
    mut cur: &'a Value,
    root: &'a Value,
    seen: &mut HashSet<&'a str>,
    work: &mut Vec<InferStep<'a>>,
    steps: &mut usize,
) -> InferTarget<'a> {
    loop {
        *steps += 1;
        if *steps > MAX_SCHEMA_STEPS {
            return InferTarget::BudgetExceeded;
        }
        if cur == &Value::Bool(true) {
            return InferTarget::Mask(ALL_JSON_TYPES);
        }
        if cur == &Value::Bool(false) {
            return InferTarget::Mask(0);
        }
        let Value::Object(map) = cur else {
            return InferTarget::Mask(ALL_JSON_TYPES);
        };
        if let Some(Value::String(r)) = map.get("$ref")
            && !seen.contains(r.as_str())
            && let Some(target) = resolve_local_ref(r, root)
        {
            seen.insert(r.as_str());
            work.push(InferStep::ReleaseRef(r.as_str()));
            cur = target;
            continue;
        }
        return InferTarget::Map(map);
    }
}

fn push_infer_node<'a>(
    cur: &'a Value,
    root: &'a Value,
    seen: &mut HashSet<&'a str>,
    work: &mut Vec<InferStep<'a>>,
    values: &mut Vec<u8>,
    steps: &mut usize,
) -> bool {
    let map = match resolve_infer_target(cur, root, seen, work, steps) {
        InferTarget::BudgetExceeded => return false,
        InferTarget::Map(map) => map,
        InferTarget::Mask(mask) => {
            values.push(mask);
            return true;
        }
    };
    if let Some(mask) = map.get("type").and_then(infer_explicit_type_mask) {
        values.push(mask);
        return true;
    }
    for kw in ["anyOf", "oneOf"] {
        if let Some(Value::Array(options)) = map.get(kw) {
            let count = options
                .iter()
                .filter(|o| o.is_object() || o.is_boolean())
                .count();
            work.push(InferStep::FinishUnion { count });
            for opt in options.iter().filter(|o| o.is_object() || o.is_boolean()) {
                work.push(InferStep::Eval(opt));
            }
            return true;
        }
    }
    if let Some(Value::Array(options)) = map.get("allOf") {
        let count = options
            .iter()
            .filter(|o| o.is_object() || o.is_boolean())
            .count();
        work.push(InferStep::FinishAllOf { map, count });
        for opt in options.iter().filter(|o| o.is_object() || o.is_boolean()) {
            work.push(InferStep::Eval(opt));
        }
        return true;
    }
    values.push(infer_fallback_mask(map));
    true
}

fn infer_schema_type_mask<'a>(schema: &'a Value, root: &'a Value, steps: &mut usize) -> Option<u8> {
    let mut seen: HashSet<&'a str> = HashSet::new();
    let mut work = vec![InferStep::Eval(schema)];
    let mut values: Vec<u8> = Vec::new();
    while let Some(step) = work.pop() {
        *steps += 1;
        if *steps > MAX_SCHEMA_STEPS {
            return None;
        }
        match step {
            InferStep::Eval(node) => {
                if !push_infer_node(node, root, &mut seen, &mut work, &mut values, steps) {
                    return None;
                }
            }
            InferStep::ReleaseRef(r) => {
                seen.remove(r);
            }
            InferStep::FinishUnion { count } => {
                let start = values.len() - count;
                let mask = values.drain(start..).fold(0u8, |acc, m| acc | m);
                values.push(mask);
            }
            InferStep::FinishAllOf { map, count } => {
                let start = values.len() - count;
                let mask = intersect_all_of_masks(values.drain(start..))
                    .unwrap_or_else(|| infer_fallback_mask(map));
                values.push(mask);
            }
        }
    }
    Some(values.pop().unwrap_or(ALL_JSON_TYPES))
}

fn is_wrapper_schema(map: &Map<String, Value>) -> bool {
    (map.contains_key("$ref") ^ map.contains_key("allOf"))
        && map.keys().all(|k| {
            k == "$ref" || k == "allOf" || k == "nullable" || ANNOTATION_KEYS.contains(&k.as_str())
        })
}

fn push_declared_types(type_val: Option<&Value>, out: &mut Vec<&'static str>) {
    match type_val {
        Some(Value::String(s)) => {
            if let Some(known) = known_json_type(s) {
                out.push(known);
            }
        }
        Some(Value::Array(arr)) => {
            for item in arr {
                if let Some(known) = item.as_str().and_then(known_json_type) {
                    out.push(known);
                }
            }
        }
        _ => {}
    }
}

fn push_mask_types(mask: u8, out: &mut Vec<&'static str>) {
    for (i, &ty) in JSON_TYPE_ORDER.iter().enumerate() {
        if mask & (1u8 << i) != 0 {
            out.push(ty);
        }
    }
}

enum PropStep<'a> {
    Eval(&'a Value),
    ReleaseRef(&'a str),
    FinishNullable { start_len: usize },
}

enum PropertyAlias<'a> {
    Resolved(&'a Value, &'a Map<String, Value>, bool),
    NonObject,
    BudgetExceeded,
}

fn unwrap_property_alias<'a>(
    mut cur: &'a Value,
    root: &'a Value,
    seen: &mut HashSet<&'a str>,
    work: &mut Vec<PropStep<'a>>,
    steps: &mut usize,
) -> PropertyAlias<'a> {
    let mut nullable_override: Option<bool> = None;
    let map = loop {
        *steps += 1;
        if *steps > MAX_SCHEMA_STEPS {
            return PropertyAlias::BudgetExceeded;
        }
        let Value::Object(map) = cur else {
            return PropertyAlias::NonObject;
        };
        if !is_wrapper_schema(map) {
            break map;
        }
        if nullable_override.is_none()
            && let Some(v) = map.get("nullable")
        {
            nullable_override = Some(v == &Value::Bool(true));
        }
        if let Some(Value::String(r)) = map.get("$ref") {
            if !seen.contains(r.as_str())
                && let Some(target @ Value::Object(_)) = resolve_local_ref(r, root)
            {
                seen.insert(r.as_str());
                work.push(PropStep::ReleaseRef(r.as_str()));
                cur = target;
                continue;
            }
            break map;
        }
        if let Some(Value::Array(branches)) = map.get("allOf")
            && branches.len() == 1
            && branches[0].is_object()
        {
            cur = &branches[0];
            continue;
        }
        break map;
    };
    let effective_nullable =
        nullable_override.unwrap_or_else(|| map.get("nullable") == Some(&Value::Bool(true)));
    PropertyAlias::Resolved(cur, map, effective_nullable)
}

pub(crate) fn property_schema_types<'a>(
    schema: &'a Value,
    root: &'a Value,
) -> Option<Vec<&'static str>> {
    let mut seen: HashSet<&'a str> = HashSet::new();
    let mut work = vec![PropStep::Eval(schema)];
    let mut out = Vec::new();
    let mut steps = 0usize;
    while let Some(step) = work.pop() {
        steps += 1;
        if steps > MAX_SCHEMA_STEPS {
            return None;
        }
        match step {
            PropStep::ReleaseRef(r) => {
                seen.remove(r);
            }
            PropStep::FinishNullable { start_len } => {
                if !out[start_len..].contains(&"null") {
                    out.push("null");
                }
            }
            PropStep::Eval(node) => {
                let (cur, map, effective_nullable) =
                    match unwrap_property_alias(node, root, &mut seen, &mut work, &mut steps) {
                        PropertyAlias::Resolved(cur, map, nullable) => (cur, map, nullable),
                        PropertyAlias::NonObject => continue,
                        PropertyAlias::BudgetExceeded => return None,
                    };
                if effective_nullable {
                    work.push(PropStep::FinishNullable {
                        start_len: out.len(),
                    });
                }
                if map.contains_key("type")
                    || map.contains_key("anyOf")
                    || map.contains_key("oneOf")
                {
                    push_declared_types(map.get("type"), &mut out);
                    for kw in ["oneOf", "anyOf"] {
                        if let Some(Value::Array(items)) = map.get(kw) {
                            for item in items.iter().rev() {
                                work.push(PropStep::Eval(item));
                            }
                        }
                    }
                } else {
                    let mask = infer_schema_type_mask(cur, root, &mut steps)?;
                    if mask != 0 && mask != ALL_JSON_TYPES {
                        push_mask_types(mask, &mut out);
                    }
                }
            }
        }
    }
    Some(out)
}

/// First code point of each run of ten Unicode decimal digits (Python 3.12 / Unicode 15.0).
const DECIMAL_ZEROS: [u32; 68] = [
    0x30, 0x660, 0x6F0, 0x7C0, 0x966, 0x9E6, 0xA66, 0xAE6, 0xB66, 0xBE6, 0xC66, 0xCE6, 0xD66,
    0xDE6, 0xE50, 0xED0, 0xF20, 0x1040, 0x1090, 0x17E0, 0x1810, 0x1946, 0x19D0, 0x1A80, 0x1A90,
    0x1B50, 0x1BB0, 0x1C40, 0x1C50, 0xA620, 0xA8D0, 0xA900, 0xA9D0, 0xA9F0, 0xAA50, 0xABF0, 0xFF10,
    0x104A0, 0x10D30, 0x11066, 0x110F0, 0x11136, 0x111D0, 0x112F0, 0x11450, 0x114D0, 0x11650,
    0x116C0, 0x11730, 0x118E0, 0x11950, 0x11C50, 0x11D50, 0x11DA0, 0x11F50, 0x16A60, 0x16AC0,
    0x16B50, 0x1D7CE, 0x1D7D8, 0x1D7E2, 0x1D7EC, 0x1D7F6, 0x1E140, 0x1E2F0, 0x1E4F0, 0x1E950,
    0x1FBF0,
];

fn ascii_decimals(text: &str) -> Option<String> {
    text.chars()
        .map(|c| match c {
            c if c.is_ascii() => Some(c),
            c => DECIMAL_ZEROS
                .iter()
                .find(|&&zero| (zero..zero + 10).contains(&(c as u32)))
                .map(|&zero| char::from(b'0' + (c as u32 - zero) as u8)),
        })
        .collect()
}

fn digit_part(text: &str) -> bool {
    !text.is_empty()
        && !text.starts_with('_')
        && !text.ends_with('_')
        && !text.contains("__")
        && text.bytes().all(|b| b.is_ascii_digit() || b == b'_')
}

fn py_int(text: &str) -> Option<String> {
    let text = ascii_decimals(py_strip(text))?;
    let text = text.as_str();
    let (negative, digits) = match text.as_bytes().first()? {
        b'-' => (true, &text[1..]),
        b'+' => (false, &text[1..]),
        _ => (false, text),
    };
    if !digit_part(digits) {
        return None;
    }
    let digits = digits.replace('_', "");
    if digits.len() > MAX_INT_DIGITS {
        return None;
    }
    let digits = digits.trim_start_matches('0');
    Some(match (digits.is_empty(), negative) {
        (true, _) => "0".into(),
        (false, true) => format!("-{digits}"),
        (false, false) => digits.into(),
    })
}

fn py_float(text: &str) -> Option<f64> {
    let text = ascii_decimals(py_strip(text))?;
    let text = text.as_str();
    let unsigned = text.strip_prefix(['+', '-']).unwrap_or(text);
    let special = ["inf", "infinity", "nan"].contains(&unsigned.to_lowercase().as_str());
    if !special {
        let (mantissa, exponent) = match unsigned.find(['e', 'E']) {
            Some(i) => (&unsigned[..i], Some(&unsigned[i + 1..])),
            None => (unsigned, None),
        };
        let (int, frac) = mantissa.split_once('.').unwrap_or((mantissa, ""));
        let valid = match (int.is_empty(), frac.is_empty()) {
            (true, true) => false,
            (true, false) => digit_part(frac),
            (false, true) => digit_part(int),
            (false, false) => digit_part(int) && digit_part(frac),
        } && exponent
            .is_none_or(|e| digit_part(e.strip_prefix(['+', '-']).unwrap_or(e)));
        if !valid {
            return None;
        }
    }
    text.replace('_', "").parse().ok()
}

fn float_int(f: f64) -> String {
    if f.abs() < 9.0e15 {
        return format!("{}", f as i64);
    }
    // |f| >= 9e15 > 2^52 implies biased exponent >= 1075 (exponent >= 0).
    let bits = f.to_bits();
    let exponent = ((bits >> 52) & 0x7ff) as usize - 1075;
    let mantissa = (bits & ((1 << 52) - 1)) | (1 << 52);
    let binary = format!("{mantissa:b}{}", "0".repeat(exponent));
    let sign = if f < 0.0 { "-" } else { "" };
    format!("{sign}{}", to_decimal(&binary, 2).expect("binary digits"))
}

fn to_decimal(digits: &str, radix: u32) -> Option<String> {
    const BASE: u64 = 1_000_000_000;
    let digits = digits.trim_start_matches('0');
    if digits.len().saturating_sub(1) as f64 * f64::from(radix).log2() > 14_300.0 {
        return None;
    }
    let mut limbs = vec![0u64];
    for c in digits.chars() {
        let mut carry = u64::from(c.to_digit(radix)?);
        for limb in &mut limbs {
            let value = *limb * u64::from(radix) + carry;
            *limb = value % BASE;
            carry = value / BASE;
        }
        if carry > 0 {
            limbs.push(carry);
        }
    }
    let mut out = limbs.last().expect("a limb").to_string();
    for limb in limbs.iter().rev().skip(1) {
        out.push_str(&format!("{limb:09}"));
    }
    (out.len() <= MAX_INT_DIGITS).then_some(out)
}

/// True if `python_json_reencode` output contains an unquoted `NaN` or `Infinity`
/// token, which is invalid RFC 8259 JSON for downstream `serde_json` consumers.
fn has_non_finite_json_token(reencoded: &str) -> bool {
    let bytes = reencoded.as_bytes();
    let mut i = 0;
    let mut in_string = false;
    while i < bytes.len() {
        let b = bytes[i];
        if in_string {
            if b == b'\\' {
                i += 2;
                continue;
            }
            if b == b'"' {
                in_string = false;
            }
        } else {
            match b {
                b'"' => in_string = true,
                b'N' | b'I' => return true,
                _ => {}
            }
        }
        i += 1;
    }
    false
}

fn json_root_type(raw: &str) -> Option<&'static str> {
    let reencoded = python_json_reencode(raw)?;
    if has_non_finite_json_token(&reencoded) {
        return None;
    }
    Some(match reencoded.as_bytes().first()? {
        b'{' => "object",
        b'[' => "array",
        b'"' => "string",
        b'n' => "null",
        b't' | b'f' => "boolean",
        _ => {
            let digits = reencoded.strip_prefix('-').unwrap_or(&reencoded);
            if !digits.is_empty() && digits.bytes().all(|b| b.is_ascii_digit()) {
                "integer"
            } else {
                "number"
            }
        }
    })
}

fn coerce_number(raw: &str, integer_only: bool) -> Option<String> {
    if let Some(int_str) = py_int(raw) {
        return Some(int_str);
    }
    let num = py_float(raw)?;
    if !num.is_finite() {
        return None;
    }
    if integer_only {
        return (num.fract() == 0.0).then(|| float_int(num));
    }
    if num.fract() == 0.0 && !raw.contains('.') {
        return Some(float_int(num));
    }
    Some(python_float(num))
}

fn coerce_json_container(raw: &str, prefix: char) -> Option<String> {
    if !raw
        .trim_start_matches([' ', '\t', '\n', '\r'])
        .starts_with(prefix)
    {
        return None;
    }
    let reencoded = python_json_reencode(raw)?;
    (!has_non_finite_json_token(&reencoded)).then_some(reencoded)
}

fn coerce_single_type(raw: &str, type_name: &str) -> Option<String> {
    match type_name {
        "integer" => coerce_number(raw, true),
        "number" => coerce_number(raw, false),
        "boolean" => match py_strip(raw).to_ascii_lowercase().as_str() {
            "true" | "1" => Some("true".to_owned()),
            "false" | "0" => Some("false".to_owned()),
            _ => None,
        },
        "null" => match py_strip(raw) {
            "null" | "None" => Some("null".to_owned()),
            _ => None,
        },
        "object" => coerce_json_container(raw, '{'),
        "array" => coerce_json_container(raw, '['),
        _ => None,
    }
}

pub(crate) fn coerce_xml_value(raw: &str, types: &[&str]) -> String {
    let mut active: Vec<&str> = types.to_vec();
    if active.contains(&"string") && active.iter().any(|&t| t != "string") {
        let Some(root_type) = (raw == py_strip(raw))
            .then(|| json_root_type(raw))
            .flatten()
        else {
            return python_json(&Value::String(raw.to_owned()), false);
        };
        active.retain(|&t| t == root_type || (t == "number" && root_type == "integer"));
    }
    for type_name in active {
        if let Some(coerced) = coerce_single_type(raw, type_name) {
            return coerced;
        }
    }
    python_json(&Value::String(raw.to_owned()), false)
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
    if !is_wrapper_schema(map) {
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
    if !out.contains_key("type") && !out.contains_key("anyOf") && !out.contains_key("oneOf") {
        let mask = infer_schema_type_mask(schema, root, &mut 0)?;
        if mask != ALL_JSON_TYPES && mask != 0 {
            let mut types = Vec::new();
            push_mask_types(mask, &mut types);
            let inferred = if types.len() == 1 {
                json!(types[0])
            } else {
                json!(types)
            };
            out.insert("type".to_owned(), inferred);
        }
    }
    Some(Value::Object(out))
}

pub(crate) fn st_const(value: &str) -> Value {
    json!({"type": "const_string", "value": value})
}

pub(crate) fn st_one_of(mut elements: Vec<Value>) -> Value {
    if elements.len() == 1 {
        elements.pop().expect("single element")
    } else {
        json!({"type": "or", "elements": elements})
    }
}

#[cfg(feature = "openai")]
pub(crate) fn st_const_strings(values: &[&str]) -> Value {
    st_one_of(values.iter().map(|v| st_const(v)).collect())
}

pub(crate) fn st_sequence(elements: Vec<Value>) -> Value {
    json!({"type": "sequence", "elements": elements})
}

pub(crate) fn st_optional(content: Value) -> Value {
    json!({"type": "optional", "content": content})
}

pub(crate) fn st_tag(begin: String, content: Value, ends: Vec<String>) -> Value {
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

pub(crate) fn st_any_text(excludes: Vec<String>) -> Value {
    if excludes.is_empty() {
        json!({"type": "any_text"})
    } else {
        json!({"type": "any_text", "excludes": excludes})
    }
}

pub(crate) fn st_json_schema(schema: Value) -> Value {
    json!({"type": "json_schema", "json_schema": schema})
}

fn beam_any_text() -> Value {
    st_any_text(beam_param_excludes())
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

pub(crate) fn beam_any_parameters() -> Value {
    let param = |last: bool| {
        st_tag(
            String::new(),
            st_sequence(vec![
                json!({"type": "regex", "pattern": "[^\"]+"}),
                st_const(PARAM_OPEN_SUFFIX),
                beam_any_text(),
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
    let parsed = parse_xml_parameters_with_json_keys(&sample, None);
    parsed.len() == 1 && parsed[0].0 == key
}

fn string_format_regex(format: &str) -> Option<&'static str> {
    match format {
        "date" => Some(r"[0-9]{4}-(?:0[1-9]|1[0-2])-(?:0[1-9]|[12][0-9]|3[01])"),
        "time" => Some(
            r"(?:[01][0-9]|2[0-3]):[0-5][0-9]:(?:[0-5][0-9]|60)(?:\.[0-9]+)?(?:Z|[+-](?:[01][0-9]|2[0-3]):[0-5][0-9])",
        ),
        "date-time" => Some(
            r"[0-9]{4}-(?:0[1-9]|1[0-2])-(?:0[1-9]|[12][0-9]|3[01])T(?:[01][0-9]|2[0-3]):[0-5][0-9]:(?:[0-5][0-9]|60)(?:\.[0-9]+)?(?:Z|[+-](?:[01][0-9]|2[0-3]):[0-5][0-9])",
        ),
        "email" => Some(
            r"[A-Za-z0-9_!#$%&'*+/=?^`{|}~-]+(?:\.[A-Za-z0-9_!#$%&'*+/=?^`{|}~-]+)*@[A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?(?:\.[A-Za-z0-9][A-Za-z0-9-]*[A-Za-z0-9])*",
        ),
        "hostname" => {
            Some(r"[a-z0-9](?:[a-z0-9-]*[a-z0-9])?(?:\.[a-z0-9](?:[a-z0-9-]*[a-z0-9])?)*")
        }
        "ipv4" => Some(
            r"(?:(?:25[0-5]|2[0-4][0-9]|[01]?[0-9]?[0-9])\.){3}(?:25[0-5]|2[0-4][0-9]|[01]?[0-9]?[0-9])",
        ),
        "uuid" => Some(r"[0-9A-Fa-f]{8}(?:-[0-9A-Fa-f]{4}){3}-[0-9A-Fa-f]{12}"),
        "uri" => Some(
            r"[A-Za-z][A-Za-z+.-]*:(?://(?:(?:[A-Za-z0-9_.~!$&'()*+,;=:-]|%[0-9A-Fa-f]{2})*@)?(?:[A-Za-z0-9_.~!$&'()*+,;=-]|%[0-9A-Fa-f]{2})*(?::[0-9]*)?(?:/(?:[A-Za-z0-9_.~!$&'()*+,;=:@-]|%[0-9A-Fa-f]{2})*)*|/?(?:(?:[A-Za-z0-9_.~!$&'()*+,;=:@-]|%[0-9A-Fa-f]{2})+(?:/(?:[A-Za-z0-9_.~!$&'()*+,;=:@-]|%[0-9A-Fa-f]{2})*)*)?)(?:\?(?:[A-Za-z0-9_.~!$&'()*+,;=:@/?-]|%[0-9A-Fa-f]{2})*)?(?:#(?:[A-Za-z0-9_.~!$&'()*+,;=:@/?-]|%[0-9A-Fa-f]{2})*)?",
        ),
        _ => None,
    }
}

fn parse_regex_hex_escape(
    chars: &mut std::iter::Peekable<std::str::Chars<'_>>,
    digits: usize,
) -> Option<char> {
    let mut val = 0u32;
    for _ in 0..digits {
        let d = chars.next()?.to_digit(16)?;
        val = (val << 4) | d;
    }
    char::from_u32(val)
}

fn decode_regex_escape(
    chars: &mut std::iter::Peekable<std::str::Chars<'_>>,
) -> Option<Result<char, char>> {
    let esc = chars.next()?;
    match esc {
        'n' => Some(Ok('\n')),
        'r' => Some(Ok('\r')),
        't' => Some(Ok('\t')),
        'f' => Some(Ok('\x0c')),
        'v' => Some(Ok('\x0b')),
        'a' => Some(Ok('\x07')),
        'b' => Some(Ok('\x08')),
        'x' => parse_regex_hex_escape(chars, 2).map(Ok),
        'u' => parse_regex_hex_escape(chars, 4).map(Ok),
        'U' => parse_regex_hex_escape(chars, 8).map(Ok),
        's' | 'S' | 'd' | 'D' | 'w' | 'W' => Some(Err(esc)),
        other => Some(Ok(other)),
    }
}

fn char_class_may_write_beam_exclude(chars: &mut std::iter::Peekable<std::str::Chars<'_>>) -> bool {
    let negated = chars.next_if_eq(&'^').is_some();
    let mut has_lt = false;
    let mut has_nl = false;
    let mut first = true;
    let mut prev: Option<char> = None;
    let mut closed = false;
    while let Some(c) = chars.next() {
        if c == ']' && !first {
            closed = true;
            break;
        }
        first = false;
        if c == '-' && prev.is_some() && chars.peek().is_some_and(|&next| next != ']') {
            let start = prev.take().unwrap();
            let end = match chars.next() {
                Some('\\') => match decode_regex_escape(chars) {
                    Some(Ok(e)) => e,
                    _ => return true,
                },
                Some(e) => e,
                None => return true,
            };
            has_lt |= (start..=end).contains(&'<');
            has_nl |= (start..=end).contains(&'\n');
            continue;
        }
        match c {
            '\\' => match decode_regex_escape(chars) {
                Some(Ok(decoded)) => {
                    has_lt |= decoded == '<';
                    has_nl |= decoded == '\n';
                    prev = Some(decoded);
                }
                Some(Err('s')) => {
                    has_nl = true;
                    prev = None;
                }
                Some(Err('S')) => {
                    has_lt = true;
                    prev = None;
                }
                Some(Err('D' | 'W')) => {
                    has_lt = true;
                    has_nl = true;
                    prev = None;
                }
                Some(Err(_)) => prev = None,
                None => return true,
            },
            other => {
                has_lt |= other == '<';
                has_nl |= other == '\n';
                prev = Some(other);
            }
        }
    }
    if !closed {
        return true;
    }
    if negated {
        !(has_lt && has_nl)
    } else {
        has_lt || has_nl
    }
}

fn group_enables_ignorecase(chars: &mut std::iter::Peekable<std::str::Chars<'_>>) -> bool {
    if chars.next_if_eq(&'?').is_none() {
        return false;
    }
    let mut negating = false;
    let mut enables_i = false;
    while let Some(&c) = chars.peek() {
        if c == '-' {
            negating = true;
            chars.next();
        } else if matches!(c, 'a' | 'i' | 'L' | 'm' | 's' | 'u' | 'x' | 'R' | 'U') {
            if c == 'i' && !negating {
                enables_i = true;
            }
            chars.next();
        } else if c == ':' || c == ')' {
            chars.next();
            return enables_i;
        } else {
            return false;
        }
    }
    false
}

fn regex_may_write_beam_exclude(pattern: &str) -> bool {
    let mut chars = pattern.chars().peekable();
    while let Some(ch) = chars.next() {
        match ch {
            '<' | '\n' | '.' => return true,
            '\\' => match decode_regex_escape(&mut chars) {
                Some(Ok('<' | '\n')) => return true,
                Some(Err('s' | 'S' | 'D' | 'W')) => return true,
                Some(Ok(_) | Err(_)) => {}
                None => return true,
            },
            '[' if char_class_may_write_beam_exclude(&mut chars) => return true,
            '(' if group_enables_ignorecase(&mut chars) => return true,
            _ => {}
        }
    }
    false
}

fn strict_string_regex(map: &Map<String, Value>, types: &[&str]) -> Option<Value> {
    if map
        .keys()
        .any(|k| !ANNOTATION_KEYS.contains(&k.as_str()) && !STRING_REGEX_KEYS.contains(&k.as_str()))
    {
        return None;
    }
    if types.len() != 1 || types[0] != "string" {
        return None;
    }
    let pattern = if let Some(fmt) = map.get("format") {
        string_format_regex(fmt.as_str()?)?
    } else {
        map.get("pattern")?.as_str()?
    };
    if regex_may_write_beam_exclude(pattern) || regex::Regex::new(pattern).is_err() {
        return None;
    }
    Some(json!({"type": "regex", "pattern": pattern}))
}

fn strict_enum_choices(resolved: &Value, types: &[&str], has_branches: bool) -> Option<Value> {
    let choices = string_choices(resolved)?;
    if has_branches || types.iter().any(|&t| t != "string") {
        return None;
    }
    let safe = choices.iter().all(|choice| {
        let sample = format!("{PARAM_OPEN_PREFIX}k{PARAM_OPEN_SUFFIX}{choice}{PARAM_CLOSE}");
        !TOOL_CLOSES.iter().any(|c| sample.contains(c))
            && parse_xml_parameters_with_json_keys(&sample, None) == [("k", choice.as_str())]
    });
    safe.then(|| st_one_of(choices.iter().map(|c| st_const(c)).collect()))
}

fn strict_text_param_value(resolved: &Value, depth: usize) -> Option<Value> {
    if depth >= MAX_SCHEMA_DEPTH {
        return None;
    }
    if resolved == &Value::Bool(true) {
        return Some(beam_any_text());
    }
    let Value::Object(map) = resolved else {
        return None;
    };
    let types = property_schema_types(resolved, resolved)?;
    if map.contains_key("format") || map.contains_key("pattern") {
        return strict_string_regex(map, &types);
    }
    if map
        .keys()
        .any(|k| !ANNOTATION_KEYS.contains(&k.as_str()) && !TEXT_ALLOWED_KEYS.contains(&k.as_str()))
    {
        return None;
    }
    let has_branches = ["anyOf", "oneOf"].iter().any(|kw| {
        map.get(*kw)
            .and_then(Value::as_array)
            .is_some_and(|b| !b.is_empty())
    });
    if map.contains_key("enum") || map.contains_key("const") {
        return strict_enum_choices(resolved, &types, has_branches);
    }
    let any_text = beam_any_text();
    for kw in ["anyOf", "oneOf"] {
        if let Some(Value::Array(branches)) = map.get(kw) {
            for branch in branches {
                if strict_text_param_value(branch, depth + 1) != Some(any_text.clone()) {
                    return None;
                }
            }
        }
    }
    Some(any_text)
}

fn strict_param_value(schema: &Value, root: &Value) -> Option<Value> {
    if schema == &Value::Bool(false) {
        return None;
    }
    let mut seen = HashSet::new();
    let resolved = resolve_schema_rec(schema, root, &mut seen, 0)?;
    let types = property_schema_types(&resolved, root)?;
    if !types.is_empty() && !types.contains(&"string") {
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
        return Some(st_json_schema(Value::Object(json_schema)));
    }
    strict_text_param_value(&resolved, 0)
}

fn extract_required_keys(map: &Map<String, Value>) -> Option<Vec<String>> {
    match map.get("required") {
        None | Some(Value::Null) => Some(Vec::new()),
        Some(Value::Array(items)) => items
            .iter()
            .map(|item| item.as_str().map(str::to_owned))
            .collect(),
        _ => None,
    }
}

type ParamTagList = Vec<(String, Value)>;

fn build_param_tags(
    keys: &[String],
    properties: &Map<String, Value>,
    parameters: &Value,
) -> Result<Option<(ParamTagList, ParamTagList)>, String> {
    let mut more_tags = Vec::with_capacity(keys.len());
    let mut final_tags = Vec::with_capacity(keys.len());
    for key in keys {
        if !valid_xml_param_key(key) {
            return Err(format!(
                "parameter name {key:?} cannot be encoded in tool calls"
            ));
        }
        let val_format = match properties.get(key) {
            Some(prop_schema) => match strict_param_value(prop_schema, parameters) {
                Some(fmt) => fmt,
                None => return Ok(None),
            },
            None => beam_any_text(),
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
    Ok(Some((more_tags, final_tags)))
}

fn build_last_param(before: &[Value], finals: &[Value], start: usize, stop: usize) -> Value {
    if stop - start == 1 {
        return finals[start].clone();
    }
    let mid = (start + stop) / 2;
    let mut right = before[start..mid].to_vec();
    right.push(build_last_param(before, finals, mid, stop));
    st_one_of(vec![
        build_last_param(before, finals, start, mid),
        st_sequence(right),
    ])
}

fn build_ordered_params(
    order: &[String],
    more_tags: &[(String, Value)],
    final_tags: &[(String, Value)],
    req_set: &HashSet<&str>,
) -> Value {
    let lookup = |tags: &[(String, Value)], k: &str| {
        tags.iter()
            .find(|(name, _)| name == k)
            .expect("key present")
            .1
            .clone()
    };
    let before: Vec<Value> = order
        .iter()
        .map(|k| {
            let tag = lookup(more_tags, k);
            if req_set.contains(k.as_str()) {
                tag
            } else {
                st_optional(tag)
            }
        })
        .collect();
    let finals: Vec<Value> = order.iter().map(|k| lookup(final_tags, k)).collect();
    let first = order
        .iter()
        .enumerate()
        .filter(|(_, k)| req_set.contains(k.as_str()))
        .map(|(i, _)| i)
        .max()
        .unwrap_or(0);
    let mut elems = before[..first].to_vec();
    elems.push(build_last_param(&before, &finals, first, order.len()));
    st_sequence(elems)
}

fn build_strict_param_orders(
    keys: &[String],
    required: &[String],
    more_tags: &[(String, Value)],
    final_tags: &[(String, Value)],
) -> Value {
    let req_set: HashSet<&str> = required.iter().map(String::as_str).collect();
    let mut sorted_keys = keys.to_vec();
    sorted_keys.sort();
    let mut orders = vec![build_ordered_params(keys, more_tags, final_tags, &req_set)];
    if sorted_keys != keys {
        orders.push(build_ordered_params(
            &sorted_keys,
            more_tags,
            final_tags,
            &req_set,
        ));
    }
    beam_wrap_arguments(st_one_of(orders), required.is_empty())
}

pub(crate) fn strict_xml_arguments(parameters: &Value) -> Result<Option<Value>, String> {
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
            None | Some(Value::Bool(true)) => Some(beam_any_parameters()),
            Some(Value::Object(m)) if m.is_empty() => Some(beam_any_parameters()),
            _ => None,
        });
    };
    let Value::Object(properties) = props_val else {
        return Ok(None);
    };
    if matches!(map.get("additionalProperties"), Some(v) if v != &Value::Bool(false)) {
        return Ok(None);
    }
    let Some(required) = extract_required_keys(map) else {
        return Ok(None);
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
    let Some((more_tags, final_tags)) = build_param_tags(&keys, properties, parameters)? else {
        return Ok(None);
    };
    Ok(Some(build_strict_param_orders(
        &keys,
        &required,
        &more_tags,
        &final_tags,
    )))
}

fn closes_match_exact(value: Option<&Value>, expected: &[&str]) -> bool {
    let Some(value) = value else {
        return false;
    };
    let strings: Vec<&str> = match value {
        Value::String(s) => vec![s.as_str()],
        Value::Array(items) => {
            let mut out = Vec::with_capacity(items.len());
            for item in items {
                let Some(s) = item.as_str() else {
                    return false;
                };
                out.push(s);
            }
            out
        }
        _ => return false,
    };
    strings.as_slice() == expected
}

fn keys_allowed(map: &serde_json::Map<String, Value>, allowed: &[&str]) -> bool {
    map.keys().all(|k| allowed.contains(&k.as_str()))
}

fn validate_beam_text_field(field: &serde_json::Map<String, Value>, expected_open: &str) -> bool {
    keys_allowed(
        field,
        &[
            "open",
            "close",
            "content",
            "content_args",
            "repeats",
            "optional",
            "transform_each",
        ],
    ) && field.get("open").and_then(Value::as_str) == Some(expected_open)
        && field
            .get("content")
            .is_none_or(|v| v.as_str() == Some("text"))
        && field
            .get("content_args")
            .is_none_or(|v| v.as_object().is_some_and(serde_json::Map::is_empty))
        && field
            .get("repeats")
            .is_none_or(|v| v.as_bool() == Some(false))
        && field
            .get("optional")
            .is_none_or(|v| v.as_bool() == Some(true))
        && field
            .get("transform_each")
            .is_none_or(|v| v.as_bool() == Some(false))
}

fn validate_beam_tool_calls_field(tc: &Value) -> bool {
    const BEAM_TOOL_OPEN_PATTERN: &str = concat!(
        r" to=(?P<name>[^\s<]+)",
        r"<\|channel\|>analysis <\|constrain\|>xml<\|message\|>",
    );
    const BEAM_TAG_PATTERN: &str = concat!(
        r#"<rfl:parameter name="(?P<key>[^"]+)">\n"#,
        r#"(?P<value>.*?)\n"#,
        r#"(?:</rfl:parameter>|(?=<rfl:parameter name="))"#,
    );
    let Some(tc) = tc.as_object() else {
        return false;
    };
    if !keys_allowed(
        tc,
        &[
            "open_pattern",
            "close",
            "repeats",
            "content",
            "content_args",
            "optional",
            "transform",
            "transform_each",
        ],
    ) {
        return false;
    }
    let open_ok = tc.get("open_pattern").and_then(Value::as_str) == Some(BEAM_TOOL_OPEN_PATTERN);
    let close_ok = closes_match_exact(tc.get("close"), TOOL_CLOSES);
    let repeats_ok = tc.get("repeats").and_then(Value::as_bool) == Some(true);
    let content_ok = tc.get("content").and_then(Value::as_str) == Some("xml-inline");
    let optional_ok = tc.get("optional").is_none_or(|v| v.as_bool() == Some(true));
    let transform_each_ok = tc
        .get("transform_each")
        .is_none_or(|v| v.as_bool() == Some(false));
    let args_ok = tc
        .get("content_args")
        .and_then(Value::as_object)
        .is_some_and(|a| {
            let keys_ok = keys_allowed(a, &["tag_pattern", "value_parser"]);
            let tag_ok = a.get("tag_pattern").and_then(Value::as_str) == Some(BEAM_TAG_PATTERN);
            let vp_ok = a.get("value_parser").is_none_or(|vp| {
                vp.as_object().is_some_and(|vp| {
                    keys_allowed(vp, &["name", "args"])
                        && vp.get("name").and_then(Value::as_str) == Some("text")
                        && vp.get("args").and_then(Value::as_object).is_some_and(|va| {
                            keys_allowed(va, &["strip"])
                                && va.get("strip") == Some(&Value::Bool(false))
                        })
                })
            });
            keys_ok && tag_ok && vp_ok
        });
    let transform_ok = tc
        .get("transform")
        .and_then(Value::as_object)
        .is_some_and(|t| {
            keys_allowed(t, &["type", "function"])
                && t.get("type").and_then(Value::as_str) == Some("function")
                && t.get("function")
                    .and_then(Value::as_object)
                    .is_some_and(|f| {
                        keys_allowed(f, &["name", "arguments"])
                            && f.get("name").and_then(Value::as_str) == Some("{name}")
                            && f.get("arguments").and_then(Value::as_str) == Some("{content}")
                    })
        });
    open_ok
        && close_ok
        && repeats_ok
        && content_ok
        && optional_ok
        && transform_each_ok
        && args_ok
        && transform_ok
}

/// Verify that a parsed `tokenizer_config.json` value's `response_template`
/// uses Beam's Harmony delimiters (`parser/beam.py:BEAM_RESPONSE_TEMPLATE`),
/// returning the validated thinking-closer variant and tool-call capability.
pub fn validate_beam_response_template_json(config: &Value) -> Result<BeamTemplateInfo, String> {
    const UNSUPPORTED_MSG: &str =
        "checkpoint response_template uses custom delimiters not supported by the Rust Beam parser";

    let template = match config.get("response_template") {
        None | Some(Value::Null) => return Ok(BeamTemplateInfo::default()),
        Some(Value::Object(map)) => map,
        Some(_) => return Err(UNSUPPORTED_MSG.into()),
    };
    let top_keys_ok = keys_allowed(
        template,
        &[
            "version",
            "defaults",
            "fields",
            "start_anchor",
            "start_anchor_pattern",
        ],
    );
    let version_ok = template
        .get("version")
        .is_none_or(|v| v.as_i64() == Some(1));
    let defaults_ok = template.get("defaults").is_none_or(|v| {
        v.as_object().is_some_and(|d| {
            keys_allowed(d, &["role"])
                && d.get("role")
                    .is_none_or(|r| r.as_str() == Some("assistant"))
        })
    });
    let anchor_ok = match (
        template.contains_key("start_anchor"),
        template.contains_key("start_anchor_pattern"),
    ) {
        (false, true) => {
            template.get("start_anchor_pattern").and_then(Value::as_str)
                == Some(r"<\|start\|>assistant")
        }
        (true, false) => {
            matches!(template.get("start_anchor"), Some(Value::String(s)) if s == START_ANCHOR)
                || matches!(
                    template.get("start_anchor"),
                    Some(Value::Array(items))
                        if items.len() == 1 && items[0].as_str() == Some(START_ANCHOR)
                )
        }
        _ => false,
    };
    if !(top_keys_ok && version_ok && defaults_ok && anchor_ok) {
        return Err(UNSUPPORTED_MSG.into());
    }
    let Some(fields) = template.get("fields").and_then(Value::as_object) else {
        return Err(
            "checkpoint response_template is missing fields required by the Rust Beam parser"
                .into(),
        );
    };
    if !keys_allowed(fields, &["thinking", "content", "tool_calls"]) {
        return Err(UNSUPPORTED_MSG.into());
    }
    let thinking_closers = fields
        .get("thinking")
        .and_then(Value::as_object)
        .and_then(|t| {
            if !validate_beam_text_field(t, THINK_OPEN) {
                return None;
            }
            if closes_match_exact(t.get("close"), THINK_CLOSES) {
                Some(BeamThinkingClosers::Default)
            } else if closes_match_exact(t.get("close"), BEAM_EXTENDED_THINK_CLOSES) {
                Some(BeamThinkingClosers::Extended)
            } else {
                None
            }
        });
    let content_ok = fields
        .get("content")
        .and_then(Value::as_object)
        .is_some_and(|c| {
            validate_beam_text_field(c, CONTENT_OPEN)
                && closes_match_exact(c.get("close"), CONTENT_CLOSES)
        });
    let has_tool_calls = match fields.get("tool_calls") {
        None => false,
        Some(v) if validate_beam_tool_calls_field(v) => true,
        Some(_) => return Err(UNSUPPORTED_MSG.into()),
    };
    let Some(thinking_closers) = thinking_closers.filter(|_| content_ok) else {
        return Err(UNSUPPORTED_MSG.into());
    };
    Ok(BeamTemplateInfo {
        thinking_closers,
        has_tool_calls,
    })
}

/// Verify that any checkpoint-defined `response_template` in `tokenizer_config.json`
/// uses Beam's Harmony delimiters (`parser/beam.py:BEAM_RESPONSE_TEMPLATE`).
pub fn validate_beam_response_template(
    tokenizer_path: &str,
    revision: Option<&str>,
) -> Result<BeamTemplateInfo, String> {
    let Some(path) =
        crate::model_files::resolve_model_file(tokenizer_path, revision, "tokenizer_config.json")
    else {
        return Ok(BeamTemplateInfo::default());
    };
    let Ok(bytes) = std::fs::read(&path) else {
        return Ok(BeamTemplateInfo::default());
    };
    let Ok(config) = serde_json::from_slice::<Value>(&bytes) else {
        return Ok(BeamTemplateInfo::default());
    };
    validate_beam_response_template_json(&config)
}

fn prepend_beam_continuation_opener(prompt: &str, continuation: &mut String) {
    if !continuation.is_empty() && prompt.ends_with(START_ANCHOR) {
        continuation.insert_str(0, CONTENT_OPEN);
    }
}

#[cfg(feature = "openai")]
pub(crate) fn beam_starts_message(prefix: &str) -> bool {
    prefix.ends_with(START_ANCHOR)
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
    content_opened: bool,
    reasoning_closed: bool,
}

/// Where a constrained JSON-schema grammar begins in a Beam response
/// (`parser/response_template.py:GRAMMAR_*`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BeamGrammarStart {
    FromStart,
    AfterReasoning,
    AtAnswer,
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

fn advance_region_state(
    state: &RawRegionState,
    slice: &str,
    json_keys: &HashMap<String, HashSet<String>>,
    constrained: bool,
    thinking_closers: BeamThinkingClosers,
) -> Option<(usize, RawRegionState)> {
    match state {
        RawRegionState::Outside => advance_outside(slice),
        RawRegionState::InThinking => find_earliest_literal(slice, thinking_closers.literals())
            .map(|(p, len)| (p + len, RawRegionState::Outside)),
        RawRegionState::InContent => find_earliest_literal(slice, CONTENT_CLOSES)
            .map(|(p, len)| (p + len, RawRegionState::Outside)),
        RawRegionState::InToolCall { tool_name } => {
            let keys = constrained.then(|| json_keys.get(tool_name)).flatten();
            find_beam_tool_closer(slice, constrained, keys)
                .map(|(p, len)| (p + len, RawRegionState::Outside))
        }
    }
}

fn scan_beam_regions(
    prefix: &str,
    output: &str,
    json_keys: &HashMap<String, HashSet<String>>,
    constrained: bool,
    thinking_closers: BeamThinkingClosers,
) -> RawRegionScan {
    let tail = beam_assistant_tail(prefix);
    let mut text = String::with_capacity(tail.len() + output.len());
    text.push_str(tail);
    text.push_str(output);
    let mut pos = 0usize;
    let mut state = RawRegionState::Outside;
    let mut content_opened = false;
    let mut reasoning_closed = false;
    while pos < text.len() {
        let Some((advance, next_state)) = advance_region_state(
            &state,
            &text[pos..],
            json_keys,
            constrained,
            thinking_closers,
        ) else {
            break;
        };
        if matches!(next_state, RawRegionState::InContent) {
            content_opened = true;
        }
        if matches!(state, RawRegionState::InThinking) {
            reasoning_closed = true;
        }
        pos += advance;
        state = next_state;
    }
    RawRegionScan {
        state,
        tail: text[pos..].to_owned(),
        content_opened,
        reasoning_closed,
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

pub(crate) fn beam_prefix_region_state_with_keys_and_closers(
    prefix: &str,
    json_keys: &HashMap<String, HashSet<String>>,
    constrained: bool,
    thinking_closers: BeamThinkingClosers,
) -> BeamPrefixState {
    let scan = scan_beam_regions(prefix, "", json_keys, constrained, thinking_closers);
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

fn beam_json_output_started(
    prefix: &str,
    output: &str,
    tools: &[Value],
    constrained: bool,
    thinking_closers: BeamThinkingClosers,
) -> bool {
    let json_keys = if constrained {
        beam_json_param_keys(tools)
    } else {
        HashMap::new()
    };
    scan_beam_regions(prefix, output, &json_keys, constrained, thinking_closers).content_opened
}

fn beam_reasoning_closed(
    prefix: &str,
    output: &str,
    thinking_closers: BeamThinkingClosers,
) -> bool {
    let empty = HashMap::new();
    scan_beam_regions(prefix, output, &empty, false, thinking_closers).reasoning_closed
}

fn beam_raw_open_tool_call_closer(
    prefix: &str,
    output: &str,
    tools: &[Value],
    thinking_closers: BeamThinkingClosers,
) -> Option<&'static str> {
    let json_keys = beam_json_param_keys(tools);
    let scan = scan_beam_regions(prefix, output, &json_keys, true, thinking_closers);
    match scan.state {
        RawRegionState::InToolCall { .. }
            if closer_prefix_at_eof(&scan.tail, TOOL_CLOSES).is_none() =>
        {
            Some(BEAM_TOOL_CLOSE_TOKEN)
        }
        _ => None,
    }
}

#[derive(Debug, Clone, Default)]
pub struct BeamStopSettlementConfig {
    pub tool_grammar: bool,
    pub grammar_start: Option<BeamGrammarStart>,
    pub no_stop_trim: bool,
    pub call_token_id: Option<i64>,
    pub caller_stop_token_ids: Vec<i64>,
    pub prompt_prefix: String,
    pub thinking_closers: BeamThinkingClosers,
}

pub(crate) fn beam_holds_calls(
    tool_grammar: bool,
    grammar_start: Option<BeamGrammarStart>,
) -> bool {
    tool_grammar || grammar_start == Some(BeamGrammarStart::AtAnswer)
}

impl BeamStopSettlementConfig {
    pub fn active(&self) -> bool {
        self.tool_grammar || self.grammar_start.is_some()
    }

    pub fn holds_calls(&self) -> bool {
        beam_holds_calls(self.tool_grammar, self.grammar_start)
    }

    pub fn needs_full_output(&self) -> bool {
        self.tool_grammar
            || (!self.no_stop_trim
                && matches!(
                    self.grammar_start,
                    Some(BeamGrammarStart::AtAnswer | BeamGrammarStart::AfterReasoning)
                ))
    }
}

fn settle_tool_grammar_stop(
    config: &BeamStopSettlementConfig,
    text: &mut String,
    full_raw_output: &str,
    finish_type: Option<&str>,
    matched_stop_token_id: Option<i64>,
    is_call_closer: bool,
    tools: &[Value],
) -> Option<bool> {
    let matched_id = matched_stop_token_id?;
    if finish_type != Some("stop") || config.caller_stop_token_ids.contains(&matched_id) {
        return None;
    }
    if !is_call_closer {
        if let Some(closer) = beam_raw_open_tool_call_closer(
            &config.prompt_prefix,
            full_raw_output,
            tools,
            config.thinking_closers,
        ) {
            text.push_str(closer);
        }
        return None;
    }
    Some(
        full_raw_output
            .strip_suffix(BEAM_TOOL_CLOSE_TOKEN)
            .is_some_and(|without| {
                beam_raw_open_tool_call_closer(
                    &config.prompt_prefix,
                    without,
                    tools,
                    config.thinking_closers,
                )
                .is_none()
            }),
    )
}

fn should_trim_non_tool_stop(
    config: &BeamStopSettlementConfig,
    grammar_start: BeamGrammarStart,
    full_raw_output: &str,
    tools: &[Value],
) -> bool {
    match grammar_start {
        BeamGrammarStart::AtAnswer => beam_json_output_started(
            &config.prompt_prefix,
            full_raw_output,
            tools,
            config.holds_calls(),
            config.thinking_closers,
        ),
        BeamGrammarStart::AfterReasoning => beam_reasoning_closed(
            &config.prompt_prefix,
            full_raw_output,
            config.thinking_closers,
        ),
        BeamGrammarStart::FromStart => true,
    }
}

pub fn settle_beam_stop(
    config: &BeamStopSettlementConfig,
    text: &mut String,
    full_raw_output: &str,
    finish_type: Option<&str>,
    matched_stop_token_id: Option<i64>,
    tools: &[Value],
) {
    if !config.active() {
        return;
    }
    let is_call_closer = matched_stop_token_id
        .is_some_and(|id| config.call_token_id.is_some_and(|call_id| call_id == id));
    let can_trim = is_call_closer && !config.no_stop_trim && text.ends_with(BEAM_TOOL_CLOSE_TOKEN);
    let should_trim = if config.tool_grammar {
        let Some(trim) = settle_tool_grammar_stop(
            config,
            text,
            full_raw_output,
            finish_type,
            matched_stop_token_id,
            is_call_closer,
            tools,
        ) else {
            return;
        };
        can_trim && trim
    } else if can_trim && let Some(grammar_start) = config.grammar_start {
        should_trim_non_tool_stop(config, grammar_start, full_raw_output, tools)
    } else {
        false
    };
    if should_trim {
        text.truncate(text.len() - BEAM_TOOL_CLOSE_TOKEN.len());
    }
}
