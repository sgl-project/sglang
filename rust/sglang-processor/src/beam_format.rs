//! Beam-1.0 Harmony/XML channel format and XML parameter coercion
//! (`parser/beam.py`, `parser/response_template.py`, `function_call/beam_detector.py`,
//! `function_call/response_template_structural_tag.py`, `chat_parsing/response_parser.py`).

use std::collections::HashSet;

use serde_json::{Map, Value};

use crate::py::{MAX_INT_DIGITS, py_strip, python_float, python_json, python_json_reencode};

pub(crate) const START_ANCHOR: &str = "<|start|>assistant";

pub(crate) const THINK_OPEN: &str = "<|channel|>analysis<|message|>";
pub(crate) const THINK_CLOSES: &[&str] = &["<|end|><|start|>assistant"];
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

pub(crate) fn parse_xml_parameters(body: &str) -> Vec<(&str, &str)> {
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
