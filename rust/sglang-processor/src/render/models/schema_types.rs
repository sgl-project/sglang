//! `function_call/utils.py::normalize_json_schema_types` and
//! `hoist_json_schema_defs`, which `serving_chat._validate_request` runs on
//! every tool's `parameters` in place, so the prompt shows the rewritten schema.

use std::collections::{HashMap, HashSet};

use serde_json::{Map, Value};

const STANDARD_TYPES: &[&str] = &[
    "null", "boolean", "object", "array", "number", "string", "integer",
];

const TYPE_ALIASES: &[(&str, &str)] = &[
    ("str", "string"),
    ("text", "string"),
    ("varchar", "string"),
    ("char", "string"),
    ("enum", "string"),
    ("uuid", "string"),
    ("date", "string"),
    ("datetime", "string"),
    ("time", "string"),
    ("timestamp", "string"),
    ("binary", "string"),
    ("blob", "string"),
    ("bytea", "string"),
    ("bytes", "string"),
    ("varbinary", "string"),
    ("bool", "boolean"),
    ("bigint", "integer"),
    ("smallint", "integer"),
    ("tinyint", "integer"),
    ("double", "number"),
    ("decimal", "number"),
    ("real", "number"),
    ("numeric", "number"),
    ("arr", "array"),
    ("tuple", "array"),
    ("set", "array"),
    ("map", "object"),
];

const PREFIX_RULES: &[(&[&str], &str)] = &[
    (&["int", "uint", "long", "short", "unsigned"], "integer"),
    (&["num", "float"], "number"),
    (&["list"], "array"),
    (&["dict"], "object"),
];

const PREFIX_BOUNDARY_CHARS: &str = "0123456789[<( \t";

const SCHEMA_MAPS: &[&str] = &[
    "properties",
    "patternProperties",
    "$defs",
    "definitions",
    "dependentSchemas",
];
const SCHEMA_LISTS: &[&str] = &["anyOf", "oneOf", "allOf", "prefixItems"];
const SCHEMA_VALUES: &[&str] = &[
    "items",
    "additionalProperties",
    "not",
    "if",
    "then",
    "else",
    "contains",
    "propertyNames",
    "unevaluatedItems",
    "unevaluatedProperties",
];

pub(crate) fn normalize_json_schema_types(schema: &mut Value) {
    match schema {
        Value::Array(items) => items.iter_mut().for_each(normalize_json_schema_types),
        Value::Object(schema) => {
            match schema.get_mut("type") {
                Some(Value::String(t)) => {
                    if let Some(normalized) = normalize_type(t) {
                        *t = normalized;
                    }
                }
                Some(Value::Array(types)) => {
                    let mut normalized: Vec<Value> = Vec::with_capacity(types.len());
                    for t in types.drain(..) {
                        let t = match t.as_str().and_then(normalize_type) {
                            Some(normalized) => normalized.into(),
                            None => t,
                        };
                        if !normalized.contains(&t) {
                            normalized.push(t);
                        }
                    }
                    *types = normalized;
                }
                _ => {}
            }
            for key in SCHEMA_MAPS {
                if let Some(Value::Object(nested)) = schema.get_mut(*key) {
                    nested.values_mut().for_each(normalize_json_schema_types);
                }
            }
            for key in SCHEMA_LISTS {
                if let Some(Value::Array(nested)) = schema.get_mut(*key) {
                    nested.iter_mut().for_each(normalize_json_schema_types);
                }
            }
            for key in SCHEMA_VALUES {
                if let Some(nested) = schema.get_mut(*key) {
                    normalize_json_schema_types(nested);
                }
            }
        }
        _ => {}
    }
}

const HOIST_MAP_KEYWORDS: &[&str] = &["properties", "patternProperties", "dependentSchemas"];
const HOIST_VALUE_KEYWORDS: &[&str] = &[
    "anyOf",
    "oneOf",
    "allOf",
    "prefixItems",
    "items",
    "additionalProperties",
    "not",
    "if",
    "then",
    "else",
    "contains",
    "propertyNames",
    "unevaluatedItems",
    "unevaluatedProperties",
];

fn iter_subschemas(node: &Map<String, Value>, with_definitions: bool) -> Vec<&Value> {
    let mut out = Vec::new();
    for key in HOIST_MAP_KEYWORDS {
        if let Some(Value::Object(nested)) = node.get(*key) {
            out.extend(nested.values());
        }
    }
    if with_definitions {
        for key in ["$defs", "definitions"] {
            if let Some(Value::Object(nested)) = node.get(key) {
                out.extend(nested.values());
            }
        }
    }
    for key in HOIST_VALUE_KEYWORDS {
        if let Some(value) = node.get(*key) {
            match value {
                Value::Array(items) => out.extend(items.iter()),
                other => out.push(other),
            }
        }
    }
    out
}

fn percent_decode(input: &str) -> String {
    let bytes = input.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%'
            && i + 2 < bytes.len()
            && let (Some(hi), Some(lo)) = (
                (bytes[i + 1] as char).to_digit(16),
                (bytes[i + 2] as char).to_digit(16),
            )
        {
            out.push(((hi << 4) | lo) as u8);
            i += 3;
            continue;
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

fn resolve_json_pointer<'a>(mut node: &'a Value, parts: &[String]) -> Option<&'a Value> {
    for part in parts {
        match node {
            Value::Object(map) => node = map.get(part)?,
            Value::Array(items) => {
                let idx = part.parse::<usize>().ok()?;
                node = items.get(idx)?;
            }
            _ => return None,
        }
    }
    Some(node)
}

fn collect_nested_defs(
    node: &Value,
    is_root: bool,
    keys: &[&str],
    collected: &mut HashMap<&str, Map<String, Value>>,
) -> bool {
    let Some(map) = node.as_object() else {
        return true;
    };
    if !is_root && (map.contains_key("$id") || map.contains_key("id")) {
        return false;
    }
    for &key in keys {
        if let Some(Value::Object(nested)) = map.get(key) {
            let bucket = collected.get_mut(key).expect("key present");
            for (name, definition) in nested {
                if let Some(existing) = bucket.get(name)
                    && existing != definition
                {
                    return false;
                }
                bucket.insert(name.clone(), definition.clone());
            }
        }
    }
    iter_subschemas(map, true)
        .into_iter()
        .all(|child| collect_nested_defs(child, false, keys, collected))
}

fn find_reached_defs<'a>(
    schema: &Value,
    keys: &[&'a str],
    collected: &HashMap<&str, Map<String, Value>>,
) -> HashMap<&'a str, HashSet<String>> {
    let mut reached: HashMap<&'a str, HashSet<String>> =
        keys.iter().map(|&k| (k, HashSet::new())).collect();
    let mut visited: HashSet<*const Value> = HashSet::new();
    let mut pending: Vec<&Value> = vec![schema];
    while let Some(node) = pending.pop() {
        match node {
            Value::Array(items) => pending.extend(items.iter()),
            Value::Object(map) => {
                if !visited.insert(node as *const Value) {
                    continue;
                }
                pending.extend(iter_subschemas(map, false));
                let Some(rest) = map
                    .get("$ref")
                    .and_then(Value::as_str)
                    .and_then(|r| r.strip_prefix("#/"))
                else {
                    continue;
                };
                let parts: Vec<String> = percent_decode(rest)
                    .split('/')
                    .map(|p| p.replace("~1", "/").replace("~0", "~"))
                    .collect();
                if let Some(defs) = collected.get(parts[0].as_str())
                    && parts.len() > 1
                    && let Some(target) = defs.get(&parts[1])
                {
                    reached
                        .get_mut(parts[0].as_str())
                        .expect("key present")
                        .insert(parts[1].clone());
                    if let Some(resolved) = resolve_json_pointer(target, &parts[2..]) {
                        pending.push(resolved);
                    }
                } else if let Some(resolved) = resolve_json_pointer(schema, &parts) {
                    pending.push(resolved);
                }
            }
            _ => {}
        }
    }
    reached
}

pub(crate) fn hoist_json_schema_defs(schema: &mut Value) {
    let Some(root) = schema.as_object() else {
        return;
    };
    let keys: Vec<&str> = ["$defs", "definitions"]
        .into_iter()
        .filter(|key| !root.contains_key(*key))
        .collect();
    if keys.is_empty() {
        return;
    }
    let mut collected: HashMap<&str, Map<String, Value>> =
        keys.iter().map(|&k| (k, Map::new())).collect();
    if !collect_nested_defs(schema, true, &keys, &mut collected) {
        return;
    }
    let reached = find_reached_defs(schema, &keys, &collected);
    let Some(root_mut) = schema.as_object_mut() else {
        return;
    };
    for key in keys {
        let needed_names = &reached[key];
        let mut needed = Map::new();
        for (name, definition) in &collected[key] {
            if needed_names.contains(name) {
                needed.insert(name.clone(), definition.clone());
            }
        }
        if !needed.is_empty() {
            root_mut.insert(key.to_owned(), Value::Object(needed));
        }
    }
}

/// Normalize type aliases first, then hoist reachable embedded `$defs`/`definitions`,
/// matching `serving_chat._validate_request`.
pub fn prepare_tool_schema(schema: &mut Value) {
    normalize_json_schema_types(schema);
    hoist_json_schema_defs(schema);
}

const MAX_SCHEMA_DEPTH: usize = 128;
const IDENTIFIER_KEYS: &[&str] = &["$id", "$anchor", "$dynamicAnchor"];

fn is_anchor_string(s: &str) -> bool {
    let s = s.strip_suffix('\n').unwrap_or(s);
    let mut bytes = s.bytes();
    let Some(first) = bytes.next() else {
        return false;
    };
    (first.is_ascii_alphabetic() || first == b'_')
        && bytes.all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.'))
}

fn is_balanced_python_regex(pattern: &str) -> bool {
    let bytes = pattern.as_bytes();
    let mut i = 0;
    let mut paren_depth = 0usize;
    let mut verbose_stack: Vec<bool> = Vec::new();
    let mut verbose = false;
    while i < bytes.len() {
        if verbose {
            if bytes[i] == b'#' {
                while i < bytes.len() && bytes[i] != b'\n' {
                    i += 1;
                }
                continue;
            }
            if matches!(bytes[i], b' ' | b'\t' | b'\n' | b'\r' | 0x0b | 0x0c) {
                i += 1;
                continue;
            }
        }
        match bytes[i] {
            b'\\' => {
                i += 1;
                if i >= bytes.len() {
                    return false;
                }
                i += pattern[i..].chars().next().map_or(1, char::len_utf8);
            }
            b'[' => {
                i += 1;
                if i < bytes.len() && bytes[i] == b'^' {
                    i += 1;
                }
                let mut first = true;
                let mut closed = false;
                while i < bytes.len() {
                    if bytes[i] == b'\\' {
                        i += 1;
                        if i >= bytes.len() {
                            return false;
                        }
                        i += pattern[i..].chars().next().map_or(1, char::len_utf8);
                        first = false;
                        continue;
                    }
                    if bytes[i] == b']' && !first {
                        i += 1;
                        closed = true;
                        break;
                    }
                    i += pattern[i..].chars().next().map_or(1, char::len_utf8);
                    first = false;
                }
                if !closed {
                    return false;
                }
            }
            b'(' => {
                if bytes.get(i + 1) == Some(&b'?') && bytes.get(i + 2) == Some(&b'#') {
                    i += 3;
                    let mut closed = false;
                    while i < bytes.len() {
                        if bytes[i] == b')' {
                            i += 1;
                            closed = true;
                            break;
                        }
                        i += 1;
                    }
                    if !closed {
                        return false;
                    }
                    continue;
                }
                if bytes.get(i + 1) == Some(&b'?') {
                    let mut j = i + 2;
                    let mut add_x = false;
                    let mut sub_x = false;
                    let mut minus = false;
                    while j < bytes.len() {
                        match bytes[j] {
                            b'a' | b'i' | b'm' | b's' | b'u' | b'L' => j += 1,
                            b'x' => {
                                if minus {
                                    sub_x = true;
                                } else {
                                    add_x = true;
                                }
                                j += 1;
                            }
                            b'-' if !minus => {
                                minus = true;
                                j += 1;
                            }
                            _ => break,
                        }
                    }
                    if bytes.get(j) == Some(&b')') && !minus && j > i + 2 {
                        if add_x {
                            verbose = true;
                        }
                        i = j + 1;
                        continue;
                    }
                    if bytes.get(j) == Some(&b':') {
                        verbose_stack.push(verbose);
                        if add_x {
                            verbose = true;
                        } else if sub_x {
                            verbose = false;
                        }
                        paren_depth += 1;
                        i = j + 1;
                        continue;
                    }
                }
                verbose_stack.push(verbose);
                paren_depth += 1;
                i += 1;
            }
            b')' => {
                if paren_depth == 0 {
                    return false;
                }
                paren_depth -= 1;
                verbose = verbose_stack.pop().unwrap_or(false);
                i += 1;
            }
            _ => i += pattern[i..].chars().next().map_or(1, char::len_utf8),
        }
    }
    paren_depth == 0
}

fn is_safe_uri_segment(s: &str) -> bool {
    let bytes = s.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        match bytes[i] {
            b'%' => {
                if bytes
                    .get(i + 1..i + 3)
                    .is_none_or(|h| !h.iter().all(u8::is_ascii_hexdigit))
                {
                    return false;
                }
                i += 3;
            }
            b if b.is_ascii_alphanumeric()
                || matches!(b, b'-' | b'.' | b'_' | b'~' | b'/' | b'$') =>
            {
                i += 1;
            }
            _ => return false,
        }
    }
    true
}

fn is_safe_local_uri_reference(s: &str) -> bool {
    s.strip_prefix('#').is_some_and(is_safe_uri_segment)
}

fn is_safe_http_schema_uri(s: &str) -> bool {
    let Some(rest) = s
        .strip_prefix("https://")
        .or_else(|| s.strip_prefix("http://"))
    else {
        return false;
    };
    let (before_frag, frag) = match rest.split_once('#') {
        Some((before, frag)) => (before, Some(frag)),
        None => (rest, None),
    };
    if frag.is_some_and(|f| !is_safe_uri_segment(f)) {
        return false;
    }
    let (authority, path) = match before_frag.split_once('/') {
        Some((authority, path)) => (authority, Some(path)),
        None => (before_frag, None),
    };
    if path.is_some_and(|p| !is_safe_uri_segment(p)) {
        return false;
    }
    let (host, port) = match authority.split_once(':') {
        Some((host, port)) => (host, Some(port)),
        None => (authority, None),
    };
    if host.is_empty()
        || host.len() > 253
        || !host.split('.').all(|label| {
            !label.is_empty()
                && label.len() <= 63
                && !label.starts_with('-')
                && !label.ends_with('-')
                && label
                    .bytes()
                    .all(|b| b.is_ascii_alphanumeric() || b == b'-')
        })
    {
        return false;
    }
    port.is_none_or(|p| {
        (1..=5).contains(&p.len())
            && p.bytes().all(|b| b.is_ascii_digit())
            && p.parse::<u16>().is_ok()
    })
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum SchemaCheckMode {
    ServerFastPath,
    Standard,
    Structural,
}

fn validate_draft_2020_12(schema: &Value, mode: SchemaCheckMode, depth: usize) -> bool {
    if depth > MAX_SCHEMA_DEPTH {
        return false;
    }
    let Value::Object(map) = schema else {
        return schema.is_boolean();
    };
    let allow_extended_keywords = mode == SchemaCheckMode::Structural;
    let skip_id = |k: &str| allow_extended_keywords && IDENTIFIER_KEYS.contains(&k);
    let recurse = |v: &Value| validate_draft_2020_12(v, mode, depth + 1);
    let schemas = |v: &Value| {
        v.as_object()
            .is_some_and(|m| m.iter().all(|(k, v)| skip_id(k) || recurse(v)))
    };
    let schema_list = |v: &Value| {
        v.as_array()
            .is_some_and(|l| !l.is_empty() && l.iter().all(recurse))
    };
    let unique_strings = |v: &Value, allowed: Option<&[&str]>| {
        v.as_array().is_some_and(|l| {
            let set: HashSet<_> = l.iter().filter_map(Value::as_str).collect();
            set.len() == l.len() && allowed.is_none_or(|a| set.iter().all(|t| a.contains(t)))
        })
    };
    map.iter().all(|(key, value)| {
        if skip_id(key) {
            return true;
        }
        match key.as_str() {
            "type" => match value {
                Value::String(t) => STANDARD_TYPES.contains(&t.as_str()),
                types => {
                    !types.as_array().is_some_and(Vec::is_empty)
                        && unique_strings(types, Some(STANDARD_TYPES))
                }
            },
            "properties" | "$defs" | "definitions" => schemas(value),
            "patternProperties" => {
                allow_extended_keywords
                    && value.as_object().is_some_and(|m| {
                        m.iter()
                            .all(|(k, v)| skip_id(k) || (is_balanced_python_regex(k) && recurse(v)))
                    })
            }
            "dependentSchemas" => allow_extended_keywords && schemas(value),
            "items" | "additionalProperties" | "not" | "contains" | "contentSchema" => {
                recurse(value)
            }
            "if"
            | "then"
            | "else"
            | "propertyNames"
            | "unevaluatedItems"
            | "unevaluatedProperties" => allow_extended_keywords && recurse(value),
            "anyOf" | "oneOf" | "allOf" | "prefixItems" => schema_list(value),
            "required" => unique_strings(value, None),
            "enum" | "examples" => value.is_array(),
            "pattern" => {
                allow_extended_keywords && value.as_str().is_some_and(is_balanced_python_regex)
            }
            "$vocabulary" => {
                allow_extended_keywords
                    && value
                        .as_object()
                        .is_some_and(|m| m.iter().all(|(k, v)| skip_id(k) || v.is_boolean()))
            }
            "$ref" | "$dynamicRef" => match mode {
                SchemaCheckMode::ServerFastPath => false,
                SchemaCheckMode::Standard => {
                    value.as_str().is_some_and(is_safe_local_uri_reference)
                }
                SchemaCheckMode::Structural => value.is_string(),
            },
            "$schema" => match mode {
                SchemaCheckMode::ServerFastPath => false,
                SchemaCheckMode::Standard => value.as_str().is_some_and(is_safe_http_schema_uri),
                SchemaCheckMode::Structural => value.is_string(),
            },
            "$recursiveRef" => allow_extended_keywords && value.is_string(),
            "$recursiveAnchor" => {
                allow_extended_keywords && value.as_str().is_some_and(is_anchor_string)
            }
            "description" | "title" | "format" | "$comment" | "$id" | "$anchor"
            | "$dynamicAnchor" | "contentEncoding" | "contentMediaType" => value.is_string(),
            "minimum" | "maximum" | "exclusiveMinimum" | "exclusiveMaximum" => value.is_number(),
            "multipleOf" => value.as_f64().is_some_and(|m| m > 0.0),
            "minLength" | "maxLength" | "minItems" | "maxItems" | "minProperties"
            | "maxProperties" | "minContains" | "maxContains" => is_non_negative_integer(value),
            "uniqueItems" | "readOnly" | "writeOnly" | "deprecated" => value.is_boolean(),
            "dependentRequired" => value
                .as_object()
                .is_some_and(|m| m.iter().all(|(k, v)| skip_id(k) || unique_strings(v, None))),
            "dependencies" => {
                allow_extended_keywords
                    && value.as_object().is_some_and(|m| {
                        m.iter()
                            .all(|(k, v)| skip_id(k) || unique_strings(v, None) || recurse(v))
                    })
            }
            _ => true,
        }
    })
}

fn is_non_negative_integer(value: &Value) -> bool {
    value.is_u64()
        || value
            .as_f64()
            .is_some_and(|f| f.is_finite() && f >= 0.0 && f.fract() == 0.0)
}

/// A schema `normalize_json_schema_types` leaves as is and `check_schema`
/// accepts, judged on the keywords tool schemas use.
pub fn schema_is_standard(schema: &Value) -> bool {
    validate_draft_2020_12(schema, SchemaCheckMode::Standard, 0)
}

/// Fast-path subset of [`schema_is_standard`] that excludes URI-format
/// keywords (`$ref`, `$dynamicRef`, `$schema`) so `sglang-server` routes them
/// through the cached live CPython `Draft202012Validator`.
pub fn schema_is_server_fast_path(schema: &Value) -> bool {
    validate_draft_2020_12(schema, SchemaCheckMode::ServerFastPath, 0)
}

/// Structural Draft 2020-12 check for a normalized tool parameter schema.
pub fn is_valid_tool_schema(schema: &Value) -> bool {
    validate_draft_2020_12(schema, SchemaCheckMode::Structural, 0)
}

/// `_normalize_single_type`; `None` leaves the value as it is.
fn normalize_type(raw: &str) -> Option<String> {
    if STANDARD_TYPES.contains(&raw) {
        return None;
    }
    // Python's `str.strip` also strips U+001C..U+001F.
    let base = raw
        .split('(')
        .next()
        .unwrap_or_default()
        .trim_matches(|c: char| c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c))
        .to_lowercase();
    if STANDARD_TYPES.contains(&base.as_str()) {
        return Some(base);
    }
    if let Some((_, mapped)) = TYPE_ALIASES.iter().find(|(alias, _)| *alias == base) {
        return Some((*mapped).to_owned());
    }
    PREFIX_RULES
        .iter()
        .find(|(prefixes, _)| prefixes.iter().any(|p| matches_prefix(&base, p)))
        .map(|(_, target)| (*target).to_owned())
}

/// A prefix spans the whole name or is followed by a non-identifier character.
fn matches_prefix(base: &str, prefix: &str) -> bool {
    base == prefix
        || base
            .strip_prefix(prefix)
            .and_then(|rest| rest.chars().next())
            .is_some_and(|c| PREFIX_BOUNDARY_CHARS.contains(c))
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::normalize_json_schema_types;

    /// Expected values from `normalize_json_schema_types` in Python.
    #[test]
    fn rewrites_db_type_names_as_python_does() {
        let mut schema = json!({
            "type": "object",
            "properties": {
                "a": {"type": "varchar(255)"},
                "b": {"type": "Int32"},
                "c": {"type": ["float", "double", "null"]},
                "d": {"type": "internal"},
                "e": {"type": "list[str]"},
                "f": {"type": "String"},
                "g": {"type": "array", "items": {"type": "uuid"}},
                "h": {"anyOf": [{"type": "bool"}, {"type": "map"}]},
            },
            "$defs": {"x": {"type": "unsigned int"}},
        });
        normalize_json_schema_types(&mut schema);
        assert_eq!(
            schema,
            json!({
                "type": "object",
                "properties": {
                    "a": {"type": "string"},
                    "b": {"type": "integer"},
                    "c": {"type": ["number", "null"]},
                    "d": {"type": "internal"},
                    "e": {"type": "array"},
                    "f": {"type": "string"},
                    "g": {"type": "array", "items": {"type": "string"}},
                    "h": {"anyOf": [{"type": "boolean"}, {"type": "object"}]},
                },
                "$defs": {"x": {"type": "integer"}},
            })
        );
    }
}
