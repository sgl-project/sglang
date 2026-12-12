//! `function_call/utils.py::normalize_json_schema_types`, which
//! `serving_chat._validate_request` runs on every tool's `parameters` in place,
//! so the prompt shows the rewritten schema.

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
    "items",
    "prefixItems",
    "additionalProperties",
    "anyOf",
    "oneOf",
    "allOf",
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

/// Port of `function_call/utils.py::hoist_json_schema_defs`: promotes reachable
/// `$defs`/`definitions` buried in embedded sub-schemas up to the root schema.
#[allow(dead_code)]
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
    let mut collected: HashMap<&str, HashMap<String, Value>> =
        keys.iter().map(|&k| (k, HashMap::new())).collect();

    fn collect(
        node: &Value,
        is_root: bool,
        keys: &[&str],
        collected: &mut HashMap<&str, HashMap<String, Value>>,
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
            .all(|child| collect(child, false, keys, collected))
    }

    if !collect(schema, true, &keys, &mut collected) {
        return;
    }

    let mut reached: HashMap<&str, HashSet<String>> =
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
                let Some(ref_str) = map.get("$ref").and_then(Value::as_str) else {
                    continue;
                };
                let Some(rest) = ref_str.strip_prefix("#/") else {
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

/// Normalize type aliases and hoist reachable embedded `$defs`/`definitions`.
pub fn prepare_tool_schema(schema: &mut Value) {
    hoist_json_schema_defs(schema);
    normalize_json_schema_types(schema);
}

/// Structural Draft 2020-12 check for a normalized tool parameter schema.
pub fn is_valid_tool_schema(schema: &Value) -> bool {
    let Value::Object(map) = schema else {
        return schema.is_boolean();
    };
    let schemas = |v: &Value| {
        v.as_object()
            .is_some_and(|m| m.values().all(is_valid_tool_schema))
    };
    let schema_list = |v: &Value| {
        v.as_array()
            .is_some_and(|l| !l.is_empty() && l.iter().all(is_valid_tool_schema))
    };
    let unique_strings = |v: &Value, allowed: Option<&[&str]>| {
        v.as_array().is_some_and(|l| {
            let set: HashSet<_> = l.iter().filter_map(Value::as_str).collect();
            set.len() == l.len() && allowed.is_none_or(|a| set.iter().all(|t| a.contains(t)))
        })
    };
    let strings = |v: &Value| v.as_array().is_some_and(|l| l.iter().all(Value::is_string));
    map.iter().all(|(key, value)| match key.as_str() {
        "type" => match value {
            Value::String(t) => STANDARD_TYPES.contains(&t.as_str()),
            types => {
                !types.as_array().is_some_and(Vec::is_empty)
                    && unique_strings(types, Some(STANDARD_TYPES))
            }
        },
        "properties" | "$defs" | "definitions" | "patternProperties" | "dependentSchemas" => {
            schemas(value)
        }
        "items"
        | "additionalProperties"
        | "not"
        | "contains"
        | "contentSchema"
        | "if"
        | "then"
        | "else"
        | "propertyNames"
        | "unevaluatedItems"
        | "unevaluatedProperties" => is_valid_tool_schema(value),
        "anyOf" | "oneOf" | "allOf" | "prefixItems" => schema_list(value),
        "required" => unique_strings(value, None),
        "enum" | "examples" => value.is_array(),
        "description" | "title" | "format" | "pattern" | "$ref" | "$comment" | "$schema"
        | "$id" | "$anchor" | "$dynamicRef" | "$dynamicAnchor" | "contentEncoding"
        | "contentMediaType" => value.is_string(),
        "minimum" | "maximum" | "exclusiveMinimum" | "exclusiveMaximum" => value.is_number(),
        "multipleOf" => value.as_f64().is_some_and(|m| m > 0.0),
        "minLength" | "maxLength" | "minItems" | "maxItems" | "minProperties" | "maxProperties"
        | "minContains" | "maxContains" => value.is_u64(),
        "uniqueItems" | "readOnly" | "writeOnly" | "deprecated" => value.is_boolean(),
        "dependentRequired" => value.as_object().is_some_and(|m| m.values().all(strings)),
        "dependencies" => value
            .as_object()
            .is_some_and(|m| m.values().all(|v| strings(v) || is_valid_tool_schema(v))),
        _ => true,
    })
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
