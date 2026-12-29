//! xgrammar's structural-tag formats (`xgrammar/structural_tag.py`), each as
//! `StructuralTag.model_dump(by_alias=True)` dumps it under the xgrammar that
//! `python/pyproject.toml` pins (0.2.9): every field, defaults included, in
//! declaration order. An xgrammar bump that adds a field changes it here.

use serde_json::{Value, json};

pub(super) mod deepseek;
pub(super) mod kimi_k3;

/// The calls a tool-call structural tag allows.
pub(in crate::openai) enum Calls<'a> {
    Required,
    Named(&'a str),
    Auto,
}

/// `(name, parameters, strict)` of a declared tool.
pub(in crate::openai) type Function<'a> = (&'a str, &'a Value, Option<bool>);

/// `StructuralTag`.
pub(super) fn structural_tag(format: Value) -> Value {
    json!({"type": "structural_tag", "format": format})
}

/// `AnyTextFormat`.
pub(super) fn any_text(excludes: &[&str]) -> Value {
    json!({
        "type": "any_text",
        "excludes": excludes,
        "max_tokens": null,
        "max_chars": null,
    })
}

/// `ConstStringFormat`.
pub(super) fn const_string(value: &str) -> Value {
    json!({"type": "const_string", "value": value})
}

/// `JSONSchemaFormat` in `style` with the default ordering, whitespace and
/// string exclusions.
pub(super) fn json_schema(schema: Value, style: &str) -> Value {
    json_schema_with_whitespace(schema, style, None)
}

/// `JSONSchemaFormat` with an explicit `max_whitespace_cnt`.
pub(super) fn json_schema_with_whitespace(
    schema: Value,
    style: &str,
    max_whitespace_cnt: Option<i64>,
) -> Value {
    json!({
        "type": "json_schema",
        "json_schema": schema,
        "style": style,
        "any_order": false,
        "max_whitespace_cnt": max_whitespace_cnt,
        "excludes": [],
    })
}

/// Whitespace regex shared by `OrFormat(json_answer, tool_calls)` branches.
pub(super) fn answer_whitespace_pattern(max_whitespace_cnt: Option<i64>) -> String {
    match max_whitespace_cnt {
        Some(n) => format!(r"[ \t\r\n]{{0,{n}}}"),
        None => r"[ \t\r\n]*".into(),
    }
}

/// `OptionalFormat`.
pub(super) fn optional(content: Value) -> Value {
    json!({"type": "optional", "content": content})
}

/// `OrFormat`.
pub(super) fn or(elements: Vec<Value>) -> Value {
    json!({"type": "or", "elements": elements})
}

/// `RegexFormat`.
pub(super) fn regex(pattern: &str) -> Value {
    json!({"type": "regex", "pattern": pattern})
}

/// `SequenceFormat`.
pub(super) fn sequence(elements: Vec<Value>) -> Value {
    json!({"type": "sequence", "elements": elements})
}

/// `StarFormat`.
pub(super) fn star(content: Value) -> Value {
    json!({"type": "star", "content": content})
}

/// `TagFormat`; `end` is a string or a `TokenFormat`.
pub(super) fn tag(begin: &str, content: Value, end: impl Into<Value>) -> Value {
    json!({"type": "tag", "begin": begin, "content": content, "end": end.into()})
}

/// `TriggeredTagsFormat`.
pub(super) fn triggered_tags(
    triggers: &[&str],
    tags: Vec<Value>,
    at_least_one: bool,
    stop_after_first: bool,
    excludes: &[&str],
) -> Value {
    json!({
        "type": "triggered_tags",
        "triggers": triggers,
        "tags": tags,
        "at_least_one": at_least_one,
        "stop_after_first": stop_after_first,
        "excludes": excludes,
    })
}

/// `TagsWithSeparatorFormat` that may continue past its first tag.
pub(super) fn tags_with_separator(tags: Vec<Value>, separator: &str, at_least_one: bool) -> Value {
    json!({
        "type": "tags_with_separator",
        "tags": tags,
        "separator": separator,
        "at_least_one": at_least_one,
        "stop_after_first": false,
    })
}

/// `strip_structural_tag_excludes`: remove `tokens` from every `excludes` list
/// in `node`, in place.
pub(super) fn strip_structural_tag_excludes(node: &mut Value, tokens: &[&str]) {
    if tokens.is_empty() {
        return;
    }
    match node {
        Value::Array(items) => {
            for item in items {
                strip_structural_tag_excludes(item, tokens);
            }
        }
        Value::Object(map) => {
            if let Some(Value::Array(excludes)) = map.get_mut("excludes") {
                excludes.retain(|item| !item.as_str().is_some_and(|s| tokens.contains(&s)));
            }
            for key in ["format", "content", "tags", "elements"] {
                if let Some(child) = map.get_mut(key) {
                    strip_structural_tag_excludes(child, tokens);
                }
            }
        }
        _ => {}
    }
}

/// `is_root_structure_ref` anywhere in `schema`.
pub(super) fn has_root_structure_ref(schema: &Value) -> bool {
    match schema {
        Value::Object(map) => {
            let root_ref = map
                .get("$ref")
                .and_then(Value::as_str)
                .is_some_and(|reference| {
                    (reference == "#" || reference.starts_with("#/"))
                        && !reference.starts_with("#/$defs/")
                        && !reference.starts_with("#/definitions/")
                });
            root_ref || map.values().any(has_root_structure_ref)
        }
        Value::Array(items) => items.iter().any(has_root_structure_ref),
        _ => false,
    }
}

const SINGLE_SUBSCHEMA_KEYWORDS: [&str; 12] = [
    "additionalItems",
    "additionalProperties",
    "contains",
    "contentSchema",
    "else",
    "if",
    "items",
    "not",
    "propertyNames",
    "then",
    "unevaluatedItems",
    "unevaluatedProperties",
];
const SUBSCHEMA_ARRAY_KEYWORDS: [&str; 4] = ["allOf", "anyOf", "oneOf", "prefixItems"];
const SUBSCHEMA_MAP_KEYWORDS: [&str; 5] = [
    "$defs",
    "definitions",
    "dependentSchemas",
    "patternProperties",
    "properties",
];
const XGRAMMAR_UNSUPPORTED_KEYWORDS: [&str; 11] = [
    "contains",
    "dependentRequired",
    "dependentSchemas",
    "else",
    "if",
    "maxContains",
    "minContains",
    "multipleOf",
    "not",
    "then",
    "uniqueItems",
];
const XGRAMMAR_STRING_FORMATS: [&str; 14] = [
    "date",
    "date-time",
    "duration",
    "email",
    "hostname",
    "ipv4",
    "ipv6",
    "json-pointer",
    "relative-json-pointer",
    "time",
    "uri",
    "uri-reference",
    "uri-template",
    "uuid",
];
const MAX_XGRAMMAR_SCHEMA_DEPTH: usize = 64;
const MAX_XGRAMMAR_SCHEMA_STEPS: usize = 10_000;

/// `base_grammar_backend.py::_grammar_key_contains_nul`: returns `true` if any
/// string value or object key in `value` contains U+0000 (or if the walk
/// exceeds the schema bounds, failing closed).
pub(in crate::openai) fn json_contains_nul(value: &Value) -> bool {
    let mut steps = 0;
    value_contains_nul(value, 0, &mut steps)
}

fn value_contains_nul(value: &Value, depth: usize, steps: &mut usize) -> bool {
    *steps += 1;
    if depth > MAX_XGRAMMAR_SCHEMA_DEPTH || *steps > MAX_XGRAMMAR_SCHEMA_STEPS {
        return true;
    }
    match value {
        Value::String(text) => text.contains('\0'),
        Value::Array(items) => items
            .iter()
            .any(|item| value_contains_nul(item, depth + 1, steps)),
        Value::Object(map) => map
            .iter()
            .any(|(k, v)| k.contains('\0') || value_contains_nul(v, depth + 1, steps)),
        _ => false,
    }
}

/// `constrained/json_schema_validation.py::validate_xgrammar_json_schema`:
/// returns `false` when `schema` uses a constraint XGrammar 0.2.x ignores or
/// exceeds the walk bounds.
pub(in crate::openai) fn is_xgrammar_json_schema_supported(schema: &Value) -> bool {
    let mut steps = 0;
    check_xgrammar_subschema(schema, 0, &mut steps)
}

fn check_xgrammar_subschema(schema: &Value, depth: usize, steps: &mut usize) -> bool {
    *steps += 1;
    if depth > MAX_XGRAMMAR_SCHEMA_DEPTH || *steps > MAX_XGRAMMAR_SCHEMA_STEPS {
        return false;
    }
    let Value::Object(map) = schema else {
        return true;
    };
    if XGRAMMAR_UNSUPPORTED_KEYWORDS
        .iter()
        .any(|keyword| map.contains_key(*keyword))
    {
        return false;
    }
    let can_describe_string = match map.get("type") {
        None | Some(Value::Null) => true,
        Some(Value::String(kind)) => kind == "string",
        Some(Value::Array(kinds)) => kinds.iter().any(|kind| kind == "string"),
        _ => false,
    };
    if can_describe_string {
        if let Some(format) = map.get("format")
            && !format
                .as_str()
                .is_some_and(|name| XGRAMMAR_STRING_FORMATS.contains(&name))
        {
            return false;
        }
        let groups = usize::from(map.contains_key("format"))
            + usize::from(map.contains_key("pattern"))
            + usize::from(map.contains_key("minLength") || map.contains_key("maxLength"));
        if groups > 1 {
            return false;
        }
    }
    for keyword in SINGLE_SUBSCHEMA_KEYWORDS {
        if let Some(child) = map.get(keyword) {
            if child.is_boolean() || child.is_object() {
                if !check_xgrammar_subschema(child, depth + 1, steps) {
                    return false;
                }
            } else if keyword == "items"
                && let Some(items) = child.as_array()
                && !items
                    .iter()
                    .all(|item| check_xgrammar_subschema(item, depth + 1, steps))
            {
                return false;
            }
        }
    }
    for keyword in SUBSCHEMA_ARRAY_KEYWORDS {
        if let Some(Value::Array(children)) = map.get(keyword)
            && !children
                .iter()
                .all(|child| check_xgrammar_subschema(child, depth + 1, steps))
        {
            return false;
        }
    }
    for keyword in SUBSCHEMA_MAP_KEYWORDS {
        if let Some(Value::Object(children)) = map.get(keyword)
            && !children
                .values()
                .all(|child| check_xgrammar_subschema(child, depth + 1, steps))
        {
            return false;
        }
    }
    if let Some(Value::Object(dependencies)) = map.get("dependencies")
        && !dependencies
            .values()
            .filter(|child| child.is_boolean() || child.is_object())
            .all(|child| check_xgrammar_subschema(child, depth + 1, steps))
    {
        return false;
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::py::python_json;

    /// `json.dumps(tag.model_dump(by_alias=True))` of the same tags under
    /// xgrammar 0.2.9.
    #[test]
    fn formats_dump_as_the_pinned_xgrammar() {
        let triggered = structural_tag(triggered_tags(
            &["<a>"],
            vec![tag(
                "<a>",
                json_schema(json!({"type": "number"}), "json"),
                "</a>",
            )],
            false,
            true,
            &["x"],
        ));
        assert_eq!(
            python_json(&triggered, true),
            r#"{"type": "structural_tag", "format": {"type": "triggered_tags", "triggers": ["<a>"], "tags": [{"type": "tag", "begin": "<a>", "content": {"type": "json_schema", "json_schema": {"type": "number"}, "style": "json", "any_order": false, "max_whitespace_cnt": null, "excludes": []}, "end": "</a>"}], "at_least_one": false, "stop_after_first": true, "excludes": ["x"]}}"#
        );
        let separated = structural_tag(sequence(vec![
            const_string("<b>"),
            tags_with_separator(vec![tag("b", const_string("x"), "e")], ",", true),
        ]));
        assert_eq!(
            python_json(&separated, true),
            r#"{"type": "structural_tag", "format": {"type": "sequence", "elements": [{"type": "const_string", "value": "<b>"}, {"type": "tags_with_separator", "tags": [{"type": "tag", "begin": "b", "content": {"type": "const_string", "value": "x"}, "end": "e"}], "separator": ",", "at_least_one": true, "stop_after_first": false}]}}"#
        );
        let combinators = structural_tag(or(vec![
            optional(star(regex("[a-z]+"))),
            any_text(&["<e>"]),
        ]));
        assert_eq!(
            python_json(&combinators, true),
            r#"{"type": "structural_tag", "format": {"type": "or", "elements": [{"type": "optional", "content": {"type": "star", "content": {"type": "regex", "pattern": "[a-z]+"}}}, {"type": "any_text", "excludes": ["<e>"], "max_tokens": null, "max_chars": null}]}}"#
        );
    }

    #[test]
    fn xgrammar_json_schema_validation_and_nul_checks() {
        assert!(is_xgrammar_json_schema_supported(&json!({
            "type": "object",
            "properties": {
                "id": {"type": "string", "format": "uuid"},
                "n": {"type": "integer", "format": "unknown_ignored_on_int", "minLength": 1, "pattern": "a"},
            },
            "items": [{"type": "string"}],
            "dependencies": {"a": ["b"], "c": {"type": "string"}},
        })));
        for rejected in [
            json!({"type": "integer", "multipleOf": 2}),
            json!({"type": "array", "uniqueItems": true}),
            json!({"type": "object", "properties": {"a": {"type": "string", "format": "custom"}}}),
            json!({"type": "string", "format": 123}),
            json!({"type": "string", "format": "uuid", "minLength": 1}),
            json!({"type": ["string", "null"], "pattern": "a", "maxLength": 5}),
            json!({"patternProperties": {"^x": {"not": {"type": "null"}}}}),
            json!({"items": [{"type": "string"}, {"contains": {"type": "integer"}}]}),
            json!({"dependencies": {"a": {"if": {"type": "string"}}}}),
        ] {
            assert!(!is_xgrammar_json_schema_supported(&rejected), "{rejected}");
        }
        // Depth bound fails closed.
        let mut deep = json!({"type": "string"});
        for _ in 0..=MAX_XGRAMMAR_SCHEMA_DEPTH {
            deep = json!({"items": deep});
        }
        assert!(!is_xgrammar_json_schema_supported(&deep));
        // NUL detection walks both string values and object keys.
        assert!(!json_contains_nul(&json!({"a": "ok", "b": [1, true]})));
        assert!(json_contains_nul(&json!({"a": "bad\u{0000}val"})));
        assert!(json_contains_nul(&json!({"bad\u{0000}key": "ok"})));
    }
}
