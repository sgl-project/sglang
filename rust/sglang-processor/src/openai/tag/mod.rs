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
    json!({
        "type": "json_schema",
        "json_schema": schema,
        "style": style,
        "any_order": false,
        "max_whitespace_cnt": null,
        "excludes": [],
    })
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
}
