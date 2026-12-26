//! xgrammar's structural-tag formats (`xgrammar/structural_tag.py`), each as
//! `StructuralTag.model_dump(by_alias=True)` dumps it under the xgrammar that
//! `python/pyproject.toml` pins (0.2.9): every field, defaults included, in
//! declaration order. An xgrammar bump that adds a field changes it here.

use serde_json::{Value, json};

pub(super) mod deepseek;
pub(super) mod kimi_k3;

/// `StructuralTag`.
pub(super) fn structural_tag(format: Value) -> Value {
    json!({"type": "structural_tag", "format": format})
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

/// `SequenceFormat`.
pub(super) fn sequence(elements: Vec<Value>) -> Value {
    json!({"type": "sequence", "elements": elements})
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
    }
}
