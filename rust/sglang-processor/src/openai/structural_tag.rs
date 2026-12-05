//! xgrammar's structural-tag formats (`xgrammar/structural_tag.py`), each as
//! `StructuralTag.model_dump(by_alias=True)` dumps it under the xgrammar that
//! `python/pyproject.toml` pins (0.2.9): every field, defaults included, in
//! declaration order. An xgrammar bump that adds a field changes it here.
//! Also the `tool_choice` the models' tags are built for, and SGLang's pass
//! over a built tag.

use serde_json::{Value, json};

/// The `tool_choice` a model's `get_structural_tag` holds the output to:
/// `"auto"` over strict tools, `"required"`, or one named tool.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum TagChoice<'a> {
    Auto,
    Required,
    Named(&'a str),
}

/// `StructuralTag`.
pub(super) fn structural_tag(format: Value) -> Value {
    json!({"type": "structural_tag", "format": format})
}

/// `ConstStringFormat`.
pub(super) fn const_string(value: &str) -> Value {
    json!({"type": "const_string", "value": value})
}

/// `RegexFormat`.
pub(super) fn regex(pattern: &str) -> Value {
    json!({"type": "regex", "pattern": pattern})
}

/// `AnyTextFormat`, unbounded.
pub(super) fn any_text(excludes: &[&str]) -> Value {
    json!({"type": "any_text", "excludes": excludes, "max_tokens": null, "max_chars": null})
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

/// `TokenFormat`.
pub(super) fn token(token: &str) -> Value {
    json!({"type": "token", "token": token})
}

/// `ExcludeTokenFormat` excluding nothing.
pub(super) fn exclude_token() -> Value {
    json!({"type": "exclude_token", "exclude_tokens": []})
}

/// `AnyTokensFormat`, unbounded and excluding nothing.
pub(super) fn any_tokens() -> Value {
    json!({"type": "any_tokens", "exclude_tokens": [], "max_tokens": null})
}

/// `SequenceFormat`.
pub(super) fn sequence(elements: Vec<Value>) -> Value {
    json!({"type": "sequence", "elements": elements})
}

/// `OrFormat`.
pub(super) fn or(elements: Vec<Value>) -> Value {
    json!({"type": "or", "elements": elements})
}

/// `TagFormat`; `end` is a string or a [`token`].
pub(super) fn tag(begin: &str, content: Value, end: impl Into<Value>) -> Value {
    json!({"type": "tag", "begin": begin, "content": content, "end": end.into()})
}

/// `OptionalFormat`.
pub(super) fn optional(content: Value) -> Value {
    json!({"type": "optional", "content": content})
}

/// `StarFormat`.
pub(super) fn star(content: Value) -> Value {
    json!({"type": "star", "content": content})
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

/// `strip_structural_tag_excludes`: `tag` without `tokens` in the `excludes`
/// of any format it nests; a JSON schema it holds is left as it is.
pub(super) fn strip_excludes(tag: &mut Value, tokens: &[&str]) {
    match tag {
        Value::Array(items) => items
            .iter_mut()
            .for_each(|item| strip_excludes(item, tokens)),
        Value::Object(format) => {
            if let Some(Value::Array(excludes)) = format.get_mut("excludes") {
                excludes.retain(|exclude| !tokens.iter().any(|token| exclude == token));
            }
            for key in ["format", "content", "tags", "elements"] {
                if let Some(nested) = format.get_mut(key) {
                    strip_excludes(nested, tokens);
                }
            }
        }
        _ => {}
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
                token("</a>"),
            )],
            false,
            true,
            &["x"],
        ));
        assert_eq!(
            python_json(&triggered, true),
            r#"{"type": "structural_tag", "format": {"type": "triggered_tags", "triggers": ["<a>"], "tags": [{"type": "tag", "begin": "<a>", "content": {"type": "json_schema", "json_schema": {"type": "number"}, "style": "json", "any_order": false, "max_whitespace_cnt": null, "excludes": []}, "end": {"type": "token", "token": "</a>"}}], "at_least_one": false, "stop_after_first": true, "excludes": ["x"]}}"#
        );
        let separated = structural_tag(sequence(vec![
            any_text(&[]),
            tags_with_separator(vec![tag("b", any_tokens(), "e")], ",", true),
        ]));
        assert_eq!(
            python_json(&separated, true),
            r#"{"type": "structural_tag", "format": {"type": "sequence", "elements": [{"type": "any_text", "excludes": [], "max_tokens": null, "max_chars": null}, {"type": "tags_with_separator", "tags": [{"type": "tag", "begin": "b", "content": {"type": "any_tokens", "exclude_tokens": [], "max_tokens": null}, "end": "e"}], "separator": ",", "at_least_one": true, "stop_after_first": false}]}}"#
        );
    }
}
