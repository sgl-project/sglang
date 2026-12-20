//! xgrammar's structural-tag formats (`xgrammar/structural_tag.py`), each as
//! `StructuralTag.model_dump(by_alias=True)` dumps it under the xgrammar that
//! `python/pyproject.toml` pins (0.2.9): every field, defaults included, in
//! declaration order. An xgrammar bump that adds a field changes it here. The
//! submodules build model tags over these formats and the helpers below.

use serde_json::{Value, json};

use crate::openai::Unsupported;

pub(super) mod deepseek;
pub(super) mod kimi_k3;
pub(super) mod qwen3_coder;

/// The calls a model tag allows.
pub(in crate::openai) enum Calls<'a> {
    Required,
    Named(&'a str),
    Auto,
}

/// `(name, parameters, strict)` of a declared tool.
pub(in crate::openai) type Function<'a> = (&'a str, &'a Value, Option<bool>);

/// The arguments schema of a call in a model tag, as `_get_function_parameters`
/// gives it: any arguments for a tool that is explicitly not strict or has no
/// parameters.
///
/// # Errors
/// What this port does not reproduce: parameters that are no object, which make
/// xgrammar read the tool as a builtin, and `$ref`s into the root structure,
/// which `localize_root_refs` rewrites.
fn function_parameters(parameters: &Value, strict: Option<bool>) -> Result<Value, Unsupported> {
    match parameters {
        _ if strict == Some(false) => Ok(Value::Bool(true)),
        Value::Null => Ok(Value::Bool(true)),
        Value::Object(_) if !has_root_structure_ref(parameters) => Ok(parameters.clone()),
        _ => Err(Unsupported("tool_definition")),
    }
}

/// `is_root_structure_ref` anywhere in `schema`.
fn has_root_structure_ref(schema: &Value) -> bool {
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

/// `strip_structural_tag_excludes`: `tokens` removed from every free-text
/// `excludes` list in the tag, as `serving_chat` does for the reasoning
/// parser's think tokens.
pub(in crate::openai) fn strip_excludes(tag: &mut Value, tokens: &[&str]) {
    match tag {
        Value::Array(items) => {
            for item in items {
                strip_excludes(item, tokens);
            }
        }
        Value::Object(node) => {
            if let Some(Value::Array(excludes)) = node.get_mut("excludes") {
                excludes.retain(|token| !token.as_str().is_some_and(|t| tokens.contains(&t)));
            }
            for key in ["format", "content", "tags", "elements"] {
                if let Some(child) = node.get_mut(key) {
                    strip_excludes(child, tokens);
                }
            }
        }
        _ => {}
    }
}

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

    /// `strip_structural_tag_excludes` walks a tag's `format`, `content`,
    /// `tags` and `elements`, and never the schemas it embeds.
    #[test]
    fn stripping_drops_only_the_tokens_from_excludes() {
        let schema = json!({"excludes": ["<think>"]});
        let call = tag("<a>", json_schema(schema.clone(), "json"), "</a>");
        let calls = triggered_tags(&["<a>"], vec![call], false, false, &["<think>", "x"]);
        let mut stripped = structural_tag(sequence(vec![calls]));
        strip_excludes(&mut stripped, &["<think>", "</think>"]);
        let calls = &stripped["format"]["elements"][0];
        assert_eq!(calls["excludes"], json!(["x"]));
        assert_eq!(calls["tags"][0]["content"]["json_schema"], schema);
    }
}
