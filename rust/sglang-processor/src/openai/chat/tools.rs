//! The request's tools as `serving_chat.py` reads them: its `tool_choice`,
//! the tool definitions the lowered path serves, and the structural tag the
//! tool parser holds the output to.

use serde_json::{Map, Value};

use crate::openai::Unsupported;
use crate::openai::kimi_k3_tag::{
    ForcedChoice, auto_tool_call_tag, forced_tool_call_tag, none_tool_call_tag,
};
use crate::openai::request::ResponseFormat;
use crate::py::{pydantic_bool, python_json};
use crate::schema_defs::hoist_json_schema_defs;

/// A request's `tool_choice`, among the values the lowered path serves.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum ToolChoice {
    Auto,
    None,
    Required,
    /// `{"type": "function", "function": {"name": ...}}`.
    Named(String),
}

impl ToolChoice {
    /// The choice as Pydantic reads it; `None` for a value it types otherwise
    /// or rejects, which the engine's OpenAI layer answers.
    fn parse(raw: &Map<String, Value>) -> Option<Self> {
        match raw.get("tool_choice") {
            None | Some(Value::Null) => Some(Self::Auto),
            Some(Value::String(choice)) => match choice.as_str() {
                "auto" => Some(Self::Auto),
                "none" => Some(Self::None),
                "required" => Some(Self::Required),
                _ => None,
            },
            Some(Value::Object(choice)) if choice.get("type").is_none_or(|t| t == "function") => {
                let name = choice.get("function")?.get("name")?.as_str()?;
                Some(Self::Named(name.to_owned()))
            }
            Some(_) => None,
        }
    }

    /// `"required"` or a named tool: the output must call a tool.
    fn forced(&self) -> Option<ForcedChoice<'_>> {
        match self {
            Self::Required => Some(ForcedChoice::Required),
            Self::Named(name) => Some(ForcedChoice::Named(name)),
            Self::Auto | Self::None => None,
        }
    }
}

/// The `tool_choice` of a request that declares tools, or `None` without any.
/// `ToolChoice::None` turns the tools off for parsing and the prompt, but K3
/// still constrains its output.
///
/// `auto` over non-strict tools adds no constraint beyond the tool parser's.
/// A choice that forces a call is served only with `forced_tag`, for a tool
/// parser whose structural tag for it this layer builds; for the others it
/// depends on the engine's own grammars.
pub(super) fn request_tools(
    raw: &Map<String, Value>,
    forced_tag: bool,
) -> Result<Option<ToolChoice>, Unsupported> {
    let choice = ToolChoice::parse(raw)
        .filter(|choice| forced_tag || choice.forced().is_none())
        .ok_or(Unsupported("tool_choice"))?;
    let tools = match raw.get("tools") {
        // `_validate_request`: a forced choice needs a tool to call.
        None | Some(Value::Null) if choice.forced().is_some() => {
            return Err(Unsupported("invalid_request"));
        }
        None | Some(Value::Null) => return Ok(None),
        Some(Value::Array(tools)) => tools,
        Some(_) => return Err(Unsupported("invalid_request")),
    };
    let mut names = Vec::with_capacity(tools.len());
    for tool in tools {
        let function = &tool["function"];
        let well_formed = tool.get("type").is_none_or(Value::is_string)
            // A deferred tool lowers: every renderer dumps the flag as
            // `Tool._propagate_defer_loading` leaves it, and the templates that
            // read it (GLM-5.3's) hide the tool as Python's do. A value pydantic
            // would refuse goes to the engine for its 400.
            && is_pydantic_flag(tool.get("defer_loading"))
            && is_pydantic_flag(function.get("defer_loading"))
            && function.get("strict").is_none_or(|s| s == false)
            && function
                .get("description")
                .is_none_or(|d| d.is_string() || d.is_null())
            && (function["parameters"].is_null() || schema_is_standard(&function["parameters"]));
        let (true, Some(name)) = (well_formed, function["name"].as_str()) else {
            return Err(Unsupported("tool_definition"));
        };
        names.push(name);
    }
    // `_validate_request`: a forced choice needs a tool to call, and a named
    // one a tool of its name.
    match choice.forced() {
        Some(_) if tools.is_empty() => return Err(Unsupported("invalid_request")),
        Some(ForcedChoice::Named(name)) if !names.contains(&name) => {
            return Err(Unsupported("invalid_request"));
        }
        _ => {}
    }
    Ok((!tools.is_empty()).then_some(choice))
}

/// The request's tool definitions as `_validate_request` leaves them for the
/// tool parser and its tags: each schema with its buried `$defs` hoisted. A
/// schema whose hoist only Python can tell goes to the engine.
pub(super) fn hoisted_definitions(tools: &[Value]) -> Result<Vec<Value>, Unsupported> {
    tools
        .iter()
        .map(|tool| {
            let mut tool = tool.clone();
            if let Some(parameters) = tool
                .get_mut("function")
                .and_then(|function| function.get_mut("parameters"))
            {
                hoist_json_schema_defs(parameters).map_err(|_| Unsupported("tool_definition"))?;
            }
            Ok(tool)
        })
        .collect()
}

/// `ToolCallConstraint`, as the structural tag every tool parser here
/// constrains by, and whether it forces a call (`to_sampling_params`'
/// `forces_tool_call`).
#[derive(Debug)]
pub(super) struct ToolCallConstraint {
    tag: Value,
    forces_call: bool,
}

/// `_process_messages`' tool-call constraint for the request's tool parser
/// over its `tools` (request tool definitions): the parser's structural tag
/// (`get_structure_constraint`) without the reasoning parser's
/// `think_tokens`, or for K3's tool parser on its encoder, a response-only
/// tag under `tool_choice: "none"`.
pub(super) fn tool_call_constraint(
    tool_parser: &str,
    choice: &ToolChoice,
    tools: &[Value],
    parallel_tool_calls: bool,
    think_tokens: &[&str],
    kimi_k3_encoding: bool,
) -> Result<Option<ToolCallConstraint>, Unsupported> {
    let forced = |choice| {
        forced_tool_call_tag(tools, choice, parallel_tool_calls)
            .map(Some)
            .ok_or(Unsupported("invalid_request"))
    };
    let tag = match (tool_parser, choice) {
        ("kimi_k3", ToolChoice::Auto) => {
            auto_tool_call_tag(tools, parallel_tool_calls, think_tokens)?
        }
        ("kimi_k3", ToolChoice::Required) => forced(ForcedChoice::Required)?,
        ("kimi_k3", ToolChoice::Named(name)) => forced(ForcedChoice::Named(name))?,
        // The K3 prompt still lists the tools, so the output is held to a
        // nonempty response with no tools section.
        ("kimi_k3", ToolChoice::None) if kimi_k3_encoding => Some(none_tool_call_tag()),
        _ => None,
    };
    Ok(tag.map(|tag| ToolCallConstraint {
        tag,
        forces_call: choice.forced().is_some(),
    }))
}

impl ToolCallConstraint {
    /// `to_sampling_params`: a forced call leaves no content for a JSON
    /// `response_format` to shape, so where the renderer states the format in
    /// the prompt, the call's tag replaces the format's grammar.
    pub(super) fn drops_response_format(
        &self,
        format: &ResponseFormat,
        renderer_handles_response_format: bool,
    ) -> bool {
        self.forces_call && renderer_handles_response_format && format.is_json()
    }

    /// `to_sampling_params`: the tag, unless the request's own `regex`,
    /// `ebnf` or `json_schema` already constrains the output, which Python
    /// tests by truthiness. A forced call cannot give way to them, so Python
    /// refuses the request; any other tag does, with a warning.
    pub(super) fn structural_tag(
        &self,
        output_constraints: [&Option<String>; 3],
    ) -> Result<Option<String>, Unsupported> {
        let constrained = output_constraints
            .iter()
            .any(|constraint| constraint.as_deref().is_some_and(|c| !c.is_empty()));
        match (constrained, self.forces_call) {
            (false, _) => Ok(Some(python_json(&self.tag, true))),
            (true, true) => Err(Unsupported("invalid_request")),
            (true, false) => Ok(None),
        }
    }
}

const SCHEMA_TYPES: &[&str] = &[
    "string", "number", "integer", "boolean", "object", "array", "null",
];

/// Whether `value` is an unset `Optional[bool]` or one pydantic's lax `bool`
/// accepts.
fn is_pydantic_flag(value: Option<&Value>) -> bool {
    value.is_none_or(|value| value.is_null() || pydantic_bool(value).is_ok())
}

/// A schema `normalize_json_schema_types` leaves as is and `check_schema`
/// accepts, judged on the keywords tool schemas use.
fn schema_is_standard(schema: &Value) -> bool {
    let Value::Object(map) = schema else {
        return schema.is_boolean();
    };
    let schemas = |v: &Value| {
        v.as_object()
            .is_some_and(|m| m.values().all(schema_is_standard))
    };
    let schema_list = |v: &Value| {
        v.as_array()
            .is_some_and(|l| !l.is_empty() && l.iter().all(schema_is_standard))
    };
    let unique_strings = |v: &Value, allowed: Option<&[&str]>| {
        v.as_array().is_some_and(|l| {
            let set: std::collections::HashSet<_> = l.iter().filter_map(Value::as_str).collect();
            set.len() == l.len() && allowed.is_none_or(|a| set.iter().all(|t| a.contains(t)))
        })
    };
    map.iter().all(|(key, value)| match key.as_str() {
        "type" => match value {
            Value::String(t) => SCHEMA_TYPES.contains(&t.as_str()),
            types => {
                !types.as_array().is_some_and(Vec::is_empty)
                    && unique_strings(types, Some(SCHEMA_TYPES))
            }
        },
        "properties" | "$defs" | "definitions" => schemas(value),
        "items" | "additionalProperties" | "not" | "contains" | "contentSchema" => {
            schema_is_standard(value)
        }
        "anyOf" | "oneOf" | "allOf" | "prefixItems" => schema_list(value),
        "required" => unique_strings(value, None),
        "enum" | "examples" => value.is_array(),
        "description" | "title" | "format" | "$ref" | "$comment" | "$schema" | "$id"
        | "$anchor" | "$dynamicRef" | "$dynamicAnchor" | "contentEncoding" | "contentMediaType" => {
            value.is_string()
        }
        "minimum" | "maximum" | "exclusiveMinimum" | "exclusiveMaximum" => value.is_number(),
        "multipleOf" => value.as_f64().is_some_and(|m| m > 0.0),
        "minLength" | "maxLength" | "minItems" | "maxItems" | "minProperties" | "maxProperties"
        | "minContains" | "maxContains" => value.is_u64(),
        "uniqueItems" | "readOnly" | "writeOnly" | "deprecated" => value.is_boolean(),
        "dependentRequired" => value
            .as_object()
            .is_some_and(|m| m.values().all(|names| unique_strings(names, None))),
        // Python `re` and Rust `regex` accept different patterns; normalization
        // also walks the remaining keywords, which tool schemas rarely use.
        "pattern"
        | "patternProperties"
        | "dependentSchemas"
        | "dependencies"
        | "if"
        | "then"
        | "else"
        | "propertyNames"
        | "unevaluatedItems"
        | "unevaluatedProperties" => false,
        // Metaschema keywords, which `check_schema` constrains and tool
        // schemas have no use for.
        "$vocabulary" | "$recursiveAnchor" | "$recursiveRef" => false,
        // The Draft 2020-12 vocabularies leave the rest unconstrained: `const`,
        // `default`, and keywords outside them.
        _ => true,
    })
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;
    use crate::openai::{ChatModel, OpenAiHeaders, OpenAiSettings, lower_chat};

    /// Claude Code's deferred tools (`defer_loading: true`, on the tool as the
    /// Anthropic conversion puts it or on the function) lower with the rest,
    /// so a request that declares one still takes the token path; a flag
    /// pydantic refuses goes to the engine.
    #[test]
    fn deferred_tools_lower() {
        let with = |tool: Value| {
            let raw = json!({"tools": [
                {"type": "function", "function": {"name": "Read", "parameters": {"type": "object"}}},
                tool,
            ]});
            request_tools(raw.as_object().unwrap(), true)
        };
        let placeholder = |defer: Value| {
            json!({"type": "function", "defer_loading": defer, "function": {
                "name": "DeferredToolPlaceholder",
                "description": "Reserved placeholder that keeps deferred tool loading active; never call this tool.",
                "parameters": {"type": "object", "properties": {}}}})
        };
        let auto = Ok(Some(ToolChoice::Auto));
        for defer in [
            json!(true),
            json!(false),
            json!(null),
            json!(1),
            json!("no"),
        ] {
            assert_eq!(with(placeholder(defer.clone())), auto, "{defer}");
        }
        let on_function = json!({"type": "function", "function": {
            "name": "DeferredToolPlaceholder", "defer_loading": true, "parameters": {"type": "object"}}});
        assert_eq!(with(on_function), auto);
        for defer in [json!(2), json!("maybe"), json!([true]), json!({})] {
            assert_eq!(
                with(placeholder(defer.clone())),
                Err(Unsupported("tool_definition")),
                "{defer}"
            );
        }
    }

    /// Schemas `check_schema` refuses go to the engine, as `tool_definition`;
    /// those `hoist_json_schema_defs` rewrites lower.
    #[test]
    fn tool_schemas_python_refuses_go_to_the_engine() {
        let tools = |parameters: &Value| {
            let function = json!({"name": "f", "parameters": parameters});
            let raw = json!({"tools": [{"type": "function", "function": function}]});
            request_tools(raw.as_object().unwrap(), true)
        };
        let string = json!({"type": "string"});
        for parameters in [
            json!({"type": "object", "properties": {"x": {"$ref": "#/$defs/S"}},
                "$defs": {"S": string}}),
            json!({"type": "object", "properties": {"x": {"$defs": {"S": string},
                "$ref": "#/$defs/S"}}, "$defs": {}}),
            json!({"type": "object", "properties": {"$defs": {"type": "object"}}}),
            json!({"type": "object", "default": {"$defs": {"S": string}}}),
            json!({"type": "object", "dependentRequired": {"x": ["y", "z"]}}),
            json!({"type": "object", "const": {}, "x-order": 1}),
            // Hoisted to the root by Python.
            json!({"type": "object", "properties": {"x": {"$defs": {"A": string},
                "$ref": "#/$defs/A"}}, "required": ["x"]}),
            json!({"anyOf": [{"definitions": {"A": string}}, {"$ref": "#/definitions/A"}]}),
            json!({"type": "object", "properties": {"x": {"$ref": "#/$defs/T"}},
                "definitions": {"S": {"$defs": {"T": string}}}}),
            // Left as is by Python, which hoists only what a reference reaches.
            json!({"type": "object", "properties": {"x": {"$defs": {"A": string}}}}),
        ] {
            assert_eq!(
                tools(&parameters),
                Ok(Some(ToolChoice::Auto)),
                "{parameters}"
            );
        }
        for parameters in [
            // `check_schema`: `dependentRequired` lists unique names, and
            // `$vocabulary` is an object.
            json!({"type": "object", "dependentRequired": {"x": ["y", "y"]}}),
            json!({"type": "object", "$vocabulary": false}),
        ] {
            assert_eq!(
                tools(&parameters),
                Err(Unsupported("tool_definition")),
                "{parameters}"
            );
        }
    }

    /// The tool parser and its tags read each schema as `hoist_json_schema_defs`
    /// leaves it; one whose hoist only Python can tell goes to the engine.
    #[test]
    fn tool_definitions_hoist_buried_defs() {
        let tool = |parameters: Value| json!({"type": "function", "function": {"name": "f", "parameters": parameters}});
        let string = json!({"type": "string"});
        let buried = json!({"type": "object", "properties": {"x": {"$defs": {"A": string},
            "$ref": "#/$defs/A"}}, "required": ["x"]});
        let hoisted = json!({"type": "object", "properties": {"x": {"$defs": {"A": string},
            "$ref": "#/$defs/A"}}, "required": ["x"], "$defs": {"A": string}});
        let plain = json!({"type": "function", "function": {"name": "g"}});
        assert_eq!(
            hoisted_definitions(&[tool(buried), plain.clone()])
                .map(|tools| Value::Array(tools).to_string()),
            Ok(json!([tool(hoisted), plain]).to_string())
        );
        let unicode_index = json!({"anyOf": [string], "items": {"$ref": "#/anyOf/\u{0663}"}});
        assert_eq!(
            hoisted_definitions(&[tool(unicode_index)]),
            Err(Unsupported("tool_definition"))
        );
    }

    /// `to_sampling_params` under a forced K3 call: a JSON `response_format`
    /// that K3's renderer states in the prompt gives way to the call's tag;
    /// any other output constraint Python refuses with a 400, as it does a
    /// JSON format that a plain chat template never shows. An empty one is
    /// unset.
    #[test]
    fn forced_kimi_k3_call_under_output_constraints() {
        let settings = OpenAiSettings {
            reasoning_parser: Some("kimi_k3".into()),
            tool_call_parser: Some("kimi_k3".into()),
            tool_strict_level: Some(0),
            ..OpenAiSettings::default()
        };
        let lower = |encoding: Option<&str>, constraints: Value| {
            let model = ChatModel {
                chat_encoding_spec: encoding.map(str::to_owned),
                ..ChatModel::default()
            };
            let mut body = json!({
                "model": "m",
                "messages": [{"role": "user", "content": "weather?"}],
                "tools": [{"type": "function", "function": {"name": "get_weather"}}],
                "tool_choice": {"type": "function", "function": {"name": "get_weather"}},
            });
            body.as_object_mut()
                .unwrap()
                .extend(constraints.as_object().unwrap().clone());
            let (generate, _) = lower_chat(
                &serde_json::to_vec(&body).unwrap(),
                &OpenAiHeaders::default(),
                &settings,
                &model,
                |_: &Value| Some(vec![1]),
                None,
            )?;
            let sampling = serde_json::to_value(&generate).unwrap()["sampling_params"].clone();
            Ok((
                sampling["structural_tag"].is_string(),
                sampling["json_schema"].clone(),
            ))
        };
        let json_object = json!({"type": "json_object"});
        let json_schema = |strict: bool| {
            json!({"type": "json_schema", "json_schema": {
                "name": "a", "strict": strict, "schema": {"type": "object"}}})
        };
        for format in [json_object.clone(), json_schema(true), json_schema(false)] {
            assert_eq!(
                lower(Some("kimi_k3"), json!({"response_format": format})),
                Ok((true, Value::Null)),
                "{format}"
            );
        }
        assert_eq!(
            lower(Some("kimi_k3"), json!({"regex": "", "ebnf": ""})),
            Ok((true, Value::Null))
        );
        let refused = Err(Unsupported("invalid_request"));
        for constraints in [
            json!({"regex": "[a-z]+"}),
            json!({"ebnf": "root ::= \"a\""}),
            json!({"response_format": json_object, "regex": "[a-z]+"}),
        ] {
            assert_eq!(
                lower(Some("kimi_k3"), constraints.clone()),
                refused,
                "{constraints}"
            );
        }
        assert_eq!(
            lower(None, json!({"response_format": json_object})),
            refused
        );
    }
}
