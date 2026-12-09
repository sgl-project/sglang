//! A request's tools and `tool_choice` as `serving_chat` reads them, and the
//! tool-call constraint `_process_messages` holds the output to: a tool
//! parser's structural tag, or without a parser the JSON schema
//! `get_json_schema_constraint` builds for a forced call.

use serde::de::{DeserializeOwned, Error as _};
use serde::{Deserialize, Deserializer};
use serde_json::{Map, Value, json};

use sglang_api_types::api::v1::SamplingParams;

use super::{Unsupported, schema_is_standard};
use crate::openai::kimi_k3_tag::{self, none_tool_call_tag};
use crate::openai::qwen3_coder_tag;
use crate::openai::request::ResponseFormat;
use crate::openai::structural_tag::{TagChoice, strip_excludes};
use crate::py::{pydantic_bool, python_json};
use crate::schema_defs::hoist_json_schema_defs;

const DEFINITION_KEYS: [&str; 2] = ["$defs", "definitions"];

#[derive(Debug, Deserialize)]
struct Tool {
    #[allow(dead_code)]
    #[serde(rename = "type", default = "function_type")]
    kind: String,
    #[serde(deserialize_with = "from_object")]
    function: Function,
    /// Read only to refuse what pydantic would: every renderer dumps a deferred
    /// tool as `Tool._propagate_defer_loading` leaves it, and the templates
    /// that read the flag hide the tool as Python's do.
    #[allow(dead_code)]
    #[serde(default, deserialize_with = "lax_bool")]
    defer_loading: Option<bool>,
}

#[derive(Debug, Deserialize)]
struct Function {
    name: String,
    #[allow(dead_code)]
    description: Option<String>,
    #[serde(default)]
    parameters: Value,
    #[serde(default, deserialize_with = "lax_bool")]
    strict: Option<bool>,
    #[allow(dead_code)]
    #[serde(default, deserialize_with = "lax_bool")]
    defer_loading: Option<bool>,
}

/// An `Optional[bool]` as pydantic's lax mode reads it.
fn lax_bool<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Option<bool>, D::Error> {
    match Option::<Value>::deserialize(deserializer)? {
        None | Some(Value::Null) => Ok(None),
        Some(value) => pydantic_bool(&value).map(Some).map_err(D::Error::custom),
    }
}

fn function_type() -> String {
    "function".into()
}

/// Pydantic rejects the arrays serde would read positionally into a struct.
fn from_object<'de, D: Deserializer<'de>, T: DeserializeOwned>(
    deserializer: D,
) -> Result<T, D::Error> {
    let object = Map::deserialize(deserializer)?;
    serde_json::from_value(Value::Object(object)).map_err(D::Error::custom)
}

impl Tool {
    fn parse(tool: &Value) -> Option<Self> {
        tool.as_object()?;
        serde_json::from_value(tool.clone()).ok()
    }

    fn reproduced(&self) -> bool {
        let parameters = &self.function.parameters;
        parameters.is_null() || schema_is_standard(parameters)
    }

    fn is_named(&self, name: &str) -> bool {
        self.function.name == name
    }

    fn call_schema(&self) -> Value {
        let parameters = match &self.function.parameters {
            parameters if is_python_truthy(parameters) => parameters.clone(),
            _ => json!({"type": "object", "properties": {}}),
        };
        json!({
            "properties": {
                "name": {"type": "string", "enum": [self.function.name]},
                "parameters": parameters,
            },
            "required": ["name", "parameters"],
        })
    }

    fn definitions(&self, key: &str) -> Option<&Map<String, Value>> {
        self.function.parameters.get(key)?.as_object()
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum ToolChoice {
    Auto,
    None,
    Required,
    Named(String),
}

impl ToolChoice {
    /// A missing or null choice is `auto`.
    fn parse(choice: Option<&Value>) -> Result<Self, Unsupported> {
        match choice {
            None | Some(Value::Null) => Ok(Self::Auto),
            Some(Value::String(choice)) => match choice.as_str() {
                "auto" => Ok(Self::Auto),
                "none" => Ok(Self::None),
                "required" => Ok(Self::Required),
                _ => Err(Unsupported("tool_choice")),
            },
            Some(named) => Self::named(named).ok_or(Unsupported("tool_choice")),
        }
    }

    fn named(choice: &Value) -> Option<Self> {
        #[derive(Deserialize)]
        struct Named {
            #[serde(rename = "type", default = "function_type")]
            kind: String,
            #[serde(deserialize_with = "from_object")]
            function: NamedFunction,
        }
        #[derive(Deserialize)]
        struct NamedFunction {
            name: String,
        }
        choice.as_object()?;
        let named: Named = serde_json::from_value(choice.clone()).ok()?;
        (named.kind == "function").then_some(Self::Named(named.function.name))
    }

    /// `"required"` or a named tool: the output must call a tool.
    pub(super) fn forces_call(&self) -> bool {
        matches!(self, Self::Required | Self::Named(_))
    }

    /// The choice a parser's structural tag holds the output to; `None` for
    /// `"none"`.
    fn tag_choice(&self) -> Option<TagChoice<'_>> {
        match self {
            Self::Auto => Some(TagChoice::Auto),
            Self::Required => Some(TagChoice::Required),
            Self::Named(name) => Some(TagChoice::Named(name)),
            Self::None => None,
        }
    }

    fn validate(&self, tools: &[Tool]) -> Result<(), Unsupported> {
        let callable = match self {
            Self::Required => !tools.is_empty(),
            Self::Named(name) => tools.iter().any(|tool| tool.is_named(name)),
            Self::Auto | Self::None => true,
        };
        callable.then_some(()).ok_or(Unsupported("invalid_request"))
    }
}

pub(super) struct RequestTools {
    pub(super) choice: ToolChoice,
    tools: Vec<Tool>,
    /// The request's tool definitions as `_validate_request` leaves them
    /// (`hoist_json_schema_defs`), for the tool parser and its tags.
    definitions: Vec<Value>,
}

impl RequestTools {
    /// `None` when the request declares no tools. `tool_choice: "none"` keeps
    /// them: they stay out of parsing, but a chat encoding may still constrain
    /// the output by them.
    pub(super) fn parse(raw: &Map<String, Value>) -> Result<Option<Self>, Unsupported> {
        let choice = ToolChoice::parse(raw.get("tool_choice"))?;
        let tools: Vec<Tool> = match raw.get("tools") {
            None | Some(Value::Null) => Vec::new(),
            Some(Value::Array(tools)) => tools
                .iter()
                .map(Tool::parse)
                .collect::<Option<_>>()
                .ok_or(Unsupported("tool_definition"))?,
            Some(_) => return Err(Unsupported("invalid_request")),
        };
        choice.validate(&tools)?;
        if !tools.iter().all(Tool::reproduced) {
            return Err(Unsupported("tool_definition"));
        }
        if tools.is_empty() {
            return Ok(None);
        }
        let definitions = hoisted_definitions(raw["tools"].as_array().expect("parsed above"))?;
        // `_validate_request` hoists before anything reads the schemas.
        let tools = definitions
            .iter()
            .map(Tool::parse)
            .collect::<Option<_>>()
            .ok_or(Unsupported("tool_definition"))?;
        Ok(Some(Self {
            choice,
            tools,
            definitions,
        }))
    }

    /// The tool definitions the tool parser and its tags read.
    pub(super) fn definitions(&self) -> &[Value] {
        &self.definitions
    }

    /// Whether the model may call the tools, i.e. `tool_choice` is not `none`.
    pub(super) fn callable(&self) -> bool {
        self.choice != ToolChoice::None
    }

    pub(super) fn strict(&self) -> bool {
        self.tools
            .iter()
            .any(|tool| tool.function.strict == Some(true))
    }

    pub(super) fn json_schema_constraint(
        &self,
        parallel_tool_calls: bool,
    ) -> Result<Option<Value>, Unsupported> {
        let (items, chosen, definition_keys): (_, Vec<&Tool>, _) = match &self.choice {
            ToolChoice::Named(name) => {
                let tool = self
                    .tools
                    .iter()
                    .find(|tool| tool.is_named(name))
                    .ok_or(Unsupported("invalid_request"))?;
                (tool.call_schema(), vec![tool], &DEFINITION_KEYS[..])
            }
            ToolChoice::Required => {
                let any_of: Vec<Value> = self.tools.iter().map(Tool::call_schema).collect();
                let items = json!({"type": "object", "anyOf": any_of});
                (items, self.tools.iter().collect(), &DEFINITION_KEYS[..1])
            }
            ToolChoice::Auto | ToolChoice::None => return Ok(None),
        };
        let mut schema = json!({"type": "array", "minItems": 1, "items": items});
        if !parallel_tool_calls {
            schema["maxItems"] = json!(1);
        }
        for key in definition_keys {
            let definitions = merged_definitions(&chosen, key)?;
            if !definitions.is_empty() {
                schema[*key] = Value::Object(definitions);
            }
        }
        Ok(Some(schema))
    }
}

/// The tool parsers whose structural tags this layer builds, so whose forced
/// choices and strict tools lower; under any other parser they depend on the
/// engine's own grammars.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum TagParser {
    KimiK3,
    /// xgrammar's builtin `qwen_3_coder` tag.
    Qwen3Coder,
}

impl TagParser {
    pub(super) fn named(tool_call_parser: &str) -> Option<Self> {
        match tool_call_parser {
            "kimi_k3" => Some(Self::KimiK3),
            "qwen3_coder" => Some(Self::Qwen3Coder),
            _ => None,
        }
    }

    /// `get_structure_constraint`'s tag: for `auto` over non-strict tools the
    /// detector's `get_auto_tool_call_structural_tag`, else its
    /// `get_structural_tag`.
    fn structural_tag(
        self,
        choice: TagChoice<'_>,
        tools: &[Value],
        strict: bool,
        parallel_tool_calls: bool,
    ) -> Result<Option<Value>, Unsupported> {
        match (self, choice) {
            (Self::KimiK3, TagChoice::Auto) if !strict => {
                kimi_k3_tag::auto_tool_call_tag(tools, parallel_tool_calls)
            }
            // The base detector has no auto tag.
            (Self::Qwen3Coder, TagChoice::Auto) if !strict => Ok(None),
            (Self::KimiK3, choice) => {
                kimi_k3_tag::tool_choice_tag(tools, choice, parallel_tool_calls).map(Some)
            }
            (Self::Qwen3Coder, choice) => {
                qwen3_coder_tag::tool_choice_tag(tools, choice, parallel_tool_calls).map(Some)
            }
        }
    }
}

/// The tool parser and request settings a [`ToolCallConstraint`] is built for.
pub(super) struct ConstraintContext<'a> {
    pub tool_parser: Option<&'a str>,
    pub parallel_tool_calls: bool,
    /// `strip_structural_tag_excludes`: the reasoning parser owns these.
    pub think_tokens: &'a [&'a str],
    pub kimi_k3_encoding: bool,
}

/// `ToolCallConstraint`: the constraint `_process_messages` holds tool calls
/// to, and whether it forces one (`to_sampling_params`' `forces_tool_call`).
#[derive(Debug)]
pub(super) struct ToolCallConstraint {
    kind: ConstraintKind,
    value: Value,
    forces_call: bool,
}

#[derive(Debug, Clone, Copy)]
enum ConstraintKind {
    StructuralTag,
    JsonSchema,
}

impl RequestTools {
    /// `_process_messages`' tool-call constraint. Without a tool parser, a
    /// forced call takes `get_json_schema_constraint`'s schema. A parser whose
    /// tags this layer builds holds `auto` to its own auto tag, if it has one, and a forced
    /// call or `auto` over a strict tool to its full tag
    /// (`get_structure_constraint`), without the reasoning parser's think
    /// tokens; on K3's encoder `none` is held to a nonempty response, since
    /// the prompt still lists the tools.
    pub(super) fn constraint(
        &self,
        context: &ConstraintContext<'_>,
    ) -> Result<Option<ToolCallConstraint>, Unsupported> {
        let parallel = context.parallel_tool_calls;
        let Some(tool_parser) = context.tool_parser else {
            let schema = self.json_schema_constraint(parallel)?;
            return Ok(schema.map(|value| self.constrained(ConstraintKind::JsonSchema, value)));
        };
        let Some(parser) = TagParser::named(tool_parser) else {
            return Ok(None);
        };
        let tag = match self.choice.tag_choice() {
            None if parser == TagParser::KimiK3 && context.kimi_k3_encoding => {
                Some(none_tool_call_tag())
            }
            None => None,
            Some(choice) => {
                parser.structural_tag(choice, &self.definitions, self.strict(), parallel)?
            }
        };
        Ok(tag.map(|mut tag| {
            if self.choice != ToolChoice::None {
                // `strip_structural_tag_excludes`: the reasoning parser owns them.
                strip_excludes(&mut tag, context.think_tokens);
            }
            self.constrained(ConstraintKind::StructuralTag, tag)
        }))
    }

    fn constrained(&self, kind: ConstraintKind, value: Value) -> ToolCallConstraint {
        ToolCallConstraint {
            kind,
            value,
            forces_call: self.choice.forces_call(),
        }
    }
}

impl ToolCallConstraint {
    /// `to_sampling_params`: a forced call leaves no content for a JSON
    /// `response_format` to shape, so where the renderer states the format in
    /// the prompt, the call's constraint replaces the format's grammar.
    pub(super) fn drops_response_format(
        &self,
        format: &ResponseFormat,
        renderer_handles_response_format: bool,
    ) -> bool {
        self.forces_call && renderer_handles_response_format && format.is_json()
    }

    /// `to_sampling_params`' merge: the constraint, unless the request's own
    /// `regex`, `ebnf`, `structural_tag` or `json_schema` already constrains
    /// the output, which Python tests by truthiness. A forced call cannot give
    /// way to them, so Python refuses the request (`invalid_request`, which
    /// the engine answers); any other constraint does, with a warning.
    pub(super) fn apply(&self, sampling: &mut SamplingParams) -> Result<(), Unsupported> {
        let constrained = [
            &sampling.regex,
            &sampling.ebnf,
            &sampling.structural_tag,
            &sampling.json_schema,
        ]
        .iter()
        .any(|constraint| constraint.as_deref().is_some_and(|c| !c.is_empty()));
        if constrained {
            return match self.forces_call {
                true => Err(Unsupported("invalid_request")),
                false => Ok(()),
            };
        }
        let value = Some(python_json(&self.value, true));
        match self.kind {
            ConstraintKind::StructuralTag => sampling.structural_tag = value,
            ConstraintKind::JsonSchema => sampling.json_schema = value,
        }
        Ok(())
    }
}

fn merged_definitions(tools: &[&Tool], key: &str) -> Result<Map<String, Value>, Unsupported> {
    let mut merged = Map::new();
    let definitions = tools
        .iter()
        .filter_map(|tool| tool.definitions(key))
        .flatten();
    for (name, definition) in definitions {
        match merged.get(name) {
            Some(existing) if existing != definition => return Err(Unsupported("invalid_request")),
            Some(_) => {}
            None => {
                merged.insert(name.clone(), definition.clone());
            }
        }
    }
    Ok(merged)
}

/// Each tool with its schema's buried `$defs` hoisted, as `_validate_request`
/// leaves it. A schema whose hoist only Python can tell goes to the engine.
fn hoisted_definitions(tools: &[Value]) -> Result<Vec<Value>, Unsupported> {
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

fn is_python_truthy(value: &Value) -> bool {
    match value {
        Value::Null => false,
        Value::Bool(value) => *value,
        Value::Number(number) => number.as_f64() != Some(0.0),
        Value::String(text) => !text.is_empty(),
        Value::Array(items) => !items.is_empty(),
        Value::Object(map) => !map.is_empty(),
    }
}

#[cfg(test)]
mod tests {
    use std::slice;

    use super::*;

    fn tool(name: &str, parameters: Value) -> Value {
        json!({"type": "function", "function": {"name": name, "parameters": parameters}})
    }

    fn request(tools: &[Value], choice: Value) -> Result<Option<RequestTools>, Unsupported> {
        let raw = json!({"tools": tools, "tool_choice": choice});
        RequestTools::parse(raw.as_object().unwrap())
    }

    fn constraint(
        tools: &[Value],
        choice: Value,
        parallel: bool,
    ) -> Result<Option<Value>, Unsupported> {
        request(tools, choice)?
            .unwrap()
            .json_schema_constraint(parallel)
    }

    #[test]
    fn choices_parse_as_pydantic_validates_them() {
        let parse = |choice: Value| ToolChoice::parse(Some(&choice));
        assert_eq!(ToolChoice::parse(None), Ok(ToolChoice::Auto));
        assert_eq!(parse(Value::Null), Ok(ToolChoice::Auto));
        assert_eq!(parse(json!("required")), Ok(ToolChoice::Required));
        assert_eq!(
            parse(json!({"type": "function", "function": {"name": "f"}})),
            Ok(ToolChoice::Named("f".into()))
        );
        assert_eq!(
            parse(json!({"function": {"name": "f"}})),
            Ok(ToolChoice::Named("f".into()))
        );
        for invalid in [
            json!("Required"),
            json!({"type": "custom", "function": {"name": "f"}}),
            json!({"type": null, "function": {"name": "f"}}),
            json!({"function": {}}),
            json!({"function": ["f"]}),
            json!(["function", {"name": "f"}]),
            json!(1),
        ] {
            assert_eq!(
                parse(invalid.clone()),
                Err(Unsupported("tool_choice")),
                "{invalid}"
            );
        }
    }

    /// The fields Pydantic types, and what this port does not reproduce.
    #[test]
    fn tools_parse_as_pydantic_validates_them() {
        let reason = |tool: Value| request(&[tool], json!("auto")).err();
        assert_eq!(reason(tool("f", Value::Null)), None);
        assert_eq!(
            reason(json!({"function": {"name": "f", "strict": true, "description": null}})),
            None
        );
        for invalid in [
            json!({"type": null, "function": {"name": "f"}}),
            json!({"type": 1, "function": {"name": "f"}}),
            json!({"function": {"name": 1}}),
            json!({"function": ["f"]}),
            json!(["function", {"name": "f"}]),
            json!({"function": {"name": "f", "strict": "maybe"}}),
            json!({"function": {"name": "f", "description": 1}}),
            json!({"function": {"name": "f"}, "defer_loading": 2}),
            json!({"function": {"name": "f", "defer_loading": "maybe"}}),
            json!({"function": {"name": "f", "defer_loading": [true]}}),
            json!({"function": {"name": "f", "parameters": {"type": "varchar"}}}),
        ] {
            assert_eq!(
                reason(invalid.clone()),
                Some(Unsupported("tool_definition")),
                "{invalid}"
            );
        }
    }

    #[test]
    fn a_forced_call_needs_a_declared_tool() {
        let tools = [tool("f", Value::Null)];
        assert!(request(&tools, json!("required")).is_ok());
        assert_eq!(
            request(&[], json!("required")).err(),
            Some(Unsupported("invalid_request"))
        );
        let named = |name: &str| json!({"type": "function", "function": {"name": name}});
        assert!(request(&tools, named("f")).is_ok());
        assert_eq!(
            request(&tools, named("g")).err(),
            Some(Unsupported("invalid_request"))
        );
        assert!(request(&[], json!("auto")).unwrap().is_none());
        assert!(!request(&tools, json!("none")).unwrap().unwrap().callable());
    }

    /// Expected values from `get_json_schema_constraint` in Python.
    #[test]
    fn constraints_match_get_json_schema_constraint() {
        let city = json!({"type": "object", "properties": {"city": {"type": "string"}}});
        let tools = [tool("weather", city.clone()), tool("time", json!({}))];
        assert_eq!(
            constraint(&tools, json!("required"), false).unwrap(),
            Some(
                json!({"type": "array", "minItems": 1, "items": {"type": "object", "anyOf": [
                {"properties": {"name": {"type": "string", "enum": ["weather"]}, "parameters": city},
                    "required": ["name", "parameters"]},
                {"properties": {"name": {"type": "string", "enum": ["time"]},
                    "parameters": {"type": "object", "properties": {}}},
                    "required": ["name", "parameters"]},
            ]}, "maxItems": 1})
            )
        );
        let time = json!({"type": "function", "function": {"name": "time"}});
        assert_eq!(
            constraint(&tools, time, true).unwrap(),
            Some(json!({"type": "array", "minItems": 1, "items": {
                "properties": {"name": {"type": "string", "enum": ["time"]},
                    "parameters": {"type": "object", "properties": {}}},
                "required": ["name", "parameters"]}}))
        );
        assert_eq!(constraint(&tools, json!("auto"), true), Ok(None));
    }

    /// Claude Code's deferred tools (`defer_loading: true`, on the tool as the
    /// Anthropic conversion puts it or on the function) lower with the rest,
    /// whatever flag pydantic's lax `bool` accepts.
    #[test]
    fn deferred_tools_lower() {
        let placeholder = |defer: Value| {
            json!({"type": "function", "defer_loading": defer, "function": {
                "name": "DeferredToolPlaceholder",
                "description": "Reserved placeholder that keeps deferred tool loading active; never call this tool.",
                "parameters": {"type": "object", "properties": {}}}})
        };
        let read = tool("Read", json!({"type": "object"}));
        for defer in [
            json!(true),
            json!(false),
            json!(null),
            json!(1),
            json!(0.0),
            json!("no"),
            json!("TRUE"),
        ] {
            let tools = [read.clone(), placeholder(defer.clone())];
            for choice in [json!("auto"), json!("required")] {
                let parsed = request(&tools, choice).unwrap().unwrap();
                assert_eq!(parsed.tools.len(), 2, "{defer}");
            }
        }
        let on_function = json!({"type": "function", "function": {
            "name": "DeferredToolPlaceholder", "defer_loading": true, "parameters": {"type": "object"}}});
        assert!(request(&[read, on_function], json!("auto")).is_ok());
    }

    /// `get_json_schema_constraint` does not filter deferred tools: a forced
    /// call may name one, and `required` lists it in the `anyOf`.
    #[test]
    fn deferred_tools_stay_in_the_forced_call_schema() {
        let deferred = json!({"type": "function", "defer_loading": true, "function": {
            "name": "Deferred", "parameters": {"type": "object", "properties": {"q": {"type": "string"}}}}});
        let tools = [tool("Read", Value::Null), deferred];
        let required = constraint(&tools, json!("required"), true)
            .unwrap()
            .unwrap();
        let names: Vec<&Value> = required["items"]["anyOf"]
            .as_array()
            .unwrap()
            .iter()
            .map(|call| &call["properties"]["name"]["enum"][0])
            .collect();
        assert_eq!(names, [&json!("Read"), &json!("Deferred")]);
        let named = json!({"type": "function", "function": {"name": "Deferred"}});
        let named = constraint(&tools, named, true).unwrap().unwrap();
        assert_eq!(
            named["items"]["properties"]["name"]["enum"],
            json!(["Deferred"])
        );
    }

    #[test]
    fn falsy_parameters_take_the_empty_object_schema() {
        let empty_object = json!({"type": "object", "properties": {}});
        let city = json!({"type": "object", "properties": {"city": {"type": "string"}}});
        for (tool, parameters) in [
            (json!({"function": {"name": "f"}}), &empty_object),
            (tool("f", Value::Null), &empty_object),
            (tool("f", json!({})), &empty_object),
            (tool("f", json!(false)), &empty_object),
            (tool("f", json!(true)), &json!(true)),
            (tool("f", city.clone()), &city),
        ] {
            let schema = constraint(slice::from_ref(&tool), json!("required"), true)
                .unwrap()
                .unwrap();
            assert_eq!(
                &schema["items"]["anyOf"][0]["properties"]["parameters"], parameters,
                "{tool}"
            );
        }
    }

    #[test]
    fn truthiness_follows_python() {
        for falsy in [
            json!(null),
            json!(false),
            json!(0),
            json!(-0.0),
            json!(""),
            json!([]),
            json!({}),
        ] {
            assert!(!is_python_truthy(&falsy), "{falsy}");
        }
        for truthy in [
            json!(true),
            json!(1),
            json!(0.5),
            json!(" "),
            json!([0]),
            json!({"a": null}),
        ] {
            assert!(is_python_truthy(&truthy), "{truthy}");
        }
    }

    /// A required choice merges only `$defs`; a named one keeps both keys of its tool.
    #[test]
    fn definitions_are_merged_as_python_merges_them() {
        let with_defs = |name: &str, unit: &str| {
            tool(
                name,
                json!({"type": "object", "$defs": {"unit": {"enum": [unit]}},
                    "definitions": {"legacy": {"type": "string"}}}),
            )
        };
        let same = [with_defs("a", "c"), with_defs("b", "c")];
        let required = constraint(&same, json!("required"), true).unwrap().unwrap();
        assert_eq!(required["$defs"], json!({"unit": {"enum": ["c"]}}));
        assert!(required.get("definitions").is_none());
        let named = json!({"type": "function", "function": {"name": "a"}});
        let named = constraint(&same, named, true).unwrap().unwrap();
        assert_eq!(named["definitions"], json!({"legacy": {"type": "string"}}));

        let conflicting = [with_defs("a", "c"), with_defs("b", "f")];
        assert_eq!(
            constraint(&conflicting, json!("required"), true),
            Err(Unsupported("invalid_request"))
        );
    }

    /// The JSON schema of a forced call reads each tool's schema as
    /// `hoist_json_schema_defs` leaves it: buried `$defs` a reference reaches
    /// join the root's.
    #[test]
    fn a_forced_call_reads_hoisted_definitions() {
        let string = json!({"type": "string"});
        let buried = tool(
            "f",
            json!({"type": "object", "properties": {"x": {"$defs": {"A": string},
                "$ref": "#/$defs/A"}}, "required": ["x"]}),
        );
        let required = constraint(slice::from_ref(&buried), json!("required"), true)
            .unwrap()
            .unwrap();
        assert_eq!(required["$defs"], json!({"A": string}));
        let parameters = &required["items"]["anyOf"][0]["properties"]["parameters"];
        assert_eq!(parameters["$defs"], json!({"A": string}));
        let tools = request(&[buried], json!("auto")).unwrap().unwrap();
        assert_eq!(
            tools.definitions()[0]["function"]["parameters"]["$defs"],
            json!({"A": string})
        );
    }

    /// Schemas `check_schema` refuses go to the engine, as `tool_definition`;
    /// those `hoist_json_schema_defs` rewrites lower, and one whose hoist only
    /// Python can tell goes to the engine.
    #[test]
    fn tool_schemas_python_refuses_go_to_the_engine() {
        let tools = |parameters: &Value| {
            request(&[tool("f", parameters.clone())], json!("auto")).map(|tools| tools.is_some())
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
            assert_eq!(tools(&parameters), Ok(true), "{parameters}");
        }
        for parameters in [
            // `check_schema`: `dependentRequired` lists unique names, and
            // `$vocabulary` is an object.
            json!({"type": "object", "dependentRequired": {"x": ["y", "y"]}}),
            json!({"type": "object", "$vocabulary": false}),
            // A list index only Python's Unicode tables read.
            json!({"anyOf": [string], "items": {"$ref": "#/anyOf/\u{0663}"}}),
        ] {
            assert_eq!(
                tools(&parameters),
                Err(Unsupported("tool_definition")),
                "{parameters}"
            );
        }
    }
}
