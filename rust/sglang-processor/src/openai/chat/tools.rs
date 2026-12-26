//! A request's tools and `tool_choice` as `serving_chat` reads them, and the
//! constraint they put on the output: the xgrammar model tag of a tool parser
//! this port builds one for, else the JSON schema `get_json_schema_constraint`
//! builds for a forced call.

use serde::de::{DeserializeOwned, Error as _};
use serde::{Deserialize, Deserializer};
use serde_json::{Map, Value, json};

use super::{Unsupported, schema_is_standard};
use crate::openai::tag::Calls;
use crate::openai::tag::deepseek::{Dsml, deepseek_dsml, deepseek_tool_tag};
use crate::openai::tag::qwen3_coder::qwen3_coder_tool_tag;

const DEFINITION_KEYS: [&str; 2] = ["$defs", "definitions"];

#[derive(Debug, Deserialize)]
struct Tool {
    #[serde(rename = "type", default = "function_type")]
    kind: String,
    #[serde(deserialize_with = "from_object")]
    function: Function,
    defer_loading: Option<bool>,
}

#[derive(Debug, Deserialize)]
struct Function {
    name: String,
    #[allow(dead_code)]
    description: Option<String>,
    #[serde(default)]
    parameters: Value,
    strict: Option<bool>,
    defer_loading: Option<bool>,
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

    /// A schema a constraint embeds must not have definitions
    /// `hoist_json_schema_defs` would move.
    fn reproduced(&self, constrained: bool) -> bool {
        let parameters = &self.function.parameters;
        self.defer_loading.is_none()
            && self.function.defer_loading.is_none()
            && (parameters.is_null() || schema_is_standard(parameters))
            && !(constrained && has_nested_definitions(parameters))
    }

    /// Recipe's conversion: no parameters, or an object schema.
    fn takes_object(&self) -> bool {
        let parameters = &self.function.parameters;
        parameters.is_null() || parameters["type"] == "object"
    }

    /// xgrammar's `ToolParam` reads the dump as a function tool. It reads any
    /// other `type`, or `parameters` that are no object, as a builtin tool,
    /// which a model tag drops or refuses.
    fn reads_as_function_tool(&self) -> bool {
        let parameters = &self.function.parameters;
        self.kind == "function" && (parameters.is_null() || parameters.is_object())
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

    pub(super) fn forces_call(&self) -> bool {
        matches!(self, Self::Required | Self::Named(_))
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
    choice: ToolChoice,
    tools: Vec<Tool>,
}

/// The parsers a server runs with, which decide how tool calls are constrained.
pub(super) struct Parsers<'a> {
    pub(super) tool_call: Option<&'a str>,
    pub(super) reasoning: Option<&'a str>,
    pub(super) chat_encoding_spec: Option<&'a str>,
}

/// The xgrammar model tag that constrains a forced call or strict tools.
enum ModelTag {
    DeepSeek(&'static Dsml),
    /// `qwen_3_coder`, for the `qwen3_coder` parser under a chat template.
    Qwen3Coder,
}

impl Parsers<'_> {
    fn model_tag(&self) -> Option<ModelTag> {
        if let Some(dsml) = deepseek_dsml(self.tool_call, self.chat_encoding_spec, self.reasoning) {
            return Some(ModelTag::DeepSeek(dsml));
        }
        let qwen3_coder =
            self.tool_call == Some("qwen3_coder") && self.chat_encoding_spec.is_none();
        qwen3_coder.then_some(ModelTag::Qwen3Coder)
    }
}

pub(super) enum ToolConstraint {
    JsonSchema(Value),
    StructuralTag(Value),
}

impl RequestTools {
    pub(super) fn is_auto(&self) -> bool {
        self.choice == ToolChoice::Auto
    }

    /// `None` when the request has no tools or `tool_choice` turns them off.
    pub(super) fn parse(raw: &Map<String, Value>) -> Result<Option<Self>, Unsupported> {
        let choice = ToolChoice::parse(raw.get("tool_choice"))?;
        if raw
            .get("parallel_tool_calls")
            .is_some_and(|p| !p.is_boolean())
        {
            return Err(Unsupported("tool_choice"));
        }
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
        let strict = tools.iter().any(|tool| tool.function.strict == Some(true));
        let constrained = choice != ToolChoice::None && (choice.forces_call() || strict);
        if !tools.iter().all(|tool| tool.reproduced(constrained)) {
            return Err(Unsupported("tool_definition"));
        }
        let callable = !tools.is_empty() && choice != ToolChoice::None;
        Ok(callable.then_some(Self { choice, tools }))
    }

    /// # Errors
    /// A forced call or strict tools under a parser or encoding spec whose
    /// constraint is not reproduced, and a tool schema DeepSeek's recipe rejects.
    pub(super) fn check_parsers(&self, parsers: &Parsers<'_>) -> Result<(), Unsupported> {
        let deepseek_encoding = matches!(parsers.chat_encoding_spec, Some("dsv4" | "dsv41"));
        if deepseek_encoding && !self.rendered().all(Tool::takes_object) {
            return Err(Unsupported("invalid_request"));
        }
        let parser_constrains = self.choice.forces_call() || self.strict();
        let parsed = parsers.tool_call.is_some() || parsers.chat_encoding_spec.is_some();
        match parser_constrains && parsed && parsers.model_tag().is_none() {
            true => Err(Unsupported("tool_choice")),
            false => Ok(()),
        }
    }

    /// The output's constraint, given whether the request is `constrained` already.
    ///
    /// # Errors
    /// A forced call next to another constraint, which `to_sampling_params`
    /// refuses, a model tag next to one, and what the tags do not reproduce.
    pub(super) fn constraint(
        &self,
        parsers: &Parsers<'_>,
        parallel_tool_calls: bool,
        constrained: bool,
    ) -> Result<Option<ToolConstraint>, Unsupported> {
        let Some(model_tag) = parsers.model_tag() else {
            let Some(schema) = self.json_schema_constraint(parallel_tool_calls)? else {
                return Ok(None);
            };
            return match constrained {
                true => Err(Unsupported("invalid_request")),
                false => Ok(Some(ToolConstraint::JsonSchema(schema))),
            };
        };
        let calls = match &self.choice {
            ToolChoice::Required => Calls::Required,
            ToolChoice::Named(name) => Calls::Named(name),
            ToolChoice::Auto => Calls::Auto,
            ToolChoice::None => return Ok(None),
        };
        let functions: Vec<_> = self.functions().collect();
        let tag = match model_tag {
            ModelTag::DeepSeek(dsml) => {
                deepseek_tool_tag(dsml, calls, &functions, parallel_tool_calls)?
            }
            ModelTag::Qwen3Coder => {
                let tag = qwen3_coder_tool_tag(calls, &functions, parallel_tool_calls)?;
                if tag.is_some() && !self.rendered().all(Tool::reads_as_function_tool) {
                    return Err(Unsupported("tool_definition"));
                }
                tag
            }
        };
        let Some(tag) = tag else {
            return Ok(None);
        };
        match constrained {
            true => Err(Unsupported("tool_choice")),
            false => Ok(Some(ToolConstraint::StructuralTag(tag))),
        }
    }

    /// The tools a model tag is built over: a named choice's alone, as recipe
    /// and xgrammar's `normalize_tool_choice` take them.
    fn rendered(&self) -> impl Iterator<Item = &Tool> {
        self.tools.iter().filter(|tool| match &self.choice {
            ToolChoice::Named(name) => tool.is_named(name),
            _ => true,
        })
    }

    fn functions(&self) -> impl Iterator<Item = (&str, &Value, Option<bool>)> {
        self.rendered().map(|tool| {
            let function = &tool.function;
            (
                function.name.as_str(),
                &function.parameters,
                function.strict,
            )
        })
    }

    fn strict(&self) -> bool {
        self.tools
            .iter()
            .any(|tool| tool.function.strict == Some(true))
    }

    fn json_schema_constraint(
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

fn has_nested_definitions(schema: &Value) -> bool {
    schema
        .as_object()
        .is_some_and(|root| root.values().any(contains_definitions))
}

fn contains_definitions(value: &Value) -> bool {
    match value {
        Value::Object(map) => {
            DEFINITION_KEYS.iter().any(|key| map.contains_key(*key))
                || map.values().any(contains_definitions)
        }
        Value::Array(items) => items.iter().any(contains_definitions),
        _ => false,
    }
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

    const QWEN3_CODER: Parsers<'static> = Parsers {
        tool_call: Some("qwen3_coder"),
        reasoning: Some("qwen3"),
        chat_encoding_spec: None,
    };

    /// The structural tag `parsers` constrain the request's calls by.
    fn model_tag(
        tools: &[Value],
        choice: Value,
        parsers: &Parsers<'_>,
    ) -> Result<Option<Value>, Unsupported> {
        let tools = request(tools, choice)?.unwrap();
        tools.check_parsers(parsers)?;
        match tools.constraint(parsers, true, false)? {
            Some(ToolConstraint::StructuralTag(tag)) => Ok(Some(tag)),
            Some(ToolConstraint::JsonSchema(schema)) => panic!("{schema}"),
            None => Ok(None),
        }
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
            json!({"function": {"name": "f", "strict": "true"}}),
            json!({"function": {"name": "f", "description": 1}}),
            json!({"function": {"name": "f"}, "defer_loading": true}),
            json!({"function": {"name": "f", "defer_loading": false}}),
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
        assert!(request(&tools, json!("none")).unwrap().is_none());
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

    #[test]
    fn a_forced_call_refuses_definitions_to_hoist() {
        let root = tool(
            "f",
            json!({"type": "object", "$defs": {"a": {"type": "string"}}}),
        );
        let nested = tool(
            "f",
            json!({"type": "object", "properties": {"x": {"$defs": {}}}}),
        );
        assert!(request(&[root], json!("required")).is_ok());
        assert!(request(slice::from_ref(&nested), json!("auto")).is_ok());
        assert_eq!(
            request(&[nested], json!("required")).err(),
            Some(Unsupported("tool_definition"))
        );
    }

    /// `qwen3_coder` constrains a forced call or strict tools by its model tag
    /// under a chat template; under an encoding spec they go to the engine.
    #[test]
    fn qwen3_coder_takes_its_model_tag_under_a_chat_template() {
        let city = json!({"type": "object", "properties": {"city": {"type": "string"}}});
        let tools = [tool("f", city)];
        let required = model_tag(&tools, json!("required"), &QWEN3_CODER).unwrap();
        assert_eq!(required.unwrap()["format"]["type"], "triggered_tags");
        assert_eq!(model_tag(&tools, json!("auto"), &QWEN3_CODER), Ok(None));
        let encoded = Parsers {
            chat_encoding_spec: Some("kimi_k3"),
            ..QWEN3_CODER
        };
        assert_eq!(
            model_tag(&tools, json!("required"), &encoded),
            Err(Unsupported("tool_choice"))
        );
        let beside_another = request(&tools, json!("required"))
            .unwrap()
            .unwrap()
            .constraint(&QWEN3_CODER, true, true);
        assert_eq!(beside_another.err(), Some(Unsupported("tool_choice")));
    }

    /// A tool xgrammar reads as a builtin goes to the engine when a tag would
    /// hold it, and only then.
    #[test]
    fn qwen3_coder_tags_refuse_tools_read_as_builtins() {
        let builtin = json!({"type": "web_search", "function": {"name": "f"}});
        let unschematized = json!({"function": {"name": "f", "strict": false, "parameters": true}});
        let named = json!({"type": "function", "function": {"name": "g"}});
        for read_as_builtin in [builtin, unschematized] {
            let tools = [read_as_builtin, tool("g", Value::Null)];
            let tag = |choice: Value| model_tag(&tools, choice, &QWEN3_CODER);
            assert_eq!(
                tag(json!("required")),
                Err(Unsupported("tool_definition")),
                "{}",
                tools[0]
            );
            assert_eq!(tag(json!("auto")), Ok(None), "{}", tools[0]);
            // `normalize_tool_choice` keeps a named choice's tool alone.
            let begin = tag(named.clone()).unwrap().unwrap()["format"]["begin"].clone();
            assert_eq!(begin, "<tool_call>\n<function=g>\n", "{}", tools[0]);
        }
    }

    #[test]
    fn strict_definitions_to_hoist_are_refused_unless_tools_are_off() {
        let nested = json!({"function": {"name": "f", "strict": true, "parameters":
            {"type": "object", "properties": {"x": {"$defs": {}}}}}});
        let parse = |choice: &str| request(slice::from_ref(&nested), json!(choice));
        assert_eq!(parse("auto").err(), Some(Unsupported("tool_definition")));
        assert!(parse("none").unwrap().is_none());
    }
}
