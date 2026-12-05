//! Kimi-K3's structural tags, from `function_call/kimik3_structural_tag.py`:
//! for `tool_choice` `"auto"` over non-strict tools
//! (`get_kimik3_auto_tool_call_structural_tag`), and for `"auto"` over strict
//! tools, `"required"`, a named tool or `"none"` (`get_kimik3_structural_tag`).
//!
//! SGLang passes `thinking_mode` only when no reasoning parser owns the think
//! section, and without one `_get_reasoning_from_request` is false, so the
//! lowered path never prefixes `_with_reasoning`'s think tag. A tag Python
//! fails to build, and so drops, is `Unsupported`: the engine drops it too.

use std::collections::{HashMap, HashSet};

use serde_json::{Map, Value, json};

use super::Unsupported;
use super::request::function_strict;
use super::structural_tag::{
    TagChoice, any_text, any_tokens, const_string, exclude_token, json_schema, optional, or, regex,
    sequence, star, structural_tag, tag, tags_with_separator, token, triggered_tags,
};

use crate::kimi_k3_format::{
    CALL_CLOSE, CALL_OPEN, MESSAGE_CLOSE, RESPONSE_CLOSE, RESPONSE_OPEN, THINK_CLOSE, THINK_OPEN,
    TOOLS_CLOSE, TOOLS_OPEN,
};
use crate::py::reads_unlike_python;

const OPEN_TOKEN: &str = "<|open|>";
const CLOSE_TOKEN: &str = "<|close|>";
const ARGUMENT_CLOSE: &str = "<|close|>argument<|sep|>";

/// `_JSON_TO_XTML_TYPE`: the XTML `type` attribute of each JSON type.
const XTML_TYPES: [(&str, &str); 7] = [
    ("string", "string"),
    ("number", "number"),
    ("integer", "number"),
    ("boolean", "boolean"),
    ("array", "array"),
    ("object", "object"),
    ("null", "null"),
];

const JSON_TYPES: [&str; 7] = [
    "string", "number", "integer", "boolean", "array", "object", "null",
];
/// The schema keywords `_schema_types` reads a type from, in its order.
const TYPE_KEYWORDS: [(&str, &str); 4] = [
    (
        "object",
        "additionalProperties dependentRequired dependentSchemas maxProperties minProperties \
         patternProperties properties propertyNames required",
    ),
    (
        "array",
        "contains items maxContains maxItems minContains minItems prefixItems uniqueItems",
    ),
    ("string", "format maxLength minLength pattern"),
    (
        "number",
        "exclusiveMaximum exclusiveMinimum maximum minimum multipleOf",
    ),
];

/// How deep and how long one walk over a tool's schemas may run. Python
/// recurses until its recursion limit and then drops the tag; a schema past
/// these bounds is left to the engine, which does exactly that.
const MAX_SCHEMA_DEPTH: usize = 64;
const MAX_SCHEMA_STEPS: usize = 10_000;

/// A tool whose tag Python fails to build.
const UNBUILT: Unsupported = Unsupported("tool_definition");

/// `get_kimik3_auto_tool_call_structural_tag` over `tools` (request tool
/// definitions); `None` without tools.
pub(super) fn auto_tool_call_tag(
    tools: &[Value],
    parallel_tool_calls: bool,
) -> Result<Option<Value>, Unsupported> {
    if tools.is_empty() {
        return Ok(None);
    }
    let call_tags = tools
        .iter()
        .map(|tool| {
            let function = &tool["function"];
            auto_arguments_format(&function["parameters"])
                .map(|arguments| tool_call_tag(function, arguments))
        })
        .collect::<Option<_>>()
        .ok_or(UNBUILT)?;
    let tools_tag = tool_calls_tag(call_tags, parallel_tool_calls);
    Ok(Some(structural_tag(auto_suffix(
        tools_tag,
        parallel_tool_calls,
    ))))
}

/// `get_kimik3_structural_tag` for `choice` over `tools` (request tool
/// definitions): under `"auto"` an optional tools section, otherwise an
/// optional response, then a tools section of at least one call to a
/// selected tool.
pub(super) fn tool_choice_tag(
    tools: &[Value],
    choice: TagChoice<'_>,
    parallel_tool_calls: bool,
) -> Result<Value, Unsupported> {
    // `_select_tools`: a named choice keeps only the tools of its name.
    let call_tags = tools
        .iter()
        .map(|tool| &tool["function"])
        .filter(|function| match choice {
            TagChoice::Named(name) => function["name"] == name,
            TagChoice::Auto | TagChoice::Required => true,
        })
        .map(|function| Ok(tool_call_tag(function, tool_arguments_format(function)?)))
        .collect::<Result<Vec<_>, Unsupported>>()?;
    if call_tags.is_empty() {
        return Err(UNBUILT);
    }
    let tools_tag = tool_calls_tag(call_tags, parallel_tool_calls);
    let format = match choice {
        TagChoice::Auto => auto_suffix(tools_tag, parallel_tool_calls),
        // Only a response may precede the tools section, so a model that
        // decides no tool is needed cannot close the message or end the turn
        // without making the call.
        TagChoice::Required | TagChoice::Named(_) => sequence(vec![
            optional(response(any_text(&[OPEN_TOKEN, CLOSE_TOKEN]))),
            tools_tag,
            optional_message_close(),
        ]),
    };
    Ok(structural_tag(format))
}

/// `get_kimik3_structural_tag` for `tool_choice: "none"`: the K3 prompt still
/// lists the tools, so the output is held to a response with no tools section,
/// and a nonempty one, since a model that wanted a tool otherwise closes an
/// empty response block and the client gets no content.
pub(super) fn none_tool_call_tag() -> Value {
    // `_NONEMPTY_RESPONSE`: one character that opens neither control token,
    // then free text.
    let text = sequence(vec![
        regex("[^ \\t\\r\\n<]|<[^|<]"),
        any_text(&[OPEN_TOKEN, CLOSE_TOKEN]),
    ]);
    let format = sequence(vec![response(text), optional_message_close()]);
    structural_tag(format)
}

/// `_auto_suffix`: the tools section wherever its trigger comes.
fn auto_suffix(tools_tag: Value, parallel_tool_calls: bool) -> Value {
    // A retriggered second tools section would evade the single-call limit.
    let triggered = triggered_tags(
        &[TOOLS_OPEN],
        vec![tools_tag],
        false,
        !parallel_tool_calls,
        &[THINK_OPEN, THINK_CLOSE, CALL_OPEN],
    );
    // A serial grammar completes with the tools section, so it must still
    // admit the message close K3 emits before EOS.
    if parallel_tool_calls {
        triggered
    } else {
        sequence(vec![triggered, optional_message_close()])
    }
}

/// `_response`: a response of `text`, which admits no control token, and
/// without thinking the prompt already opens the response channel, so the
/// output may start inside it.
fn response(text: Value) -> Value {
    or(vec![
        tag(RESPONSE_OPEN, text.clone(), RESPONSE_CLOSE),
        tag("", text, RESPONSE_CLOSE),
    ])
}

/// `_OPTIONAL_MESSAGE_CLOSE`: K3 emits the message close before EOS, and EOS
/// is masked until the grammar completes.
fn optional_message_close() -> Value {
    optional(const_string(MESSAGE_CLOSE))
}

fn escape_attr(value: &str) -> String {
    value.replace('&', "&amp;").replace('"', "&quot;")
}

/// `_tool_call_tag`: one call to `function` whose arguments take `arguments`.
fn tool_call_tag(function: &Value, arguments: Value) -> Value {
    let name = escape_attr(function["name"].as_str().unwrap_or_default());
    tag(
        &format!("{CALL_OPEN} tool=\"{name}\" index=\""),
        sequence(vec![
            regex("[1-9][0-9]*"),
            const_string("\"<|sep|>"),
            arguments,
        ]),
        CALL_CLOSE,
    )
}

/// `_tool_calls_tag`.
fn tool_calls_tag(call_tags: Vec<Value>, parallel_tool_calls: bool) -> Value {
    let content = if parallel_tool_calls {
        tags_with_separator(call_tags, "", true)
    } else if call_tags.len() == 1 {
        call_tags.into_iter().next().expect("one tag")
    } else {
        or(call_tags)
    };
    tag(TOOLS_OPEN, content, TOOLS_CLOSE)
}

/// `_tool_arguments_format`: a strict tool's arguments as its `parameters`
/// allow them, any other tool's of any key and type, strings loose.
fn tool_arguments_format(function: &Value) -> Result<Value, Unsupported> {
    let parameters = &function["parameters"];
    if function_strict(function) != Some(true) {
        let empty = Value::Object(Map::new());
        let root = if parameters.is_object() {
            parameters
        } else {
            &empty
        };
        let argument = SchemaWalk::new(root).dynamic_argument_format(&Value::Bool(true), true)?;
        return Ok(star(argument));
    }
    match parameters {
        // Server-side strict levels mark tools without parameters strict too;
        // they take no arguments.
        Value::Null => Ok(const_string("")),
        // The schema prints into the tag, which must read as Python's.
        Value::Object(_) if !reads_unlike_python(parameters) => {
            let mut walk = SchemaWalk::new(parameters);
            match walk.types(parameters)?.contains(&"object") {
                true => walk.strict_arguments_format(),
                false => Err(UNBUILT),
            }
        }
        _ => Err(UNBUILT),
    }
}

/// A walk over the argument schemas of one tool under its `parameters`
/// (`root_schema`), within `MAX_SCHEMA_DEPTH` and `MAX_SCHEMA_STEPS`.
struct SchemaWalk<'a> {
    root: &'a Value,
    steps: usize,
}

impl<'a> SchemaWalk<'a> {
    fn new(root: &'a Value) -> Self {
        Self { root, steps: 0 }
    }

    /// `_strict_arguments_format` of the root: each property as its schema
    /// allows, a required one present, then the additional ones.
    fn strict_arguments_format(&mut self) -> Result<Value, Unsupported> {
        let parameters = self.root;
        let no_properties = Map::new();
        let properties = match parameters.get("properties") {
            None => &no_properties,
            Some(Value::Object(properties)) => properties,
            Some(_) => return Err(UNBUILT),
        };
        let required: Vec<&str> = match parameters.get("required") {
            None => Some(Vec::new()),
            Some(Value::Array(keys)) => keys.iter().map(Value::as_str).collect(),
            Some(_) => None,
        }
        .ok_or(UNBUILT)?;
        if required.iter().any(|key| !properties.contains_key(*key)) {
            return Err(UNBUILT);
        }
        let mut elements = Vec::new();
        for (key, schema) in properties {
            if !(schema.is_boolean() || schema.is_object()) {
                return Err(UNBUILT);
            }
            let is_required = required.contains(&key.as_str());
            match self.known_argument_format(key, schema)? {
                Some(argument) if is_required => elements.push(argument),
                Some(argument) => elements.push(optional(argument)),
                None if is_required => return Err(UNBUILT),
                None => {}
            }
        }
        match parameters.get("additionalProperties") {
            None | Some(Value::Bool(true)) => {
                elements.push(star(
                    self.dynamic_argument_format(&Value::Bool(true), false)?,
                ));
            }
            Some(additional @ Value::Object(_)) => {
                elements.push(star(self.dynamic_argument_format(additional, false)?));
            }
            Some(Value::Bool(false)) => {}
            Some(_) => return Err(UNBUILT),
        }
        Ok(match elements.is_empty() {
            true => const_string(""),
            false => sequence(elements),
        })
    }

    /// `_known_argument_format`: the argument `key` in each type `schema`
    /// admits; `None` when it admits none.
    fn known_argument_format(
        &mut self,
        key: &str,
        schema: &Value,
    ) -> Result<Option<Value>, Unsupported> {
        let key = escape_attr(key);
        let mut variants: Vec<Value> = self
            .value_variants(schema, false)?
            .into_iter()
            .map(|(json_type, value)| {
                let xtml_type = xtml_type(json_type);
                let begin = format!("<|open|>argument key=\"{key}\" type=\"{xtml_type}\"<|sep|>");
                tag(&begin, value, ARGUMENT_CLOSE)
            })
            .collect();
        Ok(match variants.len() {
            0 => None,
            1 => variants.pop(),
            _ => Some(or(variants)),
        })
    }

    /// `_dynamic_argument_format`: an argument of any key whose value
    /// `schema` admits.
    fn dynamic_argument_format(
        &mut self,
        schema: &Value,
        loose_strings: bool,
    ) -> Result<Value, Unsupported> {
        let mut variants: Vec<Value> = self
            .value_variants(schema, loose_strings)?
            .into_iter()
            .map(|(json_type, value)| {
                let xtml_type = xtml_type(json_type);
                sequence(vec![
                    regex("[^\"& \\t\\r\\n\\f\\v=<>]+"),
                    const_string(&format!("\" type=\"{xtml_type}\"<|sep|>")),
                    value,
                ])
            })
            .collect();
        let content = match variants.len() {
            0 => return Err(UNBUILT),
            1 => variants.pop().expect("one variant"),
            _ => or(variants),
        };
        Ok(tag("<|open|>argument key=\"", content, ARGUMENT_CLOSE))
    }

    /// `_argument_value_variants`: each JSON type `schema` admits, with the
    /// format of its values.
    fn value_variants(
        &mut self,
        schema: &Value,
        loose_strings: bool,
    ) -> Result<Vec<(&'static str, Value)>, Unsupported> {
        let mut variants = Vec::new();
        for json_type in self.types(schema)? {
            if let Some(restricted) = self.restrict(schema, json_type, 0)? {
                let restricted = localize_root_refs(restricted, self.root)?;
                variants.push((
                    json_type,
                    value_format(restricted, json_type, loose_strings),
                ));
            }
        }
        Ok(variants)
    }

    /// `_schema_types(schema, root_schema)`.
    fn types(&mut self, schema: &Value) -> Result<Vec<&'static str>, Unsupported> {
        schema_types(schema, self.root, &[], &mut self.steps).ok_or(UNBUILT)
    }

    /// `_restrict_schema_type`: `schema` narrowed to the values of
    /// `json_type`, `None` for Python's `False`; `depth` counts the `$ref`s
    /// and branches above it, which Python follows without a cycle check.
    fn restrict(
        &mut self,
        schema: &Value,
        json_type: &'static str,
        depth: usize,
    ) -> Result<Option<Value>, Unsupported> {
        self.steps += 1;
        if depth > MAX_SCHEMA_DEPTH || self.steps > MAX_SCHEMA_STEPS {
            return Err(UNBUILT);
        }
        let Value::Object(schema) = schema else {
            return Ok((*schema == true).then(|| json!({"type": json_type})));
        };
        if let Some(Value::String(reference)) = schema.get("$ref")
            && let Some(target) = resolve_local_ref(reference, self.root)
        {
            let restricted = self.restrict(target, json_type, depth + 1)?;
            return Ok(restricted.map(|schema| with_root_definitions(schema, self.root)));
        }
        let mut result = schema.clone();
        match result.get("type") {
            Some(Value::Array(types)) if !types.iter().any(|t| t.as_str() == Some(json_type)) => {
                return Ok(None);
            }
            Some(Value::String(schema_type)) if schema_type != json_type => return Ok(None),
            Some(Value::String(_)) => {}
            _ => {
                result.insert("type".into(), json_type.into());
            }
        }
        for keyword in ["anyOf", "oneOf"] {
            let Some(Value::Array(options)) = result.get(keyword).cloned() else {
                continue;
            };
            let mut restricted = Vec::new();
            for option in options.iter().filter(|o| o.is_boolean() || o.is_object()) {
                if self.types(option)?.contains(&json_type) {
                    let option = self.restrict(option, json_type, depth + 1)?;
                    restricted.push(option.unwrap_or(Value::Bool(false)));
                }
            }
            match restricted.as_slice() {
                [] => return Ok(None),
                [Value::Object(only)] => {
                    let only = only.clone();
                    result.shift_remove(keyword);
                    result.extend(only);
                }
                _ => {
                    result.insert(keyword.into(), Value::Array(restricted));
                }
            }
        }
        if let Some(Value::Array(values)) = result.get("enum") {
            let values: Vec<Value> = values
                .iter()
                .filter(|value| matches_json_type(value, json_type))
                .cloned()
                .collect();
            if values.is_empty() {
                return Ok(None);
            }
            result.insert("enum".into(), Value::Array(values));
        }
        if result
            .get("const")
            .is_some_and(|value| !matches_json_type(value, json_type))
        {
            return Ok(None);
        }
        Ok(Some(with_root_definitions(
            Value::Object(result),
            self.root,
        )))
    }
}

/// `_value_format`: a value as JSON, a string one as Qwen XML or, loose, as
/// any text.
fn value_format(schema: Value, json_type: &str, loose_string: bool) -> Value {
    match json_type {
        "string" if loose_string => any_text(&[]),
        "string" => json_schema(schema, "qwen_xml"),
        "integer" => json_schema(split_negative_lower_bound(schema), "json"),
        _ => json_schema(schema, "json"),
    }
}

/// `_value_format`'s workaround for an xgrammar converter bug: an integer
/// with only a negative lower bound is split at zero. Mirrors Python's, so
/// goes when it does.
fn split_negative_lower_bound(schema: Value) -> Value {
    let Value::Object(fields) = &schema else {
        return schema;
    };
    if ["maximum", "exclusiveMaximum", "multipleOf"]
        .iter()
        .any(|key| fields.contains_key(*key))
    {
        return schema;
    }
    // Python takes integer bounds only, `bool`s aside.
    let integer = |key: &str| match fields.get(key) {
        Some(Value::Number(n)) if !n.is_f64() => {
            n.as_i64().map(i128::from).or(n.as_u64().map(i128::from))
        }
        _ => None,
    };
    let lower_bound = [
        integer("minimum"),
        integer("exclusiveMinimum").map(|n| n + 1),
    ]
    .into_iter()
    .flatten()
    .max();
    if lower_bound.is_none_or(|bound| bound >= 0) {
        return schema;
    }
    let mut negative = fields.clone();
    negative.insert("maximum".into(), json!(-1));
    let mut nonnegative = fields.clone();
    nonnegative.shift_remove("exclusiveMinimum");
    nonnegative.insert("minimum".into(), json!(0));
    json!({"anyOf": [negative, nonnegative]})
}

/// `_with_root_definitions`: an argument schema compiles alone, so it
/// carries the root's definition pools.
fn with_root_definitions(schema: Value, root: &Value) -> Value {
    let Value::Object(mut schema) = schema else {
        return schema;
    };
    for key in ["$defs", "definitions"] {
        if let Some(pool) = root.get(key)
            && !schema.contains_key(key)
        {
            schema.insert(key.into(), pool.clone());
        }
    }
    Value::Object(schema)
}

/// `_localize_root_refs`: each argument value compiles as its own schema, so
/// the target of every ref into the root's own structure is copied under its
/// `$defs`, and the ref rewritten to point there.
fn localize_root_refs(schema: Value, root: &Value) -> Result<Value, Unsupported> {
    let Value::Object(fields) = &schema else {
        return Ok(schema);
    };
    let taken = ["$defs", "definitions"]
        .iter()
        .filter_map(|key| fields.get(*key)?.as_object())
        .flat_map(|pool| pool.keys().cloned())
        .collect();
    let mut localizer = Localizer {
        root,
        taken,
        names: HashMap::new(),
        pending: Vec::new(),
        steps: 0,
    };
    let Value::Object(mut result) = localizer.rewrite(&schema)? else {
        unreachable!("an object rewrites to an object")
    };
    if localizer.pending.is_empty() {
        return Ok(schema);
    }
    let mut hoisted = Map::new();
    // Python pops its pending refs last first.
    while let Some(reference) = localizer.pending.pop() {
        let target = match reference.as_str() {
            "#" => root,
            _ => resolve_local_ref(&reference, root).expect("named refs resolve"),
        };
        let target = localizer.rewrite(target)?;
        hoisted.insert(localizer.names[&reference].clone(), target);
    }
    let mut defs = match result.get("$defs") {
        Some(Value::Object(defs)) => defs.clone(),
        _ => Map::new(),
    };
    defs.extend(hoisted);
    result.insert("$defs".into(), Value::Object(defs));
    Ok(Value::Object(result))
}

/// `_localize_root_refs`' `rewrite`, with the names it gave so far.
struct Localizer<'a> {
    root: &'a Value,
    taken: HashSet<String>,
    names: HashMap<String, String>,
    pending: Vec<String>,
    steps: usize,
}

impl Localizer<'_> {
    /// `node` with its root-structure refs pointing into `$defs`; a node's
    /// own ref is named after the refs it nests.
    fn rewrite(&mut self, node: &Value) -> Result<Value, Unsupported> {
        self.steps += 1;
        if self.steps > MAX_SCHEMA_STEPS {
            return Err(UNBUILT);
        }
        let fields = match node {
            Value::Array(items) => {
                let items = items.iter().map(|item| self.rewrite(item));
                return items.collect::<Result<_, _>>().map(Value::Array);
            }
            Value::Object(fields) => fields,
            _ => return Ok(node.clone()),
        };
        let mut result = Map::new();
        for (key, value) in fields {
            result.insert(key.clone(), self.rewrite(value)?);
        }
        if let Some(Value::String(reference)) = fields.get("$ref")
            && is_root_structure_ref(reference)
            && (reference == "#" || resolve_local_ref(reference, self.root).is_some())
        {
            let name = self.name(reference);
            result.insert("$ref".into(), format!("#/$defs/{name}").into());
        }
        Ok(Value::Object(result))
    }

    /// The `root_ref_<n>` name of `reference`, the first `n` from the number
    /// of names given that no pool holds.
    fn name(&mut self, reference: &str) -> String {
        if let Some(name) = self.names.get(reference) {
            return name.clone();
        }
        let name = (self.names.len()..)
            .map(|index| format!("root_ref_{index}"))
            .find(|name| !self.taken.contains(name))
            .expect("a free name");
        self.taken.insert(name.clone());
        self.names.insert(reference.to_owned(), name.clone());
        self.pending.push(reference.to_owned());
        name
    }
}

/// `_is_root_structure_ref`: every argument schema carries the root's
/// definition pools; other local refs point into the root's own structure,
/// which an argument schema lacks.
fn is_root_structure_ref(reference: &str) -> bool {
    (reference == "#" || reference.starts_with("#/"))
        && !reference.starts_with("#/$defs/")
        && !reference.starts_with("#/definitions/")
}

/// `_JSON_TO_XTML_TYPE[json_type]`.
fn xtml_type(json_type: &str) -> &'static str {
    XTML_TYPES
        .iter()
        .find(|(json, _)| *json == json_type)
        .map(|(_, xtml)| *xtml)
        .expect("a JSON type")
}

/// `_matches_json_type`: an integer is a number too.
fn matches_json_type(value: &Value, json_type: &str) -> bool {
    let value_type = json_type_of(value);
    value_type == json_type || (json_type == "number" && value_type == "integer")
}

/// `_nonempty_argument_format`: a token-based end keeps the first close
/// token out of both content formats.
fn nonempty_argument_format(key: &str, xtml_type: &str) -> Value {
    let argument = tag(
        &format!(
            "<|open|>argument key=\"{}\" type=\"{xtml_type}\"<|sep|>",
            escape_attr(key)
        ),
        sequence(vec![exclude_token(), any_tokens()]),
        token(CLOSE_TOKEN),
    );
    sequence(vec![argument, const_string("argument<|sep|>")])
}

/// `_auto_tool_arguments_format`: required arguments present and non-empty,
/// then any text; `None` past the schema bounds.
fn auto_arguments_format(parameters: &Value) -> Option<Value> {
    let loose = || Some(any_text(&[]));
    let Value::Object(schema) = parameters else {
        return loose();
    };
    let empty = Value::Object(Map::new());
    let properties = schema.get("properties").unwrap_or(&empty);
    let no_required = Value::Array(Vec::new());
    let required = schema.get("required").unwrap_or(&no_required);
    let (Value::Object(properties), Value::Array(required)) = (properties, required) else {
        return loose();
    };
    let mut elements = Vec::new();
    for key in required {
        let Some(key) = key.as_str() else {
            return loose();
        };
        let Some(property) = properties
            .get(key)
            .filter(|s| s.is_boolean() || s.is_object())
        else {
            return loose();
        };
        let Some(xtml_type) = single_xtml_type(property, parameters)? else {
            return loose();
        };
        elements.push(nonempty_argument_format(key, xtml_type));
    }
    if elements.is_empty() {
        let mut alternatives = Vec::new();
        for (key, property) in properties {
            if (property.is_boolean() || property.is_object())
                && let Some(xtml_type) = single_xtml_type(property, parameters)?
            {
                alternatives.push(nonempty_argument_format(key, xtml_type));
            }
        }
        match alternatives.len() {
            0 => return loose(),
            1 => elements.push(alternatives.remove(0)),
            _ => elements.push(or(alternatives)),
        }
    }
    elements.push(any_text(&[CALL_OPEN, CALL_CLOSE]));
    Some(sequence(elements))
}

/// `_single_xtml_type`; the outer `None` is past the schema bounds.
fn single_xtml_type(schema: &Value, root: &Value) -> Option<Option<&'static str>> {
    let mut steps = 0;
    Some(
        match schema_types(schema, root, &[], &mut steps)?.as_slice() {
            ["integer"] => Some("number"),
            [only] => Some(*only),
            _ => None,
        },
    )
}

/// `_json_type`.
fn json_type_of(value: &Value) -> &'static str {
    match value {
        Value::Null => "null",
        Value::Bool(_) => "boolean",
        Value::Number(n) if n.is_f64() => "number",
        Value::Number(_) => "integer",
        Value::String(_) => "string",
        Value::Array(_) => "array",
        Value::Object(_) => "object",
    }
}

/// `_resolve_local_ref`.
fn resolve_local_ref<'a>(reference: &str, root: &'a Value) -> Option<&'a Value> {
    let path = reference.strip_prefix("#/")?;
    let mut value = root;
    for part in path.split('/') {
        let key = part.replace("~1", "/").replace("~0", "~");
        value = value.as_object()?.get(&key)?;
    }
    (value.is_boolean() || value.is_object()).then_some(value)
}

/// The JSON types in `JSON_TYPES` order that are members of `set`.
fn ordered(set: impl Fn(&str) -> bool) -> Vec<&'static str> {
    JSON_TYPES.into_iter().filter(|t| set(t)).collect()
}

/// `_schema_types`; `seen` holds the `$ref`s already followed on this path.
/// `None` past `MAX_SCHEMA_DEPTH` or `MAX_SCHEMA_STEPS`.
fn schema_types(
    schema: &Value,
    root: &Value,
    seen: &[&str],
    steps: &mut usize,
) -> Option<Vec<&'static str>> {
    *steps += 1;
    if seen.len() > MAX_SCHEMA_DEPTH || *steps > MAX_SCHEMA_STEPS {
        return None;
    }
    let schema = match schema {
        Value::Bool(false) => return Some(Vec::new()),
        Value::Object(schema) => schema,
        _ => return Some(JSON_TYPES.to_vec()),
    };
    if let Some(Value::String(reference)) = schema.get("$ref")
        && !seen.contains(&reference.as_str())
        && let Some(target) = resolve_local_ref(reference, root)
    {
        let seen = [seen, &[reference.as_str()]].concat();
        return schema_types(target, root, &seen, steps);
    }
    // Nesting without `$ref`s also counts toward the depth.
    let nested = [seen, &[""]].concat();
    let mut branches = |options: &Vec<Value>| -> Option<Vec<Vec<&'static str>>> {
        options
            .iter()
            .filter(|o| o.is_boolean() || o.is_object())
            .map(|o| schema_types(o, root, &nested, steps))
            .collect()
    };
    match schema.get("type") {
        Some(Value::String(t)) => {
            return Some(match JSON_TYPES.iter().find(|j| *j == t) {
                Some(t) => vec![*t],
                None => JSON_TYPES.to_vec(),
            });
        }
        Some(Value::Array(types)) => return Some(ordered(|t| types.iter().any(|v| v == t))),
        _ => {}
    }
    for keyword in ["anyOf", "oneOf"] {
        if let Some(Value::Array(options)) = schema.get(keyword) {
            let types = branches(options)?.concat();
            return Some(ordered(|t| types.contains(&t)));
        }
    }
    if let Some(Value::Array(options)) = schema.get("allOf") {
        let widen = |types: Vec<&'static str>| -> Vec<&'static str> {
            let mut types = types;
            if types.contains(&"number") && !types.contains(&"integer") {
                types.push("integer");
            }
            types
        };
        let constrained: Vec<Vec<&'static str>> = branches(options)?
            .into_iter()
            .filter(|types| ordered(|t| types.contains(&t)) != JSON_TYPES.to_vec())
            .collect();
        if let Some((first, rest)) = constrained.split_first() {
            let mut result = widen(first.clone());
            for types in rest {
                let widened = widen(types.clone());
                result.retain(|t| widened.contains(t));
            }
            // number survives only if every branch allows it, making integer redundant.
            if result.contains(&"number") {
                result.retain(|t| *t != "integer");
            }
            return Some(ordered(|t| result.contains(&t)));
        }
    }
    if let Some(value) = schema.get("const") {
        return Some(vec![json_type_of(value)]);
    }
    if let Some(Value::Array(values)) = schema.get("enum") {
        let types: Vec<&str> = values.iter().map(json_type_of).collect();
        return Some(ordered(|t| types.contains(&t)));
    }
    Some(
        TYPE_KEYWORDS
            .iter()
            .find(|(_, keywords)| keywords.split_whitespace().any(|k| schema.contains_key(k)))
            .map_or_else(|| JSON_TYPES.to_vec(), |(json_type, _)| vec![*json_type]),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::py::python_json;

    /// A tool whose required argument is `hops + 1` `$ref`s from its type, or
    /// with `fanout`, `hops` levels that each refer twice to the next.
    fn ref_tool(hops: usize, fanout: bool) -> Value {
        let mut defs: Map<String, Value> = (0..hops)
            .map(|i| {
                let next = json!({"$ref": format!("#/$defs/D{}", i + 1)});
                let def = match fanout {
                    true => json!({"anyOf": [next, next]}),
                    false => next,
                };
                (format!("D{i}"), def)
            })
            .collect();
        defs.insert(format!("D{hops}"), json!({"type": "integer"}));
        json!({"type": "function", "function": {"name": "f", "parameters": {
            "type": "object", "properties": {"x": {"$ref": "#/$defs/D0"}},
            "required": ["x"], "$defs": defs,
        }}})
    }

    /// `$ref` chains and fan-outs past the bounds go to the engine, on a small stack.
    #[test]
    fn schema_types_are_bounded() {
        std::thread::Builder::new()
            .stack_size(256 * 1024)
            .spawn(|| {
                let tag = |tool| auto_tool_call_tag(&[tool], true);
                assert!(matches!(
                    tag(ref_tool(MAX_SCHEMA_DEPTH - 1, false)),
                    Ok(Some(_))
                ));
                assert!(tag(ref_tool(MAX_SCHEMA_DEPTH, false)).is_err());
                assert!(tag(ref_tool(10_000, false)).is_err());
                // Within the depth bound, 2^30 paths exhaust the steps.
                assert!(tag(ref_tool(30, true)).is_err());
            })
            .unwrap()
            .join()
            .unwrap();
    }
    /// `json.dumps(_strict_arguments_format(parameters).model_dump(by_alias=True))`
    /// of the same schema: an integer with only a negative lower bound split
    /// at zero, a ref into the root's structure copied under `$defs` past the
    /// names its pools take, and a branch of another type kept as `false`.
    #[test]
    fn strict_arguments_match_sglang() {
        let parameters = json!({
            "type": "object",
            "properties": {
                "n": {"type": "integer", "minimum": -5},
                "list": {"type": "array", "items": {"$ref": "#/properties/n"}},
                "x": {"oneOf": [{"type": "string", "enum": [1]}, {"type": "string"}]},
            },
            "required": ["n"],
            "$defs": {"root_ref_0": {"type": "null"}},
            "additionalProperties": false,
        });
        let format = SchemaWalk::new(&parameters)
            .strict_arguments_format()
            .unwrap();
        assert_eq!(
            python_json(&format, true),
            r##"{"type": "sequence", "elements": [{"type": "tag", "begin": "<|open|>argument key=\"n\" type=\"number\"<|sep|>", "content": {"type": "json_schema", "json_schema": {"anyOf": [{"type": "integer", "minimum": -5, "$defs": {"root_ref_0": {"type": "null"}}, "maximum": -1}, {"type": "integer", "minimum": 0, "$defs": {"root_ref_0": {"type": "null"}}}]}, "style": "json", "any_order": false, "max_whitespace_cnt": null, "excludes": []}, "end": "<|close|>argument<|sep|>"}, {"type": "optional", "content": {"type": "tag", "begin": "<|open|>argument key=\"list\" type=\"array\"<|sep|>", "content": {"type": "json_schema", "json_schema": {"type": "array", "items": {"$ref": "#/$defs/root_ref_1"}, "$defs": {"root_ref_0": {"type": "null"}, "root_ref_1": {"type": "integer", "minimum": -5}}}, "style": "json", "any_order": false, "max_whitespace_cnt": null, "excludes": []}, "end": "<|close|>argument<|sep|>"}}, {"type": "optional", "content": {"type": "tag", "begin": "<|open|>argument key=\"x\" type=\"string\"<|sep|>", "content": {"type": "json_schema", "json_schema": {"oneOf": [false, {"type": "string", "$defs": {"root_ref_0": {"type": "null"}}}], "type": "string", "$defs": {"root_ref_0": {"type": "null"}}}, "style": "qwen_xml", "any_order": false, "max_whitespace_cnt": null, "excludes": []}, "end": "<|close|>argument<|sep|>"}}]}"##
        );
    }

    /// A strict tool whose tag SGLang fails to build, and so serves
    /// unconstrained, goes to the engine: parameters that are no object
    /// schema or that contradict themselves, a `$ref` cycle (Python's
    /// recursion limit), or a number serde_json reads unlike Python.
    #[test]
    fn unbuildable_strict_tools_go_to_the_engine() {
        let tag = |parameters: &Value| {
            let tool = json!({"type": "function", "function": {
                "name": "f", "strict": true, "parameters": parameters}});
            tool_choice_tag(&[tool], TagChoice::Required, true)
        };
        let cycle = json!({"type": "object", "properties": {"a": {"$ref": "#/$defs/A"}},
            "$defs": {"A": {"$ref": "#/$defs/A"}}});
        let negative_zero: Value =
            serde_json::from_str(r#"{"type": "object", "properties": {"x": {"minimum": -0}}}"#)
                .unwrap();
        for parameters in [
            json!(true),
            json!({"type": "array"}),
            json!({"type": "object", "properties": {}, "required": ["x"]}),
            json!({"type": "object", "properties": {"x": false}, "required": ["x"]}),
            json!({"type": "object", "additionalProperties": null}),
            cycle,
            negative_zero,
        ] {
            assert_eq!(tag(&parameters), Err(UNBUILT), "{parameters}");
        }
        assert!(tag(&json!(null)).is_ok());
    }
}
