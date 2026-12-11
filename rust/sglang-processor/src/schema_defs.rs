//! The `$ref` and definition-pool helpers of `function_call/utils.py`:
//! `hoist_json_schema_defs`, which `serving_chat._validate_request` runs on
//! every tool's `parameters` in place, after `normalize_json_schema_types`
//! (the prompt, the tool parser and its structural tags all read the hoisted
//! schema), and `localize_root_refs` with `resolve_local_ref`, which the
//! structural tags use to compile a sub-schema on its own.

use std::borrow::Cow;
use std::collections::{HashMap, HashSet};

use serde_json::{Map, Value};

use crate::py::MAX_INT_DIGITS;

/// The keywords `hoist_json_schema_defs` hoists, in its order.
const DEFINITIONS: [&str; 2] = ["$defs", "definitions"];
/// `_SUBSCHEMA_MAP_KEYWORDS`: keywords holding a map of sub-schemas.
const SUBSCHEMA_MAPS: [&str; 3] = ["properties", "patternProperties", "dependentSchemas"];
/// `_SUBSCHEMA_KEYWORDS`: keywords holding a sub-schema or a list of them.
const SUBSCHEMAS: [&str; 14] = [
    "anyOf",
    "oneOf",
    "allOf",
    "prefixItems",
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

/// What only Python can tell: a `$ref` list index with non-ASCII characters,
/// which its Unicode tables judge, or past `int`'s digit limit, where it
/// raises; or whether two definitions of a name differ, where serde_json read
/// integers it cannot hold as floats.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Unreproducible;

/// `hoist_json_schema_defs`: where the root lacks `$defs` or `definitions` and
/// sub-schemas hold them, copy those a root-relative `$ref` reaches to the
/// root, appended in the order first seen, each with the value last seen. A
/// sub-schema with `$id` or `id`, or a name defined twice differently, leaves
/// the schema as is; so does `Unreproducible`.
pub(crate) fn hoist_json_schema_defs(schema: &mut Value) -> Result<(), Unreproducible> {
    let hoisted = definitions_to_hoist(schema)?;
    if let Value::Object(root) = schema {
        for (key, definitions) in hoisted {
            root.insert(key.into(), Value::Object(definitions));
        }
    }
    Ok(())
}

/// Each keyword to hoist, with the definitions it gets.
type Hoisted = Vec<(&'static str, Map<String, Value>)>;

/// One keyword's definitions, by name: the order names were first seen and
/// the value each was last seen with.
#[derive(Default)]
struct Collected<'a> {
    names: Vec<&'a str>,
    values: HashMap<&'a str, &'a Value>,
}

fn definitions_to_hoist(schema: &Value) -> Result<Hoisted, Unreproducible> {
    let Value::Object(root) = schema else {
        return Ok(Vec::new());
    };
    let keys: Vec<&'static str> = DEFINITIONS
        .into_iter()
        .filter(|key| !root.contains_key(*key))
        .collect();
    let mut collected: Vec<Collected> = keys.iter().map(|_| Collected::default()).collect();
    if keys.is_empty() || !collect(schema, schema, &keys, &mut collected)? {
        return Ok(Vec::new());
    }
    // Python walks the references even with nothing collected, and can raise there.
    let reached = reachable_definitions(schema, &keys, &collected)?;
    let hoisted = keys
        .into_iter()
        .zip(collected)
        .zip(reached)
        .filter_map(|((key, collected), reached)| {
            let needed: Map<String, Value> = collected
                .names
                .iter()
                .filter(|name| reached.contains(*name))
                .map(|name| ((*name).to_owned(), collected.values[name].clone()))
                .collect();
            (!needed.is_empty()).then_some((key, needed))
        })
        .collect();
    Ok(hoisted)
}

/// `collect`: gather the `keys` definitions under `node`, depth first; false
/// at a sub-schema with `$id` or `id`, or a name defined twice differently.
fn collect<'a>(
    node: &'a Value,
    root: &Value,
    keys: &[&str],
    collected: &mut [Collected<'a>],
) -> Result<bool, Unreproducible> {
    let Value::Object(map) = node else {
        return Ok(true);
    };
    if !std::ptr::eq(node, root) && (map.contains_key("$id") || map.contains_key("id")) {
        return Ok(false);
    }
    for (key, collected) in keys.iter().zip(collected.iter_mut()) {
        let Some(Value::Object(definitions)) = map.get(*key) else {
            continue;
        };
        for (name, definition) in definitions {
            match collected.values.insert(name.as_str(), definition) {
                Some(previous) => {
                    if !python_eq(previous, definition).ok_or(Unreproducible)? {
                        return Ok(false);
                    }
                }
                None => collected.names.push(name.as_str()),
            }
        }
    }
    for child in subschemas(map, true) {
        if !collect(child, root, keys, collected)? {
            return Ok(false);
        }
    }
    Ok(true)
}

/// `_reachable_definitions`: per key, the collected names a root-relative
/// `$ref` reaches from the root, through sub-schemas and what the references
/// lead to, but not into definitions otherwise.
fn reachable_definitions<'a>(
    root: &Value,
    keys: &[&str],
    collected: &[Collected<'a>],
) -> Result<Vec<HashSet<&'a str>>, Unreproducible> {
    let mut reached = vec![HashSet::new(); keys.len()];
    let mut visited = HashSet::new();
    let mut pending = vec![root];
    while let Some(node) = pending.pop() {
        let map = match node {
            Value::Array(items) => {
                pending.extend(items);
                continue;
            }
            Value::Object(map) if visited.insert(std::ptr::from_ref(node)) => map,
            _ => continue,
        };
        pending.extend(subschemas(map, false));
        let Some(pointer) = map
            .get("$ref")
            .and_then(Value::as_str)
            .and_then(|reference| reference.strip_prefix("#/"))
        else {
            continue;
        };
        let parts: Vec<String> = unquote(pointer)
            .split('/')
            .map(|part| part.replace("~1", "/").replace("~0", "~"))
            .collect();
        let definition = keys.iter().position(|key| *key == parts[0]).and_then(|i| {
            let (name, definition) = collected[i].values.get_key_value(parts.get(1)?.as_str())?;
            Some((i, *name, *definition))
        });
        let target = match definition {
            Some((i, name, definition)) => {
                reached[i].insert(name);
                resolve_json_pointer(definition, &parts[2..])?
            }
            None => resolve_json_pointer(root, &parts)?,
        };
        pending.extend(target);
    }
    Ok(reached)
}

/// `_iter_subschemas`: the sub-schemas `node` holds, definitions included with
/// `with_definitions`.
fn subschemas(node: &Map<String, Value>, with_definitions: bool) -> impl Iterator<Item = &Value> {
    let definitions: &[&str] = if with_definitions { &DEFINITIONS } else { &[] };
    let maps = SUBSCHEMA_MAPS
        .iter()
        .chain(definitions)
        .filter_map(|key| node.get(*key)?.as_object())
        .flat_map(Map::values);
    let others = SUBSCHEMAS
        .iter()
        .filter_map(|key| node.get(*key))
        .flat_map(|value| match value {
            Value::Array(items) => items.as_slice(),
            Value::Null => &[],
            value => std::slice::from_ref(value),
        });
    maps.chain(others)
}

/// `_resolve_json_pointer`: `None` where a part names nothing.
fn resolve_json_pointer<'a>(
    mut node: &'a Value,
    parts: &[String],
) -> Result<Option<&'a Value>, Unreproducible> {
    for part in parts {
        let next = match node {
            Value::Object(map) => map.get(part),
            Value::Array(items) => list_index(part)?.and_then(|index| items.get(index)),
            _ => None,
        };
        let Some(next) = next else {
            return Ok(None);
        };
        node = next;
    }
    Ok(Some(node))
}

/// `part.isdigit() and int(part)`, or `None` where `isdigit` is false.
fn list_index(part: &str) -> Result<Option<usize>, Unreproducible> {
    // An ASCII non-digit, or nothing at all, fails `isdigit` whatever else the part holds.
    if part.is_empty() || part.bytes().any(|b| b.is_ascii() && !b.is_ascii_digit()) {
        return Ok(None);
    }
    if !part.is_ascii() || part.len() > MAX_INT_DIGITS {
        return Err(Unreproducible);
    }
    // Too large to index any list.
    Ok(part.parse().ok())
}

/// `urllib.parse.unquote`: each ASCII run's `%XX` escapes become bytes, read as
/// UTF-8 with U+FFFD for each invalid sequence; other characters stay as they are.
fn unquote(text: &str) -> Cow<'_, str> {
    if !text.contains('%') {
        return Cow::Borrowed(text);
    }
    let mut out = String::with_capacity(text.len());
    let mut rest = text;
    while !rest.is_empty() {
        let ascii = rest.find(|c: char| !c.is_ascii()).unwrap_or(rest.len());
        out.push_str(&String::from_utf8_lossy(&percent_decode(&rest[..ascii])));
        rest = &rest[ascii..];
        let other = rest.find(|c: char| c.is_ascii()).unwrap_or(rest.len());
        out.push_str(&rest[..other]);
        rest = &rest[other..];
    }
    Cow::Owned(out)
}

/// `_unquote_impl`: `%` and two hex digits, of either case, become that byte.
fn percent_decode(ascii: &str) -> Vec<u8> {
    let bytes = ascii.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        let hex = |at: usize| bytes.get(at).copied().filter(u8::is_ascii_hexdigit);
        match (bytes[i], hex(i + 1), hex(i + 2)) {
            (b'%', Some(high), Some(low)) => {
                out.push((hex_value(high) << 4) | hex_value(low));
                i += 3;
            }
            (byte, _, _) => {
                out.push(byte);
                i += 1;
            }
        }
    }
    out
}

fn hex_value(digit: u8) -> u8 {
    match digit {
        b'0'..=b'9' => digit - b'0',
        b'a'..=b'f' => digit - b'a' + 10,
        _ => digit - b'A' + 10,
    }
}

/// Python's `==` on parsed JSON: numbers compare by value across `int`,
/// `float` and `bool`, and dicts whatever their key order. `None` where only
/// Python can tell.
fn python_eq(a: &Value, b: &Value) -> Option<bool> {
    match (a, b) {
        (Value::Null, Value::Null) => Some(true),
        (Value::String(a), Value::String(b)) => Some(a == b),
        (Value::Array(a), Value::Array(b)) if a.len() == b.len() => {
            all_equal(a.iter().zip(b).map(|(a, b)| python_eq(a, b)))
        }
        (Value::Object(a), Value::Object(b)) if a.len() == b.len() => all_equal(
            a.iter()
                .map(|(key, a)| b.get(key).map_or(Some(false), |b| python_eq(a, b))),
        ),
        _ => match (python_number(a), python_number(b)) {
            (Some(a), Some(b)) => a.python_eq(b),
            _ => Some(false),
        },
    }
}

/// Whether every pair is equal: false once one differs, whatever the others are.
fn all_equal(pairs: impl IntoIterator<Item = Option<bool>>) -> Option<bool> {
    let mut known = true;
    for equal in pairs {
        match equal {
            Some(false) => return Some(false),
            Some(true) => {}
            None => known = false,
        }
    }
    known.then_some(true)
}

/// A JSON number or `bool` as Python compares it: an exact `int`, or a `float`.
#[derive(Debug, Clone, Copy)]
enum PythonNumber {
    Int(i128),
    Float(f64),
}

impl PythonNumber {
    /// Exact, as Python compares an `int` with a `float`. serde_json reads an
    /// integer past 64 bits as a float, so floats at or past 2^63 in size that
    /// compare equal may be integers that differ.
    fn python_eq(self, other: Self) -> Option<bool> {
        const INTEGERS: f64 = 9_223_372_036_854_775_808.0;
        let (equal, float) = match (self, other) {
            (Self::Int(a), Self::Int(b)) => return Some(a == b),
            (Self::Float(a), Self::Float(b)) => (a == b, a),
            // A saturating cast: no float past i128 equals a JSON integer.
            (Self::Int(i), Self::Float(f)) | (Self::Float(f), Self::Int(i)) => {
                (f.fract() == 0.0 && f as i128 == i, f)
            }
        };
        (!equal || float.abs() < INTEGERS).then_some(equal)
    }
}

fn python_number(value: &Value) -> Option<PythonNumber> {
    match value {
        Value::Bool(b) => Some(PythonNumber::Int(i128::from(*b))),
        Value::Number(n) if n.is_f64() => n.as_f64().map(PythonNumber::Float),
        Value::Number(n) => n
            .as_i64()
            .map(i128::from)
            .or_else(|| n.as_u64().map(i128::from))
            .map(PythonNumber::Int),
        _ => None,
    }
}

/// Past this many nodes `localize_root_refs` gives up, where Python's
/// recursion would.
const MAX_LOCALIZE_STEPS: usize = 10_000;

/// `resolve_local_ref`: the boolean or object schema a local JSON pointer
/// `#/...` reaches in `root`.
pub(crate) fn resolve_local_ref<'a>(reference: &str, root: &'a Value) -> Option<&'a Value> {
    let path = reference.strip_prefix("#/")?;
    let mut value = root;
    for part in path.split('/') {
        let key = part.replace("~1", "/").replace("~0", "~");
        value = value.as_object()?.get(&key)?;
    }
    (value.is_boolean() || value.is_object()).then_some(value)
}

/// `is_root_structure_ref`: a ref into the root's own structure rather than
/// a `$defs` or `definitions` pool.
fn is_root_structure_ref(reference: &str) -> bool {
    (reference == "#" || reference.starts_with("#/"))
        && !reference.starts_with("#/$defs/")
        && !reference.starts_with("#/definitions/")
}

/// `localize_root_refs`: `schema` with the target of every ref into `root`'s
/// own structure copied under its `$defs` as `root_ref_<n>`, the refs
/// rewritten to point there, and `root`'s definition pools it lacks copied
/// in, so it compiles on its own.
pub(crate) fn localize_root_refs(schema: &Value, root: &Value) -> Result<Value, Unreproducible> {
    let Value::Object(fields) = schema else {
        return Ok(schema.clone());
    };
    let taken = [fields, root.as_object().unwrap_or(&Map::new())]
        .into_iter()
        .flat_map(|source| DEFINITIONS.iter().filter_map(|key| source.get(*key)))
        .filter_map(Value::as_object)
        .flat_map(|pool| pool.keys().cloned())
        .collect();
    let mut localizer = Localizer {
        root,
        taken,
        names: HashMap::new(),
        pending: Vec::new(),
        steps: 0,
    };
    let Value::Object(mut result) = localizer.rewrite(schema)? else {
        unreachable!("an object rewrites to an object")
    };
    if localizer.pending.is_empty() {
        return Ok(schema.clone());
    }
    for key in DEFINITIONS {
        if let Some(pool) = root.get(key)
            && !result.contains_key(key)
        {
            let pool = localizer.rewrite(pool)?;
            result.insert(key.into(), pool);
        }
    }
    let mut hoisted = Map::new();
    // Python pops its pending refs last first.
    while let Some(reference) = localizer.pending.pop() {
        let target = match reference.as_str() {
            "#" => Value::Object(
                root.as_object()
                    .into_iter()
                    .flatten()
                    .filter(|(key, _)| !DEFINITIONS.contains(&key.as_str()))
                    .map(|(key, value)| (key.clone(), value.clone()))
                    .collect(),
            ),
            _ => resolve_local_ref(&reference, root)
                .expect("named refs resolve")
                .clone(),
        };
        let target = localizer.rewrite(&target)?;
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

/// `localize_root_refs`' `rewrite`, with the names it gave so far.
struct Localizer<'a> {
    root: &'a Value,
    taken: HashSet<String>,
    names: HashMap<String, String>,
    pending: Vec<String>,
    steps: usize,
}

impl Localizer<'_> {
    /// `node` with its root-structure refs pointing into `$defs`.
    fn rewrite(&mut self, node: &Value) -> Result<Value, Unreproducible> {
        self.steps += 1;
        if self.steps > MAX_LOCALIZE_STEPS {
            return Err(Unreproducible);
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

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    /// `localize_root_refs`: a root-structure ref moves under `$defs` as
    /// `root_ref_<n>`, past the names the pools already hold; the root's pools
    /// come along; `#` leaves them out; a pool ref or a dangling ref stays.
    #[test]
    fn root_refs_localize_as_python() {
        let root = json!({"type": "object",
            "properties": {"x": {"$ref": "#"}, "y": {"type": "integer"}},
            "$defs": {"root_ref_0": {"type": "string"}}});
        let localized = localize_root_refs(&json!({"$ref": "#"}), &root).unwrap();
        assert_eq!(
            localized,
            json!({"$ref": "#/$defs/root_ref_1", "$defs": {
                "root_ref_0": {"type": "string"},
                "root_ref_1": {"type": "object", "properties": {
                    "x": {"$ref": "#/$defs/root_ref_1"}, "y": {"type": "integer"}}}}})
        );
        for unchanged in [
            json!({"$ref": "#/$defs/root_ref_0"}),
            json!({"$ref": "#/properties/missing"}),
            json!(true),
        ] {
            assert_eq!(localize_root_refs(&unchanged, &root).unwrap(), unchanged);
        }
        let item = json!({"items": {"$ref": "#/properties/y"}});
        assert_eq!(
            localize_root_refs(&item, &root).unwrap(),
            json!({"items": {"$ref": "#/$defs/root_ref_1"}, "$defs": {
                "root_ref_0": {"type": "string"}, "root_ref_1": {"type": "integer"}}})
        );
    }

    /// The schema `hoist_json_schema_defs` leaves, as text so key order counts.
    fn hoisted(mut schema: Value) -> Result<String, Unreproducible> {
        hoist_json_schema_defs(&mut schema).map(|()| schema.to_string())
    }

    /// Expected values from `hoist_json_schema_defs` in Python.
    #[test]
    fn hoists_as_python_does() {
        let string = json!({"type": "string"});
        let cases = [
            // A property's own `$defs`, as Pydantic's `model_json_schema()` buries them.
            (
                json!({"type": "object", "properties": {"x": {"$defs": {"A": string},
                    "$ref": "#/$defs/A"}}, "required": ["x"]}),
                json!({"type": "object", "properties": {"x": {"$defs": {"A": string},
                    "$ref": "#/$defs/A"}}, "required": ["x"], "$defs": {"A": string}}),
            ),
            // Only what a reference reaches: `B` stays where it is.
            (
                json!({"properties": {"x": {"$defs": {"A": string, "B": string}},
                    "y": {"$ref": "#/$defs/A"}}}),
                json!({"properties": {"x": {"$defs": {"A": string, "B": string}},
                    "y": {"$ref": "#/$defs/A"}}, "$defs": {"A": string}}),
            ),
            // Through a definition's own references, in the order first seen.
            (
                json!({"anyOf": [{"$ref": "#/$defs/B"}, {"$defs": {
                    "A": string, "B": {"items": {"$ref": "#/$defs/A"}}}}]}),
                json!({"anyOf": [{"$ref": "#/$defs/B"}, {"$defs": {
                    "A": string, "B": {"items": {"$ref": "#/$defs/A"}}}}],
                    "$defs": {"A": string, "B": {"items": {"$ref": "#/$defs/A"}}}}),
            ),
            // Each keyword the root lacks, `$defs` first.
            (
                json!({"properties": {"x": {"definitions": {"D": string}, "$defs": {"A": string}},
                    "y": {"$ref": "#/definitions/D"}, "z": {"$ref": "#/$defs/A"}}}),
                json!({"properties": {"x": {"definitions": {"D": string}, "$defs": {"A": string}},
                    "y": {"$ref": "#/definitions/D"}, "z": {"$ref": "#/$defs/A"}},
                    "$defs": {"A": string}, "definitions": {"D": string}}),
            ),
            // A name defined twice alike keeps its first place and its last value,
            // key order included; `1` equals `1.0`.
            (
                json!({"properties": {"x": {"$defs": {"A": {"type": "integer", "minimum": 1}, "B": string}},
                    "y": {"$defs": {"A": {"minimum": 1.0, "type": "integer"}}},
                    "z": {"anyOf": [{"$ref": "#/$defs/B"}, {"$ref": "#/$defs/A"}]}}}),
                json!({"properties": {"x": {"$defs": {"A": {"type": "integer", "minimum": 1}, "B": string}},
                    "y": {"$defs": {"A": {"minimum": 1.0, "type": "integer"}}},
                    "z": {"anyOf": [{"$ref": "#/$defs/B"}, {"$ref": "#/$defs/A"}]}},
                    "$defs": {"A": {"minimum": 1.0, "type": "integer"}, "B": string}}),
            ),
            // Percent escapes and `~1` in the reference.
            (
                json!({"properties": {"x": {"$defs": {"a/b c": string}},
                    "y": {"$ref": "#/$defs/a~1b%20c"}}}),
                json!({"properties": {"x": {"$defs": {"a/b c": string}},
                    "y": {"$ref": "#/$defs/a~1b%20c"}}, "$defs": {"a/b c": string}}),
            ),
            // A definition under the root's own `$defs`, which a root-relative
            // reference reaches there.
            (
                json!({"properties": {"x": {"$ref": "#/$defs/S/properties/y"}},
                    "$defs": {"S": {"properties": {"y": {"$ref": "#/definitions/T"}},
                        "definitions": {"T": string}}}}),
                json!({"properties": {"x": {"$ref": "#/$defs/S/properties/y"}},
                    "$defs": {"S": {"properties": {"y": {"$ref": "#/definitions/T"}},
                        "definitions": {"T": string}}}, "definitions": {"T": string}}),
            ),
            // A list index into a definition, leading zeros and all.
            (
                json!({"properties": {"x": {"$defs": {"A": string,
                    "L": {"anyOf": [{"$ref": "#/$defs/A"}]}}}, "y": {"$ref": "#/$defs/L/anyOf/00"}}}),
                json!({"properties": {"x": {"$defs": {"A": string,
                    "L": {"anyOf": [{"$ref": "#/$defs/A"}]}}}, "y": {"$ref": "#/$defs/L/anyOf/00"}},
                    "$defs": {"A": string, "L": {"anyOf": [{"$ref": "#/$defs/A"}]}}}),
            ),
            // A reference reaches a definition by name even where the rest of
            // its path leads nowhere.
            (
                json!({"properties": {"x": {"$defs": {"A": string,
                    "L": {"anyOf": [{"$ref": "#/$defs/A"}]}}}, "y": {"$ref": "#/$defs/L/anyOf/1"}}}),
                json!({"properties": {"x": {"$defs": {"A": string,
                    "L": {"anyOf": [{"$ref": "#/$defs/A"}]}}}, "y": {"$ref": "#/$defs/L/anyOf/1"}},
                    "$defs": {"L": {"anyOf": [{"$ref": "#/$defs/A"}]}}}),
            ),
            // A self-reference ends the walk.
            (
                json!({"items": {"$defs": {"N": {"items": {"$ref": "#/$defs/N"}}}, "$ref": "#/$defs/N"}}),
                json!({"items": {"$defs": {"N": {"items": {"$ref": "#/$defs/N"}}}, "$ref": "#/$defs/N"},
                    "$defs": {"N": {"items": {"$ref": "#/$defs/N"}}}}),
            ),
        ];
        for (schema, expected) in cases {
            assert_eq!(
                hoisted(schema.clone()),
                Ok(expected.to_string()),
                "{schema}"
            );
        }
    }

    /// Schemas `hoist_json_schema_defs` leaves as they are.
    #[test]
    fn leaves_as_python_does() {
        let string = json!({"type": "string"});
        for schema in [
            json!({"properties": {"x": {"$ref": "#/$defs/S"}}, "$defs": {"S": string}}),
            // The root has the keyword, even empty.
            json!({"properties": {"x": {"$defs": {"S": string}, "$ref": "#/$defs/S"}},
                "$defs": {}}),
            // No reference reaches it.
            json!({"properties": {"x": {"$defs": {"A": string}}}}),
            json!({"properties": {"x": {"$defs": {"A": string}}, "y": {"$ref": "#/$defs/B"}}}),
            // Not a sub-schema, or not root-relative.
            json!({"properties": {"$defs": {"A": string}}, "items": {"$ref": "#/$defs/A"}}),
            json!({"default": {"$defs": {"A": string}}, "items": {"$ref": "#/$defs/A"}}),
            json!({"contentSchema": {"$defs": {"A": string}}, "items": {"$ref": "#/$defs/A"}}),
            json!({"items": {"$defs": {"A": string}, "$ref": "#$defs/A"}}),
            // An identified sub-schema.
            json!({"items": {"$defs": {"A": string}, "$ref": "#/$defs/A", "$id": "x"}}),
            json!({"properties": {"x": {"id": 1}, "y": {"$defs": {"A": string},
                "$ref": "#/$defs/A"}}}),
            // Two different definitions of one name.
            json!({"properties": {"x": {"$defs": {"A": string}},
                "y": {"$defs": {"A": {"type": "integer"}}}, "z": {"$ref": "#/$defs/A"}}}),
            json!({"properties": {"x": {"$defs": {"A": {"const": 1}}},
                "y": {"$defs": {"A": {"const": 1.5}}}, "z": {"$ref": "#/$defs/A"}}}),
            json!(true),
        ] {
            assert_eq!(hoisted(schema.clone()), Ok(schema.to_string()), "{schema}");
        }
        // A root `$id` does not stop it.
        assert_eq!(
            hoisted(json!({"$id": "r", "items": {"$defs": {"A": string}, "$ref": "#/$defs/A"}})),
            Ok(
                json!({"$id": "r", "items": {"$defs": {"A": string}, "$ref": "#/$defs/A"},
                "$defs": {"A": string}})
                .to_string()
            )
        );
    }

    /// A list index Python reads by its Unicode tables or past `int`'s digit
    /// limit is left to Python, buried definitions or not; other parts that
    /// fail `isdigit` index nothing.
    #[test]
    fn unicode_and_long_list_indices_are_unreproducible() {
        let schema = |part: &str| json!({"anyOf": [{"type": "string"}], "items": {"$ref": format!("#/anyOf/{part}")}});
        let long = "1".repeat(MAX_INT_DIGITS + 1);
        for part in ["\u{0663}", "1\u{00b2}", long.as_str()] {
            assert_eq!(hoisted(schema(part)), Err(Unreproducible), "{part}");
        }
        let fits = "0".repeat(MAX_INT_DIGITS);
        for part in ["", "-0", "+0", " 0", "a\u{0663}", "0x0", fits.as_str()] {
            assert_eq!(
                hoisted(schema(part)),
                Ok(schema(part).to_string()),
                "{part}"
            );
        }
        // A root that has both keywords walks no references.
        let both = json!({"$defs": {}, "definitions": {}, "items": {"$ref": "#/anyOf/\u{0663}"},
            "anyOf": [true]});
        assert_eq!(hoisted(both.clone()), Ok(both.to_string()));
    }

    /// `urllib.parse.unquote`'s results, from Python.
    #[test]
    fn unquotes_as_python_does() {
        for (text, expected) in [
            ("a%20b", "a b"),
            ("%41%4a%4A", "AJJ"),
            ("%", "%"),
            ("%4", "%4"),
            ("%%41", "%A"),
            ("%4%41", "%4A"),
            ("%zz", "%zz"),
            ("%C3%A9", "\u{e9}"),
            ("%C3", "\u{fffd}"),
            ("%C3\u{e9}%A9", "\u{fffd}\u{e9}\u{fffd}"),
            ("%E2%82", "\u{fffd}"),
            ("%FF%FE", "\u{fffd}\u{fffd}"),
            ("%ED%A0%80", "\u{fffd}\u{fffd}\u{fffd}"),
            ("\u{e9}%20", "\u{e9} "),
        ] {
            assert_eq!(unquote(text), expected, "{text}");
        }
    }

    /// Two definitions of a name that may differ only in integers serde_json
    /// cannot hold are left to Python, which compares them exactly.
    #[test]
    fn big_integers_are_unreproducible() {
        let schema = |a: &str, b: &str| -> Value {
            serde_json::from_str(&format!(
                r##"{{"properties": {{"x": {{"$defs": {{"A": {{"const": {a}}}}}}},
                    "y": {{"$defs": {{"A": {{"const": {b}}}}}}}, "z": {{"$ref": "#/$defs/A"}}}}}}"##
            ))
            .unwrap()
        };
        let big = "18446744073709551617";
        assert_eq!(
            hoisted(schema(big, "18446744073709551616")),
            Err(Unreproducible)
        );
        let differ = schema(big, "1.5");
        assert_eq!(hoisted(differ.clone()), Ok(differ.to_string()));
    }

    #[test]
    fn compares_as_python_does() {
        let equal = [
            (json!(1), json!(1.0)),
            (json!(true), json!(1)),
            (json!(false), json!(-0.0)),
            (json!(0.0), json!(-0.0)),
            (json!(u64::MAX), json!(u64::MAX)),
            (
                json!(9_007_199_254_740_992_u64),
                json!(9_007_199_254_740_992.0),
            ),
            (json!({"a": 1, "b": [true]}), json!({"b": [1.0], "a": true})),
        ];
        for (a, b) in equal {
            assert_eq!(python_eq(&a, &b), Some(true), "{a} == {b}");
        }
        let different = [
            (json!(1), json!("1")),
            (json!(null), json!(false)),
            (
                json!(9_007_199_254_740_993_u64),
                json!(9_007_199_254_740_992.0),
            ),
            (json!(1.5), json!(1)),
            (json!([1]), json!([1, 1])),
            (json!({"a": 1}), json!({"a": 1, "b": 1})),
            (json!({"a": 1}), json!({"b": 1})),
            (json!([1e20, 1]), json!([1e20, 2])),
            (json!(1e20), json!(2e20)),
        ];
        for (a, b) in different {
            assert_eq!(python_eq(&a, &b), Some(false), "{a} != {b}");
        }
        let big = |text: &str| serde_json::from_str::<Value>(text).unwrap();
        let unknown = [
            (big("18446744073709551616"), big("18446744073709551617")),
            (big("-9223372036854775809"), json!(i64::MIN)),
            (json!({"a": 1e20}), json!({"a": 1e20})),
        ];
        for (a, b) in unknown {
            assert_eq!(python_eq(&a, &b), None, "{a} ? {b}");
        }
    }
}
