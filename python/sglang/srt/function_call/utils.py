import ast
import json
import logging
import math
import threading
import warnings
from copy import deepcopy
from json import JSONDecodeError, JSONDecoder
from json.decoder import WHITESPACE
from typing import Any, Dict, Iterable, List, Literal, Optional, Tuple, Union
from urllib.parse import unquote

import partial_json_parser
from jsonschema import Draft202012Validator
from partial_json_parser.core.options import Allow
from pydantic import BaseModel
from referencing import Registry

from sglang.srt.entrypoints.openai.protocol import Tool, ToolChoice
from sglang.srt.utils.json_response import loads_json

logger = logging.getLogger(__name__)

_STANDARD_JSON_SCHEMA_TYPES = {
    "null",
    "boolean",
    "object",
    "array",
    "number",
    "string",
    "integer",
}

# Non-standard ``type`` values commonly emitted by DB/ORM-driven tool-schema
# generators. Mapped to the closest JSON Schema 2020-12 primitive so that
# ``Draft202012Validator.check_schema`` does not reject an otherwise-usable
# tool definition.
_JSON_SCHEMA_TYPE_ALIASES: Dict[str, str] = {
    "str": "string",
    "text": "string",
    "varchar": "string",
    "char": "string",
    "enum": "string",
    "uuid": "string",
    "date": "string",
    "datetime": "string",
    "time": "string",
    "timestamp": "string",
    "binary": "string",
    "blob": "string",
    "bytea": "string",
    "bytes": "string",
    "varbinary": "string",
    "bool": "boolean",
    "bigint": "integer",
    "smallint": "integer",
    "tinyint": "integer",
    "double": "number",
    "decimal": "number",
    "real": "number",
    "numeric": "number",
    "arr": "array",
    "tuple": "array",
    "set": "array",
    "map": "object",
}

# Prefix-based matching so that parameterised names like ``int32`` /
# ``float64`` / ``list[str]`` / ``dict[str, int]`` resolve. A prefix only
# matches when it spans the entire token or is followed by a non-identifier
# char, so "int" does not swallow "internal" and "list" does not swallow
# "list_price".
_PREFIX_BOUNDARY_CHARS = frozenset("0123456789[<( \t")
_PREFIX_RULES: Tuple[Tuple[Tuple[str, ...], str], ...] = (
    (("int", "uint", "long", "short", "unsigned"), "integer"),
    (("num", "float"), "number"),
    (("list",), "array"),
    (("dict",), "object"),
)

_XML_TAG_WHITESPACE = " \t\r\n"


def _skip_xml_tag_whitespace(text: str, pos: int) -> int:
    while pos < len(text) and text[pos] in _XML_TAG_WHITESPACE:
        pos += 1
    return pos


def _xml_tag_followed_by(
    text: str,
    pos: int,
    followers: Iterable[str],
    allow_end: bool,
) -> bool:
    pos = _skip_xml_tag_whitespace(text, pos)
    return (allow_end and pos == len(text)) or any(
        text.startswith(follower, pos) for follower in followers
    )


def _find_next_xml_parameter(
    value: str,
    *,
    parameter_prefix: str,
    expected_parameters: Optional[Iterable[str]],
) -> Optional[int]:
    expected = set(expected_parameters) if expected_parameters else None
    search = 0
    while True:
        pos = value.find(parameter_prefix, search)
        if pos == -1:
            return None

        line_start = not value[:pos].rsplit("\n", 1)[-1].strip(" \t")
        if not line_start:
            search = pos + len(parameter_prefix)
            continue

        name_start = pos + len(parameter_prefix)
        name_end = value.find(">", name_start)
        if name_end == -1:
            return None

        name = value[name_start:name_end]
        if (
            not name
            or "<" in name
            or "\n" in name
            or "\r" in name
            or (expected is not None and name not in expected)
        ):
            search = pos + len(parameter_prefix)
            continue
        return pos


def find_xml_parameter_end(
    value: str,
    *,
    parameter_prefix: str,
    parameter_end: str,
    function_end: str,
    allow_end: bool = False,
    expected_parameters: Optional[Iterable[str]] = None,
) -> Optional[Tuple[int, int]]:
    next_param = _find_next_xml_parameter(
        value,
        parameter_prefix=parameter_prefix,
        expected_parameters=expected_parameters,
    )

    # A structural </function> is both the missing-</parameter> fallback and a
    # hard boundary; parameters cannot legally follow a function close.
    structure_end = None
    search = 0
    while True:
        pos = value.find(function_end, search)
        if pos == -1:
            break
        if _xml_tag_followed_by(
            value,
            pos + len(function_end),
            ("</tool_call>", "<tool_call>", "<function="),
            allow_end,
        ):
            structure_end = pos
            break
        search = pos + len(function_end)

    next_param_is_inside_function = next_param is not None and (
        structure_end is None or next_param < structure_end
    )

    search = 0
    while True:
        pos = value.find(parameter_end, search)
        if pos == -1:
            break
        after = pos + len(parameter_end)
        follower_pos = _skip_xml_tag_whitespace(value, after)
        if _xml_tag_followed_by(
            value,
            follower_pos,
            (parameter_prefix, "</tool_call>", "<tool_call>"),
            allow_end,
        ) or (
            value.startswith(function_end, follower_pos)
            and _xml_tag_followed_by(
                value,
                follower_pos + len(function_end),
                ("</tool_call>", "<tool_call>", "<function="),
                allow_end,
            )
        ):
            if (
                next_param_is_inside_function
                and next_param is not None
                and next_param < pos
            ):
                return next_param, 0
            return pos, len(parameter_end)
        search = after

    if next_param_is_inside_function and next_param is not None:
        return next_param, 0
    if structure_end is not None:
        return structure_end, 0
    if allow_end:
        return len(value), 0
    return None


def iter_xml_function_bodies(
    text: str,
    *,
    function_prefix: str,
    function_end: str,
    include_unclosed: bool = True,
) -> Iterable[Tuple[str, str]]:
    search = 0
    while True:
        start = text.find(function_prefix, search)
        if start == -1:
            return
        name_start = start + len(function_prefix)
        name_end = text.find(">", name_start)
        if name_end == -1:
            return

        body_start = name_end + 1
        close_pos = None
        end_search = body_start
        while True:
            candidate = text.find(function_end, end_search)
            if candidate == -1:
                break
            if _xml_tag_followed_by(
                text,
                candidate + len(function_end),
                (function_prefix, "</tool_call>", "<tool_call>"),
                True,
            ):
                close_pos = candidate
                break
            end_search = candidate + len(function_end)

        if close_pos is None:
            if include_unclosed:
                yield text[name_start:name_end], text[body_start:]
            return

        yield text[name_start:name_end], text[body_start:close_pos]
        search = close_pos + len(function_end)


def iter_xml_parameters(
    params_text: str,
    *,
    parameter_prefix: str,
    parameter_end: str,
    function_end: str,
    expected_parameters: Optional[Iterable[str]] = None,
) -> Iterable[Tuple[str, str]]:
    search = 0
    while True:
        start = params_text.find(parameter_prefix, search)
        if start == -1:
            return
        name_start = start + len(parameter_prefix)
        name_end = params_text.find(">", name_start)
        if name_end == -1:
            return

        value_start = name_end + 1
        boundary = find_xml_parameter_end(
            params_text[value_start:],
            parameter_prefix=parameter_prefix,
            parameter_end=parameter_end,
            function_end=function_end,
            allow_end=True,
            expected_parameters=expected_parameters,
        )
        assert boundary is not None
        end_pos, consume = boundary
        yield (
            params_text[name_start:name_end],
            params_text[value_start : value_start + end_pos],
        )
        search = value_start + end_pos + consume


def _matches_type_prefix(base: str, prefixes: Tuple[str, ...]) -> bool:
    for p in prefixes:
        if base == p:
            return True
        if (
            len(base) > len(p)
            and base.startswith(p)
            and base[len(p)] in _PREFIX_BOUNDARY_CHARS
        ):
            return True
    return False


def _normalize_single_type(raw: Any) -> Any:
    if not isinstance(raw, str):
        return raw
    if raw in _STANDARD_JSON_SCHEMA_TYPES:
        return raw
    # ``split("(", 1)[0]`` strips parenthesized params like ``varchar(255)``
    # or ``decimal(10,2)`` without the overhead of a regex per call.
    base = raw.split("(", 1)[0].strip().lower()
    if base in _STANDARD_JSON_SCHEMA_TYPES:
        return base
    mapped = _JSON_SCHEMA_TYPE_ALIASES.get(base)
    if mapped is not None:
        return mapped
    for prefixes, target in _PREFIX_RULES:
        if _matches_type_prefix(base, prefixes):
            return target
    return raw


def _normalize_type_list(raw_items: List[Any]) -> List[Any]:
    normalized_items: List[Any] = []
    for item in raw_items:
        normalized_item = _normalize_single_type(item)
        if normalized_item not in normalized_items:
            normalized_items.append(normalized_item)
    return normalized_items


# Identifier keywords name a schema and never constrain an instance. The draft
# 2020-12 metaschema does constrain their form: ``$id`` may not carry a
# non-empty fragment, which the draft-07 plain-name style (``"$id": "#foo"``)
# does. Dropping them before ``check_schema`` accepts such schemas without
# changing which instances validate.
_SCHEMA_IDENTIFIER_KEYWORDS = ("$id", "$anchor", "$dynamicAnchor")


def without_schema_identifiers(schema: Any) -> Any:
    """Return a copy of a JSON Schema without identifier keywords, for metaschema checks."""
    if isinstance(schema, dict):
        return {
            key: without_schema_identifiers(value)
            for key, value in schema.items()
            if key not in _SCHEMA_IDENTIFIER_KEYWORDS
        }
    if isinstance(schema, list):
        return [without_schema_identifiers(item) for item in schema]
    return schema


def resolve_local_ref(
    ref: str, root_schema: Dict[str, Any]
) -> Optional[Union[bool, Dict[str, Any]]]:
    """Resolve a local JSON Pointer ``#/...`` against ``root_schema``."""
    if not ref.startswith("#/"):
        return None
    value: Any = root_schema
    for part in ref[2:].split("/"):
        key = part.replace("~1", "/").replace("~0", "~")
        if not isinstance(value, dict) or key not in value:
            return None
        value = value[key]
    if isinstance(value, (bool, dict)):
        return value
    return None


def is_root_structure_ref(ref: Any) -> bool:
    """Return True when ``ref`` targets the root schema structure rather than
    a ``$defs`` or ``definitions`` pool."""
    return (
        isinstance(ref, str)
        and (ref == "#" or ref.startswith("#/"))
        and not ref.startswith(("#/$defs/", "#/definitions/"))
    )


def localize_root_refs(
    schema: Union[bool, Dict[str, Any]], root_schema: Dict[str, Any]
) -> Union[bool, Dict[str, Any]]:
    """Hoist root-structure ``$ref`` targets under ``schema["$defs"]`` and
    rewrite those refs to ``#/$defs/root_ref_<n>``.

    Keeps nested values compiled as standard JSON schemas both when a
    sub-schema is extracted per argument (e.g. Kimi K3 XTML) and when an
    XML-styled XGrammar tag compiles the root object as XML parameter tags
    while compiling ``$defs`` entries as JSON (e.g. DeepSeek V4.1 DSML).
    """
    if not isinstance(schema, dict):
        return schema
    pools = [
        source.get(key)
        for source in (schema, root_schema)
        if isinstance(source, dict)
        for key in ("$defs", "definitions")
    ]
    taken = {name for pool in pools if isinstance(pool, dict) for name in pool}
    names: Dict[str, str] = {}
    pending: List[str] = []

    def rewrite(node: Any) -> Any:
        if isinstance(node, list):
            return [rewrite(item) for item in node]
        if not isinstance(node, dict):
            return node
        result = {key: rewrite(value) for key, value in node.items()}
        ref = node.get("$ref")
        if is_root_structure_ref(ref) and (
            ref == "#" or resolve_local_ref(ref, root_schema) is not None
        ):
            if ref not in names:
                index = len(names)
                while f"root_ref_{index}" in taken:
                    index += 1
                names[ref] = f"root_ref_{index}"
                taken.add(names[ref])
                pending.append(ref)
            result["$ref"] = f"#/$defs/{names[ref]}"
        return result

    result = rewrite(schema)
    if not pending:
        return schema
    for pool_key in ("$defs", "definitions"):
        if (
            isinstance(root_schema, dict)
            and pool_key in root_schema
            and pool_key not in result
        ):
            result[pool_key] = rewrite(root_schema[pool_key])
    hoisted: Dict[str, Any] = {}
    while pending:
        ref = pending.pop()
        if ref == "#":
            target: Any = {
                key: value
                for key, value in root_schema.items()
                if key not in ("$defs", "definitions")
            }
        else:
            target = resolve_local_ref(ref, root_schema)
        hoisted[names[ref]] = rewrite(target)
    defs = result.get("$defs")
    result["$defs"] = {**(defs if isinstance(defs, dict) else {}), **hoisted}
    return result


def normalize_json_schema_types(schema: Any) -> None:
    """
    Walk a JSON Schema in place and rewrite non-standard ``"type"`` values
    (e.g. ``"varchar"``, ``"enum"``, ``"int"``) to their standard JSON Schema
    equivalents.

    Acts as a compatibility layer for tool ``parameters`` schemas exported
    from database / ORM tooling, which often uses DB type names rather than
    JSON Schema types. Unknown types are left untouched so that downstream
    validation can still surface genuine errors.

    Mutates the input dict in place; the rewritten schema is also what gets
    rendered into the model prompt, so e.g. a user-supplied ``"varchar"``
    reaches the model as ``"string"``. ``$ref`` values are not resolved;
    callers pass tree-shaped schemas (HTTP JSON input is always a tree).
    """
    if isinstance(schema, list):
        for item in schema:
            normalize_json_schema_types(item)
        return
    if not isinstance(schema, dict):
        return

    if "type" in schema:
        t = schema["type"]
        if isinstance(t, str):
            schema["type"] = _normalize_single_type(t)
        elif isinstance(t, list):
            schema["type"] = _normalize_type_list(t)

    for key in (
        "properties",
        "patternProperties",
        "$defs",
        "definitions",
        "dependentSchemas",
    ):
        nested = schema.get(key)
        if isinstance(nested, dict):
            for v in nested.values():
                normalize_json_schema_types(v)

    for key in ("anyOf", "oneOf", "allOf", "prefixItems"):
        nested = schema.get(key)
        if isinstance(nested, list):
            for v in nested:
                normalize_json_schema_types(v)

    for key in (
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
    ):
        if key in schema:
            normalize_json_schema_types(schema[key])


# Only schema-bearing keywords hold subschemas; instance data such as
# ``default`` or ``examples`` must never be read as definitions.
_SUBSCHEMA_MAP_KEYWORDS = ("properties", "patternProperties", "dependentSchemas")
_SUBSCHEMA_KEYWORDS = (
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
)


def _iter_subschemas(node: dict, *, with_definitions: bool) -> Iterable[Any]:
    map_keywords = _SUBSCHEMA_MAP_KEYWORDS
    if with_definitions:
        map_keywords += ("$defs", "definitions")
    for key in map_keywords:
        nested = node.get(key)
        if isinstance(nested, dict):
            yield from nested.values()
    for key in _SUBSCHEMA_KEYWORDS:
        value = node.get(key)
        if isinstance(value, list):
            yield from value
        elif value is not None:
            yield value


def _resolve_json_pointer(node: Any, parts: List[str]) -> Any:
    for part in parts:
        if isinstance(node, dict):
            node = node.get(part)
        elif isinstance(node, list) and part.isdigit() and int(part) < len(node):
            node = node[int(part)]
        else:
            return None
    return node


def _reachable_definitions(
    schema: dict, collected: Dict[str, Dict[str, Any]]
) -> Dict[str, set]:
    reached: Dict[str, set] = {key: set() for key in collected}
    visited = set()
    pending = [schema]
    while pending:
        node = pending.pop()
        if isinstance(node, list):
            pending.extend(node)
            continue
        if not isinstance(node, dict) or id(node) in visited:
            continue
        visited.add(id(node))
        pending.extend(_iter_subschemas(node, with_definitions=False))
        ref = node.get("$ref")
        if not (isinstance(ref, str) and ref.startswith("#/")):
            continue
        parts = [
            part.replace("~1", "/").replace("~0", "~")
            for part in unquote(ref[2:]).split("/")
        ]
        definitions = collected.get(parts[0], {})
        if len(parts) > 1 and parts[1] in definitions:
            reached[parts[0]].add(parts[1])
            pending.append(_resolve_json_pointer(definitions[parts[1]], parts[2:]))
        else:
            pending.append(_resolve_json_pointer(schema, parts))
    return reached


def hoist_json_schema_defs(schema: Any) -> None:
    """Give root-relative ``$ref`` targets a root to resolve against when an
    embedded sub-schema (e.g. Pydantic ``model_json_schema()``) buried them."""
    if not isinstance(schema, dict):
        return
    keys = [key for key in ("$defs", "definitions") if key not in schema]
    if not keys:
        return
    collected: Dict[str, Dict[str, Any]] = {key: {} for key in keys}

    def collect(node: Any) -> bool:
        if not isinstance(node, dict):
            return True
        if node is not schema and ("$id" in node or "id" in node):
            return False
        for key in keys:
            nested = node.get(key)
            if isinstance(nested, dict):
                for name, definition in nested.items():
                    if name in collected[key] and collected[key][name] != definition:
                        return False
                    collected[key][name] = definition
        return all(
            collect(child) for child in _iter_subschemas(node, with_definitions=True)
        )

    if not collect(schema):
        return
    # Unreached definitions stay nested: promoted, they would collide with other
    # tools' same-named definitions in the required-choice merge.
    reached = _reachable_definitions(schema, collected)
    for key in keys:
        needed = {
            name: definition
            for name, definition in collected[key].items()
            if name in reached[key]
        }
        if needed:
            schema[key] = deepcopy(needed)


def _find_common_prefix(s1: str, s2: str) -> str:
    prefix = ""
    min_length = min(len(s1), len(s2))
    for i in range(0, min_length):
        if s1[i] == s2[i]:
            prefix += s1[i]
        else:
            break
    return prefix


def _partial_json_loads(input_str: str, flags: Allow) -> Tuple[Any, int]:
    """
    Parse incomplete or partial JSON strings commonly encountered during streaming.

    Args:
        input_str (str): The potentially incomplete JSON string to parse.
        flags (Allow): Bitwise flags controlling what types of partial data are allowed.
            Common flags include:
            - Allow.STR: Allow partial strings (e.g., '"hello wo' -> 'hello wo')
            - Allow.OBJ: Allow partial objects (e.g., '{"key":' -> {'key': None})
            - Allow.ARR: Allow partial arrays (e.g., '[1, 2,' -> [1, 2])
            - Allow.ALL: Allow all types of partial data

    Returns:
        Tuple[Any, int]: A tuple containing:
            - parsed_object: The Python object parsed from the JSON
            - consumed_length: Number of characters consumed from input_str
    """
    try:
        return (partial_json_parser.loads(input_str, flags), len(input_str))
    except (JSONDecodeError, IndexError) as e:
        msg = getattr(e, "msg", str(e))
        if "Extra data" in msg or "pop from empty list" in msg:
            start = WHITESPACE.match(input_str, 0).end()
            obj, end = JSONDecoder().raw_decode(input_str, start)
            return obj, end
        raise
    except AssertionError as e:
        # partial_json_parser.fix_fast() asserts on some partial/ambiguous inputs
        # (e.g. trailing non-whitespace after an otherwise-fixable prefix) instead
        # of signaling "incomplete". Convert to JSONDecodeError so streaming
        # callers treat it as not-yet-complete (wait for more tokens) rather than
        # raising and failing the request.
        raise JSONDecodeError(
            "partial_json_parser assertion (treat as incomplete)", input_str, 0
        ) from e


def _is_complete_json(input_str: str) -> bool:
    try:
        loads_json(input_str)
        return True
    except JSONDecodeError:
        return False


# ``warnings.catch_warnings`` mutates the *process-global* warning filters and
# is therefore not thread-safe (CPython docs). Tool-call parsing runs on the
# request path and may execute concurrently, so the enter/eval/restore window
# is serialized. These helpers are microsecond-cheap; the lock has no perf impact.
_safe_ast_lock = threading.Lock()


def _run_ast_quiet(fn, *args):
    """Run an ``ast`` function with invalid-escape warnings suppressed.

    CPython parses invalid escapes (e.g. ``"\\d+"``) with the backslash kept
    and only emits a warning, so the parsed value is already correct —
    promoting the warning to an error would drop otherwise-valid tool calls.

    Holds ``_safe_ast_lock`` because ``catch_warnings`` touches global state."""
    with _safe_ast_lock, warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=SyntaxWarning)
        warnings.filterwarnings("ignore", category=DeprecationWarning)
        return fn(*args)


def safe_literal_eval(value: str) -> Any:
    return _run_ast_quiet(ast.literal_eval, value)


def safe_ast_parse(source: str) -> ast.Module:
    return _run_ast_quiet(ast.parse, source)


def _get_tool_schema_defs(tools: List[Tool], key: str = "$defs") -> dict:
    """
    Get consolidated definitions under ``key`` from all tools, validating for conflicts.

    Args:
        tools: List of tools to process
        key: Definitions keyword, ``$defs`` or legacy ``definitions``

    Returns:
        Dictionary of consolidated definitions from all tools

    Raises:
        ValueError: If conflicting definitions are found
    """
    all_defs = {}
    for tool in tools:
        if not isinstance(tool.function.parameters, dict):
            continue
        defs = tool.function.parameters.get(key, {})
        for def_name, def_schema in defs.items():
            if def_name in all_defs and all_defs[def_name] != def_schema:
                raise ValueError(
                    f"Tool definition '{def_name}' has "
                    "multiple schemas, which is not "
                    "supported."
                )
            else:
                all_defs[def_name] = def_schema
    return all_defs


def _get_tool_schema(tool: Tool) -> dict:
    return {
        "properties": {
            "name": {"type": "string", "enum": [tool.function.name]},
            "parameters": (
                tool.function.parameters
                if tool.function.parameters
                else {"type": "object", "properties": {}}
            ),
        },
        "required": ["name", "parameters"],
    }


def get_schema_properties(schema: Any) -> Dict[str, Any]:
    """Top-level ``properties`` of a tool ``parameters`` schema, descending
    into ``anyOf``/``oneOf``/``allOf`` branches when the top level declares
    none (legal JSON Schema, e.g. discriminated-union arguments)."""
    if not isinstance(schema, dict):
        return {}
    properties = schema.get("properties")
    if isinstance(properties, dict):
        return properties
    merged: Dict[str, Any] = {}
    for keyword in ("anyOf", "oneOf", "allOf"):
        branches = schema.get(keyword)
        if isinstance(branches, list):
            for branch in branches:
                for key, value in get_schema_properties(branch).items():
                    merged.setdefault(key, value)
    return merged


def _enum_value_types(values: list) -> Iterable[str]:
    for value in values:
        if value is None:
            yield "null"
        elif isinstance(value, bool):
            yield "boolean"
        elif isinstance(value, int):
            yield "integer"
        elif isinstance(value, float):
            yield "number"
        elif isinstance(value, str):
            yield "string"
        elif isinstance(value, list):
            yield "array"
        elif isinstance(value, dict):
            yield "object"


def extract_types_from_schema(schema: Any) -> list[str]:
    """Collect candidate types for tool argument coercion, defaulting to string."""
    if not isinstance(schema, dict):
        return ["string"]

    types: set[str] = set()
    declared = schema.get("type")
    if isinstance(declared, str):
        types.add(declared)
    elif isinstance(declared, list):
        types.update(t for t in declared if isinstance(t, str))

    enum = schema.get("enum")
    if isinstance(enum, list):
        types.update(_enum_value_types(enum))

    for keyword in ("anyOf", "oneOf", "allOf"):
        branches = schema.get(keyword)
        if isinstance(branches, list):
            for branch in branches:
                types.update(extract_types_from_schema(branch))
    return list(types) if types else ["string"]


def infer_type_from_json_schema(schema: Dict[str, Any]) -> Optional[str]:
    """
    Infer the primary type of a parameter from JSON Schema.

    Supports complex JSON Schema structures including:
    - Direct type field (including type arrays)
    - anyOf/oneOf: parameter can be any of multiple types
    - enum: parameter must be one of enum values
    - allOf: parameter must satisfy all type definitions
    - properties: inferred as object type
    - items: inferred as array type

    Args:
        schema: JSON Schema definition

    Returns:
        Inferred type ('string', 'number', 'object', 'array', etc.) or None
    """
    if not isinstance(schema, dict):
        return None

    # Priority 1: Direct type field (including type arrays)
    if "type" in schema:
        type_value = schema["type"]
        if isinstance(type_value, str):
            return type_value
        elif isinstance(type_value, list) and type_value:
            # Handle type arrays: return first non-null type
            non_null_types = [t for t in type_value if t != "null"]
            if non_null_types:
                return non_null_types[0]
            return "string"  # If only null, default to string

    # Priority 2: Handle anyOf/oneOf
    if "anyOf" in schema or "oneOf" in schema:
        schemas = schema.get("anyOf") or schema.get("oneOf")
        types = []

        if isinstance(schemas, list):
            for sub_schema in schemas:
                inferred_type = infer_type_from_json_schema(sub_schema)
                if inferred_type:
                    types.append(inferred_type)

            if types:
                # If all types are the same, return unified type
                if len(set(types)) == 1:
                    return types[0]
                # If it's an optional type, return original type.
                if len(set(types)) == 2 and "null" in types:
                    return [t for t in types if t != "null"][0]
                # When types differ, prioritize string (safest)
                if "string" in types:
                    return "string"
                # Otherwise return first type
                return types[0]

    # Priority 3: Handle enum (infer type from enum values)
    enum = schema.get("enum")
    if isinstance(enum, list):
        enum_types = set(_enum_value_types(enum))
        return enum_types.pop() if len(enum_types) == 1 else "string"

    # Priority 4: Handle allOf (must satisfy all types)
    if "allOf" in schema and isinstance(schema["allOf"], list):
        schemas = schema["allOf"]
        for sub_schema in schemas:
            inferred_type = infer_type_from_json_schema(sub_schema)
            if inferred_type and inferred_type != "string":
                return inferred_type
        return "string"

    # Priority 5: Infer object type
    if "properties" in schema:
        return "object"

    # Priority 6: Infer array type
    if "items" in schema:
        return "array"

    return None


def _parse_finite_float(value: str) -> float:
    number = float(value)
    if not math.isfinite(number):
        raise ValueError("Non-finite JSON number")
    return number


def _convert_to_number(value: str) -> Any:
    """Convert string to appropriate number type (int or float).

    Args:
        value: String value to convert

    Returns:
        Converted number or original string if conversion fails
    """
    try:
        if "." in value or "e" in value.lower():
            return float(value)
        else:
            return int(value)
    except (ValueError, AttributeError):
        return value


def convert_string_union_value(
    value: str, schema: Any, root_schema: Optional[dict] = None
) -> Any:
    """Decode a string-typed ``anyOf``/``oneOf`` value to its object/array when it
    validates against ``schema``; local ``$ref``s resolve against ``root_schema``."""
    if not (
        isinstance(schema, dict)
        and ("anyOf" in schema or "oneOf" in schema)
        and value.lstrip().startswith(("{", "["))
    ):
        return value
    try:
        decoded = json.loads(
            value,
            parse_constant=_parse_finite_float,
            parse_float=_parse_finite_float,
        )
        if isinstance(decoded, (dict, list)) and Draft202012Validator(
            root_schema if root_schema is not None else schema,
            registry=Registry(),
        ).evolve(schema=schema).is_valid(decoded):
            return decoded
    except Exception as exc:
        logger.debug(
            "Structured union conversion failed (%s); preserving the original string.",
            type(exc).__name__,
        )
    return value


def get_json_schema_constraint(
    tools: List[Tool],
    tool_choice: Union[ToolChoice, Literal["required"]],
    parallel_tool_calls: bool = True,
) -> Optional[dict]:
    """
    Get the JSON schema constraint for the specified tool choice.

    Args:
        tool_choice: The tool choice specification
        parallel_tool_calls: If False, constrain to exactly one tool call (maxItems=1)

    Returns:
        JSON schema dict, or None if no valid tools found
    """

    if isinstance(tool_choice, ToolChoice):
        # For specific function choice, return the user's parameters schema directly
        fn_name = tool_choice.function.name
        for tool in tools:
            if tool.function.name == fn_name:
                schema = {
                    "type": "array",
                    "minItems": 1,
                    "items": _get_tool_schema(tool),
                }
                if not parallel_tool_calls:
                    schema["maxItems"] = 1
                for key in ("$defs", "definitions"):
                    tool_defs = _get_tool_schema_defs([tool], key=key)
                    if tool_defs:
                        schema[key] = tool_defs
                return schema
        return None
    elif tool_choice == "required":
        json_schema = {
            "type": "array",
            "minItems": 1,
            "items": {
                "type": "object",
                "anyOf": [_get_tool_schema(tool) for tool in tools],
            },
        }
        if not parallel_tool_calls:
            json_schema["maxItems"] = 1
        json_schema_defs = _get_tool_schema_defs(tools)
        if json_schema_defs:
            json_schema["$defs"] = json_schema_defs
        return json_schema

    return None


def strip_structural_tag_excludes(structural_tag: Any, tokens: Iterable[str]) -> None:
    """Remove ``tokens`` from every free-text ``excludes`` list in a structural
    tag, in place.

    xgrammar's builtin tags forbid the model's think tokens in free text. When
    SGLang's reasoning parser owns the reasoning section that exclusion only
    fights the model (e.g. an empty ``</think>`` emitted before prose).
    """
    tokens = set(tokens)
    if not tokens:
        return

    def visit(node: Any) -> None:
        if isinstance(node, list):
            for item in node:
                visit(item)
            return
        if isinstance(node, dict):
            excludes = node.get("excludes")
            if isinstance(excludes, list):
                node["excludes"] = [s for s in excludes if s not in tokens]
            for key in ("format", "content", "tags", "elements"):
                if key in node:
                    visit(node[key])
            return
        if not isinstance(node, BaseModel):
            return
        # Read fields from __dict__: hasattr on an absent pydantic field raises
        # and catches an AttributeError, which made this walk slow.
        fields = node.__dict__
        excludes = fields.get("excludes")
        if isinstance(excludes, list):
            node.excludes = [s for s in excludes if s not in tokens]
        for key in ("format", "content", "tags", "elements"):
            if key in fields:
                visit(fields[key])

    visit(structural_tag)
