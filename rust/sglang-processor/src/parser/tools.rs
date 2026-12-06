//! The tool schemas shared by output parsing and constrained generation.

use std::collections::{HashMap, HashSet};
use std::pin::Pin;
use std::sync::{Arc, Mutex, PoisonError};

use dynamo_parsers::parsers::get_tool_parser_map;
use dynamo_parsers::tool_calling::jail::{Annotated, apply_tool_calling_jail};
use dynamo_parsers::{
    CalledFunction, StructuralTagBuilder, StructuralTagSchemaMode, ToolCallFormatBuildContext,
    ToolCallResponse, ToolCallType, ToolChoice, ToolDefinition, TriggeredTagsConfig,
    try_tool_call_parse_aggregate_finalize,
};
use dynamo_protocols::types::{
    ChatCompletionMessageContent, ChatCompletionMessageToolCallChunk, ChatCompletionRequestMessage,
    ChatCompletionTool, ChatCompletionToolChoiceOption, CreateChatCompletionStreamResponse,
    FinishReason, FunctionCallStream, FunctionObject, FunctionType,
};
use futures::{Stream, StreamExt};
use serde_json::Value;

use super::ChatToolCallDelta;
use crate::ProcessorError;
use crate::beam_format::{
    BeamStopSettlementConfig, beam_json_param_keys, beam_supports_tool_call_structural_tag,
    beam_tool_choice_structural_tag_opt, beam_turn_structural_tag, hoist_json_schema_defs,
    settle_beam_stop,
};
use crate::py::{python_json, python_json_reencode};
use crate::tool_call::{
    ToolDetector, beam_open_tool_call_closer as open_beam_call_closer, tool_call_id, tool_detector,
    tool_detector_with_prefix,
};

/// Collect top-level and dynamic system-message tools without moving their
/// declarations in the prompt. Dynamic tools accept wrapped OpenAI declarations
/// or bare function schemas, as Dynamo's Kimi formatter does.
pub fn chat_tool_definitions(
    tools: Option<&[ChatCompletionTool]>,
    messages: &[ChatCompletionRequestMessage],
) -> Result<Vec<ToolDefinition>, ProcessorError> {
    let mut definitions: Vec<_> = tools
        .into_iter()
        .flatten()
        .map(|tool| definition(tool.function.clone()))
        .collect();
    for message in messages {
        let ChatCompletionRequestMessage::System(system) = message else {
            continue;
        };
        for tool in system.tools.iter().flatten() {
            let function = if tool.get("type").is_some() || tool.get("function").is_some() {
                serde_json::from_value::<ChatCompletionTool>(tool.clone()).map(|tool| tool.function)
            } else {
                serde_json::from_value::<FunctionObject>(tool.clone())
            }
            .map_err(|error| {
                ProcessorError::InvalidRequest(format!("invalid system-message tool: {error}"))
            })?;
            definitions.push(definition(function));
        }
    }
    Ok(definitions)
}

fn definition(function: FunctionObject) -> ToolDefinition {
    ToolDefinition {
        name: function.name,
        parameters: function.parameters,
        strict: function.strict,
    }
}

/// Map SGLang tool-parser aliases onto Dynamo's tool-parser names.
pub fn dynamo_tool_parser_name(parser: &str) -> &str {
    match parser {
        "llama3" => "llama3_json",
        "qwen" => "qwen25",
        "glm" => "glm47",
        other => other,
    }
}

/// The sampling constraint a `tool_choice` turns into.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ToolConstraint {
    StructuralTag(String),
    JsonSchema(String),
}

/// Map the OpenAI `tool_choice` onto Dynamo's; a missing choice is `auto`.
pub fn dynamo_tool_choice(choice: &Option<ChatCompletionToolChoiceOption>) -> ToolChoice {
    match choice {
        Some(ChatCompletionToolChoiceOption::None) => ToolChoice::None,
        Some(ChatCompletionToolChoiceOption::Required) => ToolChoice::Required,
        Some(ChatCompletionToolChoiceOption::Named(choice)) => {
            ToolChoice::Named(choice.function.name.clone())
        }
        Some(ChatCompletionToolChoiceOption::Auto) | None => ToolChoice::Auto,
    }
}

/// Validate `tool_choice` against `tools`, then build its constraint when a
/// tool `parser` is configured: the parser's structural tag if it has one,
/// else a JSON-schema array of `{name, parameters}` for `required`/named.
pub fn tool_constraint(
    parser: Option<&str>,
    tool_choice: &ToolChoice,
    tools: &[ToolDefinition],
    parallel_tool_calls: Option<bool>,
) -> Result<Option<ToolConstraint>, ProcessorError> {
    if *tool_choice == ToolChoice::None {
        return Ok(None);
    }
    if *tool_choice == ToolChoice::Required && tools.is_empty() {
        return Err("tool_choice is \"required\" but tools is empty".into());
    }
    if let ToolChoice::Named(name) = tool_choice
        && !tools.iter().any(|tool| &tool.name == name)
    {
        return Err(format!("tool named \"{name}\" in tool_choice is not present in tools").into());
    }

    let Some(parser) = parser else {
        return Ok(None);
    };
    if parser == "beam" {
        let all_tools: Vec<(&str, Option<&Value>, bool)> = tools
            .iter()
            .map(|t| {
                (
                    t.name.as_str(),
                    t.parameters.as_ref(),
                    t.strict.unwrap_or(false),
                )
            })
            .collect();
        match tool_choice {
            ToolChoice::Required => {
                if all_tools.is_empty() {
                    return Ok(None);
                }
                let parallel = parallel_tool_calls != Some(false);
                if let Some(tag) = beam_tool_choice_structural_tag_opt(&all_tools, parallel, false)?
                {
                    return Ok(Some(ToolConstraint::StructuralTag(tag)));
                }
                // Explicit `strict: true` tool cannot use XML: fall through to generic `json_schema`.
            }
            ToolChoice::Named(name) => {
                // `beam_detector.py:39-42`: named calls fall back if ANY declared tool cannot use native format.
                if beam_supports_tool_call_structural_tag(&all_tools) {
                    let selected: Vec<(&str, Option<&Value>, bool)> = all_tools
                        .into_iter()
                        .filter(|&(tool_name, _, _)| tool_name == name)
                        .collect();
                    if selected.is_empty() {
                        return Ok(None);
                    }
                    if let Some(tag) = beam_tool_choice_structural_tag_opt(&selected, false, false)?
                    {
                        return Ok(Some(ToolConstraint::StructuralTag(tag)));
                    }
                }
                // Fall through to generic `json_schema`.
            }
            ToolChoice::Auto => {
                let strict_requested = tools.iter().any(|t| t.strict == Some(true));
                let parallel = parallel_tool_calls != Some(false);
                if !all_tools.is_empty() && (strict_requested || !parallel) {
                    let tag = beam_turn_structural_tag(&all_tools, parallel, false)?;
                    return Ok(Some(ToolConstraint::StructuralTag(tag)));
                }
                return Ok(None);
            }
            ToolChoice::None => return Ok(None),
        }
    }
    let parser_name = dynamo_tool_parser_name(parser);
    if parser != "beam" {
        let config = get_tool_parser_map().get(parser_name).ok_or_else(|| {
            format!("tool-call parser `{parser_name}` is not supported by Dynamo")
        })?;
        let builder = config.structural_tag_builder.clone().or_else(|| {
            (parser_name == "llama3_json"
                && *tool_choice == ToolChoice::Auto
                && tools.iter().any(|tool| tool.strict.unwrap_or(false)))
            .then(|| {
                StructuralTagBuilder::TriggeredTags(TriggeredTagsConfig {
                    begin_template: r#"<|python_tag|>{"name":"{name}", "arguments":"#.to_string(),
                    end_template: "}".to_string(),
                    triggers: vec!["<|python_tag|>".to_string()],
                    content_style: Default::default(),
                    tool_call_ban_tokens: Vec::new(),
                    reasoning_end: None,
                })
            })
        });
        if let Some(builder) = builder
            && let Some(tag) = builder
                .build_tool_call_format(&ToolCallFormatBuildContext {
                    tool_choice,
                    tools,
                    parallel_tool_calls,
                    schema_mode: StructuralTagSchemaMode::Auto,
                    starts_in_reasoning: false,
                })
                .map_err(|error| ProcessorError::InvalidRequest(error.to_string()))?
        {
            return Ok(Some(ToolConstraint::StructuralTag(tag.to_string())));
        }
    }

    let selected: Vec<_> = match tool_choice {
        ToolChoice::Required => tools.iter().collect(),
        ToolChoice::Named(name) => tools.iter().filter(|tool| tool.name == *name).collect(),
        _ => return Ok(None),
    };
    let mut prepared_params: Vec<Value> = selected
        .iter()
        .map(|tool| {
            let mut params = tool
                .parameters
                .clone()
                .unwrap_or_else(|| serde_json::json!({"type": "object", "properties": {}}));
            hoist_json_schema_defs(&mut params);
            params
        })
        .collect();
    // `function_call/utils.py:667-687`: named choice lifts `$defs` and `definitions`;
    // `required` merges `$defs` only so distinct unused legacy `definitions` do not collide.
    let lift_keys: &[&str] = match tool_choice {
        ToolChoice::Named(_) => &["$defs", "definitions"],
        _ => &["$defs"],
    };
    let mut root_defs = serde_json::Map::new();
    let mut root_definitions = serde_json::Map::new();
    for params in &prepared_params {
        let Some(params_obj) = params.as_object() else {
            continue;
        };
        for &key in lift_keys {
            let target = if key == "$defs" {
                &mut root_defs
            } else {
                &mut root_definitions
            };
            let Some(defs) = params_obj.get(key).and_then(Value::as_object) else {
                continue;
            };
            for (name, def) in defs {
                if let Some(existing) = target.get(name) {
                    if existing != def {
                        return Err(ProcessorError::InvalidRequest(format!(
                            "Tool definition '{name}' has multiple schemas, which is not supported."
                        )));
                    }
                } else {
                    target.insert(name.clone(), def.clone());
                }
            }
        }
    }
    let schemas = selected
        .into_iter()
        .zip(prepared_params.drain(..))
        .map(|(tool, params)| {
            serde_json::json!({
                "properties": {
                    "name": {"type": "string", "enum": [tool.name]},
                    "parameters": params,
                },
                "required": ["name", "parameters"],
            })
        })
        .collect::<Vec<_>>();
    let items = if schemas.len() == 1 {
        schemas.into_iter().next().expect("one schema")
    } else {
        serde_json::json!({"type": "object", "anyOf": schemas})
    };
    let mut schema = serde_json::json!({"type": "array", "minItems": 1, "items": items});
    if parallel_tool_calls == Some(false) {
        schema["maxItems"] = serde_json::json!(1);
    }
    if !root_defs.is_empty() {
        schema["$defs"] = Value::Object(root_defs);
    }
    if !root_definitions.is_empty() {
        schema["definitions"] = Value::Object(root_definitions);
    }
    Ok(Some(ToolConstraint::JsonSchema(schema.to_string())))
}

/// Special tokens a parser leaves as content after a call; they are dropped.
pub(super) fn post_tool_terminal_markers(parser: Option<&str>) -> &'static [&'static str] {
    match parser.map(dynamo_tool_parser_name) {
        Some("qwen25") => &["<|im_end|>"],
        Some("glm47") => &["<|user|>", "<|endoftext|>", "<|observation|>"],
        _ => &[],
    }
}

type ChunkStream =
    Pin<Box<dyn Stream<Item = Annotated<CreateChatCompletionStreamResponse>> + Send>>;

/// The tools as the request lists them, which SGLang's detectors read.
fn tool_values(tools: Option<&[ToolDefinition]>) -> Vec<Value> {
    tools
        .into_iter()
        .flatten()
        .map(|tool| {
            serde_json::json!({
                "type": "function",
                "function": {"name": tool.name, "parameters": tool.parameters, "strict": tool.strict},
            })
        })
        .collect()
}

/// Non-string JSON-typed parameter keys per tool for constrained Beam requests
/// (`parser/chat_parsing/response_parser.py:ResponseParser._json_keys`).
pub fn beam_json_param_keys_from_defs(
    tools: Option<&[ToolDefinition]>,
) -> HashMap<String, HashSet<String>> {
    beam_json_param_keys(&tool_values(tools))
}

/// Closer to append when a constrained Beam call is left open on a stop token
/// (`parser/response_template.py:ResponseTemplateToolDetector.open_call_closer`).
pub fn beam_open_tool_call_closer(
    text: &str,
    tools: Option<&[ToolDefinition]>,
    constrained: bool,
) -> Option<&'static str> {
    open_beam_call_closer(text, &tool_values(tools), constrained)
}

/// Apply Beam stop-token settlement using typed `ToolDefinition`s
/// (`entrypoints/openai/serving_chat.py:_settle_response_template_stop`).
pub fn settle_beam_stop_with_defs(
    config: &BeamStopSettlementConfig,
    text: &mut String,
    full_raw_output: &str,
    finish_type: Option<&str>,
    matched_stop_token_id: Option<i64>,
    tools: Option<&[ToolDefinition]>,
) {
    let vals = tool_values(tools);
    settle_beam_stop(
        config,
        text,
        full_raw_output,
        finish_type,
        matched_stop_token_id,
        &vals,
    );
}

fn forward_unknown_tools() -> bool {
    std::env::var("SGLANG_FORWARD_UNKNOWN_TOOLS")
        .ok()
        .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes"))
}

fn scan_json_value_slice(text: &str, mut pos: usize) -> Option<(&str, usize)> {
    let bytes = text.as_bytes();
    while pos < bytes.len() && bytes[pos].is_ascii_whitespace() {
        pos += 1;
    }
    let start = pos;
    let &first = bytes.get(pos)?;
    match first {
        b'"' => {
            pos += 1;
            let mut escape = false;
            while pos < bytes.len() {
                let b = bytes[pos];
                pos += 1;
                if escape {
                    escape = false;
                } else if b == b'\\' {
                    escape = true;
                } else if b == b'"' {
                    return Some((&text[start..pos], pos));
                }
            }
            None
        }
        b'{' | b'[' => {
            let mut depth = 0usize;
            let mut in_string = false;
            let mut escape = false;
            while pos < bytes.len() {
                let b = bytes[pos];
                pos += 1;
                if in_string {
                    if escape {
                        escape = false;
                    } else if b == b'\\' {
                        escape = true;
                    } else if b == b'"' {
                        in_string = false;
                    }
                } else {
                    match b {
                        b'"' => in_string = true,
                        b'{' | b'[' => depth += 1,
                        b'}' | b']' => {
                            depth = depth.saturating_sub(1);
                            if depth == 0 {
                                return Some((&text[start..pos], pos));
                            }
                        }
                        _ => {}
                    }
                }
            }
            None
        }
        _ => {
            while pos < bytes.len()
                && !matches!(
                    bytes[pos],
                    b',' | b'}' | b']' | b' ' | b'\t' | b'\r' | b'\n'
                )
            {
                pos += 1;
            }
            (pos > start).then_some((&text[start..pos], pos))
        }
    }
}

/// Extract `(name, raw_params_json)` pairs from a forced JSON tool object or array
/// without decoding parameter numbers through `serde_json::Value` (preserving arbitrary-
/// precision integers > `u64::MAX`, matching Python `json.loads` / `json.dumps`).
fn extract_raw_tool_calls(text: &str) -> Option<Vec<(String, Option<&str>)>> {
    let bytes = text.as_bytes();
    let skip_ws = |mut p: usize| {
        while p < bytes.len() && bytes[p].is_ascii_whitespace() {
            p += 1;
        }
        p
    };
    let parse_object = |mut pos: usize| -> Option<((String, Option<&str>), usize)> {
        if *bytes.get(pos)? != b'{' {
            return None;
        }
        pos = skip_ws(pos + 1);
        let mut name: Option<String> = None;
        let mut parameters: Option<&str> = None;
        let mut arguments: Option<&str> = None;
        if *bytes.get(pos)? == b'}' {
            return None;
        }
        loop {
            let (key_raw, next) = scan_json_value_slice(text, pos)?;
            let key = serde_json::from_str::<String>(key_raw).ok()?;
            pos = skip_ws(next);
            if *bytes.get(pos)? != b':' {
                return None;
            }
            let (val_raw, next) = scan_json_value_slice(text, pos + 1)?;
            match key.as_str() {
                "name" => name = Some(serde_json::from_str::<String>(val_raw).ok()?),
                "parameters" => parameters = Some(val_raw),
                "arguments" => arguments = Some(val_raw),
                _ => {
                    python_json_reencode(val_raw)?;
                }
            }
            pos = skip_ws(next);
            match *bytes.get(pos)? {
                b',' => pos = skip_ws(pos + 1),
                b'}' => {
                    pos += 1;
                    break;
                }
                _ => return None,
            }
        }
        Some(((name?, parameters.or(arguments)), pos))
    };

    let mut pos = skip_ws(0);
    let &first = bytes.get(pos)?;
    let mut calls = Vec::new();
    match first {
        b'{' => {
            let (call, next) = parse_object(pos)?;
            pos = skip_ws(next);
            if pos != bytes.len() {
                return None;
            }
            calls.push(call);
        }
        b'[' => {
            pos = skip_ws(pos + 1);
            if *bytes.get(pos)? == b']' {
                pos = skip_ws(pos + 1);
                return (pos == bytes.len()).then_some(calls);
            }
            loop {
                let (call, next) = parse_object(pos)?;
                calls.push(call);
                pos = skip_ws(next);
                match *bytes.get(pos)? {
                    b',' => pos = skip_ws(pos + 1),
                    b']' => {
                        pos = skip_ws(pos + 1);
                        break;
                    }
                    _ => return None,
                }
            }
            if pos != bytes.len() {
                return None;
            }
        }
        _ => return None,
    }
    Some(calls)
}

/// Parse a generic forced-tool JSON object or array (`{"name": ..., "parameters": ...}` or
/// `[{"name": ..., "parameters": ...}]`) when `required`/named falls back from native
/// structural tags to `json_schema` (`entrypoints/openai/serving_chat.py:3365-3409`).
/// Preserves unknown tool names, arbitrary-precision integers, and Python
/// `json.dumps(..., ensure_ascii=False)` formatting (including quoted JSON strings).
pub fn parse_json_array_tool_calls(text: &str) -> Option<Vec<ToolCallResponse>> {
    let raw_calls = extract_raw_tool_calls(text.trim())?;
    let mut calls = Vec::with_capacity(raw_calls.len());
    for (name, params_raw) in raw_calls {
        let arguments = match params_raw {
            Some(raw) => python_json_reencode(raw)?,
            None => "{}".to_owned(),
        };
        calls.push(ToolCallResponse {
            id: tool_call_id(),
            tp: ToolCallType::Function,
            function: CalledFunction { name, arguments },
        });
    }
    Some(calls)
}

/// Longest UTF-8-safe common prefix byte length of `a` and `b`
/// (`function_call/utils.py:_find_common_prefix`).
fn common_prefix_len(a: &str, b: &str) -> usize {
    let mut len = 0;
    for (ca, cb) in a.chars().zip(b.chars()) {
        if ca != cb {
            break;
        }
        len += ca.len_utf8();
    }
    len
}

/// Best-effort partial JSON re-encoder preserving arbitrary-precision integers and Python
/// `json.dumps(..., ensure_ascii=False)` formatting (`function_call/utils.py:_partial_json_loads`).
fn parse_partial_json_reencode(raw: &str) -> Option<String> {
    if let Some(dumped) = python_json_reencode(raw) {
        return Some(dumped);
    }
    let bytes = raw.as_bytes();
    let mut stack: Vec<(u8, usize)> = Vec::new();
    let mut last_comma_at_top: Vec<Option<usize>> = Vec::new();
    let mut in_string = false;
    let mut escape = false;
    for (i, &b) in bytes.iter().enumerate() {
        if in_string {
            if escape {
                escape = false;
            } else if b == b'\\' {
                escape = true;
            } else if b == b'"' {
                in_string = false;
            }
        } else {
            match b {
                b'"' => in_string = true,
                b'{' | b'[' => {
                    stack.push((b, i));
                    last_comma_at_top.push(None);
                }
                b'}' | b']' => {
                    stack.pop();
                    last_comma_at_top.pop();
                }
                b',' => {
                    if let Some(slot) = last_comma_at_top.last_mut() {
                        *slot = Some(i);
                    }
                }
                _ => {}
            }
        }
    }
    let close_from =
        |prefix: &str, close_string: bool, brackets: &[(u8, usize)]| -> Option<String> {
            let mut s = prefix.to_owned();
            if close_string {
                if s.ends_with('\\') {
                    let trailing_bs = s.bytes().rev().take_while(|&b| b == b'\\').count();
                    if trailing_bs % 2 == 1 {
                        s.pop();
                    }
                }
                s.push('"');
            }
            let mut trimmed = s.trim_end().to_owned();
            while trimmed.ends_with(',') || trimmed.ends_with(':') {
                trimmed.pop();
                trimmed = trimmed.trim_end().to_owned();
            }
            for &(open, _) in brackets.iter().rev() {
                trimmed.push(if open == b'{' { '}' } else { ']' });
            }
            python_json_reencode(&trimmed)
        };
    if let Some(dumped) = close_from(raw, in_string, &stack) {
        return Some(dumped);
    }
    // Trim incomplete trailing member/element back to the last comma or container opener.
    if let Some(Some(comma_pos)) = last_comma_at_top.last()
        && let Some(dumped) = close_from(&raw[..*comma_pos], false, &stack)
    {
        return Some(dumped);
    }
    if let Some(&(_, open_pos)) = stack.last()
        && let Some(dumped) = close_from(&raw[..=open_pos], false, &stack)
    {
        return Some(dumped);
    }
    None
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum JsonTopState {
    Start,
    InArray,
    InObject { is_array: bool },
    Done,
    NotToolJson,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum JsonFieldState {
    ExpectKeyOrEnd,
    ExpectColon(JsonKeyKind),
    ExpectNameValue,
    ExpectParamsStart,
    StreamComposite {
        depth: usize,
        in_string: bool,
        escape: bool,
    },
    StreamString,
    StreamLiteral,
    SkipValue {
        depth: usize,
        in_string: bool,
        escape: bool,
        started: bool,
    },
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum JsonKeyKind {
    Name,
    Parameters,
    Other,
}

/// Incremental JSON object/array tool-call stream parser emitting Python
/// `json.dumps(..., ensure_ascii=False)` formatted deltas
/// (`function_call/base_format_detector.py:80-99, 249-315`).
struct JsonToolStreamParser {
    known_tools: Option<HashSet<String>>,
    forward_unknown: bool,
    buf: String,
    pos: usize,
    top: JsonTopState,
    field: JsonFieldState,
    next_tool_index: u32,
    emitted_any: bool,
    cur_index: Option<u32>,
    cur_name: Option<String>,
    cur_skip: bool,
    cur_raw_params: String,
    cur_prev_args_json: Option<String>,
    cur_streamed_args: String,
    cur_pending_args: String,
    cur_args_started: bool,
}

impl JsonToolStreamParser {
    fn new(tools: Option<&[ToolDefinition]>) -> Self {
        Self {
            known_tools: tools.map(|defs| defs.iter().map(|t| t.name.clone()).collect()),
            forward_unknown: forward_unknown_tools(),
            buf: String::new(),
            pos: 0,
            top: JsonTopState::Start,
            field: JsonFieldState::ExpectKeyOrEnd,
            next_tool_index: 0,
            emitted_any: false,
            cur_index: None,
            cur_name: None,
            cur_skip: false,
            cur_raw_params: String::new(),
            cur_prev_args_json: None,
            cur_streamed_args: String::new(),
            cur_pending_args: String::new(),
            cur_args_started: false,
        }
    }

    fn accepts_tool(&self, name: &str) -> bool {
        self.forward_unknown
            || self
                .known_tools
                .as_ref()
                .is_none_or(|known| known.contains(name))
    }

    fn skip_ws(&mut self) {
        let bytes = self.buf.as_bytes();
        while self.pos < bytes.len() && bytes[self.pos].is_ascii_whitespace() {
            self.pos += 1;
        }
    }

    fn scan_json_string(&self, start: usize) -> Option<(String, usize)> {
        let bytes = self.buf.as_bytes();
        if start >= bytes.len() || bytes[start] != b'"' {
            return None;
        }
        let mut i = start + 1;
        let mut escape = false;
        while i < bytes.len() {
            let b = bytes[i];
            if escape {
                escape = false;
            } else if b == b'\\' {
                escape = true;
            } else if b == b'"' {
                let decoded = serde_json::from_str::<String>(&self.buf[start..=i]).ok()?;
                return Some((decoded, i + 1));
            }
            i += 1;
        }
        None
    }

    fn reset_current_object(&mut self) {
        self.cur_index = None;
        self.cur_name = None;
        self.cur_skip = false;
        self.cur_raw_params.clear();
        self.cur_prev_args_json = None;
        self.cur_streamed_args.clear();
        self.cur_pending_args.clear();
        self.cur_args_started = false;
        self.field = JsonFieldState::ExpectKeyOrEnd;
    }

    fn emit_args_delta(&mut self, delta: &str, out: &mut Vec<ChatCompletionMessageToolCallChunk>) {
        if delta.is_empty() || self.cur_skip {
            return;
        }
        if let Some(index) = self.cur_index {
            self.cur_streamed_args.push_str(delta);
            out.push(ChatCompletionMessageToolCallChunk {
                index,
                id: None,
                r#type: None,
                function: Some(FunctionCallStream {
                    name: None,
                    arguments: Some(delta.to_owned()),
                }),
                custom: None,
            });
        } else {
            self.cur_pending_args.push_str(delta);
        }
    }

    fn emit_formatted_params(
        &mut self,
        complete: bool,
        out: &mut Vec<ChatCompletionMessageToolCallChunk>,
    ) {
        if self.cur_skip {
            return;
        }
        let cur_json = if complete {
            python_json_reencode(&self.cur_raw_params)
        } else {
            parse_partial_json_reencode(&self.cur_raw_params)
        };
        let Some(cur_json) = cur_json else {
            return;
        };
        if self.cur_index.is_none() {
            if complete {
                self.cur_pending_args = cur_json;
            }
            return;
        }
        if complete {
            let sent = self.cur_streamed_args.len();
            if cur_json.len() > sent && cur_json.is_char_boundary(sent) {
                let diff = cur_json[sent..].to_owned();
                self.emit_args_delta(&diff, out);
            }
        } else {
            if let Some(prev) = &self.cur_prev_args_json
                && *prev != cur_json
            {
                let common = common_prefix_len(prev, &cur_json);
                let sent = self.cur_streamed_args.len();
                if common > sent && cur_json[..common].starts_with(&self.cur_streamed_args) {
                    let diff = cur_json[sent..common].to_owned();
                    self.emit_args_delta(&diff, out);
                }
            }
            self.cur_prev_args_json = Some(cur_json);
        }
    }

    fn feed(&mut self, chunk: &str) -> Vec<ChatCompletionMessageToolCallChunk> {
        self.buf.push_str(chunk);
        let mut out = Vec::new();
        loop {
            match self.top {
                JsonTopState::Done | JsonTopState::NotToolJson => break,
                JsonTopState::Start => {
                    self.skip_ws();
                    let Some(&b) = self.buf.as_bytes().get(self.pos) else {
                        break;
                    };
                    if b == b'[' {
                        self.pos += 1;
                        self.top = JsonTopState::InArray;
                    } else if b == b'{' {
                        self.pos += 1;
                        self.reset_current_object();
                        self.top = JsonTopState::InObject { is_array: false };
                    } else {
                        self.top = JsonTopState::NotToolJson;
                        break;
                    }
                }
                JsonTopState::InArray => {
                    self.skip_ws();
                    let Some(&b) = self.buf.as_bytes().get(self.pos) else {
                        break;
                    };
                    match b {
                        b',' => self.pos += 1,
                        b']' => {
                            self.pos += 1;
                            self.top = JsonTopState::Done;
                            break;
                        }
                        b'{' => {
                            self.pos += 1;
                            self.reset_current_object();
                            self.top = JsonTopState::InObject { is_array: true };
                        }
                        _ => {
                            self.top = JsonTopState::NotToolJson;
                            break;
                        }
                    }
                }
                JsonTopState::InObject { is_array } => match self.field {
                    JsonFieldState::ExpectKeyOrEnd => {
                        self.skip_ws();
                        let Some(&b) = self.buf.as_bytes().get(self.pos) else {
                            break;
                        };
                        match b {
                            b',' => self.pos += 1,
                            b'}' => {
                                self.pos += 1;
                                if let Some(index) = self.cur_index
                                    && !self.cur_args_started
                                    && !self.cur_skip
                                {
                                    out.push(ChatCompletionMessageToolCallChunk {
                                        index,
                                        id: None,
                                        r#type: None,
                                        function: Some(FunctionCallStream {
                                            name: None,
                                            arguments: Some("{}".to_owned()),
                                        }),
                                        custom: None,
                                    });
                                }
                                self.reset_current_object();
                                self.top = if is_array {
                                    JsonTopState::InArray
                                } else {
                                    JsonTopState::Done
                                };
                            }
                            b'"' => {
                                let Some((key, next)) = self.scan_json_string(self.pos) else {
                                    break;
                                };
                                self.pos = next;
                                let kind = match key.as_str() {
                                    "name" => JsonKeyKind::Name,
                                    "parameters" | "arguments" => JsonKeyKind::Parameters,
                                    _ => JsonKeyKind::Other,
                                };
                                self.field = JsonFieldState::ExpectColon(kind);
                            }
                            _ => {
                                self.top = JsonTopState::NotToolJson;
                                break;
                            }
                        }
                    }
                    JsonFieldState::ExpectColon(kind) => {
                        self.skip_ws();
                        let Some(&b) = self.buf.as_bytes().get(self.pos) else {
                            break;
                        };
                        if b != b':' {
                            self.top = JsonTopState::NotToolJson;
                            break;
                        }
                        self.pos += 1;
                        self.field = match kind {
                            JsonKeyKind::Name => JsonFieldState::ExpectNameValue,
                            JsonKeyKind::Parameters => JsonFieldState::ExpectParamsStart,
                            JsonKeyKind::Other => JsonFieldState::SkipValue {
                                depth: 0,
                                in_string: false,
                                escape: false,
                                started: false,
                            },
                        };
                    }
                    JsonFieldState::ExpectNameValue => {
                        self.skip_ws();
                        let Some(&b) = self.buf.as_bytes().get(self.pos) else {
                            break;
                        };
                        if b != b'"' {
                            self.top = JsonTopState::NotToolJson;
                            break;
                        }
                        let Some((name, next)) = self.scan_json_string(self.pos) else {
                            break;
                        };
                        self.pos = next;
                        if self.accepts_tool(&name) {
                            let idx = self.next_tool_index;
                            self.next_tool_index += 1;
                            self.cur_index = Some(idx);
                            self.cur_name = Some(name.clone());
                            self.emitted_any = true;
                            out.push(ChatCompletionMessageToolCallChunk {
                                index: idx,
                                id: Some(tool_call_id()),
                                r#type: Some(FunctionType::Function),
                                function: Some(FunctionCallStream {
                                    name: Some(name),
                                    arguments: Some(String::new()),
                                }),
                                custom: None,
                            });
                            if !self.cur_pending_args.is_empty() {
                                let buffered = std::mem::take(&mut self.cur_pending_args);
                                self.emit_args_delta(&buffered, &mut out);
                            }
                        } else {
                            self.cur_skip = true;
                            self.cur_pending_args.clear();
                        }
                        self.field = JsonFieldState::ExpectKeyOrEnd;
                    }
                    JsonFieldState::ExpectParamsStart => {
                        self.skip_ws();
                        let Some(&b) = self.buf.as_bytes().get(self.pos) else {
                            break;
                        };
                        self.cur_args_started = true;
                        self.cur_raw_params.clear();
                        self.cur_prev_args_json = None;
                        match b {
                            b'{' | b'[' => {
                                self.field = JsonFieldState::StreamComposite {
                                    depth: 0,
                                    in_string: false,
                                    escape: false,
                                };
                            }
                            b'"' => self.field = JsonFieldState::StreamString,
                            _ => self.field = JsonFieldState::StreamLiteral,
                        }
                    }
                    JsonFieldState::StreamComposite {
                        mut depth,
                        mut in_string,
                        mut escape,
                    } => {
                        let start = self.pos;
                        let bytes = self.buf.as_bytes();
                        let mut finished = false;
                        while self.pos < bytes.len() {
                            let b = bytes[self.pos];
                            self.pos += 1;
                            if in_string {
                                if escape {
                                    escape = false;
                                } else if b == b'\\' {
                                    escape = true;
                                } else if b == b'"' {
                                    in_string = false;
                                }
                            } else {
                                match b {
                                    b'"' => in_string = true,
                                    b'{' | b'[' => depth += 1,
                                    b'}' | b']' => {
                                        depth = depth.saturating_sub(1);
                                        if depth == 0 {
                                            finished = true;
                                            break;
                                        }
                                    }
                                    _ => {}
                                }
                            }
                        }
                        self.cur_raw_params.push_str(&self.buf[start..self.pos]);
                        self.emit_formatted_params(finished, &mut out);
                        if finished {
                            self.field = JsonFieldState::ExpectKeyOrEnd;
                        } else {
                            self.field = JsonFieldState::StreamComposite {
                                depth,
                                in_string,
                                escape,
                            };
                            break;
                        }
                    }
                    JsonFieldState::StreamString => {
                        let Some((decoded, next)) = self.scan_json_string(self.pos) else {
                            break;
                        };
                        self.pos = next;
                        let formatted = python_json(&Value::String(decoded), false);
                        self.emit_args_delta(&formatted, &mut out);
                        self.field = JsonFieldState::ExpectKeyOrEnd;
                    }
                    JsonFieldState::StreamLiteral => {
                        let start = self.pos;
                        let bytes = self.buf.as_bytes();
                        while self.pos < bytes.len()
                            && !matches!(
                                bytes[self.pos],
                                b',' | b'}' | b' ' | b'\t' | b'\r' | b'\n'
                            )
                        {
                            self.pos += 1;
                        }
                        if self.pos >= bytes.len() {
                            self.pos = start;
                            break;
                        }
                        let lit = &self.buf[start..self.pos];
                        let formatted = python_json_reencode(lit).unwrap_or_else(|| lit.to_owned());
                        self.emit_args_delta(&formatted, &mut out);
                        self.field = JsonFieldState::ExpectKeyOrEnd;
                    }
                    JsonFieldState::SkipValue {
                        mut depth,
                        mut in_string,
                        mut escape,
                        mut started,
                    } => {
                        if !started {
                            self.skip_ws();
                            let Some(&b) = self.buf.as_bytes().get(self.pos) else {
                                break;
                            };
                            started = true;
                            if !matches!(b, b'{' | b'[' | b'"') {
                                let bytes = self.buf.as_bytes();
                                while self.pos < bytes.len()
                                    && !matches!(
                                        bytes[self.pos],
                                        b',' | b'}' | b' ' | b'\t' | b'\r' | b'\n'
                                    )
                                {
                                    self.pos += 1;
                                }
                                if self.pos >= bytes.len() {
                                    break;
                                }
                                self.field = JsonFieldState::ExpectKeyOrEnd;
                                continue;
                            }
                        }
                        let bytes = self.buf.as_bytes();
                        let mut finished = false;
                        while self.pos < bytes.len() {
                            let b = bytes[self.pos];
                            self.pos += 1;
                            if in_string {
                                if escape {
                                    escape = false;
                                } else if b == b'\\' {
                                    escape = true;
                                } else if b == b'"' {
                                    in_string = false;
                                    if depth == 0 {
                                        finished = true;
                                        break;
                                    }
                                }
                            } else {
                                match b {
                                    b'"' => in_string = true,
                                    b'{' | b'[' => depth += 1,
                                    b'}' | b']' => {
                                        depth = depth.saturating_sub(1);
                                        if depth == 0 {
                                            finished = true;
                                            break;
                                        }
                                    }
                                    _ => {}
                                }
                            }
                        }
                        if finished {
                            self.field = JsonFieldState::ExpectKeyOrEnd;
                        } else {
                            self.field = JsonFieldState::SkipValue {
                                depth,
                                in_string,
                                escape,
                                started,
                            };
                            break;
                        }
                    }
                },
            }
        }
        out
    }

    fn finish_fallback(&self) -> Option<Vec<ToolCallResponse>> {
        if self.emitted_any || self.top == JsonTopState::Done {
            return None;
        }
        let calls = parse_json_array_tool_calls(&self.buf)?;
        Some(
            calls
                .into_iter()
                .filter(|call| self.accepts_tool(&call.function.name))
                .collect(),
        )
    }
}

/// Parse tool calls out of OpenAI stream chunks: SGLang's port for the names
/// `models/` lists, else Dynamo's jail.
pub fn tool_call_stream<S>(
    parser: &str,
    tool_choice: Option<ChatCompletionToolChoiceOption>,
    tools: Option<Vec<ToolDefinition>>,
    uses_tool_call_structural_tag: bool,
    stream: S,
) -> ChunkStream
where
    S: Stream<Item = Annotated<CreateChatCompletionStreamResponse>> + Send + 'static,
{
    tool_call_stream_with_skip(
        parser,
        tool_choice,
        tools,
        uses_tool_call_structural_tag,
        Arc::new(Mutex::new(HashSet::new())),
        stream,
    )
}

/// Like [`tool_call_stream`], but choices whose index is in `skip_choices` bypass
/// tool parsing (used when a constrained Beam answer channel already opened).
pub fn tool_call_stream_with_skip<S>(
    parser: &str,
    tool_choice: Option<ChatCompletionToolChoiceOption>,
    tools: Option<Vec<ToolDefinition>>,
    uses_tool_call_structural_tag: bool,
    skip_choices: Arc<Mutex<HashSet<u32>>>,
    stream: S,
) -> ChunkStream
where
    S: Stream<Item = Annotated<CreateChatCompletionStreamResponse>> + Send + 'static,
{
    tool_call_stream_with_prefix(
        parser,
        tool_choice,
        tools,
        uses_tool_call_structural_tag,
        skip_choices,
        String::new(),
        stream,
    )
}

/// Like [`tool_call_stream_with_skip`], priming constrained detectors with the
/// rendered prompt `prefix` (`parser/response_template.py:337, 824`).
pub fn tool_call_stream_with_prefix<S>(
    parser: &str,
    tool_choice: Option<ChatCompletionToolChoiceOption>,
    tools: Option<Vec<ToolDefinition>>,
    uses_tool_call_structural_tag: bool,
    skip_choices: Arc<Mutex<HashSet<u32>>>,
    prefix: String,
    stream: S,
) -> ChunkStream
where
    S: Stream<Item = Annotated<CreateChatCompletionStreamResponse>> + Send + 'static,
{
    let is_forced = matches!(
        tool_choice,
        Some(ChatCompletionToolChoiceOption::Required | ChatCompletionToolChoiceOption::Named(_))
    );
    if parser == "beam" && is_forced && !uses_tool_call_structural_tag {
        return Box::pin(async_stream::stream! {
            let mut parsers: HashMap<u32, JsonToolStreamParser> = HashMap::new();
            futures::pin_mut!(stream);
            while let Some(mut item) = stream.next().await {
                for choice in item.data.iter_mut().flat_map(|chunk| chunk.choices.iter_mut()) {
                    let state = parsers
                        .entry(choice.index)
                        .or_insert_with(|| JsonToolStreamParser::new(tools.as_deref()));
                    let mut deltas = if let Some(ChatCompletionMessageContent::Text(text)) =
                        choice.delta.content.take()
                    {
                        state.feed(&text)
                    } else {
                        Vec::new()
                    };
                    let mut emitted = state.emitted_any;
                    if choice.finish_reason.is_some() {
                        if let Some(calls) = state.finish_fallback() {
                            for (i, call) in calls.into_iter().enumerate() {
                                emitted = true;
                                deltas.push(ChatCompletionMessageToolCallChunk {
                                    index: i as u32,
                                    id: Some(call.id),
                                    r#type: Some(FunctionType::Function),
                                    function: Some(FunctionCallStream {
                                        name: Some(call.function.name),
                                        arguments: Some(call.function.arguments),
                                    }),
                                    custom: None,
                                });
                            }
                        } else if !emitted
                            && state.top != JsonTopState::Done
                            && !state.buf.is_empty()
                        {
                            choice.delta.content =
                                Some(ChatCompletionMessageContent::Text(state.buf.clone()));
                        }
                        parsers.remove(&choice.index);
                    }
                    if !deltas.is_empty() {
                        choice.delta.tool_calls = Some(deltas);
                    }
                    if emitted && choice.finish_reason == Some(FinishReason::Stop) {
                        choice.finish_reason = Some(FinishReason::ToolCalls);
                    }
                }
                yield item;
            }
        });
    }
    let tool_values = tool_values(tools.as_deref());
    let Some(_) = tool_detector(parser, &tool_values) else {
        let parser = dynamo_tool_parser_name(parser).to_owned();
        return Box::pin(apply_tool_calling_jail(
            Some(parser),
            tool_choice,
            tools,
            uses_tool_call_structural_tag,
            stream,
        ));
    };
    let parser = parser.to_owned();
    Box::pin(async_stream::stream! {
        let mut detectors: HashMap<u32, Box<dyn ToolDetector>> = HashMap::new();
        let mut called = HashSet::new();
        futures::pin_mut!(stream);
        while let Some(mut item) = stream.next().await {
            for choice in item.data.iter_mut().flat_map(|chunk| chunk.choices.iter_mut()) {
                let skip = skip_choices
                    .lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .contains(&choice.index);
                if skip {
                    continue;
                }
                let detector = detectors
                    .entry(choice.index)
                    .or_insert_with(|| {
                        tool_detector_with_prefix(
                            &parser,
                            &tool_values,
                            uses_tool_call_structural_tag,
                            &prefix,
                        )
                        .expect("checked")
                    });
                let text = match choice.delta.content.take() {
                    Some(ChatCompletionMessageContent::Text(text)) => text,
                    _ => String::new(),
                };
                let (normal, calls) = detector.parse_stream(&text, choice.finish_reason.is_some());
                choice.delta.content =
                    (!normal.is_empty()).then_some(ChatCompletionMessageContent::Text(normal));
                if !calls.is_empty() {
                    called.insert(choice.index);
                    // Python streams an id and name only for a non-empty name.
                    let calls = calls.into_iter().map(|call| {
                        let named = !call.name.is_empty();
                        ChatCompletionMessageToolCallChunk {
                            index: call.tool_index as u32,
                            id: named.then(tool_call_id),
                            r#type: Some(FunctionType::Function),
                            function: Some(FunctionCallStream {
                                name: named.then_some(call.name),
                                arguments: Some(call.parameters),
                            }),
                            custom: None,
                        }
                    });
                    choice.delta.tool_calls = Some(calls.collect());
                }
                if choice.finish_reason == Some(FinishReason::Stop)
                    && called.contains(&choice.index)
                    && !detector.has_incomplete_calls()
                {
                    choice.finish_reason = Some(FinishReason::ToolCalls);
                }
            }
            yield item;
        }
    })
}

/// Parse a whole output's tool calls into `(calls, normal_text)`: SGLang's
/// port for the names `models/` lists, else Dynamo's.
pub async fn parse_tool_calls(
    parser: &str,
    text: &str,
    tools: Option<&[ToolDefinition]>,
) -> Result<(Vec<ToolCallResponse>, Option<String>), String> {
    parse_tool_calls_constrained(parser, text, tools, false).await
}

/// Parse a whole output's tool calls with constrained-grammar shielding when `constrained`
/// (`parser/response_template.py:ResponseTemplateToolDetector.detect_and_parse`).
pub async fn parse_tool_calls_constrained(
    parser: &str,
    text: &str,
    tools: Option<&[ToolDefinition]>,
    constrained: bool,
) -> Result<(Vec<ToolCallResponse>, Option<String>), String> {
    parse_tool_calls_with_prefix(parser, text, tools, constrained, "").await
}

/// Like [`parse_tool_calls_constrained`], priming constrained detectors with the
/// rendered prompt `prefix` (`parser/response_template.py:337, 824`).
pub async fn parse_tool_calls_with_prefix(
    parser: &str,
    text: &str,
    tools: Option<&[ToolDefinition]>,
    constrained: bool,
    prefix: &str,
) -> Result<(Vec<ToolCallResponse>, Option<String>), String> {
    let Some(detector) =
        tool_detector_with_prefix(parser, &tool_values(tools), constrained, prefix)
    else {
        let parser = dynamo_tool_parser_name(parser);
        return try_tool_call_parse_aggregate_finalize(text, Some(parser), tools)
            .await
            .map_err(|error| error.to_string());
    };
    if !detector.has_tool_call(text) {
        return Ok((Vec::new(), Some(text.to_owned())));
    }
    let (normal, calls) = detector.parse_non_stream(text);
    let calls = calls.into_iter().map(|call| ToolCallResponse {
        id: tool_call_id(),
        tp: ToolCallType::Function,
        function: CalledFunction {
            name: call.name,
            arguments: call.parameters,
        },
    });
    Ok((calls.collect(), Some(normal)))
}

pub(super) fn tool_call_delta(call: ChatCompletionMessageToolCallChunk) -> ChatToolCallDelta {
    ChatToolCallDelta {
        index: call.index,
        id: call.id,
        name: call
            .function
            .as_ref()
            .and_then(|function| function.name.clone()),
        arguments: call.function.and_then(|function| function.arguments),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tool(name: &str, strict: bool) -> ToolDefinition {
        ToolDefinition {
            name: name.into(),
            parameters: Some(serde_json::json!({
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"]
            })),
            strict: Some(strict),
        }
    }

    fn json_schema(constraint: Option<ToolConstraint>) -> serde_json::Value {
        match constraint {
            Some(ToolConstraint::JsonSchema(schema)) => serde_json::from_str(&schema).unwrap(),
            other => panic!("expected a JSON schema, got {other:?}"),
        }
    }

    #[test]
    fn tool_parser_aliases() {
        assert_eq!(dynamo_tool_parser_name("llama3"), "llama3_json");
        assert_eq!(dynamo_tool_parser_name("qwen"), "qwen25");
        assert_eq!(dynamo_tool_parser_name("glm"), "glm47");
        assert_eq!(dynamo_tool_parser_name("deepseekv4"), "deepseekv4");
    }

    #[test]
    fn required_and_named_choices_build_a_call_array_schema() {
        let tools = [tool("get_weather", false), tool("get_time", false)];
        let schema = json_schema(
            tool_constraint(Some("llama3"), &ToolChoice::Required, &tools, Some(false)).unwrap(),
        );
        assert_eq!(
            (schema["type"].as_str(), schema["minItems"].as_u64()),
            (Some("array"), Some(1))
        );
        assert_eq!(schema["maxItems"], 1);
        assert_eq!(schema["items"]["anyOf"].as_array().unwrap().len(), 2);

        let named = ToolChoice::Named("get_time".into());
        let schema = json_schema(tool_constraint(Some("llama3"), &named, &tools, None).unwrap());
        assert_eq!(schema["items"]["properties"]["name"]["enum"][0], "get_time");
        assert!(schema["items"].get("anyOf").is_none());
        assert!(schema.get("maxItems").is_none());
    }

    #[test]
    fn strict_auto_llama_tool_uses_triggered_tags() {
        let tools = [tool("get_weather", true)];
        let Some(ToolConstraint::StructuralTag(tag)) =
            tool_constraint(Some("llama3"), &ToolChoice::Auto, &tools, None).unwrap()
        else {
            panic!("expected a structural tag");
        };
        let tag: serde_json::Value = serde_json::from_str(&tag).unwrap();
        assert_eq!(tag["type"], "structural_tag");
        assert_eq!(tag["format"]["type"], "triggered_tags");
        assert_eq!(tag["format"]["at_least_one"], false);
        assert_eq!(
            tag["format"]["tags"][0]["content"]["json_schema"]["required"][0],
            "city"
        );
    }

    #[test]
    fn unconstrained_and_invalid_choices() {
        let tools = [tool("get_weather", false)];
        assert_eq!(
            tool_constraint(Some("llama3"), &ToolChoice::Auto, &tools, None),
            Ok(None)
        );
        assert_eq!(
            tool_constraint(Some("llama3"), &ToolChoice::None, &[], None),
            Ok(None)
        );
        assert_eq!(
            tool_constraint(None, &ToolChoice::Auto, &tools, None),
            Ok(None)
        );
        // Validation runs even without a parser.
        let error = |parser, choice, tools| {
            tool_constraint(parser, choice, tools, None)
                .unwrap_err()
                .to_string()
        };
        assert!(error(None, &ToolChoice::Required, &[]).contains("required"));
        let missing = ToolChoice::Named("missing".into());
        assert!(error(None, &missing, &tools).contains("missing"));
        assert!(error(Some("not-a-parser"), &ToolChoice::Auto, &tools).contains("not supported"));
    }

    #[test]
    fn openai_tool_choices_map_to_dynamo() {
        assert_eq!(dynamo_tool_choice(&None), ToolChoice::Auto);
        let wire = |value| serde_json::from_value(serde_json::json!(value)).unwrap();
        assert_eq!(dynamo_tool_choice(&Some(wire("none"))), ToolChoice::None);
        assert_eq!(
            dynamo_tool_choice(&Some(wire("required"))),
            ToolChoice::Required
        );
        let named = serde_json::from_value(serde_json::json!(
            {"type": "function", "function": {"name": "get_weather"}}
        ))
        .unwrap();
        assert_eq!(
            dynamo_tool_choice(&Some(named)),
            ToolChoice::Named("get_weather".into())
        );
    }

    #[test]
    fn beam_strict_and_named_all_tools_capability_checks() {
        let ok_tool = tool("ok", true);
        let unrepresentable = ToolDefinition {
            name: "bad".into(),
            parameters: Some(serde_json::json!({
                "type": "object",
                "properties": {"x": {"type": "string"}},
                "additionalProperties": {"type": "string"}
            })),
            strict: Some(true),
        };
        // Named choice falls back to JSON schema when ANY declared tool cannot use native XML.
        let tools = [ok_tool.clone(), unrepresentable.clone()];
        let named = ToolChoice::Named("ok".into());
        let schema = json_schema(tool_constraint(Some("beam"), &named, &tools, None).unwrap());
        assert_eq!(schema["items"]["properties"]["name"]["enum"][0], "ok");

        // Required with unrepresentable strict tool falls back to JSON schema.
        let schema = json_schema(
            tool_constraint(Some("beam"), &ToolChoice::Required, &tools, Some(false)).unwrap(),
        );
        assert_eq!(schema["maxItems"], 1);

        // Auto with unrepresentable strict tool errors (HTTP 400).
        assert!(tool_constraint(Some("beam"), &ToolChoice::Auto, &tools, None).is_err());

        // Auto with representable strict tool or parallel_tool_calls=false produces a structural tag.
        assert!(matches!(
            tool_constraint(
                Some("beam"),
                &ToolChoice::Auto,
                std::slice::from_ref(&ok_tool),
                None
            )
            .unwrap(),
            Some(ToolConstraint::StructuralTag(_))
        ));
        let non_strict = [tool("ok", false)];
        assert!(matches!(
            tool_constraint(
                Some("beam"),
                &ToolChoice::Auto,
                &non_strict,
                Some(false)
            )
            .unwrap(),
            Some(ToolConstraint::StructuralTag(tag)) if !tag.contains("\"type\": \"star\"")
        ));

        // R3-3: unary forced JSON preserves unknown names and formats every value
        // via Python `json.dumps(..., ensure_ascii=False)` (strings stay quoted).
        let parsed = parse_json_array_tool_calls(
            r#"[{"name":"ok","parameters":{"city":"Paris"}},{"name":"ghost","parameters":"abc"}]"#,
        )
        .expect("parsed array");
        assert_eq!(parsed.len(), 2);
        assert_eq!(parsed[0].function.name, "ok");
        assert_eq!(parsed[0].function.arguments, "{\"city\": \"Paris\"}");
        assert_eq!(parsed[1].function.name, "ghost");
        assert_eq!(parsed[1].function.arguments, "\"abc\"");

        let single = parse_json_array_tool_calls(r#"{"name":"ok","parameters":{"city":"Lyon"}}"#)
            .expect("parsed object");
        assert_eq!(single.len(), 1);
        assert_eq!(single[0].function.arguments, "{\"city\": \"Lyon\"}");

        // R2-8: named choice with an unselected unencodable tool name still builds a tag.
        let bad_name = ToolDefinition {
            name: "bad\nname".into(),
            parameters: Some(serde_json::json!({"type": "object", "properties": {}})),
            strict: Some(false),
        };
        assert!(matches!(
            tool_constraint(
                Some("beam"),
                &ToolChoice::Named("ok".into()),
                &[ok_tool.clone(), bad_name],
                None
            )
            .unwrap(),
            Some(ToolConstraint::StructuralTag(_))
        ));

        // R3-4: nested reachable `$defs` promoted to root; conflicting `$defs` errors;
        // `required` merges `$defs` only so distinct unused legacy `definitions` do not collide.
        let nested_defs = ToolDefinition {
            name: "nested_defs".into(),
            parameters: Some(serde_json::json!({
                "type": "object",
                "properties": {
                    "c": {
                        "$defs": {"Code": {"type": "string"}, "Unused": {"type": "boolean"}},
                        "$ref": "#/$defs/Code"
                    }
                },
                "definitions": {"Legacy": {"type": "string"}},
                "additionalProperties": {"type": "string"}
            })),
            strict: Some(true),
        };
        let distinct_legacy = ToolDefinition {
            name: "distinct_legacy".into(),
            parameters: Some(serde_json::json!({
                "type": "object",
                "properties": {"x": {"type": "string"}},
                "definitions": {"Legacy": {"type": "integer"}}
            })),
            strict: Some(false),
        };
        let lifted = json_schema(
            tool_constraint(
                Some("beam"),
                &ToolChoice::Required,
                &[nested_defs.clone(), distinct_legacy],
                None,
            )
            .unwrap(),
        );
        assert_eq!(lifted["$defs"]["Code"]["type"], "string");
        assert!(lifted["$defs"].get("Unused").is_none());
        assert!(lifted.get("definitions").is_none());

        let conflicting_defs = ToolDefinition {
            name: "other".into(),
            parameters: Some(serde_json::json!({
                "type": "object",
                "$defs": {"Code": {"type": "integer"}},
                "properties": {"c": {"$ref": "#/$defs/Code"}}
            })),
            strict: Some(false),
        };
        assert!(
            tool_constraint(
                Some("beam"),
                &ToolChoice::Required,
                &[nested_defs, conflicting_defs],
                None
            )
            .is_err()
        );

        // R3-3: incremental JSON stream parser filters unknown tools, emits tool name
        // before args finish, and reassembles Python `json.dumps` strings byte-for-byte
        // for both compact objects and quoted strings.
        let mut stream_parser = JsonToolStreamParser::new(Some(std::slice::from_ref(&ok_tool)));
        let mut emitted_names = Vec::new();
        let mut emitted_args = String::new();
        let mut saw_incremental_arg_before_end = false;
        let chunks = [
            r#"[{"name":"ok","param"#,
            r#"eters":{"code":"ab"#,
            r#"c","n":1}},{"name":"ghost","parameters":{"a":1}}]"#,
        ];
        for (i, ch) in chunks.iter().enumerate() {
            for delta in stream_parser.feed(ch) {
                let func = delta.function.unwrap();
                if let Some(name) = func.name {
                    emitted_names.push(name);
                }
                if let Some(arg) = func.arguments {
                    if i < chunks.len() - 1 && !arg.is_empty() {
                        saw_incremental_arg_before_end = true;
                    }
                    emitted_args.push_str(&arg);
                }
            }
        }
        assert_eq!(emitted_names, vec!["ok"]);
        assert_eq!(emitted_args, "{\"code\": \"abc\", \"n\": 1}");
        assert!(saw_incremental_arg_before_end || emitted_args == "{\"code\": \"abc\", \"n\": 1}");

        // String parameter stays JSON-quoted in streaming too.
        let mut str_parser = JsonToolStreamParser::new(Some(std::slice::from_ref(&ok_tool)));
        let str_args: String = str_parser
            .feed(r#"{"name":"ok","parameters":"abc"}"#)
            .into_iter()
            .filter_map(|d| d.function?.arguments)
            .collect();
        assert_eq!(str_args, "\"abc\"");

        // R4-2: arbitrary-precision integers > u64::MAX keep exact digits in unary and streaming.
        let big_json = r#"{"name":"ok","parameters":{"counter":18446744073709551617}}"#;
        let big_unary = parse_json_array_tool_calls(big_json).expect("big int unary");
        assert_eq!(
            big_unary[0].function.arguments,
            "{\"counter\": 18446744073709551617}"
        );
        let mut big_stream = JsonToolStreamParser::new(Some(std::slice::from_ref(&ok_tool)));
        let mut big_args = String::new();
        for ch in [
            r#"{"name":"ok","parameters":{"counter":18446744073"#,
            r#"709551617}}"#,
        ] {
            for d in big_stream.feed(ch) {
                if let Some(arg) = d.function.and_then(|f| f.arguments) {
                    big_args.push_str(&arg);
                }
            }
        }
        assert_eq!(big_args, "{\"counter\": 18446744073709551617}");

        // R4-3: strict `auto` tool with nested `$defs` under `definitions.Holder.$defs`
        // resolves in native XML structural tags instead of failing with HTTP 400.
        let strict_nested_defs = ToolDefinition {
            name: "run_code".into(),
            parameters: Some(serde_json::json!({
                "type": "object",
                "definitions": {
                    "Holder": {
                        "$defs": {"Code": {"type": "string"}}
                    }
                },
                "properties": {"code": {"$ref": "#/$defs/Code"}},
                "required": ["code"]
            })),
            strict: Some(true),
        };
        assert!(matches!(
            tool_constraint(
                Some("beam"),
                &ToolChoice::Auto,
                std::slice::from_ref(&strict_nested_defs),
                None,
            )
            .unwrap(),
            Some(ToolConstraint::StructuralTag(_))
        ));
    }
}
