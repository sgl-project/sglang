//! Beam response-template markers, scanning helpers, XML parameter parsing,
//! schema coercion, and structural-tag builders (`parser/beam.py`,
//! `parser/response_template.py`, `parser/chat_parsing/response_parser.py`,
//! `function_call/response_template_structural_tag.py`).

use std::collections::{HashMap, HashSet};

use serde_json::{Map, Value, json};

use crate::ProcessorError;
use crate::py::{python_float, python_json, python_json_reencode};

pub(crate) const START_ANCHOR: &str = "<|start|>assistant";
pub const BEAM_MESSAGE_START_SUFFIX: &str = START_ANCHOR;
pub const BEAM_TOOL_CLOSE_TOKEN: &str = "<|call|>";
pub(crate) const THINK_OPEN: &str = "<|channel|>analysis<|message|>";
// Checkpoint `tokenizer_config.json` `response_template` thinking closers
// (Python prefers these over `BEAM_RESPONSE_TEMPLATE`'s single closer).
pub(crate) const THINK_CLOSES: &[&str] = &[
    "<|end|><|start|>assistant",
    "<|constrain|><|start|>assistant",
    "<|start|>assistant",
];
#[cfg(feature = "openai")]
pub(crate) const THINK_END: &str = "<|end|><|start|>assistant";
pub(crate) const CONTENT_OPEN: &str = "<|channel|>final<|message|>";
pub(crate) const CONTENT_CLOSES: &[&str] = &["<|return|>", "<|end|>", "<|call|>"];
pub(crate) const TOOL_OPEN_PREFIX: &str = " to=";
pub(crate) const TOOL_OPEN_SUFFIX: &str = "<|channel|>analysis <|constrain|>xml<|message|>";
pub(crate) const TOOL_CLOSES: &[&str] = &["<|end|><|start|>assistant", "<|call|>"];
pub(crate) const PARAM_OPEN_PREFIX: &str = "<rfl:parameter name=\"";
pub(crate) const PARAM_OPEN_SUFFIX: &str = "\">\n";
pub(crate) const PARAM_CLOSE: &str = "\n</rfl:parameter>";
pub(crate) const PARAM_FOLLOW: &str = "\n<rfl:parameter name=\"";

const ANNOTATION_KEYS: &[&str] = &[
    "title",
    "description",
    "default",
    "examples",
    "deprecated",
    "$comment",
    "$schema",
    "$id",
];
const OBJECT_KEYS: &[&str] = &[
    "type",
    "properties",
    "required",
    "additionalProperties",
    "$defs",
    "definitions",
];
const TEXT_ALLOWED_KEYS: &[&str] = &["type", "nullable", "enum", "const", "anyOf", "oneOf"];
const STRING_REGEX_KEYS: &[&str] = &["type", "format", "pattern", "minLength", "maxLength"];
const JSON_TYPE_ORDER: &[&str] = &[
    "object", "array", "string", "number", "integer", "boolean", "null",
];
const MAX_SCHEMA_DEPTH: usize = 32;
const MAX_INT_STR_DIGITS: usize = 4300;

/// Match ` to=(?P<name>[^\s<]+)<|channel|>analysis <|constrain|>xml<|message|>`
/// at `pos`, returning `(name, end_offset)` (`parser/beam.py:BEAM_RESPONSE_TEMPLATE`).
pub(crate) fn match_tool_opener_at(text: &str, pos: usize) -> Option<(&str, usize)> {
    let rest = text.get(pos..)?.strip_prefix(TOOL_OPEN_PREFIX)?;
    let name_end = rest
        .find(|c: char| c.is_whitespace() || c == '<')
        .unwrap_or(rest.len());
    if name_end == 0 {
        return None;
    }
    let name = &rest[..name_end];
    if !rest[name_end..].starts_with(TOOL_OPEN_SUFFIX) {
        return None;
    }
    Some((
        name,
        pos + TOOL_OPEN_PREFIX.len() + name_end + TOOL_OPEN_SUFFIX.len(),
    ))
}

/// Find the earliest Beam tool-call opener in `text`, returning `(start, name, end)`
/// (`parser/beam.py:BEAM_RESPONSE_TEMPLATE`).
pub(crate) fn find_tool_opener(text: &str) -> Option<(usize, &str, usize)> {
    let mut offset = 0;
    while let Some(rel) = text[offset..].find(TOOL_OPEN_PREFIX) {
        let start = offset + rel;
        if let Some((name, end)) = match_tool_opener_at(text, start) {
            return Some((start, name, end));
        }
        offset = start + 1;
    }
    None
}

/// Byte length of the longest trailing suffix of `text` that can extend into a Beam
/// tool-call opener (`parser/chat_parsing/response_parser.py`).
pub(crate) fn partial_tool_opener_len(text: &str) -> usize {
    if let Some(idx) = text.rfind(TOOL_OPEN_PREFIX) {
        let rest = &text[idx + TOOL_OPEN_PREFIX.len()..];
        if rest.is_empty() {
            return text.len() - idx;
        }
        match rest.find(|c: char| c.is_whitespace() || c == '<') {
            None => return text.len() - idx,
            Some(name_end) if name_end > 0 && TOOL_OPEN_SUFFIX.starts_with(&rest[name_end..]) => {
                return text.len() - idx;
            }
            _ => {}
        }
    }
    longest_literal_prefix_hold(text, &[TOOL_OPEN_PREFIX])
}

/// Byte length of the longest non-empty proper prefix of any literal in `literals`
/// at the end of `text` (`parser/chat_parsing/response_parser.py`).
pub(crate) fn longest_literal_prefix_hold(text: &str, literals: &[&str]) -> usize {
    let mut best = 0;
    for &lit in literals {
        let max_len = lit.len().saturating_sub(1).min(text.len());
        for len in (best + 1..=max_len).rev() {
            if lit.is_char_boundary(len)
                && text.is_char_boundary(text.len() - len)
                && text.ends_with(&lit[..len])
            {
                best = len;
                break;
            }
        }
    }
    best
}

/// Find the earliest match among `literals`, breaking ties in slice order
/// (`parser/chat_parsing/response_parser.py`).
pub(crate) fn find_earliest_literal(text: &str, literals: &[&str]) -> Option<(usize, usize)> {
    let mut best: Option<(usize, usize)> = None;
    for &lit in literals {
        if let Some(pos) = text.find(lit)
            && best.is_none_or(|(best_pos, _)| pos < best_pos)
        {
            best = Some((pos, lit.len()));
        }
    }
    best
}

/// Byte length of a trailing partial closer in `text` that only lacks a suffix of
/// `START_ANCHOR` (`parser/response_template.py:_closer_rest`).
pub(crate) fn closer_prefix_at_eof(text: &str, closers: &[&str]) -> Option<usize> {
    for &closer in closers {
        if !closer.ends_with(START_ANCHOR) || closer == START_ANCHOR {
            continue;
        }
        let min_cut = closer.len() - START_ANCHOR.len();
        for cut in (min_cut..closer.len()).rev() {
            if closer.is_char_boundary(cut) && text.ends_with(&closer[..cut]) {
                return Some(cut);
            }
        }
    }
    None
}

/// Prepend Beam's answer opener when continuing at an assistant message start
/// (`entrypoints/openai/serving_chat.py:_append_assistant_prefix_to_prompt_ids`,
/// `parser/response_template.py:ResponseTemplateReasoningDetector.answer_opener`).
pub fn prepend_beam_continuation_opener(prompt: &str, continuation: &mut String) {
    if !continuation.is_empty() && prompt.ends_with(START_ANCHOR) {
        continuation.insert_str(0, CONTENT_OPEN);
    }
}

/// Whether `prefix` leaves generation at an assistant message start
/// (`parser/response_template.py:ResponseTemplateReasoningDetector.starts_message`).
pub fn beam_starts_message(prefix: &str) -> bool {
    prefix.ends_with(START_ANCHOR)
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum RawRegionState {
    Outside,
    InThinking,
    InContent,
    InToolCall { tool_name: String },
}

/// Where a constrained JSON-schema grammar begins in a Beam response
/// (`parser/response_template.py:GRAMMAR_*`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BeamGrammarStart {
    FromStart,
    AfterReasoning,
    AtAnswer,
}

/// Scan the tail of `prefix` (after the last `START_ANCHOR`) plus `output` across Beam's
/// regions, returning `(final_state, remaining_tail, content_opened, reasoning_closed)`.
fn scan_beam_regions(
    prefix: &str,
    output: &str,
    json_keys: &HashMap<String, HashSet<String>>,
    constrained: bool,
) -> (RawRegionState, String, bool, bool) {
    let tail = match prefix.rfind(START_ANCHOR) {
        Some(idx) => &prefix[idx + START_ANCHOR.len()..],
        None => prefix,
    };
    let mut text = String::with_capacity(tail.len() + output.len());
    text.push_str(tail);
    text.push_str(output);
    let mut pos = 0usize;
    let mut state = RawRegionState::Outside;
    let mut content_opened = false;
    let mut reasoning_closed = false;
    while pos < text.len() {
        let slice = &text[pos..];
        match &state {
            RawRegionState::Outside => {
                let think_pos = slice.find(THINK_OPEN);
                let content_pos = slice.find(CONTENT_OPEN);
                let tool_match = find_tool_opener(slice);
                let earliest = [
                    think_pos.map(|p| (p, 0u8)),
                    content_pos.map(|p| (p, 1u8)),
                    tool_match.map(|(p, _, _)| (p, 2u8)),
                ]
                .into_iter()
                .flatten()
                .min_by_key(|&(p, k)| (p, k));
                match earliest {
                    Some((p, 0)) => {
                        pos += p + THINK_OPEN.len();
                        state = RawRegionState::InThinking;
                    }
                    Some((p, 1)) => {
                        pos += p + CONTENT_OPEN.len();
                        content_opened = true;
                        state = RawRegionState::InContent;
                    }
                    Some((p, 2)) => {
                        let (_, name, end) = tool_match.expect("matched tool opener");
                        let tool_name = name.to_owned();
                        pos += end.max(p);
                        state = RawRegionState::InToolCall { tool_name };
                    }
                    _ => break,
                }
            }
            RawRegionState::InThinking => {
                if let Some((p, len)) = find_earliest_literal(slice, THINK_CLOSES) {
                    pos += p + len;
                    reasoning_closed = true;
                    state = RawRegionState::Outside;
                } else {
                    break;
                }
            }
            RawRegionState::InContent => {
                if let Some((p, len)) = find_earliest_literal(slice, CONTENT_CLOSES) {
                    pos += p + len;
                    state = RawRegionState::Outside;
                } else {
                    break;
                }
            }
            RawRegionState::InToolCall { tool_name } => {
                let keys = constrained.then(|| json_keys.get(tool_name)).flatten();
                if let Some((p, len)) = find_beam_tool_closer(slice, constrained, keys) {
                    pos += p + len;
                    state = RawRegionState::Outside;
                } else {
                    break;
                }
            }
        }
    }
    (
        state,
        text[pos..].to_owned(),
        content_opened,
        reasoning_closed,
    )
}

/// Region left open by a Beam prompt prefix after the last `<|start|>assistant`
/// (`parser/response_template.py:ResponseTemplateToolDetector.__init__`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum BeamPrefixState {
    Outside,
    InThinking,
    InContent,
    InToolCall { tool_name: String, body: String },
}

/// The assistant-turn suffix of `prefix` after the last `<|start|>assistant` anchor.
pub(crate) fn beam_assistant_tail(prefix: &str) -> &str {
    match prefix.rfind(START_ANCHOR) {
        Some(idx) => &prefix[idx + START_ANCHOR.len()..],
        None => prefix,
    }
}

/// Which Beam region `prefix` leaves open after the last `<|start|>assistant`.
pub(crate) fn beam_prefix_region_state(prefix: &str) -> BeamPrefixState {
    let empty = HashMap::new();
    beam_prefix_region_state_with_keys(prefix, &empty, false)
}

/// Like [`beam_prefix_region_state`], honoring constrained JSON-parameter closer shielding.
pub(crate) fn beam_prefix_region_state_with_keys(
    prefix: &str,
    json_keys: &HashMap<String, HashSet<String>>,
    constrained: bool,
) -> BeamPrefixState {
    let (state, tail, _, _) = scan_beam_regions(prefix, "", json_keys, constrained);
    match state {
        RawRegionState::InContent => BeamPrefixState::InContent,
        RawRegionState::InThinking => BeamPrefixState::InThinking,
        RawRegionState::InToolCall { tool_name } => BeamPrefixState::InToolCall {
            tool_name,
            body: tail,
        },
        RawRegionState::Outside => BeamPrefixState::Outside,
    }
}

/// Whether `prefix` ends inside an unclosed final-channel answer, returning the
/// answer-rest structural tag if so (`parser/beam.py:BeamReasoningDetector.answer_rest_structural_tag`).
pub fn beam_answer_rest_structural_tag_for_prefix(prefix: &str) -> Option<String> {
    (beam_prefix_region_state(prefix) == BeamPrefixState::InContent)
        .then(beam_answer_rest_structural_tag)
}

/// Whether `output` (after `prefix`) has opened the final-channel answer
/// (`parser/response_template.py:ResponseTemplateReasoningDetector.json_output_started`).
pub fn beam_json_output_started(prefix: &str, output: &str) -> bool {
    let empty = HashMap::new();
    let (_, _, content_opened, _) = scan_beam_regions(prefix, output, &empty, false);
    content_opened
}

/// Whether `output` (after `prefix`) has closed a reasoning block
/// (`parser/response_template.py:ResponseTemplateReasoningDetector.json_output_started`
/// under `GRAMMAR_AFTER_REASONING`).
pub fn beam_reasoning_closed(prefix: &str, output: &str) -> bool {
    let empty = HashMap::new();
    let (_, _, _, reasoning_closed) = scan_beam_regions(prefix, output, &empty, false);
    reasoning_closed
}

/// Closer to append when a Beam tool call is left open in raw `output` after `prefix`
/// (`parser/response_template.py:ResponseTemplateToolDetector.open_call_closer`).
pub fn beam_raw_open_tool_call_closer(
    prefix: &str,
    output: &str,
    tools: &[Value],
    constrained: bool,
) -> Option<&'static str> {
    let json_keys = if constrained {
        beam_json_param_keys(tools)
    } else {
        HashMap::new()
    };
    let (state, tail, _, _) = scan_beam_regions(prefix, output, &json_keys, constrained);
    match state {
        RawRegionState::InToolCall { .. } if closer_prefix_at_eof(&tail, TOOL_CLOSES).is_none() => {
            Some(BEAM_TOOL_CLOSE_TOKEN)
        }
        _ => None,
    }
}

/// Request-scoped settings for Beam's stop-token settlement
/// (`entrypoints/openai/serving_chat.py:_settle_response_template_stop`).
#[derive(Debug, Clone, Default)]
pub struct BeamStopSettlementConfig {
    pub tool_grammar: bool,
    pub grammar_start: Option<BeamGrammarStart>,
    pub no_stop_trim: bool,
    pub call_token_id: Option<i64>,
    pub caller_stop_token_ids: Vec<i64>,
    pub prompt_prefix: String,
}

impl BeamStopSettlementConfig {
    pub fn active(&self) -> bool {
        self.tool_grammar || self.grammar_start.is_some()
    }

    /// Whether the active Beam grammar holds native XML calls (`grammar_holds_calls`).
    pub fn holds_calls(&self) -> bool {
        self.tool_grammar || self.grammar_start == Some(BeamGrammarStart::AtAnswer)
    }
}

/// Restore a stopped Beam call's closer or trim a `<|call|>` stop token after an answer
/// on raw model text before reasoning parsing
/// (`entrypoints/openai/serving_chat.py:_settle_response_template_stop`).
pub fn settle_beam_stop(
    config: &BeamStopSettlementConfig,
    text: &mut String,
    full_raw_output: &str,
    finish_type: Option<&str>,
    matched_stop_token_id: Option<i64>,
    tools: &[Value],
) {
    if !config.active() {
        return;
    }
    let is_call_closer = matched_stop_token_id
        .is_some_and(|id| config.call_token_id.is_some_and(|call_id| call_id == id));
    let trim = if config.tool_grammar {
        let Some(matched_id) = matched_stop_token_id else {
            return;
        };
        if finish_type != Some("stop") || config.caller_stop_token_ids.contains(&matched_id) {
            return;
        }
        if !is_call_closer {
            if let Some(closer) =
                beam_raw_open_tool_call_closer(&config.prompt_prefix, full_raw_output, tools, true)
            {
                text.push_str(closer);
            }
            return;
        }
        full_raw_output
            .strip_suffix(BEAM_TOOL_CLOSE_TOKEN)
            .is_some_and(|without| {
                beam_raw_open_tool_call_closer(&config.prompt_prefix, without, tools, true)
                    .is_none()
            })
    } else {
        config.grammar_start == Some(BeamGrammarStart::FromStart)
    };
    if !is_call_closer || config.no_stop_trim || !text.ends_with(BEAM_TOOL_CLOSE_TOKEN) {
        return;
    }
    let should_trim = if !config.tool_grammar && !trim {
        match config.grammar_start {
            Some(BeamGrammarStart::AtAnswer) => {
                beam_json_output_started(&config.prompt_prefix, full_raw_output)
            }
            Some(BeamGrammarStart::AfterReasoning) => {
                beam_reasoning_closed(&config.prompt_prefix, full_raw_output)
            }
            Some(BeamGrammarStart::FromStart) => true,
            None => false,
        }
    } else {
        trim
    };
    if should_trim {
        text.truncate(text.len() - BEAM_TOOL_CLOSE_TOKEN.len());
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum JsonScan {
    Complete(usize),
    Incomplete,
    Literal,
}

/// Advance across one JSON string/object/array value in `text[start..limit]`
/// (`parser/chat_parsing/content_parsers.py:_json_advance`).
fn advance_json_value(text: &str, start: usize, limit: usize) -> JsonScan {
    let bytes = &text.as_bytes()[..limit];
    let mut i = start;
    while i < limit && matches!(bytes[i], b' ' | b'\t' | b'\n' | b'\r') {
        i += 1;
    }
    if i >= limit {
        return JsonScan::Incomplete;
    }
    if !matches!(bytes[i], b'"' | b'[' | b'{') {
        return JsonScan::Literal;
    }
    let mut depth = 0usize;
    let mut in_string = false;
    let mut escape = false;
    while i < limit {
        let b = bytes[i];
        if in_string {
            if escape {
                escape = false;
            } else if b == b'\\' {
                escape = true;
            } else if b == b'"' {
                in_string = false;
                if depth == 0 {
                    return JsonScan::Complete(i + 1);
                }
            }
        } else {
            match b {
                b'"' => in_string = true,
                b'{' | b'[' => depth += 1,
                b'}' | b']' => {
                    depth = depth.saturating_sub(1);
                    if depth == 0 {
                        return JsonScan::Complete(i + 1);
                    }
                }
                _ => {}
            }
        }
        i += 1;
    }
    JsonScan::Incomplete
}

fn find_xml_tag_end(body: &str, search_from: usize, limit: usize) -> Option<usize> {
    let slice = &body[search_from..limit];
    let close_match = slice.find(PARAM_CLOSE).map(|r| search_from + r);
    let follow_match = slice.find(PARAM_FOLLOW).map(|r| search_from + r);
    match (close_match, follow_match) {
        (Some(c), Some(f)) if f < c => Some(f + 1),
        (Some(c), _) => Some(c + PARAM_CLOSE.len()),
        (None, Some(f)) => Some(f + 1),
        (None, None) => None,
    }
}

/// Whether `end` in `body` falls inside a parameter header or JSON-typed value
/// (`parser/chat_parsing/response_parser.py:ResponseParser._inside_content`).
fn closer_inside_xml_content(body: &str, end: usize, json_keys: Option<&HashSet<String>>) -> bool {
    let mut pos = 0;
    while pos < end {
        let Some(rel) = body[pos..end].find(PARAM_OPEN_PREFIX) else {
            return longest_literal_prefix_hold(&body[pos..end], &[PARAM_OPEN_PREFIX]) > 0;
        };
        let open_pos = pos + rel;
        let key_start = open_pos + PARAM_OPEN_PREFIX.len();
        let Some(key_rel) = body[key_start..end].find('"') else {
            return true;
        };
        let key_end = key_start + key_rel;
        if key_end == key_start {
            pos = open_pos + 1;
            continue;
        }
        let after_quote = &body[key_end..end];
        if !after_quote.starts_with(PARAM_OPEN_SUFFIX) {
            if PARAM_OPEN_SUFFIX.starts_with(after_quote) {
                return true;
            }
            pos = open_pos + 1;
            continue;
        }
        let key = &body[key_start..key_end];
        let val_start = key_end + PARAM_OPEN_SUFFIX.len();
        let is_json = json_keys.is_some_and(|keys| keys.contains(key));
        let search_from = if is_json {
            match advance_json_value(body, val_start, end) {
                JsonScan::Incomplete => return true,
                JsonScan::Complete(json_end) => json_end,
                JsonScan::Literal => val_start,
            }
        } else {
            val_start
        };
        let Some(tag_end) = find_xml_tag_end(body, search_from, end) else {
            return false;
        };
        pos = tag_end;
    }
    false
}

/// Find the earliest Beam tool closer in `body`, skipping closers inside parameter
/// names or JSON-typed parameter values when `constrained`
/// (`parser/chat_parsing/response_parser.py:ResponseParser._inside_content`).
pub(crate) fn find_beam_tool_closer(
    body: &str,
    constrained: bool,
    json_keys: Option<&HashSet<String>>,
) -> Option<(usize, usize)> {
    if !constrained {
        return find_earliest_literal(body, TOOL_CLOSES);
    }
    let mut offset = 0;
    while let Some((rel, len)) = find_earliest_literal(&body[offset..], TOOL_CLOSES) {
        let pos = offset + rel;
        if !closer_inside_xml_content(body, pos, json_keys) {
            return Some((pos, len));
        }
        offset = pos + body[pos..].chars().next().map_or(1, char::len_utf8);
    }
    None
}

/// Non-string JSON-typed parameter keys per tool when held by Beam's structural tag
/// (`parser/chat_parsing/response_parser.py:ResponseParser._json_keys`,
/// `parser/response_template.py:_typed_tool`).
pub(crate) fn beam_json_param_keys(tools: &[Value]) -> HashMap<String, HashSet<String>> {
    let mut out = HashMap::new();
    for tool in tools {
        let func = tool.get("function").unwrap_or(tool);
        let Some(name) = func.get("name").and_then(Value::as_str) else {
            continue;
        };
        let Some(params) = func.get("parameters").filter(|v| v.is_object()) else {
            continue;
        };
        let mut hoisted = params.clone();
        hoist_json_schema_defs(&mut hoisted);
        let strict = func.get("strict").and_then(Value::as_bool).unwrap_or(false);
        let held = strict || matches!(strict_xml_arguments(&hoisted, false), Ok(Some(_)));
        if !held {
            continue;
        }
        let Some(props) = hoisted.get("properties").and_then(Value::as_object) else {
            continue;
        };
        let mut keys = HashSet::new();
        for (key, prop_schema) in props {
            let resolved = resolve_property_schema(prop_schema, &hoisted);
            let types = schema_types(&resolved);
            if !types.is_empty() && !types.iter().any(|t| t == "string") {
                keys.insert(key.clone());
            }
        }
        if !keys.is_empty() {
            out.insert(name.to_owned(), keys);
        }
    }
    out
}

/// Extract `<rfl:parameter name="key">\nvalue\n(?:</rfl:parameter>|(?=<rfl:parameter name="))`
/// pairs without regex lookahead (`parser/chat_parsing/content_parsers.py:_xml_inline`).
pub(crate) fn parse_xml_parameters(body: &str) -> Vec<(String, String)> {
    parse_xml_parameters_with_json_keys(body, None)
}

/// Extract XML parameter pairs, advancing across balanced JSON values for `json_keys`
/// (`parser/chat_parsing/content_parsers.py:_xml_tags`, `_json_tag`).
pub(crate) fn parse_xml_parameters_with_json_keys(
    body: &str,
    json_keys: Option<&HashSet<String>>,
) -> Vec<(String, String)> {
    let mut pairs = Vec::new();
    let mut pos = 0;
    while let Some(rel) = body[pos..].find(PARAM_OPEN_PREFIX) {
        let open_pos = pos + rel;
        let key_start = open_pos + PARAM_OPEN_PREFIX.len();
        let Some(key_rel) = body[key_start..].find('"') else {
            break;
        };
        let key_end = key_start + key_rel;
        if key_end == key_start || !body[key_end..].starts_with(PARAM_OPEN_SUFFIX) {
            pos = open_pos + 1;
            continue;
        }
        let key = &body[key_start..key_end];
        let val_start = key_end + PARAM_OPEN_SUFFIX.len();
        let search_from = if json_keys.is_some_and(|keys| keys.contains(key)) {
            match advance_json_value(body, val_start, body.len()) {
                JsonScan::Complete(json_end) => json_end,
                JsonScan::Incomplete | JsonScan::Literal => val_start,
            }
        } else {
            val_start
        };
        let close_match = body[search_from..]
            .find(PARAM_CLOSE)
            .map(|r| search_from + r);
        let follow_match = body[search_from..]
            .find(PARAM_FOLLOW)
            .map(|r| search_from + r);
        let (val_end, next_pos) = match (close_match, follow_match) {
            (Some(c), Some(f)) if f < c => (f, f + 1),
            (Some(c), _) => (c, c + PARAM_CLOSE.len()),
            (None, Some(f)) => (f, f + 1),
            (None, None) => {
                pos = open_pos + 1;
                continue;
            }
        };
        pairs.push((key.to_owned(), body[val_start..val_end].to_owned()));
        pos = next_pos;
    }
    pairs
}

/// Resolve a local JSON pointer (`#/...`) against `root`
/// (`function_call/kimik3_structural_tag.py:_resolve_local_ref`).
fn resolve_local_ref<'a>(pointer: &str, root: &'a Value) -> Option<&'a Value> {
    let path = pointer.strip_prefix("#/")?;
    let mut cur = root;
    for part in path.split('/') {
        let key = part.replace("~1", "/").replace("~0", "~");
        cur = cur.get(&key)?;
    }
    Some(cur)
}

fn json_value_type(value: &Value) -> &'static str {
    match value {
        Value::Null => "null",
        Value::Bool(_) => "boolean",
        Value::Number(n) if n.is_i64() || n.is_u64() => "integer",
        Value::Number(_) => "number",
        Value::String(_) => "string",
        Value::Array(_) => "array",
        Value::Object(_) => "object",
    }
}

fn order_json_types(set: &HashSet<&'static str>) -> Vec<&'static str> {
    JSON_TYPE_ORDER
        .iter()
        .copied()
        .filter(|t| set.contains(t))
        .collect()
}

fn infer_schema_types_rec(
    schema: &Value,
    root: &Value,
    seen: &mut HashSet<String>,
    depth: usize,
) -> Vec<&'static str> {
    if depth >= MAX_SCHEMA_DEPTH {
        return JSON_TYPE_ORDER.to_vec();
    }
    match schema {
        Value::Bool(true) => return JSON_TYPE_ORDER.to_vec(),
        Value::Bool(false) => return Vec::new(),
        _ => {}
    }
    let Value::Object(map) = schema else {
        return JSON_TYPE_ORDER.to_vec();
    };
    if let Some(Value::String(r)) = map.get("$ref") {
        if !seen.insert(r.clone()) {
            return JSON_TYPE_ORDER.to_vec();
        }
        let result = match resolve_local_ref(r, root) {
            Some(target) => infer_schema_types_rec(target, root, seen, depth + 1),
            None => JSON_TYPE_ORDER.to_vec(),
        };
        seen.remove(r);
        return result;
    }
    match map.get("type") {
        Some(Value::String(s)) => {
            if let Some(&known) = JSON_TYPE_ORDER.iter().find(|&&t| t == s.as_str()) {
                return vec![known];
            }
            return JSON_TYPE_ORDER.to_vec();
        }
        Some(Value::Array(arr)) => {
            let wanted: HashSet<&str> = arr.iter().filter_map(Value::as_str).collect();
            return JSON_TYPE_ORDER
                .iter()
                .copied()
                .filter(|t| wanted.contains(t))
                .collect();
        }
        _ => {}
    }
    for kw in ["anyOf", "oneOf"] {
        if let Some(Value::Array(options)) = map.get(kw) {
            let mut union = HashSet::new();
            for option in options {
                if option.is_object() || option.is_boolean() {
                    for t in infer_schema_types_rec(option, root, seen, depth + 1) {
                        union.insert(t);
                    }
                }
            }
            return order_json_types(&union);
        }
    }
    if let Some(Value::Array(options)) = map.get("allOf") {
        let mut constrained: Vec<HashSet<&'static str>> = Vec::new();
        for option in options {
            if option.is_object() || option.is_boolean() {
                let set: HashSet<&'static str> =
                    infer_schema_types_rec(option, root, seen, depth + 1)
                        .into_iter()
                        .collect();
                if set.len() < JSON_TYPE_ORDER.len() {
                    constrained.push(set);
                }
            }
        }
        if let Some((first, rest)) = constrained.split_first() {
            let mut result = first.clone();
            if result.contains("number") {
                result.insert("integer");
            }
            for types in rest {
                let mut widened = types.clone();
                if widened.contains("number") {
                    widened.insert("integer");
                }
                result.retain(|t| widened.contains(t));
            }
            if result.contains("number") && result.contains("integer") {
                result.remove("integer");
            }
            return order_json_types(&result);
        }
    }
    if let Some(c) = map.get("const") {
        return vec![json_value_type(c)];
    }
    if let Some(Value::Array(items)) = map.get("enum") {
        let mut set = HashSet::new();
        for item in items {
            set.insert(json_value_type(item));
        }
        return order_json_types(&set);
    }
    for key in [
        "properties",
        "required",
        "additionalProperties",
        "patternProperties",
        "minProperties",
        "maxProperties",
    ] {
        if map.contains_key(key) {
            return vec!["object"];
        }
    }
    for key in [
        "items",
        "prefixItems",
        "contains",
        "minItems",
        "maxItems",
        "uniqueItems",
    ] {
        if map.contains_key(key) {
            return vec!["array"];
        }
    }
    for key in ["pattern", "format", "minLength", "maxLength"] {
        if map.contains_key(key) {
            return vec!["string"];
        }
    }
    for key in [
        "minimum",
        "maximum",
        "exclusiveMinimum",
        "exclusiveMaximum",
        "multipleOf",
    ] {
        if map.contains_key(key) {
            return vec!["number"];
        }
    }
    JSON_TYPE_ORDER.to_vec()
}

/// Resolve `$ref`, single-entry `allOf`, `anyOf`/`oneOf`, and `nullable` on a property
/// schema (`function_call/response_template_structural_tag.py:typed_parameters`).
pub(crate) fn resolve_property_schema(schema: &Value, root: &Value) -> Value {
    let mut seen = HashSet::new();
    resolve_schema_rec(schema, root, &mut seen, 0).unwrap_or_else(|| schema.clone())
}

fn resolve_schema_rec(
    schema: &Value,
    root: &Value,
    seen: &mut HashSet<String>,
    depth: usize,
) -> Option<Value> {
    if depth >= MAX_SCHEMA_DEPTH {
        return None;
    }
    let Value::Object(map) = schema else {
        return Some(schema.clone());
    };
    let has_ref = map.contains_key("$ref");
    let has_all_of = map.contains_key("allOf");
    if has_ref ^ has_all_of {
        let rest_allowed = map.keys().all(|k| {
            k == "$ref" || k == "allOf" || k == "nullable" || ANNOTATION_KEYS.contains(&k.as_str())
        });
        if rest_allowed {
            if let Some(Value::String(r)) = map.get("$ref") {
                if !seen.insert(r.clone()) {
                    return None;
                }
                let resolved = match resolve_local_ref(r, root) {
                    Some(Value::Object(target)) => {
                        let mut merged = target.clone();
                        for (k, v) in map {
                            if k != "$ref" && k != "allOf" {
                                merged.insert(k.clone(), v.clone());
                            }
                        }
                        resolve_schema_rec(&Value::Object(merged), root, seen, depth + 1)
                    }
                    _ => Some(schema.clone()),
                };
                seen.remove(r);
                return resolved;
            } else if let Some(Value::Array(branches)) = map.get("allOf")
                && branches.len() == 1
                && let Value::Object(target) = &branches[0]
            {
                let mut merged = target.clone();
                for (k, v) in map {
                    if k != "$ref" && k != "allOf" {
                        merged.insert(k.clone(), v.clone());
                    }
                }
                return resolve_schema_rec(&Value::Object(merged), root, seen, depth + 1);
            }
        }
    }
    let mut out = map.clone();
    for kw in ["anyOf", "oneOf"] {
        if let Some(Value::Array(items)) = map.get(kw) {
            let mut resolved = Vec::with_capacity(items.len());
            for item in items {
                resolved.push(resolve_schema_rec(item, root, seen, depth + 1)?);
            }
            out.insert(kw.to_owned(), Value::Array(resolved));
        }
    }
    if !out.contains_key("type") && !out.contains_key("anyOf") && !out.contains_key("oneOf") {
        let out_val = Value::Object(out.clone());
        let inferred = infer_schema_types_rec(&out_val, root, seen, depth);
        if inferred.len() < JSON_TYPE_ORDER.len() {
            if inferred.len() == 1 {
                out.insert("type".to_owned(), Value::String(inferred[0].to_owned()));
            } else if !inferred.is_empty() {
                out.insert(
                    "type".to_owned(),
                    Value::Array(
                        inferred
                            .into_iter()
                            .map(|t| Value::String(t.to_owned()))
                            .collect(),
                    ),
                );
            }
        }
    }
    Some(Value::Object(out))
}

/// Extract declared JSON schema types in order (`parser/chat_parsing/response_parser.py:_schema_types`).
pub(crate) fn schema_types(schema: &Value) -> Vec<String> {
    let Value::Object(map) = schema else {
        return Vec::new();
    };
    let mut types = Vec::new();
    match map.get("type") {
        Some(Value::String(s)) => types.push(s.clone()),
        Some(Value::Array(arr)) => {
            for item in arr {
                if let Some(s) = item.as_str() {
                    types.push(s.to_owned());
                }
            }
        }
        _ => {}
    }
    for kw in ["anyOf", "oneOf"] {
        if let Some(Value::Array(branches)) = map.get(kw) {
            for branch in branches {
                types.extend(schema_types(branch));
            }
        }
    }
    if map.get("nullable") == Some(&Value::Bool(true)) && !types.iter().any(|t| t == "null") {
        types.push("null".to_owned());
    }
    types
}

fn unicode_decimal_digit(ch: char) -> Option<u8> {
    if ch.is_ascii_digit() {
        return Some((ch as u8) - b'0');
    }
    let cp = ch as u32;
    // All Unicode Nd (Decimal_Number) 10-codepoint blocks accepted by Python's `int()`.
    const ND_BASES: &[u32] = &[
        0x0660, 0x06F0, 0x07C0, 0x0966, 0x09E6, 0x0A66, 0x0AE6, 0x0B66, 0x0BE6, 0x0C66, 0x0CE6,
        0x0D66, 0x0DE6, 0x0E50, 0x0ED0, 0x0F20, 0x1040, 0x1090, 0x17E0, 0x1810, 0x1946, 0x19D0,
        0x1A80, 0x1A90, 0x1B50, 0x1BB0, 0x1C40, 0x1C50, 0xA620, 0xA8D0, 0xA900, 0xA9D0, 0xA9F0,
        0xAA50, 0xABF0, 0xFF10, 0x104A0, 0x10D30, 0x10D40, 0x11066, 0x110F0, 0x11136, 0x111D0,
        0x112F0, 0x11450, 0x114D0, 0x11650, 0x116C0, 0x116D0, 0x116DA, 0x11730, 0x118E0, 0x11950,
        0x11BF0, 0x11C50, 0x11D50, 0x11DA0, 0x11F50, 0x16130, 0x16A60, 0x16AC0, 0x16B50, 0x16D70,
        0x1CCF0, 0x1D7CE, 0x1D7D8, 0x1D7E2, 0x1D7EC, 0x1D7F6, 0x1E140, 0x1E2F0, 0x1E4F0, 0x1E5F1,
        0x1E950, 0x1FBF0,
    ];
    for &base in ND_BASES {
        if (base..base + 10).contains(&cp) {
            return Some((cp - base) as u8);
        }
    }
    None
}

fn parse_python_int(raw: &str) -> Option<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    let (neg, body) = if let Some(rest) = trimmed.strip_prefix('-') {
        (true, rest)
    } else if let Some(rest) = trimmed.strip_prefix('+') {
        (false, rest)
    } else {
        (false, trimmed)
    };
    if body.is_empty() || body.starts_with('_') || body.ends_with('_') {
        return None;
    }
    let mut digits = String::with_capacity(body.len());
    let mut prev_underscore = false;
    for ch in body.chars() {
        if ch == '_' {
            if prev_underscore {
                return None;
            }
            prev_underscore = true;
        } else {
            let d = unicode_decimal_digit(ch)?;
            prev_underscore = false;
            digits.push((b'0' + d) as char);
        }
    }
    if digits.is_empty() || digits.len() > MAX_INT_STR_DIGITS {
        return None;
    }
    let stripped = digits.trim_start_matches('0');
    if stripped.is_empty() {
        return Some("0".to_owned());
    }
    if neg {
        Some(format!("-{stripped}"))
    } else {
        Some(stripped.to_owned())
    }
}

fn parse_python_float(raw: &str) -> Option<f64> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    if !trimmed.contains('_') {
        return trimmed.parse::<f64>().ok();
    }
    // Strip valid Python numeric underscores (between digits only).
    let bytes = trimmed.as_bytes();
    let mut clean = String::with_capacity(trimmed.len());
    for (i, &b) in bytes.iter().enumerate() {
        if b == b'_' {
            let prev = i.checked_sub(1).and_then(|j| bytes.get(j)).copied();
            let next = bytes.get(i + 1).copied();
            if !prev.is_some_and(|c| c.is_ascii_digit())
                || !next.is_some_and(|c| c.is_ascii_digit())
            {
                return None;
            }
        } else {
            clean.push(b as char);
        }
    }
    clean.parse::<f64>().ok()
}

/// Strict RFC 8259 integer grammar (`-?(0|[1-9][0-9]*)`) within Python's digit limit.
fn is_strict_json_int(raw: &str) -> bool {
    let digits = raw.strip_prefix('-').unwrap_or(raw);
    !digits.is_empty()
        && digits.len() <= MAX_INT_STR_DIGITS
        && digits.bytes().all(|b| b.is_ascii_digit())
        && (digits.len() == 1 || !digits.starts_with('0'))
}

fn raw_json_matches_type(raw: &str, type_name: &str) -> bool {
    if is_strict_json_int(raw) {
        return type_name == "integer" || type_name == "number";
    }
    let Ok(decoded) = serde_json::from_str::<Value>(raw) else {
        return false;
    };
    match decoded {
        Value::Bool(_) => type_name == "boolean",
        Value::Number(n) if n.is_i64() || n.is_u64() => {
            type_name == "integer" || type_name == "number"
        }
        Value::Number(_) => type_name == "number",
        Value::Null => type_name == "null",
        Value::Object(_) => type_name == "object",
        Value::Array(_) => type_name == "array",
        Value::String(_) => type_name == "string",
    }
}

fn raw_is_valid_json(raw: &str) -> bool {
    is_strict_json_int(raw) || serde_json::from_str::<Value>(raw).is_ok()
}

/// Coerce a raw XML parameter string against `types` and return its Python-formatted JSON
/// encoding (`parser/chat_parsing/response_parser.py:_coerce`).
pub(crate) fn coerce_xml_value(raw: &str, types: &[String]) -> String {
    let mut active: Vec<&str> = types.iter().map(String::as_str).collect();
    if active.contains(&"string") && active.iter().any(|&t| t != "string") {
        if raw != raw.trim() || !raw_is_valid_json(raw) {
            return python_json(&Value::String(raw.to_owned()), false);
        }
        active.retain(|&t| raw_json_matches_type(raw, t));
    }
    for type_name in active {
        match type_name {
            "integer" => {
                if let Some(int_str) = parse_python_int(raw) {
                    return int_str;
                }
                if let Some(num) = parse_python_float(raw)
                    && num.is_finite()
                    && num.fract() == 0.0
                {
                    if num == 0.0 {
                        return "0".to_owned();
                    }
                    return format!("{num:.0}");
                }
            }
            "number" => {
                if let Some(int_str) = parse_python_int(raw) {
                    return int_str;
                }
                if let Some(num) = parse_python_float(raw)
                    && num.is_finite()
                {
                    if num.fract() == 0.0 && !raw.contains('.') {
                        if num == 0.0 {
                            return "0".to_owned();
                        }
                        return format!("{num:.0}");
                    }
                    return python_float(num);
                }
            }
            "boolean" => match raw.trim().to_ascii_lowercase().as_str() {
                "true" | "1" => return "true".to_owned(),
                "false" | "0" => return "false".to_owned(),
                _ => {}
            },
            "null" => match raw.trim() {
                "null" | "None" => return "null".to_owned(),
                _ => {}
            },
            "object" => {
                if raw
                    .trim_start_matches([' ', '\t', '\n', '\r'])
                    .starts_with('{')
                    && let Some(dumped) = python_json_reencode(raw)
                {
                    return dumped;
                }
            }
            "array" => {
                if raw
                    .trim_start_matches([' ', '\t', '\n', '\r'])
                    .starts_with('[')
                    && let Some(dumped) = python_json_reencode(raw)
                {
                    return dumped;
                }
            }
            _ => {}
        }
    }
    python_json(&Value::String(raw.to_owned()), false)
}

fn st_const(value: &str) -> Value {
    json!({"type": "const_string", "value": value})
}

fn st_one_of(mut elements: Vec<Value>) -> Value {
    if elements.len() == 1 {
        elements.pop().expect("single element")
    } else {
        json!({"type": "or", "elements": elements})
    }
}

fn st_const_strings(values: &[&str]) -> Value {
    st_one_of(values.iter().map(|v| st_const(v)).collect())
}

fn st_sequence(elements: Vec<Value>) -> Value {
    json!({"type": "sequence", "elements": elements})
}

fn st_optional(content: Value) -> Value {
    json!({"type": "optional", "content": content})
}

fn st_tag(begin: String, content: Value, ends: Vec<String>) -> Value {
    json!({"type": "tag", "begin": begin, "content": content, "end": ends})
}

fn beam_param_excludes() -> Vec<String> {
    vec![
        TOOL_CLOSES[0].to_owned(),
        TOOL_CLOSES[1].to_owned(),
        PARAM_FOLLOW.to_owned(),
        PARAM_CLOSE.to_owned(),
    ]
}

fn st_any_text(excludes: Vec<String>, xgrammar_dump: bool) -> Value {
    if xgrammar_dump {
        json!({
            "type": "any_text",
            "excludes": excludes,
            "max_tokens": Value::Null,
            "max_chars": Value::Null,
        })
    } else if excludes.is_empty() {
        json!({"type": "any_text"})
    } else {
        json!({"type": "any_text", "excludes": excludes})
    }
}

fn st_json_schema(schema: Value, xgrammar_dump: bool) -> Value {
    if xgrammar_dump {
        json!({
            "type": "json_schema",
            "json_schema": schema,
            "style": "json",
            "any_order": false,
            "max_whitespace_cnt": Value::Null,
        })
    } else {
        json!({"type": "json_schema", "json_schema": schema})
    }
}

fn beam_any_text(xgrammar_dump: bool) -> Value {
    st_any_text(beam_param_excludes(), xgrammar_dump)
}

fn beam_param_ends(last: bool) -> Vec<String> {
    if last {
        vec![PARAM_CLOSE.to_owned()]
    } else {
        vec![
            format!("{PARAM_CLOSE}{PARAM_OPEN_PREFIX}"),
            format!("{PARAM_CLOSE}\n{PARAM_OPEN_PREFIX}"),
            PARAM_FOLLOW.to_owned(),
        ]
    }
}

fn beam_wrap_arguments(body: Value, optional: bool) -> Value {
    let wrapped = st_sequence(vec![
        json!({"type": "regex", "pattern": "\\n?"}),
        st_const(PARAM_OPEN_PREFIX),
        body,
    ]);
    if optional {
        st_optional(wrapped)
    } else {
        wrapped
    }
}

/// Unconstrained `xml-inline` parameter list (`_XmlFraming.any_parameters`).
fn beam_any_parameters(xgrammar_dump: bool) -> Value {
    let param = |last: bool| {
        st_tag(
            String::new(),
            st_sequence(vec![
                json!({"type": "regex", "pattern": "[^\"]+"}),
                st_const(PARAM_OPEN_SUFFIX),
                beam_any_text(xgrammar_dump),
            ]),
            beam_param_ends(last),
        )
    };
    let more = json!({"type": "star", "content": param(false)});
    beam_wrap_arguments(st_sequence(vec![more, param(true)]), true)
}

fn string_choices(schema: &Value) -> Option<Vec<String>> {
    let Value::Object(map) = schema else {
        return None;
    };
    if let Some(c) = map.get("const") {
        return c.as_str().map(|s| vec![s.to_owned()]);
    }
    let Value::Array(items) = map.get("enum")? else {
        return None;
    };
    if items.is_empty() {
        return None;
    }
    items
        .iter()
        .map(|item| item.as_str().map(str::to_owned))
        .collect()
}

fn valid_xml_param_key(key: &str) -> bool {
    if key.is_empty() || key.contains('"') {
        return false;
    }
    let sample = format!("{PARAM_OPEN_PREFIX}{key}{PARAM_OPEN_SUFFIX}0{PARAM_CLOSE}");
    if TOOL_CLOSES.iter().any(|closer| sample.contains(closer)) {
        return false;
    }
    let parsed = parse_xml_parameters(&sample);
    parsed.len() == 1 && parsed[0].0 == key
}

fn string_format_regex(format: &str) -> Option<&'static str> {
    match format {
        "date" => Some(r"[0-9]{4}-(?:0[1-9]|1[0-2])-(?:0[1-9]|[12][0-9]|3[01])"),
        "time" => Some(
            r"(?:[01][0-9]|2[0-3]):[0-5][0-9]:(?:[0-5][0-9]|60)(?:\.[0-9]+)?(?:Z|[+-](?:[01][0-9]|2[0-3]):[0-5][0-9])",
        ),
        "date-time" => Some(
            r"[0-9]{4}-(?:0[1-9]|1[0-2])-(?:0[1-9]|[12][0-9]|3[01])T(?:[01][0-9]|2[0-3]):[0-5][0-9]:(?:[0-5][0-9]|60)(?:\.[0-9]+)?(?:Z|[+-](?:[01][0-9]|2[0-3]):[0-5][0-9])",
        ),
        "email" => Some(
            r"[A-Za-z0-9_!#$%&'*+/=?^`{|}~-]+(?:\.[A-Za-z0-9_!#$%&'*+/=?^`{|}~-]+)*@[A-Za-z0-9](?:[A-Za-z0-9-]*[A-Za-z0-9])?(?:\.[A-Za-z0-9][A-Za-z0-9-]*[A-Za-z0-9])*",
        ),
        "hostname" => {
            Some(r"[a-z0-9](?:[a-z0-9-]*[a-z0-9])?(?:\.[a-z0-9](?:[a-z0-9-]*[a-z0-9])?)*")
        }
        "ipv4" => Some(
            r"(?:(?:25[0-5]|2[0-4][0-9]|[01]?[0-9]?[0-9])\.){3}(?:25[0-5]|2[0-4][0-9]|[01]?[0-9]?[0-9])",
        ),
        "uuid" => Some(r"[0-9A-Fa-f]{8}(?:-[0-9A-Fa-f]{4}){3}-[0-9A-Fa-f]{12}"),
        "uri" => Some(
            r"[A-Za-z][A-Za-z+.-]*:(?://(?:(?:[A-Za-z0-9_.~!$&'()*+,;=:-]|%[0-9A-Fa-f]{2})*@)?(?:[A-Za-z0-9_.~!$&'()*+,;=-]|%[0-9A-Fa-f]{2})*(?::[0-9]*)?(?:/(?:[A-Za-z0-9_.~!$&'()*+,;=:@-]|%[0-9A-Fa-f]{2})*)*|/?(?:(?:[A-Za-z0-9_.~!$&'()*+,;=:@-]|%[0-9A-Fa-f]{2})+(?:/(?:[A-Za-z0-9_.~!$&'()*+,;=:@-]|%[0-9A-Fa-f]{2})*)*)?)(?:\?(?:[A-Za-z0-9_.~!$&'()*+,;=:@/?-]|%[0-9A-Fa-f]{2})*)?(?:#(?:[A-Za-z0-9_.~!$&'()*+,;=:@/?-]|%[0-9A-Fa-f]{2})*)?",
        ),
        _ => None,
    }
}

/// Conservative check mirroring `response_template_structural_tag.py:_may_write`:
/// returns `true` if `pattern` may emit `<` or `\n` (the first chars of Beam XML excludes),
/// or uses constructs we decline to prove safe.
fn regex_may_write_beam_exclude(pattern: &str) -> bool {
    fn escape_char(chars: &[char], i: &mut usize) -> Option<Result<char, char>> {
        let ch = *chars.get(*i)?;
        *i += 1;
        match ch {
            'n' => Some(Ok('\n')),
            'r' => Some(Ok('\r')),
            't' => Some(Ok('\t')),
            'f' => Some(Ok('\x0C')),
            'v' => Some(Ok('\x0B')),
            'd' | 'D' | 's' | 'S' | 'w' | 'W' => Some(Err(ch)),
            'x' | 'u' | 'U' | 'p' | 'P' | 'b' | 'B' | 'A' | 'Z' | '0'..='9' => None,
            other => Some(Ok(other)),
        }
    }

    fn class_matches(class_ch: char, target: char) -> bool {
        match class_ch {
            'd' => target.is_ascii_digit(),
            'D' => !target.is_ascii_digit(),
            's' => target.is_ascii_whitespace(),
            'S' => !target.is_ascii_whitespace(),
            'w' => target.is_ascii_alphanumeric() || target == '_',
            'W' => !(target.is_ascii_alphanumeric() || target == '_'),
            _ => true,
        }
    }

    fn parse_char_class(chars: &[char], i: &mut usize) -> bool {
        let negated = chars.get(*i) == Some(&'^');
        if negated {
            *i += 1;
        }
        let mut matched_lt = false;
        let mut matched_nl = false;
        let mut first = true;
        while *i < chars.len() {
            let ch = chars[*i];
            if ch == ']' && !first {
                *i += 1;
                return (matched_lt != negated) || (matched_nl != negated);
            }
            first = false;
            *i += 1;
            let start = if ch == '\\' {
                match escape_char(chars, i) {
                    Some(Ok(c)) => c,
                    Some(Err(cls)) => {
                        matched_lt |= class_matches(cls, '<');
                        matched_nl |= class_matches(cls, '\n');
                        continue;
                    }
                    None => return true,
                }
            } else {
                ch
            };
            if chars.get(*i) == Some(&'-') && chars.get(*i + 1).is_some_and(|&c| c != ']') {
                *i += 1;
                let end_ch = chars[*i];
                *i += 1;
                let end = if end_ch == '\\' {
                    match escape_char(chars, i) {
                        Some(Ok(c)) => c,
                        _ => return true,
                    }
                } else {
                    end_ch
                };
                if start <= '<' && '<' <= end {
                    matched_lt = true;
                }
                if start <= '\n' && '\n' <= end {
                    matched_nl = true;
                }
            } else {
                matched_lt |= start == '<';
                matched_nl |= start == '\n';
            }
        }
        true
    }

    let chars: Vec<char> = pattern.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        match chars[i] {
            '<' | '\n' | '.' => return true,
            '[' => {
                i += 1;
                if parse_char_class(&chars, &mut i) {
                    return true;
                }
            }
            '\\' => {
                i += 1;
                match escape_char(&chars, &mut i) {
                    Some(Ok('<' | '\n')) => return true,
                    Some(Ok(_)) => {}
                    Some(Err(cls)) => {
                        if class_matches(cls, '<') || class_matches(cls, '\n') {
                            return true;
                        }
                    }
                    None => return true,
                }
            }
            '(' => {
                i += 1;
                if chars.get(i) == Some(&'?') {
                    // Allow non-capturing `(?:...)`; reject inline flags `(?i...)` and lookarounds.
                    if chars.get(i + 1) == Some(&':') {
                        i += 2;
                    } else {
                        return true;
                    }
                }
            }
            _ => i += 1,
        }
    }
    false
}

fn strict_string_regex(map: &Map<String, Value>, types: &[String]) -> Option<Value> {
    if map
        .keys()
        .any(|k| !ANNOTATION_KEYS.contains(&k.as_str()) && !STRING_REGEX_KEYS.contains(&k.as_str()))
    {
        return None;
    }
    if types.len() != 1 || types[0] != "string" {
        return None;
    }
    let pattern = if let Some(fmt) = map.get("format") {
        string_format_regex(fmt.as_str()?)?
    } else {
        map.get("pattern")?.as_str()?
    };
    if regex_may_write_beam_exclude(pattern) || regex::Regex::new(pattern).is_err() {
        return None;
    }
    Some(json!({"type": "regex", "pattern": pattern}))
}

fn strict_text_param_value(
    schema: &Value,
    root: &Value,
    xgrammar_dump: bool,
    seen: &mut HashSet<String>,
    depth: usize,
) -> Option<Value> {
    if depth >= MAX_SCHEMA_DEPTH {
        return None;
    }
    let resolved = resolve_schema_rec(schema, root, seen, depth)?;
    if resolved == Value::Bool(true) {
        return Some(beam_any_text(xgrammar_dump));
    }
    let Value::Object(map) = &resolved else {
        return None;
    };
    let types = schema_types(&resolved);
    if map.contains_key("format") || map.contains_key("pattern") {
        return strict_string_regex(map, &types);
    }
    if map
        .keys()
        .any(|k| !ANNOTATION_KEYS.contains(&k.as_str()) && !TEXT_ALLOWED_KEYS.contains(&k.as_str()))
    {
        return None;
    }
    let has_branches = map
        .get("anyOf")
        .and_then(Value::as_array)
        .is_some_and(|b| !b.is_empty())
        || map
            .get("oneOf")
            .and_then(Value::as_array)
            .is_some_and(|b| !b.is_empty());
    if map.contains_key("enum") || map.contains_key("const") {
        let choices = string_choices(&resolved)?;
        if has_branches || types.iter().any(|t| t != "string") {
            return None;
        }
        let safe = choices.iter().all(|choice| {
            let sample = format!("{PARAM_OPEN_PREFIX}k{PARAM_OPEN_SUFFIX}{choice}{PARAM_CLOSE}");
            !TOOL_CLOSES.iter().any(|c| sample.contains(c))
                && parse_xml_parameters(&sample) == vec![("k".to_owned(), choice.clone())]
        });
        if !safe {
            return None;
        }
        return Some(st_one_of(choices.iter().map(|c| st_const(c)).collect()));
    }
    let any_text = beam_any_text(xgrammar_dump);
    for kw in ["anyOf", "oneOf"] {
        if let Some(Value::Array(branches)) = map.get(kw) {
            for branch in branches {
                if strict_text_param_value(branch, root, xgrammar_dump, seen, depth + 1)
                    != Some(any_text.clone())
                {
                    return None;
                }
            }
        }
    }
    Some(any_text)
}

fn strict_param_value(
    schema: &Value,
    root: &Value,
    xgrammar_dump: bool,
    seen: &mut HashSet<String>,
    depth: usize,
) -> Option<Value> {
    if schema == &Value::Bool(false) || depth >= MAX_SCHEMA_DEPTH {
        return None;
    }
    let resolved = resolve_schema_rec(schema, root, seen, depth)?;
    let types = schema_types(&resolved);
    if !types.is_empty() && !types.iter().any(|t| t == "string") {
        let Value::Object(mut obj) = resolved else {
            return None;
        };
        let mut json_schema = if obj.get("nullable") == Some(&Value::Bool(true)) {
            let mut wrap = Map::new();
            wrap.insert(
                "anyOf".to_owned(),
                Value::Array(vec![Value::Object(obj), json!({"type": "null"})]),
            );
            wrap
        } else {
            std::mem::take(&mut obj)
        };
        if let Value::Object(root_map) = root {
            for def_key in ["$defs", "definitions"] {
                if let Some(defs) = root_map.get(def_key) {
                    json_schema
                        .entry(def_key.to_owned())
                        .or_insert_with(|| defs.clone());
                }
            }
        }
        return Some(st_json_schema(Value::Object(json_schema), xgrammar_dump));
    }
    strict_text_param_value(&resolved, root, xgrammar_dump, seen, depth)
}

/// Strict `xml-inline` arguments in declared and alphabetical order
/// (`function_call/response_template_structural_tag.py:_strict_xml_arguments`).
fn strict_xml_arguments(parameters: &Value, xgrammar_dump: bool) -> Result<Option<Value>, String> {
    let Value::Object(map) = parameters else {
        return Ok(None);
    };
    if map
        .keys()
        .any(|k| !ANNOTATION_KEYS.contains(&k.as_str()) && !OBJECT_KEYS.contains(&k.as_str()))
    {
        return Ok(None);
    }
    let Some(props_val) = map.get("properties") else {
        return Ok(match map.get("additionalProperties") {
            Some(Value::Bool(false)) => Some(st_const("")),
            None | Some(Value::Bool(true)) => Some(beam_any_parameters(xgrammar_dump)),
            Some(Value::Object(m)) if m.is_empty() => Some(beam_any_parameters(xgrammar_dump)),
            _ => None,
        });
    };
    let Value::Object(properties) = props_val else {
        return Ok(None);
    };
    if matches!(map.get("additionalProperties"), Some(v) if v != &Value::Bool(false)) {
        return Ok(None);
    }
    let required: Vec<String> = match map.get("required") {
        None | Some(Value::Null) => Vec::new(),
        Some(Value::Array(items)) => {
            let mut req = Vec::with_capacity(items.len());
            for item in items {
                let Some(name) = item.as_str() else {
                    return Ok(None);
                };
                req.push(name.to_owned());
            }
            req
        }
        _ => return Ok(None),
    };
    let mut keys: Vec<String> = properties.keys().cloned().collect();
    for req in &required {
        if !properties.contains_key(req) {
            keys.push(req.clone());
        }
    }
    if keys.is_empty() {
        return Ok(Some(st_const("")));
    }
    let mut more_tags: Vec<(String, Value)> = Vec::with_capacity(keys.len());
    let mut final_tags: Vec<(String, Value)> = Vec::with_capacity(keys.len());
    for key in &keys {
        if !valid_xml_param_key(key) {
            return Err(format!(
                "parameter name {key:?} cannot be encoded in tool calls"
            ));
        }
        let mut seen = HashSet::new();
        let val_format = match properties.get(key) {
            Some(prop_schema) => {
                match strict_param_value(prop_schema, parameters, xgrammar_dump, &mut seen, 0) {
                    Some(fmt) => fmt,
                    None => return Ok(None),
                }
            }
            None => beam_any_text(xgrammar_dump),
        };
        let begin = format!("{key}{PARAM_OPEN_SUFFIX}");
        more_tags.push((
            key.clone(),
            st_tag(begin.clone(), val_format.clone(), beam_param_ends(false)),
        ));
        final_tags.push((
            key.clone(),
            st_tag(begin, val_format, beam_param_ends(true)),
        ));
    }
    let req_set: HashSet<&str> = required.iter().map(String::as_str).collect();
    let ordered = |order: &[String]| -> Value {
        let before: Vec<Value> = order
            .iter()
            .map(|k| {
                let tag = more_tags
                    .iter()
                    .find(|(name, _)| name == k)
                    .expect("key present")
                    .1
                    .clone();
                if req_set.contains(k.as_str()) {
                    tag
                } else {
                    st_optional(tag)
                }
            })
            .collect();
        let finals: Vec<Value> = order
            .iter()
            .map(|k| {
                final_tags
                    .iter()
                    .find(|(name, _)| name == k)
                    .expect("key present")
                    .1
                    .clone()
            })
            .collect();
        fn build_last(before: &[Value], finals: &[Value], start: usize, stop: usize) -> Value {
            if stop - start == 1 {
                return finals[start].clone();
            }
            let mid = (start + stop) / 2;
            let mut right = before[start..mid].to_vec();
            right.push(build_last(before, finals, mid, stop));
            st_one_of(vec![
                build_last(before, finals, start, mid),
                st_sequence(right),
            ])
        }
        let first = order
            .iter()
            .enumerate()
            .filter(|(_, k)| req_set.contains(k.as_str()))
            .map(|(i, _)| i)
            .max()
            .unwrap_or(0);
        let mut elems = before[..first].to_vec();
        elems.push(build_last(&before, &finals, first, order.len()));
        st_sequence(elems)
    };
    let mut sorted_keys = keys.clone();
    sorted_keys.sort();
    let mut orders = vec![ordered(&keys)];
    if sorted_keys != keys {
        orders.push(ordered(&sorted_keys));
    }
    Ok(Some(beam_wrap_arguments(
        st_one_of(orders),
        required.is_empty(),
    )))
}

pub const REASONING_IN_GRAMMAR_KEY: &str = "__sglang_reasoning_in_grammar";

fn escape_regex_literal(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for ch in text.chars() {
        if matches!(
            ch,
            '.' | '^' | '$' | '*' | '+' | '?' | '{' | '}' | '[' | ']' | '\\' | '|' | '(' | ')'
        ) {
            out.push('\\');
        }
        out.push(ch);
    }
    out
}

/// Beam's message-start thinking tag (`_thinking_format` in
/// `function_call/response_template_structural_tag.py` with `nonempty=True`).
fn beam_thinking_tag(xgrammar_dump: bool) -> Value {
    st_tag(
        THINK_OPEN.to_owned(),
        st_sequence(vec![
            json!({"type": "regex", "pattern": "[^<]"}),
            st_any_text(Vec::new(), xgrammar_dump),
        ]),
        THINK_CLOSES.iter().map(|s| (*s).to_owned()).collect(),
    )
}

fn beam_answer_text(xgrammar_dump: bool) -> Vec<Value> {
    vec![
        st_any_text(
            CONTENT_CLOSES.iter().map(|s| (*s).to_owned()).collect(),
            xgrammar_dump,
        ),
        st_optional(st_const_strings(CONTENT_CLOSES)),
    ]
}

fn beam_reply_format(xgrammar_dump: bool) -> Value {
    let mut elems = vec![st_const(CONTENT_OPEN)];
    elems.extend(beam_answer_text(xgrammar_dump));
    st_sequence(elems)
}

// `function_call/utils.py:209-325`: schema-bearing keywords only (never `default`/`examples`).
const SUBSCHEMA_MAP_KEYWORDS: &[&str] = &["properties", "patternProperties", "dependentSchemas"];
const SUBSCHEMA_KEYWORDS: &[&str] = &[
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

fn iter_subschemas(node: &Map<String, Value>, with_definitions: bool) -> Vec<&Value> {
    let mut out = Vec::new();
    for &key in SUBSCHEMA_MAP_KEYWORDS {
        if let Some(map) = node.get(key).and_then(Value::as_object) {
            out.extend(map.values());
        }
    }
    if with_definitions {
        for key in ["$defs", "definitions"] {
            if let Some(map) = node.get(key).and_then(Value::as_object) {
                out.extend(map.values());
            }
        }
    }
    for &key in SUBSCHEMA_KEYWORDS {
        if let Some(val) = node.get(key) {
            if let Some(list) = val.as_array() {
                out.extend(list.iter());
            } else {
                out.push(val);
            }
        }
    }
    out
}

fn percent_decode(s: &str) -> String {
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%'
            && i + 2 < bytes.len()
            && let Ok(hex) = std::str::from_utf8(&bytes[i + 1..i + 3])
            && let Ok(byte) = u8::from_str_radix(hex, 16)
        {
            out.push(byte);
            i += 3;
            continue;
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8(out).unwrap_or_else(|_| s.to_owned())
}

fn resolve_json_pointer<'a>(mut node: &'a Value, parts: &[String]) -> Option<&'a Value> {
    for part in parts {
        match node {
            Value::Object(map) => node = map.get(part)?,
            Value::Array(list) => {
                let idx = part.parse::<usize>().ok()?;
                node = list.get(idx)?;
            }
            _ => return None,
        }
    }
    Some(node)
}

/// Promote nested reachable `$defs`/`definitions` referenced by root-relative `#/...`
/// pointers to the top level of `schema` (`function_call/utils.py:hoist_json_schema_defs`).
pub(crate) fn hoist_json_schema_defs(schema: &mut Value) {
    let Some(root_map) = schema.as_object() else {
        return;
    };
    let keys: Vec<&str> = ["$defs", "definitions"]
        .into_iter()
        .filter(|key| !root_map.contains_key(*key))
        .collect();
    if keys.is_empty() {
        return;
    }
    let mut collected: HashMap<&str, Map<String, Value>> =
        keys.iter().map(|&k| (k, Map::new())).collect();

    fn collect(
        node: &Value,
        is_root: bool,
        keys: &[&str],
        collected: &mut HashMap<&str, Map<String, Value>>,
    ) -> bool {
        let Some(map) = node.as_object() else {
            return true;
        };
        if !is_root && (map.contains_key("$id") || map.contains_key("id")) {
            return false;
        }
        for &key in keys {
            if let Some(nested) = map.get(key).and_then(Value::as_object) {
                let target = collected.get_mut(key).expect("initialized");
                for (name, def) in nested {
                    if let Some(existing) = target.get(name)
                        && existing != def
                    {
                        return false;
                    }
                    target.insert(name.clone(), def.clone());
                }
            }
        }
        iter_subschemas(map, true)
            .into_iter()
            .all(|child| collect(child, false, keys, collected))
    }

    if !collect(schema, true, &keys, &mut collected) {
        return;
    }

    // BFS/DFS reachable definitions from root (`_reachable_definitions`).
    let mut reached: HashMap<&str, HashSet<String>> =
        keys.iter().map(|&k| (k, HashSet::new())).collect();
    let mut visited: HashSet<usize> = HashSet::new();
    let mut pending: Vec<&Value> = vec![schema];
    while let Some(node) = pending.pop() {
        if let Some(list) = node.as_array() {
            pending.extend(list.iter());
            continue;
        }
        let Some(map) = node.as_object() else {
            continue;
        };
        let ptr = (node as *const Value) as usize;
        if !visited.insert(ptr) {
            continue;
        }
        pending.extend(iter_subschemas(map, false));
        let Some(ref_str) = map.get("$ref").and_then(Value::as_str) else {
            continue;
        };
        let Some(rest) = ref_str.strip_prefix("#/") else {
            continue;
        };
        let parts: Vec<String> = percent_decode(rest)
            .split('/')
            .map(|p| p.replace("~1", "/").replace("~0", "~"))
            .collect();
        if parts.is_empty() {
            continue;
        }
        if let Some(defs) = collected.get(parts[0].as_str())
            && parts.len() > 1
            && let Some(def) = defs.get(&parts[1])
        {
            if let Some(set) = reached.get_mut(parts[0].as_str()) {
                set.insert(parts[1].clone());
            }
            if let Some(resolved) = resolve_json_pointer(def, &parts[2..]) {
                pending.push(resolved);
            }
        } else if let Some(resolved) = resolve_json_pointer(schema, &parts) {
            pending.push(resolved);
        }
    }

    if let Some(root_mut) = schema.as_object_mut() {
        for &key in &keys {
            let needed: Map<String, Value> = collected
                .get(key)
                .into_iter()
                .flat_map(|m| m.iter())
                .filter(|(name, _)| reached.get(key).is_some_and(|set| set.contains(*name)))
                .map(|(k, v)| (k.clone(), v.clone()))
                .collect();
            if !needed.is_empty() {
                root_mut.insert(key.to_owned(), Value::Object(needed));
            }
        }
    }
}

fn beam_tool_calls_elements_opt(
    tools: &[(&str, Option<&Value>, bool)],
    parallel_tool_calls: bool,
    xgrammar_dump: bool,
) -> Result<Option<Vec<Value>>, ProcessorError> {
    let default_params = json!({"type": "object", "properties": {}});
    // Pass 1 (`response_template_structural_tag.py:1026-1050`): check every tool's
    // schema expressibility before name-encoding errors so `supports_structural_tag`
    // always falls back to JSON if any explicit `strict: true` tool is inexpressible.
    let mut arg_formats = Vec::with_capacity(tools.len());
    for &(_, parameters, strict) in tools {
        let mut hoisted = parameters
            .cloned()
            .unwrap_or_else(|| default_params.clone());
        hoist_json_schema_defs(&mut hoisted);
        // `BeamDetector.strict_arguments = True`: hold arguments to schema where possible;
        // explicit `strict: true` never silently downgrades to unconstrained XML.
        let args = match strict_xml_arguments(&hoisted, xgrammar_dump) {
            Ok(Some(fmt)) => fmt,
            Ok(None) if strict => return Ok(None),
            Ok(None) => beam_any_parameters(xgrammar_dump),
            Err(msg) if strict => return Err(ProcessorError::InvalidRequest(msg)),
            Err(_) => beam_any_parameters(xgrammar_dump),
        };
        arg_formats.push(args);
    }
    // Pass 2: validate and encode tool names into opener regexes.
    let mut call_formats = Vec::with_capacity(tools.len());
    for (&(name, _, _), args) in tools.iter().zip(arg_formats) {
        if name.is_empty() || name.chars().any(|c| c.is_whitespace() || c == '<') {
            return Err(ProcessorError::InvalidRequest(format!(
                "tool name {name:?} cannot be encoded in tool calls"
            )));
        }
        let pattern = format!(
            "{TOOL_OPEN_PREFIX}{}{}",
            escape_regex_literal(name),
            escape_regex_literal(TOOL_OPEN_SUFFIX),
        );
        let opener = json!({"type": "regex", "pattern": pattern});
        call_formats.push(st_sequence(vec![opener, args]));
    }
    let call = st_one_of(call_formats);
    let closers = st_const_strings(TOOL_CLOSES);
    let mut elements = vec![call.clone()];
    if parallel_tool_calls {
        elements.push(json!({
            "type": "star",
            "content": st_sequence(vec![closers.clone(), call]),
        }));
    }
    elements.push(st_optional(closers));
    Ok(Some(elements))
}

/// Whether all declared tools support Beam's native structural tag
/// (`function_call/beam_detector.py:BeamDetector.supports_structural_tag`,
/// `function_call/response_template_structural_tag.py:supports_tool_call_structural_tag`).
pub fn beam_supports_tool_call_structural_tag(tools: &[(&str, Option<&Value>, bool)]) -> bool {
    if tools.is_empty() {
        return false;
    }
    match beam_tool_calls_elements_opt(tools, true, true) {
        Ok(opt) => opt.is_some(),
        Err(_) => true,
    }
}

/// Build Beam's xgrammar structural tag for `required` or named `tool_choice`,
/// returning `Ok(None)` when an explicit `strict: true` schema cannot be held in XML
/// (`function_call/beam_detector.py:BeamDetector.get_structural_tag`,
/// `function_call/response_template_structural_tag.py:tool_call_structural_tag`).
pub fn beam_tool_choice_structural_tag_opt(
    tools: &[(&str, Option<&Value>, bool)],
    parallel_tool_calls: bool,
    include_thinking: bool,
) -> Result<Option<String>, ProcessorError> {
    let Some(mut elements) = beam_tool_calls_elements_opt(tools, parallel_tool_calls, true)? else {
        return Ok(None);
    };
    if include_thinking {
        elements.insert(0, beam_thinking_tag(true));
    }
    let tag = json!({
        "type": "structural_tag",
        "format": st_sequence(elements),
    });
    Ok(Some(python_json(&tag, true)))
}

/// Build Beam's xgrammar per-turn structural tag for `auto` or `none`, returning
/// `Ok(None)` when a `strict: true` tool cannot be held in XML
/// (`function_call/beam_detector.py:BeamDetector.constrains_every_turn`).
pub fn beam_turn_structural_tag_opt(
    tools: &[(&str, Option<&Value>, bool)],
    parallel_tool_calls: bool,
    include_thinking: bool,
) -> Result<Option<String>, ProcessorError> {
    let reply = beam_reply_format(true);
    let mut elements = if tools.is_empty() {
        vec![reply]
    } else {
        let Some(call_elems) = beam_tool_calls_elements_opt(tools, parallel_tool_calls, true)?
        else {
            return Ok(None);
        };
        let calls = st_sequence(call_elems);
        vec![st_one_of(vec![calls, reply])]
    };
    if include_thinking {
        elements.insert(0, beam_thinking_tag(true));
    }
    let tag = json!({
        "type": "structural_tag",
        "format": st_sequence(elements),
    });
    Ok(Some(python_json(&tag, true)))
}

/// Build Beam's xgrammar per-turn structural tag for `auto` or `none`, erroring
/// when a `strict: true` tool cannot be enforced
/// (`function_call/beam_detector.py:BeamDetector.validate_structure_constraint_request`).
pub fn beam_turn_structural_tag(
    tools: &[(&str, Option<&Value>, bool)],
    parallel_tool_calls: bool,
    include_thinking: bool,
) -> Result<String, ProcessorError> {
    match beam_turn_structural_tag_opt(tools, parallel_tool_calls, include_thinking)? {
        Some(tag) => Ok(tag),
        None => {
            let requested = if tools.iter().any(|&(_, _, strict)| strict) {
                "strict tools"
            } else {
                "parallel_tool_calls=False"
            };
            Err(ProcessorError::InvalidRequest(format!(
                "BeamDetector cannot enforce {requested} with automatic tool choice for this response template"
            )))
        }
    }
}

/// Build Beam's structural tag for the rest of a continued final-channel answer
/// (`parser/beam.py:BeamReasoningDetector.answer_rest_structural_tag`).
pub fn beam_answer_rest_structural_tag() -> String {
    let tag = json!({
        "type": "structural_tag",
        "format": st_sequence(beam_answer_text(false)),
    });
    python_json(&tag, true)
}

/// Build Beam's structural tag for `response_format` JSON schema, prepending
/// the message-start thinking tag when `include_thinking` is true, returning
/// `Ok(None)` when a `strict: true` tool cannot be held in XML
/// (`parser/beam.py:BeamReasoningDetector.json_answer_structural_tag`).
pub fn beam_json_answer_structural_tag(
    schema_json: &str,
    tools: &[(&str, Option<&Value>, bool)],
    parallel_tool_calls: bool,
    include_thinking: bool,
) -> Result<Option<String>, ProcessorError> {
    let schema: Value = serde_json::from_str(schema_json)
        .map_err(|error| ProcessorError::InvalidRequest(format!("invalid json_schema: {error}")))?;
    let reply = st_sequence(vec![st_const(CONTENT_OPEN), st_json_schema(schema, false)]);
    let mut elements = if tools.is_empty() {
        vec![reply]
    } else {
        let Some(call_elems) = beam_tool_calls_elements_opt(tools, parallel_tool_calls, false)?
        else {
            return Ok(None);
        };
        let calls = st_sequence(call_elems);
        vec![st_one_of(vec![calls, reply])]
    };
    if include_thinking {
        elements.insert(0, beam_thinking_tag(false));
    }
    let tag = json!({
        "type": "structural_tag",
        "format": st_sequence(elements),
    });
    Ok(Some(python_json(&tag, true)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strict_xml_handles_optional_str_formats_allof_and_cycles() {
        // Optional[str] (`anyOf: [string, null]`) must stay strict XML (not downgrade).
        let optional_str = json!({
            "type": "object",
            "properties": {
                "cursor": {"anyOf": [{"type": "string"}, {"type": "null"}]},
                "count": {"allOf": [{"type": "integer"}, {"minimum": 0}]},
                "id": {"type": "string", "format": "uuid"},
                "slug": {"type": "string", "pattern": "^[a-z0-9_-]+$"}
            },
            "required": ["count"]
        });
        let fmt = strict_xml_arguments(&optional_str, true).unwrap();
        let serialized = fmt.expect("strict XML tag").to_string();
        assert!(serialized.contains("\"type\":\"integer\""));
        assert!(serialized.contains("[0-9A-Fa-f]{8}"));
        assert!(serialized.contains("^[a-z0-9_-]+$"));

        // Unsafe pattern (may emit `<` or `\n`) is rejected from strict XML.
        let unsafe_pat = json!({
            "type": "object",
            "properties": {"x": {"type": "string", "pattern": ".*"}}
        });
        assert_eq!(strict_xml_arguments(&unsafe_pat, true).unwrap(), None);

        // Recursive $ref cycle terminates cleanly without overflowing the stack.
        let recursive = json!({
            "type": "object",
            "$defs": {
                "Node": {"anyOf": [{"type": "string"}, {"$ref": "#/$defs/Node"}]}
            },
            "properties": {"n": {"$ref": "#/$defs/Node"}}
        });
        assert_eq!(strict_xml_arguments(&recursive, true).unwrap(), None);

        // Explicit `strict: true` never downgrades to unconstrained XML.
        let unrepresentable = json!({
            "type": "object",
            "properties": {"a": {"type": "string"}},
            "additionalProperties": {"type": "string"}
        });
        let strict_tools = [("f", Some(&unrepresentable), true)];
        assert_eq!(
            beam_tool_choice_structural_tag_opt(&strict_tools, true, false).unwrap(),
            None
        );
        assert!(beam_turn_structural_tag(&strict_tools, true, false).is_err());
        let non_strict_tools = [("f", Some(&unrepresentable), false)];
        assert!(
            beam_tool_choice_structural_tag_opt(&non_strict_tools, true, false)
                .unwrap()
                .is_some()
        );
    }

    #[test]
    fn continuation_prefix_predicates_match_python() {
        assert!(beam_starts_message("...<|start|>assistant"));
        assert!(!beam_starts_message(
            "...<|start|>assistant<|channel|>final<|message|>Hi"
        ));
        assert!(beam_answer_rest_structural_tag_for_prefix("...<|start|>assistant").is_none());
        assert!(
            beam_answer_rest_structural_tag_for_prefix(
                "...<|start|>assistant<|channel|>final<|message|>Hi"
            )
            .is_some()
        );
        // An already closed answer does not take the answer-rest tag.
        assert!(
            beam_answer_rest_structural_tag_for_prefix(
                "...<|start|>assistant<|channel|>final<|message|>Hi<|return|>"
            )
            .is_none()
        );
        // R3-A: prefix region state preserves open thinking and open tool call regions.
        assert_eq!(
            beam_prefix_region_state("...<|start|>assistant<|channel|>analysis<|message|>"),
            BeamPrefixState::InThinking
        );
        assert_eq!(
            beam_prefix_region_state(
                "...<|start|>assistant to=bash<|channel|>analysis <|constrain|>xml<|message|><rfl:parameter name=\"cmd\">\npwd"
            ),
            BeamPrefixState::InToolCall {
                tool_name: "bash".to_owned(),
                body: "<rfl:parameter name=\"cmd\">\npwd".to_owned(),
            }
        );
    }

    #[test]
    fn settle_beam_stop_checks_call_token_id_and_raw_regions() {
        let tools = [json!({"type": "function", "function": {"name": "f"}})];
        // Non-<|call|> stop token never trims literal `<|call|>` at end of JSON answer.
        let cfg = BeamStopSettlementConfig {
            grammar_start: Some(BeamGrammarStart::AtAnswer),
            call_token_id: Some(200012),
            ..Default::default()
        };
        let mut raw = "<|channel|>final<|message|>{\"s\":\"<|call|>\"}<|call|>".to_owned();
        let full = raw.clone();
        settle_beam_stop(&cfg, &mut raw, &full, Some("stop"), Some(200002), &tools);
        assert_eq!(raw, full);

        // Matched `<|call|>` token trims `<|call|>` after JSON answer.
        settle_beam_stop(&cfg, &mut raw, &full, Some("stop"), Some(200012), &tools);
        assert_eq!(raw, "<|channel|>final<|message|>{\"s\":\"<|call|>\"}");

        // R2-7: `AtAnswer` with `tool_grammar: false` does not restore a closer on EOS,
        // even when a tool call was left open before the answer.
        let mut at_answer_open = "<|channel|>analysis<|message|>ok<|end|><|start|>assistant to=f<|channel|>analysis <|constrain|>xml<|message|><rfl:parameter name=\"x\">\n1\n</rfl:parameter>".to_owned();
        let full_at_answer_open = at_answer_open.clone();
        settle_beam_stop(
            &cfg,
            &mut at_answer_open,
            &full_at_answer_open,
            Some("stop"),
            Some(200002),
            &tools,
        );
        assert_eq!(at_answer_open, full_at_answer_open);

        // `AfterReasoning` trims `<|call|>` only after thinking closed.
        let after_cfg = BeamStopSettlementConfig {
            grammar_start: Some(BeamGrammarStart::AfterReasoning),
            call_token_id: Some(200012),
            ..Default::default()
        };
        let mut after_think =
            "<|channel|>analysis<|message|>ok<|end|><|start|>assistant[{\"name\":\"f\"}]<|call|>"
                .to_owned();
        let full_after = after_think.clone();
        settle_beam_stop(
            &after_cfg,
            &mut after_think,
            &full_after,
            Some("stop"),
            Some(200012),
            &tools,
        );
        assert_eq!(
            after_think,
            "<|channel|>analysis<|message|>ok<|end|><|start|>assistant[{\"name\":\"f\"}]"
        );

        // EOS inside an open tool call restores `<|call|>`, but ignores literal syntax in final answer.
        let tool_cfg = BeamStopSettlementConfig {
            tool_grammar: true,
            call_token_id: Some(200012),
            ..Default::default()
        };
        let mut open_call = "<|channel|>analysis<|message|>ok<|end|><|start|>assistant to=f<|channel|>analysis <|constrain|>xml<|message|><rfl:parameter name=\"x\">\n1\n</rfl:parameter>".to_owned();
        let full_open = open_call.clone();
        settle_beam_stop(
            &tool_cfg,
            &mut open_call,
            &full_open,
            Some("stop"),
            Some(200002),
            &tools,
        );
        assert!(open_call.ends_with(BEAM_TOOL_CLOSE_TOKEN));

        let mut quoted_in_answer = "<|channel|>final<|message|>Example:  to=f<|channel|>analysis <|constrain|>xml<|message|>".to_owned();
        let full_quoted = quoted_in_answer.clone();
        settle_beam_stop(
            &tool_cfg,
            &mut quoted_in_answer,
            &full_quoted,
            Some("stop"),
            Some(200002),
            &tools,
        );
        assert_eq!(quoted_in_answer, full_quoted);
    }

    #[test]
    fn coerce_xml_value_python_int_and_partial_header_edge_cases() {
        assert_eq!(coerce_xml_value("1_000", &["integer".into()]), "1000");
        assert_eq!(coerce_xml_value("１２", &["integer".into()]), "12");
        assert_eq!(coerce_xml_value("𝟙𝟚", &["integer".into()]), "12");
        let huge = "9".repeat(4301);
        assert_eq!(
            coerce_xml_value(&huge, &["integer".into()]),
            format!("\"{huge}\"")
        );
        let big_u128 = "99999999999999999999";
        let mixed = ["string".into(), "integer".into()];
        assert_eq!(coerce_xml_value(big_u128, &mixed), big_u128);
        assert_eq!(coerce_xml_value("0012", &mixed), "\"0012\"");
        assert_eq!(coerce_xml_value("-01", &mixed), "\"-01\"");
        assert_eq!(coerce_xml_value("１２", &mixed), "\"１２\"");
        assert!(closer_inside_xml_content("<rfl:para", 9, None));
        // R2-8: name-encoding ValueError in `supports_structural_tag` returns true.
        assert!(beam_supports_tool_call_structural_tag(&[
            ("ok", None, false),
            ("bad\nname", None, false),
        ]));
        // R3-6: two-pass ordering returns false whenever ANY explicit strict tool is
        // XML-inexpressible, regardless of whether an unencodable name appears earlier.
        let inexpressible = json!({
            "type": "object",
            "properties": {},
            "additionalProperties": {"type": "string"}
        });
        assert!(!beam_supports_tool_call_structural_tag(&[
            ("bad\nname", None, false),
            ("strict_bad", Some(&inexpressible), true),
            ("ok", None, false),
        ]));
        assert!(!beam_supports_tool_call_structural_tag(&[
            ("strict_bad", Some(&inexpressible), true),
            ("bad\nname", None, false),
            ("ok", None, false),
        ]));
    }
}
