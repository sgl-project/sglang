//! Beam-1.0 XML and JSON call-array tool detectors
//! (`function_call/beam_detector.py`, `function_call/json_array_parser.py`,
//! `function_call/base_format_detector.py`,
//! `entrypoints/openai/serving_chat.py:_check_for_unstreamed_tool_args`).

use std::collections::{HashMap, HashSet};

use serde_json::Value;

use crate::beam_format::{
    BeamPrefixState, BeamThinkingClosers, CONTENT_OPEN, THINK_OPEN, TOOL_CLOSES,
    beam_json_param_keys, beam_prefix_region_state_with_keys_and_closers, closer_prefix_at_eof,
    coerce_xml_value, find_beam_tool_closer, find_earliest_literal, find_tool_opener,
    longest_literal_prefix_hold, parse_xml_parameters_with_json_keys, partial_tool_opener_len,
    property_schema_types,
};
use crate::py::python_dict;
use crate::tool_call::{Parsed, ToolCallItem, ToolDetector};

const MAX_TOOL_CLOSE_LEN: usize = {
    let mut max = 0;
    let mut i = 0;
    while i < TOOL_CLOSES.len() {
        if TOOL_CLOSES[i].len() > max {
            max = TOOL_CLOSES[i].len();
        }
        i += 1;
    }
    max
};

#[derive(Debug, Default)]
enum ToolState {
    #[default]
    Outside,
    InThinking,
    InCall {
        name: String,
        body: String,
        scan_from: usize,
        name_streamed: bool,
    },
}

#[derive(Debug, Default)]
struct BeamStreamState {
    state: ToolState,
    buf: String,
    ended_at_answer: bool,
    current_tool_id: i64,
    incomplete_tool_indices: HashSet<i64>,
}

type PropertyTypes = HashMap<String, Vec<&'static str>>;

#[derive(Debug)]
struct BeamToolConfig {
    thinking_closers: BeamThinkingClosers,
    has_tools: bool,
    constrained: bool,
    json_keys: HashMap<String, HashSet<String>>,
    known_tools: HashMap<String, PropertyTypes>,
    forward_unknown: bool,
}

#[derive(Debug)]
pub(crate) struct BeamToolDetector {
    config: BeamToolConfig,
    prefix_state: BeamPrefixState,
    stream: BeamStreamState,
}

impl BeamToolDetector {
    pub(crate) fn try_new_with_prefix(
        tools: &[Value],
        constrained: bool,
        prefix: &str,
        thinking_closers: BeamThinkingClosers,
    ) -> Result<Self, String> {
        let json_keys = if constrained {
            beam_json_param_keys(tools)
        } else {
            HashMap::new()
        };
        let prefix_state = if !prefix.is_empty() {
            beam_prefix_region_state_with_keys_and_closers(
                prefix,
                &json_keys,
                constrained,
                thinking_closers,
            )
        } else {
            BeamPrefixState::Outside
        };

        Ok(Self {
            config: BeamToolConfig {
                constrained,
                thinking_closers,
                json_keys,
                has_tools: !tools.is_empty(),
                known_tools: collect_known_tools(tools)?,
                forward_unknown: forward_unknown_tools(),
            },
            stream: BeamStreamState::new(&prefix_state, constrained),
            prefix_state,
        })
    }
}

impl BeamStreamState {
    fn new(prefix_state: &BeamPrefixState, constrained: bool) -> Self {
        let state = match prefix_state {
            BeamPrefixState::InThinking if constrained => ToolState::InThinking,
            BeamPrefixState::InToolCall { tool_name, body } => ToolState::InCall {
                name: tool_name.clone(),
                body: body.clone(),
                scan_from: 0,
                name_streamed: false,
            },
            _ => ToolState::Outside,
        };
        Self {
            state,
            ended_at_answer: constrained && matches!(prefix_state, BeamPrefixState::InContent),
            ..Self::default()
        }
    }
}

impl BeamToolConfig {
    fn accepts_tool(&self, name: &str) -> bool {
        self.known_tools.contains_key(name) || self.forward_unknown
    }

    fn parse_arguments(&self, name: &str, body: &str) -> String {
        let prop_types = self.known_tools.get(name);
        let pairs = parse_xml_parameters_with_json_keys(body, self.json_keys.get(name))
            .into_iter()
            .map(|(key, raw)| {
                let types = prop_types
                    .and_then(|props| props.get(key))
                    .map_or(&[][..], Vec::as_slice);
                (key.to_owned(), coerce_xml_value(raw, types))
            });
        python_dict(pairs)
    }

    fn stream_call_name(
        &self,
        stream: &mut BeamStreamState,
        name: &str,
        calls: &mut Vec<ToolCallItem>,
    ) -> bool {
        if !self.accepts_tool(name) {
            return false;
        }
        calls.push(ToolCallItem {
            tool_index: stream.current_tool_id,
            name: name.to_owned(),
            parameters: String::new(),
        });
        stream
            .incomplete_tool_indices
            .insert(stream.current_tool_id);
        true
    }

    fn feed(
        &self,
        stream: &mut BeamStreamState,
        chunk: &str,
        stream_names: bool,
        normal: &mut String,
        calls: &mut Vec<ToolCallItem>,
    ) {
        if chunk.is_empty() {
            return;
        }
        if stream.ended_at_answer {
            normal.push_str(chunk);
            return;
        }
        match &mut stream.state {
            ToolState::Outside | ToolState::InThinking => stream.buf.push_str(chunk),
            ToolState::InCall { body, .. } => body.push_str(chunk),
        }
        loop {
            let progressed = match &stream.state {
                ToolState::Outside => self.step_outside(stream, stream_names, normal, calls),
                ToolState::InThinking => self.step_thinking(stream, normal),
                ToolState::InCall { .. } => self.step_in_call(stream, calls),
            };
            if !progressed {
                break;
            }
        }
    }

    fn step_outside(
        &self,
        stream: &mut BeamStreamState,
        stream_names: bool,
        normal: &mut String,
        calls: &mut Vec<ToolCallItem>,
    ) -> bool {
        let think_pos = self
            .constrained
            .then(|| stream.buf.find(THINK_OPEN))
            .flatten();
        let answer_pos = self
            .constrained
            .then(|| stream.buf.find(CONTENT_OPEN))
            .flatten();
        let tool_match = find_tool_opener(&stream.buf);
        let earliest = [
            think_pos.map(|p| (p, 0u8)),
            answer_pos.map(|p| (p, 1u8)),
            tool_match.map(|(p, _, _)| (p, 2u8)),
        ]
        .into_iter()
        .flatten()
        .min_by_key(|&(p, k)| (p, k));
        match earliest {
            Some((pos, 0)) => {
                let end = pos + THINK_OPEN.len();
                normal.push_str(&stream.buf[..end]);
                stream.buf.drain(..end);
                stream.state = ToolState::InThinking;
                true
            }
            Some((_, 1)) => {
                stream.ended_at_answer = true;
                normal.push_str(&stream.buf);
                stream.buf.clear();
                false
            }
            Some((start, 2)) => {
                let (_, name, end) = tool_match.expect("matched tool opener");
                let name = name.to_owned();
                if stream_names && end == stream.buf.len() {
                    normal.push_str(&stream.buf[..start]);
                    stream.buf.drain(..start);
                    return false;
                }
                normal.push_str(&stream.buf[..start]);

                stream.buf.drain(..end);
                let body = std::mem::take(&mut stream.buf);
                let name_streamed = stream_names && self.stream_call_name(stream, &name, calls);
                stream.state = ToolState::InCall {
                    name,
                    body,
                    scan_from: 0,
                    name_streamed,
                };
                true
            }
            _ => {
                let mut keep = partial_tool_opener_len(&stream.buf);
                if self.constrained {
                    keep = keep.max(longest_literal_prefix_hold(
                        &stream.buf,
                        &[CONTENT_OPEN, THINK_OPEN],
                    ));
                }
                let emit_len = stream.buf.len() - keep;
                if emit_len > 0 {
                    normal.push_str(&stream.buf[..emit_len]);
                    stream.buf.drain(..emit_len);
                }

                false
            }
        }
    }

    fn step_thinking(&self, stream: &mut BeamStreamState, normal: &mut String) -> bool {
        if let Some((pos, len)) =
            find_earliest_literal(&stream.buf, self.thinking_closers.literals())
        {
            let end = pos + len;
            normal.push_str(&stream.buf[..end]);
            stream.buf.drain(..end);
            stream.state = ToolState::Outside;
            return true;
        }
        let keep = longest_literal_prefix_hold(&stream.buf, self.thinking_closers.literals());
        let emit_len = stream.buf.len() - keep;
        if emit_len > 0 {
            normal.push_str(&stream.buf[..emit_len]);
            stream.buf.drain(..emit_len);
        }
        false
    }

    fn step_in_call(&self, stream: &mut BeamStreamState, calls: &mut Vec<ToolCallItem>) -> bool {
        let close = {
            let ToolState::InCall {
                name,
                body,
                scan_from,
                ..
            } = &mut stream.state
            else {
                return false;
            };
            let closer = if self.constrained {
                find_beam_tool_closer(body, true, self.json_keys.get(name))
            } else {
                find_earliest_literal(&body[*scan_from..], TOOL_CLOSES)
            };
            match closer {
                Some((rel_pos, close_len)) => (*scan_from + rel_pos, close_len),
                None => {
                    if !self.constrained {
                        *scan_from = next_closer_scan_pos(body);
                    }
                    return false;
                }
            }
        };
        let (close_pos, close_len) = close;
        let ToolState::InCall {
            name,
            mut body,
            name_streamed,
            ..
        } = std::mem::replace(&mut stream.state, ToolState::Outside)
        else {
            unreachable!("checked InCall above");
        };
        self.emit_closed_call(stream, &name, &body[..close_pos], name_streamed, calls);
        body.drain(..close_pos + close_len);
        stream.buf = body;
        true
    }

    fn finalize(
        &self,
        stream: &mut BeamStreamState,
        normal: &mut String,
        calls: &mut Vec<ToolCallItem>,
    ) {
        match std::mem::replace(&mut stream.state, ToolState::Outside) {
            ToolState::InThinking => {
                normal.push_str(&stream.buf);
                stream.buf.clear();
            }
            ToolState::Outside => {
                let tail = std::mem::take(&mut stream.buf);
                if let Some((start, _, _)) = find_tool_opener(&tail) {
                    normal.push_str(&tail[..start]);
                } else {
                    normal.push_str(&tail);
                }
            }
            ToolState::InCall {
                name,
                body,
                name_streamed,
                ..
            } => {
                if let Some(cut) = closer_prefix_at_eof(&body, TOOL_CLOSES) {
                    let call_body = &body[..body.len() - cut];
                    self.emit_closed_call(stream, &name, call_body, name_streamed, calls);
                } else if name_streamed {
                    stream.current_tool_id += 1;
                }
            }
        }
    }

    fn emit_closed_call(
        &self,
        stream: &mut BeamStreamState,
        name: &str,
        body: &str,
        name_streamed: bool,
        calls: &mut Vec<ToolCallItem>,
    ) {
        if !self.accepts_tool(name) {
            return;
        }
        let parameters = self.parse_arguments(name, body);
        calls.push(ToolCallItem {
            tool_index: stream.current_tool_id,
            name: if name_streamed {
                String::new()
            } else {
                name.to_owned()
            },
            parameters,
        });
        if name_streamed {
            stream
                .incomplete_tool_indices
                .remove(&stream.current_tool_id);
        }
        stream.current_tool_id += 1;
    }
}

impl ToolDetector for BeamToolDetector {
    fn has_tool_call(&self, text: &str) -> bool {
        if self.config.constrained {
            return self.config.has_tools
                && has_tool_call_constrained(
                    &self.prefix_state,
                    text,
                    self.config.thinking_closers,
                );
        }
        self.config.has_tools
            && (matches!(self.prefix_state, BeamPrefixState::InToolCall { .. })
                || find_tool_opener(text).is_some())
    }

    fn parse_non_stream(&self, text: &str) -> Parsed {
        if !self.config.has_tools {
            return (text.to_owned(), Vec::new());
        }
        let mut state = BeamStreamState::new(&self.prefix_state, self.config.constrained);
        let mut normal = String::new();
        let mut calls = Vec::new();
        self.config
            .feed(&mut state, text, false, &mut normal, &mut calls);
        self.config.finalize(&mut state, &mut normal, &mut calls);
        (normal, calls)
    }

    fn parse_stream(&mut self, text: &str, flush: bool) -> Parsed {
        if !self.config.has_tools {
            return (text.to_owned(), Vec::new());
        }
        let mut normal = String::new();
        let mut calls = Vec::new();
        self.config
            .feed(&mut self.stream, text, true, &mut normal, &mut calls);
        if flush {
            self.config
                .finalize(&mut self.stream, &mut normal, &mut calls);
        }
        (normal, calls)
    }

    fn has_incomplete_calls(&self) -> bool {
        !self.stream.incomplete_tool_indices.is_empty()
    }
}

fn has_tool_call_constrained(
    prefix_state: &BeamPrefixState,
    text: &str,
    thinking_closers: BeamThinkingClosers,
) -> bool {
    let closers = thinking_closers.literals();
    let mut rest = match prefix_state {
        BeamPrefixState::InContent => return false,
        BeamPrefixState::InToolCall { .. } => return true,
        BeamPrefixState::InThinking => {
            let Some((close_pos, close_len)) = find_earliest_literal(text, closers) else {
                return false;
            };
            &text[close_pos + close_len..]
        }
        BeamPrefixState::Outside => text,
    };
    while !rest.is_empty() {
        let earliest = [
            rest.find(THINK_OPEN).map(|p| (p, 0u8)),
            rest.find(CONTENT_OPEN).map(|p| (p, 1u8)),
            find_tool_opener(rest).map(|(p, _, _)| (p, 2u8)),
        ]
        .into_iter()
        .flatten()
        .min_by_key(|&(p, k)| (p, k));
        match earliest {
            Some((pos, 0)) => {
                let after_open = &rest[pos + THINK_OPEN.len()..];
                let Some((close_pos, close_len)) = find_earliest_literal(after_open, closers)
                else {
                    return false;
                };
                rest = &after_open[close_pos + close_len..];
            }
            Some((_, 1)) => return false,
            Some((_, 2)) => return true,
            _ => return false,
        }
    }
    false
}

fn next_closer_scan_pos(body: &str) -> usize {
    let mut pos = body
        .len()
        .saturating_sub(MAX_TOOL_CLOSE_LEN.saturating_sub(1));
    while pos > 0 && !body.is_char_boundary(pos) {
        pos -= 1;
    }
    pos
}

fn collect_known_tools(tools: &[Value]) -> Result<HashMap<String, PropertyTypes>, String> {
    let mut known_tools = HashMap::with_capacity(tools.len());
    for tool in tools {
        let Some(name) = tool["function"]["name"].as_str() else {
            continue;
        };
        let mut prop_types = PropertyTypes::new();
        if let Some(root) = tool["function"].get("parameters")
            && let Some(props) = root.get("properties").and_then(Value::as_object)
        {
            for (prop_name, prop_schema) in props {
                let types = property_schema_types(prop_schema, root).ok_or_else(|| {
                    "tool-call parser `beam`: parameter schema exceeds maximum complexity"
                        .to_owned()
                })?;
                prop_types.insert(prop_name.clone(), types);
            }
        }
        known_tools.insert(name.to_owned(), prop_types);
    }
    Ok(known_tools)
}

fn forward_unknown_tools() -> bool {
    std::env::var("SGLANG_FORWARD_UNKNOWN_TOOLS")
        .ok()
        .is_some_and(|v| {
            matches!(
                v.to_ascii_lowercase().as_str(),
                "1" | "true" | "yes" | "y" | "on"
            )
        })
}

#[derive(Copy, Clone, Eq, PartialEq)]
enum ParamsFlush {
    Incremental,
    CallComplete,
    #[cfg(feature = "openai")]
    StreamReconcile,
}

#[derive(Debug, Default)]
pub(crate) struct JsonArrayToolDetector {
    buf: String,
    cursor: usize,
    consumed: usize,
    in_array: bool,
    tool_index: i64,
    depth: usize,
    arr_depth: usize,
    in_string: bool,
    escaped: bool,
    str_start: usize,
    expecting_key: bool,
    current_key: Option<String>,
    name_sent: bool,
    in_params: bool,
    params_start: Option<usize>,
    params_end: Option<usize>,
    prev_params_json: Option<String>,
    prev_params_truthy: bool,
    streamed_params: String,
    stalled: bool,
}

enum JsonFrame {
    Object { safe_len: usize, has_colon: bool },
    Array { safe_len: usize },
}

fn parse_hex_u16(hex: &[u8]) -> Option<u16> {
    if hex.len() != 4 || !hex.iter().all(u8::is_ascii_hexdigit) {
        return None;
    }
    let mut val = 0u16;
    for &b in hex {
        let digit = match b {
            b'0'..=b'9' => b - b'0',
            b'a'..=b'f' => b - b'a' + 10,
            b'A'..=b'F' => b - b'A' + 10,
            _ => return None,
        };
        val = (val << 4) | u16::from(digit);
    }
    Some(val)
}

fn safe_string_prefix_end(body: &str) -> usize {
    let bytes = body.as_bytes();
    let mut i = 0;
    let mut high_surrogate: Option<usize> = None;
    while i < bytes.len() {
        if bytes[i] != b'\\' {
            if let Some(hs) = high_surrogate {
                return hs;
            }
            i += 1;
            continue;
        }
        let Some(&esc) = bytes.get(i + 1) else {
            return high_surrogate.unwrap_or(i);
        };
        if !esc.is_ascii() {
            return high_surrogate.unwrap_or(i);
        }
        if esc != b'u' {
            if let Some(hs) = high_surrogate {
                return hs;
            }
            i += 2;
            continue;
        }
        let Some(code) = bytes.get(i + 2..i + 6).and_then(parse_hex_u16) else {
            return high_surrogate.unwrap_or(i);
        };
        if (0xD800..=0xDBFF).contains(&code) {
            if let Some(hs) = high_surrogate {
                return hs;
            }
            high_surrogate = Some(i);
        } else if (0xDC00..=0xDFFF).contains(&code) {
            if high_surrogate.is_none() {
                return i;
            }
            high_surrogate = None;
        } else if let Some(hs) = high_surrogate {
            return hs;
        }
        i += 6;
    }
    high_surrogate.unwrap_or(bytes.len())
}

struct PartialJsonScan {
    frames: Vec<JsonFrame>,
    in_string: bool,
    str_start: usize,
    primitive_start: Option<usize>,
}

fn scan_partial_json_frames(bytes: &[u8]) -> PartialJsonScan {
    let mut frames: Vec<JsonFrame> = Vec::new();
    let mut in_string = false;
    let mut escaped = false;
    let mut str_start = 0;
    let mut primitive_start: Option<usize> = None;
    for (i, &b) in bytes.iter().enumerate() {
        if in_string {
            if escaped {
                escaped = false;
            } else if b == b'\\' {
                escaped = true;
            } else if b == b'"' {
                in_string = false;
                if let Some(
                    JsonFrame::Object {
                        safe_len,
                        has_colon: true,
                    }
                    | JsonFrame::Array { safe_len },
                ) = frames.last_mut()
                {
                    *safe_len = i + 1;
                }
            }
            continue;
        }
        match b {
            b'"' => {
                in_string = true;
                str_start = i;
                primitive_start = None;
            }
            b'{' => {
                frames.push(JsonFrame::Object {
                    safe_len: i + 1,
                    has_colon: false,
                });
                primitive_start = None;
            }
            b'[' => {
                frames.push(JsonFrame::Array { safe_len: i + 1 });
                primitive_start = None;
            }
            b':' => {
                if let Some(JsonFrame::Object { has_colon, .. }) = frames.last_mut() {
                    *has_colon = true;
                }
                primitive_start = None;
            }
            b',' => {
                match frames.last_mut() {
                    Some(JsonFrame::Object {
                        safe_len,
                        has_colon,
                    }) => {
                        if primitive_start.is_some() {
                            *safe_len = i;
                        }
                        *has_colon = false;
                    }
                    Some(JsonFrame::Array { safe_len }) if primitive_start.is_some() => {
                        *safe_len = i;
                    }
                    _ => {}
                }
                primitive_start = None;
            }
            b'}' | b']' => {
                frames.pop();
                if let Some(JsonFrame::Object { safe_len, .. } | JsonFrame::Array { safe_len }) =
                    frames.last_mut()
                {
                    *safe_len = i + 1;
                }
                primitive_start = None;
            }
            b if b.is_ascii_whitespace() => {}
            _ => {
                primitive_start.get_or_insert(i);
            }
        }
    }
    PartialJsonScan {
        frames,
        in_string,
        str_start,
        primitive_start,
    }
}

fn complete_partial_primitive(token: &str) -> Option<String> {
    let tok = token.trim();
    if tok.is_empty() {
        return None;
    }
    for lit in ["true", "false", "null"] {
        if lit.starts_with(tok) {
            return Some(lit.to_owned());
        }
    }
    let mut num = tok;
    if let Some(idx) = num.rfind(['e', 'E']) {
        let exp = &num[idx + 1..];
        if exp.is_empty() || exp == "+" || exp == "-" {
            num = &num[..idx];
        }
    }
    num = num.strip_suffix('.').unwrap_or(num);
    if num.is_empty() || num == "-" {
        return None;
    }
    serde_json::from_str::<Value>(num)
        .ok()
        .filter(Value::is_number)
        .map(|_| num.to_owned())
}

fn complete_partial_json(raw: &str) -> Option<Value> {
    if let Ok(value) = serde_json::from_str::<Value>(raw) {
        return Some(value);
    }
    let scan = scan_partial_json_frames(raw.as_bytes());
    if scan.frames.is_empty() {
        if scan.in_string && raw.starts_with('"') {
            let cut = safe_string_prefix_end(&raw[1..]);
            let mut s = raw[..1 + cut].to_owned();
            s.push('"');
            return serde_json::from_str::<Value>(&s).ok();
        }
        let prim_start = scan.primitive_start?;
        let prim = complete_partial_primitive(&raw[prim_start..])?;
        return serde_json::from_str::<Value>(&prim).ok();
    }
    let last = scan.frames.last()?;
    let mut completed = if scan.in_string {
        if let JsonFrame::Object {
            safe_len,
            has_colon: false,
        } = *last
        {
            raw[..safe_len].to_owned()
        } else {
            let cut = safe_string_prefix_end(&raw[scan.str_start + 1..]);
            let mut s = raw[..scan.str_start + 1 + cut].to_owned();
            s.push('"');
            s
        }
    } else {
        let safe_len = match *last {
            JsonFrame::Object { safe_len, .. } | JsonFrame::Array { safe_len } => safe_len,
        };
        if let Some(start) = scan.primitive_start.filter(|_| {
            matches!(
                *last,
                JsonFrame::Object {
                    has_colon: true,
                    ..
                } | JsonFrame::Array { .. }
            )
        }) && let Some(prim) = complete_partial_primitive(&raw[start..])
        {
            let mut s = raw[..start].to_owned();
            s.push_str(&prim);
            s
        } else {
            raw[..safe_len].to_owned()
        }
    };
    for frame in scan.frames.iter().rev() {
        completed.push(match frame {
            JsonFrame::Object { .. } => '}',
            JsonFrame::Array { .. } => ']',
        });
    }
    serde_json::from_str::<Value>(&completed).ok()
}

fn common_prefix_str<'a>(a: &'a str, b: &str) -> &'a str {
    let mut end = 0;
    for (ca, cb) in a.chars().zip(b.chars()) {
        if ca != cb {
            break;
        }
        end += ca.len_utf8();
    }
    &a[..end]
}

fn json_call_item(index: i64, value: &Value) -> Option<ToolCallItem> {
    let obj = value.as_object()?;
    let name = obj.get("name")?.as_str()?.to_owned();
    let empty = Value::Object(serde_json::Map::new());
    let params = obj.get("parameters").unwrap_or(&empty);
    Some(ToolCallItem {
        tool_index: index,
        name,
        parameters: crate::py::python_json(params, false),
    })
}

impl JsonArrayToolDetector {
    fn reset_obj(&mut self) {
        self.depth = 0;
        self.arr_depth = 0;
        self.in_string = false;
        self.escaped = false;
        self.str_start = 0;
        self.expecting_key = false;
        self.current_key = None;
        self.name_sent = false;
        self.in_params = false;
        self.params_start = None;
        self.params_end = None;
        self.prev_params_json = None;
        self.prev_params_truthy = false;
        self.streamed_params.clear();
    }

    fn compact(&mut self) {
        let n = self.consumed;
        if n == 0 {
            return;
        }
        self.buf.drain(..n);
        self.cursor -= n;
        if self.str_start >= n {
            self.str_start -= n;
        }
        if let Some(v) = &mut self.params_start {
            *v -= n;
        }
        if let Some(v) = &mut self.params_end {
            *v -= n;
        }
        self.consumed = 0;
    }

    fn emit_params_delta(&mut self, calls: &mut Vec<ToolCallItem>, target: &str) {
        if target.len() > self.streamed_params.len() && target.starts_with(&self.streamed_params) {
            let delta = &target[self.streamed_params.len()..];
            calls.push(ToolCallItem {
                tool_index: self.tool_index,
                name: String::new(),
                parameters: delta.to_owned(),
            });
            self.streamed_params.push_str(delta);
        }
    }

    fn flush_params(&mut self, calls: &mut Vec<ToolCallItem>, mode: ParamsFlush) -> bool {
        if !self.name_sent {
            return false;
        }
        let Some(start) = self.params_start else {
            return false;
        };
        let val = if let Some(end) = self.params_end {
            serde_json::from_str::<Value>(&self.buf[start..end]).ok()
        } else if self.in_params {
            complete_partial_json(&self.buf[start..])
        } else {
            None
        };
        let Some(val) = val.filter(|v| !v.is_null()) else {
            return false;
        };
        let cur_json = crate::py::python_json(&val, false);
        match mode {
            ParamsFlush::CallComplete => self.emit_params_delta(calls, &cur_json),
            #[cfg(feature = "openai")]
            ParamsFlush::StreamReconcile => {
                let expected = match &val {
                    Value::String(s) => s.as_str(),
                    _ => cur_json.as_str(),
                };
                self.emit_params_delta(calls, expected);
            }
            ParamsFlush::Incremental => {
                if self.prev_params_truthy
                    && let Some(prefix) = self
                        .prev_params_json
                        .as_deref()
                        .filter(|prev| *prev != cur_json)
                        .map(|prev| common_prefix_str(&cur_json, prev))
                {
                    self.emit_params_delta(calls, prefix);
                }
            }
        }
        self.prev_params_truthy = crate::py::py_truthy(&val);
        self.prev_params_json = Some(cur_json);
        true
    }

    fn finish_string_token(&mut self, calls: &mut Vec<ToolCallItem>) {
        if self.depth != 1 || self.arr_depth != 0 {
            return;
        }
        let slice = &self.buf[self.str_start..=self.cursor];
        if self.expecting_key {
            self.current_key = serde_json::from_str::<String>(slice).ok();
            self.expecting_key = false;
        } else if self.current_key.as_deref() == Some("name") {
            if !self.name_sent
                && let Ok(name) = serde_json::from_str::<String>(slice)
            {
                calls.push(ToolCallItem {
                    tool_index: self.tool_index,
                    name,
                    parameters: String::new(),
                });
                self.name_sent = true;
            }
        } else if self.in_params && self.params_start == Some(self.str_start) {
            self.params_end = Some(self.cursor + 1);
            self.in_params = false;
        }
    }

    fn scan_string_byte(&mut self, b: u8, calls: &mut Vec<ToolCallItem>) {
        if self.escaped {
            self.escaped = false;
        } else if b == b'\\' {
            self.escaped = true;
        } else if b == b'"' {
            self.in_string = false;
            self.finish_string_token(calls);
        }
        self.cursor += 1;
    }

    fn handle_close_brace(&mut self, calls: &mut Vec<ToolCallItem>) -> bool {
        if self.in_params && self.depth == 1 && self.arr_depth == 0 {
            self.params_end = Some(self.buf[..self.cursor].trim_end().len());
            self.in_params = false;
        }
        self.depth -= 1;
        if self.in_params && self.depth == 1 && self.arr_depth == 0 {
            self.params_end = Some(self.cursor + 1);
            self.in_params = false;
            return false;
        }
        if self.depth == 0 {
            let had_params = self.flush_params(calls, ParamsFlush::CallComplete);
            if self.name_sent && !had_params {
                self.stalled = true;
                return true;
            }
            if self.name_sent {
                self.tool_index += 1;
            }
            self.reset_obj();
            self.cursor += 1;
            self.consumed = self.cursor;
            return true;
        }
        false
    }

    fn scan_structural_byte(&mut self, b: u8, calls: &mut Vec<ToolCallItem>) {
        if self.in_params && self.params_start.is_none() && !b.is_ascii_whitespace() {
            self.params_start = Some(self.cursor);
        }
        match b {
            b'"' => {
                self.in_string = true;
                self.str_start = self.cursor;
            }
            b'{' => self.depth += 1,
            b'}' => {
                if self.handle_close_brace(calls) {
                    return;
                }
            }
            b'[' => self.arr_depth += 1,
            b']' => {
                self.arr_depth = self.arr_depth.saturating_sub(1);
                if self.in_params && self.depth == 1 && self.arr_depth == 0 {
                    self.params_end = Some(self.cursor + 1);
                    self.in_params = false;
                }
            }
            b':' if self.depth == 1 && self.arr_depth == 0 => {
                if self.current_key.as_deref() == Some("parameters") {
                    self.in_params = true;
                }
            }
            b',' if self.depth == 1 && self.arr_depth == 0 => {
                if self.in_params {
                    self.params_end = Some(self.buf[..self.cursor].trim_end().len());
                    self.in_params = false;
                }
                self.expecting_key = true;
                self.current_key = None;
            }
            _ => {}
        }
        self.cursor += 1;
    }

    fn scan(&mut self, calls: &mut Vec<ToolCallItem>) {
        while !self.stalled && self.cursor < self.buf.len() {
            let b = self.buf.as_bytes()[self.cursor];
            if !self.in_array {
                if b == b'[' {
                    self.in_array = true;
                    self.cursor += 1;
                } else if b.is_ascii_whitespace() {
                    self.cursor += 1;
                } else {
                    break;
                }
            } else if self.depth == 0 {
                if b == b'{' {
                    self.reset_obj();
                    self.depth = 1;
                    self.expecting_key = true;
                }
                self.cursor += 1;
            } else if self.in_string {
                self.scan_string_byte(b, calls);
            } else {
                self.scan_structural_byte(b, calls);
            }
        }
        self.compact();
    }
}

impl ToolDetector for JsonArrayToolDetector {
    fn has_tool_call(&self, text: &str) -> bool {
        !text.trim().is_empty()
    }

    fn parse_non_stream(&self, text: &str) -> Parsed {
        let Ok(value) = serde_json::from_str::<Value>(text.trim()) else {
            return (text.to_owned(), Vec::new());
        };
        let items: Vec<ToolCallItem> = match &value {
            Value::Array(arr) => arr
                .iter()
                .enumerate()
                .filter_map(|(i, v)| json_call_item(i as i64, v))
                .collect(),
            Value::Object(_) => json_call_item(0, &value).into_iter().collect(),
            _ => Vec::new(),
        };
        if items.is_empty() {
            (text.to_owned(), Vec::new())
        } else {
            (String::new(), items)
        }
    }

    fn parse_stream(&mut self, text: &str, flush: bool) -> Parsed {
        if self.stalled {
            return (String::new(), Vec::new());
        }
        self.buf.push_str(text);
        let mut calls = Vec::new();
        self.scan(&mut calls);
        if !self.stalled {
            self.flush_params(&mut calls, ParamsFlush::Incremental);
        }
        if flush
            && !self.stalled
            && !self.in_array
            && self.tool_index == 0
            && !self.name_sent
            && !self.buf.trim().is_empty()
        {
            let (normal, parsed) = self.parse_non_stream(&self.buf);
            if !parsed.is_empty() {
                self.tool_index += parsed.len() as i64;
                calls.extend(parsed);
            }
            return (normal, calls);
        }
        (String::new(), calls)
    }

    #[cfg(feature = "openai")]
    fn reconcile_unstreamed(&mut self) -> Vec<ToolCallItem> {
        if self.stalled {
            return Vec::new();
        }
        let mut calls = Vec::new();
        self.flush_params(&mut calls, ParamsFlush::StreamReconcile);
        calls
    }
}
