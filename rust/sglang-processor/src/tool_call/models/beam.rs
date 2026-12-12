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
    resolve_property_schema, schema_types,
};
use crate::py::python_dict;
use crate::tool_call::{Parsed, ToolCallItem, ToolDetector};

#[derive(Debug, Clone)]
enum ToolState {
    Outside,
    InThinking,
    InCall {
        name: String,
        body: String,
        name_streamed: bool,
    },
}

#[derive(Debug, Clone)]
pub(crate) struct BeamToolDetector {
    known_tools: HashMap<String, Option<Value>>,
    constrained: bool,
    json_keys: HashMap<String, HashSet<String>>,
    thinking_closers: BeamThinkingClosers,
    forward_unknown: bool,
    prefix_state: BeamPrefixState,
    state: ToolState,
    buf: String,
    ended_at_answer: bool,
    current_tool_id: i64,
    #[cfg(feature = "openai")]
    incomplete_calls: HashSet<i64>,
}

impl BeamToolDetector {
    pub(crate) fn new_with_prefix(
        tools: &[Value],
        constrained: bool,
        prefix: &str,
        thinking_closers: BeamThinkingClosers,
    ) -> Self {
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
        let (state, ended_at_answer) = initial_tool_state(&prefix_state, constrained);
        Self {
            known_tools: collect_known_tools(tools),
            constrained,
            json_keys,
            thinking_closers,
            forward_unknown: forward_unknown_tools(),
            prefix_state,
            state,
            buf: String::new(),
            ended_at_answer,
            current_tool_id: 0,
            #[cfg(feature = "openai")]
            incomplete_calls: HashSet::new(),
        }
    }

    fn accepts_tool(&self, name: &str) -> bool {
        self.known_tools.contains_key(name) || self.forward_unknown
    }

    fn parse_arguments(&self, name: &str, body: &str) -> String {
        let json_keys = self.constrained.then(|| self.json_keys.get(name)).flatten();
        let raw_pairs = parse_xml_parameters_with_json_keys(body, json_keys);
        let root_schema = self.known_tools.get(name).and_then(Option::as_ref);
        let props = root_schema
            .and_then(|s| s.get("properties"))
            .and_then(Value::as_object);
        let pairs = raw_pairs.into_iter().map(|(key, raw)| {
            let dumped = match (props.and_then(|p| p.get(&key)), root_schema) {
                (Some(prop_schema), Some(root)) => {
                    let resolved = resolve_property_schema(prop_schema, root);
                    let types = schema_types(&resolved);
                    coerce_xml_value(&raw, &types)
                }
                _ => coerce_xml_value(&raw, &[]),
            };
            (key, dumped)
        });
        python_dict(pairs)
    }

    fn stream_call_name(&mut self, name: &str, calls: &mut Vec<ToolCallItem>) -> bool {
        if !self.accepts_tool(name) {
            return false;
        }
        let idx = self.current_tool_id;
        calls.push(ToolCallItem {
            tool_index: idx,
            name: name.to_owned(),
            parameters: String::new(),
        });
        #[cfg(feature = "openai")]
        self.incomplete_calls.insert(idx);
        true
    }

    fn feed(
        &mut self,
        chunk: &str,
        stream_names: bool,
        normal: &mut String,
        calls: &mut Vec<ToolCallItem>,
    ) {
        if chunk.is_empty() {
            return;
        }
        if self.ended_at_answer {
            normal.push_str(chunk);
            return;
        }
        match &mut self.state {
            ToolState::Outside | ToolState::InThinking => self.buf.push_str(chunk),
            ToolState::InCall { body, .. } => body.push_str(chunk),
        }
        loop {
            let progressed = match &self.state {
                ToolState::Outside => self.step_outside(stream_names, normal, calls),
                ToolState::InThinking => self.step_thinking(normal),
                ToolState::InCall { .. } => self.step_in_call(stream_names, calls),
            };
            if !progressed {
                break;
            }
        }
    }

    fn emit_outside_tail(&mut self, normal: &mut String) {
        let mut keep = partial_tool_opener_len(&self.buf);
        if self.constrained {
            keep = keep.max(longest_literal_prefix_hold(
                &self.buf,
                &[CONTENT_OPEN, THINK_OPEN],
            ));
        }
        let emit_len = self.buf.len() - keep;
        if emit_len > 0 {
            normal.push_str(&self.buf[..emit_len]);
            self.buf.drain(..emit_len);
        }
    }

    fn enter_tool_call(
        &mut self,
        start: usize,
        name: String,
        end: usize,
        stream_names: bool,
        normal: &mut String,
        calls: &mut Vec<ToolCallItem>,
    ) -> bool {
        if stream_names && end == self.buf.len() {
            normal.push_str(&self.buf[..start]);
            self.buf.drain(..start);
            return false;
        }
        normal.push_str(&self.buf[..start]);
        let rest = self.buf.split_off(end);
        self.buf.clear();
        let name_streamed = stream_names && self.stream_call_name(&name, calls);
        self.state = ToolState::InCall {
            name,
            body: rest,
            name_streamed,
        };
        true
    }

    fn step_outside(
        &mut self,
        stream_names: bool,
        normal: &mut String,
        calls: &mut Vec<ToolCallItem>,
    ) -> bool {
        let think_pos = self
            .constrained
            .then(|| self.buf.find(THINK_OPEN))
            .flatten();
        let answer_pos = self
            .constrained
            .then(|| self.buf.find(CONTENT_OPEN))
            .flatten();
        let tool_match = find_tool_opener(&self.buf);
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
                normal.push_str(&self.buf[..end]);
                self.buf.drain(..end);
                self.state = ToolState::InThinking;
                true
            }
            Some((_, 1)) => {
                self.ended_at_answer = true;
                normal.push_str(&self.buf);
                self.buf.clear();
                false
            }
            Some((start, 2)) => {
                let (_, name, end) = tool_match.expect("matched tool opener");
                let name = name.to_owned();
                self.enter_tool_call(start, name, end, stream_names, normal, calls)
            }
            _ => {
                self.emit_outside_tail(normal);
                false
            }
        }
    }

    fn step_thinking(&mut self, normal: &mut String) -> bool {
        let closers = self.thinking_closers.literals();
        if let Some((pos, len)) = find_earliest_literal(&self.buf, closers) {
            let end = pos + len;
            normal.push_str(&self.buf[..end]);
            self.buf.drain(..end);
            self.state = ToolState::Outside;
            return true;
        }
        let keep = longest_literal_prefix_hold(&self.buf, closers);
        let emit_len = self.buf.len() - keep;
        if emit_len > 0 {
            normal.push_str(&self.buf[..emit_len]);
            self.buf.drain(..emit_len);
        }
        false
    }

    fn step_in_call(&mut self, stream_names: bool, calls: &mut Vec<ToolCallItem>) -> bool {
        let pending_name = match &self.state {
            ToolState::InCall {
                name,
                name_streamed: false,
                ..
            } if stream_names => Some(name.clone()),
            _ => None,
        };
        if let Some(call_name) = pending_name
            && self.stream_call_name(&call_name, calls)
            && let ToolState::InCall { name_streamed, .. } = &mut self.state
        {
            *name_streamed = true;
        }
        let ToolState::InCall {
            name,
            body,
            name_streamed,
        } = &mut self.state
        else {
            return false;
        };
        let json_keys = self
            .constrained
            .then(|| self.json_keys.get(name.as_str()))
            .flatten();
        let Some((close_pos, close_len)) = find_beam_tool_closer(body, self.constrained, json_keys)
        else {
            return false;
        };
        let call_name = std::mem::take(name);
        let streamed = *name_streamed;
        let call_body = body[..close_pos].to_owned();
        let rest = body[close_pos + close_len..].to_owned();
        self.state = ToolState::Outside;
        self.buf = rest;
        self.emit_closed_call(&call_name, &call_body, streamed, calls);
        true
    }

    fn finalize(&mut self, normal: &mut String, calls: &mut Vec<ToolCallItem>) {
        match std::mem::replace(&mut self.state, ToolState::Outside) {
            ToolState::Outside => {
                let tail = std::mem::take(&mut self.buf);
                if let Some((start, _, _)) = find_tool_opener(&tail) {
                    normal.push_str(&tail[..start]);
                } else {
                    normal.push_str(&tail);
                }
            }
            ToolState::InThinking => {
                normal.push_str(&std::mem::take(&mut self.buf));
            }
            ToolState::InCall {
                name,
                body,
                name_streamed,
            } => {
                if let Some(cut) = closer_prefix_at_eof(&body, TOOL_CLOSES) {
                    let call_body = &body[..body.len() - cut];
                    self.emit_closed_call(&name, call_body, name_streamed, calls);
                } else if name_streamed {
                    self.current_tool_id += 1;
                }
            }
        }
    }

    fn emit_closed_call(
        &mut self,
        name: &str,
        body: &str,
        name_streamed: bool,
        calls: &mut Vec<ToolCallItem>,
    ) {
        if !self.accepts_tool(name) {
            return;
        }
        let parameters = self.parse_arguments(name, body);
        let idx = self.current_tool_id;
        calls.push(ToolCallItem {
            tool_index: idx,
            name: if name_streamed {
                String::new()
            } else {
                name.to_owned()
            },
            parameters,
        });
        #[cfg(feature = "openai")]
        if name_streamed {
            self.incomplete_calls.remove(&idx);
        }
        self.current_tool_id += 1;
    }
}

impl ToolDetector for BeamToolDetector {
    fn has_tool_call(&self, text: &str) -> bool {
        if self.constrained {
            return has_tool_call_constrained(&self.prefix_state, text, self.thinking_closers);
        }
        matches!(self.prefix_state, BeamPrefixState::InToolCall { .. })
            || find_tool_opener(text).is_some()
    }

    fn parse_non_stream(&self, text: &str) -> Parsed {
        let (state, ended_at_answer) = initial_tool_state(&self.prefix_state, self.constrained);
        let mut detector = Self {
            known_tools: self.known_tools.clone(),
            constrained: self.constrained,
            json_keys: self.json_keys.clone(),
            thinking_closers: self.thinking_closers,
            forward_unknown: self.forward_unknown,
            prefix_state: self.prefix_state.clone(),
            state,
            buf: String::new(),
            ended_at_answer,
            current_tool_id: 0,
            #[cfg(feature = "openai")]
            incomplete_calls: HashSet::new(),
        };
        let mut normal = String::new();
        let mut calls = Vec::new();
        detector.feed(text, false, &mut normal, &mut calls);
        detector.finalize(&mut normal, &mut calls);
        (normal, calls)
    }

    fn parse_stream(&mut self, text: &str, flush: bool) -> Parsed {
        let mut normal = String::new();
        let mut calls = Vec::new();
        self.feed(text, true, &mut normal, &mut calls);
        if flush {
            let pending_name = match &self.state {
                ToolState::InCall {
                    name,
                    body,
                    name_streamed,
                } if !body.is_empty() && !*name_streamed => Some(name.clone()),
                _ => None,
            };
            if let Some(name) = pending_name
                && self.stream_call_name(&name, &mut calls)
                && let ToolState::InCall { name_streamed, .. } = &mut self.state
            {
                *name_streamed = true;
            }
            self.finalize(&mut normal, &mut calls);
        }
        (normal, calls)
    }

    #[cfg(feature = "openai")]
    fn has_incomplete_calls(&self) -> bool {
        !self.incomplete_calls.is_empty()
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

fn initial_tool_state(prefix_state: &BeamPrefixState, constrained: bool) -> (ToolState, bool) {
    match prefix_state {
        BeamPrefixState::InContent if constrained => (ToolState::Outside, true),
        BeamPrefixState::InThinking if constrained => (ToolState::InThinking, false),
        BeamPrefixState::InToolCall { tool_name, body } => (
            ToolState::InCall {
                name: tool_name.clone(),
                body: body.clone(),
                name_streamed: false,
            },
            false,
        ),
        _ => (ToolState::Outside, false),
    }
}

fn collect_known_tools(tools: &[Value]) -> HashMap<String, Option<Value>> {
    let mut known_tools = HashMap::with_capacity(tools.len());
    for tool in tools {
        if let Some(name) = tool["function"]["name"].as_str() {
            let params = tool["function"]
                .get("parameters")
                .filter(|v| !v.is_null())
                .cloned();
            known_tools.insert(name.to_owned(), params);
        }
    }
    known_tools
}

fn forward_unknown_tools() -> bool {
    std::env::var("SGLANG_FORWARD_UNKNOWN_TOOLS")
        .ok()
        .is_some_and(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes"))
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
