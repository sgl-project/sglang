use std::collections::{HashMap, HashSet};

use serde_json::Value;

use crate::beam_format::{
    BeamPrefixState, CONTENT_OPEN, THINK_CLOSES, THINK_OPEN, TOOL_CLOSES, beam_json_param_keys,
    beam_prefix_region_state_with_keys, closer_prefix_at_eof, coerce_xml_value,
    find_beam_tool_closer, find_earliest_literal, find_tool_opener, longest_literal_prefix_hold,
    parse_xml_parameters_with_json_keys, partial_tool_opener_len, resolve_property_schema,
    schema_types,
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
    forward_unknown: bool,
    prefix_state: BeamPrefixState,
    state: ToolState,
    buf: String,
    ended_at_answer: bool,
    current_tool_id: i64,
    incomplete_calls: HashSet<i64>,
}

impl BeamToolDetector {
    pub(crate) fn new_with_prefix(tools: &[Value], constrained: bool, prefix: &str) -> Self {
        let json_keys = if constrained {
            beam_json_param_keys(tools)
        } else {
            HashMap::new()
        };
        let prefix_state = if !prefix.is_empty() {
            beam_prefix_region_state_with_keys(prefix, &json_keys, constrained)
        } else {
            BeamPrefixState::Outside
        };
        let (state, ended_at_answer) = initial_tool_state(&prefix_state, constrained);
        Self {
            known_tools: collect_known_tools(tools),
            constrained,
            json_keys,
            forward_unknown: forward_unknown_tools(),
            prefix_state,
            state,
            buf: String::new(),
            ended_at_answer,
            current_tool_id: 0,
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
        if let Some((pos, len)) = find_earliest_literal(&self.buf, THINK_CLOSES) {
            let end = pos + len;
            normal.push_str(&self.buf[..end]);
            self.buf.drain(..end);
            self.state = ToolState::Outside;
            return true;
        }
        let keep = longest_literal_prefix_hold(&self.buf, THINK_CLOSES);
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
        if name_streamed {
            self.incomplete_calls.remove(&idx);
        }
        self.current_tool_id += 1;
    }
}

impl ToolDetector for BeamToolDetector {
    fn has_tool_call(&self, text: &str) -> bool {
        if self.constrained {
            return has_tool_call_constrained(&self.prefix_state, text);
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
            forward_unknown: self.forward_unknown,
            prefix_state: self.prefix_state.clone(),
            state,
            buf: String::new(),
            ended_at_answer,
            current_tool_id: 0,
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

fn has_tool_call_constrained(prefix_state: &BeamPrefixState, text: &str) -> bool {
    let mut rest = match prefix_state {
        BeamPrefixState::InContent => return false,
        BeamPrefixState::InToolCall { .. } => return true,
        BeamPrefixState::InThinking => {
            let Some((close_pos, close_len)) = find_earliest_literal(text, THINK_CLOSES) else {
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
                let Some((close_pos, close_len)) = find_earliest_literal(after_open, THINK_CLOSES)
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

/// Incremental O(n) parser for JSON call-array fallback output
/// (`[{"name": ..., "parameters": ...}]`) used when a forced strict Beam tool
/// cannot compile into XML structural tags.
#[derive(Debug, Default)]
pub(crate) struct JsonArrayToolDetector {
    buf: String,
    cursor: usize,
    consumed: usize,
    in_array: bool,
    tool_index: i64,
    obj_start: Option<usize>,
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
    params_sent: usize,
}

fn json_call_item(index: i64, value: &Value) -> Option<ToolCallItem> {
    let obj = value.as_object()?;
    let name = obj.get("name")?.as_str()?.to_owned();
    let params = obj.get("parameters")?;
    Some(ToolCallItem {
        tool_index: index,
        name,
        parameters: crate::py::python_json(params, true),
    })
}

impl JsonArrayToolDetector {
    fn reset_obj(&mut self) {
        self.obj_start = None;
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
        self.params_sent = 0;
    }

    fn compact(&mut self) {
        let n = self.consumed;
        if n == 0 {
            return;
        }
        self.buf.drain(..n);
        self.cursor -= n;
        if let Some(v) = &mut self.obj_start {
            *v -= n;
        }
        if self.str_start >= n {
            self.str_start -= n;
        }
        if let Some(v) = &mut self.params_start {
            *v -= n;
        }
        if let Some(v) = &mut self.params_end {
            *v -= n;
        }
        if self.params_sent >= n {
            self.params_sent -= n;
        }
        self.consumed = 0;
    }

    fn flush_params(&mut self, calls: &mut Vec<ToolCallItem>, force: bool) {
        if !self.name_sent || self.params_start.is_none() {
            return;
        }
        let avail_end = if let Some(end) = self.params_end {
            end
        } else if self.in_params && (force || self.depth >= 2 || self.arr_depth >= 1) {
            self.buf.len()
        } else {
            return;
        };
        if avail_end > self.params_sent {
            calls.push(ToolCallItem {
                tool_index: self.tool_index,
                name: String::new(),
                parameters: self.buf[self.params_sent..avail_end].to_owned(),
            });
            self.params_sent = avail_end;
        }
    }

    fn scan(&mut self, calls: &mut Vec<ToolCallItem>) {
        while self.cursor < self.buf.len() {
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
                continue;
            }
            if self.depth == 0 {
                if b == b'{' {
                    self.reset_obj();
                    self.obj_start = Some(self.cursor);
                    self.depth = 1;
                    self.expecting_key = true;
                }
                self.cursor += 1;
                continue;
            }
            if self.in_string {
                if self.escaped {
                    self.escaped = false;
                } else if b == b'\\' {
                    self.escaped = true;
                } else if b == b'"' {
                    self.in_string = false;
                    if self.depth == 1 && self.arr_depth == 0 {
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
                                self.flush_params(calls, false);
                            }
                        } else if self.in_params && self.params_start == Some(self.str_start) {
                            self.params_end = Some(self.cursor + 1);
                            self.in_params = false;
                            self.flush_params(calls, false);
                        }
                    }
                }
                self.cursor += 1;
                continue;
            }
            if self.in_params && self.params_start.is_none() && !b.is_ascii_whitespace() {
                self.params_start = Some(self.cursor);
                self.params_sent = self.cursor;
            }
            match b {
                b'"' => {
                    self.in_string = true;
                    self.str_start = self.cursor;
                }
                b'{' => self.depth += 1,
                b'}' => {
                    if self.in_params && self.depth == 1 && self.arr_depth == 0 {
                        self.params_end = Some(self.buf[..self.cursor].trim_end().len());
                        self.in_params = false;
                        self.flush_params(calls, false);
                    }
                    self.depth -= 1;
                    if self.in_params && self.depth == 1 && self.arr_depth == 0 {
                        self.params_end = Some(self.cursor + 1);
                        self.in_params = false;
                        self.flush_params(calls, false);
                    } else if self.depth == 0 {
                        if !self.name_sent
                            && let Some(start) = self.obj_start
                            && let Ok(val) =
                                serde_json::from_str::<Value>(&self.buf[start..=self.cursor])
                            && let Some(item) = json_call_item(self.tool_index, &val)
                        {
                            calls.push(item);
                        } else {
                            self.flush_params(calls, false);
                        }
                        self.tool_index += 1;
                        self.reset_obj();
                        self.cursor += 1;
                        self.consumed = self.cursor;
                        continue;
                    }
                }
                b'[' => self.arr_depth += 1,
                b']' => {
                    self.arr_depth = self.arr_depth.saturating_sub(1);
                    if self.in_params && self.depth == 1 && self.arr_depth == 0 {
                        self.params_end = Some(self.cursor + 1);
                        self.in_params = false;
                        self.flush_params(calls, false);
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
                        self.flush_params(calls, false);
                    }
                    self.expecting_key = true;
                    self.current_key = None;
                }
                _ => {}
            }
            self.cursor += 1;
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
        self.buf.push_str(text);
        let mut calls = Vec::new();
        self.scan(&mut calls);
        self.flush_params(&mut calls, flush);
        if flush && self.tool_index == 0 && !self.name_sent && !self.buf.trim().is_empty() {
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
    fn has_incomplete_calls(&self) -> bool {
        self.name_sent && self.depth >= 1
    }
}
