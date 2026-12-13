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
