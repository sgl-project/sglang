use std::collections::HashMap;
#[cfg(feature = "openai")]
use std::collections::HashSet;

use serde_json::Value;

use crate::beam_format::{
    BeamPrefixState, TOOL_CLOSES, beam_prefix_region_state, closer_prefix_at_eof, coerce_xml_value,
    find_earliest_literal, find_tool_opener, parse_xml_parameters, partial_tool_opener_len,
    resolve_property_schema, schema_types,
};
use crate::py::python_dict;
use crate::tool_call::{Parsed, ToolCallItem, ToolDetector};

#[derive(Debug, Clone)]
enum ToolState {
    Outside,
    InCall {
        name: String,
        body: String,
        name_streamed: bool,
    },
}

#[derive(Debug, Clone)]
pub(crate) struct BeamToolDetector {
    known_tools: HashMap<String, Option<Value>>,
    forward_unknown: bool,
    prefix_state: BeamPrefixState,
    state: ToolState,
    buf: String,
    current_tool_id: i64,
    #[cfg(feature = "openai")]
    incomplete_calls: HashSet<i64>,
}

impl BeamToolDetector {
    pub(crate) fn new_with_prefix(tools: &[Value], prefix: &str) -> Self {
        let prefix_state = if !prefix.is_empty() {
            beam_prefix_region_state(prefix)
        } else {
            BeamPrefixState::Outside
        };
        let state = initial_tool_state(&prefix_state);
        Self {
            known_tools: collect_known_tools(tools),
            forward_unknown: forward_unknown_tools(),
            prefix_state,
            state,
            buf: String::new(),
            current_tool_id: 0,
            #[cfg(feature = "openai")]
            incomplete_calls: HashSet::new(),
        }
    }

    fn accepts_tool(&self, name: &str) -> bool {
        self.known_tools.contains_key(name) || self.forward_unknown
    }

    fn parse_arguments(&self, name: &str, body: &str) -> String {
        let raw_pairs = parse_xml_parameters(body);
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
        match &mut self.state {
            ToolState::Outside => self.buf.push_str(chunk),
            ToolState::InCall { body, .. } => body.push_str(chunk),
        }
        loop {
            let progressed = match &self.state {
                ToolState::Outside => self.step_outside(stream_names, normal, calls),
                ToolState::InCall { .. } => self.step_in_call(stream_names, calls),
            };
            if !progressed {
                break;
            }
        }
    }

    fn step_outside(
        &mut self,
        stream_names: bool,
        normal: &mut String,
        calls: &mut Vec<ToolCallItem>,
    ) -> bool {
        let Some((start, name, end)) = find_tool_opener(&self.buf) else {
            let keep = partial_tool_opener_len(&self.buf);
            let emit_len = self.buf.len() - keep;
            if emit_len > 0 {
                normal.push_str(&self.buf[..emit_len]);
                self.buf.drain(..emit_len);
            }
            return false;
        };
        if stream_names && end == self.buf.len() {
            normal.push_str(&self.buf[..start]);
            self.buf.drain(..start);
            return false;
        }
        normal.push_str(&self.buf[..start]);
        let name = name.to_owned();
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
        let Some((close_pos, close_len)) = find_earliest_literal(body, TOOL_CLOSES) else {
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
        matches!(self.prefix_state, BeamPrefixState::InToolCall { .. })
            || find_tool_opener(text).is_some()
    }

    fn parse_non_stream(&self, text: &str) -> Parsed {
        let mut detector = Self {
            known_tools: self.known_tools.clone(),
            forward_unknown: self.forward_unknown,
            prefix_state: self.prefix_state.clone(),
            state: initial_tool_state(&self.prefix_state),
            buf: String::new(),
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

fn initial_tool_state(prefix_state: &BeamPrefixState) -> ToolState {
    match prefix_state {
        BeamPrefixState::InToolCall { tool_name, body } => ToolState::InCall {
            name: tool_name.clone(),
            body: body.clone(),
            name_streamed: false,
        },
        _ => ToolState::Outside,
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
