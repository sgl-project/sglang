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
