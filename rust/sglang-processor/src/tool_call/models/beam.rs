//! SGLang's `BeamDetector` (`function_call/beam_detector.py`, `parser/response_template.py`).

use std::collections::{HashMap, HashSet};

use serde_json::Value;

use crate::beam_format::{
    BeamPrefixState, CONTENT_OPEN, THINK_CLOSES, THINK_OPEN, TOOL_CLOSES, beam_json_param_keys,
    beam_prefix_region_state_with_keys, closer_prefix_at_eof, coerce_xml_value,
    find_beam_tool_closer, find_earliest_literal, find_tool_opener, hoist_json_schema_defs,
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

/// Beam XML tool-call detector (`function_call/beam_detector.py:BeamDetector`).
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
    /// Construct a Beam tool detector over OpenAI request `tools`
    /// (`parser/response_template.py:ResponseTemplateToolDetector.__init__`).
    #[cfg(any(feature = "parser", test))]
    pub(crate) fn new_constrained(tools: &[Value], constrained: bool) -> Self {
        Self::new_with_prefix(tools, constrained, "")
    }

    /// Like [`Self::new_constrained`], priming region state from the rendered prompt
    /// `prefix` so an already-opened constrained answer suppresses tool extraction
    /// even when `separate_reasoning` is false (`parser/response_template.py:337, 824`).
    pub(crate) fn new_with_prefix(tools: &[Value], constrained: bool, prefix: &str) -> Self {
        let mut known_tools = HashMap::with_capacity(tools.len());
        for tool in tools {
            if let Some(name) = tool["function"]["name"].as_str() {
                let params = tool["function"]
                    .get("parameters")
                    .filter(|v| !v.is_null())
                    .cloned()
                    .map(|mut schema| {
                        hoist_json_schema_defs(&mut schema);
                        schema
                    });
                known_tools.insert(name.to_owned(), params);
            }
        }
        let json_keys = if constrained {
            beam_json_param_keys(tools)
        } else {
            HashMap::new()
        };
        let forward_unknown = std::env::var("SGLANG_FORWARD_UNKNOWN_TOOLS")
            .ok()
            .is_some_and(|v| {
                matches!(v.trim().to_ascii_lowercase().as_str(), "1" | "true" | "yes")
            });
        let prefix_state = if !prefix.is_empty() {
            beam_prefix_region_state_with_keys(prefix, &json_keys, constrained)
        } else {
            BeamPrefixState::Outside
        };
        let (state, ended_at_answer) = match &prefix_state {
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
        };
        Self {
            known_tools,
            constrained,
            json_keys,
            forward_unknown,
            prefix_state,
            state,
            buf: String::new(),
            ended_at_answer,
            current_tool_id: 0,
            incomplete_calls: HashSet::new(),
        }
    }

    /// Closer to append when a Beam call is left open at EOF
    /// (`parser/response_template.py:ResponseTemplateToolDetector.open_call_closer`).
    #[cfg(feature = "parser")]
    pub(crate) fn open_call_closer(
        text: &str,
        tools: &[Value],
        constrained: bool,
    ) -> Option<&'static str> {
        let mut detector = Self::new_constrained(tools, constrained);
        let mut normal = String::new();
        let mut calls = Vec::new();
        detector.feed(text, false, &mut normal, &mut calls);
        match detector.state {
            ToolState::InCall { ref body, .. }
                if closer_prefix_at_eof(body, TOOL_CLOSES).is_none() =>
            {
                Some(TOOL_CLOSES[1])
            }
            _ => None,
        }
    }

    fn accepts_tool(&self, name: &str) -> bool {
        self.known_tools.contains_key(name) || self.forward_unknown
    }

    /// Parse XML parameter tags and coerce values against the tool's JSON schema
    /// (`parser/chat_parsing/response_parser.py:_coerce`, `_coerce_tool_calls`).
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

    fn feed(
        &mut self,
        chunk: &str,
        stream_names: bool,
        normal: &mut String,
        calls: &mut Vec<ToolCallItem>,
    ) {
        // Empty chunks (synthetic role-only frames or immediate EOF) must not emit
        // a pending prefilled tool name before generated text arrives (`response_template.py:488`).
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
            match &mut self.state {
                ToolState::Outside => {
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
                        }
                        Some((_, 1)) => {
                            self.ended_at_answer = true;
                            normal.push_str(&self.buf);
                            self.buf.clear();
                            break;
                        }
                        Some((start, 2)) => {
                            let (_, name, end) = tool_match.expect("matched tool opener");
                            // `ResponseParser._can_grow`: regex delimiters ending at the
                            // buffer edge wait for one more byte or EOF before committing.
                            if stream_names && end == self.buf.len() {
                                normal.push_str(&self.buf[..start]);
                                self.buf.drain(..start);
                                break;
                            }
                            normal.push_str(&self.buf[..start]);
                            let name = name.to_owned();
                            let rest = self.buf.split_off(end);
                            self.buf.clear();
                            let name_streamed = if stream_names && self.accepts_tool(&name) {
                                let idx = self.current_tool_id;
                                calls.push(ToolCallItem {
                                    tool_index: idx,
                                    name: name.clone(),
                                    parameters: String::new(),
                                });
                                self.incomplete_calls.insert(idx);
                                true
                            } else {
                                false
                            };
                            self.state = ToolState::InCall {
                                name,
                                body: rest,
                                name_streamed,
                            };
                        }
                        _ => {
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
                            break;
                        }
                    }
                }
                ToolState::InThinking => {
                    if let Some((pos, len)) = find_earliest_literal(&self.buf, THINK_CLOSES) {
                        let end = pos + len;
                        normal.push_str(&self.buf[..end]);
                        self.buf.drain(..end);
                        self.state = ToolState::Outside;
                    } else {
                        let keep = longest_literal_prefix_hold(&self.buf, THINK_CLOSES);
                        let emit_len = self.buf.len() - keep;
                        if emit_len > 0 {
                            normal.push_str(&self.buf[..emit_len]);
                            self.buf.drain(..emit_len);
                        }
                        break;
                    }
                }
                ToolState::InCall {
                    name,
                    body,
                    name_streamed,
                } => {
                    // `test_response_template.py:1072`: a call opened in the prompt
                    // prefix emits its tool name delta on the first streaming step.
                    if stream_names
                        && !*name_streamed
                        && (self.known_tools.contains_key(name.as_str()) || self.forward_unknown)
                    {
                        let idx = self.current_tool_id;
                        calls.push(ToolCallItem {
                            tool_index: idx,
                            name: name.clone(),
                            parameters: String::new(),
                        });
                        self.incomplete_calls.insert(idx);
                        *name_streamed = true;
                    }
                    let json_keys = self
                        .constrained
                        .then(|| self.json_keys.get(name.as_str()))
                        .flatten();
                    if let Some((close_pos, close_len)) =
                        find_beam_tool_closer(body, self.constrained, json_keys)
                    {
                        let call_name = std::mem::take(name);
                        let streamed = *name_streamed;
                        let call_body = body[..close_pos].to_owned();
                        let rest = body[close_pos + close_len..].to_owned();
                        self.state = ToolState::Outside;
                        self.buf = rest;
                        self.emit_closed_call(&call_name, &call_body, streamed, calls);
                    } else {
                        break;
                    }
                }
            }
        }
    }

    fn finalize(&mut self, normal: &mut String, calls: &mut Vec<ToolCallItem>) {
        let state = std::mem::replace(&mut self.state, ToolState::Outside);
        match state {
            ToolState::Outside => {
                // An opener held at the buffer edge (`_can_grow`) opens and ends
                // unclosed at EOF, so it is dropped without streaming a tool name
                // (`route_tool_events`: `unusable_opens`).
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
        if matches!(self.prefix_state, BeamPrefixState::InToolCall { .. }) {
            return true;
        }
        if !self.constrained {
            return find_tool_opener(text).is_some();
        }
        let mut rest = match &self.prefix_state {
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
            let think_pos = rest.find(THINK_OPEN);
            let answer_pos = rest.find(CONTENT_OPEN);
            let tool_match = find_tool_opener(rest);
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
                    let after_open = &rest[pos + THINK_OPEN.len()..];
                    let Some((close_pos, close_len)) =
                        find_earliest_literal(after_open, THINK_CLOSES)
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

    fn parse_non_stream(&self, text: &str) -> Parsed {
        let (state, ended_at_answer) = match &self.prefix_state {
            BeamPrefixState::InContent if self.constrained => (ToolState::Outside, true),
            BeamPrefixState::InThinking if self.constrained => (ToolState::InThinking, false),
            BeamPrefixState::InToolCall { tool_name, body } => (
                ToolState::InCall {
                    name: tool_name.clone(),
                    body: body.clone(),
                    name_streamed: false,
                },
                false,
            ),
            _ => (ToolState::Outside, false),
        };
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
            // `response_template.py:346`: a prefilled opener already confirmed by a
            // non-empty prefix body emits its pending tool name on EOF even when
            // generated output is empty; a bare opener (`body.is_empty()`) stays dropped.
            if let ToolState::InCall {
                name,
                body,
                name_streamed,
            } = &mut self.state
                && !body.is_empty()
                && !*name_streamed
                && (self.known_tools.contains_key(name.as_str()) || self.forward_unknown)
            {
                let idx = self.current_tool_id;
                calls.push(ToolCallItem {
                    tool_index: idx,
                    name: name.clone(),
                    parameters: String::new(),
                });
                self.incomplete_calls.insert(idx);
                *name_streamed = true;
            }
            self.finalize(&mut normal, &mut calls);
        }
        (normal, calls)
    }

    fn has_incomplete_calls(&self) -> bool {
        !self.incomplete_calls.is_empty()
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn bash_tool() -> Vec<Value> {
        vec![json!({
            "type": "function",
            "function": {
                "name": "bash",
                "parameters": {
                    "type": "object",
                    "properties": {
                        "cmd": {"type": "string"},
                        "timeout": {"type": "integer"}
                    }
                }
            }
        })]
    }

    #[test]
    fn opener_at_eof_suppresses_streaming_name() {
        let mut det = BeamToolDetector::new_constrained(&bash_tool(), false);
        let (normal, calls) = det.parse_stream(
            " to=bash<|channel|>analysis <|constrain|>xml<|message|>",
            true,
        );
        assert!(normal.is_empty());
        assert!(
            calls.is_empty(),
            "expected no call emitted when opener ends at EOF: {calls:?}"
        );
        assert!(!det.has_incomplete_calls());
    }

    #[test]
    fn multi_chunk_unclosed_call_tracks_incomplete_state() {
        let mut det = BeamToolDetector::new_constrained(&bash_tool(), false);
        let (_, calls1) = det.parse_stream(
            " to=bash<|channel|>analysis <|constrain|>xml<|message|><rfl:parameter name=\"cmd\">\nls",
            false,
        );
        assert_eq!(calls1.len(), 1);
        assert_eq!(calls1[0].name, "bash");
        assert!(det.has_incomplete_calls());
        let (_, calls2) = det.parse_stream("", true);
        assert!(calls2.is_empty());
        assert!(det.has_incomplete_calls());
    }

    #[test]
    fn constrained_ignores_answer_marker_quoted_inside_thinking() {
        let raw = "<|channel|>analysis<|message|>Thinking about <|channel|>final<|message|> marker.<|end|>\
<|start|>assistant to=bash<|channel|>analysis <|constrain|>xml<|message|>\
<rfl:parameter name=\"cmd\">\npwd\n</rfl:parameter><|call|>";
        let det = BeamToolDetector::new_constrained(&bash_tool(), true);
        assert!(det.has_tool_call(raw));
        let (_, calls) = det.parse_non_stream(raw);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].name, "bash");
        assert_eq!(calls[0].parameters, "{\"cmd\": \"pwd\"}");

        let mut stream_det = BeamToolDetector::new_constrained(&bash_tool(), true);
        let mut streamed = Vec::new();
        for chunk in raw.as_bytes().chunks(7) {
            let (_, c) = stream_det.parse_stream(std::str::from_utf8(chunk).unwrap(), false);
            streamed.extend(c);
        }
        let (_, end_c) = stream_det.parse_stream("", true);
        streamed.extend(end_c);
        assert_eq!(streamed.len(), 2);
        assert_eq!(streamed[0].name, "bash");
        assert_eq!(streamed[1].parameters, "{\"cmd\": \"pwd\"}");
    }

    #[test]
    fn constrained_prefix_with_open_answer_suppresses_tool_calls() {
        let prefix = "...<|start|>assistant<|channel|>final<|message|>Here is an example: ";
        let literal = " to=bash<|channel|>analysis <|constrain|>xml<|message|><rfl:parameter name=\"cmd\">\nls\n</rfl:parameter><|call|>";
        let det = BeamToolDetector::new_with_prefix(&bash_tool(), true, prefix);
        assert!(!det.has_tool_call(literal));
        let (normal, calls) = det.parse_non_stream(literal);
        assert_eq!(normal, literal);
        assert!(calls.is_empty());

        let mut stream_det = BeamToolDetector::new_with_prefix(&bash_tool(), true, prefix);
        let (sn, sc) = stream_det.parse_stream(literal, true);
        assert_eq!(sn, literal);
        assert!(sc.is_empty());
    }

    #[test]
    fn prefix_open_tool_call_preserves_body_across_prompt_and_output() {
        // Completed parameter in prefix + `<|call|>` in output (unconstrained & constrained).
        let completed_prefix = "...<|start|>assistant to=bash<|channel|>analysis <|constrain|>xml<|message|>\
<rfl:parameter name=\"cmd\">\npwd\n</rfl:parameter>";
        for constrained in [false, true] {
            let det =
                BeamToolDetector::new_with_prefix(&bash_tool(), constrained, completed_prefix);
            assert!(det.has_tool_call("<|call|>"));
            let (normal, calls) = det.parse_non_stream("<|call|>");
            assert!(normal.is_empty());
            assert_eq!(calls.len(), 1);
            assert_eq!(calls[0].name, "bash");
            assert_eq!(calls[0].parameters, "{\"cmd\": \"pwd\"}");

            let mut sdet =
                BeamToolDetector::new_with_prefix(&bash_tool(), constrained, completed_prefix);
            let (sn, sc) = sdet.parse_stream("<|call|>", true);
            assert!(sn.is_empty());
            assert_eq!(sc.len(), 2);
            assert_eq!(sc[0].name, "bash");
            assert!(sc[0].parameters.is_empty());
            assert!(sc[1].name.is_empty());
            assert_eq!(sc[1].parameters, "{\"cmd\": \"pwd\"}");
        }

        // Parameter split across prompt (`pre`) and output (`fix`): tool name delta
        // arrives on the first streaming step (before `<|call|>`, `test_response_template.py:1072`).
        let split_prefix = "...<|start|>assistant to=bash<|channel|>analysis <|constrain|>xml<|message|>\
<rfl:parameter name=\"cmd\">\npre";
        let suffix = "fix\n</rfl:parameter><|call|>";
        let det = BeamToolDetector::new_with_prefix(&bash_tool(), false, split_prefix);
        let (_, calls) = det.parse_non_stream(suffix);
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].parameters, "{\"cmd\": \"prefix\"}");

        let mut sdet = BeamToolDetector::new_with_prefix(&bash_tool(), true, split_prefix);
        let (_, sc1) = sdet.parse_stream("fix\n</rfl:parameter>", false);
        assert_eq!(sc1.len(), 1);
        assert_eq!(sc1[0].name, "bash");
        assert!(sc1[0].parameters.is_empty());
        assert!(sdet.has_incomplete_calls());
        let (_, sc2) = sdet.parse_stream("<|call|>", true);
        assert_eq!(sc2.len(), 1);
        assert!(sc2[0].name.is_empty());
        assert_eq!(sc2[0].parameters, "{\"cmd\": \"prefix\"}");
        assert!(!sdet.has_incomplete_calls());
    }

    #[test]
    fn bare_prefilled_opener_ignores_empty_chunks_and_drops_at_eof() {
        let bare_prefix =
            "...<|start|>assistant to=bash<|channel|>analysis <|constrain|>xml<|message|>";

        // Empty synthetic role-only chunk + immediate EOF drops with no emitted name or call.
        let mut eof_det = BeamToolDetector::new_with_prefix(&bash_tool(), true, bare_prefix);
        let (n0, c0) = eof_det.parse_stream("", false);
        assert!(n0.is_empty());
        assert!(c0.is_empty());
        assert!(!eof_det.has_incomplete_calls());
        let (n1, c1) = eof_det.parse_stream("", true);
        assert!(n1.is_empty());
        assert!(c1.is_empty());
        assert!(!eof_det.has_incomplete_calls());

        // Empty chunk stays silent; first non-empty body byte emits the tool name immediately.
        let mut body_det = BeamToolDetector::new_with_prefix(&bash_tool(), true, bare_prefix);
        assert!(body_det.parse_stream("", false).1.is_empty());
        assert!(!body_det.has_incomplete_calls());
        let (_, c_first) = body_det.parse_stream("a", false);
        assert_eq!(c_first.len(), 1);
        assert_eq!(c_first[0].name, "bash");
        assert!(c_first[0].parameters.is_empty());
        assert!(body_det.has_incomplete_calls());

        // Bare prefilled opener followed directly by `<|call|>` closes with empty args.
        let mut close_det = BeamToolDetector::new_with_prefix(&bash_tool(), true, bare_prefix);
        let (_, c_close) = close_det.parse_stream("<|call|>", true);
        assert_eq!(c_close.len(), 2);
        assert_eq!(c_close[0].name, "bash");
        assert!(c_close[0].parameters.is_empty());
        assert!(c_close[1].name.is_empty());
        assert_eq!(c_close[1].parameters, "{}");
        assert!(!close_det.has_incomplete_calls());

        // Confirmed prefilled opener (`!body.is_empty()`): non-EOF empty chunk stays
        // silent, while terminal EOF emits the pending tool name once and leaves it
        // incomplete (`response_template.py:346`).
        let confirmed_prefix = format!("{bare_prefix}x");
        let mut confirmed_det =
            BeamToolDetector::new_with_prefix(&bash_tool(), true, &confirmed_prefix);
        let (cn0, cc0) = confirmed_det.parse_stream("", false);
        assert!(cn0.is_empty());
        assert!(cc0.is_empty());
        assert!(!confirmed_det.has_incomplete_calls());
        let (cn1, cc1) = confirmed_det.parse_stream("", true);
        assert!(cn1.is_empty());
        assert_eq!(cc1.len(), 1);
        assert_eq!(cc1[0].name, "bash");
        assert!(cc1[0].parameters.is_empty());
        assert!(confirmed_det.has_incomplete_calls());
    }
}
