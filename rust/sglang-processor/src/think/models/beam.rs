use std::collections::{HashMap, HashSet};

use crate::beam_format::{
    BeamGrammarStart, BeamThinkingClosers, CONTENT_CLOSES, CONTENT_OPEN, THINK_OPEN, TOOL_CLOSES,
    beam_assistant_tail, closer_prefix_at_eof, find_beam_tool_closer, find_earliest_literal,
    find_tool_opener, longest_literal_prefix_hold, partial_tool_opener_len,
};
use crate::think::ReasoningOptions;

#[derive(Debug, Clone, PartialEq, Eq)]
enum State {
    Outside,
    InThinking,
    InContent,
    InToolCall { tool_name: String },
    Verbatim,
}

#[derive(Debug, Clone)]
pub(crate) struct BeamThinkDetector {
    state: State,
    buf: String,
    prefix_tail: usize,
    stream_reasoning: bool,
    force_nonempty_content: bool,
    constrained: bool,
    json_keys: HashMap<String, HashSet<String>>,
    grammar_start: Option<BeamGrammarStart>,
    thinking_closers: BeamThinkingClosers,
    #[cfg(feature = "openai")]
    answer_opened: bool,
    buffered_reasoning: String,
    open_reasoning: String,
}

impl BeamThinkDetector {
    pub(crate) fn new(options: &ReasoningOptions) -> Self {
        let initial_state = if options.beam.grammar_start == Some(BeamGrammarStart::FromStart) {
            State::Verbatim
        } else {
            State::Outside
        };
        let mut detector = Self {
            state: initial_state,
            buf: String::new(),
            prefix_tail: 0,
            stream_reasoning: options.stream_reasoning,
            force_nonempty_content: options.force_nonempty_content,
            constrained: options.beam.constrained,
            json_keys: options.beam.json_keys.clone(),
            grammar_start: options.beam.grammar_start,
            thinking_closers: options.beam.thinking_closers,
            #[cfg(feature = "openai")]
            answer_opened: false,
            buffered_reasoning: String::new(),
            open_reasoning: String::new(),
        };
        if options.beam.grammar_start != Some(BeamGrammarStart::FromStart) {
            detector.prime_from_options(options);
        }
        detector
    }

    fn prime_from_options(&mut self, options: &ReasoningOptions) {
        let primed = match options.rendered_prefix.as_deref() {
            Some(prefix) => {
                let tail = beam_assistant_tail(prefix);
                (!tail.is_empty()).then(|| tail.to_owned())
            }
            None => options
                .previous_content
                .as_deref()
                .filter(|prev| !prev.is_empty())
                .map(|prev| format!("{CONTENT_OPEN}{prev}")),
        };
        if let Some(primed) = primed {
            let _ = self.push(&primed);
            self.prefix_tail = self.buf.len();
            self.buffered_reasoning.clear();
            self.open_reasoning.clear();
        }
    }

    #[cfg(feature = "openai")]
    pub(crate) fn answer_opened(&self) -> bool {
        (self.constrained || self.grammar_start == Some(BeamGrammarStart::AtAnswer))
            && self.answer_opened
    }

    fn generated_slice(&self, start: usize, end: usize) -> &str {
        let from = start.max(self.prefix_tail).min(end);
        &self.buf[from..end]
    }

    fn drain_buf(&mut self, count: usize) {
        self.buf.drain(..count);
        self.prefix_tail = self.prefix_tail.saturating_sub(count);
    }

    pub(crate) fn parse(&mut self, text: &str) -> (String, String) {
        let saved_stream = self.stream_reasoning;
        let saved_force = self.force_nonempty_content;
        self.stream_reasoning = true;
        self.force_nonempty_content = false;
        let (mut reasoning, mut normal) = self.push(text);
        let (end_reasoning, end_normal) = self.finish();
        reasoning.push_str(&end_reasoning);
        normal.push_str(&end_normal);
        self.stream_reasoning = saved_stream;
        self.force_nonempty_content = saved_force;
        if self.force_nonempty_content && normal.is_empty() {
            normal = std::mem::take(&mut reasoning);
        }
        (reasoning, normal)
    }

    pub(crate) fn push(&mut self, text: &str) -> (String, String) {
        self.buf.push_str(text);
        let mut reasoning = String::new();
        let mut normal = String::new();
        loop {
            let progressed = match &self.state {
                State::Outside => self.step_outside(&mut normal),
                State::InThinking => self.step_thinking(&mut reasoning),
                State::Verbatim => self.step_verbatim(&mut normal),
                State::InContent => self.step_content(&mut normal),
                State::InToolCall { .. } => self.step_tool_call(&mut normal),
            };
            if !progressed {
                break;
            }
        }
        (reasoning, normal)
    }

    fn step_outside_after_reasoning(&mut self) -> bool {
        if let Some(pos) = self.buf.find(THINK_OPEN) {
            self.drain_buf(pos + THINK_OPEN.len());
            self.state = State::InThinking;
            return true;
        }
        let keep = longest_literal_prefix_hold(&self.buf, &[THINK_OPEN]);
        let drop_len = self.buf.len() - keep;
        if drop_len > 0 {
            self.drain_buf(drop_len);
        }
        false
    }

    fn enter_outside_tool_call(
        &mut self,
        pos: usize,
        name: String,
        end: usize,
        normal: &mut String,
    ) -> bool {
        if end == self.buf.len() {
            if pos > 0 {
                self.drain_buf(pos);
            }
            return false;
        }
        normal.push_str(self.generated_slice(pos, end));
        self.drain_buf(end);
        self.state = State::InToolCall { tool_name: name };
        true
    }

    fn step_outside(&mut self, normal: &mut String) -> bool {
        if self.grammar_start == Some(BeamGrammarStart::AfterReasoning) {
            return self.step_outside_after_reasoning();
        }
        let tool_match = find_tool_opener(&self.buf);
        let earliest = [
            self.buf.find(THINK_OPEN).map(|p| (p, 0u8)),
            self.buf.find(CONTENT_OPEN).map(|p| (p, 1u8)),
            tool_match.map(|(p, _, _)| (p, 2u8)),
        ]
        .into_iter()
        .flatten()
        .min_by_key(|&(pos, kind)| (pos, kind));
        match earliest {
            Some((pos, 0)) => {
                self.drain_buf(pos + THINK_OPEN.len());
                self.state = State::InThinking;
                true
            }
            Some((pos, 1)) => {
                self.drain_buf(pos + CONTENT_OPEN.len());
                #[cfg(feature = "openai")]
                {
                    self.answer_opened = true;
                }
                self.state = if self.grammar_start == Some(BeamGrammarStart::AtAnswer) {
                    State::Verbatim
                } else {
                    State::InContent
                };
                true
            }
            Some((pos, 2)) => {
                let (_, name, end) = tool_match.expect("matched tool opener");
                let name = name.to_owned();
                self.enter_outside_tool_call(pos, name, end, normal)
            }
            _ => {
                let keep = longest_literal_prefix_hold(&self.buf, &[THINK_OPEN, CONTENT_OPEN])
                    .max(partial_tool_opener_len(&self.buf));
                let drop_len = self.buf.len() - keep;
                if drop_len > 0 {
                    self.drain_buf(drop_len);
                }
                false
            }
        }
    }

    fn step_thinking(&mut self, reasoning: &mut String) -> bool {
        let closers = self.thinking_closers.literals();
        if let Some((pos, len)) = find_earliest_literal(&self.buf, closers) {
            let chunk = self.generated_slice(0, pos).to_owned();
            self.emit_thinking(&chunk, reasoning);
            if !self.stream_reasoning {
                reasoning.push_str(&std::mem::take(&mut self.buffered_reasoning));
            }
            if self.force_nonempty_content {
                self.open_reasoning.clear();
            }
            self.drain_buf(pos + len);
            self.state = if self.grammar_start == Some(BeamGrammarStart::AfterReasoning) {
                State::Verbatim
            } else {
                State::Outside
            };
            return true;
        }
        let keep = longest_literal_prefix_hold(&self.buf, closers);
        let emit_len = self.buf.len() - keep;
        if emit_len > 0 {
            let chunk = self.generated_slice(0, emit_len).to_owned();
            self.emit_thinking(&chunk, reasoning);
            self.drain_buf(emit_len);
        }
        false
    }

    fn step_verbatim(&mut self, normal: &mut String) -> bool {
        let emit_len = self.buf.len();
        if emit_len > 0 {
            normal.push_str(self.generated_slice(0, emit_len));
            self.drain_buf(emit_len);
        }
        false
    }

    fn step_content(&mut self, normal: &mut String) -> bool {
        if let Some((pos, len)) = find_earliest_literal(&self.buf, CONTENT_CLOSES) {
            normal.push_str(self.generated_slice(0, pos));
            self.drain_buf(pos + len);
            self.state = State::Outside;
            return true;
        }
        let keep = longest_literal_prefix_hold(&self.buf, CONTENT_CLOSES);
        let emit_len = self.buf.len() - keep;
        if emit_len > 0 {
            normal.push_str(self.generated_slice(0, emit_len));
            self.drain_buf(emit_len);
        }
        false
    }

    fn step_tool_call(&mut self, normal: &mut String) -> bool {
        if self.constrained {
            let State::InToolCall { tool_name } = &self.state else {
                return false;
            };
            let json_keys = self.json_keys.get(tool_name);
            if let Some((pos, len)) = find_beam_tool_closer(&self.buf, true, json_keys) {
                normal.push_str(self.generated_slice(0, pos + len));
                self.drain_buf(pos + len);
                self.state = State::Outside;
                return true;
            }
            return false;
        }
        if let Some((pos, len)) = find_earliest_literal(&self.buf, TOOL_CLOSES) {
            normal.push_str(self.generated_slice(0, pos + len));
            self.drain_buf(pos + len);
            self.state = State::Outside;
            return true;
        }
        let keep = longest_literal_prefix_hold(&self.buf, TOOL_CLOSES);
        let emit_len = self.buf.len() - keep;
        if emit_len > 0 {
            normal.push_str(self.generated_slice(0, emit_len));
            self.drain_buf(emit_len);
        }
        false
    }

    pub(crate) fn finish(&mut self) -> (String, String) {
        let mut reasoning = String::new();
        let mut normal = String::new();
        let tail = std::mem::take(&mut self.buf);
        let prefix_tail = std::mem::take(&mut self.prefix_tail);
        match std::mem::replace(&mut self.state, State::Outside) {
            State::Outside => {
                if let Some((pos, _, end)) = find_tool_opener(&tail) {
                    let start = prefix_tail.max(pos).min(end);
                    normal.push_str(&tail[start..end]);
                }
            }
            State::InThinking => {
                let end = match closer_prefix_at_eof(&tail, self.thinking_closers.literals()) {
                    Some(cut) => tail.len() - cut,
                    None => tail.len(),
                };
                let start = prefix_tail.min(end);
                self.emit_thinking(&tail[start..end], &mut reasoning);
                if !self.stream_reasoning {
                    reasoning.push_str(&std::mem::take(&mut self.buffered_reasoning));
                }
                if self.force_nonempty_content {
                    normal.push_str(&std::mem::take(&mut self.open_reasoning));
                    reasoning.clear();
                }
            }
            State::InContent | State::InToolCall { .. } | State::Verbatim => {
                let start = prefix_tail.min(tail.len());
                normal.push_str(&tail[start..]);
            }
        }
        (reasoning, normal)
    }

    fn emit_thinking(&mut self, chunk: &str, out: &mut String) {
        if chunk.is_empty() {
            return;
        }
        if self.force_nonempty_content {
            self.open_reasoning.push_str(chunk);
        }
        if self.stream_reasoning {
            out.push_str(chunk);
        } else {
            self.buffered_reasoning.push_str(chunk);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn stream_chunks(options: &ReasoningOptions, chunks: &[&str]) -> (String, String) {
        let mut detector = BeamThinkDetector::new(options);
        let (mut reasoning, mut normal) = (String::new(), String::new());
        for chunk in chunks {
            let (r, n) = detector.push(chunk);
            reasoning.push_str(&r);
            normal.push_str(&n);
        }
        let (r, n) = detector.finish();
        reasoning.push_str(&r);
        normal.push_str(&n);
        (reasoning, normal)
    }

    #[test]
    fn truncated_think_closer_matches_unary_under_force_nonempty() {
        let options = ReasoningOptions {
            force_nonempty_content: true,
            ..ReasoningOptions::default()
        };
        for sample in [
            "<|channel|>analysis<|message|>plan<|end|>",
            "<|channel|>analysis<|message|>plan<|end|><|start|>assi",
        ] {
            let unary = BeamThinkDetector::new(&options).parse(sample);
            let streamed = stream_chunks(&options, &[sample]);
            assert_eq!(unary, (String::new(), "plan".into()));
            assert_eq!(streamed.1, "plan");
        }
    }

    #[test]
    fn standalone_special_tokens_inside_thinking_do_not_close_region() {
        let sample = "<|channel|>analysis<|message|>a<|end|>b<|return|>c<|call|>d<|end|><|start|>assistant<|channel|>final<|message|>ok";
        let options = ReasoningOptions::default();
        assert_eq!(
            BeamThinkDetector::new(&options).parse(sample),
            ("a<|end|>b<|return|>c<|call|>d".into(), "ok".into()),
        );
        assert_eq!(
            stream_chunks(&options, &[sample]),
            ("a<|end|>b<|return|>c<|call|>d".into(), "ok".into()),
        );
    }
}
