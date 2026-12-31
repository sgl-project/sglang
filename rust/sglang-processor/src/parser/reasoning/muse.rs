//! Muse Glimmer emits the first recipient after a prompt ending in <|start|>assistant.
//! Later headers begin after a message terminator. A quoted header in a body is text.

use crate::beam_format::{find_earliest_literal, longest_literal_prefix_hold};
use crate::think::ReasoningOptions;

const START: &str = "<|start|>assistant";
const END: &[&str] = &["<|eom|>", "<|eot|>"];

#[derive(Clone, Copy, PartialEq)]
enum Channel {
    Header,
    Reasoning,
    Content,
    Raw,
}

pub(super) struct Muse {
    channel: Channel,
    buffer: String,
    prefix: usize,
    seen_reasoning: bool,
    held_reasoning: Option<String>,
    accumulated_reasoning: Option<String>,
}

impl Muse {
    pub(super) fn new(options: &ReasoningOptions) -> Self {
        let mut parser = Self {
            channel: Channel::Header,
            buffer: String::new(),
            prefix: 0,
            seen_reasoning: false,
            held_reasoning: (!options.stream_reasoning).then(String::new),
            accumulated_reasoning: options.force_nonempty_content.then(String::new),
        };
        if let Some(previous) = &options.previous_content {
            parser.consume(previous, false);
            // A marker may span the continuation boundary. Never echo the prompt.
            parser.prefix = parser.buffer.len();
            parser.seen_reasoning = parser.channel == Channel::Reasoning;
            if let Some(held) = &mut parser.held_reasoning {
                held.clear();
            }
            if let Some(acc) = &mut parser.accumulated_reasoning {
                acc.clear();
            }
        }
        parser
    }

    pub(super) fn consume(&mut self, text: &str, flush: bool) -> (String, String) {
        self.buffer.push_str(text);
        let mut rest = self.buffer.as_str();
        let mut reasoning = String::new();
        let mut content = String::new();
        while !rest.is_empty() {
            if self.channel == Channel::Header {
                let header = rest.trim_start();
                let Some((channel, len)) = read_header(header) else {
                    if flush {
                        if !header.contains("<|")
                            && !matches!(header.trim_end(), "to=self" | "to=user" | "to=commentary")
                        {
                            content.push_str(&rest[self.prefix..]);
                        }
                        rest = "";
                    }
                    break;
                };
                let whitespace = rest.len() - header.len();
                let take = if channel == Channel::Raw {
                    0
                } else {
                    if header.starts_with(START) && self.prefix < whitespace {
                        content.push_str(&rest[self.prefix..whitespace]);
                    }
                    whitespace + len
                };
                rest = &rest[take..];
                self.prefix = self.prefix.saturating_sub(take);
                self.channel = channel;
                if channel == Channel::Reasoning {
                    if self.seen_reasoning {
                        self.held_reasoning
                            .as_mut()
                            .unwrap_or(&mut reasoning)
                            .push('\n');
                    }
                    self.seen_reasoning = true;
                }
            }
            let (end, marker) = find_earliest_literal(rest, END).unwrap_or_else(|| {
                let hold = if flush {
                    0
                } else {
                    longest_literal_prefix_hold(rest, END)
                };
                (rest.len() - hold, 0)
            });
            let take = end + marker;
            let emit = if self.channel == Channel::Raw {
                take
            } else {
                end
            };
            let body = &rest[self.prefix.min(emit)..emit];
            if self.channel == Channel::Reasoning {
                self.held_reasoning
                    .as_mut()
                    .unwrap_or(&mut reasoning)
                    .push_str(body);
            } else {
                content.push_str(body);
            }
            rest = &rest[take..];
            self.prefix = self.prefix.saturating_sub(take);
            if marker == 0 {
                break;
            }
            if let Some(held) = &mut self.held_reasoning {
                reasoning.push_str(held);
                held.clear();
            }
            self.channel = Channel::Header;
        }
        self.buffer.drain(..self.buffer.len() - rest.len());
        if flush && let Some(held) = &mut self.held_reasoning {
            reasoning.push_str(held);
            held.clear();
        }
        if let Some(acc) = &mut self.accumulated_reasoning {
            acc.push_str(&reasoning);
            if flush {
                let promoted = std::mem::take(acc);
                if content.is_empty() && !promoted.is_empty() {
                    return (String::new(), promoted);
                }
            } else if !content.is_empty() {
                acc.clear();
            }
        }
        (reasoning, content)
    }
}

// Only known role headers are unwrapped. Tool recipients retain both delimiters.
fn read_header(text: &str) -> Option<(Channel, usize)> {
    if START.starts_with(text) {
        return None;
    }
    let field = text.strip_prefix(START).unwrap_or(text).trim_start();
    const MESSAGE: &str = "<|message|>";
    for (recipient, channel) in [
        ("to=self", Channel::Reasoning),
        ("to=user", Channel::Content),
        ("to=commentary", Channel::Content),
    ] {
        if recipient.starts_with(field) {
            return None;
        }
        if let Some(tail) = field.strip_prefix(recipient) {
            let tail = tail.trim_start();
            if let Some(body) = tail.strip_prefix(MESSAGE) {
                return Some((channel, text.len() - body.len()));
            }
            if MESSAGE.starts_with(tail) {
                return None;
            }
        }
    }
    Some((Channel::Raw, 0))
}

#[test]
fn continuation_separates_reasoning_blocks_without_echoing_the_prompt() {
    use super::{ReasoningStreamSplitter, split_reasoning};

    let options = ReasoningOptions {
        previous_content: Some(" to=self<|message|>R1".into()),
        ..Default::default()
    };
    let first = " more<|eom|>";
    let next =
        "<|start|>assistant to=self<|message|>R2<|eom|><|start|>assistant to=user<|message|>A";
    let mut parser = ReasoningStreamSplitter::new(Some("muse"), options.clone());
    assert_eq!(
        parser.split::<u32>(first, &[]),
        (" more".into(), String::new())
    );
    assert_eq!(parser.split::<u32>(next, &[]), ("\nR2".into(), "A".into()));
    assert_eq!(
        split_reasoning::<u32>(Some("muse"), &options, &format!("{first}{next}"), &[]),
        (" more\nR2".into(), "A".into())
    );

    let nonempty = ReasoningOptions {
        force_nonempty_content: true,
        ..options
    };
    let mut cutoff = ReasoningStreamSplitter::new(Some("muse"), nonempty.clone());
    assert_eq!(
        cutoff.split::<u32>(" more", &[]),
        (" more".into(), String::new())
    );
    assert_eq!(cutoff.finish(), (String::new(), " more".into()));
    assert_eq!(
        split_reasoning::<u32>(Some("muse"), &nonempty, " more", &[]),
        (String::new(), " more".into())
    );
}
