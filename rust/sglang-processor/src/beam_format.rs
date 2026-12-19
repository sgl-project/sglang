//! Beam-1.0 Harmony/XML channel format (`parser/beam.py`, `parser/response_template.py`).

const START_ANCHOR: &str = "<|start|>assistant";

pub(crate) const THINK_OPEN: &str = "<|channel|>analysis<|message|>";
pub(crate) const THINK_CLOSES: &[&str] = &["<|end|><|start|>assistant"];
#[cfg(feature = "openai")]
pub(crate) const THINK_END: &str = "<|end|><|start|>assistant";
pub(crate) const CONTENT_OPEN: &str = "<|channel|>final<|message|>";
pub(crate) const CONTENT_CLOSES: &[&str] = &["<|return|>", "<|end|>", "<|call|>"];
pub(crate) const TOOL_CLOSES: &[&str] = &["<|end|><|start|>assistant", "<|call|>"];

const TOOL_OPEN_PREFIX: &str = " to=";
const TOOL_OPEN_SUFFIX: &str = "<|channel|>analysis <|constrain|>xml<|message|>";

fn match_tool_opener_at(text: &str, pos: usize) -> Option<(&str, usize)> {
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
