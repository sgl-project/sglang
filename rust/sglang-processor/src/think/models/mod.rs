//! Native Rust ports of Python's `DetectorMap` (`parser/reasoning_parser.py`).
//! Pure tag-delimited subclasses live in the declarative table below; subclasses
//! with custom state machines live in sibling modules.

mod beam;
mod kimi_k3;
mod minimax_m3;
mod muse;
mod qwen4;
mod step5;

pub(crate) use self::beam::BeamThinkDetector;
pub(crate) use self::kimi_k3::KimiK3Detector;
pub(crate) use self::minimax_m3::MiniMaxM3Detector;
pub(crate) use self::muse::MuseDetector;
pub(crate) use self::qwen4::Qwen4Detector;
pub(crate) use self::step5::Step5Detector;
use super::{ForceMode, GEMMA4_REASONING_START, ReasoningDefault, TagConfig, ThinkConfig};

pub(super) const MINIMAX_M3_TOKENS: [&str; 2] = [minimax_m3::THINK_OPEN, minimax_m3::THINK_END];
pub(super) const MUSE_TOKENS: [&str; 2] = [muse::THINK_OPEN, muse::THINK_END];
pub(super) const QWEN4_TOKENS: [&str; 2] = [qwen4::THINK_OPEN, qwen4::THINK_END];
pub(super) const STEP5_TOKENS: [&str; 2] = [step5::THINK_OPEN, step5::THINK_END];
pub(super) const STEP5_TOOL_START: &str = step5::TOOL_START;

const fn tag(
    start: &'static str,
    end: &'static str,
    reasoning_default: ReasoningDefault,
) -> TagConfig {
    TagConfig {
        start,
        start_text: start,
        end,
        tool_start: None,
        tool_start_at_line_start: false,
        tool_call_ends_thinking: false,
        force: ForceMode::Optional,
        default_force_nonempty_content: false,
        reasoning_default,
        request_thinking: false,
    }
}

const fn think_tool_call(reasoning_default: ReasoningDefault) -> TagConfig {
    TagConfig {
        tool_start: Some("<tool_call>"),
        tool_call_ends_thinking: true,
        request_thinking: true,
        ..tag("<think>", "</think>", reasoning_default)
    }
}

const DEEPSEEK_R1: TagConfig = TagConfig {
    force: ForceMode::AlwaysTrue,
    request_thinking: true,
    ..tag("<think>", "</think>", ReasoningDefault::always())
};

const QWEN3: TagConfig = think_tool_call(ReasoningDefault::on_unless("enable_thinking"));

const QWEN3_FORCED: TagConfig = TagConfig {
    force: ForceMode::AlwaysTrue,
    ..QWEN3
};

const QWEN3_NONEMPTY: TagConfig = TagConfig {
    default_force_nonempty_content: true,
    ..QWEN3
};

const DEEPSEEK_V3: TagConfig = think_tool_call(ReasoningDefault::off_unless("thinking"));
const EXPLICIT_ENABLE_THINKING_TOOL: TagConfig =
    think_tool_call(ReasoningDefault::off_unless("enable_thinking"));
const FLINT: TagConfig = think_tool_call(ReasoningDefault::never());

const DEEPSEEK_V4: TagConfig = tag(
    "<think>",
    "</think>",
    ReasoningDefault::off_unless("thinking"),
);

const KIMI: TagConfig = TagConfig {
    force: ForceMode::AlwaysFalse,
    request_thinking: true,
    ..tag("◁think▷", "◁/think▷", ReasoningDefault::always())
};

const KIMI_K2: TagConfig = TagConfig {
    tool_start: Some("<|tool_calls_section_begin|>"),
    request_thinking: true,
    ..tag(
        "<think>",
        "</think>",
        ReasoningDefault::on_unless("thinking"),
    )
};

const GEMMA4: TagConfig = TagConfig {
    start_text: GEMMA4_REASONING_START,
    ..tag(
        "<|channel>",
        "<channel|>",
        ReasoningDefault::off_unless("enable_thinking"),
    )
};

const ERNIE55: TagConfig = TagConfig {
    tool_start: Some("<ernie:tool_call>"),
    ..tag(
        "<ernie:think>",
        "</ernie:think>",
        ReasoningDefault::on_unless("enable_thinking"),
    )
};

const ERGO: TagConfig = tag(
    "<ctrl1>",
    "<ctrl2>",
    ReasoningDefault::off_unless("thinking"),
);

const IQUEST_Q1: TagConfig = TagConfig {
    force: ForceMode::DefaultTrue,
    ..tag(
        "<think>",
        "</think>",
        ReasoningDefault::on_unless("enable_thinking"),
    )
};

fn lowercase_ascii<'a>(s: &str, buf: &'a mut [u8; 32]) -> Option<&'a str> {
    let bytes = s.as_bytes();
    if bytes.len() > buf.len() || !bytes.is_ascii() {
        return None;
    }
    for (dst, &src) in buf.iter_mut().zip(bytes) {
        *dst = src.to_ascii_lowercase();
    }
    std::str::from_utf8(&buf[..bytes.len()]).ok()
}

/// The native detector a canonical Python `DetectorMap` `--reasoning-parser`
/// name selects (32/43 entries).
pub(crate) fn think_config(reasoning_parser: &str) -> Option<ThinkConfig> {
    let mut buf = [0u8; 32];
    match lowercase_ascii(reasoning_parser, &mut buf)? {
        // Custom subclass state machines.
        "beam" => Some(ThinkConfig::Beam),
        "kimi_k3" => Some(ThinkConfig::KimiK3),
        "minimax-m3" => Some(ThinkConfig::MiniMaxM3),
        "muse" => Some(ThinkConfig::Muse),
        "qwen4" => Some(ThinkConfig::Qwen4),
        "step5" => Some(ThinkConfig::Step5),
        // Declarative `BaseReasoningFormatDetector` / `_ThinkToolCallDetector` subclasses.
        "deepseek-r1" | "step3" | "step3p5" | "gigachat35" => Some(ThinkConfig::Tags(&DEEPSEEK_R1)),
        "qwen3" | "glm45" | "dots" | "nanbeige" | "interns1" | "nemotron_3" => {
            Some(ThinkConfig::Tags(&QWEN3))
        }
        "qwen3-thinking" | "minimax" => Some(ThinkConfig::Tags(&QWEN3_FORCED)),
        "ling3" | "xing4_0" => Some(ThinkConfig::Tags(&QWEN3_NONEMPTY)),
        "deepseek-v3" => Some(ThinkConfig::Tags(&DEEPSEEK_V3)),
        "mimo" | "poolside_v1" => Some(ThinkConfig::Tags(&EXPLICIT_ENABLE_THINKING_TOOL)),
        "flint" => Some(ThinkConfig::Tags(&FLINT)),
        "deepseek-v4" | "deepseek-v41" => Some(ThinkConfig::Tags(&DEEPSEEK_V4)),
        "kimi" => Some(ThinkConfig::Tags(&KIMI)),
        "kimi_k2" => Some(ThinkConfig::Tags(&KIMI_K2)),
        "gemma4" => Some(ThinkConfig::Tags(&GEMMA4)),
        "ernie55" => Some(ThinkConfig::Tags(&ERNIE55)),
        "ergo" => Some(ThinkConfig::Tags(&ERGO)),
        "iquest_q1" => Some(ThinkConfig::Tags(&IQUEST_Q1)),
        _ => None,
    }
}

/// Explicit `openai_parity`-verified allowlist for `/generate` lowering.
/// Other native `think_config` parsers decline in `openai::chat::lower_chat_value`
/// until their request-side serving semantics are verified.
#[cfg(feature = "openai")]
pub(crate) fn openai_think_config(reasoning_parser: &str) -> Option<ThinkConfig> {
    let mut buf = [0u8; 32];
    match lowercase_ascii(reasoning_parser, &mut buf)? {
        "beam" => Some(ThinkConfig::Beam),
        "kimi_k3" => Some(ThinkConfig::KimiK3),
        "glm45" | "qwen3" => Some(ThinkConfig::Tags(&QWEN3)),
        _ => None,
    }
}

/// Standard native parsers whose initial reasoning state comes directly from
/// `ChatModel::thinking` (`reasoning_toggle` or `ThinkConfig::reasoning_default`),
/// with no prompt-suffix or custom Python `_get_reasoning_from_request` override.
///
/// `iquest_q1` is handled explicitly in `ChatModel::thinking` (before template
/// toggle detection) to match `IQuestQ1ReasoningDetector.thinking_enabled`.
/// Explicitly excludes `qwen4`, `minimax-m3`, `gemma4`, `deepseek-v4`,
/// `deepseek-v41`, `ergo`, `ernie55`, and `muse` so hosts keep falling through
/// to `prompt_starts_in_reasoning` or custom handling.
#[cfg(feature = "openai")]
pub(crate) fn request_thinking_config(reasoning_parser: &str) -> Option<ThinkConfig> {
    think_config(reasoning_parser).filter(ThinkConfig::supports_request_thinking)
}

/// Mirrors `serving_chat.py::_text_opens_inline_reasoning`: whether the final
/// chat turn in `prompt` opens `start_tok` without a subsequent `end_tok`.
fn text_opens_inline_reasoning(prompt: &str, start_tok: &str, end_tok: &str) -> bool {
    if prompt.is_empty() {
        return false;
    }
    let turn = [prompt.rfind("<|im_start|>"), prompt.rfind("<|im_end|>")]
        .into_iter()
        .flatten()
        .max()
        .unwrap_or(0);
    let tail = &prompt[turn..];
    tail.find(start_tok)
        .is_some_and(|pos| !tail[pos + start_tok.len()..].contains(end_tok))
}

/// Whether the rendered prompt already opened the reasoning block for a
/// `--reasoning-parser` whose initial state is derived from the rendered prompt
/// rather than `ChatModel::request_thinking`.
pub fn prompt_starts_in_reasoning(reasoning_parser: Option<&str>, prompt: &str) -> bool {
    let Some(parser) = reasoning_parser else {
        return false;
    };
    let mut buf = [0u8; 32];
    let Some(lower) = lowercase_ascii(parser, &mut buf) else {
        return false;
    };
    match lower {
        "qwen4" => text_opens_inline_reasoning(prompt, "<think>", "</think>"),
        "deepseek-v4" | "deepseek-v41" => prompt.trim_end().ends_with("<think>"),
        "minimax-m3" => prompt.trim_end().ends_with("<mm:think>"),
        "gemma4" => prompt.ends_with(GEMMA4_REASONING_START),
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::prompt_starts_in_reasoning;

    #[test]
    fn prompt_starts_in_reasoning_covers_gemma4_qwen4_and_rejects_non_detector_map_aliases() {
        assert!(prompt_starts_in_reasoning(
            Some("GEMMA4"),
            "<|turn>model\n<|channel>thought\n"
        ));
        assert!(!prompt_starts_in_reasoning(
            Some("gemma4"),
            "<|turn>model\n<|channel>thought\n\n"
        ));

        // Qwen4 inline reasoning including continue_final_message mid-thought.
        assert!(prompt_starts_in_reasoning(
            Some("QWEN4"),
            "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\nI was"
        ));
        assert!(prompt_starts_in_reasoning(Some("qwen4"), "<think>\nplan"));
        for closed in [
            "<|im_start|>assistant\n<think></think>\n",
            "<|im_start|>user\n<think>earlier<|im_end|>\n<|im_start|>assistant\n",
            "<|im_start|>assistant\n<think>open<|im_end|>\n",
            "<|im_start|>assistant\n<think>a</think><think>b",
            "",
        ] {
            assert!(
                !prompt_starts_in_reasoning(Some("qwen4"), closed),
                "{closed:?}"
            );
        }

        assert!(prompt_starts_in_reasoning(
            Some("deepseek-v41"),
            "<|Assistant|><think> \r\n"
        ));
        assert!(!prompt_starts_in_reasoning(
            Some("deepseek-v4"),
            "<|Assistant|>"
        ));
        assert!(prompt_starts_in_reasoning(
            Some("minimax-m3"),
            "]~b]ai\n<mm:think>\n"
        ));
        assert!(!prompt_starts_in_reasoning(
            Some("minimax-m3"),
            "]~b]ai\n<mm:think>mid"
        ));

        // Non-DetectorMap aliases and OpenAI-admitted request_thinking parsers return false.
        for rejected in [
            "deepseek_v4",
            "minimax_m3",
            "kimi-k3",
            "gemma-4",
            "glm45",
            "qwen3",
        ] {
            assert!(
                !prompt_starts_in_reasoning(Some(rejected), "<|im_start|>assistant\n<think>\n"),
                "{rejected}"
            );
            assert!(
                !prompt_starts_in_reasoning(Some(rejected), "<|turn>model\n<|channel>thought\n"),
                "{rejected}"
            );
        }
        assert!(!prompt_starts_in_reasoning(None, "<think>\n"));
    }
}
