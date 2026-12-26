//! Parser names SGLang ports from Python, where Dynamo's parsers split output
//! differently. Every other name goes to Dynamo.

mod beam;
mod glm45;
mod kimi_k3;
mod qwen3;

pub(crate) use self::beam::BeamThinkDetector;
pub(crate) use self::kimi_k3::KimiK3Detector;
use super::{GEMMA4_REASONING_START, ThinkConfig};

/// The detector a Python `DetectorMap` `--reasoning-parser` name selects.
pub(crate) fn think_config(reasoning_parser: &str) -> Option<ThinkConfig> {
    match reasoning_parser.to_ascii_lowercase().as_str() {
        "beam" => Some(ThinkConfig::Beam),
        "glm45" => Some(ThinkConfig::Tags(glm45::THINK)),
        "kimi_k3" => Some(ThinkConfig::KimiK3),
        "qwen3" => Some(ThinkConfig::Tags(qwen3::THINK)),
        _ => None,
    }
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

/// Think start/end markers for Dynamo-backed parsers whose rendered prompts
/// can start inside reasoning (`prompt_starts_in_reasoning`) and whose
/// `continue_final_message` prefixes follow `BaseReasoningFormatDetector`.
pub(crate) fn dynamo_think_tokens(reasoning_parser: &str) -> Option<[&'static str; 2]> {
    match reasoning_parser.to_ascii_lowercase().as_str() {
        "deepseek-v4" | "deepseek-v41" => Some(["<think>", "</think>"]),
        "minimax-m3" => Some(["<mm:think>", "</mm:think>"]),
        "gemma4" => Some([GEMMA4_REASONING_START, "<channel|>"]),
        _ => None,
    }
}

/// Whether the rendered prompt already opened the reasoning block for a
/// Dynamo-backed `--reasoning-parser`, so output parsing starts inside
/// reasoning without an opening marker in the generated stream.
///
/// Only exact Python `DetectorMap` names without a native `think_config`
/// (`"beam"`, `"glm45"`, `"kimi_k3"`, `"qwen3"` are handled by
/// `ChatModel::request_thinking`) are matched here.
pub fn prompt_starts_in_reasoning(reasoning_parser: Option<&str>, prompt: &str) -> bool {
    let Some(parser) = reasoning_parser else {
        return false;
    };
    match parser.to_ascii_lowercase().as_str() {
        "qwen4" => text_opens_inline_reasoning(prompt, "<think>", "</think>"),
        "deepseek-v4" | "deepseek-v41" => prompt.trim_end().ends_with("<think>"),
        "minimax-m3" => prompt.trim_end().ends_with("<mm:think>"),
        "gemma4" => prompt.ends_with(GEMMA4_REASONING_START),
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::{prompt_starts_in_reasoning, think_config};

    #[test]
    fn think_config_matches_exact_python_detector_map_names() {
        for name in [
            "beam", "BEAM", "glm45", "GLM45", "kimi_k3", "KIMI_K3", "qwen3", "Qwen3",
        ] {
            assert!(think_config(name).is_some(), "{name}");
        }
        for rejected in ["kimi-k3", "KIMI-K3", "qwen4", "deepseek-v4", "gemma4", ""] {
            assert!(think_config(rejected).is_none(), "{rejected}");
        }
    }

    #[test]
    fn prompt_starts_in_reasoning_covers_gemma4_qwen4_and_rejects_non_detector_map_aliases() {
        assert!(prompt_starts_in_reasoning(
            Some("gemma4"),
            "<|turn>model\n<|channel>thought\n"
        ));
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
            Some("qwen4"),
            "<|im_start|>assistant\n<think>\n"
        ));
        assert!(prompt_starts_in_reasoning(
            Some("QWEN4"),
            "<|im_start|>assistant\n<think>"
        ));
        assert!(prompt_starts_in_reasoning(
            Some("qwen4"),
            "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\nI was"
        ));
        assert!(!prompt_starts_in_reasoning(
            Some("qwen4"),
            "<|im_start|>assistant\n<think></think>\n"
        ));
        assert!(!prompt_starts_in_reasoning(
            Some("qwen4"),
            "<|im_start|>user\n<think>earlier<|im_end|>\n<|im_start|>assistant\n"
        ));
        assert!(!prompt_starts_in_reasoning(
            Some("qwen4"),
            "<|im_start|>assistant\n<think>open<|im_end|>\n"
        ));
        assert!(prompt_starts_in_reasoning(Some("qwen4"), "<think>\nplan"));
        assert!(!prompt_starts_in_reasoning(
            Some("qwen4"),
            "<|im_start|>assistant\n<think>a</think><think>b"
        ));
        assert!(!prompt_starts_in_reasoning(Some("qwen4"), ""));

        assert!(prompt_starts_in_reasoning(
            Some("deepseek-v4"),
            "<|Assistant|><think>\n"
        ));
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

        // Non-DetectorMap aliases and native think_config parsers return false.
        for rejected in [
            "deepseek_v4",
            "deepseekv4",
            "deepseek_v41",
            "deepseekv41",
            "minimax_m3",
            "kimi-k3",
            "gemma-4",
            "glm45",
            "qwen3",
            "kimi_k3",
            "beam",
        ] {
            assert!(
                !prompt_starts_in_reasoning(Some(rejected), "<|im_start|>assistant\n<think>\n"),
                "{rejected}"
            );
            assert!(
                !prompt_starts_in_reasoning(Some(rejected), "<|turn>model\n<|channel>thought\n"),
                "{rejected}"
            );
            assert!(
                !prompt_starts_in_reasoning(Some(rejected), "<mm:think>"),
                "{rejected}"
            );
        }
        assert!(!prompt_starts_in_reasoning(None, "<think>\n"));
    }
}
