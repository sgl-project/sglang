//! Parser names SGLang ports from Python, where Dynamo's parsers split output
//! differently. Every other name goes to Dynamo.

mod beam;
mod glm45;
mod kimi_k3;
mod qwen3;

pub(crate) use self::beam::BeamThinkDetector;
pub(crate) use self::kimi_k3::KimiK3Detector;
use super::ThinkConfig;

/// The detector a `--reasoning-parser` name selects.
pub(crate) fn think_config(reasoning_parser: &str) -> Option<ThinkConfig> {
    match reasoning_parser.to_ascii_lowercase().as_str() {
        "beam" => Some(ThinkConfig::Beam),
        "glm45" => Some(ThinkConfig::Tags(glm45::THINK)),
        "kimi_k3" | "kimi-k3" => Some(ThinkConfig::KimiK3),
        "qwen3" => Some(ThinkConfig::Tags(qwen3::THINK)),
        _ => None,
    }
}

/// Whether the rendered prompt already opened the reasoning block for
/// `reasoning_parser`, so output parsing starts inside reasoning without an
/// opening marker in the generated stream.
pub fn prompt_starts_in_reasoning(reasoning_parser: Option<&str>, prompt: &str) -> bool {
    let Some(parser) = reasoning_parser else {
        return false;
    };
    match parser.to_ascii_lowercase().as_str() {
        "glm45" => glm45::prompt_starts_in_reasoning(prompt),
        "qwen3" => qwen3::prompt_starts_in_reasoning(prompt),
        "qwen4" => prompt.trim_end().ends_with("<think>"),
        "kimi_k3" | "kimi-k3" => kimi_k3::prompt_starts_in_reasoning(prompt),
        "deepseek-v4" | "deepseek_v4" | "deepseekv4" | "deepseek-v41" | "deepseek_v41"
        | "deepseekv41" => prompt.trim_end().ends_with("<think>"),
        "minimax-m3" | "minimax_m3" => prompt.trim_end().ends_with("<mm:think>"),
        "gemma4" | "gemma-4" => prompt.ends_with("<|channel>thought\n"),
        _ => false,
    }
}

#[cfg(test)]
mod tests {
    use super::prompt_starts_in_reasoning;

    #[test]
    fn prompt_starts_in_reasoning_covers_gemma4_and_qwen4() {
        assert!(prompt_starts_in_reasoning(
            Some("gemma4"),
            "<|turn>model\n<|channel>thought\n"
        ));
        assert!(prompt_starts_in_reasoning(
            Some("GEMMA-4"),
            "<|turn>model\n<|channel>thought\n"
        ));
        assert!(!prompt_starts_in_reasoning(
            Some("gemma4"),
            "<|turn>model\n<|channel>thought\n\n"
        ));
        assert!(prompt_starts_in_reasoning(
            Some("qwen4"),
            "<|im_start|>assistant\n<think>\n"
        ));
        assert!(prompt_starts_in_reasoning(
            Some("QWEN4"),
            "<|im_start|>assistant\n<think>"
        ));
        assert!(!prompt_starts_in_reasoning(
            Some("qwen4"),
            "<|im_start|>assistant\n<think></think>\n"
        ));
    }
}
