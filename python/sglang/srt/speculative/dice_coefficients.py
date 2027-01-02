"""Built-in DICE coefficients (alpha, sigma) of known drafters.

Each pair is the maximum-likelihood fit of the DICE paper
(https://arxiv.org/abs/2611.27891) to the target's tokens at the nodes of the
drafted trees, on 22 SPEED-Bench prompts at temperature 1. A drafter whose
fitted pair did not raise the accept length is not listed.
"""

from typing import Optional, Tuple

# Drafters not listed: on 29 drafters, never more than 0.1 % below DICE switched off.
DEFAULT_COEFFICIENTS = (2.0, 2.0)

# Hugging Face repo id of the drafter (of the target, for MTP heads): (alpha, sigma).
_COEFFICIENTS = {
    "AngelSlim/Qwen3-32B_eagle3": (1.52, 1.74),
    "AQ-MedAI/Ling-Flash-2.0-eagle3": (1.98, 2.28),
    "deepseek-ai/DeepSeek-V3.1": (1.24, 1.89),
    "inclusionAI/Ling-3.0-flash-fp8": (1.48, 1.54),
    "inclusionAI/Ling-3.2-air": (1.71, 1.76),
    "inclusionAI/Ling-3.2-flash": (1.88, 1.98),
    "jamesliu1/sglang-EAGLE3-Llama-3.1-Instruct-8B": (1.21, 1.21),
    "lightseekorg/kimi-k2.5-eagle3-mla": (1.64, 1.81),
    "lmsys/EAGLE3-gpt-oss-120b-bf16": (1.7, 1.87),
    "lmsys/sglang-EAGLE-llama2-chat-7B": (1.22, 1.52),
    "lmsys/sglang-EAGLE-LLaMA3-Instruct-8B": (1.17, 1.5),
    "lmsys/SGLang-EAGLE3-Llama-3.1-8B-Instruct-SpecForge": (1.26, 1.21),
    "lmsys/SGLang-EAGLE3-Llama-3.3-70B-Instruct-SpecForge": (1.5, 1.58),
    "lmsys/SGLang-EAGLE3-Llama-4-Scout-17B-16E-Instruct-SpecForge": (1.98, 2.32),
    "lmsys/sglang-EAGLE3-LLaMA3.1-Instruct-8B": (1.21, 1.21),
    "lmsys/SGLang-EAGLE3-Qwen3-30B-A3B-Instruct-2507-SpecForge-Nex": (1.84, 1.91),
    "lmsys/SGLang-EAGLE3-Qwen3-Coder-30B-A3B-Instruct-SpecForge": (1.79, 2.0),
    "lmsys/SGLang-EAGLE3-Qwen3-Next-80B-A3B-Instruct-FP8-perfect-blend-regenerated": (
        1.82,
        1.99,
    ),
    "nex-agi/SGLANG-EAGLE3-Qwen3-30B-A3B-Nex-N1": (1.6, 1.71),
    "nex-agi/SGLANG-EAGLE3-Qwen3-32B-Nex-N1": (1.4, 1.55),
    "nvidia/gpt-oss-120b-Eagle3": (1.81, 1.98),
    "nvidia/NVIDIA-Nemotron-3-Super-120B-A12B-FP8": (2.04, 2.02),
    "nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16": (1.66, 2.18),
    "nvidia/NVIDIA-Nemotron-3.5-Super-VL-120B-A12B-BF16": (1.37, 1.9),
    "Qwen/Qwen3-Next-80B-A3B-Instruct-FP8": (1.93, 2.1),
    "Qwen/Qwen3-Next-80B-A3B-Thinking-FP8": (1.55, 1.59),
    "Qwen/Qwen3.5-122B-A10B-FP8": (1.37, 1.41),
    "Qwen/Qwen3.5-27B": (1.34, 1.38),
    "Qwen/Qwen3.5-35B-A3B": (1.28, 1.32),
    "Qwen/Qwen3.5-397B-A17B-FP8": (1.95, 2.17),
    "Qwen/Qwen3.6-27B": (1.45, 1.53),
    "Qwen/Qwen3.6-35B-A3B": (1.41, 1.48),
    "Qwen/Qwen3.8-27B": (1.01, 1.27),
    "RadixArk/DaisyRose-27B": (1.03, 1.34),
    "yuhuili/EAGLE3-LLaMA3.1-Instruct-8B": (1.21, 1.21),
    "zai-org/GLM-4.5-Air-FP8": (1.65, 1.66),
    "zai-org/GLM-4.7-Flash": (1.29, 1.59),
    "zai-org/GLM-4.7-FP8": (1.61, 1.55),
    "zhuyksir/EAGLE3-gpt-oss-20b-bf16": (1.47, 1.32),
}

_BY_NAME = {repo.split("/")[-1].lower(): pair for repo, pair in _COEFFICIENTS.items()}


def dice_coefficients(path: Optional[str]) -> Optional[Tuple[float, float]]:
    """The built-in pair for a repo id, or for a local copy named like the repo."""
    return _BY_NAME.get(path.rstrip("/").split("/")[-1].lower()) if path else None
