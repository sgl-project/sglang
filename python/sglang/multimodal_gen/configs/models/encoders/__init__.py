# Copied and adapted from: https://github.com/hao-ai-lab/FastVideo

from sglang.multimodal_gen.configs.lazy_exports import lazy_exports

# Every model's configs are here, and a process runs one model.
_EXPORTS = {
    "AudioEncoderConfig": "base",
    "BaseEncoderOutput": "base",
    "EncoderConfig": "base",
    "ImageEncoderConfig": "base",
    "TextEncoderConfig": "base",
    "CLIPTextConfig": "clip",
    "CLIPVisionConfig": "clip",
    "FLUX_2_SYSTEM_MESSAGE": "flux_2",
    "Flux2MistralTextConfig": "flux_2",
    "build_flux2_text_messages": "flux_2",
    "Gemma2Config": "gemma2",
    "Gemma3Config": "gemma_3",
    "Gemma4UnifiedConfig": "gemma_4_unified",
    "Ideogram4TextEncoderConfig": "ideogram",
    "LlamaConfig": "llama",
    "MiniMaxH3Qwen3VLArchConfig": "minimax_h3_qwen3vl",
    "MiniMaxH3Qwen3VLConfig": "minimax_h3_qwen3vl",
    "Qwen3TextConfig": "qwen3",
    "Qwen3VLConfig": "qwen3vl",
    "T5Config": "t5",
    "WanS2VAudioEncoderConfig": "wan_s2v_audio",
}


__getattr__, __dir__ = lazy_exports(globals(), _EXPORTS)

__all__ = [
    "EncoderConfig",
    "TextEncoderConfig",
    "ImageEncoderConfig",
    "AudioEncoderConfig",
    "BaseEncoderOutput",
    "CLIPTextConfig",
    "CLIPVisionConfig",
    "FLUX_2_SYSTEM_MESSAGE",
    "Flux2MistralTextConfig",
    "build_flux2_text_messages",
    "LlamaConfig",
    "MiniMaxH3Qwen3VLArchConfig",
    "MiniMaxH3Qwen3VLConfig",
    "Qwen3TextConfig",
    "Qwen3VLConfig",
    "T5Config",
    "Gemma2Config",
    "Gemma3Config",
    "Gemma4UnifiedConfig",
    "Ideogram4TextEncoderConfig",
    "WanS2VAudioEncoderConfig",
]
