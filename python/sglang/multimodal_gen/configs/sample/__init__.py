# Copied and adapted from: https://github.com/hao-ai-lab/FastVideo

from sglang.multimodal_gen.configs.lazy_exports import lazy_exports

# Every model's configs are here, and a process runs one model.
_EXPORTS = {
    "ActionSamplingParams": "action",
    "DiffusersGenericSamplingParams": "diffusers_generic",
    "HiDreamO1ImageSamplingParams": "hidream_o1_image",
    "Ideogram4SamplingParams": "ideogram",
    "LingBotVideoMoESamplingParams": "lingbot_video_moe",
    "LingBotVLA2SamplingParams": "lingbot_vla_v2",
    "Pi05SamplingParams": "pi05",
    "SamplingParams": "sampling_params",
    "SenseNovaU1SamplingParams": "sensenova_u1",
}


__getattr__, __dir__ = lazy_exports(globals(), _EXPORTS)

__all__ = [
    "SamplingParams",
    "ActionSamplingParams",
    "DiffusersGenericSamplingParams",
    "HiDreamO1ImageSamplingParams",
    "Ideogram4SamplingParams",
    "Pi05SamplingParams",
    "LingBotVideoMoESamplingParams",
    "LingBotVLA2SamplingParams",
    "SenseNovaU1SamplingParams",
]
