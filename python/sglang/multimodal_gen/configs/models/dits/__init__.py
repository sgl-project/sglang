# Copied and adapted from: https://github.com/hao-ai-lab/FastVideo

from sglang.multimodal_gen.configs.lazy_exports import lazy_exports

# Every model's configs are here, and a process runs one model.
_EXPORTS = {
    "Cosmos3VideoConfig": "cosmos3video",
    "HeliosConfig": "helios",
    "HiDreamO1ImageDitConfig": "hidream_o1_image",
    "Hunyuan3DDiTConfig": "hunyuan3d",
    "HunyuanVideo15Config": "hunyuanvideo",
    "HunyuanVideoConfig": "hunyuanvideo",
    "Ideogram4DistilledDiTConfig": "ideogram",
    "Ideogram4DiTConfig": "ideogram",
    "LingBotVideoMoEConfig": "lingbot_video_moe",
    "LingBotWorldVideoConfig": "lingbot_world",
    "LLaDAImageDitConfig": "llada_image",
    "LongLive2VideoConfig": "longlive2",
    "MiniMaxH3DiTConfig": "minimax_h3",
    "MOVAAudioConfig": "mova_audio",
    "MOVAVideoConfig": "mova_video",
    "SanaVideoConfig": "sana_video",
    "StableDiffusion3TransformerConfig": "stablediffusion3",
    "WanAnimate2Config": "wan_animate_2",
    "WanAnimate2DistilledConfig": "wan_animate_2",
    "WanS2VConfig": "wan_s2v",
    "WanVideoConfig": "wanvideo",
}


__getattr__, __dir__ = lazy_exports(globals(), _EXPORTS)

__all__ = [
    "Cosmos3VideoConfig",
    "HiDreamO1ImageDitConfig",
    "HeliosConfig",
    "HunyuanVideoConfig",
    "HunyuanVideo15Config",
    "Ideogram4DiTConfig",
    "Ideogram4DistilledDiTConfig",
    "LingBotWorldVideoConfig",
    "LingBotVideoMoEConfig",
    "LLaDAImageDitConfig",
    "LongLive2VideoConfig",
    "MiniMaxH3DiTConfig",
    "WanAnimate2Config",
    "WanAnimate2DistilledConfig",
    "WanS2VConfig",
    "WanVideoConfig",
    "Hunyuan3DDiTConfig",
    "MOVAAudioConfig",
    "MOVAVideoConfig",
    "SanaVideoConfig",
    "StableDiffusion3TransformerConfig",
]
