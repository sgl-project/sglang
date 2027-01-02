# Copied and adapted from: https://github.com/hao-ai-lab/FastVideo

from sglang.multimodal_gen.configs.lazy_exports import lazy_exports

# Every model's configs are here, and a process runs one model.
_EXPORTS = {
    "DacVAEConfig": "dac",
    "Hunyuan3DVAEConfig": "hunyuan3d",
    "HunyuanVAEConfig": "hunyuanvae",
    "HunyuanVideo15VAEConfig": "hunyuanvae",
    "MiniMaxH3AudioVAEConfig": "minimax_h3_audio",
    "MiniMaxH3VideoVAEConfig": "minimax_h3_video",
    "StableDiffusion3VAEConfig": "stablediffusion3",
    "WanVAEConfig": "wanvae",
}


__getattr__, __dir__ = lazy_exports(globals(), _EXPORTS)

__all__ = [
    "DacVAEConfig",
    "HunyuanVAEConfig",
    "HunyuanVideo15VAEConfig",
    "MiniMaxH3AudioVAEConfig",
    "MiniMaxH3VideoVAEConfig",
    "StableDiffusion3VAEConfig",
    "WanVAEConfig",
    "Hunyuan3DVAEConfig",
]
