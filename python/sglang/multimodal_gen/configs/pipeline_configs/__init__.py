# Copied and adapted from: https://github.com/hao-ai-lab/FastVideo

from sglang.multimodal_gen.configs.lazy_exports import lazy_exports

# Every model's configs are here, and a process runs one model.
_EXPORTS = {
    "PipelineConfig": "base",
    "Cosmos3Config": "cosmos3",
    "Cosmos3MultiviewConfig": "cosmos3_multiview",
    "CosmosDreamsConfig": "cosmos_dreams",
    "CosmosDreamsRealtimeConfig": "cosmos_dreams",
    "CosmosDreamsTransferConfig": "cosmos_dreams_transfer",
    "DiffusersGenericPipelineConfig": "diffusers_generic",
    "Flux2KleinPipelineConfig": "flux",
    "Flux2PipelineConfig": "flux",
    "FluxPipelineConfig": "flux",
    "Flux2FinetunedPipelineConfig": "flux_finetuned",
    "HeliosDistilledConfig": "helios",
    "HeliosMidConfig": "helios",
    "HeliosT2VConfig": "helios",
    "HiDreamO1ImagePipelineConfig": "hidream_o1_image",
    "FastHunyuanConfig": "hunyuan",
    "HunyuanConfig": "hunyuan",
    "Hunyuan3D2PipelineConfig": "hunyuan3d",
    "HunyuanImage3PipelineConfig": "hunyuan_image3",
    "Ideogram4DistilledPipelineConfig": "ideogram",
    "Ideogram4PipelineConfig": "ideogram",
    "LingBotVideoMoEPipelineConfig": "lingbot_video_moe",
    "LingBotVLA2PipelineConfig": "lingbot_vla_v2",
    "LingBotWorldCausalDMDConfig": "lingbot_world",
    "LingBotWorldV2CausalDMDConfig": "lingbot_world",
    "Kandinsky6TI2VAPipelineConfig": "kandinsky6",
    "LLaDAImagePipelineConfig": "llada_image",
    "LongCatImageEditPipelineConfig": "longcat_image",
    "LongCatImagePipelineConfig": "longcat_image",
    "LTX2PipelineConfig": "ltx_2",
    "LTX23PipelineConfig": "ltx_2",
    "FastH3PipelineConfig": "minimax_h3",
    "MiniMaxH3PipelineConfig": "minimax_h3",
    "MOVAPipelineConfig": "mova",
    "NomasPipelineConfig": "nomas",
    "Pi05PipelineConfig": "pi05",
    "QwenImageEditPipelineConfig": "qwen_image",
    "QwenImagePipelineConfig": "qwen_image",
    "SanaPipelineConfig": "sana",
    "SanaVideoPipelineConfig": "sana_video",
    "SenseNovaU1PipelineConfig": "sensenova_u1",
    "StableDiffusion3PipelineConfig": "stablediffusion3",
    "Wan2_2_S2V_14B_Config": "wan",
    "WanI2V480PConfig": "wan",
    "FastWan2_2_TI2V_5B_Config": "wan",
    "WanI2V720PConfig": "wan",
    "WanT2V480PConfig": "wan",
    "WanT2V720PConfig": "wan",
    "ZImagePipelineConfig": "zimage",
}


__getattr__, __dir__ = lazy_exports(globals(), _EXPORTS)


def is_config(config: object, *names: str) -> bool:
    """``isinstance()`` for classes exported here, by their names.

    Code that serves every model uses it, because importing a class to compare
    with brings that model's configs into a process that runs another model."""
    classes = {(f"{__name__}.{_EXPORTS[name]}", name) for name in names}
    return any((c.__module__, c.__name__) in classes for c in config.__class__.__mro__)


__all__ = [
    "Cosmos3Config",
    "Cosmos3MultiviewConfig",
    "CosmosDreamsConfig",
    "CosmosDreamsRealtimeConfig",
    "CosmosDreamsTransferConfig",
    "DiffusersGenericPipelineConfig",
    "HeliosDistilledConfig",
    "HeliosMidConfig",
    "HeliosT2VConfig",
    "HunyuanConfig",
    "FastHunyuanConfig",
    "HiDreamO1ImagePipelineConfig",
    "Hunyuan3D2PipelineConfig",
    "HunyuanImage3PipelineConfig",
    "Ideogram4PipelineConfig",
    "Ideogram4DistilledPipelineConfig",
    "LLaDAImagePipelineConfig",
    "FluxPipelineConfig",
    "Flux2PipelineConfig",
    "Flux2KleinPipelineConfig",
    "Flux2FinetunedPipelineConfig",
    "PipelineConfig",
    "SanaPipelineConfig",
    "SanaVideoPipelineConfig",
    "SenseNovaU1PipelineConfig",
    "MOVAPipelineConfig",
    "Pi05PipelineConfig",
    "StableDiffusion3PipelineConfig",
    "WanT2V480PConfig",
    "WanI2V480PConfig",
    "WanT2V720PConfig",
    "WanI2V720PConfig",
    "Wan2_2_S2V_14B_Config",
    "ZImagePipelineConfig",
    "LTX2PipelineConfig",
    "LTX23PipelineConfig",
    "LingBotWorldCausalDMDConfig",
    "LingBotWorldV2CausalDMDConfig",
    "LingBotVideoMoEPipelineConfig",
    "LingBotVLA2PipelineConfig",
    "FastH3PipelineConfig",
    "MiniMaxH3PipelineConfig",
]
