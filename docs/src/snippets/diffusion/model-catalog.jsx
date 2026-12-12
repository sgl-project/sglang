// List real Hugging Face repo IDs that resolve through the multimodal_gen
// registry (hf_model_paths or a model detector in configs/pipeline_configs/*,
// see registry.py). They may differ from the literal hf_model_paths entries.
export const DiffusionModelCatalog = ({ category }) => {
  const MODEL_CATALOG = {
  image: [
    {
      name: "MiniMax-H3-Image",
      modelIds: ["MiniMaxAI/MiniMax-H3-Image"],
      cookbook: "/cookbook/diffusion/MiniMax/MiniMax-H3-Image",
      note: "Six-step PDD text-to-image and image editing.",
    },
    {
      name: "MOSS-Image",
      modelIds: ["OpenMOSS-Team/MOSS-Image-Base", "OpenMOSS-Team/MOSS-Image-SFT"],
      cookbook: "/cookbook/diffusion/OpenMOSS/MOSS-Image",
      note: "Base is the reference checkpoint; SFT checkpoint validation is pending.",
    },
    {
      name: "HunyuanImage-3.0",
      modelIds: ["tencent/HunyuanImage-3.0", "tencent/HunyuanImage-3.0-Instruct"],
      cookbook: "/cookbook/diffusion/Tencent/HunyuanImage3",
    },
    {
      name: "Anima",
      modelIds: ["circlestone-labs/Anima-Base-v1.0-Diffusers"],
      cookbook: "/cookbook/diffusion/CircleStone/Anima",
    },
    {
      name: "Ming-Image",
      modelIds: [
        "inclusionAI/Ming-Image-0.1-Design",
        "inclusionAI/Ming-Image-0.1-Design-Layer",
        "inclusionAI/Ming-Image-0.2-Design-Layer",
      ],
      cookbook: "/cookbook/diffusion/inclusionAI/Ming-Image",
    },
    {
      name: "FLUX",
      modelIds: [
        "black-forest-labs/FLUX.1-dev",
        "black-forest-labs/FLUX.2-dev",
        "black-forest-labs/FLUX.2-dev-NVFP4",
        "black-forest-labs/FLUX.2-klein-4B",
        "black-forest-labs/FLUX.2-klein-9B",
        "black-forest-labs/FLUX.2-klein-base-4B",
        "black-forest-labs/FLUX.2-klein-base-9B",
      ],
      cookbook: "/cookbook/diffusion/FLUX/FLUX",
    },
    {
      name: "FLUX.3 Image",
      modelIds: ["black-forest-labs/flux-3-image-klein", "black-forest-labs/flux-3-image-klein-base"],
      cookbook: "/cookbook/diffusion/FLUX/FLUX.3",
    },
    {
      name: "Qwen-Image",
      modelIds: [
        "Qwen/Qwen-Image",
        "nvidia/Qwen-Image-NVFP4",
        "Qwen/Qwen-Image-2512",
      ],
      cookbook: "/cookbook/diffusion/Qwen-Image/Qwen-Image",
    },
    {
      name: "Qwen-Image 2.1 / Turbo",
      modelIds: ["Qwen/Qwen-Image-2.1", "Qwen/Qwen-Image-2.1-Turbo"],
      cookbook: "/cookbook/diffusion/Qwen-Image/Qwen-Image-2.1",
    },
    {
      name: "Qwen-Image Edit / Layered",
      modelIds: [
        "Qwen/Qwen-Image-Edit",
        "Qwen/Qwen-Image-Edit-2509",
        "Qwen/Qwen-Image-Edit-2511",
        "Qwen/Qwen-Image-Layered",
      ],
      cookbook: "/cookbook/diffusion/Qwen-Image/Qwen-Image-Edit",
    },
    {
      name: "Z-Image",
      modelIds: ["Tongyi-MAI/Z-Image", "Tongyi-MAI/Z-Image-Turbo"],
      cookbook: "/cookbook/diffusion/Z-Image/Z-Image-Turbo",
    },
    {
      name: "Krea-2",
      modelIds: ["krea/Krea-2-Turbo", "krea/Krea-2-Raw"],
      cookbook: "/cookbook/diffusion/Krea/Krea-2",
    },
    {
      name: "LongCat-Image",
      modelIds: [
        "meituan-longcat/LongCat-Image",
        "meituan-longcat/LongCat-Image-Edit",
        "meituan-longcat/LongCat-Image-Edit-Turbo",
      ],
      cookbook: "/cookbook/diffusion/LongCat/LongCat-Image",
    },
    {
      name: "Stable Diffusion 3 / 3.5",
      modelIds: [
        "stabilityai/stable-diffusion-3-medium",
        "stabilityai/stable-diffusion-3-medium-diffusers",
        "stabilityai/stable-diffusion-3.5-medium",
        "stabilityai/stable-diffusion-3.5-large",
      ],
    },
    {
      name: "SANA",
      modelIds: [
        "Efficient-Large-Model/SANA1.5_1.6B_1024px_diffusers",
        "Efficient-Large-Model/SANA1.5_4.8B_1024px_diffusers",
        "Efficient-Large-Model/Sana_1600M_1024px_diffusers",
        "Efficient-Large-Model/Sana_600M_1024px_diffusers",
        "Efficient-Large-Model/Sana_1600M_512px_diffusers",
        "Efficient-Large-Model/Sana_600M_512px_diffusers",
      ],
    },
    {
      name: "Ideogram 4",
      modelIds: [
        "ideogram-ai/Ideogram-4.6-dev",
        "ideogram-ai/Ideogram-4.6-dev-fp8",
        "ideogram-ai/Ideogram-4.6-dev-nf4",
        "ideogram-ai/ideogram-4-fp8",
        "ideogram-ai/ideogram-4-nf4",
        "Comfy-Org/Ideogram-4",
        "fal/ideogram-v4-fast",
        "fal/ideogram-v4-instant",
      ],
      cookbook: "/cookbook/diffusion/Ideogram/Ideogram4",
    },
    {
      name: "ERNIE-Image",
      modelIds: ["baidu/ERNIE-Image", "baidu/ERNIE-Image-Turbo"],
      cookbook: "/cookbook/diffusion/Ernie-Image/Ernie-Image",
    },
    {
      name: "FireRed-Image",
      modelIds: [
        "FireRedTeam/FireRed-Image-Edit-1.0",
        "FireRedTeam/FireRed-Image-Edit-1.1",
      ],
      cookbook: "/cookbook/diffusion/FireRed/FireRed-Image-Edit",
    },
    {
      name: "JoyAI-Image",
      modelIds: ["jdopensource/JoyAI-Image-Edit-Diffusers"],
      cookbook: "/cookbook/diffusion/JoyAI-Image/JoyAI-Image-Edit",
    },
    {
      name: "SenseNova-U1.5",
      modelIds: ["sensenova/SenseNova-U1.5-8B-MoT"],
      cookbook: "/cookbook/diffusion/SenseNova/SenseNova-U1.5-8B-MoT",
    },
    {
      name: "GLM-Image",
      modelIds: ["zai-org/GLM-Image"],
      note: "Resolved by the GLM-Image family detector.",
    },
    {
      name: "HiDream-O1-Image",
      modelIds: ["HiDream-ai/HiDream-O1-Image"],
      cookbook: "/cookbook/diffusion/HiDream/HiDream-O1-Image",
      note: "Pixel-space unified transformer: no VAE, single monolithic role, sequence parallelism unsupported.",
    },
    {
      name: "Hunyuan3D 2",
      modelIds: ["tencent/Hunyuan3D-2"],
      cookbook: "/cookbook/diffusion/Tencent/Hunyuan3D-2",
    },
  ],
  video: [
    {
      name: "Kandinsky 6",
      modelIds: [
        "kandinskylab/Kandinsky-6.0-Pro-5s-Diffusers",
        "kandinskylab/Kandinsky-6.0-Pro-sft-5s-Diffusers",
        "kandinskylab/Kandinsky-6.0-Pro-distill-5s-Diffusers",
      ],
      cookbook: "/cookbook/diffusion/Kandinsky/Kandinsky6",
      note: "Pro and Pro-distill have full-checkpoint validation; the older Pro-sft entry remains unverified.",
    },
    {
      name: "Kandinsky 6 VSR",
      modelIds: [
        "kandinskylab/Kandinsky-6.0-VSR-distilled2steps-5s-Diffusers",
      ],
      cookbook: "/cookbook/diffusion/Kandinsky/Kandinsky6-SR",
      note: "Use VSR-distilled2steps. The non-distilled VSR output head is incompatible with the current Euler path.",
    },
    {
      name: "Wan 2.1",
      modelIds: [
        "Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
        "Wan-AI/Wan2.1-T2V-14B-Diffusers",
        "Wan-AI/Wan2.1-I2V-14B-480P-Diffusers",
        "Wan-AI/Wan2.1-I2V-14B-720P-Diffusers",
        "weizhou03/Wan2.1-Fun-1.3B-InP-Diffusers",
      ],
      cookbook: "/cookbook/diffusion/Wan/Wan2.1",
    },
    {
      name: "Wan 2.2",
      modelIds: [
        "Wan-AI/Wan2.2-TI2V-5B-Diffusers",
        "Wan-AI/Wan2.2-T2V-A14B-Diffusers",
        "nvidia/Wan2.2-T2V-A14B-Diffusers-NVFP4",
        "Wan-AI/Wan2.2-I2V-A14B-Diffusers",
        "Wan-AI/Wan2.2-S2V-14B",
      ],
      cookbook: "/cookbook/diffusion/Wan/Wan2.2",
    },
    {
      name: "Wan-Animate-2",
      modelIds: [
        "Wan-AI/Wan2.2-Animate-2-14B-Diffusers",
        "Wan-AI/Wan2.2-Animate-2-14B-Distilled-Diffusers",
      ],
      cookbook: "/cookbook/diffusion/Wan/Wan-Animate-2",
    },
    {
      name: "FastWan / TurboWan",
      modelIds: [
        "FastVideo/FastWan2.1-T2V-1.3B-Diffusers",
        "FastVideo/FastWan2.2-TI2V-5B-FullAttn-Diffusers",
        "FastVideo/FastWan2.2-TI2V-5B-Diffusers",
        "IPostYellow/TurboWan2.1-T2V-1.3B-Diffusers",
        "IPostYellow/TurboWan2.1-T2V-14B-Diffusers",
        "IPostYellow/TurboWan2.1-T2V-14B-720P-Diffusers",
        "IPostYellow/TurboWan2.2-I2V-A14B-Diffusers",
      ],
      cookbook: "/cookbook/diffusion/Wan/Wan2.2",
    },
    {
      name: "LTX 2 / 2.3",
      modelIds: ["Lightricks/LTX-2", "Lightricks/LTX-2.3"],
      cookbook: "/cookbook/diffusion/LTX/LTX2 & LTX2.3",
    },
    {
      name: "LTX 2.5",
      modelIds: ["Lightricks/LTX-2.5-Diffusers"],
      cookbook: "/cookbook/diffusion/LTX/LTX2.5",
    },
    {
      name: "HunyuanVideo",
      modelIds: [
        "hunyuanvideo-community/HunyuanVideo",
        "FastVideo/FastHunyuan-diffusers",
      ],
    },
    {
      name: "HunyuanVideo-1.5",
      modelIds: [
        "hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-480p_t2v",
        "hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-720p_t2v",
        "hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-480p_t2v_distilled",
        "hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-480p_i2v",
        "hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-720p_i2v",
        "hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-480p_i2v_distilled",
        "hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-720p_i2v_distilled",
        "hunyuanvideo-community/HunyuanVideo-1.5-Diffusers-480p_i2v_step_distilled",
      ],
      cookbook: "/cookbook/diffusion/Tencent/HunyuanVideo-1.5",
    },
    {
      name: "LongLive 2.0",
      modelIds: [
        "Rabinovich/LongLive-2.0-5B-Diffusers",
        "Efficient-Large-Model/LongLive-2.0-5B",
      ],
      cookbook: "/cookbook/diffusion/LongLive/LongLive-2.0",
    },
    {
      name: "MiniMax-H3",
      modelIds: ["MiniMaxAI/MiniMax-H3", "MiniMax/MiniMax-H3"],
      cookbook: "/cookbook/diffusion/MiniMax/MiniMax-H3",
    },
    {
      name: "FastH3",
      modelIds: [
        "FastVideo/FastVideo-FastH3-8-Step-V2",
      ],
      cookbook: "/cookbook/diffusion/MiniMax/MiniMax-H3#6-fasth3-8-step-distilled",
    },
    {
      name: "FastH3 Omni",
      modelIds: ["FastVideo/FastVideo-FastH3-Omni-8-Step-V1"],
      cookbook: "/cookbook/diffusion/MiniMax/MiniMax-H3#fasth3-omni-ref2va-8-step-pdd",
    },
    {
      name: "Pika H3 Flex",
      modelIds: ["Pika-Labs/Pika-H3-Flex"],
      cookbook: "/cookbook/diffusion/MiniMax/MiniMax-H3#pika-h3-flex-six-step-adapters",
    },
    {
      name: "pi-H3",
      modelIds: ["Lakonik/pi-H3"],
      cookbook: "/cookbook/diffusion/MiniMax/MiniMax-H3#pi-h3-2-and-4-step-adapters-decoder-free-video",
    },
    {
      name: "VDN-H3",
      modelIds: ["OpenVDN/vdn-minimax-h3"],
      cookbook: "/cookbook/diffusion/MiniMax/MiniMax-H3#7-vdn-h3-hybrid-attention-8-step-distill",
    },
    {
      name: "Vidu S3",
      modelIds: ["GensPI/Vidu-S3"],
      cookbook: "/cookbook/diffusion/GensPI/Vidu-S3",
      note: "Offline Avatar and Editing, Mini and Pro.",
    },
    {
      name: "MAGI-2-preview",
      modelIds: ["sand-ai/MAGI-2-preview"],
      cookbook: "/cookbook/diffusion/MAGI/MAGI-2",
    },
    {
      name: "MOVA",
      modelIds: ["OpenMOSS-Team/MOVA-360p", "OpenMOSS-Team/MOVA-720p"],
      note: "Resolved by the MOVA resolution detector.",
      cookbook: "/cookbook/diffusion/MOVA/MOVA",
    },
    {
      name: "JoyAI-Echo",
      modelIds: ["jdopensource/JoyAI-Echo"],
      cookbook: "/cookbook/diffusion/JoyEcho/JoyEcho",
    },
    {
      name: "SANA-Video",
      modelIds: ["Efficient-Large-Model/SANA-Video_2B_480p_diffusers"],
      cookbook: "/cookbook/diffusion/SANA-Video/SANA-Video",
    },
    {
      name: "SANA-Video 2.0",
      modelIds: ["Efficient-Large-Model/SANA-Video_2.0_5B_720p"],
      cookbook: "/cookbook/diffusion/SANA-Video/SANA-Video#6-sana-video-20",
    },
    {
      name: "LingBot Video MoE",
      modelIds: ["robbyant/lingbot-video-moe-30b-a3b"],
      note: "Resolved by the LingBot Video MoE family detector.",
      cookbook: "/cookbook/diffusion/LingBot-Video/LingBot-Video-MoE",
    },
    {
      name: "Helios",
      modelIds: [
        "BestWishYsh/Helios-Base",
        "BestWishYsh/Helios-Mid",
        "BestWishYsh/Helios-Distilled",
      ],
    },
  ],
  world: [
    {
      name: "HY-Nomas",
      modelIds: ["tencent/Hy-Nomas"],
      cookbook: "/cookbook/diffusion/HY-Nomas/HY-Nomas",
    },
    {
      name: "Cosmos 3",
      modelIds: [
        "nvidia/Cosmos3-Nano",
        "nvidia/Cosmos3-Nano-Policy-DROID",
        "nvidia/Cosmos3-Super",
        "nvidia/Cosmos3-Super-Text2Image",
        "nvidia/Cosmos3-Super-Image2Video",
        "nvidia/Cosmos3-Edge",
      ],
      cookbook: "/cookbook/diffusion/Cosmos/Cosmos3",
    },
    {
      name: "Cosmos-Dreams (Cosmos3-Interactive)",
      modelIds: ["nvidia/Cosmos3-Nano-Sim-Bimanual"],
      cookbook:
        "/cookbook/diffusion/Cosmos/Cosmos3#simulation-and-multiview-checkpoints",
    },
    {
      name: "Cosmos-Dreams-Transfer",
      modelIds: ["nvidia/Cosmos3-Nano-Sim-Transfer"],
      cookbook:
        "/cookbook/diffusion/Cosmos/Cosmos3#simulation-and-multiview-checkpoints",
    },
    {
      name: "Cosmos3 Multiview-AV",
      modelIds: ["nvidia/Cosmos3-Nano-Transfer-Auto"],
      cookbook:
        "/cookbook/diffusion/Cosmos/Cosmos3#simulation-and-multiview-checkpoints",
    },
    {
      name: "Cosmos3 Sim-Auto",
      modelIds: ["nvidia/Cosmos3-Nano-Sim-Auto"],
      cookbook:
        "/cookbook/diffusion/Cosmos/Cosmos3#simulation-and-multiview-checkpoints",
    },
    {
      name: "FLUX 3 Action",
      modelIds: ["black-forest-labs/flux-3-action-droid"],
      cookbook: "/cookbook/diffusion/FLUX/FLUX-3-Action",
    },
    {
      name: "Praxis-1",
      modelIds: [
        "runwayml/praxis-1-droid-lerobot",
        "runwayml/praxis-1-yam-lerobot",
      ],
      cookbook: "/cookbook/diffusion/Runway/Praxis-1",
    },
    {
      name: "LingBotWorld",
      modelIds: [
        "IPostYellow/lingbot-world-fast-diffusers",
        "robbyant/lingbot-world-fast-diffusers",
      ],
      cookbook: "/cookbook/diffusion/LingBot-World/LingBot-World",
    },
    {
      name: "LingBotWorld 2.0",
      modelIds: ["robbyant/lingbot-world-v2-14b-causal-fast-diffusers"],
      cookbook: "/cookbook/diffusion/LingBot-World/LingBot-World-2.0",
    },
    {
      name: "SANA-WM",
      modelIds: [
        "Efficient-Large-Model/SANA-WM_bidirectional",
        "Efficient-Large-Model/SANA-WM_streaming",
      ],
      cookbook: "/cookbook/diffusion/SANA-WM/SANA-WM",
    },
    {
      name: "Pi0.5",
      modelIds: ["lerobot/pi05_base", "lerobot/pi05_libero_base"],
      cookbook: "/cookbook/diffusion/OpenPI/Pi0.5",
    },
    {
      name: "LingBot-VLA-2.0",
      modelIds: ["robbyant/lingbot-vla-v2-6b", "robbyant/lingbot-vla-v2-6b-robotwin"],
      cookbook: "/cookbook/diffusion/LingBot-VLA/LingBot-VLA-2.0",
    },
    {
      name: "Motubrain 2.0",
      modelIds: [
        "GensPI/Motubrain2.0-Base",
        "GensPI/Motubrain2.0-Distill",
        "GensPI/Motubrain2.0-Base-AgileX-Piper",
      ],
      cookbook: "/cookbook/diffusion/GensPI/Motubrain-2.0",
    },
  ],
  };

  const models = MODEL_CATALOG[category] || [];

  return (
    <div className="not-prose sgd-model-catalog" role="list">
      {models.map((model) => (
        <article key={model.name} className="sgd-model-entry" role="listitem">
          <div className="sgd-model-entry-meta">
            <h3>{model.name}</h3>
            {model.cookbook && (
              <a
                className="sgd-model-entry-link"
                href={model.cookbook}
                aria-label={`${model.name} cookbook`}
              >
                Cookbook <span aria-hidden="true">&rarr;</span>
              </a>
            )}
          </div>
          <div className="sgd-model-entry-ids">
            {model.modelIds.map((modelId) => (
              <div key={modelId} className="sgd-model-id">
                <code>{modelId}</code>
              </div>
            ))}
            {model.note && <p className="sgd-model-entry-note">{model.note}</p>}
          </div>
        </article>
      ))}
    </div>
  );
};
