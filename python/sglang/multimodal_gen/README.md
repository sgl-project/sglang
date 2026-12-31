<div align="center"  style="display:block; margin:auto;">
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="../../../assets/sglang-diffusion/logo-dark.svg">
  <img src="../../../assets/sglang-diffusion/logo.svg" alt="SGLang Diffusion" width="80%">
</picture>
</div>

**SGLang Diffusion is an inference framework for accelerated image, video, audio, and action generation.**

SGLang Diffusion features an end-to-end unified pipeline for accelerating diffusion models and action policies. It is designed to be modular and extensible, allowing users to easily add new models and optimizations.

For robot action generation, see the [action policies in the Cookbook](https://docs.sglang.io/cookbook/browse/by-modality#action) and [action API](https://docs.sglang.io/docs/sglang-diffusion/api/openai_api#action-generation-sglang-extension). Model-specific recipes define the supported observations, action layouts, and serving interfaces.

For action observations, all base64 camera images in a request share the encoded media byte budget. The server also checks the RGB size of each image before conversion. Each WebSocket observation has its own budget.

## Key Features

SGLang Diffusion has the following features:
  - Broad model support: Wan, FastWan, FLUX, Qwen-Image / Qwen-Image 2.1 / Qwen-Image 2.1 Turbo, LongCat-Image, Z-Image, Anima, [Ideogram 4 and 4.6 dev](https://docs.sglang.io/cookbook/diffusion/Ideogram/Ideogram4), Krea-2, Cosmos3, LTX-2/LTX-2.3/LTX-2.5, [Vidu S3](https://docs.sglang.io/cookbook/diffusion/GensPI/Vidu-S3), MiniMax-H3 / [H3-Image](https://docs.sglang.io/cookbook/diffusion/MiniMax/MiniMax-H3-Image), FastH3, VDN-H3, pi-H3, LingBot Video MoE, LingBot World, SANA-Video/SANA-WM, JoyEcho, MOVA, GLM-Image, ERNIE-Image, Hunyuan3D, and more
  - Fast inference speed: empowered by optimized `sgl-kernel` kernels, scheduler/runtime improvements, caching acceleration, and native diffusion hot-path optimizations
  - Ease of use: OpenAI-compatible api, CLI, python sdk, and a [ComfyUI plugin](apps/ComfyUI_SGLDiffusion/README.md)
  - [Conditioning reuse](https://docs.sglang.io/docs/sglang-diffusion/caching-acceleration#conditioning-cache): bounded CPU caching for repeated text/image inputs and VAE posteriors, with `--disable-conditioning-cache` to opt out
  - Multi-platform support:
    - NVIDIA GPUs (H100, H200, A100, B200, 4090, 5090)
    - AMD GPUs (MI300X, MI325X, MI355X)
    - Intel XPUs
    - Ascend NPU (A2, A3)
    - Apple Silicon (M-series via MPS)
    - Moore Threads GPUs (MTT S5000)

### AMD/ROCm Support

SGLang Diffusion supports AMD Instinct GPUs through ROCm. On AMD Instinct GPUs, the default attention backend is AITER (`aiter`), and with `SGLANG_USE_AITER=1` (set in the ROCm images) AITER kernels are also used for layernorm and other operations. `--attention-backend torch_sdpa` is also available; use it on Strix Halo / gfx1151, where AITER is not supported. See the [installation guide](https://docs.sglang.io/docs/sglang-diffusion/installation) for setup instructions.

### Moore Threads/MUSA Support

SGLang Diffusion supports Moore Threads GPUs (MTGPU) through the MUSA software stack. On MUSA platforms, we use FlashAttention (FA3) when available; also supports Sage Attention when installed; otherwise falls back to the Torch SDPA backend. See the [installation guide](https://docs.sglang.io/docs/sglang-diffusion/installation) for setup instructions.

### Apple MPS Support

SGLang Diffusion supports Apple Silicon (M-series) via the MPS backend. Since Triton is Linux-only, Triton kernels are replaced with PyTorch-native fallbacks on MPS. See the [installation guide](https://docs.sglang.io/docs/sglang-diffusion/installation) for setup instructions.

## Getting Started

Docker is recommended for Linux GPU deployments. Follow the [installation guide](https://docs.sglang.io/docs/sglang-diffusion/installation) to start a container with diffusion dependencies included, or choose pip/uv, source installation, or another platform's setup. Run the examples below inside that environment.

Video output requires a system `ffmpeg` with the `libx264` encoder on `PATH`. For Ubuntu source or pip installations, install it with `sudo apt-get install ffmpeg`; on macOS, use `brew install ffmpeg`.


## Inference

Here's a minimal example to generate a video using the default settings:

```python
from sglang.multimodal_gen import DiffGenerator

def main():
    # Create a diff generator from a pre-trained model
    generator = DiffGenerator.from_pretrained(
        model_path="Wan-AI/Wan2.1-T2V-1.3B-Diffusers",
        num_gpus=1,  # Adjust based on your hardware
    )

    # Generate the video
    video = generator.generate(
        sampling_params_kwargs=dict(
            prompt="A curious raccoon peers through a vibrant field of yellow sunflowers, its eyes wide with interest.",
            return_frames=True,  # Also return frames from this call (defaults to False)
            output_path="my_videos/",  # Controls where videos are saved
            save_output=True
        )
    )

if __name__ == '__main__':
    main()
```

Or, more simply, with the CLI:

```bash
sglang generate --model-path Wan-AI/Wan2.1-T2V-1.3B-Diffusers \
    --component-residency text_encoder=component-offload --pin-cpu-memory \
    --prompt "A curious raccoon" \
    --save-output
```

### MAGI-2 single-stage audio-video generation

MAGI-2 generates video with synchronized audio from text, an initial image,
or a mix of image, video, and audio references. Follow the
[MAGI-2 cookbook](https://docs.sglang.io/cookbook/diffusion/SandAI/MAGI-2)
to assemble the checkpoint, choose a launch command for your GPUs, and send
a request.

### Component residency

Use `--component-residency COMPONENT=MODE` to choose one runtime mode for each
loaded component:

- `resident` keeps the complete component on the accelerator.
- `component-offload` stores the complete component on CPU between uses.
- `snapshot-offload` keeps a CPU weight snapshot while the complete component
  runs on the accelerator, avoiding a weight copy back to CPU after each use.
- `layerwise-offload` streams the component's declared layers from CPU.

`COMPONENT` can be an exact `model_index.json` key or one of `all`, `dit`,
`text_encoder`, `image_encoder`, and `vae`. Exact keys override groups, and
groups override `all`. Existing options such as `--dit-cpu-offload`,
`--text-encoder-cpu-offload`, `--image-encoder-cpu-offload`,
`--vae-cpu-offload`, and `--cpu-offload-components` remain supported. See the
[CLI reference](https://docs.sglang.io/docs/sglang-diffusion/api/cli#component-residency)
for precedence and compatibility details.

### LoRA support

Apply LoRA adapters via `--lora-path`:

```bash
sglang generate \
  --model-path Qwen/Qwen-Image-Edit-2511 \
  --lora-path prithivMLmods/Qwen-Image-Edit-2511-Anime \
  --prompt "Transform into anime." \
  --image-path "https://huggingface.co/datasets/huggingface/documentation-images/resolve/main/diffusers/cat.png" \
  --save-output
```

For more usage examples (e.g. OpenAI compatible API, server mode), check the [CLI reference](https://docs.sglang.io/docs/sglang-diffusion/api/cli).

## SGLang-Diffusion Adoption & Integrations

<p align="center">
  <img src="../../../assets/sglang-diffusion/adoption.png" alt="SGLang-Diffusion adopters and integrations: Ant Group, Baseten, Black Forest Labs, Boson AI, fal, Google, Infinigence, Krea, Modal, MOSS, Skywork, Sol-Engine, Tencent Hunyuan, and TikTok" width="800">
</p>

[fal](https://blog.fal.ai/h3-max-built-with-fal-inference-and-training/) ported SGLang-Diffusion's H3 implementation to its Falcon inference engine.

## Contributing

All contributions are welcome. The contribution guide is available [here](https://docs.sglang.io/docs/sglang-diffusion/contributing).

## Acknowledgement

We learnt and reused code from the following projects:

- [FastVideo](https://github.com/hao-ai-lab/FastVideo.git). The major components of this repo are based on a fork of FastVideo on Sept. 24, 2025.
- [xDiT](https://github.com/xdit-project/xDiT). We used the parallelism library from it.
- [diffusers](https://github.com/huggingface/diffusers) We used the pipeline design from it.
