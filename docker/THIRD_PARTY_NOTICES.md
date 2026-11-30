# Third-party notices: k31pro-agentx reproduction image
- ai-dynamo (https://github.com/ai-dynamo/dynamo), Apache License 2.0, Copyright (c) 2025-2026
  NVIDIA CORPORATION & AFFILIATES: docker/k31pro-agentx-dynamo-latebind.patch modifies
  dynamo/sglang/register.py of ai-dynamo 17d644fe (the change is ai-dynamo commit da2eed82).
- DeepGEMM (https://github.com/deepseek-ai/DeepGEMM), MIT License, Copyright (c) 2025 DeepSeek:
  python/sglang/srt/layers/moe/deep_gemm_megamoe_fences.py holds short excerpts of sgl-deep-gemm
  0.2.9's MegaMoE headers as patch anchors and applies DeepGEMM pull request 525's fences at run time.
- The base image's packages keep their own licenses.
