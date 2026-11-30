# Kimi-K3.1-Pro GB300 AgentX reproduction image: seq1319-c16

Reproduces the measured run seq1319 (c16 1P3D with TP16 decode, P90 465.0 tok/s/user / 2,080 tok/s/GPU; GSM8K pass). Built from the same base image as the measured image v3.

| Component | Source |
| --- | --- |
| Base image | `lmsysorg/sglang:nightly-dev-20261122-e96e9675@sha256:2207e32ab09acb8ee120abd9a6ef0dba17c1570d19117f306b08b9e3faf42cc6` (arm64 manifest `sha256:e5f39e93375cda37592c093fff705dc689b55845578aab4a1664f02b79d97c97`) |
| SGLang | `nvpohanh/sglang` branch `k31pro-agentx/seq1319-c16`, commit `182880683732eedff2b023ccf3f0a44bdcfa9e6f` |
| sgl-nvidia-mega | `nvpohanh/sgl-nvidia-mega` branch `k31pro-agentx/seq1319-c16`, commit `f1680ac16cdde19948c6aba4d9ebac33d4f8279f` |
| ai-dynamo | base image's ai-dynamo 1.8.0.dev20261121 + `docker/k31pro-agentx-dynamo-latebind.patch` (ai-dynamo/dynamo `da2eed82` on `17d644fe`: `DYN_SGLANG_LATE_BIND_DECODE`) |

Code identity: SGLang `1828806837` is the de-vendored commit `af745578f1` plus a comment/notice-only license-attribution commit, and sgl-nvidia-mega `f1680ac16c` is `b2cec9b944` plus a comment/NOTICE-only one (equal `ast.dump` of every changed `.py`, equal comment-stripped tokens of every changed `.cuh`). Sgl-nvidia-mega `b2cec9b944` is 7afadd9 plus the one edit the measured overlay `324abdc97d` made in place inside its vendored `kimi_k31/draft/domino.py` (the Domino draft chain skips widths below the tiled MLA query minimum); no mega commit held that edit before the run, so it was reconstructed from the overlay. Re-vendoring `b2cec9b944` into `af745578f1` with the campaign's vendor tool (`vendor_mk_v13mk.py --vendor-only`) rebuilds the overlay apart from 11 stamp lines (UPSTREAM_COMMIT, the domino.py UPSTREAM_SHA256 row, nine .cuh docstrings); with those reset the git tree is identical (`879e284d69bb674a1705cf658e03233dba44a6ab`). Outside `kimi_k31`, sgl-nvidia-mega differs from the measured image's installed 4a94929 only in tests, docs, NOTICE and one `plugin.py` SPECS row (`DFlash2DominoDraftModel`) that the overlay registered itself.

Third-party notices: `docker/THIRD_PARTY_NOTICES.md` in this branch and `NOTICE` in sgl-nvidia-mega;
each adapted file names its origin (vLLM, DeepGEMM, FlashInfer, ai-dynamo) in its header.

## Build

Everything is Python; the build only checks out two commits and patches one installed
file. It needs network access to github.com.

```bash
# from a checkout of this branch (the build context must contain docker/)
docker buildx build --platform linux/arm64 \
  -f docker/k31pro-agentx.Dockerfile \
  -t k31pro-agentx:seq1319-c16 .

# or straight from GitHub
docker buildx build --platform linux/arm64 \
  -f docker/k31pro-agentx.Dockerfile \
  -t k31pro-agentx:seq1319-c16 \
  https://github.com/nvpohanh/sglang.git#k31pro-agentx/seq1319-c16
```

The image records what it holds in `/sgl-workspace/K31PRO_AGENTX_PROVENANCE.json`.
The build fails if a checkout does not land on the pinned commit or if `register.py`
does not hash to the measured image's bytes before and after the patch.

Differences from the measured image (v3 + overlay), none of which changes the code that runs:
the measured run imported SGLang from an overlay on `PYTHONPATH` over SGLang 4e6b48ae16 and
sgl-nvidia-mega 4a94929; here both are checked out in place. Package version strings differ
(SGLang's dist-info still names e96e9675, ai-dynamo keeps 1.8.0.dev20261121 instead of
1.8.0.dev20261121+latebind). Launch flags and environment for the run are in its InferenceMAX recipe.
