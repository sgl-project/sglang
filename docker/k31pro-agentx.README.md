# Kimi-K3.1-Pro GB300 AgentX reproduction image: seq1603-c104

Reproduces the measured run seq1603 (c104 1P5D, P90 200.0 tok/s/user / 13,314 tok/s/GPU; GSM8K pass). Built from the same base image as the measured image v3.

| Component | Source |
| --- | --- |
| Base image | `lmsysorg/sglang:nightly-dev-20261122-e96e9675@sha256:2207e32ab09acb8ee120abd9a6ef0dba17c1570d19117f306b08b9e3faf42cc6` (arm64 manifest `sha256:e5f39e93375cda37592c093fff705dc689b55845578aab4a1664f02b79d97c97`) |
| SGLang | `nvpohanh/sglang` branch `k31pro-agentx/seq1603-c104`, commit `393b94ed88d73fb9e09795a874301af06046bfa7` |
| sgl-nvidia-mega | `nvpohanh/sgl-nvidia-mega` branch `k31pro-agentx/seq1603-c104`, commit `5566d64a219808d24532b41fc39318ce5056aa48` |
| ai-dynamo | base image's ai-dynamo 1.8.0.dev20261121 + `docker/k31pro-agentx-dynamo-latebind.patch` (ai-dynamo/dynamo `da2eed82` on `17d644fe`: `DYN_SGLANG_LATE_BIND_DECODE`) |

Code identity: re-vendoring sgl-nvidia-mega `5566d64a21` into SGLang `393b94ed88` with the campaign's vendor tool (`vendor_mk_v13mk.py --vendor-only`) rebuilds the measured overlay `09f0f37f57` byte for byte (git tree `82b439ba45cd6b0fd764eaf3325b48003c748d89`). Outside `kimi_k31`, sgl-nvidia-mega `5566d64` differs from the measured image's installed 4a94929 only in tests, docs, NOTICE and one `plugin.py` SPECS row (`DFlash2DominoDraftModel`) that the overlay registered itself.

## Build

Everything is Python; the build only checks out two commits and patches one installed
file. It needs network access to github.com.

```bash
# from a checkout of this branch (the build context must contain docker/)
docker buildx build --platform linux/arm64 \
  -f docker/k31pro-agentx.Dockerfile \
  -t k31pro-agentx:seq1603-c104 .

# or straight from GitHub
docker buildx build --platform linux/arm64 \
  -f docker/k31pro-agentx.Dockerfile \
  -t k31pro-agentx:seq1603-c104 \
  https://github.com/nvpohanh/sglang.git#k31pro-agentx/seq1603-c104
```

The image records what it holds in `/sgl-workspace/K31PRO_AGENTX_PROVENANCE.json`.
The build fails if a checkout does not land on the pinned commit or if `register.py`
does not hash to the measured image's bytes before and after the patch.

Differences from the measured image (v3 + overlay), none of which changes the code that runs:
the measured run imported SGLang from an overlay on `PYTHONPATH` over SGLang 4e6b48ae16 and
sgl-nvidia-mega 4a94929; here both are checked out in place. Package version strings differ
(SGLang's dist-info still names e96e9675, ai-dynamo keeps 1.8.0.dev20261121 instead of
1.8.0.dev20261121+latebind). Launch flags and environment for the run are in its InferenceMAX recipe.
