# Kimi-K3.1-Pro GB300 AgentX reproduction image: unified

**UNMEASURED.** This image merges the lines of the measured runs (v16 stack + c104 prefill stack + admission cap + TP16 decode) and was never benchmarked. To reproduce a measured result use a `k31pro-agentx/seq*` branch.

| Component | Source |
| --- | --- |
| Base image | `lmsysorg/sglang:nightly-dev-20261122-e96e9675@sha256:2207e32ab09acb8ee120abd9a6ef0dba17c1570d19117f306b08b9e3faf42cc6` (arm64 manifest `sha256:e5f39e93375cda37592c093fff705dc689b55845578aab4a1664f02b79d97c97`) |
| SGLang | `nvpohanh/sglang` branch `k31pro-agentx/unified`, commit `f27831273d4475e93f8ec6450136d19c496b9913` |
| sgl-nvidia-mega | `nvpohanh/sgl-nvidia-mega` branch `k31pro-agentx/unified`, commit `31caae5321087df8b02be8e2b88b08a3dda23a23` |
| ai-dynamo | base image's ai-dynamo 1.8.0.dev20261121 + `docker/k31pro-agentx-dynamo-latebind.patch` (ai-dynamo/dynamo `da2eed82` on `17d644fe`: `DYN_SGLANG_LATE_BIND_DECODE`) |

Composition: SGLang `f27831273d` merges `k31pro-agentx/seq1619-c44` (v16), `seq1603-c104` (frontend encode cache, DSA-DCP IMA fix, TP-split shared-expert DWDP) and `seq1319-c16` (admission cap + TP8 -> TP16 DCP relayout; the cap is also seq1150's); every feature keeps its own flag / env, and the SGLang code merged without conflicts. sgl-nvidia-mega `31caae5321` is the v16 stack (`seq1619-c44`, which contains the c104 and cap lines' mega commits) plus the TP16 Domino draft fix (`seq1319-c16`). Checked on CPU only: every changed SGLang module and the mega plugin import; mega's `test/unit/test_contract.py` fails the same 34 cases as the measured seq1619 pair (none introduced by the merge).

Third-party notices: `docker/THIRD_PARTY_NOTICES.md` in this branch and `NOTICE` in sgl-nvidia-mega;
each adapted file names its origin (vLLM, DeepGEMM, FlashInfer, ai-dynamo) in its header.

## Build

Everything is Python; the build only checks out two commits and patches one installed
file. It needs network access to github.com.

```bash
# from a checkout of this branch (the build context must contain docker/)
docker buildx build --platform linux/arm64 \
  -f docker/k31pro-agentx.Dockerfile \
  -t k31pro-agentx:unified .

# or straight from GitHub
docker buildx build --platform linux/arm64 \
  -f docker/k31pro-agentx.Dockerfile \
  -t k31pro-agentx:unified \
  https://github.com/nvpohanh/sglang.git#k31pro-agentx/unified
```

The image records what it holds in `/sgl-workspace/K31PRO_AGENTX_PROVENANCE.json`.
The build fails if a checkout does not land on the pinned commit or if `register.py`
does not hash to the measured image's bytes before and after the patch.

Differences from the measured image (v3 + overlay), none of which changes the code that runs:
the measured run imported SGLang from an overlay on `PYTHONPATH` over SGLang 4e6b48ae16 and
sgl-nvidia-mega 4a94929; here both are checked out in place. Package version strings differ
(SGLang's dist-info still names e96e9675, ai-dynamo keeps 1.8.0.dev20261121 instead of
1.8.0.dev20261121+latebind). Launch flags and environment for the run are in its InferenceMAX recipe.
