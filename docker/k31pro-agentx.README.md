# Kimi-K3.1-Pro GB300 AgentX image: consolidated

One image for three lines of Kimi-K3.1-Pro FP4 GB300 Dynamo+SGLang AgentX points:

| Line | Points | Decode | Megakernel |
| --- | --- | --- | --- |
| High throughput | 5P1D c960 (TP28), 3P1D c520 and 2P1D c300 (TP32) | attention DP, DCP2/DCP8 | no |
| Mid curve | 1P5D c104/c64/c44/c24 (TP8/DCP8), 1P3D c16 (TP16/DCP16) | megakernel | DCP > 1 runtime |
| Min latency | aggregated TP16 c1 (DCP1) | megakernel | DCP1 runtime |

| Component | Source |
| --- | --- |
| SGLang | `sgl-project/sglang` branch `k31pro-agentx/consolidated` (SGLang `main` 972a1ae0e8 + the three lines) |
| sgl-nvidia-mega | `sgl-project/sgl-nvidia-mega` branch `k31pro-agentx/consolidated`, commit in `docker/mega-release-ref.txt` |
| ai-dynamo | `1.8.0.dev20261121` + `docker/k31pro-agentx-dynamo-latebind.patch` (`DYN_SGLANG_LATE_BIND_DECODE`) |

## Official build (SGLang admins)

`docker/Dockerfile` on this branch builds everything from source like a nightly, with three changes:

- sgl-nvidia-mega always comes from `https://github.com/sgl-project/sgl-nvidia-mega.git` at
  `K31PRO_AGENTX_MEGA_COMMIT` (= `docker/mega-release-ref.txt`). The release workflows'
  `SGL_NVIDIA_MEGA_REF` / `SGL_NVIDIA_MEGA_COMMIT` (Mega `main`) are ignored on this branch.
- ai-dynamo is pinned to `1.8.0.dev20261121` instead of the latest prerelease.
- ai-dynamo's `dynamo/sglang/register.py` gets the late-bind patch; the build checks its sha256 before
  and after.

For example, `release-docker-dev.yml` with `pr_number` set to a PR from this branch, or locally:

```bash
docker buildx build --platform linux/arm64 -f docker/Dockerfile \
  --build-arg BRANCH_TYPE=local --build-arg CUDA_VERSION=13.0.3 --build-arg BUILD_TYPE=all \
  -t lmsysorg/sglang:dev-k31pro-agentx .
```

## Overlay build (what the GB300 test runs used)

`docker/k31pro-agentx.Dockerfile` checks the two commits out in place in
`lmsysorg/sglang:nightly-dev-20261130-f28309ee`, pins ai-dynamo to `1.8.0.dev20261121` and patches it.
Python only; nothing is compiled. The base must carry this branch's Rust sources (SGLang `main`
972a1ae0e8 or the next commits without Rust changes): an older nightly's compiled Rust radix tree core
rejects this branch's Python (`TreeCoreInitParamsBinding ... empty_device_indices`).

```bash
docker buildx build --platform linux/arm64 -f docker/k31pro-agentx.Dockerfile -t k31pro-agentx:consolidated .
```

## Switches that select each line's measured paths

- High throughput: `SGLANG_DISAGGREGATION_DCP_FAN_OUT=1` on prefill and decode selects the DCP fan-out
  relayout (DCP2 prefill to DCP8 decode); without it a DCP-N to DCP-kN pair uses the dual-peer relayout
  of the mid-curve TP16 point. Its other features keep their own `SGLANG_OPT_*` / `SGLANG_K3_*` switches,
  all off by default. The DFlash verify row shard is on by default and off whenever a megakernel runtime
  is bound.
- Mid curve: `--enable-nvidia-megakernel` at DCP8/DCP16 binds the DCP > 1 DFlash runtime;
  `DYN_SGLANG_LATE_BIND_DECODE=1` and `SGLANG_PD_LATE_BIND=1` on prefill enable late binding.
- Min latency: `--enable-nvidia-megakernel` at DCP1 binds the DCP1 DFlash runtime;
  `SGLANG_ENABLE_NV_MEGA_RUNTIME_K31_GB_OPTIMIZATION=1`.
- Prefill admission (disaggregated prefill workers, all off by default): with
  `--schedule-policy shortest-prefill-first`, `--shortest-prefill-small-bypass-tokens`,
  `--shortest-prefill-age-cap-s` (and `--shortest-prefill-hard-age-cap-s`, default twice the age cap) bound
  how long a long uncached prompt can be passed over while keeping short requests first, and
  `--prefill-chunk-share-min-tokens` sets the floor a prompt being prefilled in chunks keeps of each pass
  while small requests share it. With other policies, `--prefill-chunk-share-min-tokens` alone lets
  requests that fit share each pass with a prompt being prefilled in chunks.

Third-party notices: `docker/THIRD_PARTY_NOTICES.md` in this branch and `NOTICE` in sgl-nvidia-mega;
each adapted file names its origin (vLLM, DeepGEMM, FlashInfer, ai-dynamo) in its header.
