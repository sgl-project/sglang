# NVIDIA megakernel versions in Docker images

## GLM-5.3-Flash GB300 runtime profiles

Use Mega `ffc4fd0ee43ab6f54ec93c7b7dd4dbc95df11cac` for all four worker profiles. Both the Dockerfile and
`docker/mega-release-ref.txt` pin this commit. The build needs a Git remote
that serves the commit. The default is the nv-samcheng fork. Set the
`SGL_NVIDIA_MEGA_REPO` build argument if your copy is hosted elsewhere.
Verify the installed revision in `/sgl-workspace/sgl-nvidia-mega.commit`.

## Branch `agentx/glm53-flash-unified-20261230`

This branch is `glm53-flash-agentx/gb300-lowlat` plus the merged GLM-5.3-Flash GB300 C61 and
TP4/TP8/TP16 C1 profiles. `docker/Dockerfile` builds Mega from
`https://github.com/sgl-project/sgl-nvidia-mega.git` at `GLM53_FLASH_AGENTX_MEGA_COMMIT`,
which equals `docker/mega-release-ref.txt`: the head of sgl-nvidia-mega branch
`agentx/glm53-flash-unified-20261230` (`698bfc46129d0aac724572ea14ffaba2276363c6`). The
`ai-dynamo`/`ai-dynamo-runtime` and `nixl`/`nixl-cu13` pins are unchanged from
`glm53-flash-agentx/gb300-lowlat`.

Build the image (CUDA 13.0.3) with this branch's copy of `release-agentx-image.yml`, which
publishes `lmsysorg/sglang-agentx:<tag>`:

```bash
gh workflow run release-agentx-image.yml -R sgl-project/sglang \
  --ref agentx/glm53-flash-unified-20261230 \
  -f branch=agentx/glm53-flash-unified-20261230 -f tag=<tag>
```

## Branch `glm53-flash-agentx/gb300-lowlat`

This branch is `glm53-flash-agentx/consolidated` plus the GB300 GLM-5.3-Flash low-latency
decode work (all opt-in: env flags default off). `docker/Dockerfile` builds Mega from
`https://github.com/sgl-project/sgl-nvidia-mega.git` at `GLM53_FLASH_AGENTX_MEGA_COMMIT`,
which equals `docker/mega-release-ref.txt`: the head of sgl-nvidia-mega branch
`glm53-flash-agentx/gb300-lowlat`. It also pins `ai-dynamo`/`ai-dynamo-runtime`
`1.9.0.dev20261210` and `nixl`/`nixl-cu13` `1.5.2`, the versions in
`lmsysorg/sglang:dev-glm53-flash-agentx@sha256:0dd53a4da901e196f9af84923cc7b4464c78670cd05ffa1c948f719be30516d9`.

Build the image with `release-agentx-image.yml`, which publishes `lmsysorg/sglang-agentx:<tag>`:

```bash
gh workflow run release-agentx-image.yml -R sgl-project/sglang \
  -f branch=glm53-flash-agentx/gb300-lowlat -f tag=<tag>
```

## Branch `glm53-flash-agentx/consolidated`

On this branch, `docker/Dockerfile` always builds Mega from
`https://github.com/sgl-project/sgl-nvidia-mega.git` at
`GLM53_FLASH_AGENTX_MEGA_COMMIT`, which equals `docker/mega-release-ref.txt`: the head
of sgl-nvidia-mega PR #143 (`glm5-next-sm103`) when it was pinned, also held by branch
`glm53-flash-agentx/consolidated`. It ignores the `SGL_NVIDIA_MEGA_REF` /
`SGL_NVIDIA_MEGA_COMMIT` arguments that CI passes (Mega `main`), so CI and local
builds of this branch contain the same Mega commit. To move the pin (for example to a
newer PR #143 head), update both.

`lmsysorg/sglang:dev-glm53-flash-agentx` (alias `dev-cu13-glm53-flash-agentx`,
`linux/amd64` and `linux/arm64`) is built from this branch by
`release-docker-dev.yml`:

```bash
gh workflow run release-docker-dev.yml -R sgl-project/sglang \
  --ref glm53-flash-agentx/consolidated -f tag=glm53-flash-agentx
```

The rest of this file describes Mega selection on SGLang `main`.

Nightly/development image builds resolve the current Mega `main` commit at build
time. Official release builds read the full Mega SHA in
`docker/mega-release-ref.txt` from the corresponding SGLang release tag. Both
architectures receive the same resolved SGLang and Mega revisions.

## Preparing a release

1. Choose a Mega commit and put its full 40-character SHA in
   `docker/mega-release-ref.txt` on the SGLang release branch.
2. Build and validate that SGLang/Mega combination before tagging the release.
   For a local build, pass
   `--build-arg SGL_NVIDIA_MEGA_REF="$(cat docker/mega-release-ref.txt)"` together
   with the usual Docker build arguments.
3. Commit the pin before creating the SGLang release tag. The initial pin retains
   the revision previously hardcoded in the Dockerfiles; it does not replace
   validation for a new SGLang release.

The release workflow checks out `refs/tags/v<version>`, including on manual runs,
and reads the pin from that checkout. Rebuilding the same tag therefore selects
the same Mega commit even after Mega `main` or the pin on SGLang `main` changes.
A missing or malformed pin fails the workflow; it never falls back to `main`.
Older tags without the pin file cannot be built through this release-pin path.

Direct Docker builds select Mega in this order: an explicitly supplied
`SGL_NVIDIA_MEGA_REF`, the legacy `SGL_NVIDIA_MEGA_COMMIT` argument if nonempty,
then `main`. Existing scripts that pass `SGL_NVIDIA_MEGA_COMMIT` keep their pin;
new scripts should use `SGL_NVIDIA_MEGA_REF`. The selected Mega revision is logged
and saved in `/sgl-workspace/sgl-nvidia-mega.commit` inside the image. This fixes
Mega source selection; it does not make all other image dependencies reproducible.
