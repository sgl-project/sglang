# NVIDIA megakernel versions in Docker images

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
